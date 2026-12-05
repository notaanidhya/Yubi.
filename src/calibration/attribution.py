"""End-to-end valuation engine mapping calibrated yields to prices, Greeks, and attribution."""

import math
from collections.abc import Sequence
from datetime import date

import numpy as np

from src.calibration.conformal import MondrianConformalCalibrator
from src.core.curve import SovereignCurve
from src.core.pricer import BatchCashFlowTable, batch_price_from_yields
from src.features.comparables import ComparableIndex, build_feature_matrix
from src.features.matrix import CreditSpreadMatrix
from src.schemas.enums import LiquidityTier
from src.schemas.instruments import ValuationRequest
from src.schemas.valuation import (
    SpreadAttribution,
    ValuationPrediction,
    YieldInterval,
)


def _compute_liquidity_premium(
    days_since_last_trade: float,
    rating_rank: int,
    issue_size_cr: float,
) -> float:
    """Compute non-negative structural illiquidity yield premium."""
    stale_component = 0.0005 * math.log1p(max(0.0, days_since_last_trade)) * (1.0 + 0.06 * rating_rank)
    size_component = 0.0010 * max(0.0, math.log(500.0 / max(issue_size_cr, 1.0)))
    return stale_component + size_component


class IlliquidBondValuationEngine:
    """Unified inference engine combining NSS curve, matrix, CQR bounds, and exact bond math."""

    def __init__(
        self,
        curves_by_date: dict[date, SovereignCurve],
        spread_matrix: CreditSpreadMatrix,
        comparable_index: ComparableIndex,
        calibrator: MondrianConformalCalibrator,
    ) -> None:
        self.curves_by_date = curves_by_date
        self.spread_matrix = spread_matrix
        self.comparable_index = comparable_index
        self.calibrator = calibrator

    def valuate_batch(
        self,
        requests: Sequence[ValuationRequest],
        confidence_levels: tuple[float, ...] | None = None,
    ) -> list[ValuationPrediction]:
        """Valuate a batch of illiquid bonds with calibrated yield/price bands and attribution."""
        if not requests:
            return []

        req_levels = (
            tuple(sorted(confidence_levels))
            if confidence_levels is not None
            else tuple(sorted({lvl for r in requests for lvl in r.confidence_levels}))
        )
        if not req_levels:
            req_levels = self.calibrator.confidence_levels

        features = build_feature_matrix(
            requests=requests,
            curves_by_date=self.curves_by_date,
            spread_matrix=self.spread_matrix,
            comparable_index=self.comparable_index,
            exclude_self=False,
        )
        bounds = self.calibrator.predict_calibrated(
            features=features,
            requests=requests,
            confidence_levels=req_levels,
        )

        rf = features["rf_yield"].to_numpy(dtype=np.float64)
        mat = features["matrix_spread"].to_numpy(dtype=np.float64)
        base_yield = rf + mat

        # Floor yield cleanly above risk-free + 2 bps and valid compounding bound
        min_yield = np.maximum(rf + 0.0002, 0.0005)
        max_yield = 0.60
        point_y = np.clip(base_yield + bounds.point_residual, min_yield, max_yield)

        bonds = [r.bond for r in requests]
        settle_dates = [r.as_of_date for r in requests]
        cf_table = BatchCashFlowTable.from_bonds(bonds, settle_dates)

        point_metrics = batch_price_from_yields(cf_table, point_y)

        y_low_map: dict[float, np.ndarray] = {}
        y_high_map: dict[float, np.ndarray] = {}
        p_low_map: dict[float, np.ndarray] = {}
        p_high_map: dict[float, np.ndarray] = {}

        for lvl in req_levels:
            raw_y_lo = base_yield + bounds.lower_residuals[lvl]
            raw_y_hi = base_yield + bounds.upper_residuals[lvl]
            target_width = np.maximum(0.0, raw_y_hi - raw_y_lo)

            y_lo = np.clip(raw_y_lo, min_yield, point_y)
            # If lower bound hits sovereign floor, preserve calibrated width on the upside
            y_hi = np.clip(np.maximum(raw_y_hi, y_lo + target_width), point_y, max_yield)
            # Enforce strict non-inversion even after clipping
            y_lo = np.minimum(y_lo, point_y)
            y_hi = np.maximum(y_hi, point_y)

            # Higher yield => lower bond price; lower yield => higher bond price
            pr_at_hi_y = batch_price_from_yields(cf_table, y_hi)["clean_price"]
            pr_at_lo_y = batch_price_from_yields(cf_table, y_lo)["clean_price"]

            p_lo = np.maximum(1e-4, np.minimum(pr_at_hi_y, point_metrics["clean_price"]))
            p_hi = np.maximum(p_lo, np.maximum(pr_at_lo_y, point_metrics["clean_price"]))

            y_low_map[lvl] = y_lo
            y_high_map[lvl] = y_hi
            p_low_map[lvl] = p_lo
            p_high_map[lvl] = p_hi

        predictions: list[ValuationPrediction] = []
        for i, req in enumerate(requests):
            total_y = float(point_y[i])
            rf_i = float(rf[i])
            mat_i = float(mat[i])
            illiq_i = _compute_liquidity_premium(
                req.days_since_last_trade,
                req.bond.rating.numeric_rank(),
                req.bond.issue_size_cr,
            )
            ml_res_i = total_y - rf_i - mat_i - illiq_i

            attribution = SpreadAttribution(
                risk_free_yield=rf_i,
                matrix_spread=mat_i,
                ml_residual_spread=ml_res_i,
                illiquidity_premium=illiq_i,
                total_yield=total_y,
            )

            req_lvls_i = (
                tuple(sorted(confidence_levels))
                if confidence_levels is not None
                else tuple(sorted(req.confidence_levels))
            )
            intervals_i: dict[float, YieldInterval] = {}
            for lvl in req_lvls_i:
                ylo = float(y_low_map[lvl][i])
                yhi = float(y_high_map[lvl][i])
                plo = float(p_low_map[lvl][i])
                phi = float(p_high_map[lvl][i])
                intervals_i[lvl] = YieldInterval(
                    confidence_level=lvl,
                    yield_low=ylo,
                    yield_high=yhi,
                    price_low=plo,
                    price_high=phi,
                    width_bps=max(0.0, (yhi - ylo) * 10_000.0),
                )

            predictions.append(
                ValuationPrediction(
                    isin=req.bond.isin,
                    as_of_date=req.as_of_date,
                    point_yield=total_y,
                    point_clean_price=float(point_metrics["clean_price"][i]),
                    point_dirty_price=float(point_metrics["dirty_price"][i]),
                    accrued_interest=float(point_metrics["accrued_interest"][i]),
                    modified_duration=float(point_metrics["modified_duration"][i]),
                    convexity=float(point_metrics["convexity"][i]),
                    dv01=float(point_metrics["dv01"][i]),
                    liquidity_tier=LiquidityTier.from_staleness(req.days_since_last_trade),
                    ood_distance=float(bounds.ood_distance[i]),
                    staleness_multiplier=float(bounds.staleness_multiplier[i]),
                    attribution=attribution,
                    intervals=intervals_i,
                )
            )

        return predictions

    def valuate_one(
        self,
        request: ValuationRequest,
        confidence_levels: tuple[float, ...] | None = None,
    ) -> ValuationPrediction:
        """Valuate a single illiquid bond request."""
        return self.valuate_batch([request], confidence_levels=confidence_levels)[0]
