"""Mondrian Conformalized Quantile Regression (CQR) with epistemic OOD/staleness scaling."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.calibration.quantile_model import QuantileSpreadModel
from src.schemas.enums import LiquidityTier
from src.schemas.instruments import ValuationRequest


def compute_epistemic_multiplier(
    days_since_last_trade: np.ndarray,
    ood_distance: np.ndarray,
    gamma_stale: float = 0.045,
    gamma_ood: float = 0.20,
) -> np.ndarray:
    """Compute strictly >= 1.0 epistemic uncertainty multiplier from staleness and OOD."""
    stale = np.maximum(np.asarray(days_since_last_trade, dtype=np.float64), 0.0)
    ood = np.maximum(np.asarray(ood_distance, dtype=np.float64), 0.0)
    return 1.0 + gamma_stale * np.log1p(stale) + gamma_ood * np.maximum(0.0, ood - 1.25)


def stratum_key(rating_tier: str, liq_tier: LiquidityTier) -> str:
    """Canonical Mondrian stratum identifier."""
    return f"{rating_tier}_{liq_tier.value}"


def _conformal_quantile(scores: np.ndarray, confidence_level: float) -> float:
    """Exact finite-sample split conformal quantile at ceil((n+1)*c)/n."""
    n = len(scores)
    if n == 0:
        return 1.0
    q_level = min(1.0, math.ceil((n + 1) * confidence_level) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def _interpolate_quantile_column(
    q_levels: tuple[float, ...],
    q_matrix: np.ndarray,
    target_q: float,
) -> np.ndarray:
    """Extract or linearly interpolate a quantile column from sorted quantile predictions."""
    if target_q in q_levels:
        return q_matrix[:, q_levels.index(target_q)]
    q_arr = np.asarray(q_levels, dtype=np.float64)
    idx_hi = int(np.searchsorted(q_arr, target_q, side="right"))
    if idx_hi <= 0:
        return q_matrix[:, 0]
    if idx_hi >= len(q_arr):
        return q_matrix[:, -1]
    idx_lo = idx_hi - 1
    w = (target_q - q_arr[idx_lo]) / max(q_arr[idx_hi] - q_arr[idx_lo], 1e-12)
    return (1.0 - w) * q_matrix[:, idx_lo] + w * q_matrix[:, idx_hi]


@dataclass(frozen=True, slots=True)
class CalibratedResidualBounds:
    """Calibrated spread-residual point estimate and multi-level bounds."""

    point_residual: np.ndarray
    lower_residuals: dict[float, np.ndarray]
    upper_residuals: dict[float, np.ndarray]
    staleness_multiplier: np.ndarray
    ood_distance: np.ndarray


class MondrianConformalCalibrator:
    """Stratified CQR calibrator guaranteeing finite-sample coverage and nested bands."""

    def __init__(
        self,
        quantile_model: QuantileSpreadModel,
        confidence_levels: tuple[float, ...],
        stratum_scales: dict[tuple[str, float], float],
        rating_scales: dict[tuple[str, float], float],
        global_scales: dict[float, float],
        min_half_width: float = 0.0003,
        gamma_stale: float = 0.045,
        gamma_ood: float = 0.20,
    ) -> None:
        self.quantile_model = quantile_model
        self.confidence_levels = tuple(sorted(confidence_levels))
        self.stratum_scales = stratum_scales
        self.rating_scales = rating_scales
        self.global_scales = global_scales
        self.min_half_width = min_half_width
        self.gamma_stale = gamma_stale
        self.gamma_ood = gamma_ood

    @classmethod
    def fit(
        cls,
        quantile_model: QuantileSpreadModel,
        cal_features: pd.DataFrame,
        cal_residuals: np.ndarray,
        cal_requests: Sequence[ValuationRequest],
        confidence_levels: Sequence[float] = (0.50, 0.90, 0.95),
        min_stratum_samples: int = 25,
        min_half_width: float = 0.0003,
        gamma_stale: float = 0.045,
        gamma_ood: float = 0.20,
    ) -> "MondrianConformalCalibrator":
        """Calibrate normalized asymmetric nonconformity scores per Mondrian stratum."""
        levels = tuple(sorted(float(c) for c in confidence_levels))
        q_mat = quantile_model.predict_quantiles(cal_features)
        q_levels = quantile_model.quantiles
        med = _interpolate_quantile_column(q_levels, q_mat, 0.50)

        staleness = np.array([r.days_since_last_trade for r in cal_requests], dtype=np.float64)
        ood = cal_features["ood_distance"].to_numpy(dtype=np.float64)
        epistemic = compute_epistemic_multiplier(
            staleness, ood, gamma_stale=gamma_stale, gamma_ood=gamma_ood
        )

        rating_tiers = [r.bond.rating.coarse_tier() for r in cal_requests]
        liq_tiers = [LiquidityTier.from_staleness(r.days_since_last_trade) for r in cal_requests]
        strata = np.array([stratum_key(rt, lt) for rt, lt in zip(rating_tiers, liq_tiers, strict=True)])
        rt_arr = np.array(rating_tiers)

        y = np.asarray(cal_residuals, dtype=np.float64)
        global_scales: dict[float, float] = {}
        rating_scales: dict[tuple[str, float], float] = {}
        stratum_scales: dict[tuple[str, float], float] = {}

        unique_ratings = sorted(set(rating_tiers))
        liq_order = (LiquidityTier.LIQUID, LiquidityTier.THIN, LiquidityTier.DARK)

        for lvl in levels:
            alpha = 1.0 - lvl
            q_lo = _interpolate_quantile_column(q_levels, q_mat, alpha / 2.0)
            q_hi = _interpolate_quantile_column(q_levels, q_mat, 1.0 - alpha / 2.0)
            base_width = np.maximum(2.0 * min_half_width, q_hi - q_lo)
            asym = np.clip((med - q_lo) / np.maximum(q_hi - q_lo, 1e-6), 0.25, 0.75)
            sig_lo = asym * base_width * epistemic
            sig_hi = (1.0 - asym) * base_width * epistemic

            scores = np.maximum((med - y) / sig_lo, (y - med) / sig_hi)
            g_scale = max(0.05, _conformal_quantile(scores, lvl))
            global_scales[lvl] = g_scale

            for rt in unique_ratings:
                r_mask = rt_arr == rt
                r_scale = (
                    max(0.05, _conformal_quantile(scores[r_mask], lvl))
                    if int(np.sum(r_mask)) >= min_stratum_samples
                    else g_scale
                )
                rating_scales[(rt, lvl)] = r_scale

                prev_liq_scale = 0.0
                for lt in liq_order:
                    s_key = stratum_key(rt, lt)
                    s_mask = strata == s_key
                    if int(np.sum(s_mask)) >= min_stratum_samples:
                        raw_s = max(0.05, _conformal_quantile(scores[s_mask], lvl))
                    else:
                        raw_s = r_scale
                    # Conservative monotonic non-decreasing enforcement across LIQUID -> THIN -> DARK
                    mono_s = max(raw_s, prev_liq_scale)
                    stratum_scales[(s_key, lvl)] = mono_s
                    prev_liq_scale = mono_s

        # Enforce nested conformal scales across ascending confidence levels (50% <= 90% <= 95%)
        for idx in range(1, len(levels)):
            lo_lvl, hi_lvl = levels[idx - 1], levels[idx]
            global_scales[hi_lvl] = max(global_scales[hi_lvl], global_scales[lo_lvl])
            for rt in unique_ratings:
                rating_scales[(rt, hi_lvl)] = max(
                    rating_scales[(rt, hi_lvl)], rating_scales[(rt, lo_lvl)]
                )
                for lt in liq_order:
                    sk = stratum_key(rt, lt)
                    stratum_scales[(sk, hi_lvl)] = max(
                        stratum_scales[(sk, hi_lvl)], stratum_scales[(sk, lo_lvl)]
                    )

        return cls(
            quantile_model=quantile_model,
            confidence_levels=levels,
            stratum_scales=stratum_scales,
            rating_scales=rating_scales,
            global_scales=global_scales,
            min_half_width=min_half_width,
            gamma_stale=gamma_stale,
            gamma_ood=gamma_ood,
        )

    def _lookup_scale(self, rt: str, lt: LiquidityTier, lvl: float) -> float:
        sk = stratum_key(rt, lt)
        if (sk, lvl) in self.stratum_scales:
            return self.stratum_scales[(sk, lvl)]
        if (rt, lvl) in self.rating_scales:
            return self.rating_scales[(rt, lvl)]
        return self.global_scales[lvl]

    def predict_calibrated(
        self,
        features: pd.DataFrame,
        requests: Sequence[ValuationRequest],
        confidence_levels: Sequence[float] | None = None,
    ) -> CalibratedResidualBounds:
        """Predict point spread residuals and calibrated multi-level conformal bounds."""
        req_levels = (
            tuple(sorted(float(c) for c in confidence_levels))
            if confidence_levels is not None
            else self.confidence_levels
        )
        q_mat = self.quantile_model.predict_quantiles(features)
        q_levels = self.quantile_model.quantiles
        med = _interpolate_quantile_column(q_levels, q_mat, 0.50)

        staleness = np.array([r.days_since_last_trade for r in requests], dtype=np.float64)
        ood = features["ood_distance"].to_numpy(dtype=np.float64)
        epistemic = compute_epistemic_multiplier(
            staleness, ood, gamma_stale=self.gamma_stale, gamma_ood=self.gamma_ood
        )

        lower_residuals: dict[float, np.ndarray] = {}
        upper_residuals: dict[float, np.ndarray] = {}

        # Interpolate calibrated scale if an arbitrary confidence level is requested
        cal_lvl_arr = np.array(self.confidence_levels, dtype=np.float64)

        for lvl in req_levels:
            alpha = 1.0 - lvl
            q_lo = _interpolate_quantile_column(q_levels, q_mat, alpha / 2.0)
            q_hi = _interpolate_quantile_column(q_levels, q_mat, 1.0 - alpha / 2.0)
            base_width = np.maximum(2.0 * self.min_half_width, q_hi - q_lo)
            asym = np.clip((med - q_lo) / np.maximum(q_hi - q_lo, 1e-6), 0.25, 0.75)
            sig_lo = asym * base_width * epistemic
            sig_hi = (1.0 - asym) * base_width * epistemic

            q_mult = np.empty(len(requests), dtype=np.float64)
            for i, req in enumerate(requests):
                rt = req.bond.rating.coarse_tier()
                lt = LiquidityTier.from_staleness(req.days_since_last_trade)
                if lvl in self.global_scales:
                    q_mult[i] = self._lookup_scale(rt, lt, lvl)
                else:
                    s_vals = [self._lookup_scale(rt, lt, cl) for cl in self.confidence_levels]
                    q_mult[i] = float(np.interp(lvl, cal_lvl_arr, s_vals))

            lower_residuals[lvl] = med - q_mult * sig_lo
            upper_residuals[lvl] = med + q_mult * sig_hi

        # Guarantee nested interval inclusion across ascending confidence levels
        for idx in range(1, len(req_levels)):
            lo_lvl, hi_lvl = req_levels[idx - 1], req_levels[idx]
            lower_residuals[hi_lvl] = np.minimum(lower_residuals[hi_lvl], lower_residuals[lo_lvl])
            upper_residuals[hi_lvl] = np.maximum(upper_residuals[hi_lvl], upper_residuals[lo_lvl])

        return CalibratedResidualBounds(
            point_residual=med,
            lower_residuals=lower_residuals,
            upper_residuals=upper_residuals,
            staleness_multiplier=epistemic,
            ood_distance=ood,
        )
