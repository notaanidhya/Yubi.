"""Mahalanobis comparable bond lookup and domain/liquidity feature engineering."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.core.curve import SovereignCurve
from src.features.matrix import CreditSpreadMatrix
from src.schemas.enums import Sector, Seniority
from src.schemas.instruments import ValuationRequest
from src.simulator.market_gen import MarketSnapshotRecord

SECTOR_TO_ID: dict[Sector, int] = {sec: i for i, sec in enumerate(Sector)}
SENIORITY_TO_ID: dict[Seniority, int] = {sen: i for i, sen in enumerate(Seniority)}

FEATURE_COLUMNS: tuple[str, ...] = (
    "rf_yield",
    "matrix_spread",
    "rating_rank",
    "tenor_years",
    "coupon_rate",
    "log_issue_size",
    "issuer_leverage",
    "interest_coverage",
    "is_callable",
    "is_putable",
    "is_listed",
    "sector_id",
    "seniority_id",
    "log_staleness",
    "trailing_30d_trade_count",
    "log_trailing_volume",
    "last_spread_over_rf",
    "has_recent_quote",
    "comp_residual_mean",
    "comp_residual_std",
    "ood_distance",
)


def _raw_embedding(req: ValuationRequest) -> np.ndarray:
    """Extract 5D structural embedding for Mahalanobis comparable lookup."""
    tenor = max(0.05, (req.bond.maturity_date - req.as_of_date).days / 365.25)
    return np.array(
        [
            float(req.bond.rating.numeric_rank()),
            tenor,
            math.log1p(req.bond.issue_size_cr),
            req.bond.issuer_leverage,
            req.bond.interest_coverage,
        ],
        dtype=np.float64,
    )


@dataclass
class ComparableStats:
    """Local comparable residual statistics and normalized Mahalanobis OOD distance."""

    comp_residual_mean: np.ndarray
    comp_residual_std: np.ndarray
    ood_distance: np.ndarray


class ComparableIndex:
    """Whitened k-NN comparable index using regularized Mahalanobis distance."""

    def __init__(
        self,
        whitening_matrix: np.ndarray,
        mean_vec: np.ndarray,
        tree: cKDTree,
        residuals: np.ndarray,
        median_knn_dist: float,
    ) -> None:
        self.whitening_matrix = whitening_matrix
        self.mean_vec = mean_vec
        self.tree = tree
        self.residuals = residuals
        self.median_knn_dist = max(median_knn_dist, 1e-6)

    @classmethod
    def fit(
        cls,
        requests: Sequence[ValuationRequest],
        residuals: np.ndarray,
        k_ref: int = 8,
    ) -> "ComparableIndex":
        """Fit regularized inverse-covariance whitening and cKDTree on reference trades."""
        if len(requests) < 10:
            raise ValueError("At least 10 reference trades required to fit ComparableIndex")

        emb = np.vstack([_raw_embedding(r) for r in requests])
        mean_vec = emb.mean(axis=0)
        centered = emb - mean_vec
        cov = np.cov(centered, rowvar=False) + 0.05 * np.eye(emb.shape[1])
        # Symmetric inverse square root via eigendecomposition for exact Mahalanobis whitening
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-6)
        whitening = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        whitened = centered @ whitening.T
        tree = cKDTree(whitened)
        k_query = min(k_ref + 1, len(requests))
        dists, _ = tree.query(whitened, k=k_query)
        # Skip self (index 0) to get true in-sample neighbor distance scale
        ref_dists = dists[:, 1:] if k_query > 1 else dists
        median_dist = float(np.median(ref_dists[:, -1]))
        return cls(
            whitening_matrix=whitening,
            mean_vec=mean_vec,
            tree=tree,
            residuals=np.asarray(residuals, dtype=np.float64),
            median_knn_dist=median_dist,
        )

    def query_batch(
        self,
        requests: Sequence[ValuationRequest],
        k: int = 8,
        exclude_self: bool = False,
    ) -> ComparableStats:
        """Return comparable residual mean/std and normalized OOD score for each query."""
        emb = np.vstack([_raw_embedding(r) for r in requests])
        whitened = (emb - self.mean_vec) @ self.whitening_matrix.T
        k_eff = min(k + (1 if exclude_self else 0), len(self.residuals))
        dists, idxs = self.tree.query(whitened, k=k_eff)

        if k_eff == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        if exclude_self and k_eff > 1:
            dists = dists[:, 1:]
            idxs = idxs[:, 1:]

        weights = np.exp(-0.5 * (dists ** 2)) + 1e-6
        weights /= weights.sum(axis=1, keepdims=True)
        nbr_res = self.residuals[idxs]

        comp_mean = (weights * nbr_res).sum(axis=1)
        comp_var = (weights * ((nbr_res - comp_mean[:, None]) ** 2)).sum(axis=1)
        comp_std = np.sqrt(np.maximum(comp_var, 1e-10))
        ood_dist = dists[:, -1] / self.median_knn_dist

        return ComparableStats(
            comp_residual_mean=comp_mean,
            comp_residual_std=comp_std,
            ood_distance=ood_dist,
        )


def build_feature_matrix(
    requests: Sequence[ValuationRequest],
    curves_by_date: dict[date, SovereignCurve],
    spread_matrix: CreditSpreadMatrix,
    comparable_index: ComparableIndex | None = None,
    exclude_self: bool = False,
) -> pd.DataFrame:
    """Build leak-free tabular feature DataFrame aligned with FEATURE_COLUMNS."""
    n = len(requests)
    if n == 0:
        return pd.DataFrame(columns=list(FEATURE_COLUMNS))

    # Fallback curve if a query date isn't directly in curves_by_date (pick latest prior or first)
    sorted_dates = sorted(curves_by_date.keys())
    if not sorted_dates:
        raise ValueError("curves_by_date must not be empty")

    def get_curve(dt: date) -> SovereignCurve:
        if dt in curves_by_date:
            return curves_by_date[dt]
        prior = [d for d in sorted_dates if d <= dt]
        return curves_by_date[prior[-1] if prior else sorted_dates[0]]

    rf_arr = np.empty(n, dtype=np.float64)
    mat_arr = np.empty(n, dtype=np.float64)
    rating_arr = np.empty(n, dtype=np.float64)
    tenor_arr = np.empty(n, dtype=np.float64)
    coupon_arr = np.empty(n, dtype=np.float64)
    log_size_arr = np.empty(n, dtype=np.float64)
    lev_arr = np.empty(n, dtype=np.float64)
    cov_arr = np.empty(n, dtype=np.float64)
    call_arr = np.empty(n, dtype=np.float64)
    put_arr = np.empty(n, dtype=np.float64)
    listed_arr = np.empty(n, dtype=np.float64)
    sec_arr = np.empty(n, dtype=np.float64)
    sen_arr = np.empty(n, dtype=np.float64)
    log_stale_arr = np.empty(n, dtype=np.float64)
    tcount_arr = np.empty(n, dtype=np.float64)
    log_vol_arr = np.empty(n, dtype=np.float64)
    last_spr_arr = np.empty(n, dtype=np.float64)
    has_q_arr = np.empty(n, dtype=np.float64)

    for i, req in enumerate(requests):
        b = req.bond
        tenor = max(0.05, (b.maturity_date - req.as_of_date).days / 365.25)
        rf = float(get_curve(req.as_of_date).yield_at(tenor))
        mat = spread_matrix.predict_spread(b.rating, b.sector, tenor, b.seniority)

        rf_arr[i] = rf
        mat_arr[i] = mat
        rating_arr[i] = float(b.rating.numeric_rank())
        tenor_arr[i] = tenor
        coupon_arr[i] = b.coupon_rate
        log_size_arr[i] = math.log1p(b.issue_size_cr)
        lev_arr[i] = b.issuer_leverage
        cov_arr[i] = b.interest_coverage
        call_arr[i] = 1.0 if b.is_callable else 0.0
        put_arr[i] = 1.0 if b.is_putable else 0.0
        listed_arr[i] = 1.0 if b.is_listed else 0.0
        sec_arr[i] = float(SECTOR_TO_ID[b.sector])
        sen_arr[i] = float(SENIORITY_TO_ID[b.seniority])
        log_stale_arr[i] = math.log1p(req.days_since_last_trade)
        tcount_arr[i] = float(req.trailing_30d_trade_count)
        log_vol_arr[i] = math.log1p(req.trailing_30d_volume_cr)
        if req.last_observed_yield is not None:
            last_spr_arr[i] = req.last_observed_yield - rf
            has_q_arr[i] = 1.0
        else:
            last_spr_arr[i] = mat
            has_q_arr[i] = 0.0

    if comparable_index is not None:
        comp_stats = comparable_index.query_batch(requests, exclude_self=exclude_self)
        comp_mean = comp_stats.comp_residual_mean
        comp_std = comp_stats.comp_residual_std
        ood_dist = comp_stats.ood_distance
    else:
        comp_mean = np.zeros(n, dtype=np.float64)
        comp_std = np.full(n, 0.0015, dtype=np.float64)
        ood_dist = np.ones(n, dtype=np.float64)

    return pd.DataFrame(
        {
            "rf_yield": rf_arr,
            "matrix_spread": mat_arr,
            "rating_rank": rating_arr,
            "tenor_years": tenor_arr,
            "coupon_rate": coupon_arr,
            "log_issue_size": log_size_arr,
            "issuer_leverage": lev_arr,
            "interest_coverage": cov_arr,
            "is_callable": call_arr,
            "is_putable": put_arr,
            "is_listed": listed_arr,
            "sector_id": sec_arr,
            "seniority_id": sen_arr,
            "log_staleness": log_stale_arr,
            "trailing_30d_trade_count": tcount_arr,
            "log_trailing_volume": log_vol_arr,
            "last_spread_over_rf": last_spr_arr,
            "has_recent_quote": has_q_arr,
            "comp_residual_mean": comp_mean,
            "comp_residual_std": comp_std,
            "ood_distance": ood_dist,
        }
    )


def records_to_requests_and_targets(
    records: Sequence[MarketSnapshotRecord],
    curves_by_date: dict[date, SovereignCurve],
    spread_matrix: CreditSpreadMatrix,
) -> tuple[list[ValuationRequest], np.ndarray, np.ndarray]:
    """Convert labeled snapshot records into requests, observed yields, and residual spreads."""
    requests = [r.to_valuation_request() for r in records]
    sorted_dates = sorted(curves_by_date.keys())
    observed_yields = np.array([r.observed_yield for r in records], dtype=np.float64)
    residuals = np.empty(len(records), dtype=np.float64)

    for i, rec in enumerate(records):
        dt = rec.as_of_date
        if dt in curves_by_date:
            curve = curves_by_date[dt]
        else:
            prior = [d for d in sorted_dates if d <= dt]
            curve = curves_by_date[prior[-1] if prior else sorted_dates[0]]
        tenor = max(0.05, (rec.bond.maturity_date - dt).days / 365.25)
        rf = float(curve.yield_at(tenor))
        mat = spread_matrix.predict_spread(rec.bond.rating, rec.bond.sector, tenor, rec.bond.seniority)
        residuals[i] = rec.observed_yield - rf - mat

    return requests, observed_yields, residuals
