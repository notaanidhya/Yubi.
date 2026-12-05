"""Baseline comparators, statistical calibration metrics, and latency/throughput profiler."""

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge

from src.calibration.attribution import IlliquidBondValuationEngine
from src.calibration.quantile_model import QuantileSpreadModel
from src.schemas.instruments import ValuationRequest
from src.schemas.valuation import CalibrationStratumMetric, ValuationPrediction
from src.simulator.market_gen import MarketSnapshotRecord


@dataclass(frozen=True, slots=True)
class ModelComparisonRow:
    """Aggregate accuracy and uncertainty calibration metrics for one model variant."""

    model_name: str
    mae_bps: float
    rmse_bps: float
    cov_50: float
    cov_90: float
    cov_95: float
    mpiw_90_bps: float
    mpiw_95_bps: float
    winkler_90_bps: float
    winkler_95_bps: float
    pinball_mean_bps: float
    crps_approx_bps: float
    ece: float


@dataclass(frozen=True, slots=True)
class LatencyBenchmark:
    """Single-bond and batch valuation latency/throughput profile."""

    single_p50_ms: float
    single_p95_ms: float
    single_p99_ms: float
    batch_size: int
    batch_elapsed_ms: float
    batch_throughput_per_sec: float


def compute_winkler_score_bps(
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
    confidence_level: float,
) -> float:
    """Compute proper Winkler interval score in bps (lower is sharper + better calibrated)."""
    alpha = max(1.0 - confidence_level, 1e-6)
    width = (y_high - y_low) * 10_000.0
    miss_lo = np.maximum(0.0, y_low - y_true) * 10_000.0
    miss_hi = np.maximum(0.0, y_true - y_high) * 10_000.0
    score = width + (2.0 / alpha) * (miss_lo + miss_hi)
    return float(np.mean(score))


def compute_pinball_loss_bps(y_true: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    """Compute quantile pinball loss in basis points."""
    err = (y_true - q_pred) * 10_000.0
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def _evaluate_intervals_row(
    model_name: str,
    y_true: np.ndarray,
    point_pred: np.ndarray,
    lows: dict[float, np.ndarray],
    highs: dict[float, np.ndarray],
) -> ModelComparisonRow:
    err_bps = (point_pred - y_true) * 10_000.0
    mae_bps = float(np.mean(np.abs(err_bps)))
    rmse_bps = float(np.sqrt(np.mean(err_bps ** 2)))

    covs: dict[float, float] = {}
    mpiws: dict[float, float] = {}
    winklers: dict[float, float] = {}
    pinballs: list[float] = []

    for lvl in (0.50, 0.90, 0.95):
        lo = lows[lvl]
        hi = highs[lvl]
        covs[lvl] = float(np.mean((y_true >= lo) & (y_true <= hi)))
        mpiws[lvl] = float(np.mean((hi - lo) * 10_000.0))
        winklers[lvl] = compute_winkler_score_bps(y_true, lo, hi, lvl)
        alpha = 1.0 - lvl
        pinballs.append(compute_pinball_loss_bps(y_true, lo, alpha / 2.0))
        pinballs.append(compute_pinball_loss_bps(y_true, hi, 1.0 - alpha / 2.0))

    pinballs.append(compute_pinball_loss_bps(y_true, point_pred, 0.50))
    pinball_mean = float(np.mean(pinballs))
    # Approximate CRPS via 2 * average pinball loss across the 7 symmetric quantiles
    crps_approx = 2.0 * pinball_mean
    ece = float(np.mean([abs(covs[lvl] - lvl) for lvl in (0.50, 0.90, 0.95)]))

    return ModelComparisonRow(
        model_name=model_name,
        mae_bps=round(mae_bps, 2),
        rmse_bps=round(rmse_bps, 2),
        cov_50=round(covs[0.50], 4),
        cov_90=round(covs[0.90], 4),
        cov_95=round(covs[0.95], 4),
        mpiw_90_bps=round(mpiws[0.90], 2),
        mpiw_95_bps=round(mpiws[0.95], 2),
        winkler_90_bps=round(winklers[0.90], 2),
        winkler_95_bps=round(winklers[0.95], 2),
        pinball_mean_bps=round(pinball_mean, 2),
        crps_approx_bps=round(crps_approx, 2),
        ece=round(ece, 4),
    )


class HomoscedasticRidgeBaseline:
    """Baseline 1: Ridge residual regression with homoscedastic Gaussian intervals."""

    def __init__(self, model: Ridge, residual_std: float, feature_names: tuple[str, ...]) -> None:
        self.model = model
        self.residual_std = max(residual_std, 1e-4)
        self.feature_names = feature_names

    @classmethod
    def fit(
        cls,
        x_train: pd.DataFrame,
        y_train_res: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal_res: np.ndarray,
    ) -> "HomoscedasticRidgeBaseline":
        names = tuple(str(c) for c in x_train.columns)
        reg = Ridge(alpha=5.0)
        reg.fit(x_train.to_numpy(dtype=np.float64), y_train_res)
        cal_err = y_cal_res - reg.predict(x_cal[list(names)].to_numpy(dtype=np.float64))
        std = float(np.std(cal_err, ddof=1))
        return cls(model=reg, residual_std=std, feature_names=names)

    def evaluate(
        self,
        x_eval: pd.DataFrame,
        base_yield: np.ndarray,
        y_true: np.ndarray,
        name: str = "Homoscedastic Ridge (Baseline)",
    ) -> ModelComparisonRow:
        x_arr = x_eval[list(self.feature_names)].to_numpy(dtype=np.float64)
        point_y = base_yield + self.model.predict(x_arr)
        lows: dict[float, np.ndarray] = {}
        highs: dict[float, np.ndarray] = {}
        for lvl in (0.50, 0.90, 0.95):
            z = float(norm.ppf(1.0 - (1.0 - lvl) / 2.0))
            lows[lvl] = point_y - z * self.residual_std
            highs[lvl] = point_y + z * self.residual_std
        return _evaluate_intervals_row(name, y_true, point_y, lows, highs)


def evaluate_uncalibrated_quantile_baseline(
    q_model: QuantileSpreadModel,
    x_eval: pd.DataFrame,
    base_yield: np.ndarray,
    y_true: np.ndarray,
    name: str = "Uncalibrated LightGBM Quantiles",
) -> ModelComparisonRow:
    """Baseline 2: Raw LightGBM quantile bounds without Mondrian CQR or OOD/staleness scaling."""
    q_dict = q_model.predict_dict(x_eval)
    point_y = base_yield + q_dict[0.50]
    lows = {
        0.50: base_yield + q_dict[0.25],
        0.90: base_yield + q_dict[0.05],
        0.95: base_yield + q_dict[0.025],
    }
    highs = {
        0.50: base_yield + q_dict[0.75],
        0.90: base_yield + q_dict[0.95],
        0.95: base_yield + q_dict[0.975],
    }
    return _evaluate_intervals_row(name, y_true, point_y, lows, highs)


def evaluate_engine_predictions(
    preds: Sequence[ValuationPrediction],
    records: Sequence[MarketSnapshotRecord],
    model_name: str = "Mondrian CQR + Epistemic OOD (Ours)",
) -> ModelComparisonRow:
    """Compute aggregate accuracy and calibration metrics for ValuationPrediction outputs."""
    y_true = np.array([r.observed_yield for r in records], dtype=np.float64)
    point_y = np.array([p.point_yield for p in preds], dtype=np.float64)
    lows = {
        lvl: np.array([p.intervals[lvl].yield_low for p in preds], dtype=np.float64)
        for lvl in (0.50, 0.90, 0.95)
    }
    highs = {
        lvl: np.array([p.intervals[lvl].yield_high for p in preds], dtype=np.float64)
        for lvl in (0.50, 0.90, 0.95)
    }
    return _evaluate_intervals_row(model_name, y_true, point_y, lows, highs)


def compute_stratum_breakdown(
    preds: Sequence[ValuationPrediction],
    records: Sequence[MarketSnapshotRecord],
    confidence_level: float = 0.90,
) -> list[CalibrationStratumMetric]:
    """Compute empirical coverage, width, and Winkler score broken down by liquidity & rating."""
    groups: dict[str, list[tuple[ValuationPrediction, MarketSnapshotRecord]]] = {}
    for p, r in zip(preds, records, strict=True):
        liq_key = f"LIQ:{p.liquidity_tier.value}"
        rat_key = f"RATING:{r.bond.rating.coarse_tier()}"
        groups.setdefault(liq_key, []).append((p, r))
        groups.setdefault(rat_key, []).append((p, r))

    metrics: list[CalibrationStratumMetric] = []
    for key in sorted(groups.keys()):
        pairs = groups[key]
        y_t = np.array([r.observed_yield for _, r in pairs], dtype=np.float64)
        lo = np.array([p.intervals[confidence_level].yield_low for p, _ in pairs], dtype=np.float64)
        hi = np.array([p.intervals[confidence_level].yield_high for p, _ in pairs], dtype=np.float64)
        cov = float(np.mean((y_t >= lo) & (y_t <= hi)))
        width = float(np.mean((hi - lo) * 10_000.0))
        winkler = compute_winkler_score_bps(y_t, lo, hi, confidence_level)
        metrics.append(
            CalibrationStratumMetric(
                stratum=key,
                sample_count=len(pairs),
                nominal_coverage=confidence_level,
                empirical_coverage=round(cov, 4),
                mean_width_bps=round(width, 2),
                winkler_score_bps=round(winkler, 2),
            )
        )
    return metrics


def profile_engine_latency(
    engine: IlliquidBondValuationEngine,
    requests: Sequence[ValuationRequest],
    n_single_runs: int = 80,
) -> LatencyBenchmark:
    """Benchmark single-bond latency percentiles and full batch throughput."""
    if not requests:
        raise ValueError("Need at least 1 request to profile latency")

    # Warm-up pass
    engine.valuate_one(requests[0])

    latencies_ms: list[float] = []
    n_iter = min(n_single_runs, len(requests))
    for i in range(n_iter):
        req = requests[i % len(requests)]
        t0 = time.perf_counter()
        engine.valuate_one(req)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_b0 = time.perf_counter()
    engine.valuate_batch(requests)
    batch_ms = (time.perf_counter() - t_b0) * 1000.0
    throughput = len(requests) / max(batch_ms / 1000.0, 1e-6)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return LatencyBenchmark(
        single_p50_ms=round(float(np.percentile(arr, 50)), 3),
        single_p95_ms=round(float(np.percentile(arr, 95)), 3),
        single_p99_ms=round(float(np.percentile(arr, 99)), 3),
        batch_size=len(requests),
        batch_elapsed_ms=round(batch_ms, 2),
        batch_throughput_per_sec=round(throughput, 1),
    )


def comparison_to_dict(
    rows: Sequence[ModelComparisonRow],
    strata: Sequence[CalibrationStratumMetric],
    latency: LatencyBenchmark,
    total_runtime_sec: float,
) -> dict:
    """Serialize benchmark outputs into a clean JSON-ready dictionary."""
    return {
        "total_runtime_sec": round(total_runtime_sec, 3),
        "model_comparison": [asdict(r) for r in rows],
        "stratum_breakdown_90": [s.model_dump(mode="json") for s in strata],
        "latency_benchmark": asdict(latency),
        "note_finite": all(math.isfinite(r.winkler_90_bps) for r in rows),
    }
