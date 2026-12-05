"""End-to-end execution CLI, baseline comparators, and quantitative benchmarking."""

from typing import Any

from src.pipeline.benchmarks import (
    HomoscedasticRidgeBaseline,
    LatencyBenchmark,
    ModelComparisonRow,
    compute_pinball_loss_bps,
    compute_stratum_breakdown,
    compute_winkler_score_bps,
    evaluate_engine_predictions,
    evaluate_uncalibrated_quantile_baseline,
    profile_engine_latency,
)

__all__ = [
    "HomoscedasticRidgeBaseline",
    "LatencyBenchmark",
    "ModelComparisonRow",
    "compute_pinball_loss_bps",
    "compute_stratum_breakdown",
    "compute_winkler_score_bps",
    "evaluate_engine_predictions",
    "evaluate_uncalibrated_quantile_baseline",
    "profile_engine_latency",
    "train_and_evaluate_pipeline",
]


def __getattr__(name: str) -> Any:
    """Lazy-export CLI runner to avoid runpy double-import warnings on `python -m src.pipeline.run`."""
    if name == "train_and_evaluate_pipeline":
        from src.pipeline.run import train_and_evaluate_pipeline

        return train_and_evaluate_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
