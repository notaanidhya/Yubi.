"""End-to-end one-command execution pipeline and benchmark reporter."""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from src.calibration import (
    DEFAULT_QUANTILES,
    IlliquidBondValuationEngine,
    MondrianConformalCalibrator,
    QuantileSpreadModel,
)
from src.core import SovereignCurve
from src.features import (
    ComparableIndex,
    CreditSpreadMatrix,
    SpreadObservation,
    build_feature_matrix,
    records_to_requests_and_targets,
)
from src.pipeline.benchmarks import (
    HomoscedasticRidgeBaseline,
    comparison_to_dict,
    compute_stratum_breakdown,
    evaluate_engine_predictions,
    evaluate_uncalibrated_quantile_baseline,
    profile_engine_latency,
)
from src.schemas import load_bonds, load_sovereign_quotes, load_valuation_requests
from src.simulator import generate_market_dataset


def train_and_evaluate_pipeline(
    seed: int = 2026,
    output_dir: str | Path = "outputs",
    external_data_dir: str | Path | None = None,
    run_benchmark: bool = True,
) -> dict:
    """Execute full curve fitting, residual modeling, Mondrian CQR, and benchmarking."""
    t_start = time.perf_counter()
    ds = generate_market_dataset(seed=seed)

    curves_by_date: dict[date, SovereignCurve] = {
        dt: SovereignCurve.fit(quotes) for dt, quotes in ds.sovereign_quotes.items()
    }
    train_obs = [
        SpreadObservation(
            rating=r.bond.rating,
            sector=r.bond.sector,
            seniority=r.bond.seniority,
            tenor_years=max(0.05, (r.bond.maturity_date - r.as_of_date).days / 365.25),
            spread=r.observed_yield
            - float(
                curves_by_date[r.as_of_date].yield_at(
                    max(0.05, (r.bond.maturity_date - r.as_of_date).days / 365.25)
                )
            ),
            weight=1.0 / (1.0 + 0.05 * r.days_since_last_trade),
        )
        for r in ds.train_records
    ]
    spread_matrix = CreditSpreadMatrix.fit(train_obs)

    train_reqs, _, train_res = records_to_requests_and_targets(ds.train_records, curves_by_date, spread_matrix)
    cal_reqs, _, cal_res = records_to_requests_and_targets(ds.calibration_records, curves_by_date, spread_matrix)
    test_reqs, test_y, _ = records_to_requests_and_targets(ds.test_records, curves_by_date, spread_matrix)
    stress_reqs, stress_y, _ = records_to_requests_and_targets(ds.stress_records, curves_by_date, spread_matrix)

    comp_idx = ComparableIndex.fit(train_reqs, train_res)
    x_train = build_feature_matrix(train_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=True)
    x_cal = build_feature_matrix(cal_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)
    x_test = build_feature_matrix(test_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)
    x_stress = build_feature_matrix(stress_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)

    q_model = QuantileSpreadModel.fit(x_train, train_res, quantiles=DEFAULT_QUANTILES, seed=seed)
    calibrator = MondrianConformalCalibrator.fit(
        quantile_model=q_model,
        cal_features=x_cal,
        cal_residuals=cal_res,
        cal_requests=cal_reqs,
        confidence_levels=(0.50, 0.90, 0.95),
    )
    engine = IlliquidBondValuationEngine(
        curves_by_date=curves_by_date,
        spread_matrix=spread_matrix,
        comparable_index=comp_idx,
        calibrator=calibrator,
    )

    test_preds = engine.valuate_batch(test_reqs)
    stress_preds = engine.valuate_batch(stress_reqs)

    # Evaluate baselines on held-out test set
    ridge_baseline = HomoscedasticRidgeBaseline.fit(x_train, train_res, x_cal, cal_res)
    test_base_y = (x_test["rf_yield"] + x_test["matrix_spread"]).to_numpy(dtype=np.float64)
    stress_base_y = (x_stress["rf_yield"] + x_stress["matrix_spread"]).to_numpy(dtype=np.float64)

    rows = [
        ridge_baseline.evaluate(x_test, test_base_y, test_y, name="Homoscedastic Ridge (Test)"),
        evaluate_uncalibrated_quantile_baseline(q_model, x_test, test_base_y, test_y, name="Uncalibrated LGBM (Test)"),
        evaluate_engine_predictions(test_preds, ds.test_records, model_name="Mondrian CQR + OOD (Test)"),
        ridge_baseline.evaluate(x_stress, stress_base_y, stress_y, name="Homoscedastic Ridge (Crisis)"),
        evaluate_engine_predictions(stress_preds, ds.stress_records, model_name="Mondrian CQR + OOD (Crisis)"),
    ]
    strata = compute_stratum_breakdown(test_preds, ds.test_records, confidence_level=0.90)

    latency = profile_engine_latency(engine, test_reqs, n_single_runs=80 if run_benchmark else 20)
    total_runtime = time.perf_counter() - t_start
    report = comparison_to_dict(rows=rows, strata=strata, latency=latency, total_runtime_sec=total_runtime)
    report["dataset_stats"] = {
        "total_records": ds.total_records,
        "train": len(ds.train_records),
        "calibration": len(ds.calibration_records),
        "test": len(ds.test_records),
        "stress": len(ds.stress_records),
    }

    # Optional external dataset scoring mode for automated evaluation harnesses
    if external_data_dir is not None:
        ext_dir = Path(external_data_dir)
        ext_bonds = load_bonds(_find_file(ext_dir, "bonds"))
        ext_quotes = load_sovereign_quotes(_find_file(ext_dir, "quotes"))
        quotes_by_dt: dict[date, list] = {}
        for q in ext_quotes:
            quotes_by_dt.setdefault(q.as_of_date, []).append(q)
        for dt, qs in quotes_by_dt.items():
            if len(qs) >= 4:
                engine.curves_by_date[dt] = SovereignCurve.fit(qs)
        ext_reqs = load_valuation_requests(_find_file(ext_dir, "requests"), {b.isin: b for b in ext_bonds})
        ext_preds = engine.valuate_batch(ext_reqs)
        report["external_predictions_count"] = len(ext_preds)
        out_ext = Path(output_dir) / "external_predictions.json"
        out_ext.parent.mkdir(parents=True, exist_ok=True)
        out_ext.write_text(json.dumps([p.model_dump(mode="json") for p in ext_preds], indent=2), encoding="utf-8")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_path / "benchmark_summary.md").write_text(_render_markdown_summary(report), encoding="utf-8")

    return report


def _find_file(directory: Path, stem: str) -> Path:
    for ext in (".parquet", ".csv", ".json", ".jsonl"):
        candidate = directory / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing external file '{stem}.(parquet|csv|json|jsonl)' in {directory}")


def _render_markdown_summary(report: dict) -> str:
    lines = [
        "# Benchmark Summary — Illiquid Asset Valuation & Uncertainty Calibration",
        "",
        f"- **Total End-to-End Runtime:** `{report['total_runtime_sec']}s`",
        f"- **Dataset Size:** `{report['dataset_stats']['total_records']}` records",
        f"- **Single-Bond Latency (`p50 / p95 / p99`):** `{report['latency_benchmark']['single_p50_ms']} ms / {report['latency_benchmark']['single_p95_ms']} ms / {report['latency_benchmark']['single_p99_ms']} ms`",
        f"- **Batch Throughput:** `{report['latency_benchmark']['batch_throughput_per_sec']} bonds/sec`",
        "",
        "## Model Comparison",
        "| Model | MAE (bps) | Cov 50% | Cov 90% | Cov 95% | MPIW 90 (bps) | Winkler 90 (bps) | ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["model_comparison"]:
        lines.append(
            f"| {r['model_name']} | {r['mae_bps']} | {r['cov_50']:.1%} | {r['cov_90']:.1%} | {r['cov_95']:.1%} | {r['mpiw_90_bps']} | {r['winkler_90_bps']} | {r['ece']:.4f} |"
        )
    lines.extend([
        "",
        "## Stratum Calibration Breakdown (90% Nominal)",
        "| Stratum | Count | Empirical Cov | Mean Width (bps) | Winkler 90 (bps) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for s in report["stratum_breakdown_90"]:
        lines.append(
            f"| {s['stratum']} | {s['sample_count']} | {s['empirical_coverage']:.1%} | {s['mean_width_bps']} | {s['winkler_score_bps']} |"
        )
    return "\n".join(lines) + "\n"


def _print_console_report(report: dict) -> None:
    console = Console()
    table = Table(title="Yubi PS2 — Valuation & Calibration Benchmark")
    table.add_column("Model", style="bold cyan")
    table.add_column("MAE (bps)", justify="right")
    table.add_column("Cov 50%", justify="right")
    table.add_column("Cov 90%", justify="right")
    table.add_column("Cov 95%", justify="right")
    table.add_column("MPIW90 (bps)", justify="right")
    table.add_column("Winkler90", justify="right")
    table.add_column("ECE", justify="right")

    for r in report["model_comparison"]:
        table.add_row(
            r["model_name"],
            f"{r['mae_bps']:.2f}",
            f"{r['cov_50']:.1%}",
            f"{r['cov_90']:.1%}",
            f"{r['cov_95']:.1%}",
            f"{r['mpiw_90_bps']:.2f}",
            f"{r['winkler_90_bps']:.2f}",
            f"{r['ece']:.4f}",
        )
    console.print(table)

    lat = report["latency_benchmark"]
    console.print(
        f"[green]Runtime:[/green] {report['total_runtime_sec']}s | "
        f"[green]Single p50/p99:[/green] {lat['single_p50_ms']}ms / {lat['single_p99_ms']}ms | "
        f"[green]Batch Throughput:[/green] {lat['batch_throughput_per_sec']} bonds/sec"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Illiquid Bond Valuation & Mondrian CQR Pipeline")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    report = train_and_evaluate_pipeline(
        seed=args.seed,
        output_dir=args.output_dir,
        external_data_dir=args.data_dir,
        run_benchmark=args.benchmark or True,
    )
    _print_console_report(report)


if __name__ == "__main__":
    main()
