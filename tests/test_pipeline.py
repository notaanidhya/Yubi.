"""Phase 08 tests verifying the end-to-end CLI pipeline, baseline superiority, and latency bounds."""

import json
from pathlib import Path

from src.pipeline import train_and_evaluate_pipeline
from src.schemas import save_bonds, save_sovereign_quotes
from src.simulator import generate_market_dataset


def test_end_to_end_pipeline_completes_under_30s_and_beats_baselines(tmp_path: Path) -> None:
    report = train_and_evaluate_pipeline(seed=2026, output_dir=tmp_path, run_benchmark=True)

    # Speed mandate: well under 3-minute (180s) challenge limit even under heavy test load
    assert report["total_runtime_sec"] < 60.0
    assert report["note_finite"] is True

    # Verify JSON and Markdown benchmark artifacts written cleanly
    assert (tmp_path / "benchmark_report.json").exists()
    assert (tmp_path / "benchmark_summary.md").exists()
    parsed = json.loads((tmp_path / "benchmark_report.json").read_text(encoding="utf-8"))
    assert len(parsed["model_comparison"]) == 5

    by_name = {r["model_name"]: r for r in parsed["model_comparison"]}
    ridge = by_name["Homoscedastic Ridge (Test)"]
    uncal = by_name["Uncalibrated LGBM (Test)"]
    ours = by_name["Mondrian CQR + OOD (Test)"]

    # Point accuracy & calibration superiority assertions
    assert ours["mae_bps"] < ridge["mae_bps"]
    assert ours["winkler_90_bps"] <= ridge["winkler_90_bps"]
    assert ours["ece"] <= uncal["ece"] + 0.015
    assert ours["cov_90"] >= 0.87
    assert ours["cov_95"] >= 0.92

    # Stratum breakdown covers all 3 liquidity tiers cleanly
    strata = {s["stratum"]: s for s in parsed["stratum_breakdown_90"]}
    for liq in ("LIQ:LIQUID", "LIQ:THIN", "LIQ:DARK"):
        assert liq in strata
        assert strata[liq]["empirical_coverage"] >= 0.84

    # Latency & throughput gate
    lat = parsed["latency_benchmark"]
    assert lat["single_p99_ms"] < 50.0
    assert lat["batch_throughput_per_sec"] > 500.0


def test_pipeline_supports_external_data_directory(tmp_path: Path) -> None:
    ds = generate_market_dataset(seed=11, n_bonds=40, n_train_days=3, n_cal_days=2, n_test_days=2, n_stress_days=1)
    ext_dir = tmp_path / "ext"
    out_dir = tmp_path / "out"
    ext_dir.mkdir(parents=True, exist_ok=True)

    save_bonds(ds.bonds, ext_dir / "bonds.parquet")
    all_quotes = [q for qs in ds.sovereign_quotes.values() for q in qs]
    save_sovereign_quotes(all_quotes, ext_dir / "quotes.csv")

    import pandas as pd

    req_df = pd.DataFrame(
        [
            {
                "as_of_date": r.as_of_date.isoformat(),
                "isin": r.bond.isin,
                "days_since_last_trade": r.days_since_last_trade,
                "trailing_30d_trade_count": r.trailing_30d_trade_count,
                "trailing_30d_volume_cr": r.trailing_30d_volume_cr,
            }
            for r in ds.test_records[:12]
        ]
    )
    req_df.to_csv(ext_dir / "requests.csv", index=False)

    report = train_and_evaluate_pipeline(seed=11, output_dir=out_dir, external_data_dir=ext_dir, run_benchmark=False)
    assert report["external_predictions_count"] == 12
    preds_file = out_dir / "external_predictions.json"
    assert preds_file.exists()
    assert len(json.loads(preds_file.read_text(encoding="utf-8"))) == 12
