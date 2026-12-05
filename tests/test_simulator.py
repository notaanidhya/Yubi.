"""Phase 04 tests verifying multi-regime bond simulation and external file ingestion."""

import time
from pathlib import Path

import numpy as np
import pytest
from src.schemas import (
    LiquidityTier,
    load_bonds,
    load_sovereign_quotes,
    load_trades,
    load_valuation_requests,
    save_bonds,
    save_sovereign_quotes,
    save_trades,
)
from src.simulator import generate_market_dataset


def test_simulator_determinism_scale_and_liquidity_strata() -> None:
    t0 = time.perf_counter()
    ds1 = generate_market_dataset(seed=2026)
    elapsed = time.perf_counter() - t0
    ds2 = generate_market_dataset(seed=2026)

    # Speed and volume gate: >= 10,000 records cleanly under 10 seconds
    assert ds1.total_records >= 10_000
    assert elapsed < 10.0

    # Strict deterministic seeding
    assert len(ds1.train_records) == len(ds2.train_records)
    assert ds1.test_records[0].observed_yield == ds2.test_records[0].observed_yield
    assert ds1.test_records[0].observed_clean_price == ds2.test_records[0].observed_clean_price

    # Time ordering: train < cal < test < stress
    assert max(r.as_of_date for r in ds1.train_records) < min(r.as_of_date for r in ds1.calibration_records)
    assert max(r.as_of_date for r in ds1.calibration_records) < min(r.as_of_date for r in ds1.test_records)
    assert max(r.as_of_date for r in ds1.test_records) < min(r.as_of_date for r in ds1.stress_records)

    # All three liquidity strata represented across test split
    tiers = {r.liquidity_tier for r in ds1.test_records}
    assert tiers == {LiquidityTier.LIQUID, LiquidityTier.THIN, LiquidityTier.DARK}

    # Stress regime shows genuine spread widening over normal/test
    mean_test_spread = np.mean([r.observed_yield - r.risk_free_yield for r in ds1.test_records])
    mean_stress_spread = np.mean([r.observed_yield - r.risk_free_yield for r in ds1.stress_records])
    assert mean_stress_spread > mean_test_spread + 0.004


def test_external_loader_round_trips_csv_parquet_and_json(tmp_path: Path) -> None:
    ds = generate_market_dataset(seed=7, n_bonds=40, n_train_days=3, n_cal_days=2, n_test_days=2, n_stress_days=1)
    sample_bonds = ds.bonds[:15]
    sample_quotes = next(iter(ds.sovereign_quotes.values()))
    sample_trades = [
        rec.to_trade_observation(trade_id=f"T_{i}", volume_cr=10.0)
        for i, rec in enumerate(ds.test_records[:15])
    ]

    for ext in ("csv", "parquet", "json", "jsonl"):
        b_path = save_bonds(sample_bonds, tmp_path / f"bonds.{ext}")
        q_path = save_sovereign_quotes(sample_quotes, tmp_path / f"quotes.{ext}")
        t_path = save_trades(sample_trades, tmp_path / f"trades.{ext}")

        assert load_bonds(b_path) == sample_bonds
        loaded_q = load_sovereign_quotes(q_path)
        assert len(loaded_q) == len(sample_quotes)
        for q_got, q_exp in zip(loaded_q, sample_quotes, strict=True):
            assert q_got.as_of_date == q_exp.as_of_date
            assert q_got.tenor_years == q_exp.tenor_years
            assert q_got.yield_rate == pytest.approx(q_exp.yield_rate, abs=1e-12)

        loaded_t = load_trades(t_path)
        assert len(loaded_t) == len(sample_trades)
        for t_got, t_exp in zip(loaded_t, sample_trades, strict=True):
            assert t_got.trade_id == t_exp.trade_id
            assert t_got.isin == t_exp.isin
            assert t_got.trade_date == t_exp.trade_date
            assert t_got.clean_price == pytest.approx(t_exp.clean_price, abs=1e-10)
            assert t_got.yield_to_maturity == pytest.approx(t_exp.yield_to_maturity, abs=1e-12)

    # Flat valuation request table join against bond catalog
    catalog = {b.isin: b for b in ds.bonds}
    req_csv = tmp_path / "requests.csv"
    req_rows = [
        {
            "as_of_date": r.as_of_date.isoformat(),
            "isin": r.bond.isin,
            "days_since_last_trade": r.days_since_last_trade,
            "trailing_30d_trade_count": r.trailing_30d_trade_count,
            "trailing_30d_volume_cr": r.trailing_30d_volume_cr,
            "last_observed_yield": r.last_observed_yield,
            "confidence_levels": "0.5,0.9,0.95",
        }
        for r in ds.test_records[:10]
    ]
    import pandas as pd

    pd.DataFrame(req_rows).to_csv(req_csv, index=False)
    loaded_reqs = load_valuation_requests(req_csv, catalog)
    assert len(loaded_reqs) == 10
    assert loaded_reqs[0].bond.isin == ds.test_records[0].bond.isin
    assert loaded_reqs[0].confidence_levels == (0.5, 0.9, 0.95)
