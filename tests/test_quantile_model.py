"""Phase 05 tests verifying Mahalanobis comparables, feature pipeline, and quantile LightGBM."""

import time

import numpy as np
from src.calibration import DEFAULT_QUANTILES, QuantileSpreadModel
from src.core import SovereignCurve
from src.features import (
    FEATURE_COLUMNS,
    ComparableIndex,
    CreditSpreadMatrix,
    SpreadObservation,
    build_feature_matrix,
    records_to_requests_and_targets,
)
from src.simulator import generate_market_dataset


def test_comparable_index_and_quantile_model_beat_matrix_baseline() -> None:
    ds = generate_market_dataset(seed=101, n_bonds=320, n_train_days=30, n_cal_days=10, n_test_days=12, n_stress_days=5)

    curves_by_date = {
        dt: SovereignCurve.fit(quotes)
        for dt, quotes in ds.sovereign_quotes.items()
    }
    train_obs = [
        SpreadObservation(
            rating=r.bond.rating,
            sector=r.bond.sector,
            seniority=r.bond.seniority,
            tenor_years=max(0.05, (r.bond.maturity_date - r.as_of_date).days / 365.25),
            spread=r.observed_yield - float(curves_by_date[r.as_of_date].yield_at(max(0.05, (r.bond.maturity_date - r.as_of_date).days / 365.25))),
            weight=1.0 / (1.0 + 0.05 * r.days_since_last_trade),
        )
        for r in ds.train_records
    ]
    spread_matrix = CreditSpreadMatrix.fit(train_obs)

    train_reqs, train_y, train_res = records_to_requests_and_targets(ds.train_records, curves_by_date, spread_matrix)
    test_reqs, test_y, test_res = records_to_requests_and_targets(ds.test_records, curves_by_date, spread_matrix)

    t0 = time.perf_counter()
    comp_idx = ComparableIndex.fit(train_reqs, train_res)
    x_train = build_feature_matrix(train_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=True)
    x_test = build_feature_matrix(test_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)

    model = QuantileSpreadModel.fit(x_train, train_res, quantiles=DEFAULT_QUANTILES, seed=101)
    q_preds = model.predict_quantiles(x_test)
    elapsed = time.perf_counter() - t0

    # Performance gate: full comparable indexing + 7 quantile models + inference < 10s on CPU
    assert elapsed < 10.0
    assert list(x_train.columns) == list(FEATURE_COLUMNS)
    assert q_preds.shape == (len(test_reqs), len(DEFAULT_QUANTILES))

    # Strict non-crossing quantile invariant across every row
    assert np.all(np.diff(q_preds, axis=1) >= -1e-12)

    # Median prediction (q50) reduces out-of-time yield error vs matrix-only baseline
    med_idx = DEFAULT_QUANTILES.index(0.50)
    pred_yield_ml = x_test["rf_yield"].to_numpy() + x_test["matrix_spread"].to_numpy() + q_preds[:, med_idx]
    pred_yield_matrix = x_test["rf_yield"].to_numpy() + x_test["matrix_spread"].to_numpy()

    mae_ml_bps = float(np.mean(np.abs(pred_yield_ml - test_y)) * 10_000.0)
    mae_mat_bps = float(np.mean(np.abs(pred_yield_matrix - test_y)) * 10_000.0)
    assert mae_ml_bps < mae_mat_bps
    assert np.all(np.isfinite(q_preds))

    # OOD distance check: synthetic extreme leverage & dark issue-size bond scores higher than median train
    extreme_req = test_reqs[0].model_copy(
        update={
            "bond": test_reqs[0].bond.model_copy(update={"issuer_leverage": 25.0, "issue_size_cr": 5.0})
        }
    )
    ood_stats = comp_idx.query_batch([extreme_req], exclude_self=False)
    assert float(ood_stats.ood_distance[0]) > 2.0
