"""Phase 06 tests verifying Mondrian CQR coverage, nested bounds, staleness/OOD widening, and price attribution."""

import numpy as np
import pytest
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
from src.schemas import LiquidityTier
from src.simulator import generate_market_dataset


def _build_fitted_engine(seed: int = 2026):
    ds = generate_market_dataset(
        seed=seed,
        n_bonds=400,
        n_train_days=35,
        n_cal_days=18,
        n_test_days=18,
        n_stress_days=8,
    )
    curves_by_date = {dt: SovereignCurve.fit(quotes) for dt, quotes in ds.sovereign_quotes.items()}
    train_obs = [
        SpreadObservation(
            rating=r.bond.rating,
            sector=r.bond.sector,
            seniority=r.bond.seniority,
            tenor_years=max(0.05, (r.bond.maturity_date - r.as_of_date).days / 365.25),
            spread=r.observed_yield - float(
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

    comp_idx = ComparableIndex.fit(train_reqs, train_res)
    x_train = build_feature_matrix(train_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=True)
    x_cal = build_feature_matrix(cal_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)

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
    return ds, engine


def test_mondrian_cqr_achieves_empirical_coverage_across_levels_and_liquidity_strata() -> None:
    ds, engine = _build_fitted_engine(seed=2026)
    test_reqs = [r.to_valuation_request() for r in ds.test_records]
    preds = engine.valuate_batch(test_reqs)

    assert len(preds) == len(ds.test_records)

    # Check global empirical coverage vs nominal across (50%, 90%, 95%)
    for lvl, min_allowed in ((0.50, 0.45), (0.90, 0.87), (0.95, 0.92)):
        covered_y = [
            p.intervals[lvl].yield_low <= rec.observed_yield <= p.intervals[lvl].yield_high
            for p, rec in zip(preds, ds.test_records, strict=True)
        ]
        covered_p = [
            p.intervals[lvl].price_low <= rec.observed_clean_price <= p.intervals[lvl].price_high
            for p, rec in zip(preds, ds.test_records, strict=True)
        ]
        emp_y = float(np.mean(covered_y))
        emp_p = float(np.mean(covered_p))
        assert emp_y >= min_allowed
        assert emp_p >= min_allowed

    # Check Mondrian liquidity-stratum conditional coverage at 90%
    for tier in (LiquidityTier.LIQUID, LiquidityTier.THIN, LiquidityTier.DARK):
        pairs = [
            (p, rec)
            for p, rec in zip(preds, ds.test_records, strict=True)
            if p.liquidity_tier is tier
        ]
        assert len(pairs) > 50
        cov_90 = float(
            np.mean([p.intervals[0.90].yield_low <= rec.observed_yield <= p.intervals[0.90].yield_high for p, rec in pairs])
        )
        assert cov_90 >= 0.85

    # Check nested interval inclusion (50% <= 90% <= 95%) and attribution identity
    for p in preds[:100]:
        assert p.intervals[0.50].width_bps <= p.intervals[0.90].width_bps <= p.intervals[0.95].width_bps
        attr = p.attribution
        reconstructed = (
            attr.risk_free_yield
            + attr.matrix_spread
            + attr.ml_residual_spread
            + attr.illiquidity_premium
        )
        assert reconstructed == pytest.approx(p.point_yield, abs=1e-12)


def test_intervals_widen_strictly_with_staleness_and_ood_distance() -> None:
    ds, engine = _build_fitted_engine(seed=77)
    base_req = ds.test_records[0].to_valuation_request()

    # Sweep staleness across all liquidity tiers: 1d -> 15d -> 90d -> 180d
    stale_reqs = [
        base_req.model_copy(update={"days_since_last_trade": d, "last_observed_yield": None})
        for d in (1.0, 15.0, 90.0, 180.0)
    ]
    stale_preds = engine.valuate_batch(stale_reqs)
    widths_90 = [p.intervals[0.90].width_bps for p in stale_preds]
    assert all(w1 < w2 for w1, w2 in zip(widths_90, widths_90[1:], strict=False))

    # Sweep leverage far into OOD territory: 2.0 -> 25.0
    in_dist_req = base_req.model_copy(update={"days_since_last_trade": 10.0})
    ood_req = base_req.model_copy(
        update={
            "days_since_last_trade": 10.0,
            "bond": base_req.bond.model_copy(update={"issuer_leverage": 28.0, "issue_size_cr": 5.0}),
        }
    )
    p_in, p_ood = engine.valuate_batch([in_dist_req, ood_req])
    assert p_ood.ood_distance > p_in.ood_distance
    assert p_ood.staleness_multiplier > p_in.staleness_multiplier
    assert p_ood.intervals[0.90].width_bps > p_in.intervals[0.90].width_bps
