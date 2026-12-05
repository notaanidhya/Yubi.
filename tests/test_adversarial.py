"""Phase 07 adversarial stress tests: crisis shocks, liquidity droughts, boundary tenors, and custom levels."""

import math
from datetime import timedelta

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
from src.schemas import (
    BondTermSheet,
    CouponFrequency,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    Sector,
    Seniority,
    ValuationRequest,
)
from src.simulator import generate_market_dataset


def _setup_market_and_engine(seed: int = 909):
    ds = generate_market_dataset(
        seed=seed,
        n_bonds=360,
        n_train_days=30,
        n_cal_days=15,
        n_test_days=15,
        n_stress_days=10,
    )
    curves_by_date = {dt: SovereignCurve.fit(quotes) for dt, quotes in ds.sovereign_quotes.items()}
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


def test_adversarial_crisis_shock_widens_intervals_and_stays_finite() -> None:
    ds, engine = _setup_market_and_engine(seed=909)
    test_preds = engine.valuate_batch([r.to_valuation_request() for r in ds.test_records])
    stress_preds = engine.valuate_batch([r.to_valuation_request() for r in ds.stress_records])

    mean_w_test = float(np.mean([p.intervals[0.90].width_bps for p in test_preds]))
    mean_w_stress = float(np.mean([p.intervals[0.90].width_bps for p in stress_preds]))

    # During crisis liquidity freeze & higher staleness, model must expand uncertainty bands
    assert mean_w_stress > mean_w_test
    assert all(math.isfinite(p.point_clean_price) and p.point_clean_price > 0.0 for p in stress_preds)

    # Even under severe distribution shift, coverage does not collapse catastrophically
    stress_cov_95 = float(
        np.mean(
            [
                p.intervals[0.95].yield_low <= rec.observed_yield <= p.intervals[0.95].yield_high
                for p, rec in zip(stress_preds, ds.stress_records, strict=True)
            ]
        )
    )
    assert stress_cov_95 >= 0.70


def test_adversarial_boundary_tenors_extreme_ood_and_matured_bond() -> None:
    ds, engine = _setup_market_and_engine(seed=909)
    as_of = max(ds.sovereign_quotes.keys())

    # 1-day remaining maturity, 0% coupon periodic bond, ultra-long 25Y unlisted high-leverage bond
    one_day_bond = BondTermSheet(
        isin="INE_1DAY_001",
        issuer_id="UNSEEN_999",
        issue_date=as_of - timedelta(days=364),
        maturity_date=as_of + timedelta(days=1),
        coupon_rate=0.0,
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        rating=CreditRating.BBB,
        sector=Sector.REAL_ESTATE,
        seniority=Seniority.TIER_2,
        issue_size_cr=5.0,
        is_listed=False,
        issuer_leverage=32.0,
        interest_coverage=0.1,
    )
    ultra_long_bond = BondTermSheet(
        isin="INE_25Y_002",
        issuer_id="UNSEEN_998",
        issue_date=as_of,
        maturity_date=as_of + timedelta(days=365 * 25),
        coupon_rate=0.115,
        coupon_frequency=CouponFrequency.QUARTERLY,
        day_count=DayCountConvention.ACT_365F,
        rating=CreditRating.BB,
        sector=Sector.INFRASTRUCTURE,
        seniority=Seniority.SUBORDINATED,
        issue_size_cr=15.0,
        is_callable=True,
        issuer_leverage=18.0,
        interest_coverage=0.9,
    )

    reqs = [
        ValuationRequest(
            as_of_date=as_of,
            bond=one_day_bond,
            days_since_last_trade=365.0,
            confidence_levels=(0.60, 0.80, 0.98),
        ),
        ValuationRequest(
            as_of_date=as_of,
            bond=ultra_long_bond,
            days_since_last_trade=120.0,
            confidence_levels=(0.60, 0.80, 0.98),
        ),
    ]
    preds = engine.valuate_batch(reqs)
    for p in preds:
        assert p.liquidity_tier is LiquidityTier.DARK
        assert p.ood_distance > 1.5
        assert p.staleness_multiplier > 1.2
        assert p.intervals[0.60].width_bps <= p.intervals[0.80].width_bps <= p.intervals[0.98].width_bps
        assert math.isfinite(p.point_clean_price) and p.point_clean_price > 0.0

    # Matured bond must fail fast rather than emitting NaN or ZeroDivisionError
    matured_bond = one_day_bond.model_copy(update={"maturity_date": as_of})
    matured_req = ValuationRequest(as_of_date=as_of, bond=matured_bond, days_since_last_trade=10.0)
    with pytest.raises(ValueError, match="matured"):
        engine.valuate_one(matured_req)
