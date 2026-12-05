"""Phase 07 Hypothesis property-based invariant tests for bond math, curves, and conformal valuation."""

import math
from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from src.calibration import (
    DEFAULT_QUANTILES,
    IlliquidBondValuationEngine,
    MondrianConformalCalibrator,
    QuantileSpreadModel,
)
from src.core import SovereignCurve, price_from_yield, yield_from_price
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
    Sector,
    Seniority,
    ValuationRequest,
)
from src.simulator import generate_market_dataset


@pytest.fixture(scope="module")
def fitted_engine() -> IlliquidBondValuationEngine:
    ds = generate_market_dataset(seed=2026, n_bonds=240, n_train_days=25, n_cal_days=12, n_test_days=8, n_stress_days=4)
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

    q_model = QuantileSpreadModel.fit(x_train, train_res, quantiles=DEFAULT_QUANTILES, seed=2026)
    calibrator = MondrianConformalCalibrator.fit(
        quantile_model=q_model,
        cal_features=x_cal,
        cal_residuals=cal_res,
        cal_requests=cal_reqs,
        confidence_levels=(0.50, 0.90, 0.95),
    )
    return IlliquidBondValuationEngine(
        curves_by_date=curves_by_date,
        spread_matrix=spread_matrix,
        comparable_index=comp_idx,
        calibrator=calibrator,
    )


_BOND_STRAT = st.builds(
    lambda iss_offset, mat_days, coupon, freq, dc, rating, sector, seniority, size, lev, cov, call, put: BondTermSheet(
        isin="INEHYP000001",
        issuer_id="ISSUER_HYP",
        issue_date=date(2024, 1, 1) + timedelta(days=iss_offset),
        maturity_date=date(2024, 1, 1) + timedelta(days=iss_offset + mat_days),
        face_value=100.0,
        coupon_rate=coupon,
        coupon_frequency=freq,
        day_count=dc,
        rating=rating,
        sector=sector,
        seniority=seniority,
        issue_size_cr=size,
        is_callable=call,
        is_putable=put and (not call),
        issuer_leverage=lev,
        interest_coverage=cov,
    ),
    iss_offset=st.integers(min_value=0, max_value=400),
    mat_days=st.integers(min_value=30, max_value=365 * 20),
    coupon=st.floats(min_value=0.0, max_value=0.22, allow_nan=False, allow_infinity=False),
    freq=st.sampled_from(list(CouponFrequency)),
    dc=st.sampled_from(list(DayCountConvention)),
    rating=st.sampled_from(list(CreditRating)),
    sector=st.sampled_from([s for s in Sector if s is not Sector.SOVEREIGN]),
    seniority=st.sampled_from(list(Seniority)),
    size=st.floats(min_value=5.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    lev=st.floats(min_value=0.1, max_value=25.0, allow_nan=False, allow_infinity=False),
    cov=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    call=st.booleans(),
    put=st.booleans(),
)


@given(
    bond=_BOND_STRAT,
    settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    y_lo=st.floats(min_value=0.01, max_value=0.18, allow_nan=False, allow_infinity=False),
    delta_y=st.floats(min_value=0.0005, max_value=0.08, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80, deadline=None)
def test_property_price_yield_monotonicity_and_round_trip(
    bond: BondTermSheet,
    settle_frac: float,
    y_lo: float,
    delta_y: float,
) -> None:
    """Across arbitrary term sheets, higher yields strictly reduce dirty/clean price and YTM inverts cleanly."""
    total_days = (bond.maturity_date - bond.issue_date).days
    settle = bond.issue_date + timedelta(days=min(total_days - 1, int(total_days * settle_frac)))
    y_hi = y_lo + delta_y

    m_lo = price_from_yield(bond, settle, y_lo)
    m_hi = price_from_yield(bond, settle, y_hi)

    assert math.isfinite(m_lo.clean_price) and math.isfinite(m_hi.clean_price)
    assert m_lo.dirty_price > m_hi.dirty_price
    assert m_lo.clean_price > m_hi.clean_price
    assert m_lo.accrued_interest >= 0.0
    assert m_lo.modified_duration >= 0.0
    assert m_lo.convexity >= 0.0
    assert m_lo.dv01 >= 0.0

    solved = yield_from_price(bond, settle, m_lo.dirty_price, is_dirty=True)
    assert solved == pytest.approx(y_lo, abs=1e-7)


@given(
    bond=_BOND_STRAT,
    staleness_short=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    staleness_gap=st.floats(min_value=2.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_property_valuation_engine_invariants_and_staleness_widening(
    fitted_engine: IlliquidBondValuationEngine,
    bond: BondTermSheet,
    staleness_short: float,
    staleness_gap: float,
) -> None:
    """Arbitrary bonds yield finite Greeks, nested intervals, point-in-band, and staleness widening."""
    as_of = max(date(2026, 4, 15), bond.issue_date)
    if as_of >= bond.maturity_date:
        # Ensure at least 2 days remaining for active valuation invariant check
        bond = bond.model_copy(update={"maturity_date": as_of + timedelta(days=30)})

    r_short = ValuationRequest(
        as_of_date=as_of,
        bond=bond,
        days_since_last_trade=staleness_short,
        confidence_levels=(0.50, 0.90, 0.95),
    )
    r_long = ValuationRequest(
        as_of_date=as_of,
        bond=bond,
        days_since_last_trade=staleness_short + staleness_gap,
        confidence_levels=(0.50, 0.90, 0.95),
    )
    p_short, p_long = fitted_engine.valuate_batch([r_short, r_long])

    for p in (p_short, p_long):
        assert math.isfinite(p.point_yield) and math.isfinite(p.point_clean_price)
        assert p.point_yield > p.attribution.risk_free_yield
        assert p.intervals[0.50].width_bps <= p.intervals[0.90].width_bps <= p.intervals[0.95].width_bps
        assert p.attribution.illiquidity_premium >= 0.0

    # Epistemic honesty invariant: staler quote cannot shrink uncertainty band
    assert p_long.intervals[0.90].width_bps > p_short.intervals[0.90].width_bps
    assert p_long.staleness_multiplier > p_short.staleness_multiplier


@given(
    sector=st.sampled_from([s for s in Sector if s is not Sector.SOVEREIGN]),
    seniority=st.sampled_from(list(Seniority)),
    tenor=st.floats(min_value=0.1, max_value=25.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_property_matrix_spread_rating_monotonicity(
    fitted_engine: IlliquidBondValuationEngine,
    sector: Sector,
    seniority: Seniority,
    tenor: float,
) -> None:
    """Credit spread matrix must strictly increase from AAA -> BB for all sectors, seniorities, and tenors."""
    spreads = [
        fitted_engine.spread_matrix.predict_spread(r, sector, tenor, seniority)
        for r in CreditRating
    ]
    assert all(s >= 0.0005 for s in spreads)
    assert all(s1 < s2 for s1, s2 in zip(spreads, spreads[1:], strict=False))
