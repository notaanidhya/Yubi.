"""Phase 01 tests verifying canonical schemas, enumerations, and boundary invariants."""

from datetime import date

import pytest
from pydantic import ValidationError
from src.schemas import (
    BondTermSheet,
    CalibrationStratumMetric,
    CouponFrequency,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    Sector,
    Seniority,
    SovereignQuote,
    SpreadAttribution,
    TradeObservation,
    ValuationPrediction,
    ValuationRequest,
    YieldInterval,
)


def _sample_bond() -> BondTermSheet:
    return BondTermSheet(
        isin="INE001A07ST1",
        issuer_id="ISSUER_NBFC_01",
        issue_date=date(2023, 6, 15),
        maturity_date=date(2028, 6, 15),
        face_value=100.0,
        coupon_rate=0.0925,
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT,
        rating=CreditRating.AA_MINUS,
        sector=Sector.NBFC,
        seniority=Seniority.SENIOR_SECURED,
        issue_size_cr=500.0,
        issuer_leverage=3.2,
        interest_coverage=2.8,
    )


def test_rating_ordinal_monotonicity_and_tiers() -> None:
    ratings = list(CreditRating)
    ranks = [r.numeric_rank() for r in ratings]
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == len(ratings)
    assert CreditRating.AAA.coarse_tier() == "AAA"
    assert CreditRating.AA_MINUS.coarse_tier() == "AA"
    assert CreditRating.BBB_PLUS.coarse_tier() == "BBB"
    assert CreditRating.BB.coarse_tier() == "SUB_IG"


def test_liquidity_tier_boundaries() -> None:
    assert LiquidityTier.from_staleness(0.0) is LiquidityTier.LIQUID
    assert LiquidityTier.from_staleness(5.0) is LiquidityTier.LIQUID
    assert LiquidityTier.from_staleness(5.1) is LiquidityTier.THIN
    assert LiquidityTier.from_staleness(30.0) is LiquidityTier.THIN
    assert LiquidityTier.from_staleness(30.1) is LiquidityTier.DARK


def test_bond_term_sheet_rejects_invalid_dates() -> None:
    with pytest.raises(ValidationError):
        BondTermSheet(
            isin="INE001A07BAD",
            issuer_id="ISSUER_BAD",
            issue_date=date(2026, 1, 1),
            maturity_date=date(2025, 12, 31),
            coupon_rate=0.08,
            rating=CreditRating.AA,
            sector=Sector.BANKING,
        )


def test_valuation_request_rejects_bad_confidence_levels() -> None:
    bond = _sample_bond()
    with pytest.raises(ValidationError):
        ValuationRequest(
            as_of_date=date(2026, 6, 15),
            bond=bond,
            days_since_last_trade=14.0,
            confidence_levels=(0.90, 1.0),
        )
    with pytest.raises(ValidationError):
        ValuationRequest(
            as_of_date=date(2026, 6, 15),
            bond=bond,
            days_since_last_trade=14.0,
            confidence_levels=(),
        )


def test_yield_interval_rejects_inversion_and_non_finite() -> None:
    with pytest.raises(ValidationError):
        YieldInterval(
            confidence_level=0.90,
            yield_low=0.095,
            yield_high=0.090,
            price_low=98.0,
            price_high=101.0,
            width_bps=50.0,
        )
    with pytest.raises(ValidationError):
        YieldInterval(
            confidence_level=0.90,
            yield_low=float("nan"),
            yield_high=0.095,
            price_low=98.0,
            price_high=101.0,
            width_bps=50.0,
        )


def test_valuation_prediction_enforces_point_inside_intervals() -> None:
    attr = SpreadAttribution(
        risk_free_yield=0.068,
        matrix_spread=0.018,
        ml_residual_spread=0.002,
        illiquidity_premium=0.004,
        total_yield=0.092,
    )
    valid_iv = YieldInterval(
        confidence_level=0.90,
        yield_low=0.088,
        yield_high=0.096,
        price_low=98.4,
        price_high=101.6,
        width_bps=80.0,
    )
    pred = ValuationPrediction(
        isin="INE001A07ST1",
        as_of_date=date(2026, 6, 15),
        point_yield=0.092,
        point_clean_price=100.0,
        point_dirty_price=100.0,
        accrued_interest=0.0,
        modified_duration=1.85,
        convexity=4.2,
        dv01=0.0185,
        liquidity_tier=LiquidityTier.THIN,
        ood_distance=0.45,
        staleness_multiplier=1.15,
        attribution=attr,
        intervals={0.90: valid_iv},
    )
    assert pred.intervals[0.90].width_bps == pytest.approx(80.0)

    with pytest.raises(ValidationError):
        ValuationPrediction(
            isin="INE001A07ST1",
            as_of_date=date(2026, 6, 15),
            point_yield=0.100,  # Outside [0.088, 0.096]
            point_clean_price=100.0,
            point_dirty_price=100.0,
            accrued_interest=0.0,
            modified_duration=1.85,
            convexity=4.2,
            dv01=0.0185,
            liquidity_tier=LiquidityTier.THIN,
            ood_distance=0.45,
            staleness_multiplier=1.15,
            attribution=attr,
            intervals={0.90: valid_iv},
        )


def test_supporting_contracts_instantiation() -> None:
    q = SovereignQuote(as_of_date=date(2026, 6, 15), tenor_years=5.0, yield_rate=0.0695)
    tr = TradeObservation(
        trade_id="TRD_001",
        isin="INE001A07ST1",
        trade_date=date(2026, 6, 1),
        clean_price=99.85,
        yield_to_maturity=0.093,
        volume_cr=15.0,
        days_since_last_trade=14.0,
    )
    metric = CalibrationStratumMetric(
        stratum="AA_THIN",
        sample_count=120,
        nominal_coverage=0.90,
        empirical_coverage=0.908,
        mean_width_bps=64.2,
        winkler_score_bps=71.5,
    )
    assert q.tenor_years == 5.0
    assert tr.volume_cr == 15.0
    assert metric.empirical_coverage >= metric.nominal_coverage
