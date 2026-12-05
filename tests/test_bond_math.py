"""Phase 02 tests verifying day-count conventions, cash-flow schedules, YTM, Greeks, and batch parity."""

import time
from datetime import date

import numpy as np
import pytest
from src.core import (
    BatchCashFlowTable,
    batch_price_from_yields,
    generate_cashflow_schedule,
    price_from_yield,
    year_fraction,
    yield_from_price,
)
from src.schemas import (
    BondTermSheet,
    CouponFrequency,
    CreditRating,
    DayCountConvention,
    Sector,
    Seniority,
)


def _make_bond(
    coupon_rate: float = 0.08,
    freq: CouponFrequency = CouponFrequency.SEMI_ANNUAL,
    day_count: DayCountConvention = DayCountConvention.ACT_ACT,
    issue_date: date = date(2024, 1, 15),
    maturity_date: date = date(2029, 1, 15),
) -> BondTermSheet:
    return BondTermSheet(
        isin="INE002A08100",
        issuer_id="ISSUER_TEST",
        issue_date=issue_date,
        maturity_date=maturity_date,
        face_value=100.0,
        coupon_rate=coupon_rate,
        coupon_frequency=freq,
        day_count=day_count,
        rating=CreditRating.AA,
        sector=Sector.PSU_FINANCIAL,
        seniority=Seniority.SENIOR_SECURED,
        issue_size_cr=500.0,
    )


def test_day_count_conventions() -> None:
    d1 = date(2024, 2, 1)
    d2 = date(2024, 8, 1)  # 2024 is a leap year (182 days)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(182.0 / 365.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(182.0 / 360.0)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == pytest.approx(0.5)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT, ref_start=d1, ref_end=d2, freq=2) == pytest.approx(0.5)

    # 30/360 vs 30E/360 month-end check (31st to 31st)
    m1 = date(2025, 1, 31)
    m2 = date(2025, 3, 31)
    assert year_fraction(m1, m2, DayCountConvention.THIRTY_360_US) == pytest.approx(60.0 / 360.0)
    assert year_fraction(m1, m2, DayCountConvention.THIRTY_E_360) == pytest.approx(60.0 / 360.0)

    # ACT/ACT ISDA across leap -> non-leap boundary
    isda = year_fraction(date(2024, 7, 1), date(2025, 7, 1), DayCountConvention.ACT_ACT)
    expected_isda = (184.0 / 366.0) + (181.0 / 365.0)
    assert isda == pytest.approx(expected_isda, abs=1e-12)


def test_par_bond_identity_on_coupon_dates() -> None:
    for freq in (CouponFrequency.ANNUAL, CouponFrequency.SEMI_ANNUAL, CouponFrequency.QUARTERLY):
        for dc in (DayCountConvention.ACT_ACT, DayCountConvention.THIRTY_360_US):
            bond = _make_bond(coupon_rate=0.085, freq=freq, day_count=dc)
            # On issue date and on 1-year coupon anniversary
            for settle in (date(2024, 1, 15), date(2025, 1, 15)):
                metrics = price_from_yield(bond, settle, ytm=0.085)
                assert metrics.accrued_interest == pytest.approx(0.0, abs=1e-12)
                assert metrics.clean_price == pytest.approx(100.0, abs=1e-11)
                assert metrics.dirty_price == pytest.approx(100.0, abs=1e-11)


def test_zero_coupon_closed_form() -> None:
    bond = _make_bond(
        coupon_rate=0.0,
        freq=CouponFrequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2028, 12, 30),  # 1825 days = 5.0 * 365
    )
    ytm = 0.08
    metrics = price_from_yield(bond, date(2024, 1, 1), ytm=ytm, compounding_freq=2)
    expected_price = 100.0 / ((1.0 + ytm / 2.0) ** 10.0)
    assert metrics.accrued_interest == 0.0
    assert metrics.clean_price == pytest.approx(expected_price, abs=1e-11)
    assert metrics.macaulay_duration == pytest.approx(5.0, abs=1e-11)
    assert metrics.modified_duration == pytest.approx(5.0 / (1.0 + ytm / 2.0), abs=1e-11)


def test_yield_from_price_round_trip_and_stub_schedule() -> None:
    # Short front stub: issue 2024-04-15, maturity 2028-01-15 (semi-annual Jan/Jul)
    bond = _make_bond(
        coupon_rate=0.09,
        freq=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT,
        issue_date=date(2024, 4, 15),
        maturity_date=date(2028, 1, 15),
    )
    cfs, ai, _ = generate_cashflow_schedule(bond, date(2024, 4, 15))
    assert ai == pytest.approx(0.0, abs=1e-12)
    assert cfs[0].payment_date == date(2024, 7, 15)
    assert cfs[0].coupon_amount < cfs[1].coupon_amount  # Stub coupon is smaller

    # Settle mid-coupon and verify YTM round-trip across wide yield range
    settle = date(2025, 3, 10)
    for true_ytm in (0.045, 0.09, 0.145, 0.28):
        metrics = price_from_yield(bond, settle, true_ytm)
        solved_clean = yield_from_price(bond, settle, metrics.clean_price, is_dirty=False)
        solved_dirty = yield_from_price(bond, settle, metrics.dirty_price, is_dirty=True)
        assert solved_clean == pytest.approx(true_ytm, abs=1e-10)
        assert solved_dirty == pytest.approx(true_ytm, abs=1e-10)


def test_price_yield_strict_monotonicity_and_convexity() -> None:
    bond = _make_bond(coupon_rate=0.075)
    settle = date(2025, 4, 10)
    yields = np.linspace(0.02, 0.25, 25)
    prices = [price_from_yield(bond, settle, float(y)).clean_price for y in yields]
    # Strictly decreasing price with increasing yield
    assert all(p1 > p2 for p1, p2 in zip(prices, prices[1:], strict=False))

    # Positive convexity: second-order Taylor check around 8%
    m = price_from_yield(bond, settle, 0.08)
    dy = 0.005  # 50 bps
    p_up = price_from_yield(bond, settle, 0.08 + dy).dirty_price
    p_dn = price_from_yield(bond, settle, 0.08 - dy).dirty_price
    taylor = m.dirty_price * (1.0 - m.modified_duration * dy + 0.5 * m.convexity * (dy ** 2))
    assert p_up == pytest.approx(taylor, abs=5e-4)
    assert m.convexity > 0.0
    assert m.dv01 > 0.0
    assert p_dn > m.dirty_price > p_up


def test_batch_vectorized_parity_and_throughput() -> None:
    settle = date(2025, 5, 20)
    bonds = [
        _make_bond(
            coupon_rate=0.06 + 0.005 * (i % 8),
            freq=CouponFrequency.SEMI_ANNUAL if i % 3 else CouponFrequency.QUARTERLY,
            day_count=DayCountConvention.ACT_ACT if i % 2 else DayCountConvention.THIRTY_360_US,
            maturity_date=date(2026 + (i % 7), 1, 15),
        )
        for i in range(50)
    ]
    ytms = np.linspace(0.06, 0.14, len(bonds))
    table = BatchCashFlowTable.from_bonds(bonds, settle)
    batch = batch_price_from_yields(table, ytms)

    for idx, (bond, y) in enumerate(zip(bonds, ytms, strict=True)):
        single = price_from_yield(bond, settle, float(y))
        assert batch["clean_price"][idx] == pytest.approx(single.clean_price, abs=1e-11)
        assert batch["dirty_price"][idx] == pytest.approx(single.dirty_price, abs=1e-11)
        assert batch["modified_duration"][idx] == pytest.approx(single.modified_duration, abs=1e-11)
        assert batch["convexity"][idx] == pytest.approx(single.convexity, abs=1e-11)
        assert batch["dv01"][idx] == pytest.approx(single.dv01, abs=1e-12)

    # Throughput smoke benchmark: 10,000 valuations via batch kernel
    big_table = BatchCashFlowTable(
        cf_matrix=np.tile(table.cf_matrix, (200, 1)),
        exp_matrix=np.tile(table.exp_matrix, (200, 1)),
        accrued=np.tile(table.accrued, 200),
        comp_freq=np.tile(table.comp_freq, 200),
    )
    big_ytms = np.tile(ytms, 200)
    t0 = time.perf_counter()
    res = batch_price_from_yields(big_table, big_ytms)
    elapsed = time.perf_counter() - t0
    assert res["clean_price"].shape == (10_000,)
    assert elapsed < 1.0  # Easily sub-second for 10,000 bonds
