"""Deterministic coupon schedule and accrued-interest generator."""

from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from src.core.daycount import year_fraction
from src.schemas.enums import CouponFrequency
from src.schemas.instruments import BondTermSheet


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single future bond cash flow relative to a settlement date."""

    payment_date: date
    accrual_start: date
    accrual_end: date
    coupon_amount: float
    principal_amount: float
    total_amount: float
    period_exponent: float  # Number of compounding periods from settlement
    time_years: float       # Years from settlement (= period_exponent / comp_freq)


def _subtract_months(anchor: date, months: int) -> date:
    """Subtract calendar months from an anchor date with end-of-month clamping."""
    total_months = anchor.year * 12 + (anchor.month - 1) - months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    max_day = monthrange(year, month)[1]
    return date(year, month, min(anchor.day, max_day))


@lru_cache(maxsize=4096)
def _generate_coupon_periods_cached(
    issue_date: date,
    maturity_date: date,
    freq: int,
) -> tuple[tuple[date, date], ...]:
    """Build chronological coupon accrual periods stepping backward from maturity."""
    if freq == 0:
        return ((issue_date, maturity_date),)

    step_months = 12 // freq
    periods_rev: list[tuple[date, date]] = []
    cur_end = maturity_date
    step_idx = 1

    while cur_end > issue_date:
        prev_start = _subtract_months(maturity_date, step_idx * step_months)
        if prev_start <= issue_date:
            periods_rev.append((issue_date, cur_end))
            break
        periods_rev.append((prev_start, cur_end))
        cur_end = prev_start
        step_idx += 1

    periods_rev.reverse()
    return tuple(periods_rev)


def _generate_coupon_periods(bond: BondTermSheet) -> tuple[tuple[date, date], ...]:
    return _generate_coupon_periods_cached(bond.issue_date, bond.maturity_date, bond.coupon_frequency.value)


def generate_cashflow_schedule(
    bond: BondTermSheet,
    settlement_date: date,
    compounding_freq: int | None = None,
) -> tuple[list[CashFlow], float, int]:
    """Generate remaining future cash flows, accrued interest, and compounding frequency.

    Returns ``(future_cashflows, accrued_interest, comp_freq)``.
    For zero-coupon bonds, defaults to semi-annual bond-equivalent compounding (``2``).
    """
    freq = bond.coupon_frequency.value
    comp_freq = compounding_freq if compounding_freq is not None else (freq if freq > 0 else 2)
    if comp_freq <= 0:
        raise ValueError(f"compounding_freq must be positive, got {comp_freq}")

    if settlement_date >= bond.maturity_date:
        return [], 0.0, comp_freq

    if bond.coupon_frequency is CouponFrequency.ZERO:
        yf_total = year_fraction(
            max(settlement_date, bond.issue_date),
            bond.maturity_date,
            bond.day_count,
        )
        period_exp = yf_total * comp_freq
        cf = CashFlow(
            payment_date=bond.maturity_date,
            accrual_start=bond.issue_date,
            accrual_end=bond.maturity_date,
            coupon_amount=0.0,
            principal_amount=bond.face_value,
            total_amount=bond.face_value,
            period_exponent=period_exp,
            time_years=yf_total,
        )
        return [cf], 0.0, comp_freq

    periods = _generate_coupon_periods(bond)
    effective_settle = max(settlement_date, bond.issue_date)

    accrued_interest = 0.0
    future_periods: list[tuple[date, date]] = []
    first_remaining_fraction = 1.0

    for acc_start, acc_end in periods:
        if acc_end <= effective_settle:
            continue
        if acc_start < effective_settle < acc_end:
            normal_start = _subtract_months(acc_end, 12 // freq)
            ref_start = normal_start if normal_start < acc_start else acc_start
            accrued_interest = (
                bond.face_value
                * bond.coupon_rate
                * year_fraction(
                    acc_start,
                    effective_settle,
                    bond.day_count,
                    ref_start=ref_start,
                    ref_end=acc_end,
                    freq=freq,
                )
            )
            full_yf = year_fraction(
                acc_start,
                acc_end,
                bond.day_count,
                ref_start=ref_start,
                ref_end=acc_end,
                freq=freq,
            )
            elapsed_yf = year_fraction(
                acc_start,
                effective_settle,
                bond.day_count,
                ref_start=ref_start,
                ref_end=acc_end,
                freq=freq,
            )
            stub_scale = (
                (acc_end - acc_start).days / (acc_end - ref_start).days
                if ref_start < acc_start
                else 1.0
            )
            first_remaining_fraction = stub_scale * max(
                0.0, 1.0 - (elapsed_yf / full_yf if full_yf > 0 else 0.0)
            )
        elif not future_periods and acc_start == bond.issue_date:
            # Handle short front stub when settling on or before issue_date
            normal_start = _subtract_months(acc_end, 12 // freq)
            if normal_start < bond.issue_date:
                normal_days = (acc_end - normal_start).days
                rem_days = (acc_end - effective_settle).days
                first_remaining_fraction = rem_days / normal_days if normal_days > 0 else 1.0
        future_periods.append((acc_start, acc_end))

    cashflows: list[CashFlow] = []
    n_future = len(future_periods)
    for idx, (acc_start, acc_end) in enumerate(future_periods):
        normal_start = _subtract_months(acc_end, 12 // freq)
        ref_start = normal_start if normal_start < acc_start else acc_start
        yf_coupon = year_fraction(
            acc_start,
            acc_end,
            bond.day_count,
            ref_start=ref_start,
            ref_end=acc_end,
            freq=freq,
        )
        coupon_amt = bond.face_value * bond.coupon_rate * yf_coupon
        principal_amt = bond.face_value if idx == n_future - 1 else 0.0
        # Street Convention: period k occurs at (omega + k) coupon periods from settlement
        coupon_periods_from_settle = first_remaining_fraction + idx
        period_exp = coupon_periods_from_settle * (comp_freq / freq)
        time_years = period_exp / comp_freq
        cashflows.append(
            CashFlow(
                payment_date=acc_end,
                accrual_start=acc_start,
                accrual_end=acc_end,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=coupon_amt + principal_amt,
                period_exponent=period_exp,
                time_years=time_years,
            )
        )

    return cashflows, accrued_interest, comp_freq
