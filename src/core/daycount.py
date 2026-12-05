"""Exact fixed-income day-count fraction calculations."""

from calendar import isleap
from datetime import date

from src.schemas.enums import DayCountConvention


def _act_act_isda(start_date: date, end_date: date) -> float:
    """Compute ACT/ACT ISDA fraction splitting days across calendar years."""
    if start_date.year == end_date.year:
        denom = 366.0 if isleap(start_date.year) else 365.0
        return (end_date - start_date).days / denom

    total = 0.0
    first_year_end = date(start_date.year + 1, 1, 1)
    denom_first = 366.0 if isleap(start_date.year) else 365.0
    total += (first_year_end - start_date).days / denom_first

    total += float(max(0, end_date.year - start_date.year - 1))  # Full calendar years under ISDA

    last_year_start = date(end_date.year, 1, 1)
    denom_last = 366.0 if isleap(end_date.year) else 365.0
    total += (end_date - last_year_start).days / denom_last
    return total


def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int = 2,
) -> float:
    """Compute the year fraction between two dates under the specified convention."""
    if end_date == start_date:
        return 0.0
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")

    actual_days = (end_date - start_date).days

    if convention is DayCountConvention.ACT_365F:
        return actual_days / 365.0

    if convention is DayCountConvention.ACT_360:
        return actual_days / 360.0

    if convention is DayCountConvention.THIRTY_360_US:
        d1 = min(start_date.day, 30)
        d2 = min(end_date.day, 30) if d1 == 30 else end_date.day
        return (
            360 * (end_date.year - start_date.year)
            + 30 * (end_date.month - start_date.month)
            + (d2 - d1)
        ) / 360.0

    if convention is DayCountConvention.THIRTY_E_360:
        d1 = min(start_date.day, 30)
        d2 = min(end_date.day, 30)
        return (
            360 * (end_date.year - start_date.year)
            + 30 * (end_date.month - start_date.month)
            + (d2 - d1)
        ) / 360.0

    if convention is DayCountConvention.ACT_ACT:
        if ref_start is not None and ref_end is not None and freq > 0:
            ref_days = (ref_end - ref_start).days
            if ref_days <= 0:
                raise ValueError("ref_end must be strictly after ref_start")
            return actual_days / (freq * ref_days)
        return _act_act_isda(start_date, end_date)

    raise ValueError(f"Unsupported day-count convention: {convention}")
