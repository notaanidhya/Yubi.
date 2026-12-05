"""Deterministic bond pricer, YTM solver, analytical Greeks, and vectorized batch pricer."""

from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq

from src.core.schedule import CashFlow, generate_cashflow_schedule
from src.schemas.instruments import BondTermSheet


@dataclass(frozen=True, slots=True)
class BondPriceMetrics:
    """Complete deterministic fixed-income valuation and interest-rate risk metrics."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


def _evaluate_schedule(
    cashflows: list[CashFlow],
    accrued_interest: float,
    comp_freq: int,
    ytm: float,
) -> BondPriceMetrics:
    """Evaluate price and analytical risk sensitivities on a precomputed schedule."""
    if not cashflows:
        raise ValueError("Cannot price a bond with no remaining future cash flows")

    period_rate = ytm / comp_freq
    if 1.0 + period_rate <= 1e-6:
        raise ValueError(f"Yield {ytm} is below valid compounding lower bound for freq={comp_freq}")

    one_plus_r = 1.0 + period_rate
    dirty_price = 0.0
    weighted_time = 0.0
    weighted_conv = 0.0

    for cf in cashflows:
        df = one_plus_r ** (-cf.period_exponent)
        pv = cf.total_amount * df
        dirty_price += pv
        weighted_time += cf.time_years * pv
        weighted_conv += cf.time_years * (cf.time_years + 1.0 / comp_freq) * pv

    if dirty_price <= 0.0:
        raise ValueError(f"Non-positive dirty price computed: {dirty_price}")

    macaulay_duration = weighted_time / dirty_price
    modified_duration = macaulay_duration / one_plus_r
    convexity = weighted_conv / (dirty_price * (one_plus_r ** 2))
    dv01 = modified_duration * dirty_price * 1e-4
    clean_price = dirty_price - accrued_interest

    return BondPriceMetrics(
        clean_price=clean_price,
        dirty_price=dirty_price,
        accrued_interest=accrued_interest,
        ytm=ytm,
        macaulay_duration=macaulay_duration,
        modified_duration=modified_duration,
        convexity=convexity,
        dv01=dv01,
    )


def price_from_yield(
    bond: BondTermSheet,
    settlement_date: date,
    ytm: float,
    compounding_freq: int | None = None,
) -> BondPriceMetrics:
    """Compute exact clean/dirty price, accrued interest, and Greeks from YTM."""
    cashflows, accrued, comp_freq = generate_cashflow_schedule(
        bond=bond,
        settlement_date=settlement_date,
        compounding_freq=compounding_freq,
    )
    return _evaluate_schedule(cashflows, accrued, comp_freq, ytm)


def yield_from_price(
    bond: BondTermSheet,
    settlement_date: date,
    target_price: float,
    is_dirty: bool = False,
    compounding_freq: int | None = None,
    tol: float = 1e-12,
    max_iter: int = 50,
) -> float:
    """Solve exact YTM from clean or dirty price via safeguarded Newton-Raphson + Brent."""
    if target_price <= 0.0:
        raise ValueError(f"target_price must be positive, got {target_price}")

    cashflows, accrued, comp_freq = generate_cashflow_schedule(
        bond=bond,
        settlement_date=settlement_date,
        compounding_freq=compounding_freq,
    )
    if not cashflows:
        raise ValueError("Cannot solve yield for a matured bond")

    target_dirty = target_price if is_dirty else target_price + accrued
    if target_dirty <= 0.0:
        raise ValueError(f"Target dirty price must be positive, got {target_dirty}")

    y_min = -comp_freq + 1e-3
    y_max = 5.0
    y = min(max(bond.coupon_rate if bond.coupon_rate > 0.0 else 0.07, -0.05), 1.0)

    for _ in range(max_iter):
        metrics = _evaluate_schedule(cashflows, accrued, comp_freq, y)
        diff = metrics.dirty_price - target_dirty
        if abs(diff) <= tol * max(1.0, target_dirty):
            return y
        deriv = -metrics.modified_duration * metrics.dirty_price
        if abs(deriv) < 1e-12:
            break
        y_next = y - diff / deriv
        if not (y_min < y_next < y_max):
            break
        if abs(y_next - y) <= tol:
            return y_next
        y = y_next

    def residual(rate: float) -> float:
        return _evaluate_schedule(cashflows, accrued, comp_freq, rate).dirty_price - target_dirty

    return float(brentq(residual, y_min, y_max, xtol=tol, rtol=tol))


@dataclass(frozen=True, slots=True)
class BatchCashFlowTable:
    """Padded NumPy cash-flow tensor enabling vectorized exact batch bond pricing."""

    cf_matrix: np.ndarray
    exp_matrix: np.ndarray
    accrued: np.ndarray
    comp_freq: np.ndarray

    @classmethod
    def from_bonds(
        cls,
        bonds: list[BondTermSheet],
        settlement_dates: list[date] | date,
        compounding_freq: int | None = None,
    ) -> "BatchCashFlowTable":
        """Pre-pack arbitrary bond schedules into padded 2D NumPy arrays."""
        if isinstance(settlement_dates, date):
            settle_list = [settlement_dates] * len(bonds)
        else:
            if len(settlement_dates) != len(bonds):
                raise ValueError("settlement_dates length must match bonds length")
            settle_list = settlement_dates

        schedules = [
            generate_cashflow_schedule(bond, settle, compounding_freq)
            for bond, settle in zip(bonds, settle_list, strict=True)
        ]
        n_bonds = len(schedules)
        max_k = max((len(cfs) for cfs, _, _ in schedules), default=1)

        cf_matrix = np.zeros((n_bonds, max_k), dtype=np.float64)
        exp_matrix = np.zeros((n_bonds, max_k), dtype=np.float64)
        accrued = np.zeros(n_bonds, dtype=np.float64)
        comp_freq = np.zeros(n_bonds, dtype=np.float64)

        for i, (cfs, ai, m) in enumerate(schedules):
            if not cfs:
                raise ValueError(f"Bond at index {i} ({bonds[i].isin}) has matured")
            accrued[i] = ai
            comp_freq[i] = float(m)
            for j, cf in enumerate(cfs):
                cf_matrix[i, j] = cf.total_amount
                exp_matrix[i, j] = cf.period_exponent

        return cls(
            cf_matrix=cf_matrix,
            exp_matrix=exp_matrix,
            accrued=accrued,
            comp_freq=comp_freq,
        )


def batch_price_from_yields(
    table: BatchCashFlowTable,
    yields: np.ndarray,
) -> dict[str, np.ndarray]:
    """Vectorized valuation and Greeks across N bonds matching exact schedule parity."""
    y = np.asarray(yields, dtype=np.float64)
    if y.shape != (table.cf_matrix.shape[0],):
        raise ValueError(f"Expected yields shape {(table.cf_matrix.shape[0],)}, got {y.shape}")

    one_plus_r = 1.0 + y / table.comp_freq
    if np.any(one_plus_r <= 1e-6):
        raise ValueError("One or more yields fall below valid compounding lower bound")

    mask = table.cf_matrix > 0.0
    base = one_plus_r[:, None]
    df = np.where(mask, np.power(base, -table.exp_matrix), 0.0)
    pv = table.cf_matrix * df

    dirty = pv.sum(axis=1)
    clean = dirty - table.accrued

    inv_freq = 1.0 / table.comp_freq[:, None]
    t_years = table.exp_matrix * inv_freq
    mac_dur = (t_years * pv).sum(axis=1) / dirty
    mod_dur = mac_dur / one_plus_r
    convexity = (t_years * (t_years + inv_freq) * pv).sum(axis=1) / (dirty * (one_plus_r ** 2))
    dv01 = mod_dur * dirty * 1e-4

    return {
        "clean_price": clean,
        "dirty_price": dirty,
        "accrued_interest": table.accrued.copy(),
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01,
    }
