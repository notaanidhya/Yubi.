"""Multi-regime corporate bond & illiquidity simulator with out-of-time and stress splits."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from src.core.curve import NSSParams, evaluate_nss
from src.core.pricer import BatchCashFlowTable, batch_price_from_yields
from src.schemas.enums import (
    CouponFrequency,
    CreditRating,
    DayCountConvention,
    LiquidityTier,
    Sector,
    Seniority,
)
from src.schemas.instruments import (
    BondTermSheet,
    SovereignQuote,
    TradeObservation,
    ValuationRequest,
)

SOVEREIGN_TENORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0)

_RATING_BASE_SPREAD: dict[CreditRating, float] = {
    CreditRating.AAA: 0.0045,
    CreditRating.AA_PLUS: 0.0065,
    CreditRating.AA: 0.0088,
    CreditRating.AA_MINUS: 0.0115,
    CreditRating.A_PLUS: 0.0150,
    CreditRating.A: 0.0190,
    CreditRating.A_MINUS: 0.0235,
    CreditRating.BBB_PLUS: 0.0295,
    CreditRating.BBB: 0.0365,
    CreditRating.BBB_MINUS: 0.0455,
    CreditRating.BB_PLUS: 0.0590,
    CreditRating.BB: 0.0760,
}

_RATING_NOISE_STD: dict[CreditRating, float] = {
    CreditRating.AAA: 0.0006,
    CreditRating.AA_PLUS: 0.0008,
    CreditRating.AA: 0.0010,
    CreditRating.AA_MINUS: 0.0012,
    CreditRating.A_PLUS: 0.0016,
    CreditRating.A: 0.0020,
    CreditRating.A_MINUS: 0.0024,
    CreditRating.BBB_PLUS: 0.0030,
    CreditRating.BBB: 0.0038,
    CreditRating.BBB_MINUS: 0.0048,
    CreditRating.BB_PLUS: 0.0065,
    CreditRating.BB: 0.0085,
}

_SECTOR_SPREAD: dict[Sector, float] = {
    Sector.PSU_FINANCIAL: -0.0010,
    Sector.BANKING: 0.0002,
    Sector.TELECOM_TECH: 0.0012,
    Sector.MANUFACTURING: 0.0018,
    Sector.ENERGY: 0.0020,
    Sector.INFRASTRUCTURE: 0.0028,
    Sector.NBFC: 0.0038,
    Sector.REAL_ESTATE: 0.0080,
}

_SENIORITY_SPREAD: dict[Seniority, float] = {
    Seniority.SENIOR_SECURED: 0.0,
    Seniority.SENIOR_UNSECURED: 0.0026,
    Seniority.SUBORDINATED: 0.0068,
    Seniority.TIER_2: 0.0090,
}


@dataclass(frozen=True, slots=True)
class MarketSnapshotRecord:
    """Labeled corporate bond observation with liquidity metadata and ground-truth pricing."""

    as_of_date: date
    bond: BondTermSheet
    days_since_last_trade: float
    trailing_30d_trade_count: int
    trailing_30d_volume_cr: float
    last_observed_yield: float | None
    observed_yield: float
    observed_clean_price: float
    observed_dirty_price: float
    risk_free_yield: float
    regime: str

    @property
    def liquidity_tier(self) -> LiquidityTier:
        return LiquidityTier.from_staleness(self.days_since_last_trade)

    def to_valuation_request(
        self,
        confidence_levels: tuple[float, ...] = (0.50, 0.90, 0.95),
    ) -> ValuationRequest:
        """Convert snapshot into a clean inference ValuationRequest."""
        return ValuationRequest(
            as_of_date=self.as_of_date,
            bond=self.bond,
            days_since_last_trade=self.days_since_last_trade,
            trailing_30d_trade_count=self.trailing_30d_trade_count,
            trailing_30d_volume_cr=self.trailing_30d_volume_cr,
            last_observed_yield=self.last_observed_yield,
            confidence_levels=confidence_levels,
        )

    def to_trade_observation(self, trade_id: str, volume_cr: float = 5.0) -> TradeObservation:
        """Convert snapshot into a historical TradeObservation."""
        return TradeObservation(
            trade_id=trade_id,
            isin=self.bond.isin,
            trade_date=self.as_of_date,
            clean_price=self.observed_clean_price,
            dirty_price=self.observed_dirty_price,
            yield_to_maturity=self.observed_yield,
            volume_cr=volume_cr,
            days_since_last_trade=self.days_since_last_trade,
        )


@dataclass(frozen=True, slots=True)
class SimulatedMarketDataset:
    """Time-ordered train/calibration/test/stress market dataset."""

    bonds: list[BondTermSheet]
    sovereign_quotes: dict[date, list[SovereignQuote]]
    train_records: list[MarketSnapshotRecord]
    calibration_records: list[MarketSnapshotRecord]
    test_records: list[MarketSnapshotRecord]
    stress_records: list[MarketSnapshotRecord]

    @property
    def total_records(self) -> int:
        return (
            len(self.train_records)
            + len(self.calibration_records)
            + len(self.test_records)
            + len(self.stress_records)
        )


def _generate_bond_universe(
    rng: np.random.Generator,
    n_bonds: int,
    base_date: date,
) -> list[BondTermSheet]:
    ratings = list(CreditRating)
    rating_probs = np.array([0.14, 0.12, 0.14, 0.11, 0.11, 0.10, 0.08, 0.07, 0.05, 0.04, 0.02, 0.02])
    rating_probs /= rating_probs.sum()

    corp_sectors = [s for s in Sector if s is not Sector.SOVEREIGN]
    seniorities = list(Seniority)
    sen_probs = np.array([0.55, 0.25, 0.12, 0.08])
    freqs = [CouponFrequency.ANNUAL, CouponFrequency.SEMI_ANNUAL, CouponFrequency.QUARTERLY]
    dcs = [DayCountConvention.ACT_ACT, DayCountConvention.ACT_365F, DayCountConvention.THIRTY_360_US]

    n_issuers = max(40, n_bonds // 3)
    issuer_sector_idx = rng.integers(0, len(corp_sectors), size=n_issuers)
    issuer_rating_idx = rng.choice(len(ratings), size=n_issuers, p=rating_probs)

    bonds: list[BondTermSheet] = []
    for idx in range(n_bonds):
        iss_idx = idx % n_issuers
        rating: CreditRating = ratings[int(issuer_rating_idx[iss_idx])]
        sector: Sector = corp_sectors[int(issuer_sector_idx[iss_idx])]
        r_rank = rating.numeric_rank()

        issue_offset_days = int(rng.integers(180, 1460))
        issue_dt = base_date - timedelta(days=issue_offset_days)
        tenor_years = float(rng.choice([2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0]))
        maturity_dt = issue_dt + timedelta(days=int(round(tenor_years * 365.25)))
        if maturity_dt <= base_date + timedelta(days=400):
            maturity_dt = base_date + timedelta(days=int(rng.integers(450, 2920)))

        leverage = float(np.clip(1.2 + 0.42 * r_rank + rng.normal(0.0, 0.75), 0.3, 14.0))
        coverage = float(np.clip(8.5 - 0.55 * r_rank + rng.normal(0.0, 1.1), 0.7, 20.0))
        issue_size = float(np.clip(np.exp(rng.normal(5.5 - 0.12 * r_rank, 0.75)), 25.0, 5000.0))

        seniority: Seniority = seniorities[int(rng.choice(len(seniorities), p=sen_probs))]
        freq: CouponFrequency = freqs[int(rng.integers(0, len(freqs)))]
        dc: DayCountConvention = dcs[int(rng.integers(0, len(dcs)))]
        is_callable = bool(rng.random() < 0.18)
        is_putable = bool((not is_callable) and (rng.random() < 0.08))
        is_listed = bool(rng.random() < 0.85)
        coupon = float(np.clip(0.068 + _RATING_BASE_SPREAD[rating] + rng.normal(0.0, 0.004), 0.055, 0.18))

        bonds.append(
            BondTermSheet(
                isin=f"INE{idx:04d}A0{r_rank:02d}{idx % 10}",
                issuer_id=f"ISSUER_{iss_idx:03d}",
                issue_date=issue_dt,
                maturity_date=maturity_dt,
                face_value=100.0,
                coupon_rate=round(coupon, 4),
                coupon_frequency=freq,
                day_count=dc,
                rating=rating,
                sector=sector,
                seniority=seniority,
                issue_size_cr=round(issue_size, 2),
                is_callable=is_callable,
                is_putable=is_putable,
                is_listed=is_listed,
                issuer_leverage=round(leverage, 3),
                interest_coverage=round(coverage, 3),
            )
        )
    return bonds


def _curve_params_for_regime(regime: str, shift: float) -> NSSParams:
    if regime == "steep":
        return NSSParams(0.075 + shift, -0.022, 0.006, 0.004, 1.6, 5.2)
    if regime == "inverted":
        return NSSParams(0.065 + shift, 0.015, -0.010, 0.005, 1.3, 4.5)
    if regime == "crisis":
        return NSSParams(0.062 + shift, -0.010, -0.008, 0.006, 1.2, 4.0)
    return NSSParams(0.072 + shift, -0.012, 0.005, 0.003, 1.5, 5.0)


def _simulate_slice(
    rng: np.random.Generator,
    bonds: list[BondTermSheet],
    snapshot_dates: list[date],
    regime: str,
    sovereign_quotes: dict[date, list[SovereignQuote]],
    stress_mode: bool = False,
) -> list[MarketSnapshotRecord]:
    n_bonds = len(bonds)
    selected_bonds: list[BondTermSheet] = []
    selected_dates: list[date] = []
    rf_yields: list[float] = []
    fair_yields: list[float] = []
    staleness_vals: list[float] = []
    trade_counts: list[int] = []
    volumes: list[float] = []
    last_yields: list[float | None] = []

    for day_idx, dt in enumerate(snapshot_dates):
        shift = float(0.0015 * np.sin(day_idx / 12.0) + rng.normal(0.0, 0.0004))
        nss = _curve_params_for_regime(regime, shift)
        if dt not in sovereign_quotes:
            sovereign_quotes[dt] = [
                SovereignQuote(
                    as_of_date=dt,
                    tenor_years=t,
                    yield_rate=float(np.clip(evaluate_nss(nss, t) + rng.normal(0.0, 0.00008), 0.02, 0.18)),
                )
                for t in SOVEREIGN_TENORS
            ]

        # Sample a cross-section of bonds observed/valuated on this snapshot date
        sample_size = min(n_bonds, max(60, n_bonds // 4))
        chosen_idx = rng.choice(n_bonds, size=sample_size, replace=False)

        for idx in chosen_idx:
            bond = bonds[int(idx)]
            rem_years = (bond.maturity_date - dt).days / 365.25
            if rem_years <= 0.15:
                continue

            rf = float(evaluate_nss(nss, rem_years))
            r_rank = bond.rating.numeric_rank()

            # Power-law / log-normal staleness generating LIQUID (<=5d), THIN (5-30d), DARK (>30d)
            tier_roll = rng.random()
            if stress_mode:
                staleness = float(np.clip(np.exp(rng.normal(3.1, 1.0)), 1.0, 240.0))
            elif tier_roll < 0.38:
                staleness = float(rng.uniform(0.1, 5.0))
            elif tier_roll < 0.72:
                staleness = float(rng.uniform(5.2, 30.0))
            else:
                staleness = float(np.clip(30.0 + rng.pareto(1.8) * 35.0, 30.5, 220.0))

            t_count = int(max(0, rng.poisson(max(0.15, 9.0 / (1.0 + 0.35 * staleness)))))
            t_vol = float(round(t_count * rng.uniform(1.5, 12.0), 2))

            base_spread = (
                _RATING_BASE_SPREAD[bond.rating]
                + _SECTOR_SPREAD[bond.sector]
                + _SENIORITY_SPREAD[bond.seniority]
                + 0.0008 * np.sqrt(rem_years)
            )
            # Non-linear fundamental & structural spread adjustments
            lev_excess = max(0.0, bond.issuer_leverage - 3.0)
            nonlinear_credit = (
                0.0012 * (lev_excess ** 1.35)
                - 0.0008 * np.log1p(bond.interest_coverage)
                + (0.0018 if bond.is_callable else 0.0)
                - (0.0010 if bond.is_putable else 0.0)
                + (0.0022 if not bond.is_listed else 0.0)
                + 0.0014 * max(0.0, np.log(500.0 / bond.issue_size_cr))
            )
            liq_premium = 0.0006 * np.log1p(staleness) * (1.0 + 0.08 * r_rank)

            stress_jump = 0.0
            if stress_mode:
                stress_jump = 0.0030 + 0.0016 * max(0, r_rank - 3) + 0.0004 * np.log1p(staleness)

            # Heteroscedastic heavy-tailed spread uncertainty scaling with rating, staleness & leverage
            sigma = (
                _RATING_NOISE_STD[bond.rating]
                * (1.0 + 0.32 * np.log1p(staleness))
                * (1.0 + 0.10 * max(0.0, bond.issuer_leverage - 2.5))
                * (1.35 if stress_mode else 1.0)
            )
            # Mild right-skewed credit-widening residual (Student-t df=5 + positive tail skew)
            eps = float((rng.standard_t(df=5) * 0.72 + max(0.0, rng.normal(0.0, 0.35))) * sigma)
            ytm = float(np.clip(rf + base_spread + nonlinear_credit + liq_premium + stress_jump + eps, rf + 0.0005, 0.35))

            prev_ytm = None
            if staleness <= 90.0:
                prev_ytm = float(np.clip(ytm - eps * 0.4 + rng.normal(0.0, sigma * 0.65), rf + 0.0005, 0.35))

            selected_bonds.append(bond)
            selected_dates.append(dt)
            rf_yields.append(rf)
            fair_yields.append(ytm)
            staleness_vals.append(staleness)
            trade_counts.append(t_count)
            volumes.append(t_vol)
            last_yields.append(prev_ytm)

    table = BatchCashFlowTable.from_bonds(selected_bonds, selected_dates)
    priced = batch_price_from_yields(table, np.asarray(fair_yields, dtype=np.float64))

    records: list[MarketSnapshotRecord] = []
    for i in range(len(selected_bonds)):
        records.append(
            MarketSnapshotRecord(
                as_of_date=selected_dates[i],
                bond=selected_bonds[i],
                days_since_last_trade=round(staleness_vals[i], 2),
                trailing_30d_trade_count=trade_counts[i],
                trailing_30d_volume_cr=volumes[i],
                last_observed_yield=last_yields[i],
                observed_yield=fair_yields[i],
                observed_clean_price=float(priced["clean_price"][i]),
                observed_dirty_price=float(priced["dirty_price"][i]),
                risk_free_yield=rf_yields[i],
                regime=regime,
            )
        )
    return records


def generate_market_dataset(
    seed: int = 42,
    n_bonds: int = 480,
    n_train_days: int = 45,
    n_cal_days: int = 20,
    n_test_days: int = 20,
    n_stress_days: int = 10,
) -> SimulatedMarketDataset:
    """Generate a time-ordered multi-regime corporate bond dataset (10,000+ records by default)."""
    rng = np.random.default_rng(seed)
    start_date = date(2026, 1, 5)
    bonds = _generate_bond_universe(rng, n_bonds=n_bonds, base_date=start_date)
    sovereign_quotes: dict[date, list[SovereignQuote]] = {}

    train_dates = [start_date + timedelta(days=2 * i) for i in range(n_train_days)]
    cal_start = train_dates[-1] + timedelta(days=2)
    cal_dates = [cal_start + timedelta(days=2 * i) for i in range(n_cal_days)]
    test_start = cal_dates[-1] + timedelta(days=2)
    test_dates = [test_start + timedelta(days=2 * i) for i in range(n_test_days)]
    stress_start = test_dates[-1] + timedelta(days=2)
    stress_dates = [stress_start + timedelta(days=2 * i) for i in range(n_stress_days)]

    train_records = _simulate_slice(rng, bonds, train_dates, "normal", sovereign_quotes, stress_mode=False)
    cal_records = _simulate_slice(rng, bonds, cal_dates, "steep", sovereign_quotes, stress_mode=False)
    test_records = _simulate_slice(rng, bonds, test_dates, "inverted", sovereign_quotes, stress_mode=False)
    stress_records = _simulate_slice(rng, bonds, stress_dates, "crisis", sovereign_quotes, stress_mode=True)

    return SimulatedMarketDataset(
        bonds=bonds,
        sovereign_quotes=sovereign_quotes,
        train_records=train_records,
        calibration_records=cal_records,
        test_records=test_records,
        stress_records=stress_records,
    )
