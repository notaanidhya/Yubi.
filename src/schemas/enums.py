"""Domain enumerations for fixed-income instruments and stratification."""

from enum import Enum, StrEnum


class DayCountConvention(StrEnum):
    """Supported market day-count conventions for accrued interest and discounting."""

    ACT_ACT = "ACT/ACT"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360"
    THIRTY_E_360 = "30E/360"


class CouponFrequency(int, Enum):
    """Coupon payments per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class CreditRating(StrEnum):
    """Long-term domestic credit rating scale ordered from lowest to highest credit risk."""

    AAA = "AAA"
    AA_PLUS = "AA+"
    AA = "AA"
    AA_MINUS = "AA-"
    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    BBB_PLUS = "BBB+"
    BBB = "BBB"
    BBB_MINUS = "BBB-"
    BB_PLUS = "BB+"
    BB = "BB"

    def numeric_rank(self) -> int:
        """Return monotonic ordinal rank (1 = AAA lowest risk, 12 = BB highest risk)."""
        order = {
            CreditRating.AAA: 1,
            CreditRating.AA_PLUS: 2,
            CreditRating.AA: 3,
            CreditRating.AA_MINUS: 4,
            CreditRating.A_PLUS: 5,
            CreditRating.A: 6,
            CreditRating.A_MINUS: 7,
            CreditRating.BBB_PLUS: 8,
            CreditRating.BBB: 9,
            CreditRating.BBB_MINUS: 10,
            CreditRating.BB_PLUS: 11,
            CreditRating.BB: 12,
        }
        return order[self]

    def coarse_tier(self) -> str:
        """Return coarse rating bucket for Mondrian conformal stratification."""
        if self is CreditRating.AAA:
            return "AAA"
        if self in {CreditRating.AA_PLUS, CreditRating.AA, CreditRating.AA_MINUS}:
            return "AA"
        if self in {CreditRating.A_PLUS, CreditRating.A, CreditRating.A_MINUS}:
            return "A"
        if self in {CreditRating.BBB_PLUS, CreditRating.BBB, CreditRating.BBB_MINUS}:
            return "BBB"
        return "SUB_IG"


class Sector(StrEnum):
    """Issuer industry classification aligned with Indian/EM corporate debt markets."""

    SOVEREIGN = "SOVEREIGN"
    PSU_FINANCIAL = "PSU_FINANCIAL"
    BANKING = "BANKING"
    NBFC = "NBFC"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    MANUFACTURING = "MANUFACTURING"
    ENERGY = "ENERGY"
    TELECOM_TECH = "TELECOM_TECH"
    REAL_ESTATE = "REAL_ESTATE"


class Seniority(StrEnum):
    """Claim seniority in issuer capital structure."""

    SENIOR_SECURED = "SENIOR_SECURED"
    SENIOR_UNSECURED = "SENIOR_UNSECURED"
    SUBORDINATED = "SUBORDINATED"
    TIER_2 = "TIER_2"


class LiquidityTier(StrEnum):
    """Trade-activity liquidity strata derived from observation staleness."""

    LIQUID = "LIQUID"   # <= 5 days since last trade
    THIN = "THIN"       # 5 < days <= 30
    DARK = "DARK"       # > 30 days since last trade

    @classmethod
    def from_staleness(cls, days_since_last_trade: float) -> "LiquidityTier":
        """Map staleness in calendar days to its canonical liquidity stratum."""
        if days_since_last_trade <= 5.0:
            return cls.LIQUID
        if days_since_last_trade <= 30.0:
            return cls.THIN
        return cls.DARK
