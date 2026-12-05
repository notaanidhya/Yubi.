"""Canonical input contracts for fixed-income instruments, curves, and trades."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.enums import (
    CouponFrequency,
    CreditRating,
    DayCountConvention,
    Sector,
    Seniority,
)


class BondTermSheet(BaseModel):
    """Immutable fixed-income instrument specification."""

    model_config = ConfigDict(frozen=True)

    isin: str = Field(..., min_length=4, max_length=32)
    issuer_id: str = Field(..., min_length=1, max_length=64)
    issue_date: date
    maturity_date: date
    face_value: float = Field(default=100.0, gt=0.0)
    coupon_rate: float = Field(..., ge=0.0, le=0.50)
    coupon_frequency: CouponFrequency = CouponFrequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT
    rating: CreditRating
    sector: Sector
    seniority: Seniority = Seniority.SENIOR_SECURED
    issue_size_cr: float = Field(default=250.0, gt=0.0)
    is_callable: bool = False
    is_putable: bool = False
    is_listed: bool = True
    issuer_leverage: float = Field(default=2.0, ge=0.0, le=50.0)
    interest_coverage: float = Field(default=3.5, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_dates(self) -> "BondTermSheet":
        """Ensure maturity strictly follows issue date."""
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})"
            )
        return self


class SovereignQuote(BaseModel):
    """Benchmark risk-free sovereign yield observation at a specific tenor."""

    model_config = ConfigDict(frozen=True)

    as_of_date: date
    tenor_years: float = Field(..., gt=0.0, le=50.0)
    yield_rate: float = Field(..., ge=-0.02, le=0.50)


class TradeObservation(BaseModel):
    """Observed historical secondary-market bond trade."""

    model_config = ConfigDict(frozen=True)

    trade_id: str = Field(..., min_length=1)
    isin: str = Field(..., min_length=4, max_length=32)
    trade_date: date
    clean_price: float = Field(..., gt=0.0)
    dirty_price: float | None = Field(default=None, gt=0.0)
    yield_to_maturity: float = Field(..., ge=-0.05, le=0.80)
    volume_cr: float = Field(..., gt=0.0)
    days_since_last_trade: float = Field(default=0.0, ge=0.0)


class ValuationRequest(BaseModel):
    """Single inference query for pricing an illiquid bond with calibrated uncertainty."""

    model_config = ConfigDict(frozen=True)

    as_of_date: date
    bond: BondTermSheet
    days_since_last_trade: float = Field(..., ge=0.0)
    trailing_30d_trade_count: int = Field(default=0, ge=0)
    trailing_30d_volume_cr: float = Field(default=0.0, ge=0.0)
    last_observed_yield: float | None = Field(default=None, ge=-0.05, le=0.80)
    confidence_levels: tuple[float, ...] = (0.50, 0.90, 0.95)

    @model_validator(mode="after")
    def validate_confidence_levels(self) -> "ValuationRequest":
        """Ensure requested confidence levels are valid probabilities in (0, 1)."""
        if not self.confidence_levels:
            raise ValueError("confidence_levels must not be empty")
        for alpha in self.confidence_levels:
            if not (0.0 < alpha < 1.0):
                raise ValueError(f"Confidence level {alpha} must lie strictly in (0, 1)")
        return self
