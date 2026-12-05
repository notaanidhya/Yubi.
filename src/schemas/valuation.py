"""Canonical output contracts for valuation predictions, attribution, and calibration."""

import math
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.enums import LiquidityTier


class YieldInterval(BaseModel):
    """Calibrated yield and clean-price prediction interval at a target coverage level."""

    model_config = ConfigDict(frozen=True)

    confidence_level: float = Field(..., gt=0.0, lt=1.0)
    yield_low: float
    yield_high: float
    price_low: float = Field(..., gt=0.0)
    price_high: float = Field(..., gt=0.0)
    width_bps: float = Field(..., ge=0.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "YieldInterval":
        """Enforce non-inverted yield and price intervals with finite values."""
        vals = (
            self.yield_low,
            self.yield_high,
            self.price_low,
            self.price_high,
            self.width_bps,
        )
        if any(not math.isfinite(v) for v in vals):
            raise ValueError("YieldInterval contains non-finite values")
        if self.yield_low > self.yield_high + 1e-12:
            raise ValueError(
                f"Inverted yield interval: {self.yield_low} > {self.yield_high}"
            )
        if self.price_low > self.price_high + 1e-9:
            raise ValueError(
                f"Inverted price interval: {self.price_low} > {self.price_high}"
            )
        return self


class SpreadAttribution(BaseModel):
    """Additive yield decomposition separating curve, credit, ML residual, and liquidity."""

    model_config = ConfigDict(frozen=True)

    risk_free_yield: float
    matrix_spread: float = Field(..., ge=0.0)
    ml_residual_spread: float
    illiquidity_premium: float = Field(..., ge=0.0)
    total_yield: float


class ValuationPrediction(BaseModel):
    """Complete point valuation, risk Greeks, attribution, and calibrated uncertainty bands."""

    model_config = ConfigDict(frozen=True)

    isin: str
    as_of_date: date
    point_yield: float
    point_clean_price: float = Field(..., gt=0.0)
    point_dirty_price: float = Field(..., gt=0.0)
    accrued_interest: float = Field(..., ge=0.0)
    modified_duration: float = Field(..., ge=0.0)
    convexity: float = Field(..., ge=0.0)
    dv01: float = Field(..., ge=0.0)
    liquidity_tier: LiquidityTier
    ood_distance: float = Field(..., ge=0.0)
    staleness_multiplier: float = Field(..., ge=1.0)
    attribution: SpreadAttribution
    intervals: dict[float, YieldInterval]

    @model_validator(mode="after")
    def validate_point_inside_intervals(self) -> "ValuationPrediction":
        """Verify invariant that point estimate lies within every calibrated interval."""
        for lvl, iv in self.intervals.items():
            if not (iv.yield_low - 1e-12 <= self.point_yield <= iv.yield_high + 1e-12):
                raise ValueError(
                    f"Point yield {self.point_yield} outside {lvl:.0%} interval [{iv.yield_low}, {iv.yield_high}]"
                )
            if not (iv.price_low - 1e-9 <= self.point_clean_price <= iv.price_high + 1e-9):
                raise ValueError(
                    f"Point price {self.point_clean_price} outside {lvl:.0%} interval [{iv.price_low}, {iv.price_high}]"
                )
        return self


class CalibrationStratumMetric(BaseModel):
    """Empirical calibration summary for one Mondrian stratum or global aggregate."""

    model_config = ConfigDict(frozen=True)

    stratum: str
    sample_count: int = Field(..., ge=0)
    nominal_coverage: float = Field(..., gt=0.0, lt=1.0)
    empirical_coverage: float = Field(..., ge=0.0, le=1.0)
    mean_width_bps: float = Field(..., ge=0.0)
    winkler_score_bps: float = Field(..., ge=0.0)
