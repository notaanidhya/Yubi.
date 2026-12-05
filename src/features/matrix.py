"""Hierarchical Rating × Sector × Tenor credit-spread matrix with monotonic smoothing."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

from src.schemas.enums import CreditRating, Sector, Seniority

DEFAULT_TENOR_ANCHORS: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0)

# Domain-informed fallback spread priors (decimal yield over sovereign) for cold-start cells
_RATING_PRIOR_BASE: dict[int, float] = {
    1: 0.0045,   # AAA: 45 bps
    2: 0.0065,   # AA+: 65 bps
    3: 0.0085,   # AA: 85 bps
    4: 0.0110,   # AA-: 110 bps
    5: 0.0145,   # A+: 145 bps
    6: 0.0185,   # A: 185 bps
    7: 0.0230,   # A-: 230 bps
    8: 0.0290,   # BBB+: 290 bps
    9: 0.0360,   # BBB: 360 bps
    10: 0.0450,  # BBB-: 450 bps
    11: 0.0580,  # BB+: 580 bps
    12: 0.0750,  # BB: 750 bps
}

_SECTOR_PRIOR_OFFSET: dict[Sector, float] = {
    Sector.SOVEREIGN: -0.0040,
    Sector.PSU_FINANCIAL: -0.0010,
    Sector.BANKING: 0.0000,
    Sector.TELECOM_TECH: 0.0010,
    Sector.MANUFACTURING: 0.0015,
    Sector.ENERGY: 0.0015,
    Sector.INFRASTRUCTURE: 0.0025,
    Sector.NBFC: 0.0035,
    Sector.REAL_ESTATE: 0.0075,
}

_SENIORITY_PRIOR_OFFSET: dict[Seniority, float] = {
    Seniority.SENIOR_SECURED: 0.0,
    Seniority.SENIOR_UNSECURED: 0.0025,
    Seniority.SUBORDINATED: 0.0065,
    Seniority.TIER_2: 0.0085,
}


@dataclass(frozen=True, slots=True)
class SpreadObservation:
    """Single observed credit spread over the sovereign benchmark."""

    rating: CreditRating
    sector: Sector
    seniority: Seniority
    tenor_years: float
    spread: float
    weight: float = 1.0


def _pava_non_decreasing(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Project values onto the non-decreasing cone via Pool Adjacent Violators."""
    x = np.arange(len(values), dtype=np.float64)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    return np.asarray(iso.fit_transform(x, values, sample_weight=weights), dtype=np.float64)


class CreditSpreadMatrix:
    """Empirical-Bayes hierarchical credit-spread surface with strict rating monotonicity."""

    def __init__(
        self,
        tenor_anchors: tuple[float, ...],
        rating_tenor_grid: np.ndarray,
        sector_offsets: dict[Sector, float],
        seniority_offsets: dict[Seniority, float],
        min_spread: float = 0.0005,
    ) -> None:
        self.tenor_anchors = np.asarray(tenor_anchors, dtype=np.float64)
        self.rating_tenor_grid = rating_tenor_grid  # Shape (12, len(tenor_anchors))
        self.sector_offsets = sector_offsets
        self.seniority_offsets = seniority_offsets
        self.min_spread = min_spread

    @classmethod
    def fit(
        cls,
        observations: Sequence[SpreadObservation],
        tenor_anchors: tuple[float, ...] = DEFAULT_TENOR_ANCHORS,
        shrinkage_rating: float = 5.0,
        shrinkage_cell: float = 4.0,
        shrinkage_offset: float = 8.0,
        min_spread: float = 0.0005,
    ) -> "CreditSpreadMatrix":
        """Fit hierarchical rating × tenor surface and shrunk sector/seniority offsets."""
        anchors = np.asarray(tenor_anchors, dtype=np.float64)
        n_ratings = 12
        n_tenors = len(anchors)

        # Prior grid: rating base + mild positive term slope (8 bps per sqrt(year))
        prior_grid = np.zeros((n_ratings, n_tenors), dtype=np.float64)
        for r_idx in range(n_ratings):
            base = _RATING_PRIOR_BASE[r_idx + 1]
            prior_grid[r_idx, :] = base + 0.0008 * np.sqrt(anchors)

        if not observations:
            return cls(
                tenor_anchors=tenor_anchors,
                rating_tenor_grid=prior_grid,
                sector_offsets=dict(_SECTOR_PRIOR_OFFSET),
                seniority_offsets=dict(_SENIORITY_PRIOR_OFFSET),
                min_spread=min_spread,
            )

        ranks = np.array([obs.rating.numeric_rank() - 1 for obs in observations], dtype=np.int64)
        tenors = np.array([obs.tenor_years for obs in observations], dtype=np.float64)
        spreads = np.array([obs.spread for obs in observations], dtype=np.float64)
        weights = np.array([max(obs.weight, 1e-6) for obs in observations], dtype=np.float64)

        # Step 1: Rating-level shrunk means
        rating_means = np.array([_RATING_PRIOR_BASE[r + 1] for r in range(n_ratings)], dtype=np.float64)
        rating_weights = np.zeros(n_ratings, dtype=np.float64)
        for r in range(n_ratings):
            mask = ranks == r
            if np.any(mask):
                w_sum = float(np.sum(weights[mask]))
                emp = float(np.sum(weights[mask] * spreads[mask]) / w_sum)
                rating_means[r] = (w_sum * emp + shrinkage_rating * rating_means[r]) / (w_sum + shrinkage_rating)
                rating_weights[r] = w_sum
        rating_means = _pava_non_decreasing(rating_means, np.maximum(rating_weights, 1.0))

        # Step 2: (Rating × Tenor Anchor) matrix shrunk toward rating curve prior
        grid = np.zeros((n_ratings, n_tenors), dtype=np.float64)
        cell_weights = np.zeros((n_ratings, n_tenors), dtype=np.float64)

        # Map each observation's tenor smoothly to its nearest two anchors
        tenor_dists = np.abs(tenors[:, None] - anchors[None, :])
        nearest_idx = np.argmin(tenor_dists, axis=1)

        for r in range(n_ratings):
            for t_idx in range(n_tenors):
                prior_val = rating_means[r] + 0.0008 * (np.sqrt(anchors[t_idx]) - np.sqrt(3.0))
                mask = (ranks == r) & (nearest_idx == t_idx)
                if np.any(mask):
                    w_sum = float(np.sum(weights[mask]))
                    emp = float(np.sum(weights[mask] * spreads[mask]) / w_sum)
                    grid[r, t_idx] = (w_sum * emp + shrinkage_cell * prior_val) / (w_sum + shrinkage_cell)
                    cell_weights[r, t_idx] = w_sum
                else:
                    grid[r, t_idx] = prior_val
                    cell_weights[r, t_idx] = 0.25

        # Step 3: Enforce strict monotonicity across credit ratings at every tenor anchor
        for t_idx in range(n_tenors):
            projected = _pava_non_decreasing(grid[:, t_idx], np.maximum(cell_weights[:, t_idx], 0.25))
            # Enforce small strict notch floor (at least 0.5 bps per rating notch) so ties don't flatten
            for r in range(1, n_ratings):
                projected[r] = max(projected[r], projected[r - 1] + 5e-5)
            grid[:, t_idx] = np.maximum(projected, min_spread)

        # Step 4: Shrunk residual offsets by sector and seniority
        base_preds = np.array(
            [np.interp(obs.tenor_years, anchors, grid[obs.rating.numeric_rank() - 1]) for obs in observations],
            dtype=np.float64,
        )
        residuals = spreads - base_preds

        sector_offsets: dict[Sector, float] = {}
        for sec in Sector:
            mask = np.array([obs.sector is sec for obs in observations], dtype=bool)
            prior_off = _SECTOR_PRIOR_OFFSET[sec]
            if np.any(mask):
                w_sum = float(np.sum(weights[mask]))
                emp_off = float(np.sum(weights[mask] * residuals[mask]) / w_sum)
                sector_offsets[sec] = (w_sum * emp_off + shrinkage_offset * prior_off) / (w_sum + shrinkage_offset)
            else:
                sector_offsets[sec] = prior_off

        seniority_offsets: dict[Seniority, float] = {}
        for sen in Seniority:
            mask = np.array([obs.seniority is sen for obs in observations], dtype=bool)
            prior_off = _SENIORITY_PRIOR_OFFSET[sen]
            if np.any(mask):
                w_sum = float(np.sum(weights[mask]))
                emp_off = float(np.sum(weights[mask] * residuals[mask]) / w_sum)
                seniority_offsets[sen] = (w_sum * emp_off + shrinkage_offset * prior_off) / (w_sum + shrinkage_offset)
            else:
                seniority_offsets[sen] = prior_off

        # Guarantee seniority ordering: SENIOR_SECURED <= SENIOR_UNSECURED <= SUBORDINATED <= TIER_2
        sen_order = [Seniority.SENIOR_SECURED, Seniority.SENIOR_UNSECURED, Seniority.SUBORDINATED, Seniority.TIER_2]
        sen_vals = _pava_non_decreasing(np.array([seniority_offsets[s] for s in sen_order], dtype=np.float64))
        for s, v in zip(sen_order, sen_vals, strict=True):
            seniority_offsets[s] = float(v)

        return cls(
            tenor_anchors=tenor_anchors,
            rating_tenor_grid=grid,
            sector_offsets=sector_offsets,
            seniority_offsets=seniority_offsets,
            min_spread=min_spread,
        )

    def predict_spread(
        self,
        rating: CreditRating,
        sector: Sector,
        tenor_years: float,
        seniority: Seniority = Seniority.SENIOR_SECURED,
    ) -> float:
        """Predict monotonic matrix spread for a single instrument."""
        r_idx = rating.numeric_rank() - 1
        base = float(np.interp(tenor_years, self.tenor_anchors, self.rating_tenor_grid[r_idx]))
        total = base + self.sector_offsets[sector] + self.seniority_offsets[seniority]
        return max(self.min_spread, total)

    def predict_spread_batch(
        self,
        ratings: Sequence[CreditRating],
        sectors: Sequence[Sector],
        tenors: Sequence[float] | np.ndarray,
        seniorities: Sequence[Seniority] | None = None,
    ) -> np.ndarray:
        """Vectorized batch matrix spread evaluation."""
        if seniorities is None:
            seniorities = [Seniority.SENIOR_SECURED] * len(ratings)
        out = np.empty(len(ratings), dtype=np.float64)
        for i, (r, sec, t, sen) in enumerate(zip(ratings, sectors, tenors, seniorities, strict=True)):
            out[i] = self.predict_spread(r, sec, float(t), sen)
        return out
