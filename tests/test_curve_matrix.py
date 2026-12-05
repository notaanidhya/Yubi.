"""Phase 03 tests verifying NSS sovereign curve fitting and monotonic spread matrix."""

from datetime import date

import numpy as np
from src.core import NSSParams, SovereignCurve, evaluate_nss
from src.features import CreditSpreadMatrix, SpreadObservation
from src.schemas import CreditRating, Sector, Seniority, SovereignQuote


def test_nss_curve_fits_clean_and_inverted_regimes() -> None:
    as_of = date(2026, 6, 15)
    tenors = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]

    regimes = [
        # Normal upward-sloping curve
        NSSParams(beta0=0.074, beta1=-0.015, beta2=0.008, beta3=0.004, tau1=1.8, tau2=5.5),
        # Inverted / humped curve
        NSSParams(beta0=0.064, beta1=0.014, beta2=-0.012, beta3=0.006, tau1=1.2, tau2=4.0),
    ]
    for true_params in regimes:
        quotes = [
            SovereignQuote(
                as_of_date=as_of,
                tenor_years=t,
                yield_rate=float(evaluate_nss(true_params, t)),
            )
            for t in tenors
        ]
        fitted = SovereignCurve.fit(quotes)
        assert fitted.fit_rmse_bps(quotes) < 0.25
        # Out-of-sample interpolated tenor (4.25Y) matches within 0.5 bps
        err_bps = abs(float(fitted.yield_at(4.25)) - float(evaluate_nss(true_params, 4.25))) * 10_000.0
        assert err_bps < 0.5
        # Forward rate finite and positive
        assert 0.0 < fitted.instantaneous_forward(5.0) < 0.25


def test_nss_curve_smooth_under_noisy_quotes() -> None:
    rng = np.random.default_rng(42)
    as_of = date(2026, 6, 15)
    true_params = NSSParams(beta0=0.072, beta1=-0.012, beta2=0.005, beta3=0.002, tau1=1.5, tau2=5.0)
    tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0]
    quotes = [
        SovereignQuote(
            as_of_date=as_of,
            tenor_years=t,
            yield_rate=float(evaluate_nss(true_params, t) + rng.normal(0.0, 0.0001)),  # 1 bp noise
        )
        for t in tenors
    ]
    fitted = SovereignCurve.fit(quotes)
    assert fitted.fit_rmse_bps(quotes) < 2.0
    # Vectorized evaluation works cleanly
    grid = np.linspace(0.5, 20.0, 40)
    vals = np.asarray(fitted.yield_at(grid))
    assert vals.shape == (40,)
    assert np.all(np.isfinite(vals))


def test_credit_spread_matrix_enforces_strict_rating_and_seniority_monotonicity() -> None:
    # Deliberately inject inverted noisy spreads (AA+ wider than AA, BBB+ tighter than A-)
    observations = [
        SpreadObservation(CreditRating.AAA, Sector.PSU_FINANCIAL, Seniority.SENIOR_SECURED, 3.0, 0.0040, 2.0),
        SpreadObservation(CreditRating.AA_PLUS, Sector.NBFC, Seniority.SENIOR_SECURED, 3.0, 0.0150, 5.0),
        SpreadObservation(CreditRating.AA, Sector.NBFC, Seniority.SENIOR_SECURED, 3.0, 0.0090, 5.0),
        SpreadObservation(CreditRating.A_MINUS, Sector.MANUFACTURING, Seniority.SENIOR_SECURED, 5.0, 0.0380, 4.0),
        SpreadObservation(CreditRating.BBB_PLUS, Sector.MANUFACTURING, Seniority.SENIOR_SECURED, 5.0, 0.0220, 4.0),
        SpreadObservation(CreditRating.BBB, Sector.INFRASTRUCTURE, Seniority.SUBORDINATED, 7.0, 0.0480, 3.0),
    ]
    matrix = CreditSpreadMatrix.fit(observations)

    for sector in Sector:
        for tenor in (1.0, 3.0, 5.0, 10.0):
            spreads_by_rating = [
                matrix.predict_spread(rating, sector, tenor, Seniority.SENIOR_SECURED)
                for rating in CreditRating
            ]
            # Strictly positive & monotonically increasing from AAA -> BB
            assert all(s >= 0.0005 for s in spreads_by_rating)
            assert all(s1 < s2 for s1, s2 in zip(spreads_by_rating, spreads_by_rating[1:], strict=False))

    # Seniority monotonicity: SENIOR_SECURED <= SENIOR_UNSECURED <= SUBORDINATED <= TIER_2
    sen_spreads = [
        matrix.predict_spread(CreditRating.AA, Sector.BANKING, 5.0, sen)
        for sen in (
            Seniority.SENIOR_SECURED,
            Seniority.SENIOR_UNSECURED,
            Seniority.SUBORDINATED,
            Seniority.TIER_2,
        )
    ]
    assert all(s1 <= s2 for s1, s2 in zip(sen_spreads, sen_spreads[1:], strict=False))

    # Cold-start empty matrix falls back to monotonic domain priors
    cold_matrix = CreditSpreadMatrix.fit([])
    batch = cold_matrix.predict_spread_batch(
        [CreditRating.AAA, CreditRating.A, CreditRating.BBB],
        [Sector.BANKING, Sector.BANKING, Sector.BANKING],
        [3.0, 3.0, 3.0],
    )
    assert batch[0] < batch[1] < batch[2]
