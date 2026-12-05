"""Nelson-Siegel-Svensson (NSS) sovereign benchmark yield curve fitter."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import minimize

from src.schemas.instruments import SovereignQuote


@dataclass(frozen=True, slots=True)
class NSSParams:
    """Six-parameter Nelson-Siegel-Svensson yield curve representation."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float


def _nss_design_matrix(tenors: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    """Evaluate NSS factor loadings for a 1D array of tenors (in years)."""
    t = np.maximum(np.asarray(tenors, dtype=np.float64), 1e-4)
    x1 = t / tau1
    x2 = t / tau2
    exp1 = np.exp(-x1)
    exp2 = np.exp(-x2)

    l1 = np.where(x1 < 1e-6, 1.0 - 0.5 * x1, (1.0 - exp1) / x1)
    l2 = l1 - exp1
    l3 = np.where(x2 < 1e-6, 0.5 * x2, (1.0 - exp2) / x2 - exp2)
    return np.column_stack([np.ones_like(t), l1, l2, l3])


def evaluate_nss(params: NSSParams, tenors: float | np.ndarray) -> float | np.ndarray:
    """Evaluate NSS yield curve at scalar or vectorized tenors."""
    scalar = np.ndim(tenors) == 0
    t_arr = np.atleast_1d(np.asarray(tenors, dtype=np.float64))
    design = _nss_design_matrix(t_arr, params.tau1, params.tau2)
    betas = np.array([params.beta0, params.beta1, params.beta2, params.beta3], dtype=np.float64)
    y = design @ betas
    return float(y[0]) if scalar else y


class SovereignCurve:
    """Bootstrapped sovereign yield curve supporting fast scalar and batch queries."""

    def __init__(self, as_of_date: date, params: NSSParams) -> None:
        self.as_of_date = as_of_date
        self.params = params

    @classmethod
    def fit(cls, quotes: Sequence[SovereignQuote], ridge: float = 1e-6) -> "SovereignCurve":
        """Fit NSS parameters via Variable Projection (closed-form beta + bounded tau search)."""
        if len(quotes) < 4:
            raise ValueError(f"At least 4 sovereign quotes required to fit NSS, got {len(quotes)}")

        as_of = quotes[0].as_of_date
        tenors = np.array([q.tenor_years for q in quotes], dtype=np.float64)
        yields = np.array([q.yield_rate for q in quotes], dtype=np.float64)

        reg_diag = np.diag([0.0, ridge, ridge, ridge])

        def solve_betas(tau1: float, tau2: float) -> tuple[np.ndarray, float]:
            design = _nss_design_matrix(tenors, tau1, tau2)
            lhs = design.T @ design + reg_diag
            rhs = design.T @ yields
            betas = np.linalg.solve(lhs, rhs)
            preds = design @ betas
            loss = float(np.mean((preds - yields) ** 2)) + 1e-9 * float(np.sum(betas[1:] ** 2))
            return betas, loss

        # Fast multi-start grid over (tau1, tau2) before local refinement
        best_tau = (1.5, 4.0)
        best_loss = float("inf")
        for t1 in (0.5, 1.2, 2.5, 5.0):
            for t2 in (1.5, 3.5, 7.0, 12.0):
                if abs(t1 - t2) < 0.25:
                    continue
                _, loss = solve_betas(t1, t2)
                if loss < best_loss:
                    best_loss = loss
                    best_tau = (t1, t2)

        def obj(log_taus: np.ndarray) -> float:
            t1, t2 = float(np.exp(log_taus[0])), float(np.exp(log_taus[1]))
            _, loss = solve_betas(t1, t2)
            return loss

        res = minimize(
            obj,
            x0=np.log(np.array(best_tau, dtype=np.float64)),
            bounds=[(np.log(0.15), np.log(15.0)), (np.log(0.25), np.log(25.0))],
            method="L-BFGS-B",
        )
        opt_tau1, opt_tau2 = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
        opt_betas, _ = solve_betas(opt_tau1, opt_tau2)

        params = NSSParams(
            beta0=float(opt_betas[0]),
            beta1=float(opt_betas[1]),
            beta2=float(opt_betas[2]),
            beta3=float(opt_betas[3]),
            tau1=opt_tau1,
            tau2=opt_tau2,
        )
        return cls(as_of_date=as_of, params=params)

    def yield_at(self, tenor_years: float | np.ndarray) -> float | np.ndarray:
        """Evaluate zero/benchmark sovereign yield at one or many tenors (in years)."""
        return evaluate_nss(self.params, tenor_years)

    def instantaneous_forward(self, tenor_years: float) -> float:
        """Evaluate analytical instantaneous forward rate f(T) = y(T) + T * y'(T)."""
        t = max(float(tenor_years), 1e-4)
        p = self.params
        e1 = np.exp(-t / p.tau1)
        e2 = np.exp(-t / p.tau2)
        return float(
            p.beta0
            + p.beta1 * e1
            + p.beta2 * (t / p.tau1) * e1
            + p.beta3 * (t / p.tau2) * e2
        )

    def fit_rmse_bps(self, quotes: Sequence[SovereignQuote]) -> float:
        """Compute root-mean-squared curve fit error in basis points."""
        tenors = np.array([q.tenor_years for q in quotes], dtype=np.float64)
        actual = np.array([q.yield_rate for q in quotes], dtype=np.float64)
        fitted = np.asarray(self.yield_at(tenors), dtype=np.float64)
        return float(np.sqrt(np.mean((fitted - actual) ** 2)) * 10_000.0)
