"""FastAPI inference service and static Workbench UI host."""

import time
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.calibration import (
    DEFAULT_QUANTILES,
    IlliquidBondValuationEngine,
    MondrianConformalCalibrator,
    QuantileSpreadModel,
)
from src.core import SovereignCurve
from src.features import (
    ComparableIndex,
    CreditSpreadMatrix,
    SpreadObservation,
    build_feature_matrix,
    records_to_requests_and_targets,
)
from src.pipeline.benchmarks import (
    HomoscedasticRidgeBaseline,
    comparison_to_dict,
    compute_stratum_breakdown,
    evaluate_engine_predictions,
    evaluate_uncalibrated_quantile_baseline,
    profile_engine_latency,
)
from src.schemas import (
    BondTermSheet,
    CouponFrequency,
    CreditRating,
    DayCountConvention,
    Sector,
    Seniority,
    ValuationPrediction,
    ValuationRequest,
)
from src.simulator import generate_market_dataset

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ValuatePayload(BaseModel):
    """Single-bond valuation payload supporting optional parallel curve shock."""

    request: ValuationRequest
    curve_shock_bps: float = Field(default=0.0, ge=-300.0, le=500.0)


class StressSweepPayload(BaseModel):
    """Staleness sweep payload for live epistemic interval curve inspection."""

    request: ValuationRequest
    curve_shock_bps: float = Field(default=0.0, ge=-300.0, le=500.0)
    staleness_grid: list[float] = Field(
        default_factory=lambda: [1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 180.0],
        min_length=2,
        max_length=15,
    )


class WorkbenchState:
    """In-memory fitted valuation engine, presets, and cached calibration report."""

    def __init__(
        self,
        engine: IlliquidBondValuationEngine,
        report: dict,
        latest_date: date,
    ) -> None:
        self.engine = engine
        self.report = report
        self.latest_date = latest_date


_STATE: WorkbenchState | None = None


def build_workbench_state(seed: int = 2026) -> WorkbenchState:
    """Fit full NSS + matrix + LightGBM + Mondrian CQR engine and benchmark summary."""
    t0 = time.perf_counter()
    ds = generate_market_dataset(seed=seed)
    curves_by_date = {dt: SovereignCurve.fit(quotes) for dt, quotes in ds.sovereign_quotes.items()}

    train_obs = [
        SpreadObservation(
            rating=r.bond.rating,
            sector=r.bond.sector,
            seniority=r.bond.seniority,
            tenor_years=max(0.05, (r.bond.maturity_date - r.as_of_date).days / 365.25),
            spread=r.observed_yield
            - float(
                curves_by_date[r.as_of_date].yield_at(
                    max(0.05, (r.bond.maturity_date - r.as_of_date).days / 365.25)
                )
            ),
            weight=1.0 / (1.0 + 0.05 * r.days_since_last_trade),
        )
        for r in ds.train_records
    ]
    spread_matrix = CreditSpreadMatrix.fit(train_obs)
    train_reqs, _, train_res = records_to_requests_and_targets(ds.train_records, curves_by_date, spread_matrix)
    cal_reqs, _, cal_res = records_to_requests_and_targets(ds.calibration_records, curves_by_date, spread_matrix)
    test_reqs, test_y, _ = records_to_requests_and_targets(ds.test_records, curves_by_date, spread_matrix)
    stress_reqs, stress_y, _ = records_to_requests_and_targets(ds.stress_records, curves_by_date, spread_matrix)

    comp_idx = ComparableIndex.fit(train_reqs, train_res)
    x_train = build_feature_matrix(train_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=True)
    x_cal = build_feature_matrix(cal_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)
    x_test = build_feature_matrix(test_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)
    x_stress = build_feature_matrix(stress_reqs, curves_by_date, spread_matrix, comp_idx, exclude_self=False)

    q_model = QuantileSpreadModel.fit(x_train, train_res, quantiles=DEFAULT_QUANTILES, seed=seed)
    calibrator = MondrianConformalCalibrator.fit(
        quantile_model=q_model,
        cal_features=x_cal,
        cal_residuals=cal_res,
        cal_requests=cal_reqs,
        confidence_levels=(0.50, 0.90, 0.95),
    )
    engine = IlliquidBondValuationEngine(
        curves_by_date=curves_by_date,
        spread_matrix=spread_matrix,
        comparable_index=comp_idx,
        calibrator=calibrator,
    )

    test_preds = engine.valuate_batch(test_reqs)
    stress_preds = engine.valuate_batch(stress_reqs)

    ridge_baseline = HomoscedasticRidgeBaseline.fit(x_train, train_res, x_cal, cal_res)
    import numpy as np

    test_base_y = (x_test["rf_yield"] + x_test["matrix_spread"]).to_numpy(dtype=np.float64)
    stress_base_y = (x_stress["rf_yield"] + x_stress["matrix_spread"]).to_numpy(dtype=np.float64)

    rows = [
        ridge_baseline.evaluate(x_test, test_base_y, test_y, name="Homoscedastic Ridge (Test)"),
        evaluate_uncalibrated_quantile_baseline(q_model, x_test, test_base_y, test_y, name="Uncalibrated LGBM (Test)"),
        evaluate_engine_predictions(test_preds, ds.test_records, model_name="Mondrian CQR + OOD (Test)"),
        ridge_baseline.evaluate(x_stress, stress_base_y, stress_y, name="Homoscedastic Ridge (Crisis)"),
        evaluate_engine_predictions(stress_preds, ds.stress_records, model_name="Mondrian CQR + OOD (Crisis)"),
    ]
    strata = compute_stratum_breakdown(test_preds, ds.test_records, confidence_level=0.90)
    latency = profile_engine_latency(engine, test_reqs, n_single_runs=40)
    total_runtime = time.perf_counter() - t0
    report = comparison_to_dict(rows=rows, strata=strata, latency=latency, total_runtime_sec=total_runtime)
    report["dataset_stats"] = {
        "total_records": ds.total_records,
        "train": len(ds.train_records),
        "calibration": len(ds.calibration_records),
        "test": len(ds.test_records),
        "stress": len(ds.stress_records),
    }

    latest_date = max(r.as_of_date for r in ds.test_records)
    return WorkbenchState(engine=engine, report=report, latest_date=latest_date)


def get_state() -> WorkbenchState:
    """Return cached WorkbenchState, building lazily on first access."""
    global _STATE
    if _STATE is None:
        _STATE = build_workbench_state(seed=2026)
    return _STATE


def _engine_with_shock(engine: IlliquidBondValuationEngine, curve_shock_bps: float) -> IlliquidBondValuationEngine:
    """Create a lightweight shallow-shocked engine copy without mutating shared curves."""
    if abs(curve_shock_bps) < 1e-9:
        return engine
    shift = curve_shock_bps / 10_000.0
    shocked_curves = {
        dt: SovereignCurve(
            as_of_date=curve.as_of_date,
            params=replace(curve.params, beta0=curve.params.beta0 + shift),
        )
        for dt, curve in engine.curves_by_date.items()
    }
    return IlliquidBondValuationEngine(
        curves_by_date=shocked_curves,
        spread_matrix=engine.spread_matrix,
        comparable_index=engine.comparable_index,
        calibrator=engine.calibrator,
    )


def _preset_requests(as_of: date) -> list[dict]:
    """Curated corporate bond archetypes spanning liquid AAA to dark OOD credit."""
    specs = [
        (
            "Liquid AAA PSU (3Y)",
            BondTermSheet(
                isin="INE101A07011",
                issuer_id="PSU_POWER_01",
                issue_date=as_of - timedelta(days=730),
                maturity_date=as_of + timedelta(days=1095),
                coupon_rate=0.0745,
                coupon_frequency=CouponFrequency.SEMI_ANNUAL,
                day_count=DayCountConvention.ACT_ACT,
                rating=CreditRating.AAA,
                sector=Sector.PSU_FINANCIAL,
                seniority=Seniority.SENIOR_SECURED,
                issue_size_cr=2500.0,
                issuer_leverage=1.4,
                interest_coverage=7.5,
            ),
            1.5,
            12,
            85.0,
        ),
        (
            "Thin AA- NBFC (4Y)",
            BondTermSheet(
                isin="INE204B07192",
                issuer_id="NBFC_FIN_09",
                issue_date=as_of - timedelta(days=540),
                maturity_date=as_of + timedelta(days=1460),
                coupon_rate=0.0915,
                coupon_frequency=CouponFrequency.QUARTERLY,
                day_count=DayCountConvention.ACT_365F,
                rating=CreditRating.AA_MINUS,
                sector=Sector.NBFC,
                seniority=Seniority.SENIOR_SECURED,
                issue_size_cr=450.0,
                is_callable=True,
                issuer_leverage=3.6,
                interest_coverage=2.9,
            ),
            16.0,
            2,
            9.5,
        ),
        (
            "Dark BBB Infra (6Y)",
            BondTermSheet(
                isin="INE509C08441",
                issuer_id="INFRA_ROAD_14",
                issue_date=as_of - timedelta(days=900),
                maturity_date=as_of + timedelta(days=2190),
                coupon_rate=0.1060,
                coupon_frequency=CouponFrequency.SEMI_ANNUAL,
                day_count=DayCountConvention.THIRTY_360_US,
                rating=CreditRating.BBB,
                sector=Sector.INFRASTRUCTURE,
                seniority=Seniority.SENIOR_UNSECURED,
                issue_size_cr=140.0,
                issuer_leverage=5.4,
                interest_coverage=1.8,
            ),
            78.0,
            0,
            0.0,
        ),
        (
            "Extreme Unlisted OOD (5Y)",
            BondTermSheet(
                isin="INE999Z09901",
                issuer_id="REALTY_OOD_99",
                issue_date=as_of - timedelta(days=365),
                maturity_date=as_of + timedelta(days=1825),
                coupon_rate=0.1290,
                coupon_frequency=CouponFrequency.ANNUAL,
                day_count=DayCountConvention.ACT_365F,
                rating=CreditRating.BB,
                sector=Sector.REAL_ESTATE,
                seniority=Seniority.SUBORDINATED,
                issue_size_cr=35.0,
                is_listed=False,
                issuer_leverage=12.5,
                interest_coverage=1.1,
            ),
            145.0,
            0,
            0.0,
        ),
    ]
    return [
        {
            "label": label,
            "request": ValuationRequest(
                as_of_date=as_of,
                bond=bond,
                days_since_last_trade=stale,
                trailing_30d_trade_count=cnt,
                trailing_30d_volume_cr=vol,
                confidence_levels=(0.50, 0.90, 0.95),
            ).model_dump(mode="json"),
        }
        for label, bond, stale, cnt, vol in specs
    ]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_state()
    yield


app = FastAPI(
    title="Yubi Fixed-Income Valuation & Conformal Calibration API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Workbench UI static asset missing")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    st = get_state()
    return {
        "status": "ok",
        "model": "NSS + CreditSpreadMatrix + LightGBM Quantiles + Mondrian CQR",
        "latest_as_of_date": st.latest_date.isoformat(),
        "dataset_stats": st.report["dataset_stats"],
        "latency_benchmark": st.report["latency_benchmark"],
    }


@app.get("/presets")
def presets() -> dict:
    st = get_state()
    return {
        "latest_as_of_date": st.latest_date.isoformat(),
        "presets": _preset_requests(st.latest_date),
    }


@app.get("/calibration-report")
def calibration_report() -> dict:
    return get_state().report


@app.post("/valuate", response_model=ValuationPrediction)
def valuate(payload: ValuatePayload) -> ValuationPrediction:
    st = get_state()
    eng = _engine_with_shock(st.engine, payload.curve_shock_bps)
    try:
        return eng.valuate_one(payload.request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/valuate/batch")
def valuate_batch(requests: list[ValuationRequest]) -> dict:
    st = get_state()
    if not requests:
        raise HTTPException(status_code=422, detail="requests list must not be empty")
    t0 = time.perf_counter()
    try:
        preds = st.engine.valuate_batch(requests)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "count": len(preds),
        "elapsed_ms": elapsed_ms,
        "predictions": [p.model_dump(mode="json") for p in preds],
    }


@app.post("/stress-test")
def stress_test(payload: StressSweepPayload) -> dict:
    st = get_state()
    eng = _engine_with_shock(st.engine, payload.curve_shock_bps)
    sweep_reqs = [
        payload.request.model_copy(update={"days_since_last_trade": float(days)})
        for days in sorted(set(payload.staleness_grid))
    ]
    try:
        preds = eng.valuate_batch(sweep_reqs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    points = [
        {
            "days_since_last_trade": req.days_since_last_trade,
            "liquidity_tier": pred.liquidity_tier.value,
            "point_yield": pred.point_yield,
            "point_clean_price": pred.point_clean_price,
            "yield_low_90": pred.intervals[0.90].yield_low,
            "yield_high_90": pred.intervals[0.90].yield_high,
            "width_90_bps": pred.intervals[0.90].width_bps,
            "width_95_bps": pred.intervals[0.95].width_bps,
            "staleness_multiplier": pred.staleness_multiplier,
        }
        for req, pred in zip(sweep_reqs, preds, strict=True)
    ]
    return {"isin": payload.request.bond.isin, "points": points}
