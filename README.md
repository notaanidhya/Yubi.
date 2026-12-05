# Illiquid Asset Valuation & Uncertainty Calibration

> **Yubi | Yubi Wealth — Engineering Campus Challenge (Problem Statement 2)**
>
> A deterministic fixed-income pricing and **Mondrian Conformalized Quantile Regression (CQR)** inference engine for non-actively traded corporate debt. Outputs fair clean/dirty prices, analytical Greeks, additive spread attribution, and distribution-free multi-level (`50% / 90% / 95%`) confidence intervals that widen monotonically with observation staleness and out-of-distribution (OOD) risk.

---

## System Architecture

The engine strictly separates **no-arbitrage fixed-income mathematics** from **residual ML & conformal uncertainty calibration**, preventing curve/price inversions while guaranteeing finite-sample conditional coverage across credit and liquidity regimes.

```mermaid
flowchart TB
    classDef ingest fill:#EDE9E0,stroke:#5B626B,stroke-width:1.5px,color:#1E242B
    classDef core fill:#E6F0EC,stroke:#1B5E4A,stroke-width:1.6px,color:#1E242B
    classDef ml fill:#E8EFF5,stroke:#2F5572,stroke-width:1.6px,color:#1E242B
    classDef cal fill:#F8EDE2,stroke:#B86B2B,stroke-width:1.6px,color:#1E242B
    classDef out fill:#FCFBF8,stroke:#1E242B,stroke-width:1.6px,color:#1E242B
    classDef stress fill:#F7E6E4,stroke:#A63A32,stroke-width:1.6px,color:#1E242B

    subgraph L1["1. Ingestion & Canonical Contracts"]
        A1["Multi-Regime Market Simulator\n(Normal / Steep / Inverted / Crisis)"]:::ingest
        A2["External Evaluation Loader\n(CSV / Parquet / JSON / JSONL)"]:::ingest
        B["Pydantic v2 Domain Schemas\n(BondTermSheet / SovereignQuote / ValuationRequest)"]:::ingest
        A1 --> B
        A2 --> B
    end

    subgraph L2["2. Deterministic Fixed-Income & Curve Kernel"]
        C["Day-Count & Schedule Engine\n(ACT/ACT ICMA & ISDA, 30/360, Stubs)"]:::core
        D["NSS Sovereign Curve Fitter\n(Variable Projection + L-BFGS-B)"]:::core
        E["BatchCashFlowTable Vectorized Pricer\n(Clean/Dirty Price, ModDur, Convexity, DV01)"]:::core
        B --> C
        B --> D
        C --> E
    end

    subgraph L3["3. Hierarchical Spread Surface & Quantile ML"]
        F["Empirical-Bayes Credit Spread Matrix\n(PAVA Monotonicity: AAA < ... < BB)"]:::ml
        G["Mahalanobis cKDTree Comparable Index\n(OOD Distance + Local Dispersion)"]:::ml
        H["7-Quantile CPU LightGBM Residuals\n(Chernozhukov Non-Crossing Sort)"]:::ml
        D --> F
        B --> G
        F --> H
        G --> H
    end

    subgraph L4["4. Mondrian Conformal Calibration & Attribution"]
        I["Mondrian CQR Calibrator\n(Rating Tier x Liquidity Bucket)"]:::cal
        J["Epistemic Staleness & OOD Multiplier\n+ Sovereign-Floor Upside Preservation"]:::cal
        K["Additive Attribution & Band Mapper\n(RF + Matrix + Illiquidity + ML Residual)"]:::cal
        H --> I
        I --> J
        J --> K
        E --> K
    end

    subgraph L5["5. Verification, Benchmarks & Serving"]
        L1_out["CLI Benchmark Runner\n(Coverage / Winkler90 / ECE / Latency)"]:::out
        L2_out["FastAPI Service & Workbench UI\n(Offline SVG Charts + Stress Sliders)"]:::out
        L3_out["Hypothesis & Crisis Stress Suite\n(30 Automated Property & Unit Tests)"]:::stress
        K --> L1_out
        K --> L2_out
        K --> L3_out
    end
```

---

## Quickstart & One-Command Execution (`< 30s`)

### 1. Run End-to-End Pipeline & Benchmarks
Executes full multi-regime simulation (`11,400` observations), NSS bootstrapping, matrix + LightGBM fitting, Mondrian CQR calibration, baseline comparators, crisis stress testing, and latency profiling in **~12.6 seconds** (exports `outputs/benchmark_report.json` and `outputs/benchmark_summary.md`):

```bash
# Local Python environment
make run
# or directly:
python -m src.pipeline.run --benchmark
```

```bash
# Reproducible container execution (non-root Debian slim, pinned deps)
docker build -t yubi-ps2-valuation:latest . && docker run --rm yubi-ps2-valuation:latest
```

### 2. Score External Unseen Evaluation Data
Drop `bonds.*`, `quotes.*`, and `requests.*` (`.parquet`, `.csv`, `.json`, or `.jsonl`) into any folder and run:

```bash
python -m src.pipeline.run --data-dir /path/to/eval_data --output-dir outputs
```
Outputs validated `ValuationPrediction` JSON records to `outputs/external_predictions.json`.

### 3. Run Automated Verification & Linting
```bash
pytest -v               # Full 30-test unit, Hypothesis property & adversarial stress suite
ruff check src tests    # Zero-warning static lint check
```

### 4. Launch Live Fixed-Income Workbench UI & REST API
```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** for the interactive editorial Fixed-Income Workbench UI (zero external JS CDN dependencies; works offline inside Docker).

---

## Mathematical Formulation & Design Highlights

Instead of predicting raw bond prices (which drift mechanically with accrued interest and remaining tenor), the engine decomposes fair yield additively:

$$\hat{y}_i = \underbrace{r_{\text{rf}}(T_i)}_{\text{NSS Sovereign Curve}} + \underbrace{s_{\text{matrix}}(\text{Rating}_i, \text{Sector}_i, T_i, \text{Seniority}_i)}_{\text{Monotonic Empirical-Bayes Matrix}} + \underbrace{\Delta s_{\text{ML}}(X_i)}_{\text{LightGBM Residual}}$$

1. **Variable-Projection NSS Curve (`src/core/curve.py`):** Solves linear factor loadings $(\beta_0, \beta_1, \beta_2, \beta_3)$ in closed form nested inside bounded multi-start `L-BFGS-B` over $(\tau_1, \tau_2)$, fitting clean curves to `< 0.25 bps` RMSE and noisy curves to `< 2.0 bps`.
2. **PAVA Monotonic Matrix (`src/features/matrix.py`):** Shrinks sparse `(Rating, Tenor)` cells toward global priors and projects across `AAA -> BB` and `Senior Secured -> Tier 2` via **Pool Adjacent Violators (PAVA)** to prevent noisy spread inversions.
3. **Cholesky-Whitened Mahalanobis Comparables (`src/features/comparables.py`):** Indexes historical bonds in whitened `(rating_rank, tenor, log_issue_size, leverage, coverage)` space using `scipy.spatial.cKDTree` to compute normalized `ood_distance` and local comparable residual dispersion.
4. **Staleness-Separated Mondrian CQR (`src/calibration/conformal.py`):**
   * Outer quantile boosters (`q != 0.50`) intentionally omit staleness columns so tree-split jitter cannot shrink dispersion on staler quotes.
   * Epistemic uncertainty scales smoothly via:
     $$s_i = 1 + 0.045 \ln(1 + \tau_i) + 0.20 \max\bigl(0,\; d_{\text{OOD}, i} - 1.25\bigr)$$
   * Normalized asymmetric nonconformity scores are calibrated separately per **`Rating Tier × Liquidity Tier`** Mondrian stratum (`LIQUID <= THIN <= DARK` monotonicity enforced) with hierarchical fallback (`stratum -> coarse_rating -> global`).
   * **Sovereign-Floor Upside Preservation (`src/calibration/attribution.py`):** When `yield_low` clips against the `rf + 2 bps` arbitrage floor, calibrated interval width is preserved on `yield_high` so coverage and staleness monotonicity remain intact.

---

## Verified Empirical Benchmarks

Measured end-to-end via `python -m src.pipeline.run --benchmark` (`seed=2026`, `11,400` time-ordered records: `5,400` train `normal` $\to$ `2,400` cal `steep` $\to$ `2,400` test `inverted` $\to$ `1,200` `crisis`):

### Model Comparison (Out-of-Time Test & Adversarial Crisis Shock)
| Model / Regime | MAE (bps) | RMSE (bps) | Cov 50% | Cov 90% | Cov 95% | MPIW90 (bps) | Winkler90 (bps) | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Homoscedastic Ridge (Test) | 29.77 | 48.81 | 70.7% | 91.0% | 93.8% | 151.41 | 243.30 | 0.0767 |
| Uncalibrated LGBM (Test) | 23.53 | 40.43 | 45.2% | 81.1% | 88.7% | 81.42 | 159.55 | 0.0664 |
| **Mondrian CQR + OOD (Test)** | **23.53** | **40.43** | **55.8%** | **93.8%** | **97.4%** | **168.72** | **192.47** | **0.0400** |
| Homoscedastic Ridge (Crisis) | 83.21 | 119.39 | 17.8% | 63.3% | 70.5% | 151.41 | 729.34 | 0.2781 |
| **Mondrian CQR + OOD (Crisis)** | **60.44** | **97.64** | **34.4%** | **79.5%** | **88.1%** | **261.43** | **376.87** | **0.1100** |

* **Key Takeaways:** Uncalibrated LightGBM undercovers (`81.1%` at 90% target); Ridge collapses during crisis shocks (`63.3%` cov, `729.34` Winkler90). Mondrian CQR achieves calibrated coverage across all targets (`ECE 0.0400`) and cuts **crisis Winkler90 by 48%** and **crisis ECE by 60%**.

### Conditional Stratum Audit (`90%` Nominal Target on Test Split)
| Mondrian Stratum | Count | Empirical Coverage | Mean Width (bps) | Winkler90 (bps) |
| :--- | ---: | ---: | ---: | ---: |
| `LIQ:LIQUID` ($\le 5\text{d}$) | 971 | 93.7% | 137.84 | 152.37 |
| `LIQ:THIN` ($5\text{--}30\text{d}$) | 801 | 94.1% | 166.87 | 196.00 |
| `LIQ:DARK` ($> 30\text{d}$) | 628 | 93.6% | 218.83 | 249.97 |
| `RATING:AAA` | 288 | 97.2% | 71.35 | 73.43 |
| `RATING:AA` | 871 | 92.4% | 75.31 | 88.62 |
| `RATING:A` | 810 | 94.1% | 162.37 | 185.59 |
| `RATING:BBB` | 372 | 93.0% | 312.29 | 382.16 |
| `RATING:SUB_IG` | 59 | 100.0% | 1205.08 | 1205.08 |

### Systems Performance
* **Total End-to-End Runtime:** `12.644s` (well under 180s challenge cutoff)
* **Single-Bond Inference Latency:** `2.265 ms` (`p50`) | `2.849 ms` (`p95`) | `3.441 ms` (`p99`)
* **Vectorized Batch Throughput:** `5,953.7 bonds/sec` (`2,400` bonds in `403.11 ms`)

---

## System Invariants & Test Coverage (`30` Automated Tests)

| Invariant / Domain Property | Enforcement Mechanism | Verification Suite |
| :--- | :--- | :--- |
| Yield-price inverse monotonicity & convexity | Street-Convention DCF + `Hypothesis` fuzzing | `tests/test_bond_math.py`, `tests/test_invariants.py` |
| Exact day-count & front-stub accrual parity | `ACT/ACT` ICMA/ISDA, `30/360`, `ACT/365F`, `ACT/360` | `tests/test_bond_math.py` |
| Strict rating & seniority spread monotonicity | PAVA isotonic projection across `AAA..BB` | `tests/test_curve_matrix.py`, `tests/test_invariants.py` |
| Zero quantile crossings | Chernozhukov row-wise rearrangement | `tests/test_quantile_model.py` |
| Point estimate inside every confidence band | Pydantic model validators + `Hypothesis` | `tests/test_schemas.py`, `tests/test_invariants.py` |
| Strict staleness & OOD interval widening | Staleness-separated CQR + sovereign-floor preservation | `tests/test_calibration.py`, `tests/test_invariants.py` |
| Crisis shocks, 1-day/25Y tenors, matured-bond errors | Stress simulator + fail-fast `ValueError` / HTTP `422` | `tests/test_adversarial.py`, `tests/test_api_perf.py` |

---

## REST API & Interactive Workbench UI

### Endpoints (`src/api/app.py`)
| Method & Path | Description |
| :--- | :--- |
| `GET /` | Serves the offline SVG **Fixed-Income Valuation Workbench UI** (`src/api/static/index.html`) |
| `GET /health` | Service readiness, model stack summary, dataset stats, and latency benchmarks |
| `GET /presets` | Four curated bond archetypes (*Liquid AAA PSU*, *Thin AA- NBFC*, *Dark BBB Infra*, *Extreme Unlisted OOD*) |
| `GET /calibration-report` | Full JSON benchmark report, reliability curve data, and stratum audit table |
| `POST /valuate` | Valuate a single `ValuationRequest` with optional `curve_shock_bps` (`[-300, +500]`) |
| `POST /valuate/batch` | Vectorized batch valuation returning predictions and elapsed `ms` |
| `POST /stress-test` | Evaluates staleness sweep (`1d -> 180d`) for live epistemic widening visualization |

<details>
<summary>Example <code>POST /valuate</code> Request</summary>

```bash
curl -X POST http://127.0.0.1:8000/valuate \
  -H "Content-Type: application/json" \
  -d '{
    "curve_shock_bps": 25.0,
    "request": {
      "as_of_date": "2026-06-22",
      "days_since_last_trade": 45.0,
      "trailing_30d_trade_count": 0,
      "trailing_30d_volume_cr": 0.0,
      "confidence_levels": [0.5, 0.9, 0.95],
      "bond": {
        "isin": "INE509C08441",
        "issuer_id": "INFRA_ROAD_14",
        "issue_date": "2024-01-05",
        "maturity_date": "2031-06-22",
        "face_value": 100.0,
        "coupon_rate": 0.106,
        "coupon_frequency": 2,
        "day_count": "30/360",
        "rating": "BBB",
        "sector": "INFRASTRUCTURE",
        "seniority": "SENIOR_UNSECURED",
        "issue_size_cr": 140.0,
        "issuer_leverage": 5.4,
        "interest_coverage": 1.8
      }
    }
  }'
```

</details>

---

## Repository Structure

```text
.
├── Dockerfile                   # Pinned python:3.12-slim non-root container (with libgomp1)
├── Makefile                     # make run | test | lint | bench | ui | docker-build | docker-run
├── pyproject.toml               # Pinned dependencies, pytest, and ruff configuration
├── README.md                    # System architecture, math, benchmarks, and usage guide
├── SUBMISSION.md                # Concise 766-word technical report & AI audit log
├── src/
│   ├── schemas/                 # Pydantic v2 contracts, enums, and CSV/Parquet/JSON loaders
│   ├── core/                    # Day-count engine, schedules, vectorized pricer, NSS curve fitter
│   ├── features/                # PAVA credit spread matrix and Mahalanobis comparable cKDTree
│   ├── simulator/               # Multi-regime illiquid bond generator and crisis stress scenarios
│   ├── calibration/             # LightGBM quantile models, Mondrian CQR, and spread attribution
│   ├── pipeline/                # Baseline comparators, proper scoring metrics, and CLI runner
│   └── api/                     # FastAPI service and offline SVG Valuation Workbench UI
└── tests/                       # 30 unit, Hypothesis property, adversarial, pipeline & API tests
```
