# Illiquid Asset Valuation & Uncertainty Calibration (Yubi Challenge — PS 2)

Deterministic fixed-income pricing and **Mondrian Conformalized Quantile Regression (CQR)** engine for non-actively traded corporate bonds. Outputs fair clean/dirty prices, analytical Greeks, additive spread attribution, and mathematically calibrated multi-level (`50% / 90% / 95%`) confidence intervals that widen monotonically with observation staleness and out-of-distribution (OOD) risk.

---

## One-Command Execution (< 30 Seconds)

Run the full end-to-end pipeline (multi-regime market generation, Nelson-Siegel-Svensson curve bootstrapping, hierarchical spread matrix, Mahalanobis comparable lookup, 7-quantile LightGBM, Mondrian CQR calibration, baseline comparisons, crisis stress evaluation, and latency profiling):

```bash
# Local environment
make run
# or directly:
python -m src.pipeline.run --benchmark
```

```bash
# Containerized execution (reproducible, zero host setup)
docker build -t yubi-ps2-valuation . && docker run --rm yubi-ps2-valuation
```

### Additional Commands
* **Run Full Test & Invariant Suite (`28` tests incl. `Hypothesis` fuzzing):** `pytest -q` (or `make test`)
* **Launch Interactive Workbench UI + REST API (`http://127.0.0.1:8000`):** `make ui` (or `uvicorn src.api.app:app --host 127.0.0.1 --port 8000`)
* **Score Unseen External Evaluation Data (`CSV / Parquet / JSON`):**
  ```bash
  python -m src.pipeline.run --data-dir /path/to/eval_data --output-dir outputs
  ```
  Expects `bonds.*`, `quotes.*`, and `requests.*` inside `--data-dir`; writes `outputs/external_predictions.json`.

---

## Architecture & Execution Flow

1. **Canonical Contracts (`src/schemas/`):** Immutable Pydantic v2 term-sheet, curve, trade, and valuation contracts enforcing date validity, finite metrics, and point-inside-interval invariants, plus `.csv` / `.parquet` / `.json` / `.jsonl` loaders.
2. **Deterministic Fixed-Income Kernel (`src/core/`):** Exact `ACT/ACT` (ICMA & ISDA), `ACT/365F`, `ACT/360`, `30/360`, and `30E/360` day-count conventions; backward coupon schedules with stub handling; Newton-Raphson + Brent YTM solver; vectorized `BatchCashFlowTable` pricing; and Variable-Projection **Nelson-Siegel-Svensson (NSS)** sovereign curve bootstrapping.
3. **Hierarchical Matrix & Mahalanobis Comparables (`src/features/`):** Empirical-Bayes `Rating × Sector × Tenor` spread matrix projected onto the monotonic cone (`AAA < ... < BB`) via Pool Adjacent Violators (PAVA), plus a Cholesky-whitened `cKDTree` comparable index producing normalized Mahalanobis `ood_distance`.
4. **Quantile ML & Mondrian CQR (`src/calibration/`):** Residual LightGBM quantile regressors (`q02.5..q97.5`) with Chernozhukov non-crossing rearrangement; staleness-separated outer dispersion calibrated per `Rating Tier × Liquidity Tier` (`LIQUID <= THIN <= DARK`) with epistemic OOD/staleness scaling and sovereign-floor width preservation.
5. **Benchmarks & Workbench UI (`src/pipeline/`, `src/api/`):** Compares against Homoscedastic Ridge and Uncalibrated LightGBM baselines on MAE, Coverage, MPIW, Winkler Score, CRPS, and ECE, and serves a zero-build offline SVG Fixed-Income Workbench UI.
