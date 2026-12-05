* **Submission Header:** Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
* **Candidate Name:** Aanidhya Patidar
* **Institution & Roll Identifier:** VIT Bhopal | 23BAI10642
* **GitHub Repository Link:** https://github.com/notaanidhya/Yubi.
* **Target Commit Hash:** a002d13 (codebase freeze; final metadata commit on main)

#### 1. Problem Definition
Corporate debt markets suffer from severe trading sparsity: most bonds trade infrequently ("thin" or "dark" liquidity), causing raw price ML models to fail or invert no-arbitrage laws. We infer fair clean/dirty prices and yields for illiquid fixed-income instruments alongside distribution-free confidence intervals calibrated across credit, liquidity, and out-of-distribution (OOD) risk.

#### 2. Solution Approach with usecase
Wealth managers and OBPP/PMS desks value illiquid NCDs via:
1. Submitting a `BondTermSheet` (`rating`, `sector`, `seniority`, `coupon`, `day_count`, `maturity`, `leverage`) and staleness (`days_since_last_trade`).
2. Fitting the day's **Nelson-Siegel-Svensson (NSS)** sovereign curve and monotonic `CreditSpreadMatrix` anchor.
3. Querying Cholesky-whitened **Mahalanobis comparable trades** to score local dispersion and normalized `ood_distance`.
4. Predicting residual quantiles and calibrating `[50%, 90%, 95%]` bands via **Mondrian Conformalized Quantile Regression (CQR)** with epistemic staleness/OOD multipliers.
5. Mapping calibrated yields deterministically to clean/dirty price intervals, Greeks (`ModDur`, `Convexity`, `DV01`), and an additive spread waterfall.

**Trade-off:** Decomposing spreads over a deterministic fixed-income kernel avoids black-box arbitrage violations and guarantees strict rating/staleness monotonicity.

#### 3. User Interface Design wherever applicable
Served at `GET /` via FastAPI (`src/api/static/index.html`) in a light alabaster-and-pine editorial layout (`Newsreader`, `IBM Plex Sans`, tabular `IBM Plex Mono`) with zero external JS CDN dependencies:
- **Left Rail:** Four bond presets (`Liquid AAA PSU` to `Extreme Unlisted OOD`), term-sheet controls, and staleness/curve-shock sliders.
- **Right Canvas:** Four-cell KPI strip, **Yield Attribution Waterfall**, nested `50%/90%/95%` intervals, live **Epistemic Staleness Curve (`1d -> 180d`)**, **Reliability Diagram**, and **Mondrian Stratum Audit Table**.

#### 4. System Architecture & Technical Approach
Fair yield is modeled additively as $\hat{y}_i = r_{\text{rf}}(T_i) + s_{\text{matrix}}(r_i, \text{sec}_i, T_i) + \Delta s_{\text{ML}}(X_i)$ and discounted via Street-Convention cash flows (`BatchCashFlowTable`).
- **Curve & Matrix (`src/core/`, `src/features/`):** Variable-Projection NSS solves $\beta_0..\beta_3$ in closed form inside bounded `L-BFGS-B` over $(\tau_1,\tau_2)$. Empirical-Bayes matrix cells apply **Pool Adjacent Violators (PAVA)** isotonic smoothing across `AAA..BB`.
- **ML & Mondrian CQR (`src/calibration/`):** Seven CPU `LightGBM` quantile regressors (`120` trees, `n_jobs=4`) with Chernozhukov rearrangement eliminate crossings. Outer models omit staleness features so base dispersion scales smoothly via $s_i = 1 + 0.045\ln(1+\tau_i) + 0.20\max(0, d_{\text{OOD},i}-1.25)$ and stratified `Rating × Liquidity` conformal quantiles $Q_g$.

#### 5. Invariants, Concurrency & Edge Conditions
Verified via `pytest` + `Hypothesis` fuzzing (`28` tests):
- **Arbitrage & Monotonicity:** Inverse yield-price ordering; `AAA < ... < BB` matrix spreads; nested bands (`50% <= 90% <= 95%`) containing the point estimate; sovereign-floor (`rf + 2 bps`) upside width preservation.
- **Epistemic Honesty:** Within-rating `LIQUID <= THIN <= DARK` enforcement + staleness-separated outer quantiles guarantee intervals widen strictly with staleness and `ood_distance`.
- **Edge Cases:** Front stubs, zero-coupon bonds, `1-day` maturity, `30/360` month-ends, extreme OOD (`32x` leverage), and fail-fast `ValueError` / HTTP `422` on matured bonds.

#### 6. Empirical Benchmarks & Performance Metrics
Evaluated on `11,400` time-ordered multi-regime observations (`5,400` train `normal`, `2,400` cal `steep`, `2,400` test `inverted`, `1,200` `crisis`, `seed=2026`):
- **Test Performance:** `Mondrian CQR (Ours)` achieves **`23.53 bps` MAE** (vs. `29.77 bps` Ridge), **`0.0400` ECE** (vs. `0.0664` Uncalibrated LGBM, `0.0767` Ridge), **`192.47` Winkler90** (vs. `243.30` Ridge), and **`55.8% / 93.8% / 97.4%`** coverage at `50%/90%/95%` (`>= 84%` across every `LIQUID/THIN/DARK` stratum). Uncalibrated LGBM undercovers (`81.1%` at `90%`).
- **Crisis Shock:** Ridge collapses (`63.3%` 90%-cov, `729.34` Winkler90, `0.2781` ECE); Mondrian CQR expands bands (`168.7 -> 261.4 bps`), cutting **Winkler90 by 48% (`376.87`)** and **ECE by 60% (`0.1100`)**.
- **Speed:** CLI runtime **`12.644s`**; single-bond latency **`2.265 ms` (`p50`) / `3.441 ms` (`p99`)**; batch throughput **`5,953.7 bonds/sec`**.

#### 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** CPU `LightGBM` + split CQR yields `< 5s` training and deterministic calibration instead of slow Bayesian neural nets/MCMC.
- **10x Bottlenecks & Remediation:** At `10x` scale (`100k+` bonds/snapshot), Python schedule construction in `BatchCashFlowTable` and single-process `cKDTree` saturate CPU. Remediation: compile schedules into Rust/`PyO3`, cache `(ISIN, date)` tensors, shard LightGBM behind gRPC workers, and stream via DuckDB/Arrow.

#### 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Antigravity agentic IDE (Gemini-series model) for modular scaffolding, `Hypothesis` tests, and docs.
- **Diagnosed Bugs & Fixes:**
  1. *ICMA Stub Day-Count Bug:* Initial schedule generation passed `(acc_start, acc_end)` as the `ACT/ACT` reference period for short front stubs, inflating a 3-month stub coupon (`~2.25`) to `4.5`. Fixed by using the notional regular period `(_subtract_months(acc_end, 12//freq), acc_end)`.
  2. *Staleness Width Inversion:* `Hypothesis` fuzzing exposed `0.37–1.2 bps` band shrinkage from LightGBM `log_staleness` splits and sovereign-floor left-clipping. Fixed by removing staleness from outer quantile models and preserving calibrated width on the upside.
