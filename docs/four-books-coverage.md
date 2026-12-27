# Four-Books Expressiveness Coverage & Minimal Primitive Closure (`v0.1` Milestone)

> **Goal:** `.num` must be able to express, type-check, reference-evaluate, compile, and diagnose every model family in:
> 1. **SR2** — McElreath, *Statistical Rethinking* (2nd ed.)
> 2. **BDA3** — Gelman et al., *Bayesian Data Analysis* (3rd ed.)
> 3. **ROS** — Gelman, Hill & Vehtari, *Regression and Other Stories*
> 4. **BW** — Gelman, Vehtari, Simpson et al., *Bayesian Workflow* (book / arXiv:2011.01808)

All statuses below are grounded directly in the current codebase:
- Level 1 IR & checker: [numenomics-model/src/lib.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-model/src/lib.rs), [types.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-model/src/types.rs), [expr.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-model/src/expr.rs), [factor.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-model/src/factor.rs)
- Surface AST & lowering: [numenomics-syntax/src/ast.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-syntax/src/ast.rs), [lower.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-syntax/src/lower.rs)
- Reference interpreter: [numenomics-ref/src/math.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-ref/src/math.rs), [eval.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-ref/src/eval.rs)
- Pass 4/6 lowering & runtime: [numenomics-passes/src/logquad.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-passes/src/logquad.rs), [runtime.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-passes/src/runtime.rs)
- Effect handlers & diagnostics: [numenomics-lower/src/effects.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-lower/src/effects.rs), [numenomics-diag/src/psis.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-diag/src/psis.rs)
- Existing legacy solver assets: [numenomics-ir/src/ode.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-ir/src/ode.rs) (note: the existing Boost-exact `Rk45` solver lives in `numenomics-ir`, not `numenomics-kernels`), [numenomics-ir/src/wiener.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-ir/src/wiener.rs)

> **Key Audit Finding — Layer Skew Is Bigger Than IR Gaps:**
> `DistFamily` already declares **25 distributions** and `Support` already declares **10 supports**, yet end-to-end execution lags sharply behind the IR:
> - `numenomics-ref` implements **24/25** `DistFamily` variants (missing `LkjCorrChol`).
> - `PriorPredictive` (`effects.rs`) implements **23/25** `DistFamily` variants (missing `MvNormalPrec`, `LkjCorrChol`).
> - `numenomics-passes/src/runtime.rs` (Pass 6 `ReducedPosterior`) implements only **5/25** surviving scalar priors (`Normal`, `HalfNormal`, `HalfCauchy`, `Exponential`, `StudentT`) and only **4/9** bijectors (`Identity`, `LowerExp`, `UpperNegExp`, `IntervalLogit`; vector bijectors `OrderedExp`, `Simplex`, `ZeroSum`, `CholCorr`, `SpdChol` return an error).
>
> Closing the four books therefore requires **far fewer new IR primitives than expected**: mostly (a) finishing runtime/bijector/ref parity for types already in `numenomics-model`, plus (b) a compact closure set of ~12 distributions, ~1 support, ~10 builtins/kernels, and ~4 workflow drivers.

---

## Status Legend

- **`Supported Today`** — Expressible in `.num`, represented in `Model` IR, and evaluated by `numenomics-ref` (with any Pass 6 runtime caveats noted explicitly).
- **`In Progress (Gate 4)`** — Actively being landed by concurrent Gate 4 work (`| trunc(lo, hi)`, `| cens(lo, hi)`, `mi()`, Pass 5 non-centering).
- **`Gap (...)`** — Missing one or more IR, syntax, reference-math, or runtime primitives; exact minimal primitive named inline.

---

## 1. Book-by-Book Model Family Matrix

### 1.1 Statistical Rethinking, 2nd Ed. (McElreath)

| Model Family | SR2 Ch. | Status | Exact Notes / Primitive Needed |
| :--- | :---: | :--- | :--- |
| Linear / multiple regression, interactions, polynomial terms | 4–5 | `Supported Today` | `normal`, `@`, `plate`, `emit`. Pass 4 collapses Gaussian-Gaussian; Pass 6 supports `Normal`/`HalfNormal`/`HalfCauchy`/`Exponential`/`StudentT`. |
| B-splines (cherry blossoms, basis expansion) | 4 | `Gap (builtin)` | Basis matrix `B` can be passed as `Data` today; native `.num` expression needs `b_spline(x, knots, degree)` (or stdlib data helper). |
| Measurement error (known SE on `y` and `x`) | 15 | `In Progress (Gate 4)` | Hand-written latent `x_true ~ normal(...)` works today; missing-data `mi()` + `normal` measurement-error submodel landing in Gate 4. |
| Missing data imputation (`mi()`) | 15 | `In Progress (Gate 4)` | `mi()` typed missingness landing in Gate 4. |
| Binomial & logistic GLMs (aggregated & Bernoulli) | 11 | `Supported Today` (ref) / `Gap` (runtime) | `binomial`, `binomial_logit`, `bernoulli`, `bernoulli_logit` exist in IR + `ref` + `PriorPredictive`; missing from `passes/src/runtime.rs`. |
| Poisson & log-link count GLMs | 11 | `Supported Today` (ref) / `Gap` (runtime) | `poisson`, `poisson_log` exist in IR + `ref` + `PriorPredictive`; missing from `passes/src/runtime.rs`. |
| Multinomial / categorical & softmax regression | 11 | `Supported Today` (ref) / `Gap` (runtime) | `categorical`, `categorical_logit`, `simplex` exist in IR + `ref`; missing `multinomial`, `multinomial_logit`, `softmax(x)`, and `Simplex` runtime bijector. |
| Negative Binomial / Gamma-Poisson overdispersion | 12 | `Gap (dist)` | Need `neg_binomial_2(mu, phi)` & `neg_binomial_2_log(eta, phi)` (and `beta_binomial(n, alpha, beta)` / `beta_binomial_logit` for SR2 Ch. 12 UCBadmit). |
| Zero-inflated & hurdle count/continuous models | 12 | `Gap (op/dist)` | Need `log_mix(p, lp1, lp2)` (or `zi_poisson`, `zi_neg_binomial_2`, `hurdle_poisson`, `hurdle_gamma`) with `select`. |
| Ordered logistic (cumulative logit cutpoints) | 12 | `Gap (dist + runtime)` | `ordered[K]` exists in IR/syntax/Pass 6 descriptor; need `ordered_logistic(eta, cutpoints)` (and `ordered_probit`), plus `OrderedExp` runtime bijector. |
| Monotonic ordered categorical predictors (`dirichlet` + cumulative simplex) | 12 | `Gap (op + runtime)` | `dirichlet` & `simplex` exist in IR + `ref`; need `cumsum(v, Dim)` (or `prefix_sum` via `scan_all`) and `Simplex` runtime bijector. |
| Multilevel varying intercepts (centered & non-centered) | 13 | `Supported Today` / `In Progress (Gate 4)` | Centered works end-to-end with Pass 4 `LogQuad` collapse; automatic Pass 5 non-centering (`alpha` chart) landing in Gate 4. |
| Cross-classified hierarchical models (multiple `Set` dims) | 13 | `Supported Today` | Multiple `index[Dim][Obs]` maps supported cleanly by typing. |
| Varying slopes with LKJ Cholesky correlations | 14 | `Gap (ref + runtime + op)` | `chol_corr[K]`, `lkj_corr_chol`, `mv_normal_chol` exist in IR/syntax, **but** `lkj_corr_chol` is missing from `numenomics-ref` & `PriorPredictive`, `CholCorr` bijector is missing from `passes/src/runtime.rs`, and `diag_pre_multiply(sigma, L)` / `cholesky(A)` are missing. |
| Social network dyads (symmetric paired varying effects) | 14 | `Gap (ref + runtime)` | Same LKJ + `diag_pre_multiply` dependency; also benefits from `zero_sum[D]` runtime bijector or pair indexing. |
| Instrumental variables (correlated residuals via `mv_normal_chol`) | 14 | `Gap (ref + runtime)` | Same `mv_normal_chol` + `lkj_corr_chol` runtime gap. |
| Gaussian Processes (spatial distance kernel, islands/Oceanic) | 14 | `Gap (runtime + dist_mat)` | `LinOp::Kernel` (`Rbf`, `Matern32`, `Matern52`, `Linear`) exists in IR + syntax; need `cov_exp_quad` / `cov_matern` matrix eval from precomputed distance matrix `dist_mat`, plus `L1`/`exp` kernel (`GpKernel::Exp` / Ornstein-Uhlenbeck) for SR2 Ch. 14 oceanic tools & phylogenetic trees. |
| Phylogenetic regression (Brownian motion & OU / L1 kernel) | 14 | `Gap (kernel)` | Need `GpKernel::OrnsteinUhlenbeck` (exponential kernel `eta^2 * exp(-d / rho)`) and `mv_normal_chol` runtime lowering. |
| Truncated & censored survival / waiting-time (Austin cats) | 11–12 | `In Progress (Gate 4)` + `Gap (dist)` | `\| trunc(lo, hi)` & `\| cens(lo, hi)` landing in Gate 4; need `gamma`/`exponential`/`weibull` `lcdf`/`lccdf` kernels and `weibull(alpha, sigma)` dist. |
| ODE / mechanistic population dynamics (Lotka-Volterra) | 16 | `Gap (kernel + syntax)` | Reuse existing `numenomics-ir/src/ode.rs` Boost-exact `Rk45` via registered `ode_rk45` kernel; add `ode_bdf` for stiff ODEs. |
| Generalized linear latent / state-space / HMM (SR2 Ch. 16 notes) | 16 | `Supported Today` (ref) / `Gap (Pass 3)` | `finite[State]`, `categorical`, `scan`/`scan_all`, guarded `select` work in IR + `ref` (with `N30` lag checks); Pass 3 exact HMM forward-backward elimination pending. |
| Prior/posterior predictive checks, PSIS-LOO, WAIC | 7, 11–16 | `Supported Today` (partial) | `PriorPredictive`, `PointwiseLogLik` exist in `effects.rs`, `compute_hz_psis` exists in `numenomics-diag/src/psis.rs`; needs CLI/MCP wiring + `waic` helper + `loo_compare`. |

### 1.2 Bayesian Data Analysis, 3rd Ed. (Gelman et al.)

| Model Family | BDA3 Ch. | Status | Exact Notes / Primitive Needed |
| :--- | :---: | :--- | :--- |
| Conjugate Beta-Binomial, Gamma-Poisson, Normal-Normal, Dirichlet-Multinomial | 2–3 | `Supported Today` (except multinomial) | `beta`, `binomial`, `gamma`, `poisson`, `normal`, `dirichlet` in IR + `ref`; need `multinomial` + non-Gaussian conjugate notes / runtime parity. |
| Bioassay (2D logistic regression) & generalized linear models | 3, 16 | `Supported Today` (ref) / `Gap` (runtime) | `binomial_logit` in IR + `ref`; missing from `passes/src/runtime.rs`. |
| Hierarchical Normal (Eight Schools), centered & non-centered | 5 | `Supported Today` / `In Progress (Gate 4)` | Hero Gate 2/3 model (`10,003 → 3 → 10,003`); Pass 5 auto-non-centering landing in Gate 4. |
| Hierarchical Beta-Binomial (rat tumors) | 5 | `Gap (runtime)` | Expressible in IR + `ref` (`beta`, `binomial`); missing `beta` / `binomial` in `passes/src/runtime.rs` and `beta_binomial` closed-form marginalized dist. |
| Robust regression with Student-t likelihood (Newcomb, heavy tails) | 17 | `Supported Today` | `student_t` is in IR, `ref`, `PriorPredictive`, AND `passes/src/runtime.rs`. |
| Censored & truncated observations (rounding, Type I/II censoring) | 8, 18 | `In Progress (Gate 4)` | `\| trunc(lo, hi)` and `\| cens(lo, hi)` landing in Gate 4. |
| Finite mixture models / marginalized discrete latents (reaction times, schizophrenia) | 22 | `Gap (op)` | Requires `log_mix(theta, lp1, lp2)` / log-sum-exp mixture factor for continuous/multivariate mixtures; `ReduceOp::LogSumExp` exists for tensor reductions. |
| Missing data & selection models (MAR / MNAR) | 8, 18 | `In Progress (Gate 4)` | `mi()` landing in Gate 4; MNAR needs `log_mix` / joint selection likelihood. |
| Multivariate Normal with Inverse-Wishart / LKJ covariance (and scaled-inv-χ²) | 3, 15, 19 | `Gap (dist + ref + runtime)` | `mv_normal`, `mv_normal_chol`, `mv_normal_prec` exist in IR + `ref`; need `scaled_inv_chi_square(nu, s)` (or `inv_gamma(nu/2, nu*s^2/2)` alias), `wishart` / `inv_wishart` (optional if LKJ-preferred, needed for literal BDA3 reproduction), `lkj_corr_chol` in `ref`/runtime. |
| Linear / ridge / horseshoe / sparse regression (regularized horseshoe) | 14, 15 | `Supported Today` (ref) / `Gap` (runtime) | `half_cauchy`, `half_student_t`, `normal` exist in IR + `ref`; `half_student_t` missing from `passes/src/runtime.rs`. |
| Generalized Additive Models / basis splines (BDA3 Ch. 20) | 20 | `Gap (builtin)` | Needs `b_spline(x, knots, degree)` (or data-side spline matrix) + random-walk second-difference prior (`normal` on `diff2` or `LinOp::Sparse` ICAR/RW2). |
| Gaussian Processes (births, election forecasting, periodic + spectral) | 21 | `Gap (kernel + runtime)` | `Rbf`, `Matern32`, `Matern52`, `Linear` exist; need `GpKernel::Periodic` (exp-sine-squared) & `GpKernel::OrnsteinUhlenbeck` + `mv_normal_chol` runtime lowering. |
| Dirichlet Process / stick-breaking nonparametric Bayes (truncated) | 23 | `Gap (op + runtime)` | Expressible via truncated stick-breaking `beta` + `log_sum_exp` + `cumsum`/`scan` once `log_mix` and `beta` runtime lowering exist. |
| Spatial models (CAR / ICAR / BYM2) | 21 (App.) | `Gap (LinOp + runtime)` | `LinOp::Sparse` & `zero_sum[D]` exist in IR; need `ZeroSum` runtime bijector and `icar_normal(phi, node1, node2)` helper/potential. |
| Non-linear ODE / PK/PD compartmental models (theophylline, drug kinetics) | 19 | `Gap (kernel)` | Reuse `numenomics-ir/src/ode.rs` (`Rk45`); add `ode_bdf` for stiff PK/PD systems. |
| Directional / circular / unit-vector models | 1–3, 22 | `Gap (support + dist)` | Need `UnitVector(DimId)` support + `von_mises(mu, kappa)` (optional low priority; BDA3 mentions sparingly). |
| Posterior predictive checks, DIC, WAIC, LOO-CV, model averaging (stacking) | 6–7 | `Supported Today` (partial) | `PointwiseLogLik` & `compute_hz_psis` exist; need `waic`, `loo_stacking` weights helper, and CLI/MCP wiring. |
| Non-conjugate / multi-modal / funnel diagnostics (`R-hat`, `ESS`, divergences) | 11–12 | `Supported Today` | `numenomics-diag` (`rhat.rs`, `ess.rs`, `split.rs`, `cascade_audit.rs`) + Cascade sampler. |

### 1.3 Regression and Other Stories (Gelman, Hill & Vehtari)

| Model Family | ROS Ch. | Status | Exact Notes / Primitive Needed |
| :--- | :---: | :--- | :--- |
| Linear regression with `normal`, `uniform`, default weakly informative priors | 6–10 | `Supported Today` | Fully supported in IR, `ref`, and Pass 4/6. |
| Robust linear regression (`student_t` errors) | 15 | `Supported Today` | `student_t` supported end-to-end across all layers. |
| Logistic regression (wells, voting, binary outcomes) | 13–14 | `Supported Today` (ref) / `Gap` (runtime) | `bernoulli_logit` / `binomial_logit` in IR + `ref`; missing from `passes/src/runtime.rs`. |
| Probit regression (`Phi` / `Phi_approx` link) | 13, 15 | `Gap (op)` | Need `normal_cdf(x)` / `probit(x)` (`Phi`) & `Phi_approx` in `MapOp` + `ref` + `runtime`. |
| Poisson & Negative Binomial count regression (roach study, exposure offset) | 15 | `Gap (dist + runtime)` | `poisson_log` + log-exposure offset works in IR + `ref`; need `neg_binomial_2_log` (roaches!) and runtime lowering. |
| Ordered logistic & probit regression (storable votes) | 15 | `Gap (dist + runtime)` | Need `ordered_logistic`, `ordered_probit`, `OrderedExp` runtime bijector. |
| Log-normal / log-transformed positive regression (earnings) | 12 | `Supported Today` (ref) / `Gap` (runtime) | `log_normal` exists in IR + `ref` + `PriorPredictive`; missing from `passes/src/runtime.rs`. |
| Hurdle / two-stage regression (positive continuous outcomes) | 15 | `Gap (op + dist)` | Needs `select` + `log_mix` (or `bernoulli_logit` + `log_normal` conditional on `y > 0`). |
| Missing data & simple/multiple imputation | 17 | `In Progress (Gate 4)` | `mi()` landing in Gate 4. |
| Causal inference, potential outcomes, `do()` interventions, propensity/matching | 18–21 | `Supported Today` | `Condition` (`do`) handler exists in [effects.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-lower/src/effects.rs#L334) + `emit` for ATE/ATT. |
| Multilevel regression & Poststratification (MRP) | 17, 22 | `Supported Today` (partial) | Hierarchical `Set` dims + `emit` work; needs unseen-group `predict(fit, poststrat_df)` & `.numfit` artifact persistence. |
| Out-of-sample prediction, `posterior_epred`, `posterior_predict`, `LOO-CV` | 9, 11 | `Supported Today` (partial) | `PriorPredictive` + `PointwiseLogLik` + `compute_hz_psis`; needs unified `predict(fit, newdata)` (including posterior predictive draw loop). |

### 1.4 Bayesian Workflow (Gelman, Vehtari, Simpson et al.)

| Workflow / Model Family | BW Theme | Status | Exact Notes / Primitive Needed |
| :--- | :---: | :--- | :--- |
| Prior predictive simulation (`PriorPredictive`) | §2.4 | `Supported Today` | Exists in `effects.rs` + `numenomics-cli` MCP (`num_prior_predictive`); add `LkjCorrChol` & `MvNormalPrec` sampling parity. |
| Simulation-Based Calibration (SBC) & rank histograms | §3.2 | `Gap (workflow)` | Needs `SbcRunner` over `PriorPredictive` → `sample` → rank/ECDF uniformity test (`numenomics sbc --json` + MCP tool). |
| Fake-data simulation & parameter recovery checks | §2.3 | `Supported Today` (manual) | Composable from `PriorPredictive` + `sample`; automate inside `SbcRunner` / `numenomics-diag`. |
| Posterior predictive checks (PPC, test stats `T(y)`) | §2.5, §4.1 | `Supported Today` (partial) | `emit` + `PriorPredictive`; need posterior-conditional predictive generator `PosteriorPredictive::sample(&model, &data, &draws)`. |
| Pointwise `log_lik` & PSIS-LOO / `k-hat` diagnostics | §4.2, §5 | `Supported Today` (partial) | `PointwiseLogLik` + `compute_hz_psis` exist; need CLI/MCP `loo` command + `k_hat > 0.7` moment-matching / exact-LOO warning hooks. |
| K-fold CV & exact LOO fallback for high Pareto `k` | §5.2 | `Gap (workflow)` | Add `kfold_cv` wrapper reusing `Model` conditioning / mask data arg. |
| Non-centering vs centered comparison (Eight Schools funnel) | §3.1, §6 | `In Progress (Gate 4)` | Pass 5 auto-non-centering (`alpha` chart) landing in Gate 4; `numenomics explain` already reports pass decisions. |
| Multimodality, weak identifiability, label switching (GMMs, mixture models) | §7 | `Gap (op + workflow)` | Needs `log_mix` (for marginalized mixtures), `ordered[K]` runtime bijector (for identifiability ordering); Cascade already ships basin discovery. |
| Divergences, tree depth, `E-BFMI`, `R-hat`, `ESS` attribution | §3.1, §4 | `Supported Today` | `numenomics-diag` + `Outcome::Fault` with `SourceSpan` attribution. |
| ODE workflow (Lotka-Volterra, SIR epidemic model, planetary motion) | §1, §6 | `Gap (kernel)` | Reuse `numenomics-ir/src/ode.rs` (`Rk45`) + add `ode_bdf` for stiff SIR/PK/PD models. |
| Censored, truncated, & missing-data case studies | §6 | `In Progress (Gate 4)` | `\| trunc`, `\| cens`, `mi()` landing in Gate 4. |
| Time-series / AR(1) / state-space / random walk forecasting | §6, §8 | `Supported Today` (ref) / `Gap (runtime + Pass 4)` | `Seq` dims, `scan`/`scan_all`, `LinOp::StateSpace` exist in IR + `ref`; need `StateSpace` Kalman lowering in Pass 4 & runtime. |
| Model comparison, stacking, & Bayesian model averaging | §8 | `Gap (workflow)` | Needs `loo_compare` (ELPD diff + SE) and `stacking_weights` in `numenomics-diag`. |
| Sub-model debugging via `optimize=0..7` and `numenomics bisect` | §3 | `Supported Today` | Already exposed in `numenomics-cli` ([lib.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-cli/src/lib.rs#L156-L165)). |

---

## 2. Minimal Primitive Closure Set

This is the **smallest greenfield addition** to `numenomics-model` / `numenomics-syntax` / `numenomics-ref` / `numenomics-passes` / `numenomics-lower` / `numenomics-diag` that closes **100%** of all four books without bloating the IR.

### 2.1 Supports & Types (`numenomics-model/src/types.rs` + `factor.rs`)

| Support / Type | Status | Action Needed |
| :--- | :--- | :--- |
| `Real`, `Lower(ExprId)`, `Upper(ExprId)`, `Interval(ExprId, ExprId)` | `Already in IR` + `runtime` | Keep; verify expression-bound (param-dependent) `Lower`/`Upper`/`Interval` in `runtime.rs`. |
| `Ordered(DimId)` | `Already in IR` | Add `OrderedExp` inverse/log-det/VJP in `numenomics-passes/src/runtime.rs`. |
| `Simplex(DimId)` | `Already in IR` | Add `Simplex` (stick-breaking *or* Stan sum-to-zero softmax — match RFC-000 parity note!) in `runtime.rs`. |
| `ZeroSum(DimId)` | `Already in IR` | Add `ZeroSum` isometric Helmert bijection in `runtime.rs`. |
| `CholCorr(DimId)` | `Already in IR` | Add `CholCorr` (tanh-stick-breaking CPC) bijection in `runtime.rs`. |
| `Spd(DimId)` (`cov_matrix[K]` alias) | `Already in IR` | Add `SpdChol` bijection in `runtime.rs`; add optional `.num` syntax alias `cov_matrix[K]` → `Spd(K)`. |
| `Finite(DimId)` | `Already in IR` | Implement Pass 3 treewidth-gated exact sum-product / HMM elimination. |
| `UnitVector(DimId)` | **Missing** | **Add** `Support::UnitVector(DimId)` + `BijectorKind::UnitVector { dim }` (needed only for spherical/directional BDA3 models). |
| `CorrMatrix(DimId)` | **Derived** | Do **not** bloat `Support`: represent as deterministic `L @ L^T` from `chol_corr[K]` (or emit alias). |
| `PositiveOrdered(DimId)` | **Derived** | Do **not** bloat `Support`: lower `.num` sugar `positive_ordered[K]` to `Lower(0)` + `Ordered(K)` or `cumsum(positive)`. |

### 2.2 Distributions (`numenomics-model/src/factor.rs` + `ref` + `effects` + `passes`)

**Already in `DistFamily` (25) — DO NOT re-add; finish parity across layers:**

| Layer | Missing From Already-Declared `DistFamily` Variants |
| :--- | :--- |
| `numenomics-ref` (`math.rs` + `eval.rs`) | `LkjCorrChol` (1 missing) |
| `PriorPredictive` (`effects.rs`) | `MvNormalPrec`, `LkjCorrChol` (2 missing) |
| `passes/src/runtime.rs` (Pass 6) | `HalfStudentT`, `Cauchy`, `Gamma`, `InvGamma`, `Beta`, `Uniform`, `LogNormal`, `Bernoulli`, `BernoulliLogit`, `Binomial`, `BinomialLogit`, `Poisson`, `PoissonLog`, `Categorical`, `CategoricalLogit`, `Dirichlet`, `MvNormal`, `MvNormalChol`, `MvNormalPrec`, `LkjCorrChol` (20 missing — route through shared VJP table instead of hand-coding each!) |

**Genuinely new `DistFamily` variants needed (12 total, covering 100% of all 4 books):**

| New `DistFamily` | Arity | Event Rank | Discrete? | Books Unlocked |
| :--- | :---: | :---: | :---: | :--- |
| `weibull(alpha, sigma)` | 2 | 0 | No | SR2 Ch. 11/12 survival, BW |
| `scaled_inv_chi_square(nu, s)` | 2 | 0 | No | BDA3 Ch. 3, 5, 14, 15 (or desugar to `inv_gamma(nu/2, nu*s^2/2)`) |
| `neg_binomial_2(mu, phi)` | 2 | 0 | Yes | SR2 Ch. 12, ROS Ch. 15 |
| `neg_binomial_2_log(eta, phi)` | 2 | 0 | Yes | SR2 Ch. 12, ROS Ch. 15 (roaches!) |
| `beta_binomial(n, alpha, beta)` | 3 | 0 | Yes | SR2 Ch. 12, BDA3 Ch. 5 (rat tumors) |
| `beta_binomial_logit(n, eta, phi)` | 3 | 0 | Yes | SR2 Ch. 12 (parameterized dispersion) |
| `multinomial(probs)` | 1 | 1 | Yes | SR2 Ch. 11, BDA3 Ch. 3 (Dirichlet-Multinomial) |
| `multinomial_logit(logits)` | 1 | 1 | Yes | SR2 Ch. 11, BDA3 Ch. 16 |
| `ordered_logistic(eta, c)` | 2 | 0 | Yes | SR2 Ch. 12, ROS Ch. 15 (cutpoints `ordered[K-1]`) |
| `ordered_probit(eta, c)` | 2 | 0 | Yes | ROS Ch. 15 |
| `wiener(alpha, ndt, beta, delta)` | 4 | 0 | No | Reuse existing [numenomics-ir/src/wiener.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-ir/src/wiener.rs) (optional bonus, already paid for!) |
| `lkj_corr(eta)` | 1 | 2 | No | Optional convenience; prefer `lkj_corr_chol` as canonical |

> **Design Note — Zero-Inflated / Hurdle / Finite Mixtures:** Do **not** explode `DistFamily` with `zi_poisson`, `zi_neg_binomial_2`, `hurdle_poisson`, `hurdle_gamma`, `hurdle_lognormal`, `gmm_normal`, etc. A single **`log_mix(p, lp1, lp2)`** primitive (plus `Dist::lcdf`/`Dist::lccdf` from Gate 4) expresses every zero-inflated, hurdle, and K-component finite mixture cleanly—while keeping `DistFamily` small and auditable!
>
> **Note on `inv_wishart` / `wishart`:** Modern Stan, SR2, ROS, and BW standardize on `lkj_corr_chol` + scale vector. Only add `inv_wishart(nu, S)` if literal BDA3 Ch. 3/15 reproduction tests require it (low priority, Wave 3).

### 2.3 Operators, Kernels & Builtins (`expr.rs` + `syntax/src/lower.rs` + `ref`)

**Already present (no IR change needed):**
- `log_sum_exp(x, Dim)` — already `ReduceOp::LogSumExp`!
- `inv_logit(x)` — already aliased to `MapOp::Sigmoid` in [lower.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-syntax/src/lower.rs#L1371)!
- `rbf`, `matern32`, `matern52`, `linear_kernel` — already `GpKernel` variants in `LinOp::Kernel`!
- `select(cond, a, b)` — already guarded `MapOp::Select`!

**Minimal additions needed:**

| Primitive | IR Representation | Why Needed |
| :--- | :--- | :--- |
| `log_mix(p, lp1, lp2)` | `MapOp::LogMix` (3-ary) **or** `log_sum_exp([log(p)+lp1, log1p(-p)+lp2])` sugar | Zero-inflated, hurdle, and marginalized finite mixtures (SR2 Ch. 12, BDA3 Ch. 22, ROS Ch. 15, BW §7). |
| `softmax(x, Dim)` | Lowered sugar (`exp(x - max) / sum(...)`) or `KernelId("softmax")` | Multinomial / categorical probabilities & monotonic predictors (SR2 Ch. 11–12). |
| `cumsum(x, Dim)` | Lowered via `ExprKind::Scan` (`ScanOutput::All`) | Monotonic predictors `sum(delta[1..k])`, stick-breaking DP (SR2 Ch. 12, BDA3 Ch. 23). |
| `normal_cdf(x)` (`Phi`) & `Phi_approx(x)` | `MapOp::NormalCdf` + `MapOp::PhiApprox` (or `KernelId`) | Probit & ordered probit regression (ROS Ch. 13/15), censoring/truncation foundations. |
| `lgamma(x)` / `log1p_exp(x)` / `log_diff_exp(a, b)` | `MapOp` | Numerically stable custom potentials, truncation `log(cdf(hi) - cdf(lo))`, `beta_binomial`. |
| `cholesky(A)` & `diag_pre_multiply(s, L)` | `ExprKind::Call(KernelId)` (with VJP!) | Non-centered `diag_pre_multiply(sigma, L_corr) @ z` for varying slopes & dyads (SR2 Ch. 14). |
| `GpKernel::OrnsteinUhlenbeck` & `GpKernel::Periodic` | Extend `GpKernel` enum (+ precomputed distance-matrix overload) | Phylogenetic OU / oceanic islands (SR2 Ch. 14) and periodic GPs (BDA3 Ch. 21 births). |
| `cov_exp_quad(x, alpha, rho)` / `cov_exp_quad_dist(D, alpha, rho)` | Syntax aliases / `LinOp::Kernel` lowering | Familiar Stan/Rethinking GP surface syntax; distance-matrix overload for spatial/phylo trees. |
| `b_spline(x, knots, degree)` | `KernelId("b_spline")` (Data-stage constant fold!) | B-splines & GAMs (SR2 Ch. 4, BDA3 Ch. 20) — zero runtime param-stage AD cost when knots are Data! |
| `ode_rk45(rhs, y0, t0, ts, theta, tol)` | `KernelId("ode_rk45")` reusing [numenomics-ir/src/ode.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-ir/src/ode.rs) | Lotka-Volterra (SR2 Ch. 16, BW), SIR epidemics (BW), non-stiff PK/PD (BDA3 Ch. 19). |
| `ode_bdf(...)` | `KernelId("ode_bdf")` (Wave 3) | Stiff PK/PD & epidemic ODEs (BDA3 Ch. 19, BW). |
| `dist_lcdf` / `dist_lccdf` | Gate 4 (`In Progress`) | Truncation `\| trunc(lo, hi)` and censoring `\| cens(lo, hi)`. |

### 2.4 Workflow Primitives (`numenomics-lower` + `numenomics-diag` + `numenomics-cli`)

| Primitive | Current Status | Action Needed |
| :--- | :--- | :--- |
| `PriorPredictive` | `Supported Today` ([effects.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-lower/src/effects.rs#L37)) | Add `MvNormalPrec` & `LkjCorrChol` + new Wave 1/2 dist samplers. |
| `PointwiseLogLik` | `Supported Today` ([effects.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-lower/src/effects.rs#L251)) | Support `\| trunc`, `\| cens`, `log_mix` observed factors; expose via CLI/MCP `num_loo`. |
| `Condition` (`do` / counterfactual) | `Supported Today` ([effects.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-lower/src/effects.rs#L334)) | Wire into R/Python bindings. |
| `compute_hz_psis` (PSIS-LOO) | `Supported Today` ([psis.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-diag/src/psis.rs)) | Add `waic`, `loo_compare` (ELPD diff + SE), and `stacking_weights` helpers; expose `numenomics loo --json`. |
| `PosteriorPredictive` & `predict(fit, newdata)` | **Gap** | Evaluate `Model` observed dists + `emit` (including MRP poststratification & unseen hierarchical groups drawn from the conditional prior). |
| `.numfit` artifact serialization | **Gap** (RFC-001 §2) | Bundle `model_hash`, bound metadata, draws, `explain()` plan, and `log_lik` summary for offline `predict()` / `loo()`. |
| `SbcRunner` (Simulation-Based Calibration) | **Gap** | Automate `PriorPredictive` → `sample` → rank statistic & ECDF uniformity test (`numenomics sbc --json` + MCP tool). |
| `kfold_cv` wrapper | **Gap** | Mask-based K-fold ELPD fallback when PSIS `k_hat >= 0.7`. |

---

## 3. Prioritized Implementation Waves (Gate 4.5 → Gate 5)

| Wave | Milestone | Scope & Owning Crates | Unlocks | Hard Exit Criterion |
| :---: | :---: | :--- | :--- | :--- |
| **Wave 1** | **Gate 4.5a** (GLM & Parity Closure) | Close `passes/src/runtime.rs` to cover all 25 existing `DistFamily` + 4 vector bijectors (`OrderedExp`, `Simplex`, `ZeroSum`, `CholCorr`); add `LkjCorrChol` to `ref` & `effects`; add `diag_pre_multiply`, `cholesky`, `softmax`, `cumsum`, `normal_cdf`/`Phi_approx`, `log_diff_exp`. | ~85% of SR2, ROS, and BDA3 (every GLM, varying slopes, LKJ, dyads, monotonic predictors, horseshoe, Dirichlet). | Zero `UnsupportedOperation` on all Wave 1 golden `.num` models across `ref`, `PriorPredictive`, and `ReducedPosterior`. |
| **Wave 2** | **Gate 4.5b** (Discrete-Count, Mixtures & Workflow) | Add `neg_binomial_2(_log)`, `beta_binomial(_logit)`, `multinomial(_logit)`, `ordered_logistic`, `ordered_probit`, `weibull`, `scaled_inv_chi_square`, and `log_mix` (with `lcdf`/`lccdf` from Gate 4). Ship `PosteriorPredictive`, `.numfit`, `predict(fit, newdata)` (MRP), `loo`/`waic`/`loo_compare`/`stacking_weights` CLI+MCP commands, and `SbcRunner`. | **100% of ROS**, **100% of non-ODE SR2**, **100% of BW workflow primitives**. | All count/mixture/ordered/survival models match `ref` & analytic moments; SBC rank uniformity passes on Eight Schools & logistic regression; MRP `emit` works on unseen strata. |
| **Wave 3** | **Gate 5a** (Spatial, Phylo, Splines & State-Space) | Add `GpKernel::OrnsteinUhlenbeck`, `GpKernel::Periodic`, precomputed distance-matrix GP lowering, `b_spline` Data-stage kernel, `UnitVector` support (if BDA3 directional required), Pass 3 exact HMM elimination, and Pass 4 `LinOp::StateSpace` Kalman collapse. | Remaining SR2 Ch. 14/16, BDA3 Ch. 20–21, BW time-series/HMM models. | Exact log-density match vs `ref` + certificate check on HMM and Kalman; GP spatial/phylo models recover hyperparameters on simulated data. |
| **Wave 4** | **Gate 5b** (ODEs & Optional Legacy Dists) | Promote [numenomics-ir/src/ode.rs](file:///home/m0hawk/.t3/worktrees/numenomics/feat-numenomics-ppl-v2-eebad559a0ed6538/numenomics/crates/numenomics-ir/src/ode.rs) (`Rk45`) behind `KernelId("ode_rk45")` with recorded adjoints; add `ode_bdf` for stiff PK/PD/SIR; optional `wiener` & `inv_wishart`. | **100% of all four books** (Lotka-Volterra, SIR, PK/PD, DDM). | Lynx-Hare Lotka-Volterra and SIR `.num` models match `numenomics-ir` `Rk45` reference to machine precision and recover posterior parameters. |

---

## 4. 30-Model Golden Corpus Checklist

Target path: `numenomics/conformance/four_books/<NN>_<name>.num`. Every model must pass: (1) `numenomics check`, (2) `numenomics-ref` evaluation, (3) `PriorPredictive` + `PointwiseLogLik`, (4) `ReducedPosterior` / Cascade sampling & `numenomics audit`, and (5) SBC or analytic/reference check.

### Statistical Rethinking 2e (10 models)
- [ ] `01_sr2_howell_height.num` — Linear regression with `normal` + `uniform`/`half_normal` priors (Ch. 4) — *Wave 1*
- [ ] `02_sr2_cherry_blossoms_bspline.num` — B-spline basis regression (`b_spline`) (Ch. 4) — *Wave 3*
- [ ] `03_sr2_waffle_divorce_mi.num` — Measurement error + missing covariates `mi()` (Ch. 15) — *Gate 4*
- [ ] `04_sr2_chimpanzees_logit.num` — Hierarchical logistic regression (`bernoulli_logit`) (Ch. 11) — *Wave 1*
- [ ] `05_sr2_ucbadmit_betabinom.num` — Overdispersed `beta_binomial_logit` (Ch. 12) — *Wave 2*
- [ ] `06_sr2_oceanic_tools_gp.num` — Spatial GP with distance matrix + Poisson log link (Ch. 14) — *Wave 3*
- [ ] `07_sr2_monks_zipoisson.num` — Zero-inflated Poisson via `log_mix` (Ch. 12) — *Wave 2*
- [ ] `08_sr2_trolley_ordered_mono.num` — `ordered_logistic` + monotonic `dirichlet` + `cumsum` predictor (Ch. 12) — *Wave 2*
- [ ] `09_sr2_cafes_lkj_slopes.num` — Varying slopes with `lkj_corr_chol` + `diag_pre_multiply` (Ch. 14) — *Wave 1*
- [ ] `10_sr2_austin_cats_censored.num` — Time-to-event survival with `| cens` + `exponential`/`weibull` (Ch. 11/12) — *Gate 4 + Wave 2*

### Bayesian Data Analysis 3e (8 models)
- [ ] `11_bda3_eight_schools.num` — Centered & Pass 5 non-centered hierarchical normal (Ch. 5) — *Supported / Gate 4*
- [ ] `12_bda3_rat_tumors_betabinom.num` — Hierarchical Beta-Binomial (Ch. 5) — *Wave 1/2*
- [ ] `13_bda3_bioassay_2d_logit.num` — 2D binomial logistic regression (`binomial_logit`) (Ch. 3) — *Wave 1*
- [ ] `14_bda3_newcomb_student_t.num` — Robust heavy-tailed `student_t` location-scale (Ch. 17) — *Supported Today*
- [ ] `15_bda3_schizophrenia_gmm.num` — 2-component Gaussian mixture via `log_mix` + `ordered` means (Ch. 22) — *Wave 2*
- [ ] `16_bda3_horseshoe_regression.num` — Regularized horseshoe (`half_cauchy` / `half_student_t`) (Ch. 14/15) — *Wave 1*
- [ ] `17_bda3_births_periodic_gp.num` — Additive `Rbf` + `Periodic` GP covariance (Ch. 21) — *Wave 3*
- [ ] `18_bda3_theophylline_pkpd_ode.num` — Nonlinear compartmental ODE (`ode_rk45` / `ode_bdf`) (Ch. 19) — *Wave 4*

### Regression and Other Stories (6 models)
- [ ] `19_ros_wells_probit_logit.num` — Binary switch wells (`bernoulli_logit` vs `normal_cdf` probit) (Ch. 13/15) — *Wave 1*
- [ ] `20_ros_roaches_negbin.num` — `neg_binomial_2_log` with log-exposure offset (Ch. 15) — *Wave 2*
- [ ] `21_ros_earnings_lognormal_hurdle.num` — Two-part hurdle (`bernoulli_logit` + `log_normal`) (Ch. 12/15) — *Wave 2*
- [ ] `22_ros_storable_votes_ordprobit.num` — `ordered_probit` with `ordered[K]` cutpoints (Ch. 15) — *Wave 2*
- [ ] `23_ros_causal_ate_do.num` — Potential outcomes / `Condition` `do()` + `emit` ATE (Ch. 18–21) — *Supported Today*
- [ ] `24_ros_election_mrp.num` — Multilevel regression + poststratification `emit` + unseen strata `predict` (Ch. 17/22) — *Wave 2*

### Bayesian Workflow (6 models)
- [ ] `25_bw_lotka_volterra_ode.num` — Lynx-Hare predator-prey ODE (`ode_rk45` + `log_normal` obs) (BW / SR2 Ch. 16) — *Wave 4*
- [ ] `26_bw_sir_epidemic_ode.num` — SIR compartmental epidemic (`ode_rk45` + `neg_binomial_2` obs) (BW) — *Wave 4*
- [ ] `27_bw_two_state_hmm.num` — Discrete `finite[State]` HMM with `scan` + Pass 3 elimination (BW / SR2 Ch. 16) — *Wave 3*
- [ ] `28_bw_ar1_statespace.num` — AR(1) / local-level Gaussian state-space (`LinOp::StateSpace` Kalman) (BW) — *Wave 3*
- [ ] `29_bw_scotland_lip_icar.num` — Spatial BYM2 / ICAR (`LinOp::Sparse` + `zero_sum[D]`) (BDA3/BW) — *Wave 3*
- [ ] `30_bw_sbc_loo_comparison.num` — End-to-end SBC + `PointwiseLogLik` + `HZ-PSIS` `loo_compare` + `stacking_weights` harness (BW §3–§8) — *Wave 2*

---

## 5. Research Group Model Corpus (Scholz, Javier, Luna) & SBC Testing Regime

> **Author-Identity Verification Note:** The arXiv `stat` author query `Scholz, M` (`https://arxiv.org/search/stat?searchtype=author&query=Scholz,+M`) resolves to **Maximilian Scholz** (Paul-Christian Bürkner's group, TU Dortmund / Stuttgart), who co-authors with **Javier Enrique Aguilar** and **Luna Fazio**. (No `stat.ME`/`stat.CO`/`stat.ML` papers exist under the name "Martin Scholz" on arXiv; that name appears only in `cs.CL` / Gemini technical reports.)

### 5.1 Confirmed Paper & Model Inventory

| Paper (arXiv / Venue) | Authors | Model Classes, Priors, Likelihoods & Links Confirmed | Diagnostics / Workflow |
| :--- | :--- | :--- | :--- |
| **PAD Bayesian Model Taxonomy** ([arXiv:2209.02439](https://arxiv.org/abs/2209.02439), *Statistics Surveys* 2023) | Bürkner, M. Scholz, Radev | Conceptual framework decomposing Bayesian models into `(P, A, D)` (joint distribution, posterior approximator, training data) and 10 utility dimensions. | Holistic model evaluation & comparison. |
| **Prediction as Proxy for Explanation in GLMs** ([arXiv:2210.06927](https://arxiv.org/abs/2210.06927), *JSCS*) | M. Scholz, Bürkner | Large-scale Bayesian GLM simulations. **Double-bounded:** `beta`, `kumaraswamy`, unit-interval `simplex` response dist, `transformed-normal`; links `logit`, `cauchit`, `cloglog`. **Lower-bounded (positive):** `gamma`, `weibull`, `transformed-normal`, `frechet`, `beta_prime`, `gompertz`; links `log`, `softplus`. | Out-of-sample predictive performance (LOO) vs parameter recovery under causal consistency. |
| **Posterior Accuracy & Calibration Under GLM Misspecification** ([arXiv:2311.09081](https://arxiv.org/abs/2311.09081)) | M. Scholz, Bürkner | Double-bounded likelihood misspecification grid (`beta`, `kumaraswamy`, unit-interval `simplex`, `transformed-normal`, `normal`; links `logit`, `cauchit`, `cloglog`, `identity`), implemented via **`bayesfam`** custom `brms` families (e.g., median-parameterized `kumaraswamy`). | Posterior calibration & uncertainty accuracy metrics under misspecification. |
| **Primed Priors for Simulation-Based Validation** ([arXiv:2408.06504](https://arxiv.org/abs/2408.06504)) | **L. Fazio, M. Scholz, J. E. Aguilar**, Bürkner | Adapts catalytic/implicit priors into *primed priors* conditioned on minimal synthetic preconditioning data to avoid extreme/invalid prior predictive draws. Confirmed case study includes **Gamma GLM** (`bodyfat`). | **Simulation-Based Calibration (SBC)** & prior predictive stability without requiring real data. |
| **R2D2M2 Prior for Multilevel Models** ([arXiv:2208.07132](https://arxiv.org/abs/2208.07132), *EJS* 2023) | J. E. Aguilar, Bürkner | Bayesian linear multilevel models (fixed effects, varying intercepts/slopes, splines). Joint prior on explained variance `R²` (`beta`), **`dirichlet`** local variance decomposition, induced **`beta_prime`** SNR scale `τ²`, **`normal`** (and classic R2D2 **`laplace`** / double-exponential) base priors. | Prior predictive `R²` alignment, parameter recovery, predictive evaluation. |
| **Surrogate-Based Bayesian Inference UQ** ([arXiv:2312.05153](https://arxiv.org/abs/2312.05153), *Stat. & Comput.* 2025) | Reiser, J. E. Aguilar, Guthke, Bürkner | Bayesian inference propagating surrogate model approximation error/uncertainty into posterior estimation. | Error propagation & posterior calibration checks. |
| **Generalized Decomposition Priors on R² (GDR2)** ([arXiv:2401.10180](https://arxiv.org/abs/2401.10180), *Bayesian Analysis*) | J. E. Aguilar, Bürkner | High-dimensional linear regression replacing `dirichlet` variance decomposition with **Logistic-Normal** (`softmax(mv_normal(...))`) and variants to permit flexible/positive dependence among variance components. | Predictive accuracy & parameter recovery. |
| **Dependency-Aware Shrinkage Priors** ([arXiv:2505.10715](https://arxiv.org/abs/2505.10715)) | J. E. Aguilar, Bürkner | High-dimensional regression integrating Zellner's *g*-prior-style predictor correlation/dependency structures into global-local shrinkage priors (`mv_normal` / precision-coupled coefficients). | Parameter recovery & predictive accuracy under correlated covariates. |
| **Group-R² Priors** ([arXiv:2507.11833](https://arxiv.org/abs/2507.11833)) | J. E. Aguilar, Kohns, Vehtari, Bürkner | Two-stage hierarchical `R²` variance decomposition for grouped high-dimensional predictors: across groups, then within groups (using `dirichlet` / Logistic-Normal). | Group-wise signal recovery & sparsity comparison vs horseshoe. |
| **Proximal R² Priors** ([arXiv:2610.38879](https://arxiv.org/abs/2610.38879)) | J. E. Aguilar, Kohns, Yanchenko, Sugasawa, Irie, Vehtari, Bürkner | Structured variance allocation extending `R²`-based shrinkage priors via proximal formulations. | Structured shrinkage & variance allocation diagnostics. |
| **Gaussian Distributional SEM (GDSEM)** ([arXiv:2404.14124](https://arxiv.org/abs/2404.14124), *MBR*) | L. Fazio, Bürkner | Bayesian SEM modeling **latent heteroscedasticity**: both latent mean `μ` and latent scale/SD `σ` (log-link) depend on other latent variables across two-factor, mediation, interaction, and sequential SEM structures, with multivariate latent correlations (`lkj_corr_chol`). | Extensive simulation recovery studies; real-world personality psychology case study. |
| **Distributional Feature Latent Variable Models (DFLVM)** ([arXiv:2606.15526](https://arxiv.org/abs/2606.15526)) | L. Fazio, Bürkner | Single-step Bayesian latent variable model capturing between-person differences in distributional features (location, variability/scale, skewness/shape) as random intercepts jointly linked to downstream outcomes. | Single-step joint estimation vs two-step bias. |

*(Adjacent group workflow references routinely paired with the above: Modrák et al., [arXiv:2211.02383](https://arxiv.org/abs/2211.02383), *Bayesian Analysis* 2023; Säilynoja, Bürkner & Vehtari, [arXiv:2103.10522](https://arxiv.org/abs/2103.10522), 2022; Kallioinen, Paananen, Bürkner & Vehtari, *Stat. & Comput.* 2024 on PSIS power-scaling / `priorsense`.)*

### 5.2 Cross-Reference vs Four-Books Closure Set & Net-New Primitives

**Already covered by IR or existing Four-Books closure (do NOT duplicate):**
- **In IR / `expr.rs` today:** `normal`, `beta`, `gamma`, `dirichlet`, `mv_normal`, `mv_normal_chol`, `mv_normal_prec`, `lkj_corr_chol`, `Support::Simplex(K)`, `MapOp::Softplus`, `MapOp::Sigmoid` (`inv_logit`), `MapOp::Logit`, `MapOp::Log1p`, `MapOp::Exp`, `MapOp::Log`, `PriorPredictive`, `PointwiseLogLik`, `compute_hz_psis`.
- **Already queued in Four-Books Waves 1–3:** `weibull`, `log_normal` runtime parity, `softmax` (unlocks Logistic-Normal simplex transform for GDR2 & Group-R²), `b_spline` (R2D2M2 spline terms), `Simplex` & `CholCorr` runtime bijectors (R2D2M2 / Group-R² / GDSEM), `SbcRunner`.

**Net-new primitives specifically motivated by Scholz, Aguilar & Fazio:**

| Primitive | Kind | Arity / Form | Source Paper(s) | Priority / Notes |
| :--- | :---: | :---: | :--- | :--- |
| `beta_prime(alpha, beta)` | `DistFamily` | 2, scalar on `(0, ∞)` | R2D2M2 (`2208.07132`), GLM sim (`2210.06927`) | **Wave 2b** — exact SNR variance scale `τ²` & positive GLM family. |
| `laplace(mu, b)` | `DistFamily` | 2, scalar on `ℝ` | R2D2M2 (`2208.07132`) | **Wave 2b** — classic R2D2 double-exponential base prior. |
| `kumaraswamy(mu, phi)` | `DistFamily` | 2, scalar on `(0, 1)` | GLM sim (`2210.06927`), Misspec (`2311.09081`), `bayesfam` | **Wave 3** — median/precision parameterization matching `bayesfam`. |
| `frechet(mu, sigma, alpha)` | `DistFamily` | 3, scalar on `(mu, ∞)` | GLM sim (`2210.06927`) | **Wave 3** — positive lower-bounded GLM family. |
| `gompertz(mu, beta)` | `DistFamily` | 2, scalar on `(0, ∞)` | GLM sim (`2210.06927`) | **Wave 3** — positive/survival GLM family. |
| `simplex_dist(mu, sigma)` | `DistFamily` | 2, scalar on `(0, 1)` | GLM sim (`2210.06927`), Misspec (`2311.09081`) | **Optional** — Barndorff-Nielsen & Jørgensen 1D unit-interval dispersion dist (distinct from `Support::Simplex(K)`). |
| `cauchit_inv(eta)` | `MapOp` | `0.5 + atan(eta) / pi` | GLM sim (`2210.06927`), Misspec (`2311.09081`) | **Wave 2b** — heavy-tailed double-bounded link (`atan` not yet in `MapOp`). |
| `cloglog_inv(eta)` | `MapOp` / sugar | `1 - exp(-exp(eta))` | GLM sim (`2210.06927`), Misspec (`2311.09081`) | **Wave 2b** — asymmetric double-bounded link (`-expm1(-exp(eta))` for stability). |
| Latent heteroscedasticity non-collapse guard | Pass 4 check | `sigma = exp(f(z_latent))` | GDSEM (`2404.14124`), DFLVM (`2606.15526`) | **Wave 1 audit** — verify `LogQuad` rejects collapse whenever a latent variable feeds into a variance/scale expression of another factor. |
| Primed-prior SBC mode | Workflow | Weighted synthetic preconditioning block | Primed Priors (`2408.06504`) | **Wave 2** — reuse `Condition` / `Potential` inside `SbcRunner` to stabilize extreme prior draws. |
| Power-scaling sensitivity (`priorsense`) | Diagnostic | PSIS reweighting of `prior_logp^α` & `log_lik^α` | Kallioinen et al. (2024) | **Wave 2** — pure `numenomics-diag` extension over `compute_hz_psis`, zero refits. |

### 5.3 CI-Grade SBC Testing Regime (Numenomics PPL v2)

Numenomics already has the exact building blocks for zero-boilerplate, model-agnostic **Simulation-Based Calibration**:

```text
PriorPredictive::sample(&model, &data, seed_i)   // (theta*_i, y*_i) ~ p(theta, y)   [effects.rs]
        │
        ▼
compile + sample_posterior(&model, &data_with_y_star_i)   // full Pass 0..6 + Cascade/HMC
        │
        ▼
numenomics-diag::sbc::evaluate(ranks, test_quantities)    // Talts 2018 + Säilynoja 2022 + Modrák 2023
```

1. **Zero-boilerplate `SbcRunner`:**
   - Operates directly on `&Model` — no hand-written separate generator file (eliminating generator/model drift).
   - Optional **primed-prior mode** (`arXiv:2408.06504`) appends a lightweight synthetic preconditioning dataset when naive priors trigger pathological `y*` (overflow, complete separation, degenerate truncation).
   - Outputs machine-readable JSON (`numenomics sbc --json`) + MCP tool response, with pass/fail exit code for CI.

2. **Rank & uniformity metrics (`numenomics-diag/src/sbc.rs`):**
   - **Marginal rank statistics** (Talts et al. 2018) after thinning/subsampling to effective sample size `L`.
   - **ECDF-difference simultaneous confidence bands** & **`log γ̄` uniformity score** (Säilynoja et al. [arXiv:2103.10522](https://arxiv.org/abs/2103.10522); Modrák et al. [arXiv:2211.02383](https://arxiv.org/abs/2211.02383)) — exact finite-sample discrete uniformity test replacing eyeballed histograms.
   - **Derived test quantities `t(theta, y)`** (Modrák et al. 2023):
     - **Mandatory:** **joint log-likelihood `log p(y* | theta)`** (catches bugs that ignore data or drop normalizing constants, which marginal parameter ranks miss!).
     - **Structural:** per-parameter marginals, joint prior log-density `log p(theta)`, variance ratios / implied `R²` (for R2D2M2/GDR2), and `sigma`/`tau` ratios (for hierarchical & GDSEM models).

3. **Why CI-grade SBC is practical here:**
   - At sub-second compile + certified collapse (`~0.20 s` per fit), **`N = 200` SBC replications** complete in `~40 s` single-threaded (`< 5 s` across 8 CI cores). That turns SBC from an overnight research script into a **deterministic PR gate** (fast collapsed/conjugate suite) plus a **nightly sharded suite** (non-collapsed GLMs, bijectors, mixtures, survival, R2D2M2/GDR2, GDSEM).

4. **Compiler pass bug-class matrix (what each SBC gate catches):**

| Target Pass / Feature | Minimal SBC Canary Model(s) | Bug Signature Caught Immediately |
| :--- | :--- | :--- |
| **Pass 4 (`LogQuad` collapse)** | Conjugate Normal-Normal, Eight Schools, GDSEM heteroscedasticity canary | Wrong Schur complement, missing determinant constant `-½ log|P|`, or illegal collapse of param-dependent variance (`log p(y\|θ)` + `σ` rank skew). |
| **Pass 5 (`NonCenter` chart)** | Centered-vs-non-centered hierarchical Normal, varying slopes, R2D2M2 | Missing/inverted Jacobian or broken scale coupling (funnel bias, U-shaped `τ` rank histogram). |
| **Pass 6 bijectors** | `LowerExp`, `UpperNegExp`, `IntervalLogit`, `OrderedExp`, `Simplex` (Dirichlet & Logistic-Normal), `ZeroSum`, `CholCorr` (LKJ), `SpdChol` | Sign/factor error in `log|det J|` or mismatch between `forward` and `inverse` (tilted marginal ranks + shifted joint log-density). |
| **`\| trunc(lo, hi)`, `\| cens(lo, hi)`, `mi()`** | Truncated Normal/Gamma, right-censored Weibull/Exponential, `mi()` measurement error | Dropped `log(CDF(hi) - CDF(lo))` normalizing constant, wrong `lccdf` branch, or dropped missing-data Jacobian (joint `log p(y\|θ)` failure). |
| **Custom families & links (Wave 2b/3)** | `beta_prime`, `laplace`, `kumaraswamy`, `frechet`, `gompertz`, `cauchit_inv`, `cloglog_inv` | Parameterization mismatch between `PriorPredictive` sampler and `logp` evaluator (instant rank skew). |
