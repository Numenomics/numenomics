# `Turing.jl` (`DynamicPPL.jl`) → `.num` Lowering & C-ABI Specification

This document defines two contracts for the Numenomics Julia PPL bindings:

1. **The C-ABI contract** (`bindings/numenomics-ffi/include/numenomics_ppl.h` and
   `bindings/numenomics-ffi/src/ppl.rs`) bridging Julia to the Rust PPL stack with
   zero duplicated math.
2. **The sound-or-raise lowering contract** for `from_turing(model)` translating
   `Turing.@model` (`DynamicPPL.Model`) instances into canonical `.num` source plus
   a bound data dictionary.

---

## Part I — PPL C-ABI Contract (`numenomics_ppl.h`)

### 1. Exported Symbols

| C Symbol | Rust Delegation | Purpose |
|---|---|---|
| `numenomics_ppl_check` | `numenomics_syntax::compile_source` | Parse, lower, and Pass-0 statically validate `.num` source. |
| `numenomics_ppl_explain` | `numenomics_passes::compile_plan` + `numenomics_lower::replay_plan_certificates` | Compile Pass 0–6 plan, replay all rewrite certificates, emit structured explanation JSON. |
| `numenomics_ppl_audit` | `numenomics_lower::audit_plan` | Replay certificates and run differential Bayes-factorization audit against `numenomics_ref`. |
| `numenomics_ppl_sample` | `numenomics_lower::sample_posterior` + `NumFit::from_sample_result` | Certify and sample via Cascade/NUTS, returning a `numfit/v1` JSON artifact. |
| `numenomics_ppl_import_stan` | `numenomics_stan_import::import_stan` | Translate supported Stan/`brms` `.stan` models into canonical `.num`. |
| `numenomics_ppl_log_density` | `numenomics_ref::RefInterpreter::eval_log_density` | Evaluate exact joint constrained log-density `log p(θ, y)` for live parity verification. |
| `numenomics_ppl_loo` | `numenomics_lower::compute_loo` | Compute Hurwitz-Zeta debiased PSIS-LOO-CV and WAIC diagnostics from a `numfit/v1` artifact. |
| `numenomics_ppl_loo_compare` | `numenomics_lower::loo_compare` + `numenomics_lower::stacking_weights` | Rank models by paired `elpd_diff` and compute Yao et al. (2018) Bayesian stacking weights. |
| `numenomics_ppl_priorsense` | `numenomics_lower::power_scale_sensitivity` | Compute Kallioinen et al. (2024) power-scaling prior and likelihood sensitivity diagnostics. |
| `numenomics_ppl_predict` | `numenomics_lower::predict_with_kind` | Evaluate out-of-sample `linpred`, `epred`, and `predict` draws from a `numfit/v1` artifact. |
| `numenomics_ppl_sbc` | `numenomics_lower::run_sbc` / `numenomics_lower::run_posterior_sbc` | Run Prior, Primed-Prior, and data-conditioned Posterior Simulation-Based Calibration. |
| `numenomics_ppl_string_free` | `CString::from_raw` | Free any `char *` allocated by `numenomics_ppl_*`. |

### 2. Memory Safety, Ownership & Panic Boundaries

1. **No panics across FFI:** Every `extern "C"` entry point wraps its entire body in
   `std::panic::catch_unwind(AssertUnwindSafe(...))`. Any caught panic writes a
   `NumenomicsError` with status `NUMENOMICS_ERR_PANIC` (`-8`) and leaves `*out_json = NULL`.
2. **Deterministic out-pointer initialization:** Before validating inputs, every
   `numenomics_ppl_*` function sets `*out_err = NULL` (if `out_err != NULL`) and
   `*out_json = NULL` (if `out_json != NULL`).
3. **Clear ownership:**
   - On `NUMENOMICS_OK` (`0`), `*out_json` is a non-NULL, NUL-terminated UTF-8 C string
     owned by the caller and MUST be freed once via `numenomics_ppl_string_free`.
   - On non-zero status (`NUMENOMICS_ERR_NULL_POINTER = -1`,
     `NUMENOMICS_ERR_INVALID_ARG = -9`, `NUMENOMICS_ERR_ORACLE_EVAL = -6`,
     `NUMENOMICS_ERR_PANIC = -8`), `*out_json` is `NULL` and `*out_err` (if requested)
     MUST be freed once via `numenomics_error_free`.
   - `numenomics_ppl_string_free(NULL)` is a safe no-op.
4. **Zero duplicated math:** `ppl.rs` never reimplements special functions, log-densities,
   or sampler math; it strictly delegates to `numenomics-syntax`, `numenomics-passes`,
   `numenomics-lower`, `numenomics-ref`, and `numenomics-stan-import`.
5. **Row-major tensor serialization:** `.num` tensors are row-major. Julia `Array`s are
   column-major, so multi-dimensional arrays (`ndims(A) >= 2`) MUST be permuted into
   row-major order (`vec(permutedims(A, ndims(A):-1:1))`) when constructing `data_json`
   or `params_json`.

---

## Part II — `Turing.jl` → `.num` Sound-or-Raise Contract

### 1. Core Invariant

> **Sound-or-Raise:** `from_turing(model)` MUST either produce a `(num_source, data, metadata)`
> result whose compiled `.num` joint constrained log-density matches `DynamicPPL.logjoint(model, params)`
> (and `LogDensityProblems.logdensity`) to floating-point precision (`atol = 1e-10, rtol = 1e-10`)
> over the interior of the parameter support, **or** throw `UnsupportedTuringModelError` naming
> the exact unsupported construct.

It MUST NEVER silently:
- change a distribution family or drop a truncation/support constraint,
- mis-convert a scale vs. rate parameterization (`Exponential`, `Gamma`, `InverseGamma`),
- ignore a `for`-loop iteration, conditional branch, or `@addlogprob!` term,
- coerce 1-based vs. 0-based discrete supports without exact accounting, or
- silently approximate or drop an unsupported function or broadcast.

### 2. Lowering Architecture

`from_turing(model::DynamicPPL.Model)` combines:

1. **AST / lowered-body static pre-checks** (via `code_lowered` / model source metadata where
   available, plus context interception) to reject forbidden constructs such as `@addlogprob!`,
   parameter-dependent control flow, and unsupported contexts.
2. **Typed symbolic tracing** of `model.f` under a dedicated `DynamicPPL.AbstractContext`
   (`_NumenomicsTraceContext`) using strict symbolic scalar/vector/matrix proxies (`_SymExpr`):
   - **Data arguments** from `model.args` and conditioned values from `DynamicPPL.ConditionContext`
     are registered as typed `.num` data bindings (scalars, vectors, matrices, or index arrays),
     preserving Julia's data-only computations (`size(X)`, `length(y)`, `eachindex(y)`).
   - **Comparisons / control flow on parameters:** `_SymExpr` deliberately refuses `Bool`
     coercion and ordering predicates (`<`, `<=`, `>`, `>=`, `==`, `!=`, `isless`), raising
     `UnsupportedTuringModelError("parameter-dependent control flow or comparison ...")` immediately.
   - **Unknown functions:** Any operation on `_SymExpr` without an exact `.num` equivalent
     throws `UnsupportedTuringModelError` naming the function/operation.
   - **`acclogp!!` / `@addlogprob!` interception:** Any manual log-density increment outside
     supported `~` statements raises `UnsupportedTuringModelError`.
   - **Plate folding:** Homogeneous `for`-loop sequences over a data/parameter axis
     (`theta[1] ~ d(...), ..., theta[G] ~ d(...)` or `y[1] ~ d(...), ..., y[N] ~ d(...)`)
     and `filldist` / homogeneous `arraydist` are recognized and emitted as canonical `.num`
     `plate` blocks with typed dimensions.
3. **Post-emission validation:** Every emitted `.num` string is checked via `check_num`
   before returning (when the shared library is available), guaranteeing emitted `.num`
   never fails to compile.

### 3. Supported Distributions & Exact Parameterization Table

Every row below preserves the exact normalized log-density (including normalizing constants):

| `Distributions.jl` / `Turing.jl` | `.num` Target | Support in `.num` | Exact Conversion Notes |
|---|---|---|---|
| `Normal(μ, σ)` | `normal(μ, σ)` | `real` | Exact `(mean, std)` match (`σ > 0`). |
| `truncated(Normal(0, σ); lower=0)` (with `upper=Inf`/`nothing`) | `half_normal(σ)` | `positive` | Exact match (`ln 2` normalizing factor included in `half_normal`). |
| `truncated(Normal(μ, σ), a, b)` (finite `a` and/or `b`) | `normal(μ, σ) \| trunc(a, b)` | `lower(a)` / `upper(b)` / `interval(a, b)` | Exact truncated normalizing constant via `normal_lcdf`/`lccdf`. |
| `TDist(ν)` | `student_t(ν, 0, 1)` | `real` | Standard Student-t (`ν > 0`). |
| `LocationScale(μ, σ, TDist(ν))` (i.e. `μ + σ * TDist(ν)`) | `student_t(ν, μ, σ)` | `real` | General location-scale Student-t (`ν > 0, σ > 0`). |
| `Exponential(θ)` | `exponential(1 / θ)` | `positive` | **Scale → rate conversion!** `Distributions.Exponential(θ)` has mean `θ` (`rate = 1/θ`). |
| `Gamma(α, θ)` | `gamma(α, 1 / θ)` | `positive` | **Scale → rate conversion!** `Distributions.Gamma(α, θ)` is `(shape, scale)` (`rate = 1/θ`). |
| `InverseGamma(α, θ)` | `inv_gamma(α, θ)` | `positive` | Exact match: both use `θ^α / Γ(α) x^{-(α+1)} exp(-θ/x)`. |
| `Beta(α, β)` | `beta(α, β)` | `unit` | Exact `(α, β)` match on `(0, 1)`. |
| `Uniform(a, b)` | `uniform(a, b)` | `interval(a, b)` | Exact `(lo, hi)` match (`a < b`). |
| `Cauchy(μ, σ)` | `cauchy(μ, σ)` | `real` | Exact `(loc, scale)` match. |
| `truncated(Cauchy(0, σ); lower=0)` | `half_cauchy(σ)` | `positive` | Exact match. |
| `truncated(Cauchy(μ, σ), a, b)` | `cauchy(μ, σ) \| trunc(a, b)` | `lower(a)` / `upper(b)` / `interval(a, b)` | Exact truncated Cauchy. |
| `LogNormal(μ, σ)` | `log_normal(μ, σ)` | `positive` | Exact `(log-mean, log-std)` match. |
| `Laplace(μ, θ)` | `laplace(μ, θ)` | `real` | Exact `(loc, scale)` match. |
| `Weibull(α, θ)` | `weibull(α, θ)` | `positive` | Exact `(shape, scale)` match. |
| `Bernoulli(p)` | `bernoulli(p)` | `int` (`{0, 1}`) | Observed `Bool` converted to `0`/`1`. Constant `p ∈ {0, 1}` rejected (strict interior support `(0, 1)` in `.num`). |
| `Bernoulli(logistic(η))` | `bernoulli_logit(η)` | `int` (`{0, 1}`) | Numerically stable logit link; exact identity. |
| `Binomial(n, p)` | `binomial(n, p)` | `int` (`0..n`) | Constant `p ∈ {0, 1}` rejected; `n` must be non-negative integer. |
| `Binomial(n, logistic(η))` | `binomial_logit(n, η)` | `int` (`0..n`) | Exact logit link. |
| `Poisson(λ)` | `poisson(λ)` | `int` (`ℕ₀`) | Constant `λ <= 0` rejected (strict `λ > 0` in `.num`). |
| `Poisson(exp(η))` | `poisson_log(η)` | `int` (`ℕ₀`) | Exact log link. |
| `Categorical(p)` (observed) | `categorical(p)` | `int` (`0..K-1`) | **1-based → 0-based shift:** observed `y ∈ {1..K}` is shifted to `y - 1 ∈ {0..K-1}` in exported `data`; `K` must match `length(p)`. |
| `Dirichlet(α)` | `dirichlet(α)` | `simplex[K]` | Exact match for vector `α` or symmetric `Dirichlet(K, a)`. |
| `MvNormal(μ, Σ)` | `mv_normal(μ, Σ)` | `real[D]` | Supports `PDMat`, `PDiagMat`, `ScalMat`, dense SPD `Matrix`, `UniformScaling` (`σ² * I`), and zero-mean `MvNormal(Σ)`. |
| `LKJCholesky(d, η)` (`uplo == 'L'`) | `lkj_corr_chol(η)` | `chol_corr[D]` | Strictly requires lower-triangular `uplo == 'L'`. Upper-triangular (`uplo == 'U'`) raises `UnsupportedTuringModelError`. |
| `filldist(d, N)` / `filldist(d, N1, N2)` | `plate` over `N` (or `N1, N2`) | inherited from `d` | Univariate `d` (1-D or 2-D) or multivariate `d` over 1-D batch dim. |
| `arraydist(ds)` (homogeneous) | `plate` over `length(ds)` | inherited from element `d` | Accepted iff every element has the identical family and structurally consistent parameter expressions; heterogeneous element families raise `UnsupportedTuringModelError`. |
| `product_distribution(ds)` (homogeneous) | `plate` over `length(ds)` | inherited from element `d` | Same homogeneity rule as `arraydist`. |

### 4. Supported Deterministic Expressions & Indexing

- Scalar arithmetic: `+`, `-`, `*`, `/`, `^`, unary `-`
- Scalar elementary & link functions: `exp`, `log`, `log1p`, `sqrt`, `abs`, `tanh`, `sin`, `cos`, `atan`, `expm1`, `logistic` (`1 / (1 + exp(-x))` -> `sigmoid`), `logit`, `log1pexp` / `softplus`
- Linear algebra: matrix-vector multiplication `X * beta` (`X @ beta`), vector-vector `dot(a, b)`, `sum(v)`, `mean(v)`
- Elementwise broadcasting (`.+`, `.-`, `.*`, `./`, `.^`, `exp.(x)`, `logistic.(eta)`, etc.) when shapes match by exact dimension identity
- 1-based Julia data/parameter indexing (`theta[group[i]]`, `X[i, :]`, `mu[i]`):
  - Integer group-index vectors (`group::AbstractVector{<:Integer}`) are validated to lie in `1..G`, emitted as `index[G][Obs]` in `.num`, and shifted to 0-based (`group .- 1`) in the returned `data` dictionary.
- Observed data via either positional model arguments (`model(y)`) or `DynamicPPL` conditioning (`model | (y = y_obs,)`).

### 5. Mandatory Rejections (`UnsupportedTuringModelError`)

The importer MUST throw `UnsupportedTuringModelError` (never silently drop or approximate) for:

1. **Unsupported distributions:** e.g. `Rayleigh`, `Pareto`, `Chi`, `Chisq`, `FDist`, `Gumbel`, `Logistic`, `MixtureModel`, `DiscreteUniform`, `Geometric`, `NegativeBinomial` (different parameterization unless explicitly converted), `Wishart`, `InverseWishart`, `LKJ` (correlation matrix rather than `LKJCholesky`), `LKJCholesky(d, η, 'U')` (upper triangular), `MvTDist`, `MatrixNormal`, `Product` of heterogeneous distributions, custom user `Distribution` subtypes.
2. **Unsupported truncation:** `truncated(d, lo, hi)` on families lacking `.num` CDF support (e.g. `Gamma`, `Beta`, `TDist`, `InverseGamma`, `Poisson`, `Binomial`), or `truncated` on multivariate distributions, or `lo >= hi`.
3. **Parameter-dependent control flow:** `if θ > 0 ...`, `while θ < 1 ...`, ternary `θ > 0 ? a : b`, short-circuit `θ > 0 && ...`, or parameter-dependent loop bounds `for i in 1:Int(round(θ))`.
4. **Manual log-density mutation:** `Turing.@addlogprob! expr`, `DynamicPPL.@addlogprob!`, or arbitrary `acclogp!!`.
5. **Discrete latent parameters** not representable as continuous `.num` HMC targets without explicit marginalization (e.g. latent `Bernoulli`, `Binomial`, `Poisson`, or latent `Categorical` used outside supported finite indexing; note: observed discrete likelihoods ARE supported!).
6. **Unsupported mathematical functions:** `gamma`, `beta`, `besselj`, `erf`, `clamp`, `mod`, `rem`, `floor`, `ceil`, `round`, `min`/`max` on symbolic parameters, `svd`, `eigvals`, `inv(M)` on symbolic matrices, opaque black-box user functions.
7. **Heterogeneous `arraydist` / `product_distribution` or heterogeneous `for`-loop priors** on a single vector parameter (e.g. `x[1] ~ Normal(0, 1); x[2] ~ Cauchy(0, 1)`).
8. **Duplicate prior / re-sampling the same parameter** (`x ~ Normal(0, 1); x ~ Normal(0, 2)`), or parameter-dependent indexing (`a[idx_from_param]`).
9. **Boundary-valued constant parameters** where `Distributions.jl` and `.num` disagree on support boundary (`Bernoulli(0.0)`, `Bernoulli(1.0)`, `Binomial(n, 0.0)`, `Binomial(n, 1.0)`, `Poisson(0.0)`).
10. **Submodels / `to_submodel`**, `missing` observations (imputation), non-finite observed data (`NaN`, `Inf`), or zero-length data/parameter dimensions.
11. **Parameter-dependent covariance matrices** that are not provably symmetric positive-definite in `.num` (e.g. arbitrary matrix constructed element-by-element from parameters passed to `MvNormal`).
12. **Dot-tilde (`y .~ dist`) with incompatible/ambiguous broadcasts** or unsupported non-vectorized targets.
