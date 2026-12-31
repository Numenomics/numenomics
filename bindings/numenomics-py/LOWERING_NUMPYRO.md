# NumPyro -> `.num` Lowering Specification (`from_numpyro`)

This document specifies the exact translation contract for `numenomics.from_numpyro(model, *args, **kwargs)` in [`numenomics/import_numpyro.py`](numenomics/import_numpyro.py).

## 1. Core Soundness Contract ("Exact or Raise")

`from_numpyro()` follows the same strict soundness invariant as `from_pymc()`:

> **Either emit a `.num` program whose constrained joint log-density `log p(θ, y)` matches NumPyro's `numpyro.infer.util.log_density(model, args, kwargs, params)` numerically (to `1e-12` in `float64` / `jax_enable_x64=True` and `1e-6`+ in `float32`), OR raise `UnsupportedNumPyroModelError` naming the exact unsupported construct.**

`from_numpyro()` NEVER:
- silently drops a distribution, factor, plate, mask, scale, truncation, or transform;
- guesses a broadcast axis or silently transposes/squeezes named dimensions;
- replaces an unsupported distribution or transform with an approximate family;
- substitutes host-language Python callbacks during `.num` density evaluation.

Every rejected model raises `UnsupportedNumPyroModelError` (a subclass of `NotImplementedError`) with a message naming the exact site, distribution, JAX primitive, transform, or effect handler that cannot be represented exactly.

---

## 2. Two-Pass Tracing & Provenance Model

Because NumPyro models are arbitrary Python callables executing JAX operations inside effect handlers, `from_numpyro` uses a deterministic two-pass capture with zero monkey-patching of `jax.numpy`:

1. **Pass 1 — Structure & Effect Discovery (`numpyro.handlers.seed` + custom `Messenger`):**
   - Discovers every `sample`, `deterministic`, `factor`, and `plate` site in execution order, along with each site's concrete `(shape, dtype)`, active `cond_indep_stack` (enclosing plates), and distribution wrapper stack.
   - Immediately rejects unsupported NumPyro primitives (`param`, `prng_key` misuse, `control_flow`, `handlers.scale`, `handlers.mask`, `handlers.reparam`, `plate(..., subsample_size=...)`, `obs_mask`, discrete enumeration, etc.).
   - Extracts concrete input data arrays (from `*args`, `**kwargs`, and observed `obs=` values) into `builder.extracted_data` ready for `builder.sample(builder.extracted_data)` and `ppl_log_density`.

2. **Pass 2 — Exact Closed SSA Jaxpr Capture (`jax.make_jaxpr`):**
   - Replaces every array argument and every latent `sample` site with a typed JAX tracer input of its exact `(shape, dtype)`.
   - Evaluates the model under a substitution Messenger so every distribution parameter, deterministic expression, factor expression, and observed expression is captured in a single closed SSA `Jaxpr`.
   - Any Python data-dependent branch on a latent variable triggers JAX's `TracerBoolConversionError`, which is caught and re-raised as `UnsupportedNumPyroModelError`.
   - Any JAX control-flow primitive (`cond`, `scan`, `while`, `switch`) or unsupported `lax` primitive is rejected as `UnsupportedNumPyroModelError`.

---

## 3. NumPyro Effect & Plate Semantics

| NumPyro construct | `.num` lowering | Rejection conditions (`UnsupportedNumPyroModelError`) |
|---|---|---|
| `numpyro.plate(name, size, dim=...)` | Declared dimension `name` (`set`, or `seq` if integer-indexed) + `plate var in name { ... }` | `size <= 0`, `subsample_size` / `subsample` set, nested duplicate plate over the same dim, conflicting size for an already-declared plate name, non-negative `dim` |
| `numpyro.sample(name, fn)` (latent) | `name[...]: support ~ dist(...)` inside active plates | Discrete latent distribution, `infer={"enumerate": ...}`, `scale` / `mask` handler active, unsupported distribution/transform/modifier |
| `numpyro.sample(name, fn, obs=y)` | `observe y[...] ~ dist(...)` inside active plates | `obs_mask` set, `obs` depends on latent variables, unsupported distribution/modifier |
| `numpyro.deterministic(name, val)` | `name = expr` (if referenced downstream) or `emit name = expr` (leaf) | Expression contains unsupported JAX primitive or incompatible broadcast/dtype |
| `numpyro.factor(name, log_factor)` | `potential(scope...) += expr` (scalar inside plate, or `sum(expr)` if array over a declared dim) | Non-scalar array without named dims, unsupported primitive, active `handlers.scale` |
| `numpyro.param(...)` | Not supported | Always raises `UnsupportedNumPyroModelError` (SVI variational parameter) |
| `handlers.scale` / `handlers.mask` / `handlers.reparam` / `MaskedDistribution` | Not supported | Always raises `UnsupportedNumPyroModelError` |
| `ExpandedDistribution` / `Independent` | Unwrapped when `batch_shape` matches active plates and `event_shape` matches distribution `event_rank` | `Independent` on unsupported extra batch dims that cannot map to plates or distribution event rank; `ExpandedDistribution` introducing unmatched broadcast axes |

### Variable & Dimension Naming
- Valid `.num` identifiers match `^[A-Za-z_][A-Za-z0-9_]*$` and exclude `.num` reserved keywords (`model`, `plate`, `observe`, `emit`, `return`, `in`, `module`, `import`, `potential`, `seq`, `nested`, `true`, `false`, `scan`, `scan_all`, `with`, `init`, `as`, `let`).
- Invalid site/plate names are deterministically sanitized without collisions; the mapping is recorded in `builder.name_map`.

---

## 4. Exact Distribution Mapping

| NumPyro distribution | `.num` family & argument mapping | Latent support | Notes |
|---|---|---|---|
| `Normal(loc, scale)` | `normal(loc, scale)` | `real` | Exact |
| `HalfNormal(scale)` | `half_normal(scale)` | `positive` | Exact |
| `StudentT(df, loc, scale)` | `student_t(df, loc, scale)` | `real` | Exact |
| `Exponential(rate)` | `exponential(rate)` | `positive` | Exact |
| `Gamma(concentration, rate)` | `gamma(concentration, rate)` | `positive` | Shape-rate parameterization matches `.num` |
| `InverseGamma(concentration, rate)` | `inv_gamma(concentration, rate)` | `positive` | Shape-rate parameterization matches `.num` |
| `Beta(concentration1, concentration0)` | `beta(concentration1, concentration0)` | `unit` | Exact |
| `Uniform(low, high)` | `uniform(low, high)` | `interval(low, high)` (or inferred) | Exact; constant `low >= high` rejected |
| `Cauchy(loc, scale)` | `cauchy(loc, scale)` | `real` | Exact |
| `HalfCauchy(scale)` | `half_cauchy(scale)` | `positive` | Exact |
| `LogNormal(loc, scale)` | `log_normal(loc, scale)` | `positive` | Exact |
| `Laplace(loc, scale)` | `laplace(loc, scale)` | `real` | Exact |
| `Pareto(scale, alpha)` | `pareto(scale, alpha)` | `lower(scale)` | Exact; truncation of `Pareto` raises |
| `Weibull(scale, concentration)` | `weibull(concentration, scale)` | `positive` | **Argument order swapped** to match `.num` `weibull(alpha, sigma)` |
| `BernoulliProbs(probs)` | `bernoulli(probs)` (or `bernoulli_logit(eta)` if `probs = sigmoid(eta)`) | observed only | Constant `probs` outside `(0, 1)` rejected |
| `BernoulliLogits(logits)` | `bernoulli_logit(logits)` | observed only | Exact |
| `BinomialProbs(probs, total_count)` | `binomial(total_count, probs)` (or `binomial_logit(total_count, eta)` if `probs = sigmoid(eta)`) | observed only | Constant `probs` outside `(0, 1)` rejected |
| `BinomialLogits(logits, total_count)` | `binomial_logit(total_count, logits)` | observed only | Exact |
| `Poisson(rate)` | `poisson(rate)` (or `poisson_log(eta)` if `rate = exp(eta)`) | observed only | Constant `rate <= 0` rejected; `is_sparse` ignored (only affects sampling, not log_prob) |
| `NegativeBinomial2(mean, concentration)` | `neg_binomial_2(mean, concentration)` (or `neg_binomial_2_log(eta, concentration)` if `mean = exp(eta)`) | observed only | Exact |
| `NegativeBinomialProbs(total_count, probs)` | `neg_binomial_2(total_count * probs / (1 - probs), total_count)` | observed only | NumPyro convention: `mean = r * p / (1 - p)` |
| `NegativeBinomialLogits(total_count, logits)` | `neg_binomial_2_log(log(total_count) + logits, total_count)` | observed only | Exact: `mean = r * exp(logits)` |
| `CategoricalProbs(probs)` | `categorical(probs)` (or `categorical_logit(eta)` if `probs = softmax(eta, axis=-1)`) | observed only | Last axis must be a named dim |
| `CategoricalLogits(logits)` | `categorical_logit(logits)` | observed only | Last axis must be a named dim |
| `Dirichlet(concentration)` | `dirichlet(concentration)` | `simplex[D]` | Event rank 1 |
| `MultivariateNormal(loc, covariance_matrix=C)` | `mv_normal(loc, C)` | `real[D]` | Event rank 1 |
| `MultivariateNormal(loc, precision_matrix=P)` | `mv_normal_prec(loc, P)` | `real[D]` | Event rank 1 |
| `MultivariateNormal(loc, scale_tril=L)` | `mv_normal_chol(loc, L)` | `real[D]` | Only when `L` is proven lower-triangular with positive diagonal (`LKJCholesky`, `diag(pos) @ LKJCholesky`, or constant verified lower-triangular matrix with strictly positive diagonal); otherwise raises |
| `LKJCholesky(dimension, concentration)` | `lkj_corr_chol(concentration)` | `chol_corr[D]` | Event rank 2; exact normalizing constant matches `.num` |

### Truncated & Transformed Distributions (Exact Cases Only)
- **`LeftTruncatedDistribution` / `RightTruncatedDistribution` / `TwoSidedTruncatedDistribution` / `TruncatedNormal`:**
  - Supported when `base_dist` is a supported scalar continuous family whose CDF `.num` implements (`Normal`, `StudentT`, `Cauchy`, `Laplace`).
  - Emits `<base_dist> | trunc(lo, hi)` (with `_` for unbounded side) and sets matching latent support (`lower(lo)`, `upper(hi)`, or `interval(lo, hi)` when bounds are valid `.num` expressions; constant `lo >= hi` rejected).
- **`TransformedDistribution(base_dist, transforms)`:**
  - Supported ONLY for exact closed-form identities:
    - `Normal(mu, sigma)` + `[ExpTransform]` -> `log_normal(mu, sigma)`
    - `Gamma(alpha, beta)` + `[PowerTransform(-1)]` -> `inv_gamma(alpha, beta)`
    - `Normal(mu, sigma)` + `[AffineTransform(loc=a, scale=b)]` (with proven `b > 0`) -> `normal(a + b * mu, b * sigma)`
    - `Cauchy(loc, scale)` + `[AffineTransform(loc=a, scale=b)]` (with proven `b > 0`) -> `cauchy(a + b * loc, b * scale)`
    - `Laplace(loc, scale)` + `[AffineTransform(loc=a, scale=b)]` (with proven `b > 0`) -> `laplace(a + b * loc, b * scale)`
    - `StudentT(df, loc, scale)` + `[AffineTransform(loc=a, scale=b)]` (with proven `b > 0`) -> `student_t(df, a + b * loc, b * scale)`
    - `Uniform(lo, hi)` + `[AffineTransform(loc=a, scale=b)]` (with proven `b > 0`) -> `uniform(a + b * lo, a + b * hi)`
    - `Exponential(rate)` + `[AffineTransform(loc=0, scale=b)]` (with proven `b > 0`) -> `exponential(rate / b)`
    - `HalfNormal(sigma)` + `[AffineTransform(loc=0, scale=b)]` (with proven `b > 0`) -> `half_normal(b * sigma)`
    - `HalfCauchy(scale)` + `[AffineTransform(loc=0, scale=b)]` (with proven `b > 0`) -> `half_cauchy(b * scale)`
    - Composed `AffineTransform` chains are folded before matching.
  - All other `TransformedDistribution`s (e.g. `SigmoidTransform`, `SoftplusTransform`, `StickBreakingTransform`, `OrderedTransform`, `ComposeTransform` with non-linear steps, `AffineTransform` with non-positive or unknown-sign `scale`, `AbsTransform`) raise `UnsupportedNumPyroModelError`.

---

## 5. Supported JAX Primitives & Arithmetic

- **Binary elementwise:** `add`, `sub`, `mul`, `div`, `pow`, `integer_pow`, comparisons `eq`, `ne`, `lt`, `le`, `gt`, `ge`.
- **Unary elementwise:** `neg`, `exp`, `log`, `log1p`, `expm1`, `sqrt`, `abs`, `tanh`, `sin`, `cos`, `atan`, `logistic` (`jax.nn.sigmoid` / `expit`), `square` (`integer_pow[y=2]`), `inv` (`integer_pow[y=-1]`), `lgamma`, `erfc`.
- **Recognized composite `jit` / `custom_jvp_call` calls:**
  - `softplus` (`jax.nn.softplus`) -> `softplus(x)`
  - `logit` (`jax.scipy.special.logit`) -> `logit(x)`
  - `ndtr` (`jax.scipy.special.ndtr` / standard normal CDF) and `log_ndtr` (`jax.scipy.special.log_ndtr`) -> exact `.num` normal CDF / log-CDF lowering
  - `_softmax` (`jax.nn.softmax` over last axis `-1` only; other axes raise!) -> `softmax(x)`
  - `_where` / `select_n` (`jnp.where`) -> `select(cond, then_e, else_e)`
  - `_diag` (`jnp.diag` on 1D vector with `k=0` only; off-diagonal or matrix-to-diag extraction raises!) -> `diag(v)`
  - `logsumexp` over the last axis -> `log_sum_exp(x)`
  - `relu` -> `relu(x)`
- **Constants & `iota`:**
  - Closed-over Python/NumPy/JAX array constants captured from the model closure are preserved and folded or lifted automatically into `builder.extracted_data`.
  - Static `iota` (`jnp.arange(N)` with positive shape and integer/float dtype) is folded to a constant array.
- **Linear algebra & contractions:**
  - `dot_general` corresponding to standard vector-vector inner product (`@`), matrix-vector product (`@`), or matrix-matrix product (`@`) with matching named contracting dims. Arbitrary batched/transposed `einsum` contractions raise.
  - `transpose`: 2D matrix transpose `(1, 0)` (plus arbitrary constant-array transposes); non-identity transposes on rank `> 2` dynamic arrays raise.
- **Reductions:**
  - `reduce_sum` over last axis (or all axes for `factor` / scalar reductions) -> `sum(x)` or `dot(a, b)` where exact; reductions over non-trailing axes raise.
- **Indexing, slicing, concatenation & stacking:**
  - `gather` corresponding to `a[idx]` or `a[idx, k]` where `idx` is an integer data array over a declared dim (inferred as `index[TargetDim][ObsDim]`) and `k` is a non-negative integer constant (marking that dim as `seq`).
  - `slice`: single-index static integer selection and contiguous unit-stride partial slices (`a[start:stop]`) along a named axis (chained singleton slices across axes supported); strided or empty/out-of-bounds slices raise.
  - `concatenate` (axis `0`, up to 16 operands of matching rank and compatible non-concat dims, plus arbitrary constant-array concatenation) and `stack` (`jnp.stack`, up to 16 same-shape operands, plus constant-array stacking).
- **Broadcasting & shape ops:**
  - `broadcast_in_dim` is accepted ONLY when every axis aligns unambiguously by named dim; introducing unmatched unnamed axes or broadcasting mismatched dims raises.
  - `reshape` (except pure unnamed size-1 axis insertion/removal without transpose or constant reshapes), `pad` (outside recognized `_diag`), `scatter`, `sort`, `fft`, `cholesky`, `triangular_solve`, `cond`, `scan`, `while`, `pjit` (unrecognized), `pure_callback`, etc. raise `UnsupportedNumPyroModelError`.
- **Numeric precision & casts (`convert_element_type`):**
  - Safe widening casts (e.g. `int32 -> float64`, `int64 -> float64`, `float32 -> float64`, `int32 -> int64`, `bool -> float64`? No, bool->float changes semantics unless explicitly handled; reject `bool` casts and any lossy float->int, float64->float32, or narrowing int casts!).
  - When `jax_enable_x64=False` (JAX default), `float32` inputs are promoted to `.num`'s `float64` evaluation; explicit `float64 -> float32` downcasts always raise `UnsupportedNumPyroModelError`.

---

## 6. Support Boundary Contract

`.num` densities enforce strict interior support on continuous and discrete parameters (`poisson` rate `> 0`, `bernoulli`/`binomial` probability `0 < p < 1`, `half_normal`/`exponential`/`gamma`/`log_normal`/`weibull` value `> 0`, `beta` value in `(0, 1)`). Constant distribution parameters that violate strict interior support raise `UnsupportedNumPyroModelError` at lowering time rather than silently differing at boundary points.
