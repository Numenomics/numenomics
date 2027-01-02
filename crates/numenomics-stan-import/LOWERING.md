# Stan → `.num` lowering specification

The importer has one rule above all others: **the emitted `.num` model has the
same log density as the Stan program, up to a constant that does not depend on
parameters, or the import fails with `StanImportError::Unsupported`.** It never
drops a prior or likelihood term, it never emits `.num` that does not compile,
and it never panics.

Stan also rejects draws at run time: a violated constraint, a negative scale, a
matrix that is not positive definite. `.num` checks distribution arguments, but
nothing inside an expression. For each other check the importer does one of two
things:

- It proves that no draw can fail. `range.rs` bounds every expression from the
  declared constraints and the functions applied to them.
- It refuses the construct.

A check that involves no parameters needs no proof. It gives the same answer for
every draw, so if it fails, Stan has no posterior to preserve. This holds only
where Stan evaluates the check for every draw. In a branch that a parameter picks
(`x > 0 ? sqrt(d) : 1`), a failure in data rejects some draws only, so there data
needs the same proof as parameters. A named value carries this with it:
`z = sqrt(d)` counts as possibly undefined wherever such a branch reads `z`.

"Defined" means a finite value. `log(x)`, `1 / x` and `x^-1` need `x` away from 0,
`logit(p)` needs `0 < p < 1`, `log1m(p)` needs `p < 1`, and `log_diff_exp(a, b)`
needs `a > b`. An end of a range that is reached only with probability zero counts
as excluded. `.num` faults on an infinite intermediate value, also inside
`target +=`, where Stan can turn it into a finite one: `exp(-1 / 0)` is 0 in Stan,
and so is `log_sum_exp(log(0), 0)`. The import then rejects draws that Stan
accepts. The proofs ignore overflow and rounding, and assume that sizes are at
least one.

Pipeline: `lexer → parser → translate (typed expressions) → emit (statements,
ordering, printing)`.

## 1. Statement order

A Stan block may use a parameter before the statement that gives its prior.
`.num` declares a parameter *with* its prior, so order matters.

- Each sampling statement, `target +=` term and top-level binding is a *leaf*.
  A leaf defines at most one name (a parameter or a binding) and uses the names
  that occur free in it.
- Leaves are emitted in topological order. Among leaves that are ready, the one
  that comes first in the source goes first, so an already valid order is kept.
- Statements in one `for` loop are separate leaves. Neighbours from the same
  loop share one `plate`; the loop splits only when dependencies require it.
- A cycle is `Unsupported`, and the message names the cycle. A parameter in its
  own prior is a cycle (`x ~ normal(x, 1)`), unless each element reads only
  earlier ones (`h[t] ~ normal(h[t - 1], s)`).

## 2. Dimensions

A size is reduced to a linear form over integer data and constant-indexed 1D
integer `data` arrays (`c₀ + Σ cᵢ·aᵢ`, where each atom `aᵢ` is either a scalar
integer `data` variable `N` or a positive-literal 1-based lookup `arr[c]` into
a declared 1D `int` `data` array such as `brms`'s `knots_1[1]` or `Jmo[1]`);
equal forms are the same dimension.

| Stan size | `.num` dimension |
|---|---|
| `N` (integer data) | `N` |
| `3` | `Dim3 = 3` |
| `knots_1[1]`, `Jmo[1]` (1D `int` data array, positive literal `c >= 1`) | `knots_1_1`, `Jmo_1` (disambiguated on collision), unified across blocks, with a zero-parameter runtime equality guard `sum(ones(D)) == arr[c - 1]` and an import warning; automatically inferred from shaped data arrays (e.g. `Zs_1_1`, `con_simo_1`) when binding JSON |
| `N_obs + N_mis`, `knots_1[1] - 1` | `N_obs_plus_N_mis`, `knots_1_1_minus_1`, bound by the caller (with runtime equality guard when indexed); reported as a warning |
| `int N = N_obs + N_mis;` in `transformed data` | the same dimension, named `N` |
| `arr[0]`, `arr[-1]`, `arr[i]`, `arr[c]` with `c > static_len`, non-1D/real/parameter arrays | `Unsupported` |
| a size variable that is assigned twice, or declared twice | `Unsupported` |
| anything else (`max(g)`, `num_elements(x) / 2`) | `Unsupported` |

A dimension is declared `seq` when a literal or lagged index (`beta[1]`,
`y[t - 1]`) or the value of its loop variable is used. A dimension used as a
value (`1.0 / N`) becomes `sum(ones(N))`.

### 2a. General static-literal & `data`-dimension unification

Before lowering, a whole-program unification pass over `data`, `transformed
data`, `parameters`, `transformed parameters`, `model`, and `generated
quantities` resolves two common Stan / `brms` / `ulam` dimension patterns
without hardcoding identifier names:

- **Static-literal specialization (`D == Static(K)`)**: when a `data` integer
  dimension `D` meets a compile-time-known positive static length `K` (for
  example `mu[n] = transpose([mu1[n], mu2[n], 0])`, `sigma = transpose([s1, s2])`,
  or a `vector[K]` / `matrix[K, K]` data container paired with a `vector[D]` /
  `matrix[D, D]` declaration), `D` is specialized to `D = K` in the `.num`
  header with an explicit import warning, and binding rejects any data payload
  supplying `D != K`. Conflicting specializations (`D == 2` and `D == 3`),
  non-positive lengths (`K <= 0`), and violations of declared `<lower, upper>`
  bounds fail closed at import time.
- **`data`-dimension equality unification (`D1 == D2`)**: when a `for (n in
  1:D1)` loop indexes a container declared over a distinct `data` dimension
  `D2`, or an assignment / elementwise operation combines distinct `data`
  dimensions `D1` and `D2`, they unify into one canonical `.num` dimension while
  keeping both dimensions in the header, emitting a zero-parameter runtime
  equality guard `potential() += log(select(sum(ones(D2)) == sum(ones(D1)), 1, 0))`
  (also checked at JSON data-binding time), and emitting an explicit import
  warning. Disjoint constant bounds, algebraic contradictions (`N == N + 1`),
  and conflicts with shifted `transformed data` container-build constraints
  fail closed at import time.

## 3. Indices

Stan is 1-based and `.num` is 0-based.

- `x[1]` → `x[0]`; `x[t - 1]` with loop variable `t` → `x[t - 1]`.
- A lag needs a guard against the first element, written with the loop variable
  and a literal: `t == 1 ? start : x[t - 1]`. Without one it is `Unsupported`.
- An integer data array used as an index has type `index[D]`, where `D` is the
  dimension it indexes. The caller subtracts 1 when binding (warning).
- The same array, or a loop variable, used as a *number* is emitted as `g + 1`.
- An index that depends on parameters (`A[x > 0 ? 1 : 3]`) is `Unsupported`, also
  inside `rows(...)`: Stan rejects the draws for which it is out of bounds.
- `x[, j]` is supported if `.num` can select that axis.
- 1D and multi-dimensional slices (`x[a:b]`, `x[:b]`, `x[a:]`, `x[:]`) are
  supported: slices whose length matches a static constant or an already
  declared dimension lower to indexed comprehensions over that dimension, and
  other slices lower to masked `select(...)` plates/reductions over the
  original axis dimension without introducing unbound derived dimensions.
- Affine integer indices over a loop variable (`2 * k - 1`, `2 * k`, `t + c`)
  are supported on `seq` dimensions (checking the lower bound against loop
  guards).
- Vector/row-vector/array literals (`[a, b, c]`, `[a, b, c]'`, `{a, b, c}`,
  `[row_vec]'`) lower via `vec_like(zeros(DimK), ...)` / `expand(..., Dim1)` or
  unroll directly in index-array subsets (`theta[{1, 3}]`) and reductions.

## 4. Vectorized statements

`y ~ dist(a, b)` becomes one plate per batch dimension of `y`. Arguments are
indexed *structurally*: `X * beta` → `X[i] @ beta`, `alpha[g]` → `alpha[g[i]]`,
`mean(x)` stays `mean(x)`.

- `to_vector(Z) ~ dist(...)` with `matrix[K, J] Z` (column-major) or
  `array[K] vector[J] Z` / `array[K] row_vector[J] Z` (row-major) → plates over
  `K` and `J`. Flatten order (`ColMajor` vs `RowMajor`) is tracked so
  exchangeable scalar-parameter priors (`std_normal()`, `normal(0, 1)`) and
  reductions work for both, while elementwise operations or batched density
  arguments refuse mixed-origin `to_vector(array_of_vec)` vs `to_vector(matrix)`
  pairings instead of silently mis-pairing entries. A square `matrix[K, K]`
  parameter is `Unsupported`: a `.num` plate stack cannot hold one dimension
  twice.
- Unconditional `std_normal` / `normal(0, 1)` slice priors on contiguous
  1-based slices `z[1] .. z[K]` of an unconstrained 2D parameter
  (`array[M] vector[N] z` or `matrix[M, N] z` with `M != N`, e.g., `brms`'s
  single-term `target += std_normal_lupdf(z_1[1])`) consolidate into a
  declarative 2D `plate` `normal(0, 1)` prior whenever all references to `z`
  index axis 0 by literals in `1..=K`. When `M` is a data dimension, the
  importer checks global consistency against inferred dimension constraints and
  emits a runtime data-only guard `M == K` (failing closed if runtime data
  supplies `M != K`). Non-contiguous slices, non-`std_normal` sibling slices,
  or conditional slice priors/uses decline consolidation cleanly.
- `std_normal()` → `normal(0, 1)`.
- `normal_id_glm(X, a, b, s)` and the other `_glm` forms → the plain
  distribution at `a + X * b`.
- A simplex, an ordered vector and a Cholesky factor are declared as a whole. A
  prior on their single elements is `Unsupported`.
- `<lower=0>` parameters with `normal(0, s)`, `cauchy(0, s)` or
  `student_t(nu, 0, s)` → the `half_*` family. This adds `log 2`, or `w log 2`
  with a weight, so it needs a weight that is free of parameters. Data is never
  half-folded.
- `T[a, b]` → `| trunc(a, b)`, if `.num` has the CDF of the family: `normal`,
  `cauchy`, `double_exponential`, `exponential`, `lognormal`, `weibull` and
  `frechet`. Other families are `Unsupported`. All supported ones are
  continuous, so the difference between `F(a)` and `F(a - 1)` does not arise.
- Other bounds are kept: `lower(a)`, `upper(b)`, `interval(a, b)`.

## 5. Matrix algebra

- `*` is `@` or elementwise, decided by type. `/` and `%/%` between two integers
  truncate toward zero in Stan (`1 / 2 == 0`, `-3 / 2 == -1`): compile-time
  integer constants evaluate exactly, while division by zero, overflow, and
  runtime integer quotients are `Unsupported`. `abs`, `sum`, `max`, `min`,
  `prod`, `size`, `?:` and comparisons keep the integer type; `fabs` and `mean`
  return `real`, and bracketed `[...]` literals are `real`.
- A comparison used as a number is `select(cond, 1, 0)`.
- `rows` and `cols` follow the Stan shape: a vector has 1 column, a row vector
  has 1 row, and `to_vector` of an R × C matrix has R · C rows. The argument of
  a size function must be defined for every draw, because Stan evaluates it.
- Stan's `fmax(NaN, 1)` is 1, and `NaN > 0` is false, where `.num` rejects the
  draw. The operands of `fmin`, `fmax`, `min`, `max` and comparisons must
  therefore be defined for every draw.
- `'` and `transpose(...)` on a vector change only its orientation. On a matrix,
  `A' * v` → `v @ A`, `v' * A'` → `A @ v`, `A' * B'` → `(B @ A)'`, a binding
  `u = (...)'` is stored untransposed and read back through its named
  dimensions, and general matrix transposes (`A' * B`, `A * B'`, `transpose(M)`,
  column slices `X[, i]`) lower to `.num`'s `transpose(...)` (1-operand
  contraction `[0, 1] -> [1, 0]`).
- `qr_thin_Q(X)`, `qr_thin_R(X)`, and `inverse(A)` on `Stage::Data` matrices
  (e.g. `brms` `decomp = "QR"` in `transformed data`) lower to `.num`'s
  `qr_thin_Q` / `qr_thin_R` / `inverse` data-stage kernels with canonical
  non-negative `R` diagonal (`X = Q * R`, `Q' * Q = I`). Parameter-dependent
  arguments remain `Unsupported`.
- `rep_vector(0, N)` → `zeros(N)`, `rep_vector(1, N)` → `ones(N)`,
  `rep_vector(v, N)` → `expand(v, N)`, `rep_matrix(v, R, C)` → `v * ones(R, C)`.
- `gp_*_cov(x, s, l)` → `rbf`, `matern32`, `matern52`, `ou`, `periodic`.
  `add_diag(K, s)` → `K + diag(s, N)`. `K + c` → `K + c * dense(ones(N, N))`.
- `multi_normal_cholesky(mu, cholesky_decompose(K))` → `mv_normal(mu, K)`, and
  `multi_normal(mu, L * L')` → `mv_normal_chol(mu, L)`: the same densities.
- `mv_normal_chol` reads only a lower triangle and rejects a diagonal that is not
  positive. `L` therefore has to be a proven Cholesky factor: a
  `cholesky_factor_*` parameter, a `cholesky_decompose`, a product of those, or
  one of them scaled by values that cannot be negative
  (`diag_pre_multiply(s, L)` needs `<lower=0>` on `s`).
- The factor in `multi_normal_cholesky` needs the same proof, because Stan
  rejects entries above the diagonal, which `mv_normal_chol` would not read.
- `multiply_lower_tri_self_transpose(L)` needs a matrix that is known to be lower
  triangular, because Stan ignores the upper triangle.
- A covariance or precision that depends on parameters must be symmetric by
  construction, because Stan rejects one that is not.
- `cov_matrix[D]`, `corr_matrix[D]`, and `cholesky_factor_cov[D]` (or `[M, N]`)
  are accepted in `data` (emitted as `real[D, D]` / `real[M, N]`; a square
  `cholesky_factor_cov[D]` is a proven Cholesky factor by Stan's data validation)
  and in `generated quantities` (emitted or omitted with a warning per §9). In
  `parameters`, they are `Unsupported` because `.num` has no support bijector for
  them; in `transformed parameters` and `model`, parameter-dependent assignments
  to them are `Unsupported` because their runtime constraint cannot be dropped.
- The hyperparameters of a kernel and the arguments of a CDF must be provably
  valid.
- `variance(y)` and `sd(y)` are 0 for a single element, as in Stan.

## 6. `target +=`

The right-hand side splits at `+` and `-` when a term is a density call.

| Term | `.num` |
|---|---|
| `d_lpdf(y \| ...)`, `d_lpmf`, `d_lupdf`, `d_lupmf` | the same as `y ~ d(...)` |
| `w * d_lpdf(y \| ...)`, `w` provably nonnegative | `... \| weight(w)` |
| `w * d_lpdf(...)` with any other `w`, or `- d_lpdf(...)` | `Unsupported` |
| `w * d_lupdf(...)` with a parameter in `w` | `Unsupported` |
| `d_lccdf(y \| ...)` / `d_lcdf(y \| ...)` | `observe y ~ d(...) \| cens(y, _)` / `cens(_, y)` |
| free of parameters | dropped as a constant, with a warning |
| any other expression | `potential(vars) += expr`, plated if it is a vector |
| normalized `d_lpdf(y \| ...)` inside an expression | exact closed-form `.num` expression for scalar `normal`, `std_normal`, `cauchy`, `double_exponential`, `exponential`, `lognormal`, `student_t`, `gamma`, `inv_gamma`, `beta`, and `multi_student_t_cholesky_lpdf` (via `mv_normal_chol_lpdf`), plus built-in `.num` density kernels `mv_normal_lpdf`, `mv_normal_chol_lpdf`, `mv_student_t_lpdf` for single-event multivariate forms, with domain/symmetry/Cholesky proofs preserved; `*_lupdf` and unproven domains remain `Unsupported` |
| discrete `d_lpmf(k \| ...)` / `d_lupmf(k \| ...)` inside an expression | exact closed-form `.num` expression for scalar and 1D vectorized `poisson`, `poisson_log`, `bernoulli`, `bernoulli_logit`, `binomial`, `binomial_logit`, `neg_binomial_2`, `neg_binomial_2_log`, `categorical`, `categorical_logit`, `multinomial`, and `multinomial_logit` (matching Stan Math's exact `include_summand` rules for `*_lupmf`, cancellation-free NB2 `log1p`/`log1p_exp` forms, and guarded `0 * log(0)` boundaries), with structural simplex and domain proofs preserved |
| `target += log_sum_exp(lps)` over a loop-built vector | `mv_normal_mix_lpdf` / `mv_student_t_mix_lpdf` for shared-covariance Gaussian/Student-t mixtures (including `vector[K] lps = log_w; for (k in 1:K) lps[k] += ...;`), or `log_sum_exp(scan_all ...)` / vectorized `log_sum_exp(...)` for general scalar component loops |

Weights in data need a declaration that says so: `vector<lower=0>[N] w`.

`real lprior = 0; lprior += ...; target += lprior;` is expanded in place
(including when declared in `transformed parameters` and incremented in
`transformed parameters` or `model`). Reading the accumulator does not empty it,
so a second `target += lprior` counts its terms again. An accumulator is
`Unsupported` if it contains a prior and is counted twice, or if one of its
terms never reaches `target`.

Bounded and truncated prior normalizers
(`- k * d_lccdf(lb | ...)`, `- k * d_lcdf(ub | ...)`, and
`- k * log_diff_exp(d_lcdf(ub | ...), d_lcdf(lb | ...))` or `d_lccdf` form)
are recognized with exact log-density parity:
- For zero-centered symmetric `student_t`, `normal`, and `cauchy` at `lb = 0`
  (with positive scale and `nu`), paired positive-support priors lower to
  `half_student_t(nu, s)` / `half_normal(s)` / `half_cauchy(s)` (emitting exact
  `(k - w * N_x) * ln(2)` whenever `k` differs from `w * N_x`, and reconciling
  split statements, weighted priors, mixed integer/real literals, and duplicate
  normalizers without double-counting `ln(2)`), even when `nu` or `s` is a
  parameter.
- For the `.num` CDF families (`dists::has_cdf`: `normal` / `std_normal`,
  `cauchy`, `double_exponential`, `logistic`, `gumbel`, `exponential`,
  `lognormal`, `weibull`, `frechet`, `pareto`), a paired whole/plated parameter
  prior whose declared bounds enforce `(lb, ub)` and `k == N_x` lowers directly
  to `| trunc(lb, ub)` / `| trunc(lb, _)` / `| trunc(_, ub)` (handling both
  constant and parameter-dependent hyperparameters).
- For other families (`uniform`, `student_t`, `gamma`, `inv_gamma`,
  `chi_square`, `inv_chi_square`, `beta`, `beta_proportion`, `rayleigh`) and
  for unpaired, mismatched-count (`k != N_x`), or per-element normalizers:
  any strictly parameter-free normalizer evaluates its exact constant offset at
  import time when compile-time constant (omitting exact-zero offsets, emitting
  `potential() += ...` for non-zero offsets, and failing closed on invalid
  constant domains), or drops a parameter-independent data constant with a
  warning. Any parameter-dependent normalizer outside the exact `half_*` and
  `dists::has_cdf` `| trunc(...)` cases is never dropped and remains
  `Unsupported`.

Per-element priors on parameter vectors and nested arrays (such as
`lprior += lognormal_lpdf(b[1] | 0, 1); lprior += normal_lpdf(b[2] | 0, 1);` or
`lscale_a_1[1][1]`) lower as `potential(...) += ...` factors paired with the
parameter's whole declaration (`flat()` or any shared vector prior), using
short-circuiting runtime support guards (with nested direct-comparison `select`
for two-sided bounds like `beta`/`beta_proportion`/`uniform`) when a
restricted-support prior targets an unconstrained parameter element. Static
out-of-bounds indices (`b[0]` or `b[k]` with `k > N` on `vector[N] b`) are
rejected at import time, including inside guarded expressions that reach `.num`.

## 6a. Data-constant `if` blocks and 1D `scatter`

- Data-constant, plate-free `if (cond) { ... } [else { ... }]` blocks (such as
  `brms`'s `if (!prior_only) { ... }`) gate observed likelihoods with
  `| mi(!cond)` and potentials with `select(cond, expr, 0.0)`, merge conditional
  assignments to outer locals via `select(cond, then_val, else_val)`, and fold
  compile-time constant conditions directly. An unconstrained `Support::Real`
  whole-parameter density inside such a guard (such as `brms` measurement-error
  `normal_id_glm_lpdf(Yl | Xc, Intercept, b, sigma)` inside `if (!prior_only)`)
  lowers to a declarative latent factor with `| mi(!cond)` whenever that
  parameter has no unconditional prior elsewhere in `transformed parameters` or
  `model`; when an unconditional prior exists (e.g., `if (flag) x ~ normal(0, 1); x ~ normal(0, 2);`),
  the guarded branch falls back to a `select`-gated `potential` so the
  unconditional statement keeps the primary declaration. Parameter-dependent or
  loop-indexed `if` conditions remain `Unsupported`.
- 1D missing-value scatter updates (`vector[N] Yl = Y; Yl[Jmi] = Ymi;`) lower to
  declarative `.num` `scatter(Y, Jmi, Ymi)` (preserving exact `O(N)` reverse-mode
  gradients w.r.t. `Ymi` and zero sensitivity to dummy observed entries at `Jmi`),
  and whole-container additive updates (`mu += ...`) lower via SSA versioning.
- Shifted and unshifted container-build loops (`for (i in start:K)` with `start >= 1`,
  such as `brms`'s `for (i in 2:K) { means_X[i - 1] = mean(X[, i]); Xc[, i - 1] = X[, i] - means_X[i - 1]; }`
  and ordinal `for (i in 1:K) { means_X[i] = mean(X[, i]); Xc[, i] = X[, i] - means_X[i]; }`)
  lower via `scan_all` + `transpose(X)`. When a `transformed data` loop outside
  conditionals writes exclusively to containers declared over an independent `data`
  integer dimension `D_target` (`!= K`), the importer checks global consistency
  against any previously inferred dimension constraints (failing closed on conflicts),
  emits a data-only guard (`D_target + (start - 1) == K` or `D_target == K`), and
  reports the inferred constraint in a warning. Loops in `transformed parameters` or
  `model`, or targeting static/derived dimensions, still require a statically
  established length.

## 6b. Threaded brms normal GLMs

For `target += reduce_sum(callback, seq, grain, ...)`, the importer recognizes
the additive row likelihood generated by brms. It checks the integer sequence
constructor, the callback signature and body, the chunk length, and the mapping
from local row `j` to absolute row `j + start - 1`. The shared arguments must
be named values. The callback must add exactly one `normal_id_glm_lpdf` on
matching response and design slices with scalar intercept and residual scale.
The row offset can sum products of indexed covariates and group lookups.

These chunks partition the observations. Lowering the same contribution once
over the full observation plate preserves the density up to summation order.
A data guard requires positive grain size when the likelihood is active. The
importer preserves `prior_only` and leaves the priors outside the plate.
Other callbacks, including chunk-specific constants, side effects, changed
indexing and overloaded helpers, remain outside this subset.

## 7. Parameters without a prior

Stan's implicit prior is uniform over the constrained space. With two finite
parameter-free bounds it is `uniform(a, b)`, and on a simplex it is
`dirichlet(ones(K))`. Every other parameter without an explicit prior
(unbounded, half-bounded, ordered, Cholesky, or parameter-dependent bounds) is
emitted with `.num`'s improper `flat()` prior (with a warning).

Sampling statements on transformed expressions (`sum(phi) ~ normal(...)`,
`exp(a) ~ normal(...)`) or selected elements of a parameter (`mu[1] ~ ...`,
`theta[{1, 3}] ~ ...`) lower to `potential(...) += ...` using the exact
normalized `lpdf` (without Jacobian adjustment, matching Stan), with the
underlying parameter declared via `~ flat()` if it has no whole prior.

## 8. Loop-assigned containers, SSA locals, and `functions {}`

`for (n in 1:N) p[n] = f(n);` becomes the binding `p = f(...)` when `f` can be
written over whole vectors, `scan_all` for general scalar loop bodies, or is
inlined where `p[n]` is used. Loop-local variables become bindings inside the
plate. Straight-line whole-variable local reassignment (`u = A * z + b; u = Q * u + c;`)
is lowered via SSA versioning (while still refusing overwritten unread partial
definitions), and self-additive updates (`lp = lp + ...`) are lowered as
accumulators. Static-sized last-axis element builds (`xi[i, 1] = ...; xi[i, 2] = ...;`)
lower to `vec_like`.

Straight-line pure functions in `functions {}` (no control flow, no `target +=`,
no `_lp` or `_rng` side effects; including pure `_lpdf`/`_lpmf`/`_lupdf`/`_lupmf`
custom density wrappers such as `beta_binomial2_lpmf`, `normal_fcor_hom_lpdf`,
`normal_fcor_het_lpdf`, and `custom_normal_lpdf`) are supported via capture-free
closed-scope inlining for expression calls, `target +=`, `~` (probing all four
suffixes `_lpdf`/`_lpmf`/`_lupdf`/`_lupmf`, failing closed on overloads), and as
ODE RHS definitions in `integrate_ode_rk45` / `ode_rk45` / `ode_bdf` (including
inside pure wrapper functions), which lower to `.num`'s `ode_rk45(y0, t0, ts) with |t, y| { ... }`.
Following Stan's probability-function alias rule, statement-level `target += foo_lupdf(...)`
/ `foo_lupmf(...)` resolves a defined `foo_lpdf`/`foo_lpmf` while propagating
unnormalized (`propto`) status through nested wrappers and inner density calls:
parameter-dependent weights fail closed whenever outer, intermediate, or inner
callees are `_lupdf`/`_lupmf`, unnormalized user densities inside expressions
fail closed, and `| trunc(0, _)` normalizer folding applies only to built-in
densities (failing closed on user-defined densities).
Canonical `brms` helpers with control flow (`zero_inflated_*_lpmf`, `hurdle_*_lpmf`,
`gp_exp_quad` / `gp_matern32` / `gp_matern52` / `gp_exponential`, and `mo`) are
recognized only after strict signature, AST-body, and built-in shadow verification
(failing closed on any semantic mismatch).

A first-order 1D recurrence written as `x[1] = init;` followed by
`for (t in 2:T) { ... x[t] = step(t, x[t - 1]); }` (optionally with non-recursive
auxiliary 1D helpers `h[1] = ...; h[t] = ...;` defined before `x[t]`) becomes
`scan_all t in T init init_val with |prev| { select(t == 0, init_val, step) }`
with `T` declared `seq`, provided `x` has no other assignments, reads of `x` in
the loop are solely `x[t - 1]`, and both `init_val` and `step` (evaluated with
conservative `prev ∈ (-∞, +∞)`) are proven defined and satisfy any declared
constraint on `x`. First-order 2D plated recurrences are lowered to vector-carry
`scan_all` in both axis orders: outer-plate inner-time (`for (c in 1:C) { x[c, 1] = ...; for (t in 2:T) x[c, t] = step(x[c, t - 1]); }`,
stored transposed as `[T, C]` with cross-plate reads rejected) and outer-time
inner-channel (`state[1] = ...;` or static `state[1, 1..K] = ...;` or
`for (k in 1:K) state[1, k] = ...;` followed by `for (t in 2:T)` updating
`state[t]`, `for (k in 1:K) state[t, k]`, or static `state[t, 1..K]` depending
strictly on `t - 1`). Invalid same-step, future, lag->1, cross-plate, or
incomplete-channel dependencies fail closed with `Unsupported`. When a local residual `err` is defined elementwise as
`y - loc` for parameter-free data `y`, a location-family likelihood
`err ~ d(m, ...)` (for `normal`, `cauchy`, `student_t`, `double_exponential`)
lowers identically to `observe y ~ d(loc + m, ...)`.

A variable whose definition has no `.num` form is an error in `transformed
parameters` and `model`, even if nothing reads it: its definition may call a
function that changes `target` or rejects the draw. In `transformed data` it is
an error only if the density uses it; if not, it is omitted with a warning.

`.num` evaluates a binding even if nothing needs it, and faults where Stan stores
NaN (`real z = log(x)` for `x < 0`). Bindings that nothing reads are therefore
not emitted, and a definition that can fault for some draw is inlined where it is
used. In `transformed parameters` and `model`, a definition that can fail for some
draw and is never read is `Unsupported`: dropping it could drop a rejection. This
is stricter than Stan for `real z = log(x)`, which only stores NaN.

A constraint on a transformed parameter (`real<lower=0> s2 = ...`) rejects draws
in Stan. It is accepted if the definition proves it (`exp(x)`, `square(x)`,
`inv_logit(x)`, `softmax(x)`) and `Unsupported` if not. The definition must also
be defined for every draw: NaN violates every constraint, so
`real<lower=0> s = sqrt(x)` needs a nonnegative `x`.

## 9. Generated quantities

They cannot change the posterior. Declarative `generated quantities` are lifted
cleanly onto top-level `.num` `emit name = expr` declarations:

- **Derived deterministic quantities & summaries**: scalar, vector, and matrix
  expressions (e.g. `real diff = mu[1] - mu[2];`, `vector[N] y_hat = X * beta;`,
  `corr_matrix[D] Omega = multiply_lower_tri_self_transpose(L_Omega);`).
- **Pointwise `log_lik` loops**: `for (n in 1:N) log_lik[n] = d_lpdf(y[n] | ...);`
  and `d_lpmf(y[n] | ...)` across supported continuous, discrete, GLM, and
  multivariate families lift elementwise to vectorized `.num` `emit` expressions
  (or `scan_all` when indexing requires it) without introducing unnecessary
  `seq` dimensions.
- **Declarative `*_rng` posterior predictive quantities**: built-in Stan
  `<dist>_rng(...)` calls inside `generated quantities` (including vectorized
  forms and `for (n in 1:N) y_rep[n] = d_rng(...);`) lift onto `.num`'s
  Philox-keyed `emit ... = <family>_rng(...)` (vectorized directly for
  scalar-event families and via step-independent `scan_all` for non-vectorized
  or parameter-free draws; 1-based categorical/ordered draws add `+ 1` to match
  Stan).
- **Block-scope isolation**: `model {}` local variables are pruned before
  lowering `generated quantities`, and any `model {}` binding sharing a name
  with a `generated quantities` `emit` is disambiguated so `.num` never
  collides.
- **Fail-closed boundaries**: stateful imperative loops (`while`, mutable
  cross-iteration accumulators outside supported recurrences, parameter-dependent
  `if`), impure/custom user-defined `_rng` functions, unsupported `*_lpdf`/
  `*_lpmf` families, and reuse of a random `*_rng` generated quantity across
  multiple `emit`s (which would silently decouple draws) are omitted with an
  explicit warning naming the quantity and reason; the posterior and all other
  `emit`s remain intact.

## 10. Always `Unsupported`

Parameter-dependent or loop-indexed `if`, `while`, `print`, `reject`, calls to
impure/control-flow user-defined functions outside `generated quantities`,
element-wise bounds, a second whole sampling statement for one parameter,
loop-carried non-additive reassignment, `append_row` and other functions with no
`.num` form, and names that are `.num` keywords.
