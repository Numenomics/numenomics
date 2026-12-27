# Stan → `.num` lowering specification

The importer has one rule above all others: **the emitted `.num` model has the
same log density as the Stan program, up to a constant that does not depend on
parameters, or the import fails with `StanImportError::Unsupported`.** It never
drops a prior or likelihood term, and it never emits `.num` that does not
compile.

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
- A cycle is `Unsupported`, and the message names the cycle.

## 2. Dimensions

A size is reduced to a linear form over integer data (`c₀ + Σ cᵢ·nᵢ`); equal
forms are the same dimension.

| Stan size | `.num` dimension |
|---|---|
| `N` (integer data) | `N` |
| `3` | `Dim3 = 3` |
| `N_obs + N_mis` | `N_obs_plus_N_mis`, bound by the caller; reported as a warning |
| `int N = N_obs + N_mis;` in `transformed data` | the same dimension, named `N` |
| anything else (`max(g)`, `num_elements(x) / 2`) | `Unsupported` |

A dimension is declared `seq` when a literal or lagged index (`beta[1]`,
`y[t - 1]`) or the value of its loop variable is used. A dimension used as a
value (`1.0 / N`) becomes `sum(ones(N))`.

## 3. Indices

Stan is 1-based and `.num` is 0-based.

- `x[1]` → `x[0]`; `x[t - 1]` with loop variable `t` → `x[t - 1]`.
- An integer data array used as an index has type `index[D]`, where `D` is the
  dimension it indexes. The caller subtracts 1 when binding (warning).
- The same array, or a loop variable, used as a *number* is emitted as `g + 1`.
- `x[, j]` is supported if `.num` can select that axis. Ranges are `Unsupported`.

## 4. Vectorized statements

`y ~ dist(a, b)` becomes one plate per batch dimension of `y`. Arguments are
indexed *structurally*: `X * beta` → `X[i] @ beta`, `alpha[g]` → `alpha[g[i]]`,
`mean(x)` stays `mean(x)`.

- `to_vector(Z) ~ dist(...)` with `matrix[K, J] Z` → plates over `K` and `J`.
  A square `matrix[K, K]` parameter is `Unsupported`: a `.num` plate stack
  cannot hold one dimension twice.
- `std_normal()` → `normal(0, 1)`.
- `normal_id_glm(X, a, b, s)` and the other `_glm` forms → the plain
  distribution at `a + X * b`.
- `<lower=0>` parameters with `normal(0, s)`, `cauchy(0, s)` or
  `student_t(nu, 0, s)` → the `half_*` family. Data is never half-folded.
- `T[a, b]` → `| trunc(a, b)`.
- Other bounds are kept: `lower(a)`, `upper(b)`, `interval(a, b)`.

## 5. Matrix algebra

- `*` is `@` or elementwise, decided by type. `/` between two integers truncates
  in Stan and is `Unsupported`.
- `'` on a vector changes only its orientation. On a matrix, `A' * v` → `v @ A`,
  `v' * A'` → `A @ v`, `A' * B'` → `(B @ A)'`. A binding `u = (...)'` is stored
  untransposed and read back through its named dimensions. `A' * B` has no
  `.num` form.
- `rep_vector(0, N)` → `zeros(N)`, `rep_vector(1, N)` → `ones(N)`,
  `rep_vector(v, N)` → `expand(v, N)`, `rep_matrix(v, R, C)` → `v * ones(R, C)`.
- `gp_*_cov(x, s, l)` → `rbf`, `matern32`, `matern52`, `ou`, `periodic`.
  `add_diag(K, s)` → `K + diag(s, N)`. `K + c` → `K + c * dense(ones(N, N))`.
- `multi_normal_cholesky(mu, cholesky_decompose(K))` → `mv_normal(mu, K)`, and
  `multi_normal(mu, L * L')` → `mv_normal_chol(mu, L)`: the same densities.

## 6. `target +=`

The right-hand side splits at `+` and `-` when a term is a density call.

| Term | `.num` |
|---|---|
| `d_lpdf(y \| ...)`, `d_lpmf`, `d_lupdf`, `d_lupmf` | the same as `y ~ d(...)` |
| `w * d_lpdf(y \| ...)` | `... \| weight(w)` |
| `d_lccdf(y \| ...)` / `d_lcdf(y \| ...)` | `observe y ~ d(...) \| cens(y, _)` / `cens(_, y)` |
| free of parameters | dropped as a constant, with a warning |
| any other expression | `potential(vars) += expr`, plated if it is a vector |
| a density call inside another expression | `Unsupported` |

`real lprior = 0; lprior += ...; target += lprior;` is expanded in place.

## 7. Parameters without a prior

Stan's implicit prior is uniform over the constrained space. With two finite
bounds that are free of parameters it is `uniform(a, b)`, and on a simplex it is
`dirichlet(ones(K))`. Every other case is `Unsupported`.

## 8. Loop-assigned containers and locals

`for (n in 1:N) p[n] = f(n);` becomes the binding `p = f(...)` when `f` can be
written over whole vectors. If not, `f(n)` is inlined where `p[n]` is used.
Loop-local variables become bindings inside the plate.

A variable whose definition has no `.num` form is an error only if the density
uses it. If not, it is omitted with a warning.

A constraint on a transformed parameter (`real<lower=0> s2 = ...`) is a runtime
check in Stan. It is not emitted, and a warning says so.

## 9. Generated quantities

They cannot change the posterior. Each one becomes `emit name = expr`. If it has
no `.num` form (`*_rng`, `log_lik` density loops, user-defined functions), it is
omitted with a warning that names it.

## 10. Always `Unsupported`

`if`, `while`, `print`, `reject`, calls to user-defined functions that affect
the density, element-wise bounds, a second sampling statement for one parameter,
a sampling statement on a transformed parameter, reassignment, `append_row` and
other functions with no `.num` form, and names that are `.num` keywords.
