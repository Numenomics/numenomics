# numenomics (R)

Native Rust probabilistic programming language (**Numenomics PPL**, `.num`) and **Cascade** Bayesian inference engine for R, with an ergonomic `model({})` DSL, `data.frame`/`tibble` tabular inputs, fast inference modes (`optimize_num`, `laplace_num`, `pathfinder_num`), full Bayesian workflow diagnostics, and `brms` / BridgeStan integration.

## Installation

Install prebuilt binaries from [Numenomics R-universe](https://numenomics.r-universe.dev) (no local Rust or C++ toolchain required on macOS, Windows, or Ubuntu):

```r
install.packages(
  "numenomics",
  repos = c("https://numenomics.r-universe.dev", "https://cloud.r-project.org")
)
```

Or install from a local repository checkout (requires Cargo):

```bash
R CMD INSTALL bindings/numenomics-r
```

## Declarative Modeling (`model({})`) & Tabular Inputs

Write models directly in R using `model({})` (or pass raw `.num` strings) and supply either named lists or `data.frame` / `tibble` objects directly to `explain_num()`, `sample_num()`, `optimize_num()`, `laplace_num()`, `pathfinder_num()`, and `predict_numfit()` (or inspect the bound payload and factor encodings with `prepare_tabular_data()`):

```r
library(numenomics)

schools <- model({
  G <- dim_set()
  N <- dim_set()
  g[N] <- data(index(G))
  y[N] <- data(real())
  mu ~ normal(0, 5)
  tau: positive ~ half_normal(5)
  sigma: positive ~ exponential(1)
  for (j in G) { a[j] ~ normal(mu, tau) }
  for (i in N) { observe(y[i] ~ normal(a[g[i]], sigma)) }
}, name = "schools")

df <- data.frame(
  g = c("north", "north", "south", "south"),
  y = c(1.0, 1.2, 2.0, 2.1)
)

prepared <- prepare_tabular_data(df, schools)
explain_num(schools, df)
fit <- sample_num(schools, df, chains = 4L, warmup = 200L, draws = 500L, seed = 42)
summary(fit)
```

## Fast Inference Modes (`optimize_num`, `laplace_num`, `pathfinder_num`)

Run fast L-BFGS MAP / penalized-MLE point estimation, Laplace Gaussian approximation at the MAP mode, or multi-path Pathfinder with PSIS importance resampling—either via dedicated helpers or through `sample_num(..., mode = ...)`:

```r
opt <- optimize_num(schools, df, jacobian = TRUE)
lap <- laplace_num(schools, df, draws = 1000L, seed = 42)
pf  <- pathfinder_num(schools, df, paths = 4L, draws = 1000L, seed = 42)

# Or select the engine/mode directly in sample_num():
fit_pf   <- sample_num(schools, df, mode = "pathfinder", draws = 1000L, seed = 42)
fit_nuts <- sample_num(schools, df, mode = "nuts", chains = 4L, warmup = 200L, draws = 500L)
```

## Prediction, Model Criticism & Calibration

```r
newdata <- data.frame(g = c("north", "new_school"))

lin  <- posterior_linpred(fit, newdata, seed = 42)
ep   <- posterior_epred(fit, newdata, seed = 42)
pp   <- posterior_predict(fit, newdata, allow_new_levels = TRUE, seed = 42)

# Compare against a Student-t alternative with PSIS-LOO and Bayesian stacking
schools_t <- model({
  G <- dim_set()
  N <- dim_set()
  g[N] <- data(index(G))
  y[N] <- data(real())
  mu ~ normal(0, 5)
  tau: positive ~ half_normal(5)
  sigma: positive ~ exponential(1)
  for (j in G) { a[j] ~ normal(mu, tau) }
  for (i in N) { observe(y[i] ~ student_t(4, a[g[i]], sigma)) }
}, name = "schools_t")
fit_t <- sample_num(schools_t, df, chains = 4L, warmup = 200L, draws = 500L, seed = 42)

loo1 <- loo_num(fit, df)
loo2 <- loo_num(fit_t, df)
cmp  <- loo_compare_num(list(normal = loo1, student_t = loo2))
ps   <- priorsense_num(fit, df, alpha = 1.05)
sbc  <- sbc_num(schools, df, sims = 24L, chains = 2L, warmup = 80L, draws = 80L)
```

## `brms` & Stan Integration

Translate Stan or `brms` models to canonical `.num` (zero C++ toolchain required), or run Cascade directly on `brms` formulas (returns a `brmsfit` compatible with `summary()` and `brms::pp_check()`):

```r
# Zero-C++ translation to canonical .num
num_spec <- brms_to_num(brms_fit_or_stan_code)
stan_spec <- import_stan(stan_source, model_name = "my_model")

# Fit a brms formula directly with Cascade (requires brms, rstan, and bridgestan)
fit_brm <- brm_cascade(
  y ~ x + (1 | group),
  data = my_data,
  chains = 4L,
  iter = 2000L,
  cores = 4L
)
summary(fit_brm)
brms::pp_check(fit_brm)
```

## Running Tests

```bash
Rscript -e 'testthat::test_local("bindings/numenomics-r")'
```

## License

Licensed under the [Apache License, Version 2.0](../../LICENSE).
