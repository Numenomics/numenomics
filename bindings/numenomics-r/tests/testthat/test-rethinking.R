# Unit and integration tests for the `rethinking::ulam()` adapter (`R/rethinking.R`).
#
# Mocked S4 `ulam`-slot tests always run in CI without `rethinking` or `rstan`
# installed, exercising real native Rust `stan-import` -> `.num` -> certified
# compiler passes -> Cascade sampling -> `stanfit.R` / `cstanfit` assembly.
# Live `rethinking` tests run automatically whenever `rethinking` is installed.

make_mock_ulam_class <- function(class_name) {
  methods::setClass(
    class_name,
    slots = c(
      call = "language",
      model = "character",
      stanfit = "ANY",
      coef = "numeric",
      vcov = "matrix",
      data = "list",
      start = "list",
      pars = "character",
      formula = "list",
      formula_parsed = "list"
    ),
    where = topenv(environment())
  )
  class_name
}

ulam_linreg_stan <- "
data{
    vector[40] height;
    vector[40] weight;
}
parameters{
    real a;
    real b;
    real<lower=0> sigma;
}
model{
    vector[40] mu;
    sigma ~ exponential( 1 );
    b ~ normal( 0 , 5 );
    a ~ normal( 170 , 20 );
    for ( i in 1:40 ) {
        mu[i] = a + b * weight[i];
    }
    height ~ normal( mu , sigma );
}
"

ulam_hier_loglik_stan <- "
data{
    vector[24] y;
    array[24] int cid;
}
parameters{
    vector[3] a;
    real a_bar;
    real<lower=0> sigma_a;
    real<lower=0> sigma;
}
model{
    vector[24] mu;
    sigma ~ exponential( 1 );
    sigma_a ~ exponential( 1 );
    a_bar ~ normal( 0 , 5 );
    a ~ normal( a_bar , sigma_a );
    for ( i in 1:24 ) {
        mu[i] = a[cid[i]];
    }
    y ~ normal( mu , sigma );
}
generated quantities{
    vector[24] log_lik;
    vector[24] mu;
    for ( i in 1:24 ) {
        mu[i] = a[cid[i]];
    }
    for ( i in 1:24 ) log_lik[i] = normal_lpdf( y[i] | mu[i] , sigma );
}
"

test_that("numenomics_ulam_fit fits a 1D ulam linear regression via native stan-import -> Cascade", {
  cls <- make_mock_ulam_class("NumenomicsMockUlamLinreg")
  on.exit(methods::removeClass(cls, where = topenv(environment())), add = TRUE)

  set.seed(2026)
  weight <- seq(-2, 2, length.out = 40L)
  height <- 178 + 4.5 * weight + rnorm(40L, mean = 0, sd = 1.5)
  ols <- stats::lm(height ~ weight)

  mock_obj <- methods::new(
    cls,
    call = quote(ulam(flist, data = d, sample = FALSE)),
    model = ulam_linreg_stan,
    stanfit = NULL,
    coef = numeric(0L),
    vcov = matrix(numeric(0L), nrow = 0L, ncol = 0L),
    data = list(height = height, weight = weight, unused_label = rep("x", 40L)),
    start = list(),
    pars = c("a", "b", "sigma"),
    formula = list(quote(height ~ dnorm(mu, sigma))),
    formula_parsed = list(link_funcs = list(mu = list(N = 40L)))
  )

  fit <- numenomics_ulam_fit(
    mock_obj,
    chains = 2L,
    iter = 300L,
    warmup = 150L,
    seed = 42
  )

  expect_true(isS4(fit))
  expect_true(methods::validObject(fit))
  expect_s4_class(fit, cls)
  expect_identical(fit@model, ulam_linreg_stan)
  expect_identical(fit@data, mock_obj@data)
  expect_identical(fit@formula, mock_obj@formula)
  expect_equal(as.character(fit@call[[1L]]), "numenomics_ulam_fit")

  # `@coef` named numeric vector & `@vcov` symmetric covariance matrix
  expect_true(is.numeric(fit@coef))
  expect_setequal(names(fit@coef), c("a", "b", "sigma"))
  expect_true(is.matrix(fit@vcov))
  expect_equal(dim(fit@vcov), c(3L, 3L))
  expect_identical(rownames(fit@vcov), names(fit@coef))
  expect_identical(colnames(fit@vcov), names(fit@coef))
  expect_equal(fit@vcov, t(fit@vcov), tolerance = 1e-12)
  expect_true(all(diag(fit@vcov) > 0))

  # Posterior means accurately recover OLS / true parameters
  expect_equal(unname(fit@coef["a"]), unname(stats::coef(ols)[1L]), tolerance = 0.6)
  expect_equal(unname(fit@coef["b"]), unname(stats::coef(ols)[2L]), tolerance = 0.4)
  expect_equal(unname(fit@coef["sigma"]), summary(ols)$sigma, tolerance = 0.5)

  # Provenance attributes & backend metadata
  expect_equal(attr(fit, "numenomics_backend"), "native")
  expect_s3_class(attr(fit, "numenomics_fit"), "numfit")
  expect_true(is.list(attr(fit, "numenomics_diagnostics")))
  expect_equal(attr(fit, "numenomics_diagnostics")$n_chains, 2L)
  expect_equal(attr(fit, "numenomics_diagnostics")$draws_per_chain, 150L)
  expect_equal(attr(fit, "nobs"), 40L)

  # `cstanfit` shim contract for `rethinking` 2.x generics
  csf <- attr(fit, "cstanfit")
  expect_s3_class(csf, "CmdStanMCMC")
  expect_s3_class(csf, "CmdStanFit")
  expect_equal(csf$num_chains(), 2L)
  expect_equal(csf$metadata()$iter_sampling, 150L)
  expect_equal(csf$metadata()$iter_warmup, 0L)
  expect_equal(nrow(csf$time()$chains), 2L)

  draws <- csf$draws()
  expect_true(posterior::is_draws_array(draws))
  expect_equal(dim(draws), c(150L, 2L, 3L))
  expect_setequal(posterior::variables(draws), c("a", "b", "sigma"))

  s_tbl <- csf$summary(variables = c("a", "b"), "mean", "sd", "ess_bulk")
  expect_equal(as.character(s_tbl$variable), c("a", "b"))
  expect_equal(s_tbl$mean, unname(fit@coef[c("a", "b")]), tolerance = 1e-10)

  # `@stanfit` slot populated (real rstan::stanfit if rstan installed, else stanfit.R components)
  if (requireNamespace("rstan", quietly = TRUE)) {
    expect_s4_class(fit@stanfit, "stanfit")
    expect_equal(fit@stanfit@sim$chains, 2L)
    expect_equal(fit@stanfit@sim$n_save, c(150L, 150L))
    expect_equal(fit@stanfit@stanmodel@model_code, ulam_linreg_stan)
  } else {
    expect_true(is.list(fit@stanfit))
    expect_equal(fit@stanfit$sim$chains, 2L)
    expect_equal(fit@stanfit$sim$n_save, c(150L, 150L))
    expect_equal(fit@stanfit$sim$iter, 300L)
    expect_equal(fit@stanfit$sim$warmup, 150L)
    expect_setequal(fit@stanfit$model_pars, c("a", "b", "sigma"))
  }
})

test_that("numenomics_ulam_fit handles hierarchical 1-based Stan indices and log_lik GQ for WAIC/PSIS", {
  cls <- make_mock_ulam_class("NumenomicsMockUlamHier")
  on.exit(methods::removeClass(cls, where = topenv(environment())), add = TRUE)

  set.seed(101)
  cid <- rep(1:3, each = 8L)
  true_a <- c(-3.0, 0.0, 3.0)
  y <- true_a[cid] + rnorm(24L, mean = 0, sd = 0.5)

  mock_obj <- methods::new(
    cls,
    call = quote(ulam(flist, data = d, log_lik = TRUE, sample = FALSE)),
    model = ulam_hier_loglik_stan,
    stanfit = NULL,
    coef = numeric(0L),
    vcov = matrix(numeric(0L), nrow = 0L, ncol = 0L),
    data = list(y = y, cid = cid),
    start = list(),
    pars = c("a", "a_bar", "sigma_a", "sigma", "log_lik"),
    formula = list(quote(y ~ dnorm(mu, sigma))),
    formula_parsed = list(link_funcs = list(mu = list(N = 24L)))
  )

  fit <- numenomics_ulam_fit(
    mock_obj,
    chains = 2L,
    iter = 300L,
    warmup = 150L,
    seed = 77
  )

  expect_true(methods::validObject(fit))

  # 1-based Stan indexing for vector parameter `a[1..3]` and exclusion of `log_lik` from `@coef`/`@vcov`
  expected_coef_names <- c("a[1]", "a[2]", "a[3]", "a_bar", "sigma_a", "sigma")
  expect_setequal(names(fit@coef), expected_coef_names)
  expect_false(any(grepl("^log_lik", names(fit@coef))))
  expect_equal(dim(fit@vcov), c(6L, 6L))
  expect_identical(rownames(fit@vcov), names(fit@coef))
  expect_identical(colnames(fit@vcov), names(fit@coef))

  # Group means recovered in exact 1-based index order (`a[1] < a[2] < a[3]`)
  expect_lt(fit@coef[["a[1]"]], -2.0)
  expect_lt(abs(fit@coef[["a[2]"]]), 1.0)
  expect_gt(fit@coef[["a[3]"]], 2.0)

  # `log_lik[1..24]` present in posterior draws and matches exact `dnorm(..., log = TRUE)`
  csf <- attr(fit, "cstanfit")
  ll_draws <- csf$draws(variables = "log_lik")
  expect_equal(dim(ll_draws), c(150L, 2L, 24L))
  expect_equal(posterior::variables(ll_draws), paste0("log_lik[", 1:24, "]"))
  ll_mat <- posterior::as_draws_matrix(ll_draws)
  expect_true(all(is.finite(ll_mat)))

  # Spot-check draw 1 pointwise log-likelihood against R's `dnorm(..., log = TRUE)`
  all_mat <- posterior::as_draws_matrix(csf$draws())
  a_draw1 <- c(all_mat[1L, "a[1]"], all_mat[1L, "a[2]"], all_mat[1L, "a[3]"])
  sigma_draw1 <- as.numeric(all_mat[1L, "sigma"])
  expected_ll1 <- stats::dnorm(y, mean = a_draw1[cid], sd = sigma_draw1, log = TRUE)
  expect_equal(as.numeric(ll_mat[1L, ]), expected_ll1, tolerance = 1e-6)

  # `stanfit` metadata preserves exact vector dimensions `par_dims$a == 3L` & `par_dims$log_lik == 24L`
  sf_par_dims <- if (requireNamespace("rstan", quietly = TRUE)) {
    fit@stanfit@par_dims
  } else {
    fit@stanfit$par_dims
  }
  expect_equal(sf_par_dims$a, 3L)
  expect_equal(sf_par_dims$log_lik, 24L)
  expect_equal(sf_par_dims$sigma, integer(0L))

  # If `loo` is installed, `cstanfit$loo()` computes finite ELPD/LOOIC
  if (requireNamespace("loo", quietly = TRUE)) {
    loo_res <- suppressWarnings(csf$loo())
    expect_true(is.finite(loo_res$estimates["elpd_loo", "Estimate"]))
  }
})

test_that("numenomics_ulam_fit forwards target_ess and supports non-cascade modes", {
  cls <- make_mock_ulam_class("NumenomicsMockUlamTe")
  on.exit(methods::removeClass(cls, where = topenv(environment())), add = TRUE)

  set.seed(12)
  weight <- seq(-1, 1, length.out = 40L)
  height <- 170 + 2 * weight + rnorm(40L, 0, 1)

  mock_obj <- methods::new(
    cls,
    call = quote(ulam(flist, data = d, sample = FALSE)),
    model = ulam_linreg_stan,
    stanfit = NULL,
    coef = numeric(0L),
    vcov = matrix(numeric(0L), nrow = 0L, ncol = 0L),
    data = list(height = height, weight = weight),
    start = list(),
    pars = c("a", "b", "sigma"),
    formula = list(quote(height ~ dnorm(mu, sigma))),
    formula_parsed = list()
  )

  fit_te <- numenomics_ulam_fit(
    mock_obj,
    chains = 2L,
    iter = 300L,
    warmup = 150L,
    seed = 42,
    mode = "cascade",
    target_ess = 200L
  )
  nf <- attr(fit_te, "numenomics_fit")
  expect_true(is.list(nf$target_ess_receipt))
  expect_equal(nf$target_ess_receipt$target_ess, 200L)
  expect_setequal(names(fit_te@coef), c("a", "b", "sigma"))

  fit_nuts <- numenomics_ulam_fit(
    mock_obj,
    chains = 2L,
    iter = 400L,
    warmup = 250L,
    seed = 42,
    mode = "nuts"
  )
  expect_equal(attr(fit_nuts, "numenomics_fit")$engine, "nuts")
  expect_setequal(names(fit_nuts@coef), c("a", "b", "sigma"))

  expect_error(
    numenomics_ulam_fit(
      mock_obj,
      chains = 2L,
      iter = 160L,
      warmup = 80L,
      mode = "nuts",
      target_ess = 200L
    ),
    "cascade"
  )
})

test_that("numenomics_ulam_fit accepts plain list shells from rethinking 2.x sample = FALSE and validates inputs", {
  set.seed(5)
  weight <- seq(-1, 1, length.out = 40L)
  height <- 175 + 3 * weight + rnorm(40L, 0, 1)

  unsampled_list <- list(
    formula = list(quote(height ~ dnorm(mu, sigma))),
    model = ulam_linreg_stan,
    data = list(height = height, weight = weight),
    formula_parsed = list(
      symbols = list(
        a = list(type = "par"),
        b = list(type = "par"),
        sigma = list(type = "par")
      ),
      link_funcs = list(mu = list(N = 40L))
    )
  )

  fit <- numenomics_ulam_fit(unsampled_list, chains = 2L, iter = 200L, warmup = 100L, seed = 9)
  expect_true(is.numeric(if (isS4(fit)) fit@coef else fit$coef))
  coef_v <- if (isS4(fit)) fit@coef else fit$coef
  expect_setequal(names(coef_v), c("a", "b", "sigma"))

  # Input validation errors
  expect_error(numenomics_ulam_fit(42), "ulam")
  expect_error(numenomics_ulam_fit(list(model = "", data = list())), "non-empty")
  expect_error(numenomics_ulam_fit(list(model = ulam_linreg_stan, data = 1:3)), "list or data.frame")
  expect_error(numenomics_ulam_fit(unsampled_list, chains = 0L), "chains")
  expect_error(numenomics_ulam_fit(unsampled_list, iter = 100L, warmup = 99L), "at least 2")
  expect_error(numenomics_ulam_fit(unsampled_list, mode = "bogus"), "Invalid inference mode")
  expect_error(numenomics_ulam_fit(unsampled_list, seed = -1), "seed")
  expect_error(
    numenomics_ulam_fit(
      list(model = ulam_hier_loglik_stan, data = list(y = rnorm(24), cid = rep(0:2, each = 8L))),
      chains = 1L, iter = 20L, warmup = 10L
    ),
    "1-based"
  )
})

test_that("numenomics_ulam requires rethinking with a helpful error when absent", {
  local_mocked_bindings(
    requireNamespace = function(package, ...) {
      if (identical(package, "rethinking")) return(FALSE)
      base::requireNamespace(package, ...)
    },
    .package = "base"
  )
  expect_error(
    numenomics_ulam(list(), data = list()),
    "Package 'rethinking' is required"
  )
})

test_that(".numfit_to_stan_draws_array converts 0-based 1D and 2D row-major numfit draws to 1-based Stan column-major order", {
  # Simulate a 2x3 matrix parameter `B` stored row-major by `.num` as B[0]..B[5],
  # plus a 1D vector `a[0..1]` and scalar `sigma`.
  # Row-major entries for matrix [[11, 12, 13], [21, 22, 23]]:
  # B[0]=11 (1,1), B[1]=12 (1,2), B[2]=13 (1,3), B[3]=21 (2,1), B[4]=22 (2,2), B[5]=23 (2,3)
  fake_draws <- rbind(
    c(10, 20, 11, 12, 13, 21, 22, 23, 0.5),
    c(11, 21, 11, 12, 13, 21, 22, 23, 0.6),
    c(12, 22, 11, 12, 13, 21, 22, 23, 0.7),
    c(13, 23, 11, 12, 13, 21, 22, 23, 0.8)
  )
  fake_fit <- structure(
    list(
      schema_version = "numfit/v1",
      num_source = "model m[R = 2, C = 3]() {\n    a: real[R] ~ normal(0, 1)\n    B: real[R, C] ~ normal(0, 1)\n    sigma: positive ~ exponential(1)\n}\n",
      dim_sizes = list(R = 2L, C = 3L),
      param_names = c("a[0]", "a[1]", "B[0]", "B[1]", "B[2]", "B[3]", "B[4]", "B[5]", "sigma"),
      draws = fake_draws,
      chains = 2L,
      draws_per_chain = 2L
    ),
    class = "numfit"
  )

  arr <- numenomics:::.numfit_to_stan_draws_array(fake_fit)
  expect_equal(
    posterior::variables(arr),
    c("a[1]", "a[2]", "B[1,1]", "B[2,1]", "B[1,2]", "B[2,2]", "B[1,3]", "B[2,3]", "sigma")
  )
  expect_equal(as.numeric(arr[1L, 1L, "B[1,2]"]), 12)
  expect_equal(as.numeric(arr[1L, 1L, "B[2,1]"]), 21)
  expect_equal(as.numeric(arr[1L, 1L, "B[2,3]"]), 23)

  parsed <- numenomics:::.parse_stan_par_dims(posterior::variables(arr))
  expect_equal(parsed$par_dims$a, 2L)
  expect_equal(parsed$par_dims$B, c(2L, 3L))
  expect_equal(parsed$par_dims$sigma, integer(0L))
})

test_that(".numfit_to_stan_draws_array handles constrained matrices, chol_cov[D], and matrix emits", {
  # M_pos: lower(0)[2, 3] (row-major: [[11,12,13],[21,22,23]])
  # M_int: interval(0, 1)[2, 2] (row-major: [[0.1,0.2],[0.3,0.4]])
  # L_cov: chol_cov[2] -> 2x2 (row-major: [[1,0],[0.5,2]])
  # M_gq: untyped `emit M_gq = ...` whose 2x3 shape is recovered from Stan `@model`
  row1 <- c(
    11, 12, 13, 21, 22, 23,
    0.1, 0.2, 0.3, 0.4,
    1.0, 0.0, 0.5, 2.0,
    101, 102, 103, 201, 202, 203
  )
  fake_draws <- rbind(row1, row1 + 1, row1 + 2, row1 + 3)
  fake_fit <- structure(
    list(
      schema_version = "numfit/v1",
      num_source = paste(
        "model m[R = 2, C = 3, D = 2]() {",
        "    M_pos: lower(0)[R, C] ~ normal(0, 1)",
        "    M_int: interval(0, 1)[D, D] ~ normal(0, 1)",
        "    L_cov: chol_cov[D] ~ normal(0, 1)",
        "    emit M_gq = M_pos",
        "}",
        sep = "\n"
      ),
      dim_sizes = list(R = 2L, C = 3L, D = 2L),
      param_names = c(
        paste0("M_pos[", 0:5, "]"),
        paste0("M_int[", 0:3, "]"),
        paste0("L_cov[", 0:3, "]"),
        paste0("M_gq[", 0:5, "]")
      ),
      draws = fake_draws,
      chains = 2L,
      draws_per_chain = 2L
    ),
    class = "numfit"
  )
  stan_code <- "
  parameters {
    matrix<lower=0>[2, 3] M_pos;
    matrix<lower=0, upper=1>[2, 2] M_int;
    cholesky_factor_cov[2] L_cov;
  }
  generated quantities {
    matrix<lower=0>[2, 3] M_gq = M_pos;
  }
  "

  arr <- numenomics:::.numfit_to_stan_draws_array(fake_fit, stan_code = stan_code)
  expect_equal(
    posterior::variables(arr),
    c(
      "M_pos[1,1]", "M_pos[2,1]", "M_pos[1,2]", "M_pos[2,2]", "M_pos[1,3]", "M_pos[2,3]",
      "M_int[1,1]", "M_int[2,1]", "M_int[1,2]", "M_int[2,2]",
      "L_cov[1,1]", "L_cov[2,1]", "L_cov[1,2]", "L_cov[2,2]",
      "M_gq[1,1]", "M_gq[2,1]", "M_gq[1,2]", "M_gq[2,2]", "M_gq[1,3]", "M_gq[2,3]"
    )
  )
  expect_equal(as.numeric(arr[1L, 1L, "M_pos[1,2]"]), 12)
  expect_equal(as.numeric(arr[1L, 1L, "M_pos[2,1]"]), 21)
  expect_equal(as.numeric(arr[1L, 1L, "M_int[2,1]"]), 0.3)
  expect_equal(as.numeric(arr[1L, 1L, "L_cov[2,1]"]), 0.5)
  expect_equal(as.numeric(arr[1L, 1L, "L_cov[1,2]"]), 0.0)
  expect_equal(as.numeric(arr[1L, 1L, "M_gq[1,3]"]), 103)
  expect_equal(as.numeric(arr[1L, 1L, "M_gq[2,2]"]), 202)

  parsed <- numenomics:::.parse_stan_par_dims(posterior::variables(arr))
  expect_equal(parsed$par_dims$M_pos, c(2L, 3L))
  expect_equal(parsed$par_dims$M_int, c(2L, 2L))
  expect_equal(parsed$par_dims$L_cov, c(2L, 2L))
  expect_equal(parsed$par_dims$M_gq, c(2L, 3L))
})

test_that("numenomics_ulam_fit end-to-end preserves constrained matrix and matrix GQ column-major indexing", {
  mat_stan <- "
  data {
    matrix[2, 3] Y;
  }
  parameters {
    matrix<lower=0>[2, 3] M;
  }
  model {
    for (r in 1:2) {
      for (c in 1:3) {
        M[r, c] ~ normal(2, 1);
        Y[r, c] ~ normal(M[r, c], 0.5);
      }
    }
  }
  generated quantities {
    matrix[2, 3] M_sq = M .* M;
  }
  "
  Y_mat <- matrix(c(1.0, 4.0, 2.0, 5.0, 3.0, 6.0), nrow = 2L, ncol = 3L)
  fit <- numenomics_ulam_fit(
    list(model = mat_stan, data = list(Y = Y_mat)),
    chains = 2L,
    iter = 200L,
    warmup = 100L,
    seed = 42
  )
  csf <- attr(fit, "cstanfit")
  vars <- posterior::variables(csf$draws())
  expected_m <- c("M[1,1]", "M[2,1]", "M[1,2]", "M[2,2]", "M[1,3]", "M[2,3]")
  expected_msq <- c("M_sq[1,1]", "M_sq[2,1]", "M_sq[1,2]", "M_sq[2,2]", "M_sq[1,3]", "M_sq[2,3]")
  expect_equal(vars[vars %in% expected_m], expected_m)
  expect_equal(vars[vars %in% expected_msq], expected_msq)

  # Verify row/col orientation is not transposed: Y[2, 1] = 4.0 > Y[1, 2] = 2.0
  expect_gt(fit$coef[["M[2,1]"]], fit$coef[["M[1,2]"]])
  # Verify GQ matrix element identity on draw 1
  dmat <- posterior::as_draws_matrix(csf$draws())
  expect_equal(
    as.numeric(dmat[1L, expected_msq]),
    as.numeric(dmat[1L, expected_m])^2,
    tolerance = 1e-8
  )
})

test_that("numenomics_ulam_fit rejects warmup > iter unconditionally and handles target_ess_mode/topology consistently", {
  set.seed(21)
  weight <- seq(-1, 1, length.out = 40L)
  height <- 170 + 2 * weight + rnorm(40L, 0, 1)
  shell <- list(model = ulam_linreg_stan, data = list(height = height, weight = weight))

  # `warmup > iter` must always error, even when `target_ess` is provided
  expect_error(
    numenomics_ulam_fit(shell, chains = 2L, iter = 100L, warmup = 150L),
    "warmup.*<=.*iter"
  )
  expect_error(
    numenomics_ulam_fit(shell, chains = 2L, iter = 100L, warmup = 150L, target_ess = 400L),
    "warmup.*<=.*iter"
  )

  # `warmup == iter` is allowed when any target_ess option is set (`target_ess`, `target_ess_mode`, or `topology`)
  fit_te_eq <- numenomics_ulam_fit(
    shell,
    chains = 2L,
    iter = 100L,
    warmup = 100L,
    seed = 42,
    target_ess = 200L
  )
  expect_true(is.list(attr(fit_te_eq, "numenomics_fit")$target_ess_receipt))

  fit_mode_only <- numenomics_ulam_fit(
    shell,
    chains = 2L,
    iter = 100L,
    warmup = 100L,
    seed = 42,
    target_ess_mode = "independent-pilot"
  )
  expect_true(is.list(attr(fit_mode_only, "numenomics_fit")$target_ess_receipt))

  # SingleChainPerCore (dim=3 < 4 / chains=2L) + BoundedGeometric must fail closed explicitly
  expect_error(
    numenomics_ulam_fit(
      shell,
      chains = 2L,
      iter = 100L,
      warmup = 100L,
      seed = 42,
      target_ess_mode = "bounded-geometric"
    ),
    "BoundedGeometric"
  )

  fit_topo_only <- numenomics_ulam_fit(
    shell,
    chains = 2L,
    iter = 100L,
    warmup = 100L,
    seed = 42,
    topology = "single-chain"
  )
  expect_true(is.list(attr(fit_topo_only, "numenomics_fit")$target_ess_receipt))

  # BridgeStan fallback must NOT silently drop `target_ess_mode` or `topology`
  local_mocked_bindings(
    import_stan = function(...) stop("simulated unsupported Stan construct"),
    numenomics_compile_stan = function(...) stop("must not enter BridgeStan fallback"),
    .package = "numenomics"
  )
  local_mocked_bindings(
    requireNamespace = function(package, ...) {
      if (identical(package, "bridgestan")) return(TRUE)
      base::requireNamespace(package, ...)
    },
    .package = "base"
  )
  expect_error(
    numenomics_ulam_fit(
      shell,
      chains = 2L,
      iter = 200L,
      warmup = 100L,
      target_ess_mode = "bounded-geometric"
    ),
    "simulated unsupported Stan construct"
  )
  expect_error(
    numenomics_ulam_fit(
      shell,
      chains = 2L,
      iter = 200L,
      warmup = 100L,
      topology = "single-chain"
    ),
    "simulated unsupported Stan construct"
  )
})

test_that(".ulam_prepare_num_data validates static codomain bounds and binds derived dimensions", {
  # Static codomain upper bound check
  num_static <- "model m[D_3 = 3, D_4 = 4](cid: index[D_3][D_4], y: real[D_4]) {\n  a: real[D_3] ~ normal(0, 1)\n}\n"
  expect_error(
    numenomics:::.ulam_prepare_num_data(
      list(cid = c(1L, 2L, 4L, 1L), y = rnorm(4)),
      num_static
    ),
    "exceeding static dimension"
  )

  # Derived dimension note binding (`N - 1` -> `N_minus_1`)
  num_derived <- "model m[N, N_minus_1](y: real[N]) {\n  dx: real[N_minus_1] ~ normal(0, 1)\n}\n"
  warn_notes <- c("Size `N - 1` is emitted as its own dimension `N_minus_1`; bind `N_minus_1` to that value.")
  prepared <- numenomics:::.ulam_prepare_num_data(
    list(N = 10L, y = rnorm(10)),
    num_derived,
    warnings = warn_notes
  )
  expect_equal(prepared$dims$N, 10L)
  expect_equal(prepared$dims$N_minus_1, 9L)
})

test_that("numenomics_ulam end-to-end integration works with live rethinking generics", {
  skip_if_not_installed("rethinking")

  set.seed(42)
  d <- data.frame(
    weight = seq(-2, 2, length.out = 30L)
  )
  d$height <- 178 + 5 * d$weight + rnorm(30L, 0, 1.5)

  flist <- rethinking::alist(
    height ~ dnorm(mu, sigma),
    mu <- a + b * weight,
    a ~ dnorm(178, 20),
    b ~ dnorm(0, 5),
    sigma ~ dexp(1)
  )

  # `sample = FALSE` matches `rethinking::ulam(..., sample = FALSE)`
  unsampled <- numenomics_ulam(flist, data = d, sample = FALSE, log_lik = TRUE)
  expect_true(is.list(unsampled) || isS4(unsampled))

  # Full fit via `numenomics_ulam()` with `log_lik = TRUE`
  fit <- numenomics_ulam(
    flist,
    data = d,
    chains = 2L,
    iter = 400L,
    warmup = 200L,
    seed = 42,
    log_lik = TRUE
  )
  expect_s4_class(fit, "ulam")
  expect_true(methods::validObject(fit))

  # Downstream `rethinking` generics
  p_tbl <- rethinking::precis(fit)
  expect_true(nrow(p_tbl) >= 3L)

  post <- rethinking::extract.samples(fit)
  expect_true(all(c("a", "b", "sigma") %in% names(post)))

  mu_link <- rethinking::link(fit, data = list(weight = c(-1, 0, 1)))
  expect_equal(ncol(mu_link), 3L)

  y_sim <- rethinking::sim(fit, data = list(weight = c(-1, 0, 1)), n = 100L)
  expect_equal(ncol(y_sim), 3L)

  waic_res <- rethinking::WAIC(fit)
  expect_true(is.finite(waic_res$WAIC))

  psis_res <- suppressWarnings(rethinking::PSIS(fit))
  expect_true(is.finite(psis_res$PSIS))

  expect_true(is.numeric(stats::coef(fit)))
  expect_true(is.matrix(stats::vcov(fit)))
  expect_match(capture.output(rethinking::stancode(fit))[1L], "data")
  expect_true(length(capture.output(methods::show(fit))) > 0L)

  pdf_file <- tempfile(fileext = ".pdf")
  on.exit(unlink(pdf_file), add = TRUE)
  grDevices::pdf(pdf_file)
  on.exit(grDevices::dev.off(), add = TRUE)
  rethinking::traceplot(fit, ask = FALSE)
  rethinking::trankplot(fit, ask = FALSE)
})
