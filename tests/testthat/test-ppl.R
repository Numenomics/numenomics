ns <- asNamespace("numenomics")

schools <- "model m[G, N](g: index[G][N], y: real[N]) {
  mu ~ normal(0, 5)
  tau: positive ~ half_normal(5)
  sigma: positive ~ exponential(1)
  plate j in G { a[j] ~ normal(mu, tau) }
  plate i in N { observe y[i] ~ normal(a[g[i]], sigma) }
}"
schools_data <- list(
  dims = list(G = 2L, N = 4L),
  g = c(0L, 0L, 1L, 1L),
  y = c(1.0, 1.2, 2.0, 2.1)
)
stan_code <- "parameters { real x; } model { x ~ normal(0, 1); }"

# Run `code` as if the package had no compiled PPL functions.
without_native <- function(code) {
  local_mocked_bindings(.num_native_fn = function(name) NULL, .package = "numenomics")
  force(code)
}

# Run `code` with no `numenomics` CLI to fall back to.
without_cli <- function(code) {
  local_mocked_bindings(.num_find_cli = function() stop("no CLI"), .package = "numenomics")
  force(code)
}

skip_without_cli <- function() {
  found <- tryCatch(ns$.num_find_cli(), error = function(e) NULL)
  skip_if(is.null(found), "`numenomics` CLI is not on the PATH")
}

expect_complete_fit <- function(fit, draws) {
  expect_s3_class(fit, "numfit")
  expect_equal(nrow(fit$draws), draws)
  expect_equal(ncol(fit$draws), length(fit$param_names))
  expect_true(all(c("q05", "q50", "q95") %in% names(fit$summaries)))
  expect_true(all(fit$summaries$q05 <= fit$summaries$q95))
  expect_equal(fit$dim_sizes, list(G = 2L, N = 4L))
}

expect_downstream_helpers_work <- function(fit) {
  loo <- loo_num(fit, schools_data)
  expect_length(loo$pointwise_elpd, 4L)
  expect_type(priorsense_num(fit, schools_data), "list")
  newdata <- list(dims = list(G = 2L, N = 2L), g = c(0L, 1L))
  expect_equal(posterior_linpred(fit, newdata)$kind, "linpred")
  expect_equal(posterior_epred(fit, newdata)$kind, "epred")
  expect_equal(posterior_predict(fit, newdata)$kind, "predict")
}

test_that("every registered extendr routine has a wrapper with the same arguments", {
  generated <- new.env()
  eval(parse(text = .Call(ns$wrap__make_numenomics_wrappers, TRUE, "numenomics")), generated)
  routines <- names(getDLLRegisteredRoutines("numenomics")$.Call)
  routines <- sub("^wrap__", "", grep("_metadata$|_wrappers$", routines, invert = TRUE, value = TRUE))
  expect_setequal(ls(generated), routines)
  for (name in routines) {
    expect_true(exists(name, envir = ns, inherits = FALSE), info = name)
    expect_equal(formals(ns[[name]]), formals(generated[[name]]), info = name)
    expect_equal(all.vars(body(ns[[name]])), all.vars(body(generated[[name]])), info = name)
  }
})

test_that("the PPL works natively without the CLI", {
  without_cli({
    checked <- check_num(schools)
    expect_true(checked$ok)
    expect_equal(checked$params, 4L)
    expect_false(check_num("model m() { x ~ nope(0) }")$ok)
    expect_match(format_num(schools), "observe y[i] ~ normal(a[g[i]], sigma)", fixed = TRUE)
    expect_equal(explain_num(schools, schools_data)$model, "m")
    expect_true(audit_num(schools, schools_data)$passed)
    fit <- sample_num(schools, schools_data, chains = 2L, warmup = 50L, draws = 50L)
    expect_complete_fit(fit, 100L)
    expect_downstream_helpers_work(fit)
    loo <- loo_num(fit, schools_data)
    expect_equal(sum(unlist(loo_compare_num(list(a = loo, b = loo))$stacking_weights)), 1)
    sbc <- sbc_num(schools, schools_data, sims = 2L, chains = 1L, warmup = 20L, draws = 20L)
    expect_type(sbc, "list")
  })
})

test_that("native errors are R errors", {
  expect_error(format_num("model ("), "expected")
  expect_error(sample_num(schools, schools_data, chains = 0L))
})

test_that("a model() with the default name compiles", {
  m <- model({
    x ~ normal(0, 1)
  })
  expect_true(check_num(m)$ok)
})

test_that("model() keeps R's precedence of `!`", {
  expect_equal(ns$.num_fmt_expr(quote(!a == b)), "!(a == b)")
  expect_equal(ns$.num_fmt_expr(quote(!(a == b))), "!(a == b)")
  expect_equal(ns$.num_fmt_expr(quote(!a[i])), "!a[i]")
  expect_equal(ns$.num_fmt_expr(quote((b1 + u) * x)), "(b1 + u) * x")
})

test_that("import_stan() works with default names", {
  imported <- import_stan(stan_code)
  expect_match(imported$num_source, "x ~ normal(0, 1)", fixed = TRUE)
  expect_true(check_num(imported$num_source)$ok)
  expect_match(import_stan(stan_code, "a.b", "foo")$num_source, "module a.b", fixed = TRUE)
})

test_that("brms_to_num() reads the Stan code without the brms package", {
  want <- import_stan(stan_code)
  expect_equal(brms_to_num(stan_code), want)
  expect_equal(brms_to_num(c("parameters { real x; }", "model { x ~ normal(0, 1); }")), want)

  local_mocked_bindings(
    requireNamespace = function(...) stop("must not look for brms"),
    .package = "base"
  )
  code <- structure(stan_code, class = c("character", "brmsmodel"))
  fit <- structure(list(model = code), class = "brmsfit")
  expect_equal(brms_to_num(fit), want)
})

test_that("brms_to_num() explains what it cannot convert", {
  expect_error(brms_to_num(y ~ 1 + x + (1 + x | group)), "make_stancode")
  expect_error(brms_to_num(3), "expects")
  expect_error(brms_to_num(character()), "expects")
})

test_that("the CLI fallback of sample_num() returns the saved artifact", {
  saved <- '{"schema_version":"numfit/v1","draws":[[0.5],[0.25]],"summaries":[{"name":"x","q05":0.1}]}'
  seen <- NULL
  local_mocked_bindings(
    .num_native_fn = function(name) NULL,
    .num_run_cli = function(args, ...) {
      seen <<- args
      writeLines(saved, args[[match("--save-fit", args) + 1L]])
      ""
    },
    .package = "numenomics"
  )
  fit <- sample_num("model m() { x ~ normal(0, 1) }", list(), seed = 1e5)
  expect_equal(fit$raw_json, saved)
  expect_equal(fit$draws, matrix(c(0.5, 0.25)))
  expect_false("--json" %in% seen)
  expect_equal(seen[[match("--seed", seen) + 1L]], "100000")
  expect_false(file.exists(seen[[match("--save-fit", seen) + 1L]]))
})

test_that("a CLI fallback fit works in every downstream helper", {
  skip_without_cli()
  without_native({
    fit <- sample_num(schools, schools_data, chains = 2L, warmup = 50L, draws = 50L, seed = 1e5)
    expect_complete_fit(fit, 100L)
    expect_downstream_helpers_work(fit)
  })
  native <- sample_num(schools, schools_data, chains = 2L, warmup = 50L, draws = 50L, seed = 1e5)
  expect_equal(fit$draws, native$draws)
})

test_that("empty data is a JSON object", {
  expect_equal(ns$.num_data_to_json(list()), "{}")
  expect_equal(ns$.num_data_to_json(NULL), "{}")
  expect_equal(ns$.num_data_to_json(list(dims = list())), '{"dims":{}}')
  expect_equal(ns$.num_data_to_json(list(dims = list(N = 0L), y = list())), '{"dims":{"N":0},"y":[]}')
})

expect_empty_data_works <- function() {
  src <- "model m() { x ~ normal(0, 1) }"
  fit <- sample_num(src, list(), chains = 1L, warmup = 20L, draws = 20L)
  expect_equal(nrow(fit$draws), 20L)
  expect_equal(explain_num(src, list())$model, "m")
  expect_true(audit_num(src, list())$passed)
  sbc <- sbc_num(
    src, list(),
    sims = 2L, chains = 1L, warmup = 20L, draws = 20L, primed_bounds = list()
  )
  expect_type(sbc, "list")
}

test_that("empty data works through the native backend", {
  without_cli(expect_empty_data_works())
})

test_that("empty data works through the CLI", {
  skip_without_cli()
  without_native(expect_empty_data_works())
})

test_that("every export has a help page", {
  topics <- readRDS(system.file("help", "aliases.rds", package = "numenomics"))
  expect_setequal(setdiff(getNamespaceExports("numenomics"), names(topics)), character())
})

test_that("audit_num handles surviving vector params, Pass 5, Simplex, and CholCorr natively", {
  without_cli({
    vec_src <- "model vec_audit[K](y: real[K]) {
      a: real[K] ~ normal(0, 2)
      plate k in K { observe y[k] ~ normal(a[k], 1.0) }
    }"
    vec_data <- list(dims = list(K = 3L), y = c(0.1, 0.2, 0.3))
    vec_audit <- audit_num(vec_src, vec_data)
    expect_true(vec_audit$passed)
    expect_lt(vec_audit$max_diff, vec_audit$tolerance)

    glmm_src <- "model glmm_nc[G, N](g: index[G][N], y: int[N]) {
      mu ~ normal(0, 2)
      tau: positive ~ half_normal(1)
      plate j in G { u[j] ~ normal(mu, tau) }
      plate i in N { observe y[i] ~ bernoulli_logit(u[g[i]]) }
    }"
    glmm_data <- list(
      dims = list(G = 3L, N = 6L),
      g = c(0L, 0L, 1L, 1L, 2L, 2L),
      y = c(1L, 0L, 1L, 1L, 0L, 0L)
    )
    glmm_audit <- audit_num(glmm_src, glmm_data)
    expect_true(glmm_audit$passed)
    expect_lt(glmm_audit$max_diff, glmm_audit$tolerance)
    expect_equal(glmm_audit$certificates_verified, 1L)

    glmm_fit <- sample_num(glmm_src, glmm_data, chains = 2L, warmup = 30L, draws = 30L, seed = 42)
    expect_equal(glmm_fit$certificates_verified, 1L)

    structured_src <- "model structured[K](y: real[K]) {
      theta: simplex[K] ~ dirichlet(ones(K))
      L: chol_corr[K] ~ lkj_corr_chol(2.0)
      plate k in K { observe y[k] ~ normal(theta[k], 1.0) }
    }"
    structured_data <- list(dims = list(K = 3L), y = c(0.2, 0.4, 0.3))
    structured_audit <- audit_num(structured_src, structured_data)
    expect_true(structured_audit$passed)
    expect_lt(structured_audit$max_diff, structured_audit$tolerance)
  })
})

test_that("print.numfit and summary.numfit format fits compactly without dumping raw fields", {
  without_cli({
    fit <- sample_num(schools, schools_data, chains = 2L, warmup = 30L, draws = 30L, seed = 42)

    s <- summary(fit)
    expect_s3_class(s, "data.frame")
    expect_equal(
      names(s),
      c("name", "mean", "sd", "q05", "q50", "q95", "rhat", "ess_bulk")
    )
    expect_equal(nrow(s), length(fit$param_names))

    s_a <- summary(fit, pars = "a")
    expect_true(nrow(s_a) == 2L)
    expect_true(all(startsWith(s_a$name, "a[")))

    ret <- NULL
    out <- capture.output(ret <- print(fit, max_rows = 2L))
    expect_identical(ret, fit)
    joined <- paste(out, collapse = "\n")
    expect_match(joined, "Numenomics fit: m", fixed = TRUE)
    expect_match(joined, "Certificates verified: 1", fixed = TRUE)
    expect_match(joined, "more of", fixed = TRUE)
    expect_false(grepl("raw_json", joined, fixed = TRUE))
    expect_false(grepl("schema_version", joined, fixed = TRUE))

    out_inf <- capture.output(print(fit, max_rows = Inf))
    joined_inf <- paste(out_inf, collapse = "\n")
    expect_false(grepl("more of", joined_inf, fixed = TRUE))
    expect_match(joined_inf, "a[1]", fixed = TRUE)

    fit_na <- fit
    fit_na$summaries$rhat <- NA_real_
    out_na <- capture.output(print(fit_na, max_rows = 2L))
    joined_na <- paste(out_na, collapse = "\n")
    expect_match(joined_na, "n/a", fixed = TRUE)
    expect_false(grepl("\\bNA\\b", joined_na))
  })
})

test_that("PPL entry points accept brms_to_num() results directly and preserve Stan-import evidence", {
  without_cli({
    imported <- brms_to_num(stan_code)
    expect_equal(check_num(imported)$evidence, "assumed:stan-import")
    expect_true(check_num(imported)$ok)
    expect_equal(explain_num(imported, list())$evidence, "assumed:stan-import")

    aud <- audit_num(imported, list())
    expect_true(aud$passed)
    expect_equal(aud$evidence, "assumed:stan-import")
    expect_true("assumed:stan-import" %in% aud$receipt$assumed$by)

    fit <- sample_num(imported, list(), chains = 1L, warmup = 15L, draws = 15L, seed = 42)
    expect_equal(fit$evidence, "assumed:stan-import")

    sbc <- sbc_num(imported, list(), sims = 2L, chains = 1L, warmup = 15L, draws = 15L, seed = 42)
    expect_equal(sbc$evidence, "assumed:stan-import")
  })
})

test_that("caught native errors emit zero Rust panic noise on stderr", {
  without_cli({
    bad_calls <- list(
      format = function() format_num("model ("),
      explain = function() explain_num("model bad() { x ~ normal(0, ) }"),
      sample_chains = function() sample_num(schools, schools_data, chains = 0L),
      sample_missing = function() sample_num(schools, list(dims = list(G = 2L, N = 4L))),
      audit_missing = function() audit_num(schools, list(dims = list(G = 2L, N = 4L))),
      import_stan = function() import_stan("not valid stan {{{"),
      brms_to_num = function() brms_to_num("not valid stan {{{"),
      golden = function() numenomics_sample_golden(target = "nonexistent_target")
    )
    for (nm in names(bad_calls)) {
      caught_msg <- NULL
      r_stderr <- capture.output(
        tryCatch(
          bad_calls[[nm]](),
          error = function(e) {
            caught_msg <<- conditionMessage(e)
          }
        ),
        type = "message"
      )
      expect_true(is.character(caught_msg) && nzchar(caught_msg), info = nm)
      expect_false(any(grepl("panicked at|into_robj\\.rs|RUST_BACKTRACE", r_stderr)), info = nm)
      expect_length(r_stderr, 0L)
    }
  })

  # Verify raw OS fd-2 stderr (where Rust's default panic hook writes directly).
  err_file <- tempfile(fileext = ".stderr")
  script_file <- tempfile(fileext = ".R")
  on.exit(unlink(c(err_file, script_file)), add = TRUE)
  lib_expr <- paste(sprintf('"%s"', gsub("\\\\", "/", .libPaths())), collapse = ", ")
  writeLines(
    c(
      sprintf(".libPaths(c(%s))", lib_expr),
      "suppressPackageStartupMessages(library(numenomics))",
      "check_err <- function(expr) {",
      "  msg <- tryCatch({ force(expr); '' }, error = function(e) conditionMessage(e))",
      "  stopifnot(nzchar(msg))",
      "}",
      "check_err(format_num('model ('))",
      "check_err(explain_num('model bad() { x ~ normal(0, ) }'))",
      "check_err(sample_num('model m() { x ~ normal(0, 1) }', list(), chains = 0L))",
      "check_err(audit_num('model m[N](y: real[N]) { mu ~ normal(0, 1); plate i in N { observe y[i] ~ normal(mu, 1) } }', list(dims = list(N = 2L))))",
      "check_err(import_stan('not valid stan {{{'))",
      "check_err(brms_to_num('not valid stan {{{'))",
      "check_err(numenomics_sample_golden(target = 'nonexistent_target'))"
    ),
    script_file
  )
  rscript <- file.path(R.home("bin"), "Rscript")
  out <- system2(rscript, args = c("--vanilla", script_file), stdout = TRUE, stderr = err_file)
  status <- attr(out, "status")
  if (is.null(status)) status <- 0L
  os_stderr <- if (file.exists(err_file)) paste(readLines(err_file, warn = FALSE), collapse = "\n") else ""
  expect_equal(status, 0L, info = os_stderr)
  expect_equal(os_stderr, "")
})

test_that("model() lowers Rosetta Stone unplated array parameters and typed dim args", {
  without_cli({
    # Rosetta Stone #12 (`corr_slopes`): unplated `mu[K] ~ normal(0, 5)`
    corr_slopes <- model({
      Group <- dim_set()
      K <- dim_set()
      y[Group, K] <- data(real())
      L: chol_corr(K) ~ lkj_corr_chol(2.0)
      mu[K] ~ normal(0, 5)
      plate(g, Group, {
        observe(y[g] ~ mv_normal_chol(mu, L))
      })
    }, name = "corr_slopes")
    expect_match(export_num(corr_slopes), "mu: real[K] ~ normal(0, 5)", fixed = TRUE)
    expect_true(check_num(corr_slopes)$ok)

    # Equivalent explicit typed forms: `mu: real(K)` and `mu: real[K]`
    corr_slopes_paren <- model({
      Group <- dim_set()
      K <- dim_set()
      y[Group, K] <- data(real())
      L: chol_corr(K) ~ lkj_corr_chol(2.0)
      mu: real(K) ~ normal(0, 5)
      plate(g, Group, {
        observe(y[g] ~ mv_normal_chol(mu, L))
      })
    }, name = "corr_slopes")
    corr_slopes_bracket <- model({
      Group <- dim_set()
      K <- dim_set()
      y[Group, K] <- data(real())
      L: chol_corr(K) ~ lkj_corr_chol(2.0)
      mu: real[K] ~ normal(0, 5)
      plate(g, Group, {
        observe(y[g] ~ mv_normal_chol(mu, L))
      })
    }, name = "corr_slopes")
    expect_equal(export_num(corr_slopes_paren), export_num(corr_slopes))
    expect_equal(export_num(corr_slopes_bracket), export_num(corr_slopes))

    # Rosetta Stone #6 (`bnn`): 2D & 1D unplated arrays `w1[In, H]`, `b1[H]`, `w2[H]`
    bnn <- model({
      Obs <- dim_set()
      In <- dim_set()
      H <- dim_set()
      X[Obs, In] <- data(real())
      y[Obs] <- data(real())
      w1[In, H] ~ normal(0, 1)
      b1[H] ~ normal(0, 1)
      w2[H] ~ normal(0, 1)
      b2 ~ normal(0, 1)
      sigma: positive() ~ exponential(1)
      plate(i, Obs, {
        observe(y[i] ~ normal(dot(tanh(X[i] %*% w1 + b1), w2) + b2, sigma))
      })
    }, name = "bnn")
    bnn_src <- export_num(bnn)
    expect_match(bnn_src, "w1: real[In, H] ~ normal(0, 1)", fixed = TRUE)
    expect_match(bnn_src, "b1: real[H] ~ normal(0, 1)", fixed = TRUE)
    expect_match(bnn_src, "w2: real[H] ~ normal(0, 1)", fixed = TRUE)
    expect_true(check_num(bnn)$ok)

    # Unplated arrays with explicit support annotations (`:`, `|`, `positive(P)`, `positive[P]`)
    hs_forms <- list(
      model({
        P <- dim_set()
        lam[P]: positive() ~ half_cauchy(1)
      }),
      model({
        P <- dim_set()
        lam[P] ~ half_cauchy(1) | positive()
      }),
      model({
        P <- dim_set()
        lam: positive(P) ~ half_cauchy(1)
      }),
      model({
        P <- dim_set()
        lam: positive[P] ~ half_cauchy(1)
      })
    )
    for (hm in hs_forms) {
      expect_match(export_num(hm), "lam: positive[P] ~ half_cauchy(1)", fixed = TRUE)
      expect_true(check_num(hm)$ok)
    }

    # Mixed active plate index + trailing unplated dim
    mixed <- model({
      G <- dim_set()
      H <- dim_set()
      plate(g, G, {
        w[g, H] ~ normal(0, 1)
      })
    })
    expect_match(export_num(mixed), "w[g]: real[H] ~ normal(0, 1)", fixed = TRUE)
    expect_true(check_num(mixed)$ok)

    # Unknown index is NOT misclassified as a dimension and still fails check_num()
    bad_idx <- model({
      K <- dim_set()
      mu[unknown_idx] ~ normal(0, 5)
    })
    expect_false(check_num(bad_idx)$ok)
  })
})

test_that("R matrix() data serializes as row-major 2D JSON arrays for PPL backends", {
  mat <- matrix(c(1, 3, 5, 2, 4, 6), nrow = 3L, ncol = 2L)
  payload <- numenomics:::.num_data_to_json(list(
    dims = list(Obs = 3L, K = 2L),
    X = mat,
    y = c(1.5, 3.5, 5.5)
  ))
  parsed <- jsonlite::fromJSON(payload, simplifyVector = FALSE)
  expect_equal(parsed$X, list(list(1, 2), list(3, 4), list(5, 6)))
})

test_that("Cascade default mode and fast inference helpers (optimize, laplace, pathfinder) work", {
  m <- model({
    N <- dim_set()
    y[N] <- data(real())
    mu ~ normal(0, 2)
    for (i in N) {
      observe(y[i] ~ normal(mu, 1))
    }
    emit(mu_sq = mu * mu)
  }, name = "normal_fast_r")
  dat <- list(dims = list(N = 4L), y = c(2.0, 3.0, 2.5, 3.5))

  expect_error(sample_num(m, dat, mode = "bogus"), "invalid inference mode")

  has_backend <- !is.null(numenomics:::.num_native_fn("numenomics_ppl_sample")) ||
    !inherits(try(numenomics:::.num_find_cli(), silent = TRUE), "try-error")
  skip_if_not(has_backend, "neither native extendr nor numenomics CLI binary available")

  fit_c <- sample_num(m, dat, chains = 2L, warmup = 40L, draws = 40L, seed = 42)
  expect_s3_class(fit_c, "numfit")
  expect_equal(fit_c$engine, "cascade")

  fit_n <- sample_num(m, dat, chains = 2L, warmup = 40L, draws = 40L, seed = 42, mode = "nuts")
  expect_s3_class(fit_n, "numfit")
  expect_equal(fit_n$engine, "nuts")

  opt <- optimize_num(m, dat, seed = 42)
  expect_true(isTRUE(opt$converged))
  expect_lt(opt$grad_norm, 1e-6)
  expect_equal(as.numeric(opt$params$mu)[[1L]], 11.0 / 4.25, tolerance = 1e-6)

  lap <- laplace_num(m, dat, draws = 200L, seed = 42)
  expect_s3_class(lap, "numfit")
  expect_equal(lap$engine, "laplace")
  expect_true(is.finite(lap$laplace_log_z))
  expect_true(is.finite(lap$log_det_cov))
  expect_true(is.character(lap$hessian_method))
  expect_identical(lap$hessian_regularized, FALSE)
  expect_false("jacobian" %in% names(formals(laplace_num)))

  pf <- pathfinder_num(m, dat, paths = 4L, draws = 200L, seed = 42)
  expect_s3_class(pf, "numfit")
  expect_equal(pf$engine, "pathfinder")
  expect_true(is.finite(pf$pareto_k))
})

test_that("predict_numfit(allow_new_levels = NULL) matches native and CLI fallback defaults", {
  schools_num <- "
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
"
  has_native <- !is.null(numenomics:::.num_native_fn("numenomics_ppl_sample"))
  has_cli <- !inherits(try(numenomics:::.num_find_cli(), silent = TRUE), "try-error")
  skip_if_not(has_native || has_cli, "neither native extendr nor numenomics CLI available")

  train_dat <- list(
    dims = list(School = 2L, Obs = 4L),
    school = c(0L, 0L, 1L, 1L),
    y = c(-4.0, -4.1, 4.0, 4.1)
  )
  fit <- sample_num(schools_num, train_dat, chains = 1L, warmup = 20L, draws = 20L, seed = 42)

  # Unseen group index 2 with explicit newdata$allow_new_levels = FALSE AND omitted allow_new_levels
  nd_explicit_false <- list(
    dims = list(School = 3L, Obs = 1L),
    school = list(2L),
    allow_new_levels = FALSE
  )
  nd_omitted <- list(
    dims = list(School = 3L, Obs = 1L),
    school = list(2L)
  )
  nd_explicit_true <- list(
    dims = list(School = 3L, Obs = 1L),
    school = list(2L),
    allow_new_levels = TRUE
  )

  # Active backend must reject when allow_new_levels = NULL and newdata$allow_new_levels is FALSE or omitted.
  expect_error(predict_numfit(fit, nd_explicit_false, seed = 7, allow_new_levels = NULL))
  expect_error(predict_numfit(fit, nd_omitted, seed = 7, allow_new_levels = NULL))
  pred_true <- predict_numfit(fit, nd_explicit_true, seed = 7, allow_new_levels = NULL)
  expect_equal(pred_true$n_unseen_groups_drawn, 1L)

  # Also verify CLI fallback flag generation directly when native fn is mocked away.
  captured_args <- list()
  orig_native <- numenomics:::.num_native_fn
  orig_cli <- numenomics:::.num_run_cli
  testthat::local_mocked_bindings(
    .num_native_fn = function(...) NULL,
    .num_run_cli = function(args, ...) {
      captured_args[[length(captured_args) + 1L]] <<- args
      '{"kind":"predict","n_obs":1,"n_seen_groups":0,"n_unseen_groups_drawn":0,"summaries":[]}'
    },
    .package = "numenomics"
  )
  predict_numfit(fit, nd_explicit_false, seed = 7, allow_new_levels = NULL)
  predict_numfit(fit, nd_omitted, seed = 7, allow_new_levels = NULL)
  predict_numfit(fit, nd_explicit_true, seed = 7, allow_new_levels = NULL)
  expect_true("--no-allow-new-levels" %in% captured_args[[1L]])
  expect_true("--no-allow-new-levels" %in% captured_args[[2L]])
  expect_true("--allow-new-levels" %in% captured_args[[3L]])
})

test_that("explain_num reports unconstrained structured reduced_dim, certificates_verified, and v0.10.0 digests", {
  has_backend <- !is.null(numenomics:::.num_native_fn("numenomics_ppl_explain")) ||
    !inherits(try(numenomics:::.num_find_cli(), silent = TRUE), "try-error")
  skip_if_not(has_backend, "neither native extendr nor numenomics CLI available")

  structured_src <- "
model structured_dims[K5, K4, K3]() {
    p: simplex[K5] ~ dirichlet(ones(K5))
    L: chol_corr[K4] ~ lkj_corr_chol(2.0)
    S: spd[K3] ~ flat()
    z: zero_sum[K5] ~ normal(0.0, 1.0)
}
"
  exp_struct <- explain_num(structured_src, list(dims = list(K5 = 5L, K4 = 4L, K3 = 3L)))
  expect_equal(exp_struct$orig_dim, 35L)
  expect_equal(exp_struct$reduced_dim, 20L)
  expect_equal(exp_struct$certificates_verified, 0L)

  conj_src <- "
model efron_morris[N](at_bats: int[N], hits: int[N]) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)
    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
"
  exp_conj <- explain_num(
    conj_src,
    list(dims = list(N = 4L), at_bats = c(45L, 45L, 45L, 45L), hits = c(18L, 17L, 16L, 15L))
  )
  expect_equal(exp_conj$orig_dim, 6L)
  expect_equal(exp_conj$reduced_dim, 2L)
  expect_equal(exp_conj$certificates_verified, 1L)
  dec_df <- exp_conj$decisions
  conj_rows <- dec_df[dec_df$rule == "pass4.conjugate_beta_binomial" & dec_df$status == "fired", , drop = FALSE]
  expect_equal(nrow(conj_rows), 1L)
  expect_true(is.character(conj_rows$certificate_digest[[1L]]) && nchar(conj_rows$certificate_digest[[1L]]) == 64L)
})
