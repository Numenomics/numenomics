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
