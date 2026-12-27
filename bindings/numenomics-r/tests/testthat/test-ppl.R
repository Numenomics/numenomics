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
