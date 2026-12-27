test_that("as_draws_*.numfit preserves exact chain-major ordering and variable names", {
  skip_if_not_installed("posterior")

  # 2 chains x 3 draws x 2 params in chain-major row order:
  # Chain 1: mu = c(10, 11, 12), sigma = c(1, 2, 3)
  # Chain 2: mu = c(20, 21, 22), sigma = c(4, 5, 6)
  draws_mat <- rbind(
    c(10.0, 1.0),
    c(11.0, 2.0),
    c(12.0, 3.0),
    c(20.0, 4.0),
    c(21.0, 5.0),
    c(22.0, 6.0)
  )
  fit <- structure(
    list(
      schema_version = "numfit/v1",
      model_name = "synthetic",
      param_names = c("mu", "sigma"),
      draws = draws_mat,
      chains = 2L,
      draws_per_chain = 3L
    ),
    class = "numfit"
  )

  da <- posterior::as_draws_array(fit)
  expect_true(posterior::is_draws_array(da))
  expect_equal(dim(da), c(3L, 2L, 2L))
  expect_equal(posterior::variables(da), c("mu", "sigma"))
  expect_equal(as.numeric(da[, 1L, "mu"]), c(10.0, 11.0, 12.0))
  expect_equal(as.numeric(da[, 2L, "mu"]), c(20.0, 21.0, 22.0))
  expect_equal(as.numeric(da[, 1L, "sigma"]), c(1.0, 2.0, 3.0))
  expect_equal(as.numeric(da[, 2L, "sigma"]), c(4.0, 5.0, 6.0))

  df <- posterior::as_draws_df(fit)
  expect_true(posterior::is_draws_df(df))
  expect_equal(nrow(df), 6L)
  expect_equal(df$mu, c(10.0, 11.0, 12.0, 20.0, 21.0, 22.0))
  expect_equal(df$.chain, c(1L, 1L, 1L, 2L, 2L, 2L))
  expect_equal(df$.iteration, c(1L, 2L, 3L, 1L, 2L, 3L))

  dm <- posterior::as_draws_matrix(fit)
  expect_true(posterior::is_draws_matrix(dm))
  expect_equal(dim(dm), c(6L, 2L))
  expect_equal(colnames(dm), c("mu", "sigma"))
  expect_equal(as.numeric(dm[, "mu"]), c(10.0, 11.0, 12.0, 20.0, 21.0, 22.0))

  # Generic `as_draws()` and `summarise_draws()` dispatch cleanly
  d_any <- posterior::as_draws(fit)
  expect_true(posterior::is_draws_array(d_any))
  s <- posterior::summarise_draws(fit)
  expect_equal(s$variable, c("mu", "sigma"))
  expect_equal(s$mean, c(16.0, 3.5))
})

test_that("as_draws_*.numfit handles single-parameter fits and validation errors", {
  skip_if_not_installed("posterior")

  fit1 <- structure(
    list(
      schema_version = "numfit/v1",
      param_names = "theta",
      draws = c(0.1, 0.2, 0.3, 0.4),
      chains = 2L,
      draws_per_chain = 2L
    ),
    class = "numfit"
  )
  da1 <- posterior::as_draws_array(fit1)
  expect_equal(dim(da1), c(2L, 2L, 1L))
  expect_equal(as.numeric(da1[, 1L, "theta"]), c(0.1, 0.2))
  expect_equal(as.numeric(da1[, 2L, "theta"]), c(0.3, 0.4))

  bad_fit <- structure(
    list(
      schema_version = "numfit/v1",
      param_names = c("a", "b"),
      draws = matrix(1:6, nrow = 3L, ncol = 2L),
      chains = 2L,
      draws_per_chain = 2L
    ),
    class = "numfit"
  )
  expect_error(posterior::as_draws_array(bad_fit), "does not match")
})

test_that("as_draws_*.numfit works end-to-end on a live sample_num() fit", {
  skip_if_not_installed("posterior")
  src <- "model m[N](y: real[N]) {
    mu ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in N { observe y[i] ~ normal(mu, sigma) }
  }"
  data <- list(dims = list(N = 4L), y = c(1.0, 1.4, 0.8, 1.2))
  fit <- sample_num(src, data, chains = 2L, warmup = 30L, draws = 40L, seed = 42)

  da <- posterior::as_draws_array(fit)
  df <- posterior::as_draws_df(fit)
  dm <- posterior::as_draws_matrix(fit)

  expect_equal(dim(da), c(40L, 2L, length(fit$param_names)))
  expect_equal(nrow(df), 80L)
  expect_equal(nrow(dm), 80L)
  expect_equal(posterior::variables(da), fit$param_names)

  # Summary means from posterior match numfit$summaries
  ps <- posterior::summarise_draws(da, "mean")
  expect_equal(ps$mean, fit$summaries$mean, tolerance = 1e-12)
})
