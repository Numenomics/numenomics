test_that("sbi_fit, sbi_verify, sbi_sample, sbi_log_prob, sbi_prior_shift, sbi_diagnose, and sbi_compare work end-to-end", {
  n <- 64L
  t_seq <- (seq_len(n) - 1) / n * 2.0 - 1.0
  th0 <- t_seq
  th1 <- 0.5 + 0.3 * sin(2.0 * t_seq)
  theta <- cbind(th0, th1)
  y <- cbind(th0 + 0.1 * ((seq_len(n) - 1L) %% 5L) - 0.2, th1 - 0.1 * ((seq_len(n) - 1L) %% 3L) + 0.1)

  fit <- sbi_fit(
    theta,
    y,
    seed = 7,
    epochs = 2L,
    hidden = 16L,
    batch_size = 16L,
    artifact_id = "r-test-art",
    model_id = "r-test-model"
  )
  expect_s3_class(fit, "numsbi_fit")
  expect_equal(fit$receipt$status, "ACCEPTED")
  expect_equal(fit$receipt$payload_kind, "Prism")

  bad <- sbi_verify("{not-json")
  expect_equal(bad$status, "REJECTED")

  obs <- c(0.0, 0.5)
  samp <- sbi_sample(fit, obs, draws = 16L, seed = 11)
  expect_equal(dim(samp$draws), c(16L, 2L))
  expect_true(is.finite(samp$ood_score))

  lp <- sbi_log_prob(fit, obs, rbind(c(0.0, 0.5), c(0.1, 0.4)))
  expect_equal(lp$n_queries, 2L)
  expect_equal(lp$saturation_count, 0L)

  ps <- sbi_prior_shift(fit, obs, samp$draws, rep(0.0, 16L), draws = 8L, seed = 13)
  expect_equal(ps$method_tier, "weighted_is_with_diagnostics")
  expect_equal(dim(ps$draws), c(8L, 2L))

  diag <- sbi_diagnose(fit, obs = obs)
  expect_equal(diag$artifact_id, "r-test-art")
  expect_true(is.finite(diag$observation$ood_score))

  idx <- 0:104
  jx <- ((idx %% 7L) - 3.0) * 0.1
  jy <- (((idx %/% 7L) %% 7L) - 3.0) * 0.1
  m0 <- cbind(-3.0 + jx, -3.0 + jy)
  m1 <- cbind(3.0 + jx, 3.0 + jy)
  cmp_ood <- sbi_compare(
    list(left = m0, right = m1),
    obs = c(500.0, -500.0),
    alpha_ood = 0.05,
    epochs = 4L,
    hidden = 16L
  )
  expect_equal(cmp_ood$verdict, "OodAbstain")
  expect_true(isTRUE(cmp_ood$bf_suppressed))
  expect_null(cmp_ood$log_bayes_factors)

  expect_error(
    sbi_compare(
      list(list(name = "left", y = m0, capability = "PosteriorSampler"), list(name = "right", y = m1)),
      obs = c(0.0, 0.0)
    ),
    "NUMSBI_CAPABILITY_VIOLATION"
  )
})
