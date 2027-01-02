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

test_that("R SBI serialization preserves full double precision and 1D matrices/vectors", {
  # Verify full IEEE-754 precision (not 4-digit default truncation) and 1D array preservation
  tiny_val <- 1.23456789e-7
  enc_1d <- numenomics:::.sbi_to_json(
    list(
      theta = numenomics:::.sbi_as_row_list(matrix(c(tiny_val, -tiny_val), ncol = 1L)),
      obs = I(as.numeric(tiny_val)),
      seed = 42
    ),
    auto_unbox = TRUE
  )
  dec <- jsonlite::fromJSON(enc_1d, simplifyVector = FALSE)
  expect_true(is.list(dec$theta) && length(dec$theta) == 2L)
  expect_true(is.list(dec$theta[[1L]]) && length(dec$theta[[1L]]) == 1L)
  expect_equal(dec$theta[[1L]][[1L]], tiny_val, tolerance = 1e-15)
  expect_true(is.list(dec$obs) && length(dec$obs) == 1L)
  expect_equal(dec$obs[[1L]], tiny_val, tolerance = 1e-15)

  # End-to-end 1D (d_theta = 1, d_y = 1) fit, sample, log_prob, prior_shift, diagnose, compare
  n <- 64L
  t_seq <- (seq_len(n) - 1) / n * 2.0 - 1.0
  th1d <- matrix(t_seq, ncol = 1L)
  y1d <- matrix(t_seq + 0.05 * ((seq_len(n) - 1L) %% 5L - 2.0), ncol = 1L)
  fit1d <- sbi_fit(th1d, y1d, seed = 9, epochs = 2L, hidden = 12L, batch_size = 16L)
  expect_equal(fit1d$receipt$status, "ACCEPTED")
  s1d <- sbi_sample(fit1d, c(tiny_val), draws = 8L, seed = 3)
  expect_equal(dim(s1d$draws), c(8L, 1L))
  lp1d <- sbi_log_prob(fit1d, c(tiny_val), matrix(c(tiny_val, 0.2), ncol = 1L))
  expect_equal(lp1d$n_queries, 2L)
  ps1d <- sbi_prior_shift(fit1d, c(tiny_val), s1d$draws, rep(0.0, 8L), draws = 4L, seed = 5)
  expect_equal(dim(ps1d$draws), c(4L, 1L))
  d1d <- sbi_diagnose(fit1d, obs = c(tiny_val))
  expect_true(is.finite(d1d$observation$ood_score))

  idx <- 0:104
  m0_1d <- matrix(-3.0 + ((idx %% 7L) - 3.0) * 0.1, ncol = 1L)
  m1_1d <- matrix(3.0 + ((idx %% 7L) - 3.0) * 0.1, ncol = 1L)
  cmp1d <- sbi_compare(
    list(left = m0_1d, right = m1_1d),
    obs = c(500.0),
    alpha_ood = 0.05,
    epochs = 4L,
    hidden = 12L
  )
  expect_equal(cmp1d$verdict, "OodAbstain")
})

test_that("sbi_verify_policy and sbi_escalate enforce sbi-policy/v1 contracts end-to-end", {
  p1 <- sbi_escalate(ood_rejected = FALSE, has_explicit_likelihood = TRUE, psis_k_hat = 0.30)
  expect_equal(p1$schema, "sbi-policy/v1")
  expect_equal(p1$kind, "escalation")
  expect_equal(p1$route, "accept_amortized")
  expect_equal(sbi_verify_policy(p1, raise_on_reject = TRUE)$status, "ACCEPTED")

  p15 <- sbi_escalate(ood_rejected = FALSE, has_explicit_likelihood = TRUE, psis_k_hat = 0.60)
  expect_equal(p15$route, "psis_reweight")
  expect_equal(sbi_verify_policy(p15, raise_on_reject = TRUE)$status, "ACCEPTED")

  p2 <- sbi_escalate(
    ood_rejected = FALSE,
    has_explicit_likelihood = TRUE,
    psis_k_hat = 0.85,
    target_is_heavy_tailed = TRUE,
    base_is_heavy_tailed = TRUE
  )
  expect_equal(p2$route, "escalate_mcmc_smc")
  expect_equal(sbi_verify_policy(p2, raise_on_reject = TRUE)$status, "ACCEPTED")

  p3 <- sbi_escalate(
    ood_rejected = TRUE,
    has_explicit_likelihood = FALSE,
    tsnpe_defensive_beta = 0.15
  )
  expect_equal(p3$route, "tsnpe_defensive_round")
  expect_equal(sbi_verify_policy(p3, raise_on_reject = TRUE)$status, "ACCEPTED")

  bad_cmf <- list(
    schema = "sbi-policy/v1",
    kind = "non_fm",
    method = "conditional_mean_flow",
    claimed_capability = "normalized_posterior",
    base_head_normalized = FALSE,
    psis_gate_enabled = FALSE,
    base_kl_nats_x100 = 0L,
    max_hybrid_kl_nats_x100 = 200L,
    target_is_multimodal_bayesian = FALSE
  )
  rec <- sbi_verify_policy(bad_cmf)
  expect_equal(rec$status, "REJECTED")
  expect_equal(rec$errors[[1L]]$code, "NONFM_CMF_MUST_BE_SAMPLER")
  expect_error(sbi_verify_policy(bad_cmf, raise_on_reject = TRUE), "NONFM_CMF_MUST_BE_SAMPLER")

  expect_equal(sbi_verify_policy("{broken")$errors[[1L]]$code, "POLICY_INVALID_JSON")
  expect_equal(sbi_verify_policy("[]")$errors[[1L]]$code, "POLICY_INVALID_KIND")
  expect_error(sbi_escalate(ood_rejected = FALSE, has_explicit_likelihood = TRUE, psis_k_hat = NaN))
  expect_error(sbi_escalate(ood_rejected = TRUE, has_explicit_likelihood = FALSE, tsnpe_defensive_beta = 0.0))
})
