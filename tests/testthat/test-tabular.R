schools_num <- "
model schools[School, Obs](
  school: index[School][Obs],
  y: real[Obs]
) {
  mu ~ normal(0, 5)
  tau: positive ~ half_normal(5)
  sigma: positive ~ exponential(1)
  plate g in School { alpha[g] ~ normal(mu, tau) }
  plate i in Obs { observe y[i] ~ normal(alpha[school[i]], sigma) }
}
"

design_num <- "
model hier_reg[Group, K, Obs](
  X: real[Obs, K],
  group: index[Group][Obs],
  y: real[Obs]
) {
  mu: real[K] ~ normal(0, 5)
  sigma: positive ~ half_normal(2)
  plate g in Group { alpha[g] ~ normal(0, 2) }
  plate i in Obs { observe y[i] ~ normal(alpha[group[i]] + dot(X[i], mu), sigma) }
}
"

bt_num <- "
model bradley_terry[Team, Match](
  home_team: index[Team][Match],
  away_team: index[Team][Match],
  y: real[Match]
) {
  sigma: positive ~ exponential(1)
  plate t in Team { ability[t] ~ normal(0, 2) }
  plate m in Match { observe y[m] ~ normal(ability[home_team[m]] - ability[away_team[m]], sigma) }
}
"

test_that("prepare_tabular_data handles data.frame, tibble, character, and factor columns", {
  df_char <- data.frame(
    school = c("Lincoln", "Adams", "Lincoln", "O'Brien"),
    y = c(12.5, 8.0, 14.0, -1.5),
    stringsAsFactors = FALSE
  )
  res <- prepare_tabular_data(df_char, schools_num)
  expect_equal(res$dims$School, 3L)
  expect_equal(res$dims$Obs, 4L)
  expect_equal(res$group_encodings$school, c("Adams", "Lincoln", "O'Brien"))
  expect_equal(res$dim_encodings$School, c("Adams", "Lincoln", "O'Brien"))
  expect_equal(as.integer(res$data$school), c(1L, 0L, 1L, 2L))
  expect_equal(as.numeric(res$data$y), c(12.5, 8.0, 14.0, -1.5))

  # Explicit factor level ordering (including unused level) is preserved deterministically
  df_fac <- data.frame(
    school = factor(c("Zeta", "Alpha", "Zeta"), levels = c("Zeta", "Alpha", "Unused")),
    y = c(1.0, 2.0, 3.0)
  )
  res_fac <- prepare_tabular_data(df_fac, schools_num)
  expect_equal(res_fac$dims$School, 3L)
  expect_equal(res_fac$group_encodings$school, c("Zeta", "Alpha", "Unused"))
  expect_equal(as.integer(res_fac$data$school), c(0L, 1L, 0L))

  # Tibble subclass (tbl_df / tbl / data.frame) works identically without requiring tibble pkg
  tbl_df <- structure(df_char, class = c("tbl_df", "tbl", "data.frame"))
  res_tbl <- prepare_tabular_data(tbl_df, schools_num)
  expect_equal(res_tbl$group_encodings$school, c("Adams", "Lincoln", "O'Brien"))
  expect_equal(as.integer(res_tbl$data$school), c(1L, 0L, 1L, 2L))
})

test_that("prepare_tabular_data shares unified dictionary across index columns with same codomain", {
  df_bt <- data.frame(
    home_team = c("A", "B"),
    away_team = c("B", "C"),
    y = c(1.2, -0.5),
    stringsAsFactors = FALSE
  )
  res <- prepare_tabular_data(df_bt, bt_num)
  expect_equal(res$dims$Team, 3L)
  expect_equal(res$dims$Match, 2L)
  expect_equal(res$dim_encodings$Team, c("A", "B", "C"))
  expect_equal(as.integer(res$data$home_team), c(0L, 1L))
  expect_equal(as.integer(res$data$away_team), c(1L, 2L))

  df_mixed <- data.frame(
    home_team = c(0L, 1L),
    away_team = c("B", "C"),
    y = c(1.2, -0.5),
    stringsAsFactors = FALSE
  )
  expect_error(prepare_tabular_data(df_mixed, bt_num), "cannot mix raw integer IDs")
})

test_that("tabular import strictly rejects automatic contrast coding for factors and strings", {
  lin_num <- "
model lin[Obs](x: real[Obs], y: real[Obs]) {
  b ~ normal(0, 2)
  plate i in Obs { observe y[i] ~ normal(b * x[i], 1) }
}
"
  df_char <- data.frame(x = c("ctrl", "trt"), y = c(1.0, 2.5), stringsAsFactors = FALSE)
  expect_error(prepare_tabular_data(df_char, lin_num), "contrast coding")

  df_fac <- data.frame(x = factor(c("ctrl", "trt")), y = c(1.0, 2.5))
  expect_error(prepare_tabular_data(df_fac, lin_num), "contrast coding")

  df_design <- data.frame(
    `X[0]` = c(1.0, 1.0),
    `X[1]` = factor(c("urban", "rural")),
    group = c("North", "South"),
    y = c(2.1, 3.4),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  expect_error(prepare_tabular_data(df_design, design_num), "contrast coding")
})

test_that("tabular import rejects NA, NaN, Inf, empty frames, duplicate names, and unsupported columns", {
  expect_error(
    prepare_tabular_data(data.frame(school = c("A", "B"), y = c(1.0, NA_real_), stringsAsFactors = FALSE), schools_num),
    "row 2.*`y`"
  )
  expect_error(
    prepare_tabular_data(data.frame(school = c("A", "B"), y = c(NaN, 2.0), stringsAsFactors = FALSE), schools_num),
    "row 1.*`y`"
  )
  expect_error(
    prepare_tabular_data(data.frame(school = c("A", "B"), y = c(1.0, Inf), stringsAsFactors = FALSE), schools_num),
    "row 2.*`y`"
  )
  expect_error(
    prepare_tabular_data(data.frame(school = factor(c("A", NA)), y = c(1.0, 2.0)), schools_num),
    "row 2.*`school`"
  )
  expect_error(
    prepare_tabular_data(data.frame(school = character(0), y = numeric(0)), schools_num),
    "0 data rows"
  )
  expect_error(
    prepare_tabular_data(data.frame(), schools_num),
    "0 columns"
  )

  dup_df <- data.frame(a = c(1.0, 2.0), b = c(3.0, 4.0))
  names(dup_df) <- c("y", "y")
  expect_error(prepare_tabular_data(dup_df, schools_num), "duplicate column")

  list_df <- data.frame(school = c("A", "B"), stringsAsFactors = FALSE)
  list_df$y <- list(1.0, 2.0)
  expect_error(prepare_tabular_data(list_df, schools_num), "unsupported list-column")

  date_df <- data.frame(school = c("A", "B"), y = as.Date(c("2026-01-01", "2026-01-02")), stringsAsFactors = FALSE)
  expect_error(prepare_tabular_data(date_df, schools_num), "unsupported date/time")
})

test_that("sample_num, explain_num, audit_num, loo_num, and predict accept data.frame directly", {
  df <- data.frame(
    school = factor(c("Lincoln", "Adams", "Lincoln", "Adams")),
    y = c(12.5, 8.0, 14.0, 7.5)
  )
  exp_res <- explain_num(schools_num, df)
  expect_equal(exp_res$model, "schools")

  aud_res <- audit_num(schools_num, df)
  expect_true(aud_res$passed)

  fit <- sample_num(schools_num, df, chains = 2L, warmup = 40L, draws = 40L, seed = 42)
  expect_s3_class(fit, "numfit")
  expect_equal(fit$group_encodings$school, c("Adams", "Lincoln"))
  expect_equal(fit$dim_encodings$School, c("Adams", "Lincoln"))
  expect_equal(fit$dim_sizes$School, 2L)
  expect_equal(fit$dim_sizes$Obs, 4L)

  loo <- loo_num(fit, df)
  expect_length(loo$pointwise_elpd, 4L)

  # Predict with tabular newdata including 1 seen level ("Lincoln") and 1 unseen ("Zeta")
  new_df <- data.frame(school = c("Lincoln", "Zeta"), stringsAsFactors = FALSE)
  pred <- predict(fit, new_df, allow_new_levels = TRUE, seed = 7L)
  expect_equal(pred$n_obs, 2L)
  expect_equal(pred$n_unseen_groups_drawn, 1L)
})

test_that("save_numfit and load_numfit preserve training group dictionaries for tabular predict", {
  train_df <- data.frame(
    school = c("A", "A", "A", "A", "B", "B", "B", "B"),
    y = c(-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05),
    stringsAsFactors = FALSE
  )
  fit <- sample_num(schools_num, train_df, chains = 2L, warmup = 50L, draws = 50L, seed = 42)
  tf <- tempfile(fileext = ".numfit")
  on.exit(unlink(tf), add = TRUE)
  save_numfit(fit, tf)

  reloaded <- load_numfit(tf)
  expect_equal(as.character(reloaded$dim_encodings$School), c("A", "B"))
  expect_equal(as.character(reloaded$group_encodings$school), c("A", "B"))

  # Single-row "B" MUST predict group B (~+5), NOT group A (~-5)!
  pred_b <- posterior_epred(reloaded, data.frame(school = "B", stringsAsFactors = FALSE), seed = 7L)
  expect_gt(pred_b$summaries$mean[[1L]], 2.0)

  pred_a <- posterior_epred(reloaded, data.frame(school = "A", stringsAsFactors = FALSE), seed = 7L)
  expect_lt(pred_a$summaries$mean[[1L]], -2.0)

  # Unseen "C" MUST be rejected when allow_new_levels = FALSE after reload!
  expect_error(
    predict(reloaded, data.frame(school = "C", stringsAsFactors = FALSE), allow_new_levels = FALSE, seed = 7L)
  )

  # Fail closed when predicting categorical strings on a fit trained from raw list without dim_encodings
  raw_fit <- sample_num(
    schools_num,
    list(dims = list(School = 2L, Obs = 4L), school = c(0L, 0L, 1L, 1L), y = c(-5.0, -4.9, 5.0, 5.1)),
    chains = 1L, warmup = 20L, draws = 20L, seed = 11
  )
  expect_error(
    predict(raw_fit, data.frame(school = "B", stringsAsFactors = FALSE), seed = 7L),
    "training group dictionary"
  )

  # B3: Passing an independently prepared tabular result into predict() MUST NOT bypass fit$dim_encodings
  wrong_prep <- prepare_tabular_data(
    data.frame(school = "B", y = 0.0, stringsAsFactors = FALSE),
    schools_num
  )
  expect_error(
    posterior_epred(reloaded, wrong_prep, seed = 7L),
    "incompatible or missing group encoding"
  )
  # Passing prepare_tabular_data(df_b, reloaded) preserves fit$dim_encodings and predicts group B (> +2)
  good_prep <- prepare_tabular_data(
    data.frame(school = "B", stringsAsFactors = FALSE),
    reloaded
  )
  pred_good <- posterior_epred(reloaded, good_prep, seed = 7L)
  expect_gt(pred_good$summaries$mean[[1L]], 2.0)

  # B2: Trained on ["1", "A"], predicting typed integer column `1L` maps to "1" (ID 0, < -2), NOT ID 1 (+5)!
  num_lbl_df <- data.frame(
    school = c("1", "1", "1", "1", "A", "A", "A", "A"),
    y = c(-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05),
    stringsAsFactors = FALSE
  )
  num_lbl_fit <- sample_num(schools_num, num_lbl_df, chains = 2L, warmup = 50L, draws = 50L, seed = 42)
  pred_int_one <- posterior_epred(num_lbl_fit, data.frame(school = 1L), seed = 7L)
  expect_lt(pred_int_one$summaries$mean[[1L]], -2.0)
  expect_error(
    predict(num_lbl_fit, data.frame(school = 99L), allow_new_levels = FALSE, seed = 7L)
  )

  # B2 (>32-bit integer label): exact double 3000000000 must NOT overflow as.integer() -> NA!
  big_id_df <- data.frame(
    school = c("3000000000", "3000000000", "3000000000", "A", "A", "A"),
    y = c(-5.1, -4.9, -5.0, 5.1, 4.9, 5.0),
    stringsAsFactors = FALSE
  )
  big_id_fit <- sample_num(schools_num, big_id_df, chains = 2L, warmup = 40L, draws = 40L, seed = 42)
  pred_big_id <- posterior_epred(big_id_fit, data.frame(school = 3000000000), seed = 7L)
  expect_lt(pred_big_id$summaries$mean[[1L]], -2.0)

  # B3 mixed-dimension guard: fit with categorical G + integer-indexed H MUST reject a
  # pre-built result with matching G + extra categorical H!
  mixed_num <- "
model mixed_gh[G, H, Obs](
    g: index[G][Obs],
    h: index[H][Obs],
    y: real[Obs]
) {
    sigma: positive ~ exponential(1)
    plate gi in G {
        a[gi] ~ normal(0, 5)
    }
    plate hi in H {
        b[hi] ~ normal(0, 5)
    }
    plate i in Obs {
        observe y[i] ~ normal(a[g[i]] + b[h[i]], sigma)
    }
}
"
  mixed_train <- data.frame(
    g = c("A", "A", "B", "B"),
    h = c(0L, 1L, 0L, 1L),
    y = c(-5.0, -3.0, 3.0, 5.0),
    stringsAsFactors = FALSE
  )
  mixed_fit <- sample_num(mixed_num, mixed_train, chains = 1L, warmup = 20L, draws = 20L, seed = 13)
  mixed_bad_prep <- prepare_tabular_data(
    data.frame(g = c("A", "B"), h = c("Y", "Y"), y = c(0.0, 0.0), stringsAsFactors = FALSE),
    mixed_num
  )
  expect_error(
    posterior_epred(mixed_fit, mixed_bad_prep, seed = 7L),
    "no persisted training group dictionary"
  )

  # N1: Bounded `interval(0, 1)[Obs]` model header parses cleanly in R fallback
  bounded_num <- "
model bounded[Obs](p: interval(0, 1)[Obs], y: real[Obs]) {
    a ~ normal(0, 2)
    b ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(a + b * p[i], sigma)
    }
}
"
  b_res <- prepare_tabular_data(data.frame(p = c(0.2, 0.8), y = c(1.0, 2.0)), bounded_num)
  expect_equal(b_res$dims$Obs, 2L)
  expect_error(
    prepare_tabular_data(data.frame(p = c(0.2, 1.0), y = c(1.0, 2.0)), bounded_num),
    "violates (support|upper bound|lower bound)"
  )
})

test_that("loo_num and priorsense_num preserve non-lexicographic dim_encodings and reject unseen levels", {
  skip_if_not(
    !is.null(numenomics:::.num_native_fn("numenomics_ppl_sample")) ||
      !inherits(try(numenomics:::.num_find_cli(), silent = TRUE), "try-error"),
    "neither native extendr nor numenomics CLI binary available"
  )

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
  # Non-lexicographic factor levels: "B" -> ID 0 (y ~ -5), "A" -> ID 1 (y ~ +5).
  df_factor <- data.frame(
    school = factor(c("B", "B", "B", "B", "A", "A", "A", "A"), levels = c("B", "A")),
    y = c(-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05)
  )
  fit <- sample_num(schools_num, df_factor, chains = 2L, warmup = 40L, draws = 40L, seed = 42)
  expect_equal(as.character(fit$dim_encodings$School), c("B", "A"))

  # Plain character vector would sort lexicographically to ["A", "B"] if dim_encodings were dropped!
  df_char <- data.frame(
    school = c("A", "A", "A", "A", "B", "B", "B", "B"),
    y = c(5.1, 4.9, 5.0, 5.05, -5.1, -4.9, -5.0, -5.05),
    stringsAsFactors = FALSE
  )
  ref_list <- list(
    dims = list(School = 2L, Obs = 8L),
    school = c(1L, 1L, 1L, 1L, 0L, 0L, 0L, 0L),
    y = c(5.1, 4.9, 5.0, 5.05, -5.1, -4.9, -5.0, -5.05)
  )
  loo_char <- loo_num(fit, df_char)
  loo_ref <- loo_num(fit, ref_list)
  expect_equal(loo_char$elpd_loo, loo_ref$elpd_loo, tolerance = 1e-9)

  ps_char <- priorsense_num(fit, df_char)
  ps_ref <- priorsense_num(fit, ref_list)
  expect_equal(ps_char$lik_pareto_k_hi, ps_ref$lik_pareto_k_hi, tolerance = 1e-9)
  expect_equal(ps_char$params$lik_sensitivity, ps_ref$params$lik_sensitivity, tolerance = 1e-9)

  # Unseen level "C" must be rejected by both loo_num() and priorsense_num().
  df_unseen <- data.frame(
    school = c("A", "B", "C"),
    y = c(5.0, -5.0, 0.0),
    stringsAsFactors = FALSE
  )
  expect_error(loo_num(fit, df_unseen), "unseen level")
  expect_error(priorsense_num(fit, df_unseen), "unseen level")
})
