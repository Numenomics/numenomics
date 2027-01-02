# Pure-Rust Simulation-Based Inference (`.numsbi/v1`) R wrappers backed by `numenomics_sbi_*`.

.sbi_resolve_artifact_json <- function(artifact) {
  if (inherits(artifact, "numsbi_fit")) {
    return(artifact$artifact_json)
  }
  if (is.character(artifact) && length(artifact) == 1L) {
    trimmed <- trimws(artifact)
    if (!startsWith(trimmed, "{") && !startsWith(trimmed, "[") && file.exists(artifact)) {
      return(paste(readLines(artifact, warn = FALSE), collapse = "\n"))
    }
    return(artifact)
  }
  stop("artifact must be a `numsbi_fit` object, `.numsbi/v1` JSON string, or file path", call. = FALSE)
}

.sbi_decode_ext_f64 <- function(x) {
  if (is.null(x)) return(NULL)
  vapply(x, function(v) {
    if (is.numeric(v)) return(as.numeric(v))
    if (is.character(v)) {
      low <- tolower(trimws(v))
      if (low %in% c("inf", "+inf", "infinity", "+infinity")) return(Inf)
      if (low %in% c("-inf", "-infinity")) return(-Inf)
      if (low == "nan") return(NaN)
      num <- suppressWarnings(as.numeric(low))
      if (!is.na(num)) return(num)
    }
    stop(sprintf("invalid extended float value: %s", as.character(v)), call. = FALSE)
  }, numeric(1))
}

.sbi_to_json <- function(x, auto_unbox = FALSE) {
  jsonlite::toJSON(x, auto_unbox = auto_unbox, digits = NA)
}

.sbi_as_row_list <- function(mat) {
  m <- as.matrix(mat)
  I(lapply(seq_len(nrow(m)), function(i) I(as.numeric(m[i, ]))))
}

#' Verify a `.numsbi/v1` artifact offline against the contract verifier
#'
#' @param artifact A `numsbi_fit` object, `.numsbi/v1` JSON string, or path to a JSON file.
#' @return A list with `status` (`"ACCEPTED"` or `"REJECTED"`), provenance metadata, and `errors`.
#' @export
sbi_verify <- function(artifact) {
  raw <- .sbi_resolve_artifact_json(artifact)
  jsonlite::fromJSON(.num_unwrap_native(numenomics_sbi_verify(raw)), simplifyVector = TRUE)
}

#' Fit a pure-Rust CPU `f64` Prism SBI posterior and return a verified `.numsbi/v1` `numsbi_fit`
#'
#' @param theta Numeric matrix `[n_train, d_theta]` of simulated parameter draws.
#' @param y Numeric matrix `[n_train, d_y]` of simulated dense observations.
#' @param supports Optional list of parameter support specifications.
#' @param seed Deterministic Philox seed (default `42`).
#' @param epochs Optional integer maximum training epochs.
#' @param hidden Optional integer hidden width.
#' @param batch_size Optional integer mini-batch size.
#' @param model_id Optional model identifier string.
#' @param artifact_id Optional artifact identifier string.
#' @param simulator_version Optional simulator version string.
#' @return An S3 object of class `"numsbi_fit"` holding the verified `.numsbi/v1` JSON.
#' @export
sbi_fit <- function(
  theta,
  y,
  supports = NULL,
  seed = 42,
  epochs = NULL,
  hidden = NULL,
  batch_size = NULL,
  model_id = NULL,
  artifact_id = NULL,
  simulator_version = NULL
) {
  req <- list(
    theta = .sbi_as_row_list(theta),
    y = .sbi_as_row_list(y),
    seed = as.numeric(seed)
  )
  if (!is.null(supports)) req$supports <- I(supports)
  if (!is.null(epochs)) req$epochs <- as.integer(epochs)
  if (!is.null(hidden)) req$hidden <- as.integer(hidden)
  if (!is.null(batch_size)) req$batch_size <- as.integer(batch_size)
  if (!is.null(model_id)) req$model_id <- as.character(model_id)[1L]
  if (!is.null(artifact_id)) req$artifact_id <- as.character(artifact_id)[1L]
  if (!is.null(simulator_version)) req$simulator_version <- as.character(simulator_version)[1L]

  art_json <- .num_unwrap_native(numenomics_sbi_fit(.sbi_to_json(req, auto_unbox = TRUE)))
  receipt <- jsonlite::fromJSON(.num_unwrap_native(numenomics_sbi_verify(art_json)), simplifyVector = TRUE)
  structure(
    list(artifact_json = art_json, receipt = receipt),
    class = "numsbi_fit"
  )
}

#' Sample amortized posterior draws from a verified `.numsbi/v1` artifact
#'
#' @param artifact A `numsbi_fit`, `.numsbi/v1` JSON string, or file path.
#' @param obs Numeric vector `[d_y]` of dense observations.
#' @param draws Number of posterior draws (default `1000L`).
#' @param seed Deterministic Philox seed (default `1`).
#' @export
sbi_sample <- function(artifact, obs, draws = 1000L, seed = 1) {
  raw <- .sbi_resolve_artifact_json(artifact)
  obs_json <- .sbi_to_json(list(y = I(as.numeric(obs))), auto_unbox = FALSE)
  res <- jsonlite::fromJSON(
    .num_unwrap_native(numenomics_sbi_sample(raw, obs_json, as.integer(draws), as.numeric(seed))),
    simplifyVector = TRUE
  )
  if (!is.null(res$draws)) res$draws <- as.matrix(res$draws)
  if (!is.null(res$ood_score)) res$ood_score <- .sbi_decode_ext_f64(res$ood_score)
  res
}

#' Evaluate normalized `log q(theta | obs)` (fails closed on `PosteriorSampler` & saturation)
#'
#' @param artifact A `numsbi_fit`, `.numsbi/v1` JSON string, or file path.
#' @param obs Numeric vector `[d_y]`.
#' @param theta Numeric vector `[d_theta]` or matrix `[n_queries, d_theta]`.
#' @export
sbi_log_prob <- function(artifact, obs, theta) {
  raw <- .sbi_resolve_artifact_json(artifact)
  obs_json <- .sbi_to_json(list(y = I(as.numeric(obs))), auto_unbox = FALSE)
  th_payload <- if (is.matrix(theta)) .sbi_as_row_list(theta) else I(as.numeric(theta))
  th_json <- .sbi_to_json(list(theta = th_payload), auto_unbox = TRUE)
  res <- jsonlite::fromJSON(
    .num_unwrap_native(numenomics_sbi_log_prob(raw, obs_json, th_json)),
    simplifyVector = TRUE
  )
  if (!is.null(res$log_probs)) res$log_probs <- .sbi_decode_ext_f64(res$log_probs)
  if (!is.null(res$ood_score)) res$ood_score <- .sbi_decode_ext_f64(res$ood_score)
  res
}

#' Zero-retrain HZ-PSIS prior-shift resampling (fails closed on `PosteriorSampler`)
#'
#' @param artifact A `numsbi_fit`, `.numsbi/v1` JSON string, or file path.
#' @param obs Numeric vector `[d_y]`.
#' @param candidates Numeric matrix `[n_candidates, d_theta]`.
#' @param log_ratios Numeric vector `[n_candidates]` of log importance ratios.
#' @param draws Number of resampled draws (default `1000L`).
#' @param seed Deterministic Philox seed (default `1`).
#' @export
sbi_prior_shift <- function(artifact, obs, candidates, log_ratios, draws = 1000L, seed = 1) {
  raw <- .sbi_resolve_artifact_json(artifact)
  obs_json <- .sbi_to_json(list(y = I(as.numeric(obs))), auto_unbox = FALSE)
  cand_json <- .sbi_to_json(.sbi_as_row_list(candidates), auto_unbox = TRUE)
  lr_enc <- I(lapply(as.numeric(log_ratios), function(v) {
    if (is.infinite(v) && v < 0) "-inf" else v
  }))
  lr_json <- .sbi_to_json(lr_enc, auto_unbox = TRUE)
  res <- jsonlite::fromJSON(
    .num_unwrap_native(
      numenomics_sbi_prior_shift(raw, obs_json, cand_json, lr_json, as.integer(draws), as.numeric(seed))
    ),
    simplifyVector = TRUE
  )
  if (!is.null(res$draws)) res$draws <- as.matrix(res$draws)
  if (!is.null(res$ess)) res$ess <- .sbi_decode_ext_f64(res$ess)
  if (!is.null(res$psis_k_hat)) res$psis_k_hat <- .sbi_decode_ext_f64(res$psis_k_hat)
  if (!is.null(res$ood_score)) res$ood_score <- .sbi_decode_ext_f64(res$ood_score)
  res
}

#' Inspect calibration, stacking weights, and optional observation OOD diagnostics
#'
#' @param artifact A `numsbi_fit`, `.numsbi/v1` JSON string, or file path.
#' @param obs Optional numeric vector `[d_y]`.
#' @export
sbi_diagnose <- function(artifact, obs = NULL) {
  raw <- .sbi_resolve_artifact_json(artifact)
  obs_json <- if (is.null(obs)) NULL else .sbi_to_json(list(y = I(as.numeric(obs))), auto_unbox = FALSE)
  jsonlite::fromJSON(.num_unwrap_native(numenomics_sbi_diagnose(raw, obs_json)), simplifyVector = TRUE)
}

#' Calibrated multi-model comparison with conformal all-OOD abstention
#'
#' @param models Named list of numeric matrices `[n_k, d_y]` (or list of `list(name=..., y=...)`).
#' @param obs Numeric vector `[d_y]`.
#' @param alpha_ood Conformal all-OOD significance level in `[0, 1)` (default `0.05`).
#' @param seed Deterministic Philox seed (default `42`).
#' @param epochs Optional integer maximum training epochs.
#' @param hidden Optional integer hidden width.
#' @export
sbi_compare <- function(models, obs, alpha_ood = 0.05, seed = 42, epochs = NULL, hidden = NULL) {
  model_entries <- if (is.list(models) && length(models) >= 2L && is.list(models[[1L]]) && !is.null(models[[1L]]$y)) {
    lapply(models, function(m) {
      entry <- list(name = m$name, y = .sbi_as_row_list(m$y))
      if (!is.null(m$capability)) entry$capability <- m$capability
      entry
    })
  } else {
    nms <- names(models)
    lapply(seq_along(models), function(i) {
      nm <- if (!is.null(nms) && nzchar(nms[i])) nms[i] else paste0("model_", i - 1L)
      list(name = nm, y = .sbi_as_row_list(models[[i]]))
    })
  }
  req <- list(
    models = I(model_entries),
    obs = I(as.numeric(obs)),
    alpha_ood = as.numeric(alpha_ood),
    seed = as.numeric(seed)
  )
  if (!is.null(epochs)) req$epochs <- as.integer(epochs)
  if (!is.null(hidden)) req$hidden <- as.integer(hidden)
  jsonlite::fromJSON(
    .num_unwrap_native(numenomics_sbi_compare(.sbi_to_json(req, auto_unbox = TRUE))),
    simplifyVector = TRUE
  )
}
