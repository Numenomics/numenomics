# S3 interop methods converting `numfit` artifacts to `posterior` draws formats
# (`draws_array`, `draws_df`, `draws_matrix`, and generic `as_draws`).
#
# Methods are registered via delayed `S3method(posterior::..., numfit)` entries
# in `NAMESPACE` so `posterior` needs no hard attach-time dependency.

.numfit_require_posterior <- function() {
  if (!requireNamespace("posterior", quietly = TRUE)) {
    stop(
      "The `posterior` package is required for `as_draws_*()` on `numfit` objects; ",
      "install it with `install.packages(\"posterior\")`.",
      call. = FALSE
    )
  }
}

.numfit_draws_matrix_raw <- function(x) {
  if (!inherits(x, "numfit")) {
    stop("expected a `numfit` object", call. = FALSE)
  }
  param_names <- as.character(x$param_names)
  n_params <- length(param_names)
  raw <- x$draws

  if (is.null(raw) || length(raw) == 0L) {
    stop("`numfit` object contains no posterior draws", call. = FALSE)
  }

  if (is.matrix(raw)) {
    mat <- matrix(as.numeric(raw), nrow = nrow(raw), ncol = ncol(raw))
  } else if (is.list(raw)) {
    mat <- do.call(rbind, lapply(raw, as.numeric))
    mat <- matrix(as.numeric(mat), nrow = nrow(mat), ncol = ncol(mat))
  } else if (is.numeric(raw)) {
    if (n_params == 1L) {
      mat <- matrix(as.numeric(raw), ncol = 1L)
    } else if (length(raw) %% n_params == 0L) {
      mat <- matrix(as.numeric(raw), ncol = n_params, byrow = TRUE)
    } else {
      stop("cannot reshape `numfit$draws` vector to match `param_names`", call. = FALSE)
    }
  } else {
    stop("unsupported `numfit$draws` storage type: ", typeof(raw), call. = FALSE)
  }

  if (n_params == 0L) {
    param_names <- paste0("V", seq_len(ncol(mat)))
    n_params <- ncol(mat)
  } else if (ncol(mat) != n_params) {
    stop(
      sprintf(
        "`numfit$draws` has %d columns, but `param_names` has length %d",
        ncol(mat), n_params
      ),
      call. = FALSE
    )
  }

  n_total <- nrow(mat)
  n_chains <- if (!is.null(x$chains) && length(x$chains) == 1L && !is.na(x$chains) && as.integer(x$chains) > 0L) {
    as.integer(x$chains)
  } else {
    1L
  }
  n_draws <- if (!is.null(x$draws_per_chain) && length(x$draws_per_chain) == 1L &&
                 !is.na(x$draws_per_chain) && as.integer(x$draws_per_chain) > 0L) {
    as.integer(x$draws_per_chain)
  } else {
    if (n_total %% n_chains != 0L) {
      stop(
        sprintf(
          "total draws (%d) is not divisible by chains (%d)",
          n_total, n_chains
        ),
        call. = FALSE
      )
    }
    as.integer(n_total %/% n_chains)
  }

  if (n_chains * n_draws != n_total) {
    stop(
      sprintf(
        "`numfit` draw count (%d) does not match chains (%d) * draws_per_chain (%d)",
        n_total, n_chains, n_draws
      ),
      call. = FALSE
    )
  }

  list(
    mat = mat,
    n_draws = n_draws,
    n_chains = n_chains,
    n_params = n_params,
    param_names = param_names
  )
}

#' Convert a `numfit` Object to `posterior` Draws Formats
#'
#' S3 methods converting a `numfit` artifact returned by [sample_num()] or
#' [load_numfit()] into `posterior::draws_array`, `posterior::draws_df`,
#' or `posterior::draws_matrix` objects, preserving exact chain-major iteration
#' ordering and parameter names.
#'
#' @param x A `numfit` object created by [sample_num()] or [load_numfit()].
#' @param ... Additional arguments passed to `posterior` conversion helpers.
#' @return A `draws_array`, `draws_df`, or `draws_matrix` object from the
#'   `posterior` package.
#' @name as_draws.numfit
#' @aliases as_draws_array.numfit as_draws_df.numfit as_draws_matrix.numfit
NULL

#' @rdname as_draws.numfit
as_draws_array.numfit <- function(x, ...) {
  .numfit_require_posterior()
  info <- .numfit_draws_matrix_raw(x)

  # `numfit$draws` stores rows in chain-major order:
  # rows 1..n_draws are chain 1, rows (n_draws+1)..(2*n_draws) are chain 2, etc.
  # Because R matrices are column-major, flattening `info$mat` yields
  # `[iteration, chain, variable]` directly without any permutation.
  arr <- array(
    as.numeric(info$mat),
    dim = c(info$n_draws, info$n_chains, info$n_params),
    dimnames = list(
      iteration = NULL,
      chain = NULL,
      variable = info$param_names
    )
  )
  posterior::as_draws_array(arr, ...)
}

#' @rdname as_draws.numfit
as_draws_df.numfit <- function(x, ...) {
  .numfit_require_posterior()
  posterior::as_draws_df(as_draws_array.numfit(x), ...)
}

#' @rdname as_draws.numfit
as_draws_matrix.numfit <- function(x, ...) {
  .numfit_require_posterior()
  posterior::as_draws_matrix(as_draws_array.numfit(x), ...)
}

#' @rdname as_draws.numfit
as_draws.numfit <- function(x, ...) {
  as_draws_array.numfit(x, ...)
}
