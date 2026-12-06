#' Convert column-major Rust draw output into a `posterior::draws_array`
#'
#' Rust stores `ChainDrawsArchive` in contiguous column-major
#' `[n_draws, n_chains, n_params]` order, which matches `posterior::draws_array`
#' directly with zero permutation or transpose (one contiguous copy into R `REALSXP`).
#'
#' @param raw Named list returned by the Rust backend containing `draws`,
#'   `n_draws`, `n_chains`, `n_params`, `param_names`, and `diagnostics_json`.
#' @return A list with `draws` (`posterior::draws_array`) and `diagnostics` (parsed list).
#' @keywords internal
.numenomics_to_draws_result <- function(raw) {
  n_draws <- as.integer(raw$n_draws)
  n_chains <- as.integer(raw$n_chains)
  n_params <- as.integer(raw$n_params)
  param_names <- as.character(raw$param_names)

  arr <- array(
    as.numeric(raw$draws),
    dim = c(n_draws, n_chains, n_params),
    dimnames = list(
      iteration = NULL,
      chain = NULL,
      variable = param_names
    )
  )

  list(
    draws = posterior::as_draws_array(arr),
    diagnostics = jsonlite::fromJSON(raw$diagnostics_json, simplifyVector = TRUE)
  )
}

#' Sample a Built-in Golden Target with Numenomics NUTS
#'
#' Runs multi-chain parallel NUTS in Rust on one of the built-in exact-truth
#' golden targets (`"standard_normal"`, `"correlated_gaussian"`, `"student_t"`,
#' `"rosenbrock"`, `"neals_funnel"`) and returns draws as a `posterior::draws_array`.
#'
#' @param target Character scalar naming the golden target.
#' @param dim Integer parameter dimension (ignored for fixed-2D targets).
#' @param n_chains Integer number of chains (default `4L`).
#' @param n_warmup Integer warmup iterations per chain (default `200L`).
#' @param n_draws Integer post-warmup draws per chain (default `500L`).
#' @param seed Numeric/integer Philox-4x32-10 root seed (default `0`).
#' @return A list with `draws` (`posterior::draws_array`) and `diagnostics`.
#' @export
numenomics_sample_golden <- function(
    target = "standard_normal",
    dim = 2L,
    n_chains = 4L,
    n_warmup = 200L,
    n_draws = 500L,
    seed = 0) {
  raw <- .Call(
    "wrap__r_sample_golden",
    as.character(target)[1L],
    as.integer(dim)[1L],
    as.integer(n_chains)[1L],
    as.integer(n_warmup)[1L],
    as.integer(n_draws)[1L],
    as.numeric(seed)[1L],
    PACKAGE = "numenomics"
  )
  .numenomics_to_draws_result(raw)
}

#' Sample a BridgeStan-Compiled Stan Model with Numenomics NUTS
#'
#' Loads an already BridgeStan-compiled shared library (`.so`/`.dylib`/`.dll`),
#' runs NUTS in Rust (parallel via `STAN_THREADS=true` or isolated
#' `numenomics-stan-worker` pool otherwise), and converts the column-major
#' `[n_draws, n_chains, n_params]` archive cleanly into `posterior::draws_array`.
#'
#' @param lib_path Path to the BridgeStan-compiled shared library.
#' @param data_json Optional JSON string or path to `.json` data file (or `NULL`).
#' @param n_chains Integer number of chains (default `4L`).
#' @param n_warmup Integer warmup iterations per chain (default `200L`).
#' @param n_draws Integer post-warmup draws per chain (default `500L`).
#' @param seed Numeric/integer Philox-4x32-10 root seed (default `0`).
#' @return A list with `draws` (`posterior::draws_array`) and `diagnostics`.
#' @export
numenomics_sample_stan <- function(
    lib_path,
    data_json = NULL,
    n_chains = 4L,
    n_warmup = 200L,
    n_draws = 500L,
    seed = 0) {
  raw <- .Call(
    "wrap__r_sample_stan",
    as.character(lib_path)[1L],
    if (is.null(data_json)) NULL else as.character(data_json)[1L],
    as.integer(n_chains)[1L],
    as.integer(n_warmup)[1L],
    as.integer(n_draws)[1L],
    as.numeric(seed)[1L],
    PACKAGE = "numenomics"
  )
  .numenomics_to_draws_result(raw)
}
