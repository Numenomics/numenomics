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
  param_names <- .normalize_stan_var_names(as.character(raw$param_names))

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

#' Convert Cascade Rust output into a `numenomics_cascade_fit` object
#'
#' @param raw Named list returned by `r_sample_golden_cascade` or `r_sample_stan_cascade`.
#' @param seed Numeric seed used for the run.
#' @param allow_abstain Logical; if `FALSE` (default), raise an error when Cascade abstains.
#' @param model Optional compiled `numenomics_stan_model` object.
#' @return An object of class `c("numenomics_cascade_fit", "numenomics_fit")`.
#' @keywords internal
.numenomics_to_cascade_result <- function(raw, seed = 0, allow_abstain = FALSE, model = NULL) {
  diagnostics <- jsonlite::fromJSON(raw$diagnostics_json, simplifyVector = TRUE)
  abstained <- isTRUE(raw$abstained)
  abstain_reason <- raw$abstain_reason

  if (abstained && !isTRUE(allow_abstain)) {
    reason <- if (is.character(abstain_reason) && nzchar(abstain_reason)) {
      abstain_reason
    } else {
      "Cascade abstained without a specific reason."
    }
    stop("Numenomics Cascade abstained: ", reason, call. = FALSE)
  }

  n_draws <- as.integer(raw$n_draws)
  n_chains <- as.integer(raw$n_chains)
  n_params <- as.integer(raw$n_params)
  param_names <- .normalize_stan_var_names(as.character(raw$param_names))

  draws <- NULL
  if (!abstained && n_draws > 0L && n_chains > 0L && n_params > 0L) {
    arr <- array(
      as.numeric(raw$draws),
      dim = c(n_draws, n_chains, n_params),
      dimnames = list(
        iteration = NULL,
        chain = NULL,
        variable = param_names
      )
    )
    draws <- posterior::as_draws_array(arr)
  }

  log_weights <- NULL
  if (!is.null(raw$log_weights) && n_draws > 0L && n_chains > 0L) {
    log_weights <- matrix(as.numeric(raw$log_weights), nrow = n_draws, ncol = n_chains)
  }

  structure(
    list(
      draws = draws,
      diagnostics = diagnostics,
      model_name = as.character(raw$model_name)[1L],
      seed = as.numeric(seed)[1L],
      abstained = abstained,
      abstain_reason = abstain_reason,
      log_weights = log_weights,
      model = model
    ),
    class = c("numenomics_cascade_fit", "numenomics_fit")
  )
}

#' Normalize BridgeStan dot-separated indexed variable names to Stan bracket format
#'
#' Converts names like `"b.1"` and `"r_1_1.2.3"` to `"b[1]"` and `"r_1_1[2,3]"`
#' while leaving scalars (`"sigma"`, `"lp__"`) and already-bracketed names intact.
#'
#' @param names Character vector of variable names.
#' @return Character vector in standard Stan bracket notation.
#' @keywords internal
.normalize_stan_var_names <- function(names) {
  if (length(names) == 0L) {
    return(character(0))
  }
  out <- as.character(names)
  no_bracket <- !grepl("[", out, fixed = TRUE)
  if (any(no_bracket)) {
    nb_idx <- which(no_bracket)
    nb_vals <- out[nb_idx]
    matched <- grepl("^[^.]+\\.[0-9]+(?:\\.[0-9]+)*$", nb_vals, perl = TRUE)
    if (any(matched)) {
      x <- nb_vals[matched]
      dot_pos <- regexpr(".", x, fixed = TRUE)
      base <- substr(x, 1L, dot_pos - 1L)
      idx <- chartr(".", ",", substr(x, dot_pos + 1L, nchar(x)))
      out[nb_idx[matched]] <- paste0(base, "[", idx, "]")
    }
  }
  out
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
  raw <- .num_unwrap_native(r_sample_golden(
    as.character(target)[1L],
    as.integer(dim)[1L],
    as.integer(n_chains)[1L],
    as.integer(n_warmup)[1L],
    as.integer(n_draws)[1L],
    as.numeric(seed)[1L]
  ))
  .numenomics_to_draws_result(raw)
}

#' Sample a Built-in Golden Target with the Latest Numenomics Cascade Sampler
#'
#' Runs the latest Cascade sampler (`numenomics_engine::cascade`) in Rust on one
#' of the built-in golden targets and returns a `numenomics_cascade_fit` object.
#'
#' @param target Character scalar naming the golden target.
#' @param dim Integer parameter dimension (ignored for fixed-2D targets).
#' @param n_chains Integer number of chains (default `4L`).
#' @param draws_per_chain Integer post-warmup draws per chain (default `500L`).
#' @param warmup_frac Numeric share of budget spent on warmup in `(0, 1)` (default `0.30`).
#' @param max_evals Numeric evaluation cap (`0` = Cascade uncapped default schedule).
#' @param max_seconds Optional wall-clock cap in seconds (`NULL` for uncapped).
#' @param seed Numeric/integer root seed (default `0`).
#' @param parallel_chains Logical; run chains in parallel via Rayon (default `TRUE`).
#' @param cores Integer number of threads for parallel chains (`0` = all available cores).
#' @param include_lp Logical; include `lp__` log-density column (default `TRUE`).
#' @param allow_abstain Logical; return object instead of erroring if Cascade abstains.
#' @return A `numenomics_cascade_fit` object with `draws` (`posterior::draws_array`)
#'   and `diagnostics`.
#' @export
numenomics_sample_golden_cascade <- function(
    target = "standard_normal",
    dim = 2L,
    n_chains = 4L,
    draws_per_chain = 500L,
    warmup_frac = 0.30,
    max_evals = 0,
    max_seconds = NULL,
    seed = 0,
    parallel_chains = TRUE,
    cores = 0L,
    include_lp = TRUE,
    allow_abstain = FALSE) {
  raw <- .num_unwrap_native(r_sample_golden_cascade(
    as.character(target)[1L],
    as.integer(dim)[1L],
    as.integer(n_chains)[1L],
    as.integer(draws_per_chain)[1L],
    as.numeric(warmup_frac)[1L],
    as.numeric(max_evals)[1L],
    if (is.null(max_seconds)) NULL else as.numeric(max_seconds)[1L],
    as.numeric(seed)[1L],
    isTRUE(parallel_chains),
    as.integer(cores)[1L],
    isTRUE(include_lp)
  ))
  .numenomics_to_cascade_result(raw, seed = seed, allow_abstain = allow_abstain)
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
  raw <- .num_unwrap_native(r_sample_stan(
    as.character(lib_path)[1L],
    if (is.null(data_json)) NULL else as.character(data_json)[1L],
    as.integer(n_chains)[1L],
    as.integer(n_warmup)[1L],
    as.integer(n_draws)[1L],
    as.numeric(seed)[1L]
  ))
  .numenomics_to_draws_result(raw)
}

#' Sample a BridgeStan-Compiled Stan Model with the Latest Numenomics Cascade Sampler
#'
#' Loads a BridgeStan-compiled shared library (`.so`/`.dylib`/`.dll`), runs the
#' latest Cascade sampler (`numenomics_engine::cascade`), constrains draws to Stan's
#' constrained parameter space (including `transformed parameters` and `generated quantities`
#' by default), evaluates `lp__`, and returns a `numenomics_cascade_fit` object.
#'
#' @param lib_path Path to the BridgeStan-compiled shared library, or a
#'   `numenomics_stan_model` object from [numenomics_compile_stan()].
#' @param data_json Optional JSON string, path to a `.json` file, named R `list`
#'   (serialized automatically via [numenomics_write_stan_json()]), or `NULL`.
#' @param n_chains Integer number of chains (default `4L`).
#' @param draws_per_chain Integer post-warmup draws per chain (default `1000L`).
#' @param warmup_frac Numeric share of budget spent on warmup in `(0, 1)` (default `0.30`).
#' @param max_evals Numeric evaluation cap (`0` = Cascade uncapped default schedule).
#' @param max_seconds Optional wall-clock cap in seconds (`NULL` for uncapped).
#' @param seed Numeric/integer root seed (default `0`).
#' @param parallel_chains Logical; run chains in parallel when `STAN_THREADS=true`
#'   or worker pool is active (default `TRUE`).
#' @param cores Integer number of threads for parallel chains (`0` = all available cores).
#' @param include_tp Logical; include `transformed parameters` (default `TRUE`).
#' @param include_gq Logical; include `generated quantities` (default `TRUE`).
#' @param include_lp Logical; include `lp__` log-density column (default `TRUE`).
#' @param non_threaded_policy Execution policy when the library was compiled without
#'   `STAN_THREADS=true`: `"lock"` (in-process global lock, default) or `"worker"`
#'   (isolated `numenomics-stan-worker` child processes).
#' @param whitebox Logical; for a `numenomics_stan_model`, let Cascade read the Stan program and
#'   sample on its own compiled copy of the density (default `TRUE`). The copy is checked against
#'   the shared library before the run and at released draws after it. If `stanc` is missing or the
#'   program cannot be read, the run uses the shared library alone, as with `FALSE`. Then
#'   `diagnostics$compiled_density_active` is `FALSE` and `diagnostics$notes` gives the reason.
#' @param allow_abstain Logical; return object instead of erroring if Cascade abstains.
#' @return A `numenomics_cascade_fit` object with `draws` (`posterior::draws_array`)
#'   and `diagnostics`, convertible to `rstan::stanfit` via [as_stanfit()].
#' @export
numenomics_sample_stan_cascade <- function(
    lib_path,
    data_json = NULL,
    n_chains = 4L,
    draws_per_chain = 1000L,
    warmup_frac = 0.30,
    max_evals = 0,
    max_seconds = NULL,
    seed = 0,
    parallel_chains = TRUE,
    cores = 0L,
    include_tp = TRUE,
    include_gq = TRUE,
    include_lp = TRUE,
    non_threaded_policy = c("lock", "worker"),
    whitebox = TRUE,
    allow_abstain = FALSE) {
  non_threaded_policy <- match.arg(non_threaded_policy)

  compiled_model <- NULL
  if (inherits(lib_path, "numenomics_stan_model")) {
    compiled_model <- lib_path
    lib_path <- compiled_model$lib_path
  }

  temp_json <- NULL
  if (is.list(data_json)) {
    temp_json <- numenomics_write_stan_json(data_json)
    on.exit(unlink(temp_json), add = TRUE)
    data_arg <- temp_json
  } else if (is.null(data_json)) {
    data_arg <- NULL
  } else {
    data_arg <- as.character(data_json)[1L]
  }

  stan_file_arg <- NULL
  if (isTRUE(whitebox) && !is.null(compiled_model) && !is.null(compiled_model$stan_file)) {
    sf <- as.character(compiled_model$stan_file)[1L]
    if (!is.na(sf) && nzchar(trimws(sf))) {
      stan_file_arg <- sf
    }
  }

  raw <- .num_unwrap_native(r_sample_stan_cascade(
    as.character(lib_path)[1L],
    data_arg,
    as.integer(n_chains)[1L],
    as.integer(draws_per_chain)[1L],
    as.numeric(warmup_frac)[1L],
    as.numeric(max_evals)[1L],
    if (is.null(max_seconds)) NULL else as.numeric(max_seconds)[1L],
    as.numeric(seed)[1L],
    isTRUE(parallel_chains),
    as.integer(cores)[1L],
    isTRUE(include_tp),
    isTRUE(include_gq),
    isTRUE(include_lp),
    non_threaded_policy,
    stan_file_arg,
    file.path(.stan_cache_dir(), "mir")
  ))

  .numenomics_to_cascade_result(
    raw,
    seed = seed,
    allow_abstain = allow_abstain,
    model = compiled_model
  )
}
