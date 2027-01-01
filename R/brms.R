#' Fit a `brms` Stan Model with the Latest Numenomics Cascade Sampler
#'
#' Low-level backend adapter matching the `brms` internal `.fit_model_<backend>`
#' contract. Accepts a compiled `numenomics_stan_model` (or raw Stan code /
#' BridgeStan shared library path) and a `brms` `sdata` list, runs the latest
#' Cascade sampler (`numenomics_engine::cascade`), and returns a `brms`-compatible
#' `rstan::stanfit` object.
#'
#' Note that with `control = list(max_evals = 0)` (the default uncapped schedule),
#' Cascade manages warmup adaptively and `warmup` only controls the number of
#' requested post-warmup draws (`floor((iter - warmup) / thin)`). Use
#' `control = list(max_seconds = ...)` or `control = list(max_evals = ...)` to
#' bound runtime on difficult models.
#'
#' @param model A `numenomics_stan_model` from [numenomics_compile_stan()], a path
#'   to a compiled BridgeStan shared library, or a character scalar of Stan code.
#' @param sdata Named list of Stan data (e.g., from `brms::make_standata()`).
#' @param algorithm Character scalar; only `"sampling"` is supported.
#' @param iter Total iterations per chain (default `2000L`).
#' @param warmup Warmup iterations per chain (default `floor(iter / 2)`).
#' @param thin Thinning interval (default `1L`).
#' @param chains Number of Markov chains (default `4L`; `0` builds an empty `stanfit`).
#' @param cores Number of parallel CPU cores (caps the Rayon thread pool to
#'   `min(cores, chains)` when `> 1L`).
#' @param threads Optional `brms::threading()` object.
#' @param opencl Optional `brms::opencl()` object (currently unsupported).
#' @param init Initial value specification (Cascade initializes via Phase-0 scout;
#'   non-default `init` triggers a warning).
#' @param exclude Optional character vector of parameter names to exclude.
#' @param seed Random seed (`NA` or `NULL` draws a random seed).
#' @param control Named list of optional Cascade control parameters
#'   (`max_evals`, `max_seconds`, `warmup_frac`, `non_threaded_policy`).
#' @param silent Verbosity level (`0`, `1`, or `2`).
#' @param future Logical; `future` parallelization is not supported (Cascade uses
#'   native Rayon multi-threading).
#' @param ... Additional arguments forwarded to [numenomics_sample_stan_cascade()].
#' @return An `rstan::stanfit` S4 object.
#' @export
numenomics_brms_fit <- function(
    model,
    sdata,
    algorithm = "sampling",
    iter = 2000L,
    warmup = floor(iter / 2),
    thin = 1L,
    chains = 4L,
    cores = getOption("mc.cores", 1L),
    threads = NULL,
    opencl = NULL,
    init = NULL,
    exclude = NULL,
    seed = NA,
    control = list(),
    silent = 1,
    future = FALSE,
    ...) {
  if (!identical(algorithm, "sampling")) {
    stop(
      "Algorithm '", algorithm,
      "' is not supported by the Numenomics Cascade backend (use 'sampling').",
      call. = FALSE
    )
  }
  if (!is.null(opencl) && !isFALSE(opencl) && !(is.list(opencl) && is.null(opencl$ids))) {
    stop("OpenCL is not supported by the Numenomics Cascade backend.", call. = FALSE)
  }
  if (isTRUE(future)) {
    stop(
      "Argument 'future' is not supported by the Numenomics Cascade backend; ",
      "chains already run in parallel natively via 'cores'.",
      call. = FALSE
    )
  }
  if (!is.null(init) && !identical(init, "random")) {
    warning(
      "Argument 'init' is ignored by the Numenomics Cascade backend ",
      "(Cascade initializes chains automatically via its Phase-0 scout).",
      call. = FALSE
    )
  }

  control <- control %||% list()
  supported_control <- c("max_evals", "max_seconds", "warmup_frac", "non_threaded_policy")
  unused_control <- setdiff(names(control), supported_control)
  if (length(unused_control) > 0L) {
    warning(
      "The following 'control' settings are ignored by the Numenomics Cascade backend: ",
      paste(unused_control, collapse = ", "),
      call. = FALSE
    )
  }

  if (is.null(seed) || length(seed) == 0L || is.na(seed[1L])) {
    seed <- sample.int(.Machine$integer.max, 1L)
  } else {
    seed <- as.numeric(seed)[1L]
  }

  chains <- as.integer(chains)[1L]
  empty_model <- chains <= 0L
  if (empty_model) {
    chains <- 1L
    iter <- 4L
    warmup <- 2L
    thin <- 1L
    cores <- 1L
  }

  thin <- max(1L, as.integer(thin)[1L])
  iter <- as.integer(iter)[1L]
  warmup <- as.integer(warmup)[1L]
  draws_per_chain <- as.integer(floor((iter - warmup) / thin))
  if (draws_per_chain < 2L) {
    stop(
      "Numenomics Cascade requires at least 2 post-warmup draws per chain ",
      "(got floor((iter - warmup) / thin) = ", draws_per_chain, ").",
      call. = FALSE
    )
  }

  max_evals <- control$max_evals %||% 0
  warmup_frac <- control$warmup_frac
  if (is.null(warmup_frac)) {
    raw_frac <- if (iter > 0L) warmup / iter else 0.30
    warmup_frac <- min(max(raw_frac, 0.10), 0.50)
  }
  max_seconds <- control$max_seconds
  non_threaded_policy <- control$non_threaded_policy %||% "lock"

  if (is.character(model) && length(model) == 1L && !file.exists(model)) {
    if (grepl("\\.(so|dylib|dll)$", model, ignore.case = TRUE)) {
      stop("BridgeStan shared library not found: ", model, call. = FALSE)
    }
    model <- numenomics_compile_stan(model_code = model)
  }

  if (silent < 2 && !empty_model) {
    message("Start sampling with Numenomics Cascade")
  }

  cores_int <- max(1L, as.integer(cores)[1L])
  res <- numenomics_sample_stan_cascade(
    lib_path = model,
    data_json = sdata,
    n_chains = chains,
    draws_per_chain = draws_per_chain,
    warmup_frac = warmup_frac,
    max_evals = max_evals,
    max_seconds = max_seconds,
    seed = seed,
    parallel_chains = cores_int > 1L,
    cores = cores_int,
    include_tp = TRUE,
    include_gq = TRUE,
    include_lp = TRUE,
    non_threaded_policy = non_threaded_policy,
    ...
  )

  as_stanfit(
    res,
    exclude = exclude,
    iter = iter,
    warmup = warmup,
    thin = thin,
    empty = empty_model
  )
}

#' Fit a `brms` Model Using the Latest Numenomics Cascade Sampler (No `brms` PR Required)
#'
#' Builds an empty `brmsfit` shell via `brms::brm(..., backend = "mock", empty = TRUE)`,
#' extracts `stancode`, `standata`, and `exclude_pars` (respecting `save_pars`),
#' compiles (with content-hashed caching) and samples with the latest Numenomics
#' Cascade sampler, injects the resulting `rstan::stanfit`, and runs
#' `brms::rename_pars()`.
#'
#' All downstream `brms` post-processing (`summary()`, `pp_check()`, `loo()`,
#' `posterior_epred()`, `conditional_effects()`, `hypothesis()`, etc.) works out
#' of the box without modifying `brms`. To refit with changed data or priors,
#' call `brm_cascade()` again (compiled Stan binaries are reused from cache);
#' `brms::update()` is not supported on mock-backed fits.
#'
#' @param formula A `brms` formula (`brmsformula` or standard R `formula`).
#' @param data A `data.frame` containing the model variables.
#' @param ... Additional arguments passed to `brms::brm()` (such as `family`,
#'   `prior`, `save_pars`, `sample_prior`, `file`, `file_refit`, `empty`, etc.).
#'   Arguments `backend`, `fit`, `future = TRUE`, and `algorithm != "sampling"`
#'   are rejected before compilation.
#' @param iter Total iterations per chain (default `2000L`).
#' @param warmup Warmup iterations per chain (default `floor(iter / 2)`).
#' @param thin Thinning interval (default `1L`).
#' @param chains Number of chains (default `4L`; `0` returns an empty `brmsfit`).
#' @param cores Number of parallel cores (default `getOption("mc.cores", 1L)`).
#' @param seed Optional random seed (`NA` or `NULL` draws a random seed).
#' @param control Named list of Cascade control options (`max_evals`, `max_seconds`,
#'   `warmup_frac`, `non_threaded_policy`).
#' @param silent Verbosity level (`0`, `1`, or `2`).
#' @param lib_path Optional pre-compiled BridgeStan shared library path or
#'   `numenomics_stan_model` (skips compilation when provided).
#' @param compile_args Named list of extra arguments forwarded to [numenomics_compile_stan()].
#' @param cascade_args Named list of extra arguments forwarded to
#'   [numenomics_sample_stan_cascade()].
#' @return A `brmsfit` object with `attr(fit, "numenomics_diagnostics")` attached.
#' @export
brm_cascade <- function(
    formula,
    data,
    ...,
    iter = 2000L,
    warmup = floor(iter / 2),
    thin = 1L,
    chains = 4L,
    cores = getOption("mc.cores", 1L),
    seed = NA,
    control = list(),
    silent = 1,
    lib_path = NULL,
    compile_args = list(),
    cascade_args = list()) {
  if (!requireNamespace("brms", quietly = TRUE)) {
    stop("Package 'brms' is required for brm_cascade().", call. = FALSE)
  }
  if (!requireNamespace("rstan", quietly = TRUE)) {
    stop("Package 'rstan' is required for brm_cascade().", call. = FALSE)
  }

  dots <- list(...)

  # Validate unsupported/conflicting `...` arguments BEFORE compiling or sampling.
  if ("backend" %in% names(dots)) {
    stop("Do not pass 'backend' to brm_cascade(); it always uses Numenomics Cascade.", call. = FALSE)
  }
  if ("fit" %in% names(dots)) {
    stop("Argument 'fit' is not supported by brm_cascade(); call brm_cascade() directly.", call. = FALSE)
  }
  if (isTRUE(dots$future)) {
    stop(
      "Argument 'future' is not supported by brm_cascade(); ",
      "chains already run in parallel natively via 'cores'.",
      call. = FALSE
    )
  }
  algorithm <- dots$algorithm %||% "sampling"
  if (!identical(algorithm, "sampling")) {
    stop(
      "Algorithm '", algorithm,
      "' is not supported by brm_cascade() (use 'sampling').",
      call. = FALSE
    )
  }
  init_arg <- dots$init
  dots$init <- NULL
  dots$future <- NULL
  dots$algorithm <- NULL

  file_arg <- dots$file
  file_refit <- dots$file_refit %||% getOption("brms.file_refit", "never")
  dots$file <- NULL
  dots$file_refit <- NULL

  rds_path <- NULL
  if (!is.null(file_arg)) {
    rds_path <- if (grepl("\\.rds$", file_arg, ignore.case = TRUE)) {
      file_arg
    } else {
      paste0(file_arg, ".rds")
    }
    if (file.exists(rds_path) && identical(file_refit, "never")) {
      return(readRDS(rds_path))
    }
  }

  empty_arg <- isTRUE(dots$empty)
  dots$empty <- NULL

  if (!missing(warmup) && identical(control$max_evals %||% 0, 0)) {
    warning(
      "With max_evals = 0 (default), Cascade uses an adaptive warmup schedule; ",
      "'warmup' only determines post-warmup draw count floor((iter - warmup) / thin).",
      call. = FALSE
    )
  }

  if (is.null(seed) || length(seed) == 0L || is.na(seed[1L])) {
    seed <- sample.int(.Machine$integer.max, 1L)
  }

  # Build empty brmsfit shell first so brms computes exact stancode, standata, and
  # exclude_pars (respecting save_pars) without storing a duplicate mock_fit object.
  x <- do.call(
    brms::brm,
    c(
      list(
        formula = formula,
        data = data,
        iter = iter,
        warmup = warmup,
        thin = thin,
        chains = chains,
        cores = cores,
        seed = seed,
        silent = silent,
        backend = "mock",
        empty = TRUE
      ),
      dots
    )
  )

  if (empty_arg || as.integer(chains)[1L] <= 0L) {
    if (!is.null(rds_path)) {
      saveRDS(x, file = rds_path)
    }
    return(x)
  }

  stancode <- brms::stancode(x)
  standata <- brms::standata(x)
  exclude_fn <- utils::getS3method("exclude_pars", "brmsfit", envir = asNamespace("brms"))
  exclude <- exclude_fn(x)

  model <- if (!is.null(lib_path)) {
    lib_path
  } else {
    if (silent < 2) {
      message("Compiling Stan program with BridgeStan...")
    }
    do.call(numenomics_compile_stan, c(list(model_code = stancode), compile_args))
  }

  sf <- do.call(
    numenomics_brms_fit,
    c(
      list(
        model = model,
        sdata = standata,
        algorithm = "sampling",
        iter = iter,
        warmup = warmup,
        thin = thin,
        chains = chains,
        cores = cores,
        init = init_arg,
        exclude = exclude,
        seed = seed,
        control = control,
        silent = silent
      ),
      cascade_args
    )
  )

  x$fit <- sf
  x <- brms::rename_pars(x)
  attr(x, "numenomics_diagnostics") <- attr(sf, "numenomics_diagnostics")

  if (!is.null(rds_path)) {
    saveRDS(x, file = rds_path)
  }
  x
}
