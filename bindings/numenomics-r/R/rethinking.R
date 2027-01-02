# First-class `rethinking::ulam()` adapter for Numenomics Cascade
#
# Translates `rethinking::ulam()` models via `stan-import` -> `.num` -> certified
# compiler passes -> native Cascade sampling (with optional BridgeStan fallback),
# assembles Stan-compatible draws, `rstan::stanfit` (when `rstan` is installed),
# and a lightweight `CmdStanMCMC`-compatible `cstanfit` shim so downstream
# `rethinking` generics (`precis()`, `extract.samples()`, `link()`, `sim()`,
# `WAIC()`, `PSIS()`, `traceplot()`, `trankplot()`, `coef()`, `vcov()`,
# `stancode()`, `show()`) work out of the box without modifying `rethinking`.

#' Fit a `rethinking::ulam()` Model with Numenomics Cascade
#'
#' Drop-in adapter around `rethinking::ulam()`. Delegates formula parsing and
#' Stan code generation to `rethinking::ulam(..., sample = FALSE)` (requiring no
#' changes to `rethinking`), then compiles and samples the model natively through
#' Numenomics (`import_stan()` -> certified compiler passes -> Cascade) via
#' [numenomics_ulam_fit()].
#'
#' All downstream `rethinking` post-processing generics (`precis()`,
#' `extract.samples()`, `link()`, `sim()`, `WAIC()`, `PSIS()`, `traceplot()`,
#' `trankplot()`, `coef()`, `vcov()`, `stancode()`, and `show()`) work on the
#' returned object without patching `rethinking`.
#'
#' @param flist Formula list (e.g., `rethinking::alist(...)`), or an existing
#'   `ulam` / `map` object forwarded to `rethinking::ulam()`.
#' @param data A `list` or `data.frame` containing the model variables.
#' @param chains Number of Markov chains (default `4L`).
#' @param iter Total iterations per chain (default `2000L`).
#' @param warmup Warmup iterations per chain (default `floor(iter / 2)`).
#'   Post-warmup production draws per chain equal `iter - warmup`.
#' @param seed Optional random seed (`NULL` or `NA` draws a random seed).
#' @param ... Additional arguments forwarded to `rethinking::ulam()` (such as
#'   `log_lik = TRUE`, `pars`, `pars_omit`, `start`, `constraints`,
#'   `declare_all_data`, `pre_scan_data`, `coerce_int`, `sample_prior`, `file`,
#'   etc.).
#' @param sample Logical; if `FALSE`, return the un-sampled object produced by
#'   `rethinking::ulam(..., sample = FALSE)` without sampling (default `TRUE`).
#' @param mode Numenomics inference mode: `"cascade"` (default), `"nuts"`,
#'   `"pathfinder"`, `"laplace"`, or `"optimize"`.
#' @param target_ess Optional target effective sample size (`>= 100`, Cascade
#'   mode only) enabling adaptive-horizon sampling.
#' @return If `sample = FALSE`, the un-sampled object from
#'   `rethinking::ulam(..., sample = FALSE)`. Otherwise, a populated `ulam` S4
#'   object with Cascade draws, `@coef`, `@vcov`, `cstanfit` (and `stanfit` when
#'   `rstan` is installed), plus `attr(out, "numenomics_fit")` and
#'   `attr(out, "numenomics_diagnostics")`.
#' @export
numenomics_ulam <- function(
    flist,
    data,
    chains = 4L,
    iter = 2000L,
    warmup = floor(iter / 2),
    seed = NULL,
    ...,
    sample = TRUE,
    mode = "cascade",
    target_ess = NULL) {
  if (!requireNamespace("rethinking", quietly = TRUE)) {
    stop(
      "Package 'rethinking' is required for numenomics_ulam().\n",
      "Install it with:\n",
      "  remotes::install_github('rmcelreath/rethinking')\n",
      "Or pass an existing ulam-compatible object to numenomics_ulam_fit().",
      call. = FALSE
    )
  }

  user_call <- match.call()
  dots <- list(...)

  # Handle `file` caching like `rethinking::ulam()`, without letting `sample = FALSE`
  # persist an unsampled shell to disk.
  file_arg <- dots$file
  dots$file <- NULL
  rds_path <- NULL
  if (!is.null(file_arg)) {
    rds_path <- if (grepl("\\.rds$", file_arg, ignore.case = TRUE)) {
      file_arg
    } else {
      paste0(file_arg, ".rds")
    }
    if (file.exists(rds_path)) {
      return(readRDS(rds_path))
    }
  }

  # Separate Numenomics-only options if passed via `...` from `rethinking::ulam()` args.
  numenomics_dot_names <- c("target_ess_mode", "topology", "cores", "control", "silent", "compile_args", "cascade_args")
  fit_dots <- dots[intersect(names(dots), numenomics_dot_names)]
  ulam_dots <- dots[setdiff(names(dots), numenomics_dot_names)]

  # Remember metadata that `rethinking::ulam(..., sample = FALSE)` omits from its list shell.
  pars_arg <- ulam_dots$pars
  pars_omit_arg <- ulam_dots$pars_omit
  start_arg <- ulam_dots$start
  log_lik_arg <- isTRUE(ulam_dots$log_lik)

  ulam_call_args <- c(
    list(flist = flist),
    if (!missing(data)) list(data = data) else list(),
    ulam_dots,
    list(sample = FALSE)
  )
  ulam_obj <- do.call(rethinking::ulam, ulam_call_args)

  if (isFALSE(sample)) {
    return(ulam_obj)
  }

  out <- do.call(
    numenomics_ulam_fit,
    c(
      list(
        object = ulam_obj,
        chains = chains,
        iter = iter,
        warmup = warmup,
        seed = seed,
        mode = mode,
        target_ess = target_ess
      ),
      fit_dots,
      list(
        .pars = pars_arg,
        .pars_omit = pars_omit_arg,
        .start = start_arg,
        .log_lik = log_lik_arg,
        .call = user_call
      )
    )
  )

  if (!is.null(rds_path)) {
    saveRDS(out, file = rds_path)
  }
  out
}

#' Fit an Existing `rethinking::ulam` Object with Numenomics Cascade
#'
#' Samples an existing `ulam` S4 object (or the un-sampled `list` returned by
#' `rethinking::ulam(..., sample = FALSE)` / `numenomics_ulam(..., sample = FALSE)`)
#' using Numenomics (`import_stan()` -> `.num` -> certified compiler passes ->
#' native Cascade sampling), falling back to BridgeStan (`numenomics_compile_stan()`
#' + `numenomics_sample_stan_cascade()`) only when `import_stan()` cannot import
#' an unsupported Stan construct and `bridgestan` is installed.
#'
#' @param object An `ulam` S4 object with `@model` and `@data` slots, or an
#'   un-sampled `list` returned by `rethinking::ulam(..., sample = FALSE)`.
#' @param chains Number of Markov chains (default `4L`).
#' @param iter Total iterations per chain (default `2000L`).
#' @param warmup Warmup iterations per chain (default `floor(iter / 2)`).
#'   Post-warmup production draws per chain equal `iter - warmup`.
#' @param seed Optional random seed (`NULL` or `NA` draws a random seed).
#' @param mode Numenomics inference mode: `"cascade"` (default), `"nuts"`,
#'   `"pathfinder"`, `"laplace"`, or `"optimize"`.
#' @param target_ess Optional target effective sample size (`>= 100`, Cascade
#'   mode only) enabling adaptive-horizon sampling.
#' @param ... Additional optional controls (`target_ess_mode`, `topology`,
#'   `cores`, `control`, `silent`, `compile_args`, `cascade_args`).
#' @return A populated `ulam` S4 object (or matching S4 class when given a
#'   custom/mock S4 object with `@model` and `@data` slots) with `@coef`,
#'   `@vcov`, `@call`, `@stanfit` (when the slot exists), `attr(out, "cstanfit")`,
#'   `attr(out, "numenomics_fit")`, and `attr(out, "numenomics_diagnostics")`.
#' @export
numenomics_ulam_fit <- function(
    object,
    chains = 4L,
    iter = 2000L,
    warmup = floor(iter / 2),
    seed = NULL,
    mode = "cascade",
    target_ess = NULL,
    ...) {
  spec <- .ulam_extract_spec(object)
  dots <- list(...)

  call_expr <- dots$.call %||% match.call()
  pars_override <- dots$.pars
  pars_omit <- dots$.pars_omit
  start_override <- dots$.start
  log_lik_flag <- isTRUE(dots$.log_lik)
  target_ess_mode <- dots$target_ess_mode
  topology <- dots$topology
  cores <- dots$cores %||% getOption("mc.cores", 1L)
  control <- dots$control %||% list()
  silent <- dots$silent %||% 1L
  compile_args <- dots$compile_args %||% list()
  cascade_args <- dots$cascade_args %||% list()

  mode_str <- tolower(trimws(as.character(mode)[1L]))
  if (!(mode_str %in% c("cascade", "nuts", "pathfinder", "laplace", "optimize", "map"))) {
    stop(
      "Invalid inference mode '", mode,
      "' (expected \"cascade\", \"nuts\", \"pathfinder\", \"laplace\", or \"optimize\").",
      call. = FALSE
    )
  }

  chains_num <- suppressWarnings(as.numeric(chains)[1L])
  if (is.na(chains_num) || !is.finite(chains_num) || chains_num < 1 || chains_num != floor(chains_num)) {
    stop("'chains' must be a finite integer >= 1.", call. = FALSE)
  }
  chains_int <- as.integer(chains_num)

  iter_num <- suppressWarnings(as.numeric(iter)[1L])
  if (is.na(iter_num) || !is.finite(iter_num) || iter_num < 2 || iter_num != floor(iter_num)) {
    stop("'iter' must be a finite integer >= 2.", call. = FALSE)
  }
  iter_int <- as.integer(iter_num)

  warmup_num <- suppressWarnings(as.numeric(warmup)[1L])
  if (is.na(warmup_num) || !is.finite(warmup_num) || warmup_num < 0 || warmup_num != floor(warmup_num)) {
    stop("'warmup' must be a finite integer >= 0.", call. = FALSE)
  }
  warmup_int <- as.integer(warmup_num)

  draws_per_chain <- as.integer(iter_int - warmup_int)
  if (is.null(target_ess) && draws_per_chain < 2L) {
    stop(
      "Numenomics requires at least 2 post-warmup draws per chain ",
      "(got iter - warmup = ", draws_per_chain, ").",
      call. = FALSE
    )
  }
  if (!is.null(target_ess)) {
    te_num <- suppressWarnings(as.numeric(target_ess)[1L])
    if (is.na(te_num) || !is.finite(te_num) || te_num < 1 || te_num != floor(te_num)) {
      stop("'target_ess' must be a finite positive integer.", call. = FALSE)
    }
    if (draws_per_chain < 0L) {
      draws_per_chain <- 0L
    }
  }

  if (is.null(seed) || length(seed) == 0L || is.na(seed[1L])) {
    seed_val <- as.numeric(sample.int(.Machine$integer.max, 1L))
  } else {
    seed_val <- suppressWarnings(as.numeric(seed)[1L])
    if (is.na(seed_val) || !is.finite(seed_val) || seed_val < 0) {
      stop("'seed' must be a finite non-negative number, NULL, or NA.", call. = FALSE)
    }
  }

  model_code <- spec$model
  stan_data <- spec$data
  model_name <- .ulam_infer_model_name(spec)

  # Primary path: native `stan-import` -> `.num` -> certified passes -> Cascade.
  imported <- tryCatch(
    import_stan(model_code, model_name = model_name),
    error = function(e) e
  )

  backend_used <- "native"
  numenomics_fit <- NULL
  draws_arr <- NULL
  diagnostics <- list()
  actual_chains <- chains_int
  actual_draws_per_chain <- draws_per_chain
  actual_warmup <- warmup_int

  if (!inherits(imported, "error")) {
    num_data <- .ulam_prepare_num_data(
      stan_data = stan_data,
      num_source = imported$num_source,
      model_name = imported$model_name %||% model_name
    )
    fit <- sample_num(
      imported,
      data = num_data,
      chains = chains_int,
      warmup = warmup_int,
      draws = draws_per_chain,
      seed = seed_val,
      mode = mode_str,
      target_ess = target_ess,
      target_ess_mode = target_ess_mode,
      topology = topology
    )
    numenomics_fit <- fit
    draws_arr <- .numfit_to_stan_draws_array(fit, stan_code = model_code)
    actual_draws_per_chain <- as.integer(dim(draws_arr)[[1L]])
    actual_chains <- as.integer(dim(draws_arr)[[2L]])
    actual_warmup <- as.integer(fit$warmup %||% 0L)
    diagnostics <- .numfit_to_stanfit_diagnostics(fit)
  } else if (
    identical(mode_str, "cascade") &&
      is.null(target_ess) &&
      requireNamespace("bridgestan", quietly = TRUE)
  ) {
    backend_used <- "bridgestan"
    if (silent < 2L) {
      message(
        "Native Stan import declined (", conditionMessage(imported),
        "); falling back to BridgeStan + Numenomics Cascade."
      )
    }
    compiled <- do.call(
      numenomics_compile_stan,
      c(list(model_code = model_code), compile_args)
    )
    cores_int <- max(1L, as.integer(cores)[1L])
    max_evals <- control$max_evals %||% 0
    warmup_frac <- control$warmup_frac
    if (is.null(warmup_frac)) {
      raw_frac <- if (iter_int > 0L) warmup_int / iter_int else 0.30
      warmup_frac <- min(max(raw_frac, 0.10), 0.50)
    }
    fit <- do.call(
      numenomics_sample_stan_cascade,
      c(
        list(
          lib_path = compiled,
          data_json = stan_data,
          n_chains = chains_int,
          draws_per_chain = draws_per_chain,
          warmup_frac = warmup_frac,
          max_evals = max_evals,
          max_seconds = control$max_seconds,
          seed = seed_val,
          parallel_chains = cores_int > 1L,
          cores = cores_int,
          include_tp = TRUE,
          include_gq = TRUE,
          include_lp = TRUE,
          non_threaded_policy = control$non_threaded_policy %||% "lock"
        ),
        cascade_args
      )
    )
    numenomics_fit <- fit
    draws_arr <- fit$draws
    actual_draws_per_chain <- as.integer(dim(draws_arr)[[1L]])
    actual_chains <- as.integer(dim(draws_arr)[[2L]])
    actual_warmup <- warmup_int
    diagnostics <- fit$diagnostics
  } else {
    stop(
      "Failed to import Stan model natively via import_stan(): ",
      conditionMessage(imported),
      call. = FALSE
    )
  }

  effective_warmup <- warmup_int
  effective_iter <- as.integer(effective_warmup + actual_draws_per_chain)
  parsed_vars <- .parse_stan_par_dims(posterior::variables(draws_arr))

  # Reuse stanfit.R's `as_stanfit()` when `rstan` is installed, or its pure-R
  # component builder when `rstan` is absent (avoiding duplicate construction).
  sf <- NULL
  stanfit_comp <- NULL
  if (requireNamespace("rstan", quietly = TRUE)) {
    sf <- as_stanfit(
      draws_arr,
      model_name = model_name,
      seed = seed_val,
      iter = effective_iter,
      warmup = effective_warmup,
      thin = 1L,
      diagnostics = diagnostics
    )
    if (isS4(sf) && "stanmodel" %in% methods::slotNames(sf)) {
      sm <- methods::slot(sf, "stanmodel")
      if (isS4(sm) && "model_code" %in% methods::slotNames(sm)) {
        methods::slot(sm, "model_code") <- model_code
        methods::slot(sf, "stanmodel") <- sm
      }
    }
  } else {
    stanfit_comp <- .build_stanfit_components(
      draws = draws_arr,
      diagnostics = diagnostics,
      model_name = model_name,
      seed = seed_val,
      iter = effective_iter,
      warmup = effective_warmup,
      thin = 1L
    )
  }

  # Lightweight CmdStanMCMC-compatible shim so `rethinking` 2.x generics
  # (`precis`, `extract.samples`, `link`, `sim`, `WAIC`, `PSIS`, `traceplot`,
  # `trankplot`, `coef`, `vcov`, `show`, `pairs`) work without `cmdstanr` or `rstan`.
  cstanfit <- .new_numenomics_cstanfit(
    draws = draws_arr,
    diagnostics = diagnostics,
    model_name = model_name,
    iter_warmup = actual_warmup,
    iter_sampling = actual_draws_per_chain,
    n_chains = actual_chains
  )

  use_pars <- .ulam_resolve_pars(
    spec = spec,
    available_model_pars = parsed_vars$model_pars,
    pars_override = pars_override,
    pars_omit = pars_omit,
    log_lik_flag = log_lik_flag
  )

  summary_stats <- .ulam_compute_coef_vcov(draws_arr, use_pars = use_pars)
  coef_vec <- summary_stats$coef
  vcov_mat <- summary_stats$vcov

  start_list <- if (!is.null(start_override)) {
    if (is.list(start_override)) list(start_override) else list(start_override)
  } else if (is.list(spec$start)) {
    spec$start
  } else {
    list()
  }

  out <- .ulam_populate_object(
    object = object,
    spec = spec,
    call_expr = call_expr,
    coef_vec = coef_vec,
    vcov_mat = vcov_mat,
    use_pars = use_pars,
    start_list = start_list,
    sf = sf,
    stanfit_comp = stanfit_comp,
    cstanfit = cstanfit,
    numenomics_fit = numenomics_fit,
    diagnostics = diagnostics,
    backend_used = backend_used,
    parsed_vars = parsed_vars
  )

  out
}

# ---------------------------------------------------------------------------
# Internal helpers for `rethinking::ulam` adapter
# ---------------------------------------------------------------------------

# Extract model code, data, and metadata from an `ulam` S4 object or unsampled list
.ulam_extract_spec <- function(object) {
  if (isS4(object)) {
    sn <- methods::slotNames(object)
    if (!all(c("model", "data") %in% sn)) {
      stop(
        "'object' must be an 'ulam' S4 object with '@model' and '@data' slots ",
        "(or an unsampled list from rethinking::ulam(..., sample = FALSE)).",
        call. = FALSE
      )
    }
    get_slot <- function(nm, default = NULL) {
      if (nm %in% sn) methods::slot(object, nm) else default
    }
    model_raw <- get_slot("model")
    data_raw <- get_slot("data")
    pars_raw <- get_slot("pars", character(0L))
    start_raw <- get_slot("start", list())
    formula_raw <- get_slot("formula", list())
    formula_parsed_raw <- get_slot("formula_parsed", list())
    nobs_raw <- attr(object, "nobs")
  } else if (is.list(object) && !is.null(object$model) && !is.null(object$data)) {
    model_raw <- object$model
    data_raw <- object$data
    pars_raw <- object$pars %||% character(0L)
    start_raw <- object$start %||% list()
    formula_raw <- object$formula %||% list()
    formula_parsed_raw <- object$formula_parsed %||% list()
    nobs_raw <- attr(object, "nobs")
  } else {
    stop(
      "'object' must be an 'ulam' S4 object with '@model' and '@data' slots ",
      "(or an unsampled list from rethinking::ulam(..., sample = FALSE)).",
      call. = FALSE
    )
  }

  if (!is.character(model_raw) || length(model_raw) == 0L) {
    stop("ulam '@model' must be a non-empty character string of Stan code.", call. = FALSE)
  }
  model_code <- paste(as.character(model_raw), collapse = "\n")
  if (!nzchar(trimws(model_code))) {
    stop("ulam '@model' must be a non-empty character string of Stan code.", call. = FALSE)
  }

  if (!is.list(data_raw)) {
    stop("ulam '@data' must be a list or data.frame.", call. = FALSE)
  }
  stan_data <- as.list(data_raw)

  list(
    model = model_code,
    data = stan_data,
    pars = as.character(pars_raw %||% character(0L)),
    start = if (is.list(start_raw)) start_raw else list(),
    formula = if (is.list(formula_raw)) formula_raw else list(),
    formula_parsed = if (is.list(formula_parsed_raw)) formula_parsed_raw else list(),
    nobs = nobs_raw
  )
}

# Infer a clean `.num` model identifier from an `ulam` spec
.ulam_infer_model_name <- function(spec) {
  if (length(spec$formula) > 0L && is.call(spec$formula[[1L]]) && length(spec$formula[[1L]]) >= 2L) {
    lhs <- tryCatch(as.character(spec$formula[[1L]][[2L]])[1L], error = function(e) "")
    clean <- gsub("[^A-Za-z0-9_]", "_", lhs)
    if (nzchar(clean) && grepl("^[A-Za-z]", clean)) {
      return(paste0("ulam_", clean))
    }
  }
  "ulam_model"
}

# Coerce a Stan / `rethinking::ulam` data list to `.num`-compatible data.
# Reuses `.num_extract_model_header_r()` / `.num_parse_var_spec_r()` (from
# `tabular.R`) and `.prepare_stan_json_element()` (from `stan_compile.R`) to
# bind dynamic dimensions into `$dims`, shift 1-based Stan `index[...]`
# variables to 0-based `.num` indices, and drop unused extraneous data columns.
.ulam_prepare_num_data <- function(stan_data, num_source, model_name = NULL) {
  cleaned <- gsub("//[^\n]*", "", num_source)
  hdr <- .num_extract_model_header_r(cleaned, model_name = model_name)

  static_dims <- list()
  dynamic_dims <- character(0L)
  for (entry in .num_split_top_commas(hdr$dim_block)) {
    sz <- NULL
    if (grepl("=", entry, fixed = TRUE)) {
      sp <- strsplit(entry, "=", fixed = TRUE)[[1L]]
      entry <- trimws(sp[[1L]])
      sz <- suppressWarnings(as.integer(trimws(sp[[2L]])))
    }
    if (grepl(":", entry, fixed = TRUE)) {
      entry <- trimws(strsplit(entry, ":", fixed = TRUE)[[1L]][[1L]])
    }
    if (startsWith(entry, "seq ")) {
      entry <- trimws(substr(entry, 5L, nchar(entry)))
    }
    if (!nzchar(entry)) next
    if (!is.null(sz) && !is.na(sz)) {
      static_dims[[entry]] <- sz
    } else {
      dynamic_dims <- c(dynamic_dims, entry)
    }
  }

  var_specs <- list()
  for (p in .num_split_top_commas(hdr$param_block)) {
    if (!grepl(":", p, fixed = TRUE)) next
    pos <- regexpr(":", p, fixed = TRUE)
    vn <- trimws(substr(p, 1L, pos - 1L))
    ty <- trimws(substr(p, pos + 1L, nchar(p)))
    var_specs[[length(var_specs) + 1L]] <- .num_parse_var_spec_r(vn, ty)
  }

  dims_out <- list()
  for (dname in dynamic_dims) {
    if (dname %in% names(stan_data)) {
      raw_d <- stan_data[[dname]]
      if (is.numeric(raw_d) && length(raw_d) == 1L && is.finite(raw_d)) {
        dims_out[[dname]] <- as.integer(raw_d)
      }
    }
  }

  data_out <- list()
  for (v in var_specs) {
    vn <- v$name
    if (!(vn %in% names(stan_data))) {
      stop(
        "Stan data is missing variable '", vn,
        "' required by the imported model.",
        call. = FALSE
      )
    }
    raw_val <- stan_data[[vn]]
    if (is.factor(raw_val) || is.logical(raw_val)) {
      raw_val <- as.integer(raw_val)
    }
    if (inherits(raw_val, "AsIs")) {
      class(raw_val) <- setdiff(class(raw_val), "AsIs")
    }

    if (identical(v$dtype, "index")) {
      if (!is.numeric(raw_val)) {
        stop("Stan index variable '", vn, "' must be integer/numeric or factor.", call. = FALSE)
      }
      if (any(is.na(raw_val)) || any(!is.finite(raw_val))) {
        stop("Stan index variable '", vn, "' contains NA or non-finite values.", call. = FALSE)
      }
      if (any(raw_val != floor(raw_val))) {
        stop("Stan index variable '", vn, "' must contain whole integer values.", call. = FALSE)
      }
      if (length(raw_val) > 0L && min(raw_val) < 1) {
        stop(
          "Stan index variable '", vn,
          "' has values < 1; expected 1-based Stan indices.",
          call. = FALSE
        )
      }
      orig_dim <- dim(raw_val)
      shifted <- as.integer(raw_val) - 1L
      if (!is.null(orig_dim)) {
        dim(shifted) <- orig_dim
      }
      if (!is.null(v$codomain) && (v$codomain %in% dynamic_dims) && is.null(dims_out[[v$codomain]])) {
        dims_out[[v$codomain]] <- as.integer(max(raw_val))
      }
      raw_val <- shifted
    } else if (identical(v$dtype, "int")) {
      orig_dim <- dim(raw_val)
      raw_val <- as.integer(raw_val)
      if (!is.null(orig_dim)) {
        dim(raw_val) <- orig_dim
      }
    }

    # Infer any dynamic dimension sizes not explicitly present in `stan_data`.
    if (length(v$dims) == 1L) {
      d1 <- v$dims[[1L]]
      if ((d1 %in% dynamic_dims) && is.null(dims_out[[d1]])) {
        dims_out[[d1]] <- as.integer(length(raw_val))
      }
    } else if (length(v$dims) >= 2L) {
      val_dim <- dim(raw_val)
      if (!is.null(val_dim) && length(val_dim) == length(v$dims)) {
        for (ax in seq_along(v$dims)) {
          dn <- v$dims[[ax]]
          if ((dn %in% dynamic_dims) && is.null(dims_out[[dn]])) {
            dims_out[[dn]] <- as.integer(val_dim[[ax]])
          }
        }
      }
    }

    elem <- .prepare_stan_json_element(raw_val)
    if (length(v$dims) == 1L && !inherits(elem, "AsIs")) {
      elem <- I(as.vector(elem))
    }
    data_out[[vn]] <- elem
  }

  if (length(dims_out) > 0L) {
    data_out$dims <- dims_out
  }
  data_out
}

# Extract multi-dimensional variable shapes from `.num` source and `dim_sizes`
.num_extract_var_shapes <- function(num_source, dim_sizes = list()) {
  if (!is.character(num_source) || length(num_source) != 1L || !nzchar(num_source)) {
    return(list())
  }
  cleaned <- gsub("//[^\n]*", "", num_source)
  hdr <- tryCatch(.num_extract_model_header_r(cleaned), error = function(e) NULL)
  if (is.null(hdr)) {
    return(list())
  }

  resolved_dims <- list()
  for (entry in .num_split_top_commas(hdr$dim_block)) {
    sz <- NULL
    if (grepl("=", entry, fixed = TRUE)) {
      sp <- strsplit(entry, "=", fixed = TRUE)[[1L]]
      entry <- trimws(sp[[1L]])
      sz <- suppressWarnings(as.integer(trimws(sp[[2L]])))
    }
    if (grepl(":", entry, fixed = TRUE)) {
      entry <- trimws(strsplit(entry, ":", fixed = TRUE)[[1L]][[1L]])
    }
    if (startsWith(entry, "seq ")) {
      entry <- trimws(substr(entry, 5L, nchar(entry)))
    }
    if (nzchar(entry) && !is.null(sz) && !is.na(sz)) {
      resolved_dims[[entry]] <- sz
    }
  }
  if (is.list(dim_sizes)) {
    for (nm in names(dim_sizes)) {
      val <- suppressWarnings(as.integer(dim_sizes[[nm]])[1L])
      if (!is.na(val)) resolved_dims[[nm]] <- val
    }
  }

  resolve_dim_vec <- function(dim_tokens) {
    out <- integer(length(dim_tokens))
    for (i in seq_along(dim_tokens)) {
      tok <- trimws(dim_tokens[[i]])
      if (tok %in% names(resolved_dims)) {
        out[[i]] <- as.integer(resolved_dims[[tok]])
      } else {
        num <- suppressWarnings(as.integer(tok))
        if (is.na(num)) return(NULL)
        out[[i]] <- num
      }
    }
    out
  }

  body_txt <- substr(cleaned, hdr$body_start, nchar(cleaned))
  lines <- strsplit(body_txt, "\n", fixed = TRUE)[[1L]]
  shapes <- list()
  plate_dims <- character(0L)
  plate_vars <- character(0L)

  for (ln in lines) {
    tln <- trimws(ln)
    if (!nzchar(tln)) next

    # Track nested `plate i in Dim {` blocks.
    pm <- regmatches(tln, regexec("^plate\\s+([A-Za-z_][A-Za-z0-9_]*)\\s+in\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*\\{", tln, perl = TRUE))[[1L]]
    if (length(pm) >= 3L) {
      plate_vars <- c(plate_vars, pm[[2L]])
      plate_dims <- c(plate_dims, pm[[3L]])
      next
    }
    if (identical(tln, "}") && length(plate_dims) > 0L) {
      plate_vars <- plate_vars[-length(plate_vars)]
      plate_dims <- plate_dims[-length(plate_dims)]
      next
    }

    # Typed sample declarations: `name[...]: base[D1, D2] ~ ...` or `name: chol_corr[K] ~ ...`
    sm <- regmatches(
      tln,
      regexec("^([A-Za-z_][A-Za-z0-9_]*)(?:\\[([^\\]]+)\\])?\\s*(?::\\s*([^~]+))?\\s*~", tln, perl = TRUE)
    )[[1L]]
    if (length(sm) >= 2L && !startsWith(tln, "observe ")) {
      vname <- sm[[2L]]
      idx_str <- sm[[3L]]
      ty_str <- trimws(sm[[4L]])
      vdims <- character(0L)
      if (nzchar(idx_str)) {
        idxs <- trimws(strsplit(idx_str, ",", fixed = TRUE)[[1L]])
        for (ix in idxs) {
          pos <- match(ix, plate_vars)
          if (!is.na(pos)) {
            vdims <- c(vdims, plate_dims[[pos]])
          }
        }
      }
      if (nzchar(ty_str)) {
        tm <- regmatches(ty_str, regexec("^([A-Za-z_][A-Za-z0-9_]*)\\s*\\[([^\\]]+)\\]$", ty_str, perl = TRUE))[[1L]]
        if (length(tm) >= 3L) {
          tbase <- tm[[2L]]
          tdims <- trimws(strsplit(tm[[3L]], ",", fixed = TRUE)[[1L]])
          if (tbase %in% c("chol_corr", "spd") && length(tdims) == 1L) {
            vdims <- c(vdims, tdims[[1L]], tdims[[1L]])
          } else {
            vdims <- c(vdims, tdims)
          }
        }
      }
      if (length(vdims) >= 2L) {
        sh <- resolve_dim_vec(vdims)
        if (!is.null(sh)) shapes[[vname]] <- sh
      }
    }
  }

  shapes
}

# Convert a `numfit` object into a Stan-convention 1-based `posterior::draws_array`.
# Reuses `as_draws_array.numfit()` (from `posterior.R`), converts `.num` 0-based
# indices (`a[0]`, `log_lik[0]`) to Stan 1-based indices (`a[1]`, `log_lik[1]`),
# and reshapes multi-dimensional arrays from `.num` row-major flat order into
# Stan column-major `fnames_oi` order (`B[1,1], B[2,1], ..., B[1,2], B[2,2]`).
.numfit_to_stan_draws_array <- function(fit, stan_code = NULL) {
  draws <- as_draws_array.numfit(fit)
  raw_arr <- as.array(draws)
  raw_names <- dimnames(raw_arr)[[3L]]
  n_vars <- length(raw_names)
  if (n_vars == 0L) {
    return(draws)
  }

  shapes <- .num_extract_var_shapes(fit$num_source, fit$dim_sizes %||% list())

  is_idx <- grepl("^[^\\[]+\\[[0-9]+\\]$", raw_names, perl = TRUE)
  bases <- raw_names
  idxs <- rep(NA_integer_, n_vars)
  if (any(is_idx)) {
    lb <- regexpr("[", raw_names[is_idx], fixed = TRUE)
    bases[is_idx] <- substr(raw_names[is_idx], 1L, lb - 1L)
    idxs[is_idx] <- as.integer(substr(raw_names[is_idx], lb + 1L, nchar(raw_names[is_idx]) - 1L))
  }

  new_order <- integer(0L)
  new_names <- character(0L)
  pos <- 1L
  while (pos <= n_vars) {
    if (!is_idx[[pos]]) {
      new_order <- c(new_order, pos)
      new_names <- c(new_names, raw_names[[pos]])
      pos <- pos + 1L
      next
    }
    base <- bases[[pos]]
    end_pos <- pos
    while (end_pos < n_vars && is_idx[[end_pos + 1L]] && identical(bases[[end_pos + 1L]], base)) {
      end_pos <- end_pos + 1L
    }
    grp_pos <- seq.int(pos, end_pos)
    grp_idxs <- idxs[grp_pos]
    count <- length(grp_pos)

    sh <- shapes[[base]]
    if (!is.null(sh) && length(sh) >= 2L && prod(sh) == count && identical(grp_idxs, seq.int(0L, count - 1L))) {
      # `.num` flattens tensors row-major; convert each 0-based flat offset `k` to
      # 1-based multi-index `(i_1, ..., i_d)` and reorder to Stan column-major order.
      nd <- length(sh)
      coords <- matrix(0L, nrow = count, ncol = nd)
      rem <- seq.int(0L, count - 1L)
      for (d_i in seq.int(nd, 1L, by = -1L)) {
        coords[, d_i] <- (rem %% sh[[d_i]]) + 1L
        rem <- rem %/% sh[[d_i]]
      }
      col_major_ord <- do.call(order, lapply(seq.int(nd, 1L, by = -1L), function(d_i) coords[, d_i]))
      coords_cm <- coords[col_major_ord, , drop = FALSE]
      coord_strs <- apply(coords_cm, 1L, paste, collapse = ",")
      new_order <- c(new_order, grp_pos[col_major_ord])
      new_names <- c(new_names, paste0(base, "[", coord_strs, "]"))
    } else {
      # 1D vector/array: shift 0-based `[k]` -> Stan 1-based `[k + 1]`.
      shift <- if (min(grp_idxs) == 0L) 1L else 0L
      new_order <- c(new_order, grp_pos)
      new_names <- c(new_names, paste0(base, "[", grp_idxs + shift, "]"))
    }

    pos <- end_pos + 1L
  }

  reordered <- raw_arr[, , new_order, drop = FALSE]
  dimnames(reordered) <- list(
    iteration = NULL,
    chain = NULL,
    variable = new_names
  )
  posterior::as_draws_array(reordered)
}

# Build a `stanfit.R`-compatible diagnostics list from a `numfit` object
.numfit_to_stanfit_diagnostics <- function(fit) {
  list(
    n_chains = as.integer(fit$chains %||% 1L),
    draws_per_chain = as.integer(fit$draws_per_chain %||% nrow(fit$draws)),
    actual_warmup = as.integer(fit$warmup %||% 0L),
    n_divergent = as.integer(fit$divergences %||% 0L),
    kernel = as.character(fit$route %||% fit$engine %||% "Cascade")[1L],
    engine = fit$engine %||% "cascade",
    route = fit$route,
    thin = 1L,
    warmup_seconds = 0,
    sampling_seconds = 0,
    total_seconds = 0,
    n_evals = fit$n_evals,
    warmup_evals = fit$warmup_evals,
    orig_dim = fit$orig_dim,
    reduced_dim = fit$reduced_dim,
    certificates_verified = fit$certificates_verified,
    model_hash = fit$model_hash,
    evidence = fit$evidence,
    target_ess_receipt = fit$target_ess_receipt
  )
}

# Subset a `posterior::draws_array` by Stan base names or exact indexed names
.ulam_subset_draws <- function(draws, variables = NULL) {
  if (is.null(variables) || length(variables) == 0L) {
    return(draws)
  }
  all_vars <- posterior::variables(draws)
  parsed <- .parse_stan_par_dims(all_vars)
  req <- as.character(variables)
  keep <- (parsed$fnames %in% req) | (parsed$base_names %in% req)
  if (!any(keep)) {
    stop(
      "None of the requested variables (", paste(req, collapse = ", "),
      ") were found in posterior draws.",
      call. = FALSE
    )
  }
  posterior::subset_draws(draws, variable = all_vars[keep])
}

# Construct a lightweight `CmdStanMCMC`-compatible shim for `rethinking` 2.x generics
.new_numenomics_cstanfit <- function(
    draws,
    diagnostics = list(),
    model_name = "ulam_model",
    iter_warmup = 0L,
    iter_sampling = dim(draws)[[1L]],
    n_chains = dim(draws)[[2L]]) {
  parsed <- .parse_stan_par_dims(posterior::variables(draws))
  n_chains_i <- as.integer(n_chains)
  iter_sampling_i <- as.integer(iter_sampling)
  warmup_sec <- as.numeric(diagnostics$warmup_seconds %||% 0)
  total_sec <- as.numeric(diagnostics$total_seconds %||% warmup_sec)
  sampling_sec <- if (!is.null(diagnostics$sampling_seconds)) {
    as.numeric(diagnostics$sampling_seconds)
  } else {
    max(0, total_sec - warmup_sec)
  }

  obj <- list(
    draws = function(variables = NULL, inc_warmup = FALSE, format = "draws_array") {
      d <- .ulam_subset_draws(draws, variables = variables)
      switch(
        format %||% "draws_array",
        draws_array = d,
        array = d,
        draws_matrix = posterior::as_draws_matrix(d),
        matrix = posterior::as_draws_matrix(d),
        draws_df = posterior::as_draws_df(d),
        df = posterior::as_draws_df(d),
        draws_rvars = posterior::as_draws_rvars(d),
        rvars = posterior::as_draws_rvars(d),
        draws_list = posterior::as_draws_list(d),
        list = posterior::as_draws_list(d),
        d
      )
    },
    summary = function(variables = NULL, ...) {
      d <- .ulam_subset_draws(draws, variables = variables)
      dots <- list(...)
      if (length(dots) == 0L) {
        posterior::summarise_draws(d)
      } else {
        do.call(posterior::summarise_draws, c(list(d), dots))
      }
    },
    metadata = function() {
      list(
        model_name = as.character(model_name)[1L],
        # Draws contain post-warmup samples only, so `iter_warmup = 0L` prevents
        # `rethinking::traceplot()` from shading post-warmup draws as warmup.
        iter_warmup = 0L,
        iter_sampling = iter_sampling_i,
        iter_warmup_actual = as.integer(iter_warmup),
        stan_variables = parsed$model_pars
      )
    },
    num_chains = function() {
      n_chains_i
    },
    time = function() {
      list(
        total = total_sec,
        chains = data.frame(
          chain_id = seq_len(n_chains_i),
          warmup = rep(warmup_sec, n_chains_i),
          sampling = rep(sampling_sec, n_chains_i),
          total = rep(total_sec, n_chains_i),
          stringsAsFactors = FALSE
        )
      )
    },
    loo = function(variables = "log_lik", ...) {
      if (!requireNamespace("loo", quietly = TRUE)) {
        stop("Package 'loo' is required for PSIS()/LOO() on ulam fits.", call. = FALSE)
      }
      ll_draws <- .ulam_subset_draws(draws, variables = variables)
      ll_arr <- as.array(ll_draws)
      r_eff <- loo::relative_eff(exp(ll_arr))
      loo::loo(ll_arr, r_eff = r_eff, ...)
    }
  )
  class(obj) <- c("numenomics_cstanfit", "CmdStanMCMC", "CmdStanFit")
  obj
}

# Resolve `@pars` parameter names matching `rethinking::ulam()` conventions
.ulam_resolve_pars <- function(
    spec,
    available_model_pars,
    pars_override = NULL,
    pars_omit = NULL,
    log_lik_flag = FALSE) {
  if (!is.null(pars_override) && length(pars_override) > 0L) {
    use_pars <- as.character(pars_override)
  } else if (length(spec$pars) > 0L) {
    use_pars <- as.character(spec$pars)
  } else if (!is.null(spec$formula_parsed$symbols) && is.list(spec$formula_parsed$symbols)) {
    syms <- spec$formula_parsed$symbols
    sym_names <- names(syms)
    par_flags <- vapply(
      syms,
      function(s) is.list(s) && identical(s$type, "par"),
      logical(1L)
    )
    use_pars <- sym_names[par_flags]
    if (isTRUE(log_lik_flag) || ("log_lik" %in% available_model_pars)) {
      use_pars <- unique(c(use_pars, "log_lik"))
    }
    if (length(use_pars) > 1L) {
      use_pars <- rev(use_pars)
    }
  } else {
    use_pars <- setdiff(available_model_pars, c("lp__", "dev"))
  }

  if (!is.null(pars_omit) && length(pars_omit) > 0L) {
    use_pars <- setdiff(use_pars, as.character(pars_omit))
  }

  # Keep only parameters actually present in the posterior draws.
  present <- use_pars[use_pars %in% available_model_pars]
  if (length(present) == 0L) {
    present <- setdiff(available_model_pars, c("lp__", "dev"))
  }
  unique(present)
}

# Compute posterior `@coef` named numeric vector and `@vcov` covariance matrix
.ulam_compute_coef_vcov <- function(draws_arr, use_pars = NULL) {
  all_vars <- posterior::variables(draws_arr)
  parsed <- .parse_stan_par_dims(all_vars)

  # Exclude Stan/rethinking internal & pointwise quantities (matching `rethinking::ulam`).
  excluded_bases <- c("lp__", "dev", "log_lik")
  keep <- !(parsed$base_names %in% excluded_bases)
  if (!is.null(use_pars) && length(use_pars) > 0L) {
    par_keep <- (parsed$base_names %in% use_pars) | (parsed$fnames %in% use_pars)
    if (any(keep & par_keep)) {
      keep <- keep & par_keep
    }
  }

  sel_vars <- all_vars[keep]
  if (length(sel_vars) == 0L) {
    return(list(
      coef = numeric(0L),
      vcov = matrix(numeric(0L), nrow = 0L, ncol = 0L)
    ))
  }

  mat <- posterior::as_draws_matrix(posterior::subset_draws(draws_arr, variable = sel_vars))
  mat_num <- as.matrix(mat)
  # Drop posterior's `draws_matrix` class for pure base `colMeans` / `stats::cov`.
  mat_num <- matrix(
    as.numeric(mat_num),
    nrow = nrow(mat_num),
    ncol = ncol(mat_num),
    dimnames = list(NULL, sel_vars)
  )

  coef_vec <- colMeans(mat_num)
  names(coef_vec) <- sel_vars

  if (ncol(mat_num) == 1L) {
    v <- stats::var(mat_num[, 1L])
    vcov_mat <- matrix(as.numeric(v), nrow = 1L, ncol = 1L, dimnames = list(sel_vars, sel_vars))
  } else {
    vcov_mat <- stats::cov(mat_num)
    dimnames(vcov_mat) <- list(sel_vars, sel_vars)
  }

  list(coef = coef_vec, vcov = vcov_mat)
}

# Populate an `ulam` S4 object (or unsampled list -> S4 `ulam`) with fit outputs
.ulam_populate_object <- function(
    object,
    spec,
    call_expr,
    coef_vec,
    vcov_mat,
    use_pars,
    start_list,
    sf,
    stanfit_comp,
    cstanfit,
    numenomics_fit,
    diagnostics,
    backend_used,
    parsed_vars) {
  nobs_val <- spec$nobs
  if (is.null(nobs_val) && !is.null(spec$formula_parsed$link_funcs) && length(spec$formula_parsed$link_funcs) > 0L) {
    nobs_val <- spec$formula_parsed$link_funcs[[1L]]$N
  }
  if (is.null(nobs_val) && "log_lik" %in% parsed_vars$model_pars) {
    ll_dim <- parsed_vars$par_dims[["log_lik"]]
    if (length(ll_dim) >= 1L) nobs_val <- as.integer(ll_dim[[1L]])
  }

  if (isS4(object)) {
    out <- object
    sn <- methods::slotNames(out)
    cls_def <- methods::getClass(class(out)[1L])

    if ("call" %in% sn) methods::slot(out, "call") <- call_expr
    if ("coef" %in% sn) methods::slot(out, "coef") <- coef_vec
    if ("vcov" %in% sn) methods::slot(out, "vcov") <- vcov_mat
    if ("pars" %in% sn) methods::slot(out, "pars") <- use_pars
    if ("start" %in% sn && length(methods::slot(out, "start")) == 0L && length(start_list) > 0L) {
      methods::slot(out, "start") <- start_list
    }
    if ("stanfit" %in% sn) {
      sf_slot_type <- as.character(cls_def@slots[["stanfit"]])[1L]
      if (!is.null(sf)) {
        methods::slot(out, "stanfit") <- sf
      } else if (identical(sf_slot_type, "ANY") || identical(sf_slot_type, "list")) {
        methods::slot(out, "stanfit") <- stanfit_comp
      }
    }
  } else {
    # `rethinking::ulam(..., sample = FALSE)` returns a plain list in rethinking 2.x;
    # instantiate a real S4 `ulam` object when the `ulam` S4 class is registered.
    if (!methods::isClass("ulam") && requireNamespace("rethinking", quietly = TRUE)) {
      loadNamespace("rethinking")
    }
    if (methods::isClass("ulam")) {
      cls_def <- methods::getClass("ulam")
      sn <- names(cls_def@slots)
      new_args <- list(Class = "ulam")
      if ("call" %in% sn) new_args$call <- call_expr
      if ("model" %in% sn) new_args$model <- spec$model
      if ("coef" %in% sn) new_args$coef <- coef_vec
      if ("vcov" %in% sn) new_args$vcov <- vcov_mat
      if ("data" %in% sn) new_args$data <- spec$data
      if ("start" %in% sn) new_args$start <- start_list
      if ("pars" %in% sn) new_args$pars <- use_pars
      if ("formula" %in% sn) new_args$formula <- spec$formula
      if ("formula_parsed" %in% sn) new_args$formula_parsed <- spec$formula_parsed
      if ("stanfit" %in% sn) {
        sf_slot_type <- as.character(cls_def@slots[["stanfit"]])[1L]
        if (!is.null(sf)) {
          new_args$stanfit <- sf
        } else if (identical(sf_slot_type, "ANY") || identical(sf_slot_type, "list")) {
          new_args$stanfit <- stanfit_comp
        }
      }
      out <- do.call(methods::new, new_args)
    } else {
      out <- structure(
        list(
          call = call_expr,
          model = spec$model,
          coef = coef_vec,
          vcov = vcov_mat,
          data = spec$data,
          start = start_list,
          pars = use_pars,
          formula = spec$formula,
          formula_parsed = spec$formula_parsed,
          stanfit = sf %||% stanfit_comp
        ),
        class = "numenomics_ulam_fit"
      )
    }
  }

  attr(out, "cstanfit") <- cstanfit
  if (!is.null(sf)) {
    attr(out, "numenomics_stanfit") <- sf
  }
  attr(out, "generation") <- "ulam2018"
  if (!is.null(nobs_val)) {
    attr(out, "nobs") <- nobs_val
  }
  attr(out, "numenomics_fit") <- numenomics_fit
  attr(out, "numenomics_diagnostics") <- diagnostics
  attr(out, "numenomics_backend") <- backend_used
  out
}
