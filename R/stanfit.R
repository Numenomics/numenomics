#' Convert a Numenomics Fit or Draws Array to an `rstan::stanfit` Object
#'
#' Constructs a `brms`-compatible `rstan::stanfit` S4 object from a
#' `numenomics_cascade_fit` (or `numenomics_fit` / `posterior::draws_array`).
#' This matches the contract expected by `brms` (including `summary()`,
#' `posterior_epred()`, `pp_check()`, `loo()`, `conditional_effects()`,
#' `rstan::get_elapsed_time()`, and `rstan::get_num_divergent()`).
#'
#' @param x A `numenomics_cascade_fit`, `numenomics_fit`, or `posterior::draws_array`.
#' @param exclude Optional character vector of parameter names (base or indexed)
#'   to exclude from the resulting `stanfit`.
#' @param iter,warmup,thin Iteration counts and thinning interval to record in the `stanfit`.
#'   `NULL` takes them from the draws and diagnostics.
#' @param empty Logical; build a `stanfit` without draws (default `FALSE`).
#' @param model_name Model name to record in the `stanfit`.
#' @param seed Numeric seed to record in the `stanfit`.
#' @param diagnostics Named list of Cascade diagnostics for the draws.
#' @param ... Additional arguments passed to methods.
#' @return An `rstan::stanfit` S4 object with Cascade diagnostics attached as
#'   `attr(out, "numenomics_diagnostics")`.
#' @export
as_stanfit <- function(x, exclude = NULL, ...) {
  UseMethod("as_stanfit")
}

#' @rdname as_stanfit
#' @export
as_stanfit.numenomics_fit <- function(
    x,
    exclude = NULL,
    iter = NULL,
    warmup = NULL,
    thin = NULL,
    empty = FALSE,
    ...) {
  if (isTRUE(x$abstained) && !isTRUE(empty)) {
    stop("Cannot convert an abstained Cascade fit to 'stanfit'.", call. = FALSE)
  }
  .construct_stanfit(
    draws = x$draws,
    diagnostics = x$diagnostics,
    model_name = x$model_name %||% "numenomics_model",
    seed = x$seed %||% 0,
    exclude = exclude,
    iter = iter,
    warmup = warmup,
    thin = thin,
    empty = empty,
    compiled_model = x$model
  )
}

#' @rdname as_stanfit
#' @export
as_stanfit.draws_array <- function(
    x,
    exclude = NULL,
    model_name = "numenomics_model",
    seed = 0,
    iter = NULL,
    warmup = NULL,
    thin = 1L,
    empty = FALSE,
    diagnostics = list(),
    ...) {
  .construct_stanfit(
    draws = x,
    diagnostics = diagnostics,
    model_name = model_name,
    seed = seed,
    exclude = exclude,
    iter = iter,
    warmup = warmup,
    thin = thin,
    empty = empty,
    compiled_model = NULL
  )
}

#' Parse flat Stan variable names into `model_pars`, `par_dims`, and `base_names`
#'
#' Handles scalars (`"sigma"`, `"lp__"`), 1D vectors (`"b[1]"`, `"b[2]"`),
#' and multi-dimensional arrays (`"r_1_1[2,3]"`), as well as BridgeStan
#' dot-separated names (`"b.1"`).
#'
#' @param fnames Character vector of flat variable names.
#' @return Named list with `fnames`, `base_names`, `model_pars`, and `par_dims`.
#' @keywords internal
.parse_stan_par_dims <- function(fnames) {
  fnames <- .normalize_stan_var_names(as.character(fnames))
  n <- length(fnames)
  if (n == 0L) {
    return(list(
      fnames = character(0),
      base_names = character(0),
      model_pars = character(0),
      par_dims = list()
    ))
  }

  base_names <- fnames
  is_indexed <- grepl("^[^\\[]+\\[[0-9,]+\\]$", fnames, perl = TRUE)
  idx_pos <- which(is_indexed)

  if (length(idx_pos) > 0L) {
    indexed_names <- fnames[idx_pos]
    lb_pos <- regexpr("[", indexed_names, fixed = TRUE)
    indexed_bases <- substr(indexed_names, 1L, lb_pos - 1L)
    base_names[idx_pos] <- indexed_bases
  }

  model_pars <- unique(base_names)
  par_dims <- stats::setNames(
    rep.int(list(integer(0)), length(model_pars)),
    model_pars
  )

  if (length(idx_pos) > 0L) {
    first_occ <- match(model_pars, base_names)
    first_is_indexed <- is_indexed[first_occ]
    par_id <- match(indexed_bases, model_pars)
    valid <- first_is_indexed[par_id]

    if (any(valid)) {
      v_ids <- par_id[valid]
      v_strs <- substr(
        indexed_names[valid],
        lb_pos[valid] + 1L,
        nchar(indexed_names[valid]) - 1L
      )

      # Determine exact index rank per entry (matching strsplit(..., ",", fixed = TRUE)).
      # Strip trailing commas if present (R's strsplit drops trailing empty fields).
      has_trailing_comma <- endsWith(v_strs, ",")
      if (any(has_trailing_comma)) {
        v_strs[has_trailing_comma] <- sub(",+$", "", v_strs[has_trailing_comma], perl = TRUE)
      }
      ranks <- ifelse(
        nzchar(v_strs),
        nchar(v_strs) - nchar(gsub(",", "", v_strs, fixed = TRUE)) + 1L,
        0L
      )

      # Keep only entries whose rank matches the FIRST occurrence of their base parameter.
      first_pos_in_valid <- match(unique(v_ids), v_ids)
      expected_rank <- integer(length(model_pars))
      expected_rank[v_ids[first_pos_in_valid]] <- ranks[first_pos_in_valid]
      rank_ok <- ranks == expected_rank[v_ids]
      if (!all(rank_ok)) {
        v_ids <- v_ids[rank_ok]
        v_strs <- v_strs[rank_ok]
        ranks <- ranks[rank_ok]
      }

      unique_ranks <- unique(ranks)
      for (rk in unique_ranks) {
        if (rk == 0L) {
          next
        }
        sel <- ranks == rk
        r_ids <- v_ids[sel]
        r_strs <- v_strs[sel]
        if (rk == 1L) {
          vals <- suppressWarnings(as.integer(r_strs))
          if (!anyDuplicated(r_ids)) {
            par_dims[r_ids] <- as.list(vals)
          } else {
            # Ordering with na.last = TRUE puts max (or NA if any NA exists) last per group,
            # matching element-wise pmax(cur, idx) semantics exactly.
            o <- order(r_ids, vals, na.last = TRUE)
            ids_s <- r_ids[o]
            vals_s <- vals[o]
            last_in_grp <- c(ids_s[-length(ids_s)] != ids_s[-1L], TRUE)
            par_dims[ids_s[last_in_grp]] <- as.list(vals_s[last_in_grp])
          }
        } else {
          tokens <- unlist(strsplit(r_strs, ",", fixed = TRUE), use.names = FALSE)
          mat <- matrix(suppressWarnings(as.integer(tokens)), nrow = rk)
          if (!anyDuplicated(r_ids)) {
            par_dims[r_ids] <- unname(split(mat, rep(seq_along(r_ids), each = rk)))
          } else {
            n_g <- length(unique(r_ids))
            dim_mat <- matrix(integer(rk * n_g), nrow = rk, ncol = n_g)
            grp_ids <- integer(n_g)
            for (d in seq_len(rk)) {
              vals_d <- mat[d, ]
              o <- order(r_ids, vals_d, na.last = TRUE)
              ids_s <- r_ids[o]
              vals_s <- vals_d[o]
              last_in_grp <- c(ids_s[-length(ids_s)] != ids_s[-1L], TRUE)
              if (d == 1L) {
                grp_ids <- ids_s[last_in_grp]
              }
              dim_mat[d, ] <- vals_s[last_in_grp]
            }
            par_dims[grp_ids] <- unname(split(dim_mat, rep(seq_len(n_g), each = rk)))
          }
        }
      }
    }
  }

  list(
    fnames = fnames,
    base_names = base_names,
    model_pars = model_pars,
    par_dims = par_dims
  )
}

#' Filter flat parameter names according to `brms`-style `exclude`
#' @keywords internal
.filter_excluded_params <- function(fnames, exclude = NULL) {
  fnames <- .normalize_stan_var_names(as.character(fnames))
  if (is.null(exclude) || length(exclude) == 0L) {
    return(seq_along(fnames))
  }
  exclude <- .normalize_stan_var_names(as.character(unlist(exclude)))
  parsed <- .parse_stan_par_dims(fnames)
  keep <- !(parsed$fnames %in% exclude) & !(parsed$base_names %in% exclude)
  which(keep)
}

#' Build all pure-R components needed to instantiate an `rstan::stanfit` S4 object
#'
#' Separated from `methods::new("stanfit", ...)` so the slot assembly can be
#' thoroughly unit-tested even in environments without `rstan` installed.
#'
#' @keywords internal
.build_stanfit_components <- function(
    draws,
    diagnostics = list(),
    model_name = "numenomics_model",
    seed = 0,
    exclude = NULL,
    iter = NULL,
    warmup = NULL,
    thin = NULL,
    empty = FALSE) {
  if (is.null(draws)) {
    stop("Cannot build stanfit components from NULL draws.", call. = FALSE)
  }

  arr <- as.array(draws)
  d <- dim(arr)
  if (length(d) != 3L) {
    stop("Expected a 3D [iteration, chain, variable] draws array.", call. = FALSE)
  }
  n_draws <- as.integer(d[1L])
  n_chains <- as.integer(d[2L])
  all_fnames <- dimnames(arr)[[3L]]
  if (is.null(all_fnames)) {
    all_fnames <- paste0("theta[", seq_len(d[3L]), "]")
  }

  keep_idx <- .filter_excluded_params(all_fnames, exclude = exclude)
  if (length(keep_idx) == 0L) {
    stop("All parameters were excluded; cannot construct stanfit.", call. = FALSE)
  }
  arr <- arr[, , keep_idx, drop = FALSE]
  parsed <- .parse_stan_par_dims(all_fnames[keep_idx])
  fnames_oi <- parsed$fnames
  model_pars <- parsed$model_pars
  par_dims <- parsed$par_dims

  thin_val <- as.integer(thin %||% diagnostics$thin %||% 1L)
  if (is.na(thin_val) || thin_val < 1L) thin_val <- 1L
  warmup_val <- as.integer(warmup %||% 0L)
  if (is.na(warmup_val) || warmup_val < 0L) warmup_val <- 0L
  iter_val <- as.integer(iter %||% (warmup_val + n_draws * thin_val))
  if (is.na(iter_val) || iter_val < n_draws) iter_val <- warmup_val + n_draws * thin_val

  warmup_sec <- as.numeric(diagnostics$warmup_seconds %||% 0)
  total_sec <- as.numeric(diagnostics$total_seconds %||% warmup_sec)
  sampling_sec <- if (!is.null(diagnostics$sampling_seconds)) {
    as.numeric(diagnostics$sampling_seconds)
  } else {
    max(0, total_sec - warmup_sec)
  }
  step_size <- as.numeric(diagnostics$step_size %||% NA_real_)
  if (!is.finite(step_size) || step_size <= 0) step_size <- NA_real_
  n_div_total <- as.integer(diagnostics$n_divergent %||% 0L)
  if (is.na(n_div_total) || n_div_total < 0L) n_div_total <- 0L

  if (!isTRUE(empty) && n_div_total > 0L) {
    warning(
      "There were ", n_div_total,
      " divergent transitions during Numenomics Cascade sampling. ",
      "Inspect attr(fit, \"numenomics_diagnostics\") for full Cascade diagnostics.",
      call. = FALSE
    )
  }

  kernel_name <- as.character(diagnostics$kernel %||% "Cascade")[1L]
  time_info <- paste0(
    c("#  Elapsed Time: ", "#                ", "#                ", "# "),
    c(warmup_sec, sampling_sec, total_sec, ""),
    c(" seconds (Warm-up)", " seconds (Sampling)", " seconds (Total)", "")
  )

  stan_args <- vector("list", n_chains)
  samples <- vector("list", n_chains)

  for (c_idx in seq_len(n_chains)) {
    chain_args <- list(
      chain_id = c_idx,
      iter = iter_val,
      thin = thin_val,
      seed = as.character(seed),
      warmup = warmup_val,
      init = "random",
      algorithm = kernel_name,
      save_warmup = FALSE,
      method = "sampling",
      stepsize = step_size,
      control = list(),
      has_time = TRUE,
      time_info = time_info
    )
    stan_args[[c_idx]] <- chain_args

    chain_list <- vector("list", length(fnames_oi))
    names(chain_list) <- fnames_oi
    for (p_idx in seq_along(fnames_oi)) {
      chain_list[[p_idx]] <- as.numeric(arr[, c_idx, p_idx])
    }

    # Cascade does not fabricate HMC-only per-draw diagnostics (accept_stat__,
    # treedepth__, n_leapfrog__, energy__, per-draw divergent__). Leave sampler_params
    # empty and expose full Cascade diagnostics on attr(out, "numenomics_diagnostics").
    attr(chain_list, "sampler_params") <- list()
    attr(chain_list, "adaptation_info") <- character(0)
    attr(chain_list, "args") <- chain_args
    attr(chain_list, "elapsed_time") <- c(warmup = warmup_sec, sample = sampling_sec)
    samples[[c_idx]] <- chain_list
  }

  sim <- if (isTRUE(empty)) {
    list()
  } else {
    list(
      samples = samples,
      iter = iter_val,
      thin = thin_val,
      warmup = warmup_val,
      chains = n_chains,
      n_save = rep(n_draws, n_chains),
      warmup2 = rep(0L, n_chains),
      permutation = lapply(seq_len(n_chains), function(i) seq_len(n_draws)),
      pars_oi = model_pars,
      dims_oi = par_dims,
      fnames_oi = fnames_oi,
      n_flatnames = length(fnames_oi)
    )
  }

  list(
    model_name = as.character(model_name)[1L],
    model_pars = model_pars,
    par_dims = par_dims,
    mode = 0L,
    sim = sim,
    inits = list(),
    stan_args = stan_args,
    date = format(Sys.time(), "%a %b %d %X %Y")
  )
}

#' Instantiate an `rstan::stanfit` S4 object from prepared components
#' @keywords internal
.construct_stanfit <- function(
    draws,
    diagnostics = list(),
    model_name = "numenomics_model",
    seed = 0,
    exclude = NULL,
    iter = NULL,
    warmup = NULL,
    thin = NULL,
    empty = FALSE,
    compiled_model = NULL) {
  if (!requireNamespace("rstan", quietly = TRUE)) {
    stop(
      "Package 'rstan' is required to construct a 'stanfit' object via as_stanfit().",
      call. = FALSE
    )
  }

  comp <- .build_stanfit_components(
    draws = draws,
    diagnostics = diagnostics,
    model_name = model_name,
    seed = seed,
    exclude = exclude,
    iter = iter,
    warmup = warmup,
    thin = thin,
    empty = empty
  )

  cxxdso_class <- "cxxdso"
  attr(cxxdso_class, "package") <- "rstan"
  null_dso <- methods::new(
    cxxdso_class,
    sig = list(character(0)),
    dso_saved = FALSE,
    dso_filename = character(0),
    modulename = character(0),
    system = R.version$system,
    cxxflags = character(0),
    .CXXDSOMISC = new.env(parent = emptyenv())
  )
  null_sm <- methods::new(
    "stanmodel",
    model_name = comp$model_name,
    model_code = if (!is.null(compiled_model$model_code)) compiled_model$model_code else character(0),
    model_cpp = list(),
    dso = null_dso
  )

  out <- methods::new(
    "stanfit",
    model_name = comp$model_name,
    model_pars = comp$model_pars,
    par_dims = comp$par_dims,
    mode = comp$mode,
    sim = comp$sim,
    inits = comp$inits,
    stan_args = comp$stan_args,
    stanmodel = null_sm,
    date = comp$date,
    .MISC = new.env(parent = emptyenv())
  )

  attr(out, "numenomics_diagnostics") <- diagnostics
  if (!is.null(compiled_model)) {
    attr(out, "numenomics_model") <- compiled_model
  }
  out
}

`%||%` <- function(x, y) {
  if (is.null(x)) y else x
}
