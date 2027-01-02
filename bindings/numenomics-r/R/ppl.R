# Numenomics PPL v2 — Thin R AST-capture builder (`model({ ... })` + `export_num()`)
#
# `.num` owns the semantics: this builder captures pure R expressions via
# `substitute()` (rejecting unknown R calls with clear diagnostics; zero R
# callbacks during density evaluation) and emits canonical `.num` source text
# via `export_num(m)` whose lowered `Model` IR hash is byte-identical to `.num`
# and Python.

#' Define a declarative Numenomics probabilistic model in R
#'
#' Captures the model block AST without executing host-language callbacks and
#' returns a `numenomics_model` object supporting `export_num()`.
#'
#' @param expr Braced model body `{ ... }`.
#' @param name Model name in canonical `.num` output (`model` is a reserved word in `.num`).
#' @param module Optional dotted module name (e.g. `"demo.schools"`).
#' @return An object of class `"numenomics_model"`.
#' @export
model <- function(expr, name = "m", module = NULL) {
  body_call <- substitute(expr)
  stmts <- if (is.call(body_call) && identical(body_call[[1L]], as.name("{"))) {
    as.list(body_call)[-1L]
  } else {
    list(body_call)
  }

  state <- new.env(parent = emptyenv())
  state$dims <- list()
  state$dim_names <- character()
  state$params <- list()
  state$body <- list()

  for (st in stmts) {
    if (is.call(st) && (as.character(st[[1L]]) %in% c("<-", "=")) &&
        is.name(st[[2L]]) && is.call(st[[3L]]) &&
        (as.character(st[[3L]][[1L]]) %in% c("dim_set", "dim_seq", "dim_nested"))) {
      state$dim_names <- unique(c(state$dim_names, as.character(st[[2L]])))
    }
  }

  for (st in stmts) {
    .num_capture_top_stmt(st, state)
  }

  structure(
    list(
      name = name,
      module = module,
      dims = state$dims,
      params = state$params,
      body = state$body
    ),
    class = "numenomics_model"
  )
}

#' Eject a `numenomics_model` to canonical `.num` source text
#'
#' @param m A `numenomics_model` created by [model()].
#' @return A length-1 character string containing canonical `.num` code.
#' @export
export_num <- function(m) {
  if (!inherits(m, "numenomics_model")) {
    stop("export_num() expects a `numenomics_model` object", call. = FALSE)
  }
  lines <- character()
  if (!is.null(m$module) && nzchar(m$module)) {
    lines <- c(lines, paste0("module ", m$module), "")
  }

  dim_strs <- vapply(m$dims, .num_fmt_dim, character(1L))
  dim_part <- if (length(dim_strs) > 0L) {
    paste0("[", paste(dim_strs, collapse = ", "), "]")
  } else {
    ""
  }

  param_strs <- vapply(m$params, function(p) paste0(p$name, ": ", p$ty), character(1L))
  if (length(param_strs) > 2L) {
    header <- c(
      paste0("model ", m$name, dim_part, "("),
      paste0("    ", param_strs, ifelse(seq_along(param_strs) < length(param_strs), ",", "")),
      ") {"
    )
  } else {
    header <- paste0("model ", m$name, dim_part, "(", paste(param_strs, collapse = ", "), ") {")
  }

  body_lines <- unlist(lapply(m$body, .num_fmt_stmt, indent = 1L), use.names = FALSE)
  paste0(paste(c(lines, header, body_lines, "}"), collapse = "\n"), "\n")
}

.num_fmt_dim <- function(d) {
  base <- switch(
    d$kind,
    set = d$name,
    seq = paste0("seq ", d$name),
    nested = paste0(d$name, ": nested(", d$parent, ", ", d$map_var, ")"),
    stop("unknown dim kind: ", d$kind, call. = FALSE)
  )
  if (!is.null(d$size)) {
    paste0(base, " = ", d$size)
  } else {
    base
  }
}

.num_capture_top_stmt <- function(st, state) {
  if (!is.call(st)) {
    stop("unexpected literal in model body: ", deparse(st), call. = FALSE)
  }
  op <- as.character(st[[1L]])

  # Assignments: `Dim <- dim_set()`, `y[Obs] <- data(real())`, `x <- expr`
  if (op %in% c("<-", "=")) {
    lhs <- st[[2L]]
    rhs <- st[[3L]]

    # Dimension declaration: `School <- dim_set()` / `dim_seq()` / `dim_nested(P, m)`
    if (is.name(lhs) && is.call(rhs) &&
        as.character(rhs[[1L]]) %in% c("dim_set", "dim_seq", "dim_nested")) {
      dname <- as.character(lhs)
      fn <- as.character(rhs[[1L]])
      args <- as.list(rhs)[-1L]
      if (fn == "dim_set") {
        sz <- if (length(args) >= 1L) as.integer(eval(args[[1L]], baseenv())) else NULL
        state$dims[[length(state$dims) + 1L]] <- list(name = dname, kind = "set", size = sz)
      } else if (fn == "dim_seq") {
        sz <- if (length(args) >= 1L) as.integer(eval(args[[1L]], baseenv())) else NULL
        state$dims[[length(state$dims) + 1L]] <- list(name = dname, kind = "seq", size = sz)
      } else {
        parent <- as.character(args[[1L]])
        map_var <- as.character(args[[2L]])
        state$dims[[length(state$dims) + 1L]] <- list(
          name = dname, kind = "nested", parent = parent, map_var = map_var, size = NULL
        )
      }
      return(invisible(NULL))
    }

    # Data declaration: `y[Obs] <- data(real())` or `y <- data(real(), dims = Obs)`
    if (is.call(rhs) && identical(as.character(rhs[[1L]]), "data")) {
      if (is.call(lhs) && identical(as.character(lhs[[1L]]), "[")) {
        vname <- as.character(lhs[[2L]])
        dims <- vapply(as.list(lhs)[-(1:2)], as.character, character(1L))
      } else if (is.name(lhs)) {
        vname <- as.character(lhs)
        dims <- character()
      } else {
        stop("invalid data LHS: ", deparse(lhs), call. = FALSE)
      }
      dargs <- as.list(rhs)[-1L]
      base_ty <- if (length(dargs) >= 1L) .num_parse_type(dargs[[1L]]) else "real"
      if ("dims" %in% names(dargs)) {
        dim_arg <- dargs[["dims"]]
        if (is.call(dim_arg) && identical(as.character(dim_arg[[1L]]), "c")) {
          dims <- vapply(as.list(dim_arg)[-1L], as.character, character(1L))
        } else {
          dims <- as.character(dim_arg)
        }
      }
      full_ty <- if (length(dims) > 0L) {
        paste0(base_ty, "[", paste(dims, collapse = ", "), "]")
      } else {
        base_ty
      }
      state$params[[length(state$params) + 1L]] <- list(name = vname, ty = full_ty)
      return(invisible(NULL))
    }
  }

  state$body[[length(state$body) + 1L]] <- .num_capture_stmt(
    st,
    dim_names = state$dim_names,
    active_plates = character()
  )
  invisible(NULL)
}

.num_capture_stmt <- function(st, dim_names = character(), active_plates = character()) {
  if (!is.call(st)) {
    stop("unexpected expression in model body: ", deparse(st), call. = FALSE)
  }
  op <- as.character(st[[1L]])

  # `for (g in School) { ... }` -> `plate g in School { ... }`
  if (op == "for") {
    var <- as.character(st[[2L]])
    dim <- as.character(st[[3L]])
    body_expr <- st[[4L]]
    inner <- if (is.call(body_expr) && identical(body_expr[[1L]], as.name("{"))) {
      as.list(body_expr)[-1L]
    } else {
      list(body_expr)
    }
    return(list(
      kind = "plate",
      var = var,
      dim = dim,
      body = lapply(inner, .num_capture_stmt, dim_names = dim_names, active_plates = c(active_plates, var))
    ))
  }

  # `plate(g, School, { ... })` or `plate(g %in% School, { ... })`
  if (op == "plate") {
    if (length(st) == 3L && is.call(st[[2L]]) && identical(as.character(st[[2L]][[1L]]), "%in%")) {
      var <- as.character(st[[2L]][[2L]])
      dim <- as.character(st[[2L]][[3L]])
      body_expr <- st[[3L]]
    } else if (length(st) == 4L) {
      var <- as.character(st[[2L]])
      dim <- as.character(st[[3L]])
      body_expr <- st[[4L]]
    } else {
      stop("plate() expects plate(var, Dim, { ... }) or plate(var %in% Dim, { ... })", call. = FALSE)
    }
    inner <- if (is.call(body_expr) && identical(body_expr[[1L]], as.name("{"))) {
      as.list(body_expr)[-1L]
    } else {
      list(body_expr)
    }
    return(list(
      kind = "plate",
      var = var,
      dim = dim,
      body = lapply(inner, .num_capture_stmt, dim_names = dim_names, active_plates = c(active_plates, var))
    ))
  }

  # `observe(y[i] ~ normal(...))`
  if (op == "observe") {
    fml <- st[[2L]]
    if (!is.call(fml) || !identical(as.character(fml[[1L]]), "~")) {
      stop("observe() expects a `lhs ~ dist(...)` formula", call. = FALSE)
    }
    return(list(
      kind = "observe",
      value = .num_fmt_expr(fml[[2L]]),
      dist = .num_fmt_expr(fml[[3L]])
    ))
  }

  # `emit(school_mean = alpha)`
  if (op == "emit") {
    args <- as.list(st)[-1L]
    nms <- names(args)
    if (length(args) != 1L || is.null(nms) || !nzchar(nms[[1L]])) {
      stop("emit() expects a single named argument: emit(name = expr)", call. = FALSE)
    }
    return(list(kind = "emit", name = nms[[1L]], value = .num_fmt_expr(args[[1L]])))
  }

  # `return(expr)`
  if (op == "return") {
    return(list(kind = "return", value = .num_fmt_expr(st[[2L]])))
  }

  # Latent sample `x ~ dist(...)`, `x ~ dist(...) | positive()`, `x:positive() ~ dist(...)`,
  # and unplated array declarations `w1[In, H] ~ normal(0, 1)` -> `w1: real[In, H] ~ normal(0, 1)`.
  if (op == "~") {
    lhs <- st[[2L]]
    rhs <- st[[3L]]
    support_ty <- NULL

    if (is.call(rhs) && identical(as.character(rhs[[1L]]), "|")) {
      support_ty <- .num_parse_type(rhs[[3L]])
      rhs <- rhs[[2L]]
    }
    if (is.call(lhs) && identical(as.character(lhs[[1L]]), ":")) {
      support_ty <- .num_parse_type(lhs[[3L]])
      lhs <- lhs[[2L]]
    }

    target_str <- NULL
    if (is.call(lhs) && identical(as.character(lhs[[1L]]), "[")) {
      base_expr <- lhs[[2L]]
      idx_exprs <- as.list(lhs)[-(1:2)]
      is_plate <- vapply(
        idx_exprs,
        function(e) is.name(e) && (as.character(e) %in% active_plates),
        logical(1L)
      )
      is_dim <- vapply(
        idx_exprs,
        function(e) is.name(e) && (as.character(e) %in% dim_names) && !(as.character(e) %in% active_plates),
        logical(1L)
      )
      if (any(is_dim) && all(is_plate | is_dim)) {
        if (any(is_plate) && max(which(is_plate)) > min(which(is_dim))) {
          stop(
            "active plate indices must precede unplated dimension names in `",
            deparse(lhs),
            "`",
            call. = FALSE
          )
        }
        plate_idxs <- idx_exprs[is_plate]
        unplated_dims <- vapply(idx_exprs[is_dim], as.character, character(1L))
        base_str <- .num_fmt_expr(base_expr)
        target_str <- if (length(plate_idxs) == 0L) {
          base_str
        } else {
          paste0(base_str, "[", paste(vapply(plate_idxs, .num_fmt_expr, character(1L)), collapse = ", "), "]")
        }
        base_ty <- if (is.null(support_ty)) "real" else support_ty
        support_ty <- paste0(base_ty, "[", paste(unplated_dims, collapse = ", "), "]")
      }
    }

    if (is.null(target_str)) {
      target_str <- .num_fmt_expr(lhs)
    }

    return(list(
      kind = "sample",
      target = target_str,
      ty = support_ty,
      dist = .num_fmt_expr(rhs)
    ))
  }

  # Deterministic binding `x <- expr` or `x = expr`
  if (op %in% c("<-", "=")) {
    if (!is.name(st[[2L]])) {
      stop("deterministic assignment LHS must be an identifier: ", deparse(st[[2L]]), call. = FALSE)
    }
    return(list(
      kind = "bind",
      name = as.character(st[[2L]]),
      value = .num_fmt_expr(st[[3L]])
    ))
  }

  stop("unsupported R statement in model(): ", deparse(st), call. = FALSE)
}

.num_parse_dim_name <- function(arg) {
  if (is.name(arg)) {
    return(as.character(arg))
  }
  stop("expected dimension name in type specifier, got: ", deparse(arg), call. = FALSE)
}

.num_parse_type <- function(expr) {
  if (is.name(expr)) {
    return(as.character(expr))
  }
  if (!is.call(expr)) {
    stop("invalid type specifier: ", deparse(expr), call. = FALSE)
  }
  fn <- as.character(expr[[1L]])
  args <- as.list(expr)[-1L]
  if (fn == "[") {
    if (length(args) < 2L) {
      stop("invalid indexed type specifier: ", deparse(expr), call. = FALSE)
    }
    base <- .num_parse_type(args[[1L]])
    dims <- vapply(args[-1L], .num_parse_dim_name, character(1L))
    return(paste0(base, "[", paste(dims, collapse = ", "), "]"))
  }
  if (fn %in% c("real", "positive", "unit", "int", "bool")) {
    if (length(args) == 0L) {
      return(fn)
    }
    dims <- vapply(args, .num_parse_dim_name, character(1L))
    return(paste0(fn, "[", paste(dims, collapse = ", "), "]"))
  }
  if (fn %in% c("ordered", "simplex", "zero_sum", "chol_corr", "spd", "unit_vector", "finite", "index")) {
    if (length(args) != 1L) {
      stop("type `", fn, "` expects exactly 1 dimension argument", call. = FALSE)
    }
    return(paste0(fn, "[", .num_parse_dim_name(args[[1L]]), "]"))
  }
  switch(
    fn,
    lower = {
      if (length(args) != 1L) stop("type `lower` expects 1 argument", call. = FALSE)
      paste0("lower(", .num_fmt_expr(args[[1L]]), ")")
    },
    upper = {
      if (length(args) != 1L) stop("type `upper` expects 1 argument", call. = FALSE)
      paste0("upper(", .num_fmt_expr(args[[1L]]), ")")
    },
    interval = {
      if (length(args) != 2L) stop("type `interval` expects 2 arguments", call. = FALSE)
      paste0("interval(", .num_fmt_expr(args[[1L]]), ", ", .num_fmt_expr(args[[2L]]), ")")
    },
    stop("unknown type/support constructor: ", fn, call. = FALSE)
  )
}

.num_fmt_expr <- function(expr) {
  if (is.name(expr)) {
    return(as.character(expr))
  }
  if (is.logical(expr) && length(expr) == 1L) {
    return(if (expr) "true" else "false")
  }
  if (is.integer(expr) && length(expr) == 1L) {
    return(as.character(expr))
  }
  if (is.numeric(expr) && length(expr) == 1L) {
    if (is.finite(expr) && expr == floor(expr) && abs(expr) < 1e15) {
      return(sprintf("%.0f", expr))
    }
    return(format(expr, scientific = FALSE, digits = 15L))
  }
  if (!is.call(expr)) {
    stop("unsupported R literal in model expression: ", deparse(expr), call. = FALSE)
  }
  op <- as.character(expr[[1L]])
  args <- as.list(expr)[-1L]

  if (op == "(") {
    return(paste0("(", .num_fmt_expr(args[[1L]]), ")"))
  }
  if (op == "[") {
    base <- .num_fmt_expr(args[[1L]])
    idxs <- vapply(args[-1L], .num_fmt_expr, character(1L))
    return(paste0(base, "[", paste(idxs, collapse = ", "), "]"))
  }
  if (op == "-" && length(args) == 1L) {
    return(paste0("-", .num_fmt_expr(args[[1L]])))
  }
  if (op == "!" && length(args) == 1L) {
    # `!` binds more tightly than any binary operator in `.num`, but more loosely than `==` in R.
    inner <- .num_fmt_expr(args[[1L]])
    is_binary <- is.call(args[[1L]]) && length(args[[1L]]) == 3L &&
      !grepl("^[[:alpha:](\\[]", as.character(args[[1L]][[1L]])[[1L]])
    return(if (is_binary) paste0("!(", inner, ")") else paste0("!", inner))
  }
  if (op == "%*%") {
    return(paste0(.num_fmt_expr(args[[1L]]), " @ ", .num_fmt_expr(args[[2L]])))
  }
  if (op %in% c("+", "-", "*", "/", "^", "==", "!=", "<", "<=", ">", ">=", "&&", "||")) {
    return(paste0(.num_fmt_expr(args[[1L]]), " ", op, " ", .num_fmt_expr(args[[2L]])))
  }

  # Function / distribution / kernel call
  allowed <- c(
    "normal", "half_normal", "student_t", "half_student_t", "cauchy", "half_cauchy",
    "exponential", "gamma", "inv_gamma", "beta", "uniform", "log_normal",
    "bernoulli", "bernoulli_logit", "binomial", "binomial_logit", "poisson",
    "poisson_log", "categorical", "categorical_logit", "dirichlet",
    "mv_normal", "mv_normal_chol", "mv_normal_prec", "lkj_corr_chol",
    "exp", "log", "log1p", "sqrt", "abs", "tanh", "sigmoid", "inv_logit",
    "softplus", "logit", "sin", "cos", "square", "inv", "relu", "select",
    "sum", "prod", "log_sum_exp", "mean", "max", "min", "dot", "expand",
    "zeros", "ones", "rbf", "matern32", "matern52", "linear_kernel", "diag", "dense"
  )
  if (!(op %in% allowed)) {
    stop("unknown R function in model(): `", op, "` (no host callbacks allowed)", call. = FALSE)
  }
  arg_strs <- vapply(args, .num_fmt_expr, character(1L))
  paste0(op, "(", paste(arg_strs, collapse = ", "), ")")
}

.num_fmt_stmt <- function(st, indent) {
  pad <- paste(rep("    ", indent), collapse = "")
  switch(
    st$kind,
    sample = {
      ty_part <- if (!is.null(st$ty)) paste0(": ", st$ty) else ""
      paste0(pad, st$target, ty_part, " ~ ", st$dist)
    },
    observe = paste0(pad, "observe ", st$value, " ~ ", st$dist),
    bind = paste0(pad, st$name, " = ", st$value),
    emit = paste0(pad, "emit ", st$name, " = ", st$value),
    `return` = paste0(pad, "return ", st$value),
    plate = {
      inner <- unlist(lapply(st$body, .num_fmt_stmt, indent = indent + 1L), use.names = FALSE)
      c(paste0(pad, "plate ", st$var, " in ", st$dim, " {"), inner, paste0(pad, "}"))
    },
    stop("unknown stmt kind: ", st$kind, call. = FALSE)
  )
}

# ---------------------------------------------------------------------------
# End-to-end PPL v2 workflow helpers (native extendr + CLI fallback)
# ---------------------------------------------------------------------------

.num_as_source <- function(x) {
  if (inherits(x, "numenomics_model")) {
    return(export_num(x))
  }
  if (is.list(x) && is.character(x$num_source) && length(x$num_source) == 1L && nzchar(x$num_source)) {
    return(x$num_source)
  }
  if (is.character(x) && length(x) == 1L && nzchar(x)) {
    return(x)
  }
  stop(
    "expected a `numenomics_model`, an `import_stan()`/`brms_to_num()` result, or a length-1 `.num` character string",
    call. = FALSE
  )
}

.num_infer_model_name <- function(x, model = NULL) {
  if (!is.null(model)) {
    return(as.character(model)[[1L]])
  }
  if (inherits(x, "numenomics_model") && is.character(x$name) && length(x$name) == 1L) {
    return(x$name)
  }
  if (is.list(x) && is.character(x$model_name) && length(x$model_name) == 1L && nzchar(x$model_name)) {
    return(x$model_name)
  }
  NULL
}

.num_unwrap_native <- function(res) {
  if (inherits(res, "extendr_error")) {
    msg <- res$value
    if (!is.character(msg) || length(msg) == 0L || !nzchar(msg[[1L]])) {
      msg <- conditionMessage(res)
    }
    stop(paste(msg, collapse = "\n"), call. = FALSE)
  }
  res
}

.num_native_fn <- function(name) {
  ns <- tryCatch(asNamespace("numenomics"), error = function(e) NULL)
  fn <- if (!is.null(ns) && exists(name, envir = ns, inherits = FALSE, mode = "function")) {
    get(name, envir = ns, inherits = FALSE)
  } else if (exists(name, envir = globalenv(), inherits = FALSE, mode = "function")) {
    get(name, envir = globalenv(), inherits = FALSE)
  } else {
    NULL
  }
  if (is.null(fn)) {
    return(NULL)
  }
  function(...) .num_unwrap_native(fn(...))
}

.num_find_cli <- function() {
  found <- Sys.which("numenomics")
  if (nzchar(found)) {
    return(unname(found))
  }
  candidates <- c(
    file.path("target", "release", "numenomics"),
    file.path("target", "release-fast", "numenomics"),
    file.path("target", "debug", "numenomics"),
    file.path("..", "..", "target", "release", "numenomics"),
    file.path("..", "..", "target", "release-fast", "numenomics"),
    file.path("..", "..", "target", "debug", "numenomics")
  )
  for (cand in candidates) {
    if (file.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }
  stop(
    "neither native extendr PPL functions nor the `numenomics` CLI binary were found",
    call. = FALSE
  )
}

.num_run_cli <- function(args, allow_nonzero_json = FALSE) {
  cli <- .num_find_cli()
  err_file <- tempfile(fileext = ".err")
  on.exit(unlink(err_file), add = TRUE)
  out <- suppressWarnings(system2(cli, args = shQuote(args), stdout = TRUE, stderr = err_file))
  status <- attr(out, "status")
  if (is.null(status)) status <- 0L
  out_text <- paste(out, collapse = "\n")
  err_text <- if (file.exists(err_file)) {
    paste(readLines(err_file, warn = FALSE), collapse = "\n")
  } else {
    ""
  }
  if (status != 0L) {
    if (isTRUE(allow_nonzero_json) && grepl("^\\s*\\{", err_text)) {
      return(err_text)
    }
    detail <- if (nzchar(err_text)) err_text else out_text
    stop("numenomics CLI failed (", status, "): ", detail, call. = FALSE)
  }
  out_text
}

# `as.character(1e5)` is "1e+05", which the CLI does not accept as an integer.
.num_fmt_seed <- function(seed) {
  format(as.numeric(seed)[[1L]], scientific = FALSE, digits = 20L, trim = TRUE)
}

.num_to_json <- function(x) {
  jsonlite::toJSON(x, auto_unbox = TRUE, digits = NA, null = "null", matrix = "rowmajor")
}

# Data, `dims` and bounds are JSON objects for both backends, also when they are empty.
# `.num_to_json(list())` alone gives `[]`, which is right for an empty array such as `y = list()`.
.num_data_to_json <- function(data) {
  empty_object <- structure(list(), names = character())
  if (length(data) == 0L) {
    data <- empty_object
  } else if (is.list(data) && is.list(data$dims) && length(data$dims) == 0L) {
    data$dims <- empty_object
  }
  as.character(.num_to_json(data))
}

.num_from_json <- function(text) {
  jsonlite::fromJSON(text, simplifyVector = TRUE)
}

.num_wrap_numfit <- function(raw_json) {
  parsed <- .num_from_json(raw_json)
  if (!identical(parsed$schema_version, "numfit/v1")) {
    stop(
      "unsupported NumFit schema_version: ",
      deparse(parsed$schema_version),
      " (expected \"numfit/v1\")",
      call. = FALSE
    )
  }
  parsed$raw_json <- as.character(raw_json)[[1L]]
  structure(parsed, class = "numfit")
}

.num_import_evidence <- function(x) {
  if (is.list(x) && !inherits(x, "numenomics_model") &&
      is.character(x$evidence) && length(x$evidence) == 1L && nzchar(x$evidence)) {
    x$evidence
  } else {
    NULL
  }
}

.num_attach_import_evidence <- function(x, res) {
  ev <- .num_import_evidence(x)
  if (is.null(ev) || !is.list(res)) {
    return(res)
  }
  if (is.null(res$evidence)) {
    res$evidence <- ev
  }
  if (is.list(res$receipt)) {
    entry <- data.frame(
      key = paste0(if (!is.null(res$model)) res$model else "model", ":stan-import"),
      by = ev,
      reason = "translated from Stan source via import_stan()/brms_to_num()",
      stringsAsFactors = FALSE
    )
    if (is.null(res$receipt$assumed) || length(res$receipt$assumed) == 0L) {
      res$receipt$assumed <- entry
    } else if (is.data.frame(res$receipt$assumed)) {
      if (!(ev %in% res$receipt$assumed$by)) {
        res$receipt$assumed <- rbind(res$receipt$assumed, entry)
      }
    } else if (is.list(res$receipt$assumed)) {
      res$receipt$assumed[[length(res$receipt$assumed) + 1L]] <- as.list(entry)
    }
  }
  res
}

#' Check and validate a Numenomics model
#'
#' @param x A `numenomics_model`, a result from [import_stan()] / [brms_to_num()],
#'   or a `.num` character string.
#' @param model Optional entry model name.
#' @return Parsed JSON metadata/diagnostics list.
#' @export
check_num <- function(x, model = NULL) {
  src <- .num_as_source(x)
  mname <- .num_infer_model_name(x, model)
  fn <- .num_native_fn("numenomics_ppl_check")
  res <- if (!is.null(fn)) {
    .num_from_json(fn(src, mname))
  } else {
    tf <- tempfile(fileext = ".num")
    on.exit(unlink(tf), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    args <- c("check", tf, "--json")
    if (!is.null(mname)) args <- c(args, "--model", mname)
    .num_from_json(.num_run_cli(args, allow_nonzero_json = TRUE))
  }
  .num_attach_import_evidence(x, res)
}

#' Canonically format a Numenomics model
#'
#' @param x A `numenomics_model` or a `.num` character string.
#' @return Length-1 character string containing canonically formatted `.num` source.
#' @export
format_num <- function(x) {
  src <- .num_as_source(x)
  fn <- .num_native_fn("numenomics_ppl_format")
  if (!is.null(fn)) {
    return(fn(src))
  }
  tf <- tempfile(fileext = ".num")
  on.exit(unlink(tf), add = TRUE)
  writeLines(src, tf, useBytes = TRUE)
  .num_run_cli(c("fmt", tf))
}

.num_attach_tabular_encodings <- function(fit, resolved) {
  has_grp <- !is.null(resolved$group_encodings) && length(resolved$group_encodings) > 0L
  has_dim <- !is.null(resolved$dim_encodings) && length(resolved$dim_encodings) > 0L
  if (has_grp) {
    fit$group_encodings <- lapply(resolved$group_encodings, as.character)
  }
  if (has_dim) {
    fit$dim_encodings <- lapply(resolved$dim_encodings, as.character)
  }
  if ((has_grp || has_dim) && !is.null(fit$raw_json) && nzchar(fit$raw_json)) {
    doc <- jsonlite::fromJSON(fit$raw_json, simplifyVector = FALSE)
    if (has_grp) {
      doc$group_encodings <- lapply(fit$group_encodings, as.list)
    }
    if (has_dim) {
      doc$dim_encodings <- lapply(fit$dim_encodings, as.list)
    }
    fit$raw_json <- as.character(.num_to_json(doc))
  }
  fit
}

#' Explain compiler rewrites and dimension reductions for a `.num` model
#'
#' @param x A `numenomics_model` or a `.num` character string.
#' @param data Optional named list of data/dimension bindings, or a `data.frame`/`tibble`.
#' @param model Optional entry model name.
#' @param optimize Optimization pass level (`0L..7L`, default `6L`).
#' @return Parsed JSON explain report list.
#' @export
explain_num <- function(x, data = NULL, model = NULL, optimize = 6L) {
  src <- .num_as_source(x)
  mname <- .num_infer_model_name(x, model)
  resolved <- .num_resolve_data_for_model(data, x, model_name = mname)
  data_json <- resolved$data_json
  fn <- .num_native_fn("numenomics_ppl_explain")
  res <- if (!is.null(fn)) {
    .num_from_json(fn(src, data_json, mname, as.integer(optimize)))
  } else {
    tf <- tempfile(fileext = ".num")
    on.exit(unlink(tf), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    args <- c("explain", tf, "--optimize", as.character(as.integer(optimize)), "--json")
    if (!is.null(mname)) args <- c(args, "--model", mname)
    if (!is.null(data)) {
      df <- tempfile(fileext = ".json")
      on.exit(unlink(df), add = TRUE)
      writeLines(data_json, df, useBytes = TRUE)
      args <- c(args, "--data", df)
    }
    .num_from_json(.num_run_cli(args))
  }
  .num_attach_import_evidence(x, res)
}

#' Sample or approximate a `.num` model and return a persisted `numfit` object
#'
#' Defaults to the full two-layer **Cascade** engine (`mode = "cascade"`), with
#' opt-in support for `"nuts"`, `"pathfinder"`, `"laplace"`, and `"optimize"`.
#'
#' @param x A `numenomics_model` or a `.num` character string.
#' @param data Named list of bound data and dimension sizes, or a `data.frame`/`tibble`.
#' @param model Optional entry model name.
#' @param chains Number of Markov chains (default `4L`).
#' @param warmup Warmup iterations per chain (default `200L`).
#' @param draws Post-warmup draws per chain (default `200L`).
#' @param seed Deterministic root PRNG seed (default `42`).
#' @param mode Inference mode: `"cascade"` (default), `"nuts"`, `"pathfinder"`,
#'   `"laplace"`, or `"optimize"`.
#' @param target_ess Optional target effective sample size (`>= 100`, Cascade mode only)
#'   enabling adaptive-horizon sampling.
#' @param target_ess_mode Optional `target_ess` extension mode
#'   (`"discard-and-double"`, `"independent-pilot"`, or `"bounded-geometric"`).
#' @param topology Optional execution topology preference
#'   (`"auto"`, `"single-chain"`, `"lockstep-w4"`, or `"gpu-many-chain"`).
#' @return An S3 object of class `"numfit"` (`schema_version = "numfit/v1"`).
#' @export
sample_num <- function(
    x,
    data,
    model = NULL,
    chains = 4L,
    warmup = 200L,
    draws = 200L,
    seed = 42,
    mode = "cascade",
    target_ess = NULL,
    target_ess_mode = NULL,
    topology = NULL) {
  mode_str <- tolower(trimws(as.character(mode)[[1L]]))
  if (!(mode_str %in% c("cascade", "nuts", "pathfinder", "laplace", "optimize", "map"))) {
    stop(
      "invalid inference mode `", mode,
      "` (expected \"cascade\", \"nuts\", \"pathfinder\", \"laplace\", or \"optimize\")",
      call. = FALSE
    )
  }
  has_te_opts <- !is.null(target_ess) || !is.null(target_ess_mode) || !is.null(topology)
  native_mode_arg <- if (has_te_opts) {
    opts <- list(mode = mode_str)
    if (!is.null(target_ess)) {
      te_num <- suppressWarnings(as.numeric(target_ess)[[1L]])
      if (is.na(te_num) || !is.finite(te_num) || te_num < 0 || te_num != floor(te_num)) {
        stop("`target_ess` must be a finite non-negative integer", call. = FALSE)
      }
      opts$target_ess <- as.integer(te_num)
    }
    if (!is.null(target_ess_mode)) {
      opts$target_ess_mode <- as.character(target_ess_mode)[[1L]]
    }
    if (!is.null(topology)) {
      opts$topology <- as.character(topology)[[1L]]
    }
    as.character(.num_to_json(opts))
  } else {
    mode_str
  }
  src <- .num_as_source(x)
  mname <- .num_infer_model_name(x, model)
  resolved <- .num_resolve_data_for_model(data, x, model_name = mname)
  data_json <- resolved$data_json
  fn_mode <- .num_native_fn("numenomics_ppl_sample_with_mode")
  fn <- .num_native_fn("numenomics_ppl_sample")
  fit <- if (!is.null(fn_mode)) {
    raw_json <- fn_mode(
      src,
      data_json,
      mname,
      native_mode_arg,
      as.integer(chains),
      as.integer(warmup),
      as.integer(draws),
      as.numeric(seed)
    )
    .num_wrap_numfit(raw_json)
  } else if (!is.null(fn) && identical(mode_str, "cascade") && !has_te_opts) {
    raw_json <- fn(
      src,
      data_json,
      mname,
      as.integer(chains),
      as.integer(warmup),
      as.integer(draws),
      as.numeric(seed)
    )
    .num_wrap_numfit(raw_json)
  } else {
    tf <- tempfile(fileext = ".num")
    df <- tempfile(fileext = ".json")
    ff <- tempfile(fileext = ".numfit")
    on.exit(unlink(c(tf, df, ff)), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    writeLines(data_json, df, useBytes = TRUE)
    args <- c(
      "sample", tf,
      "--data", df,
      "--mode", mode_str,
      "--chains", as.character(as.integer(chains)),
      "--warmup", as.character(as.integer(warmup)),
      "--draws", as.character(as.integer(draws)),
      "--seed", .num_fmt_seed(seed),
      "--save-fit", ff
    )
    if (!is.null(target_ess)) {
      args <- c(args, "--target-ess", as.character(as.integer(target_ess)[[1L]]))
    }
    if (!is.null(target_ess_mode)) {
      args <- c(args, "--target-ess-mode", as.character(target_ess_mode)[[1L]])
    }
    if (!is.null(topology)) {
      args <- c(args, "--topology", as.character(topology)[[1L]])
    }
    if (!is.null(mname)) args <- c(args, "--model", mname)
    .num_run_cli(args)
    load_numfit(ff)
  }
  fit <- .num_attach_tabular_encodings(fit, resolved)
  .num_attach_import_evidence(x, fit)
}

#' Compute an L-BFGS MAP or constrained penalized-MLE point estimate for a `.num` model
#'
#' @param x A `numenomics_model` or a `.num` character string.
#' @param data Named list of bound data and dimension sizes, or a `data.frame`/`tibble`.
#' @param model Optional entry model name.
#' @param jacobian Logical; `TRUE` (default) includes the Pass 6 support Jacobian
#'   (unconstrained MAP mode), `FALSE` computes the constrained penalized MLE.
#' @param max_iters Maximum L-BFGS iterations (default `500L`).
#' @param grad_tol Euclidean gradient convergence tolerance (default `1e-8`).
#' @param seed Deterministic root PRNG seed (default `42`).
#' @return Parsed `OptimizeResult` list with `params`, `emits`, `values`,
#'   `log_density`, `grad_norm`, `converged`, `n_evals`, and `wall_ms`.
#' @export
optimize_num <- function(
    x,
    data,
    model = NULL,
    jacobian = TRUE,
    max_iters = 500L,
    grad_tol = 1e-8,
    seed = 42) {
  src <- .num_as_source(x)
  mname <- .num_infer_model_name(x, model)
  resolved <- .num_resolve_data_for_model(data, x, model_name = mname)
  data_json <- resolved$data_json
  fn <- .num_native_fn("numenomics_ppl_optimize")
  res <- if (!is.null(fn)) {
    .num_from_json(fn(
      src,
      data_json,
      mname,
      isTRUE(jacobian),
      as.integer(max_iters),
      as.numeric(grad_tol),
      as.numeric(seed)
    ))
  } else {
    tf <- tempfile(fileext = ".num")
    df <- tempfile(fileext = ".json")
    on.exit(unlink(c(tf, df)), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    writeLines(data_json, df, useBytes = TRUE)
    args <- c(
      "optimize", tf,
      "--data", df,
      if (isTRUE(jacobian)) "--jacobian" else "--no-jacobian",
      "--max-iters", as.character(as.integer(max_iters)),
      "--grad-tol", format(as.numeric(grad_tol), scientific = TRUE),
      "--seed", .num_fmt_seed(seed),
      "--json"
    )
    if (!is.null(mname)) args <- c(args, "--model", mname)
    .num_from_json(.num_run_cli(args))
  }
  .num_attach_import_evidence(x, res)
}

#' Compute a Laplace Gaussian approximation at the MAP mode for a `.num` model
#'
#' Unconditionally includes the Pass 6 support bijector log-Jacobian so draws
#' transform back to the true constrained posterior measure.
#'
#' @param x A `numenomics_model` or a `.num` character string.
#' @param data Named list of bound data and dimension sizes, or a `data.frame`/`tibble`.
#' @param model Optional entry model name.
#' @param draws Number of Gaussian draws (default `1000L`).
#' @param max_iters Maximum L-BFGS iterations for mode finding (default `500L`).
#' @param grad_tol Euclidean gradient convergence tolerance (default `1e-8`).
#' @param seed Deterministic root PRNG seed (default `42`).
#' @return An S3 object of class `"numfit"` carrying `log_det_cov`,
#'   `hessian_method`, `hessian_regularized`, `laplace_log_z` (when sound),
#'   and reconstructed draws/emits.
#' @export
laplace_num <- function(
    x,
    data,
    model = NULL,
    draws = 1000L,
    max_iters = 500L,
    grad_tol = 1e-8,
    seed = 42) {
  src <- .num_as_source(x)
  mname <- .num_infer_model_name(x, model)
  resolved <- .num_resolve_data_for_model(data, x, model_name = mname)
  data_json <- resolved$data_json
  fn <- .num_native_fn("numenomics_ppl_laplace")
  fit <- if (!is.null(fn)) {
    raw_json <- fn(
      src,
      data_json,
      mname,
      as.integer(draws),
      as.integer(max_iters),
      as.numeric(grad_tol),
      as.numeric(seed)
    )
    .num_wrap_numfit(raw_json)
  } else {
    tf <- tempfile(fileext = ".num")
    df <- tempfile(fileext = ".json")
    ff <- tempfile(fileext = ".numfit")
    on.exit(unlink(c(tf, df, ff)), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    writeLines(data_json, df, useBytes = TRUE)
    args <- c(
      "laplace", tf,
      "--data", df,
      "--draws", as.character(as.integer(draws)),
      "--max-iters", as.character(as.integer(max_iters)),
      "--grad-tol", format(as.numeric(grad_tol), scientific = TRUE),
      "--seed", .num_fmt_seed(seed),
      "--save-fit", ff
    )
    if (!is.null(mname)) args <- c(args, "--model", mname)
    .num_run_cli(args)
    load_numfit(ff)
  }
  fit <- .num_attach_tabular_encodings(fit, resolved)
  .num_attach_import_evidence(x, fit)
}

#' Run multi-path Pathfinder with PSIS importance resampling for a `.num` model
#'
#' @param x A `numenomics_model` or a `.num` character string.
#' @param data Named list of bound data and dimension sizes, or a `data.frame`/`tibble`.
#' @param model Optional entry model name.
#' @param paths Number of independent Pathfinder optimization paths (default `4L`).
#' @param draws Number of PSIS-resampled posterior draws (default `1000L`).
#' @param draws_per_path Candidate draws per path before PSIS (`0L` = automatic).
#' @param max_evals_per_path Target evaluation budget per path (`0L` = automatic).
#' @param seed Deterministic root PRNG seed (default `42`).
#' @return An S3 object of class `"numfit"` carrying `pareto_k`, `elbo`,
#'   and reconstructed draws/emits.
#' @export
pathfinder_num <- function(
    x,
    data,
    model = NULL,
    paths = 4L,
    draws = 1000L,
    draws_per_path = 0L,
    max_evals_per_path = 0L,
    seed = 42) {
  src <- .num_as_source(x)
  mname <- .num_infer_model_name(x, model)
  resolved <- .num_resolve_data_for_model(data, x, model_name = mname)
  data_json <- resolved$data_json
  fn <- .num_native_fn("numenomics_ppl_pathfinder")
  fit <- if (!is.null(fn)) {
    raw_json <- fn(
      src,
      data_json,
      mname,
      as.integer(paths),
      as.integer(draws),
      as.integer(draws_per_path),
      as.integer(max_evals_per_path),
      as.numeric(seed)
    )
    .num_wrap_numfit(raw_json)
  } else {
    tf <- tempfile(fileext = ".num")
    df <- tempfile(fileext = ".json")
    ff <- tempfile(fileext = ".numfit")
    on.exit(unlink(c(tf, df, ff)), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    writeLines(data_json, df, useBytes = TRUE)
    args <- c(
      "pathfinder", tf,
      "--data", df,
      "--paths", as.character(as.integer(paths)),
      "--draws", as.character(as.integer(draws)),
      "--draws-per-path", as.character(as.integer(draws_per_path)),
      "--max-evals-per-path", as.character(as.integer(max_evals_per_path)),
      "--seed", .num_fmt_seed(seed),
      "--save-fit", ff
    )
    if (!is.null(mname)) args <- c(args, "--model", mname)
    .num_run_cli(args)
    load_numfit(ff)
  }
  fit <- .num_attach_tabular_encodings(fit, resolved)
  .num_attach_import_evidence(x, fit)
}

#' Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior & Posterior SBC)
#'
#' @param model A `numenomics_model` or a `.num` character string.
#' @param data Named list of bound data and dimension sizes, or a `data.frame`/`tibble`.
#' @param sims Number of SBC simulation replications (default `24L`).
#' @param chains Number of Markov chains per simulation (default `2L`).
#' @param warmup Warmup iterations per chain (default `80L`).
#' @param draws Post-warmup draws per chain (default `80L`).
#' @param seed Deterministic root PRNG seed (default `42`).
#' @param primed_bounds Optional named list mapping parameter name (or `name[k]`)
#'   to a length-2 numeric vector `c(lo, hi)` for Primed-Prior SBC (`2408.06504`).
#' @param mode Calibration mode: `"prior"` (default) or data-conditioned `"posterior"`.
#' @return Parsed JSON SBC report list.
#' @export
sbc_num <- function(
    model,
    data,
    sims = 24L,
    chains = 2L,
    warmup = 80L,
    draws = 80L,
    seed = 42,
    primed_bounds = NULL,
    mode = c("prior", "posterior")) {
  mode <- match.arg(mode)
  src <- .num_as_source(model)
  mname <- .num_infer_model_name(model, NULL)
  resolved <- .num_resolve_data_for_model(data, model, model_name = mname)
  data_json <- resolved$data_json
  pb_json <- if (is.null(primed_bounds)) NULL else .num_data_to_json(primed_bounds)
  fn <- .num_native_fn("numenomics_ppl_sbc")
  res <- if (!is.null(fn)) {
    .num_from_json(fn(
      src,
      data_json,
      mname,
      as.numeric(sims),
      as.numeric(chains),
      as.numeric(warmup),
      as.numeric(draws),
      as.numeric(seed),
      pb_json,
      mode
    ))
  } else {
    if (!is.null(primed_bounds) && length(primed_bounds) > 0L) {
      stop(
        "`primed_bounds` requires the compiled `numenomics` native extendr library",
        call. = FALSE
      )
    }
    tf <- tempfile(fileext = ".num")
    df <- tempfile(fileext = ".json")
    on.exit(unlink(c(tf, df)), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    writeLines(data_json, df, useBytes = TRUE)
    args <- c(
      "sbc", tf,
      "--data", df,
      "--mode", mode,
      "--sims", as.character(as.integer(sims)),
      "--chains", as.character(as.integer(chains)),
      "--warmup", as.character(as.integer(warmup)),
      "--draws", as.character(as.integer(draws)),
      "--seed", .num_fmt_seed(seed),
      "--json"
    )
    if (!is.null(mname)) args <- c(args, "--model", mname)
    .num_from_json(.num_run_cli(args, allow_nonzero_json = TRUE))
  }
  .num_attach_import_evidence(model, res)
}

#' Run data-conditioned Posterior SBC (Säilynoja et al. 2025)
#'
#' @param model A `numenomics_model` or a `.num` character string.
#' @param data Named list of observed data and dimension sizes.
#' @param sims Number of Posterior SBC simulation replications (default `24L`).
#' @param chains Number of Markov chains per simulation (default `2L`).
#' @param warmup Warmup iterations per chain (default `80L`).
#' @param draws Post-warmup draws per chain (default `80L`).
#' @param seed Deterministic root PRNG seed (default `42`).
#' @return Parsed JSON SBC report list with `mode = "posterior"`.
#' @export
posterior_sbc <- function(
    model,
    data,
    sims = 24L,
    chains = 2L,
    warmup = 80L,
    draws = 80L,
    seed = 42) {
  sbc_num(
    model = model,
    data = data,
    sims = sims,
    chains = chains,
    warmup = warmup,
    draws = draws,
    seed = seed,
    mode = "posterior"
  )
}

.num_fit_to_json <- function(fit) {
  if (!is.null(fit$raw_json) && nzchar(fit$raw_json)) {
    fit$raw_json
  } else {
    stripped <- unclass(fit)
    stripped$raw_json <- NULL
    as.character(.num_to_json(stripped))
  }
}

.num_box_loo_vectors <- function(loo) {
  if (!is.list(loo)) {
    stop("each LOO entry must be a list returned by loo_num()", call. = FALSE)
  }
  if (!is.null(loo$pointwise_elpd)) {
    loo$pointwise_elpd <- I(as.numeric(loo$pointwise_elpd))
  }
  if (!is.null(loo$pointwise_pareto_k)) {
    loo$pointwise_pareto_k <- I(as.numeric(loo$pointwise_pareto_k))
  }
  loo
}

.num_validate_no_unseen_dim_encodings <- function(train_encodings, got_encodings, op) {
  train <- if (is.null(train_encodings)) list() else train_encodings
  got <- if (is.null(got_encodings)) list() else got_encodings
  for (dname in names(got)) {
    train_lvls <- train[[dname]]
    if (is.null(train_lvls)) {
      stop(
        sprintf(
          "%s() cannot encode categorical/string group labels for index dimension `%s` without a persisted training dictionary (`dim_encodings` missing for `%s`)",
          op, dname, dname
        ),
        call. = FALSE
      )
    }
    expected <- as.character(train_lvls)
    actual <- as.character(got[[dname]])
    if (
      length(actual) > length(expected) &&
        identical(actual[seq_len(length(expected))], expected)
    ) {
      unseen <- actual[(length(expected) + 1L):length(actual)]
      stop(
        sprintf(
          "%s() rejected unseen level(s) for index dimension `%s`: %s (training levels: %s)",
          op, dname, paste(unseen, collapse = ", "), paste(expected, collapse = ", ")
        ),
        call. = FALSE
      )
    }
    if (!identical(actual, expected)) {
      stop(
        sprintf(
          "%s() group encoding mismatch for index dimension `%s` (expected %s, got %s)",
          op, dname, paste(expected, collapse = ", "), paste(actual, collapse = ", ")
        ),
        call. = FALSE
      )
    }
  }
  invisible(NULL)
}

.num_resolve_data_for_fit <- function(fit, data, op) {
  if (inherits(data, "numenomics_tabular_data")) {
    .num_validate_tabular_result_for_predict(fit, data)
    .num_validate_no_unseen_dim_encodings(fit$dim_encodings, data$dim_encodings, op)
    return(data$data_json)
  }
  if (.num_is_tabular_data(data)) {
    res <- .num_prepare_predict_tabular(fit, data)
    .num_validate_no_unseen_dim_encodings(fit$dim_encodings, res$dim_encodings, op)
    return(res$newdata_json)
  }
  .num_data_to_json(data)
}

#' Compute PSIS-LOO-CV diagnostics for a `numfit` artifact
#'
#' @param fit A `numfit` object created by [sample_num()] or [load_numfit()].
#' @param data Named list of bound data and dimension sizes.
#' @return Parsed JSON PSIS-LOO-CV report list.
#' @export
loo_num <- function(fit, data) {
  if (!inherits(fit, "numfit")) {
    stop("loo_num() expects a `numfit` object", call. = FALSE)
  }
  data_json <- .num_resolve_data_for_fit(fit, data, op = "loo_num")
  fn <- .num_native_fn("numenomics_ppl_loo")
  if (!is.null(fn)) {
    return(.num_from_json(fn(.num_fit_to_json(fit), data_json)))
  }
  ff <- tempfile(fileext = ".numfit")
  df <- tempfile(fileext = ".json")
  on.exit(unlink(c(ff, df)), add = TRUE)
  save_numfit(fit, ff)
  writeLines(data_json, df, useBytes = TRUE)
  .num_from_json(.num_run_cli(c("loo", ff, "--data", df, "--json"), allow_nonzero_json = TRUE))
}

#' Compare multiple PSIS-LOO results and compute Bayesian stacking weights
#'
#' @param named_loos Either a named list mapping model labels to `loo_num()`
#'   results, or a list of `list(name = ..., loo = ...)` entries.
#' @return Parsed JSON list containing `comparison` and `stacking_weights`.
#' @export
loo_compare_num <- function(named_loos) {
  if (!is.list(named_loos) || length(named_loos) == 0L) {
    stop("loo_compare_num() expects a non-empty list of LOO results", call. = FALSE)
  }
  fn <- .num_native_fn("numenomics_ppl_loo_compare")
  if (is.null(fn)) {
    stop(
      "loo_compare_num() requires the compiled `numenomics` native extendr library",
      call. = FALSE
    )
  }
  payload <- if (!is.null(names(named_loos)) && all(nzchar(names(named_loos)))) {
    lapply(named_loos, .num_box_loo_vectors)
  } else {
    lapply(named_loos, function(entry) {
      if (!is.list(entry) || is.null(entry$name) || is.null(entry$loo)) {
        stop(
          "unnamed entries in loo_compare_num() must be list(name = ..., loo = ...)",
          call. = FALSE
        )
      }
      list(name = as.character(entry$name)[[1L]], loo = .num_box_loo_vectors(entry$loo))
    })
  }
  .num_from_json(fn(as.character(.num_to_json(payload))))
}

#' Compute power-scaling prior sensitivity diagnostics for a `numfit` artifact
#'
#' @param fit A `numfit` object created by [sample_num()] or [load_numfit()].
#' @param data Named list of bound data and dimension sizes.
#' @param alpha Power-scaling exponent (default `1.05`).
#' @return Parsed JSON prior sensitivity report list.
#' @export
priorsense_num <- function(fit, data, alpha = 1.05) {
  if (!inherits(fit, "numfit")) {
    stop("priorsense_num() expects a `numfit` object", call. = FALSE)
  }
  data_json <- .num_resolve_data_for_fit(fit, data, op = "priorsense_num")
  alpha_num <- as.numeric(alpha)[[1L]]
  fn <- .num_native_fn("numenomics_ppl_priorsense")
  if (!is.null(fn)) {
    return(.num_from_json(fn(.num_fit_to_json(fit), data_json, alpha_num)))
  }
  ff <- tempfile(fileext = ".numfit")
  df <- tempfile(fileext = ".json")
  on.exit(unlink(c(ff, df)), add = TRUE)
  save_numfit(fit, ff)
  writeLines(data_json, df, useBytes = TRUE)
  args <- c("priorsense", ff, "--data", df, "--alpha", as.character(alpha_num), "--json")
  .num_from_json(.num_run_cli(args, allow_nonzero_json = TRUE))
}

#' Replay rewrite certificates and run the differential Bayes-factorization audit
#'
#' @param x A `numenomics_model` or a `.num` character string.
#' @param data Named list of bound data and dimension sizes.
#' @param model Optional entry model name.
#' @return Parsed JSON audit report list.
#' @export
audit_num <- function(x, data, model = NULL) {
  src <- .num_as_source(x)
  mname <- .num_infer_model_name(x, model)
  resolved <- .num_resolve_data_for_model(data, x, model_name = mname)
  data_json <- resolved$data_json
  fn <- .num_native_fn("numenomics_ppl_audit")
  res <- if (!is.null(fn)) {
    .num_from_json(fn(src, data_json, mname))
  } else {
    tf <- tempfile(fileext = ".num")
    df <- tempfile(fileext = ".json")
    on.exit(unlink(c(tf, df)), add = TRUE)
    writeLines(src, tf, useBytes = TRUE)
    writeLines(data_json, df, useBytes = TRUE)
    args <- c("audit", tf, "--data", df, "--json")
    if (!is.null(mname)) args <- c(args, "--model", mname)
    .num_from_json(.num_run_cli(args, allow_nonzero_json = TRUE))
  }
  .num_attach_import_evidence(x, res)
}

#' Save a `numfit` object to a `.numfit` JSON file
#'
#' @param fit A `numfit` object created by [sample_num()] or [load_numfit()].
#' @param path Output file path.
#' @return Invisibly returns `path`.
#' @export
save_numfit <- function(fit, path) {
  if (!inherits(fit, "numfit")) {
    stop("save_numfit() expects a `numfit` object", call. = FALSE)
  }
  writeLines(.num_fit_to_json(fit), path, useBytes = TRUE)
  invisible(path)
}

#' Load a persisted `.numfit` artifact from disk
#'
#' @param path Path to a `.numfit` JSON file.
#' @return An S3 object of class `"numfit"`.
#' @export
load_numfit <- function(path) {
  raw_json <- paste(readLines(path, warn = FALSE), collapse = "\n")
  .num_wrap_numfit(raw_json)
}

#' Out-of-sample posterior prediction from a `numfit` artifact
#'
#' @param fit A `numfit` object.
#' @param newdata Named list of new covariate/index/dimension bindings.
#' @param seed Deterministic Philox PRNG seed (default `42`).
#' @param allow_new_levels Optional logical override enabling fresh random-effect
#'   draws for unseen `Set`-dim group indices.
#' @param kind Prediction quantity: `"predict"` (default), `"epred"`, or `"linpred"`.
#' @return Parsed posterior predictive result list (`kind`, `summaries`, `draws`,
#'   `n_seen_groups`, `n_unseen_groups_drawn`, ...).
#' @export
predict_numfit <- function(
    fit,
    newdata,
    seed = 42,
    allow_new_levels = NULL,
    kind = c("predict", "epred", "linpred")) {
  if (!inherits(fit, "numfit")) {
    stop("predict_numfit() expects a `numfit` object", call. = FALSE)
  }
  kind <- match.arg(kind)
  nd <- if (inherits(newdata, "numenomics_tabular_data")) {
    .num_validate_tabular_result_for_predict(fit, newdata)
  } else if (.num_is_tabular_data(newdata)) {
    .num_prepare_predict_tabular(fit, newdata)$data
  } else {
    newdata
  }
  effective_allow <- if (!is.null(allow_new_levels)) {
    isTRUE(allow_new_levels)
  } else {
    isTRUE(nd$allow_new_levels)
  }
  nd$allow_new_levels <- effective_allow
  fn <- .num_native_fn("numenomics_ppl_predict")
  if (!is.null(fn)) {
    return(.num_from_json(fn(
      .num_fit_to_json(fit),
      .num_data_to_json(nd),
      as.numeric(seed),
      kind
    )))
  }
  ff <- tempfile(fileext = ".numfit")
  df <- tempfile(fileext = ".json")
  on.exit(unlink(c(ff, df)), add = TRUE)
  save_numfit(fit, ff)
  writeLines(.num_data_to_json(nd), df, useBytes = TRUE)
  allow_flag <- if (effective_allow) {
    "--allow-new-levels"
  } else {
    "--no-allow-new-levels"
  }
  args <- c(
    "predict", ff,
    "--newdata", df,
    "--kind", kind,
    allow_flag,
    "--seed", .num_fmt_seed(seed),
    "--json"
  )
  .num_from_json(.num_run_cli(args))
}

#' S3 `predict()` method for `numfit` objects
#'
#' @param object A `numfit` object.
#' @param newdata Named list of new covariate/index/dimension bindings.
#' @param allow_new_levels Logical enabling fresh random-effect draws for unseen
#'   `Set`-dim levels (default `TRUE`).
#' @param seed Deterministic Philox PRNG seed (default `42L`).
#' @param kind Prediction quantity: `"predict"` (default), `"epred"`, or `"linpred"`.
#' @param ... Unused; present for S3 generic compatibility.
#' @return Parsed prediction result list from [predict_numfit()].
#' @export
predict.numfit <- function(
    object,
    newdata,
    allow_new_levels = TRUE,
    seed = 42L,
    kind = c("predict", "epred", "linpred"),
    ...) {
  kind <- match.arg(kind)
  predict_numfit(
    fit = object,
    newdata = newdata,
    seed = seed,
    allow_new_levels = allow_new_levels,
    kind = kind
  )
}

.num_col_to_numeric <- function(col, n) {
  if (is.null(col)) {
    return(rep(NA_real_, n))
  }
  if (is.list(col)) {
    return(vapply(col, function(el) {
      if (is.null(el) || length(el) == 0L || is.na(el[[1L]])) NA_real_ else as.numeric(el[[1L]])
    }, numeric(1L)))
  }
  suppressWarnings(as.numeric(col))
}

.num_summary_df <- function(object) {
  empty <- data.frame(
    name = character(0L),
    mean = numeric(0L),
    sd = numeric(0L),
    q05 = numeric(0L),
    q50 = numeric(0L),
    q95 = numeric(0L),
    rhat = numeric(0L),
    ess_bulk = numeric(0L),
    stringsAsFactors = FALSE
  )
  s <- object$summaries
  if (is.null(s) || length(s) == 0L) {
    return(empty)
  }
  num_cols <- c("mean", "sd", "q05", "q50", "q95", "rhat", "ess_bulk")
  if (is.data.frame(s)) {
    n <- nrow(s)
    if (n == 0L) {
      return(empty)
    }
    out <- data.frame(
      name = if ("name" %in% names(s)) as.character(s$name) else rep(NA_character_, n),
      stringsAsFactors = FALSE
    )
    for (col in num_cols) {
      out[[col]] <- .num_col_to_numeric(if (col %in% names(s)) s[[col]] else NULL, n)
    }
    rownames(out) <- NULL
    return(out)
  }
  if (is.list(s)) {
    n <- length(s)
    get_scalar <- function(col, as_char = FALSE) {
      if (as_char) {
        vapply(s, function(row) {
          val <- if (is.list(row)) row[[col]] else NULL
          if (is.null(val) || length(val) == 0L) NA_character_ else as.character(val[[1L]])
        }, character(1L))
      } else {
        vapply(s, function(row) {
          val <- if (is.list(row)) row[[col]] else NULL
          if (is.null(val) || length(val) == 0L || is.na(val[[1L]])) NA_real_ else as.numeric(val[[1L]])
        }, numeric(1L))
      }
    }
    out <- data.frame(name = get_scalar("name", as_char = TRUE), stringsAsFactors = FALSE)
    for (col in num_cols) {
      out[[col]] <- get_scalar(col)
    }
    rownames(out) <- NULL
    return(out)
  }
  empty
}

#' S3 `summary()` method for `numfit` objects
#'
#' Returns a compact `data.frame` of per-parameter posterior summaries and
#' convergence diagnostics (`mean`, `sd`, `q05`, `q50`, `q95`, `rhat`,
#' `ess_bulk`) without exposing raw draw matrices or serialized JSON.
#'
#' @param object A `numfit` object created by [sample_num()] or [load_numfit()].
#' @param pars Optional character vector of parameter names (exact names such as
#'   `"a[0]"` or base names such as `"a"`) to filter the returned rows.
#' @param ... Unused; present for S3 generic compatibility.
#' @return A `data.frame` with columns `name`, `mean`, `sd`, `q05`, `q50`,
#'   `q95`, `rhat`, and `ess_bulk`.
#' @export
summary.numfit <- function(object, pars = NULL, ...) {
  if (!inherits(object, "numfit")) {
    stop("summary.numfit() expects a `numfit` object", call. = FALSE)
  }
  df <- .num_summary_df(object)
  if (!is.null(pars)) {
    pars <- as.character(pars)
    base_names <- sub("\\[.*$", "", df$name)
    keep <- df$name %in% pars | base_names %in% pars
    df <- df[keep, , drop = FALSE]
    rownames(df) <- NULL
  }
  df
}

#' S3 `print()` method for `numfit` objects
#'
#' Prints a compact overview of model metadata, sampling dimensions, verified
#' rewrite certificates, and a truncated parameter summary table without dumping
#' raw `$draws` or `$raw_json`.
#'
#' @param x A `numfit` object created by [sample_num()] or [load_numfit()].
#' @param max_rows Maximum number of parameter rows to display (default `20L`).
#' @param digits Number of decimal places for posterior summary columns
#'   (default `3L`).
#' @param ... Unused; present for S3 generic compatibility.
#' @return Invisibly returns `x`.
#' @export
print.numfit <- function(x, max_rows = 20L, digits = 3L, ...) {
  if (!inherits(x, "numfit")) {
    stop("print.numfit() expects a `numfit` object", call. = FALSE)
  }
  scalar_str <- function(val, default = "n/a") {
    if (is.null(val) || length(val) == 0L || is.na(val[[1L]])) {
      default
    } else {
      as.character(val[[1L]])
    }
  }
  model_name <- scalar_str(x$model_name, "<unnamed>")
  hash_str <- scalar_str(x$model_hash, "n/a")
  hash_short <- if (identical(hash_str, "n/a")) "n/a" else substr(hash_str, 1L, 12L)
  chains <- scalar_str(x$chains)
  draws_per_chain <- scalar_str(x$draws_per_chain)
  warmup <- scalar_str(x$warmup)
  divergences <- scalar_str(x$divergences, "0")
  reduced_dim <- scalar_str(x$reduced_dim)
  orig_dim <- scalar_str(x$orig_dim)
  certs <- scalar_str(x$certificates_verified, "0")

  cat(sprintf("Numenomics fit: %s (%s)\n", model_name, hash_short))
  cat(sprintf(
    "  Chains: %s x %s draws (%s warmup) | Divergences: %s\n",
    chains, draws_per_chain, warmup, divergences
  ))
  cat(sprintf(
    "  Dims: %s -> %s | Certificates verified: %s\n",
    reduced_dim, orig_dim, certs
  ))

  df <- summary.numfit(x)
  n_total <- nrow(df)
  if (n_total == 0L) {
    cat("  (no parameter summaries)\n")
    return(invisible(x))
  }

  digits_i <- max(0L, as.integer(digits)[[1L]])
  n_show <- if (is.null(max_rows) || length(max_rows) == 0L) {
    n_total
  } else {
    mr <- as.numeric(max_rows)[[1L]]
    if (is.na(mr) || mr < 0) {
      0L
    } else if (is.infinite(mr) || mr >= n_total) {
      n_total
    } else {
      as.integer(floor(mr))
    }
  }
  if (n_show > 0L) {
    fmt_num <- function(vals, d) {
      out <- formatC(vals, format = "f", digits = d)
      out[is.na(vals)] <- "n/a"
      out
    }
    shown <- df[seq_len(n_show), , drop = FALSE]
    for (col in c("mean", "sd", "q05", "q50", "q95")) {
      shown[[col]] <- fmt_num(shown[[col]], digits_i)
    }
    shown$rhat <- fmt_num(shown$rhat, max(3L, digits_i))
    shown$ess_bulk <- fmt_num(shown$ess_bulk, 1L)
    cat("\n")
    print.data.frame(shown, row.names = FALSE, right = TRUE)
  }
  hidden <- n_total - n_show
  if (hidden > 0L) {
    cat(sprintf(
      "... (%d more of %d parameters; use `summary(fit)` to view all)\n",
      hidden, n_total
    ))
  }
  invisible(x)
}

#' Posterior draws of the linear predictor (`kind = "linpred"`)
#'
#' @param fit A `numfit` object.
#' @param newdata Named list of new covariate/index/dimension bindings.
#' @param allow_new_levels Logical enabling fresh random-effect draws for unseen
#'   `Set`-dim levels (default `TRUE`).
#' @param seed Deterministic Philox PRNG seed (default `42L`).
#' @return Parsed prediction result list with `kind = "linpred"`.
#' @export
posterior_linpred <- function(fit, newdata, allow_new_levels = TRUE, seed = 42L) {
  predict_numfit(
    fit = fit,
    newdata = newdata,
    seed = seed,
    allow_new_levels = allow_new_levels,
    kind = "linpred"
  )
}

#' Posterior draws of the expected response (`kind = "epred"`)
#'
#' @param fit A `numfit` object.
#' @param newdata Named list of new covariate/index/dimension bindings.
#' @param allow_new_levels Logical enabling fresh random-effect draws for unseen
#'   `Set`-dim levels (default `TRUE`).
#' @param seed Deterministic Philox PRNG seed (default `42L`).
#' @return Parsed prediction result list with `kind = "epred"`.
#' @export
posterior_epred <- function(fit, newdata, allow_new_levels = TRUE, seed = 42L) {
  predict_numfit(
    fit = fit,
    newdata = newdata,
    seed = seed,
    allow_new_levels = allow_new_levels,
    kind = "epred"
  )
}

#' Posterior predictive draws including observation noise (`kind = "predict"`)
#'
#' @param fit A `numfit` object.
#' @param newdata Named list of new covariate/index/dimension bindings.
#' @param allow_new_levels Logical enabling fresh random-effect draws for unseen
#'   `Set`-dim levels (default `TRUE`).
#' @param seed Deterministic Philox PRNG seed (default `42L`).
#' @return Parsed prediction result list with `kind = "predict"`.
#' @export
posterior_predict <- function(fit, newdata, allow_new_levels = TRUE, seed = 42L) {
  predict_numfit(
    fit = fit,
    newdata = newdata,
    seed = seed,
    allow_new_levels = allow_new_levels,
    kind = "predict"
  )
}

#' Translate a Stan or `brms` `.stan` program into canonical `.num` source
#'
#' @param stan_source Length-1 character string containing Stan code.
#' @param module_name Optional dotted `.num` module name.
#' @param model_name Optional `.num` model name (default `"stan_model"`).
#' @return Parsed JSON list containing `num_source`, `model_hash`, `warnings`, and `evidence`.
#' @export
import_stan <- function(stan_source, module_name = NULL, model_name = NULL) {
  fn <- .num_native_fn("numenomics_ppl_import_stan")
  if (is.null(fn)) {
    stop(
      "import_stan() requires the compiled `numenomics` native extendr library",
      call. = FALSE
    )
  }
  .num_from_json(fn(as.character(stan_source)[[1L]], module_name, model_name))
}

#' Convert a `brms` model or `brms::make_stancode()` string to canonical `.num`
#'
#' The Stan program is read from the `model` element of a fitted model, so this does not need the
#' `brms` package. The program must be within the Stan subset that [import_stan()] accepts.
#'
#' @param x Either a `brmsfit` object, or a character string (or lines) with Stan code, for example
#'   from `brms::make_stancode(...)`. A formula is not enough, because the Stan program also depends
#'   on the data and the family.
#' @param module_name Optional dotted `.num` module name.
#' @param model_name Optional `.num` model name (default `"stan_model"`).
#' @return Parsed JSON list from [import_stan()].
#' @export
brms_to_num <- function(x, module_name = NULL, model_name = NULL) {
  import_stan(.brms_stan_code(x), module_name = module_name, model_name = model_name)
}

.brms_stan_code <- function(x) {
  if (inherits(x, c("formula", "brmsformula", "mvbrmsformula"))) {
    stop(
      "brms_to_num() cannot convert a formula without its data; use ",
      "brms_to_num(brms::make_stancode(formula, data = data, family = family))",
      call. = FALSE
    )
  }
  code <- if (inherits(x, "brmsfit")) unclass(x)$model else x
  if (inherits(x, "brmsfit") && !(is.character(code) && any(nzchar(code)))) {
    if (!requireNamespace("brms", quietly = TRUE)) {
      stop(
        "this `brmsfit` has no Stan code in `$model`; install `brms` to generate the code again",
        call. = FALSE
      )
    }
    code <- brms::stancode(x)
  }
  if (!is.character(code) || !any(nzchar(code))) {
    stop("brms_to_num() expects a `brmsfit` object or a Stan code character string", call. = FALSE)
  }
  paste(as.character(code), collapse = "\n")
}
