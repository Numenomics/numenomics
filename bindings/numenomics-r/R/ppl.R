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
#' @param name Model name in canonical `.num` output.
#' @param module Optional dotted module name (e.g. `"demo.schools"`).
#' @return An object of class `"numenomics_model"`.
#' @export
model <- function(expr, name = "model", module = NULL) {
  body_call <- substitute(expr)
  stmts <- if (is.call(body_call) && identical(body_call[[1L]], as.name("{"))) {
    as.list(body_call)[-1L]
  } else {
    list(body_call)
  }

  state <- new.env(parent = emptyenv())
  state$dims <- list()
  state$params <- list()
  state$body <- list()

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

  state$body[[length(state$body) + 1L]] <- .num_capture_stmt(st)
  invisible(NULL)
}

.num_capture_stmt <- function(st) {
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
    return(list(kind = "plate", var = var, dim = dim, body = lapply(inner, .num_capture_stmt)))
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
    return(list(kind = "plate", var = var, dim = dim, body = lapply(inner, .num_capture_stmt)))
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

  # Latent sample `x ~ dist(...)`, `x ~ dist(...) | positive()`, `x:positive() ~ dist(...)`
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
    return(list(
      kind = "sample",
      target = .num_fmt_expr(lhs),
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

.num_parse_type <- function(expr) {
  if (is.name(expr)) {
    return(as.character(expr))
  }
  if (!is.call(expr)) {
    stop("invalid type specifier: ", deparse(expr), call. = FALSE)
  }
  fn <- as.character(expr[[1L]])
  args <- as.list(expr)[-1L]
  switch(
    fn,
    real = "real",
    positive = "positive",
    unit = "unit",
    int = "int",
    bool = "bool",
    lower = paste0("lower(", .num_fmt_expr(args[[1L]]), ")"),
    upper = paste0("upper(", .num_fmt_expr(args[[1L]]), ")"),
    interval = paste0("interval(", .num_fmt_expr(args[[1L]]), ", ", .num_fmt_expr(args[[2L]]), ")"),
    ordered = paste0("ordered[", as.character(args[[1L]]), "]"),
    simplex = paste0("simplex[", as.character(args[[1L]]), "]"),
    zero_sum = paste0("zero_sum[", as.character(args[[1L]]), "]"),
    chol_corr = paste0("chol_corr[", as.character(args[[1L]]), "]"),
    spd = paste0("spd[", as.character(args[[1L]]), "]"),
    finite = paste0("finite[", as.character(args[[1L]]), "]"),
    index = paste0("index[", as.character(args[[1L]]), "]"),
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
    return(paste0("!", .num_fmt_expr(args[[1L]])))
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
