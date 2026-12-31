# Tabular data.frame / tibble inputs for Numenomics R bindings.
#
# Strict statistical contract (matching `numenomics-lower::tabular` and WASM):
# - Hierarchical group IDs ONLY: factor and character columns auto-encode
#   *strictly* when bound to `index[Group][Obs]` declarations, mapping unique
#   labels deterministically to 0-based `.num` indices `0..G-1` and returning
#   exact `group_encodings` and `dim_encodings`.
# - NEVER contrast coding: factor and character columns bound to `real[...]`,
#   `positive[...]`, `int[...]`, `bool[...]`, or 2D design matrices `real[Obs, K]`
#   are strictly rejected with an actionable error.
# - Strict hygiene: empty tables, duplicate/empty column names, NA/NaN/Inf,
#   and list/matrix/date/unsupported column types raise crisp R errors.

.num_is_tabular_data <- function(x) {
  is.data.frame(x)
}

.num_df_to_tabular_payload <- function(df) {
  if (!is.data.frame(df)) {
    stop("expected a `data.frame` or `tibble`", call. = FALSE)
  }
  ncols <- ncol(df)
  nrows <- nrow(df)
  if (ncols == 0L) {
    stop("tabular input has 0 columns", call. = FALSE)
  }
  if (nrows == 0L) {
    stop("tabular input has 0 data rows", call. = FALSE)
  }
  nms <- names(df)
  if (is.null(nms) || length(nms) != ncols) {
    stop("tabular input is missing column names", call. = FALSE)
  }
  clean_nms <- character(ncols)
  for (i in seq_len(ncols)) {
    nm <- nms[[i]]
    if (is.na(nm) || !nzchar(trimws(nm))) {
      stop("empty column header at column ", i, call. = FALSE)
    }
    clean_nms[[i]] <- trimws(nm)
  }
  dup <- anyDuplicated(clean_nms)
  if (dup > 0L) {
    stop("duplicate column header `", clean_nms[[dup]], "`", call. = FALSE)
  }

  cols <- vector("list", ncols)
  for (i in seq_len(ncols)) {
    nm <- clean_nms[[i]]
    col <- df[[i]]
    if (!is.null(dim(col))) {
      stop(
        "unsupported multi-dimensional/matrix column `", nm, "` (class: ",
        paste(class(col), collapse = "/"), ")",
        call. = FALSE
      )
    }
    if (is.list(col)) {
      stop(
        "unsupported list-column `", nm, "` (class: ",
        paste(class(col), collapse = "/"), ")",
        call. = FALSE
      )
    }
    if (inherits(col, c("Date", "POSIXt", "difftime"))) {
      stop(
        "unsupported date/time column `", nm, "` (class: ",
        paste(class(col), collapse = "/"), "); convert explicitly to numeric before modeling",
        call. = FALSE
      )
    }

    if (is.factor(col)) {
      lvls <- levels(col)
      if (length(lvls) == 0L) {
        stop("categorical column `", nm, "` has 0 declared levels", call. = FALSE)
      }
      if (anyNA(lvls) || any(!nzchar(trimws(lvls)))) {
        stop("categorical column `", nm, "` contains an empty or NA level", call. = FALSE)
      }
      lvls_clean <- trimws(as.character(lvls))
      dup_lvl <- anyDuplicated(lvls_clean)
      if (dup_lvl > 0L) {
        stop("categorical column `", nm, "` has duplicate level `", lvls_clean[[dup_lvl]], "`", call. = FALSE)
      }
      na_idx <- which(is.na(col))
      if (length(na_idx) > 0L) {
        stop(
          "missing or non-finite value `NA` at row ", na_idx[[1L]],
          ", column `", nm, "`",
          call. = FALSE
        )
      }
      codes <- as.integer(col) - 1L
      cols[[i]] <- list(
        name = nm,
        kind = "categorical",
        levels = I(lvls_clean),
        codes = I(codes)
      )
    } else if (is.character(col)) {
      na_idx <- which(is.na(col))
      if (length(na_idx) > 0L) {
        stop(
          "missing or non-finite value `NA` at row ", na_idx[[1L]],
          ", column `", nm, "`",
          call. = FALSE
        )
      }
      empty_idx <- which(!nzchar(trimws(col)))
      if (length(empty_idx) > 0L) {
        stop(
          "missing or empty string at row ", empty_idx[[1L]],
          ", column `", nm, "`",
          call. = FALSE
        )
      }
      cols[[i]] <- list(
        name = nm,
        kind = "str",
        values = I(as.character(col))
      )
    } else if (is.logical(col)) {
      na_idx <- which(is.na(col))
      if (length(na_idx) > 0L) {
        stop(
          "missing or non-finite value `NA` at row ", na_idx[[1L]],
          ", column `", nm, "`",
          call. = FALSE
        )
      }
      cols[[i]] <- list(
        name = nm,
        kind = "bool",
        values = I(as.logical(col))
      )
    } else if (is.integer(col)) {
      na_idx <- which(is.na(col))
      if (length(na_idx) > 0L) {
        stop(
          "missing or non-finite value `NA` at row ", na_idx[[1L]],
          ", column `", nm, "`",
          call. = FALSE
        )
      }
      cols[[i]] <- list(
        name = nm,
        kind = "int",
        values = I(as.integer(col))
      )
    } else if (is.numeric(col)) {
      bad_idx <- which(is.na(col) | !is.finite(col))
      if (length(bad_idx) > 0L) {
        r <- bad_idx[[1L]]
        tok <- if (is.nan(col[[r]])) "NaN" else if (is.na(col[[r]])) "NA" else as.character(col[[r]])
        stop(
          "missing or non-finite value `", tok, "` at row ", r,
          ", column `", nm, "`",
          call. = FALSE
        )
      }
      cols[[i]] <- list(
        name = nm,
        kind = "float",
        values = I(as.numeric(col))
      )
    } else {
      stop(
        "unsupported column type (`", paste(class(col), collapse = "/"),
        "`) for column `", nm,
        "` (supported types: numeric, integer, logical, character, factor)",
        call. = FALSE
      )
    }
  }

  list(
    `__numenomics_tabular__` = TRUE,
    format = "dataframe",
    n_rows = as.integer(nrows),
    columns = cols
  )
}

.num_col_map_to_json <- function(column_map) {
  if (is.null(column_map) || length(column_map) == 0L) {
    return(NULL)
  }
  if (!is.list(column_map) || is.null(names(column_map)) || any(!nzchar(names(column_map)))) {
    stop("`column_map` must be a named list mapping model data variables to column name(s)", call. = FALSE)
  }
  as.character(.num_to_json(column_map))
}

.num_known_encodings_to_json <- function(known_dim_encodings) {
  if (is.null(known_dim_encodings) || length(known_dim_encodings) == 0L) {
    return(NULL)
  }
  boxed <- lapply(known_dim_encodings, function(v) I(as.character(v)))
  as.character(.num_to_json(boxed))
}

# Pure-R fallback model-header binder (used only if compiled extendr library is unavailable
# during CLI-fallback tests). Mirrors `numenomics_lower::tabular` semantics strictly.
.num_split_top_commas <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  if (length(chars) == 0L) return(character(0L))
  parts <- character(0L)
  depth <- 0L
  start <- 1L
  for (i in seq_along(chars)) {
    ch <- chars[[i]]
    if (ch %in% c("(", "[")) {
      depth <- depth + 1L
    } else if (ch %in% c(")", "]")) {
      depth <- depth - 1L
    } else if (ch == "," && depth == 0L) {
      seg <- trimws(substr(text, start, i - 1L))
      if (nzchar(seg)) parts <- c(parts, seg)
      start <- i + 1L
    }
  }
  tail_seg <- trimws(substr(text, start, nchar(text)))
  if (nzchar(tail_seg)) parts <- c(parts, tail_seg)
  parts
}

.num_parse_var_spec_r <- function(vname, raw_ty) {
  ty <- trimws(raw_ty)
  if (startsWith(ty, "index[")) {
    m <- regmatches(ty, regexec("^index\\[\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*\\](?:\\[\\s*([^\\]]+)\\s*\\])?$", ty, perl = TRUE))[[1L]]
    if (length(m) < 2L) stop("unsupported index type `", ty, "` for `", vname, "`", call. = FALSE)
    codomain <- m[[2L]]
    vdims <- if (length(m) >= 3L && nzchar(m[[3L]])) trimws(strsplit(m[[3L]], ",", fixed = TRUE)[[1L]]) else character(0L)
    return(list(name = vname, dtype = "index", codomain = codomain, dims = vdims, lower = NULL, upper = NULL, type_desc = ty))
  }
  vdims <- character(0L)
  base <- ty
  if (endsWith(ty, "]") && grepl("[", ty, fixed = TRUE)) {
    pos <- regexpr("\\[[^\\[]*$", ty)
    inner <- substr(ty, pos + 1L, nchar(ty) - 1L)
    base <- trimws(substr(ty, 1L, pos - 1L))
    vdims <- trimws(strsplit(inner, ",", fixed = TRUE)[[1L]])
  }
  lo <- NULL
  hi <- NULL
  dtype <- "real"
  if (identical(base, "positive")) {
    lo <- 0.0
  } else if (identical(base, "unit")) {
    lo <- 0.0
    hi <- 1.0
  } else if (startsWith(base, "lower(") && endsWith(base, ")")) {
    lo <- suppressWarnings(as.numeric(substr(base, 7L, nchar(base) - 1L)))
    if (is.na(lo)) lo <- NULL
  } else if (startsWith(base, "upper(") && endsWith(base, ")")) {
    hi <- suppressWarnings(as.numeric(substr(base, 7L, nchar(base) - 1L)))
    if (is.na(hi)) hi <- NULL
  } else if (startsWith(base, "interval(") && endsWith(base, ")")) {
    parts <- .num_split_top_commas(substr(base, 10L, nchar(base) - 1L))
    if (length(parts) == 2L) {
      lo <- suppressWarnings(as.numeric(parts[[1L]]))
      hi <- suppressWarnings(as.numeric(parts[[2L]]))
      if (is.na(lo)) lo <- NULL
      if (is.na(hi)) hi <- NULL
    }
  } else if (base %in% c("real", "int", "bool")) {
    dtype <- base
  }
  list(name = vname, dtype = dtype, codomain = NULL, dims = vdims, lower = lo, upper = hi, type_desc = ty)
}

.num_extract_model_header_r <- function(cleaned, model_name = NULL) {
  prefix_pat <- "\\bmodel\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*(?:\\[([^\\]]*)\\])?\\s*\\("
  starts <- gregexpr(prefix_pat, cleaned, perl = TRUE)[[1L]]
  if (length(starts) == 1L && starts[[1L]] == -1L) {
    stop("failed to parse `.num` model header", call. = FALSE)
  }
  mlens <- attr(starts, "match.length")
  nc <- nchar(cleaned)
  headers <- list()
  for (k in seq_along(starts)) {
    st <- starts[[k]]
    ln <- mlens[[k]]
    prefix_txt <- substr(cleaned, st, st + ln - 1L)
    cap <- regmatches(prefix_txt, regexec(prefix_pat, prefix_txt, perl = TRUE))[[1L]]
    depth <- 1L
    pos <- st + ln
    while (pos <= nc && depth > 0L) {
      ch <- substr(cleaned, pos, pos)
      if (identical(ch, "(")) {
        depth <- depth + 1L
      } else if (identical(ch, ")")) {
        depth <- depth - 1L
      }
      pos <- pos + 1L
    }
    if (depth != 0L) next
    param_block <- if (pos - 2L >= st + ln) substr(cleaned, st + ln, pos - 2L) else ""
    j <- pos
    while (j <= nc && grepl("\\s", substr(cleaned, j, j))) j <- j + 1L
    if (j <= nc && identical(substr(cleaned, j, j), "{")) {
      headers[[length(headers) + 1L]] <- list(
        name = cap[[2L]],
        dim_block = cap[[3L]],
        param_block = param_block,
        body_start = j + 1L
      )
    }
  }
  if (length(headers) == 0L) {
    stop("failed to parse `.num` model header", call. = FALSE)
  }
  if (!is.null(model_name)) {
    for (h in headers) {
      if (identical(h$name, model_name)) return(h)
    }
    stop("model `", model_name, "` not found in `.num` source", call. = FALSE)
  }
  headers[[1L]]
}

.num_bind_tabular_r_fallback <- function(
    payload,
    src,
    model_name = NULL,
    column_map = NULL,
    known_dim_encodings = NULL,
    allow_missing_observed = FALSE) {
  cleaned <- gsub("//[^\n]*", "", src)
  hdr <- .num_extract_model_header_r(cleaned, model_name)
  mname <- hdr$name
  dim_block <- hdr$dim_block
  param_block <- hdr$param_block

  static_dims <- list()
  for (entry in .num_split_top_commas(dim_block)) {
    sz <- NULL
    if (grepl("=", entry, fixed = TRUE)) {
      sp <- strsplit(entry, "=", fixed = TRUE)[[1L]]
      entry <- trimws(sp[[1L]])
      sz <- as.integer(trimws(sp[[2L]]))
    }
    if (grepl(":", entry, fixed = TRUE)) {
      entry <- trimws(strsplit(entry, ":", fixed = TRUE)[[1L]][[1L]])
    }
    if (startsWith(entry, "seq ")) entry <- trimws(substr(entry, 5L, nchar(entry)))
    if (!is.null(sz) && nzchar(entry)) static_dims[[entry]] <- sz
  }

  all_vars <- list()
  for (p in .num_split_top_commas(param_block)) {
    if (!grepl(":", p, fixed = TRUE)) next
    pos <- regexpr(":", p, fixed = TRUE)
    vn <- trimws(substr(p, 1L, pos - 1L))
    ty <- trimws(substr(p, pos + 1L, nchar(p)))
    all_vars[[length(all_vars) + 1L]] <- .num_parse_var_spec_r(vn, ty)
  }

  body_txt <- substr(cleaned, hdr$body_start, nchar(cleaned))
  obs_matches <- regmatches(body_txt, gregexpr("observe\\s+([A-Za-z_][A-Za-z0-9_]*)", body_txt, perl = TRUE))[[1L]]
  observed_vars <- sub("^observe\\s+", "", obs_matches)

  cols <- payload$columns
  n_rows <- as.integer(payload$n_rows)
  headers <- vapply(cols, function(c) c$name, character(1L))

  norm_map <- list()
  if (!is.null(column_map)) {
    for (k in names(column_map)) {
      norm_map[[k]] <- as.character(column_map[[k]])
    }
  }

  find_prefixed <- function(vname) {
    idxs <- integer(0L)
    keys <- integer(0L)
    for (ci in seq_along(headers)) {
      h <- headers[[ci]]
      if (!startsWith(h, vname)) next
      rest <- substr(h, nchar(vname) + 1L, nchar(h))
      kstr <- NULL
      if (startsWith(rest, "[") && endsWith(rest, "]")) {
        kstr <- substr(rest, 2L, nchar(rest) - 1L)
      } else if (startsWith(rest, "_") || startsWith(rest, ".")) {
        kstr <- substr(rest, 2L, nchar(rest))
      }
      if (!is.null(kstr) && grepl("^[0-9]+$", kstr)) {
        idxs <- c(idxs, ci)
        keys <- c(keys, as.integer(kstr))
      }
    }
    if (length(idxs) == 0L) return(integer(0L))
    idxs[order(keys, idxs)]
  }

  used <- logical(length(headers))
  bound_cols <- list()
  unbound_2d <- list()
  active_vars <- list()
  warnings <- character(0L)

  for (var in all_vars) {
    rank <- length(var$dims)
    if (rank > 2L) {
      if (allow_missing_observed && var$name %in% observed_vars) next
      stop("tabular import does not support rank-", rank, " data declaration `", var$name, ": ", var$type_desc, "`", call. = FALSE)
    }
    if (!is.null(norm_map[[var$name]])) {
      mapped <- norm_map[[var$name]]
      if (rank <= 1L && length(mapped) != 1L) {
        stop("column_map for rank-", rank, " data `", var$name, "` must specify exactly 1 column", call. = FALSE)
      }
      cidxs <- match(mapped, headers)
      if (anyNA(cidxs)) {
        stop("column_map maps `", var$name, "` to missing column `", mapped[[which(is.na(cidxs))[[1L]]]], "`", call. = FALSE)
      }
      used[cidxs] <- TRUE
      bound_cols[[var$name]] <- cidxs
      active_vars[[length(active_vars) + 1L]] <- var
      next
    }
    if (rank <= 1L) {
      ci <- match(var$name, headers)
      if (!is.na(ci)) {
        used[[ci]] <- TRUE
        bound_cols[[var$name]] <- ci
        active_vars[[length(active_vars) + 1L]] <- var
      } else if (!(allow_missing_observed && var$name %in% observed_vars)) {
        stop("missing required column `", var$name, "` for model data declaration `", var$name, ": ", var$type_desc, "`", call. = FALSE)
      }
    } else {
      pref <- find_prefixed(var$name)
      if (length(pref) > 0L) {
        used[pref] <- TRUE
        bound_cols[[var$name]] <- pref
        active_vars[[length(active_vars) + 1L]] <- var
      } else if (!is.na(match(var$name, headers))) {
        ci <- match(var$name, headers)
        used[[ci]] <- TRUE
        bound_cols[[var$name]] <- ci
        active_vars[[length(active_vars) + 1L]] <- var
      } else if (!(allow_missing_observed && var$name %in% observed_vars)) {
        unbound_2d[[length(unbound_2d) + 1L]] <- var
        active_vars[[length(active_vars) + 1L]] <- var
      }
    }
  }

  if (length(unbound_2d) == 1L) {
    rem <- which(!used)
    if (length(rem) == 0L) {
      stop("missing columns for 2D design matrix `", unbound_2d[[1L]]$name, "`", call. = FALSE)
    }
    used[rem] <- TRUE
    bound_cols[[unbound_2d[[1L]]$name]] <- rem
  } else if (length(unbound_2d) > 1L) {
    stop("multiple 2D data declarations could not be matched automatically; pass `column_map`", call. = FALSE)
  }

  dims_out <- list()
  record_dim <- function(dname, sz, ctx) {
    if (!is.null(static_dims[[dname]]) && static_dims[[dname]] != sz) {
      stop("dimension `", dname, "` for ", ctx, " has inferred size ", sz, ", expected static size ", static_dims[[dname]], call. = FALSE)
    }
    if (!is.null(dims_out[[dname]]) && dims_out[[dname]] != sz) {
      stop("dimension `", dname, "` conflict for ", ctx, ": inferred ", sz, ", previously bound as ", dims_out[[dname]], call. = FALSE)
    }
    dims_out[[dname]] <<- as.integer(sz)
  }

  extract_real <- function(col, var) {
    if (col$kind %in% c("str", "categorical")) {
      sample_v <- if (col$kind == "str") col$values[[1L]] else col$levels[[col$codes[[1L]] + 1L]]
      stop(
        "cannot auto-encode string/categorical value `", sample_v, "` at row 1, column `", col$name,
        "` bound to `", var$name, ": ", var$type_desc,
        "`: statistical contrast coding (dummy, one-hot, effect, or Helmert coding) must stay explicit ",
        "(matching Stan); automatic label encoding is strictly restricted to hierarchical group IDs declared as `index[Group][Obs]`",
        call. = FALSE
      )
    }
    if (col$kind == "bool") {
      stop("expected numeric value in column `", col$name, "` bound to `", var$name, ": ", var$type_desc, "`, got boolean", call. = FALSE)
    }
    vals <- as.numeric(col$values)
    if (!is.null(var$lower) && any(vals <= var$lower)) {
      r <- which(vals <= var$lower)[[1L]]
      stop("value ", vals[[r]], " at row ", r, ", column `", col$name, "` violates support `", var$type_desc, "` (must be > ", var$lower, ")", call. = FALSE)
    }
    if (!is.null(var$upper) && any(vals >= var$upper)) {
      r <- which(vals >= var$upper)[[1L]]
      stop("value ", vals[[r]], " at row ", r, ", column `", col$name, "` violates support `", var$type_desc, "` (must be < ", var$upper, ")", call. = FALSE)
    }
    vals
  }

  extract_int <- function(col, var) {
    if (col$kind == "int") return(as.integer(col$values))
    if (col$kind == "float") {
      vals <- as.numeric(col$values)
      bad <- which(vals != floor(vals))
      if (length(bad) > 0L) {
        stop("expected integer at row ", bad[[1L]], ", column `", col$name, "` bound to `", var$name, "`, got non-integer float ", vals[[bad[[1L]]]], call. = FALSE)
      }
      return(as.integer(vals))
    }
    stop("expected integer in column `", col$name, "` bound to `", var$name, ": ", var$type_desc, "` (categorical auto-encoding is strictly restricted to `index[Group][Obs]`)", call. = FALSE)
  }

  extract_bool <- function(col, var) {
    if (col$kind == "bool") return(as.logical(col$values))
    if (col$kind == "int" && all(col$values %in% c(0L, 1L))) return(as.logical(col$values))
    stop("expected boolean in column `", col$name, "` bound to `", var$name, "`", call. = FALSE)
  }

  group_encodings <- list()
  dim_encodings <- list()
  data_fields <- list()

  # Group 1D index[Group][Obs] variables by codomain dimension.
  codomains <- list()
  for (var in active_vars) {
    if (length(var$dims) == 1L && identical(var$dtype, "index")) {
      codomains[[var$codomain]] <- c(codomains[[var$codomain]], list(var))
    }
  }

  for (cdim in names(codomains)) {
    vlist <- codomains[[cdim]]
    known_base <- if (!is.null(known_dim_encodings)) known_dim_encodings[[cdim]] else NULL
    force_categorical <- !is.null(known_base)
    int_entries <- list()
    lbl_entries <- list()
    for (var in vlist) {
      col <- cols[[bound_cols[[var$name]][[1L]]]]
      record_dim(var$dims[[1L]], n_rows, var$name)
      if (col$kind %in% c("int", "float")) {
        if (force_categorical) {
          lbls <- if (col$kind == "int") {
            as.character(col$values)
          } else {
            vals <- as.numeric(col$values)
            bad <- which(!is.finite(vals) | vals != floor(vals))
            if (length(bad) > 0L) {
              stop(
                "expected integer at row ", bad[[1L]], ", column `", col$name,
                "` bound to `", var$name, "`, got non-integer float ", vals[[bad[[1L]]]],
                call. = FALSE
              )
            }
            too_big <- which(abs(vals) > 9007199254740992)
            if (length(too_big) > 0L) {
              stop(
                "integer group label ", vals[[too_big[[1L]]]], " at row ", too_big[[1L]],
                ", column `", col$name, "` exceeds exact double precision range [-2^53, 2^53]",
                call. = FALSE
              )
            }
            sprintf("%.0f", vals + 0.0)
          }
          lbl_entries[[length(lbl_entries) + 1L]] <- list(
            var = var,
            col = col,
            labels = lbls,
            explicit_levels = NULL
          )
        } else {
          ints <- extract_int(col, var)
          if (any(ints < 0L)) {
            r <- which(ints < 0L)[[1L]]
            stop("negative group index ", ints[[r]], " at row ", r, ", column `", col$name, "`", call. = FALSE)
          }
          int_entries[[length(int_entries) + 1L]] <- list(var = var, col = col, ints = ints)
        }
      } else if (col$kind == "str") {
        lbls <- trimws(as.character(col$values))
        lbl_entries[[length(lbl_entries) + 1L]] <- list(var = var, col = col, labels = lbls, explicit_levels = NULL)
      } else if (col$kind == "categorical") {
        lvls <- as.character(col$levels)
        lbls <- lvls[as.integer(col$codes) + 1L]
        lbl_entries[[length(lbl_entries) + 1L]] <- list(var = var, col = col, labels = lbls, explicit_levels = lvls)
      } else {
        stop("boolean column `", col$name, "` cannot bind to hierarchical group index `", var$name, "`", call. = FALSE)
      }
    }
    if (length(int_entries) > 0L && length(lbl_entries) > 0L) {
      stop("cannot mix raw integer IDs and categorical string labels for shared index dimension `", cdim, "`", call. = FALSE)
    }
    if (length(int_entries) > 0L) {
      gmax <- max(vapply(int_entries, function(e) max(e$ints), integer(1L)))
      record_dim(cdim, gmax + 1L, cdim)
      for (e in int_entries) data_fields[[e$var$name]] <- I(as.integer(e$ints))
    } else {
      known_base <- if (!is.null(known_dim_encodings)) known_dim_encodings[[cdim]] else NULL
      if (isTRUE(allow_missing_observed) && is.null(known_base)) {
        stop(
          "cannot encode categorical/string group labels for index dimension `", cdim,
          "` during prediction without a training group dictionary (`dim_encodings` missing for `",
          cdim, "`); fit from tabular data so `dim_encodings` is persisted in the `.numfit` artifact, ",
          "or pass explicit 0-based integer group IDs",
          call. = FALSE
        )
      }
      dict <- if (!is.null(known_base)) {
        base <- as.character(known_base)
        all_lbls <- unique(unlist(lapply(lbl_entries, function(e) e$labels), use.names = FALSE))
        unseen <- sort(setdiff(all_lbls, base))
        c(base, unseen)
      } else {
        first_exp <- lbl_entries[[1L]]$explicit_levels
        all_same <- !is.null(first_exp) && all(vapply(lbl_entries, function(e) identical(e$explicit_levels, first_exp), logical(1L)))
        if (all_same) {
          first_exp
        } else {
          sort(unique(unlist(lapply(lbl_entries, function(e) c(e$explicit_levels, e$labels)), use.names = FALSE)))
        }
      }
      record_dim(cdim, length(dict), cdim)
      dim_encodings[[cdim]] <- dict
      for (e in lbl_entries) {
        group_encodings[[e$var$name]] <- dict
        data_fields[[e$var$name]] <- I(as.integer(match(e$labels, dict) - 1L))
      }
    }
  }

  for (var in active_vars) {
    rank <- length(var$dims)
    cidxs <- bound_cols[[var$name]]
    if (rank == 0L) {
      col <- cols[[cidxs[[1L]]]]
      vals <- switch(
        var$dtype,
        real = extract_real(col, var),
        int = extract_int(col, var),
        bool = extract_bool(col, var),
        stop("scalar index data `", var$name, "` is not supported for tabular import", call. = FALSE)
      )
      if (length(unique(vals)) > 1L) {
        stop("column `", col$name, "` bound to scalar `", var$name, "` has varying values", call. = FALSE)
      }
      data_fields[[var$name]] <- vals[[1L]]
    } else if (rank == 1L) {
      if (identical(var$dtype, "index")) next
      col <- cols[[cidxs[[1L]]]]
      record_dim(var$dims[[1L]], n_rows, var$name)
      data_fields[[var$name]] <- I(switch(
        var$dtype,
        real = extract_real(col, var),
        int = extract_int(col, var),
        bool = extract_bool(col, var)
      ))
    } else if (rank == 2L) {
      record_dim(var$dims[[1L]], n_rows, var$name)
      record_dim(var$dims[[2L]], length(cidxs), var$name)
      mat_cols <- lapply(cidxs, function(ci) {
        col <- cols[[ci]]
        switch(
          var$dtype,
          real = extract_real(col, var),
          int = extract_int(col, var),
          bool = extract_bool(col, var),
          stop("2D index matrix `", var$name, "` is not supported for tabular import", call. = FALSE)
        )
      })
      data_fields[[var$name]] <- do.call(cbind, mat_cols)
    }
  }

  out_data <- c(list(dims = dims_out), data_fields)
  structure(
    list(
      data = out_data,
      data_json = .num_data_to_json(out_data),
      dims = dims_out,
      group_encodings = group_encodings,
      dim_encodings = dim_encodings,
      warnings = warnings,
      n_rows = n_rows,
      columns = headers
    ),
    class = c("numenomics_tabular_data", "list")
  )
}

.num_validate_tabular_result_for_predict <- function(fit, tab) {
  known <- if (is.null(fit$dim_encodings)) list() else fit$dim_encodings
  pred_enc <- if (is.null(tab$dim_encodings)) list() else tab$dim_encodings
  extra_dims <- setdiff(names(pred_enc), names(known))
  if (length(extra_dims) > 0L) {
    stop(
      "cannot predict with categorically encoded tabular data result for index dimension(s) ",
      paste(sort(extra_dims), collapse = ", "),
      " because this fit has no persisted training group dictionary for them; ",
      "fit from tabular data so `dim_encodings` is persisted, or pass explicit 0-based integer group IDs",
      call. = FALSE
    )
  }
  for (dname in names(known)) {
    expected <- as.character(known[[dname]])
    pred_lvls <- pred_enc[[dname]]
    if (
      is.null(pred_lvls) ||
        length(pred_lvls) < length(expected) ||
        !identical(as.character(pred_lvls[seq_len(length(expected))]), expected)
    ) {
      stop(
        "prepared tabular data passed to predict() has incompatible or missing group ",
        "encoding for index dimension `", dname, "`; pass the data.frame directly to ",
        "`predict(fit, df)` or call `prepare_tabular_data(df, fit)`",
        call. = FALSE
      )
    }
  }
  tab$data
}

#' Prepare a `data.frame` or `tibble` for a `.num` model
#'
#' Validates and converts an R `data.frame` or `tibble` against a `.num` model's
#' declared data signature under a strict hierarchical-first contract:
#' - Factor and character columns are deterministically mapped to 0-based `.num`
#'   integer hierarchical group IDs (`0..G-1`) **only** when bound to
#'   `index[Group][Obs]` declarations, returning exact `group_encodings` and
#'   `dim_encodings` metadata.
#' - Factor and character columns bound to continuous/predictor declarations
#'   (`real[...]`, `positive[...]`, `real[Obs, K]`) are strictly rejected so
#'   contrast coding stays explicit.
#' - Missing values (`NA`, `NaN`, `Inf`), empty tables, duplicate column names,
#'   and unsupported column types raise actionable errors.
#'
#' @param data A `data.frame` or `tibble`.
#' @param model A `numenomics_model`, a `numfit` (for out-of-sample prediction),
#'   an `import_stan()`/`brms_to_num()` result, or a `.num` source string.
#' @param model_name Optional entry model name.
#' @param column_map Optional named list mapping `.num` data variable names to
#'   column name(s) in `data`.
#' @return A `numenomics_tabular_data` list with `data`, `data_json`, `dims`,
#'   `group_encodings`, `dim_encodings`, `warnings`, `n_rows`, and `columns`.
#' @export
prepare_tabular_data <- function(data, model, model_name = NULL, column_map = NULL) {
  if (inherits(model, "numfit")) {
    if (inherits(data, "numenomics_tabular_data")) {
      .num_validate_tabular_result_for_predict(model, data)
      return(data)
    }
    res <- .num_prepare_predict_tabular(model, data, column_map = column_map)
    return(structure(
      list(
        data = res$data,
        data_json = res$newdata_json,
        dims = res$dims,
        group_encodings = res$group_encodings,
        dim_encodings = res$dim_encodings,
        warnings = if (is.null(res$warnings)) character(0L) else as.character(res$warnings),
        n_rows = if (is.null(res$n_rows)) nrow(data) else as.integer(res$n_rows),
        columns = if (is.null(res$columns)) names(data) else as.character(res$columns)
      ),
      class = c("numenomics_tabular_data", "list")
    ))
  }
  if (inherits(data, "numenomics_tabular_data")) {
    return(data)
  }
  src <- .num_as_source(model)
  mname <- .num_infer_model_name(model, model_name)
  payload <- .num_df_to_tabular_payload(data)
  fn <- .num_native_fn("numenomics_ppl_bind_tabular")
  if (!is.null(fn)) {
    raw_json <- fn(
      as.character(.num_to_json(payload)),
      src,
      mname,
      .num_col_map_to_json(column_map)
    )
    parsed <- .num_from_json(raw_json)
    return(structure(
      list(
        data = .num_from_json(parsed$data_json),
        data_json = parsed$data_json,
        dims = parsed$dims,
        group_encodings = if (is.null(parsed$group_encodings)) list() else parsed$group_encodings,
        dim_encodings = if (is.null(parsed$dim_encodings)) list() else parsed$dim_encodings,
        warnings = if (is.null(parsed$warnings)) character(0L) else as.character(parsed$warnings),
        n_rows = as.integer(parsed$n_rows),
        columns = as.character(parsed$columns)
      ),
      class = c("numenomics_tabular_data", "list")
    ))
  }
  .num_bind_tabular_r_fallback(
    payload = payload,
    src = src,
    model_name = mname,
    column_map = column_map,
    known_dim_encodings = NULL,
    allow_missing_observed = FALSE
  )
}

.num_prepare_predict_tabular <- function(fit, newdata, column_map = NULL) {
  payload <- .num_df_to_tabular_payload(newdata)
  known <- fit$dim_encodings
  fn <- .num_native_fn("numenomics_ppl_bind_tabular_predict")
  if (!is.null(fn)) {
    raw_json <- fn(
      .num_fit_to_json(fit),
      as.character(.num_to_json(payload)),
      .num_col_map_to_json(column_map),
      .num_known_encodings_to_json(known)
    )
    parsed <- .num_from_json(raw_json)
    return(list(
      data = .num_from_json(parsed$newdata_json),
      newdata_json = parsed$newdata_json,
      dims = parsed$dims,
      group_encodings = if (is.null(parsed$group_encodings)) list() else parsed$group_encodings,
      dim_encodings = if (is.null(parsed$dim_encodings)) list() else parsed$dim_encodings,
      warnings = if (is.null(parsed$warnings)) character(0L) else as.character(parsed$warnings),
      n_rows = as.integer(parsed$n_rows),
      columns = as.character(parsed$columns)
    ))
  }
  res <- .num_bind_tabular_r_fallback(
    payload = payload,
    src = fit$num_source,
    model_name = fit$model_name,
    column_map = column_map,
    known_dim_encodings = known,
    allow_missing_observed = TRUE
  )
  list(
    data = res$data,
    newdata_json = res$data_json,
    dims = res$dims,
    group_encodings = res$group_encodings,
    dim_encodings = res$dim_encodings,
    warnings = res$warnings,
    n_rows = res$n_rows,
    columns = res$columns
  )
}

.num_resolve_data_for_model <- function(data, model, model_name = NULL, column_map = NULL) {
  if (inherits(data, "numenomics_tabular_data")) {
    return(list(
      data_json = data$data_json,
      group_encodings = data$group_encodings,
      dim_encodings = data$dim_encodings
    ))
  }
  if (.num_is_tabular_data(data)) {
    prep <- prepare_tabular_data(data, model, model_name = model_name, column_map = column_map)
    return(list(
      data_json = prep$data_json,
      group_encodings = prep$group_encodings,
      dim_encodings = prep$dim_encodings
    ))
  }
  list(
    data_json = .num_data_to_json(data),
    group_encodings = NULL,
    dim_encodings = NULL
  )
}
