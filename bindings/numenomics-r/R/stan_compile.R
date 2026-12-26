#' Write an R Data List to a Stan-Compatible JSON File
#'
#' Serializes a named R `list` (including `brms` `standata` objects) to a JSON file
#' compatible with BridgeStan and CmdStan. Uses `cmdstanr::write_stan_json()` when
#' `cmdstanr` is installed, and falls back to a self-contained `jsonlite` writer
#' that preserves 1-element Stan arrays, matrices, and integer encodings.
#'
#' @param data Named list of Stan data variables.
#' @param file Destination path for the JSON file (defaults to a temporary `.json` file).
#' @return Invisibly returns the normalized path to `file`.
#' @export
numenomics_write_stan_json <- function(data, file = tempfile(fileext = ".json")) {
  if (!is.list(data)) {
    stop("'data' must be a named list.", call. = FALSE)
  }
  # Strip brms `standata` class and custom attributes while keeping list elements intact.
  data <- unclass(data)
  if (length(data) > 0L && (is.null(names(data)) || any(!nzchar(names(data))))) {
    stop("All elements of 'data' must be named.", call. = FALSE)
  }

  if (requireNamespace("cmdstanr", quietly = TRUE)) {
    cmdstanr::write_stan_json(data, file = file)
    return(invisible(normalizePath(file, winslash = "/", mustWork = TRUE)))
  }

  prepared <- lapply(data, .prepare_stan_json_element)
  jsonlite::write_json(
    prepared,
    path = file,
    auto_unbox = TRUE,
    digits = NA,
    matrix = "rowmajor",
    force = TRUE
  )
  invisible(normalizePath(file, winslash = "/", mustWork = TRUE))
}

#' Normalize a single R object for Stan JSON serialization
#' @keywords internal
.prepare_stan_json_element <- function(x) {
  if (is.factor(x)) {
    x <- as.integer(x)
  } else if (is.logical(x)) {
    x <- as.integer(x)
  }
  if (is.array(x) && length(dim(x)) == 1L) {
    # Preserve 1D arrays (including length-1 Stan `array[1]` declarations) as JSON arrays.
    return(I(as.vector(x)))
  }
  if (is.array(x) && length(dim(x)) > 2L) {
    # Recursively convert >2D arrays into nested row-major lists matching Stan JSON layout.
    return(.array_to_nested_list(x))
  }
  x
}

#' Convert a >2D R array to nested lists in row-major order for Stan JSON
#' @keywords internal
.array_to_nested_list <- function(arr) {
  d <- dim(arr)
  if (length(d) == 1L) {
    return(I(as.vector(arr)))
  }
  if (length(d) == 2L) {
    return(arr)
  }
  lapply(seq_len(d[1L]), function(i) {
    slice_idx <- c(list(i), rep(list(quote(expr = )), length(d) - 1L))
    sub <- do.call(`[`, c(list(arr), slice_idx, list(drop = FALSE)))
    dim(sub) <- d[-1L]
    .array_to_nested_list(sub)
  })
}

#' Check Stan Model Syntax
#'
#' Validates Stan model code syntax using `cmdstanr` (`stanc3`) when available.
#'
#' @param model_code Character scalar containing Stan code, or path to a `.stan` file.
#' @param ... Additional arguments forwarded to `cmdstanr::check_syntax_stan_file()`
#'   or `cmdstanr::cmdstan_model()`.
#' @return Character scalar containing the validated Stan model code.
#' @export
numenomics_check_stan_syntax <- function(model_code, ...) {
  if (!is.character(model_code) || length(model_code) != 1L) {
    stop("'model_code' must be a single character string.", call. = FALSE)
  }
  if (file.exists(model_code)) {
    code <- paste(readLines(model_code, warn = FALSE), collapse = "\n")
    stan_file <- model_code
    cleanup <- FALSE
  } else {
    code <- model_code
    stan_file <- tempfile(fileext = ".stan")
    writeLines(code, con = stan_file)
    cleanup <- TRUE
  }
  if (cleanup) {
    on.exit(unlink(stan_file), add = TRUE)
  }

  if (requireNamespace("cmdstanr", quietly = TRUE)) {
    if (utils::packageVersion("cmdstanr") >= "0.9.0.9006") {
      check_syntax <- getExportedValue("cmdstanr", "check_syntax_stan_file")
      check_syntax(stan_file, quiet = TRUE, ...)
    } else {
      m <- cmdstanr::cmdstan_model(stan_file, compile = FALSE, ...)
      m$check_syntax(quiet = TRUE)
    }
  } else {
    warning(
      "Package 'cmdstanr' is not installed; Stan syntax was not checked.",
      call. = FALSE
    )
  }
  code
}

#' Compile a Stan Model to a BridgeStan Shared Library (with Content-Hashed Caching)
#'
#' Compiles Stan source code (or a `.stan` file) into a BridgeStan shared library
#' (`_model.so`) suitable for [numenomics_sample_stan_cascade()]. Models are cached
#' by content hash of the Stan source, BridgeStan version, and compiler options so
#' repeated calls reuse the compiled binary without recompiling.
#'
#' @param model_code Character scalar of Stan code (ignored if `stan_file` is supplied).
#' @param stan_file Optional path to an existing `.stan` file.
#' @param cpp_options Named list of C++ build options (default `list(stan_threads = TRUE)`
#'   so multi-chain Cascade runs lock-free in-process).
#' @param stanc_args Character vector of extra `stanc3` flags.
#' @param make_args Character vector of extra `make` flags passed to BridgeStan.
#' @param force_recompile Logical; bypass cache and force recompilation (default `FALSE`).
#' @param cache_dir Directory used to cache compiled `.stan` files and shared libraries.
#' @return An S3 object of class `"numenomics_stan_model"` containing `lib_path`,
#'   `stan_file`, `model_code`, `cpp_options`, `compiled_at`, and `is_current()`.
#' @export
numenomics_compile_stan <- function(
    model_code = NULL,
    stan_file = NULL,
    cpp_options = list(stan_threads = TRUE),
    stanc_args = character(),
    make_args = character(),
    force_recompile = FALSE,
    cache_dir = .stan_cache_dir()) {
  if (!is.null(stan_file)) {
    if (!file.exists(stan_file)) {
      stop("Stan file not found: ", stan_file, call. = FALSE)
    }
    model_code <- paste(readLines(stan_file, warn = FALSE), collapse = "\n")
  }
  if (!is.character(model_code) || length(model_code) != 1L || !nzchar(trimws(model_code))) {
    stop("Either 'model_code' or an existing 'stan_file' must be provided.", call. = FALSE)
  }

  # Inject STAN_THREADS=true when requested unless caller already passed STAN_THREADS=...
  make_args <- as.character(make_args)
  if (isTRUE(cpp_options$stan_threads) && !any(grepl("^STAN_THREADS=", make_args))) {
    make_args <- c(make_args, "STAN_THREADS=true")
  }
  if (isTRUE(cpp_options$stan_opencl) && !any(grepl("^STAN_OPENCL=", make_args))) {
    make_args <- c(make_args, "STAN_OPENCL=true")
  }
  stanc_args <- as.character(stanc_args)

  bs_version <- if (requireNamespace("bridgestan", quietly = TRUE)) {
    as.character(utils::packageVersion("bridgestan"))
  } else {
    "unknown"
  }

  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  key_file <- tempfile()
  on.exit(unlink(key_file), add = TRUE)
  writeLines(
    c(
      model_code,
      "---bridgestan_version---",
      bs_version,
      "---stanc_args---",
      stanc_args,
      "---make_args---",
      sort(make_args)
    ),
    con = key_file
  )
  hash <- unname(tools::md5sum(key_file))

  cached_stan <- file.path(cache_dir, paste0("model_", hash, ".stan"))
  # BridgeStan always emits `<stem>_model.so` on all platforms (including Windows).
  cached_lib <- file.path(cache_dir, paste0("model_", hash, "_model.so"))

  if (!isTRUE(force_recompile) && file.exists(cached_lib)) {
    return(.new_numenomics_stan_model(
      lib_path = normalizePath(cached_lib, winslash = "/", mustWork = TRUE),
      stan_file = normalizePath(cached_stan, winslash = "/", mustWork = FALSE),
      model_code = model_code,
      cpp_options = cpp_options,
      compiled_at = file.info(cached_lib)$mtime
    ))
  }

  if (!requireNamespace("bridgestan", quietly = TRUE)) {
    stop(
      "Package 'bridgestan' is required to compile Stan code for Numenomics.\n",
      "Install it with:\n",
      "  install.packages('bridgestan', repos = c('https://roualdes.github.io/bridgestan/R', getOption('repos')))\n",
      "Or pass an already-compiled BridgeStan shared library via 'lib_path'.",
      call. = FALSE
    )
  }

  writeLines(model_code, con = cached_stan)
  compiled_path <- bridgestan::compile_model(
    cached_stan,
    stanc_args = stanc_args,
    make_args = make_args
  )

  .new_numenomics_stan_model(
    lib_path = normalizePath(compiled_path, winslash = "/", mustWork = TRUE),
    stan_file = normalizePath(cached_stan, winslash = "/", mustWork = TRUE),
    model_code = model_code,
    cpp_options = cpp_options,
    compiled_at = Sys.time()
  )
}

#' Directory for compiled models, inside the session's temporary directory by default
#' @keywords internal
.stan_cache_dir <- function() {
  getOption("numenomics.stan_cache_dir", file.path(tempdir(), "numenomics_stan_cache"))
}

#' Construct a `numenomics_stan_model` S3 object
#' @keywords internal
.new_numenomics_stan_model <- function(lib_path, stan_file, model_code, cpp_options, compiled_at) {
  structure(
    list(
      lib_path = lib_path,
      stan_file = stan_file,
      model_code = model_code,
      cpp_options = cpp_options,
      compiled_at = compiled_at,
      is_current = function() is.character(lib_path) && length(lib_path) == 1L && file.exists(lib_path)
    ),
    class = "numenomics_stan_model"
  )
}

#' Compile and Sample Stan Code Directly with the Latest Numenomics Cascade Sampler
#'
#' Convenience wrapper that compiles `model_code` via [numenomics_compile_stan()]
#' (cached), serializes `data` via [numenomics_write_stan_json()], and samples with
#' [numenomics_sample_stan_cascade()].
#'
#' @param model_code Character scalar of Stan model code (or a `numenomics_stan_model`).
#' @param data Named R list of Stan data, path to a `.json` file, or `NULL`.
#' @param ... Arguments forwarded to [numenomics_sample_stan_cascade()].
#' @param compile_args Named list of arguments forwarded to [numenomics_compile_stan()].
#' @return A `numenomics_cascade_fit` object.
#' @export
numenomics_sample_stan_code <- function(model_code, data = NULL, ..., compile_args = list()) {
  if (inherits(model_code, "numenomics_stan_model")) {
    compiled <- model_code
  } else {
    compiled <- do.call(
      numenomics_compile_stan,
      c(list(model_code = model_code), compile_args)
    )
  }
  numenomics_sample_stan_cascade(lib_path = compiled, data_json = data, ...)
}
