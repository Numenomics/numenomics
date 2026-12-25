# `x ~ normal(mu, 1)` as a BridgeStan library in C, and a script in place of `stanc` that prints the
# intermediate representation of `x ~ std_normal()`.
whitebox_setup <- function(mu, dir) {
  c_src <- '
#include <stdbool.h>
#include <stdlib.h>
typedef struct { int dummy; } bs_model;
typedef struct { int dummy; } bs_rng;
int bs_major_version = 2;
int bs_minor_version = 9;
int bs_patch_version = 0;
const char* bs_name(const bs_model* m) { return "mock"; }
const char* bs_model_info(const bs_model* m) { return "STAN_THREADS=true\\nBRIDGESTAN_AD_HESSIAN=false\\n"; }
bs_model* bs_model_construct(const char* d, unsigned int s, char** e) { return calloc(1, sizeof(bs_model)); }
void bs_model_destruct(bs_model* m) { free(m); }
void bs_free_error_msg(char* msg) { free(msg); }
bs_rng* bs_rng_construct(unsigned int s, char** e) { return calloc(1, sizeof(bs_rng)); }
void bs_rng_destruct(bs_rng* r) { free(r); }
int bs_param_unc_num(const bs_model* m) { return 1; }
const char* bs_param_unc_names(const bs_model* m) { return "x"; }
int bs_param_num(const bs_model* m, bool tp, bool gq) { return 1; }
const char* bs_param_names(const bs_model* m, bool tp, bool gq) { return "x"; }
int bs_log_density(const bs_model* m, bool p, bool j, const double* t, double* lp, char** e) {
  *lp = -0.5 * (t[0] - MU) * (t[0] - MU); return 0;
}
int bs_log_density_gradient(const bs_model* m, bool p, bool j, const double* t, double* lp, double* g, char** e) {
  g[0] = MU - t[0]; return bs_log_density(m, p, j, t, lp, e);
}
int bs_log_density_hessian(const bs_model* m, bool p, bool j, const double* t, double* lp, double* g, double* h, char** e) {
  h[0] = -1; return bs_log_density_gradient(m, p, j, t, lp, g, e);
}
int bs_log_density_hvp(const bs_model* m, bool p, bool j, const double* t, const double* v, double* lp, double* h, char** e) {
  h[0] = -v[0]; return bs_log_density(m, p, j, t, lp, e);
}
int bs_param_constrain(const bs_model* m, bool tp, bool gq, const double* u, double* t, bs_rng* r, char** e) {
  t[0] = u[0]; return 0;
}
int bs_param_unconstrain(const bs_model* m, const double* t, double* u, char** e) { u[0] = t[0]; return 0; }
'
  mir <- "((functions_block ()) (input_vars ()) (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Default))
   (TargetPE (FunApp (StanLib std_normal_lpdf (FnLpdf true)) ((Var x))))))
 (output_vars
  ((x <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters)
    (out_trans Identity))))))"
  at <- function(name) file.path(dir, name)
  writeLines(c_src, at("mock.c"))
  writeLines(mir, at("out.mir"))
  writeLines(c("#!/bin/sh", sprintf("cat '%s'", at("out.mir"))), at("stanc"))
  Sys.chmod(at("stanc"), "755")
  writeLines("parameters { real x; } model { x ~ std_normal(); }", at("model.stan"))
  lib <- at(paste0("mock", mu, "_model.so"))
  args <- c("-shared", "-fPIC", paste0("-DMU=", mu), at("mock.c"), "-o", lib)
  stopifnot(system2(Sys.which("cc"), args) == 0L)
  numenomics:::.new_numenomics_stan_model(
    lib, at("model.stan"), "", list(), Sys.time()
  )
}

test_that("a compiled Stan model is sampled on its own density only if that agrees with the library", {
  skip_on_os("windows")
  skip_if(!nzchar(Sys.which("cc")), "no C compiler")
  dir <- tempfile("whitebox_")
  dir.create(dir)
  old_stanc <- Sys.getenv("NUMENOMICS_STANC", NA)
  old_options <- options(numenomics.stan_cache_dir = file.path(dir, "cache"))
  on.exit({
    unlink(dir, recursive = TRUE)
    options(old_options)
    if (is.na(old_stanc)) Sys.unsetenv("NUMENOMICS_STANC") else Sys.setenv(NUMENOMICS_STANC = old_stanc)
  })
  Sys.setenv(NUMENOMICS_STANC = file.path(dir, "stanc"))
  run <- function(model, ...) {
    numenomics_sample_stan_cascade(model, n_chains = 2L, draws_per_chain = 500L, seed = 4, cores = 2L, ...)
  }

  same <- whitebox_setup(0, dir)
  fit <- run(same)
  expect_true(fit$diagnostics$compiled_density_active)
  # lp__ comes from the library, whichever density was sampled.
  x <- as.numeric(fit$draws[, , "x"])
  expect_equal(as.numeric(fit$draws[, , "lp__"]), -0.5 * x^2)

  black_box <- run(same, whitebox = FALSE)
  expect_false(black_box$diagnostics$compiled_density_active)
  expect_length(black_box$diagnostics$notes, length(run(same$lib_path)$diagnostics$notes))

  # The program says N(0, 1), the library N(3, 1): the draws are the black-box draws.
  other <- whitebox_setup(3, dir)
  fit <- run(other)
  expect_false(fit$diagnostics$compiled_density_active)
  expect_match(fit$diagnostics$notes, "density not used", all = FALSE)
  expect_equal(mean(fit$draws[, , "x"]), 3, tolerance = 0.1)

  # A program that cannot be lifted (missing file).
  other$stan_file <- file.path(dir, "gone.stan")
  fit <- run(other)
  expect_match(fit$diagnostics$notes, "black-box run: cannot read", all = FALSE)
  expect_identical(as.numeric(fit$draws), as.numeric(run(other, whitebox = FALSE)$draws))

  # Missing / empty Stan source (`NULL`, `""`, `NA_character_`) -> clean black-box fallback.
  bb_other <- run(other, whitebox = FALSE)
  for (empty_src in list(NULL, "", NA_character_)) {
    m_empty <- other
    m_empty$stan_file <- empty_src
    fit_empty <- run(m_empty)
    expect_false(fit_empty$diagnostics$compiled_density_active)
    expect_identical(as.numeric(fit_empty$draws), as.numeric(bb_other$draws))
  }

  # Malformed Stan syntax (`stanc` exits non-zero) -> clean black-box fallback.
  bad_stanc <- file.path(dir, "bad_stanc")
  writeLines(c("#!/bin/sh", "echo 'Syntax error in bad.stan' >&2", "exit 1"), bad_stanc)
  Sys.chmod(bad_stanc, "755")
  Sys.setenv(NUMENOMICS_STANC = bad_stanc)
  bad_model <- same
  bad_model$stan_file <- file.path(dir, "bad.stan")
  writeLines("parameters { invalid syntax", bad_model$stan_file)
  fit_bad <- run(bad_model)
  expect_false(fit_bad$diagnostics$compiled_density_active)
  expect_match(fit_bad$diagnostics$notes, "black-box run: stanc failed", all = FALSE)
  expect_identical(as.numeric(fit_bad$draws), as.numeric(black_box$draws))
})
