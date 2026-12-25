test_that("variable name normalization converts BridgeStan dot-indexing to brackets", {
  norm <- numenomics:::.normalize_stan_var_names
  expect_equal(
    norm(c("b_Intercept", "b.1", "b.2", "r_1_1.2.3", "sigma", "lp__", "already[1,2]")),
    c("b_Intercept", "b[1]", "b[2]", "r_1_1[2,3]", "sigma", "lp__", "already[1,2]")
  )
  expect_equal(norm(character(0)), character(0))
})

test_that("Stan parameter dimension parsing and exclude filtering match brms expectations", {
  parse_dims <- numenomics:::.parse_stan_par_dims
  filter_excl <- numenomics:::.filter_excluded_params

  fnames <- c(
    "b_Intercept",
    "b.1", "b.2",
    "r_1_1.1.1", "r_1_1.2.1", "r_1_1.1.2", "r_1_1.2.2",
    "sigma",
    "lp__"
  )
  parsed <- parse_dims(fnames)
  expect_equal(parsed$model_pars, c("b_Intercept", "b", "r_1_1", "sigma", "lp__"))
  expect_equal(parsed$par_dims$b_Intercept, integer(0))
  expect_equal(parsed$par_dims$b, 2L)
  expect_equal(parsed$par_dims$r_1_1, c(2L, 2L))
  expect_equal(parsed$par_dims$sigma, integer(0))
  expect_equal(parsed$par_dims$lp__, integer(0))

  keep_base <- filter_excl(fnames, exclude = c("r_1_1"))
  expect_equal(parsed$fnames[keep_base], c("b_Intercept", "b[1]", "b[2]", "sigma", "lp__"))

  keep_elem <- filter_excl(fnames, exclude = c("b[2]"))
  expect_false("b[2]" %in% parsed$fnames[keep_elem])
  expect_true("b[1]" %in% parsed$fnames[keep_elem])
})

test_that("vectorized name normalization and dim parsing match reference on all edge cases", {
  norm <- numenomics:::.normalize_stan_var_names
  parse_dims <- numenomics:::.parse_stan_par_dims

  ref_norm <- function(names) {
    if (length(names) == 0L) return(character(0))
    vapply(names, function(nm) {
      if (grepl("\\[", nm, perl = TRUE)) return(nm)
      m <- regexec("^([^.]+)\\.([0-9]+(?:\\.[0-9]+)*)$", nm, perl = TRUE)
      parts <- regmatches(nm, m)[[1L]]
      if (length(parts) == 3L) {
        paste0(parts[2L], "[", gsub("\\.", ",", parts[3L], fixed = FALSE), "]")
      } else {
        nm
      }
    }, character(1), USE.NAMES = FALSE)
  }

  ref_parse <- function(fnames) {
    fnames <- ref_norm(as.character(fnames))
    n <- length(fnames)
    if (n == 0L) {
      return(list(
        fnames = character(0),
        base_names = character(0),
        model_pars = character(0),
        par_dims = list()
      ))
    }
    base_names <- character(n)
    par_dims <- list()
    model_pars <- character(0)
    for (i in seq_len(n)) {
      nm <- fnames[i]
      m <- regexec("^([^\\[]+)\\[([0-9,]+)\\]$", nm, perl = TRUE)
      parts <- regmatches(nm, m)[[1L]]
      if (length(parts) == 3L) {
        base <- parts[2L]
        idx <- as.integer(strsplit(parts[3L], ",", fixed = TRUE)[[1L]])
        base_names[i] <- base
        if (!(base %in% model_pars)) {
          model_pars <- c(model_pars, base)
          par_dims[[base]] <- idx
        } else {
          cur <- par_dims[[base]]
          if (length(cur) == length(idx)) {
            par_dims[[base]] <- pmax(cur, idx)
          }
        }
      } else {
        base_names[i] <- nm
        if (!(nm %in% model_pars)) {
          model_pars <- c(model_pars, nm)
          par_dims[[nm]] <- integer(0)
        }
      }
    }
    list(fnames = fnames, base_names = base_names, model_pars = model_pars, par_dims = par_dims)
  }

  cases <- list(
    character(0),
    c("lp__"),
    c(k1 = "b.1", k2 = "sigma"),
    c(
      "sigma", "lp__", "b_Intercept",
      "b.3", "b.1", "b.2", "b.3",
      "a[2,3,1]", "a[1,4,2]", "a[2,1,5]",
      "r_group[1,Intercept]", "r_group[2,Slope]",
      "dotted.non.num.1", "already[1.2]",
      "mixed_s", "mixed_s[2]",
      "mixed_r[2]", "mixed_r[3,4]",
      "mixed_i[4]", "mixed_i"
    )
  )
  for (tc in cases) {
    expect_identical(norm(tc), ref_norm(tc))
    expect_identical(parse_dims(tc), ref_parse(tc))
  }
})

test_that("numenomics_write_stan_json serializes brms-like standata lists", {
  sdata <- structure(
    list(
      N = 3L,
      Y = c(1.5, 2.0, 3.5),
      K = 1L,
      X = matrix(c(1, 2, 3), nrow = 3L, ncol = 1L),
      arr1 = array(42L, dim = 1L),
      grp = factor(c("a", "b", "a"))
    ),
    class = c("standata", "list")
  )

  tmp <- tempfile(fileext = ".json")
  on.exit(unlink(tmp), add = TRUE)
  out_path <- numenomics_write_stan_json(sdata, file = tmp)
  expect_true(file.exists(out_path))

  parsed <- jsonlite::fromJSON(out_path, simplifyVector = FALSE)
  expect_equal(parsed$N, 3L)
  expect_equal(length(parsed$Y), 3L)
  expect_equal(length(parsed$arr1), 1L)
  expect_equal(parsed$arr1[[1L]], 42L)
  expect_equal(unlist(parsed$grp), c(1L, 2L, 1L))
})

test_that("numenomics_sample_golden_cascade runs latest Cascade and produces draws_array + diagnostics", {
  fit <- numenomics_sample_golden_cascade(
    target = "standard_normal",
    dim = 3L,
    n_chains = 2L,
    draws_per_chain = 100L,
    warmup_frac = 0.25,
    max_evals = 0,
    seed = 42,
    parallel_chains = TRUE,
    include_lp = TRUE
  )

  expect_s3_class(fit, "numenomics_cascade_fit")
  expect_s3_class(fit, "numenomics_fit")
  expect_false(fit$abstained)
  expect_true(posterior::is_draws_array(fit$draws))
  expect_equal(dim(fit$draws), c(100L, 2L, 4L))
  expect_true("lp__" %in% posterior::variables(fit$draws))
  expect_true(is.list(fit$diagnostics))
  expect_equal(fit$diagnostics$n_chains, 2L)
  expect_equal(fit$diagnostics$draws_per_chain, 100L)

  # Deterministic reproducibility with identical seed
  fit2 <- numenomics_sample_golden_cascade(
    target = "standard_normal",
    dim = 3L,
    n_chains = 2L,
    draws_per_chain = 100L,
    warmup_frac = 0.25,
    max_evals = 0,
    seed = 42,
    parallel_chains = TRUE,
    include_lp = TRUE
  )
  expect_equal(as.numeric(fit$draws), as.numeric(fit2$draws))
})

test_that(".build_stanfit_components produces a complete brms-compatible stanfit structure", {
  fit <- numenomics_sample_golden_cascade(
    target = "standard_normal",
    dim = 2L,
    n_chains = 2L,
    draws_per_chain = 40L,
    seed = 7,
    include_lp = TRUE
  )

  comp <- numenomics:::.build_stanfit_components(
    draws = fit$draws,
    diagnostics = fit$diagnostics,
    model_name = fit$model_name,
    seed = fit$seed,
    iter = 80L,
    warmup = 40L,
    thin = 1L
  )

  expect_equal(comp$model_name, "standard_normal")
  expect_equal(comp$mode, 0L)
  expect_equal(comp$sim$chains, 2L)
  expect_equal(comp$sim$n_save, c(40L, 40L))
  expect_equal(length(comp$sim$samples), 2L)
  expect_true("lp__" %in% comp$sim$fnames_oi)
  expect_equal(length(comp$stan_args), 2L)
  expect_equal(length(comp$stan_args[[1L]]$time_info), 4L)
  expect_equal(comp$stan_args[[1L]]$control, list())
  # Cascade does not fabricate HMC-only per-draw sampler_params columns
  expect_equal(attr(comp$sim$samples[[1L]], "sampler_params"), list())

  # Divergence count is surfaced via warning (never invented per-draw flags)
  diag_div <- fit$diagnostics
  diag_div$n_divergent <- 5L
  expect_warning(
    numenomics:::.build_stanfit_components(
      draws = fit$draws,
      diagnostics = diag_div,
      model_name = fit$model_name
    ),
    "5 divergent transitions"
  )

  # Empty model mode (used by brms for chains = 0)
  comp_empty <- numenomics:::.build_stanfit_components(
    draws = fit$draws,
    diagnostics = fit$diagnostics,
    empty = TRUE
  )
  expect_equal(comp_empty$sim, list())
})

test_that("numenomics_brms_fit validates arguments and rejects mistyped library paths", {
  expect_error(
    numenomics_brms_fit("model.stan", list(), algorithm = "meanfield"),
    "not supported"
  )
  expect_error(
    numenomics_brms_fit("model.stan", list(), future = TRUE),
    "not supported"
  )
  expect_error(
    numenomics_brms_fit("/nonexistent/path/model_model.so", list(), iter = 10L, warmup = 5L),
    "BridgeStan shared library not found"
  )
  expect_error(
    numenomics_brms_fit("model.stan", list(), iter = 2L, warmup = 1L),
    "at least 2 post-warmup draws"
  )
})

test_that("numenomics_sample_stan_cascade constrains TP/GQ and normalizes names on a BridgeStan .so", {
  skip_on_os("windows")
  cc <- Sys.which("cc")
  skip_if(!nzchar(cc), "C compiler not available for mock BridgeStan test")

  c_src <- '
#include <stdbool.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

typedef struct { int dummy; } bs_model;
typedef struct { uint32_t state; } bs_rng;

int bs_major_version = 2;
int bs_minor_version = 9;
int bs_patch_version = 0;

const char* bs_name(const bs_model* m) { (void)m; return "mock_brms_model"; }
const char* bs_model_info(const bs_model* m) {
  (void)m;
  return "STAN_THREADS=true\\nBRIDGESTAN_AD_HESSIAN=false\\n";
}
bs_model* bs_model_construct(const char* data, unsigned int seed, char** err) {
  (void)data; (void)seed; (void)err;
  return (bs_model*)calloc(1, sizeof(bs_model));
}
void bs_model_destruct(bs_model* m) { free(m); }
void bs_free_error_msg(char* msg) { free(msg); }

bs_rng* bs_rng_construct(unsigned int seed, char** err) {
  (void)err;
  bs_rng* r = (bs_rng*)calloc(1, sizeof(bs_rng));
  r->state = seed ? seed : 1u;
  return r;
}
void bs_rng_destruct(bs_rng* r) { free(r); }

int bs_param_unc_num(const bs_model* m) { (void)m; return 2; }
const char* bs_param_unc_names(const bs_model* m) { (void)m; return "b.1,log_sigma"; }

int bs_param_num(const bs_model* m, bool include_tp, bool include_gq) {
  (void)m;
  return 2 + (include_tp ? 1 : 0) + (include_gq ? 1 : 0);
}
const char* bs_param_names(const bs_model* m, bool include_tp, bool include_gq) {
  (void)m;
  if (include_tp && include_gq) return "b.1,sigma,tp_val,gq_val";
  if (include_tp) return "b.1,sigma,tp_val";
  if (include_gq) return "b.1,sigma,gq_val";
  return "b.1,sigma";
}

int bs_log_density(const bs_model* m, bool propto, bool jacobian,
                   const double* theta, double* lp, char** err) {
  (void)m; (void)propto; (void)jacobian; (void)err;
  *lp = -0.5 * (theta[0] * theta[0] + theta[1] * theta[1]);
  return 0;
}
int bs_log_density_gradient(const bs_model* m, bool propto, bool jacobian,
                            const double* theta, double* lp, double* grad, char** err) {
  (void)m; (void)propto; (void)jacobian; (void)err;
  *lp = -0.5 * (theta[0] * theta[0] + theta[1] * theta[1]);
  grad[0] = -theta[0];
  grad[1] = -theta[1];
  return 0;
}
int bs_log_density_hessian(const bs_model* m, bool propto, bool jacobian,
                           const double* theta, double* lp, double* grad,
                           double* hess, char** err) {
  bs_log_density_gradient(m, propto, jacobian, theta, lp, grad, err);
  hess[0] = -1.0; hess[1] = 0.0; hess[2] = 0.0; hess[3] = -1.0;
  return 0;
}
int bs_log_density_hvp(const bs_model* m, bool propto, bool jacobian,
                       const double* theta, const double* v,
                       double* lp, double* hvp, char** err) {
  (void)m; (void)propto; (void)jacobian; (void)err;
  *lp = -0.5 * (theta[0] * theta[0] + theta[1] * theta[1]);
  hvp[0] = -v[0];
  hvp[1] = -v[1];
  return 0;
}
int bs_param_constrain(const bs_model* m, bool include_tp, bool include_gq,
                       const double* theta_unc, double* theta, bs_rng* rng, char** err) {
  (void)m; (void)err;
  int idx = 0;
  theta[idx++] = theta_unc[0];
  theta[idx++] = exp(theta_unc[1]);
  if (include_tp) {
    theta[idx++] = theta_unc[0] + 10.0;
  }
  if (include_gq) {
    uint32_t s = rng ? (rng->state = rng->state * 1664525u + 1013904223u) : 0u;
    theta[idx++] = (double)(s & 0xffffu) / 65536.0;
  }
  return 0;
}
int bs_param_unconstrain(const bs_model* m, const double* theta, double* theta_unc, char** err) {
  (void)m; (void)err;
  theta_unc[0] = theta[0];
  theta_unc[1] = log(theta[1]);
  return 0;
}
'
  tmp_dir <- tempfile("mock_bs_")
  dir.create(tmp_dir)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)
  src_file <- file.path(tmp_dir, "mock.c")
  so_file <- file.path(tmp_dir, "mock_model.so")
  writeLines(c_src, src_file)
  status <- system2(cc, c("-shared", "-fPIC", "-O2", src_file, "-lm", "-o", so_file))
  expect_equal(status, 0L)

  fit <- numenomics_sample_stan_cascade(
    lib_path = so_file,
    data_json = list(N = 1L),
    n_chains = 2L,
    draws_per_chain = 60L,
    seed = 123,
    include_tp = TRUE,
    include_gq = TRUE,
    include_lp = TRUE
  )

  expect_s3_class(fit, "numenomics_cascade_fit")
  expect_equal(fit$model_name, "mock_brms_model")
  expect_equal(
    posterior::variables(fit$draws),
    c("b[1]", "sigma", "tp_val", "gq_val", "lp__")
  )
  expect_equal(dim(fit$draws), c(60L, 2L, 5L))

  # Verify constrained transform: sigma = exp(theta_unc[2]) > 0, tp_val = b[1] + 10
  b1 <- as.numeric(fit$draws[, , "b[1]"])
  sigma <- as.numeric(fit$draws[, , "sigma"])
  tp_val <- as.numeric(fit$draws[, , "tp_val"])
  gq_val <- as.numeric(fit$draws[, , "gq_val"])
  expect_true(all(sigma > 0))
  expect_equal(tp_val, b1 + 10, tolerance = 1e-12)
  expect_true(all(gq_val >= 0 & gq_val <= 1))
  expect_gt(length(unique(gq_val)), 5L)

  # Also verify include_tp = FALSE, include_gq = FALSE, include_lp = FALSE
  fit_p <- numenomics_sample_stan_cascade(
    lib_path = so_file,
    n_chains = 2L,
    draws_per_chain = 30L,
    seed = 123,
    include_tp = FALSE,
    include_gq = FALSE,
    include_lp = FALSE
  )
  expect_equal(posterior::variables(fit_p$draws), c("b[1]", "sigma"))

  # Generated quantities must be bit-identical between sequential (cores = 1) and parallel (cores = 2)
  fit_seq <- numenomics_sample_stan_cascade(
    lib_path = so_file,
    n_chains = 2L,
    draws_per_chain = 40L,
    seed = 999,
    parallel_chains = FALSE,
    cores = 1L,
    include_tp = TRUE,
    include_gq = TRUE,
    include_lp = TRUE
  )
  fit_par <- numenomics_sample_stan_cascade(
    lib_path = so_file,
    n_chains = 2L,
    draws_per_chain = 40L,
    seed = 999,
    parallel_chains = TRUE,
    cores = 2L,
    include_tp = TRUE,
    include_gq = TRUE,
    include_lp = TRUE
  )
  expect_identical(as.numeric(fit_seq$draws[, , "gq_val"]), as.numeric(fit_par$draws[, , "gq_val"]))
  expect_identical(as.numeric(fit_seq$draws), as.numeric(fit_par$draws))

  # Verify numenomics_brms_fit(chains = 0) and seed = NULL when rstan is available
  if (requireNamespace("rstan", quietly = TRUE)) {
    sf_empty <- numenomics_brms_fit(
      model = so_file,
      sdata = list(N = 1L),
      chains = 0L,
      seed = NULL,
      silent = 2
    )
    expect_s4_class(sf_empty, "stanfit")
    expect_equal(sf_empty@sim, list())
  }
})

test_that("brm_cascade end-to-end integration works when brms, rstan, and bridgestan are installed", {
  skip_if_not_installed("brms")
  skip_if_not_installed("rstan")
  skip_if_not_installed("bridgestan")

  set.seed(1)
  df <- data.frame(x = rnorm(30), g = factor(rep(1:5, each = 6)))
  df$y <- 1 + 2 * df$x + rnorm(30, 0, 0.5)

  expect_error(brm_cascade(y ~ x, data = df, backend = "rstan"), "Do not pass 'backend'")
  expect_error(brm_cascade(y ~ x, data = df, algorithm = "meanfield"), "not supported")

  fit_empty <- brm_cascade(y ~ x, data = df, empty = TRUE, silent = 2)
  expect_s3_class(fit_empty, "brmsfit")

  fit <- brm_cascade(
    y ~ x + (1 | g),
    data = df,
    save_pars = brms::save_pars(group = FALSE),
    chains = 2L,
    iter = 200L,
    warmup = 100L,
    cores = 2L,
    seed = 42,
    silent = 2
  )
  expect_s3_class(fit, "brmsfit")
  expect_true(is.list(attr(fit, "numenomics_diagnostics")))
  expect_false(any(grepl("^r_g\\[", posterior::variables(fit))))
  expect_error(stats::update(fit, prior = brms::set_prior("normal(0, 1)", class = "b")))
})
