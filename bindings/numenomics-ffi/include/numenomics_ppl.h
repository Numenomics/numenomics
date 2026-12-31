/*
 * numenomics_ppl.h — C ABI header for Numenomics PPL JSON-in / JSON-out operations
 *
 * Strictly matches `bindings/numenomics-ffi/src/ppl.rs`.
 *
 * Safety & Ownership Contract:
 * - Every `extern "C"` entry point wraps its Rust body in `std::panic::catch_unwind`;
 *   panics never unwind across FFI and instead return `NUMENOMICS_ERR_PANIC` (`-8`)
 *   with `*out_err` populated.
 * - On entry, `*out_json` (if non-NULL) and `*out_err` (if non-NULL) are cleared to NULL.
 * - On `NUMENOMICS_OK` (`0`): `*out_json` is a non-NULL, heap-allocated, NUL-terminated
 *   UTF-8 JSON string owned by the caller. The caller MUST release it with
 *   `numenomics_ppl_string_free(*out_json)`. `*out_err` is NULL.
 * - On any non-zero status code: `*out_json` is NULL, and `*out_err` (if non-NULL) holds
 *   a heap-allocated `NumenomicsError*` owned by the caller. Inspect it via
 *   `numenomics_error_message` / `numenomics_error_code` and free it via
 *   `numenomics_error_free`.
 * - Multi-dimensional numeric arrays passed inside `data_json` or `params_json` use
 *   row-major element order (either flat 1-D arrays or rectangular nested JSON arrays,
 *   which are flattened in row-major order). Column-major hosts such as Julia MUST
 *   transpose/permute multi-dimensional arrays into row-major order before serializing.
 */

#ifndef NUMENOMICS_PPL_H
#define NUMENOMICS_PPL_H

#include <stddef.h>
#include <stdint.h>

#include "numenomics.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* PPL ABI Version                                                           */
/* ========================================================================= */

#define NUMENOMICS_PPL_ABI_VERSION 1u

/* ========================================================================= */
/* Memory Management                                                         */
/* ========================================================================= */

/*
 * Free a NUL-terminated UTF-8 JSON string returned via `out_json` by any
 * `numenomics_ppl_*` function. Passing NULL is a safe no-op.
 */
void numenomics_ppl_string_free(char *s);

/* ========================================================================= */
/* `.num` Checking, Explanation, Auditing, Sampling, Evaluation & Import     */
/* ========================================================================= */

/*
 * Parse, lower, and Pass-0 statically validate a `.num` source string.
 *
 * - `source`: required non-NULL NUL-terminated UTF-8 `.num` source text.
 * - `model_name`: nullable; selects a specific model when the source defines
 *   multiple `model` blocks.
 * - `out_json`: required non-NULL out-pointer receiving a JSON object:
 *     - Valid model: `{"ok": true, "model": ..., "module": ..., "hash": ...,
 *       "model_hash": ..., "dims": [...], "data_vars": ..., "params": ...,
 *       "deterministics": ..., "factors": ..., "emits": ...}`
 *     - Parse/lower/check failure: returns `NUMENOMICS_OK` with
 *       `{"ok": false, "stage": "parse"|"lower"|"check", "diagnostics": [...]}`.
 * - `out_err`: nullable out-pointer for FFI/argument/panic errors.
 */
int numenomics_ppl_check(
    const char *source,
    const char *model_name,      /* nullable */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Compile a `.num` model with optimization level `optimize` (0..=6), replay all
 * rewrite certificates via `numenomics_lower::replay_plan_certificates`, and
 * return a JSON explanation report.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON object supplying `dims`
 *   and/or data variables so `orig_dim`, `reduced_dim`, and `explain` reflect
 *   concrete problem sizes.
 * - `model_name`: nullable model selector.
 * - `optimize`: optimization level (`0` disables rewrites, `6` enables full
 *   Pass 0..6 stack).
 * - `out_json`: required non-NULL out-pointer receiving JSON with keys
 *   `model`, `optimize`, `model_hash`, `orig_dim`, `reduced_dim`,
 *   `compile_us`, `certificates_verified`, `explain`, and `decisions`.
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_explain(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    uint8_t optimize,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Replay all compiler rewrite certificates and run the differential
 * Bayes-factorization audit against the zero-shared-kernel Reference
 * Interpreter via `numenomics_lower::audit_plan`.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `model_name`: nullable model selector.
 * - `out_json`: required non-NULL out-pointer receiving serialized `AuditReport`
 *   JSON (`ok`, `model`, `model_hash`, `passed`, `max_diff`, `tolerance`,
 *   `certificates_verified`, `certificates`, `receipt`).
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_audit(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Format, compile, replay certificates, and sample a `.num` model using the
 * default certified Cascade engine, returning a self-contained `numfit/v1`
 * JSON artifact.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `model_name`: nullable model selector.
 * - `chains`: number of Markov chains (must be >= 1).
 * - `warmup`: number of warmup iterations per chain.
 * - `draws`: number of post-warmup draws per chain (must be >= 1).
 * - `seed`: deterministic 64-bit RNG seed.
 * - `out_json`: required non-NULL out-pointer receiving `numfit/v1` JSON.
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_sample(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    size_t chains,
    size_t warmup,
    size_t draws,
    uint64_t seed,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Format, compile, replay certificates, and run inference on a `.num` model
 * under an explicit `mode` (`"cascade"` [default], `"nuts"`, `"pathfinder"`,
 * `"laplace"`, or `"optimize"`/`"map"`), returning a `numfit/v1` JSON artifact.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `model_name`: nullable model selector.
 * - `mode`: nullable (defaults to `"cascade"`).
 * - `chains`: number of chains (must be >= 1).
 * - `warmup`: target warmup/adaptation iterations per chain. For `"nuts"`, each
 *   chain runs exactly `warmup` warmup transitions. For `"cascade"`, `warmup`
 *   (when > 0) is forwarded as the per-chain adaptation target (`>= 200` for
 *   `AdaptiveWalnuts`); Cascade may exit early on smooth targets, add capped
 *   disagreement windows, or run `0` warmup chain transitions on direct
 *   non-MCMC / frozen-IMH / constant-Hessian routes. Persisted `NumFit.warmup`
 *   records the actual warmup transitions executed per chain (alongside
 *   `warmup_evals`).
 * - `draws`: draws per chain (must be >= 1).
 * - `seed`: deterministic 64-bit RNG seed.
 * - `out_json`: required non-NULL out-pointer receiving `numfit/v1` JSON.
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_sample_with_mode(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    const char *mode,            /* nullable -> "cascade" */
    size_t chains,
    size_t warmup,
    size_t draws,
    uint64_t seed,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Compute an L-BFGS MAP (`jacobian != 0`) or constrained penalized-MLE
 * (`jacobian == 0`) point estimate over a `.num` model, preserving Pass 3/4/5
 * conditional reconstruction and `emit` evaluation.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `model_name`: nullable model selector.
 * - `jacobian`: non-zero includes Pass 6 support Jacobian (MAP); `0` omits it (MLE).
 * - `max_iters`: maximum L-BFGS iterations (`0` uses default `500`).
 * - `grad_tol`: Euclidean gradient convergence tolerance (`<= 0` uses default `1e-8`).
 * - `seed`: deterministic 64-bit RNG seed.
 * - `out_json`: required non-NULL out-pointer receiving serialized `OptimizeResult` JSON.
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_optimize(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    int jacobian,
    size_t max_iters,            /* 0 -> default (500) */
    double grad_tol,             /* <= 0 -> default (1e-8) */
    uint64_t seed,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Compute a Laplace Gaussian approximation at the MAP mode using exact AD HVP
 * (falling back to central finite differences) and draw constrained samples with
 * Pass 3/4/5 conditional reconstruction and `emit` evaluation.
 *
 * Laplace unconditionally includes the Pass 6 support bijector log-Jacobian so
 * unconstrained draws transform back to the true constrained posterior measure.
 * `laplace_log_z` is populated only when normalization provenance is `Exact`,
 * MAP optimization converged, and `-H(q*)` is unregularized strictly SPD.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `model_name`: nullable model selector.
 * - `draws`: number of Gaussian draws (must be >= 1).
 * - `max_iters`: maximum L-BFGS iterations (`0` uses default `500`).
 * - `grad_tol`: gradient convergence tolerance (`<= 0` uses default `1e-8`).
 * - `seed`: deterministic 64-bit RNG seed.
 * - `out_json`: required non-NULL out-pointer receiving `numfit/v1` JSON with
 *   `log_det_cov`, `hessian_method`, `hessian_regularized`, and (when sound)
 *   `laplace_log_z`.
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_laplace(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    size_t draws,
    size_t max_iters,            /* 0 -> default (500) */
    double grad_tol,             /* <= 0 -> default (1e-8) */
    uint64_t seed,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Run multi-path Pathfinder with PSIS importance resampling over a `.num` model,
 * preserving Pass 3/4/5 conditional reconstruction and `emit` evaluation.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `model_name`: nullable model selector.
 * - `paths`: number of independent Pathfinder paths (`0` uses default `4`).
 * - `draws`: number of PSIS-resampled posterior draws (must be >= 1).
 * - `draws_per_path`: candidate draws per path (`0` = automatic).
 * - `max_evals_per_path`: target evaluation cap per path (`0` = automatic).
 * - `seed`: deterministic 64-bit RNG seed.
 * - `out_json`: required non-NULL out-pointer receiving `numfit/v1` JSON with
 *   `pareto_k` and `elbo`.
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_pathfinder(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    size_t paths,                /* 0 -> default (4) */
    size_t draws,
    size_t draws_per_path,       /* 0 -> auto */
    size_t max_evals_per_path,   /* 0 -> auto */
    uint64_t seed,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Translate supported Stan / `brms` `.stan` source into canonical `.num` source
 * and compiled IR metadata via `numenomics_stan_import::import_stan`.
 *
 * - `stan_source`: required non-NULL Stan source string.
 * - `module_name`: nullable `.num` module header name.
 * - `model_name`: nullable `.num` model name (defaults to `"stan_model"`).
 * - `out_json`: required non-NULL out-pointer receiving JSON with keys
 *   `model_name`, `module`, `model_hash`, `num_source`, `warnings`, `evidence`.
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_import_stan(
    const char *stan_source,
    const char *module_name,     /* nullable */
    const char *model_name,      /* nullable -> "stan_model" */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Evaluate the exact joint constrained log-density `log p(params, data)` of a
 * `.num` model directly through the zero-shared-kernel Reference Interpreter
 * (`numenomics_ref::RefInterpreter::eval_log_density`).
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `params_json`: nullable (defaults to `"{}"`); JSON object mapping parameter
 *   names to scalar or row-major array values (continuous reals or 0-based
 *   discrete finite indices).
 * - `model_name`: nullable model selector.
 * - `out_json`: required non-NULL out-pointer receiving JSON:
 *     - Finite: `{"ok": true, "outcome": "finite", "log_density": <double>}`
 *     - Outside support: `{"ok": true, "outcome": "outside_support", "log_density": null}`
 *     - Fault: `{"ok": false, "outcome": "fault", "fault_kind": ..., "message": ...}`
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_log_density(
    const char *source,
    const char *data_json,       /* nullable -> "{}" */
    const char *params_json,     /* nullable -> "{}" */
    const char *model_name,      /* nullable */
    char **out_json,
    NumenomicsError **out_err
);

/* ========================================================================= */
/* Post-Fit Workflow Diagnostics, Prediction & Calibration                   */
/* ========================================================================= */

/*
 * Compute PSIS-LOO-CV and WAIC diagnostics from a serialized `numfit/v1` JSON
 * artifact and observed data bindings via `numenomics_lower::compute_loo`.
 *
 * - `fit_json`: required non-NULL `numfit/v1` JSON string.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `out_json`: required non-NULL out-pointer receiving serialized `LooResult`
 *   JSON (`model_name`, `n_draws`, `n_obs`, `elpd_loo`, `se_elpd_loo`,
 *   `p_loo`, `elpd_waic`, `p_waic`, `max_pareto_k`, `n_k_good`, `n_k_ok`,
 *   `n_k_bad`, `n_k_very_bad`, `pointwise_elpd`, `pointwise_pareto_k`).
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_loo(
    const char *fit_json,
    const char *data_json,       /* nullable -> "{}" */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Compare multiple PSIS-LOO results and compute Yao et al. (2018) Bayesian
 * stacking weights via `numenomics_lower::loo_compare` and
 * `numenomics_lower::stacking_weights`.
 *
 * - `named_loos_json`: required non-NULL JSON string, either a JSON object
 *   `{"model_a": <LooResult>, "model_b": <LooResult>}` or a JSON array
 *   `[{"name": "model_a", "loo": <LooResult>}, ...]`.
 * - `out_json`: required non-NULL out-pointer receiving JSON with keys
 *   `comparison` (ranked array of `LooCompareRow`) and `stacking_weights`
 *   (object mapping model names to simplex weights summing to 1).
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_loo_compare(
    const char *named_loos_json,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Compute Kallioinen et al. (2024) `priorsense` power-scaling prior and
 * likelihood sensitivity diagnostics via `numenomics_lower::power_scale_sensitivity`.
 *
 * - `fit_json`: required non-NULL `numfit/v1` JSON string.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data bindings.
 * - `alpha`: power-scaling exponent (must be finite and > 1.0; typical default `1.05`).
 * - `out_json`: required non-NULL out-pointer receiving serialized
 *   `PowerScaleResult` JSON (`model_name`, `alpha`, `n_draws`, `params`, ...).
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_priorsense(
    const char *fit_json,
    const char *data_json,       /* nullable -> "{}" */
    double alpha,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Evaluate out-of-sample posterior predictions (`"linpred"`, `"epred"`, or
 * `"predict"`) from a serialized `numfit/v1` artifact via
 * `numenomics_lower::predict_with_kind`.
 *
 * - `fit_json`: required non-NULL `numfit/v1` JSON string.
 * - `newdata_json`: nullable (defaults to `"{}"`); JSON object with new
 *   covariate/index/dimension bindings.
 * - `allow_new_levels`: non-zero enables fresh random-effect draws for unseen
 *   `Set`-dim group levels; `0` rejects unseen levels.
 * - `seed`: deterministic 64-bit Philox PRNG seed.
 * - `kind`: nullable (defaults to `"predict"`); `"linpred"`, `"epred"`, or `"predict"`.
 * - `out_json`: required non-NULL out-pointer receiving serialized
 *   `PredictResult` JSON (`kind`, `model_name`, `observed_var`, `n_draws`,
 *   `n_obs`, `n_seen_groups`, `n_unseen_groups_drawn`, `summaries`, `draws`).
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_predict(
    const char *fit_json,
    const char *newdata_json,    /* nullable -> "{}" */
    int allow_new_levels,
    uint64_t seed,
    const char *kind,            /* nullable -> "predict" */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior
 * & Posterior SBC) via `numenomics_lower::run_sbc` and
 * `numenomics_lower::run_posterior_sbc`.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `data_json`: nullable (defaults to `"{}"`); JSON data/dimension bindings.
 * - `model_name`: nullable model selector.
 * - `sims`: number of SBC simulation replications (must be >= 1).
 * - `chains`: number of Markov chains per simulation (must be >= 1).
 * - `warmup`: warmup iterations per chain.
 * - `draws`: post-warmup draws per chain (must be >= 1).
 * - `seed`: deterministic 64-bit root PRNG seed.
 * - `primed_bounds_json`: nullable JSON object `{"param": [lo, hi], ...}` with
 *   finite `lo < hi` for Primed-Prior SBC (only supported when `mode` is `"prior"`).
 * - `mode`: nullable (defaults to `"prior"`); `"prior"` or `"posterior"`.
 * - `out_json`: required non-NULL out-pointer receiving serialized `SbcReport`
 *   JSON (`mode`, `model_name`, `model_hash`, `n_sims`, `n_failed_sims`,
 *   `total_divergences`, `primed_acceptance_rate`, `min_log_gamma`, `passed`,
 *   `quantities`, ...).
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_sbc(
    const char *source,
    const char *data_json,          /* nullable -> "{}" */
    const char *model_name,         /* nullable */
    size_t sims,
    size_t chains,
    size_t warmup,
    size_t draws,
    uint64_t seed,
    const char *primed_bounds_json, /* nullable */
    const char *mode,               /* nullable -> "prior" */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Bind a typed columnar tabular JSON payload (`{"__numenomics_tabular__": true, ...}`)
 * directly against a `.num` model's declared data signature.
 *
 * Strictly encodes categorical/string columns ONLY for `index[Group][Obs]` hierarchical
 * group declarations (deterministic 0-based `0..G-1` indices + `group_encodings` /
 * `dim_encodings` metadata) and rejects automatic contrast coding for continuous or
 * design-matrix predictors.
 *
 * - `source`: required non-NULL `.num` source text.
 * - `tabular_json`: required non-NULL typed columnar JSON payload.
 * - `model_name`: nullable model selector.
 * - `column_map_json`: nullable JSON object mapping model variable names to column name(s).
 * - `out_json`: required non-NULL out-pointer receiving `TabularImportResult` JSON
 *   (`data_json`, `dims`, `group_encodings`, `dim_encodings`, `warnings`, `n_rows`, `columns`).
 * - `out_err`: nullable error out-pointer.
 */
int numenomics_ppl_bind_tabular(
    const char *source,
    const char *tabular_json,
    const char *model_name,         /* nullable */
    const char *column_map_json,    /* nullable */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Bind a typed columnar tabular JSON payload as out-of-sample `newdata` against a
 * persisted `numfit/v1` artifact and optional training `known_dim_encodings` JSON.
 */
int numenomics_ppl_bind_tabular_predict(
    const char *fit_json,
    const char *tabular_json,
    const char *column_map_json,        /* nullable */
    const char *known_encodings_json,   /* nullable */
    char **out_json,
    NumenomicsError **out_err
);

#ifdef __cplusplus
}
#endif

#endif /* NUMENOMICS_PPL_H */
