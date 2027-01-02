/*
 * numenomics.h — C ABI header for libnumenomics_ffi (ABI v1)
 *
 * Strictly matches `bindings/numenomics-ffi/src/lib.rs`.
 *
 * Safety contracts:
 * - Foreign callbacks MUST NOT unwind / throw / longjmp across `extern "C"`.
 * - CallerThreadOnly handles MUST be evaluated and freed on the registering OS thread.
 * - Exported `NumenomicsBufferView` pointers are strictly READ-ONLY (`const double *`)
 *   and remain valid after `numenomics_result_free` until `numenomics_buffer_view_release`.
 */

#ifndef NUMENOMICS_H
#define NUMENOMICS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* ABI Version & Status Codes                                                */
/* ========================================================================= */

#define NUMENOMICS_ABI_VERSION 1u

#define NUMENOMICS_OK                    0
#define NUMENOMICS_ERR_NULL_POINTER     -1
#define NUMENOMICS_ERR_MALFORMED_VTABLE -2
#define NUMENOMICS_ERR_RETAIN_FAILED    -3
#define NUMENOMICS_ERR_WRONG_THREAD     -4
#define NUMENOMICS_ERR_PLAN_VALIDATION  -5
#define NUMENOMICS_ERR_ORACLE_EVAL      -6
#define NUMENOMICS_ERR_RESULT_KIND      -7
#define NUMENOMICS_ERR_PANIC            -8
#define NUMENOMICS_ERR_INVALID_ARG      -9

/* Thread affinity discriminants */
#define NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY    0u
#define NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED 1u
#define NUMENOMICS_AFFINITY_CONCURRENT_WORKERS    2u

/* Capability bitmask flags (matches numenomics_core::oracle::CapabilitySet) */
#define NUMENOMICS_CAP_LOG_DENSITY  (1ULL << 0)
#define NUMENOMICS_CAP_CONSTRAIN    (1ULL << 1)
#define NUMENOMICS_CAP_GRAD         (1ULL << 2)
#define NUMENOMICS_CAP_HVP          (1ULL << 3)
#define NUMENOMICS_CAP_HESSIAN      (1ULL << 4)

/* Normalization provenance discriminants */
#define NUMENOMICS_NORM_EXACT        0u
#define NUMENOMICS_NORM_UNNORMALIZED 1u
#define NUMENOMICS_NORM_UNKNOWN      2u

/* Reference measure discriminants */
#define NUMENOMICS_MEASURE_LEBESGUE      0u
#define NUMENOMICS_MEASURE_COUNTING      1u
#define NUMENOMICS_MEASURE_PRODUCT_MIXED 2u

/* Foreign callback return codes */
#define NUMENOMICS_EVAL_OK              0
#define NUMENOMICS_EVAL_OUTSIDE_SUPPORT 1
#define NUMENOMICS_EVAL_DOMAIN_ERROR   -1
#define NUMENOMICS_EVAL_HOST_EXCEPTION -2
#define NUMENOMICS_EVAL_INTERRUPTED    -3

/* Cascade mode bitmask flags (matches bindings/numenomics-ffi/src/lib.rs) */
#define NUMENOMICS_CASCADE_FORCE_NUTS          (1u << 0)
#define NUMENOMICS_CASCADE_DISABLE_FUNNEL      (1u << 1)
#define NUMENOMICS_CASCADE_REQUEST_EVIDENCE    (1u << 2)
#define NUMENOMICS_CASCADE_FLAG_PROGRESS        (1u << 4)
#define NUMENOMICS_CASCADE_FLAG_DELAYED_ACCEPT  (1u << 5)
#define NUMENOMICS_CASCADE_FLAG_NO_WALNUTS      (1u << 6)
#define NUMENOMICS_CASCADE_FLAG_EXACT_CONSTANTS (1u << 7)
#define NUMENOMICS_CASCADE_FLAG_MAMS            (1u << 8)
#define NUMENOMICS_CASCADE_FLAG_MN2             (1u << 9)
#define NUMENOMICS_CASCADE_FLAG_NO_BDLR         (1u << 10)
#define NUMENOMICS_CASCADE_FLAG_WARMUP_FUNNEL   (1u << 11)

/* ========================================================================= */
/* Opaque Handles                                                            */
/* ========================================================================= */

typedef struct NumenomicsOracle    NumenomicsOracle;
typedef struct NumenomicsResult    NumenomicsResult;
typedef struct NumenomicsError     NumenomicsError;
typedef struct NumenomicsSbiModel   NumenomicsSbiModel;
typedef struct NumenomicsPrismModel NumenomicsPrismModel;
typedef struct NumenomicsPdeSolver  NumenomicsPdeSolver;

/* ========================================================================= */
/* Callback Function Pointer Types                                           */
/* ========================================================================= */

typedef int (*NumenomicsRetainContextFn)(void *context);
typedef void (*NumenomicsReleaseContextFn)(void *context);

typedef int (*NumenomicsLogDensityFn)(
    void *context,
    const double *theta,
    size_t dim,
    double *out_lp,
    uint8_t *err_buf,
    size_t err_buf_len,
    size_t *err_written
);

typedef int (*NumenomicsLogDensityGradFn)(
    void *context,
    const double *theta,
    size_t dim,
    double *out_lp,
    double *out_grad,
    uint8_t *err_buf,
    size_t err_buf_len,
    size_t *err_written
);

typedef int (*NumenomicsLogDensityHvpFn)(
    void *context,
    const double *theta,
    const double *v,
    size_t dim,
    double *out_lp,
    double *out_hvp,
    uint8_t *err_buf,
    size_t err_buf_len,
    size_t *err_written
);

typedef int (*NumenomicsLogDensityHessianFn)(
    void *context,
    const double *theta,
    size_t dim,
    double *out_lp,
    double *out_grad,
    double *out_hess,
    uint8_t *err_buf,
    size_t err_buf_len,
    size_t *err_written
);

typedef void (*NumenomicsBufferReleaseFn)(void *owner);

/* Cascade Audit oracle callback (nullable; returns 0 on finite value+grad, non-zero otherwise) */
typedef int (*NumenomicsAuditOracleFn)(
    const double *theta,
    size_t dim,
    double *out_lp,
    double *out_grad,
    void *ctx
);

/* Cascade Audit batched oracle callback (nullable; returns 0 on batch completion with -inf in
 * out_lps[i] for out-of-support rows; returns non-zero on fatal/budget abort) */
typedef int (*NumenomicsAuditOracleBatchFn)(
    const double *thetas,
    size_t n_points,
    size_t dim,
    double *out_lps,
    double *out_grads,
    void *ctx
);

/* Cascade PDE boundary callback (returns 0 on success, non-zero on error/non-finite) */
typedef int (*NumenomicsPdeBoundaryFn)(
    const double *x,
    size_t dim,
    double *out_val,
    void *ctx
);

/* Cascade PDE batched boundary callback (returns 0 on success, non-zero on error/non-finite) */
typedef int (*NumenomicsPdeBoundaryBatchFn)(
    const double *xs,
    size_t n_points,
    size_t dim,
    double *out_vals,
    void *ctx
);

/* Cascade Opt callbacks (returns 0 on success, non-zero on invalid/out-of-domain) */
typedef int (*NumenomicsOptEvalFn)(
    const double *x,
    size_t dim,
    double *out_f,
    void *ctx
);

typedef int (*NumenomicsOptGradFn)(
    const double *x,
    size_t dim,
    double *out_f,
    double *out_grad,
    void *ctx
);

typedef int (*NumenomicsOptIntervalFn)(
    const double *lo,
    const double *hi,
    size_t dim,
    double *out_lo,
    double *out_hi,
    void *ctx
);

/* ========================================================================= */
/* Structs                                                                   */
/* ========================================================================= */

typedef struct NumenomicsOracleVTable {
    size_t   struct_size;
    uint32_t abi_version;
    uint32_t affinity;
    uint64_t capabilities;
    size_t   dim;
    uint32_t normalization;
    uint32_t reference_measure;
    void    *context;
    NumenomicsRetainContextFn     retain_context;
    NumenomicsReleaseContextFn    release_context;
    NumenomicsLogDensityFn        log_density;
    NumenomicsLogDensityGradFn    log_density_grad;
    NumenomicsLogDensityHvpFn     log_density_hvp;
    NumenomicsLogDensityHessianFn log_density_hessian;
} NumenomicsOracleVTable;

typedef struct NumenomicsBufferView {
    const double             *ptr;
    size_t                    shape[3];
    size_t                    strides[3];
    void                     *owner;
    NumenomicsBufferReleaseFn release;
} NumenomicsBufferView;

/* ========================================================================= */
/* Error & String Functions                                                  */
/* ========================================================================= */

const char *numenomics_error_message(const NumenomicsError *err);
int         numenomics_error_code(const NumenomicsError *err);
void        numenomics_error_free(NumenomicsError *err);
void        numenomics_string_free(char *s);

/* ========================================================================= */
/* Oracle Lifecycle                                                          */
/* ========================================================================= */

int numenomics_oracle_register(
    const NumenomicsOracleVTable *vtable,
    NumenomicsOracle **out_oracle,
    NumenomicsError **out_err
);

int numenomics_oracle_free(
    NumenomicsOracle *oracle,
    NumenomicsError **out_err
);

/* ========================================================================= */
/* Inference Execution                                                       */
/* ========================================================================= */

int numenomics_run_nuts(
    const NumenomicsOracle *oracle,
    size_t n_chains,
    size_t n_warmup,
    size_t n_draws,
    uint64_t seed,
    NumenomicsResult **out_result,
    NumenomicsError **out_err
);

int numenomics_run_mams(
    const NumenomicsOracle *oracle,
    size_t n_chains,
    size_t n_warmup,
    size_t n_draws,
    uint64_t seed,
    NumenomicsResult **out_result,
    char **out_summary_json,
    NumenomicsError **out_err
);

int numenomics_run_importance(
    const NumenomicsOracle *oracle,
    size_t n_particles,
    uint64_t seed,
    NumenomicsResult **out_result,
    NumenomicsError **out_err
);

int numenomics_run_cascade(
    const NumenomicsOracle *oracle,
    size_t n_chains,
    size_t n_warmup,
    size_t n_draws,
    size_t max_evals,
    uint64_t seed,
    uint32_t mode_flags,
    NumenomicsResult **out_result,
    char **out_summary_json,
    NumenomicsError **out_err
);

int numenomics_run_cascade_stan(
    const char *library_path,
    const char *data_json_path, /* nullable -> empty data */
    size_t n_chains,
    size_t n_warmup,
    size_t n_draws,
    size_t max_evals,
    uint64_t seed,
    uint32_t mode_flags,
    NumenomicsResult **out_result,
    char **out_summary_json,
    NumenomicsError **out_err
);

/* ========================================================================= */
/* Simulation-Based Inference (Native Rust CascadeMdn Mixture-NPE)           */
/* ========================================================================= */

int numenomics_sbi_mdn_fit_and_sample(
    const double *train_y,
    size_t n_train,
    size_t d_y,
    const double *train_theta,
    size_t d_theta,
    const double *eval_y,
    size_t n_eval,
    size_t n_components,
    size_t hidden_dim,
    size_t max_epochs,
    size_t n_samples_per_eval,
    uint64_t seed,
    double *out_samples, /* [n_eval, n_samples_per_eval, d_theta] row-major */
    double *out_log_q,   /* nullable; [n_eval, n_samples_per_eval] */
    char **out_summary_json,
    NumenomicsError **out_err
);

int numenomics_sbi_auto_fit(
    const double *train_y,
    size_t n_train,
    size_t d_y,
    const double *train_theta,
    size_t d_theta,
    size_t n_components,
    size_t n_flow_blocks,
    size_t hidden_dim,
    size_t max_epochs,
    uint64_t seed,
    NumenomicsSbiModel **out_model,
    char **out_summary_json,
    NumenomicsError **out_err
);

int numenomics_sbi_model_sample(
    const NumenomicsSbiModel *model,
    const double *eval_y,
    size_t n_eval,
    size_t n_samples_per_eval,
    uint64_t seed,
    double *out_samples, /* [n_eval, n_samples_per_eval, d_theta] row-major */
    double *out_log_q,   /* nullable; [n_eval, n_samples_per_eval] */
    NumenomicsError **out_err
);

void numenomics_sbi_model_free(NumenomicsSbiModel *model);

int numenomics_sbi_auto_fit_and_sample(
    const double *train_y,
    size_t n_train,
    size_t d_y,
    const double *train_theta,
    size_t d_theta,
    const double *eval_y,
    size_t n_eval,
    size_t n_components,
    size_t n_flow_blocks,
    size_t hidden_dim,
    size_t max_epochs,
    size_t n_samples_per_eval,
    uint64_t seed,
    double *out_samples, /* [n_eval, n_samples_per_eval, d_theta] row-major */
    double *out_log_q,   /* nullable; [n_eval, n_samples_per_eval] */
    char **out_summary_json,
    NumenomicsError **out_err
);

int numenomics_sbi_deepset_fit_and_sample(
    const double *train_sets_flat,
    const size_t *train_set_lens,
    size_t n_train_sets,
    size_t d_x,
    const double *train_theta,
    size_t d_theta,
    const double *eval_set,
    size_t eval_set_len,
    size_t embed_dim,
    size_t summary_dim,
    size_t hidden_dim,
    size_t n_components,
    size_t max_epochs,
    size_t n_samples,
    uint64_t seed,
    double *out_samples, /* [n_samples, d_theta] row-major */
    double *out_log_q,   /* nullable; [n_samples] */
    char **out_summary_json,
    NumenomicsError **out_err
);

/* ========================================================================= */
/* Vendor-Neutral Vulkan GPU Probe & Batched Cascade JSON Execution          */
/* ========================================================================= */

int numenomics_vulkan_probe_json(
    char **out_json,
    NumenomicsError **out_err
);

int numenomics_run_vulkan_cascade_json(
    const char *spec_json,
    char **out_json,
    NumenomicsError **out_err
);

int numenomics_run_vulkan_cascade_raw(
    const char *spec_json,
    double *out_draws,           /* [n_draws * dim] row-major, or NULL if draws_cap == 0 */
    size_t draws_cap,
    double *out_log_weights,     /* [n_draws], or NULL if weights_cap == 0 */
    size_t weights_cap,
    char **out_summary_json,
    NumenomicsError **out_err
);

/* ========================================================================= */
/* Cascade Audit & Harlequin #08 Stein Control Variates                      */
/* ========================================================================= */

int numenomics_audit_probes_json(
    const double *draws,
    const double *scores,        /* nullable; [n_draws * dim] row-major */
    const double *log_weights,   /* nullable; [n_draws] */
    size_t n_draws,
    size_t dim,
    NumenomicsAuditOracleFn oracle_fn, /* nullable */
    void *oracle_ctx,
    const char *config_json,     /* nullable -> CascadeAuditConfig::default() */
    char **out_json,
    NumenomicsError **out_err
);

int numenomics_audit_probes_batch_json(
    const double *draws,
    const double *scores,        /* nullable; [n_draws * dim] row-major */
    const double *log_weights,   /* nullable; [n_draws] */
    size_t n_draws,
    size_t dim,
    NumenomicsAuditOracleBatchFn oracle_batch_fn, /* nullable */
    void *oracle_ctx,
    const char *config_json,     /* nullable -> CascadeAuditConfig::default() */
    char **out_json,
    NumenomicsError **out_err
);

int numenomics_audit_calibrate_json(
    const char *clean_probes_json,
    double target_fpr,
    char **out_calibration_json,
    NumenomicsError **out_err
);

int numenomics_audit_score_json(
    const char *calibration_json,
    const char *probes_json,
    double *out_score,
    int *out_flagged,
    NumenomicsError **out_err
);

int numenomics_stein_cv_mean(
    const double *draws,
    const double *scores,
    const double *log_weights,   /* nullable; [n_draws] */
    size_t n_draws,
    size_t dim,
    double *out_mean,            /* [dim] */
    NumenomicsError **out_err
);

/* ========================================================================= */
/* Cascade PDE (Structure Probes, Closed-Form Propagators & QMC Fallbacks)   */
/* ========================================================================= */

/*
 * Caller MUST keep `boundary_fn` and `boundary_ctx` valid for the entire
 * lifetime of `*out_solver` (until `numenomics_pde_solver_free`), as QMC and
 * quadrature paths invoke `boundary_fn` during `numenomics_pde_eval_batch`.
 */
int numenomics_pde_fit(
    const char *spec_json,
    NumenomicsPdeBoundaryFn boundary_fn,
    void *boundary_ctx,
    NumenomicsPdeSolver **out_solver,
    char **out_summary_json,     /* nullable */
    NumenomicsError **out_err
);

/*
 * Batched variant of `numenomics_pde_fit`, returning the same
 * `NumenomicsPdeSolver*` handle (compatible with `numenomics_pde_eval_batch`
 * and `numenomics_pde_solver_free`). Caller MUST keep `boundary_batch_fn` and
 * `boundary_ctx` valid for the lifetime of `*out_solver`.
 */
int numenomics_pde_fit_batch(
    const char *spec_json,
    NumenomicsPdeBoundaryBatchFn boundary_batch_fn,
    void *boundary_ctx,
    NumenomicsPdeSolver **out_solver,
    char **out_summary_json,     /* nullable */
    NumenomicsError **out_err
);

int numenomics_pde_eval_batch(
    const NumenomicsPdeSolver *solver,
    const double *xs,            /* [n_queries * dim] row-major */
    const double *ts,            /* [n_queries] */
    size_t n_queries,
    double *out_vals,            /* [n_queries] */
    NumenomicsError **out_err
);

void numenomics_pde_solver_free(NumenomicsPdeSolver *solver);

/* ========================================================================= */
/* Cascade Certified Global Optimization                                     */
/* ========================================================================= */

int numenomics_opt_minimize(
    const char *config_json,
    NumenomicsOptEvalFn eval_fn,
    NumenomicsOptGradFn grad_fn,         /* nullable */
    NumenomicsOptIntervalFn interval_fn, /* nullable */
    void *ctx,
    double *out_best_x,                  /* nullable; [dim] */
    char **out_result_json,              /* nullable */
    NumenomicsError **out_err
);

/* ========================================================================= */
/* Prism Amortized & Simulation-Based Inference                              */
/* ========================================================================= */

/* Support kind discriminants for Prism support_kinds[] */
#define NUMENOMICS_SUPPORT_UNBOUNDED     0
#define NUMENOMICS_SUPPORT_BOUNDED       1
#define NUMENOMICS_SUPPORT_LOWER_BOUNDED 2
#define NUMENOMICS_SUPPORT_UPPER_BOUNDED 3

/* Ragged observation schema discriminants for numenomics_prism_fit_sets */
#define NUMENOMICS_PRISM_SCHEMA_SET        1
#define NUMENOMICS_PRISM_SCHEMA_SEQUENCE   2
#define NUMENOMICS_PRISM_SCHEMA_NESTED_SET 3

int numenomics_prism_fit_dense(
    const double *train_y,
    size_t n_train,
    size_t d_y,
    const double *train_theta,
    size_t d_theta,
    const int32_t *support_kinds, /* nullable; [d_theta] */
    const double *support_lo,     /* nullable; [d_theta] */
    const double *support_hi,     /* nullable; [d_theta] */
    const char *config_json,      /* nullable -> budget-adaptive defaults */
    uint64_t seed,
    NumenomicsPrismModel **out_model,
    char **out_summary_json,      /* nullable */
    NumenomicsError **out_err
);

int numenomics_prism_fit_sets(
    int32_t schema_kind,          /* 1=ExchangeableSet, 2=Sequence1D */
    const double *items_flat,
    const size_t *set_offsets,    /* [n_train + 1] */
    size_t n_train,
    size_t item_dim,
    const double *train_theta,
    size_t d_theta,
    const int32_t *support_kinds, /* nullable; [d_theta] */
    const double *support_lo,     /* nullable; [d_theta] */
    const double *support_hi,     /* nullable; [d_theta] */
    const char *config_json,      /* nullable -> budget-adaptive defaults */
    uint64_t seed,
    NumenomicsPrismModel **out_model,
    char **out_summary_json,      /* nullable */
    NumenomicsError **out_err
);

int numenomics_prism_sample_dense(
    const NumenomicsPrismModel *model,
    const double *eval_y,         /* [n_eval, d_y] row-major */
    size_t n_eval,
    size_t n_samples_per_eval,
    uint64_t seed,
    double *out_samples,          /* [n_eval, n_samples_per_eval, d_theta] */
    double *out_log_q,            /* nullable; [n_eval, n_samples_per_eval] */
    double *out_ood_score,        /* nullable; [n_eval] */
    NumenomicsError **out_err
);

int numenomics_prism_sample_sets(
    const NumenomicsPrismModel *model,
    const double *items_flat,
    const size_t *set_offsets,    /* [n_eval + 1] */
    size_t n_eval,
    size_t n_samples_per_eval,
    uint64_t seed,
    double *out_samples,          /* [n_eval, n_samples_per_eval, d_theta] */
    double *out_log_q,            /* nullable; [n_eval, n_samples_per_eval] */
    double *out_ood_score,        /* nullable; [n_eval] */
    NumenomicsError **out_err
);

int numenomics_prism_log_prob_dense(
    const NumenomicsPrismModel *model,
    const double *eval_y,         /* [n_eval, d_y] row-major */
    size_t n_eval,
    const double *eval_theta,     /* [n_eval, n_points_per_eval, d_theta] */
    size_t n_points_per_eval,
    double *out_log_q,            /* [n_eval, n_points_per_eval] */
    NumenomicsError **out_err
);

int numenomics_prism_log_prob_sets(
    const NumenomicsPrismModel *model,
    const double *items_flat,
    const size_t *set_offsets,    /* [n_eval + 1] */
    size_t n_eval,
    const double *eval_theta,     /* [n_eval, n_points_per_eval, d_theta] */
    size_t n_points_per_eval,
    double *out_log_q,            /* [n_eval, n_points_per_eval] */
    NumenomicsError **out_err
);

int numenomics_prism_to_json(
    const NumenomicsPrismModel *model,
    char **out_json,
    NumenomicsError **out_err
);

int numenomics_prism_from_json(
    const char *json,
    NumenomicsPrismModel **out_model,
    NumenomicsError **out_err
);

/*
 * Zero-retrain HZ-PSIS prior-shift importance resampling from pre-drawn
 * candidates [n_candidates, d_theta] and log importance ratios [n_candidates].
 */
int numenomics_prism_prior_shift_resample(
    const double *candidates,
    const double *log_ratios,
    size_t n_candidates,
    size_t d_theta,
    size_t n_out,
    uint64_t seed,
    double *out_draws,            /* [n_out, d_theta] */
    double *out_ess,              /* non-null scalar output */
    double *out_psis_k_hat,       /* non-null scalar output (NaN if unavailable) */
    NumenomicsError **out_err
);

/*
 * Verify a canonical `.numsbi/v1` JSON artifact offline against the contract
 * verifier (`NumsbiArtifactV1::verify_contract`).
 *
 * Always writes a structured JSON receipt (`{"status":"ACCEPTED"|"REJECTED",...}`)
 * to `*out_receipt_json` on both acceptance (`NUMENOMICS_OK`) and parse/contract
 * rejection (`NUMENOMICS_ERR_INVALID_ARG`). Caller must free `*out_receipt_json`
 * via `numenomics_string_free` whenever non-null.
 */
int numenomics_sbi_verify_json(
    const char *artifact_json,
    char **out_receipt_json,
    NumenomicsError **out_err
);

/*
 * Export a frozen `NumenomicsPrismModel` handle as a contract-verified
 * `.numsbi/v1` JSON envelope. `artifact_id`, `model_id`, and `simulator_version`
 * are nullable (preserving existing provenance or using defaults); if non-null,
 * each must be non-empty after whitespace trimming.
 */
int numenomics_prism_to_numsbi_json(
    const NumenomicsPrismModel *model,
    const char *artifact_id,      /* nullable */
    const char *model_id,         /* nullable */
    const char *simulator_version,/* nullable */
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Load and contract-verify a `.numsbi/v1` `Prism` or dense `GraphIr` artifact
 * into an opaque `NumenomicsPrismModel` handle. Rejects invalid contracts and
 * unsupported/malformed payloads fail-closed, and preserves `PosteriorSampler`
 * capability guards across `numenomics_prism_log_prob_*` and
 * `numenomics_prism_sample_*`.
 */
int numenomics_prism_from_numsbi_json(
    const char *artifact_json,
    NumenomicsPrismModel **out_model,
    NumenomicsError **out_err
);

/*
 * Emit calibration, stacking, provenance, and optional dense-observation OOD
 * diagnostics as JSON (`obs_y` may be NULL only when `obs_len == 0`).
 */
int numenomics_prism_diagnose_json(
    const NumenomicsPrismModel *model,
    const double *obs_y,          /* nullable iff obs_len == 0 */
    size_t obs_len,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Fit and evaluate calibrated multi-model `PrismModelComparison` with conformal
 * all-OOD abstention (`bf_suppressed: true` and `log_bayes_factors: null` when
 * `OodAbstain`). Rejects non-`NormalizedPosterior` or malformed capabilities.
 */
int numenomics_sbi_compare_json(
    const char *request_json,
    char **out_json,
    NumenomicsError **out_err
);

/*
 * Verify an `sbi-policy/v1` (`non_fm` or `escalation`) policy JSON descriptor
 * offline, writing a structured receipt JSON (`status`, `schema`, `kind`,
 * `errors`) to `*out_receipt_json` (caller frees via `numenomics_string_free`).
 * Returns `NUMENOMICS_OK` when ACCEPTED, `NUMENOMICS_ERR_INVALID_ARG` when
 * REJECTED (still populating `*out_receipt_json`).
 */
int numenomics_sbi_verify_policy_json(
    const char *policy_json,
    char **out_receipt_json,
    NumenomicsError **out_err
);

/*
 * Compute a verified 3-tier `sbi-policy/v1` (`kind = "escalation"`) routing
 * policy JSON from diagnostics (`ood_rejected`, `has_explicit_likelihood`,
 * optional `psis_k_hat`, and tail/freeze/bridge/beta guards).
 */
int numenomics_sbi_escalate_json(
    const char *request_json,
    char **out_json,
    NumenomicsError **out_err
);

void numenomics_prism_free(NumenomicsPrismModel *model);

/* ========================================================================= */
/* Result Inspection & Read-Only Buffer Views                                */
/* ========================================================================= */

void numenomics_result_free(NumenomicsResult *result);

/*
 * Export a read-only zero-copy strided view over `ChainDraws` (column-major
 * strides `[1, n_draws, n_draws * n_chains]`) or `WeightedParticles`
 * (row-major strides `[n_params, n_params, 1]`). Consumers must index using
 * `out_view->strides`.
 */
int numenomics_result_draws_view(
    const NumenomicsResult *result,
    NumenomicsBufferView *out_view,
    NumenomicsError **out_err
);

int numenomics_result_weights_view(
    const NumenomicsResult *result,
    NumenomicsBufferView *out_view,
    NumenomicsError **out_err
);

void numenomics_buffer_view_release(NumenomicsBufferView *view);

int numenomics_result_diagnostics_json(
    const NumenomicsResult *result,
    char **out_json,
    NumenomicsError **out_err
);

size_t numenomics_result_draws_strong_count(const NumenomicsResult *result);

#ifdef __cplusplus
}
#endif

#endif /* NUMENOMICS_H */
