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
#define NUMENOMICS_CASCADE_FORCE_NUTS       (1u << 0)
#define NUMENOMICS_CASCADE_DISABLE_FUNNEL   (1u << 1)
#define NUMENOMICS_CASCADE_REQUEST_EVIDENCE (1u << 2)

/* ========================================================================= */
/* Opaque Handles                                                            */
/* ========================================================================= */

typedef struct NumenomicsOracle NumenomicsOracle;
typedef struct NumenomicsResult NumenomicsResult;
typedef struct NumenomicsError  NumenomicsError;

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

/* ========================================================================= */
/* Result Inspection & Read-Only Buffer Views                                */
/* ========================================================================= */

void numenomics_result_free(NumenomicsResult *result);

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
