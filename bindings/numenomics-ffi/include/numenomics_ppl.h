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
 * certified Cascade/NUTS pipeline (`numenomics_lower::sample_posterior`),
 * returning a self-contained `numfit/v1` JSON artifact.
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

#ifdef __cplusplus
}
#endif

#endif /* NUMENOMICS_PPL_H */
