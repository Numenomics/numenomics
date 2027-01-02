//! Additive C-ABI PPL JSON-in / JSON-out entry points (`bindings/numenomics-ffi/src/ppl.rs`).
//!
//! Strictly matches `bindings/numenomics-ffi/include/numenomics_ppl.h`.
//!
//! Thin C-ABI transport adapter over `numenomics_lower::workflow` and
//! `numenomics_lower::tabular`: zero duplicated orchestration or math. Every `extern "C"`
//! boundary is guarded by `catch_unwind` so Rust panics never unwind into foreign runtimes.

use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use numenomics_lower::workflow::{
    WorkflowError, audit_json, check_json, explain_json, import_stan_binding_json, laplace_json,
    log_density_eval, loo_compare_json, loo_json, optimize_json, parse_sample_mode_and_options,
    pathfinder_json, predict_json, priorsense_json, sample_json, sbc_json,
};
use numenomics_lower::{
    PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions, SampleConfig, SampleOptions,
};
use numenomics_model::Outcome;
use serde_json::json;

use crate::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_ERR_PANIC, NUMENOMICS_OK, NumenomicsError, clear_out_err, write_error,
};

/// Current C-ABI version for the `numenomics_ppl_*` JSON interface.
pub const NUMENOMICS_PPL_ABI_VERSION: u32 = 1;

// ============================================================================
// C-String, Out-Pointer & Error-Mapping Helpers
// ============================================================================

fn clear_out_json(out_json: *mut *mut c_char) {
    if !out_json.is_null() {
        // SAFETY: `out_json` was verified non-null and is writable per C-ABI contract.
        unsafe {
            *out_json = ptr::null_mut();
        }
    }
}

unsafe fn read_required_str<'a>(
    ptr: *const c_char,
    label: &str,
) -> Result<&'a str, (c_int, String)> {
    if ptr.is_null() {
        return Err((
            NUMENOMICS_ERR_NULL_POINTER,
            format!("required C string `{label}` is null"),
        ));
    }
    // SAFETY: Caller guarantees `ptr` is a valid non-null NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|e| {
        (
            NUMENOMICS_ERR_INVALID_ARG,
            format!("invalid UTF-8 in `{label}`: {e}"),
        )
    })
}

unsafe fn read_optional_str<'a>(
    ptr: *const c_char,
    label: &str,
) -> Result<Option<&'a str>, (c_int, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees non-null `ptr` is a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|e| {
        (
            NUMENOMICS_ERR_INVALID_ARG,
            format!("invalid UTF-8 in `{label}`: {e}"),
        )
    })?;
    Ok(Some(s))
}

fn write_raw_json_string(
    s: String,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    if out_json.is_null() {
        return write_error(
            out_err,
            NUMENOMICS_ERR_NULL_POINTER,
            "required `out_json` pointer is null",
        );
    }
    let Ok(cstr) = CString::new(s) else {
        return write_error(
            out_err,
            NUMENOMICS_ERR_INVALID_ARG,
            "serialized JSON contains interior NUL byte",
        );
    };
    // SAFETY: `out_json` is non-null and writable; caller owns returned pointer until `numenomics_ppl_string_free`.
    unsafe {
        *out_json = cstr.into_raw();
    }
    NUMENOMICS_OK
}

fn map_workflow_err(err: WorkflowError) -> (c_int, String) {
    match err {
        WorkflowError::InvalidInput(msg) => (NUMENOMICS_ERR_INVALID_ARG, msg),
        WorkflowError::Runtime(msg) => (NUMENOMICS_ERR_ORACLE_EVAL, msg),
    }
}

fn run_json_ffi(
    fn_name: &str,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
    body: impl FnOnce() -> Result<String, (c_int, String)>,
) -> c_int {
    clear_out_err(out_err);
    clear_out_json(out_json);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                format!("required `out_json` pointer is null in {fn_name}"),
            );
        }
        match body() {
            Ok(s) => write_raw_json_string(s, out_json, out_err),
            Err((code, msg)) => write_error(out_err, code, msg),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(out_err, NUMENOMICS_ERR_PANIC, format!("panic in {fn_name}"))
    })
}

// ============================================================================
// Exported C-ABI PPL Functions
// ============================================================================

/// Free a NUL-terminated UTF-8 JSON string returned by any `numenomics_ppl_*` function.
/// Passing `NULL` is a safe no-op.
///
/// # Safety
/// `s` must be null or a pointer previously returned via `out_json` by a `numenomics_ppl_*`
/// function and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_string_free(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !s.is_null() {
            // SAFETY: `s` was allocated via `CString::into_raw` in `write_raw_json_string`.
            unsafe {
                drop(CString::from_raw(s));
            }
        }
    }));
}

/// Parse, lower, and Pass-0 statically validate a `.num` source string, returning JSON.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `model_name` must be null or a valid NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_check(
    source: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_check", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        check_json(src, model).map_err(map_workflow_err)
    })
}

/// Compile a `.num` model, replay all rewrite certificates, and return the `explain()` JSON report.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_explain(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    optimize: u8,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_explain", out_json, out_err, || {
        if optimize > 7 {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                format!("`optimize` level must be in 0..=7, got {optimize}"),
            ));
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        explain_json(src, data_str, model, optimize).map_err(map_workflow_err)
    })
}

/// Replay rewrite certificates and run the differential Bayes-factorization audit
/// via `numenomics_lower::audit_plan`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_audit(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_audit", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        audit_json(src, data_str, model).map_err(map_workflow_err)
    })
}

/// Compile, certify, and sample a `.num` model via the default Cascade engine,
/// returning a serialized `numfit/v1` JSON artifact.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_sample(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    // SAFETY: Caller upholds all pointer contracts; `ptr::null()` selects default `"cascade"` mode.
    unsafe {
        numenomics_ppl_sample_with_mode(
            source,
            data_json,
            model_name,
            ptr::null(),
            chains,
            warmup,
            draws,
            seed,
            out_json,
            out_err,
        )
    }
}

/// Compile, certify, and run inference on a `.num` model under an explicit mode
/// (`"cascade"` [default], `"nuts"`, `"pathfinder"`, `"laplace"`, or `"optimize"`),
/// returning a serialized `numfit/v1` JSON artifact.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json`, `model_name`, and `mode` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_sample_with_mode(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    mode: *const c_char,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_sample_with_mode", out_json, out_err, || {
        if chains == 0 {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "`chains` must be >= 1 in numenomics_ppl_sample".to_owned(),
            ));
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        // SAFETY: `mode` is nullable or valid NUL-terminated UTF-8.
        let mode_str = unsafe { read_optional_str(mode, "mode") }?.unwrap_or("cascade");
        let (inf_mode, target_ess, target_ess_config) =
            parse_sample_mode_and_options(mode_str, draws)
                .map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e))?;

        let sample_opts = SampleOptions {
            n_chains: chains,
            n_warmup: warmup,
            n_draws: draws,
            seed,
            mode: inf_mode,
            target_ess,
            target_ess_config,
        };
        sample_json(src, data_str, model, &sample_opts).map_err(map_workflow_err)
    })
}

/// Compute an L-BFGS MAP (`jacobian != 0`) or constrained penalized-MLE (`jacobian == 0`)
/// point estimate over a `.num` model, returning serialized `OptimizeResult` JSON.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_optimize(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    jacobian: c_int,
    max_iters: usize,
    grad_tol: f64,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_optimize", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        let defaults = PplOptimizeOptions::default();
        let opts = PplOptimizeOptions {
            jacobian: jacobian != 0,
            max_iters: if max_iters == 0 {
                defaults.max_iters
            } else {
                max_iters
            },
            grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
                grad_tol
            } else {
                defaults.grad_tol
            },
            seed,
        };
        optimize_json(src, data_str, model, &opts).map_err(map_workflow_err)
    })
}

/// Compute a Laplace Gaussian approximation at the MAP mode over a `.num` model
/// (unconditionally including the Pass 6 support bijector log-Jacobian), returning a
/// serialized `numfit/v1` JSON artifact with `log_det_cov`, `hessian_method`,
/// `hessian_regularized`, and (when normalization provenance is `Exact`, optimization
/// converged, and `-H(q*)` is unregularized strictly SPD) `laplace_log_z`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_laplace(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    draws: usize,
    max_iters: usize,
    grad_tol: f64,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_laplace", out_json, out_err, || {
        if draws == 0 {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "`draws` must be >= 1 in numenomics_ppl_laplace".to_owned(),
            ));
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        let defaults = PplLaplaceOptions::default();
        let opts = PplLaplaceOptions {
            n_draws: draws,
            seed,
            max_iters: if max_iters == 0 {
                defaults.max_iters
            } else {
                max_iters
            },
            grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
                grad_tol
            } else {
                defaults.grad_tol
            },
        };
        laplace_json(src, data_str, model, &opts).map_err(map_workflow_err)
    })
}

/// Run multi-path Pathfinder with PSIS resampling over a `.num` model, returning a
/// serialized `numfit/v1` JSON artifact with `pareto_k` and `elbo`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_pathfinder(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    paths: usize,
    draws: usize,
    draws_per_path: usize,
    max_evals_per_path: usize,
    seed: u64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_pathfinder", out_json, out_err, || {
        if draws == 0 {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "`draws` must be >= 1 in numenomics_ppl_pathfinder".to_owned(),
            ));
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        let defaults = PplPathfinderOptions::default();
        let opts = PplPathfinderOptions {
            n_paths: if paths == 0 { defaults.n_paths } else { paths },
            n_draws: draws,
            draws_per_path,
            max_evals_per_path,
            seed,
        };
        pathfinder_json(src, data_str, model, &opts).map_err(map_workflow_err)
    })
}

/// Translate supported Stan / `brms` `.stan` source into canonical `.num` and IR metadata JSON.
///
/// # Safety
/// - `stan_source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `module_name` and `model_name` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_import_stan(
    stan_source: *const c_char,
    module_name: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_import_stan", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let stan = unsafe { read_required_str(stan_source, "stan_source") }?;
        // SAFETY: `module_name` is nullable or valid NUL-terminated UTF-8.
        let module = unsafe { read_optional_str(module_name, "module_name") }?;
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        import_stan_binding_json(stan, module, model).map_err(map_workflow_err)
    })
}

/// Evaluate the exact joint constrained log-density `log p(params, data)` via
/// `numenomics_ref::RefInterpreter::eval_log_density`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `data_json`, `params_json`, and `model_name` must be null or valid NUL-terminated UTF-8.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_log_density(
    source: *const c_char,
    data_json: *const c_char,
    params_json: *const c_char,
    model_name: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_log_density", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `params_json` is nullable or valid NUL-terminated UTF-8.
        let params_str = unsafe { read_optional_str(params_json, "params_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;

        let outcome =
            log_density_eval(src, data_str, params_str, model).map_err(map_workflow_err)?;
        let doc = match outcome {
            Outcome::Finite(lp) => json!({
                "ok": true,
                "outcome": "finite",
                "log_density": lp,
            }),
            Outcome::OutsideSupport => json!({
                "ok": true,
                "outcome": "outside_support",
                "log_density": null,
            }),
            Outcome::Fault {
                site,
                kind,
                message,
            } => json!({
                "ok": false,
                "outcome": "fault",
                "site": site.to_string(),
                "fault_kind": kind.to_string(),
                "message": message,
            }),
        };
        serde_json::to_string(&doc).map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e.to_string()))
    })
}

/// Compute PSIS-LOO-CV and WAIC diagnostics from a serialized `numfit/v1` artifact and data JSON
/// via `numenomics_lower::compute_loo`.
///
/// # Safety
/// - `fit_json` must be a valid non-null NUL-terminated UTF-8 JSON string (`numfit/v1`).
/// - `data_json` must be null or a valid NUL-terminated UTF-8 JSON string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_loo(
    fit_json: *const c_char,
    data_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_loo", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let fit_str = unsafe { read_required_str(fit_json, "fit_json") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        loo_json(fit_str, data_str).map_err(map_workflow_err)
    })
}

/// Compare multiple PSIS-LOO results and compute Yao et al. (2018) Bayesian stacking weights
/// via `numenomics_lower::loo_compare` and `numenomics_lower::stacking_weights`.
///
/// # Safety
/// - `named_loos_json` must be a valid non-null NUL-terminated UTF-8 JSON string (either a JSON
///   object `{"m1": {...}, ...}` or an array `[{"name": "m1", "loo": {...}}, ...]`).
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_loo_compare(
    named_loos_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_loo_compare", out_json, out_err, || {
        // SAFETY: Caller passes a valid NUL-terminated C string per header contract.
        let loos_str = unsafe { read_required_str(named_loos_json, "named_loos_json") }?;
        loo_compare_json(loos_str).map_err(map_workflow_err)
    })
}

/// Compute Kallioinen et al. (2024) `priorsense` power-scaling prior/likelihood sensitivity
/// diagnostics via `numenomics_lower::power_scale_sensitivity`.
///
/// # Safety
/// - `fit_json` must be a valid non-null NUL-terminated UTF-8 JSON string (`numfit/v1`).
/// - `data_json` must be null or a valid NUL-terminated UTF-8 JSON string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_priorsense(
    fit_json: *const c_char,
    data_json: *const c_char,
    alpha: f64,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_priorsense", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let fit_str = unsafe { read_required_str(fit_json, "fit_json") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        priorsense_json(fit_str, data_str, alpha).map_err(map_workflow_err)
    })
}

/// Evaluate out-of-sample posterior predictions (`linpred`, `epred`, or `predict`) from a
/// serialized `numfit/v1` artifact via `numenomics_lower::predict_with_kind`.
///
/// # Safety
/// - `fit_json` must be a valid non-null NUL-terminated UTF-8 JSON string (`numfit/v1`).
/// - `newdata_json` and `kind` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_predict(
    fit_json: *const c_char,
    newdata_json: *const c_char,
    allow_new_levels: c_int,
    seed: u64,
    kind: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_predict", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let fit_str = unsafe { read_required_str(fit_json, "fit_json") }?;
        // SAFETY: `newdata_json` is nullable or valid NUL-terminated UTF-8.
        let newdata_raw =
            unsafe { read_optional_str(newdata_json, "newdata_json") }?.unwrap_or("{}");
        // SAFETY: `kind` is nullable or valid NUL-terminated UTF-8.
        let kind_str = unsafe { read_optional_str(kind, "kind") }?.unwrap_or("predict");
        predict_json(
            fit_str,
            newdata_raw,
            Some(allow_new_levels != 0),
            seed,
            kind_str,
        )
        .map_err(map_workflow_err)
    })
}

/// Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior & Posterior SBC)
/// via `numenomics_lower::run_sbc` and `numenomics_lower::run_posterior_sbc`.
///
/// # Safety
/// - `source` must be a valid non-null NUL-terminated UTF-8 `.num` source string.
/// - `data_json`, `model_name`, `primed_bounds_json`, and `mode` must be null or valid
///   NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_ppl_sbc(
    source: *const c_char,
    data_json: *const c_char,
    model_name: *const c_char,
    sims: usize,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    primed_bounds_json: *const c_char,
    mode: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_sbc", out_json, out_err, || {
        if sims == 0 {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "`sims` must be >= 1 in numenomics_ppl_sbc".to_owned(),
            ));
        }
        if chains == 0 {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "`chains` must be >= 1 in numenomics_ppl_sbc".to_owned(),
            ));
        }
        if draws == 0 {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "`draws` must be >= 1 in numenomics_ppl_sbc".to_owned(),
            ));
        }
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: `data_json` is nullable or valid NUL-terminated UTF-8.
        let data_str = unsafe { read_optional_str(data_json, "data_json") }?.unwrap_or("{}");
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        // SAFETY: `primed_bounds_json` is nullable or valid NUL-terminated UTF-8.
        let primed_raw = unsafe { read_optional_str(primed_bounds_json, "primed_bounds_json") }?;
        // SAFETY: `mode` is nullable or valid NUL-terminated UTF-8.
        let mode_str = unsafe { read_optional_str(mode, "mode") }?.unwrap_or("prior");

        let sample = SampleConfig {
            n_chains: chains,
            n_warmup: warmup,
            n_draws: draws,
            seed,
        };
        sbc_json(
            src, data_str, model, sims, sample, primed_raw, mode_str, false,
        )
        .map_err(map_workflow_err)
    })
}

/// Bind a typed columnar tabular JSON payload (`{"__numenomics_tabular__": true, ...}`)
/// against a `.num` model's declared data signature via `numenomics_lower::bind_tabular_payload_json`.
///
/// # Safety
/// - `source` and `tabular_json` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `model_name` and `column_map_json` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_bind_tabular(
    source: *const c_char,
    tabular_json: *const c_char,
    model_name: *const c_char,
    column_map_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi("numenomics_ppl_bind_tabular", out_json, out_err, || {
        // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
        let src = unsafe { read_required_str(source, "source") }?;
        // SAFETY: Caller passes valid NUL-terminated C string per header contract.
        let payload = unsafe { read_required_str(tabular_json, "tabular_json") }?;
        // SAFETY: `model_name` is nullable or valid NUL-terminated UTF-8.
        let model = unsafe { read_optional_str(model_name, "model_name") }?;
        // SAFETY: `column_map_json` is nullable or valid NUL-terminated UTF-8.
        let col_map = unsafe { read_optional_str(column_map_json, "column_map_json") }?;
        numenomics_lower::bind_tabular_payload_json(payload, src, model, col_map)
            .map_err(|msg| (NUMENOMICS_ERR_INVALID_ARG, msg))
    })
}

/// Bind a typed columnar tabular JSON payload as out-of-sample `newdata` against a `numfit/v1`
/// JSON artifact and optional training `known_encodings_json`.
///
/// # Safety
/// - `fit_json` and `tabular_json` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `column_map_json` and `known_encodings_json` must be null or valid NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_ppl_bind_tabular_predict(
    fit_json: *const c_char,
    tabular_json: *const c_char,
    column_map_json: *const c_char,
    known_encodings_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    run_json_ffi(
        "numenomics_ppl_bind_tabular_predict",
        out_json,
        out_err,
        || {
            // SAFETY: Caller passes valid NUL-terminated C strings per header contract.
            let fit_str = unsafe { read_required_str(fit_json, "fit_json") }?;
            // SAFETY: Caller passes valid NUL-terminated C string per header contract.
            let payload = unsafe { read_required_str(tabular_json, "tabular_json") }?;
            // SAFETY: `column_map_json` is nullable or valid NUL-terminated UTF-8.
            let col_map = unsafe { read_optional_str(column_map_json, "column_map_json") }?;
            // SAFETY: `known_encodings_json` is nullable or valid NUL-terminated UTF-8.
            let known = unsafe { read_optional_str(known_encodings_json, "known_encodings_json") }?;
            numenomics_lower::bind_tabular_predict_payload_json(fit_str, payload, col_map, known)
                .map_err(|msg| (NUMENOMICS_ERR_INVALID_ARG, msg))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numenomics_string_free;
    use numenomics_lower::{InferenceMode, TargetEssExtensionMode, TargetEssTopologyPreference};
    use serde_json::Value;

    fn call_explain(src: &str, data_json: &str) -> Value {
        let c_src = CString::new(src).expect("src cstr");
        let c_data = CString::new(data_json).expect("data cstr");
        let mut out_json: *mut c_char = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        // SAFETY: Valid C strings and writable out pointers.
        let rc = unsafe {
            numenomics_ppl_explain(
                c_src.as_ptr(),
                c_data.as_ptr(),
                ptr::null(),
                6,
                &raw mut out_json,
                &raw mut out_err,
            )
        };
        assert_eq!(rc, NUMENOMICS_OK, "explain failed with code {rc}");
        assert!(out_err.is_null());
        assert!(!out_json.is_null());
        // SAFETY: `out_json` is a NUL-terminated UTF-8 string allocated by `numenomics_ppl_explain`.
        let text = unsafe { CStr::from_ptr(out_json) }
            .to_str()
            .expect("utf8")
            .to_owned();
        // SAFETY: Freed via matching FFI destructor.
        unsafe {
            numenomics_string_free(out_json);
        }
        serde_json::from_str(&text).expect("valid explain json")
    }

    #[test]
    fn ffi_explain_reports_unconstrained_structured_reduced_dim_and_v010_digests() {
        let structured_src = r"
model structured_dims[K5, K4, K3]() {
    p: simplex[K5] ~ dirichlet(ones(K5))
    L: chol_corr[K4] ~ lkj_corr_chol(2.0)
    S: spd[K3] ~ flat()
    z: zero_sum[K5] ~ normal(0.0, 1.0)
}
";
        let structured_data = r#"{"dims":{"K5":5,"K4":4,"K3":3}}"#;
        let doc = call_explain(structured_src, structured_data);
        assert_eq!(doc["orig_dim"], 35);
        assert_eq!(doc["reduced_dim"], 20);
        assert_eq!(doc["certificates_verified"], 0);
        assert!(
            doc["explain"]
                .as_str()
                .unwrap_or("")
                .contains("35 → 20 sampling dimensions"),
            "explain header mismatch: {}",
            doc["explain"]
        );

        let conj_src = r"
model efron_morris[N](at_bats: int[N], hits: int[N]) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)
    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
";
        let conj_data = r#"{"dims":{"N":4},"at_bats":[45,45,45,45],"hits":[18,17,16,15]}"#;
        let conj_doc = call_explain(conj_src, conj_data);
        assert_eq!(conj_doc["orig_dim"], 6);
        assert_eq!(conj_doc["reduced_dim"], 2);
        assert_eq!(conj_doc["certificates_verified"], 1);
        let decisions = conj_doc["decisions"].as_array().expect("decisions array");
        let conj_decision = decisions
            .iter()
            .find(|d| d["rule"] == "pass4.conjugate_beta_binomial" && d["status"] == "fired")
            .expect("expected fired pass4.conjugate_beta_binomial decision");
        let digest = conj_decision["certificate_digest"]
            .as_str()
            .expect("v0.10.0 conjugate decision must emit non-null certificate_digest");
        assert_eq!(digest.len(), 64, "expected 64-hex digest, got {digest}");
    }

    #[test]
    fn ffi_sample_json_options_fail_closed_and_allow_zero_draws_with_target_ess() {
        // Valid JSON options with draws == 0 are accepted when target_ess is set.
        let (mode, te, cfg) = parse_sample_mode_and_options(
            r#"{"mode":"cascade","target_ess":400,"target_ess_mode":"discard-and-double","topology":"auto"}"#,
            0,
        )
        .expect("valid target_ess JSON options with draws=0 must succeed");
        assert_eq!(mode, InferenceMode::Cascade);
        assert_eq!(te, Some(400));
        let cfg = cfg.expect("TargetEssConfig present");
        assert_eq!(cfg.target_ess, 400);
        assert_eq!(cfg.extension_mode, TargetEssExtensionMode::DiscardAndDouble);
        assert_eq!(cfg.topology, TargetEssTopologyPreference::Auto);

        // Plain mode with draws == 0 must still be rejected.
        assert!(parse_sample_mode_and_options("cascade", 0).is_err());
        assert!(parse_sample_mode_and_options(r#"{"mode":"cascade"}"#, 0).is_err());

        // Misspelled / unknown keys fail closed via deny_unknown_fields.
        let err_typo = parse_sample_mode_and_options(r#"{"target_es":400}"#, 200)
            .expect_err("misspelled key target_es must fail closed");
        assert!(err_typo.contains("unknown field"));

        // Wrong types fail closed (negative int, string for u64, int for mode string).
        assert!(parse_sample_mode_and_options(r#"{"target_ess":-1}"#, 200).is_err());
        assert!(parse_sample_mode_and_options(r#"{"target_ess":"400"}"#, 200).is_err());
        assert!(parse_sample_mode_and_options(r#"{"target_ess_mode":123}"#, 200).is_err());

        // Incompatible mode + target_ess rejected as invalid argument (before sampling).
        let err_mode = parse_sample_mode_and_options(r#"{"mode":"nuts","target_ess":400}"#, 200)
            .expect_err("nuts + target_ess must fail closed");
        assert!(err_mode.contains("cascade"));

        // Out-of-gate target_ess (< 100) rejected cleanly.
        assert!(parse_sample_mode_and_options(r#"{"target_ess":50}"#, 200).is_err());
    }
}
