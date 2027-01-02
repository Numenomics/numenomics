//! Cascade Certified Global Optimization C-ABI entry points.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use numenomics_algo::cascade_opt::{CascadeOptConfig, OptOracle, cascade_minimize};

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_PANIC, NUMENOMICS_OK,
    NumenomicsOptEvalFn, NumenomicsOptGradFn, NumenomicsOptIntervalFn,
};
use crate::error::{NumenomicsError, clear_out_err, write_error, write_json_cstring};

// ============================================================================
// Cascade Certified Global Optimization
// ============================================================================

struct FfiOptOracle {
    eval_fn: NumenomicsOptEvalFn,
    grad_fn: Option<NumenomicsOptGradFn>,
    interval_fn: Option<NumenomicsOptIntervalFn>,
    ctx: *mut c_void,
}

impl OptOracle for FfiOptOracle {
    fn eval_f(&mut self, x: &[f64]) -> f64 {
        let mut f = f64::INFINITY;
        // SAFETY: `x` has length `x.len()`, `f` is valid writable, `ctx` is caller-provided.
        let status = unsafe { (self.eval_fn)(x.as_ptr(), x.len(), &raw mut f, self.ctx) };
        if status == 0 && f.is_finite() {
            f
        } else {
            f64::INFINITY
        }
    }

    fn eval_grad(&mut self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
        let gfn = self.grad_fn?;
        let mut f = f64::INFINITY;
        // SAFETY: `x` and `grad` have length `x.len()`, `f` is valid writable, `ctx` is caller-provided.
        let status = unsafe { gfn(x.as_ptr(), x.len(), &raw mut f, grad.as_mut_ptr(), self.ctx) };
        if status == 0 {
            Some(f)
        } else {
            Some(f64::INFINITY)
        }
    }

    fn eval_interval(&mut self, lo: &[f64], hi: &[f64]) -> Option<(f64, f64)> {
        let ifn = self.interval_fn?;
        let mut out_lo = f64::NEG_INFINITY;
        let mut out_hi = f64::INFINITY;
        // SAFETY: `lo` and `hi` have length `lo.len()`, `out_lo` and `out_hi` are valid writable.
        let status = unsafe {
            ifn(
                lo.as_ptr(),
                hi.as_ptr(),
                lo.len(),
                &raw mut out_lo,
                &raw mut out_hi,
                self.ctx,
            )
        };
        if status == 0 {
            Some((out_lo, out_hi))
        } else {
            None
        }
    }
}

/// Run Cascade certified global minimization over the box specified in `config_json`.
///
/// - `eval_fn` is required.
/// - `grad_fn` is nullable (falls back to finite differences when null).
/// - `interval_fn` is nullable (automatically enables interval B&B when non-null).
/// - `out_best_x` is nullable (if non-null, receives `dim` coordinates of `best_x`).
/// - `out_result_json` is nullable (if non-null, receives a NUL-terminated JSON object with
///   `best_x`, `best_f`, `lower_bound`, `gap`, `certified`, `n_evals`, `n_interval_evals`,
///   `used_exact_gradient`; caller frees via [`crate::numenomics_string_free`]).
///
/// # Safety
/// - `config_json` must be a valid NUL-terminated UTF-8 C string.
/// - `eval_fn` must be a valid non-null function pointer that does not unwind.
/// - `grad_fn` and `interval_fn`, if non-null, must be valid function pointers that do not unwind.
/// - `out_best_x`, if non-null, must point to `dim` writable `double`s.
/// - `out_result_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_opt_minimize(
    config_json: *const c_char,
    eval_fn: Option<NumenomicsOptEvalFn>,
    grad_fn: Option<NumenomicsOptGradFn>,
    interval_fn: Option<NumenomicsOptIntervalFn>,
    ctx: *mut c_void,
    out_best_x: *mut f64,
    out_result_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_result_json.is_null() {
            // SAFETY: `out_result_json` is non-null.
            unsafe {
                *out_result_json = ptr::null_mut();
            }
        }
        let Some(efn) = eval_fn else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "eval_fn is null in numenomics_opt_minimize",
            );
        };
        if config_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "config_json is null in numenomics_opt_minimize",
            );
        }
        // SAFETY: `config_json` is a non-null NUL-terminated C string per caller contract.
        let cfg_str = match unsafe { CStr::from_ptr(config_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let mut config: CascadeOptConfig = match serde_json::from_str(cfg_str) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        config.has_interval_oracle = interval_fn.is_some();

        let mut oracle = FfiOptOracle {
            eval_fn: efn,
            grad_fn,
            interval_fn,
            ctx,
        };
        let opt_res = match cascade_minimize(&mut oracle, &config) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };

        if !out_best_x.is_null() {
            // SAFETY: `out_best_x` is non-null with capacity `config.dim == opt_res.best_x.len()`.
            unsafe {
                ptr::copy_nonoverlapping(opt_res.best_x.as_ptr(), out_best_x, opt_res.best_x.len());
            }
        }
        if !out_result_json.is_null() {
            return write_json_cstring(&opt_res, out_result_json, out_err);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_opt_minimize",
        )
    })
}
