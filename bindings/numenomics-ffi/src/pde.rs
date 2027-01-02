//! Cascade PDE solver handle and batch evaluation C-ABI entry points.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use numenomics_algo::cascade_pde::{
    CascadePdeSolver, CascadePdeSpec, PdeBoundary, PdeKind, PdeMethod,
};
use serde::Serialize;

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_ERR_PANIC, NUMENOMICS_OK, NumenomicsPdeBoundaryBatchFn, NumenomicsPdeBoundaryFn,
    checked_slice,
};
use crate::error::{NumenomicsError, clear_out_err, write_error, write_json_cstring};

// ============================================================================
// Cascade PDE (Opaque Solver Handle + Batch Evaluation)
// ============================================================================

struct FfiPdeBoundary {
    func: NumenomicsPdeBoundaryFn,
    ctx: *mut c_void,
    last_err: Arc<AtomicI32>,
}

impl FfiPdeBoundary {
    fn eval(&self, x: &[f64]) -> f64 {
        if self.last_err.load(Ordering::Relaxed) != 0 {
            return f64::NAN;
        }
        let mut val = f64::NAN;
        // SAFETY: `x` has length `x.len()`, `val` is valid writable, and caller guarantees
        // `func` and `ctx` remain valid for the lifetime of `NumenomicsPdeSolver`.
        let status = unsafe { (self.func)(x.as_ptr(), x.len(), &raw mut val, self.ctx) };
        if status == 0 {
            val
        } else {
            let _ = self
                .last_err
                .compare_exchange(0, status, Ordering::Relaxed, Ordering::Relaxed);
            f64::NAN
        }
    }
}

impl PdeBoundary for FfiPdeBoundary {
    fn eval_batch(&mut self, xs: &[f64], n_points: usize, dim: usize, out_vals: &mut [f64]) {
        for i in 0..n_points {
            out_vals[i] = self.eval(&xs[i * dim..(i + 1) * dim]);
        }
    }
}

// SAFETY: Access to `FfiPdeBoundary` is serialized by the `Mutex` inside `NumenomicsPdeSolver`.
unsafe impl Send for FfiPdeBoundary {}

struct FfiPdeBoundaryBatch {
    func: NumenomicsPdeBoundaryBatchFn,
    ctx: *mut c_void,
    last_err: Arc<AtomicI32>,
}

impl PdeBoundary for FfiPdeBoundaryBatch {
    fn eval_batch(&mut self, xs: &[f64], n_points: usize, dim: usize, out_vals: &mut [f64]) {
        if n_points == 0 {
            return;
        }
        out_vals[..n_points].fill(f64::NAN);
        if self.last_err.load(Ordering::Relaxed) != 0 {
            return;
        }
        // SAFETY: `xs` has length `n_points * dim`, `out_vals` has length `n_points`, and caller
        // guarantees `func` and `ctx` remain valid for the lifetime of `NumenomicsPdeSolver`.
        let status =
            unsafe { (self.func)(xs.as_ptr(), n_points, dim, out_vals.as_mut_ptr(), self.ctx) };
        if status != 0 {
            let _ = self
                .last_err
                .compare_exchange(0, status, Ordering::Relaxed, Ordering::Relaxed);
            out_vals[..n_points].fill(f64::NAN);
        }
    }
}

// SAFETY: Access to `FfiPdeBoundaryBatch` is serialized by the `Mutex` inside `NumenomicsPdeSolver`.
unsafe impl Send for FfiPdeBoundaryBatch {}

type BoxedPdeBoundary = Box<dyn PdeBoundary + Send>;

/// Opaque C-ABI handle owning a fitted [`CascadePdeSolver`].
pub struct NumenomicsPdeSolver {
    dim: usize,
    last_err: Arc<AtomicI32>,
    inner: Mutex<CascadePdeSolver<BoxedPdeBoundary>>,
}

impl std::fmt::Debug for NumenomicsPdeSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumenomicsPdeSolver")
            .field("dim", &self.dim)
            .finish_non_exhaustive()
    }
}

#[derive(Serialize)]
struct PdeFitSummaryJson {
    kind: PdeKind,
    dim: usize,
    method: PdeMethod,
    quadratic_rel_resid: f64,
    is_quadratic: bool,
    n_boundary_evals: usize,
}

/// Fit a [`NumenomicsPdeSolver`] from a JSON [`CascadePdeSpec`] and a boundary data callback.
///
/// Caller MUST keep `boundary_fn` and `boundary_ctx` valid for the entire lifetime of `*out_solver`
/// (until [`numenomics_pde_solver_free`]), as QMC and quadrature paths invoke `boundary_fn` during
/// [`numenomics_pde_eval_batch`].
///
/// If `out_summary_json` is non-null, writes a NUL-terminated JSON summary (caller frees via
/// [`crate::numenomics_string_free`]).
///
/// # Safety
/// - `spec_json` must be a valid NUL-terminated UTF-8 C string.
/// - `boundary_fn` must be a valid non-null function pointer that does not unwind.
/// - `out_solver` must be a valid non-null writable pointer.
/// - `out_summary_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_pde_fit(
    spec_json: *const c_char,
    boundary_fn: Option<NumenomicsPdeBoundaryFn>,
    boundary_ctx: *mut c_void,
    out_solver: *mut *mut NumenomicsPdeSolver,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_solver.is_null() {
            // SAFETY: `out_solver` is non-null.
            unsafe {
                *out_solver = ptr::null_mut();
            }
        }
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        let Some(bfn) = boundary_fn else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "boundary_fn is null in numenomics_pde_fit",
            );
        };
        if spec_json.is_null() || out_solver.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "spec_json or out_solver is null in numenomics_pde_fit",
            );
        }
        // SAFETY: `spec_json` is a non-null NUL-terminated C string per caller contract.
        let spec_str = match unsafe { CStr::from_ptr(spec_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let spec: CascadePdeSpec = match serde_json::from_str(spec_str) {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let dim = spec.dim;
        let last_err = Arc::new(AtomicI32::new(0));
        let closure: BoxedPdeBoundary = Box::new(FfiPdeBoundary {
            func: bfn,
            ctx: boundary_ctx,
            last_err: Arc::clone(&last_err),
        });
        let solver = match CascadePdeSolver::fit(spec, closure) {
            Ok(s) => s,
            Err(e) => {
                let cb_err = last_err.load(Ordering::Relaxed);
                let code = if cb_err != 0 {
                    NUMENOMICS_ERR_ORACLE_EVAL
                } else {
                    NUMENOMICS_ERR_INVALID_ARG
                };
                return write_error(out_err, code, e.to_string());
            }
        };
        let cb_err = last_err.load(Ordering::Relaxed);
        if cb_err != 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_ORACLE_EVAL,
                format!("PDE boundary callback returned error status {cb_err} during fit"),
            );
        }

        if !out_summary_json.is_null() {
            let summary = PdeFitSummaryJson {
                kind: solver.spec().kind,
                dim: solver.spec().dim,
                method: solver.method(),
                quadratic_rel_resid: solver.quadratic_probe().rel_resid,
                is_quadratic: solver.quadratic_probe().is_quadratic(),
                n_boundary_evals: solver.n_boundary_evals(),
            };
            let rc = write_json_cstring(&summary, out_summary_json, out_err);
            if rc != NUMENOMICS_OK {
                return rc;
            }
        }

        let handle = Box::new(NumenomicsPdeSolver {
            dim,
            last_err,
            inner: Mutex::new(solver),
        });
        // SAFETY: `out_solver` is non-null and writable.
        unsafe {
            *out_solver = Box::into_raw(handle);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(out_err, NUMENOMICS_ERR_PANIC, "panic in numenomics_pde_fit")
    })
}

/// Fit a [`NumenomicsPdeSolver`] from a JSON [`CascadePdeSpec`] and a batched boundary data
/// callback ([`NumenomicsPdeBoundaryBatchFn`]).
///
/// Returns the exact same [`NumenomicsPdeSolver`] handle type as [`numenomics_pde_fit`]
/// (compatible with [`numenomics_pde_eval_batch`] and [`numenomics_pde_solver_free`]).
///
/// Caller MUST keep `boundary_batch_fn` and `boundary_ctx` valid for the entire lifetime of
/// `*out_solver` (until [`numenomics_pde_solver_free`]), as QMC and quadrature paths invoke
/// `boundary_batch_fn` during [`numenomics_pde_eval_batch`].
///
/// If `out_summary_json` is non-null, writes a NUL-terminated JSON summary (caller frees via
/// [`crate::numenomics_string_free`]).
///
/// # Safety
/// - `spec_json` must be a valid NUL-terminated UTF-8 C string.
/// - `boundary_batch_fn` must be a valid non-null function pointer that does not unwind.
/// - `out_solver` must be a valid non-null writable pointer.
/// - `out_summary_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_pde_fit_batch(
    spec_json: *const c_char,
    boundary_batch_fn: Option<NumenomicsPdeBoundaryBatchFn>,
    boundary_ctx: *mut c_void,
    out_solver: *mut *mut NumenomicsPdeSolver,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_solver.is_null() {
            // SAFETY: `out_solver` is non-null.
            unsafe {
                *out_solver = ptr::null_mut();
            }
        }
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        let Some(bfn) = boundary_batch_fn else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "boundary_batch_fn is null in numenomics_pde_fit_batch",
            );
        };
        if spec_json.is_null() || out_solver.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "spec_json or out_solver is null in numenomics_pde_fit_batch",
            );
        }
        // SAFETY: `spec_json` is a non-null NUL-terminated C string per caller contract.
        let spec_str = match unsafe { CStr::from_ptr(spec_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let spec: CascadePdeSpec = match serde_json::from_str(spec_str) {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let dim = spec.dim;
        let last_err = Arc::new(AtomicI32::new(0));
        let boundary: BoxedPdeBoundary = Box::new(FfiPdeBoundaryBatch {
            func: bfn,
            ctx: boundary_ctx,
            last_err: Arc::clone(&last_err),
        });
        let solver = match CascadePdeSolver::fit(spec, boundary) {
            Ok(s) => s,
            Err(e) => {
                let cb_err = last_err.load(Ordering::Relaxed);
                let code = if cb_err != 0 {
                    NUMENOMICS_ERR_ORACLE_EVAL
                } else {
                    NUMENOMICS_ERR_INVALID_ARG
                };
                return write_error(out_err, code, e.to_string());
            }
        };
        let cb_err = last_err.load(Ordering::Relaxed);
        if cb_err != 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_ORACLE_EVAL,
                format!("PDE boundary batch callback returned error status {cb_err} during fit"),
            );
        }

        if !out_summary_json.is_null() {
            let summary = PdeFitSummaryJson {
                kind: solver.spec().kind,
                dim: solver.spec().dim,
                method: solver.method(),
                quadratic_rel_resid: solver.quadratic_probe().rel_resid,
                is_quadratic: solver.quadratic_probe().is_quadratic(),
                n_boundary_evals: solver.n_boundary_evals(),
            };
            let rc = write_json_cstring(&summary, out_summary_json, out_err);
            if rc != NUMENOMICS_OK {
                return rc;
            }
        }

        let handle = Box::new(NumenomicsPdeSolver {
            dim,
            last_err,
            inner: Mutex::new(solver),
        });
        // SAFETY: `out_solver` is non-null and writable.
        unsafe {
            *out_solver = Box::into_raw(handle);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_pde_fit_batch",
        )
    })
}

/// Evaluate a fitted [`NumenomicsPdeSolver`] on a batch of `n_queries` space-time points `(xs, ts)`.
///
/// `xs` is row-major `[n_queries, dim]`, `ts` has length `n_queries`, and `out_vals` receives
/// `n_queries` solution values.
///
/// # Safety
/// - `solver` must be a valid non-null handle returned by [`numenomics_pde_fit`] and not yet freed.
/// - `xs` must point to `n_queries * dim` readable `double`s when `n_queries > 0`.
/// - `ts` must point to `n_queries` readable `double`s when `n_queries > 0`.
/// - `out_vals` must point to `n_queries` writable `double`s when `n_queries > 0`.
/// - `out_err`, if non-null, must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_pde_eval_batch(
    solver: *const NumenomicsPdeSolver,
    xs: *const f64,
    ts: *const f64,
    n_queries: usize,
    out_vals: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if solver.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "solver pointer is null in numenomics_pde_eval_batch",
            );
        }
        if n_queries == 0 {
            return NUMENOMICS_OK;
        }
        if xs.is_null() || ts.is_null() || out_vals.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "xs, ts, or out_vals is null in numenomics_pde_eval_batch",
            );
        }
        // SAFETY: `solver` is a valid non-null handle created by `numenomics_pde_fit`.
        let handle = unsafe { &*solver };
        let Some(xs_len) = n_queries.checked_mul(handle.dim) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_queries * dim overflow in numenomics_pde_eval_batch",
            );
        };
        // SAFETY: `xs` has length `xs_len` per caller contract.
        let Some(xs_slice) = (unsafe { checked_slice(xs, xs_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned xs slice in numenomics_pde_eval_batch",
            );
        };
        // SAFETY: `ts` has length `n_queries` per caller contract.
        let Some(ts_slice) = (unsafe { checked_slice(ts, n_queries) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned ts slice in numenomics_pde_eval_batch",
            );
        };
        let mut guard = handle
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        handle.last_err.store(0, Ordering::Relaxed);
        let vals = guard.evaluate_batch(xs_slice, ts_slice);
        let cb_err = handle.last_err.load(Ordering::Relaxed);
        if cb_err != 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_ORACLE_EVAL,
                format!("PDE boundary callback returned error status {cb_err} during eval_batch"),
            );
        }
        // SAFETY: `out_vals` is non-null with capacity `n_queries`.
        unsafe {
            ptr::copy_nonoverlapping(vals.as_ptr(), out_vals, n_queries);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_pde_eval_batch",
        )
    })
}

/// Free a [`NumenomicsPdeSolver`] handle returned by [`numenomics_pde_fit`]. Safe to call with `NULL`.
///
/// # Safety
/// `solver` must be null or a valid handle returned by [`numenomics_pde_fit`] and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_pde_solver_free(solver: *mut NumenomicsPdeSolver) {
    if !solver.is_null() {
        // SAFETY: `solver` was allocated via `Box::into_raw` in `numenomics_pde_fit`.
        unsafe {
            drop(Box::from_raw(solver));
        }
    }
}
