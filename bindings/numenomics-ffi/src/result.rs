//! Opaque `NumenomicsResult` handle, zero-copy `NumenomicsBufferView`, and diagnostics export.

use std::ffi::{CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;

use numenomics_core::result::{InferenceResult, ResultPayload};

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_PANIC,
    NUMENOMICS_ERR_RESULT_KIND, NUMENOMICS_OK,
};
use crate::error::{NumenomicsError, clear_out_err, write_error};

// ============================================================================
// Opaque Result Handle & Exported Immutable Buffer View
// ============================================================================

/// Opaque C-ABI handle owning a canonical [`InferenceResult`].
#[derive(Debug)]
pub struct NumenomicsResult {
    pub(crate) result: InferenceResult,
}

/// Callback signature used by [`NumenomicsBufferView`] to release its owned `Arc<[f64]>` clone.
pub type BufferViewReleaseFn = unsafe extern "C" fn(owner: *mut c_void);

/// Read-only zero-copy 3D strided `[n_draws, n_chains, n_params]` draw view.
///
/// Backed by a dedicated per-view `Arc<[f64]>` clone so the view safely outlives
/// [`numenomics_result_free`] and frees the underlying buffer exactly once when the
/// last view is released via [`numenomics_buffer_view_release`].
///
/// Consumers MUST honour `strides` when indexing element `(draw, chain, param)` at
/// `ptr[draw * strides[0] + chain * strides[1] + param * strides[2]]` and MUST treat
/// `ptr` as strictly **read-only**.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NumenomicsBufferView {
    /// Read-only pointer to `f64` elements.
    pub ptr: *const f64,
    /// Dimensions `[n_draws, n_chains, n_params]`.
    pub shape: [usize; 3],
    /// Element strides `[s0, s1, s2]`: `[1, n_draws, n_draws * n_chains]` for column-major
    /// `ChainDraws`, or `[n_params, n_params, 1]` for row-major `WeightedParticles`.
    pub strides: [usize; 3],
    /// Opaque owned `Arc<[f64]>` handle released by `release`.
    pub owner: *mut c_void,
    /// Release callback invoked by [`numenomics_buffer_view_release`].
    pub release: Option<BufferViewReleaseFn>,
}

unsafe extern "C" fn release_arc_slice(owner: *mut c_void) {
    if !owner.is_null() {
        // SAFETY: `owner` was created by `Box::into_raw(Box::new(arc_clone)).cast::<c_void>()`.
        unsafe {
            drop(Box::from_raw(owner.cast::<Arc<[f64]>>()));
        }
    }
}

/// Helper constructing an independently ref-counted [`NumenomicsBufferView`] from an `Arc<[f64]>`.
#[must_use]
pub fn buffer_view_from_arc(
    arc: Arc<[f64]>,
    shape: [usize; 3],
    strides: [usize; 3],
) -> NumenomicsBufferView {
    let ptr = arc.as_ptr();
    let owner = Box::into_raw(Box::new(arc)).cast::<c_void>();
    NumenomicsBufferView {
        ptr,
        shape,
        strides,
        owner,
        release: Some(release_arc_slice),
    }
}

/// Return the current `Arc` strong reference count of the unconstrained draws buffer inside `result`,
/// or `0` if `result` is null or not `ChainDraws`. Useful for lifetime verification tests.
///
/// # Safety
/// `result` must be null or a valid pointer returned by `numenomics_run_*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_result_draws_strong_count(
    result: *const NumenomicsResult,
) -> usize {
    if result.is_null() {
        return 0;
    }
    // SAFETY: Caller passes a valid `NumenomicsResult` pointer.
    let res = unsafe { &*result };
    match res.result.payload() {
        ResultPayload::ChainDraws { data, .. } => {
            // `draws_unconstrained_arc()` temporarily increments by 1, so subtract 1.
            let arc = data.draws_unconstrained_arc();
            Arc::strong_count(&arc).saturating_sub(1)
        }
        ResultPayload::WeightedParticles { data, .. } => Arc::strong_count(&data.particles),
        _ => 0,
    }
}

/// Free a [`NumenomicsResult`] handle. Any exported [`NumenomicsBufferView`] remains valid
/// until released via [`numenomics_buffer_view_release`].
///
/// # Safety
/// `result` must be null or a valid handle returned by `numenomics_run_*` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_result_free(result: *mut NumenomicsResult) {
    if !result.is_null() {
        // SAFETY: `result` was allocated via `Box::into_raw`.
        unsafe {
            drop(Box::from_raw(result));
        }
    }
}

/// Export a read-only zero-copy [`NumenomicsBufferView`] of a `ChainDraws` or
/// `WeightedParticles` result's `[n_draws, n_chains, n_params]` draws buffer.
///
/// - For `ChainDraws`, `shape = [n_draws, n_chains, n_params]` with column-major
///   `strides = [1, n_draws, n_draws * n_chains]`.
/// - For `WeightedParticles`, `shape = [n_particles, 1, n_params]` with row-major
///   `strides = [n_params, n_params, 1]` directly over the underlying `Arc<[f64]>` (O(1), zero-copy).
///
/// Each call clones the backing `Arc<[f64]>` so the view safely outlives [`numenomics_result_free`].
///
/// # Safety
/// `result` must be a valid handle from `numenomics_run_*`; `out_view` and `out_err`
/// (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_result_draws_view(
    result: *const NumenomicsResult,
    out_view: *mut NumenomicsBufferView,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() || out_view.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "result or out_view pointer is null",
            );
        }
        // SAFETY: `result` is a valid non-null handle.
        let res_ref = unsafe { &*result };
        match res_ref.result.payload() {
            ResultPayload::ChainDraws { data, .. } => {
                let n_draws = data.n_draws();
                let n_chains = data.n_chains();
                let n_params = data.n_params();
                let shape = [n_draws, n_chains, n_params];
                let strides = [1, n_draws, n_draws * n_chains];
                let view = buffer_view_from_arc(data.draws_unconstrained_arc(), shape, strides);
                // SAFETY: `out_view` is non-null and writable.
                unsafe {
                    *out_view = view;
                }
                NUMENOMICS_OK
            }
            ResultPayload::WeightedParticles { data, .. } => {
                let n_particles = data.n_particles;
                let n_params = data.n_params;
                // O(1) zero-copy strided view over row-major [n_particles, n_params] particles:
                // element (i, 0, p) lies at offset `i * n_params + 0 * n_params + p * 1`.
                let shape = [n_particles, 1, n_params];
                let strides = [n_params, n_params, 1];
                let view = buffer_view_from_arc(Arc::clone(&data.particles), shape, strides);
                // SAFETY: `out_view` is non-null and writable.
                unsafe {
                    *out_view = view;
                }
                NUMENOMICS_OK
            }
            _ => write_error(
                out_err,
                NUMENOMICS_ERR_RESULT_KIND,
                "result payload is neither ChainDraws nor WeightedParticles",
            ),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_result_draws_view",
        )
    })
}

/// Export a read-only zero-copy [`NumenomicsBufferView`] of a `WeightedParticles` result's
/// `log_weights` buffer (`shape = [n_particles, 1, 1]`).
///
/// # Safety
/// `result` must be a valid handle from `numenomics_run_*`; `out_view` and `out_err`
/// (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_result_weights_view(
    result: *const NumenomicsResult,
    out_view: *mut NumenomicsBufferView,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() || out_view.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "result or out_view pointer is null",
            );
        }
        // SAFETY: `result` is a valid non-null handle.
        let res_ref = unsafe { &*result };
        match res_ref.result.payload() {
            ResultPayload::WeightedParticles { data, .. } => {
                let n = data.n_particles;
                let shape = [n, 1, 1];
                let strides = [1, n, n];
                let view = buffer_view_from_arc(Arc::clone(&data.log_weights), shape, strides);
                // SAFETY: `out_view` is non-null and writable.
                unsafe {
                    *out_view = view;
                }
                NUMENOMICS_OK
            }
            _ => write_error(
                out_err,
                NUMENOMICS_ERR_RESULT_KIND,
                "result payload is not WeightedParticles",
            ),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_result_weights_view",
        )
    })
}

/// Release an exported [`NumenomicsBufferView`], invoking its `release(owner)` callback
/// and zeroing `ptr`, `owner`, and `release` so repeated calls are safe no-ops.
///
/// # Safety
/// `view` must be null or a valid pointer to a [`NumenomicsBufferView`] returned by
/// [`numenomics_result_draws_view`] or [`buffer_view_from_arc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_buffer_view_release(view: *mut NumenomicsBufferView) {
    if view.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `view` is non-null and writable.
        let v = unsafe { &mut *view };
        if let Some(release_fn) = v.release.take() {
            let owner = v.owner;
            v.owner = ptr::null_mut();
            v.ptr = ptr::null();
            // SAFETY: `owner` and `release_fn` came from `buffer_view_from_arc`.
            unsafe {
                release_fn(owner);
            }
        }
    }));
}

/// Serialize the paired diagnostics of a [`NumenomicsResult`] to a newly allocated
/// NUL-terminated JSON string (caller frees via [`crate::numenomics_string_free`]).
///
/// # Safety
/// `result` must be a valid handle from `numenomics_run_*`; `out_json` and `out_err`
/// (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_result_diagnostics_json(
    result: *const NumenomicsResult,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() || out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "result or out_json pointer is null",
            );
        }
        // SAFETY: `out_json` is non-null.
        unsafe {
            *out_json = ptr::null_mut();
        }
        // SAFETY: `result` is a valid non-null handle.
        let res_ref = unsafe { &*result };
        let json_res = match res_ref.result.payload() {
            ResultPayload::ChainDraws { diagnostics, .. } => serde_json::to_string(diagnostics),
            ResultPayload::WeightedParticles { diagnostics, .. } => {
                serde_json::to_string(diagnostics)
            }
            ResultPayload::SignedUnbiasedEstimate { diagnostics, .. } => {
                serde_json::to_string(diagnostics)
            }
            ResultPayload::CertifiedBound { diagnostics, .. } => serde_json::to_string(diagnostics),
            ResultPayload::ModelGraphEvidence { diagnostics, .. } => {
                serde_json::to_string(diagnostics)
            }
            ResultPayload::AuditVerdict { diagnostics, .. } => serde_json::to_string(diagnostics),
        };
        let json_str = match json_res {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        match CString::new(json_str) {
            Ok(cstr) => {
                // SAFETY: `out_json` is non-null and writable.
                unsafe {
                    *out_json = cstr.into_raw();
                }
                NUMENOMICS_OK
            }
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_result_diagnostics_json",
        )
    })
}
