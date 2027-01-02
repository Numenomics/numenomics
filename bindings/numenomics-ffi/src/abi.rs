//! C-ABI version constants, status codes, function pointer types, vtable layout,
//! checked slice constructors, and domain error-code mappers.

use std::ffi::{c_int, c_void};
use std::mem::size_of;

use numenomics_core::oracle::OracleError;
use numenomics_core::plan::PlanValidationError;
use numenomics_engine::prism::{
    ArtifactCapability, ExportedDensePosterior, NumsbiProvenanceV1, PrismArtifact,
    TypedGraphIrArtifact,
};
use numenomics_engine::sbi::SbiError;

// ============================================================================
// ABI Version & Status Constants
// ============================================================================

/// Current C ABI version for [`NumenomicsOracleVTable`].
pub const NUMENOMICS_ABI_VERSION: u32 = 1;

/// Success status code.
pub const NUMENOMICS_OK: c_int = 0;
/// Null pointer passed for a required argument.
pub const NUMENOMICS_ERR_NULL_POINTER: c_int = -1;
/// Malformed vtable: null pointer, truncated `struct_size`, bad `abi_version`,
/// invalid enum discriminant, or null function pointer for a required/advertised callback.
pub const NUMENOMICS_ERR_MALFORMED_VTABLE: c_int = -2;
/// `retain_context` returned non-zero; handle was not created and `release_context` was not called.
pub const NUMENOMICS_ERR_RETAIN_FAILED: c_int = -3;
/// Thread-affinity violation (`CallerThreadOnly` evaluated or freed from wrong OS thread).
pub const NUMENOMICS_ERR_WRONG_THREAD: c_int = -4;
/// Bound plan validation failed (`PlanValidationError`).
pub const NUMENOMICS_ERR_PLAN_VALIDATION: c_int = -5;
/// Oracle evaluation or algorithm execution failed.
pub const NUMENOMICS_ERR_ORACLE_EVAL: c_int = -6;
/// Requested operation does not match the `ResultPayload` variant.
pub const NUMENOMICS_ERR_RESULT_KIND: c_int = -7;
/// Internal Rust panic caught at the FFI boundary.
pub const NUMENOMICS_ERR_PANIC: c_int = -8;
/// Invalid scalar argument (e.g., zero chains/draws or JSON serialization failure).
pub const NUMENOMICS_ERR_INVALID_ARG: c_int = -9;

// Affinity discriminants
/// Execute strictly on the registering OS thread.
pub const NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY: u32 = 0;
/// Execute on any OS thread under mutual exclusion.
pub const NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED: u32 = 1;
/// Truly thread-safe across independent concurrent worker threads.
pub const NUMENOMICS_AFFINITY_CONCURRENT_WORKERS: u32 = 2;

// Normalization provenance discriminants
/// Exact known normalizing constant.
pub const NUMENOMICS_NORM_EXACT: u32 = 0;
/// Intentionally unnormalized (e.g., `propto = true`).
pub const NUMENOMICS_NORM_UNNORMALIZED: u32 = 1;
/// Unknown / unverified normalizing constant (default for black-box callbacks).
pub const NUMENOMICS_NORM_UNKNOWN: u32 = 2;

// Reference measure discriminants
/// Standard Lebesgue measure on `R^d`.
pub const NUMENOMICS_MEASURE_LEBESGUE: u32 = 0;
/// Discrete counting measure.
pub const NUMENOMICS_MEASURE_COUNTING: u32 = 1;
/// Product of continuous and discrete measures.
pub const NUMENOMICS_MEASURE_PRODUCT_MIXED: u32 = 2;

// Callback evaluation status codes
/// Finite evaluation succeeded.
pub const NUMENOMICS_EVAL_OK: c_int = 0;
/// Point lies outside target support (`log_density == -inf`).
pub const NUMENOMICS_EVAL_OUTSIDE_SUPPORT: c_int = 1;
/// Recoverable model domain rejection.
pub const NUMENOMICS_EVAL_DOMAIN_ERROR: c_int = -1;
/// Host-language exception captured inside the foreign trampoline.
pub const NUMENOMICS_EVAL_HOST_EXCEPTION: c_int = -2;
/// Host user interrupt or cooperative cancellation.
pub const NUMENOMICS_EVAL_INTERRUPTED: c_int = -3;

// ============================================================================
// C-ABI Function Pointer Type Aliases & VTable
// ============================================================================

/// Callback to retain/root foreign context before handle creation (`0` = success).
pub type RetainContextFn = unsafe extern "C" fn(context: *mut c_void) -> c_int;

/// Callback to release/unroot foreign context when the last reference drops.
pub type ReleaseContextFn = unsafe extern "C" fn(context: *mut c_void);

/// Callback evaluating scalar `log_density(theta)`.
pub type LogDensityFn = unsafe extern "C" fn(
    context: *mut c_void,
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    err_buf: *mut u8,
    err_buf_len: usize,
    err_written: *mut usize,
) -> c_int;

/// Callback evaluating `log_density(theta)` and gradient `grad_out`.
pub type LogDensityGradFn = unsafe extern "C" fn(
    context: *mut c_void,
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    err_buf: *mut u8,
    err_buf_len: usize,
    err_written: *mut usize,
) -> c_int;

/// Callback evaluating `log_density(theta)` and Hessian-vector product `H(theta) * v`.
pub type LogDensityHvpFn = unsafe extern "C" fn(
    context: *mut c_void,
    theta: *const f64,
    v: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_hvp: *mut f64,
    err_buf: *mut u8,
    err_buf_len: usize,
    err_written: *mut usize,
) -> c_int;

/// Callback evaluating `log_density(theta)`, gradient, and row-major `dim x dim` Hessian.
pub type LogDensityHessianFn = unsafe extern "C" fn(
    context: *mut c_void,
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    out_hess: *mut f64,
    err_buf: *mut u8,
    err_buf_len: usize,
    err_written: *mut usize,
) -> c_int;

/// Callback for [`crate::numenomics_audit_probes_json`]: evaluates `log p(theta)` and `grad log p(theta)`.
///
/// Returns `0` on finite value and gradient, non-zero if out of support or invalid.
pub type NumenomicsAuditOracleFn = unsafe extern "C" fn(
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    ctx: *mut c_void,
) -> c_int;

/// Batched callback for [`crate::numenomics_audit_probes_batch_json`]: evaluates `n_points` row-major
/// points `thetas` (`n_points * dim`), writing `n_points` log-densities into `out_lps` (`-inf`
/// for individual out-of-support rows) and `n_points * dim` gradients into `out_grads`.
///
/// Returns `0` on batch completion, non-zero on fatal or budget abort.
pub type NumenomicsAuditOracleBatchFn = unsafe extern "C" fn(
    thetas: *const f64,
    n_points: usize,
    dim: usize,
    out_lps: *mut f64,
    out_grads: *mut f64,
    ctx: *mut c_void,
) -> c_int;

/// Callback for [`crate::numenomics_pde_fit`]: evaluates boundary data `g(x)`.
///
/// Returns `0` on success, non-zero on error or non-finite output.
pub type NumenomicsPdeBoundaryFn =
    unsafe extern "C" fn(x: *const f64, dim: usize, out_val: *mut f64, ctx: *mut c_void) -> c_int;

/// Batched callback for [`crate::numenomics_pde_fit_batch`]: evaluates boundary data `g` on `n_points`
/// row-major points `xs` (`n_points * dim`), writing `n_points` values into `out_vals`.
///
/// Returns `0` on success, non-zero on error or non-finite output.
pub type NumenomicsPdeBoundaryBatchFn = unsafe extern "C" fn(
    xs: *const f64,
    n_points: usize,
    dim: usize,
    out_vals: *mut f64,
    ctx: *mut c_void,
) -> c_int;

/// Objective value callback for [`crate::numenomics_opt_minimize`]: evaluates `f(x)`.
///
/// Returns `0` on success, non-zero if invalid or outside domain.
pub type NumenomicsOptEvalFn =
    unsafe extern "C" fn(x: *const f64, dim: usize, out_f: *mut f64, ctx: *mut c_void) -> c_int;

/// Objective value + gradient callback for [`crate::numenomics_opt_minimize`].
///
/// Returns `0` on success, non-zero if invalid or outside domain.
pub type NumenomicsOptGradFn = unsafe extern "C" fn(
    x: *const f64,
    dim: usize,
    out_f: *mut f64,
    out_grad: *mut f64,
    ctx: *mut c_void,
) -> c_int;

/// Interval enclosure callback for [`crate::numenomics_opt_minimize`]: bounds `f` over `[lo, hi]`.
///
/// Returns `0` on success, non-zero if unsupported or invalid.
pub type NumenomicsOptIntervalFn = unsafe extern "C" fn(
    lo: *const f64,
    hi: *const f64,
    dim: usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
    ctx: *mut c_void,
) -> c_int;

/// Minimal header read before accessing versioned fields of [`NumenomicsOracleVTable`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NumenomicsVTableHeader {
    pub(crate) struct_size: usize,
    pub(crate) abi_version: u32,
}

/// Versioned C-ABI Oracle vtable with nullable (`Option`) function pointer slots.
///
/// Callers MUST set `struct_size = sizeof(NumenomicsOracleVTable)` and
/// `abi_version = NUMENOMICS_ABI_VERSION` (`1`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NumenomicsOracleVTable {
    /// Byte size of this struct as compiled by the caller.
    pub struct_size: usize,
    /// ABI version (must equal [`NUMENOMICS_ABI_VERSION`]).
    pub abi_version: u32,
    /// Thread-affinity discriminant (`0` = `CallerThreadOnly`, `1` = `AnyThreadSerialized`, `2` = `ConcurrentWorkers`).
    pub affinity: u32,
    /// Advertised capability bitmask (`CapabilitySet::bits()`).
    pub capabilities: u64,
    /// Unconstrained parameter dimension (`>= 1`).
    pub dim: usize,
    /// Normalization provenance (`0` = Exact, `1` = Unnormalized, `2` = Unknown).
    pub normalization: u32,
    /// Reference measure (`0` = Lebesgue, `1` = Counting, `2` = `ProductMixed`).
    pub reference_measure: u32,
    /// Opaque foreign context pointer passed to all callbacks.
    pub context: *mut c_void,
    /// Optional context retain callback invoked before handle creation.
    pub retain_context: Option<RetainContextFn>,
    /// Required context release callback invoked when the last reference drops.
    pub release_context: Option<ReleaseContextFn>,
    /// Scalar log-density callback (required when `CapabilitySet::LOG_DENSITY` is set).
    pub log_density: Option<LogDensityFn>,
    /// Gradient callback (required when `CapabilitySet::GRAD` is set).
    pub log_density_grad: Option<LogDensityGradFn>,
    /// HVP callback (required when `CapabilitySet::HVP` is set).
    pub log_density_hvp: Option<LogDensityHvpFn>,
    /// Hessian callback (required when `CapabilitySet::HESSIAN` is set).
    pub log_density_hessian: Option<LogDensityHessianFn>,
}

pub(crate) fn oracle_error_code(err: &OracleError) -> c_int {
    match err {
        OracleError::MalformedVTable { .. } => NUMENOMICS_ERR_MALFORMED_VTABLE,
        OracleError::RetainFailed { .. } => NUMENOMICS_ERR_RETAIN_FAILED,
        OracleError::WrongThread { .. } => NUMENOMICS_ERR_WRONG_THREAD,
        _ => NUMENOMICS_ERR_ORACLE_EVAL,
    }
}

/// Safely construct an immutable slice from an FFI pointer and length, returning `None`
/// if `len > 0` and `ptr` is null, misaligned, or `len * size_of::<T>() > isize::MAX`.
///
/// # Safety
/// When `len > 0`, the caller must guarantee `ptr` points to `len` initialized, readable
/// values of `T` valid for lifetime `'a`.
pub(crate) unsafe fn checked_slice<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    let max_len = (isize::MAX as usize)
        .checked_div(size_of::<T>())
        .unwrap_or(usize::MAX);
    if ptr.is_null() || !ptr.is_aligned() || len > max_len {
        return None;
    }
    // SAFETY: `len > 0`, `ptr` is non-null and aligned, `len * size_of::<T>() <= isize::MAX`,
    // and caller guarantees `ptr` is valid for `len` initialized reads for `'a`.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Safely construct a mutable slice from an FFI pointer and length, returning `None`
/// if `len > 0` and `ptr` is null, misaligned, or `len * size_of::<T>() > isize::MAX`.
///
/// # Safety
/// When `len > 0`, the caller must guarantee `ptr` points to `len` initialized, exclusively
/// accessible values of `T` valid for lifetime `'a`.
pub(crate) unsafe fn checked_slice_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    if len == 0 {
        return Some(&mut []);
    }
    let max_len = (isize::MAX as usize)
        .checked_div(size_of::<T>())
        .unwrap_or(usize::MAX);
    if ptr.is_null() || !ptr.is_aligned() || len > max_len {
        return None;
    }
    // SAFETY: `len > 0`, `ptr` is non-null and aligned, `len * size_of::<T>() <= isize::MAX`,
    // and caller guarantees `ptr` is valid for `len` exclusive accesses for `'a`.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

pub(crate) fn plan_error_code(err: &PlanValidationError) -> c_int {
    match err {
        PlanValidationError::AffinityViolation { .. } => NUMENOMICS_ERR_WRONG_THREAD,
        PlanValidationError::InvalidPlanParameter { .. } => NUMENOMICS_ERR_INVALID_ARG,
        _ => NUMENOMICS_ERR_PLAN_VALIDATION,
    }
}

pub(crate) const fn sbi_error_code(err: &SbiError) -> c_int {
    match err {
        SbiError::InvalidConfig { .. }
        | SbiError::DimensionMismatch { .. }
        | SbiError::InsufficientData { .. } => NUMENOMICS_ERR_INVALID_ARG,
        SbiError::NumericalFailure { .. } | SbiError::Oracle(_) => NUMENOMICS_ERR_ORACLE_EVAL,
    }
}

/// Runtime payload held inside an opaque [`NumenomicsPrismModel`] handle.
#[derive(Debug)]
pub(crate) enum LoadedPrismBackend {
    Prism(Box<PrismArtifact>),
    GraphIr {
        ir: TypedGraphIrArtifact,
        posterior: Box<ExportedDensePosterior>,
    },
}

/// Opaque frozen Rust amortized posterior handle (`Prism` or dense `GraphIr`).
///
/// Created by [`crate::numenomics_prism_fit_dense`], [`crate::numenomics_prism_fit_sets`],
/// [`crate::numenomics_prism_from_json`], or [`crate::numenomics_prism_from_numsbi_json`], queried
/// repeatedly via `numenomics_prism_sample_*` / `numenomics_prism_log_prob_*`, serialized via
/// [`crate::numenomics_prism_to_json`] / [`crate::numenomics_prism_to_numsbi_json`], and released
/// via [`crate::numenomics_prism_free`].
#[derive(Debug)]
pub struct NumenomicsPrismModel {
    pub(crate) backend: LoadedPrismBackend,
    pub(crate) capability: ArtifactCapability,
    pub(crate) provenance: Option<NumsbiProvenanceV1>,
}
