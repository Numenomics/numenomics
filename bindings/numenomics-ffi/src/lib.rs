//! Layer 4 (`numenomics-ffi`): Panic-safe C ABI for Julia, C/C++, and foreign host runtimes.
//!
//! Implements the complete C ABI safety contract:
//! - Nullable function pointer slots (`Option<unsafe extern "C" fn(...)>`) in `NumenomicsOracleVTable`
//! - Strict sized-prefix reading (`struct_size` before `abi_version` and versioned fields)
//! - `retain_context` invoked before handle creation; failure returns `NUMENOMICS_ERR_RETAIN_FAILED`
//!   without calling `release_context`
//! - `Arc<FfiContextGuard>` retains context through the last active run
//! - OS `ThreadId` enforcement on BOTH `CallerThreadOnly` evaluation AND `numenomics_oracle_free`
//! - Run-owned `NumenomicsError*` out-parameter
//! - Immutable, independently ref-counted `NumenomicsBufferView` backed by a per-view `Arc<[f64]>` clone

use std::ffi::{CString, c_char, c_int, c_void};
use std::mem::{MaybeUninit, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;

use numenomics_core::oracle::{
    CapabilitySet, CoordinateSpace, DensityEvaluator, DensityOracle, DensitySemantics,
    DerivativeSource, EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle,
    NormalizationProvenance, OracleDescriptor, OracleError, OracleKind, ReferenceMeasure,
    SyncOracle,
};
use numenomics_core::plan::{
    ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest, PlanValidationError,
};
use numenomics_core::result::{InferenceResult, ResultPayload};
use numenomics_engine::{
    CascadeConfig, CascadeRoute, NutsConfig, run_cascade_local, run_cascade_parallel,
    run_importance_defensive, run_nuts_local_with_config, run_nuts_parallel,
};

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

/// Minimal header read before accessing versioned fields of [`NumenomicsOracleVTable`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NumenomicsVTableHeader {
    struct_size: usize,
    abi_version: u32,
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

// ============================================================================
// Run-Owned Error Object
// ============================================================================

/// Opaque heap-owned error returned via `NumenomicsError** out_err`.
#[derive(Debug)]
pub struct NumenomicsError {
    code: c_int,
    message: CString,
}

fn write_error(out_err: *mut *mut NumenomicsError, code: c_int, msg: impl Into<String>) -> c_int {
    if !out_err.is_null() {
        let raw_msg = msg.into().replace('\0', " ");
        let cstr = CString::new(raw_msg).unwrap_or_else(|_| {
            CString::new("numenomics error").expect("static string has no NUL")
        });
        let boxed = Box::new(NumenomicsError {
            code,
            message: cstr,
        });
        // SAFETY: `out_err` was checked non-null; caller owns the returned pointer until `numenomics_error_free`.
        unsafe {
            *out_err = Box::into_raw(boxed);
        }
    }
    code
}

fn clear_out_err(out_err: *mut *mut NumenomicsError) {
    if !out_err.is_null() {
        // SAFETY: `out_err` is non-null and writable per C ABI contract.
        unsafe {
            *out_err = ptr::null_mut();
        }
    }
}

/// Return a NUL-terminated UTF-8 message for `err`, or `""` if `err` is null.
///
/// The returned pointer borrows from `err` and remains valid until [`numenomics_error_free`].
///
/// # Safety
/// `err` must be null or a valid pointer returned by a `numenomics_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_error_message(err: *const NumenomicsError) -> *const c_char {
    if err.is_null() {
        return c"".as_ptr();
    }
    // SAFETY: Caller passes a valid pointer returned by a `numenomics_*` function.
    unsafe { (*err).message.as_ptr() }
}

/// Return the integer status code stored in `err`, or `NUMENOMICS_OK` if `err` is null.
///
/// # Safety
/// `err` must be null or a valid pointer returned by a `numenomics_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_error_code(err: *const NumenomicsError) -> c_int {
    if err.is_null() {
        return NUMENOMICS_OK;
    }
    // SAFETY: Caller passes a valid pointer returned by a `numenomics_*` function.
    unsafe { (*err).code }
}

/// Free a heap-allocated [`NumenomicsError`]. Safe to call with `NULL`.
///
/// # Safety
/// `err` must be null or a pointer previously returned via `out_err` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_error_free(err: *mut NumenomicsError) {
    if !err.is_null() {
        // SAFETY: `err` was allocated via `Box::into_raw` in `write_error`.
        unsafe {
            drop(Box::from_raw(err));
        }
    }
}

/// Free a NUL-terminated C string returned by `numenomics_*` (e.g. diagnostics JSON).
///
/// # Safety
/// `s` must be null or a pointer returned by a `numenomics_*` string-returning function and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_string_free(s: *mut c_char) {
    if !s.is_null() {
        // SAFETY: `s` was allocated via `CString::into_raw`.
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

// ============================================================================
// Retained Context Guard & Internal FFI Oracle Adapter
// ============================================================================

/// Holds the retained foreign context and guarantees `release_context` runs once
/// when the last reference (oracle handle or active run) drops.
#[derive(Debug)]
struct FfiContextGuard {
    context: *mut c_void,
    release_context: ReleaseContextFn,
    owner_thread: ThreadId,
    affinity: ExecutionAffinity,
    /// Present iff `affinity == ExecutionAffinity::AnyThreadSerialized`; serializes
    /// every foreign callback invocation and `release_context` across OS threads.
    serialize_lock: Option<Mutex<()>>,
}

impl FfiContextGuard {
    fn lock_if_serialized(&self) -> Option<MutexGuard<'_, ()>> {
        self.serialize_lock
            .as_ref()
            .map(|m| m.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }
}

// SAFETY: `FfiContextGuard` is only shared across threads when `affinity != CallerThreadOnly`
// (or when `CallerThreadOnly`, every evaluation and free checks `owner_thread` before touching `context`).
// When `affinity == AnyThreadSerialized`, every foreign callback and `release_context` acquires `serialize_lock`.
unsafe impl Send for FfiContextGuard {}
// SAFETY: Same invariant as `Send` above.
unsafe impl Sync for FfiContextGuard {}

impl Drop for FfiContextGuard {
    fn drop(&mut self) {
        let _ser_guard = self.lock_if_serialized();
        // SAFETY: `release_context` was validated non-null at registration, and `retain_context`
        // (if present) succeeded before this guard was constructed.
        unsafe {
            (self.release_context)(self.context);
        }
    }
}

#[derive(Debug)]
struct FfiOracleInner {
    guard: Arc<FfiContextGuard>,
    descriptor: OracleDescriptor,
    log_density: LogDensityFn,
    log_density_grad: Option<LogDensityGradFn>,
}

impl FfiOracleInner {
    fn check_thread_affinity(&self) -> Result<(), OracleError> {
        if self.guard.affinity == ExecutionAffinity::CallerThreadOnly {
            let current = std::thread::current().id();
            if current != self.guard.owner_thread {
                return Err(OracleError::WrongThread {
                    detail: format!(
                        "CallerThreadOnly FFI oracle invoked from thread {current:?}, registered on {:?}",
                        self.guard.owner_thread
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Opaque C-ABI Oracle handle registered via [`numenomics_oracle_register`].
#[derive(Debug)]
pub struct NumenomicsOracle {
    inner: Arc<FfiOracleInner>,
}

/// Local / worker evaluator cloning `Arc<FfiContextGuard>` so the foreign context
/// stays retained for the full lifetime of every active evaluation or run.
#[derive(Debug)]
struct FfiEvaluator {
    inner: Arc<FfiOracleInner>,
}

fn decode_err_buf(err_buf: &[u8], err_written: usize) -> String {
    let n = err_written.min(err_buf.len());
    let slice = &err_buf[..n];
    let trimmed = slice
        .iter()
        .position(|&b| b == 0)
        .map_or(slice, |pos| &slice[..pos]);
    String::from_utf8_lossy(trimmed).into_owned()
}

fn map_eval_status(
    status: c_int,
    lp: f64,
    err_buf: &[u8],
    err_written: usize,
) -> Result<EvalOutcome<f64>, OracleError> {
    match status {
        NUMENOMICS_EVAL_OK => {
            if lp.is_finite() {
                Ok(EvalOutcome::Finite(lp))
            } else if lp == f64::NEG_INFINITY {
                Ok(EvalOutcome::OutsideSupport)
            } else {
                Err(OracleError::NonFiniteOutput {
                    detail: format!("foreign callback returned non-finite log_density={lp}"),
                })
            }
        }
        NUMENOMICS_EVAL_OUTSIDE_SUPPORT => Ok(EvalOutcome::OutsideSupport),
        NUMENOMICS_EVAL_DOMAIN_ERROR => Err(OracleError::DomainError {
            message: decode_err_buf(err_buf, err_written),
        }),
        NUMENOMICS_EVAL_INTERRUPTED => Err(OracleError::Cancelled),
        _ => {
            let msg = decode_err_buf(err_buf, err_written);
            Err(OracleError::BackendFailure {
                message: if msg.is_empty() {
                    format!("foreign callback failed with status {status}")
                } else {
                    msg
                },
            })
        }
    }
}

impl DensityEvaluator for FfiEvaluator {
    fn dim(&self) -> usize {
        self.inner.descriptor.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.inner.check_thread_affinity()?;
        if theta.len() != self.inner.descriptor.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.inner.descriptor.dim,
                actual: theta.len(),
            });
        }
        let mut lp = f64::NAN;
        let mut err_buf = [0_u8; 512];
        let mut err_written = 0_usize;
        let ser_guard = self.inner.guard.lock_if_serialized();
        // SAFETY: `theta` has length `dim`, `out_lp` and `err_written` are valid writable pointers,
        // `err_buf` has length 512, and `context` is retained by `self.inner.guard`.
        let status = unsafe {
            (self.inner.log_density)(
                self.inner.guard.context,
                theta.as_ptr(),
                theta.len(),
                &raw mut lp,
                err_buf.as_mut_ptr(),
                err_buf.len(),
                &raw mut err_written,
            )
        };
        drop(ser_guard);
        map_eval_status(status, lp, &err_buf, err_written)
    }
}

impl GradEvaluator for FfiEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.inner.check_thread_affinity()?;
        let dim = self.inner.descriptor.dim;
        if theta.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: theta.len(),
            });
        }
        if grad_out.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: grad_out.len(),
            });
        }
        let grad_fn = self
            .inner
            .log_density_grad
            .ok_or(OracleError::UnsupportedCapability(CapabilitySet::GRAD))?;
        let mut lp = f64::NAN;
        let mut err_buf = [0_u8; 512];
        let mut err_written = 0_usize;
        let ser_guard = self.inner.guard.lock_if_serialized();
        // SAFETY: `theta` and `grad_out` both have length `dim`, output pointers are valid,
        // and `context` is retained by `self.inner.guard`.
        let status = unsafe {
            grad_fn(
                self.inner.guard.context,
                theta.as_ptr(),
                dim,
                &raw mut lp,
                grad_out.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
                &raw mut err_written,
            )
        };
        drop(ser_guard);
        let outcome = map_eval_status(status, lp, &err_buf, err_written)?;
        if matches!(outcome, EvalOutcome::Finite(_)) && grad_out.iter().any(|g| !g.is_finite()) {
            return Err(OracleError::NonFiniteOutput {
                detail: "foreign callback returned non-finite gradient element".to_owned(),
            });
        }
        Ok(outcome)
    }
}

/// Local wrapper implementing `DensityOracle` (and `SyncOracle` when `ConcurrentWorkers`).
struct FfiDensityOracle {
    inner: Arc<FfiOracleInner>,
}

impl LocalOracle for FfiDensityOracle {
    fn descriptor(&self) -> OracleDescriptor {
        self.inner.descriptor.clone()
    }
}

impl DensityOracle for FfiDensityOracle {
    type Evaluator<'a> = FfiEvaluator;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        self.inner.check_thread_affinity()?;
        Ok(FfiEvaluator {
            inner: Arc::clone(&self.inner),
        })
    }
}

impl SyncOracle for FfiDensityOracle {
    type WorkerEvaluator = FfiEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        if self.inner.guard.affinity != ExecutionAffinity::ConcurrentWorkers {
            return Err(OracleError::WrongThread {
                detail: "spawn_worker_evaluator requires ExecutionAffinity::ConcurrentWorkers"
                    .to_owned(),
            });
        }
        Ok(FfiEvaluator {
            inner: Arc::clone(&self.inner),
        })
    }
}

// ============================================================================
// Sized-Prefix VTable Reading & Validation
// ============================================================================

fn read_vtable_sized_prefix(
    vtable_ptr: *const NumenomicsOracleVTable,
) -> Result<NumenomicsOracleVTable, OracleError> {
    if vtable_ptr.is_null() {
        return Err(OracleError::MalformedVTable {
            detail: "vtable pointer is null".to_owned(),
        });
    }

    // Step 1: Read ONLY the leading `struct_size: usize` bytes before touching any other field.
    // SAFETY: Caller guarantees at least `size_of::<usize>()` readable bytes at non-null `vtable_ptr`.
    let struct_size = unsafe { ptr::read_unaligned(vtable_ptr.cast::<usize>()) };

    let header_size = size_of::<NumenomicsVTableHeader>();
    if struct_size < header_size {
        return Err(OracleError::MalformedVTable {
            detail: format!(
                "vtable struct_size ({struct_size}) is smaller than header size ({header_size})"
            ),
        });
    }

    // Step 2: Read ONLY the header (`struct_size`, `abi_version`) and verify `abi_version`.
    let mut header_uninit = MaybeUninit::<NumenomicsVTableHeader>::zeroed();
    // SAFETY: `struct_size >= header_size`, so reading `header_size` bytes from `vtable_ptr` is in-bounds.
    let header = unsafe {
        ptr::copy_nonoverlapping(
            vtable_ptr.cast::<u8>(),
            header_uninit.as_mut_ptr().cast::<u8>(),
            header_size,
        );
        header_uninit.assume_init()
    };

    if header.abi_version != NUMENOMICS_ABI_VERSION {
        return Err(OracleError::MalformedVTable {
            detail: format!(
                "unsupported abi_version {} (expected {NUMENOMICS_ABI_VERSION})",
                header.abi_version
            ),
        });
    }

    let expected_size = size_of::<NumenomicsOracleVTable>();
    if struct_size < expected_size {
        return Err(OracleError::MalformedVTable {
            detail: format!(
                "vtable struct_size ({struct_size}) is smaller than ABI v1 size ({expected_size})"
            ),
        });
    }

    // Step 3: Copy ONLY `min(struct_size, expected_size)` bytes (never reading past `struct_size`).
    let copy_len = struct_size.min(expected_size);
    let mut vtable_uninit = MaybeUninit::<NumenomicsOracleVTable>::zeroed();
    // SAFETY: `copy_len <= struct_size` and `copy_len <= size_of::<NumenomicsOracleVTable>()`,
    // and `NumenomicsOracleVTable` is `#[repr(C)]` with all function pointers typed as `Option<...>`.
    let vtable = unsafe {
        ptr::copy_nonoverlapping(
            vtable_ptr.cast::<u8>(),
            vtable_uninit.as_mut_ptr().cast::<u8>(),
            copy_len,
        );
        vtable_uninit.assume_init()
    };
    Ok(vtable)
}

#[allow(clippy::too_many_lines)]
fn validate_and_register_vtable(
    vtable: NumenomicsOracleVTable,
) -> Result<NumenomicsOracle, OracleError> {
    if vtable.dim == 0 {
        return Err(OracleError::MalformedVTable {
            detail: "oracle dim must be >= 1".to_owned(),
        });
    }

    let affinity = match vtable.affinity {
        NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY => ExecutionAffinity::CallerThreadOnly,
        NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED => ExecutionAffinity::AnyThreadSerialized,
        NUMENOMICS_AFFINITY_CONCURRENT_WORKERS => ExecutionAffinity::ConcurrentWorkers,
        other => {
            return Err(OracleError::MalformedVTable {
                detail: format!("invalid affinity discriminant {other}"),
            });
        }
    };

    let normalization = match vtable.normalization {
        NUMENOMICS_NORM_EXACT => NormalizationProvenance::Exact,
        NUMENOMICS_NORM_UNNORMALIZED => NormalizationProvenance::Unnormalized,
        NUMENOMICS_NORM_UNKNOWN => NormalizationProvenance::Unknown,
        other => {
            return Err(OracleError::MalformedVTable {
                detail: format!("invalid normalization discriminant {other}"),
            });
        }
    };

    let reference_measure = match vtable.reference_measure {
        NUMENOMICS_MEASURE_LEBESGUE => ReferenceMeasure::Lebesgue,
        NUMENOMICS_MEASURE_COUNTING => ReferenceMeasure::Counting,
        NUMENOMICS_MEASURE_PRODUCT_MIXED => ReferenceMeasure::ProductMixed,
        other => {
            return Err(OracleError::MalformedVTable {
                detail: format!("invalid reference_measure discriminant {other}"),
            });
        }
    };

    let caps = CapabilitySet::from_bits_truncate(vtable.capabilities);

    let Some(release_context) = vtable.release_context else {
        return Err(OracleError::MalformedVTable {
            detail: "release_context callback is required and must be non-null".to_owned(),
        });
    };

    if !caps.contains(CapabilitySet::LOG_DENSITY) {
        return Err(OracleError::MalformedVTable {
            detail: "density oracle must advertise CapabilitySet::LOG_DENSITY".to_owned(),
        });
    }
    let Some(log_density) = vtable.log_density else {
        return Err(OracleError::MalformedVTable {
            detail: "LOG_DENSITY capability advertised, but log_density callback is null"
                .to_owned(),
        });
    };

    if caps.contains(CapabilitySet::GRAD) && vtable.log_density_grad.is_none() {
        return Err(OracleError::MalformedVTable {
            detail: "GRAD capability advertised, but log_density_grad callback is null".to_owned(),
        });
    }
    if caps.contains(CapabilitySet::HVP) && vtable.log_density_hvp.is_none() {
        return Err(OracleError::MalformedVTable {
            detail: "HVP capability advertised, but log_density_hvp callback is null".to_owned(),
        });
    }
    if caps.contains(CapabilitySet::HESSIAN) && vtable.log_density_hessian.is_none() {
        return Err(OracleError::MalformedVTable {
            detail: "HESSIAN capability advertised, but log_density_hessian callback is null"
                .to_owned(),
        });
    }

    // Call `retain_context` BEFORE constructing the handle/guard.
    // On non-zero return, return `RetainFailed` immediately WITHOUT calling `release_context`!
    if let Some(retain_fn) = vtable.retain_context {
        // SAFETY: `retain_fn` is a validated foreign function pointer accepting `vtable.context`.
        let status = unsafe { retain_fn(vtable.context) };
        if status != 0 {
            return Err(OracleError::RetainFailed { status });
        }
    }

    let owner_thread = std::thread::current().id();
    let serialize_lock =
        (affinity == ExecutionAffinity::AnyThreadSerialized).then(|| Mutex::new(()));
    let guard = Arc::new(FfiContextGuard {
        context: vtable.context,
        release_context,
        owner_thread,
        affinity,
        serialize_lock,
    });

    let descriptor = OracleDescriptor {
        name: "FfiOracle".to_owned(),
        dim: vtable.dim,
        kind: OracleKind::Density(DensitySemantics {
            reference_measure,
            coordinate_space: CoordinateSpace::UnconstrainedEuclidean,
            normalization,
            includes_jacobian: true,
        }),
        affinity,
        capabilities: caps,
        grad_source: if caps.contains(CapabilitySet::GRAD) {
            Some(DerivativeSource::ExactAd)
        } else {
            None
        },
        hessian_source: if caps.contains(CapabilitySet::HESSIAN)
            || caps.contains(CapabilitySet::HVP)
        {
            Some(DerivativeSource::ExactAd)
        } else {
            None
        },
        param_names: (0..vtable.dim).map(|i| format!("theta[{i}]")).collect(),
    };

    Ok(NumenomicsOracle {
        inner: Arc::new(FfiOracleInner {
            guard,
            descriptor,
            log_density,
            log_density_grad: vtable.log_density_grad,
        }),
    })
}

fn oracle_error_code(err: &OracleError) -> c_int {
    match err {
        OracleError::MalformedVTable { .. } => NUMENOMICS_ERR_MALFORMED_VTABLE,
        OracleError::RetainFailed { .. } => NUMENOMICS_ERR_RETAIN_FAILED,
        OracleError::WrongThread { .. } => NUMENOMICS_ERR_WRONG_THREAD,
        _ => NUMENOMICS_ERR_ORACLE_EVAL,
    }
}

fn plan_error_code(err: &PlanValidationError) -> c_int {
    match err {
        PlanValidationError::AffinityViolation { .. } => NUMENOMICS_ERR_WRONG_THREAD,
        _ => NUMENOMICS_ERR_PLAN_VALIDATION,
    }
}

// ============================================================================
// Opaque Result Handle & Exported Immutable Buffer View
// ============================================================================

/// Opaque C-ABI handle owning a canonical [`InferenceResult`].
#[derive(Debug)]
pub struct NumenomicsResult {
    result: InferenceResult,
}

/// Callback signature used by [`NumenomicsBufferView`] to release its owned `Arc<[f64]>` clone.
pub type BufferViewReleaseFn = unsafe extern "C" fn(owner: *mut c_void);

/// Read-only zero-copy 3D column-major `[n_draws, n_chains, n_params]` draw view.
///
/// Backed by a dedicated per-view `Arc<[f64]>` clone so the view safely outlives
/// [`numenomics_result_free`] and frees the underlying buffer exactly once when the
/// last view is released via [`numenomics_buffer_view_release`].
///
/// Consumers MUST treat `ptr` as strictly **read-only**.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NumenomicsBufferView {
    /// Read-only pointer to contiguous `f64` elements.
    pub ptr: *const f64,
    /// Dimensions `[n_draws, n_chains, n_params]`.
    pub shape: [usize; 3],
    /// Element strides `[1, n_draws, n_draws * n_chains]` (column-major).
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
        _ => 0,
    }
}

// ============================================================================
// Public C ABI Entry Points
// ============================================================================

/// Register a foreign Oracle from a versioned [`NumenomicsOracleVTable`].
///
/// Validates `struct_size` prefix, `abi_version == 1`, non-null required/advertised
/// callbacks, and invokes `retain_context` (if provided) before creating the handle.
///
/// # Safety
/// `vtable` must be null or point to at least `struct_size` readable bytes (minimum `size_of::<usize>()`).
/// `out_oracle` and `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_oracle_register(
    vtable: *const NumenomicsOracleVTable,
    out_oracle: *mut *mut NumenomicsOracle,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_oracle.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "out_oracle pointer is null",
            );
        }
        // SAFETY: `out_oracle` is non-null.
        unsafe {
            *out_oracle = ptr::null_mut();
        }
        let parsed = match read_vtable_sized_prefix(vtable) {
            Ok(v) => v,
            Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
        };
        match validate_and_register_vtable(parsed) {
            Ok(oracle) => {
                // SAFETY: `out_oracle` is non-null and writable.
                unsafe {
                    *out_oracle = Box::into_raw(Box::new(oracle));
                }
                NUMENOMICS_OK
            }
            Err(e) => write_error(out_err, oracle_error_code(&e), e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_oracle_register",
        )
    })
}

/// Free a registered [`NumenomicsOracle`].
///
/// For `CallerThreadOnly` oracles, verifies that `numenomics_oracle_free` is called on the
/// exact OS thread that registered the oracle; otherwise leaves the handle intact and returns
/// [`NUMENOMICS_ERR_WRONG_THREAD`] without invoking `release_context`.
///
/// # Safety
/// `oracle` must be null or a valid handle returned by [`numenomics_oracle_register`] and not yet freed.
/// `out_err` (if non-null) must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_oracle_free(
    oracle: *mut NumenomicsOracle,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if oracle.is_null() {
            return NUMENOMICS_OK;
        }
        // SAFETY: `oracle` is a non-null handle created by `numenomics_oracle_register`.
        let handle = unsafe { &*oracle };
        if let Err(e) = handle.inner.check_thread_affinity() {
            return write_error(out_err, oracle_error_code(&e), e.to_string());
        }
        // SAFETY: Affinity check passed; caller transfers ownership back to Rust.
        unsafe {
            drop(Box::from_raw(oracle));
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_oracle_free",
        )
    })
}

/// Run multinomial NUTS on a registered [`NumenomicsOracle`].
///
/// Automatically dispatches to `run_nuts_parallel` when `affinity == ConcurrentWorkers` and
/// `n_chains > 1`, or `run_nuts_local_with_config` on the caller thread otherwise.
///
/// # Safety
/// `oracle` must be a valid handle from [`numenomics_oracle_register`]; `out_result` and
/// `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_run_nuts(
    oracle: *const NumenomicsOracle,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    out_result: *mut *mut NumenomicsResult,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if oracle.is_null() || out_result.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "oracle or out_result pointer is null",
            );
        }
        // SAFETY: `out_result` is non-null.
        unsafe {
            *out_result = ptr::null_mut();
        }
        // SAFETY: `oracle` is a valid registered handle.
        let inner = Arc::clone(unsafe { &(*oracle).inner });
        if let Err(e) = inner.check_thread_affinity() {
            return write_error(out_err, oracle_error_code(&e), e.to_string());
        }

        let adapter = FfiDensityOracle {
            inner: Arc::clone(&inner),
        };
        let device = ExecutionDevice::cpu();
        let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
        let config = NutsConfig::default();

        let inference_result =
            if inner.guard.affinity == ExecutionAffinity::ConcurrentWorkers && n_chains > 1 {
                match plan.prepare_parallel(&adapter, &device) {
                    Ok(prepared) => run_nuts_parallel(prepared, &config),
                    Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                }
            } else {
                match plan.prepare(&adapter, &device) {
                    Ok(prepared) => run_nuts_local_with_config(prepared, &config),
                    Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                }
            };

        match inference_result {
            Ok(result) => {
                // SAFETY: `out_result` is non-null and writable.
                unsafe {
                    *out_result = Box::into_raw(Box::new(NumenomicsResult { result }));
                }
                NUMENOMICS_OK
            }
            Err(e) => write_error(out_err, oracle_error_code(&e), e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_run_nuts",
        )
    })
}

/// Run Self-Normalized Importance Sampling (defensive Student-`t` proposal + Paper 14 `HzPsis`)
/// on a registered [`NumenomicsOracle`].
///
/// # Safety
/// `oracle` must be a valid handle from [`numenomics_oracle_register`]; `out_result` and
/// `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_run_importance(
    oracle: *const NumenomicsOracle,
    n_particles: usize,
    seed: u64,
    out_result: *mut *mut NumenomicsResult,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if oracle.is_null() || out_result.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "oracle or out_result pointer is null",
            );
        }
        // SAFETY: `out_result` is non-null.
        unsafe {
            *out_result = ptr::null_mut();
        }
        // SAFETY: `oracle` is a valid registered handle.
        let inner = Arc::clone(unsafe { &(*oracle).inner });
        if let Err(e) = inner.check_thread_affinity() {
            return write_error(out_err, oracle_error_code(&e), e.to_string());
        }

        let adapter = FfiDensityOracle { inner };
        let device = ExecutionDevice::cpu();
        let plan = InferencePlan::weighted_importance(n_particles, seed);
        let prepared = match plan.prepare(&adapter, &device) {
            Ok(p) => p,
            Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
        };

        match run_importance_defensive(prepared) {
            Ok(result) => {
                // SAFETY: `out_result` is non-null and writable.
                unsafe {
                    *out_result = Box::into_raw(Box::new(NumenomicsResult { result }));
                }
                NUMENOMICS_OK
            }
            Err(e) => write_error(out_err, oracle_error_code(&e), e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_run_importance",
        )
    })
}

/// `numenomics_run_cascade` mode flag: force Route D (`FlattenedNuts`).
pub const NUMENOMICS_CASCADE_FORCE_NUTS: u32 = 1 << 0;
/// `numenomics_run_cascade` mode flag: disable Phase 1B funnel non-centering `T_nc`.
pub const NUMENOMICS_CASCADE_DISABLE_FUNNEL: u32 = 1 << 1;
/// `numenomics_run_cascade` mode flag: request absolute log-evidence (`OutputRequest::AbsoluteEvidence`).
pub const NUMENOMICS_CASCADE_REQUEST_EVIDENCE: u32 = 1 << 2;

/// Run `Numenomics Cascade` on a registered [`NumenomicsOracle`].
///
/// Automatically dispatches to `run_cascade_parallel` when `affinity == ConcurrentWorkers`,
/// or `run_cascade_local` on the caller thread otherwise. Writes a NUL-terminated JSON summary
/// to `out_summary_json` (if non-null; caller frees via [`numenomics_string_free`]).
///
/// # Safety
/// `oracle` must be a valid handle from [`numenomics_oracle_register`]; `out_result`,
/// `out_summary_json` (if non-null), and `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_run_cascade(
    oracle: *const NumenomicsOracle,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    max_evals: usize,
    seed: u64,
    mode_flags: u32,
    out_result: *mut *mut NumenomicsResult,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if oracle.is_null() || out_result.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "oracle or out_result pointer is null",
            );
        }
        // SAFETY: `out_result` is non-null.
        unsafe {
            *out_result = ptr::null_mut();
        }
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        // SAFETY: `oracle` is a valid registered handle.
        let inner = Arc::clone(unsafe { &(*oracle).inner });
        if let Err(e) = inner.check_thread_affinity() {
            return write_error(out_err, oracle_error_code(&e), e.to_string());
        }

        let adapter = FfiDensityOracle {
            inner: Arc::clone(&inner),
        };
        let device = ExecutionDevice::cpu();
        let request_evidence = (mode_flags & NUMENOMICS_CASCADE_REQUEST_EVIDENCE) != 0;
        let plan = if request_evidence {
            InferencePlan {
                method_name: "Numenomics Cascade".to_owned(),
                output_request: OutputRequest::AbsoluteEvidence,
                required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
                execution_precision: ExecutionPrecision::Fp64,
                requires_continuous_lebesgue: true,
                requires_unconstrained_jacobian: true,
                n_chains: n_chains.max(1),
                n_warmup,
                n_draws: n_draws.max(1),
                seed,
            }
        } else {
            let mut p = InferencePlan::nuts(n_chains.max(1), n_warmup, n_draws.max(1), seed);
            "Numenomics Cascade".clone_into(&mut p.method_name);
            p
        };

        let mut config = CascadeConfig {
            enable_funnel_transform: (mode_flags & NUMENOMICS_CASCADE_DISABLE_FUNNEL) == 0,
            max_evals,
            ..CascadeConfig::default()
        };
        if (mode_flags & NUMENOMICS_CASCADE_FORCE_NUTS) != 0 {
            config.force_route = Some(CascadeRoute::FlattenedNuts);
        }

        let outcome_res = if inner.guard.affinity == ExecutionAffinity::ConcurrentWorkers {
            match plan.prepare_parallel(&adapter, &device) {
                Ok(prepared) => run_cascade_parallel(prepared, &config),
                Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
            }
        } else {
            match plan.prepare(&adapter, &device) {
                Ok(prepared) => run_cascade_local(prepared, &config),
                Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
            }
        };

        match outcome_res {
            Ok(outcome) => {
                let summary_val = serde_json::json!({
                    "route": outcome.route,
                    "log_evidence": outcome.companion_log_evidence,
                    "companion_log_evidence": outcome.companion_log_evidence,
                    "eval_count": outcome.eval_count,
                    "n_nonfinite": outcome.n_nonfinite,
                    "n_charts": outcome.transform.charts.len(),
                    "shear_active": !outcome.transform.shear.is_identity(),
                    "gate": outcome.gate,
                    "recovered_funnel": outcome.recovered_funnel,
                });
                if !out_summary_json.is_null() {
                    match CString::new(summary_val.to_string()) {
                        Ok(cstr) => {
                            // SAFETY: `out_summary_json` is non-null and writable.
                            unsafe {
                                *out_summary_json = cstr.into_raw();
                            }
                        }
                        Err(e) => {
                            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
                        }
                    }
                }
                // SAFETY: `out_result` is non-null and writable.
                unsafe {
                    *out_result = Box::into_raw(Box::new(NumenomicsResult {
                        result: outcome.result,
                    }));
                }
                NUMENOMICS_OK
            }
            Err(e) => write_error(out_err, oracle_error_code(&e), e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_run_cascade",
        )
    })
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

/// Export a read-only zero-copy [`NumenomicsBufferView`] of a `ChainDraws` result's
/// column-major `[n_draws, n_chains, n_params]` unconstrained draws buffer.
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
                // Transpose row-major [n_particles, n_params] to column-major [n_particles, 1, n_params].
                let mut col_major = vec![0.0_f64; n_particles * n_params];
                for i in 0..n_particles {
                    for p in 0..n_params {
                        col_major[i + p * n_particles] = data.particles[i * n_params + p];
                    }
                }
                let shape = [n_particles, 1, n_params];
                let strides = [1, n_particles, n_particles];
                let view = buffer_view_from_arc(Arc::from(col_major), shape, strides);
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
/// NUL-terminated JSON string (caller frees via [`numenomics_string_free`]).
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
