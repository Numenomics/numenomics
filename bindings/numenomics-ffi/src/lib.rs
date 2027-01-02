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

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem::{MaybeUninit, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::Instant;

use numenomics_algo::cascade_opt::{CascadeOptConfig, OptOracle, cascade_minimize};
use numenomics_algo::cascade_pde::{
    CascadePdeSolver, CascadePdeSpec, PdeBoundary, PdeKind, PdeMethod,
};
use numenomics_algo::cascade_sbi::{
    CascadeDeepSetSbi, CascadeSbiAuto, CascadeSbiAutoConfig, DeepSetConfig,
};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    CapabilitySet, CoordinateSpace, DensityEvaluator, DensityOracle, DensitySemantics,
    DerivativeSource, EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle,
    NormalizationProvenance, OracleDescriptor, OracleError, OracleKind, ReferenceMeasure,
    SyncOracle,
};
use numenomics_core::plan::{
    ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest, PlanValidationError,
};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload, RunProvenance,
};
use numenomics_diag::DiagnosticWorkspace;
use numenomics_diag::cascade_audit::{
    AuditInput, AuditProbes, BasinSource, CascadeAuditCalibration, CascadeAuditConfig, N_PROBES,
    compute_probes, stein_control_variate_mean,
};
use numenomics_engine::cascade::target::Target;
use numenomics_engine::cascade::{
    CascadeConfig as ProdCascadeConfig, CascadeKernel, CascadeOutput, LogZReliability,
    OutputContract, run_cascade as run_prod_cascade,
};
use numenomics_engine::prism::{
    ArtifactCapability, NumsbiProvenanceV1, ObservationSchema, ParamSupport, Prism, PrismArtifact,
    PrismConfig, prior_shift_resample_from_log_ratios,
};
use numenomics_engine::sbi::SbiError;
pub use numenomics_engine::stan::{StanDomainAdapter, StanDomainEvaluator};
use numenomics_engine::stan::{gq_seed_from_root, model_construction_seed_from_root};
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, CascadeMdn, CascadeMdnConfig, ConstantAttestation,
    MamsConfig, NonThreadedPolicy, NutsConfig, run_importance_defensive, run_mams_local,
    run_mams_parallel, run_nuts_local_with_config, run_nuts_parallel,
};
use numenomics_gpu::cascade_vulkan::{
    DefensiveProposal, DefensiveProposalChart, VulkanCascadeConfig, VulkanCascadeEngine,
    VulkanCascadeTarget,
};
use numenomics_gpu::device::probe_vulkan_adapter;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub mod ppl;
pub mod sbi_v1;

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

/// Callback for [`numenomics_audit_probes_json`]: evaluates `log p(theta)` and `grad log p(theta)`.
///
/// Returns `0` on finite value and gradient, non-zero if out of support or invalid.
pub type NumenomicsAuditOracleFn = unsafe extern "C" fn(
    theta: *const f64,
    dim: usize,
    out_lp: *mut f64,
    out_grad: *mut f64,
    ctx: *mut c_void,
) -> c_int;

/// Batched callback for [`numenomics_audit_probes_batch_json`]: evaluates `n_points` row-major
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

/// Callback for [`numenomics_pde_fit`]: evaluates boundary data `g(x)`.
///
/// Returns `0` on success, non-zero on error or non-finite output.
pub type NumenomicsPdeBoundaryFn =
    unsafe extern "C" fn(x: *const f64, dim: usize, out_val: *mut f64, ctx: *mut c_void) -> c_int;

/// Batched callback for [`numenomics_pde_fit_batch`]: evaluates boundary data `g` on `n_points`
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

/// Objective value callback for [`numenomics_opt_minimize`]: evaluates `f(x)`.
///
/// Returns `0` on success, non-zero if invalid or outside domain.
pub type NumenomicsOptEvalFn =
    unsafe extern "C" fn(x: *const f64, dim: usize, out_f: *mut f64, ctx: *mut c_void) -> c_int;

/// Objective value + gradient callback for [`numenomics_opt_minimize`].
///
/// Returns `0` on success, non-zero if invalid or outside domain.
pub type NumenomicsOptGradFn = unsafe extern "C" fn(
    x: *const f64,
    dim: usize,
    out_f: *mut f64,
    out_grad: *mut f64,
    ctx: *mut c_void,
) -> c_int;

/// Interval enclosure callback for [`numenomics_opt_minimize`]: bounds `f` over `[lo, hi]`.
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

    fn eval_log_density_with_buf(
        &self,
        theta: &[f64],
        err_buf: &mut [u8; 512],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.check_thread_affinity()?;
        if theta.len() != self.descriptor.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.descriptor.dim,
                actual: theta.len(),
            });
        }
        let mut lp = f64::NAN;
        let mut err_written = 0_usize;
        let ser_guard = self.guard.lock_if_serialized();
        // SAFETY: `theta` has length `dim`, `out_lp` and `err_written` are valid writable pointers,
        // `err_buf` has length 512, and `context` is retained by `self.guard`.
        let status = unsafe {
            (self.log_density)(
                self.guard.context,
                theta.as_ptr(),
                theta.len(),
                &raw mut lp,
                err_buf.as_mut_ptr(),
                err_buf.len(),
                &raw mut err_written,
            )
        };
        drop(ser_guard);
        let res = map_eval_status(status, lp, err_buf, err_written);
        if status != NUMENOMICS_EVAL_OK && status != NUMENOMICS_EVAL_OUTSIDE_SUPPORT {
            let n = err_written.min(err_buf.len());
            err_buf[..n].fill(0);
        }
        res
    }

    fn eval_log_density_grad_with_buf(
        &self,
        theta: &[f64],
        grad_out: &mut [f64],
        err_buf: &mut [u8; 512],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.check_thread_affinity()?;
        let dim = self.descriptor.dim;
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
            .log_density_grad
            .ok_or(OracleError::UnsupportedCapability(CapabilitySet::GRAD))?;
        let mut lp = f64::NAN;
        let mut err_written = 0_usize;
        let ser_guard = self.guard.lock_if_serialized();
        // SAFETY: `theta` and `grad_out` both have length `dim`, output pointers are valid,
        // and `context` is retained by `self.guard`.
        let status = unsafe {
            grad_fn(
                self.guard.context,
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
        let outcome = map_eval_status(status, lp, err_buf, err_written);
        if status != NUMENOMICS_EVAL_OK && status != NUMENOMICS_EVAL_OUTSIDE_SUPPORT {
            let n = err_written.min(err_buf.len());
            err_buf[..n].fill(0);
        }
        let outcome = outcome?;
        if matches!(outcome, EvalOutcome::Finite(_)) && grad_out.iter().any(|g| !g.is_finite()) {
            return Err(OracleError::NonFiniteOutput {
                detail: "foreign callback returned non-finite gradient element".to_owned(),
            });
        }
        Ok(outcome)
    }
}

/// Opaque C-ABI Oracle handle registered via [`numenomics_oracle_register`].
#[derive(Debug)]
pub struct NumenomicsOracle {
    inner: Arc<FfiOracleInner>,
}

/// Local / worker evaluator cloning `Arc<FfiContextGuard>` so the foreign context
/// stays retained for the full lifetime of every active evaluation or run.
///
/// Holds a reusable `err_buf` initialized once at evaluator creation to avoid a 512-byte
/// stack `memset` on every foreign callback invocation.
#[derive(Debug)]
struct FfiEvaluator {
    inner: Arc<FfiOracleInner>,
    err_buf: [u8; 512],
}

impl FfiEvaluator {
    fn new(inner: Arc<FfiOracleInner>) -> Self {
        Self {
            inner,
            err_buf: [0_u8; 512],
        }
    }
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
        self.inner
            .eval_log_density_with_buf(theta, &mut self.err_buf)
    }
}

impl GradEvaluator for FfiEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.inner
            .eval_log_density_grad_with_buf(theta, grad_out, &mut self.err_buf)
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
        Ok(FfiEvaluator::new(Arc::clone(&self.inner)))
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
        Ok(FfiEvaluator::new(Arc::clone(&self.inner)))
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

/// Safely construct an immutable slice from an FFI pointer and length, returning `None`
/// if `len > 0` and `ptr` is null, misaligned, or `len * size_of::<T>() > isize::MAX`.
///
/// # Safety
/// When `len > 0`, the caller must guarantee `ptr` points to `len` initialized, readable
/// values of `T` valid for lifetime `'a`.
unsafe fn checked_slice<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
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
unsafe fn checked_slice_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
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

fn plan_error_code(err: &PlanValidationError) -> c_int {
    match err {
        PlanValidationError::AffinityViolation { .. } => NUMENOMICS_ERR_WRONG_THREAD,
        PlanValidationError::InvalidPlanParameter { .. } => NUMENOMICS_ERR_INVALID_ARG,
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

/// Run exact Metropolis-Adjusted Microcanonical Sampler (MAMS) on a registered [`NumenomicsOracle`].
///
/// Automatically dispatches to `run_mams_parallel` when `affinity == ConcurrentWorkers` and
/// `n_chains > 1`, or `run_mams_local` on the caller thread otherwise. Writes a NUL-terminated
/// JSON summary to `out_summary_json` (if non-null; caller frees via [`numenomics_string_free`]).
///
/// # Safety
/// `oracle` must be a valid handle from [`numenomics_oracle_register`]; `out_result`,
/// `out_summary_json` (if non-null), and `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_run_mams(
    oracle: *const NumenomicsOracle,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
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
        let mut plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
        "MAMS".clone_into(&mut plan.method_name);
        let config = MamsConfig {
            n_warmup,
            n_draws,
            ..MamsConfig::default()
        };

        let inference_result =
            if inner.guard.affinity == ExecutionAffinity::ConcurrentWorkers && n_chains > 1 {
                match plan.prepare_parallel(&adapter, &device) {
                    Ok(prepared) => run_mams_parallel(prepared, &config),
                    Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                }
            } else {
                match plan.prepare(&adapter, &device) {
                    Ok(prepared) => run_mams_local(prepared, &config),
                    Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                }
            };

        match inference_result {
            Ok(result) => {
                if !out_summary_json.is_null() {
                    let (n_div, max_rhat, min_ess_bulk, min_ess_tail) = match result.payload() {
                        ResultPayload::ChainDraws { diagnostics, .. } => {
                            let max_r = diagnostics
                                .split_rank_rhat
                                .iter()
                                .copied()
                                .filter(|v| v.is_finite())
                                .fold(f64::NEG_INFINITY, f64::max);
                            let min_b = diagnostics
                                .ess_bulk
                                .iter()
                                .copied()
                                .filter(|v| v.is_finite())
                                .fold(f64::INFINITY, f64::min);
                            let min_t = diagnostics
                                .ess_tail
                                .iter()
                                .copied()
                                .filter(|v| v.is_finite())
                                .fold(f64::INFINITY, f64::min);
                            (
                                diagnostics.n_divergent,
                                if max_r.is_finite() { Some(max_r) } else { None },
                                if min_b.is_finite() { Some(min_b) } else { None },
                                if min_t.is_finite() { Some(min_t) } else { None },
                            )
                        }
                        _ => (0, None, None, None),
                    };
                    let eval_count = result
                        .provenance()
                        .notes
                        .iter()
                        .find_map(|s| s.strip_prefix("eval_count="))
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0);
                    let mean_accept_rate = result
                        .provenance()
                        .notes
                        .iter()
                        .find_map(|s| s.strip_prefix("mean_accept_rate="))
                        .and_then(|v| v.parse::<f64>().ok());
                    let summary = serde_json::json!({
                        "method": "MAMS",
                        "n_chains": n_chains,
                        "n_warmup": n_warmup,
                        "n_draws": n_draws,
                        "n_divergent": n_div,
                        "max_rhat": max_rhat,
                        "min_ess_bulk": min_ess_bulk,
                        "min_ess_tail": min_ess_tail,
                        "eval_count": eval_count,
                        "mean_accept_rate": mean_accept_rate,
                    });
                    match CString::new(summary.to_string()) {
                        Ok(cstr) => {
                            // SAFETY: `out_summary_json` is non-null and writable per caller contract.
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
            "panic in numenomics_run_mams",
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

/// `numenomics_run_cascade` mode flag: force Adaptive-WALNUTS kernel.
pub const NUMENOMICS_CASCADE_FORCE_NUTS: u32 = 1 << 0;
/// `numenomics_run_cascade` mode flag: disable black-box funnel non-centering.
pub const NUMENOMICS_CASCADE_DISABLE_FUNNEL: u32 = 1 << 1;
/// `numenomics_run_cascade` mode flag: request absolute log-evidence (`OutputContract::IntegralEstimate`).
pub const NUMENOMICS_CASCADE_REQUEST_EVIDENCE: u32 = 1 << 2;
/// `numenomics_run_cascade` mode flag: enable live ANSI progress indicator on `stderr`.
pub const NUMENOMICS_CASCADE_FLAG_PROGRESS: u32 = 1 << 4;
/// `numenomics_run_cascade` mode flag: retained for C11 ABI compatibility.
pub const NUMENOMICS_CASCADE_FLAG_DELAYED_ACCEPT: u32 = 1 << 5;
/// `numenomics_run_cascade` mode flag: retained for C11 ABI compatibility.
pub const NUMENOMICS_CASCADE_FLAG_NO_WALNUTS: u32 = 1 << 6;
/// `numenomics_run_cascade_stan` mode flag: caller explicitly attests exact normalization constants (`1 << 7`).
pub const NUMENOMICS_CASCADE_FLAG_EXACT_CONSTANTS: u32 = 1 << 7;
/// `numenomics_run_cascade` mode flag: use exact Metropolis-Adjusted Microcanonical Sampler (MAMS) (`1 << 8`).
pub const NUMENOMICS_CASCADE_FLAG_MAMS: u32 = 1 << 8;
/// `numenomics_run_cascade` mode flag: use 2nd-order Omelyan MN2 symplectic integrator (`1 << 9`).
pub const NUMENOMICS_CASCADE_FLAG_MN2: u32 = 1 << 9;
/// `numenomics_run_cascade` mode flag: retained for C11 ABI compatibility (`1 << 10`).
pub const NUMENOMICS_CASCADE_FLAG_NO_BDLR: u32 = 1 << 10;
/// `numenomics_run_cascade` mode flag: retained for C11 ABI compatibility (`1 << 11`).
pub const NUMENOMICS_CASCADE_FLAG_WARMUP_FUNNEL: u32 = 1 << 11;

fn build_cascade_plan(
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    mode_flags: u32,
) -> InferencePlan {
    let request_evidence = (mode_flags & NUMENOMICS_CASCADE_REQUEST_EVIDENCE) != 0;
    if request_evidence {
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
    }
}

fn build_prod_cascade_config(
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    max_evals: usize,
    seed: u64,
    mode_flags: u32,
    parallel_chains: bool,
) -> ProdCascadeConfig {
    let n_chains = n_chains.max(1);
    let n_draws = n_draws.max(1);
    let request_evidence = (mode_flags & NUMENOMICS_CASCADE_REQUEST_EVIDENCE) != 0;
    let mut cfg = ProdCascadeConfig {
        max_evals,
        n_chains,
        draws_per_chain: n_draws,
        seed,
        parallel_chains,
        output_contract: if request_evidence {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        },
        enable_funnel: (mode_flags & NUMENOMICS_CASCADE_DISABLE_FUNNEL) == 0,
        use_omelyan_mn2: (mode_flags & NUMENOMICS_CASCADE_FLAG_MN2) != 0,
        ..ProdCascadeConfig::default()
    };
    if n_warmup > 0 {
        #[allow(clippy::cast_precision_loss)]
        let frac = n_warmup as f64 / (n_warmup + n_draws) as f64;
        cfg.warmup_frac = frac.clamp(0.10, 0.50);
    }
    if (mode_flags & NUMENOMICS_CASCADE_FORCE_NUTS) != 0 {
        cfg.force_kernel = Some(CascadeKernel::AdaptiveWalnuts);
    }
    cfg
}

/// Shared fatal-error latch for scoped FFI / `BridgeStan` Cascade targets.
///
/// Captures the first fatal [`OracleError`] (`WrongThread`, `Cancelled`, `BackendFailure`)
/// and short-circuits further evaluations until `run_prod_cascade` unwinds back to the FFI
/// entry point.
struct FatalErrorSlot {
    has_fatal: AtomicBool,
    err: Mutex<Option<OracleError>>,
}

impl FatalErrorSlot {
    fn new() -> Self {
        Self {
            has_fatal: AtomicBool::new(false),
            err: Mutex::new(None),
        }
    }

    fn is_set(&self) -> bool {
        self.has_fatal.load(Ordering::Relaxed)
    }

    fn record_if_fatal(&self, err: OracleError) {
        if matches!(
            err,
            OracleError::WrongThread { .. }
                | OracleError::Cancelled
                | OracleError::BackendFailure { .. }
        ) {
            let mut slot = self
                .err
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(err);
                self.has_fatal.store(true, Ordering::Release);
            }
        }
    }

    fn take(&self) -> Option<OracleError> {
        self.err
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

/// Caller-thread-safe [`Target`] adapter wrapping a single [`FfiEvaluator`] for
/// `CallerThreadOnly` and `AnyThreadSerialized` FFI oracles. Always invoked with
/// `parallel_chains = false` and under `with_serial_execution` so `CallerThreadOnly`
/// callbacks execute strictly on the registering OS thread.
struct LocalFfiTarget {
    desc: OracleDescriptor,
    eval: Mutex<FfiEvaluator>,
    fatal: FatalErrorSlot,
}

impl LocalFfiTarget {
    fn new(desc: OracleDescriptor, eval: FfiEvaluator) -> Self {
        Self {
            desc,
            eval: Mutex::new(eval),
            fatal: FatalErrorSlot::new(),
        }
    }

    fn take_fatal_error(&self) -> Option<OracleError> {
        self.fatal.take()
    }
}

impl Target for LocalFfiTarget {
    fn dim(&self) -> usize {
        self.desc.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if self.fatal.is_set() {
            return f64::NEG_INFINITY;
        }
        let mut ev = self
            .eval
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match ev.log_density(x) {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() => v,
            Ok(_) => f64::NEG_INFINITY,
            Err(e) => {
                self.fatal.record_if_fatal(e);
                f64::NEG_INFINITY
            }
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.fatal.is_set() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let mut ev = self
            .eval
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match ev.log_density_grad(x, grad) {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
            Ok(_) => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
            Err(e) => {
                grad.fill(0.0);
                self.fatal.record_if_fatal(e);
                f64::NEG_INFINITY
            }
        }
    }

    fn normalization(&self) -> NormalizationProvenance {
        if let OracleKind::Density(sem) = &self.desc.kind {
            sem.normalization.clone()
        } else {
            NormalizationProvenance::Unknown
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.desc.param_names.clone()
    }
}

/// Scoped concurrent [`Target`] borrowing `&FfiOracleInner` directly without touching
/// process-wide TLS.
///
/// Because zero `Arc<FfiOracleInner>` / `Arc<FfiContextGuard>` clones escape into Rayon
/// worker TLS, `numenomics_oracle_free` deterministically drops the last guard and invokes
/// `release_context(context)` before returning.
struct ConcurrentFfiTarget<'a> {
    inner: &'a FfiOracleInner,
    fatal: FatalErrorSlot,
}

impl<'a> ConcurrentFfiTarget<'a> {
    fn new(inner: &'a FfiOracleInner) -> Self {
        Self {
            inner,
            fatal: FatalErrorSlot::new(),
        }
    }

    fn take_fatal_error(&self) -> Option<OracleError> {
        self.fatal.take()
    }
}

impl Target for ConcurrentFfiTarget<'_> {
    fn dim(&self) -> usize {
        self.inner.descriptor.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if self.fatal.is_set() {
            return f64::NEG_INFINITY;
        }
        let mut err_buf = [0_u8; 512];
        match self.inner.eval_log_density_with_buf(x, &mut err_buf) {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() => v,
            Ok(_) => f64::NEG_INFINITY,
            Err(e) => {
                self.fatal.record_if_fatal(e);
                f64::NEG_INFINITY
            }
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.fatal.is_set() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let mut err_buf = [0_u8; 512];
        match self
            .inner
            .eval_log_density_grad_with_buf(x, grad, &mut err_buf)
        {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
            Ok(_) => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
            Err(e) => {
                grad.fill(0.0);
                self.fatal.record_if_fatal(e);
                f64::NEG_INFINITY
            }
        }
    }

    fn normalization(&self) -> NormalizationProvenance {
        if let OracleKind::Density(sem) = &self.inner.descriptor.kind {
            sem.normalization.clone()
        } else {
            NormalizationProvenance::Unknown
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.descriptor.param_names.clone()
    }
}

/// Panic-safe checkout guard returning a pooled worker evaluator on drop.
struct PoolCheckout<'p, E> {
    pool: &'p Mutex<Vec<E>>,
    eval: Option<E>,
}

impl<E> Drop for PoolCheckout<'_, E> {
    fn drop(&mut self) {
        if let Some(eval) = self.eval.take() {
            let mut guard = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push(eval);
        }
    }
}

/// Scoped pooled [`Target`] for [`SyncOracle`] (used by `numenomics_run_cascade_stan`).
///
/// Owns a local `Mutex<Vec<O::WorkerEvaluator>>` pool that is dropped synchronously before
/// `numenomics_run_cascade_stan` returns, so no `BridgeStanEvaluator` / `Arc<BridgeStanModel>`
/// ever leaks into process-wide Rayon TLS.
struct ScopedSyncOracleTarget<'a, O: SyncOracle> {
    oracle: &'a O,
    desc: OracleDescriptor,
    pool: Mutex<Vec<O::WorkerEvaluator>>,
    fatal: FatalErrorSlot,
}

impl<'a, O: SyncOracle> ScopedSyncOracleTarget<'a, O> {
    fn new(oracle: &'a O, desc: OracleDescriptor) -> Self {
        Self {
            oracle,
            desc,
            pool: Mutex::new(Vec::new()),
            fatal: FatalErrorSlot::new(),
        }
    }

    fn checkout(&self) -> Result<PoolCheckout<'_, O::WorkerEvaluator>, OracleError> {
        let maybe_ev = {
            let mut guard = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pop()
        };
        let eval = match maybe_ev {
            Some(ev) => ev,
            None => self.oracle.spawn_worker_evaluator()?,
        };
        Ok(PoolCheckout {
            pool: &self.pool,
            eval: Some(eval),
        })
    }

    fn take_fatal_error(&self) -> Option<OracleError> {
        self.fatal.take()
    }
}

impl<O: SyncOracle> Target for ScopedSyncOracleTarget<'_, O>
where
    O::WorkerEvaluator: GradEvaluator,
{
    fn dim(&self) -> usize {
        self.desc.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if self.fatal.is_set() {
            return f64::NEG_INFINITY;
        }
        let mut checkout = match self.checkout() {
            Ok(c) => c,
            Err(e) => {
                self.fatal.record_if_fatal(e);
                return f64::NEG_INFINITY;
            }
        };
        let ev = checkout
            .eval
            .as_mut()
            .expect("PoolCheckout always holds evaluator until drop");
        match ev.log_density(x) {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() => v,
            Ok(_) => f64::NEG_INFINITY,
            Err(e) => {
                self.fatal.record_if_fatal(e);
                f64::NEG_INFINITY
            }
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.fatal.is_set() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let mut checkout = match self.checkout() {
            Ok(c) => c,
            Err(e) => {
                grad.fill(0.0);
                self.fatal.record_if_fatal(e);
                return f64::NEG_INFINITY;
            }
        };
        let ev = checkout
            .eval
            .as_mut()
            .expect("PoolCheckout always holds evaluator until drop");
        match ev.log_density_grad(x, grad) {
            Ok(EvalOutcome::Finite(v)) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
            Ok(_) => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
            Err(e) => {
                grad.fill(0.0);
                self.fatal.record_if_fatal(e);
                f64::NEG_INFINITY
            }
        }
    }

    fn normalization(&self) -> NormalizationProvenance {
        if let OracleKind::Density(sem) = &self.desc.kind {
            sem.normalization.clone()
        } else {
            NormalizationProvenance::Unknown
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.desc.param_names.clone()
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn cascade_output_to_result(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    seed: u64,
    out: &CascadeOutput,
) -> Result<InferenceResult, OracleError> {
    if out.abstained {
        return Err(OracleError::BackendFailure {
            message: out
                .abstain_reason
                .clone()
                .unwrap_or_else(|| "Cascade v0.8 abstained".to_owned()),
        });
    }
    let n_chains = out.n_chains();
    let n_draws = out.draws_per_chain();
    let n_params = desc.dim;
    if n_chains == 0 || n_draws == 0 {
        return Err(OracleError::BackendFailure {
            message: "Cascade v0.8 produced zero draws".to_owned(),
        });
    }
    for (c, chain) in out.chains.iter().enumerate() {
        if chain.len() != n_draws {
            return Err(OracleError::BackendFailure {
                message: format!(
                    "Cascade chain {c} length mismatch: expected {n_draws}, got {}",
                    chain.len()
                ),
            });
        }
        for draw in chain {
            if draw.len() != n_params {
                return Err(OracleError::DimensionMismatch {
                    expected: n_params,
                    actual: draw.len(),
                });
            }
        }
    }

    // Pack into canonical column-major [n_draws, n_chains, n_params]:
    // idx = draw + chain * n_draws + param * n_draws * n_chains
    let total = n_draws * n_chains * n_params;
    let mut col_major = vec![0.0_f64; total];
    for p in 0..n_params {
        let param_base = p * n_draws * n_chains;
        for (c, chain) in out.chains.iter().enumerate() {
            let dst = &mut col_major[param_base + c * n_draws..param_base + (c + 1) * n_draws];
            for (d, slot) in dst.iter_mut().enumerate() {
                *slot = chain[d][p];
            }
        }
    }

    let param_stride = n_draws * n_chains;
    let param_diags: Vec<_> = (0..n_params)
        .into_par_iter()
        .map_init(
            || DiagnosticWorkspace::new(n_chains, n_draws),
            |ws, p| {
                let param_base = p * param_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + param_stride],
                    n_chains,
                    n_draws,
                )
            },
        )
        .collect();

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for diag in param_diags {
        split_rank_rhat.push(diag.rhat.value);
        rhat_status.push(diag.rhat.status);
        ess_bulk.push(diag.ess_bulk);
        ess_tail.push(diag.ess_tail);
        mcse.push(diag.mcse);
    }

    let param_names = if desc.param_names.len() == n_params {
        desc.param_names.clone()
    } else {
        (0..n_params).map(|i| format!("theta[{i}]")).collect()
    };

    let archive = ChainDrawsArchive::new(
        n_draws,
        n_chains,
        n_params,
        param_names,
        Arc::from(col_major),
        None,
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let diagnostics = ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi: vec![f64::NAN; n_chains],
        n_divergent: out.diagnostics.n_divergent,
    };

    let mut notes = vec![
        "engine=cascade-0.8".to_owned(),
        format!("eval_count={}", out.diagnostics.total_evals),
    ];
    if let Some(kernel) = out.diagnostics.kernel {
        notes.push(format!("kernel={kernel:?}"));
    }

    let provenance = RunProvenance {
        method_name: "Numenomics Cascade".to_owned(),
        oracle_name: desc.name.clone(),
        device_profile: device.profile,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: "Philox-4x32-10".to_owned(),
        root_seed: seed,
        gil_bound: desc.affinity == ExecutionAffinity::CallerThreadOnly,
        notes,
    };

    InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

unsafe fn write_json_and_result(
    result: InferenceResult,
    summary: &serde_json::Value,
    out_result: *mut *mut NumenomicsResult,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    if !out_summary_json.is_null() {
        match CString::new(summary.to_string()) {
            Ok(cstr) => {
                // SAFETY: `out_summary_json` is non-null and writable per caller contract.
                unsafe {
                    *out_summary_json = cstr.into_raw();
                }
            }
            Err(e) => {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
            }
        }
    }
    // SAFETY: `out_result` is non-null and writable per caller contract.
    unsafe {
        *out_result = Box::into_raw(Box::new(NumenomicsResult { result }));
    }
    NUMENOMICS_OK
}

fn mams_cascade_summary(
    result: &InferenceResult,
    n_chains: usize,
    n_draws: usize,
) -> serde_json::Value {
    let eval_count = result
        .provenance()
        .notes
        .iter()
        .find_map(|s| s.strip_prefix("eval_count="))
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    serde_json::json!({
        "engine": "cascade-0.8",
        "route": "MicrocanonicalMams",
        "log_evidence": serde_json::Value::Null,
        "eval_count": eval_count,
        "n_chains": n_chains,
        "n_draws": n_draws,
    })
}

fn prod_cascade_summary(out: &CascadeOutput) -> serde_json::Value {
    let (log_evidence, log_z_se, log_z_reliability) = match out.integral_estimate.as_ref() {
        Some(est) => {
            let reliability = match est.log_z_reliability {
                LogZReliability::Reliable => "reliable",
                LogZReliability::Unreliable => "unreliable",
            };
            // Issue #317: withhold `log_evidence` (`null`) whenever `log_z_reliability` is
            // `Unreliable` (`MCSE >= 0.3` or non-finite). For exact-normalized targets delegate
            // strictly to `est.reliable_log_z()`; for relative integrals publish only when reliable.
            let log_ev = if est.is_absolute_evidence {
                est.reliable_log_z()
            } else if est.log_z_reliability.is_reliable() {
                Some(est.log_z_hat)
            } else {
                None
            };
            let se = est.log_z_mcse.is_finite().then_some(est.log_z_mcse);
            (log_ev, se, Some(reliability))
        }
        None => (None, None, None),
    };
    serde_json::json!({
        "engine": "cascade-0.8",
        "route": "Cascade",
        "kernel": out.diagnostics.kernel,
        "log_evidence": log_evidence,
        "log_z_se": log_z_se,
        "log_z_reliability": log_z_reliability,
        "eval_count": out.diagnostics.total_evals,
        "n_chains": out.n_chains(),
        "n_draws": out.draws_per_chain(),
        "n_divergent": out.diagnostics.n_divergent,
    })
}

/// Run `Numenomics Cascade` (production Cascade v0.8, or MAMS when
/// `NUMENOMICS_CASCADE_FLAG_MAMS` is set) on a registered [`NumenomicsOracle`].
///
/// Automatically parallelizes chains when `affinity == ConcurrentWorkers` and runs strictly
/// on the caller thread when `affinity != ConcurrentWorkers`. Writes a NUL-terminated JSON
/// summary to `out_summary_json` (if non-null; caller frees via [`numenomics_string_free`]).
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
        let desc = adapter.descriptor();
        let device = ExecutionDevice::cpu();
        let plan = build_cascade_plan(n_chains, n_warmup, n_draws, seed, mode_flags);

        if (mode_flags & NUMENOMICS_CASCADE_FLAG_MAMS) != 0 {
            let mams_cfg = MamsConfig::default();
            let mams_res = if inner.guard.affinity == ExecutionAffinity::ConcurrentWorkers
                && plan.n_chains > 1
            {
                match plan.prepare_parallel(&adapter, &device) {
                    Ok(prepared) => run_mams_parallel(prepared, &mams_cfg),
                    Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                }
            } else {
                match plan.prepare(&adapter, &device) {
                    Ok(prepared) => run_mams_local(prepared, &mams_cfg),
                    Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                }
            };
            return match mams_res {
                Ok(result) => {
                    let summary = mams_cascade_summary(&result, plan.n_chains, plan.n_draws);
                    // SAFETY: `out_result` is non-null and writable; `out_summary_json` / `out_err` are checked.
                    unsafe {
                        write_json_and_result(
                            result,
                            &summary,
                            out_result,
                            out_summary_json,
                            out_err,
                        )
                    }
                }
                Err(e) => write_error(out_err, oracle_error_code(&e), e.to_string()),
            };
        }

        if let Err(e) = plan.check_compatibility(&desc, &device) {
            return write_error(out_err, plan_error_code(&e), e.to_string());
        }

        let parallel_chains =
            inner.guard.affinity == ExecutionAffinity::ConcurrentWorkers && plan.n_chains > 1;
        let cfg = build_prod_cascade_config(
            plan.n_chains,
            n_warmup,
            plan.n_draws,
            max_evals,
            seed,
            mode_flags,
            parallel_chains,
        );

        let out = if inner.guard.affinity == ExecutionAffinity::ConcurrentWorkers {
            let target = ConcurrentFfiTarget::new(&inner);
            let out = run_prod_cascade(&target, &cfg);
            if let Some(fatal) = target.take_fatal_error() {
                return write_error(out_err, oracle_error_code(&fatal), fatal.to_string());
            }
            out
        } else {
            let eval = match adapter.acquire_evaluator() {
                Ok(ev) => ev,
                Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
            };
            let target = LocalFfiTarget::new(desc.clone(), eval);
            let out = numenomics_engine::cascade_core::par::with_serial_execution(|| {
                run_prod_cascade(&target, &cfg)
            });
            if let Some(fatal) = target.take_fatal_error() {
                return write_error(out_err, oracle_error_code(&fatal), fatal.to_string());
            }
            out
        };

        match cascade_output_to_result(&desc, device, seed, &out) {
            Ok(result) => {
                let summary = prod_cascade_summary(&out);
                // SAFETY: `out_result` is non-null and writable; `out_summary_json` / `out_err` are checked.
                unsafe {
                    write_json_and_result(result, &summary, out_result, out_summary_json, out_err)
                }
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

/// Run `Numenomics Cascade` (production Cascade v0.8, or MAMS when
/// `NUMENOMICS_CASCADE_FLAG_MAMS` is set) directly on a compiled `BridgeStan` shared
/// library in pure Rust with zero Python/foreign callback overhead.
///
/// Uses `NonThreadedPolicy::ProcessGlobalLock` for non-`STAN_THREADS` libraries (running
/// single-threaded) and concurrent per-worker evaluators when the library was compiled
/// with `STAN_THREADS=true`.
///
/// # Safety
/// `library_path` must be a valid NUL-terminated UTF-8 C string; `data_json_path` must be null
/// or a valid NUL-terminated UTF-8 C string (JSON file path or JSON literal); `out_result`,
/// `out_summary_json` (if non-null), and `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_run_cascade_stan(
    library_path: *const c_char,
    data_json_path: *const c_char,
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
        if library_path.is_null() || out_result.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "library_path or out_result pointer is null",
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

        // SAFETY: `library_path` is a non-null NUL-terminated C string per caller contract.
        let lib_path = match unsafe { CStr::from_ptr(library_path) }.to_str() {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "library_path must not be empty",
                );
            }
            Err(e) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("library_path is not valid UTF-8: {e}"),
                );
            }
        };

        let data_json = if data_json_path.is_null() {
            None
        } else {
            // SAFETY: `data_json_path` is a non-null NUL-terminated C string per caller contract.
            match unsafe { CStr::from_ptr(data_json_path) }.to_str() {
                Ok(s) if !s.is_empty() => Some(s.to_owned()),
                Ok(_) => None,
                Err(e) => {
                    return write_error(
                        out_err,
                        NUMENOMICS_ERR_INVALID_ARG,
                        format!("data_json_path is not valid UTF-8: {e}"),
                    );
                }
            }
        };

        let request_evidence = (mode_flags & NUMENOMICS_CASCADE_REQUEST_EVIDENCE) != 0;
        let exact_constants = (mode_flags & NUMENOMICS_CASCADE_FLAG_EXACT_CONSTANTS) != 0;
        let mut bs_cfg = BridgeStanConfig::new(lib_path)
            .with_model_construction_seed(model_construction_seed_from_root(seed))
            .with_gq_seed(gq_seed_from_root(seed, 0))
            .with_propto(!(request_evidence || exact_constants))
            .with_jacobian(true)
            .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock);
        if let Some(dj) = data_json {
            bs_cfg = bs_cfg.with_data_json(dj);
        }
        if exact_constants {
            bs_cfg = bs_cfg.with_attested_normalization(ConstantAttestation::Exact {
                justification: "Caller explicitly passed NUMENOMICS_CASCADE_FLAG_EXACT_CONSTANTS via numenomics_run_cascade_stan (propto=false)".to_owned(),
            });
        }

        let oracle = match BridgeStanOracle::open(bs_cfg) {
            Ok(o) => StanDomainAdapter::new(o),
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };

        let desc = oracle.descriptor();
        let device = ExecutionDevice::cpu();
        let plan = build_cascade_plan(n_chains, n_warmup, n_draws, seed, mode_flags);

        if (mode_flags & NUMENOMICS_CASCADE_FLAG_MAMS) != 0 {
            let mams_cfg = MamsConfig::default();
            let mams_res =
                if desc.affinity == ExecutionAffinity::ConcurrentWorkers && plan.n_chains > 1 {
                    match plan.prepare_parallel(&oracle, &device) {
                        Ok(prepared) => run_mams_parallel(prepared, &mams_cfg),
                        Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                    }
                } else {
                    match plan.prepare(&oracle, &device) {
                        Ok(prepared) => run_mams_local(prepared, &mams_cfg),
                        Err(e) => return write_error(out_err, plan_error_code(&e), e.to_string()),
                    }
                };
            return match mams_res {
                Ok(result) => {
                    let summary = mams_cascade_summary(&result, plan.n_chains, plan.n_draws);
                    // SAFETY: `out_result` is non-null and writable; `out_summary_json` / `out_err` are checked.
                    unsafe {
                        write_json_and_result(
                            result,
                            &summary,
                            out_result,
                            out_summary_json,
                            out_err,
                        )
                    }
                }
                Err(e) => write_error(out_err, oracle_error_code(&e), e.to_string()),
            };
        }

        if let Err(e) = plan.check_compatibility(&desc, &device) {
            return write_error(out_err, plan_error_code(&e), e.to_string());
        }

        let parallel_chains =
            desc.affinity == ExecutionAffinity::ConcurrentWorkers && plan.n_chains > 1;
        let cfg = build_prod_cascade_config(
            plan.n_chains,
            n_warmup,
            plan.n_draws,
            max_evals,
            seed,
            mode_flags,
            parallel_chains,
        );
        let target = ScopedSyncOracleTarget::new(&oracle, desc.clone());
        let out = if desc.affinity == ExecutionAffinity::ConcurrentWorkers {
            run_prod_cascade(&target, &cfg)
        } else {
            numenomics_engine::cascade_core::par::with_serial_execution(|| {
                run_prod_cascade(&target, &cfg)
            })
        };
        if let Some(fatal) = target.take_fatal_error() {
            return write_error(out_err, oracle_error_code(&fatal), fatal.to_string());
        }

        match cascade_output_to_result(&desc, device, seed, &out) {
            Ok(result) => {
                let summary = prod_cascade_summary(&out);
                // SAFETY: `out_result` is non-null and writable; `out_summary_json` / `out_err` are checked.
                unsafe {
                    write_json_and_result(result, &summary, out_result, out_summary_json, out_err)
                }
            }
            Err(e) => write_error(out_err, oracle_error_code(&e), e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_run_cascade_stan",
        )
    })
}

/// Fit a native Rust `CascadeMdn` Mixture Density Network on `(train_y, train_theta)` and
/// deterministically sample `n_samples_per_eval` posterior draws for each of `n_eval` observations.
///
/// Writes samples row-major `[n_eval, n_samples_per_eval, d_theta]` into `out_samples`,
/// optional log proposal densities `[n_eval, n_samples_per_eval]` into `out_log_q` (if non-null),
/// and an optional NUL-terminated JSON summary into `out_summary_json` (if non-null; caller frees
/// via [`numenomics_string_free`]).
///
/// # Safety
/// - `train_y` must point to `n_train * d_y` readable `double`s.
/// - `train_theta` must point to `n_train * d_theta` readable `double`s.
/// - `eval_y` must point to `n_eval * d_y` readable `double`s.
/// - `out_samples` must point to `n_eval * n_samples_per_eval * d_theta` writable `double`s.
/// - `out_log_q`, if non-null, must point to `n_eval * n_samples_per_eval` writable `double`s.
/// - `out_summary_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_sbi_mdn_fit_and_sample(
    train_y: *const f64,
    n_train: usize,
    d_y: usize,
    train_theta: *const f64,
    d_theta: usize,
    eval_y: *const f64,
    n_eval: usize,
    n_components: usize,
    hidden_dim: usize,
    max_epochs: usize,
    n_samples_per_eval: usize,
    seed: u64,
    out_samples: *mut f64,
    out_log_q: *mut f64,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        if train_y.is_null()
            || train_theta.is_null()
            || (n_eval > 0 && eval_y.is_null())
            || (n_eval > 0 && n_samples_per_eval > 0 && out_samples.is_null())
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_sbi_mdn_fit_and_sample",
            );
        }
        let Some(train_y_len) = n_train.checked_mul(d_y) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_y overflow",
            );
        };
        let Some(train_th_len) = n_train.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_theta overflow",
            );
        };
        let Some(eval_y_len) = n_eval.checked_mul(d_y) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_eval * d_y overflow");
        };
        let Some(total_draws) = n_eval.checked_mul(n_samples_per_eval) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_eval * n_samples_per_eval overflow",
            );
        };
        let Some(out_samples_len) = total_draws.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "out_samples length overflow",
            );
        };

        // SAFETY: Caller guarantees `train_y` points to `train_y_len` readable `f64`s.
        let Some(train_y_slice) = (unsafe { checked_slice(train_y, train_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_y slice",
            );
        };
        // SAFETY: Caller guarantees `train_theta` points to `train_th_len` readable `f64`s.
        let Some(train_th_slice) = (unsafe { checked_slice(train_theta, train_th_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_theta slice",
            );
        };
        // SAFETY: Caller guarantees `eval_y` points to `eval_y_len` readable `f64`s when non-empty.
        let Some(eval_y_slice) = (unsafe { checked_slice(eval_y, eval_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned eval_y slice",
            );
        };

        let mut cfg = CascadeMdnConfig {
            seed,
            ..CascadeMdnConfig::default()
        };
        if n_components > 0 {
            cfg.n_components = n_components;
        }
        if hidden_dim > 0 {
            cfg.hidden_dim = hidden_dim;
        }
        if max_epochs > 0 {
            cfg.max_epochs = max_epochs;
        }

        let (mdn, summary) =
            match CascadeMdn::fit(train_y_slice, n_train, d_y, train_th_slice, d_theta, &cfg) {
                Ok(pair) => pair,
                Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
            };

        if total_draws > 0 {
            let (samples, log_q) =
                match mdn.sample_eval_batch(eval_y_slice, n_eval, n_samples_per_eval, seed) {
                    Ok(pair) => pair,
                    Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
                };
            // SAFETY: `out_samples` is non-null with capacity `out_samples_len`.
            unsafe {
                ptr::copy_nonoverlapping(samples.as_ptr(), out_samples, out_samples_len);
            }
            if !out_log_q.is_null() {
                // SAFETY: `out_log_q` is non-null with capacity `total_draws`.
                unsafe {
                    ptr::copy_nonoverlapping(log_q.as_ptr(), out_log_q, total_draws);
                }
            }
        }

        if !out_summary_json.is_null() {
            let mut buf = Vec::with_capacity(256);
            if let Err(e) = serde_json::to_writer(&mut buf, &summary) {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
            }
            buf.push(0);
            match CString::from_vec_with_nul(buf) {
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

        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_mdn_fit_and_sample",
        )
    })
}

/// Opaque frozen Rust `CascadeSbiAuto` neural posterior model handle.
///
/// Created once by [`numenomics_sbi_auto_fit`], sampled repeatedly via
/// [`numenomics_sbi_model_sample`], and released via [`numenomics_sbi_model_free`].
#[derive(Debug)]
pub struct NumenomicsSbiModel {
    model: CascadeSbiAuto,
    d_y: usize,
    d_theta: usize,
}

/// Fit `CascadeSbiAuto` (`CascadeMdn` vs `CascadeFlow`, selected by held-out validation NLL)
/// once on `(train_y, train_theta)` and return a frozen opaque [`NumenomicsSbiModel`] handle.
///
/// Caller owns `*out_model` and must free it with [`numenomics_sbi_model_free`].
/// If `out_summary_json` is non-null, receives a NUL-terminated JSON summary (caller frees
/// via [`numenomics_string_free`]).
///
/// # Safety
/// - `train_y` must point to `n_train * d_y` readable `double`s.
/// - `train_theta` must point to `n_train * d_theta` readable `double`s.
/// - `out_model` must be a valid non-null writable pointer.
/// - `out_summary_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_sbi_auto_fit(
    train_y: *const f64,
    n_train: usize,
    d_y: usize,
    train_theta: *const f64,
    d_theta: usize,
    n_components: usize,
    n_flow_blocks: usize,
    hidden_dim: usize,
    max_epochs: usize,
    seed: u64,
    out_model: *mut *mut NumenomicsSbiModel,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_model.is_null() {
            // SAFETY: `out_model` is non-null.
            unsafe {
                *out_model = ptr::null_mut();
            }
        }
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        if train_y.is_null() || train_theta.is_null() || out_model.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_sbi_auto_fit",
            );
        }
        let Some(train_y_len) = n_train.checked_mul(d_y) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_y overflow",
            );
        };
        let Some(train_th_len) = n_train.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_theta overflow",
            );
        };

        // SAFETY: Caller guarantees `train_y` points to `train_y_len` readable `f64`s.
        let Some(train_y_slice) = (unsafe { checked_slice(train_y, train_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_y slice",
            );
        };
        // SAFETY: Caller guarantees `train_theta` points to `train_th_len` readable `f64`s.
        let Some(train_th_slice) = (unsafe { checked_slice(train_theta, train_th_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_theta slice",
            );
        };

        let mut cfg = CascadeSbiAutoConfig {
            seed,
            ..CascadeSbiAutoConfig::default()
        };
        if n_components > 0 {
            cfg.n_components = n_components;
        }
        if n_flow_blocks > 0 {
            cfg.n_flow_blocks = n_flow_blocks;
        }
        if hidden_dim > 0 {
            cfg.hidden_dim = hidden_dim;
        }
        if max_epochs > 0 {
            cfg.max_epochs = max_epochs;
        }

        let (model, summary) =
            match CascadeSbiAuto::fit(train_y_slice, n_train, d_y, train_th_slice, d_theta, &cfg) {
                Ok(pair) => pair,
                Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
            };

        if !out_summary_json.is_null() {
            let mut buf = Vec::with_capacity(256);
            if let Err(e) = serde_json::to_writer(&mut buf, &summary) {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
            }
            buf.push(0);
            match CString::from_vec_with_nul(buf) {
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

        let handle = Box::new(NumenomicsSbiModel {
            model,
            d_y,
            d_theta,
        });
        // SAFETY: `out_model` is non-null and writable.
        unsafe {
            *out_model = Box::into_raw(handle);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_auto_fit",
        )
    })
}

/// Draw `n_samples_per_eval` posterior samples for each of `n_eval` conditioning rows in `eval_y`
/// (`[n_eval, d_y]` row-major) from a frozen [`NumenomicsSbiModel`] without retraining.
///
/// Writes `[n_eval, n_samples_per_eval, d_theta]` row-major into `out_samples`, and optionally
/// `[n_eval, n_samples_per_eval]` log proposal densities into `out_log_q` (if non-null).
///
/// # Safety
/// - `model` must be a valid non-null handle returned by [`numenomics_sbi_auto_fit`] and not yet freed.
/// - `eval_y` must point to `n_eval * d_y` readable `double`s (when `n_eval > 0`).
/// - `out_samples` must point to `n_eval * n_samples_per_eval * d_theta` writable `double`s
///   (when `n_eval > 0 && n_samples_per_eval > 0`).
/// - `out_log_q`, if non-null, must point to `n_eval * n_samples_per_eval` writable `double`s.
/// - `out_err`, if non-null, must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_sbi_model_sample(
    model: *const NumenomicsSbiModel,
    eval_y: *const f64,
    n_eval: usize,
    n_samples_per_eval: usize,
    seed: u64,
    out_samples: *mut f64,
    out_log_q: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null()
            || (n_eval > 0 && eval_y.is_null())
            || (n_eval > 0 && n_samples_per_eval > 0 && out_samples.is_null())
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_sbi_model_sample",
            );
        }
        // SAFETY: `model` is non-null and points to a live `NumenomicsSbiModel`.
        let handle = unsafe { &*model };

        let Some(eval_y_len) = n_eval.checked_mul(handle.d_y) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_eval * d_y overflow");
        };
        let Some(total_draws) = n_eval.checked_mul(n_samples_per_eval) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_eval * n_samples_per_eval overflow",
            );
        };
        let Some(out_samples_len) = total_draws.checked_mul(handle.d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "out_samples length overflow",
            );
        };

        if total_draws == 0 {
            return NUMENOMICS_OK;
        }

        // SAFETY: Caller guarantees `eval_y` points to `eval_y_len` readable `f64`s.
        let Some(eval_y_slice) = (unsafe { checked_slice(eval_y, eval_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned eval_y slice",
            );
        };
        let (samples, log_q) =
            match handle
                .model
                .sample_eval_batch(eval_y_slice, n_eval, n_samples_per_eval, seed)
            {
                Ok(pair) => pair,
                Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
            };

        // SAFETY: `out_samples` is non-null with capacity `out_samples_len`.
        unsafe {
            ptr::copy_nonoverlapping(samples.as_ptr(), out_samples, out_samples_len);
        }
        if !out_log_q.is_null() {
            // SAFETY: `out_log_q` is non-null with capacity `total_draws`.
            unsafe {
                ptr::copy_nonoverlapping(log_q.as_ptr(), out_log_q, total_draws);
            }
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_model_sample",
        )
    })
}

/// Free a [`NumenomicsSbiModel`] handle returned by [`numenomics_sbi_auto_fit`].
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `model` must be null or a valid handle returned by [`numenomics_sbi_auto_fit`] and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_sbi_model_free(model: *mut NumenomicsSbiModel) {
    if !model.is_null() {
        // SAFETY: `model` was allocated via `Box::into_raw` in `numenomics_sbi_auto_fit`.
        unsafe {
            drop(Box::from_raw(model));
        }
    }
}

/// Fit both `CascadeMdn` and `CascadeFlow` on `(train_y, train_theta)`, auto-select the better
/// model by held-out validation NLL, and sample `n_samples_per_eval` posterior draws for each
/// of `n_eval` observations.
///
/// # Safety
/// - `train_y` must point to `n_train * d_y` readable `double`s.
/// - `train_theta` must point to `n_train * d_theta` readable `double`s.
/// - `eval_y` must point to `n_eval * d_y` readable `double`s (when `n_eval > 0`).
/// - `out_samples` must point to `n_eval * n_samples_per_eval * d_theta` writable `double`s.
/// - `out_log_q`, if non-null, must point to `n_eval * n_samples_per_eval` writable `double`s.
/// - `out_summary_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_sbi_auto_fit_and_sample(
    train_y: *const f64,
    n_train: usize,
    d_y: usize,
    train_theta: *const f64,
    d_theta: usize,
    eval_y: *const f64,
    n_eval: usize,
    n_components: usize,
    n_flow_blocks: usize,
    hidden_dim: usize,
    max_epochs: usize,
    n_samples_per_eval: usize,
    seed: u64,
    out_samples: *mut f64,
    out_log_q: *mut f64,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        if train_y.is_null()
            || train_theta.is_null()
            || (n_eval > 0 && eval_y.is_null())
            || (n_eval > 0 && n_samples_per_eval > 0 && out_samples.is_null())
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_sbi_auto_fit_and_sample",
            );
        }
        let Some(train_y_len) = n_train.checked_mul(d_y) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_y overflow",
            );
        };
        let Some(train_th_len) = n_train.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_theta overflow",
            );
        };
        let Some(eval_y_len) = n_eval.checked_mul(d_y) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_eval * d_y overflow");
        };
        let Some(total_draws) = n_eval.checked_mul(n_samples_per_eval) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_eval * n_samples_per_eval overflow",
            );
        };
        let Some(out_samples_len) = total_draws.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "out_samples length overflow",
            );
        };

        // SAFETY: Caller guarantees `train_y` points to `train_y_len` readable `f64`s.
        let Some(train_y_slice) = (unsafe { checked_slice(train_y, train_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_y slice",
            );
        };
        // SAFETY: Caller guarantees `train_theta` points to `train_th_len` readable `f64`s.
        let Some(train_th_slice) = (unsafe { checked_slice(train_theta, train_th_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_theta slice",
            );
        };
        // SAFETY: Caller guarantees `eval_y` points to `eval_y_len` readable `f64`s when non-empty.
        let Some(eval_y_slice) = (unsafe { checked_slice(eval_y, eval_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned eval_y slice",
            );
        };

        let mut cfg = CascadeSbiAutoConfig {
            seed,
            ..CascadeSbiAutoConfig::default()
        };
        if n_components > 0 {
            cfg.n_components = n_components;
        }
        if n_flow_blocks > 0 {
            cfg.n_flow_blocks = n_flow_blocks;
        }
        if hidden_dim > 0 {
            cfg.hidden_dim = hidden_dim;
        }
        if max_epochs > 0 {
            cfg.max_epochs = max_epochs;
        }

        let (model, summary) =
            match CascadeSbiAuto::fit(train_y_slice, n_train, d_y, train_th_slice, d_theta, &cfg) {
                Ok(pair) => pair,
                Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
            };

        if total_draws > 0 {
            let (samples, log_q) =
                match model.sample_eval_batch(eval_y_slice, n_eval, n_samples_per_eval, seed) {
                    Ok(pair) => pair,
                    Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
                };
            // SAFETY: `out_samples` is non-null with capacity `out_samples_len`.
            unsafe {
                ptr::copy_nonoverlapping(samples.as_ptr(), out_samples, out_samples_len);
            }
            if !out_log_q.is_null() {
                // SAFETY: `out_log_q` is non-null with capacity `total_draws`.
                unsafe {
                    ptr::copy_nonoverlapping(log_q.as_ptr(), out_log_q, total_draws);
                }
            }
        }

        if !out_summary_json.is_null() {
            let mut buf = Vec::with_capacity(256);
            if let Err(e) = serde_json::to_writer(&mut buf, &summary) {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
            }
            buf.push(0);
            match CString::from_vec_with_nul(buf) {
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

        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_auto_fit_and_sample",
        )
    })
}

/// Fit a permutation-invariant `DeepSetEncoder` + MDN posterior head on variable-`N` exchangeable
/// observation sets and sample `n_samples` posterior draws for `eval_set`.
///
/// # Safety
/// - `train_set_lens` must point to `n_train_sets` readable `size_t` values (each >= 1).
/// - `train_sets_flat` must point to `sum(train_set_lens) * d_x` readable `double`s.
/// - `train_theta` must point to `n_train_sets * d_theta` readable `double`s.
/// - `eval_set` must point to `eval_set_len * d_x` readable `double`s (when `n_samples > 0`).
/// - `out_samples` must point to `n_samples * d_theta` writable `double`s (when `n_samples > 0`).
/// - `out_log_q`, if non-null, must point to `n_samples` writable `double`s.
/// - `out_summary_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_sbi_deepset_fit_and_sample(
    train_sets_flat: *const f64,
    train_set_lens: *const usize,
    n_train_sets: usize,
    d_x: usize,
    train_theta: *const f64,
    d_theta: usize,
    eval_set: *const f64,
    eval_set_len: usize,
    embed_dim: usize,
    summary_dim: usize,
    hidden_dim: usize,
    n_components: usize,
    max_epochs: usize,
    n_samples: usize,
    seed: u64,
    out_samples: *mut f64,
    out_log_q: *mut f64,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        if train_sets_flat.is_null()
            || train_set_lens.is_null()
            || train_theta.is_null()
            || (n_samples > 0 && (eval_set.is_null() || out_samples.is_null()))
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_sbi_deepset_fit_and_sample",
            );
        }
        // SAFETY: Caller guarantees `train_set_lens` points to `n_train_sets` readable `usize`s.
        let Some(lens) = (unsafe { checked_slice(train_set_lens, n_train_sets) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_set_lens slice",
            );
        };
        let mut total_obs = 0_usize;
        for &l in lens {
            let Some(next) = total_obs.checked_add(l) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "train_set_lens sum overflow",
                );
            };
            total_obs = next;
        }
        let Some(total_x_len) = total_obs.checked_mul(d_x) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "total_obs * d_x overflow",
            );
        };
        let Some(train_th_len) = n_train_sets.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train_sets * d_theta overflow",
            );
        };
        let Some(eval_x_len) = eval_set_len.checked_mul(d_x) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "eval_set_len * d_x overflow",
            );
        };
        let Some(out_samples_len) = n_samples.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_samples * d_theta overflow",
            );
        };

        // SAFETY: Caller guarantees `train_sets_flat` points to `total_x_len` readable `f64`s.
        let Some(flat_x) = (unsafe { checked_slice(train_sets_flat, total_x_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_sets_flat slice",
            );
        };
        // SAFETY: Caller guarantees `train_theta` points to `train_th_len` readable `f64`s.
        let Some(train_th_slice) = (unsafe { checked_slice(train_theta, train_th_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_theta slice",
            );
        };

        let mut set_slices: Vec<&[f64]> = Vec::with_capacity(n_train_sets);
        let mut off = 0_usize;
        for &l in lens {
            let n_el = l * d_x;
            set_slices.push(&flat_x[off..off + n_el]);
            off += n_el;
        }

        let mut cfg = DeepSetConfig {
            seed,
            ..DeepSetConfig::default()
        };
        if embed_dim > 0 {
            cfg.embed_dim = embed_dim;
        }
        if summary_dim > 0 {
            cfg.summary_dim = summary_dim;
        }
        if hidden_dim > 0 {
            cfg.hidden_dim = hidden_dim;
        }
        if n_components > 0 {
            cfg.n_components = n_components;
        }
        if max_epochs > 0 {
            cfg.max_epochs = max_epochs;
        }

        let (model, summary) =
            match CascadeDeepSetSbi::fit(&set_slices, d_x, train_th_slice, d_theta, &cfg) {
                Ok(pair) => pair,
                Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
            };

        if n_samples > 0 {
            // SAFETY: Caller guarantees `eval_set` points to `eval_x_len` readable `f64`s.
            let Some(eval_slice) = (unsafe { checked_slice(eval_set, eval_x_len) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned eval_set slice",
                );
            };
            let (samples, log_q) = match model.sample(eval_slice, eval_set_len, n_samples, seed) {
                Ok(pair) => pair,
                Err(e) => return write_error(out_err, oracle_error_code(&e), e.to_string()),
            };
            // SAFETY: `out_samples` is non-null with capacity `out_samples_len`.
            unsafe {
                ptr::copy_nonoverlapping(samples.as_ptr(), out_samples, out_samples_len);
            }
            if !out_log_q.is_null() {
                // SAFETY: `out_log_q` is non-null with capacity `n_samples`.
                unsafe {
                    ptr::copy_nonoverlapping(log_q.as_ptr(), out_log_q, n_samples);
                }
            }
        }

        if !out_summary_json.is_null() {
            let mut buf = Vec::with_capacity(256);
            if let Err(e) = serde_json::to_writer(&mut buf, &summary) {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
            }
            buf.push(0);
            match CString::from_vec_with_nul(buf) {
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

        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_deepset_fit_and_sample",
        )
    })
}

#[derive(Serialize)]
struct VulkanProbeJson {
    vulkan_available: bool,
    adapter_name: String,
    backend: String,
    shader_f64_supported: bool,
    device_type: String,
    driver: String,
    max_buffer_size: u64,
    device_label: String,
}

/// Probe host vendor-neutral Vulkan compute availability (`wgpu` `SHADER_F64`) and return a
/// NUL-terminated JSON report in `out_json` (caller frees via [`numenomics_string_free`]).
///
/// # Safety
/// `out_json` and `out_err` (if non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_vulkan_probe_json(
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "out_json pointer is null in numenomics_vulkan_probe_json",
            );
        }
        // SAFETY: `out_json` is non-null.
        unsafe {
            *out_json = ptr::null_mut();
        }
        let report = probe_vulkan_adapter();
        let device_label = if report.vulkan_available && report.shader_f64 {
            format!("vulkan:gpu:{}", report.adapter_name)
        } else {
            "cpu:fp64".to_owned()
        };
        let payload = VulkanProbeJson {
            vulkan_available: report.vulkan_available,
            adapter_name: report.adapter_name,
            backend: report.backend,
            shader_f64_supported: report.shader_f64,
            device_type: report.device_type,
            driver: report.driver,
            max_buffer_size: report.max_buffer_size,
            device_label,
        };
        let mut buf = Vec::with_capacity(256);
        if let Err(e) = serde_json::to_writer(&mut buf, &payload) {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
        }
        buf.push(0);
        match CString::from_vec_with_nul(buf) {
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
            "panic in numenomics_vulkan_probe_json",
        )
    })
}

#[derive(Deserialize)]
struct VulkanCascadeJsonSpec {
    target: VulkanCascadeTarget,
    #[serde(default)]
    proposal_charts: Option<Vec<DefensiveProposalChart>>,
    #[serde(default)]
    config: VulkanCascadeConfig,
}

#[derive(Serialize)]
struct VulkanCascadeJsonResult {
    draws: Vec<f64>,
    log_weights: Vec<f64>,
    log_z_hat: f64,
    ess: f64,
    posterior_mean: Vec<f64>,
    posterior_var: Vec<f64>,
    hmc_accept_rate: f64,
    device_label: String,
    backend_used: String,
    elapsed_ms: f64,
}

/// Run batched vendor-neutral Vulkan (`wgpu` `SHADER_F64`) / CPU FP64 Cascade from a JSON
/// specification and write a NUL-terminated JSON result into `out_json` (caller frees via
/// [`numenomics_string_free`]).
///
/// # Safety
/// `spec_json` must be a valid NUL-terminated UTF-8 C string; `out_json` and `out_err` (if
/// non-null) must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_run_vulkan_cascade_json(
    spec_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if spec_json.is_null() || out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "spec_json or out_json pointer is null in numenomics_run_vulkan_cascade_json",
            );
        }
        // SAFETY: `out_json` is non-null.
        unsafe {
            *out_json = ptr::null_mut();
        }
        // SAFETY: `spec_json` is a non-null NUL-terminated C string per caller contract.
        let spec_str = match unsafe { CStr::from_ptr(spec_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let spec: VulkanCascadeJsonSpec = match serde_json::from_str(spec_str) {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };

        let t0 = Instant::now();
        let dim = spec.target.dim();
        let proposal = match spec.proposal_charts {
            Some(charts) => match DefensiveProposal::new(charts) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
            None => match DefensiveProposal::single_isotropic(vec![0.0; dim], 1.5) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
        };

        let engine = match VulkanCascadeEngine::new(spec.config) {
            Ok(e) => e,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let batch_res = match engine.run_cascade(&spec.target, &proposal) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        let device_label = if batch_res.backend_used == "Vulkan(SHADER_F64)" {
            format!("vulkan:gpu:{}", batch_res.adapter_report.adapter_name)
        } else if batch_res.backend_used.starts_with("Mixed(") {
            format!(
                "mixed:vulkan:{}+cpu:fp64",
                batch_res.adapter_report.adapter_name
            )
        } else {
            "cpu:fp64".to_owned()
        };
        let payload = VulkanCascadeJsonResult {
            draws: batch_res.draws,
            log_weights: batch_res.log_weights,
            log_z_hat: batch_res.log_evidence,
            ess: batch_res.ess,
            posterior_mean: batch_res.posterior_mean,
            posterior_var: batch_res.posterior_var,
            hmc_accept_rate: batch_res.hmc_accept_rate,
            device_label,
            backend_used: batch_res.backend_used,
            elapsed_ms,
        };

        let mut buf = Vec::with_capacity(1024);
        if let Err(e) = serde_json::to_writer(&mut buf, &payload) {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
        }
        buf.push(0);
        match CString::from_vec_with_nul(buf) {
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
            "panic in numenomics_run_vulkan_cascade_json",
        )
    })
}

#[derive(Serialize)]
struct VulkanCascadeSummaryJsonResult {
    n_draws: usize,
    dim: usize,
    log_z_hat: f64,
    ess: f64,
    posterior_mean: Vec<f64>,
    posterior_var: Vec<f64>,
    hmc_accept_rate: f64,
    device_label: String,
    backend_used: String,
    elapsed_ms: f64,
}

/// Run batched vendor-neutral Vulkan (`wgpu` `SHADER_F64`) / CPU FP64 Cascade from a JSON
/// specification, writing `draws` (`[n_draws * dim]`) and `log_weights` (`[n_draws]`) directly
/// into caller-provided binary `f64` buffers and returning compact scalar diagnostics in
/// `out_summary_json` (caller frees via [`numenomics_string_free`]).
///
/// Either `out_draws` or `out_log_weights` may be null only when its corresponding capacity
/// (`draws_cap` or `weights_cap`) is `0`, in which case that array is omitted.
///
/// # Safety
/// `spec_json` must be a valid NUL-terminated UTF-8 C string; `out_draws` (if non-null) must be
/// writable for `draws_cap` `f64`s; `out_log_weights` (if non-null) must be writable for
/// `weights_cap` `f64`s; `out_summary_json` and `out_err` (if non-null) must be valid writable
/// pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_run_vulkan_cascade_raw(
    spec_json: *const c_char,
    out_draws: *mut f64,
    draws_cap: usize,
    out_log_weights: *mut f64,
    weights_cap: usize,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if spec_json.is_null() || out_summary_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "spec_json or out_summary_json pointer is null in numenomics_run_vulkan_cascade_raw",
            );
        }
        if (draws_cap > 0 && out_draws.is_null()) || (weights_cap > 0 && out_log_weights.is_null())
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "non-zero buffer capacity paired with null output pointer in numenomics_run_vulkan_cascade_raw",
            );
        }
        // SAFETY: `out_summary_json` is non-null.
        unsafe {
            *out_summary_json = ptr::null_mut();
        }
        // SAFETY: `spec_json` is a non-null NUL-terminated C string per caller contract.
        let spec_str = match unsafe { CStr::from_ptr(spec_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let spec: VulkanCascadeJsonSpec = match serde_json::from_str(spec_str) {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };

        let t0 = Instant::now();
        let dim = spec.target.dim();
        let proposal = match spec.proposal_charts {
            Some(charts) => match DefensiveProposal::new(charts) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
            None => match DefensiveProposal::single_isotropic(vec![0.0; dim], 1.5) {
                Ok(p) => p,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            },
        };

        let engine = match VulkanCascadeEngine::new(spec.config) {
            Ok(e) => e,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let batch_res = match engine.run_cascade(&spec.target, &proposal) {
            Ok(r) => r,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        if !out_draws.is_null() {
            if draws_cap < batch_res.draws.len() {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!(
                        "draws_cap ({draws_cap}) smaller than required draws length ({})",
                        batch_res.draws.len()
                    ),
                );
            }
            // SAFETY: `out_draws` is non-null and writable for at least `batch_res.draws.len()` f64s.
            let Some(dst) = (unsafe { checked_slice_mut(out_draws, batch_res.draws.len()) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned out_draws buffer",
                );
            };
            dst.copy_from_slice(&batch_res.draws);
        }
        if !out_log_weights.is_null() {
            if weights_cap < batch_res.log_weights.len() {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!(
                        "weights_cap ({weights_cap}) smaller than required log_weights length ({})",
                        batch_res.log_weights.len()
                    ),
                );
            }
            // SAFETY: `out_log_weights` is non-null and writable for at least `batch_res.log_weights.len()` f64s.
            let Some(dst) =
                (unsafe { checked_slice_mut(out_log_weights, batch_res.log_weights.len()) })
            else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned out_log_weights buffer",
                );
            };
            dst.copy_from_slice(&batch_res.log_weights);
        }

        let device_label = if batch_res.backend_used == "Vulkan(SHADER_F64)" {
            format!("vulkan:gpu:{}", batch_res.adapter_report.adapter_name)
        } else if batch_res.backend_used.starts_with("Mixed(") {
            format!(
                "mixed:vulkan:{}+cpu:fp64",
                batch_res.adapter_report.adapter_name
            )
        } else {
            "cpu:fp64".to_owned()
        };
        let n_draws = batch_res.draws.len().checked_div(dim).unwrap_or(0);
        let summary = VulkanCascadeSummaryJsonResult {
            n_draws,
            dim,
            log_z_hat: batch_res.log_evidence,
            ess: batch_res.ess,
            posterior_mean: batch_res.posterior_mean,
            posterior_var: batch_res.posterior_var,
            hmc_accept_rate: batch_res.hmc_accept_rate,
            device_label,
            backend_used: batch_res.backend_used,
            elapsed_ms,
        };
        write_json_cstring(&summary, out_summary_json, out_err)
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_run_vulkan_cascade_raw",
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

// ============================================================================
// Helper: JSON Serialization to Heap C String
// ============================================================================

fn write_json_cstring<T: Serialize>(
    value: &T,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    let mut buf = Vec::with_capacity(256);
    if let Err(e) = serde_json::to_writer(&mut buf, value) {
        return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
    }
    buf.push(0);
    match CString::from_vec_with_nul(buf) {
        Ok(cstr) => {
            // SAFETY: Caller verified `out_json` is non-null and writable.
            unsafe {
                *out_json = cstr.into_raw();
            }
            NUMENOMICS_OK
        }
        Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
    }
}

// ============================================================================
// Cascade Audit & Harlequin #08 Stein Control Variates
// ============================================================================

#[derive(Deserialize)]
#[serde(default)]
struct AuditConfigJson {
    n_boot: usize,
    ascent_steps: usize,
    n_scouts: usize,
    n_is_per_basin: usize,
    seed: u64,
}

impl Default for AuditConfigJson {
    fn default() -> Self {
        let d = CascadeAuditConfig::default();
        Self {
            n_boot: d.n_boot,
            ascent_steps: d.ascent_steps,
            n_scouts: d.n_scouts,
            n_is_per_basin: d.n_is_per_basin,
            seed: d.seed,
        }
    }
}

impl From<AuditConfigJson> for CascadeAuditConfig {
    fn from(c: AuditConfigJson) -> Self {
        Self {
            n_boot: c.n_boot,
            ascent_steps: c.ascent_steps,
            n_scouts: c.n_scouts,
            n_is_per_basin: c.n_is_per_basin,
            seed: c.seed,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ProbeRowJson {
    Struct(AuditProbes),
    Array([f64; N_PROBES]),
}

impl From<ProbeRowJson> for AuditProbes {
    fn from(row: ProbeRowJson) -> Self {
        match row {
            ProbeRowJson::Struct(p) => p,
            ProbeRowJson::Array(a) => Self::from_array(a),
        }
    }
}

/// Compute the 5 raw Cascade audit probes (`weight_health`, `near_duplicates`, `ksd`,
/// `stein_moments`, `basin_mass`) and write them as a NUL-terminated JSON object into
/// `out_json` (caller frees via [`numenomics_string_free`]).
///
/// - `scores` is nullable: when non-null, must point to `n_draws * dim` row-major `double`s;
///   when null and `oracle_fn` is provided, scores are evaluated via `oracle_fn`; otherwise
///   zero scores are used.
/// - `log_weights` is nullable (when non-null, length `n_draws`).
/// - `oracle_fn` is nullable (uses `BasinSource::Oracle` when provided, else `BasinSource::Skip`).
/// - `config_json` is nullable (defaults to `CascadeAuditConfig::default()`).
///
/// # Safety
/// - `draws` must point to `n_draws * dim` readable `double`s when `n_draws > 0`.
/// - `scores`, if non-null, must point to `n_draws * dim` readable `double`s.
/// - `log_weights`, if non-null, must point to `n_draws` readable `double`s.
/// - `config_json`, if non-null, must be a valid NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid non-null writable pointer; `out_err`, if non-null, must be writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_audit_probes_json(
    draws: *const f64,
    scores: *const f64,
    log_weights: *const f64,
    n_draws: usize,
    dim: usize,
    oracle_fn: Option<NumenomicsAuditOracleFn>,
    oracle_ctx: *mut c_void,
    config_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "out_json pointer is null in numenomics_audit_probes_json",
            );
        }
        // SAFETY: `out_json` is non-null.
        unsafe {
            *out_json = ptr::null_mut();
        }
        if dim == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "dim must be positive in numenomics_audit_probes_json",
            );
        }
        let Some(nd) = n_draws.checked_mul(dim) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_draws * dim overflow in numenomics_audit_probes_json",
            );
        };
        if n_draws > 0 && draws.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "draws pointer is null with n_draws > 0 in numenomics_audit_probes_json",
            );
        }

        let config: CascadeAuditConfig = if config_json.is_null() {
            CascadeAuditConfig::default()
        } else {
            // SAFETY: `config_json` is a non-null NUL-terminated C string per caller contract.
            let cfg_str = match unsafe { CStr::from_ptr(config_json) }.to_str() {
                Ok(s) => s,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            };
            if cfg_str.trim().is_empty() {
                CascadeAuditConfig::default()
            } else {
                match serde_json::from_str::<AuditConfigJson>(cfg_str) {
                    Ok(c) => c.into(),
                    Err(e) => {
                        return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
                    }
                }
            }
        };

        // SAFETY: Caller guarantees `draws` points to `nd` readable `f64`s when non-empty.
        let Some(draws_slice) = (unsafe { checked_slice(draws, nd) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned draws slice",
            );
        };
        let lw_opt: Option<&[f64]> = if log_weights.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees `log_weights` points to `n_draws` readable `f64`s when non-empty.
            let Some(lw) = (unsafe { checked_slice(log_weights, n_draws) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned log_weights slice",
                );
            };
            Some(lw)
        };

        // Check whether input is a short-circuit anomaly before spending oracle calls on scores.
        let invalid_lw = lw_opt.is_some_and(|lw| {
            lw.iter().any(|&v| v.is_nan() || v == f64::INFINITY)
                || !lw.iter().any(|v| v.is_finite())
        });
        let short_circuit =
            n_draws == 0 || invalid_lw || draws_slice.iter().any(|v| !v.is_finite());

        let owned_scores: Vec<f64>;
        let scores_slice: &[f64] = if !scores.is_null() {
            // SAFETY: Caller guarantees `scores` points to `nd` readable `f64`s when non-empty.
            let Some(sc) = (unsafe { checked_slice(scores, nd) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned scores slice",
                );
            };
            sc
        } else if !short_circuit && let Some(cb) = oracle_fn {
            let mut s = vec![0.0_f64; nd];
            let mut grad = vec![0.0_f64; dim];
            for i in 0..n_draws {
                let row = &draws_slice[i * dim..(i + 1) * dim];
                let mut lp = f64::NAN;
                grad.fill(0.0);
                // SAFETY: `row` and `grad` have length `dim`, `lp` is valid writable, `oracle_ctx` is caller-provided.
                let status = unsafe {
                    cb(
                        row.as_ptr(),
                        dim,
                        &raw mut lp,
                        grad.as_mut_ptr(),
                        oracle_ctx,
                    )
                };
                if status != 0 {
                    return write_error(
                        out_err,
                        NUMENOMICS_ERR_ORACLE_EVAL,
                        format!(
                            "audit oracle callback returned error status {status} during score acquisition"
                        ),
                    );
                }
                for j in 0..dim {
                    s[i * dim + j] = if grad[j].is_finite() { grad[j] } else { 0.0 };
                }
            }
            owned_scores = s;
            &owned_scores
        } else {
            owned_scores = vec![0.0_f64; nd];
            &owned_scores
        };

        let input = AuditInput {
            draws: draws_slice,
            scores: scores_slice,
            log_weights: lw_opt,
            n: n_draws,
            dim,
        };

        let mut fatal_status: Option<c_int> = None;
        let probes_res = if let Some(cb) = oracle_fn {
            let mut grad_buf = vec![0.0_f64; dim];
            let mut oracle_closure = |theta: &[f64]| -> Option<(f64, Vec<f64>)> {
                if fatal_status.is_some() {
                    return None;
                }
                let mut lp = f64::NAN;
                if grad_buf.len() == theta.len() {
                    grad_buf.fill(0.0);
                } else {
                    grad_buf.resize(theta.len(), 0.0);
                }
                // SAFETY: `theta` and `grad_buf` have length `theta.len()`, `lp` is valid writable.
                let status = unsafe {
                    cb(
                        theta.as_ptr(),
                        theta.len(),
                        &raw mut lp,
                        grad_buf.as_mut_ptr(),
                        oracle_ctx,
                    )
                };
                if status != 0 {
                    fatal_status = Some(status);
                    return None;
                }
                if lp.is_finite() && grad_buf.iter().all(|g| g.is_finite()) {
                    Some((lp, grad_buf.clone()))
                } else {
                    None
                }
            };
            compute_probes(&input, BasinSource::Oracle(&mut oracle_closure), &config)
        } else {
            compute_probes(&input, BasinSource::Skip, &config)
        };

        if let Some(status) = fatal_status {
            return write_error(
                out_err,
                NUMENOMICS_ERR_ORACLE_EVAL,
                format!("audit oracle callback returned error status {status} during basin census"),
            );
        }

        match probes_res {
            Ok(probes) => write_json_cstring(&probes, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_audit_probes_json",
        )
    })
}

/// Compute the 5 raw Cascade audit probes using a batched oracle callback
/// ([`NumenomicsAuditOracleBatchFn`]) and write them as a NUL-terminated JSON object into
/// `out_json` (caller frees via [`numenomics_string_free`]).
///
/// - `scores` is nullable: when non-null, must point to `n_draws * dim` row-major `double`s;
///   when null and `oracle_batch_fn` is provided, all `n_draws` scores are evaluated in a single
///   batch call; otherwise zero scores are used.
/// - `log_weights` is nullable (when non-null, length `n_draws`).
/// - `oracle_batch_fn` is nullable (uses `BasinSource::BatchOracle` when provided, else `BasinSource::Skip`).
/// - `config_json` is nullable (defaults to `CascadeAuditConfig::default()`).
///
/// # Safety
/// - `draws` must point to `n_draws * dim` readable `double`s when `n_draws > 0`.
/// - `scores`, if non-null, must point to `n_draws * dim` readable `double`s.
/// - `log_weights`, if non-null, must point to `n_draws` readable `double`s.
/// - `config_json`, if non-null, must be a valid NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid non-null writable pointer; `out_err`, if non-null, must be writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_audit_probes_batch_json(
    draws: *const f64,
    scores: *const f64,
    log_weights: *const f64,
    n_draws: usize,
    dim: usize,
    oracle_batch_fn: Option<NumenomicsAuditOracleBatchFn>,
    oracle_ctx: *mut c_void,
    config_json: *const c_char,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "out_json pointer is null in numenomics_audit_probes_batch_json",
            );
        }
        // SAFETY: `out_json` is non-null.
        unsafe {
            *out_json = ptr::null_mut();
        }
        if dim == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "dim must be positive in numenomics_audit_probes_batch_json",
            );
        }
        let Some(nd) = n_draws.checked_mul(dim) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_draws * dim overflow in numenomics_audit_probes_batch_json",
            );
        };
        if n_draws > 0 && draws.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "draws pointer is null with n_draws > 0 in numenomics_audit_probes_batch_json",
            );
        }

        let config: CascadeAuditConfig = if config_json.is_null() {
            CascadeAuditConfig::default()
        } else {
            // SAFETY: `config_json` is a non-null NUL-terminated C string per caller contract.
            let cfg_str = match unsafe { CStr::from_ptr(config_json) }.to_str() {
                Ok(s) => s,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
            };
            if cfg_str.trim().is_empty() {
                CascadeAuditConfig::default()
            } else {
                match serde_json::from_str::<AuditConfigJson>(cfg_str) {
                    Ok(c) => c.into(),
                    Err(e) => {
                        return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
                    }
                }
            }
        };

        // SAFETY: Caller guarantees `draws` points to `nd` readable `f64`s when non-empty.
        let Some(draws_slice) = (unsafe { checked_slice(draws, nd) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned draws slice",
            );
        };
        let lw_opt: Option<&[f64]> = if log_weights.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees `log_weights` points to `n_draws` readable `f64`s when non-empty.
            let Some(lw) = (unsafe { checked_slice(log_weights, n_draws) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned log_weights slice",
                );
            };
            Some(lw)
        };

        // Check whether input is a short-circuit anomaly before spending oracle calls on scores.
        let invalid_lw = lw_opt.is_some_and(|lw| {
            lw.iter().any(|&v| v.is_nan() || v == f64::INFINITY)
                || !lw.iter().any(|v| v.is_finite())
        });
        let short_circuit =
            n_draws == 0 || invalid_lw || draws_slice.iter().any(|v| !v.is_finite());

        let owned_scores: Vec<f64>;
        let scores_slice: &[f64] = if !scores.is_null() {
            // SAFETY: Caller guarantees `scores` points to `nd` readable `f64`s when non-empty.
            let Some(sc) = (unsafe { checked_slice(scores, nd) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned scores slice",
                );
            };
            sc
        } else if !short_circuit && let Some(cb) = oracle_batch_fn {
            let mut lps = vec![f64::NEG_INFINITY; n_draws];
            let mut s = vec![0.0_f64; nd];
            // SAFETY: `draws_slice` has length `n_draws * dim`, `lps` has length `n_draws`,
            // `s` has length `n_draws * dim`, and `oracle_ctx` is caller-provided.
            let status = unsafe {
                cb(
                    draws_slice.as_ptr(),
                    n_draws,
                    dim,
                    lps.as_mut_ptr(),
                    s.as_mut_ptr(),
                    oracle_ctx,
                )
            };
            if status != 0 {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_ORACLE_EVAL,
                    format!(
                        "audit batch oracle callback returned error status {status} during score acquisition"
                    ),
                );
            }
            for i in 0..n_draws {
                let row = &mut s[i * dim..(i + 1) * dim];
                if lps[i].is_finite() {
                    for v in row.iter_mut() {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                } else {
                    row.fill(0.0);
                }
            }
            owned_scores = s;
            &owned_scores
        } else {
            owned_scores = vec![0.0_f64; nd];
            &owned_scores
        };

        let input = AuditInput {
            draws: draws_slice,
            scores: scores_slice,
            log_weights: lw_opt,
            n: n_draws,
            dim,
        };

        let mut fatal_status: Option<c_int> = None;
        let probes_res = if let Some(cb) = oracle_batch_fn {
            let mut batch_closure = |thetas: &[f64],
                                     n_points: usize,
                                     out_lps: &mut [f64],
                                     out_grads: &mut [f64]|
             -> bool {
                if fatal_status.is_some() {
                    return false;
                }
                if n_points == 0 {
                    return true;
                }
                // SAFETY: `thetas` and `out_grads` have length `n_points * dim`,
                // `out_lps` has length `n_points`, `oracle_ctx` is caller-provided.
                let status = unsafe {
                    cb(
                        thetas.as_ptr(),
                        n_points,
                        dim,
                        out_lps.as_mut_ptr(),
                        out_grads.as_mut_ptr(),
                        oracle_ctx,
                    )
                };
                if status != 0 {
                    fatal_status = Some(status);
                    return false;
                }
                true
            };
            compute_probes(
                &input,
                BasinSource::BatchOracle(&mut batch_closure),
                &config,
            )
        } else {
            compute_probes(&input, BasinSource::Skip, &config)
        };

        if let Some(status) = fatal_status {
            return write_error(
                out_err,
                NUMENOMICS_ERR_ORACLE_EVAL,
                format!(
                    "audit batch oracle callback returned error status {status} during basin census"
                ),
            );
        }

        match probes_res {
            Ok(probes) => write_json_cstring(&probes, out_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_audit_probes_batch_json",
        )
    })
}

/// Fit a conformal leave-one-out [`CascadeAuditCalibration`] from a JSON array of clean probe rows
/// (either objects matching `AuditProbes` or 5-element arrays) and write the serialized calibration
/// into `out_calibration_json` (caller frees via [`numenomics_string_free`]).
///
/// # Safety
/// - `clean_probes_json` must be a valid NUL-terminated UTF-8 C string.
/// - `out_calibration_json` must be a valid non-null writable pointer.
/// - `out_err`, if non-null, must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_audit_calibrate_json(
    clean_probes_json: *const c_char,
    target_fpr: f64,
    out_calibration_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_calibration_json.is_null() {
            // SAFETY: `out_calibration_json` is non-null.
            unsafe {
                *out_calibration_json = ptr::null_mut();
            }
        }
        if clean_probes_json.is_null() || out_calibration_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "clean_probes_json or out_calibration_json is null in numenomics_audit_calibrate_json",
            );
        }
        // SAFETY: `clean_probes_json` is a non-null NUL-terminated C string per caller contract.
        let s = match unsafe { CStr::from_ptr(clean_probes_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let raw_rows: Vec<ProbeRowJson> = match serde_json::from_str(s) {
            Ok(v) => v,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let rows: Vec<AuditProbes> = raw_rows.into_iter().map(AuditProbes::from).collect();
        match CascadeAuditCalibration::fit(&rows, target_fpr) {
            Ok(cal) => write_json_cstring(&cal, out_calibration_json, out_err),
            Err(e) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_audit_calibrate_json",
        )
    })
}

/// Score a single probe vector against a frozen [`CascadeAuditCalibration`] JSON object.
///
/// Writes the fused score into `out_score` (if non-null) and `1` (flagged) or `0` (clean) into
/// `out_flagged` (if non-null).
///
/// # Safety
/// - `calibration_json` and `probes_json` must be valid NUL-terminated UTF-8 C strings.
/// - `out_score`, `out_flagged`, and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_audit_score_json(
    calibration_json: *const c_char,
    probes_json: *const c_char,
    out_score: *mut f64,
    out_flagged: *mut c_int,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if calibration_json.is_null() || probes_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "calibration_json or probes_json is null in numenomics_audit_score_json",
            );
        }
        // SAFETY: `calibration_json` is a non-null NUL-terminated C string per caller contract.
        let cal_str = match unsafe { CStr::from_ptr(calibration_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        // SAFETY: `probes_json` is a non-null NUL-terminated C string per caller contract.
        let probes_str = match unsafe { CStr::from_ptr(probes_json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let cal: CascadeAuditCalibration = match serde_json::from_str(cal_str) {
            Ok(c) => c,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let probes: AuditProbes = match serde_json::from_str::<ProbeRowJson>(probes_str) {
            Ok(p) => p.into(),
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let score = cal.score_probes(&probes);
        let flagged = c_int::from(score > cal.threshold);
        if !out_score.is_null() {
            // SAFETY: `out_score` is non-null and writable.
            unsafe {
                *out_score = score;
            }
        }
        if !out_flagged.is_null() {
            // SAFETY: `out_flagged` is non-null and writable.
            unsafe {
                *out_flagged = flagged;
            }
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_audit_score_json",
        )
    })
}

/// Harlequin `#08`: 2-fold cross-fitted ridge-regularized first-order Stein control-variate
/// posterior mean estimator.
///
/// Writes `dim` doubles into `out_mean`. `log_weights` is nullable (uniform weights when null).
///
/// # Safety
/// - `draws` and `scores` must point to `n_draws * dim` readable `double`s when `n_draws > 0`.
/// - `log_weights`, if non-null, must point to `n_draws` readable `double`s.
/// - `out_mean` must point to `dim` writable `double`s.
/// - `out_err`, if non-null, must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_stein_cv_mean(
    draws: *const f64,
    scores: *const f64,
    log_weights: *const f64,
    n_draws: usize,
    dim: usize,
    out_mean: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if dim == 0 {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "dim must be positive in numenomics_stein_cv_mean",
            );
        }
        if out_mean.is_null() || (n_draws > 0 && (draws.is_null() || scores.is_null())) {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_stein_cv_mean",
            );
        }
        let Some(nd) = n_draws.checked_mul(dim) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_draws * dim overflow in numenomics_stein_cv_mean",
            );
        };
        // SAFETY: Caller guarantees `draws` points to `nd` readable `f64`s when non-empty.
        let Some(draws_slice) = (unsafe { checked_slice(draws, nd) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned draws slice",
            );
        };
        // SAFETY: Caller guarantees `scores` points to `nd` readable `f64`s when non-empty.
        let Some(scores_slice) = (unsafe { checked_slice(scores, nd) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned scores slice",
            );
        };
        let lw_opt: Option<&[f64]> = if log_weights.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees `log_weights` points to `n_draws` readable `f64`s when non-empty.
            let Some(lw) = (unsafe { checked_slice(log_weights, n_draws) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned log_weights slice",
                );
            };
            Some(lw)
        };
        let mean = stein_control_variate_mean(draws_slice, scores_slice, lw_opt, n_draws, dim);
        // SAFETY: `out_mean` is non-null with capacity `dim`.
        unsafe {
            ptr::copy_nonoverlapping(mean.as_ptr(), out_mean, dim);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_stein_cv_mean",
        )
    })
}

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
/// [`numenomics_string_free`]).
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
/// [`numenomics_string_free`]).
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
///   `used_exact_gradient`; caller frees via [`numenomics_string_free`]).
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

// ============================================================================
// Prism Amortized & Simulation-Based Inference C ABI
// ============================================================================

/// Opaque frozen Rust [`PrismArtifact`] amortized posterior handle.
///
/// Created by [`numenomics_prism_fit_dense`], [`numenomics_prism_fit_sets`], or
/// [`numenomics_prism_from_json`], queried repeatedly via `numenomics_prism_sample_*` /
/// `numenomics_prism_log_prob_*`, serialized via [`numenomics_prism_to_json`], and released
/// via [`numenomics_prism_free`].
#[derive(Debug)]
pub struct NumenomicsPrismModel {
    pub(crate) artifact: PrismArtifact,
    pub(crate) capability: ArtifactCapability,
    pub(crate) provenance: Option<NumsbiProvenanceV1>,
}

const fn sbi_error_code(err: &SbiError) -> c_int {
    match err {
        SbiError::InvalidConfig { .. }
        | SbiError::DimensionMismatch { .. }
        | SbiError::InsufficientData { .. } => NUMENOMICS_ERR_INVALID_ARG,
        SbiError::NumericalFailure { .. } | SbiError::Oracle(_) => NUMENOMICS_ERR_ORACLE_EVAL,
    }
}

/// Parse optional C-ABI support arrays into `Option<Vec<ParamSupport>>`.
///
/// # Safety
/// If `support_kinds` is non-null, caller guarantees it points to `d_theta` readable `i32`s,
/// and `support_lo` / `support_hi` point to `d_theta` readable `f64`s whenever referenced by
/// a bounded/half-bounded kind.
unsafe fn parse_prism_supports(
    support_kinds: *const i32,
    support_lo: *const f64,
    support_hi: *const f64,
    d_theta: usize,
) -> Result<Option<Vec<ParamSupport>>, (c_int, String)> {
    if support_kinds.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees `support_kinds` points to `d_theta` readable `i32`s.
    let Some(kinds) = (unsafe { checked_slice(support_kinds, d_theta) }) else {
        return Err((
            NUMENOMICS_ERR_INVALID_ARG,
            "invalid or misaligned support_kinds slice".to_owned(),
        ));
    };
    let needs_lo = kinds.iter().any(|&k| k == 1 || k == 2);
    let needs_hi = kinds.iter().any(|&k| k == 1 || k == 3);
    if needs_lo && support_lo.is_null() {
        return Err((
            NUMENOMICS_ERR_NULL_POINTER,
            "support_lo is null when Bounded or LowerBounded support kind is specified".to_owned(),
        ));
    }
    if needs_hi && support_hi.is_null() {
        return Err((
            NUMENOMICS_ERR_NULL_POINTER,
            "support_hi is null when Bounded or UpperBounded support kind is specified".to_owned(),
        ));
    }
    let lo_slice = if needs_lo {
        // SAFETY: Caller guarantees `support_lo` points to `d_theta` readable `f64`s.
        let Some(s) = (unsafe { checked_slice(support_lo, d_theta) }) else {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned support_lo slice".to_owned(),
            ));
        };
        s
    } else {
        &[]
    };
    let hi_slice = if needs_hi {
        // SAFETY: Caller guarantees `support_hi` points to `d_theta` readable `f64`s.
        let Some(s) = (unsafe { checked_slice(support_hi, d_theta) }) else {
            return Err((
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned support_hi slice".to_owned(),
            ));
        };
        s
    } else {
        &[]
    };
    let mut supports = Vec::with_capacity(d_theta);
    for (j, &kind) in kinds.iter().enumerate() {
        let s = match kind {
            0 => ParamSupport::Unbounded,
            1 => ParamSupport::Bounded {
                lo: lo_slice[j],
                hi: hi_slice[j],
            },
            2 => ParamSupport::LowerBounded { lo: lo_slice[j] },
            3 => ParamSupport::UpperBounded { hi: hi_slice[j] },
            other => {
                return Err((
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("unknown support kind {other} at coordinate {j} (expected 0..=3)"),
                ));
            }
        };
        supports.push(s);
    }
    Ok(Some(supports))
}

/// Parse optional `config_json` C string into [`PrismConfig`], applying `seed` unless
/// explicitly overridden inside `config_json`.
///
/// # Safety
/// If `config_json` is non-null, it must be a valid NUL-terminated UTF-8 C string.
unsafe fn parse_prism_config(
    config_json: *const c_char,
    seed: u64,
) -> Result<PrismConfig, (c_int, String)> {
    if config_json.is_null() {
        return Ok(PrismConfig {
            seed,
            ..PrismConfig::default()
        });
    }
    // SAFETY: Caller guarantees `config_json` is a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(config_json) }
        .to_str()
        .map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e.to_string()))?;
    let val: serde_json::Value =
        serde_json::from_str(s).map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e.to_string()))?;
    let has_seed = val.get("seed").is_some();
    let mut cfg: PrismConfig =
        serde_json::from_value(val).map_err(|e| (NUMENOMICS_ERR_INVALID_ARG, e.to_string()))?;
    if !has_seed {
        cfg.seed = seed;
    }
    Ok(cfg)
}

/// Fit a [`PrismArtifact`] on dense observations `train_y [n_train, d_y]` and parameters
/// `train_theta [n_train, d_theta]` with optional coordinate support bounds and JSON config.
///
/// Caller owns `*out_model` and must free it with [`numenomics_prism_free`].
/// If `out_summary_json` is non-null, receives a NUL-terminated JSON summary (caller frees
/// via [`numenomics_string_free`]).
///
/// # Safety
/// - `train_y` must point to `n_train * d_y` readable `double`s.
/// - `train_theta` must point to `n_train * d_theta` readable `double`s.
/// - `support_kinds`, if non-null, must point to `d_theta` readable `int32_t`s (`0=Unbounded`,
///   `1=Bounded`, `2=LowerBounded`, `3=UpperBounded`); `support_lo` / `support_hi` must point to
///   `d_theta` readable `double`s whenever referenced.
/// - `config_json`, if non-null, must be a valid NUL-terminated UTF-8 C string.
/// - `out_model` must be a valid non-null writable pointer.
/// - `out_summary_json` and `out_err`, if non-null, must be valid writable pointers.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_prism_fit_dense(
    train_y: *const f64,
    n_train: usize,
    d_y: usize,
    train_theta: *const f64,
    d_theta: usize,
    support_kinds: *const i32,
    support_lo: *const f64,
    support_hi: *const f64,
    config_json: *const c_char,
    seed: u64,
    out_model: *mut *mut NumenomicsPrismModel,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_model.is_null() {
            // SAFETY: `out_model` is non-null.
            unsafe {
                *out_model = ptr::null_mut();
            }
        }
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        if train_y.is_null() || train_theta.is_null() || out_model.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_prism_fit_dense",
            );
        }
        let Some(train_y_len) = n_train.checked_mul(d_y) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_y overflow",
            );
        };
        let Some(train_th_len) = n_train.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_theta overflow",
            );
        };
        // SAFETY: Caller guarantees `train_y` and `train_theta` are valid readable slices.
        let Some(train_y_slice) = (unsafe { checked_slice(train_y, train_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_y slice",
            );
        };
        // SAFETY: Caller guarantees `train_theta` points to `train_th_len` readable `f64`s.
        let Some(train_th_slice) = (unsafe { checked_slice(train_theta, train_th_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_theta slice",
            );
        };

        // SAFETY: Caller satisfies `support_*` pointer preconditions.
        let supports =
            match unsafe { parse_prism_supports(support_kinds, support_lo, support_hi, d_theta) } {
                Ok(s) => s,
                Err((code, msg)) => return write_error(out_err, code, msg),
            };
        // SAFETY: Caller satisfies `config_json` precondition.
        let cfg = match unsafe { parse_prism_config(config_json, seed) } {
            Ok(c) => c,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let artifact = match Prism::fit_dense(
            train_y_slice,
            n_train,
            d_y,
            train_th_slice,
            d_theta,
            supports,
            &cfg,
        ) {
            Ok(a) => a,
            Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
        };

        if !out_summary_json.is_null() {
            let status = write_json_cstring(artifact.summary(), out_summary_json, out_err);
            if status != NUMENOMICS_OK {
                return status;
            }
        }

        let handle = Box::new(NumenomicsPrismModel {
            artifact,
            capability: ArtifactCapability::NormalizedPosterior,
            provenance: None,
        });
        // SAFETY: `out_model` is non-null and writable.
        unsafe {
            *out_model = Box::into_raw(handle);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_fit_dense",
        )
    })
}

/// Fit a [`PrismArtifact`] with `ExchangeableSet` (`schema_kind == 1`), `Sequence1D`
/// (`schema_kind == 2`), or `NestedSet` (`schema_kind == 3`) on CSR-packed ragged observations
/// (`set_offsets` of length `n_train + 1`).
///
/// # Safety
/// - `set_offsets` must point to `n_train + 1` readable `size_t` values (`set_offsets[n_train]`
///   total items).
/// - `items_flat` must point to `set_offsets[n_train] * item_dim` readable `double`s.
/// - `train_theta` must point to `n_train * d_theta` readable `double`s.
/// - `support_*`, `config_json`, `out_model`, `out_summary_json`, and `out_err` follow the
///   same safety contracts as [`numenomics_prism_fit_dense`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_prism_fit_sets(
    schema_kind: i32,
    items_flat: *const f64,
    set_offsets: *const usize,
    n_train: usize,
    item_dim: usize,
    train_theta: *const f64,
    d_theta: usize,
    support_kinds: *const i32,
    support_lo: *const f64,
    support_hi: *const f64,
    config_json: *const c_char,
    seed: u64,
    out_model: *mut *mut NumenomicsPrismModel,
    out_summary_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_model.is_null() {
            // SAFETY: `out_model` is non-null.
            unsafe {
                *out_model = ptr::null_mut();
            }
        }
        if !out_summary_json.is_null() {
            // SAFETY: `out_summary_json` is non-null.
            unsafe {
                *out_summary_json = ptr::null_mut();
            }
        }
        if items_flat.is_null()
            || set_offsets.is_null()
            || train_theta.is_null()
            || out_model.is_null()
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_prism_fit_sets",
            );
        }
        let schema = match schema_kind {
            1 => ObservationSchema::ExchangeableSet { item_dim },
            2 => ObservationSchema::Sequence1D { channels: item_dim },
            3 => ObservationSchema::NestedSet { item_dim },
            other => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!(
                        "invalid schema_kind {other} in numenomics_prism_fit_sets (expected 1=ExchangeableSet, 2=Sequence1D, or 3=NestedSet)"
                    ),
                );
            }
        };
        let Some(offsets_len) = n_train.checked_add(1) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_train + 1 overflow");
        };
        // SAFETY: Caller guarantees `set_offsets` points to `n_train + 1` readable `usize`s.
        let Some(offsets_slice) = (unsafe { checked_slice(set_offsets, offsets_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned set_offsets slice",
            );
        };
        let total_items = offsets_slice[n_train];
        let Some(flat_len) = total_items.checked_mul(item_dim) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "total_items * item_dim overflow",
            );
        };
        let Some(train_th_len) = n_train.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_train * d_theta overflow",
            );
        };
        // SAFETY: Caller guarantees `items_flat` points to `flat_len` readable `f64`s.
        let Some(flat_slice) = (unsafe { checked_slice(items_flat, flat_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned items_flat slice",
            );
        };
        // SAFETY: Caller guarantees `train_theta` points to `train_th_len` readable `f64`s.
        let Some(train_th_slice) = (unsafe { checked_slice(train_theta, train_th_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned train_theta slice",
            );
        };

        // SAFETY: Caller satisfies `support_*` pointer preconditions.
        let supports =
            match unsafe { parse_prism_supports(support_kinds, support_lo, support_hi, d_theta) } {
                Ok(s) => s,
                Err((code, msg)) => return write_error(out_err, code, msg),
            };
        // SAFETY: Caller satisfies `config_json` precondition.
        let cfg = match unsafe { parse_prism_config(config_json, seed) } {
            Ok(c) => c,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };

        let artifact = match Prism::fit_ragged(
            schema,
            flat_slice,
            offsets_slice,
            train_th_slice,
            d_theta,
            supports,
            &cfg,
        ) {
            Ok(a) => a,
            Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
        };

        if !out_summary_json.is_null() {
            let status = write_json_cstring(artifact.summary(), out_summary_json, out_err);
            if status != NUMENOMICS_OK {
                return status;
            }
        }

        let handle = Box::new(NumenomicsPrismModel {
            artifact,
            capability: ArtifactCapability::NormalizedPosterior,
            provenance: None,
        });
        // SAFETY: `out_model` is non-null and writable.
        unsafe {
            *out_model = Box::into_raw(handle);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_fit_sets",
        )
    })
}

/// Sample `n_samples_per_eval` posterior draws for each of `n_eval` dense observations
/// `eval_y [n_eval, d_y]` from a frozen [`NumenomicsPrismModel`].
///
/// # Safety
/// - `model` must be a valid non-null handle returned by Prism fit/deserialization and not freed.
/// - `eval_y` must point to `n_eval * d_y` readable `double`s (when `n_eval > 0`).
/// - `out_samples` must point to `n_eval * n_samples_per_eval * d_theta` writable `double`s
///   (when `n_eval > 0 && n_samples_per_eval > 0`).
/// - `out_log_q`, if non-null, must point to `n_eval * n_samples_per_eval` writable `double`s.
/// - `out_ood_score`, if non-null, must point to `n_eval` writable `double`s.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn numenomics_prism_sample_dense(
    model: *const NumenomicsPrismModel,
    eval_y: *const f64,
    n_eval: usize,
    n_samples_per_eval: usize,
    seed: u64,
    out_samples: *mut f64,
    out_log_q: *mut f64,
    out_ood_score: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null()
            || (n_eval > 0 && eval_y.is_null())
            || (n_eval > 0 && n_samples_per_eval > 0 && out_samples.is_null())
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_prism_sample_dense",
            );
        }
        if n_eval == 0 {
            return NUMENOMICS_OK;
        }
        // SAFETY: `model` is non-null and points to a live `NumenomicsPrismModel`.
        let handle = unsafe { &*model };
        if !out_log_q.is_null() && handle.capability != ArtifactCapability::NormalizedPosterior {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "NUMSBI_CAPABILITY_VIOLATION: out_log_q requires NormalizedPosterior; pass NULL for PosteriorSampler",
            );
        }
        let ObservationSchema::DenseVector { dim: d_y } = *handle.artifact.schema() else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_sample_dense called on non-DenseVector Prism model",
            );
        };
        let Some(eval_y_len) = n_eval.checked_mul(d_y) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_eval * d_y overflow");
        };
        let Some(total_draws) = n_eval.checked_mul(n_samples_per_eval) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_eval * n_samples_per_eval overflow",
            );
        };
        let Some(out_samples_len) = total_draws.checked_mul(handle.artifact.dim()) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "out_samples length overflow",
            );
        };

        // SAFETY: Caller guarantees `eval_y` points to `eval_y_len` readable `f64`s.
        let Some(eval_y_slice) = (unsafe { checked_slice(eval_y, eval_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned eval_y slice",
            );
        };
        let (samples, log_q, ood) =
            match handle
                .artifact
                .sample_dense_batch(eval_y_slice, n_eval, n_samples_per_eval, seed)
            {
                Ok(t) => t,
                Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
            };

        if total_draws > 0 {
            // SAFETY: `out_samples` is non-null with capacity `out_samples_len`.
            unsafe {
                ptr::copy_nonoverlapping(samples.as_ptr(), out_samples, out_samples_len);
            }
            if !out_log_q.is_null() {
                // SAFETY: `out_log_q` is non-null with capacity `total_draws`.
                unsafe {
                    ptr::copy_nonoverlapping(log_q.as_ptr(), out_log_q, total_draws);
                }
            }
        }
        if !out_ood_score.is_null() {
            // SAFETY: `out_ood_score` is non-null with capacity `n_eval`.
            unsafe {
                ptr::copy_nonoverlapping(ood.as_ptr(), out_ood_score, n_eval);
            }
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_sample_dense",
        )
    })
}

/// Sample `n_samples_per_eval` posterior draws for each of `n_eval` CSR-packed ragged
/// (`ExchangeableSet` / `Sequence1D`) observations from a frozen [`NumenomicsPrismModel`].
///
/// # Safety
/// - `model` must be a valid non-null handle and not yet freed.
/// - `set_offsets` must point to `n_eval + 1` readable `size_t` values (when `n_eval > 0`).
/// - `items_flat` must point to `set_offsets[n_eval] * item_dim` readable `double`s.
/// - `out_samples`, `out_log_q`, and `out_ood_score` follow the same contracts as
///   [`numenomics_prism_sample_dense`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_prism_sample_sets(
    model: *const NumenomicsPrismModel,
    items_flat: *const f64,
    set_offsets: *const usize,
    n_eval: usize,
    n_samples_per_eval: usize,
    seed: u64,
    out_samples: *mut f64,
    out_log_q: *mut f64,
    out_ood_score: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null()
            || (n_eval > 0 && (items_flat.is_null() || set_offsets.is_null()))
            || (n_eval > 0 && n_samples_per_eval > 0 && out_samples.is_null())
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_prism_sample_sets",
            );
        }
        if n_eval == 0 {
            return NUMENOMICS_OK;
        }
        // SAFETY: `model` is non-null and points to a live `NumenomicsPrismModel`.
        let handle = unsafe { &*model };
        if !out_log_q.is_null() && handle.capability != ArtifactCapability::NormalizedPosterior {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "NUMSBI_CAPABILITY_VIOLATION: out_log_q requires NormalizedPosterior; pass NULL for PosteriorSampler",
            );
        }
        if matches!(
            handle.artifact.schema(),
            ObservationSchema::DenseVector { .. }
        ) {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_sample_sets called on DenseVector Prism model",
            );
        }
        let elem_dim = handle.artifact.schema().elem_dim();
        let Some(offsets_len) = n_eval.checked_add(1) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_eval + 1 overflow");
        };
        // SAFETY: Caller guarantees `set_offsets` points to `n_eval + 1` readable `usize`s.
        let Some(offsets_slice) = (unsafe { checked_slice(set_offsets, offsets_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned set_offsets slice",
            );
        };
        let Some(flat_len) = offsets_slice[n_eval].checked_mul(elem_dim) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "total_items * elem_dim overflow",
            );
        };
        let Some(total_draws) = n_eval.checked_mul(n_samples_per_eval) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_eval * n_samples_per_eval overflow",
            );
        };
        let Some(out_samples_len) = total_draws.checked_mul(handle.artifact.dim()) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "out_samples length overflow",
            );
        };
        // SAFETY: Caller guarantees `items_flat` points to `flat_len` readable `f64`s.
        let Some(flat_slice) = (unsafe { checked_slice(items_flat, flat_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned items_flat slice",
            );
        };
        let (samples, log_q, ood) = match handle.artifact.sample_ragged_batch(
            flat_slice,
            offsets_slice,
            n_eval,
            n_samples_per_eval,
            seed,
        ) {
            Ok(t) => t,
            Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
        };

        if total_draws > 0 {
            // SAFETY: `out_samples` is non-null with capacity `out_samples_len`.
            unsafe {
                ptr::copy_nonoverlapping(samples.as_ptr(), out_samples, out_samples_len);
            }
            if !out_log_q.is_null() {
                // SAFETY: `out_log_q` is non-null with capacity `total_draws`.
                unsafe {
                    ptr::copy_nonoverlapping(log_q.as_ptr(), out_log_q, total_draws);
                }
            }
        }
        if !out_ood_score.is_null() {
            // SAFETY: `out_ood_score` is non-null with capacity `n_eval`.
            unsafe {
                ptr::copy_nonoverlapping(ood.as_ptr(), out_ood_score, n_eval);
            }
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_sample_sets",
        )
    })
}

/// Evaluate exact normalized `log q(theta | y)` at caller-supplied `eval_theta`
/// `[n_eval, n_points_per_eval, d_theta]` for dense observations `eval_y [n_eval, d_y]`.
///
/// # Safety
/// - `model` must be a valid non-null handle and not yet freed.
/// - `eval_y` must point to `n_eval * d_y` readable `double`s.
/// - `eval_theta` must point to `n_eval * n_points_per_eval * d_theta` readable `double`s.
/// - `out_log_q` must point to `n_eval * n_points_per_eval` writable `double`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_prism_log_prob_dense(
    model: *const NumenomicsPrismModel,
    eval_y: *const f64,
    n_eval: usize,
    eval_theta: *const f64,
    n_points_per_eval: usize,
    out_log_q: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null()
            || (n_eval > 0 && eval_y.is_null())
            || (n_eval > 0
                && n_points_per_eval > 0
                && (eval_theta.is_null() || out_log_q.is_null()))
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_prism_log_prob_dense",
            );
        }
        if n_eval == 0 || n_points_per_eval == 0 {
            return NUMENOMICS_OK;
        }
        // SAFETY: `model` is non-null and points to a live `NumenomicsPrismModel`.
        let handle = unsafe { &*model };
        if handle.capability != ArtifactCapability::NormalizedPosterior {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "NUMSBI_CAPABILITY_VIOLATION: artifact capability is PosteriorSampler; normalized log_prob requires NormalizedPosterior",
            );
        }
        let ObservationSchema::DenseVector { dim: d_y } = *handle.artifact.schema() else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_log_prob_dense called on non-DenseVector Prism model",
            );
        };
        let Some(eval_y_len) = n_eval.checked_mul(d_y) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_eval * d_y overflow");
        };
        let Some(total_pts) = n_eval.checked_mul(n_points_per_eval) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_eval * n_points_per_eval overflow",
            );
        };
        let Some(eval_th_len) = total_pts.checked_mul(handle.artifact.dim()) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "eval_theta length overflow",
            );
        };
        let log_q = {
            // SAFETY: Caller guarantees `eval_y` and `eval_theta` are valid readable slices.
            let Some(eval_y_slice) = (unsafe { checked_slice(eval_y, eval_y_len) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned eval_y slice",
                );
            };
            // SAFETY: Caller guarantees `eval_theta` points to `eval_th_len` readable `f64`s.
            let Some(eval_th_slice) = (unsafe { checked_slice(eval_theta, eval_th_len) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned eval_theta slice",
                );
            };
            if let Err(msg) =
                sbi_v1::check_no_support_saturation(&handle.artifact, eval_th_slice, total_pts)
            {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg);
            }

            match handle.artifact.log_prob_dense_batch(
                eval_y_slice,
                n_eval,
                eval_th_slice,
                n_points_per_eval,
            ) {
                Ok(v) => v,
                Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
            }
        };
        // Immutable input slices are dropped before constructing the mutable output slice.
        // SAFETY: `out_log_q` is non-null with capacity `total_pts`.
        let Some(out_slice) = (unsafe { checked_slice_mut(out_log_q, total_pts) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned out_log_q slice",
            );
        };
        out_slice.copy_from_slice(&log_q);
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_log_prob_dense",
        )
    })
}

/// Evaluate exact normalized `log q(theta | y)` at caller-supplied `eval_theta`
/// `[n_eval, n_points_per_eval, d_theta]` for CSR-packed ragged observations.
///
/// # Safety
/// - `model` must be a valid non-null handle and not yet freed.
/// - `set_offsets` must point to `n_eval + 1` readable `size_t` values.
/// - `items_flat` must point to `set_offsets[n_eval] * item_dim` readable `double`s.
/// - `eval_theta` must point to `n_eval * n_points_per_eval * d_theta` readable `double`s.
/// - `out_log_q` must point to `n_eval * n_points_per_eval` writable `double`s.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_prism_log_prob_sets(
    model: *const NumenomicsPrismModel,
    items_flat: *const f64,
    set_offsets: *const usize,
    n_eval: usize,
    eval_theta: *const f64,
    n_points_per_eval: usize,
    out_log_q: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null()
            || (n_eval > 0 && (items_flat.is_null() || set_offsets.is_null()))
            || (n_eval > 0
                && n_points_per_eval > 0
                && (eval_theta.is_null() || out_log_q.is_null()))
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required input or output pointer is null in numenomics_prism_log_prob_sets",
            );
        }
        if n_eval == 0 || n_points_per_eval == 0 {
            return NUMENOMICS_OK;
        }
        // SAFETY: `model` is non-null and points to a live `NumenomicsPrismModel`.
        let handle = unsafe { &*model };
        if handle.capability != ArtifactCapability::NormalizedPosterior {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "NUMSBI_CAPABILITY_VIOLATION: artifact capability is PosteriorSampler; normalized log_prob requires NormalizedPosterior",
            );
        }
        if matches!(
            handle.artifact.schema(),
            ObservationSchema::DenseVector { .. }
        ) {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_log_prob_sets called on DenseVector Prism model",
            );
        }
        let elem_dim = handle.artifact.schema().elem_dim();
        let Some(offsets_len) = n_eval.checked_add(1) else {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, "n_eval + 1 overflow");
        };
        let Some(total_pts) = n_eval.checked_mul(n_points_per_eval) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_eval * n_points_per_eval overflow",
            );
        };
        let Some(eval_th_len) = total_pts.checked_mul(handle.artifact.dim()) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "eval_theta length overflow",
            );
        };
        let log_q = {
            // SAFETY: Caller guarantees `set_offsets` points to `n_eval + 1` readable `usize`s.
            let Some(offsets_slice) = (unsafe { checked_slice(set_offsets, offsets_len) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned set_offsets slice",
                );
            };
            let Some(flat_len) = offsets_slice[n_eval].checked_mul(elem_dim) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "total_items * elem_dim overflow",
                );
            };
            // SAFETY: Caller guarantees `items_flat` points to `flat_len` readable `f64`s.
            let Some(flat_slice) = (unsafe { checked_slice(items_flat, flat_len) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned items_flat slice",
                );
            };
            // SAFETY: Caller guarantees `eval_theta` points to `eval_th_len` readable `f64`s.
            let Some(eval_th_slice) = (unsafe { checked_slice(eval_theta, eval_th_len) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned eval_theta slice",
                );
            };
            if let Err(msg) =
                sbi_v1::check_no_support_saturation(&handle.artifact, eval_th_slice, total_pts)
            {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg);
            }

            match handle.artifact.log_prob_ragged_batch(
                flat_slice,
                offsets_slice,
                n_eval,
                eval_th_slice,
                n_points_per_eval,
            ) {
                Ok(v) => v,
                Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
            }
        };
        // Immutable input slices are dropped before constructing the mutable output slice.
        // SAFETY: `out_log_q` is non-null with capacity `total_pts`.
        let Some(out_slice) = (unsafe { checked_slice_mut(out_log_q, total_pts) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned out_log_q slice",
            );
        };
        out_slice.copy_from_slice(&log_q);
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_log_prob_sets",
        )
    })
}

/// Serialize a frozen [`NumenomicsPrismModel`] to a NUL-terminated JSON string.
/// Caller frees `*out_json` via [`numenomics_string_free`].
///
/// # Safety
/// - `model` must be a valid non-null handle and not yet freed.
/// - `out_json` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_prism_to_json(
    model: *const NumenomicsPrismModel,
    out_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_json.is_null() {
            // SAFETY: `out_json` is non-null.
            unsafe {
                *out_json = ptr::null_mut();
            }
        }
        if model.is_null() || out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_prism_to_json",
            );
        }
        // SAFETY: `model` is non-null and points to a live `NumenomicsPrismModel`.
        let handle = unsafe { &*model };
        write_json_cstring(&handle.artifact, out_json, out_err)
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_to_json",
        )
    })
}

/// Deserialize a [`NumenomicsPrismModel`] from a NUL-terminated JSON string produced by
/// [`numenomics_prism_to_json`]. Caller owns `*out_model` and must free via
/// [`numenomics_prism_free`].
///
/// # Safety
/// - `json` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `out_model` must be a valid non-null writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_prism_from_json(
    json: *const c_char,
    out_model: *mut *mut NumenomicsPrismModel,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_model.is_null() {
            // SAFETY: `out_model` is non-null.
            unsafe {
                *out_model = ptr::null_mut();
            }
        }
        if json.is_null() || out_model.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_prism_from_json",
            );
        }
        // SAFETY: Caller guarantees `json` is a valid NUL-terminated C string.
        let s = match unsafe { CStr::from_ptr(json) }.to_str() {
            Ok(s) => s,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        let artifact: PrismArtifact = match serde_json::from_str(s) {
            Ok(a) => a,
            Err(e) => return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string()),
        };
        if let Err(e) = artifact.validate_weights_consistency() {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
        }
        let handle = Box::new(NumenomicsPrismModel {
            artifact,
            capability: ArtifactCapability::NormalizedPosterior,
            provenance: None,
        });
        // SAFETY: `out_model` is non-null and writable.
        unsafe {
            *out_model = Box::into_raw(handle);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_from_json",
        )
    })
}

/// Zero-retrain HZ-PSIS prior-shift importance resampling from pre-drawn candidates and log
/// importance ratios `log p_new(theta_i) - log p_train(theta_i)`.
///
/// Writes `out_draws [n_out * d_theta]`, `*out_ess`, and `*out_psis_k_hat` (`NaN` if unavailable).
///
/// # Safety
/// - `candidates` must be non-null, aligned for `f64`, and point to `n_candidates * d_theta`
///   readable `f64` elements (`bytes <= isize::MAX`).
/// - `log_ratios` must be non-null, aligned for `f64`, and point to `n_candidates` readable
///   `f64` elements (`bytes <= isize::MAX`).
/// - `out_draws` must be non-null, aligned for `f64`, and point to `n_out * d_theta` writable
///   `f64` elements (`bytes <= isize::MAX`). Construction of the mutable output slice is
///   deferred until input slices are dropped, so `out_draws` may safely alias `candidates` or
///   `log_ratios` when capacities suffice, but must not alias `out_ess` or `out_psis_k_hat`.
/// - `out_ess` and `out_psis_k_hat` must be non-null, distinct, aligned writable `f64` pointers.
/// - `out_err` must be null or a valid writable pointer to `*mut NumenomicsError`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn numenomics_prism_prior_shift_resample(
    candidates: *const f64,
    log_ratios: *const f64,
    n_candidates: usize,
    d_theta: usize,
    n_out: usize,
    seed: u64,
    out_draws: *mut f64,
    out_ess: *mut f64,
    out_psis_k_hat: *mut f64,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if candidates.is_null()
            || log_ratios.is_null()
            || out_draws.is_null()
            || out_ess.is_null()
            || out_psis_k_hat.is_null()
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_prism_prior_shift_resample",
            );
        }
        if !out_ess.is_aligned() || !out_psis_k_hat.is_aligned() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "misaligned out_ess or out_psis_k_hat pointer",
            );
        }
        let Some(cand_len) = n_candidates.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_candidates * d_theta overflow",
            );
        };
        let Some(out_len) = n_out.checked_mul(d_theta) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "n_out * d_theta overflow",
            );
        };
        if !out_draws.is_aligned()
            || out_len
                .checked_mul(core::mem::size_of::<f64>())
                .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned out_draws slice",
            );
        }

        let shifted = {
            // SAFETY: Caller guarantees `candidates` is valid and readable for `cand_len` f64 elements.
            let Some(cand_slice) = (unsafe { checked_slice(candidates, cand_len) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned candidates slice",
                );
            };
            // SAFETY: Caller guarantees `log_ratios` is valid and readable for `n_candidates` f64 elements.
            let Some(lr_slice) = (unsafe { checked_slice(log_ratios, n_candidates) }) else {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    "invalid or misaligned log_ratios slice",
                );
            };
            let mut rng = numenomics_core::rng::Substream::new(
                seed,
                numenomics_core::rng::PhaseDomain::Production,
                0x5053_4646,
                0,
            );
            match prior_shift_resample_from_log_ratios(
                cand_slice,
                lr_slice,
                n_candidates,
                d_theta,
                n_out,
                &mut rng,
            ) {
                Ok(shifted) => shifted,
                Err(e) => return write_error(out_err, NUMENOMICS_ERR_ORACLE_EVAL, e.to_string()),
            }
        };

        // Immutable input slices are dropped before constructing the mutable output slice.
        // SAFETY: Caller guarantees `out_draws` is valid and writable for `out_len` f64 elements.
        let Some(draws_out) = (unsafe { checked_slice_mut(out_draws, out_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned out_draws slice",
            );
        };
        for (i, row) in shifted.draws.iter().enumerate() {
            draws_out[i * d_theta..(i + 1) * d_theta].copy_from_slice(row);
        }
        // SAFETY: `out_ess` and `out_psis_k_hat` are non-null, aligned writable pointers.
        unsafe {
            *out_ess = shifted.ess;
            *out_psis_k_hat = shifted.psis_k_hat.unwrap_or(f64::NAN);
        }
        NUMENOMICS_OK
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_prior_shift_resample",
        )
    })
}

/// Free a [`NumenomicsPrismModel`] handle. Passing null is a safe no-op.
///
/// # Safety
/// `model` must be null or a valid handle returned by Prism fit/deserialization and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_prism_free(model: *mut NumenomicsPrismModel) {
    if !model.is_null() {
        // SAFETY: `model` was allocated via `Box::into_raw`.
        unsafe {
            drop(Box::from_raw(model));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_engine::cascade::{CascadeDiagnostics, IntegralEstimateSummary};

    fn sample_output(integral_estimate: Option<IntegralEstimateSummary>) -> CascadeOutput {
        CascadeOutput {
            chains: vec![vec![vec![0.0]; 4]; 2],
            log_weights: None,
            integral_estimate,
            abstained: false,
            abstain_reason: None,
            diagnostics: CascadeDiagnostics::default(),
        }
    }

    fn sample_ie(
        provenance: NormalizationProvenance,
        log_z_hat: f64,
        log_z_mcse: f64,
    ) -> IntegralEstimateSummary {
        let is_absolute_evidence = matches!(provenance, NormalizationProvenance::Exact);
        let log_z_reliability = LogZReliability::from_mcse(log_z_mcse);
        IntegralEstimateSummary {
            normalization_provenance: provenance,
            is_absolute_evidence,
            log_z_reliability,
            absolute_log_z_hat: (is_absolute_evidence && log_z_reliability.is_reliable())
                .then_some(log_z_hat),
            log_z_lb: None,
            log_z_ub: None,
            log_z_hat,
            log_z_mcse,
            mean_estimate: vec![0.0],
            mean_mcse: vec![0.01],
            second_moment_estimate: vec![1.0],
            kish_ess: 100.0,
            psis_khat: 0.1,
            defensive_alpha: 0.1,
            n_replicates: 8,
            points_per_replicate: 32,
            total_evals: 256,
        }
    }

    #[test]
    fn prod_cascade_summary_enforces_mcse_gate_and_emits_reliability() {
        // 1. Exact target with MCSE >= 0.3 -> log_evidence MUST be null and status "unreliable".
        let unreliable_exact =
            sample_output(Some(sample_ie(NormalizationProvenance::Exact, -4.2, 0.35)));
        let json = prod_cascade_summary(&unreliable_exact);
        assert!(
            json["log_evidence"].is_null(),
            "unreliable exact estimate must withhold log_evidence: {json}"
        );
        assert_eq!(json["log_z_reliability"], serde_json::json!("unreliable"));
        assert_eq!(json["log_z_se"], serde_json::json!(0.35));

        // 2. Relative target with MCSE >= 0.3 -> also withheld (null) and "unreliable".
        let unreliable_rel = sample_output(Some(sample_ie(
            NormalizationProvenance::Unknown,
            -4.2,
            0.40,
        )));
        let json_rel = prod_cascade_summary(&unreliable_rel);
        assert!(
            json_rel["log_evidence"].is_null(),
            "unreliable relative estimate must withhold log_evidence: {json_rel}"
        );
        assert_eq!(
            json_rel["log_z_reliability"],
            serde_json::json!("unreliable")
        );
        assert_eq!(json_rel["log_z_se"], serde_json::json!(0.40));

        // 3. Exact target with MCSE < 0.3 -> published log_evidence and status "reliable".
        let reliable_exact =
            sample_output(Some(sample_ie(NormalizationProvenance::Exact, -1.25, 0.02)));
        let json_ok = prod_cascade_summary(&reliable_exact);
        assert_eq!(json_ok["log_evidence"], serde_json::json!(-1.25));
        assert_eq!(json_ok["log_z_reliability"], serde_json::json!("reliable"));
        assert_eq!(json_ok["log_z_se"], serde_json::json!(0.02));

        // 4. Absent integral estimate -> all three fields null.
        let none_out = sample_output(None);
        let json_none = prod_cascade_summary(&none_out);
        assert!(json_none["log_evidence"].is_null());
        assert!(json_none["log_z_se"].is_null());
        assert!(json_none["log_z_reliability"].is_null());
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_ptr_alignment,
        clippy::undocumented_unsafe_blocks
    )]
    fn checked_slice_and_run_plan_reject_overflow_and_misaligned_pointers() {
        unsafe extern "C" fn dummy_release(_ctx: *mut c_void) {}
        unsafe extern "C" fn dummy_lp(
            _ctx: *mut c_void,
            theta: *const f64,
            _dim: usize,
            out_lp: *mut f64,
            _err_buf: *mut u8,
            _err_len: usize,
            _err_written: *mut usize,
        ) -> c_int {
            unsafe {
                let x = *theta;
                *out_lp = -0.5 * x * x;
            }
            NUMENOMICS_EVAL_OK
        }
        unsafe extern "C" fn dummy_grad(
            _ctx: *mut c_void,
            theta: *const f64,
            _dim: usize,
            out_lp: *mut f64,
            out_grad: *mut f64,
            _err_buf: *mut u8,
            _err_len: usize,
            _err_written: *mut usize,
        ) -> c_int {
            unsafe {
                let x = *theta;
                *out_lp = -0.5 * x * x;
                *out_grad = -x;
            }
            NUMENOMICS_EVAL_OK
        }

        // 1. `checked_slice` / `checked_slice_mut`: len = usize::MAX and misaligned pointers -> None.
        let aligned_buf = [1.0_f64, 2.0];
        let mut aligned_mut = [1.0_f64, 2.0];
        let misaligned_const = aligned_buf
            .as_ptr()
            .cast::<u8>()
            .wrapping_add(1)
            .cast::<f64>();
        let misaligned_mut = aligned_mut
            .as_mut_ptr()
            .cast::<u8>()
            .wrapping_add(1)
            .cast::<f64>();
        unsafe {
            assert!(checked_slice(aligned_buf.as_ptr(), usize::MAX).is_none());
            assert!(checked_slice_mut(aligned_mut.as_mut_ptr(), usize::MAX).is_none());
            assert!(checked_slice(misaligned_const, 1).is_none());
            assert!(checked_slice_mut(misaligned_mut, 1).is_none());
            assert!(checked_slice(ptr::null::<f64>(), 0).is_some());
            assert!(checked_slice(ptr::null::<f64>(), 1).is_none());
        }

        // 2. FFI entrypoint (`numenomics_stein_cv_mean`) with len = usize::MAX or misaligned pointer
        //    must return `NUMENOMICS_ERR_INVALID_ARG` cleanly without aborting.
        let mut out_mean = vec![0.0_f64; 1];
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        let rc_huge = unsafe {
            numenomics_stein_cv_mean(
                aligned_buf.as_ptr(),
                aligned_buf.as_ptr(),
                ptr::null(),
                usize::MAX,
                1,
                out_mean.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_huge, NUMENOMICS_ERR_INVALID_ARG);
        unsafe { numenomics_error_free(out_err) };

        out_err = ptr::null_mut();
        let rc_misaligned = unsafe {
            numenomics_stein_cv_mean(
                misaligned_const,
                aligned_buf.as_ptr(),
                ptr::null(),
                1,
                1,
                out_mean.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_misaligned, NUMENOMICS_ERR_INVALID_ARG);
        unsafe { numenomics_error_free(out_err) };

        // 3. `numenomics_run_nuts` with overflowing `n_chains * n_draws` must return
        //    `NUMENOMICS_ERR_INVALID_ARG` cleanly without attempting allocation.
        let vtable = NumenomicsOracleVTable {
            struct_size: size_of::<NumenomicsOracleVTable>(),
            abi_version: NUMENOMICS_ABI_VERSION,
            affinity: NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY,
            capabilities: (CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD).bits(),
            dim: 1,
            normalization: NUMENOMICS_NORM_EXACT,
            reference_measure: NUMENOMICS_MEASURE_LEBESGUE,
            context: ptr::null_mut(),
            retain_context: None,
            release_context: Some(dummy_release),
            log_density: Some(dummy_lp),
            log_density_grad: Some(dummy_grad),
            log_density_hvp: None,
            log_density_hessian: None,
        };
        let mut oracle: *mut NumenomicsOracle = ptr::null_mut();
        out_err = ptr::null_mut();
        let reg_rc = unsafe {
            numenomics_oracle_register(&raw const vtable, &raw mut oracle, &raw mut out_err)
        };
        assert_eq!(reg_rc, NUMENOMICS_OK);
        assert!(!oracle.is_null());

        let huge = 1_usize << (usize::BITS / 2);
        let mut result: *mut NumenomicsResult = ptr::null_mut();
        out_err = ptr::null_mut();
        let run_rc = unsafe {
            numenomics_run_nuts(
                oracle,
                huge,
                10,
                huge,
                42,
                &raw mut result,
                &raw mut out_err,
            )
        };
        assert_eq!(run_rc, NUMENOMICS_ERR_INVALID_ARG);
        assert!(result.is_null());
        unsafe {
            numenomics_error_free(out_err);
            let free_rc = numenomics_oracle_free(oracle, &raw mut out_err);
            assert_eq!(free_rc, NUMENOMICS_OK);
        }
    }

    #[test]
    #[allow(clippy::cast_ptr_alignment, clippy::undocumented_unsafe_blocks)]
    fn prism_prior_shift_ffi_rejects_misaligned_and_handles_in_place_output() {
        let mut buf = [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let lrs = [0.0_f64, 0.2, -0.1, 0.3];
        let mut ess = 0.0_f64;
        let mut k_hat = 0.0_f64;
        let mut out_err: *mut NumenomicsError = ptr::null_mut();

        // Misaligned pointer must return INVALID_ARG cleanly (no UB).
        let unaligned_ptr = unsafe { (buf.as_mut_ptr().cast::<u8>()).add(1).cast::<f64>() };
        let rc_mis = unsafe {
            numenomics_prism_prior_shift_resample(
                unaligned_ptr,
                lrs.as_ptr(),
                4,
                2,
                4,
                123,
                buf.as_mut_ptr(),
                &raw mut ess,
                &raw mut k_hat,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_mis, NUMENOMICS_ERR_INVALID_ARG);
        unsafe { numenomics_error_free(out_err) };

        // Byte-length overflow (> isize::MAX) must return INVALID_ARG cleanly.
        out_err = ptr::null_mut();
        let rc_ovf = unsafe {
            numenomics_prism_prior_shift_resample(
                buf.as_ptr(),
                lrs.as_ptr(),
                (isize::MAX as usize) / 4,
                1,
                4,
                123,
                buf.as_mut_ptr(),
                &raw mut ess,
                &raw mut k_hat,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_ovf, NUMENOMICS_ERR_INVALID_ARG);
        unsafe { numenomics_error_free(out_err) };

        // In-place output (`out_draws == candidates`) must succeed cleanly without aliasing UB.
        out_err = ptr::null_mut();
        let rc_ok = unsafe {
            numenomics_prism_prior_shift_resample(
                buf.as_ptr(),
                lrs.as_ptr(),
                4,
                2,
                4,
                123,
                buf.as_mut_ptr(),
                &raw mut ess,
                &raw mut k_hat,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_ok, NUMENOMICS_OK);
        assert!(out_err.is_null());
        assert!(ess.is_finite() && ess > 1.0);
    }
}
