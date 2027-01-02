//! Foreign oracle vtable validation, context retention guard, and handle lifecycle C ABI.

use std::ffi::{c_int, c_void};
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

use crate::abi::{
    LogDensityFn, LogDensityGradFn, NUMENOMICS_ABI_VERSION,
    NUMENOMICS_AFFINITY_ANY_THREAD_SERIALIZED, NUMENOMICS_AFFINITY_CALLER_THREAD_ONLY,
    NUMENOMICS_AFFINITY_CONCURRENT_WORKERS, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_PANIC,
    NUMENOMICS_EVAL_DOMAIN_ERROR, NUMENOMICS_EVAL_INTERRUPTED, NUMENOMICS_EVAL_OK,
    NUMENOMICS_EVAL_OUTSIDE_SUPPORT, NUMENOMICS_MEASURE_COUNTING, NUMENOMICS_MEASURE_LEBESGUE,
    NUMENOMICS_MEASURE_PRODUCT_MIXED, NUMENOMICS_NORM_EXACT, NUMENOMICS_NORM_UNKNOWN,
    NUMENOMICS_NORM_UNNORMALIZED, NUMENOMICS_OK, NumenomicsOracleVTable, NumenomicsVTableHeader,
    ReleaseContextFn, oracle_error_code,
};
use crate::error::{NumenomicsError, clear_out_err, write_error};

// ============================================================================
// Retained Context Guard & Internal FFI Oracle Adapter
// ============================================================================

/// Holds the retained foreign context and guarantees `release_context` runs once
/// when the last reference (oracle handle or active run) drops.
#[derive(Debug)]
pub(crate) struct FfiContextGuard {
    context: *mut c_void,
    release_context: ReleaseContextFn,
    owner_thread: ThreadId,
    pub(crate) affinity: ExecutionAffinity,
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
pub(crate) struct FfiOracleInner {
    pub(crate) guard: Arc<FfiContextGuard>,
    pub(crate) descriptor: OracleDescriptor,
    log_density: LogDensityFn,
    log_density_grad: Option<LogDensityGradFn>,
}

impl FfiOracleInner {
    pub(crate) fn check_thread_affinity(&self) -> Result<(), OracleError> {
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

    pub(crate) fn eval_log_density_with_buf(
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

    pub(crate) fn eval_log_density_grad_with_buf(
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
    pub(crate) inner: Arc<FfiOracleInner>,
}

/// Local / worker evaluator cloning `Arc<FfiContextGuard>` so the foreign context
/// stays retained for the full lifetime of every active evaluation or run.
///
/// Holds a reusable `err_buf` initialized once at evaluator creation to avoid a 512-byte
/// stack `memset` on every foreign callback invocation.
#[derive(Debug)]
pub(crate) struct FfiEvaluator {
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
pub(crate) struct FfiDensityOracle {
    pub(crate) inner: Arc<FfiOracleInner>,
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
/// [`crate::NUMENOMICS_ERR_WRONG_THREAD`] without invoking `release_context`.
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
