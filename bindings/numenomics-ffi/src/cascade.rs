//! Production Cascade C-ABI entry points (foreign oracle and direct `BridgeStan`).

use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, EvalOutcome, ExecutionAffinity, GradEvaluator,
    LocalOracle, NormalizationProvenance, OracleDescriptor, OracleError, OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload, RunProvenance,
};
use numenomics_diag::DiagnosticWorkspace;
use numenomics_engine::cascade::target::Target;
use numenomics_engine::cascade::{
    CascadeConfig as ProdCascadeConfig, CascadeKernel, CascadeOutput, LogZReliability,
    OutputContract, run_cascade as run_prod_cascade,
};
use numenomics_engine::stan::{
    StanDomainAdapter, gq_seed_from_root, model_construction_seed_from_root,
};
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, ConstantAttestation, MamsConfig, NonThreadedPolicy,
    run_mams_local, run_mams_parallel,
};
use rayon::prelude::*;

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_ERR_PANIC, NUMENOMICS_OK, oracle_error_code, plan_error_code,
};
use crate::error::{NumenomicsError, clear_out_err, write_error};
use crate::oracle::{FfiDensityOracle, FfiEvaluator, FfiOracleInner, NumenomicsOracle};
use crate::result::NumenomicsResult;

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

pub(crate) fn prod_cascade_summary(out: &CascadeOutput) -> serde_json::Value {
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
/// summary to `out_summary_json` (if non-null; caller frees via [`crate::numenomics_string_free`]).
///
/// # Safety
/// `oracle` must be a valid handle from [`crate::numenomics_oracle_register`]; `out_result`,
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
