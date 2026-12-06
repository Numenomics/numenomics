//! Layer 4 (`numenomics-r`): R package Rust backend (`extendr-api`, provisional Phase 0 default).
//!
//! Exposes `r_sample_golden` and `r_sample_stan` returning canonical column-major
//! `[n_draws, n_chains, n_params]` draw vectors (one contiguous non-transposed copy into R
//! `REALSXP` memory, matching `posterior::draws_array`) plus JSON diagnostics.
//!
//! All R callbacks execute strictly on R's main OS thread (`ExecutionAffinity::CallerThreadOnly`)
//! via the C-side `R_ToplevelExec` interrupt trampoline in `src/numenomics_interrupt_trampoline.c`.

use std::ffi::c_int;
#[cfg(feature = "r-runtime")]
use std::ffi::c_void;

use extendr_api::prelude::*;
use numenomics_core::golden::{CorrelatedGaussian, NealsFunnel, Rosenbrock2D, StandardNormal, StudentT};
use numenomics_core::oracle::{ExecutionAffinity, LocalOracle};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::{InferenceResult, ResultPayload};
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, NutsConfig, run_nuts_local_with_config, run_nuts_parallel,
};

/// Status codes returned by `src/numenomics_interrupt_trampoline.c`.
pub const NUMENOMICS_R_EVAL_OK: c_int = 0;
pub const NUMENOMICS_R_EVAL_ERROR: c_int = -2;
pub const NUMENOMICS_R_EVAL_INTERRUPTED: c_int = -3;

/// C-side `R_ToplevelExec` + `R_tryCatchError` trampoline symbols compiled from
/// `src/numenomics_interrupt_trampoline.c` during `R CMD INSTALL` (`--features r-runtime`).
#[cfg(feature = "r-runtime")]
unsafe extern "C" {
    pub fn numenomics_r_check_interrupt_safe() -> c_int;
    pub fn numenomics_r_eval_protected(
        fn_sexp: *mut c_void,
        theta: *const f64,
        dim: usize,
        out_lp: *mut f64,
        out_grad: *mut f64,
        err_buf: *mut u8,
        err_buf_len: usize,
        err_written: *mut usize,
    ) -> c_int;
    pub fn numenomics_r_finalize_pending_interrupt();
}

/// Safe Rust wrapper around `numenomics_r_check_interrupt_safe()`.
#[cfg(feature = "r-runtime")]
#[must_use]
pub fn check_r_interrupt_safe() -> bool {
    // SAFETY: Executes `R_CheckUserInterrupt()` inside `R_ToplevelExec()` on R's main thread.
    unsafe { numenomics_r_check_interrupt_safe() != 0 }
}

/// Safe Rust wrapper around `numenomics_r_eval_protected()`.
///
/// # Safety
/// Must be called on R's main OS thread with a rooted `fn_sexp` (`SEXP`) closure.
#[cfg(feature = "r-runtime")]
pub unsafe fn eval_r_callback_protected(
    fn_sexp: *mut c_void,
    theta: &[f64],
    out_lp: &mut f64,
    out_grad: Option<&mut [f64]>,
    err_buf: &mut [u8],
) -> (c_int, usize) {
    let grad_ptr = out_grad.map_or(std::ptr::null_mut(), |g| g.as_mut_ptr());
    let mut err_written = 0_usize;
    // SAFETY: Caller guarantees R main thread and valid rooted `fn_sexp`; slices are valid.
    let status = unsafe {
        numenomics_r_eval_protected(
            fn_sexp,
            theta.as_ptr(),
            theta.len(),
            out_lp,
            grad_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len(),
            &raw mut err_written,
        )
    };
    (status, err_written)
}

fn chain_result_to_r_list(res: &InferenceResult) -> extendr_api::Result<List> {
    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        return Err(Error::Other("expected ChainDraws payload".to_owned()));
    };
    let diag_json = serde_json::to_string(diagnostics)
        .map_err(|e| Error::Other(format!("failed to serialize diagnostics: {e}")))?;

    Ok(list!(
        draws = data.draws_unconstrained().to_vec(),
        n_draws = data.n_draws() as i32,
        n_chains = data.n_chains() as i32,
        n_params = data.n_params() as i32,
        param_names = data.param_names().to_vec(),
        diagnostics_json = diag_json
    ))
}

#[extendr]
fn r_sample_golden(
    target: &str,
    dim: i32,
    n_chains: i32,
    n_warmup: i32,
    n_draws: i32,
    seed: f64,
) -> extendr_api::Result<List> {
    let dim_u = usize::try_from(dim).map_err(|_| Error::Other("dim must be >= 1".to_owned()))?;
    let n_chains_u =
        usize::try_from(n_chains).map_err(|_| Error::Other("n_chains must be >= 1".to_owned()))?;
    let n_warmup_u =
        usize::try_from(n_warmup).map_err(|_| Error::Other("n_warmup must be >= 0".to_owned()))?;
    let n_draws_u =
        usize::try_from(n_draws).map_err(|_| Error::Other("n_draws must be >= 1".to_owned()))?;
    let seed_u = seed as u64;

    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(n_chains_u, n_warmup_u, n_draws_u, seed_u);
    let cfg = NutsConfig::default();

    let result = match target {
        "standard_normal" => {
            let t = StandardNormal::new(dim_u);
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "correlated_gaussian" => {
            let t = CorrelatedGaussian::bivariate([1.0, -0.5], 0.8)
                .map_err(|e| Error::Other(e.to_string()))?;
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "student_t" => {
            let t = StudentT::new(dim_u, 6.0).map_err(|e| Error::Other(e.to_string()))?;
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "rosenbrock" => {
            let t = Rosenbrock2D::default();
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        "neals_funnel" => {
            let t = NealsFunnel::new(dim_u.max(2)).map_err(|e| Error::Other(e.to_string()))?;
            let prepared = plan
                .prepare_parallel(&t, &device)
                .map_err(|e| Error::Other(e.to_string()))?;
            run_nuts_parallel(prepared, &cfg).map_err(|e| Error::Other(e.to_string()))?
        }
        other => {
            return Err(Error::Other(format!("unknown golden target '{other}'")));
        }
    };

    chain_result_to_r_list(&result)
}

#[extendr]
fn r_sample_stan(
    lib_path: &str,
    data_json: Nullable<&str>,
    n_chains: i32,
    n_warmup: i32,
    n_draws: i32,
    seed: f64,
) -> extendr_api::Result<List> {
    let n_chains_u =
        usize::try_from(n_chains).map_err(|_| Error::Other("n_chains must be >= 1".to_owned()))?;
    let n_warmup_u =
        usize::try_from(n_warmup).map_err(|_| Error::Other("n_warmup must be >= 0".to_owned()))?;
    let n_draws_u =
        usize::try_from(n_draws).map_err(|_| Error::Other("n_draws must be >= 1".to_owned()))?;
    let seed_u = seed as u64;

    let mut cfg = BridgeStanConfig::new(lib_path);
    if let NotNull(data) = data_json {
        cfg = cfg.with_data_json(data);
    }
    let oracle = BridgeStanOracle::open(cfg).map_err(|e| Error::Other(e.to_string()))?;
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(n_chains_u, n_warmup_u, n_draws_u, seed_u);
    let nuts_cfg = NutsConfig::default();

    let result = if oracle.descriptor().affinity == ExecutionAffinity::ConcurrentWorkers
        && n_chains_u > 1
    {
        let prepared = plan
            .prepare_parallel(&oracle, &device)
            .map_err(|e| Error::Other(e.to_string()))?;
        run_nuts_parallel(prepared, &nuts_cfg).map_err(|e| Error::Other(e.to_string()))?
    } else {
        let prepared = plan
            .prepare(&oracle, &device)
            .map_err(|e| Error::Other(e.to_string()))?;
        run_nuts_local_with_config(prepared, &nuts_cfg).map_err(|e| Error::Other(e.to_string()))?
    };

    chain_result_to_r_list(&result)
}

extendr_module! {
    mod numenomics;
    fn r_sample_golden;
    fn r_sample_stan;
}
