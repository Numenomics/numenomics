//! Direct sampler C-ABI entry points (NUTS, MAMS, defensive importance sampling).

use std::ffi::{CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;

use numenomics_core::oracle::ExecutionAffinity;
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_engine::{
    MamsConfig, NutsConfig, run_importance_defensive, run_mams_local, run_mams_parallel,
    run_nuts_local_with_config, run_nuts_parallel,
};

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_PANIC, NUMENOMICS_OK,
    oracle_error_code, plan_error_code,
};
use crate::error::{NumenomicsError, clear_out_err, write_error};
use crate::oracle::{FfiDensityOracle, NumenomicsOracle};
use crate::result::NumenomicsResult;

/// Run multinomial NUTS on a registered [`NumenomicsOracle`].
///
/// Automatically dispatches to `run_nuts_parallel` when `affinity == ConcurrentWorkers` and
/// `n_chains > 1`, or `run_nuts_local_with_config` on the caller thread otherwise.
///
/// # Safety
/// `oracle` must be a valid handle from [`crate::numenomics_oracle_register`]; `out_result` and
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
/// JSON summary to `out_summary_json` (if non-null; caller frees via [`crate::numenomics_string_free`]).
///
/// # Safety
/// `oracle` must be a valid handle from [`crate::numenomics_oracle_register`]; `out_result`,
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
/// `oracle` must be a valid handle from [`crate::numenomics_oracle_register`]; `out_result` and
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
