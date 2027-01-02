//! Cascade Audit and Harlequin #08 Stein Control Variates C-ABI entry points.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use numenomics_diag::cascade_audit::{
    AuditInput, AuditProbes, BasinSource, CascadeAuditCalibration, CascadeAuditConfig, N_PROBES,
    compute_probes, stein_control_variate_mean,
};
use serde::Deserialize;

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_ORACLE_EVAL,
    NUMENOMICS_ERR_PANIC, NUMENOMICS_OK, NumenomicsAuditOracleBatchFn, NumenomicsAuditOracleFn,
    checked_slice,
};
use crate::error::{NumenomicsError, clear_out_err, write_error, write_json_cstring};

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
/// `out_json` (caller frees via [`crate::numenomics_string_free`]).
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
/// `out_json` (caller frees via [`crate::numenomics_string_free`]).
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
/// into `out_calibration_json` (caller frees via [`crate::numenomics_string_free`]).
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
