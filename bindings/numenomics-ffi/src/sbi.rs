//! Native Rust SBI (MDN, Auto-SBI, `DeepSet`) C-ABI entry points.

use std::ffi::{CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use numenomics_algo::cascade_sbi::{
    CascadeDeepSetSbi, CascadeSbiAuto, CascadeSbiAutoConfig, DeepSetConfig,
};
use numenomics_engine::{CascadeMdn, CascadeMdnConfig};

use crate::abi::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_PANIC, NUMENOMICS_OK,
    checked_slice, oracle_error_code,
};
use crate::error::{NumenomicsError, clear_out_err, write_error};

/// Fit a native Rust `CascadeMdn` Mixture Density Network on `(train_y, train_theta)` and
/// deterministically sample `n_samples_per_eval` posterior draws for each of `n_eval` observations.
///
/// Writes samples row-major `[n_eval, n_samples_per_eval, d_theta]` into `out_samples`,
/// optional log proposal densities `[n_eval, n_samples_per_eval]` into `out_log_q` (if non-null),
/// and an optional NUL-terminated JSON summary into `out_summary_json` (if non-null; caller frees
/// via [`crate::numenomics_string_free`]).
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
/// via [`crate::numenomics_string_free`]).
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
