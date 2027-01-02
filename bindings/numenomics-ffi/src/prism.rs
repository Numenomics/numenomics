//! Prism amortized and simulation-based inference C-ABI entry points.

use std::ffi::{CStr, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use numenomics_engine::prism::{
    ArtifactCapability, ObservationSchema, ParamSupport, Prism, PrismArtifact, PrismConfig,
    prior_shift_resample_from_log_ratios,
};

use crate::abi::{
    LoadedPrismBackend, NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER,
    NUMENOMICS_ERR_ORACLE_EVAL, NUMENOMICS_ERR_PANIC, NUMENOMICS_OK, NumenomicsPrismModel,
    checked_slice, checked_slice_mut, sbi_error_code,
};
use crate::error::{NumenomicsError, clear_out_err, write_error, write_json_cstring};
use crate::sbi_v1;

// ============================================================================
// Prism Amortized & Simulation-Based Inference C ABI
// ============================================================================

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
/// via [`crate::numenomics_string_free`]).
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
            backend: LoadedPrismBackend::Prism(Box::new(artifact)),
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
            backend: LoadedPrismBackend::Prism(Box::new(artifact)),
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
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
        let (d_y, d_theta) = match &handle.backend {
            LoadedPrismBackend::Prism(artifact) => {
                let ObservationSchema::DenseVector { dim: d_y } = *artifact.schema() else {
                    return write_error(
                        out_err,
                        NUMENOMICS_ERR_INVALID_ARG,
                        "numenomics_prism_sample_dense called on non-DenseVector Prism model",
                    );
                };
                (d_y, artifact.dim())
            }
            LoadedPrismBackend::GraphIr { posterior, .. } => {
                (posterior.obs_dim, posterior.param_dim)
            }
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

        // SAFETY: Caller guarantees `eval_y` points to `eval_y_len` readable `f64`s.
        let Some(eval_y_slice) = (unsafe { checked_slice(eval_y, eval_y_len) }) else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "invalid or misaligned eval_y slice",
            );
        };
        let (samples, log_q, ood) = match &handle.backend {
            LoadedPrismBackend::Prism(artifact) => {
                match artifact.sample_dense_batch(eval_y_slice, n_eval, n_samples_per_eval, seed) {
                    Ok(t) => t,
                    Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
                }
            }
            LoadedPrismBackend::GraphIr { posterior, .. } => {
                match posterior.sample_dense_batch_f64(
                    eval_y_slice,
                    n_eval,
                    n_samples_per_eval,
                    seed,
                    !out_log_q.is_null(),
                ) {
                    Ok((s, lq)) => (s, lq, vec![f64::NAN; n_eval]),
                    Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
                }
            }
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
        let LoadedPrismBackend::Prism(artifact) = &handle.backend else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_sample_sets called on dense GraphIr model",
            );
        };
        if matches!(artifact.schema(), ObservationSchema::DenseVector { .. }) {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_sample_sets called on DenseVector Prism model",
            );
        }
        let elem_dim = artifact.schema().elem_dim();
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
        let Some(out_samples_len) = total_draws.checked_mul(artifact.dim()) else {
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
        let (samples, log_q, ood) = match artifact.sample_ragged_batch(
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
#[allow(clippy::too_many_lines)]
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
        let (d_y, d_theta) = match &handle.backend {
            LoadedPrismBackend::Prism(artifact) => {
                let ObservationSchema::DenseVector { dim: d_y } = *artifact.schema() else {
                    return write_error(
                        out_err,
                        NUMENOMICS_ERR_INVALID_ARG,
                        "numenomics_prism_log_prob_dense called on non-DenseVector Prism model",
                    );
                };
                (d_y, artifact.dim())
            }
            LoadedPrismBackend::GraphIr { posterior, .. } => {
                (posterior.obs_dim, posterior.param_dim)
            }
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
        let Some(eval_th_len) = total_pts.checked_mul(d_theta) else {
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
            match &handle.backend {
                LoadedPrismBackend::Prism(artifact) => {
                    if let Err(msg) =
                        sbi_v1::check_no_support_saturation(artifact, eval_th_slice, total_pts)
                    {
                        return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg);
                    }
                    match artifact.log_prob_dense_batch(
                        eval_y_slice,
                        n_eval,
                        eval_th_slice,
                        n_points_per_eval,
                    ) {
                        Ok(v) => v,
                        Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
                    }
                }
                LoadedPrismBackend::GraphIr { posterior, .. } => {
                    match posterior.log_prob_dense_batch_f64(
                        eval_y_slice,
                        n_eval,
                        eval_th_slice,
                        n_points_per_eval,
                    ) {
                        Ok((v, _)) => v,
                        Err(e) => {
                            let msg = e.to_string();
                            let code = if msg.contains("NUMSBI_SUPPORT_SATURATION") {
                                NUMENOMICS_ERR_INVALID_ARG
                            } else {
                                sbi_error_code(&e)
                            };
                            return write_error(out_err, code, msg);
                        }
                    }
                }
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
        let LoadedPrismBackend::Prism(artifact) = &handle.backend else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_log_prob_sets called on dense GraphIr model",
            );
        };
        if matches!(artifact.schema(), ObservationSchema::DenseVector { .. }) {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "numenomics_prism_log_prob_sets called on DenseVector Prism model",
            );
        }
        let elem_dim = artifact.schema().elem_dim();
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
        let Some(eval_th_len) = total_pts.checked_mul(artifact.dim()) else {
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
                sbi_v1::check_no_support_saturation(artifact, eval_th_slice, total_pts)
            {
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg);
            }

            match artifact.log_prob_ragged_batch(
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
/// Caller frees `*out_json` via [`crate::numenomics_string_free`].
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
        let LoadedPrismBackend::Prism(artifact) = &handle.backend else {
            return write_error(
                out_err,
                NUMENOMICS_ERR_INVALID_ARG,
                "NUMSBI_UNSUPPORTED_PAYLOAD: GraphIr handles serialize via numenomics_prism_to_numsbi_json",
            );
        };
        write_json_cstring(artifact, out_json, out_err)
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
            backend: LoadedPrismBackend::Prism(Box::new(artifact)),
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
