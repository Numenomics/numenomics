//! Minimal opaque-handle `.numsbi/v1` C ABI for [`numenomics_engine::prism`]
//! (`bindings/numenomics-ffi/src/sbi_v1.rs`).
//!
//! Pure-Rust CPU runtime surface with zero GPU training dependencies, symmetric with
//! `numenomics sbi` CLI, `numenomics.sbi` Python bindings, and `plan_validator check-sbi`.
//! Every `extern "C"` boundary is wrapped in `catch_unwind` and checks pointer validity,
//! alignment, and `isize::MAX` byte bounds before constructing slices.

#![allow(clippy::too_many_lines)]

use std::ffi::{CStr, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use numenomics_engine::prism::{
    ArtifactCapability, ArtifactPayloadV1, EscalationInputs, ExportedDensePosterior, GpuArchTier,
    GradParityReceipt, ModelComparisonConfig, ModelComparisonVerdict, NUMSBI_SCHEMA_V1,
    NumsbiArtifactV1, NumsbiProvenanceV1, ObservationSchema, ParityEvidence, PrismArtifact,
    PrismModelComparison, SbiEscalationPolicyV1, SbiNonFmPolicyV1, TrainBackendKind,
    TrainPrecisionMode, decide_escalation_route, verify_escalation_policy, verify_non_fm_policy,
};
use numenomics_engine::sbi::SbiError;
use serde_json::{Value, json};

use crate::abi::LoadedPrismBackend;
use crate::{
    NUMENOMICS_ERR_INVALID_ARG, NUMENOMICS_ERR_NULL_POINTER, NUMENOMICS_ERR_PANIC, NUMENOMICS_OK,
    NumenomicsError, NumenomicsPrismModel, checked_slice, clear_out_err, sbi_error_code,
    write_error, write_json_cstring,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FfiCompareSchema {
    Dense,
    ExchangeableSet,
    NestedSet,
    Sequence1D,
}

fn json_ext_f64(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("nan")
    } else if v.is_sign_positive() {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn payload_kind_label(payload: &ArtifactPayloadV1) -> &'static str {
    match payload {
        ArtifactPayloadV1::Prism(_) => "Prism",
        ArtifactPayloadV1::GraphIr(_) => "GraphIr",
    }
}

fn schema_label(schema: &ObservationSchema) -> String {
    match schema {
        ObservationSchema::DenseVector { dim } => format!("DenseVector({dim})"),
        ObservationSchema::ExchangeableSet { item_dim } => format!("ExchangeableSet({item_dim})"),
        ObservationSchema::NestedSet { item_dim } => format!("NestedSet({item_dim})"),
        ObservationSchema::Sequence1D { channels } => format!("Sequence1D({channels})"),
    }
}

fn split_error_code(err: &SbiError) -> (String, String) {
    let msg = err.to_string();
    let body = msg
        .strip_prefix("invalid SBI configuration: ")
        .unwrap_or(&msg);
    if let Some((code, rest)) = body.split_once(": ")
        && code.starts_with("NUMSBI_")
    {
        return (code.to_owned(), rest.to_owned());
    }
    ("NUMSBI_CONTRACT_VIOLATION".to_owned(), msg)
}

fn rejected_receipt_null_meta(code: &str, message: &str) -> Value {
    json!({
        "status": "REJECTED",
        "schema": Value::Null,
        "artifact_id": Value::Null,
        "model_id": Value::Null,
        "payload_kind": Value::Null,
        "capability": Value::Null,
        "backend": Value::Null,
        "arch": Value::Null,
        "precision": Value::Null,
        "errors": [{
            "code": code,
            "message": message,
        }],
    })
}

fn default_cpu_provenance(
    artifact_id: String,
    model_id: String,
    simulator_version: String,
    capability: ArtifactCapability,
) -> NumsbiProvenanceV1 {
    NumsbiProvenanceV1 {
        schema: NUMSBI_SCHEMA_V1.to_owned(),
        artifact_id,
        model_id,
        simulator_version,
        backend: TrainBackendKind::CpuF64,
        arch: GpuArchTier::CpuOnly,
        precision: TrainPrecisionMode::IeeeF64,
        burn_ge_023: false,
        cuda_tf32_opt_out: false,
        shared_autotune_cache: false,
        capability,
        support_charts_fitted_in_f64: true,
        calibration_computed_in_f64: true,
        parity_evidence: ParityEvidence::CpuNative,
        grad_receipt: GradParityReceipt {
            driver_build_id: "cpu-f64".to_owned(),
            op_families_checked: false,
            full_batch_checked: false,
            n_nonfinite: 0,
            max_rel_err: 0.0,
        },
    }
}

/// Check that no in-support query point saturates the parameter support chart boundary
/// (matching `SbiDiffRef.checkSbiScoringContract_rejects_saturation`).
pub(crate) fn check_no_support_saturation(
    artifact: &PrismArtifact,
    eval_theta: &[f64],
    total_pts: usize,
) -> Result<(), String> {
    let d = artifact.dim();
    let mut u_tmp = vec![0.0_f64; d];
    let mut saturation_count = 0_usize;
    for i in 0..total_pts {
        let th = &eval_theta[i * d..(i + 1) * d];
        if artifact.support().is_in_strict_support(th) {
            let (lj, sat) = artifact
                .support()
                .theta_to_u_checked(th, &mut u_tmp)
                .map_err(|e| format!("support transform failed at query {i}: {e}"))?;
            if sat || !lj.is_finite() {
                saturation_count += 1;
            }
        }
    }
    if saturation_count > 0 {
        return Err(format!(
            "NUMSBI_SUPPORT_SATURATION: {saturation_count}/{total_pts} in-support query point(s) saturated the parameter support chart boundary"
        ));
    }
    Ok(())
}

/// Parse an optional NUL-terminated UTF-8 string, rejecting empty/whitespace-only overrides.
///
/// # Safety
/// If `ptr` is non-null, caller guarantees it points to a valid NUL-terminated C string.
unsafe fn parse_optional_nonempty_cstr(
    ptr: *const c_char,
    label: &str,
) -> Result<Option<String>, (c_int, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees `ptr` is a valid NUL-terminated C string.
    let raw = unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|e| {
        (
            NUMENOMICS_ERR_INVALID_ARG,
            format!("{label} is not valid UTF-8: {e}"),
        )
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err((
            NUMENOMICS_ERR_INVALID_ARG,
            format!("{label} must be non-empty when provided"),
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

fn parse_finite_f64(val: &Value, ctx: &str) -> Result<f64, String> {
    let x = val
        .as_f64()
        .ok_or_else(|| format!("expected finite number at {ctx}"))?;
    if !x.is_finite() {
        return Err(format!("non-finite number at {ctx}"));
    }
    Ok(x)
}

fn parse_schema_kind(raw: &str) -> Result<FfiCompareSchema, String> {
    match raw.to_ascii_lowercase().as_str() {
        "dense" => Ok(FfiCompareSchema::Dense),
        "set" | "exchangeable_set" | "exchangeable-set" => Ok(FfiCompareSchema::ExchangeableSet),
        "nested_set" | "nested-set" | "nested" => Ok(FfiCompareSchema::NestedSet),
        "sequence" | "sequence_1d" | "sequence-1d" | "seq" => Ok(FfiCompareSchema::Sequence1D),
        other => Err(format!(
            "invalid schema `{other}` (expected dense, set, nested-set, or sequence)"
        )),
    }
}

fn parse_matrix_2d(val: &Value, label: &str) -> Result<(Vec<f64>, usize, usize), String> {
    let rows = val
        .as_array()
        .ok_or_else(|| format!("expected JSON array of rows for `{label}`"))?;
    if rows.is_empty() {
        return Err(format!("`{label}` must be non-empty"));
    }
    let first = rows[0]
        .as_array()
        .ok_or_else(|| format!("expected 2D JSON array for `{label}`"))?;
    let ncols = first.len();
    if ncols == 0 {
        return Err(format!("`{label}` rows must have >= 1 column"));
    }
    let mut flat = Vec::with_capacity(rows.len().saturating_mul(ncols));
    for (r, row_v) in rows.iter().enumerate() {
        let row = row_v
            .as_array()
            .ok_or_else(|| format!("`{label}[{r}]` must be an array"))?;
        if row.len() != ncols {
            return Err(format!(
                "`{label}[{r}]` has {} columns, expected {ncols}",
                row.len()
            ));
        }
        for (c, cell) in row.iter().enumerate() {
            flat.push(parse_finite_f64(cell, &format!("{label}[{r}][{c}]"))?);
        }
    }
    Ok((flat, rows.len(), ncols))
}

fn parse_ragged_3d(
    val: &Value,
    label: &str,
) -> Result<(Vec<f64>, Vec<usize>, usize, usize), String> {
    let obs_list = val
        .as_array()
        .ok_or_else(|| format!("expected JSON array of ragged observations for `{label}`"))?;
    if obs_list.is_empty() {
        return Err(format!("`{label}` must be non-empty"));
    }
    let mut flat = Vec::new();
    let mut offsets = Vec::with_capacity(obs_list.len() + 1);
    offsets.push(0_usize);
    let mut item_dim: Option<usize> = None;
    for (i, obs_v) in obs_list.iter().enumerate() {
        let items = obs_v
            .as_array()
            .ok_or_else(|| format!("`{label}[{i}]` must be an array of items"))?;
        if items.is_empty() {
            return Err(format!("`{label}[{i}]` must contain at least 1 item"));
        }
        for (t, item_v) in items.iter().enumerate() {
            let coords = item_v
                .as_array()
                .ok_or_else(|| format!("`{label}[{i}][{t}]` must be an array of coordinates"))?;
            if coords.is_empty() {
                return Err(format!("`{label}[{i}][{t}]` must have >= 1 coordinate"));
            }
            match item_dim {
                Some(d) if d != coords.len() => {
                    return Err(format!(
                        "`{label}[{i}][{t}]` has width {}, expected {d}",
                        coords.len()
                    ));
                }
                None => item_dim = Some(coords.len()),
                _ => {}
            }
            for (c, cell) in coords.iter().enumerate() {
                flat.push(parse_finite_f64(cell, &format!("{label}[{i}][{t}][{c}]"))?);
            }
        }
        let next = offsets
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(items.len())
            .ok_or_else(|| format!("`{label}` item count overflow"))?;
        offsets.push(next);
    }
    let d_item = item_dim.ok_or_else(|| format!("`{label}` has no items"))?;
    Ok((flat, offsets, obs_list.len(), d_item))
}

fn parse_single_dense_obs(val: &Value, expected_dim: usize) -> Result<Vec<f64>, String> {
    let inner = val.get("y").unwrap_or(val);
    let arr = inner
        .as_array()
        .ok_or_else(|| "expected JSON array for dense observation `obs`".to_owned())?;
    if arr.len() != expected_dim {
        return Err(format!(
            "dense observation length {} does not match expected dim {expected_dim}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_dim);
    for (j, cell) in arr.iter().enumerate() {
        out.push(parse_finite_f64(cell, &format!("obs[{j}]"))?);
    }
    Ok(out)
}

fn parse_single_ragged_obs(
    val: &Value,
    expected_item_dim: usize,
) -> Result<(Vec<f64>, usize), String> {
    let inner = val.get("y").unwrap_or(val);
    let (flat, n_items, ncols) = parse_matrix_2d(inner, "obs")?;
    if ncols != expected_item_dim {
        return Err(format!(
            "ragged observation item width {ncols} does not match expected item_dim {expected_item_dim}"
        ));
    }
    Ok((flat, n_items))
}

/// Verify a `.numsbi/v1` JSON artifact offline against [`NumsbiArtifactV1::verify_contract`].
///
/// Writes a structured JSON receipt symmetric with `numenomics sbi verify --json` and
/// `plan_validator check-sbi` into `*out_receipt_json` (caller frees via
/// [`crate::numenomics_string_free`]) on both acceptance (`NUMENOMICS_OK`) and contract/parse
/// rejection (`NUMENOMICS_ERR_INVALID_ARG`).
///
/// # Safety
/// - `artifact_json` must be a valid non-null NUL-terminated C string.
/// - `out_receipt_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_sbi_verify_json(
    artifact_json: *const c_char,
    out_receipt_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_receipt_json.is_null() {
            // SAFETY: `out_receipt_json` is non-null.
            unsafe {
                *out_receipt_json = ptr::null_mut();
            }
        }
        if artifact_json.is_null() || out_receipt_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_sbi_verify_json",
            );
        }
        // SAFETY: Caller guarantees `artifact_json` is a valid NUL-terminated C string.
        let raw = match unsafe { CStr::from_ptr(artifact_json) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                let msg = format!("artifact_json is not valid UTF-8: {e}");
                let doc = rejected_receipt_null_meta("NUMSBI_INVALID_JSON", &msg);
                let _ = write_json_cstring(&doc, out_receipt_json, ptr::null_mut());
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg);
            }
        };
        let artifact: NumsbiArtifactV1 = match serde_json::from_str(raw) {
            Ok(a) => a,
            Err(e) => {
                let msg = format!("invalid `.numsbi/v1` JSON: {e}");
                let doc = rejected_receipt_null_meta("NUMSBI_INVALID_JSON", &msg);
                let _ = write_json_cstring(&doc, out_receipt_json, ptr::null_mut());
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg);
            }
        };
        let p = &artifact.provenance;
        let payload_kind = payload_kind_label(&artifact.payload);
        match artifact.verify_contract() {
            Ok(()) => {
                let doc = json!({
                    "status": "ACCEPTED",
                    "schema": p.schema,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "payload_kind": payload_kind,
                    "capability": p.capability,
                    "backend": p.backend,
                    "arch": p.arch,
                    "precision": p.precision,
                    "errors": [],
                });
                write_json_cstring(&doc, out_receipt_json, out_err)
            }
            Err(err) => {
                let (code, message) = split_error_code(&err);
                let doc = json!({
                    "status": "REJECTED",
                    "schema": p.schema,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "payload_kind": payload_kind,
                    "capability": p.capability,
                    "backend": p.backend,
                    "arch": p.arch,
                    "precision": p.precision,
                    "errors": [{
                        "code": code,
                        "message": message,
                    }],
                });
                let _ = write_json_cstring(&doc, out_receipt_json, ptr::null_mut());
                write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, err.to_string())
            }
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_verify_json",
        )
    })
}

/// Export a frozen [`NumenomicsPrismModel`] handle as a contract-verified `.numsbi/v1` JSON
/// envelope. Caller frees `*out_json` via [`crate::numenomics_string_free`].
///
/// Optional `artifact_id`, `model_id`, and `simulator_version` may be null (preserving existing
/// provenance or defaulting to `"prism-ffi"`, `"prism-model"`, `"external"`), or non-empty
/// UTF-8 overrides.
///
/// # Safety
/// - `model` must be a valid non-null handle and not yet freed.
/// - `artifact_id`, `model_id`, and `simulator_version`, if non-null, must be valid
///   NUL-terminated UTF-8 C strings.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_prism_to_numsbi_json(
    model: *const NumenomicsPrismModel,
    artifact_id: *const c_char,
    model_id: *const c_char,
    simulator_version: *const c_char,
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
                "required pointer is null in numenomics_prism_to_numsbi_json",
            );
        }
        // SAFETY: Caller satisfies C-string preconditions when non-null.
        let art_id_opt = match unsafe { parse_optional_nonempty_cstr(artifact_id, "artifact_id") } {
            Ok(v) => v,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: Caller satisfies C-string preconditions when non-null.
        let mod_id_opt = match unsafe { parse_optional_nonempty_cstr(model_id, "model_id") } {
            Ok(v) => v,
            Err((code, msg)) => return write_error(out_err, code, msg),
        };
        // SAFETY: Caller satisfies C-string preconditions when non-null.
        let sim_ver_opt =
            match unsafe { parse_optional_nonempty_cstr(simulator_version, "simulator_version") } {
                Ok(v) => v,
                Err((code, msg)) => return write_error(out_err, code, msg),
            };

        // SAFETY: `model` is non-null and points to a live `NumenomicsPrismModel`.
        let handle = unsafe { &*model };
        let provenance = if let Some(existing) = &handle.provenance {
            let mut prov = existing.clone();
            if let Some(id) = art_id_opt {
                prov.artifact_id = id;
            }
            if let Some(id) = mod_id_opt {
                prov.model_id = id;
            }
            if let Some(ver) = sim_ver_opt {
                prov.simulator_version = ver;
            }
            prov
        } else {
            default_cpu_provenance(
                art_id_opt.unwrap_or_else(|| "prism-ffi".to_owned()),
                mod_id_opt.unwrap_or_else(|| "prism-model".to_owned()),
                sim_ver_opt.unwrap_or_else(|| "external".to_owned()),
                handle.capability,
            )
        };

        let payload = match &handle.backend {
            LoadedPrismBackend::Prism(prism) => ArtifactPayloadV1::Prism(prism.clone()),
            LoadedPrismBackend::GraphIr { ir, .. } => ArtifactPayloadV1::GraphIr(ir.clone()),
        };
        let envelope = NumsbiArtifactV1 {
            provenance,
            payload,
        };
        if let Err(e) = envelope.verify_contract() {
            return write_error(out_err, sbi_error_code(&e), e.to_string());
        }
        write_json_cstring(&envelope, out_json, out_err)
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_to_numsbi_json",
        )
    })
}

/// Load and contract-verify a `.numsbi/v1` `Prism` or dense `GraphIr` artifact into an opaque
/// [`NumenomicsPrismModel`] handle. Caller frees `*out_model` via [`crate::numenomics_prism_free`].
///
/// Fails closed on any [`NumsbiArtifactV1::verify_contract`] violation and rejects malformed or
/// unsupported `GraphIr` snapshots with `NUMSBI_UNSUPPORTED_PAYLOAD`. Preserves the artifact's
/// [`ArtifactCapability`] so `PosteriorSampler` handles fail closed on `log_prob_*` and non-null
/// `out_log_q`.
///
/// # Safety
/// - `artifact_json` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `out_model` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_prism_from_numsbi_json(
    artifact_json: *const c_char,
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
        if artifact_json.is_null() || out_model.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_prism_from_numsbi_json",
            );
        }
        // SAFETY: Caller guarantees `artifact_json` is a valid NUL-terminated C string.
        let s = match unsafe { CStr::from_ptr(artifact_json) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("NUMSBI_INVALID_JSON: artifact_json is not valid UTF-8: {e}"),
                );
            }
        };
        let envelope: NumsbiArtifactV1 = match serde_json::from_str(s) {
            Ok(a) => a,
            Err(e) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("NUMSBI_INVALID_JSON: invalid `.numsbi/v1` JSON: {e}"),
                );
            }
        };
        if let Err(e) = envelope.verify_contract() {
            return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
        }
        let capability = envelope.provenance.capability;
        let provenance = envelope.provenance;
        let backend = match envelope.payload {
            ArtifactPayloadV1::Prism(prism) => LoadedPrismBackend::Prism(prism),
            ArtifactPayloadV1::GraphIr(ir) => {
                let posterior: ExportedDensePosterior = match serde_json::from_str(&ir.config_json)
                {
                    Ok(p) => p,
                    Err(e) => {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            format!(
                                "NUMSBI_UNSUPPORTED_PAYLOAD: failed to decode dense GraphIr snapshot from config_json: {e}"
                            ),
                        );
                    }
                };
                if posterior.param_dim != ir.param_dim {
                    return write_error(
                        out_err,
                        NUMENOMICS_ERR_INVALID_ARG,
                        format!(
                            "NUMSBI_UNSUPPORTED_PAYLOAD: GraphIr config param_dim {} does not match header param_dim {}",
                            posterior.param_dim, ir.param_dim
                        ),
                    );
                }
                if let Err(e) = posterior.validate() {
                    return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, e.to_string());
                }
                LoadedPrismBackend::GraphIr {
                    ir,
                    posterior: Box::new(posterior),
                }
            }
        };
        let handle = Box::new(NumenomicsPrismModel {
            backend,
            capability,
            provenance: Some(provenance),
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
            "panic in numenomics_prism_from_numsbi_json",
        )
    })
}

/// Emit calibration, stacking, provenance, and optional dense-observation OOD diagnostics as JSON.
/// Caller frees `*out_json` via [`crate::numenomics_string_free`].
///
/// Extended floats (`+inf`, `-inf`, `nan`) are encoded explicitly as `"inf"`, `"-inf"`, `"nan"`.
///
/// # Safety
/// - `model` must be a valid non-null handle and not yet freed.
/// - `obs_y` may be null only when `obs_len == 0`; otherwise it must be aligned for `f64` and
///   point to `obs_len` readable finite `double`s matching the model's `DenseVector` dimension.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_prism_diagnose_json(
    model: *const NumenomicsPrismModel,
    obs_y: *const f64,
    obs_len: usize,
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
        if model.is_null() || out_json.is_null() || (obs_y.is_null() && obs_len > 0) {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_prism_diagnose_json",
            );
        }
        // SAFETY: `model` is non-null and points to a live `NumenomicsPrismModel`.
        let handle = unsafe { &*model };
        let prov = handle.provenance.as_ref();
        let doc = match &handle.backend {
            LoadedPrismBackend::Prism(artifact) => {
                let obs_ood = if obs_y.is_null() {
                    None
                } else {
                    let ObservationSchema::DenseVector { dim } = *artifact.schema() else {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            "obs_y in numenomics_prism_diagnose_json requires a DenseVector Prism model",
                        );
                    };
                    if obs_len != dim {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            format!("obs_len {obs_len} does not match DenseVector dimension {dim}"),
                        );
                    }
                    // SAFETY: Caller guarantees `obs_y` points to `obs_len` readable `f64`s.
                    let Some(obs_slice) = (unsafe { checked_slice(obs_y, obs_len) }) else {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            "invalid or misaligned obs_y slice",
                        );
                    };
                    if !obs_slice.iter().all(|v| v.is_finite()) {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            "obs_y contains non-finite value",
                        );
                    }
                    let cond = match artifact.condition_dense(obs_slice) {
                        Ok(c) => c,
                        Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
                    };
                    Some((cond.ood_score(), cond.is_ood()))
                };

                let summary = artifact.summary();
                let cal = &summary.calibration;
                let member_weights_json: Vec<Value> = summary
                    .member_weights
                    .iter()
                    .map(|&w| json_ext_f64(w))
                    .collect();
                json!({
                    "ok": true,
                    "payload_kind": "Prism",
                    "schema": prov.map_or(Value::Null, |p| json!(p.schema)),
                    "artifact_id": prov.map_or(Value::Null, |p| json!(p.artifact_id)),
                    "model_id": prov.map_or(Value::Null, |p| json!(p.model_id)),
                    "capability": handle.capability,
                    "backend": prov.map_or(Value::Null, |p| json!(p.backend)),
                    "arch": prov.map_or(Value::Null, |p| json!(p.arch)),
                    "precision": prov.map_or(Value::Null, |p| json!(p.precision)),
                    "param_dim": summary.d_theta,
                    "summary_dim": summary.summary_dim,
                    "observation_schema": schema_label(artifact.schema()),
                    "n_total": summary.n_total,
                    "n_train": summary.n_train,
                    "n_selection": summary.n_selection,
                    "n_calibration": summary.n_calibration,
                    "active_members": summary.active_members,
                    "member_weights": member_weights_json,
                    "stacked_selection_nll": json_ext_f64(summary.stacked_selection_nll),
                    "calibration": {
                        "conformal_alpha": json_ext_f64(cal.conformal_alpha),
                        "conformal_hpd_threshold": json_ext_f64(cal.conformal_hpd_threshold),
                        "cal_mean_log_prob": json_ext_f64(cal.cal_mean_log_prob),
                        "cal_energy_score": json_ext_f64(cal.cal_energy_score),
                        "ood_median_dist": json_ext_f64(cal.ood_median_dist),
                        "ood_q95_threshold": json_ext_f64(cal.ood_q95_threshold),
                    },
                    "observation": obs_ood.map(|(score, flag)| json!({
                        "ood_score": json_ext_f64(score),
                        "is_ood": flag,
                    })),
                })
            }
            LoadedPrismBackend::GraphIr { ir, posterior } => {
                let stage0_ld = if obs_y.is_null() {
                    None
                } else {
                    let dim = posterior.obs_dim;
                    if obs_len != dim {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            format!("obs_len {obs_len} does not match DenseVector dimension {dim}"),
                        );
                    }
                    // SAFETY: Caller guarantees `obs_y` points to `obs_len` readable `f64`s.
                    let Some(obs_slice) = (unsafe { checked_slice(obs_y, obs_len) }) else {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            "invalid or misaligned obs_y slice",
                        );
                    };
                    if !obs_slice.iter().all(|v| v.is_finite()) {
                        return write_error(
                            out_err,
                            NUMENOMICS_ERR_INVALID_ARG,
                            "obs_y contains non-finite value",
                        );
                    }
                    let x = posterior.scaler.transform_row(obs_slice);
                    match posterior.stage0.log_det_whiten_for_obs(&x) {
                        Ok(ld) => Some(ld),
                        Err(e) => return write_error(out_err, sbi_error_code(&e), e.to_string()),
                    }
                };
                json!({
                    "ok": true,
                    "payload_kind": "GraphIr",
                    "schema": prov.map_or(Value::Null, |p| json!(p.schema)),
                    "artifact_id": prov.map_or(Value::Null, |p| json!(p.artifact_id)),
                    "model_id": prov.map_or(Value::Null, |p| json!(p.model_id)),
                    "capability": handle.capability,
                    "backend": prov.map_or(Value::Null, |p| json!(p.backend)),
                    "arch": prov.map_or(Value::Null, |p| json!(p.arch)),
                    "precision": prov.map_or(Value::Null, |p| json!(p.precision)),
                    "topology": ir.topology,
                    "flow_kind": posterior.flow_kind_label(),
                    "param_dim": posterior.param_dim,
                    "obs_dim": posterior.obs_dim,
                    "observation_schema": format!("DenseVector({})", posterior.obs_dim),
                    "n_members": posterior.n_members(),
                    "stack_weights": posterior.stack_weights().into_iter().map(json_ext_f64).collect::<Vec<_>>(),
                    "n_tensors": ir.tensors.len(),
                    "calibration": Value::Null,
                    "observation": stage0_ld.map(|ld| json!({
                        "stage0_log_det_whiten": json_ext_f64(ld),
                    })),
                })
            }
        };
        write_json_cstring(&doc, out_json, out_err)
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_prism_diagnose_json",
        )
    })
}

fn run_compare_request(doc: &Value) -> Result<Value, String> {
    let models_arr = doc
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| "comparison request JSON missing required array `models`".to_owned())?;
    if models_arr.len() < 2 {
        return Err("model comparison requires at least 2 candidate models".to_owned());
    }
    let obs_val = doc
        .get("obs")
        .ok_or_else(|| "comparison request JSON missing required field `obs`".to_owned())?;

    let mut model_names = Vec::with_capacity(models_arr.len());
    for (k, m) in models_arr.iter().enumerate() {
        if let Some(cap_val) = m.get("capability") {
            let Some(cap) = cap_val.as_str() else {
                return Err(format!(
                    "NUMSBI_CAPABILITY_VIOLATION: candidate model {k} has non-string capability ({cap_val}); model comparison requires \"NormalizedPosterior\""
                ));
            };
            if !cap.eq_ignore_ascii_case("NormalizedPosterior") {
                return Err(format!(
                    "NUMSBI_CAPABILITY_VIOLATION: candidate model {k} declares capability `{cap}`; model comparison requires NormalizedPosterior"
                ));
            }
        }
        let name = m
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("model_{k}"), ToOwned::to_owned);
        model_names.push(name);
    }

    let schema_kind = if let Some(schema_v) = doc.get("schema") {
        let Some(raw) = schema_v.as_str() else {
            return Err("`schema` must be a string".to_owned());
        };
        parse_schema_kind(raw)?
    } else if let Some(y0) = models_arr[0]
        .get("y")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        && let Some(first_elem) = y0.as_array().and_then(|a| a.first())
        && first_elem.is_array()
    {
        FfiCompareSchema::ExchangeableSet
    } else {
        FfiCompareSchema::Dense
    };

    let alpha_ood = if let Some(v) = doc.get("alpha_ood") {
        parse_finite_f64(v, "alpha_ood")?
    } else {
        0.05
    };
    if !(0.0..1.0).contains(&alpha_ood) {
        return Err(format!("`alpha_ood` must lie in [0, 1), got {alpha_ood}"));
    }
    let seed = if let Some(v) = doc.get("seed") {
        v.as_u64()
            .ok_or_else(|| "`seed` must be a non-negative integer".to_owned())?
    } else {
        42
    };
    let mut cfg = ModelComparisonConfig {
        alpha_ood,
        seed,
        ..ModelComparisonConfig::default()
    };
    if let Some(v) = doc.get("epochs") {
        let ep = v
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&u| u >= 1)
            .ok_or_else(|| "`epochs` must be an integer >= 1".to_owned())?;
        cfg.max_epochs = ep;
    }
    if let Some(v) = doc.get("hidden") {
        let hd = v
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&u| u >= 1)
            .ok_or_else(|| "`hidden` must be an integer >= 1".to_owned())?;
        cfg.hidden_dim = hd;
    }

    let pred = match schema_kind {
        FfiCompareSchema::Dense => {
            let mut all_ys = Vec::new();
            let mut labels = Vec::new();
            let mut d_y: Option<usize> = None;
            for (k, m) in models_arr.iter().enumerate() {
                let y_v = m
                    .get("y")
                    .ok_or_else(|| format!("candidate model {k} missing required field `y`"))?;
                let (flat, n_k, cols) = parse_matrix_2d(y_v, &format!("models[{k}].y"))?;
                match d_y {
                    Some(d) if d != cols => {
                        return Err(format!("models[{k}].y has width {cols}, expected {d}"));
                    }
                    None => d_y = Some(cols),
                    _ => {}
                }
                all_ys.extend_from_slice(&flat);
                labels.resize(labels.len() + n_k, k);
            }
            let dim = d_y.ok_or_else(|| "no observations found in `models`".to_owned())?;
            let cmp =
                PrismModelComparison::fit_dense(&all_ys, dim, &labels, models_arr.len(), &cfg)
                    .map_err(|e| format!("model comparison fit_dense failed: {e}"))?;
            let obs_y = parse_single_dense_obs(obs_val, dim)?;
            cmp.evaluate_dense(&obs_y)
                .map_err(|e| format!("model comparison evaluate_dense failed: {e}"))?
        }
        FfiCompareSchema::ExchangeableSet
        | FfiCompareSchema::NestedSet
        | FfiCompareSchema::Sequence1D => {
            let mut all_flat = Vec::new();
            let mut all_offsets = vec![0_usize];
            let mut labels = Vec::new();
            let mut item_dim: Option<usize> = None;
            for (k, m) in models_arr.iter().enumerate() {
                let y_v = m
                    .get("y")
                    .ok_or_else(|| format!("candidate model {k} missing required field `y`"))?;
                let (flat, offsets, n_k, d_item) = parse_ragged_3d(y_v, &format!("models[{k}].y"))?;
                match item_dim {
                    Some(d) if d != d_item => {
                        return Err(format!(
                            "models[{k}].y has item width {d_item}, expected {d}"
                        ));
                    }
                    None => item_dim = Some(d_item),
                    _ => {}
                }
                let base_off = *all_offsets.last().unwrap_or(&0);
                all_flat.extend_from_slice(&flat);
                for &off in &offsets[1..] {
                    let shifted = base_off
                        .checked_add(off)
                        .ok_or_else(|| "combined ragged observation offset overflow".to_owned())?;
                    all_offsets.push(shifted);
                }
                labels.resize(labels.len() + n_k, k);
            }
            let d_item = item_dim.ok_or_else(|| "no items found in `models`".to_owned())?;
            let schema = match schema_kind {
                FfiCompareSchema::ExchangeableSet => {
                    ObservationSchema::ExchangeableSet { item_dim: d_item }
                }
                FfiCompareSchema::NestedSet => ObservationSchema::NestedSet { item_dim: d_item },
                FfiCompareSchema::Sequence1D => ObservationSchema::Sequence1D { channels: d_item },
                FfiCompareSchema::Dense => unreachable!(),
            };
            let cmp = PrismModelComparison::fit_ragged(
                schema,
                &all_flat,
                &all_offsets,
                &labels,
                models_arr.len(),
                &cfg,
            )
            .map_err(|e| format!("model comparison fit_ragged failed: {e}"))?;
            let (obs_flat, n_items) = parse_single_ragged_obs(obs_val, d_item)?;
            cmp.evaluate_ragged(&obs_flat, n_items)
                .map_err(|e| format!("model comparison evaluate_ragged failed: {e}"))?
        }
    };

    let (verdict_str, best_model_idx, best_model_name, ood_abstained) = match pred.verdict {
        ModelComparisonVerdict::Accepted { best_model } => (
            "Accepted",
            Some(best_model),
            model_names.get(best_model).cloned(),
            false,
        ),
        ModelComparisonVerdict::OodAbstain => ("OodAbstain", None, None, true),
    };
    let bf_suppressed = ood_abstained || pred.log_bayes_factors.is_none();
    let log_bf_json: Value = if bf_suppressed {
        Value::Null
    } else if let Some(bfs) = &pred.log_bayes_factors {
        json!(bfs.iter().map(|&v| json_ext_f64(v)).collect::<Vec<_>>())
    } else {
        Value::Null
    };
    let probs_json: Vec<Value> = pred.probs.iter().map(|&v| json_ext_f64(v)).collect();
    let log_probs_json: Vec<Value> = pred.log_probs.iter().map(|&v| json_ext_f64(v)).collect();
    let pval_json: Vec<Value> = pred
        .conformal_p_values
        .iter()
        .map(|&v| json_ext_f64(v))
        .collect();

    Ok(json!({
        "ok": true,
        "verdict": verdict_str,
        "best_model_index": best_model_idx,
        "best_model": best_model_name,
        "ood_abstained": ood_abstained,
        "bf_suppressed": bf_suppressed,
        "model_names": model_names,
        "probs": probs_json,
        "log_probs": log_probs_json,
        "log_bayes_factors": log_bf_json,
        "conformal_p_values": pval_json,
        "union_p_value": json_ext_f64(pred.union_p_value),
        "ood_score": json_ext_f64(pred.ood_score),
        "alpha_ood": alpha_ood,
    }))
}

/// Fit and evaluate calibrated multi-model [`PrismModelComparison`] with conformal all-OOD
/// abstention (`bf_suppressed: true` and `log_bayes_factors: null` when `OodAbstain`).
///
/// `request_json` must be a JSON object `{models: [{name, y, [capability]}], obs: ...,
/// [schema], [alpha_ood], [seed], [epochs], [hidden]}`. Fails closed on any non-`NormalizedPosterior`
/// or malformed `capability` declaration (`NUMSBI_CAPABILITY_VIOLATION`).
/// Caller frees `*out_json` via [`crate::numenomics_string_free`].
///
/// # Safety
/// - `request_json` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_sbi_compare_json(
    request_json: *const c_char,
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
        if request_json.is_null() || out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_sbi_compare_json",
            );
        }
        // SAFETY: Caller guarantees `request_json` is a valid NUL-terminated C string.
        let raw = match unsafe { CStr::from_ptr(request_json) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("request_json is not valid UTF-8: {e}"),
                );
            }
        };
        let doc: Value = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(e) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("invalid comparison request JSON: {e}"),
                );
            }
        };
        match run_compare_request(&doc) {
            Ok(out_doc) => write_json_cstring(&out_doc, out_json, out_err),
            Err(msg) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_compare_json",
        )
    })
}

fn verify_policy_doc(raw: &str) -> (bool, Value) {
    let val: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(e) => {
            return (
                false,
                json!({
                    "status": "REJECTED",
                    "schema": Value::Null,
                    "kind": Value::Null,
                    "errors": [{
                        "code": "POLICY_INVALID_JSON",
                        "message": format!("invalid JSON in policy descriptor: {e}"),
                    }],
                }),
            );
        }
    };
    let schema_val = val.get("schema").cloned().unwrap_or(Value::Null);
    let kind_val = val.get("kind").cloned().unwrap_or(Value::Null);
    let Some(kind_str) = val.get("kind").and_then(Value::as_str) else {
        return (
            false,
            json!({
                "status": "REJECTED",
                "schema": schema_val,
                "kind": kind_val,
                "errors": [{
                    "code": "POLICY_INVALID_KIND",
                    "message": "missing or non-string `kind` (expected \"non_fm\" or \"escalation\")",
                }],
            }),
        );
    };

    let violations = match kind_str {
        "non_fm" => match serde_json::from_str::<SbiNonFmPolicyV1>(raw) {
            Ok(pol) => verify_non_fm_policy(&pol),
            Err(e) => {
                return (
                    false,
                    json!({
                        "status": "REJECTED",
                        "schema": schema_val,
                        "kind": kind_val,
                        "errors": [{
                            "code": "POLICY_DESERIALIZE_ERROR",
                            "message": format!("invalid `non_fm` policy descriptor: {e}"),
                        }],
                    }),
                );
            }
        },
        "escalation" => match serde_json::from_str::<SbiEscalationPolicyV1>(raw) {
            Ok(pol) => verify_escalation_policy(&pol),
            Err(e) => {
                return (
                    false,
                    json!({
                        "status": "REJECTED",
                        "schema": schema_val,
                        "kind": kind_val,
                        "errors": [{
                            "code": "POLICY_DESERIALIZE_ERROR",
                            "message": format!("invalid `escalation` policy descriptor: {e}"),
                        }],
                    }),
                );
            }
        },
        other => {
            return (
                false,
                json!({
                    "status": "REJECTED",
                    "schema": schema_val,
                    "kind": kind_val,
                    "errors": [{
                        "code": "POLICY_INVALID_KIND",
                        "message": format!(
                            "unsupported policy kind `{other}` (expected \"non_fm\" or \"escalation\")"
                        ),
                    }],
                }),
            );
        }
    };

    if violations.is_empty() {
        (
            true,
            json!({
                "status": "ACCEPTED",
                "schema": schema_val,
                "kind": kind_str,
                "errors": [],
            }),
        )
    } else {
        let errs: Vec<Value> = violations
            .into_iter()
            .map(|v| json!({ "code": v.code, "message": v.detail }))
            .collect();
        (
            false,
            json!({
                "status": "REJECTED",
                "schema": schema_val,
                "kind": kind_str,
                "errors": errs,
            }),
        )
    }
}

fn run_escalate_request(doc: &Value) -> Result<Value, String> {
    const ALLOWED: &[&str] = &[
        "ood_rejected",
        "psis_k_hat",
        "has_explicit_likelihood",
        "transport_frozen_before_sampling",
        "target_is_heavy_tailed",
        "base_is_heavy_tailed",
        "bridge_cross_fitted",
        "tsnpe_defensive_beta",
        "require_exact_asymptotics",
    ];
    let obj = doc
        .as_object()
        .ok_or_else(|| "escalation inputs must be a JSON object".to_owned())?;
    for key in obj.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(format!("unknown field `{key}` in escalation inputs"));
        }
    }
    let req_bool = |name: &str| -> Result<bool, String> {
        obj.get(name)
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("missing or non-boolean required field `{name}`"))
    };
    let psis_k_hat = match obj.get("psis_k_hat") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_finite_f64(v, "psis_k_hat")?),
    };
    let tsnpe_defensive_beta = match obj.get("tsnpe_defensive_beta") {
        None | Some(Value::Null) => 0.10,
        Some(v) => parse_finite_f64(v, "tsnpe_defensive_beta")?,
    };
    let require_exact_asymptotics = match obj.get("require_exact_asymptotics") {
        None | Some(Value::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "field `require_exact_asymptotics` must be a boolean".to_owned())?,
    };
    let inputs = EscalationInputs {
        ood_rejected: req_bool("ood_rejected")?,
        psis_k_hat,
        has_explicit_likelihood: req_bool("has_explicit_likelihood")?,
        transport_frozen_before_sampling: req_bool("transport_frozen_before_sampling")?,
        target_is_heavy_tailed: req_bool("target_is_heavy_tailed")?,
        base_is_heavy_tailed: req_bool("base_is_heavy_tailed")?,
        bridge_cross_fitted: req_bool("bridge_cross_fitted")?,
        tsnpe_defensive_beta,
        require_exact_asymptotics,
    };
    let policy = decide_escalation_route(&inputs).map_err(|e| e.to_string())?;
    serde_json::to_value(&policy).map_err(|e| e.to_string())
}

/// Verify an `sbi-policy/v1` (`non_fm` or `escalation`) policy JSON descriptor offline.
///
/// Writes a structured receipt JSON (`status`, `schema`, `kind`, `errors`) to `*out_receipt_json`
/// (caller frees via [`crate::numenomics_string_free`]). Returns [`NUMENOMICS_OK`] when ACCEPTED
/// and [`NUMENOMICS_ERR_INVALID_ARG`] when REJECTED (still populating `*out_receipt_json`).
///
/// # Safety
/// - `policy_json` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `out_receipt_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_sbi_verify_policy_json(
    policy_json: *const c_char,
    out_receipt_json: *mut *mut c_char,
    out_err: *mut *mut NumenomicsError,
) -> c_int {
    clear_out_err(out_err);
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_receipt_json.is_null() {
            // SAFETY: `out_receipt_json` is non-null.
            unsafe {
                *out_receipt_json = ptr::null_mut();
            }
        }
        if policy_json.is_null() || out_receipt_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_sbi_verify_policy_json",
            );
        }
        // SAFETY: Caller guarantees `policy_json` is a valid NUL-terminated C string.
        let raw = match unsafe { CStr::from_ptr(policy_json) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                let msg = format!("policy_json is not valid UTF-8: {e}");
                let doc = json!({
                    "status": "REJECTED",
                    "schema": Value::Null,
                    "kind": Value::Null,
                    "errors": [{
                        "code": "POLICY_INVALID_JSON",
                        "message": msg,
                    }],
                });
                let _ = write_json_cstring(&doc, out_receipt_json, ptr::null_mut());
                return write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg);
            }
        };
        let (accepted, doc) = verify_policy_doc(raw);
        if accepted {
            write_json_cstring(&doc, out_receipt_json, out_err)
        } else {
            let summary = doc["errors"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|e| e["message"].as_str())
                .unwrap_or("policy rejected")
                .to_owned();
            let _ = write_json_cstring(&doc, out_receipt_json, ptr::null_mut());
            write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, summary)
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_verify_policy_json",
        )
    })
}

/// Compute a verified 3-tier `sbi-policy/v1` (`kind = "escalation"`) routing policy JSON.
///
/// Caller frees `*out_json` via [`crate::numenomics_string_free`].
///
/// # Safety
/// - `request_json` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `out_json` must be a valid non-null writable pointer.
/// - `out_err` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numenomics_sbi_escalate_json(
    request_json: *const c_char,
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
        if request_json.is_null() || out_json.is_null() {
            return write_error(
                out_err,
                NUMENOMICS_ERR_NULL_POINTER,
                "required pointer is null in numenomics_sbi_escalate_json",
            );
        }
        // SAFETY: Caller guarantees `request_json` is a valid NUL-terminated C string.
        let raw = match unsafe { CStr::from_ptr(request_json) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("request_json is not valid UTF-8: {e}"),
                );
            }
        };
        let doc: Value = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(e) => {
                return write_error(
                    out_err,
                    NUMENOMICS_ERR_INVALID_ARG,
                    format!("invalid escalation request JSON: {e}"),
                );
            }
        };
        match run_escalate_request(&doc) {
            Ok(out_doc) => write_json_cstring(&out_doc, out_json, out_err),
            Err(msg) => write_error(out_err, NUMENOMICS_ERR_INVALID_ARG, msg),
        }
    }));
    res.unwrap_or_else(|_| {
        write_error(
            out_err,
            NUMENOMICS_ERR_PANIC,
            "panic in numenomics_sbi_escalate_json",
        )
    })
}

#[cfg(test)]
#[allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::cast_ptr_alignment,
    clippy::undocumented_unsafe_blocks
)]
mod tests {
    use std::ffi::CString;

    use numenomics_engine::prism::{
        ArtifactCapability, ArtifactPayloadV1, CouplingVisitSpec, GpuArchTier, GradParityReceipt,
        GraphTopologyKind, NUMSBI_SCHEMA_V1, NamedTensorBlob, NumsbiArtifactV1, NumsbiProvenanceV1,
        ParamSupport, ParityEvidence, Prism, PrismConfig, TrainBackendKind, TrainPrecisionMode,
        TypedGraphIrArtifact,
    };

    use super::*;
    use crate::{
        numenomics_error_free, numenomics_error_message, numenomics_prism_fit_dense,
        numenomics_prism_free, numenomics_prism_log_prob_dense, numenomics_prism_sample_dense,
        numenomics_string_free,
    };

    fn synthetic_dense_data(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut train_y = Vec::with_capacity(n * 2);
        let mut train_theta = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = ((i as f64) / (n as f64) - 0.5) * 2.0;
            let th0 = t;
            let th1 = 0.5 + 0.3 * (t * 2.0).sin();
            train_theta.push(th0);
            train_theta.push(th1);
            train_y.push(th0 + 0.1 * (i % 5) as f64 - 0.2);
            train_y.push(th1 - 0.1 * (i % 3) as f64 + 0.1);
        }
        (train_y, train_theta)
    }

    fn take_cstr(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null());
        let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
        unsafe { numenomics_string_free(ptr) };
        s
    }

    fn take_err_msg(err: *mut NumenomicsError) -> String {
        assert!(!err.is_null());
        let msg = unsafe { CStr::from_ptr(numenomics_error_message(err)) }
            .to_str()
            .unwrap()
            .to_owned();
        unsafe { numenomics_error_free(err) };
        msg
    }

    #[test]
    fn ffi_numsbi_v1_roundtrip_verify_diagnose_and_reject_corrupt() {
        let (train_y, train_theta) = synthetic_dense_data(64);
        let cfg_c = CString::new(r#"{"max_epochs":2,"hidden_dim":16,"batch_size":16}"#).unwrap();
        let mut model: *mut NumenomicsPrismModel = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        let rc = unsafe {
            numenomics_prism_fit_dense(
                train_y.as_ptr(),
                64,
                2,
                train_theta.as_ptr(),
                2,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                cfg_c.as_ptr(),
                7,
                &raw mut model,
                ptr::null_mut(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc, NUMENOMICS_OK);
        assert!(out_err.is_null());
        assert!(!model.is_null());

        // Export to verified .numsbi/v1 JSON
        let art_id = CString::new("ffi-test-art").unwrap();
        let mod_id = CString::new("ffi-test-model").unwrap();
        let sim_ver = CString::new("v1.0.0").unwrap();
        let mut numsbi_ptr: *mut c_char = ptr::null_mut();
        let rc_exp = unsafe {
            numenomics_prism_to_numsbi_json(
                model,
                art_id.as_ptr(),
                mod_id.as_ptr(),
                sim_ver.as_ptr(),
                &raw mut numsbi_ptr,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_exp, NUMENOMICS_OK);
        assert!(out_err.is_null());
        let numsbi_json = take_cstr(numsbi_ptr);
        let numsbi_c = CString::new(numsbi_json.as_str()).unwrap();

        // Empty whitespace override must fail closed
        let empty_id = CString::new("   ").unwrap();
        let mut bad_ptr: *mut c_char = ptr::null_mut();
        let rc_empty = unsafe {
            numenomics_prism_to_numsbi_json(
                model,
                empty_id.as_ptr(),
                ptr::null(),
                ptr::null(),
                &raw mut bad_ptr,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_empty, NUMENOMICS_ERR_INVALID_ARG);
        assert!(bad_ptr.is_null());
        let _ = take_err_msg(out_err);
        out_err = ptr::null_mut();

        // Verify valid .numsbi/v1 JSON -> ACCEPTED receipt
        let mut receipt_ptr: *mut c_char = ptr::null_mut();
        let rc_ver = unsafe {
            numenomics_sbi_verify_json(numsbi_c.as_ptr(), &raw mut receipt_ptr, &raw mut out_err)
        };
        assert_eq!(rc_ver, NUMENOMICS_OK);
        assert!(out_err.is_null());
        let receipt: Value = serde_json::from_str(&take_cstr(receipt_ptr)).unwrap();
        assert_eq!(receipt["status"], "ACCEPTED");
        assert_eq!(receipt["payload_kind"], "Prism");
        assert_eq!(receipt["artifact_id"], "ffi-test-art");
        assert_eq!(receipt["errors"].as_array().unwrap().len(), 0);

        // Verify malformed JSON -> REJECTED receipt with NUMSBI_INVALID_JSON
        let bad_json = CString::new("{not-json").unwrap();
        receipt_ptr = ptr::null_mut();
        let rc_bad = unsafe {
            numenomics_sbi_verify_json(bad_json.as_ptr(), &raw mut receipt_ptr, &raw mut out_err)
        };
        assert_eq!(rc_bad, NUMENOMICS_ERR_INVALID_ARG);
        let _ = take_err_msg(out_err);
        out_err = ptr::null_mut();
        let bad_receipt: Value = serde_json::from_str(&take_cstr(receipt_ptr)).unwrap();
        assert_eq!(bad_receipt["status"], "REJECTED");
        assert_eq!(bad_receipt["errors"][0]["code"], "NUMSBI_INVALID_JSON");

        // Reload via numenomics_prism_from_numsbi_json and diagnose with dense obs
        let mut reloaded: *mut NumenomicsPrismModel = ptr::null_mut();
        let rc_load = unsafe {
            numenomics_prism_from_numsbi_json(
                numsbi_c.as_ptr(),
                &raw mut reloaded,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_load, NUMENOMICS_OK);
        assert!(out_err.is_null());
        assert!(!reloaded.is_null());

        let obs = [0.0_f64, 0.5_f64];
        let mut diag_ptr: *mut c_char = ptr::null_mut();
        let rc_diag = unsafe {
            numenomics_prism_diagnose_json(
                reloaded,
                obs.as_ptr(),
                2,
                &raw mut diag_ptr,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_diag, NUMENOMICS_OK);
        assert!(out_err.is_null());
        let diag: Value = serde_json::from_str(&take_cstr(diag_ptr)).unwrap();
        assert_eq!(diag["ok"], true);
        assert_eq!(diag["artifact_id"], "ffi-test-art");
        assert_eq!(diag["param_dim"], 2);
        assert!(diag["observation"]["ood_score"].is_f64());

        // Null obs with non-zero length must fail with NULL_POINTER
        diag_ptr = ptr::null_mut();
        let rc_null_obs = unsafe {
            numenomics_prism_diagnose_json(
                reloaded,
                ptr::null(),
                2,
                &raw mut diag_ptr,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_null_obs, NUMENOMICS_ERR_NULL_POINTER);
        assert!(diag_ptr.is_null());
        let _ = take_err_msg(out_err);

        unsafe {
            numenomics_prism_free(reloaded);
            numenomics_prism_free(model);
        }
    }

    #[test]
    fn ffi_enforces_graph_ir_payload_guard_and_posterior_sampler_capability() {
        // 1. Contract-valid GraphIr artifact: verify_json -> ACCEPTED, from_numsbi_json -> REJECTED
        let graph_ir = NumsbiArtifactV1 {
            provenance: NumsbiProvenanceV1 {
                schema: NUMSBI_SCHEMA_V1.to_owned(),
                artifact_id: "graph-ir-ffi".to_owned(),
                model_id: "demo-graph".to_owned(),
                simulator_version: "v1".to_owned(),
                backend: TrainBackendKind::CpuF64,
                arch: GpuArchTier::CpuOnly,
                precision: TrainPrecisionMode::IeeeF64,
                burn_ge_023: false,
                cuda_tf32_opt_out: false,
                shared_autotune_cache: false,
                capability: ArtifactCapability::NormalizedPosterior,
                support_charts_fitted_in_f64: true,
                calibration_computed_in_f64: true,
                parity_evidence: ParityEvidence::CpuNative,
                grad_receipt: GradParityReceipt {
                    driver_build_id: "cpu-f64".to_owned(),
                    op_families_checked: false,
                    full_batch_checked: false,
                    n_nonfinite: 0,
                    max_rel_err: 0.0,
                },
            },
            payload: ArtifactPayloadV1::GraphIr(TypedGraphIrArtifact {
                topology: GraphTopologyKind::GmmCouplingFlow,
                param_dim: 2,
                causal_edges: vec![],
                coupling_visits: vec![
                    CouplingVisitSpec {
                        mask: vec![false, true],
                        edges: vec![(0, 1)],
                    },
                    CouplingVisitSpec {
                        mask: vec![true, false],
                        edges: vec![(1, 0)],
                    },
                ],
                required_inversion_depth: 2,
                inversion_depth_executed: 2,
                config_json: r#"{"blocks":2}"#.to_owned(),
                tensors: vec![NamedTensorBlob {
                    name: "w0".to_owned(),
                    shape: vec![2],
                    data: vec![0.1, 0.2],
                }],
            }),
        };
        let gir_c = CString::new(serde_json::to_string(&graph_ir).unwrap()).unwrap();
        let mut receipt_ptr: *mut c_char = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        let rc_ver = unsafe {
            numenomics_sbi_verify_json(gir_c.as_ptr(), &raw mut receipt_ptr, &raw mut out_err)
        };
        assert_eq!(rc_ver, NUMENOMICS_OK);
        let receipt: Value = serde_json::from_str(&take_cstr(receipt_ptr)).unwrap();
        assert_eq!(receipt["status"], "ACCEPTED");
        assert_eq!(receipt["payload_kind"], "GraphIr");

        let mut model: *mut NumenomicsPrismModel = ptr::null_mut();
        let rc_load = unsafe {
            numenomics_prism_from_numsbi_json(gir_c.as_ptr(), &raw mut model, &raw mut out_err)
        };
        assert_eq!(rc_load, NUMENOMICS_ERR_INVALID_ARG);
        assert!(model.is_null());
        assert!(take_err_msg(out_err).contains("NUMSBI_UNSUPPORTED_PAYLOAD"));
        out_err = ptr::null_mut();

        // 2. Contract-valid PosteriorSampler Prism artifact: sample with out_log_q=NULL succeeds,
        //    sample with out_log_q!=NULL and log_prob_dense both fail closed!
        let (train_y, train_theta) = synthetic_dense_data(64);
        let cfg = PrismConfig {
            max_epochs: Some(2),
            hidden_dim: Some(16),
            batch_size: 16,
            seed: 11,
            ..PrismConfig::default()
        };
        let prism = Prism::fit_dense(&train_y, 64, 2, &train_theta, 2, None, &cfg).unwrap();
        let sampler_art = NumsbiArtifactV1 {
            provenance: NumsbiProvenanceV1 {
                schema: NUMSBI_SCHEMA_V1.to_owned(),
                artifact_id: "sampler-only-ffi".to_owned(),
                model_id: "demo-sampler".to_owned(),
                simulator_version: "v1".to_owned(),
                backend: TrainBackendKind::CpuF64,
                arch: GpuArchTier::CpuOnly,
                precision: TrainPrecisionMode::IeeeF64,
                burn_ge_023: false,
                cuda_tf32_opt_out: false,
                shared_autotune_cache: false,
                capability: ArtifactCapability::PosteriorSampler,
                support_charts_fitted_in_f64: true,
                calibration_computed_in_f64: true,
                parity_evidence: ParityEvidence::CpuNative,
                grad_receipt: GradParityReceipt {
                    driver_build_id: "cpu-f64".to_owned(),
                    op_families_checked: false,
                    full_batch_checked: false,
                    n_nonfinite: 0,
                    max_rel_err: 0.0,
                },
            },
            payload: ArtifactPayloadV1::Prism(Box::new(prism)),
        };
        let sampler_c = CString::new(serde_json::to_string(&sampler_art).unwrap()).unwrap();
        let rc_sl = unsafe {
            numenomics_prism_from_numsbi_json(sampler_c.as_ptr(), &raw mut model, &raw mut out_err)
        };
        assert_eq!(rc_sl, NUMENOMICS_OK);
        assert!(!model.is_null());

        let obs = [0.0_f64, 0.5];
        let mut draws = [0.0_f64; 8];
        let mut lqs = [0.0_f64; 4];
        // Sampling without out_log_q succeeds
        let rc_samp_ok = unsafe {
            numenomics_prism_sample_dense(
                model,
                obs.as_ptr(),
                1,
                4,
                99,
                draws.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_samp_ok, NUMENOMICS_OK);
        // Sampling with non-null out_log_q fails closed
        let rc_samp_lq = unsafe {
            numenomics_prism_sample_dense(
                model,
                obs.as_ptr(),
                1,
                4,
                99,
                draws.as_mut_ptr(),
                lqs.as_mut_ptr(),
                ptr::null_mut(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_samp_lq, NUMENOMICS_ERR_INVALID_ARG);
        assert!(take_err_msg(out_err).contains("NUMSBI_CAPABILITY_VIOLATION"));
        out_err = ptr::null_mut();

        // log_prob_dense fails closed
        let th_q = [0.0_f64, 0.5];
        let mut out_lp = [0.0_f64; 1];
        let rc_lp = unsafe {
            numenomics_prism_log_prob_dense(
                model,
                obs.as_ptr(),
                1,
                th_q.as_ptr(),
                1,
                out_lp.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_lp, NUMENOMICS_ERR_INVALID_ARG);
        assert!(take_err_msg(out_err).contains("NUMSBI_CAPABILITY_VIOLATION"));

        unsafe { numenomics_prism_free(model) };
    }

    #[test]
    fn ffi_log_prob_rejects_support_boundary_saturation() {
        let mut train_y = Vec::with_capacity(64);
        let mut train_theta = Vec::with_capacity(64);
        for i in 0..64 {
            let u = ((i as f64) + 0.5) / 64.0;
            train_theta.push(u);
            train_y.push(u + 0.02 * ((i % 3) as f64 - 1.0));
        }
        let cfg = PrismConfig {
            max_epochs: Some(2),
            hidden_dim: Some(16),
            batch_size: 16,
            seed: 5,
            ..PrismConfig::default()
        };
        let prism = Prism::fit_dense(
            &train_y,
            64,
            1,
            &train_theta,
            1,
            Some(vec![ParamSupport::Bounded { lo: 0.0, hi: 1.0 }]),
            &cfg,
        )
        .unwrap();
        let handle = Box::into_raw(Box::new(NumenomicsPrismModel {
            backend: LoadedPrismBackend::Prism(Box::new(prism)),
            capability: ArtifactCapability::NormalizedPosterior,
            provenance: None,
        }));
        let obs = [0.5_f64];
        let saturated_theta = [1e-300_f64];
        let mut out_lp = [0.0_f64; 1];
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        let rc = unsafe {
            numenomics_prism_log_prob_dense(
                handle,
                obs.as_ptr(),
                1,
                saturated_theta.as_ptr(),
                1,
                out_lp.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc, NUMENOMICS_ERR_INVALID_ARG);
        assert!(take_err_msg(out_err).contains("NUMSBI_SUPPORT_SATURATION"));
        unsafe { numenomics_prism_free(handle) };
    }

    #[test]
    fn ffi_compare_json_enforces_capability_and_suppresses_ood_bf() {
        let mut m0 = Vec::new();
        let mut m1 = Vec::new();
        for i in 0..105 {
            let jx = ((i % 7) as f64 - 3.0) * 0.1;
            let jy = (((i / 7) % 7) as f64 - 3.0) * 0.1;
            m0.push(vec![-3.0 + jx, -3.0 + jy]);
            m1.push(vec![3.0 + jx, 3.0 + jy]);
        }
        // 1. In-distribution selection
        let req_id = json!({
            "models": [
                {"name": "left", "y": m0},
                {"name": "right", "y": m1},
            ],
            "obs": [3.0, 3.0],
            "alpha_ood": 0.05,
            "seed": 19,
            "epochs": 4,
            "hidden": 16,
        });
        let req_c = CString::new(req_id.to_string()).unwrap();
        let mut out_ptr: *mut c_char = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        let rc = unsafe {
            numenomics_sbi_compare_json(req_c.as_ptr(), &raw mut out_ptr, &raw mut out_err)
        };
        assert_eq!(rc, NUMENOMICS_OK);
        assert!(out_err.is_null());
        let parsed: Value = serde_json::from_str(&take_cstr(out_ptr)).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["ood_abstained"], false);
        assert_eq!(parsed["bf_suppressed"], false);
        assert_eq!(parsed["best_model"], "right");
        assert!(parsed["log_bayes_factors"].is_array());

        // 2. Far OOD observation -> OodAbstain + bf_suppressed + log_bayes_factors == null
        let req_ood = json!({
            "models": [
                {"name": "left", "y": m0},
                {"name": "right", "y": m1},
            ],
            "obs": [500.0, -500.0],
            "alpha_ood": 0.05,
            "seed": 19,
            "epochs": 4,
            "hidden": 16,
        });
        let req_ood_c = CString::new(req_ood.to_string()).unwrap();
        out_ptr = ptr::null_mut();
        let rc_ood = unsafe {
            numenomics_sbi_compare_json(req_ood_c.as_ptr(), &raw mut out_ptr, &raw mut out_err)
        };
        assert_eq!(rc_ood, NUMENOMICS_OK);
        let parsed_ood: Value = serde_json::from_str(&take_cstr(out_ptr)).unwrap();
        assert_eq!(parsed_ood["verdict"], "OodAbstain");
        assert_eq!(parsed_ood["ood_abstained"], true);
        assert_eq!(parsed_ood["bf_suppressed"], true);
        assert!(parsed_ood["log_bayes_factors"].is_null());

        // 3. Malformed / PosteriorSampler capability fails closed
        for bad_cap in [json!("PosteriorSampler"), json!(null), json!(false)] {
            let req_bad = json!({
                "models": [
                    {"name": "left", "y": m0, "capability": bad_cap},
                    {"name": "right", "y": m1},
                ],
                "obs": [0.0, 0.0],
            });
            let req_bad_c = CString::new(req_bad.to_string()).unwrap();
            out_ptr = ptr::null_mut();
            let rc_bad = unsafe {
                numenomics_sbi_compare_json(req_bad_c.as_ptr(), &raw mut out_ptr, &raw mut out_err)
            };
            assert_eq!(rc_bad, NUMENOMICS_ERR_INVALID_ARG);
            assert!(out_ptr.is_null());
            assert!(take_err_msg(out_err).contains("NUMSBI_CAPABILITY_VIOLATION"));
            out_err = ptr::null_mut();
        }
    }

    #[test]
    fn ffi_sbi_policy_verify_and_escalate_roundtrip_and_fail_closed() {
        let mut out_ptr: *mut c_char = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();

        // 1. Escalate explicit high-khat -> escalate_mcmc_smc, then verify ACCEPTED
        let req = CString::new(
            json!({
                "ood_rejected": false,
                "psis_k_hat": 0.85,
                "has_explicit_likelihood": true,
                "transport_frozen_before_sampling": true,
                "target_is_heavy_tailed": true,
                "base_is_heavy_tailed": true,
                "bridge_cross_fitted": true,
                "tsnpe_defensive_beta": 0.15,
                "require_exact_asymptotics": false
            })
            .to_string(),
        )
        .unwrap();
        let rc = unsafe {
            numenomics_sbi_escalate_json(req.as_ptr(), &raw mut out_ptr, &raw mut out_err)
        };
        assert_eq!(rc, NUMENOMICS_OK);
        assert!(out_err.is_null());
        let pol_str = take_cstr(out_ptr);
        let pol: Value = serde_json::from_str(&pol_str).unwrap();
        assert_eq!(pol["schema"], "sbi-policy/v1");
        assert_eq!(pol["kind"], "escalation");
        assert_eq!(pol["route"], "escalate_mcmc_smc");

        let pol_c = CString::new(pol_str).unwrap();
        let mut rec_ptr: *mut c_char = ptr::null_mut();
        let rc_ver = unsafe {
            numenomics_sbi_verify_policy_json(pol_c.as_ptr(), &raw mut rec_ptr, &raw mut out_err)
        };
        assert_eq!(rc_ver, NUMENOMICS_OK);
        assert!(out_err.is_null());
        let rec: Value = serde_json::from_str(&take_cstr(rec_ptr)).unwrap();
        assert_eq!(rec["status"], "ACCEPTED");
        assert_eq!(rec["kind"], "escalation");

        // 2. Reject sampler-only non_fm claiming normalized_posterior with Lean error code
        let bad_cmf = CString::new(
            json!({
                "schema": "sbi-policy/v1",
                "kind": "non_fm",
                "method": "conditional_mean_flow",
                "claimed_capability": "normalized_posterior",
                "base_head_normalized": false,
                "psis_gate_enabled": false,
                "base_kl_nats_x100": 0,
                "max_hybrid_kl_nats_x100": 200,
                "target_is_multimodal_bayesian": false
            })
            .to_string(),
        )
        .unwrap();
        rec_ptr = ptr::null_mut();
        let rc_bad = unsafe {
            numenomics_sbi_verify_policy_json(bad_cmf.as_ptr(), &raw mut rec_ptr, &raw mut out_err)
        };
        assert_eq!(rc_bad, NUMENOMICS_ERR_INVALID_ARG);
        let _ = take_err_msg(out_err);
        out_err = ptr::null_mut();
        let bad_rec: Value = serde_json::from_str(&take_cstr(rec_ptr)).unwrap();
        assert_eq!(bad_rec["status"], "REJECTED");
        assert_eq!(bad_rec["errors"][0]["code"], "NONFM_CMF_MUST_BE_SAMPLER");

        // 3. Reject malformed JSON & unknown field in escalate
        let bad_json = CString::new("{broken").unwrap();
        rec_ptr = ptr::null_mut();
        let rc_json = unsafe {
            numenomics_sbi_verify_policy_json(bad_json.as_ptr(), &raw mut rec_ptr, &raw mut out_err)
        };
        assert_eq!(rc_json, NUMENOMICS_ERR_INVALID_ARG);
        let _ = take_err_msg(out_err);
        out_err = ptr::null_mut();
        let bad_json_rec: Value = serde_json::from_str(&take_cstr(rec_ptr)).unwrap();
        assert_eq!(bad_json_rec["errors"][0]["code"], "POLICY_INVALID_JSON");

        let bad_esc = CString::new(r#"{"ood_rejected":false,"has_explicit_likelihood":true,"transport_frozen_before_sampling":true,"target_is_heavy_tailed":false,"base_is_heavy_tailed":false,"bridge_cross_fitted":true,"extra":1}"#).unwrap();
        out_ptr = ptr::null_mut();
        let rc_esc = unsafe {
            numenomics_sbi_escalate_json(bad_esc.as_ptr(), &raw mut out_ptr, &raw mut out_err)
        };
        assert_eq!(rc_esc, NUMENOMICS_ERR_INVALID_ARG);
        assert!(out_ptr.is_null());
        assert!(take_err_msg(out_err).contains("unknown field"));

        // 4. Null pointer guards
        out_err = ptr::null_mut();
        let rc_null = unsafe {
            numenomics_sbi_verify_policy_json(ptr::null(), &raw mut rec_ptr, &raw mut out_err)
        };
        assert_eq!(rc_null, NUMENOMICS_ERR_NULL_POINTER);
        let _ = take_err_msg(out_err);
    }

    #[test]
    fn ffi_graph_ir_dense_load_sample_log_prob_diagnose_roundtrip_and_guards() {
        use numenomics_engine::prism::{
            CpuCompactMlpMember, CpuDualCouplingBlockMember, CpuDualCouplingEnsembleSnapshot,
            CpuDualCouplingMemberSnapshot, CpuLinearSnapshot, CpuLowRankBaseMember,
            CpuMobiusMember, ExportedFlowCore, ExportedStage0, IsotropicRmsScaler,
            Stage0RidgeTransport, SupportBoundSpec,
        };

        let zero_lin = |in_d: usize, out_d: usize| CpuLinearSnapshot {
            in_dim: in_d,
            out_dim: out_d,
            weight: vec![0.0; in_d * out_d],
            bias: vec![0.0; out_d],
        };
        let d = 2_usize;
        let obs_dim = 2_usize;
        let blk = CpuDualCouplingBlockMember {
            act_log_scale: vec![0.0; d],
            act_bias: vec![0.0; d],
            perm_fwd: vec![1, 0],
            perm_inv: vec![1, 0],
            d1: 1,
            d2: 1,
            net1: CpuCompactMlpMember {
                fc1: zero_lin(1 + obs_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2),
            },
            net2: CpuCompactMlpMember {
                fc1: zero_lin(1 + obs_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2),
            },
        };
        let mobius = CpuMobiusMember {
            mlp: CpuCompactMlpMember {
                fc1: zero_lin(obs_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, d),
            },
            max_ball_norm: 0.85,
        };
        let low_rank_base = CpuLowRankBaseMember {
            fc1: zero_lin(obs_dim, 4),
            out_mu: zero_lin(4, d),
            out_log_d: zero_lin(4, d),
            out_u: zero_lin(4, d),
            dim: d,
            rank: 1,
        };
        let snap = CpuDualCouplingEnsembleSnapshot {
            dim: d,
            cond_dim: obs_dim,
            stack_weights: vec![0.6, 0.4],
            members: vec![
                CpuDualCouplingMemberSnapshot {
                    blocks: vec![blk.clone()],
                    mobius: Some(mobius.clone()),
                    low_rank_base: Some(low_rank_base.clone()),
                },
                CpuDualCouplingMemberSnapshot {
                    blocks: vec![blk],
                    mobius: Some(mobius),
                    low_rank_base: Some(low_rank_base),
                },
            ],
        };
        let visits = snap.coupling_visits();
        let req_depth = visits.len();
        let blobs = snap.to_named_tensor_blobs();
        let mut chol = vec![0.0; d * d];
        for i in 0..d {
            chol[i * d + i] = 1.0;
        }
        let posterior = ExportedDensePosterior {
            param_dim: d,
            obs_dim,
            bounds: vec![
                SupportBoundSpec::Bounded { lo: 0.0, hi: 1.0 },
                SupportBoundSpec::Unbounded,
            ],
            scaler: IsotropicRmsScaler {
                mean: vec![0.0, 0.0],
                scale: vec![1.0, 1.0],
                used_isotropic: true,
                max_to_median_std_ratio: 1.0,
            },
            stage0: ExportedStage0::Ridge(Stage0RidgeTransport {
                param_dim: d,
                obs_dim,
                mean_u: vec![0.0; d],
                mean_x: vec![0.0; obs_dim],
                weight: vec![0.0; obs_dim * d],
                chol_lower: chol,
                log_det_whiten: 0.0,
                selected_ridge: None,
            }),
            flow: ExportedFlowCore::DualCouplingEnsemble(snap),
        };
        let cfg_json = serde_json::to_string(&posterior).unwrap();

        let make_art = |cap: ArtifactCapability| NumsbiArtifactV1 {
            provenance: NumsbiProvenanceV1 {
                schema: NUMSBI_SCHEMA_V1.to_owned(),
                artifact_id: "gpu-graph-ir-ffi".to_owned(),
                model_id: "demo-2d-dual".to_owned(),
                simulator_version: "v1".to_owned(),
                backend: TrainBackendKind::BurnWgpuVulkan,
                arch: GpuArchTier::NvidiaSm120Blackwell,
                precision: TrainPrecisionMode::NativeF32,
                burn_ge_023: false,
                cuda_tf32_opt_out: false,
                shared_autotune_cache: false,
                capability: cap,
                support_charts_fitted_in_f64: true,
                calibration_computed_in_f64: true,
                parity_evidence: match cap {
                    ArtifactCapability::NormalizedPosterior => ParityEvidence::LogDensity {
                        n_probe: 64,
                        n_nonfinite: 0,
                        median_nats: 1e-4,
                        p90_nats: 2e-4,
                        max_nats: 4e-4,
                        cpu32_median_nats: 1e-4,
                        cpu32_p90_nats: 2e-4,
                    },
                    ArtifactCapability::PosteriorSampler => ParityEvidence::SampleMap {
                        n_probe: 64,
                        n_nonfinite: 0,
                        max_scaled_diff: 1e-3,
                    },
                },
                grad_receipt: GradParityReceipt {
                    driver_build_id: "burn-0.22.1-wgpu".to_owned(),
                    op_families_checked: true,
                    full_batch_checked: true,
                    n_nonfinite: 0,
                    max_rel_err: 1e-4,
                },
            },
            payload: ArtifactPayloadV1::GraphIr(TypedGraphIrArtifact {
                topology: GraphTopologyKind::GmmCouplingFlow,
                param_dim: d,
                causal_edges: Vec::new(),
                coupling_visits: visits.clone(),
                required_inversion_depth: req_depth,
                inversion_depth_executed: req_depth,
                config_json: cfg_json.clone(),
                tensors: blobs.clone(),
            }),
        };

        // 1. Load NormalizedPosterior GraphIr -> sample, log_prob, diagnose, to_numsbi_json
        let norm_c = CString::new(
            serde_json::to_string(&make_art(ArtifactCapability::NormalizedPosterior)).unwrap(),
        )
        .unwrap();
        let mut model: *mut NumenomicsPrismModel = ptr::null_mut();
        let mut out_err: *mut NumenomicsError = ptr::null_mut();
        let rc_load = unsafe {
            numenomics_prism_from_numsbi_json(norm_c.as_ptr(), &raw mut model, &raw mut out_err)
        };
        assert_eq!(rc_load, NUMENOMICS_OK);
        assert!(!model.is_null());

        let obs = [0.2_f64, -0.3_f64];
        let mut draws = vec![0.0_f64; 16 * d];
        let mut log_qs = vec![0.0_f64; 16];
        let mut ood = [0.0_f64; 1];
        let rc_samp = unsafe {
            numenomics_prism_sample_dense(
                model,
                obs.as_ptr(),
                1,
                16,
                7,
                draws.as_mut_ptr(),
                log_qs.as_mut_ptr(),
                ood.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_samp, NUMENOMICS_OK);
        assert!(ood[0].is_nan());
        for i in 0..16 {
            assert!(draws[i * d] > 0.0 && draws[i * d] < 1.0);
            assert!(log_qs[i].is_finite());
        }

        // log_prob: interior finite, out-of-support -inf
        let query_th = [0.5_f64, 0.1, -0.2, 0.1];
        let mut out_lp = [0.0_f64; 2];
        let rc_lp = unsafe {
            numenomics_prism_log_prob_dense(
                model,
                obs.as_ptr(),
                1,
                query_th.as_ptr(),
                2,
                out_lp.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_lp, NUMENOMICS_OK);
        assert!(out_lp[0].is_finite());
        assert_eq!(out_lp[1], f64::NEG_INFINITY);

        // Support saturation fails closed with NUMENOMICS_ERR_INVALID_ARG
        let sat_th = [1e-300_f64, 0.0];
        let mut out_sat = [0.0_f64; 1];
        let rc_sat = unsafe {
            numenomics_prism_log_prob_dense(
                model,
                obs.as_ptr(),
                1,
                sat_th.as_ptr(),
                1,
                out_sat.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_sat, NUMENOMICS_ERR_INVALID_ARG);
        assert!(take_err_msg(out_err).contains("NUMSBI_SUPPORT_SATURATION"));
        out_err = ptr::null_mut();

        // Diagnose with obs returns DenseVector(2), flow_kind, stage0_log_det_whiten
        let mut diag_ptr: *mut c_char = ptr::null_mut();
        let rc_diag = unsafe {
            numenomics_prism_diagnose_json(
                model,
                obs.as_ptr(),
                obs.len(),
                &raw mut diag_ptr,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_diag, NUMENOMICS_OK);
        let diag: Value = serde_json::from_str(&take_cstr(diag_ptr)).unwrap();
        assert_eq!(diag["payload_kind"], "GraphIr");
        assert_eq!(diag["observation_schema"], "DenseVector(2)");
        assert_eq!(diag["flow_kind"], "DualCouplingEnsemble");
        assert!(diag["observation"]["stage0_log_det_whiten"].is_f64());

        // Round-trip export via to_numsbi_json preserves GraphIr payload and verifies ACCEPTED
        let mut rt_ptr: *mut c_char = ptr::null_mut();
        let rc_rt = unsafe {
            numenomics_prism_to_numsbi_json(
                model,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &raw mut rt_ptr,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_rt, NUMENOMICS_OK);
        let rt_c = CString::new(take_cstr(rt_ptr)).unwrap();
        let mut rec_ptr: *mut c_char = ptr::null_mut();
        let rc_ver = unsafe {
            numenomics_sbi_verify_json(rt_c.as_ptr(), &raw mut rec_ptr, &raw mut out_err)
        };
        assert_eq!(rc_ver, NUMENOMICS_OK);
        let rec: Value = serde_json::from_str(&take_cstr(rec_ptr)).unwrap();
        assert_eq!(rec["status"], "ACCEPTED");
        assert_eq!(rec["payload_kind"], "GraphIr");
        unsafe { numenomics_prism_free(model) };

        // 2. PosteriorSampler GraphIr: sample(out_log_q=NULL) succeeds, log_prob & non-null log_q fail closed
        let samp_c = CString::new(
            serde_json::to_string(&make_art(ArtifactCapability::PosteriorSampler)).unwrap(),
        )
        .unwrap();
        let mut smodel: *mut NumenomicsPrismModel = ptr::null_mut();
        let rc_sampler_load = unsafe {
            numenomics_prism_from_numsbi_json(samp_c.as_ptr(), &raw mut smodel, &raw mut out_err)
        };
        assert_eq!(rc_sampler_load, NUMENOMICS_OK);
        let rc_ok = unsafe {
            numenomics_prism_sample_dense(
                smodel,
                obs.as_ptr(),
                1,
                4,
                3,
                draws.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_ok, NUMENOMICS_OK);
        let rc_bad_lq = unsafe {
            numenomics_prism_sample_dense(
                smodel,
                obs.as_ptr(),
                1,
                4,
                3,
                draws.as_mut_ptr(),
                log_qs.as_mut_ptr(),
                ptr::null_mut(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_bad_lq, NUMENOMICS_ERR_INVALID_ARG);
        assert!(take_err_msg(out_err).contains("NUMSBI_CAPABILITY_VIOLATION"));
        out_err = ptr::null_mut();
        let rc_bad_log_prob = unsafe {
            numenomics_prism_log_prob_dense(
                smodel,
                obs.as_ptr(),
                1,
                query_th.as_ptr(),
                1,
                out_lp.as_mut_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc_bad_log_prob, NUMENOMICS_ERR_INVALID_ARG);
        assert!(take_err_msg(out_err).contains("NUMSBI_CAPABILITY_VIOLATION"));
        unsafe { numenomics_prism_free(smodel) };
    }
}
