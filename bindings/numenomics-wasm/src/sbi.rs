//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for Simulation-Based Inference
//! (`numenomics-wasm::sbi`) backed directly by [`numenomics_sbi::prism`] and canonical
//! `.numsbi/v1` artifacts.
//!
//! Zero `unsafe`, zero Rayon/OS threads, zero `std::time::Instant`, and zero GPU training
//! dependencies so the entire module compiles cleanly for `wasm32-unknown-unknown`.

#![forbid(unsafe_code)]
#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::{
    ArtifactCapability, ArtifactPayloadV1, EscalationInputs, ExportedDensePosterior, GpuArchTier,
    GradParityReceipt, ModelComparisonConfig, ModelComparisonVerdict, NUMSBI_SCHEMA_V1,
    NumsbiArtifactV1, NumsbiProvenanceV1, ObservationSchema, ParamSupport, ParityEvidence, Prism,
    PrismArtifact, PrismConfig, PrismModelComparison, SbiEscalationPolicyV1, SbiNonFmPolicyV1,
    TrainBackendKind, TrainPrecisionMode, TypedGraphIrArtifact, decide_escalation_route,
    prior_shift_resample_from_log_ratios, verify_escalation_policy, verify_non_fm_policy,
};
use serde_json::{Value, json};
use wasm_bindgen::prelude::*;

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

fn parse_finite_f64(val: &Value, ctx: &str) -> Result<f64, String> {
    let x = val
        .as_f64()
        .ok_or_else(|| format!("expected finite number at {ctx}"))?;
    if !x.is_finite() {
        return Err(format!("non-finite number at {ctx}"));
    }
    Ok(x)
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

fn parse_supports(val: &Value, d_theta: usize) -> Result<Vec<ParamSupport>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "`supports` must be a JSON array".to_owned())?;
    if arr.len() != d_theta {
        return Err(format!(
            "`supports` length {} does not match theta dim {d_theta}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(d_theta);
    for (j, item) in arr.iter().enumerate() {
        let sup = if let Some(s) = item.as_str() {
            if s.eq_ignore_ascii_case("unbounded") {
                ParamSupport::Unbounded
            } else {
                return Err(format!("unknown support tag `{s}` at supports[{j}]"));
            }
        } else if let Some(obj) = item.as_object() {
            let has_b = obj.contains_key("bounded");
            let has_l = obj.contains_key("lower");
            let has_u = obj.contains_key("upper");
            let known = usize::from(has_b) + usize::from(has_l) + usize::from(has_u);
            if known != obj.len() || known == 0 || (has_b && (has_l || has_u)) {
                return Err(format!(
                    "invalid or ambiguous support object at supports[{j}]"
                ));
            }
            if let Some(b) = obj.get("bounded") {
                let pair = b
                    .as_array()
                    .filter(|p| p.len() == 2)
                    .ok_or_else(|| format!("`supports[{j}].bounded` must be [lo, hi]"))?;
                ParamSupport::Bounded {
                    lo: parse_finite_f64(&pair[0], &format!("supports[{j}].bounded[0]"))?,
                    hi: parse_finite_f64(&pair[1], &format!("supports[{j}].bounded[1]"))?,
                }
            } else if let (Some(lo), Some(hi)) = (obj.get("lower"), obj.get("upper")) {
                ParamSupport::Bounded {
                    lo: parse_finite_f64(lo, &format!("supports[{j}].lower"))?,
                    hi: parse_finite_f64(hi, &format!("supports[{j}].upper"))?,
                }
            } else if let Some(lo) = obj.get("lower") {
                ParamSupport::LowerBounded {
                    lo: parse_finite_f64(lo, &format!("supports[{j}].lower"))?,
                }
            } else if let Some(hi) = obj.get("upper") {
                ParamSupport::UpperBounded {
                    hi: parse_finite_f64(hi, &format!("supports[{j}].upper"))?,
                }
            } else {
                unreachable!()
            }
        } else {
            return Err(format!("invalid support entry at supports[{j}]"));
        };
        sup.validate()
            .map_err(|e| format!("invalid support at supports[{j}]: {e}"))?;
        out.push(sup);
    }
    Ok(out)
}

enum LoadedPosterior {
    Prism(Box<PrismArtifact>),
    GraphIr {
        ir: TypedGraphIrArtifact,
        posterior: Box<ExportedDensePosterior>,
    },
}

fn load_verified_posterior(
    artifact_json: &str,
) -> Result<(NumsbiProvenanceV1, LoadedPosterior), String> {
    let envelope: NumsbiArtifactV1 =
        serde_json::from_str(artifact_json).map_err(|e| format!("NUMSBI_INVALID_JSON: {e}"))?;
    envelope.verify_contract().map_err(|e| e.to_string())?;
    let prov = envelope.provenance;
    match envelope.payload {
        ArtifactPayloadV1::Prism(prism) => Ok((prov, LoadedPosterior::Prism(prism))),
        ArtifactPayloadV1::GraphIr(ir) => {
            let posterior: ExportedDensePosterior =
                serde_json::from_str(&ir.config_json).map_err(|e| {
                    format!(
                        "NUMSBI_UNSUPPORTED_PAYLOAD: failed to decode dense GraphIr snapshot from config_json: {e}"
                    )
                })?;
            if posterior.param_dim != ir.param_dim {
                return Err(format!(
                    "NUMSBI_UNSUPPORTED_PAYLOAD: GraphIr config param_dim {} does not match header param_dim {}",
                    posterior.param_dim, ir.param_dim
                ));
            }
            posterior
                .validate()
                .map_err(|e| format!("invalid GraphIr posterior snapshot: {e}"))?;
            Ok((
                prov,
                LoadedPosterior::GraphIr {
                    ir,
                    posterior: Box::new(posterior),
                },
            ))
        }
    }
}

fn parse_obs_dense(val: &Value, expected_dim: usize) -> Result<Vec<f64>, String> {
    let inner = val.get("y").unwrap_or(val);
    let arr = inner
        .as_array()
        .ok_or_else(|| "expected JSON array for dense observation".to_owned())?;
    if arr.len() != expected_dim {
        return Err(format!(
            "observation length {} does not match DenseVector dim {expected_dim}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_dim);
    for (j, cell) in arr.iter().enumerate() {
        out.push(parse_finite_f64(cell, &format!("obs[{j}]"))?);
    }
    Ok(out)
}

/// Pure-Rust implementation of `.numsbi/v1` offline verification (always emits structured JSON).
#[must_use]
pub fn sbi_verify_inner(artifact_json: &str) -> String {
    let artifact: NumsbiArtifactV1 = match serde_json::from_str(artifact_json) {
        Ok(a) => a,
        Err(e) => {
            let doc = json!({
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
                    "code": "NUMSBI_INVALID_JSON",
                    "message": format!("invalid `.numsbi/v1` JSON: {e}"),
                }],
            });
            return doc.to_string();
        }
    };
    let p = &artifact.provenance;
    let payload_kind = payload_kind_label(&artifact.payload);
    let doc = match artifact.verify_contract() {
        Ok(()) => json!({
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
        }),
        Err(err) => {
            let (code, message) = split_error_code(&err);
            json!({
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
            })
        }
    };
    doc.to_string()
}

/// Pure-Rust implementation of dense Prism fitting exporting a contract-verified `.numsbi/v1` JSON.
///
/// # Errors
/// Returns an error string on invalid inputs, non-finite data, or Prism fit failure.
pub fn sbi_fit_inner(request_json: &str) -> Result<String, String> {
    let doc: Value =
        serde_json::from_str(request_json).map_err(|e| format!("invalid fit request JSON: {e}"))?;
    let th_val = doc
        .get("theta")
        .ok_or_else(|| "fit request missing `theta`".to_owned())?;
    let y_val = doc
        .get("y")
        .ok_or_else(|| "fit request missing `y`".to_owned())?;
    let (flat_th, n_th, d_theta) = parse_matrix_2d(th_val, "theta")?;
    let (flat_y, n_y, d_y) = parse_matrix_2d(y_val, "y")?;
    if n_th != n_y {
        return Err(format!("row count mismatch: theta={n_th} vs y={n_y}"));
    }
    let supports = if let Some(sv) = doc.get("supports") {
        Some(parse_supports(sv, d_theta)?)
    } else {
        None
    };
    let seed = doc.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let mut cfg = PrismConfig {
        seed,
        ..PrismConfig::default()
    };
    if let Some(ep) = doc.get("epochs") {
        let v = ep
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&u| u >= 1)
            .ok_or_else(|| "`epochs` must be >= 1".to_owned())?;
        cfg.max_epochs = Some(v);
    }
    if let Some(hd) = doc.get("hidden") {
        let v = hd
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&u| u >= 1)
            .ok_or_else(|| "`hidden` must be >= 1".to_owned())?;
        cfg.hidden_dim = Some(v);
    }
    if let Some(bs) = doc.get("batch_size") {
        let v = bs
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&u| u >= 1)
            .ok_or_else(|| "`batch_size` must be >= 1".to_owned())?;
        cfg.batch_size = v;
    }

    let prism = Prism::fit_dense(&flat_y, n_y, d_y, &flat_th, d_theta, supports, &cfg)
        .map_err(|e| e.to_string())?;
    let artifact_id = doc
        .get("artifact_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("prism-wasm")
        .to_owned();
    let model_id = doc
        .get("model_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("prism-model")
        .to_owned();
    let simulator_version = doc
        .get("simulator_version")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("external")
        .to_owned();

    let envelope = NumsbiArtifactV1 {
        provenance: NumsbiProvenanceV1 {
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
        payload: ArtifactPayloadV1::Prism(Box::new(prism)),
    };
    envelope.verify_contract().map_err(|e| e.to_string())?;
    serde_json::to_string(&envelope).map_err(|e| e.to_string())
}

/// Pure-Rust implementation of posterior sampling from a verified `.numsbi/v1` artifact.
///
/// # Errors
/// Returns an error string on contract failure, unsupported payload, or invalid observation.
pub fn sbi_sample_inner(
    artifact_json: &str,
    obs_json: &str,
    draws: usize,
    seed: u64,
) -> Result<String, String> {
    if draws == 0 {
        return Err("`draws` must be >= 1".to_owned());
    }
    let (prov, loaded) = load_verified_posterior(artifact_json)?;
    let obs_val: Value =
        serde_json::from_str(obs_json).map_err(|e| format!("invalid obs JSON: {e}"))?;
    let out = match loaded {
        LoadedPosterior::Prism(prism) => {
            let ObservationSchema::DenseVector { dim } = *prism.schema() else {
                return Err("WASM dense sample requires a DenseVector Prism artifact".to_owned());
            };
            let obs = parse_obs_dense(&obs_val, dim)?;
            let cond = prism.condition_dense(&obs).map_err(|e| e.to_string())?;
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0x5741_534D, 0);
            let (samples, log_qs) = cond.sample(draws, &mut rng).map_err(|e| e.to_string())?;
            let opt_lqs =
                (prov.capability == ArtifactCapability::NormalizedPosterior).then_some(log_qs);
            json!({
                "ok": true,
                "payload_kind": "Prism",
                "capability": prov.capability,
                "n_draws": samples.len(),
                "param_dim": prism.dim(),
                "ood_score": json_ext_f64(cond.ood_score()),
                "is_ood": cond.is_ood(),
                "draws": samples,
                "log_qs": opt_lqs,
            })
        }
        LoadedPosterior::GraphIr { posterior, .. } => {
            let obs = parse_obs_dense(&obs_val, posterior.obs_dim)?;
            let compute_lq = prov.capability == ArtifactCapability::NormalizedPosterior;
            let (flat_samples, lqs) = posterior
                .sample_dense_batch_f64(&obs, 1, draws, seed, compute_lq)
                .map_err(|e| e.to_string())?;
            let d = posterior.param_dim;
            let samples: Vec<Vec<f64>> =
                flat_samples.chunks_exact(d).map(<[f64]>::to_vec).collect();
            let opt_lqs = compute_lq.then_some(lqs);
            json!({
                "ok": true,
                "payload_kind": "GraphIr",
                "capability": prov.capability,
                "n_draws": samples.len(),
                "param_dim": d,
                "ood_score": Value::Null,
                "is_ood": Value::Null,
                "draws": samples,
                "log_qs": opt_lqs,
            })
        }
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

/// Pure-Rust implementation of normalized `log q(theta | y)` (fails closed on `PosteriorSampler`
/// and on any support-boundary saturation in the batch).
///
/// If any query point triggers `NUMSBI_SUPPORT_SATURATION`, the entire batch returns an error
/// (`saturation_count` in successful responses is therefore always `0`, kept for schema parity
/// with the CLI/Python `log-prob` output).
///
/// # Errors
/// Returns an error string on capability violation, support saturation, or invalid inputs.
pub fn sbi_log_prob_inner(
    artifact_json: &str,
    obs_json: &str,
    theta_json: &str,
) -> Result<String, String> {
    let (prov, loaded) = load_verified_posterior(artifact_json)?;
    if prov.capability != ArtifactCapability::NormalizedPosterior {
        return Err(
            "NUMSBI_CAPABILITY_VIOLATION: artifact capability is PosteriorSampler; log_prob requires NormalizedPosterior"
                .to_owned(),
        );
    }
    let obs_val: Value =
        serde_json::from_str(obs_json).map_err(|e| format!("invalid obs JSON: {e}"))?;
    let th_val: Value =
        serde_json::from_str(theta_json).map_err(|e| format!("invalid theta JSON: {e}"))?;
    let inner = th_val.get("theta").unwrap_or(&th_val);
    let d = match &loaded {
        LoadedPosterior::Prism(prism) => prism.dim(),
        LoadedPosterior::GraphIr { posterior, .. } => posterior.param_dim,
    };
    let (flat_th, n_q) = if inner
        .as_array()
        .and_then(|a| a.first())
        .is_some_and(Value::is_array)
    {
        let (f, n, c) = parse_matrix_2d(inner, "theta")?;
        if c != d {
            return Err(format!("query theta width {c} != artifact dim {d}"));
        }
        (f, n)
    } else {
        let arr = inner
            .as_array()
            .ok_or_else(|| "expected JSON array for `theta`".to_owned())?;
        if arr.len() != d {
            return Err(format!(
                "query theta length {} != artifact dim {d}",
                arr.len()
            ));
        }
        let mut f = Vec::with_capacity(d);
        for (j, cell) in arr.iter().enumerate() {
            f.push(parse_finite_f64(cell, &format!("theta[{j}]"))?);
        }
        (f, 1)
    };

    let out = match loaded {
        LoadedPosterior::Prism(prism) => {
            let ObservationSchema::DenseVector { dim } = *prism.schema() else {
                return Err("WASM dense log_prob requires a DenseVector Prism artifact".to_owned());
            };
            let obs = parse_obs_dense(&obs_val, dim)?;
            let cond = prism.condition_dense(&obs).map_err(|e| e.to_string())?;
            let mut u_tmp = vec![0.0_f64; d];
            let mut saturation_count = 0_usize;
            let mut out_of_support_count = 0_usize;
            for i in 0..n_q {
                let th = &flat_th[i * d..(i + 1) * d];
                if prism.support().is_in_strict_support(th) {
                    let (lj, sat) = prism
                        .support()
                        .theta_to_u_checked(th, &mut u_tmp)
                        .map_err(|e| e.to_string())?;
                    if sat || !lj.is_finite() {
                        saturation_count += 1;
                    }
                } else {
                    out_of_support_count += 1;
                }
            }
            if saturation_count > 0 {
                return Err(format!(
                    "NUMSBI_SUPPORT_SATURATION: {saturation_count}/{n_q} in-support query point(s) saturated the parameter support chart boundary"
                ));
            }
            let lps = cond
                .log_prob_batch(&flat_th, n_q)
                .map_err(|e| e.to_string())?;
            let mut in_hpd = Vec::with_capacity(n_q);
            for (i, &lp) in lps.iter().enumerate() {
                let th = &flat_th[i * d..(i + 1) * d];
                if !prism.support().is_in_strict_support(th) || !lp.is_finite() {
                    in_hpd.push(false);
                } else {
                    in_hpd.push(cond.in_conformal_hpd_set(th).map_err(|e| e.to_string())?);
                }
            }
            json!({
                "ok": true,
                "payload_kind": "Prism",
                "capability": "NormalizedPosterior",
                "n_queries": n_q,
                "saturation_count": 0,
                "out_of_support_count": out_of_support_count,
                "log_probs": lps.iter().map(|&v| json_ext_f64(v)).collect::<Vec<_>>(),
                "in_conformal_hpd": in_hpd,
                "ood_score": json_ext_f64(cond.ood_score()),
                "is_ood": cond.is_ood(),
            })
        }
        LoadedPosterior::GraphIr { posterior, .. } => {
            let obs = parse_obs_dense(&obs_val, posterior.obs_dim)?;
            let (lps, out_of_support_count) = posterior
                .log_prob_dense_batch_f64(&obs, 1, &flat_th, n_q)
                .map_err(|e| e.to_string())?;
            json!({
                "ok": true,
                "payload_kind": "GraphIr",
                "capability": "NormalizedPosterior",
                "n_queries": n_q,
                "saturation_count": 0,
                "out_of_support_count": out_of_support_count,
                "log_probs": lps.iter().map(|&v| json_ext_f64(v)).collect::<Vec<_>>(),
                "in_conformal_hpd": Value::Null,
                "ood_score": Value::Null,
                "is_ood": Value::Null,
            })
        }
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

/// Pure-Rust implementation of zero-retrain HZ-PSIS prior-shift resampling (fails closed on
/// `PosteriorSampler`).
///
/// # Errors
/// Returns an error string on capability violation or invalid candidate/log-ratio arrays.
pub fn sbi_prior_shift_inner(
    artifact_json: &str,
    obs_json: &str,
    candidates_json: &str,
    log_ratios_json: &str,
    draws: usize,
    seed: u64,
) -> Result<String, String> {
    if draws == 0 {
        return Err("`draws` must be >= 1".to_owned());
    }
    let (prov, loaded) = load_verified_posterior(artifact_json)?;
    if prov.capability != ArtifactCapability::NormalizedPosterior {
        return Err(
            "NUMSBI_CAPABILITY_VIOLATION: prior_shift requires NormalizedPosterior".to_owned(),
        );
    }
    let obs_val: Value =
        serde_json::from_str(obs_json).map_err(|e| format!("invalid obs JSON: {e}"))?;
    let (d, payload_kind, ood_score_val, is_ood_val) = match loaded {
        LoadedPosterior::Prism(prism) => {
            let ObservationSchema::DenseVector { dim } = *prism.schema() else {
                return Err("WASM prior_shift requires a DenseVector Prism artifact".to_owned());
            };
            let obs = parse_obs_dense(&obs_val, dim)?;
            let cond = prism.condition_dense(&obs).map_err(|e| e.to_string())?;
            (
                prism.dim(),
                "Prism",
                json_ext_f64(cond.ood_score()),
                json!(cond.is_ood()),
            )
        }
        LoadedPosterior::GraphIr { posterior, .. } => {
            let obs = parse_obs_dense(&obs_val, posterior.obs_dim)?;
            let x = posterior.scaler.transform_row(&obs);
            posterior
                .stage0
                .log_det_whiten_for_obs(&x)
                .map_err(|e| e.to_string())?;
            (posterior.param_dim, "GraphIr", Value::Null, Value::Null)
        }
    };

    let cand_val: Value = serde_json::from_str(candidates_json)
        .map_err(|e| format!("invalid candidates JSON: {e}"))?;
    let (flat_c, n_c, d_c) = parse_matrix_2d(&cand_val, "candidates")?;
    if d_c != d {
        return Err(format!("candidate width {d_c} != artifact dim {d}"));
    }
    let lr_val: Value = serde_json::from_str(log_ratios_json)
        .map_err(|e| format!("invalid log_ratios JSON: {e}"))?;
    let lr_arr = lr_val
        .as_array()
        .ok_or_else(|| "`log_ratios` must be a JSON array".to_owned())?;
    if lr_arr.len() != n_c {
        return Err(format!(
            "log_ratios len {} != n_candidates {n_c}",
            lr_arr.len()
        ));
    }
    let mut lrs = Vec::with_capacity(n_c);
    for (idx, v) in lr_arr.iter().enumerate() {
        if let Some(s) = v.as_str()
            && (s == "-inf" || s == "-Infinity")
        {
            lrs.push(f64::NEG_INFINITY);
        } else {
            lrs.push(parse_finite_f64(v, &format!("log_ratios[{idx}]"))?);
        }
    }
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0x5750_5301, 0);
    let shifted = prior_shift_resample_from_log_ratios(&flat_c, &lrs, n_c, d, draws, &mut rng)
        .map_err(|e| e.to_string())?;
    let log10_s = (n_c as f64).log10();
    let k_thresh = if log10_s > 0.0 {
        (1.0 - 1.0 / log10_s).min(0.7)
    } else {
        0.0
    };
    let escalate_or_retrain = match shifted.psis_k_hat {
        Some(k) if k.is_finite() => k > k_thresh,
        _ => true,
    };
    let out = json!({
        "ok": true,
        "payload_kind": payload_kind,
        "method_tier": "weighted_is_with_diagnostics",
        "n_candidates": n_c,
        "n_draws": shifted.draws.len(),
        "ess": json_ext_f64(shifted.ess),
        "psis_k_hat": shifted.psis_k_hat.map(json_ext_f64),
        "k_hat_threshold": k_thresh,
        "escalate_or_retrain": escalate_or_retrain,
        "ood_score": ood_score_val,
        "is_ood": is_ood_val,
        "draws": shifted.draws,
    });
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

/// Pure-Rust implementation of diagnostics JSON for a verified `.numsbi/v1` artifact.
///
/// # Errors
/// Returns an error string on contract failure or invalid observation.
pub fn sbi_diagnose_inner(artifact_json: &str, obs_json: Option<&str>) -> Result<String, String> {
    let (p, loaded) = load_verified_posterior(artifact_json)?;
    let doc = match loaded {
        LoadedPosterior::Prism(prism) => {
            let obs_ood = if let Some(raw_obs) = obs_json {
                let ObservationSchema::DenseVector { dim } = *prism.schema() else {
                    return Err(
                        "WASM dense diagnose with obs requires a DenseVector Prism artifact"
                            .to_owned(),
                    );
                };
                let obs_val: Value =
                    serde_json::from_str(raw_obs).map_err(|e| format!("invalid obs JSON: {e}"))?;
                let obs = parse_obs_dense(&obs_val, dim)?;
                let cond = prism.condition_dense(&obs).map_err(|e| e.to_string())?;
                Some((cond.ood_score(), cond.is_ood()))
            } else {
                None
            };
            let s = prism.summary();
            let cal = &s.calibration;
            json!({
                "ok": true,
                "payload_kind": "Prism",
                "schema": p.schema,
                "artifact_id": p.artifact_id,
                "model_id": p.model_id,
                "capability": p.capability,
                "backend": p.backend,
                "arch": p.arch,
                "precision": p.precision,
                "param_dim": s.d_theta,
                "summary_dim": s.summary_dim,
                "n_total": s.n_total,
                "n_train": s.n_train,
                "n_selection": s.n_selection,
                "n_calibration": s.n_calibration,
                "active_members": s.active_members,
                "member_weights": s.member_weights.iter().map(|&w| json_ext_f64(w)).collect::<Vec<_>>(),
                "stacked_selection_nll": json_ext_f64(s.stacked_selection_nll),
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
        LoadedPosterior::GraphIr { ir, posterior } => {
            let stage0_ld = if let Some(raw_obs) = obs_json {
                let obs_val: Value =
                    serde_json::from_str(raw_obs).map_err(|e| format!("invalid obs JSON: {e}"))?;
                let obs = parse_obs_dense(&obs_val, posterior.obs_dim)?;
                let x = posterior.scaler.transform_row(&obs);
                Some(
                    posterior
                        .stage0
                        .log_det_whiten_for_obs(&x)
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            json!({
                "ok": true,
                "payload_kind": "GraphIr",
                "schema": p.schema,
                "artifact_id": p.artifact_id,
                "model_id": p.model_id,
                "capability": p.capability,
                "backend": p.backend,
                "arch": p.arch,
                "precision": p.precision,
                "topology": ir.topology,
                "flow_kind": posterior.flow_kind_label(),
                "param_dim": posterior.param_dim,
                "obs_dim": posterior.obs_dim,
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
    serde_json::to_string(&doc).map_err(|e| e.to_string())
}

/// Pure-Rust implementation of calibrated multi-model comparison with conformal OOD abstention.
///
/// # Errors
/// Returns an error string on capability violation (`NUMSBI_CAPABILITY_VIOLATION`) or invalid inputs.
pub fn sbi_compare_inner(request_json: &str) -> Result<String, String> {
    let doc: Value = serde_json::from_str(request_json)
        .map_err(|e| format!("invalid compare request JSON: {e}"))?;
    let models_arr = doc
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| "compare request missing `models` array".to_owned())?;
    if models_arr.len() < 2 {
        return Err("compare requires at least 2 candidate models".to_owned());
    }
    let obs_val = doc
        .get("obs")
        .ok_or_else(|| "compare request missing `obs`".to_owned())?;

    let mut model_names = Vec::with_capacity(models_arr.len());
    let mut all_ys = Vec::new();
    let mut labels = Vec::new();
    let mut d_y: Option<usize> = None;
    for (k, m) in models_arr.iter().enumerate() {
        if let Some(cap_val) = m.get("capability") {
            let Some(cap) = cap_val.as_str() else {
                return Err(format!(
                    "NUMSBI_CAPABILITY_VIOLATION: candidate model {k} has non-string capability"
                ));
            };
            if cap != "NormalizedPosterior" {
                return Err(format!(
                    "NUMSBI_CAPABILITY_VIOLATION: candidate model {k} declares `{cap}`; model comparison requires NormalizedPosterior"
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
        let y_v = m
            .get("y")
            .ok_or_else(|| format!("models[{k}] missing `y`"))?;
        let (flat, n_k, cols) = parse_matrix_2d(y_v, &format!("models[{k}].y"))?;
        match d_y {
            Some(d) if d != cols => return Err(format!("models[{k}].y width {cols} != {d}")),
            None => d_y = Some(cols),
            _ => {}
        }
        all_ys.extend_from_slice(&flat);
        labels.resize(labels.len() + n_k, k);
    }

    let alpha_ood = if let Some(v) = doc.get("alpha_ood") {
        parse_finite_f64(v, "alpha_ood")?
    } else {
        0.05
    };
    if !(0.0..1.0).contains(&alpha_ood) {
        return Err(format!("`alpha_ood` must lie in [0, 1), got {alpha_ood}"));
    }
    let seed = doc.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let mut cfg = ModelComparisonConfig {
        alpha_ood,
        seed,
        ..ModelComparisonConfig::default()
    };
    if let Some(ep) = doc.get("epochs").and_then(Value::as_u64) {
        let v = usize::try_from(ep).map_err(|_| "`epochs` overflow".to_owned())?;
        if v == 0 {
            return Err("`epochs` must be >= 1".to_owned());
        }
        cfg.max_epochs = v;
    }
    if let Some(hd) = doc.get("hidden").and_then(Value::as_u64) {
        let v = usize::try_from(hd).map_err(|_| "`hidden` overflow".to_owned())?;
        if v == 0 {
            return Err("`hidden` must be >= 1".to_owned());
        }
        cfg.hidden_dim = v;
    }

    let dim = d_y.ok_or_else(|| "empty comparison models".to_owned())?;
    let cmp = PrismModelComparison::fit_dense(&all_ys, dim, &labels, models_arr.len(), &cfg)
        .map_err(|e| e.to_string())?;
    let obs_y = parse_obs_dense(obs_val, dim)?;
    let pred = cmp.evaluate_dense(&obs_y).map_err(|e| e.to_string())?;

    let (verdict_str, best_idx, best_name, ood_abstained) = match pred.verdict {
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
    let out = json!({
        "ok": true,
        "verdict": verdict_str,
        "best_model_index": best_idx,
        "best_model": best_name,
        "ood_abstained": ood_abstained,
        "bf_suppressed": bf_suppressed,
        "model_names": model_names,
        "probs": pred.probs.iter().map(|&v| json_ext_f64(v)).collect::<Vec<_>>(),
        "log_probs": pred.log_probs.iter().map(|&v| json_ext_f64(v)).collect::<Vec<_>>(),
        "log_bayes_factors": log_bf_json,
        "conformal_p_values": pred.conformal_p_values.iter().map(|&v| json_ext_f64(v)).collect::<Vec<_>>(),
        "union_p_value": json_ext_f64(pred.union_p_value),
        "ood_score": json_ext_f64(pred.ood_score),
        "alpha_ood": alpha_ood,
    });
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ============================================================================
// wasm-bindgen Public Browser Exports
// ============================================================================

/// Verify any `.numsbi/v1` JSON artifact offline (always returns structured JSON receipt).
#[wasm_bindgen]
#[must_use]
pub fn sbi_verify_json(artifact_json: &str) -> String {
    sbi_verify_inner(artifact_json)
}

/// Fit a pure-Rust CPU `f64` Prism portfolio in WebAssembly and return a verified `.numsbi/v1` JSON.
///
/// # Errors
/// Returns a `JsValue` string error on malformed input or fit failure.
#[wasm_bindgen]
pub fn sbi_fit_json(request_json: &str) -> Result<String, JsValue> {
    sbi_fit_inner(request_json).map_err(|e| JsValue::from_str(&e))
}

/// Sample amortized posterior draws from a verified `.numsbi/v1` Prism artifact.
///
/// # Errors
/// Returns a `JsValue` string error on verification or observation failure.
#[wasm_bindgen]
pub fn sbi_sample_json(
    artifact_json: &str,
    obs_json: &str,
    draws: usize,
    seed: u64,
) -> Result<String, JsValue> {
    sbi_sample_inner(artifact_json, obs_json, draws, seed).map_err(|e| JsValue::from_str(&e))
}

/// Evaluate normalized `log q(theta | y)` (fails closed on `PosteriorSampler` and boundary saturation).
///
/// # Errors
/// Returns a `JsValue` string error on capability violation, saturation, or invalid inputs.
#[wasm_bindgen]
pub fn sbi_log_prob_json(
    artifact_json: &str,
    obs_json: &str,
    theta_json: &str,
) -> Result<String, JsValue> {
    sbi_log_prob_inner(artifact_json, obs_json, theta_json).map_err(|e| JsValue::from_str(&e))
}

/// Zero-retrain HZ-PSIS prior-shift resampling (fails closed on `PosteriorSampler`).
///
/// # Errors
/// Returns a `JsValue` string error on capability violation or invalid candidate/log-ratio arrays.
#[wasm_bindgen]
pub fn sbi_prior_shift_json(
    artifact_json: &str,
    obs_json: &str,
    candidates_json: &str,
    log_ratios_json: &str,
    draws: usize,
    seed: u64,
) -> Result<String, JsValue> {
    sbi_prior_shift_inner(
        artifact_json,
        obs_json,
        candidates_json,
        log_ratios_json,
        draws,
        seed,
    )
    .map_err(|e| JsValue::from_str(&e))
}

/// Emit calibration, stacking, provenance, and optional observation OOD diagnostics as JSON.
///
/// # Errors
/// Returns a `JsValue` string error on verification or observation failure.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value)]
pub fn sbi_diagnose_json(artifact_json: &str, obs_json: Option<String>) -> Result<String, JsValue> {
    sbi_diagnose_inner(artifact_json, obs_json.as_deref()).map_err(|e| JsValue::from_str(&e))
}

/// Fit and evaluate calibrated multi-model comparison with conformal all-OOD abstention.
///
/// # Errors
/// Returns a `JsValue` string error on capability violation or invalid inputs.
#[wasm_bindgen]
pub fn sbi_compare_json(request_json: &str) -> Result<String, JsValue> {
    sbi_compare_inner(request_json).map_err(|e| JsValue::from_str(&e))
}

/// Pure-Rust inner implementation of [`sbi_verify_policy_json`].
#[must_use]
pub fn sbi_verify_policy_inner(policy_json: &str) -> String {
    let make_reject = |schema: &Value, kind: &Value, errors: &[Value]| -> String {
        json!({
            "status": "REJECTED",
            "schema": schema,
            "kind": kind,
            "errors": errors,
        })
        .to_string()
    };

    let val: Value = match serde_json::from_str(policy_json) {
        Ok(v) => v,
        Err(e) => {
            return make_reject(
                &Value::Null,
                &Value::Null,
                &[json!({
                    "code": "POLICY_INVALID_JSON",
                    "message": format!("invalid JSON in policy descriptor: {e}"),
                })],
            );
        }
    };
    let schema_val = val.get("schema").cloned().unwrap_or(Value::Null);
    let kind_val = val.get("kind").cloned().unwrap_or(Value::Null);
    let Some(kind_str) = val.get("kind").and_then(Value::as_str) else {
        return make_reject(
            &schema_val,
            &kind_val,
            &[json!({
                "code": "POLICY_INVALID_KIND",
                "message": "missing or non-string `kind` (expected \"non_fm\" or \"escalation\")",
            })],
        );
    };

    let violations = match kind_str {
        "non_fm" => match serde_json::from_str::<SbiNonFmPolicyV1>(policy_json) {
            Ok(pol) => verify_non_fm_policy(&pol),
            Err(e) => {
                return make_reject(
                    &schema_val,
                    &kind_val,
                    &[json!({
                        "code": "POLICY_DESERIALIZE_ERROR",
                        "message": format!("invalid `non_fm` policy descriptor: {e}"),
                    })],
                );
            }
        },
        "escalation" => match serde_json::from_str::<SbiEscalationPolicyV1>(policy_json) {
            Ok(pol) => verify_escalation_policy(&pol),
            Err(e) => {
                return make_reject(
                    &schema_val,
                    &kind_val,
                    &[json!({
                        "code": "POLICY_DESERIALIZE_ERROR",
                        "message": format!("invalid `escalation` policy descriptor: {e}"),
                    })],
                );
            }
        },
        other => {
            return make_reject(
                &schema_val,
                &kind_val,
                &[json!({
                    "code": "POLICY_INVALID_KIND",
                    "message": format!(
                        "unsupported policy kind `{other}` (expected \"non_fm\" or \"escalation\")"
                    ),
                })],
            );
        }
    };

    if violations.is_empty() {
        json!({
            "status": "ACCEPTED",
            "schema": schema_val,
            "kind": kind_str,
            "errors": [],
        })
        .to_string()
    } else {
        let errs: Vec<Value> = violations
            .into_iter()
            .map(|v| json!({ "code": v.code, "message": v.detail }))
            .collect();
        make_reject(&schema_val, &json!(kind_str), &errs)
    }
}

/// Pure-Rust inner implementation of [`sbi_escalate_json`].
///
/// # Errors
/// Returns an error string on invalid JSON, unknown/malformed fields, or guard violations.
pub fn sbi_escalate_inner(request_json: &str) -> Result<String, String> {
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
    let val: Value = serde_json::from_str(request_json)
        .map_err(|e| format!("invalid JSON in escalation inputs: {e}"))?;
    let obj = val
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
    serde_json::to_string(&policy).map_err(|e| e.to_string())
}

/// Verify an `sbi-policy/v1` (`non_fm` or `escalation`) policy JSON descriptor offline in WASM
/// (always returns a structured JSON receipt).
#[wasm_bindgen]
#[must_use]
pub fn sbi_verify_policy_json(policy_json: &str) -> String {
    sbi_verify_policy_inner(policy_json)
}

/// Compute a verified 3-tier `sbi-policy/v1` (`kind = "escalation"`) routing policy JSON in WASM.
///
/// # Errors
/// Returns a `JsValue` string error on invalid inputs or escalation guard violations.
#[wasm_bindgen]
pub fn sbi_escalate_json(request_json: &str) -> Result<String, JsValue> {
    sbi_escalate_inner(request_json).map_err(|e| JsValue::from_str(&e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_sbi_fit_verify_sample_log_prob_prior_shift_diagnose_and_compare() {
        let mut thetas = Vec::new();
        let mut ys = Vec::new();
        for i in 0..64 {
            let t = (f64::from(i) / 64.0 - 0.5) * 2.0;
            let th0 = t;
            let th1 = 0.4 + 0.25 * (t * 2.0).sin();
            thetas.push(vec![th0, th1]);
            ys.push(vec![
                th0 + 0.08 * f64::from(i % 5) - 0.16,
                th1 - 0.08 * f64::from(i % 3) + 0.08,
            ]);
        }
        let fit_req = json!({
            "theta": thetas,
            "y": ys,
            "epochs": 2,
            "hidden": 16,
            "batch_size": 16,
            "seed": 7,
            "artifact_id": "wasm-test-art",
            "model_id": "wasm-test-model",
        });
        let art_json = sbi_fit_inner(&fit_req.to_string()).unwrap();

        // Verify valid & invalid JSON
        let rec: Value = serde_json::from_str(&sbi_verify_inner(&art_json)).unwrap();
        assert_eq!(rec["status"], "ACCEPTED");
        assert_eq!(rec["payload_kind"], "Prism");
        let bad: Value = serde_json::from_str(&sbi_verify_inner("{bad")).unwrap();
        assert_eq!(bad["status"], "REJECTED");
        assert_eq!(bad["errors"][0]["code"], "NUMSBI_INVALID_JSON");

        // Sample, log_prob, prior_shift, diagnose
        let obs_s = r#"{"y":[0.0,0.4]}"#;
        let samp: Value =
            serde_json::from_str(&sbi_sample_inner(&art_json, obs_s, 16, 11).unwrap()).unwrap();
        assert_eq!(samp["ok"], true);
        assert_eq!(samp["n_draws"], 16);

        let lp: Value = serde_json::from_str(
            &sbi_log_prob_inner(&art_json, obs_s, r"[[0.0,0.4],[0.1,0.3]]").unwrap(),
        )
        .unwrap();
        assert_eq!(lp["n_queries"], 2);
        assert_eq!(lp["saturation_count"], 0);

        let cands = samp["draws"].to_string();
        let lrs = json!(vec![0.0; 16]).to_string();
        let ps: Value = serde_json::from_str(
            &sbi_prior_shift_inner(&art_json, obs_s, &cands, &lrs, 8, 13).unwrap(),
        )
        .unwrap();
        assert_eq!(ps["method_tier"], "weighted_is_with_diagnostics");

        let diag: Value =
            serde_json::from_str(&sbi_diagnose_inner(&art_json, Some(obs_s)).unwrap()).unwrap();
        assert_eq!(diag["artifact_id"], "wasm-test-art");
        assert!(diag["observation"]["ood_score"].is_f64());

        // Compare ID & far OOD suppression + capability guard
        let mut m0 = Vec::new();
        let mut m1 = Vec::new();
        for i in 0..105 {
            let jx = (f64::from(i % 7) - 3.0) * 0.1;
            let jy = (f64::from((i / 7) % 7) - 3.0) * 0.1;
            m0.push(vec![-3.0 + jx, -3.0 + jy]);
            m1.push(vec![3.0 + jx, 3.0 + jy]);
        }
        let cmp_ood: Value = serde_json::from_str(
            &sbi_compare_inner(
                &json!({
                    "models": [{"name": "a", "y": m0}, {"name": "b", "y": m1}],
                    "obs": [500.0, -500.0],
                    "alpha_ood": 0.05,
                    "epochs": 4,
                    "hidden": 16,
                })
                .to_string(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(cmp_ood["verdict"], "OodAbstain");
        assert_eq!(cmp_ood["bf_suppressed"], true);
        assert!(cmp_ood["log_bayes_factors"].is_null());

        let err_cap = sbi_compare_inner(
            &json!({
                "models": [{"name": "a", "y": m0, "capability": "PosteriorSampler"}, {"name": "b", "y": m1}],
                "obs": [0.0, 0.0],
            })
            .to_string(),
        )
        .unwrap_err();
        assert!(err_cap.contains("NUMSBI_CAPABILITY_VIOLATION"));
    }

    #[test]
    fn wasm_sbi_policy_verify_and_escalate_roundtrip_and_fail_closed() {
        let pol_json = sbi_escalate_inner(
            &json!({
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
        let pol: Value = serde_json::from_str(&pol_json).unwrap();
        assert_eq!(pol["route"], "escalate_mcmc_smc");

        let rec: Value = serde_json::from_str(&sbi_verify_policy_inner(&pol_json)).unwrap();
        assert_eq!(rec["status"], "ACCEPTED");

        let bad_eqm: Value = serde_json::from_str(&sbi_verify_policy_inner(
            &json!({
                "schema": "sbi-policy/v1",
                "kind": "non_fm",
                "method": "raw_eqm_non_unit_schedule",
                "claimed_capability": "normalized_posterior",
                "base_head_normalized": false,
                "psis_gate_enabled": false,
                "base_kl_nats_x100": 0,
                "max_hybrid_kl_nats_x100": 200,
                "target_is_multimodal_bayesian": false
            })
            .to_string(),
        ))
        .unwrap();
        assert_eq!(bad_eqm["status"], "REJECTED");
        assert_eq!(bad_eqm["errors"][0]["code"], "NONFM_EQM_MUST_BE_SAMPLER");

        let arr_rec: Value = serde_json::from_str(&sbi_verify_policy_inner("[]")).unwrap();
        assert_eq!(arr_rec["errors"][0]["code"], "POLICY_INVALID_KIND");
    }

    #[test]
    fn wasm_graph_ir_dense_sample_log_prob_prior_shift_diagnose_and_guards() {
        use numenomics_sbi::prism::{
            CpuCompactMlpMember, CpuDualCouplingBlockMember, CpuDualCouplingEnsembleSnapshot,
            CpuDualCouplingMemberSnapshot, CpuLinearSnapshot, ExportedFlowCore, ExportedStage0,
            GraphTopologyKind, IsotropicRmsScaler, Stage0RidgeTransport, SupportBoundSpec,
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
        let snap = CpuDualCouplingEnsembleSnapshot {
            dim: d,
            cond_dim: obs_dim,
            stack_weights: vec![1.0],
            members: vec![CpuDualCouplingMemberSnapshot {
                blocks: vec![blk],
                mobius: None,
                low_rank_base: None,
            }],
        };
        let visits = snap.coupling_visits();
        let req_depth = visits.len();
        let blobs = snap.to_named_tensor_blobs();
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
                chol_lower: vec![1.0, 0.0, 0.0, 1.0],
                log_det_whiten: 0.0,
                selected_ridge: None,
            }),
            flow: ExportedFlowCore::DualCouplingEnsemble(snap),
        };
        let cfg_json = serde_json::to_string(&posterior).unwrap();
        let make_art = |cap: ArtifactCapability| {
            serde_json::to_string(&NumsbiArtifactV1 {
                provenance: NumsbiProvenanceV1 {
                    schema: NUMSBI_SCHEMA_V1.to_owned(),
                    artifact_id: "wasm-graph-ir".to_owned(),
                    model_id: "demo-2d".to_owned(),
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
            })
            .unwrap()
        };

        let norm = make_art(ArtifactCapability::NormalizedPosterior);
        let samp: Value =
            serde_json::from_str(&sbi_sample_inner(&norm, "[0.1, -0.2]", 12, 7).unwrap()).unwrap();
        assert_eq!(samp["payload_kind"], "GraphIr");
        assert_eq!(samp["n_draws"], 12);
        assert!(samp["log_qs"].is_array());
        assert!(samp["ood_score"].is_null());

        let lp: Value = serde_json::from_str(
            &sbi_log_prob_inner(&norm, "[0.1, -0.2]", "[[0.5, 0.0], [-0.2, 0.0]]").unwrap(),
        )
        .unwrap();
        assert_eq!(lp["payload_kind"], "GraphIr");
        assert_eq!(lp["out_of_support_count"], 1);
        assert!(lp["log_probs"][0].is_f64());
        assert_eq!(lp["log_probs"][1], "-inf");
        assert!(lp["in_conformal_hpd"].is_null());

        let ps: Value = serde_json::from_str(
            &sbi_prior_shift_inner(
                &norm,
                "[0.1, -0.2]",
                &samp["draws"].to_string(),
                &json!(vec![0.0_f64; 12]).to_string(),
                6,
                9,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(ps["payload_kind"], "GraphIr");
        assert_eq!(ps["n_draws"], 6);

        let diag: Value =
            serde_json::from_str(&sbi_diagnose_inner(&norm, Some("[0.1, -0.2]")).unwrap()).unwrap();
        assert_eq!(diag["payload_kind"], "GraphIr");
        assert_eq!(diag["flow_kind"], "DualCouplingEnsemble");
        assert!(diag["observation"]["stage0_log_det_whiten"].is_f64());

        let sampler = make_art(ArtifactCapability::PosteriorSampler);
        let s_out: Value =
            serde_json::from_str(&sbi_sample_inner(&sampler, "[0.1, -0.2]", 4, 3).unwrap())
                .unwrap();
        assert!(s_out["log_qs"].is_null());
        assert!(
            sbi_log_prob_inner(&sampler, "[0.1, -0.2]", "[0.5, 0.0]")
                .unwrap_err()
                .contains("NUMSBI_CAPABILITY_VIOLATION")
        );
    }
}
