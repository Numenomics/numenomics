//! Pure-Rust PyO3 bridge for `numenomics.sbi` backed by [`numenomics_sbi::prism`] and
//! canonical `.numsbi/v1` artifacts (zero Burn/CubeCL/GPU dependencies).

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::stats::quantile_sorted;
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::{
    ArtifactCapability, ArtifactPayloadV1, EscalationInputs, ExportedDensePosterior, GpuArchTier,
    GradParityReceipt, ModelComparisonConfig, ModelComparisonVerdict, NUMSBI_SCHEMA_V1,
    NumsbiArtifactV1, NumsbiProvenanceV1, ObservationSchema, ParamSupport, ParityEvidence, Prism,
    PrismArtifact, PrismConfig, PrismModelComparison, SbiEscalationPolicyV1, SbiNonFmPolicyV1,
    TrainBackendKind, TrainPrecisionMode, TypedGraphIrArtifact, decide_escalation_route,
    prior_shift_resample_from_log_ratios, verify_escalation_policy, verify_non_fm_policy,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PySchemaKind {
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

fn parse_schema_kind(raw: &str) -> Result<PySchemaKind, String> {
    match raw.to_ascii_lowercase().as_str() {
        "dense" => Ok(PySchemaKind::Dense),
        "set" | "exchangeable_set" | "exchangeable-set" => Ok(PySchemaKind::ExchangeableSet),
        "nested_set" | "nested-set" | "nested" => Ok(PySchemaKind::NestedSet),
        "sequence" | "sequence_1d" | "sequence-1d" | "seq" => Ok(PySchemaKind::Sequence1D),
        other => Err(format!(
            "invalid schema `{other}` (expected dense, set, nested-set, or sequence)"
        )),
    }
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

fn parse_supports(val: &Value, d_theta: usize) -> Result<Vec<ParamSupport>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "`supports` must be a JSON array".to_owned())?;
    if arr.len() != d_theta {
        return Err(format!(
            "`supports` length {} does not match theta dimension {d_theta}",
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
            let has_bounded = obj.contains_key("bounded");
            let has_lower = obj.contains_key("lower");
            let has_upper = obj.contains_key("upper");
            let known_count =
                usize::from(has_bounded) + usize::from(has_lower) + usize::from(has_upper);
            if known_count != obj.len() || known_count == 0 {
                return Err(format!(
                    "unsupported or unknown keys in supports[{j}] (expected bounded, lower, upper, or lower+upper)"
                ));
            }
            if has_bounded && (has_lower || has_upper) {
                return Err(format!(
                    "ambiguous support object at supports[{j}]: `bounded` cannot be combined with `lower`/`upper`"
                ));
            }
            if let Some(b) = obj.get("bounded") {
                let pair = b
                    .as_array()
                    .ok_or_else(|| format!("`supports[{j}].bounded` must be [lo, hi]"))?;
                if pair.len() != 2 {
                    return Err(format!("`supports[{j}].bounded` must have length 2"));
                }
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
            return Err(format!(
                "invalid entry at supports[{j}] (expected \"unbounded\" or {{bounded|lower|upper}})"
            ));
        };
        sup.validate()
            .map_err(|e| format!("invalid support at supports[{j}]: {e}"))?;
        out.push(sup);
    }
    Ok(out)
}

fn infer_schema(doc: &Value, schema_opt: Option<&str>) -> Result<PySchemaKind, String> {
    if let Some(raw) = schema_opt {
        return parse_schema_kind(raw);
    }
    if let Some(raw) = doc.get("schema").and_then(Value::as_str) {
        return parse_schema_kind(raw);
    }
    if let Some(y0) = doc
        .get("y")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        && let Some(first_elem) = y0.as_array().and_then(|a| a.first())
        && first_elem.is_array()
    {
        return Ok(PySchemaKind::ExchangeableSet);
    }
    Ok(PySchemaKind::Dense)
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

fn payload_kind_label(payload: &ArtifactPayloadV1) -> &'static str {
    match payload {
        ArtifactPayloadV1::Prism(_) => "Prism",
        ArtifactPayloadV1::GraphIr(_) => "GraphIr",
    }
}

fn parse_verified_artifact(artifact_json: &str) -> Result<NumsbiArtifactV1, String> {
    let artifact: NumsbiArtifactV1 = serde_json::from_str(artifact_json)
        .map_err(|e| format!("NUMSBI_INVALID_JSON: failed to parse `.numsbi/v1` JSON: {e}"))?;
    artifact
        .verify_contract()
        .map_err(|e| format!("artifact failed `.numsbi/v1` contract verification: {e}"))?;
    Ok(artifact)
}

enum LoadedPosterior<'a> {
    Prism(&'a PrismArtifact),
    GraphIr {
        ir: &'a TypedGraphIrArtifact,
        posterior: Box<ExportedDensePosterior>,
    },
}

fn extract_loaded_posterior(artifact: &NumsbiArtifactV1) -> Result<LoadedPosterior<'_>, String> {
    match &artifact.payload {
        ArtifactPayloadV1::Prism(p) => Ok(LoadedPosterior::Prism(p)),
        ArtifactPayloadV1::GraphIr(ir) => {
            let posterior: ExportedDensePosterior =
                serde_json::from_str(&ir.config_json).map_err(|e| {
                    format!(
                        "NUMSBI_UNSUPPORTED_PAYLOAD: failed to decode dense GraphIr snapshot from `config_json`: {e}"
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
            Ok(LoadedPosterior::GraphIr {
                ir,
                posterior: Box::new(posterior),
            })
        }
    }
}

enum ParsedObs {
    Dense(Vec<f64>),
    Ragged { flat: Vec<f64>, n_items: usize },
}

fn parse_obs(obs_json: &str, schema: &ObservationSchema) -> Result<ParsedObs, String> {
    let obs_val: Value =
        serde_json::from_str(obs_json).map_err(|e| format!("invalid observation JSON: {e}"))?;
    let inner = obs_val.get("y").unwrap_or(&obs_val);
    match *schema {
        ObservationSchema::DenseVector { dim } => {
            let arr = inner
                .as_array()
                .ok_or_else(|| "expected JSON array for dense observation `y`".to_owned())?;
            if arr.len() != dim {
                return Err(format!(
                    "dense observation length {} does not match artifact dim {dim}",
                    arr.len()
                ));
            }
            let mut y = Vec::with_capacity(dim);
            for (j, cell) in arr.iter().enumerate() {
                y.push(parse_finite_f64(cell, &format!("y[{j}]"))?);
            }
            Ok(ParsedObs::Dense(y))
        }
        ObservationSchema::ExchangeableSet { item_dim }
        | ObservationSchema::NestedSet { item_dim }
        | ObservationSchema::Sequence1D { channels: item_dim } => {
            let (flat, n_items, width) = parse_matrix_2d(inner, "y")?;
            if width != item_dim {
                return Err(format!(
                    "ragged observation item width {width} does not match artifact width {item_dim}"
                ));
            }
            Ok(ParsedObs::Ragged { flat, n_items })
        }
    }
}

fn condition_prism<'a>(
    prism: &'a PrismArtifact,
    obs: &ParsedObs,
) -> Result<numenomics_sbi::prism::ConditionedPrism<'a>, String> {
    match obs {
        ParsedObs::Dense(y) => prism
            .condition_dense(y)
            .map_err(|e| format!("failed to condition dense observation: {e}")),
        ParsedObs::Ragged { flat, n_items } => prism
            .condition_ragged(flat, *n_items)
            .map_err(|e| format!("failed to condition ragged observation: {e}")),
    }
}

fn summarize_draws(draws: &[Vec<f64>], d_theta: usize) -> Vec<Value> {
    let n = draws.len();
    let mut out = Vec::with_capacity(d_theta);
    for j in 0..d_theta {
        let mut col: Vec<f64> = draws.iter().map(|row| row[j]).collect();
        let mean = col.iter().sum::<f64>() / (n.max(1) as f64);
        let var = if n > 1 {
            col.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((n - 1) as f64)
        } else {
            0.0
        };
        col.sort_by(f64::total_cmp);
        out.push(json!({
            "dim": j,
            "mean": mean,
            "sd": var.sqrt(),
            "q05": quantile_sorted(&col, 0.05),
            "q50": quantile_sorted(&col, 0.50),
            "q95": quantile_sorted(&col, 0.95),
        }));
    }
    out
}

/// Fit a pure-Rust CPU `f64` Prism artifact and return a verified `.numsbi/v1` JSON document.
#[pyfunction]
#[pyo3(signature = (dataset_json, schema=None, model_id=None, artifact_id=None, simulator_version=None, seed=42, epochs=None, hidden=None, batch_size=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sbi_fit_json(
    dataset_json: &str,
    schema: Option<&str>,
    model_id: Option<&str>,
    artifact_id: Option<&str>,
    simulator_version: Option<&str>,
    seed: u64,
    epochs: Option<usize>,
    hidden: Option<usize>,
    batch_size: Option<usize>,
) -> PyResult<String> {
    let run = || -> Result<String, String> {
        let doc: Value = serde_json::from_str(dataset_json)
            .map_err(|e| format!("invalid training dataset JSON: {e}"))?;
        let theta_val = doc
            .get("theta")
            .ok_or_else(|| "training dataset JSON missing required field `theta`".to_owned())?;
        let y_val = doc
            .get("y")
            .ok_or_else(|| "training dataset JSON missing required field `y`".to_owned())?;
        let (thetas, n_theta, d_theta) = parse_matrix_2d(theta_val, "theta")?;
        let supports = match doc.get("supports") {
            Some(sv) if !sv.is_null() => Some(parse_supports(sv, d_theta)?),
            _ => None,
        };
        let mut cfg = PrismConfig {
            seed,
            ..PrismConfig::default()
        };
        if let Some(ep) = epochs {
            if ep == 0 {
                return Err("`epochs` must be >= 1".to_owned());
            }
            cfg.max_epochs = Some(ep);
        }
        if let Some(hd) = hidden {
            if hd == 0 {
                return Err("`hidden` must be >= 1".to_owned());
            }
            cfg.hidden_dim = Some(hd);
        }
        if let Some(bs) = batch_size {
            if bs == 0 {
                return Err("`batch_size` must be >= 1".to_owned());
            }
            cfg.batch_size = bs;
        }
        let schema_kind = infer_schema(&doc, schema)?;
        let prism = match schema_kind {
            PySchemaKind::Dense => {
                let (ys, n_y, d_y) = parse_matrix_2d(y_val, "y")?;
                if n_y != n_theta {
                    return Err(format!(
                        "row count mismatch: theta has {n_theta} rows, y has {n_y} rows"
                    ));
                }
                Prism::fit_dense(&ys, n_theta, d_y, &thetas, d_theta, supports, &cfg)
                    .map_err(|e| format!("Prism dense fit failed: {e}"))?
            }
            PySchemaKind::ExchangeableSet | PySchemaKind::NestedSet | PySchemaKind::Sequence1D => {
                let (flat_y, offsets, n_y, item_dim) = parse_ragged_3d(y_val, "y")?;
                if n_y != n_theta {
                    return Err(format!(
                        "observation count mismatch: theta has {n_theta} rows, y has {n_y} observations"
                    ));
                }
                let obs_schema = match schema_kind {
                    PySchemaKind::ExchangeableSet => {
                        ObservationSchema::ExchangeableSet { item_dim }
                    }
                    PySchemaKind::NestedSet => ObservationSchema::NestedSet { item_dim },
                    PySchemaKind::Sequence1D => {
                        ObservationSchema::Sequence1D { channels: item_dim }
                    }
                    PySchemaKind::Dense => unreachable!(),
                };
                Prism::fit_ragged(
                    obs_schema, &flat_y, &offsets, &thetas, d_theta, supports, &cfg,
                )
                .map_err(|e| format!("Prism ragged fit failed: {e}"))?
            }
        };

        let art_id = artifact_id.unwrap_or("prism_py_artifact").trim().to_owned();
        let mod_id = model_id.unwrap_or("prism_py_model").trim().to_owned();
        let sim_ver = simulator_version
            .unwrap_or(concat!("numenomics-py/", env!("CARGO_PKG_VERSION")))
            .trim()
            .to_owned();
        if art_id.is_empty() || mod_id.is_empty() || sim_ver.is_empty() {
            return Err(
                "provenance fields `artifact_id`, `model_id`, and `simulator_version` must be non-empty"
                    .to_owned(),
            );
        }

        let wrapped = NumsbiArtifactV1 {
            provenance: NumsbiProvenanceV1 {
                schema: NUMSBI_SCHEMA_V1.to_owned(),
                artifact_id: art_id,
                model_id: mod_id,
                simulator_version: sim_ver,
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
        wrapped
            .verify_contract()
            .map_err(|e| format!("fitted artifact failed `.numsbi/v1` self-verification: {e}"))?;
        serde_json::to_string(&wrapped)
            .map_err(|e| format!("failed to serialize `.numsbi/v1` artifact: {e}"))
    };
    run().map_err(PyValueError::new_err)
}

/// Verify a `.numsbi/v1` JSON string offline against [`NumsbiArtifactV1::verify_contract`],
/// returning a structured JSON receipt (`status: "ACCEPTED" | "REJECTED"`, `errors: [...]`).
#[pyfunction]
pub(crate) fn sbi_verify_json(artifact_json: &str) -> PyResult<String> {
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
                    "message": format!("failed to parse `.numsbi/v1` JSON: {e}"),
                }],
            });
            return serde_json::to_string(&doc)
                .map_err(|err| PyValueError::new_err(err.to_string()));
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
    serde_json::to_string(&doc).map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Sample amortized posterior draws from a verified `.numsbi/v1` Prism artifact.
#[pyfunction]
#[pyo3(signature = (artifact_json, obs_json, draws=1000, seed=1))]
pub(crate) fn sbi_sample_json(
    artifact_json: &str,
    obs_json: &str,
    draws: usize,
    seed: u64,
) -> PyResult<String> {
    let run = || -> Result<String, String> {
        if draws == 0 {
            return Err("`draws` must be >= 1".to_owned());
        }
        let artifact = parse_verified_artifact(artifact_json)?;
        let loaded = extract_loaded_posterior(&artifact)?;
        let capability = artifact.provenance.capability;
        let doc = match loaded {
            LoadedPosterior::Prism(prism) => {
                let obs = parse_obs(obs_json, prism.schema())?;
                let cond = condition_prism(prism, &obs)?;
                let mut rng = Substream::new(seed, PhaseDomain::Production, 0x5342_4901, 0);
                let (samples, log_qs) = cond
                    .sample(draws, &mut rng)
                    .map_err(|e| format!("Prism sampling failed: {e}"))?;
                let opt_log_qs =
                    (capability == ArtifactCapability::NormalizedPosterior).then_some(log_qs);
                let summary = summarize_draws(&samples, prism.dim());
                json!({
                    "ok": true,
                    "payload_kind": "Prism",
                    "capability": capability,
                    "n_draws": samples.len(),
                    "param_dim": prism.dim(),
                    "ood_score": json_ext_f64(cond.ood_score()),
                    "is_ood": cond.is_ood(),
                    "summary": summary,
                    "draws": samples,
                    "log_qs": opt_log_qs,
                })
            }
            LoadedPosterior::GraphIr { posterior, .. } => {
                let schema = ObservationSchema::DenseVector {
                    dim: posterior.obs_dim,
                };
                let ParsedObs::Dense(y_vec) = parse_obs(obs_json, &schema)? else {
                    unreachable!("dense schema always yields ParsedObs::Dense");
                };
                let compute_lq = capability == ArtifactCapability::NormalizedPosterior;
                let (flat_samples, lqs) = posterior
                    .sample_dense_batch_f64(&y_vec, 1, draws, seed, compute_lq)
                    .map_err(|e| format!("GraphIr sampling failed: {e}"))?;
                let d = posterior.param_dim;
                let samples: Vec<Vec<f64>> =
                    flat_samples.chunks_exact(d).map(<[f64]>::to_vec).collect();
                let opt_log_qs = compute_lq.then_some(lqs);
                let summary = summarize_draws(&samples, d);
                json!({
                    "ok": true,
                    "payload_kind": "GraphIr",
                    "capability": capability,
                    "n_draws": samples.len(),
                    "param_dim": d,
                    "ood_score": Value::Null,
                    "is_ood": Value::Null,
                    "summary": summary,
                    "draws": samples,
                    "log_qs": opt_log_qs,
                })
            }
        };
        serde_json::to_string(&doc).map_err(|e| e.to_string())
    };
    run().map_err(PyValueError::new_err)
}

/// Zero-retrain HZ-PSIS prior-shift resampling (fails closed on `PosteriorSampler`).
#[pyfunction]
#[pyo3(signature = (artifact_json, obs_json, candidates_json, log_ratios_json, draws=1000, seed=1))]
pub(crate) fn sbi_prior_shift_json(
    artifact_json: &str,
    obs_json: &str,
    candidates_json: &str,
    log_ratios_json: &str,
    draws: usize,
    seed: u64,
) -> PyResult<String> {
    let run = || -> Result<String, String> {
        if draws == 0 {
            return Err("`draws` must be >= 1".to_owned());
        }
        let artifact = parse_verified_artifact(artifact_json)?;
        let loaded = extract_loaded_posterior(&artifact)?;
        if artifact.provenance.capability != ArtifactCapability::NormalizedPosterior {
            return Err(
                "NUMSBI_CAPABILITY_VIOLATION: prior-shift resampling requires NormalizedPosterior; PosteriorSampler cannot run importance-weighted prior shift"
                    .to_owned(),
            );
        }
        let (d, payload_kind, ood_score_val, is_ood_val) = match loaded {
            LoadedPosterior::Prism(prism) => {
                let obs = parse_obs(obs_json, prism.schema())?;
                let cond = condition_prism(prism, &obs)?;
                (
                    prism.dim(),
                    "Prism",
                    json_ext_f64(cond.ood_score()),
                    json!(cond.is_ood()),
                )
            }
            LoadedPosterior::GraphIr { posterior, .. } => {
                let schema = ObservationSchema::DenseVector {
                    dim: posterior.obs_dim,
                };
                let ParsedObs::Dense(y_vec) = parse_obs(obs_json, &schema)? else {
                    unreachable!("dense schema always yields ParsedObs::Dense");
                };
                let x = posterior.scaler.transform_row(&y_vec);
                posterior
                    .stage0
                    .log_det_whiten_for_obs(&x)
                    .map_err(|e| format!("GraphIr stage0 conditioning failed: {e}"))?;
                (posterior.param_dim, "GraphIr", Value::Null, Value::Null)
            }
        };
        let cand_val: Value = serde_json::from_str(candidates_json)
            .map_err(|e| format!("invalid candidates JSON: {e}"))?;
        let lr_val: Value = serde_json::from_str(log_ratios_json)
            .map_err(|e| format!("invalid log_ratios JSON: {e}"))?;
        let (flat_cands, n_cands, d_cands) = parse_matrix_2d(&cand_val, "candidates")?;
        if d_cands != d {
            return Err(format!(
                "prior-shift candidate width {d_cands} does not match artifact dim {d}"
            ));
        }
        let lr_arr = lr_val
            .as_array()
            .ok_or_else(|| "prior-shift `log_ratios` must be a JSON array".to_owned())?;
        if lr_arr.len() != n_cands {
            return Err(format!(
                "prior-shift `log_ratios` length {} does not match candidate count {n_cands}",
                lr_arr.len()
            ));
        }
        let mut log_ratios = Vec::with_capacity(n_cands);
        for (idx, v) in lr_arr.iter().enumerate() {
            if let Some(s) = v.as_str()
                && (s == "-inf" || s == "-Infinity")
            {
                log_ratios.push(f64::NEG_INFINITY);
            } else {
                log_ratios.push(parse_finite_f64(v, &format!("log_ratios[{idx}]"))?);
            }
        }
        let mut rng = Substream::new(seed, PhaseDomain::Production, 0x5342_4901, 0);
        let shifted = prior_shift_resample_from_log_ratios(
            &flat_cands,
            &log_ratios,
            n_cands,
            d,
            draws,
            &mut rng,
        )
        .map_err(|e| format!("prior-shift resampling failed: {e}"))?;
        let log10_s = (n_cands as f64).log10();
        let k_thresh = if log10_s > 0.0 {
            (1.0 - 1.0 / log10_s).min(0.7)
        } else {
            0.0
        };
        let escalate_or_retrain = match shifted.psis_k_hat {
            Some(k) if k.is_finite() => k > k_thresh,
            _ => true,
        };
        let summary = summarize_draws(&shifted.draws, d);
        let doc = json!({
            "ok": true,
            "payload_kind": payload_kind,
            "method_tier": "weighted_is_with_diagnostics",
            "n_candidates": n_cands,
            "n_draws": shifted.draws.len(),
            "ess": json_ext_f64(shifted.ess),
            "psis_k_hat": shifted.psis_k_hat.map(json_ext_f64),
            "k_hat_threshold": k_thresh,
            "escalate_or_retrain": escalate_or_retrain,
            "ood_score": ood_score_val,
            "is_ood": is_ood_val,
            "summary": summary,
            "draws": shifted.draws,
        });
        serde_json::to_string(&doc).map_err(|e| e.to_string())
    };
    run().map_err(PyValueError::new_err)
}

/// Evaluate normalized `log q(theta | y)` (fails closed on `PosteriorSampler` and support saturation).
#[pyfunction]
pub(crate) fn sbi_log_prob_json(
    artifact_json: &str,
    obs_json: &str,
    theta_json: &str,
) -> PyResult<String> {
    let run = || -> Result<String, String> {
        let artifact = parse_verified_artifact(artifact_json)?;
        let loaded = extract_loaded_posterior(&artifact)?;
        if artifact.provenance.capability != ArtifactCapability::NormalizedPosterior {
            return Err(
                "NUMSBI_CAPABILITY_VIOLATION: artifact capability is PosteriorSampler; normalized `log_prob` requires NormalizedPosterior"
                    .to_owned(),
            );
        }
        let theta_val: Value =
            serde_json::from_str(theta_json).map_err(|e| format!("invalid theta JSON: {e}"))?;
        let inner = theta_val.get("theta").unwrap_or(&theta_val);
        let arr = inner
            .as_array()
            .ok_or_else(|| "expected JSON array for `theta` queries".to_owned())?;
        if arr.is_empty() {
            return Err("`theta` array must be non-empty".to_owned());
        }
        let d = match &loaded {
            LoadedPosterior::Prism(prism) => prism.dim(),
            LoadedPosterior::GraphIr { posterior, .. } => posterior.param_dim,
        };
        let (flat_thetas, n_q) = if arr[0].is_array() {
            let (flat, n, ncols) = parse_matrix_2d(inner, "theta")?;
            if ncols != d {
                return Err(format!(
                    "query `theta` width {ncols} does not match artifact dim {d}"
                ));
            }
            (flat, n)
        } else {
            if arr.len() != d {
                return Err(format!(
                    "query `theta` length {} does not match artifact dim {d}",
                    arr.len()
                ));
            }
            let mut flat = Vec::with_capacity(d);
            for (j, cell) in arr.iter().enumerate() {
                flat.push(parse_finite_f64(cell, &format!("theta[{j}]"))?);
            }
            (flat, 1)
        };

        let doc = match loaded {
            LoadedPosterior::Prism(prism) => {
                let obs = parse_obs(obs_json, prism.schema())?;
                let cond = condition_prism(prism, &obs)?;
                let mut u_tmp = vec![0.0_f64; d];
                let mut saturation_count = 0_usize;
                let mut out_of_support_count = 0_usize;
                for i in 0..n_q {
                    let th = &flat_thetas[i * d..(i + 1) * d];
                    if prism.support().is_in_strict_support(th) {
                        let (lj, sat) = prism
                            .support()
                            .theta_to_u_checked(th, &mut u_tmp)
                            .map_err(|e| format!("support transform failed at query {i}: {e}"))?;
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
                    .log_prob_batch(&flat_thetas, n_q)
                    .map_err(|e| format!("log_prob_batch failed: {e}"))?;
                let mut in_hpd = Vec::with_capacity(n_q);
                for (i, &lp) in lps.iter().enumerate() {
                    let th = &flat_thetas[i * d..(i + 1) * d];
                    if !prism.support().is_in_strict_support(th) || !lp.is_finite() {
                        in_hpd.push(false);
                    } else {
                        in_hpd.push(cond.in_conformal_hpd_set(th).map_err(|e| {
                            format!("conformal HPD check failed at query {i}: {e}")
                        })?);
                    }
                }
                let lp_json: Vec<Value> = lps.iter().map(|&v| json_ext_f64(v)).collect();
                json!({
                    "ok": true,
                    "payload_kind": "Prism",
                    "capability": "NormalizedPosterior",
                    "n_queries": n_q,
                    "saturation_count": saturation_count,
                    "out_of_support_count": out_of_support_count,
                    "log_probs": lp_json,
                    "in_conformal_hpd": in_hpd,
                    "ood_score": json_ext_f64(cond.ood_score()),
                    "is_ood": cond.is_ood(),
                })
            }
            LoadedPosterior::GraphIr { posterior, .. } => {
                let schema = ObservationSchema::DenseVector {
                    dim: posterior.obs_dim,
                };
                let ParsedObs::Dense(y_vec) = parse_obs(obs_json, &schema)? else {
                    unreachable!("dense schema always yields ParsedObs::Dense");
                };
                let (lps, out_of_support_count) = posterior
                    .log_prob_dense_batch_f64(&y_vec, 1, &flat_thetas, n_q)
                    .map_err(|e| format!("GraphIr log_prob failed: {e}"))?;
                let lp_json: Vec<Value> = lps.iter().map(|&v| json_ext_f64(v)).collect();
                json!({
                    "ok": true,
                    "payload_kind": "GraphIr",
                    "capability": "NormalizedPosterior",
                    "n_queries": n_q,
                    "saturation_count": 0,
                    "out_of_support_count": out_of_support_count,
                    "log_probs": lp_json,
                    "in_conformal_hpd": Value::Null,
                    "ood_score": Value::Null,
                    "is_ood": Value::Null,
                })
            }
        };
        serde_json::to_string(&doc).map_err(|e| e.to_string())
    };
    run().map_err(PyValueError::new_err)
}

/// Calibrated multi-model comparison with conformal all-OOD abstention (`bf_suppressed`).
#[pyfunction]
#[pyo3(signature = (models_json, obs_json, schema=None, alpha_ood=0.05, seed=42, epochs=None, hidden=None))]
pub(crate) fn sbi_compare_json(
    models_json: &str,
    obs_json: &str,
    schema: Option<&str>,
    alpha_ood: f64,
    seed: u64,
    epochs: Option<usize>,
    hidden: Option<usize>,
) -> PyResult<String> {
    let run = || -> Result<String, String> {
        if !alpha_ood.is_finite() || !(0.0..1.0).contains(&alpha_ood) {
            return Err("`alpha_ood` must be finite in [0, 1)".to_owned());
        }
        let doc: Value = serde_json::from_str(models_json)
            .map_err(|e| format!("invalid comparison dataset JSON: {e}"))?;
        let models_arr = doc
            .get("models")
            .and_then(Value::as_array)
            .ok_or_else(|| "comparison JSON missing required array `models`".to_owned())?;
        if models_arr.len() < 2 {
            return Err("`compare_models` requires at least 2 candidate models".to_owned());
        }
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

        let schema_kind = if let Some(raw) = schema {
            parse_schema_kind(raw)?
        } else if let Some(raw) = doc.get("schema").and_then(Value::as_str) {
            parse_schema_kind(raw)?
        } else if let Some(y0) = models_arr[0]
            .get("y")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            && let Some(first_elem) = y0.as_array().and_then(|a| a.first())
            && first_elem.is_array()
        {
            PySchemaKind::ExchangeableSet
        } else {
            PySchemaKind::Dense
        };

        let mut cfg = ModelComparisonConfig {
            alpha_ood,
            seed,
            ..ModelComparisonConfig::default()
        };
        if let Some(ep) = epochs {
            if ep == 0 {
                return Err("`epochs` must be >= 1".to_owned());
            }
            cfg.max_epochs = ep;
        }
        if let Some(hd) = hidden {
            if hd == 0 {
                return Err("`hidden` must be >= 1".to_owned());
            }
            cfg.hidden_dim = hd;
        }

        let pred = match schema_kind {
            PySchemaKind::Dense => {
                let mut all_ys = Vec::new();
                let mut labels = Vec::new();
                let mut d_y: Option<usize> = None;
                for (k, m) in models_arr.iter().enumerate() {
                    let y_v = m
                        .get("y")
                        .ok_or_else(|| format!("candidate model {k} missing field `y`"))?;
                    let (flat, n_k, cols) = parse_matrix_2d(y_v, &format!("models[{k}].y"))?;
                    match d_y {
                        Some(d) if d != cols => {
                            return Err(format!("models[{k}].y has width {cols}, expected {d}"));
                        }
                        None => d_y = Some(cols),
                        _ => {}
                    }
                    all_ys.extend_from_slice(&flat);
                    labels.extend(std::iter::repeat_n(k, n_k));
                }
                let dim = d_y.ok_or_else(|| "empty comparison dataset".to_owned())?;
                let mc =
                    PrismModelComparison::fit_dense(&all_ys, dim, &labels, models_arr.len(), &cfg)
                        .map_err(|e| format!("PrismModelComparison dense fit failed: {e}"))?;
                let ParsedObs::Dense(y_obs) =
                    parse_obs(obs_json, &ObservationSchema::DenseVector { dim })?
                else {
                    unreachable!()
                };
                mc.evaluate_dense(&y_obs)
                    .map_err(|e| format!("PrismModelComparison dense evaluate failed: {e}"))?
            }
            PySchemaKind::ExchangeableSet | PySchemaKind::NestedSet | PySchemaKind::Sequence1D => {
                let mut all_flat = Vec::new();
                let mut all_offsets = vec![0_usize];
                let mut labels = Vec::new();
                let mut item_dim: Option<usize> = None;
                for (k, m) in models_arr.iter().enumerate() {
                    let y_v = m
                        .get("y")
                        .ok_or_else(|| format!("candidate model {k} missing field `y`"))?;
                    let (flat, offs, n_k, width) = parse_ragged_3d(y_v, &format!("models[{k}].y"))?;
                    match item_dim {
                        Some(d) if d != width => {
                            return Err(format!(
                                "models[{k}].y has item width {width}, expected {d}"
                            ));
                        }
                        None => item_dim = Some(width),
                        _ => {}
                    }
                    let base = all_offsets.last().copied().unwrap_or(0);
                    all_flat.extend_from_slice(&flat);
                    for &o in offs.iter().skip(1) {
                        let next = base
                            .checked_add(o)
                            .ok_or_else(|| "ragged comparison offset overflow".to_owned())?;
                        all_offsets.push(next);
                    }
                    labels.extend(std::iter::repeat_n(k, n_k));
                }
                let d_item = item_dim.ok_or_else(|| "empty comparison dataset".to_owned())?;
                let obs_schema = match schema_kind {
                    PySchemaKind::ExchangeableSet => {
                        ObservationSchema::ExchangeableSet { item_dim: d_item }
                    }
                    PySchemaKind::NestedSet => ObservationSchema::NestedSet { item_dim: d_item },
                    PySchemaKind::Sequence1D => ObservationSchema::Sequence1D { channels: d_item },
                    PySchemaKind::Dense => unreachable!(),
                };
                let mc = PrismModelComparison::fit_ragged(
                    obs_schema,
                    &all_flat,
                    &all_offsets,
                    &labels,
                    models_arr.len(),
                    &cfg,
                )
                .map_err(|e| format!("PrismModelComparison ragged fit failed: {e}"))?;
                let ParsedObs::Ragged { flat, n_items } = parse_obs(obs_json, &obs_schema)? else {
                    unreachable!()
                };
                mc.evaluate_ragged(&flat, n_items)
                    .map_err(|e| format!("PrismModelComparison ragged evaluate failed: {e}"))?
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
        let doc_out = json!({
            "ok": true,
            "verdict": verdict_str,
            "best_model_index": best_model_idx,
            "best_model": best_model_name,
            "ood_abstained": ood_abstained,
            "bf_suppressed": bf_suppressed,
            "model_names": model_names,
            "probs": pred.probs,
            "log_probs": pred.log_probs,
            "log_bayes_factors": if bf_suppressed { Value::Null } else { json!(pred.log_bayes_factors) },
            "conformal_p_values": pred.conformal_p_values,
            "union_p_value": pred.union_p_value,
            "ood_score": json_ext_f64(pred.ood_score),
        });
        serde_json::to_string(&doc_out).map_err(|e| e.to_string())
    };
    run().map_err(PyValueError::new_err)
}

/// Inspect portfolio calibration, stacking weights, and optional observation OOD diagnostics.
#[pyfunction]
#[pyo3(signature = (artifact_json, obs_json=None))]
pub(crate) fn sbi_diagnose_json(artifact_json: &str, obs_json: Option<&str>) -> PyResult<String> {
    let run = || -> Result<String, String> {
        let artifact = parse_verified_artifact(artifact_json)?;
        let loaded = extract_loaded_posterior(&artifact)?;
        let p = &artifact.provenance;
        let doc = match loaded {
            LoadedPosterior::Prism(prism) => {
                let s = prism.summary();
                let cal = &s.calibration;
                let obs_ood = if let Some(oj) = obs_json {
                    let obs = parse_obs(oj, prism.schema())?;
                    let cond = condition_prism(prism, &obs)?;
                    Some((cond.ood_score(), cond.is_ood()))
                } else {
                    None
                };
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
                    "member_weights": s.member_weights,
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
                let stage0_ld = if let Some(oj) = obs_json {
                    let schema = ObservationSchema::DenseVector {
                        dim: posterior.obs_dim,
                    };
                    let ParsedObs::Dense(y_vec) = parse_obs(oj, &schema)? else {
                        unreachable!("dense schema always yields ParsedObs::Dense");
                    };
                    let x = posterior.scaler.transform_row(&y_vec);
                    let ld = posterior
                        .stage0
                        .log_det_whiten_for_obs(&x)
                        .map_err(|e| format!("GraphIr stage0 conditioning failed: {e}"))?;
                    Some(ld)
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
    };
    run().map_err(PyValueError::new_err)
}

fn verify_policy_json_inner(policy_json: &str) -> Result<String, String> {
    let make_reject = |schema: &Value, kind: &Value, errors: &[Value]| -> Result<String, String> {
        let doc = json!({
            "status": "REJECTED",
            "schema": schema,
            "kind": kind,
            "errors": errors,
        });
        serde_json::to_string(&doc).map_err(|e| e.to_string())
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
        let doc = json!({
            "status": "ACCEPTED",
            "schema": schema_val,
            "kind": kind_str,
            "errors": [],
        });
        serde_json::to_string(&doc).map_err(|e| e.to_string())
    } else {
        let errs: Vec<Value> = violations
            .into_iter()
            .map(|v| json!({ "code": v.code, "message": v.detail }))
            .collect();
        make_reject(&schema_val, &json!(kind_str), &errs)
    }
}

fn escalate_json_inner(req_json: &str) -> Result<String, String> {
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
    let val: Value = serde_json::from_str(req_json)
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

/// Verify an `sbi-policy/v1` (`non_fm` or `escalation`) policy JSON descriptor offline,
/// returning a structured JSON receipt symmetric with `numenomics sbi verify-policy --json`
/// and `plan_validator check-sbi-policy`.
#[pyfunction]
pub(crate) fn sbi_verify_policy_json(policy_json: &str) -> PyResult<String> {
    verify_policy_json_inner(policy_json).map_err(PyValueError::new_err)
}

/// Compute a verified 3-tier `sbi-policy/v1` (`kind = "escalation"`) routing policy from
/// JSON diagnostics, symmetric with `numenomics sbi escalate --json`.
#[pyfunction]
pub(crate) fn sbi_escalate_json(req_json: &str) -> PyResult<String> {
    escalate_json_inner(req_json).map_err(PyValueError::new_err)
}

#[cfg(test)]
mod policy_tests {
    use super::*;

    #[test]
    fn policy_verify_and_escalate_roundtrip_and_fail_closed() {
        let pol_json = escalate_json_inner(
            r#"{
                "ood_rejected": false,
                "psis_k_hat": 0.85,
                "has_explicit_likelihood": true,
                "transport_frozen_before_sampling": true,
                "target_is_heavy_tailed": true,
                "base_is_heavy_tailed": true,
                "bridge_cross_fitted": true,
                "tsnpe_defensive_beta": 0.15,
                "require_exact_asymptotics": false
            }"#,
        )
        .expect("explicit escalation should succeed");
        let pol_val: Value = serde_json::from_str(&pol_json).unwrap();
        assert_eq!(pol_val["schema"], "sbi-policy/v1");
        assert_eq!(pol_val["kind"], "escalation");
        assert_eq!(pol_val["route"], "escalate_mcmc_smc");

        let receipt: Value =
            serde_json::from_str(&verify_policy_json_inner(&pol_json).unwrap()).unwrap();
        assert_eq!(receipt["status"], "ACCEPTED");
        assert_eq!(receipt["kind"], "escalation");

        // Sampler-only non_fm method claiming normalized_posterior fails closed with Lean code
        let bad_cmf = r#"{
            "schema": "sbi-policy/v1",
            "kind": "non_fm",
            "method": "conditional_mean_flow",
            "claimed_capability": "normalized_posterior",
            "base_head_normalized": false,
            "psis_gate_enabled": false,
            "base_kl_nats_x100": 0,
            "max_hybrid_kl_nats_x100": 200,
            "target_is_multimodal_bayesian": false
        }"#;
        let bad_receipt: Value =
            serde_json::from_str(&verify_policy_json_inner(bad_cmf).unwrap()).unwrap();
        assert_eq!(bad_receipt["status"], "REJECTED");
        assert_eq!(
            bad_receipt["errors"][0]["code"],
            "NONFM_CMF_MUST_BE_SAMPLER"
        );

        // Unknown field, bool-for-float, and non-object top-level JSON fail closed
        let err = escalate_json_inner(
            r#"{"ood_rejected":false,"has_explicit_likelihood":true,"transport_frozen_before_sampling":true,"target_is_heavy_tailed":false,"base_is_heavy_tailed":false,"bridge_cross_fitted":true,"extra":1}"#,
        )
        .unwrap_err();
        assert!(err.contains("unknown field"));

        let bool_float_err = escalate_json_inner(
            r#"{"ood_rejected":false,"psis_k_hat":true,"has_explicit_likelihood":true,"transport_frozen_before_sampling":true,"target_is_heavy_tailed":false,"base_is_heavy_tailed":false,"bridge_cross_fitted":true}"#,
        )
        .unwrap_err();
        assert!(bool_float_err.contains("psis_k_hat"));

        let arr_receipt: Value =
            serde_json::from_str(&verify_policy_json_inner("[]").unwrap()).unwrap();
        assert_eq!(arr_receipt["status"], "REJECTED");
        assert_eq!(arr_receipt["errors"][0]["code"], "POLICY_INVALID_KIND");
    }
}
