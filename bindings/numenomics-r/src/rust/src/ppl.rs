//! Native `extendr` bindings for Numenomics PPL v2:
//! `.num` check/format/explain/sample/audit, direct Stan/`brms` import,
//! and self-contained `.numfit` out-of-sample `predict`.

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use extendr_api::prelude::*;
use numenomics_lower::{
    InferenceMode, LooResult, NumFit, PosteriorSbcConfig, PplLaplaceOptions, PplOptimizeOptions,
    PplPathfinderOptions, PredictData, PredictKind, SampleConfig, SbcConfig, SbcMode, attach_emits,
    audit_plan, compute_loo, laplace_posterior, loo_compare, normalize_explain_dim_header,
    optimize_posterior, parse_bound_data_str, pathfinder_posterior, power_scale_sensitivity,
    predict_with_kind, replay_plan_certificates, run_posterior_sbc, run_sbc,
    sample_reduced_posterior, stacking_weights, try_count_reduced_coords, try_count_state_coords,
};
use numenomics_model::{DecisionStatus, Model, VarKind};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan_for_data,
};
use numenomics_stan_import::import_stan as stan_import_to_num;
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use serde_json::{Value, json};

fn nullable_str(value: Nullable<&str>) -> Option<&str> {
    match value {
        NotNull(v) => Some(v),
        Null => None,
    }
}

fn validate_seed(seed: f64) -> extendr_api::Result<u64> {
    if !seed.is_finite() || seed < 0.0 {
        return Err(Error::Other("seed must be a finite number >= 0".to_owned()));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(seed as u64)
}

fn ppl_normalized_explain_text(plan: &CompiledPlan, bound: &BoundData) -> String {
    let orig_dim =
        try_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);
    let reduced_dim = try_count_reduced_coords(plan, &bound.dim_sizes);
    normalize_explain_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim)
}

fn ppl_parse_bound_data(data_json: &str, model: &Model) -> std::result::Result<BoundData, String> {
    parse_bound_data_str(data_json, model)
}

fn ppl_compile_error_json(err: &CompileError) -> Value {
    let (stage, diagnostics) = match err {
        CompileError::Parse(e) => (
            "parse",
            vec![json!({ "kind": "ParseError", "message": e.to_string() })],
        ),
        CompileError::Lower(e) => (
            "lower",
            vec![json!({ "kind": "LowerError", "message": e.to_string() })],
        ),
        CompileError::Check(errs) => {
            let diags = errs
                .iter()
                .map(|e| {
                    let mut entry = json!({
                        "kind": e.kind.to_string(),
                        "span": e.span.to_string(),
                        "message": e.message,
                    });
                    if let (Some(cx_raw), Some(obj)) =
                        (&e.counterexample_json, entry.as_object_mut())
                        && let Ok(cx_val) = serde_json::from_str::<Value>(cx_raw)
                        && let Some(cx_obj) = cx_val.as_object()
                    {
                        for (k, v) in cx_obj {
                            if k != "status" {
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                    }
                    entry
                })
                .collect();
            ("check", diags)
        }
    };
    json!({ "ok": false, "stage": stage, "diagnostics": diagnostics })
}

/// Parse, lower, and Pass-0 check a `.num` source string, returning JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if JSON serialization fails.
#[extendr]
pub fn numenomics_ppl_check(source: &str, model: Nullable<&str>) -> extendr_api::Result<String> {
    let doc = match compile_source(source, &ModuleRegistry::new(), nullable_str(model)) {
        Ok(m) => {
            let hash = m.content_hash().to_hex();
            let param_count = m.vars.iter().filter(|v| v.kind == VarKind::Param).count();
            let data_count = m.vars.iter().filter(|v| v.kind == VarKind::Data).count();
            let det_count = m
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Deterministic)
                .count();
            let dims: Vec<&str> = m.dims.iter().map(|d| d.name.as_str()).collect();
            json!({
                "ok": true,
                "model": m.name,
                "module": m.module,
                "hash": hash,
                "model_hash": hash,
                "dims": dims,
                "data_vars": data_count,
                "params": param_count,
                "deterministics": det_count,
                "factors": m.factors.len(),
                "emits": m.emits.len(),
            })
        }
        Err(err) => ppl_compile_error_json(&err),
    };
    serde_json::to_string(&doc).map_err(|e| Error::Other(e.to_string()))
}

/// Canonically format a `.num` source string.
///
/// # Errors
/// Returns an `extendr_api::Error` if parsing or formatting fails.
#[extendr]
pub fn numenomics_ppl_format(source: &str) -> extendr_api::Result<String> {
    format_source(source).map_err(|e| Error::Other(e.to_string()))
}

/// Compile a `.num` model and return its RFC `explain()` report as JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if compilation, data parsing, or optimization fails.
fn explain_to_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    opt: u8,
) -> std::result::Result<String, String> {
    let m = compile_source(source, &ModuleRegistry::new(), model).map_err(|e| e.to_string())?;
    let bound = if data_json.trim().is_empty() {
        BoundData::new()
    } else {
        ppl_parse_bound_data(data_json, &m)?
    };
    let dim_sizes = &bound.dim_sizes;
    let t0 = Instant::now();
    let plan = compile_plan_for_data(
        &m,
        CompileOptions {
            optimize: opt,
            certified: true,
            ..CompileOptions::default()
        },
        Some(&bound),
    )
    .map_err(|e| e.to_string())?;
    let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    let (certs, _) = replay_plan_certificates(&plan)?;
    let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, dim_sizes);
    let explain_text =
        normalize_explain_dim_header(&plan.explain(dim_sizes), orig_dim, reduced_dim);
    let mut cert_digests: BTreeMap<(u8, String), VecDeque<String>> = BTreeMap::new();
    for step in plan.certificate_steps() {
        cert_digests
            .entry((step.pass, step.certificate.rule_id.clone()))
            .or_default()
            .push_back(step.certificate.digest.to_hex());
    }
    let decisions: Vec<Value> = plan
        .decisions
        .iter()
        .map(|d| {
            let status = match d.status {
                DecisionStatus::Fired => "fired",
                DecisionStatus::Refused => "refused",
                DecisionStatus::Skipped => "skipped",
            };
            let rule_str = d.rule.to_string();
            let cert_digest = if d.status == DecisionStatus::Fired {
                cert_digests
                    .get_mut(&(d.pass, rule_str.clone()))
                    .and_then(VecDeque::pop_front)
            } else {
                None
            };
            json!({
                "pass": d.pass,
                "rule": rule_str,
                "status": status,
                "reason": d.reason,
                "predicted_cost": d.predicted_cost,
                "certificate_digest": cert_digest,
            })
        })
        .collect();
    let doc = json!({
        "model": m.name,
        "optimize": opt,
        "model_hash": plan.model_hash.to_hex(),
        "orig_dim": orig_dim,
        "reduced_dim": reduced_dim,
        "compile_us": compile_us,
        "certificates_verified": certs.len(),
        "explain": explain_text,
        "decisions": decisions,
    });
    serde_json::to_string(&doc).map_err(|e| e.to_string())
}

#[extendr]
pub fn numenomics_ppl_explain(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    optimize: i32,
) -> extendr_api::Result<String> {
    let opt = u8::try_from(optimize)
        .ok()
        .filter(|&v| v <= 7)
        .ok_or_else(|| Error::Other("optimize must be an integer in 0..=7".to_owned()))?;
    explain_to_json(source, data_json, nullable_str(model), opt).map_err(Error::Other)
}

/// Compile, certify, sample via default Cascade engine, and return a serialized `numfit/v1` JSON artifact.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, certificate, or sampling failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_sample(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    chains: i32,
    warmup: i32,
    draws: i32,
    seed: f64,
) -> extendr_api::Result<String> {
    numenomics_ppl_sample_with_mode(
        source, data_json, model, "cascade", chains, warmup, draws, seed,
    )
}

/// Compile, certify, and run inference under an explicit `mode` (`"cascade"`, `"nuts"`,
/// `"pathfinder"`, `"laplace"`, or `"optimize"`), returning a serialized `numfit/v1` JSON artifact.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, certificate, or inference failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_sample_with_mode(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    mode: &str,
    chains: i32,
    warmup: i32,
    draws: i32,
    seed: f64,
) -> extendr_api::Result<String> {
    let inf_mode = InferenceMode::parse(mode).map_err(Error::Other)?;
    let n_chains =
        usize::try_from(chains).map_err(|_| Error::Other("chains must be >= 1".to_owned()))?;
    let n_warmup =
        usize::try_from(warmup).map_err(|_| Error::Other("warmup must be >= 0".to_owned()))?;
    let n_draws =
        usize::try_from(draws).map_err(|_| Error::Other("draws must be >= 1".to_owned()))?;
    let seed_u = validate_seed(seed)?;

    let canonical = format_source(source).map_err(|e| Error::Other(e.to_string()))?;
    let m = compile_source(&canonical, &ModuleRegistry::new(), nullable_str(model))
        .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
        .map_err(|e| Error::Other(e.to_string()))?;
    let (certs, _) = replay_plan_certificates(&plan).map_err(Error::Other)?;
    let explain_text = ppl_normalized_explain_text(&plan, &bound);
    let model_hash = plan.model_hash.to_hex();
    let dim_sizes = bound.dim_sizes.clone();
    let posterior = ReducedPosterior::bind(plan, &bound).map_err(Error::Other)?;
    let cfg = SampleConfig {
        n_chains,
        n_warmup,
        n_draws,
        seed: seed_u,
    };
    let (mut output, meta) =
        sample_reduced_posterior(&posterior, Some(&bound), &cfg, &m.name, inf_mode)
            .map_err(Error::Other)?;
    let effective_cfg = if inf_mode == InferenceMode::Optimize {
        SampleConfig {
            n_chains: 1,
            n_warmup: 0,
            n_draws: 1,
            seed: seed_u,
        }
    } else {
        cfg
    };
    attach_emits(&m, &bound, &effective_cfg, &mut output).map_err(Error::Other)?;
    let fit = NumFit::from_sample_result(
        m.name,
        model_hash,
        canonical,
        dim_sizes,
        explain_text,
        certs.len(),
        &effective_cfg,
        &output,
    )
    .map_err(Error::Other)?
    .with_engine_meta(&meta);
    fit.to_json_string().map_err(Error::Other)
}

/// Compute an L-BFGS MAP (`jacobian = TRUE`) or constrained penalized-MLE (`jacobian = FALSE`)
/// point estimate, returning serialized `OptimizeResult` JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, or optimization failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_optimize(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    jacobian: bool,
    max_iters: i32,
    grad_tol: f64,
    seed: f64,
) -> extendr_api::Result<String> {
    let max_it = usize::try_from(max_iters)
        .map_err(|_| Error::Other("max_iters must be >= 0".to_owned()))?;
    let seed_u = validate_seed(seed)?;
    let canonical = format_source(source).map_err(|e| Error::Other(e.to_string()))?;
    let m = compile_source(&canonical, &ModuleRegistry::new(), nullable_str(model))
        .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
        .map_err(|e| Error::Other(e.to_string()))?;
    let (certs, _) = replay_plan_certificates(&plan).map_err(Error::Other)?;
    let posterior = ReducedPosterior::bind(plan, &bound).map_err(Error::Other)?;
    let defaults = PplOptimizeOptions::default();
    let opts = PplOptimizeOptions {
        jacobian,
        max_iters: if max_it == 0 {
            defaults.max_iters
        } else {
            max_it
        },
        grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
            grad_tol
        } else {
            defaults.grad_tol
        },
        seed: seed_u,
    };
    let res =
        optimize_posterior(&m, &posterior, &bound, certs.len(), &opts).map_err(Error::Other)?;
    serde_json::to_string(&res).map_err(|e| Error::Other(e.to_string()))
}

/// Compute a Laplace Gaussian approximation at the MAP mode, returning serialized `numfit/v1` JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, or Laplace failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_laplace(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    draws: i32,
    max_iters: i32,
    grad_tol: f64,
    seed: f64,
) -> extendr_api::Result<String> {
    let n_draws =
        usize::try_from(draws).map_err(|_| Error::Other("draws must be >= 1".to_owned()))?;
    let max_it = usize::try_from(max_iters)
        .map_err(|_| Error::Other("max_iters must be >= 0".to_owned()))?;
    let seed_u = validate_seed(seed)?;
    let canonical = format_source(source).map_err(|e| Error::Other(e.to_string()))?;
    let m = compile_source(&canonical, &ModuleRegistry::new(), nullable_str(model))
        .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
        .map_err(|e| Error::Other(e.to_string()))?;
    let (certs, _) = replay_plan_certificates(&plan).map_err(Error::Other)?;
    let explain_text = ppl_normalized_explain_text(&plan, &bound);
    let posterior = ReducedPosterior::bind(plan, &bound).map_err(Error::Other)?;
    let defaults = PplLaplaceOptions::default();
    let opts = PplLaplaceOptions {
        n_draws,
        seed: seed_u,
        max_iters: if max_it == 0 {
            defaults.max_iters
        } else {
            max_it
        },
        grad_tol: if grad_tol.is_finite() && grad_tol > 0.0 {
            grad_tol
        } else {
            defaults.grad_tol
        },
    };
    let (fit, _, _) = laplace_posterior(
        &m,
        &canonical,
        &posterior,
        &bound,
        explain_text,
        certs.len(),
        &opts,
    )
    .map_err(Error::Other)?;
    fit.to_json_string().map_err(Error::Other)
}

/// Run multi-path Pathfinder with PSIS resampling, returning serialized `numfit/v1` JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, or Pathfinder failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_pathfinder(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    paths: i32,
    draws: i32,
    draws_per_path: i32,
    max_evals_per_path: i32,
    seed: f64,
) -> extendr_api::Result<String> {
    let n_paths =
        usize::try_from(paths).map_err(|_| Error::Other("paths must be >= 0".to_owned()))?;
    let n_draws =
        usize::try_from(draws).map_err(|_| Error::Other("draws must be >= 1".to_owned()))?;
    let dpp = usize::try_from(draws_per_path)
        .map_err(|_| Error::Other("draws_per_path must be >= 0".to_owned()))?;
    let mep = usize::try_from(max_evals_per_path)
        .map_err(|_| Error::Other("max_evals_per_path must be >= 0".to_owned()))?;
    let seed_u = validate_seed(seed)?;
    let canonical = format_source(source).map_err(|e| Error::Other(e.to_string()))?;
    let m = compile_source(&canonical, &ModuleRegistry::new(), nullable_str(model))
        .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
        .map_err(|e| Error::Other(e.to_string()))?;
    let (certs, _) = replay_plan_certificates(&plan).map_err(Error::Other)?;
    let explain_text = ppl_normalized_explain_text(&plan, &bound);
    let posterior = ReducedPosterior::bind(plan, &bound).map_err(Error::Other)?;
    let defaults = PplPathfinderOptions::default();
    let opts = PplPathfinderOptions {
        n_paths: if n_paths == 0 {
            defaults.n_paths
        } else {
            n_paths
        },
        n_draws,
        draws_per_path: dpp,
        max_evals_per_path: mep,
        seed: seed_u,
    };
    let (fit, _, _) = pathfinder_posterior(
        &m,
        &canonical,
        &posterior,
        &bound,
        explain_text,
        certs.len(),
        &opts,
    )
    .map_err(Error::Other)?;
    fit.to_json_string().map_err(Error::Other)
}

fn validate_usize_arg(value: f64, name: &str, min: usize) -> extendr_api::Result<usize> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return Err(Error::Other(format!(
            "{name} must be a finite integer >= {min}"
        )));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = value as usize;
    if n < min {
        return Err(Error::Other(format!("{name} must be >= {min}")));
    }
    Ok(n)
}

fn ppl_parse_primed_bounds(
    json: &str,
) -> std::result::Result<BTreeMap<String, (f64, f64)>, String> {
    let mut bounds = BTreeMap::new();
    let trimmed = json.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(bounds);
    }
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid primed_bounds JSON: {e}"))?;
    if val.is_null() {
        return Ok(bounds);
    }
    let obj = val.as_object().ok_or_else(|| {
        "primed_bounds JSON must be an object mapping param -> [lo, hi]".to_owned()
    })?;
    for (param, entry) in obj {
        let arr = entry
            .as_array()
            .ok_or_else(|| format!("primed_bounds.{param} must be a 2-element array [lo, hi]"))?;
        if arr.len() != 2 {
            return Err(format!(
                "primed_bounds.{param} must have exactly 2 elements [lo, hi], got {}",
                arr.len()
            ));
        }
        let lo = arr[0]
            .as_f64()
            .ok_or_else(|| format!("primed_bounds.{param}[0] must be a finite number"))?;
        let hi = arr[1]
            .as_f64()
            .ok_or_else(|| format!("primed_bounds.{param}[1] must be a finite number"))?;
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            return Err(format!(
                "primed_bounds.{param} must be finite with lo <= hi, got [{lo}, {hi}]"
            ));
        }
        bounds.insert(param.clone(), (lo, hi));
    }
    Ok(bounds)
}

/// Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior & Posterior SBC).
///
/// # Errors
/// Returns an `extendr_api::Error` on invalid arguments, compilation, data binding,
/// primed rejection exhaustion, or SBC execution failures.
#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn numenomics_ppl_sbc(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
    sims: f64,
    chains: f64,
    warmup: f64,
    draws: f64,
    seed: f64,
    primed_bounds_json: Nullable<&str>,
    mode: &str,
) -> extendr_api::Result<String> {
    let n_sims = validate_usize_arg(sims, "sims", 1)?;
    let n_chains = validate_usize_arg(chains, "chains", 1)?;
    let n_warmup = validate_usize_arg(warmup, "warmup", 0)?;
    let n_draws = validate_usize_arg(draws, "draws", 1)?;
    let seed_u = validate_seed(seed)?;
    let sbc_mode = if mode.eq_ignore_ascii_case("prior") {
        SbcMode::Prior
    } else if mode.eq_ignore_ascii_case("posterior") {
        SbcMode::Posterior
    } else {
        return Err(Error::Other(format!(
            "invalid SBC mode `{mode}`; expected \"prior\" or \"posterior\""
        )));
    };

    let m = compile_source(source, &ModuleRegistry::new(), nullable_str(model))
        .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let primed_bounds = match nullable_str(primed_bounds_json) {
        Some(raw) => ppl_parse_primed_bounds(raw).map_err(Error::Other)?,
        None => BTreeMap::new(),
    };
    let sample = SampleConfig {
        n_chains,
        n_warmup,
        n_draws,
        seed: seed_u,
    };
    let report = match sbc_mode {
        SbcMode::Prior => {
            let cfg = SbcConfig {
                n_sims,
                sample,
                primed_bounds,
                ..SbcConfig::default()
            };
            run_sbc(&m, &bound, &cfg).map_err(Error::Other)?
        }
        SbcMode::Posterior => {
            if !primed_bounds.is_empty() {
                return Err(Error::Other(
                    "primed_bounds is only supported in prior SBC mode (mode = \"prior\")"
                        .to_owned(),
                ));
            }
            let post_cfg = PosteriorSbcConfig {
                n_sims,
                baseline_sample: sample.clone(),
                refit_sample: sample,
                ..PosteriorSbcConfig::default()
            };
            run_posterior_sbc(&m, &bound, &post_cfg).map_err(Error::Other)?
        }
    };
    serde_json::to_string(&report).map_err(|e| Error::Other(e.to_string()))
}

/// Replay rewrite certificates and run the differential Bayes-factorization audit.
///
/// # Errors
/// Returns an `extendr_api::Error` on compilation, data binding, or certificate verification failures.
#[extendr]
pub fn numenomics_ppl_audit(
    source: &str,
    data_json: &str,
    model: Nullable<&str>,
) -> extendr_api::Result<String> {
    let m = compile_source(source, &ModuleRegistry::new(), nullable_str(model))
        .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
        .map_err(|e| Error::Other(e.to_string()))?;
    let report = audit_plan(&plan, &bound).map_err(Error::Other)?;
    serde_json::to_string(&report).map_err(|e| Error::Other(e.to_string()))
}

/// Translate supported Stan / `brms` `.stan` code into canonical `.num` and IR metadata JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if the Stan program cannot be parsed or translated.
#[extendr]
pub fn numenomics_ppl_import_stan(
    stan_source: &str,
    module_name: Nullable<&str>,
    model_name: Nullable<&str>,
) -> extendr_api::Result<String> {
    let imported = stan_import_to_num(
        stan_source,
        nullable_str(model_name).unwrap_or("stan_model"),
        nullable_str(module_name),
    )
    .map_err(|e| Error::Other(e.to_string()))?;
    let doc = json!({
        "model_name": imported.model.name,
        "module": imported.model.module,
        "model_hash": imported.model.content_hash().to_hex(),
        "num_source": imported.num_source,
        "warnings": imported.warnings,
        "evidence": "assumed:stan-import",
    });
    serde_json::to_string(&doc).map_err(|e| Error::Other(e.to_string()))
}

/// Run out-of-sample posterior prediction (`linpred`, `epred`, or `predict`) from a `numfit/v1` artifact.
///
/// # Errors
/// Returns an `extendr_api::Error` if fit/newdata JSON is invalid, `kind` is unknown, or prediction fails.
#[extendr]
pub fn numenomics_ppl_predict(
    fit_json: &str,
    newdata_json: &str,
    seed: f64,
    kind: &str,
) -> extendr_api::Result<String> {
    let seed_u = validate_seed(seed)?;
    let pred_kind = PredictKind::parse(kind).map_err(Error::Other)?;
    let fit = NumFit::from_json_str(fit_json).map_err(Error::Other)?;
    let m = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|e| Error::Other(e.to_string()))?;
    let newdata = PredictData::from_json_str(newdata_json, &m).map_err(Error::Other)?;
    let pred = predict_with_kind(&fit, &newdata, pred_kind, seed_u).map_err(Error::Other)?;
    serde_json::to_string(&pred).map_err(|e| Error::Other(e.to_string()))
}

fn ppl_parse_named_loos(
    named_loos_json: &str,
) -> std::result::Result<Vec<(String, LooResult)>, String> {
    let val: Value = serde_json::from_str(named_loos_json)
        .map_err(|e| format!("invalid named_loos JSON: {e}"))?;
    match val {
        Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (name, entry) in map {
                let loo: LooResult = serde_json::from_value(entry)
                    .map_err(|e| format!("invalid LooResult for model `{name}`: {e}"))?;
                out.push((name, loo));
            }
            Ok(out)
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.into_iter().enumerate() {
                let mut obj = item.as_object().cloned().ok_or_else(|| {
                    format!("named_loos[{idx}] must be an object with `name` and `loo`")
                })?;
                let name = obj
                    .remove("name")
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .ok_or_else(|| format!("named_loos[{idx}] missing string field `name`"))?;
                let loo_val = obj
                    .remove("loo")
                    .ok_or_else(|| format!("named_loos[{idx}] missing object field `loo`"))?;
                let loo: LooResult = serde_json::from_value(loo_val)
                    .map_err(|e| format!("invalid LooResult for model `{name}`: {e}"))?;
                out.push((name, loo));
            }
            Ok(out)
        }
        other => Err(format!(
            "named_loos JSON must be an object or array of {{name, loo}}, got {other}"
        )),
    }
}

/// Compute PSIS-LOO-CV and WAIC diagnostics from a serialized `numfit/v1` artifact and data JSON.
///
/// # Errors
/// Returns an `extendr_api::Error` if fit/data JSON is invalid, compilation fails, or LOO fails.
#[extendr]
pub fn numenomics_ppl_loo(fit_json: &str, data_json: &str) -> extendr_api::Result<String> {
    let fit = NumFit::from_json_str(fit_json).map_err(Error::Other)?;
    let m = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let res = compute_loo(&fit, &bound).map_err(Error::Other)?;
    serde_json::to_string(&res).map_err(|e| Error::Other(e.to_string()))
}

/// Compare multiple PSIS-LOO results and compute Yao et al. (2018) Bayesian stacking weights.
///
/// # Errors
/// Returns an `extendr_api::Error` if `named_loos_json` is invalid or models are incompatible.
#[extendr]
pub fn numenomics_ppl_loo_compare(named_loos_json: &str) -> extendr_api::Result<String> {
    let named = ppl_parse_named_loos(named_loos_json).map_err(Error::Other)?;
    let compare_refs: Vec<(&str, &LooResult)> = named
        .iter()
        .map(|(name, res)| (name.as_str(), res))
        .collect();
    let loo_refs: Vec<&LooResult> = named.iter().map(|(_, res)| res).collect();
    let comparison = loo_compare(&compare_refs).map_err(Error::Other)?;
    let weights = stacking_weights(&loo_refs).map_err(Error::Other)?;
    let weight_map: BTreeMap<String, f64> = named
        .iter()
        .zip(weights)
        .map(|((name, _), w)| (name.clone(), w))
        .collect();
    let doc = json!({
        "comparison": comparison,
        "stacking_weights": weight_map,
    });
    serde_json::to_string(&doc).map_err(|e| Error::Other(e.to_string()))
}

/// Compute Kallioinen et al. (2024) `priorsense` power-scaling sensitivity diagnostics.
///
/// # Errors
/// Returns an `extendr_api::Error` if `alpha <= 1.0`, JSON is invalid, or evaluation fails.
#[extendr]
pub fn numenomics_ppl_priorsense(
    fit_json: &str,
    data_json: &str,
    alpha: f64,
) -> extendr_api::Result<String> {
    let fit = NumFit::from_json_str(fit_json).map_err(Error::Other)?;
    let m = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|e| Error::Other(e.to_string()))?;
    let bound = ppl_parse_bound_data(data_json, &m).map_err(Error::Other)?;
    let res = power_scale_sensitivity(&fit, &bound, alpha).map_err(Error::Other)?;
    serde_json::to_string(&res).map_err(|e| Error::Other(e.to_string()))
}

/// Bind a typed columnar tabular JSON payload against a `.num` model's declared data signature.
///
/// # Errors
/// Returns an `extendr_api::Error` on model compile, missing/NA/NaN, type, support,
/// or contrast-coding validation failures.
#[extendr]
pub fn numenomics_ppl_bind_tabular(
    tabular_json: &str,
    source: &str,
    model: Nullable<&str>,
    column_map_json: Nullable<&str>,
) -> extendr_api::Result<String> {
    numenomics_lower::bind_tabular_payload_json(
        tabular_json,
        source,
        nullable_str(model),
        nullable_str(column_map_json),
    )
    .map_err(Error::Other)
}

/// Bind a typed columnar tabular JSON payload as out-of-sample `newdata` for `predict`.
///
/// # Errors
/// Returns an `extendr_api::Error` on fit/model compile, missing/NA/NaN, type, or
/// contrast-coding validation failures.
#[extendr]
pub fn numenomics_ppl_bind_tabular_predict(
    fit_json: &str,
    tabular_json: &str,
    column_map_json: Nullable<&str>,
    known_encodings_json: Nullable<&str>,
) -> extendr_api::Result<String> {
    numenomics_lower::bind_tabular_predict_payload_json(
        fit_json,
        tabular_json,
        nullable_str(column_map_json),
        nullable_str(known_encodings_json),
    )
    .map_err(Error::Other)
}

extendr_module! {
    mod ppl;
    fn numenomics_ppl_check;
    fn numenomics_ppl_format;
    fn numenomics_ppl_explain;
    fn numenomics_ppl_sample;
    fn numenomics_ppl_sample_with_mode;
    fn numenomics_ppl_optimize;
    fn numenomics_ppl_laplace;
    fn numenomics_ppl_pathfinder;
    fn numenomics_ppl_sbc;
    fn numenomics_ppl_audit;
    fn numenomics_ppl_import_stan;
    fn numenomics_ppl_predict;
    fn numenomics_ppl_loo;
    fn numenomics_ppl_loo_compare;
    fn numenomics_ppl_priorsense;
    fn numenomics_ppl_bind_tabular;
    fn numenomics_ppl_bind_tabular_predict;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r_bound_data_parses_2d_json_matrix_and_audits_and_samples() {
        let src = r"model linreg_mat[Obs, K](X: real[Obs, K], y: real[Obs]) {
    beta: real[K] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    mu = X @ beta
    plate i in Obs {
        observe y[i] ~ normal(mu[i], sigma)
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile model");
        // Matches `jsonlite::toJSON(..., matrix = "rowmajor")` for an R 3x2 `matrix()`.
        let data_json =
            r#"{"dims":{"Obs":3,"K":2},"X":[[1.0,2.0],[3.0,4.0],[5.0,6.0]],"y":[1.5,3.5,5.5]}"#;
        let bound = ppl_parse_bound_data(data_json, &model).expect("2D JSON matrix must parse");
        assert_eq!(
            bound.reals.get("X").map(Vec::as_slice),
            Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..])
        );
        assert_eq!(bound.dim_sizes.get("Obs"), Some(&3));
        assert_eq!(bound.dim_sizes.get("K"), Some(&2));

        let plan =
            compile_plan_for_data(&model, CompileOptions::default(), None).expect("compile plan");
        let audit = audit_plan(&plan, &bound).expect("audit with 2D matrix");
        assert!(audit.passed, "audit must pass: {audit:?}");

        let post = ReducedPosterior::bind(plan, &bound).expect("bind posterior");
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 20,
            n_draws: 20,
            seed: 42,
        };
        let (out, _meta) = sample_reduced_posterior(
            &post,
            Some(&bound),
            &cfg,
            &model.name,
            InferenceMode::Cascade,
        )
        .expect("sample with 2D matrix");
        assert_eq!(out.total_draws, 40);

        // Ragged 2D array must still fail closed.
        let ragged = r#"{"dims":{"Obs":2,"K":2},"X":[[1.0,2.0],[3.0]],"y":[1.0,2.0]}"#;
        let err = ppl_parse_bound_data(ragged, &model).expect_err("ragged 2D matrix must fail");
        assert!(err.contains("ragged") || err.contains("shape"), "{err}");

        // Transposed / wrong-shape 2D matrix must fail closed.
        let wrong_shape =
            r#"{"dims":{"Obs":3,"K":2},"X":[[1.0,2.0,3.0],[4.0,5.0,6.0]],"y":[1.0,2.0,3.0]}"#;
        let err =
            ppl_parse_bound_data(wrong_shape, &model).expect_err("wrong-shape 2D matrix must fail");
        assert!(err.contains("shape"), "{err}");
    }

    #[test]
    fn r_explain_reports_unconstrained_structured_reduced_dim_certs_and_v010_digests() {
        let structured_src = r"
model structured_dims[K5, K4, K3]() {
    p: simplex[K5] ~ dirichlet(ones(K5))
    L: chol_corr[K4] ~ lkj_corr_chol(2.0)
    S: spd[K3] ~ flat()
    z: zero_sum[K5] ~ normal(0.0, 1.0)
}
";
        let structured_data = r#"{"dims":{"K5":5,"K4":4,"K3":3}}"#;
        let raw = explain_to_json(structured_src, structured_data, None, 6).expect("explain");
        let doc: Value = serde_json::from_str(&raw).expect("json");
        assert_eq!(doc["orig_dim"], 35);
        assert_eq!(doc["reduced_dim"], 20);
        assert_eq!(doc["certificates_verified"], 0);

        let conj_src = r"
model efron_morris[N](at_bats: int[N], hits: int[N]) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)
    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
";
        let conj_data = r#"{"dims":{"N":4},"at_bats":[45,45,45,45],"hits":[18,17,16,15]}"#;
        let conj_raw = explain_to_json(conj_src, conj_data, None, 6).expect("conj explain");
        let conj_doc: Value = serde_json::from_str(&conj_raw).expect("conj json");
        assert_eq!(conj_doc["orig_dim"], 6);
        assert_eq!(conj_doc["reduced_dim"], 2);
        assert_eq!(conj_doc["certificates_verified"], 1);
        let decisions = conj_doc["decisions"].as_array().expect("decisions");
        let conj_dec = decisions
            .iter()
            .find(|d| d["rule"] == "pass4.conjugate_beta_binomial" && d["status"] == "fired")
            .expect("expected fired pass4.conjugate_beta_binomial decision");
        let digest = conj_dec["certificate_digest"]
            .as_str()
            .expect("expected non-null certificate_digest");
        assert_eq!(digest.len(), 64, "expected 64-hex digest, got {digest}");
    }
}
