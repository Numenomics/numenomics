//! Native `extendr` bindings for Numenomics PPL v2:
//! `.num` check/format/explain/sample/audit, direct Stan/`brms` import,
//! and self-contained `.numfit` out-of-sample `predict`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use extendr_api::prelude::*;
use numenomics_cert::{
    RULE_FP_STABILIZE, RULE_HMM_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV,
    RULE_NON_CENTER,
};
use numenomics_lower::{
    LooResult, NumFit, PosteriorSbcConfig, PredictData, PredictKind, SampleConfig, SbcConfig,
    SbcMode, compute_loo, loo_compare, power_scale_sensitivity, predict_with_kind,
    run_posterior_sbc, run_sbc, sample_posterior, stacking_weights,
};
use numenomics_model::{
    Atom, BijectorKind, DecisionStatus, DimId, Dtype, ExprId, ExprKind, Literal, Model, Outcome,
    Posterior, Size, Support, VarDecl, VarKind,
};
use numenomics_passes::{BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan as stan_import_to_num;
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use serde_json::{Value, json};

const PPL_AUDIT_TOL: f64 = 1e-10;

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

fn ppl_parse_bound_data(data_json: &str, model: &Model) -> std::result::Result<BoundData, String> {
    let val: Value =
        serde_json::from_str(data_json).map_err(|e| format!("invalid data JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON data root must be an object".to_owned())?;
    let mut bound = BoundData::new();
    if let Some(dims_val) = obj.get("dims") {
        let dims_obj = dims_val
            .as_object()
            .ok_or_else(|| "JSON field `dims` must be an object".to_owned())?;
        for (k, v) in dims_obj {
            let n = v
                .as_u64()
                .ok_or_else(|| format!("expected non-negative integer for `dims.{k}`"))?;
            let size =
                usize::try_from(n).map_err(|_| format!("integer overflow for `dims.{k}`"))?;
            bound.dim_sizes.insert(k.clone(), size);
        }
    }
    for (key, item) in obj {
        if key == "dims" {
            continue;
        }
        let is_int = model
            .var_by_name(key)
            .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_)));
        let is_dyn_dim = model.dims.iter().any(|d| match &d.size {
            Size::Dynamic(dn) => dn == key || d.name == *key,
            Size::Static(_) => false,
        });
        match item {
            Value::Array(arr) => {
                if is_int {
                    let mut ints = Vec::with_capacity(arr.len());
                    for (i, e) in arr.iter().enumerate() {
                        ints.push(
                            e.as_i64()
                                .ok_or_else(|| format!("expected integer for `{key}[{i}]`"))?,
                        );
                    }
                    bound.ints.insert(key.clone(), ints);
                } else {
                    let mut reals = Vec::with_capacity(arr.len());
                    for (i, e) in arr.iter().enumerate() {
                        let f = e
                            .as_f64()
                            .ok_or_else(|| format!("expected number for `{key}[{i}]`"))?;
                        if !f.is_finite() {
                            return Err(format!("non-finite number for `{key}[{i}]`"));
                        }
                        reals.push(f);
                    }
                    bound.reals.insert(key.clone(), reals);
                }
            }
            Value::Number(_) => {
                if is_dyn_dim && model.var_by_name(key).is_none() {
                    let n = item
                        .as_u64()
                        .ok_or_else(|| format!("expected non-negative integer for `{key}`"))?;
                    let size =
                        usize::try_from(n).map_err(|_| format!("integer overflow for `{key}`"))?;
                    bound.dim_sizes.insert(key.clone(), size);
                } else if is_int {
                    let v = item
                        .as_i64()
                        .ok_or_else(|| format!("expected integer for `{key}`"))?;
                    bound.ints.insert(key.clone(), vec![v]);
                } else {
                    let f = item
                        .as_f64()
                        .ok_or_else(|| format!("expected number for `{key}`"))?;
                    if !f.is_finite() {
                        return Err(format!("non-finite number for `{key}`"));
                    }
                    bound.reals.insert(key.clone(), vec![f]);
                }
            }
            other => {
                return Err(format!(
                    "unsupported JSON value for `{key}`: expected number or array, got {other}"
                ));
            }
        }
    }
    Ok(bound)
}

fn ppl_count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod *= ppl_resolve_dim_len(model, did, dim_sizes);
        }
        total += prod;
    }
    total
}

fn ppl_resolve_dim_len(model: &Model, dim_id: DimId, dim_sizes: &BTreeMap<String, usize>) -> usize {
    let Some(d) = model.dim(dim_id) else {
        return 1;
    };
    match &d.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => dim_sizes.get(name).copied().unwrap_or(1),
    }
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

fn ppl_eval_const_bound(plan: &CompiledPlan, expr: ExprId) -> std::result::Result<f64, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(*v as f64),
        other => Err(format!("non-constant support bound in audit: {other:?}")),
    }
}

fn ppl_constrain_to_unconstrained(
    plan: &CompiledPlan,
    theta: &[f64],
) -> std::result::Result<(Vec<f64>, f64), String> {
    let mut u = theta.to_vec();
    let mut total_log_jac = 0.0_f64;
    for bt in &plan.bijectors {
        let Some((idx, _)) = plan
            .post_constrained
            .state_vars
            .iter()
            .enumerate()
            .find(|(_, v)| v.id == bt.var)
        else {
            continue;
        };
        let x = theta[idx];
        match bt.bijector {
            BijectorKind::Identity => {}
            BijectorKind::LowerExp { lower } => {
                let lo = ppl_eval_const_bound(plan, lower)?;
                let q = (x - lo).ln();
                if !q.is_finite() {
                    return Err(format!("probe value {x} not above lower bound {lo}"));
                }
                u[idx] = q;
                total_log_jac += q;
            }
            BijectorKind::UpperNegExp { upper } => {
                let hi = ppl_eval_const_bound(plan, upper)?;
                let q = (hi - x).ln();
                if !q.is_finite() {
                    return Err(format!("probe value {x} not below upper bound {hi}"));
                }
                u[idx] = q;
                total_log_jac += q;
            }
            BijectorKind::IntervalLogit { lower, upper } => {
                let lo = ppl_eval_const_bound(plan, lower)?;
                let hi = ppl_eval_const_bound(plan, upper)?;
                let width = hi - lo;
                let s = (x - lo) / width;
                if s <= 0.0 || s >= 1.0 {
                    return Err(format!("probe value {x} not strictly inside ({lo}, {hi})"));
                }
                u[idx] = (s / (1.0 - s)).ln();
                total_log_jac += width.ln() + s.ln() + (1.0 - s).ln();
            }
            ref other => {
                return Err(format!("unsupported bijector {other:?} in audit"));
            }
        }
    }
    Ok((u, total_log_jac))
}

fn ppl_normal_logpdf(x: f64, mean: f64, sd: f64) -> f64 {
    let z = (x - mean) / sd;
    -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * z * z
}

fn ppl_differential_audit(
    plan: &CompiledPlan,
    bound: &BoundData,
) -> std::result::Result<f64, String> {
    let posterior = ReducedPosterior::bind(plan.clone(), bound)?;
    let ref_data = DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    };
    let interp = RefInterpreter::new(&plan.model);

    let vars = &plan.post_constrained.state_vars;
    let mut probes = [const { Vec::new() }; 3];
    for (v_idx, var) in vars.iter().enumerate() {
        for (p_idx, probe) in probes.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let offset = 0.35 * (p_idx as f64) + 0.17 * ((v_idx % 4) as f64);
            let val = match var.ty.support {
                Support::Real => {
                    let base = match p_idx {
                        0 => 0.25,
                        1 => -0.65,
                        _ => 1.15,
                    };
                    base + 0.1 * offset
                }
                Support::Lower(lo) => ppl_eval_const_bound(plan, lo)? + 0.65 + offset,
                Support::Upper(hi) => ppl_eval_const_bound(plan, hi)? - 0.65 - offset,
                Support::Interval(lo, hi) => {
                    let lo_v = ppl_eval_const_bound(plan, lo)?;
                    let hi_v = ppl_eval_const_bound(plan, hi)?;
                    let frac = match p_idx {
                        0 => 0.25,
                        1 => 0.5,
                        _ => 0.75,
                    };
                    lo_v + frac * (hi_v - lo_v)
                }
                ref other => {
                    return Err(format!(
                        "unsupported support {other:?} for audit probe on `{}`",
                        var.name
                    ));
                }
            };
            probe.push(val);
        }
    }

    let d = posterior.layout().total_dim;
    let mut grad = vec![0.0_f64; d];
    let mut evaluator = posterior.evaluator();
    let mut max_disc = 0.0_f64;

    for probe_theta in &probes {
        let (q, total_log_jac) = if posterior.layout().unconstrained {
            ppl_constrain_to_unconstrained(plan, probe_theta)?
        } else {
            (probe_theta.clone(), 0.0)
        };
        let logp_marg = match evaluator.value_grad(&q, &mut grad) {
            Outcome::Finite(v) => v - total_log_jac,
            Outcome::OutsideSupport => {
                return Err("audit probe landed outside support".to_owned());
            }
            Outcome::Fault { kind, message, .. } => {
                return Err(format!("reduced evaluator fault ({kind}): {message}"));
            }
        };

        let mut block_moments = Vec::with_capacity(plan.eliminations.len());
        for b_idx in 0..plan.eliminations.len() {
            block_moments.push(posterior.conditional_moments(&q, b_idx)?);
        }

        for z_shift in [0.0_f64, 0.75_f64, -1.3_f64] {
            let mut ref_params = ParamEnv::new();
            for (var, &val) in vars.iter().zip(probe_theta) {
                ref_params.reals.insert(var.name.clone(), vec![val]);
            }
            let mut logp_cond = 0.0_f64;
            for (b_idx, elim) in plan.eliminations.iter().enumerate() {
                let moments = &block_moments[b_idx];
                let mut alpha = Vec::with_capacity(moments.len());
                for (g, &(m, s)) in moments.iter().enumerate() {
                    let sign = if g % 2 == 0 { 1.0 } else { -1.0 };
                    #[allow(clippy::cast_precision_loss)]
                    let wave = 0.35 * ((g % 5) as f64 - 2.0);
                    let a = m + s * (z_shift * sign + wave);
                    logp_cond += ppl_normal_logpdf(a, m, s);
                    alpha.push(a);
                }
                ref_params.reals.insert(elim.eliminated_name.clone(), alpha);
            }
            let logp_ref = match interp.eval_log_density(&ref_data, &ref_params) {
                Outcome::Finite(v) => v,
                Outcome::OutsideSupport => {
                    return Err("Reference Interpreter reported OutsideSupport at probe".to_owned());
                }
                Outcome::Fault { kind, message, .. } => {
                    return Err(format!("Reference Interpreter fault ({kind}): {message}"));
                }
            };
            let disc = (logp_ref - (logp_marg + logp_cond)).abs();
            if !disc.is_finite() {
                return Err("non-finite audit discrepancy".to_owned());
            }
            if disc > max_disc {
                max_disc = disc;
            }
        }
    }

    Ok(max_disc)
}

fn ppl_verify_plan_certs(plan: &CompiledPlan) -> std::result::Result<Vec<Value>, String> {
    let steps = plan
        .replay_certificates()
        .map_err(|e| format!("certificate verification failed: {e}"))?;
    Ok(steps
        .into_iter()
        .map(|step| {
            json!({
                "pass": step.pass,
                "rule_id": step.certificate.rule_id,
                "theorem": step.certificate.theorem,
                "digest": step.certificate.digest.to_hex(),
                "eliminated": step.target,
                "verified": true,
            })
        })
        .collect())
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
    let m = compile_source(source, &ModuleRegistry::new(), nullable_str(model))
        .map_err(|e| Error::Other(e.to_string()))?;
    let dim_sizes = if data_json.trim().is_empty() {
        BTreeMap::new()
    } else {
        ppl_parse_bound_data(data_json, &m)
            .map_err(Error::Other)?
            .dim_sizes
    };
    let t0 = Instant::now();
    let plan = compile_plan(
        &m,
        CompileOptions {
            optimize: opt,
            certified: true,
        },
    )
    .map_err(|e| Error::Other(e.to_string()))?;
    let compile_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    let explain_text = plan.explain(&dim_sizes);
    let orig_dim = ppl_count_state_coords(&plan.pre_density.state_vars, &plan.model, &dim_sizes);
    let reduced_dim =
        ppl_count_state_coords(&plan.post_constrained.state_vars, &plan.model, &dim_sizes);
    let mut fp_iter = plan.fp_stabilizations.iter();
    let mut hmm_iter = plan.hmm_marginals.iter();
    let mut elim_iter = plan.eliminations.iter();
    let mut mv_iter = plan.mv_eliminations.iter();
    let mut nc_iter = plan.non_centerings.iter();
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
                match (d.pass, rule_str.as_str()) {
                    (1, RULE_FP_STABILIZE) => {
                        fp_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (3, RULE_HMM_MARGINAL) => {
                        hmm_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (4, RULE_LOGQUAD_BLOCK_DIAG) => elim_iter
                        .next()
                        .map(|item| item.certificate.digest.to_hex()),
                    (4, RULE_LOGQUAD_BLOCK_DIAG_MV) => {
                        mv_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (5, RULE_NON_CENTER) => {
                        nc_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    _ => None,
                }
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
        "explain": explain_text,
        "decisions": decisions,
    });
    serde_json::to_string(&doc).map_err(|e| Error::Other(e.to_string()))
}

/// Compile, certify, sample via Cascade NUTS, and return a serialized `numfit/v1` JSON artifact.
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
    let plan =
        compile_plan(&m, CompileOptions::default()).map_err(|e| Error::Other(e.to_string()))?;
    let certs = ppl_verify_plan_certs(&plan).map_err(Error::Other)?;
    let explain_text = plan.explain(&bound.dim_sizes);
    let model_hash = plan.model_hash.to_hex();
    let dim_sizes = bound.dim_sizes.clone();
    let posterior = ReducedPosterior::bind(plan, &bound).map_err(Error::Other)?;
    let cfg = SampleConfig {
        n_chains,
        n_warmup,
        n_draws,
        seed: seed_u,
    };
    let output = sample_posterior(&posterior, &cfg, &m.name).map_err(Error::Other)?;
    let fit = NumFit::from_sample_result(
        m.name,
        model_hash,
        canonical,
        dim_sizes,
        explain_text,
        certs.len(),
        &cfg,
        &output,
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
    let plan =
        compile_plan(&m, CompileOptions::default()).map_err(|e| Error::Other(e.to_string()))?;
    let certs = ppl_verify_plan_certs(&plan).map_err(Error::Other)?;
    let max_diff = ppl_differential_audit(&plan, &bound).map_err(Error::Other)?;
    let passed = max_diff < PPL_AUDIT_TOL;
    let doc = json!({
        "model": m.name,
        "model_hash": plan.model_hash.to_hex(),
        "passed": passed,
        "max_diff": max_diff,
        "tolerance": PPL_AUDIT_TOL,
        "certificates_verified": certs.len(),
        "certificates": certs,
    });
    serde_json::to_string(&doc).map_err(|e| Error::Other(e.to_string()))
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

extendr_module! {
    mod ppl;
    fn numenomics_ppl_check;
    fn numenomics_ppl_format;
    fn numenomics_ppl_explain;
    fn numenomics_ppl_sample;
    fn numenomics_ppl_sbc;
    fn numenomics_ppl_audit;
    fn numenomics_ppl_import_stan;
    fn numenomics_ppl_predict;
    fn numenomics_ppl_loo;
    fn numenomics_ppl_loo_compare;
    fn numenomics_ppl_priorsense;
}
