//! Canonical JSON and struct entry points for Numenomics PPL workflow operations.

use crate::audit::{
    audit_plan, replay_plan_certificates, try_count_reduced_coords, try_count_state_coords,
};
use crate::cascade::{
    EngineMeta, OptimizeResult, PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions,
    SampleConfig, SampleOptions, SampleOutput, laplace_posterior, optimize_posterior,
    pathfinder_posterior, sample_reduced_posterior_with_options,
};
use crate::effects::{PointwiseLogLik, PriorPredictive, PriorPredictiveSample};
use crate::emit::attach_emits;
use crate::fit::{NumFit, PredictData, PredictKind, predict_with_kind};
use crate::loo::{
    LooCompareRow, LooResult, compute_loo, loo_compare, parse_named_loos_str,
    power_scale_sensitivity, stacking_weights,
};
use crate::sbc::{PosteriorSbcConfig, SbcConfig, SbcMode, run_posterior_sbc, run_sbc};
use crate::workflow::compile::{
    collect_plan_decisions, compile_and_bind, compile_error_json, model_check_summary_json,
    normalized_explain_text, normalized_explain_text_for_dims,
};
use crate::workflow::data::{
    bound_into_ref_data, bound_to_ref_data, parse_bound_data, parse_param_env, parse_primed_bounds,
    parse_primed_bounds_inclusive, parse_sbc_mode,
};
use crate::workflow::{PortableTimer, WorkflowError};
use numenomics_cascade::{
    InferenceMode, TargetEssConfig, TargetEssExtensionMode, TargetEssTopologyPreference,
};
use numenomics_model::{
    Evidence, ExprId, ExprKind, FactorKind, FactorRole, Model, Outcome, VarKind,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan_for_data};
use numenomics_ref::{ParamEnv, RefInterpreter};
use numenomics_stan_import::import_stan;
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;

/// Strict JSON options payload accepted in `mode` by `numenomics_ppl_sample_with_mode` and
/// other JSON-marshaled sampling entry points. Unknown or misspelled keys fail closed.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PplSampleJsonOptions {
    /// Inference mode (`"cascade"`, `"nuts"`, `"pathfinder"`, `"laplace"`, `"optimize"`).
    #[serde(default)]
    pub mode: Option<String>,
    /// Optional target effective sample size (`>= 100`).
    #[serde(default)]
    pub target_ess: Option<u64>,
    /// Optional extension mode (`"discard-and-double"`, `"independent-pilot"`, `"bounded-geometric"`).
    #[serde(default)]
    pub target_ess_mode: Option<String>,
    /// Optional topology preference (`"auto"`, `"single-chain"`, `"lockstep-w4"`, `"gpu-many-chain"`).
    #[serde(default)]
    pub topology: Option<String>,
}

/// Complete output of [`sample_model_fit`], carrying both the persisted [`NumFit`] and raw
/// [`SampleOutput`] / [`EngineMeta`] / `emit_warnings` for CLI, FFI, Python, and R adapters.
#[derive(Debug)]
pub struct SampleRunResult {
    /// Full 64-hex SHA-256 model digest.
    pub model_hash: String,
    /// Raw sampling output with reconstructed draws.
    pub output: SampleOutput,
    /// Effective `SampleConfig` reflecting actual chains/warmup/draws executed.
    pub effective_cfg: SampleConfig,
    /// Compilation time in microseconds (0 on `wasm32`).
    pub compile_us: u128,
    /// Number of verified rewrite certificates.
    pub certificates_verified: usize,
    /// Persisted `numfit/v1` fit artifact (including `target_ess_receipt` when active).
    pub fit: NumFit,
    /// Engine / fast-mode metadata (including `target_ess_receipt` when active).
    pub meta: EngineMeta,
    /// Non-fatal `emit` evaluation warnings.
    pub emit_warnings: Vec<String>,
}

/// Translated Stan / `brms` model payload shared across all frontends.
#[derive(Debug, Clone)]
pub struct StanImportOutput {
    /// Model name emitted in the translated `.num` program.
    pub model_name: String,
    /// Optional module path emitted in the translated `.num` program.
    pub module: Option<String>,
    /// Canonical SHA-256 hex digest of the lowered `ModelGraph` IR.
    pub model_hash: String,
    /// Canonically formatted `.num` source text.
    pub num_source: String,
    /// Evidence tag attached to the imported model.
    pub evidence: Evidence,
    /// Non-fatal translation warnings.
    pub warnings: Vec<String>,
}

/// Builds and validates an optional [`TargetEssConfig`] from string flags / kwargs.
///
/// # Errors
/// Returns an error string if any option name is unrecognized or `TargetEssConfig::validate` fails.
pub fn build_target_ess_config(
    target_ess: Option<u64>,
    target_ess_mode: Option<&str>,
    topology: Option<&str>,
) -> Result<Option<TargetEssConfig>, String> {
    let parsed_mode = target_ess_mode
        .map(TargetEssExtensionMode::parse_flexible)
        .transpose()?;
    let parsed_topo = topology
        .map(TargetEssTopologyPreference::parse_flexible)
        .transpose()?;
    if target_ess.is_some() || parsed_mode.is_some() || parsed_topo.is_some() {
        let mut cfg = TargetEssConfig::with_target_ess(target_ess.unwrap_or(400));
        if let Some(m) = parsed_mode {
            cfg.extension_mode = m;
        }
        if let Some(t) = parsed_topo {
            cfg.topology = t;
        }
        cfg.validate()?;
        Ok(Some(cfg))
    } else {
        Ok(None)
    }
}

/// Parses either a plain inference mode string (`"cascade"`, `"nuts"`, ...) or a strict
/// [`PplSampleJsonOptions`] JSON object, enforcing `target_ess` compatibility and `draws >= 1`.
///
/// # Errors
/// Returns an error string on malformed JSON, unknown fields, invalid mode/options, `target_ess`
/// paired with a non-cascade mode, or `draws == 0` without `target_ess`.
pub fn parse_sample_mode_and_options(
    mode_str: &str,
    draws: usize,
) -> Result<(InferenceMode, Option<u64>, Option<TargetEssConfig>), String> {
    let (inf_mode, target_ess, target_ess_config) = if mode_str.trim_start().starts_with('{') {
        let opts: PplSampleJsonOptions = serde_json::from_str(mode_str)
            .map_err(|e| format!("invalid JSON options in `mode`: {e}"))?;
        let parsed_mode = InferenceMode::parse(opts.mode.as_deref().unwrap_or("cascade"))?;
        let te_cfg = build_target_ess_config(
            opts.target_ess,
            opts.target_ess_mode.as_deref(),
            opts.topology.as_deref(),
        )?;
        (parsed_mode, opts.target_ess, te_cfg)
    } else {
        let parsed_mode = InferenceMode::parse(mode_str)?;
        (parsed_mode, None, None)
    };

    if target_ess_config.is_some() && inf_mode != InferenceMode::Cascade {
        return Err(format!(
            "`target_ess` is only supported with `cascade` mode (got `{}`)",
            inf_mode.as_str()
        ));
    }
    if target_ess_config.is_none() && draws == 0 {
        return Err("`draws` must be >= 1 in numenomics_ppl_sample".to_owned());
    }

    Ok((inf_mode, target_ess, target_ess_config))
}

/// Parses, lowers, and Pass-0 checks a `.num` source string, returning canonical JSON.
///
/// # Errors
/// Returns [`WorkflowError::Runtime`] only if JSON serialization fails (compile errors are
/// returned as valid JSON with `"ok": false`).
pub fn check_json(source: &str, model: Option<&str>) -> Result<String, WorkflowError> {
    let doc = match compile_source(source, &ModuleRegistry::new(), model) {
        Ok(m) => model_check_summary_json(&m),
        Err(err) => compile_error_json(&err),
    };
    serde_json::to_string(&doc).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Canonically formats a `.num` source string.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] if lexing or parsing fails.
pub fn format_source_str(source: &str) -> Result<String, WorkflowError> {
    format_source(source).map_err(|e| WorkflowError::invalid(e.to_string()))
}

/// Compiles a `.num` model through Passes `0..=optimize`, replays all rewrite certificates, and
/// returns the canonical `explain` JSON payload.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on invalid `optimize`, compile, data, or plan-compile
/// refusal errors, and [`WorkflowError::Runtime`] on certificate-replay or serialization errors.
pub fn explain_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    optimize: u8,
) -> Result<String, WorkflowError> {
    if optimize > 7 {
        return Err(WorkflowError::invalid(format!(
            "`optimize` level must be in 0..=7, got {optimize}"
        )));
    }
    let m = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let bound = parse_bound_data(data_json, &m).map_err(WorkflowError::invalid)?;
    let dim_sizes = &bound.dim_sizes;
    let timer = PortableTimer::start();
    let plan = compile_plan_for_data(
        &m,
        CompileOptions {
            optimize,
            certified: true,
            ..CompileOptions::default()
        },
        Some(&bound),
    )
    .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let compile_us = timer.elapsed_us_u64();
    let (certs, _) = replay_plan_certificates(&plan).map_err(WorkflowError::runtime)?;
    let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, dim_sizes);
    let explain_text = normalized_explain_text_for_dims(&plan, dim_sizes);
    let decisions = collect_plan_decisions(&plan);

    let doc = json!({
        "model": m.name,
        "optimize": optimize,
        "model_hash": plan.model_hash.to_hex(),
        "orig_dim": orig_dim,
        "reduced_dim": reduced_dim,
        "compile_us": compile_us,
        "certificates_verified": certs.len(),
        "explain": explain_text,
        "decisions": decisions,
    });
    serde_json::to_string(&doc).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Compiles a `.num` model, replays rewrite certificates, and runs the differential
/// Bayes-factorization and finite-difference gradient audit, returning JSON.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on compile/data errors and [`WorkflowError::Runtime`]
/// on plan compilation or audit failures.
pub fn audit_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
) -> Result<String, WorkflowError> {
    let m = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let bound = parse_bound_data(data_json, &m).map_err(WorkflowError::invalid)?;
    let plan = compile_plan_for_data(&m, CompileOptions::default(), Some(&bound))
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let report = audit_plan(&plan, &bound).map_err(WorkflowError::runtime)?;
    serde_json::to_string(&report).map_err(|e| WorkflowError::runtime(e.to_string()))
}

fn compile_and_bind_model(
    model: &Model,
    bound: &BoundData,
    compile_opts: CompileOptions,
) -> Result<(ReducedPosterior, String, String, usize), WorkflowError> {
    let plan = compile_plan_for_data(model, compile_opts, Some(bound))
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let model_hash = plan.model_hash.to_hex();
    let explain_text = normalized_explain_text(&plan, bound);
    let (certs, _) = replay_plan_certificates(&plan).map_err(WorkflowError::runtime)?;
    let posterior = ReducedPosterior::bind(plan, bound).map_err(WorkflowError::invalid)?;
    Ok((posterior, model_hash, explain_text, certs.len()))
}

fn load_fit_and_model(fit_json: &str) -> Result<(NumFit, Model), WorkflowError> {
    let fit = NumFit::from_json_str(fit_json).map_err(WorkflowError::invalid)?;
    let model = compile_source(
        &fit.num_source,
        &ModuleRegistry::new(),
        Some(&fit.model_name),
    )
    .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    Ok((fit, model))
}

fn load_fit_and_bound(
    fit_json: &str,
    data_json: &str,
) -> Result<(NumFit, Model, BoundData), WorkflowError> {
    let (fit, model) = load_fit_and_model(fit_json)?;
    let bound = parse_bound_data(data_json, &model).map_err(WorkflowError::invalid)?;
    Ok((fit, model, bound))
}

/// Compiles Passes 0–6, verifies all certificates, binds [`ReducedPosterior`], runs inference
/// under `sample_opts` (including `#443` `target_ess` adaptive-horizon sampling), attaches `emit`
/// quantities, and constructs a persisted [`NumFit`] artifact.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] if posterior binding fails and
/// [`WorkflowError::Runtime`] on pass compilation, certificate replay, sampling, emit, or
/// `NumFit` construction errors.
pub fn sample_model_fit(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    sample_opts: &SampleOptions,
    compile_opts: CompileOptions,
) -> Result<SampleRunResult, WorkflowError> {
    let timer = PortableTimer::start();
    let (posterior, model_hash, explain_text, certificates_verified) =
        compile_and_bind_model(model, bound, compile_opts)?;
    let local_compile_us = timer.elapsed_us();

    let (mut output, meta) =
        sample_reduced_posterior_with_options(&posterior, Some(bound), sample_opts, &model.name)
            .map_err(WorkflowError::runtime)?;
    let base_cfg = sample_opts.to_sample_config();
    let effective_cfg = meta.effective_sample_config(&base_cfg);
    let emit_warnings =
        attach_emits(model, bound, &effective_cfg, &mut output).map_err(WorkflowError::runtime)?;
    let compile_us = if output.compile_us > 0 {
        output.compile_us
    } else {
        local_compile_us
    };
    let fit = NumFit::from_sample_result(
        &model.name,
        &model_hash,
        num_source,
        bound.dim_sizes.clone(),
        explain_text,
        certificates_verified,
        &effective_cfg,
        &output,
    )
    .map_err(WorkflowError::runtime)?
    .with_engine_meta(&meta);

    Ok(SampleRunResult {
        model_hash,
        output,
        effective_cfg,
        compile_us,
        certificates_verified,
        fit,
        meta,
        emit_warnings,
    })
}

/// Formats, compiles, certifies, samples/approximates a `.num` model, and returns a serialized
/// `numfit/v1` JSON artifact.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on format, compile, data, or posterior-bind errors,
/// and [`WorkflowError::Runtime`] on pass compilation, certificate replay, inference, or
/// serialization errors.
pub fn sample_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    sample_opts: &SampleOptions,
) -> Result<String, WorkflowError> {
    if (sample_opts.target_ess.is_some() || sample_opts.target_ess_config.is_some())
        && sample_opts.mode != InferenceMode::Cascade
    {
        return Err(WorkflowError::invalid(format!(
            "`target_ess` is only supported with `cascade` mode (got `{}`)",
            sample_opts.mode.as_str()
        )));
    }
    let canonical = format_source(source).map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let m = compile_source(&canonical, &ModuleRegistry::new(), model)
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let bound = parse_bound_data(data_json, &m).map_err(WorkflowError::invalid)?;
    let run = sample_model_fit(
        &m,
        &canonical,
        &bound,
        sample_opts,
        CompileOptions::default(),
    )?;
    run.fit.to_json_string().map_err(WorkflowError::runtime)
}

/// Compiles, verifies certificates, binds, and runs L-BFGS MAP / penalized-MLE optimization on a
/// pre-compiled [`Model`] and [`BoundData`].
///
/// # Errors
/// Returns [`WorkflowError`] on plan compilation, certificate replay, binding, or optimization
/// failure.
pub fn optimize_model(
    model: &Model,
    bound: &BoundData,
    opts: &PplOptimizeOptions,
) -> Result<OptimizeResult, WorkflowError> {
    let (posterior, _, _, certs) = compile_and_bind_model(model, bound, CompileOptions::default())?;
    optimize_posterior(model, &posterior, bound, certs, opts).map_err(WorkflowError::runtime)
}

/// Runs L-BFGS MAP / penalized-MLE optimization from `.num` source and JSON data, returning
/// serialized [`OptimizeResult`] JSON.
///
/// # Errors
/// Returns [`WorkflowError`] on format, compile, data binding, certificate replay, optimization,
/// or JSON serialization failure.
pub fn optimize_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    opts: &PplOptimizeOptions,
) -> Result<String, WorkflowError> {
    let b = compile_and_bind(source, data_json, model, CompileOptions::default())?;
    let res = optimize_posterior(
        &b.model,
        &b.posterior,
        &b.bound,
        b.certificates_verified,
        opts,
    )
    .map_err(WorkflowError::runtime)?;
    serde_json::to_string(&res).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Compiles, verifies certificates, binds, and runs Laplace approximation on a pre-compiled
/// [`Model`] and [`BoundData`], returning `(NumFit, EngineMeta, emit_warnings)`.
///
/// # Errors
/// Returns [`WorkflowError`] on plan compilation, certificate replay, binding, or Laplace failure.
pub fn laplace_model(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    opts: &PplLaplaceOptions,
) -> Result<(NumFit, EngineMeta, Vec<String>), WorkflowError> {
    let (posterior, _, explain_text, certs) =
        compile_and_bind_model(model, bound, CompileOptions::default())?;
    laplace_posterior(
        model,
        num_source,
        &posterior,
        bound,
        explain_text,
        certs,
        opts,
    )
    .map_err(WorkflowError::runtime)
}

/// Runs Laplace approximation from `.num` source and JSON data, returning a `numfit/v1` JSON string.
///
/// # Errors
/// Returns [`WorkflowError`] on format, compile, data binding, certificate replay, Laplace, or
/// JSON serialization failure.
pub fn laplace_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    opts: &PplLaplaceOptions,
) -> Result<String, WorkflowError> {
    let b = compile_and_bind(source, data_json, model, CompileOptions::default())?;
    let (fit, _, _) = laplace_posterior(
        &b.model,
        &b.canonical_source,
        &b.posterior,
        &b.bound,
        b.explain_text,
        b.certificates_verified,
        opts,
    )
    .map_err(WorkflowError::runtime)?;
    fit.to_json_string().map_err(WorkflowError::runtime)
}

/// Compiles, verifies certificates, binds, and runs multi-path Pathfinder on a pre-compiled
/// [`Model`] and [`BoundData`], returning `(NumFit, EngineMeta, emit_warnings)`.
///
/// # Errors
/// Returns [`WorkflowError`] on plan compilation, certificate replay, binding, or Pathfinder
/// failure.
pub fn pathfinder_model(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    opts: &PplPathfinderOptions,
) -> Result<(NumFit, EngineMeta, Vec<String>), WorkflowError> {
    let (posterior, _, explain_text, certs) =
        compile_and_bind_model(model, bound, CompileOptions::default())?;
    pathfinder_posterior(
        model,
        num_source,
        &posterior,
        bound,
        explain_text,
        certs,
        opts,
    )
    .map_err(WorkflowError::runtime)
}

/// Runs multi-path Pathfinder from `.num` source and JSON data, returning a `numfit/v1` JSON string.
///
/// # Errors
/// Returns [`WorkflowError`] on format, compile, data binding, certificate replay, Pathfinder, or
/// JSON serialization failure.
pub fn pathfinder_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    opts: &PplPathfinderOptions,
) -> Result<String, WorkflowError> {
    let b = compile_and_bind(source, data_json, model, CompileOptions::default())?;
    let (fit, _, _) = pathfinder_posterior(
        &b.model,
        &b.canonical_source,
        &b.posterior,
        &b.bound,
        b.explain_text,
        b.certificates_verified,
        opts,
    )
    .map_err(WorkflowError::runtime)?;
    fit.to_json_string().map_err(WorkflowError::runtime)
}

/// Translates supported Stan / `brms` source into a canonical [`StanImportOutput`].
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] if Stan parsing or `.num` lowering fails.
pub fn import_stan_output(
    stan_source: &str,
    model_name: &str,
    module_name: Option<&str>,
) -> Result<StanImportOutput, WorkflowError> {
    let imported = import_stan(stan_source, model_name, module_name)
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    Ok(StanImportOutput {
        model_hash: imported.model.content_hash().to_hex(),
        model_name: imported.model.name,
        module: imported.model.module,
        num_source: imported.num_source,
        evidence: imported.evidence,
        warnings: imported.warnings,
    })
}

/// Translates Stan / `brms` source into the canonical language-binding JSON payload
/// (`{ model_name, module, model_hash, num_source, warnings, evidence }`).
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on translation failure and [`WorkflowError::Runtime`]
/// on JSON serialization failure.
pub fn import_stan_binding_json(
    stan_source: &str,
    module_name: Option<&str>,
    model_name: Option<&str>,
) -> Result<String, WorkflowError> {
    let imported =
        import_stan_output(stan_source, model_name.unwrap_or("stan_model"), module_name)?;
    let doc = json!({
        "model_name": imported.model_name,
        "module": imported.module,
        "model_hash": imported.model_hash,
        "num_source": imported.num_source,
        "warnings": imported.warnings,
        "evidence": "assumed:stan-import",
    });
    serde_json::to_string(&doc).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Evaluates the exact constrained joint log-density `log p(params, data)` via `RefInterpreter`.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] if compilation, data parsing, or parameter parsing fails.
pub fn log_density_eval(
    source: &str,
    data_json: &str,
    params_json: &str,
    model: Option<&str>,
) -> Result<Outcome, WorkflowError> {
    let m = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let bound = parse_bound_data(data_json, &m).map_err(WorkflowError::invalid)?;
    let params = parse_param_env(params_json, &m).map_err(WorkflowError::invalid)?;
    let data_env = bound_into_ref_data(bound);
    Ok(RefInterpreter::new(&m).eval_log_density(&data_env, &params))
}

fn observed_factor_name(model: &Model, value_expr: ExprId, idx: usize) -> String {
    let mut cur = value_expr;
    loop {
        let Some(node) = model.exprs.get(cur) else {
            return format!("obs_{idx}");
        };
        match &node.kind {
            ExprKind::Atom {
                atom: numenomics_model::Atom::Ref(vid),
                ..
            } => {
                return model
                    .var(*vid)
                    .map_or_else(|| format!("obs_{idx}"), |v| v.name.clone());
            }
            ExprKind::Gather { source, .. } => cur = *source,
            _ => return format!("obs_{idx}"),
        }
    }
}

/// Evaluates pointwise observed log-likelihoods for every draw in a serialized `numfit/v1` artifact.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on fit/model/data parsing errors and
/// [`WorkflowError::Runtime`] on evaluation or JSON serialization errors.
pub fn log_likelihood_json(fit_json: &str, data_json: &str) -> Result<String, WorkflowError> {
    let (fit, m, bound) = load_fit_and_bound(fit_json, data_json)?;
    let ref_data = bound_to_ref_data(&bound);

    let mut var_cols: Vec<(String, Vec<usize>)> = Vec::new();
    for var in &m.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        let prefix = format!("{}[", var.name);
        let mut cols: Vec<usize> = Vec::new();
        for (c, col_name) in fit.param_names.iter().enumerate() {
            if col_name == &var.name || col_name.starts_with(&prefix) {
                cols.push(c);
            }
        }
        if !cols.is_empty() {
            var_cols.push((var.name.clone(), cols));
        }
    }

    let mut factor_names: Vec<String> = Vec::new();
    let mut seen_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, factor) in m.factors.iter().enumerate() {
        if let FactorKind::Dist {
            value,
            role: FactorRole::Observed,
            ..
        } = &factor.kind
        {
            let base = observed_factor_name(&m, *value, idx);
            let count = seen_counts.entry(base.clone()).or_insert(0);
            let unique = if *count == 0 {
                base
            } else {
                format!("{base}_{count}")
            };
            *count += 1;
            factor_names.push(unique);
        }
    }

    let n_draws = fit.draws.len();
    let mut by_name: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    for name in &factor_names {
        by_name.insert(name.clone(), Vec::with_capacity(n_draws));
    }

    for row in &fit.draws {
        let mut params = ParamEnv::new();
        for (vname, cols) in &var_cols {
            let vals: Vec<f64> = cols.iter().map(|&c| row[c]).collect();
            params.reals.insert(vname.clone(), vals);
        }
        let res = PointwiseLogLik
            .eval(&m, &ref_data, &params)
            .map_err(WorkflowError::runtime)?;
        for (name, (_, vals)) in factor_names.iter().zip(res.by_factor) {
            if let Some(slot) = by_name.get_mut(name) {
                slot.push(vals);
            }
        }
    }

    let doc = json!({
        "chains": fit.chains,
        "draws_per_chain": fit.draws_per_chain,
        "obs_names": factor_names,
        "log_likelihood": by_name,
    });
    serde_json::to_string(&doc).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Evaluates out-of-sample posterior predictions (`linpred`, `epred`, or `predict`) from a
/// serialized `numfit/v1` artifact and `newdata_json`.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on unknown `kind`, invalid fit/model/newdata JSON,
/// and [`WorkflowError::Runtime`] on prediction or JSON serialization failures.
pub fn predict_json(
    fit_json: &str,
    newdata_json: &str,
    allow_new_levels: Option<bool>,
    seed: u64,
    kind: &str,
) -> Result<String, WorkflowError> {
    let pred_kind = PredictKind::parse(kind).map_err(WorkflowError::invalid)?;
    let (fit, m) = load_fit_and_model(fit_json)?;
    let newdata_str = if newdata_json.trim().is_empty() {
        "{}"
    } else {
        newdata_json
    };
    let mut newdata =
        PredictData::from_json_str(newdata_str, &m).map_err(WorkflowError::invalid)?;
    if let Some(allow) = allow_new_levels {
        newdata.allow_new_levels = allow;
    }
    let pred =
        predict_with_kind(&fit, &newdata, pred_kind, seed).map_err(WorkflowError::runtime)?;
    serde_json::to_string(&pred).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Computes PSIS-LOO-CV and WAIC diagnostics from a serialized `numfit/v1` artifact and JSON data.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on fit/model/data parsing errors and
/// [`WorkflowError::Runtime`] on LOO evaluation or JSON serialization errors.
pub fn loo_json(fit_json: &str, data_json: &str) -> Result<String, WorkflowError> {
    let (fit, _, bound) = load_fit_and_bound(fit_json, data_json)?;
    let res = compute_loo(&fit, &bound).map_err(WorkflowError::runtime)?;
    serde_json::to_string(&res).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Compares named PSIS-LOO results and computes Yao et al. (2018) Bayesian stacking weights.
///
/// # Errors
/// Returns an error string if the models are incompatible or too few models are provided.
pub fn loo_compare_summary(
    named_loos: &[(String, LooResult)],
) -> Result<(Vec<LooCompareRow>, BTreeMap<String, f64>), String> {
    let compare_refs: Vec<(&str, &LooResult)> = named_loos
        .iter()
        .map(|(name, res)| (name.as_str(), res))
        .collect();
    let loo_refs: Vec<&LooResult> = named_loos.iter().map(|(_, res)| res).collect();
    let comparison = loo_compare(&compare_refs)?;
    let weights = stacking_weights(&loo_refs)?;
    let weight_map: BTreeMap<String, f64> = named_loos
        .iter()
        .zip(weights)
        .map(|((name, _), w)| (name.clone(), w))
        .collect();
    Ok((comparison, weight_map))
}

/// Parses `named_loos_json` (either an object `{"m1": {...}}` or an array
/// `[{"name": "m1", "loo": {...}}]`), compares LOO ELPDs, and computes Bayesian stacking weights.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on JSON/comparison errors and
/// [`WorkflowError::Runtime`] on JSON serialization failure.
pub fn loo_compare_json(named_loos_json: &str) -> Result<String, WorkflowError> {
    let named = parse_named_loos_str(named_loos_json).map_err(WorkflowError::invalid)?;
    let (comparison, weight_map) = loo_compare_summary(&named).map_err(WorkflowError::invalid)?;
    let doc = json!({
        "comparison": comparison,
        "stacking_weights": weight_map,
    });
    serde_json::to_string(&doc).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Computes Kallioinen et al. (2024) `priorsense` power-scaling sensitivity diagnostics from a
/// serialized `numfit/v1` artifact and JSON data.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] if `alpha <= 1.0` or fit/model/data parsing fails,
/// and [`WorkflowError::Runtime`] on evaluation or serialization failures.
pub fn priorsense_json(
    fit_json: &str,
    data_json: &str,
    alpha: f64,
) -> Result<String, WorkflowError> {
    if !alpha.is_finite() || alpha <= 1.0 {
        return Err(WorkflowError::invalid(format!(
            "power-scaling exponent `alpha` must be finite and > 1.0, got {alpha}"
        )));
    }
    let (fit, _, bound) = load_fit_and_bound(fit_json, data_json)?;
    let res = power_scale_sensitivity(&fit, &bound, alpha).map_err(WorkflowError::runtime)?;
    serde_json::to_string(&res).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Runs Simulation-Based Calibration (Prior, Primed-Prior, or Posterior SBC) and returns the
/// serialized [`crate::SbcReport`] JSON.
///
/// # Errors
/// Returns [`WorkflowError::InvalidInput`] on invalid mode, compile, data, or primed-bounds
/// errors, and [`WorkflowError::Runtime`] on SBC execution or serialization errors.
#[allow(clippy::too_many_arguments)]
pub fn sbc_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    sims: usize,
    sample: SampleConfig,
    primed_bounds_json: Option<&str>,
    mode: &str,
    allow_equal_bounds: bool,
) -> Result<String, WorkflowError> {
    let sbc_mode = parse_sbc_mode(mode).map_err(WorkflowError::invalid)?;
    let m = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| WorkflowError::invalid(e.to_string()))?;
    let bound = parse_bound_data(data_json, &m).map_err(WorkflowError::invalid)?;
    let primed_bounds = match primed_bounds_json {
        Some(raw) if allow_equal_bounds => {
            parse_primed_bounds_inclusive(raw).map_err(WorkflowError::invalid)?
        }
        Some(raw) => parse_primed_bounds(raw).map_err(WorkflowError::invalid)?,
        None => BTreeMap::new(),
    };
    let report = match sbc_mode {
        SbcMode::Prior => {
            let cfg = SbcConfig {
                n_sims: sims,
                sample,
                primed_bounds,
                ..SbcConfig::default()
            };
            run_sbc(&m, &bound, &cfg).map_err(WorkflowError::runtime)?
        }
        SbcMode::Posterior => {
            if !primed_bounds.is_empty() {
                return Err(WorkflowError::invalid(
                    "primed_bounds is only supported in prior SBC mode (mode = \"prior\")",
                ));
            }
            let post_cfg = PosteriorSbcConfig {
                n_sims: sims,
                baseline_sample: sample.clone(),
                refit_sample: sample,
                ..PosteriorSbcConfig::default()
            };
            run_posterior_sbc(&m, &bound, &post_cfg).map_err(WorkflowError::runtime)?
        }
    };
    serde_json::to_string(&report).map_err(|e| WorkflowError::runtime(e.to_string()))
}

/// Runs a single deterministic forward prior-predictive simulation for `model` and `bound`.
///
/// # Errors
/// Returns an error string if forward simulation fails.
pub fn prior_predictive_sample(
    model: &Model,
    bound: &BoundData,
    seed: u64,
) -> Result<PriorPredictiveSample, String> {
    let ref_data = bound_to_ref_data(bound);
    PriorPredictive.sample(model, &ref_data, seed)
}
