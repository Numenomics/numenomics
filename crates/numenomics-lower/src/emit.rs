//! Posterior `emit` generated quantities.
//!
//! For posterior draw `s` with constrained parameters `theta_s`, an `emit name = expr` is the
//! value `expr(theta_s, data)`. Two evaluators cover it:
//!
//! - Expressions without randomness run through [`RefInterpreter::eval_emits`].
//! - `<family>_rng(args...)` calls draw `y ~ family(args(theta_s))`, elementwise over vector
//!   arguments, so the retained values are draws from the posterior predictive
//!   `p(y | data) = E[family(y | args(theta))]`. The Philox substream of a call is keyed by
//!   `(seed, chain, draw, call site)`, which makes fits reproducible.
//!
//! A quantity that faults or is non-finite at any draw cannot be stored in a `.numfit`
//! (draws must be finite), so it is left out and reported instead of dropped silently.

use crate::cascade::{SampleConfig, SampleOutput, summarize_draws};
use crate::effects::{
    EffectEnv, any_reachable, draw_to_param_env, outcome_to_string, resolve_dim_sizes, rng_family,
    try_eval_deterministics,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{Draw, EmitDecl, ExprKind, Model, VarKind};
use numenomics_passes::BoundData;
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use std::collections::{BTreeMap, BTreeSet};

/// Evaluates every `emit` of `model` that `output` does not hold yet and appends its draws
/// and summaries. Returns one warning per quantity that had to be left out.
///
/// Call it between [`crate::sample_posterior`] and [`crate::NumFit::from_sample_result`].
///
/// # Errors
/// Returns an error string if an `emit` shares its name with a variable, another `emit` or a
/// sampler auxiliary (`<param>_z`), since draws are stored by name, or if a summary cannot be
/// computed from `output`.
pub fn attach_emits(
    model: &Model,
    data: &BoundData,
    config: &SampleConfig,
    output: &mut SampleOutput,
) -> Result<Vec<String>, String> {
    let Some(first) = output.reconstructed_draws.first() else {
        return Ok(Vec::new());
    };
    check_names(model, first)?;
    let data = DataEnv {
        dim_sizes: data.dim_sizes.clone(),
        reals: data.reals.clone(),
        ints: data.ints.clone(),
    };
    let (random, pure): (Vec<&EmitDecl>, Vec<&EmitDecl>) = model
        .emits
        .iter()
        .filter(|e| !first.values.contains_key(&e.name))
        .partition(|e| {
            any_reachable(
                model,
                &[e.expr],
                |k| matches!(k, ExprKind::Call { kernel, .. } if rng_family(&kernel.0).is_some()),
            )
        });

    let mut warnings = Vec::new();
    let mut columns: BTreeMap<&str, Vec<Vec<f64>>> = BTreeMap::new();
    // Evaluate each group in one pass; on a fault retry its members alone to isolate it.
    let mut groups: Vec<(Vec<&EmitDecl>, bool)> = vec![(pure, false), (random, true)];
    while let Some((group, uses_rng)) = groups.pop() {
        if group.is_empty() {
            continue;
        }
        match eval_group(
            model,
            &data,
            config,
            &output.reconstructed_draws,
            &group,
            uses_rng,
        ) {
            Ok(evaluated) => columns.extend(evaluated),
            Err(reason) if group.len() == 1 => {
                warnings.push(format!("emit `{}` left out: {reason}", group[0].name));
            }
            Err(_) => groups.extend(group.into_iter().map(|e| (vec![e], uses_rng))),
        }
    }
    warnings.sort();

    let names: Vec<String> = model
        .emits
        .iter()
        .filter(|e| columns.contains_key(e.name.as_str()))
        .map(|e| e.name.clone())
        .collect();
    for (name, values) in columns {
        for (draw, value) in output.reconstructed_draws.iter_mut().zip(values) {
            draw.values.insert(name.to_owned(), value);
        }
    }
    output.summaries.extend(summarize_draws(
        &names,
        &output.reconstructed_draws,
        config.n_chains,
        config.n_draws,
    )?);
    Ok(warnings)
}

fn check_names(model: &Model, draw: &Draw) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for EmitDecl { name, .. } in &model.emits {
        let is_auxiliary = draw.values.contains_key(name)
            && name.strip_suffix("_z").is_some_and(|centered| {
                model
                    .var_by_name(centered)
                    .is_some_and(|v| v.kind == VarKind::Param)
            });
        if is_auxiliary || model.var_by_name(name).is_some() || !seen.insert(name) {
            return Err(format!(
                "emit `{name}` shares its name with another quantity of the fit; rename it"
            ));
        }
    }
    Ok(())
}

/// Values of `group` at every draw, or the first fault.
fn eval_group<'m>(
    model: &Model,
    data: &DataEnv,
    config: &SampleConfig,
    draws: &[Draw],
    group: &[&'m EmitDecl],
    uses_rng: bool,
) -> Result<BTreeMap<&'m str, Vec<Vec<f64>>>, String> {
    let mut subset = model.clone();
    subset.emits = group.iter().map(|&e| e.clone()).collect();
    let mut columns: BTreeMap<&'m str, Vec<Vec<f64>>> = BTreeMap::new();
    for (idx, draw) in draws.iter().enumerate() {
        let params = draw_to_param_env(model, draw, &ParamEnv::new());
        let mut values = if uses_rng {
            let seed = emit_seed(config, idx)?;
            eval_random_emits(&subset, data, &params, seed)
        } else {
            RefInterpreter::new(&subset)
                .eval_emits(data, &params)
                .map_err(outcome_to_string)
        }?;
        for emit in group {
            let value = values
                .remove(&emit.name)
                .ok_or_else(|| "not evaluated".to_owned())?;
            if let Some(bad) = value.iter().find(|v| !v.is_finite()) {
                return Err(format!("value {bad} at posterior draw {idx}"));
            }
            columns.entry(&emit.name).or_default().push(value);
        }
    }
    Ok(columns)
}

fn eval_random_emits(
    model: &Model,
    data: &DataEnv,
    params: &ParamEnv,
    seed: u64,
) -> Result<BTreeMap<String, Vec<f64>>, String> {
    let dim_sizes = resolve_dim_sizes(model, data).map_err(outcome_to_string)?;
    let mut env = EffectEnv::build(model, data, params, dim_sizes).map_err(outcome_to_string)?;
    env.rng_seed = Some(seed);
    try_eval_deterministics(model, &mut env);
    model
        .emits
        .iter()
        .map(|emit| {
            let value = env
                .eval_expr(emit.expr)
                .and_then(|t| t.to_f64_vec(emit.span))
                .map_err(outcome_to_string)?;
            Ok((emit.name.clone(), value))
        })
        .collect()
}

/// Generated-quantity seed of chain-major draw `idx`, disjoint from the sampling and
/// reconstruction streams of the same root seed.
fn emit_seed(config: &SampleConfig, idx: usize) -> Result<u64, String> {
    let chain = u32::try_from(idx / config.n_draws).map_err(|e| e.to_string())?;
    let draw = (idx % config.n_draws) as u64;
    Ok(Substream::new(
        config.seed,
        PhaseDomain::StanGeneratedQuantities,
        chain,
        draw,
    )
    .next_u64())
}
