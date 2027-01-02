//! Posterior `emit` generated quantities.
//!
//! For posterior draw `s` with constrained parameters `theta_s`, an `emit name = expr` is the
//! value `expr(theta_s, data)`. Two evaluators cover it:
//!
//! - Expressions without randomness run through [`EvalContext`] (same direct semantics as
//!   [`numenomics_ref::RefInterpreter::eval_emits`]), pruning unreferenced deterministics and
//!   hoisting `Stage::Static` / `Stage::Data` deterministics once before the draw loop.
//! - `<family>_rng(args...)` calls draw `y ~ family(args(theta_s))`, elementwise over vector
//!   arguments, so the retained values are draws from the posterior predictive
//!   `p(y | data) = E[family(y | args(theta))]`. The Philox substream of a call is keyed by
//!   `(seed, chain, draw, call site)`, which makes fits reproducible.
//!
//! A quantity that faults or is non-finite at any draw cannot be stored in a `.numfit`
//! (draws must be finite), so it is left out and reported instead of dropped silently.

use crate::cascade::{SampleConfig, SampleOutput, summarize_draws};
use crate::effects::{
    EffectEnv, any_reachable, is_ref_to, operands, outcome_to_string, rng_family,
    try_eval_deterministics_subset,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{Atom, Draw, EmitDecl, ExprKind, Model, Stage, Support, VarId, VarKind};
use numenomics_passes::BoundData;
use numenomics_ref::{DataEnv, EvalContext, ParamEnv};
use std::collections::{BTreeMap, BTreeSet};

/// Transitive variable dependencies of an emit group, partitioned so unreferenced
/// deterministics are pruned and parameter-free `Stage::Static`/`Stage::Data` deterministics
/// are evaluated once before the draw loop.
#[derive(Debug, Clone)]
struct EmitDeps {
    data_vars: BTreeSet<VarId>,
    param_vars: BTreeSet<VarId>,
    data_dets: Vec<VarId>,
    param_dets: Vec<VarId>,
    #[cfg_attr(not(test), allow(dead_code))]
    pruned_det_count: usize,
}

/// Evaluation counters recorded by [`eval_group_with_stats`] for unit-test verification of
/// deterministic pruning and `Stage::Data` hoisting.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct EmitEvalStats {
    pruned_det_count: usize,
    data_det_evals: usize,
    param_det_evals: usize,
}

/// Evaluates every `emit` of `model` that `output` does not hold yet and appends its draws
/// and summaries. Returns one warning per quantity that had to be left out.
///
/// Call it between [`crate::sample_posterior`] and [`crate::NumFit::from_sample_result`].
///
/// # Errors
/// Returns an error string if an `emit` shares its name with a variable, another `emit`, or a
/// Pass 5 sampler auxiliary, since draws are stored by name, or if a summary cannot be computed
/// from `output`.
pub fn attach_emits(
    model: &Model,
    data: &BoundData,
    config: &SampleConfig,
    output: &mut SampleOutput,
) -> Result<Vec<String>, String> {
    let Some(first) = output.reconstructed_draws.first() else {
        return Ok(Vec::new());
    };
    check_names(model, &output.auxiliary_names)?;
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
    if random.is_empty() && pure.is_empty() {
        return Ok(Vec::new());
    }
    let data = DataEnv {
        dim_sizes: data.dim_sizes.clone(),
        reals: data.reals.clone(),
        ints: data.ints.clone(),
    };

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

fn check_names(model: &Model, auxiliary_names: &BTreeSet<String>) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for EmitDecl { name, .. } in &model.emits {
        if auxiliary_names.contains(name.as_str())
            || model.var_by_name(name).is_some()
            || !seen.insert(name)
        {
            return Err(format!(
                "emit `{name}` shares its name with another quantity of the fit; rename it"
            ));
        }
    }
    Ok(())
}

/// Collects the transitive variable dependencies of `group`, partitioning needed
/// deterministics into hoisted parameter-free (`Stage::Static`/`Stage::Data`, RNG-free)
/// `data_dets` and per-draw `param_dets`.
fn collect_emit_deps(model: &Model, group: &[&EmitDecl]) -> EmitDeps {
    let mut stack: Vec<_> = group.iter().map(|e| e.expr).collect();
    let mut visited_exprs = BTreeSet::new();
    let mut needed_vars = BTreeSet::new();

    while let Some(eid) = stack.pop() {
        if !visited_exprs.insert(eid) {
            continue;
        }
        let Some(node) = model.exprs.get(eid) else {
            continue;
        };
        if let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = node.kind
            && needed_vars.insert(vid)
            && let Some(var) = model.var(vid)
            && var.kind == VarKind::Deterministic
            && let Some(init) = var.init
        {
            stack.push(init);
        }
        stack.extend(operands(model, &node.kind));
    }

    let mut data_vars = BTreeSet::new();
    let mut param_vars = BTreeSet::new();
    let mut data_dets = Vec::new();
    let mut param_dets = Vec::new();
    let mut total_dets = 0usize;

    for var in &model.vars {
        match var.kind {
            VarKind::Data if needed_vars.contains(&var.id) => {
                data_vars.insert(var.id);
            }
            VarKind::Param if needed_vars.contains(&var.id) => {
                param_vars.insert(var.id);
            }
            VarKind::Deterministic => {
                total_dets += 1;
                if !needed_vars.contains(&var.id) {
                    continue;
                }
                let is_hoistable_data = var.ty.stage <= Stage::Data
                    && var.init.is_some_and(|init| {
                        !any_reachable(model, &[init], |k| {
                            is_ref_to(k, |vid| {
                                model.var(vid).is_some_and(|v| v.kind == VarKind::Param)
                            }) || matches!(
                                k,
                                ExprKind::Call { kernel, .. } if rng_family(&kernel.0).is_some()
                            )
                        })
                    });
                if is_hoistable_data {
                    data_dets.push(var.id);
                } else {
                    param_dets.push(var.id);
                }
            }
            VarKind::Data | VarKind::Param | VarKind::Local => {}
        }
    }

    let pruned_det_count = total_dets.saturating_sub(data_dets.len() + param_dets.len());
    EmitDeps {
        data_vars,
        param_vars,
        data_dets,
        param_dets,
        pruned_det_count,
    }
}

fn draw_to_param_env_subset(model: &Model, draw: &Draw, param_vars: &BTreeSet<VarId>) -> ParamEnv {
    let mut reals = BTreeMap::new();
    let mut discrete = BTreeMap::new();
    for &vid in param_vars {
        let Some(var) = model.var(vid) else {
            continue;
        };
        if var.kind != VarKind::Param {
            continue;
        }
        if matches!(var.ty.support, Support::Finite(_)) {
            if let Some(indices) = draw.discrete.get(&var.name) {
                discrete.insert(var.name.clone(), indices.clone());
            } else if let Some(vals) = draw.values.get(&var.name) {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let indices: Vec<usize> = vals.iter().map(|v| v.round() as usize).collect();
                discrete.insert(var.name.clone(), indices);
            }
        } else if let Some(vals) = draw.values.get(&var.name) {
            reals.insert(var.name.clone(), vals.clone());
        }
    }
    ParamEnv { reals, discrete }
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
    eval_group_with_stats(model, data, config, draws, group, uses_rng).map(|(cols, _)| cols)
}

#[allow(clippy::type_complexity)]
fn eval_group_with_stats<'m>(
    model: &Model,
    data: &DataEnv,
    config: &SampleConfig,
    draws: &[Draw],
    group: &[&'m EmitDecl],
    uses_rng: bool,
) -> Result<(BTreeMap<&'m str, Vec<Vec<f64>>>, EmitEvalStats), String> {
    let deps = collect_emit_deps(model, group);
    let mut stats = EmitEvalStats {
        pruned_det_count: deps.pruned_det_count,
        data_det_evals: 0,
        param_det_evals: 0,
    };
    let mut columns: BTreeMap<&'m str, Vec<Vec<f64>>> = BTreeMap::new();

    if uses_rng {
        let mut env = EffectEnv::build_for_data(model, data, Some(&deps.data_vars))
            .map_err(outcome_to_string)?;
        if !deps.data_dets.is_empty() {
            env.set_allow_log_zero(false);
            try_eval_deterministics_subset(model, &mut env, &deps.data_dets);
            stats.data_det_evals += deps.data_dets.len();
        }
        for (idx, draw) in draws.iter().enumerate() {
            let params = draw_to_param_env_subset(model, draw, &deps.param_vars);
            env.bind_params(&params, Some(&deps.param_vars))
                .map_err(outcome_to_string)?;
            env.rng_seed = Some(emit_seed(config, idx)?);
            for &vid in &deps.param_dets {
                env.vars_mut().remove(&vid);
            }
            if !deps.param_dets.is_empty() {
                env.set_allow_log_zero(false);
                try_eval_deterministics_subset(model, &mut env, &deps.param_dets);
                stats.param_det_evals += deps.param_dets.len();
            }
            env.set_allow_log_zero(true);
            for emit in group {
                let value = env
                    .eval_expr(emit.expr)
                    .and_then(|t| t.to_f64_vec(emit.span))
                    .map_err(outcome_to_string)?;
                if let Some(bad) = value.iter().find(|v| !v.is_finite()) {
                    return Err(format!("value {bad} at posterior draw {idx}"));
                }
                columns.entry(&emit.name).or_default().push(value);
            }
        }
    } else {
        let mut ctx = EvalContext::build_for_data(model, data, Some(&deps.data_vars))
            .map_err(outcome_to_string)?;
        if !deps.data_dets.is_empty() {
            ctx.eval_deterministics_subset(&deps.data_dets)
                .map_err(outcome_to_string)?;
            stats.data_det_evals += deps.data_dets.len();
        }
        for (idx, draw) in draws.iter().enumerate() {
            let params = draw_to_param_env_subset(model, draw, &deps.param_vars);
            ctx.bind_params(&params, Some(&deps.param_vars))
                .map_err(outcome_to_string)?;
            for &vid in &deps.param_dets {
                ctx.vars_mut().remove(&vid);
            }
            if !deps.param_dets.is_empty() {
                ctx.set_allow_log_zero(false);
                ctx.eval_deterministics_subset(&deps.param_dets)
                    .map_err(outcome_to_string)?;
                stats.param_det_evals += deps.param_dets.len();
            }
            // Permit exact `log(0) = -inf` (e.g. out-of-support `*_lpdf`/`*_lpmf` guards)
            // while evaluating `emit` generated quantities without affecting deterministics.
            ctx.set_allow_log_zero(true);
            for emit in group {
                let value = ctx
                    .eval_expr(emit.expr)
                    .and_then(|t| t.to_f64_vec(emit.span))
                    .map_err(outcome_to_string)?;
                if let Some(bad) = value.iter().find(|v| !v.is_finite()) {
                    return Err(format!("value {bad} at posterior draw {idx}"));
                }
                columns.entry(&emit.name).or_default().push(value);
            }
        }
    }
    Ok((columns, stats))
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

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_ref::RefInterpreter;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    #[test]
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn eval_group_prunes_unreferenced_and_hoists_stage_data_dets() {
        let src = r"model hoist_prune[N, K](X: real[N, K], y: real[N], neg_one: real) {
    let means_X = mean(X, N)
    let Xc = X - transpose(expand(means_X, N))
    let dead_data_det = log(neg_one)
    Intercept ~ normal(0, 5)
    b: real[K] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    let mu_unused = Intercept + Xc @ b
    let dead_param_det = log(0 - sigma)
    used_param_det = 2.0 * Intercept
    plate i in N {
        observe y[i] ~ normal(mu_unused[i], sigma)
    }
    emit b_Intercept = Intercept - dot(means_X, b)
    emit scaled_intercept = used_param_det + 1.0
    emit y_pred = normal_rng(Intercept - dot(means_X, b), sigma)
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");

        // Clean reference copy without the unreferenced faulting deterministics for bit-exact parity.
        let clean_src = src
            .replace("    let dead_data_det = log(neg_one)\n", "")
            .replace("    let dead_param_det = log(0 - sigma)\n", "");
        let clean_model = compile_source(&clean_src, &ModuleRegistry::new(), None).expect("clean");

        let n = 64usize;
        let k = 2usize;
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f64> = (0..n)
            .flat_map(|i| [((i % 7) as f64) * 0.5, ((i % 5) as f64) * -0.25 + 1.0])
            .collect();
        let y = vec![0.5; n];
        let data = DataEnv::new()
            .with_dim("N", n)
            .with_dim("K", k)
            .with_reals("X", x)
            .with_reals("y", y)
            .with_real("neg_one", -1.0);

        let n_chains = 2usize;
        let n_draws = 50usize;
        let total_draws = n_chains * n_draws;
        let cfg = SampleConfig {
            n_chains,
            n_warmup: 0,
            n_draws,
            seed: 42,
        };
        #[allow(clippy::cast_precision_loss)]
        let draws: Vec<Draw> = (0..total_draws)
            .map(|i| {
                let t = (i as f64) * 0.01;
                let mut values = BTreeMap::new();
                values.insert("Intercept".to_owned(), vec![1.0 + t]);
                values.insert("b".to_owned(), vec![0.5 - 0.1 * t, -0.3 + 0.2 * t]);
                values.insert("sigma".to_owned(), vec![0.8 + 0.05 * t]);
                Draw {
                    values,
                    discrete: BTreeMap::new(),
                }
            })
            .collect();

        // 1. Pure emits: `b_Intercept` (uses `means_X`) + `scaled_intercept` (uses `used_param_det`).
        //    Unreferenced `Xc`, `dead_data_det`, `mu_unused`, `dead_param_det` (4 dets) MUST be pruned!
        //    `means_X` MUST be evaluated EXACTLY ONCE across all 100 draws (hoisted)!
        let pure_group: Vec<&EmitDecl> =
            model.emits.iter().filter(|e| e.name != "y_pred").collect();
        let (pure_cols, pure_stats) =
            eval_group_with_stats(&model, &data, &cfg, &draws, &pure_group, false)
                .expect("pure eval_group must succeed despite dead faulting deterministics");
        assert_eq!(pure_stats.pruned_det_count, 4, "{pure_stats:?}");
        assert_eq!(
            pure_stats.data_det_evals, 1,
            "Stage::Data det `means_X` must be hoisted and evaluated once: {pure_stats:?}"
        );
        assert_eq!(
            pure_stats.param_det_evals, total_draws,
            "Only `used_param_det` should evaluate once per draw: {pure_stats:?}"
        );

        // Bit-for-bit equality against RefInterpreter::eval_emits on every draw!
        let mut clean_pure = clean_model.clone();
        clean_pure.emits.retain(|e| e.name != "y_pred");
        let interp = RefInterpreter::new(&clean_pure);
        for (idx, draw) in draws.iter().enumerate() {
            let params = ParamEnv::new()
                .with_reals("Intercept", draw.values["Intercept"].clone())
                .with_reals("b", draw.values["b"].clone())
                .with_reals("sigma", draw.values["sigma"].clone());
            let expected = interp.eval_emits(&data, &params).expect("ref eval_emits");
            for name in ["b_Intercept", "scaled_intercept"] {
                let got = &pure_cols[name][idx];
                let want = &expected[name];
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(want) {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "draw {idx} emit `{name}` mismatch: got={g}, want={w}"
                    );
                }
            }
        }

        // 2. Random emit `y_pred`: uses `means_X`, prunes 5 dets (including `used_param_det`),
        //    hoists `means_X` to 1 eval total, and evaluates 0 param dets per draw.
        let rng_group: Vec<&EmitDecl> = model.emits.iter().filter(|e| e.name == "y_pred").collect();
        let (rng_cols, rng_stats) =
            eval_group_with_stats(&model, &data, &cfg, &draws, &rng_group, true)
                .expect("rng eval_group must succeed");
        assert_eq!(rng_stats.pruned_det_count, 5, "{rng_stats:?}");
        assert_eq!(rng_stats.data_det_evals, 1, "{rng_stats:?}");
        assert_eq!(rng_stats.param_det_evals, 0, "{rng_stats:?}");
        assert_eq!(rng_cols["y_pred"].len(), total_draws);
        assert!(
            rng_cols["y_pred"]
                .iter()
                .all(|v| v.len() == 1 && v[0].is_finite())
        );
    }
}
