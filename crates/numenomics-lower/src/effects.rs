//! Blood-style evidence-passing PPL effect handlers over immutable Level 1 [`Model`].
//!
//! All three handlers operate on `&Model` without ever mutating the generative graph:
//! - [`PriorPredictive`]: deterministic forward simulation of `(params, y_sim)`.
//! - [`PointwiseLogLik`]: per-observation `log_lik[i]` across all [`FactorRole::Observed`]
//!   factors for PSIS-LOO / WAIC.
//! - [`Condition`]: Pearl-style `do` / fixed-parameter interventions that cut intervened
//!   latent priors cleanly and evaluate via [`RefInterpreter`].

use crate::dist_sample::{
    InversionResult, SampleError, sample_dist_checked, sample_dist_with_redraw,
    sample_truncated_by_inversion,
};
use crate::target::{
    Target, check_prior_event, check_support, distribution_inputs, is_exchangeable, var_len,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{
    Atom, DimId, DimKind, DistFamily, DistModifier, Draw, Dtype, ExprId, ExprKind, Factor,
    FactorId, FactorKind, FactorRole, FaultKind, Literal, Model, Outcome, PotentialRole, ReduceOp,
    Size, SourceSpan, Support, VarDecl, VarId, VarKind, parse_user_algebra_kernel,
    parse_user_ode_kernel,
};
use numenomics_ref::tensor::{Scalar, Tensor, compute_strides, unflatten};
use numenomics_ref::{DataEnv, EvalContext, ParamEnv, RefInterpreter};
use std::collections::{BTreeMap, BTreeSet};

/// Result of running the [`PriorPredictive`] effect handler.
#[derive(Debug, Clone)]
pub struct PriorPredictiveSample {
    /// Forward-simulated constrained latent parameters.
    pub params: ParamEnv,
    /// Forward-simulated observations keyed by observed variable name.
    pub y_sim: BTreeMap<String, Vec<f64>>,
}

/// Fixed leading prefix along one or more extended `Seq` dimensions for
/// [`PriorPredictive::sample_continuation`].
#[derive(Debug, Clone)]
pub(crate) struct ContinuationPrefix {
    /// Original (prefix) length `T` of each extended `Seq` dimension.
    /// The `DataEnv` passed to `sample_continuation` supplies the extended length `T + H`.
    pub(crate) prefix_dim_lens: BTreeMap<DimId, usize>,
    /// Fixed prefix values (in row-major order of the original prefix shape) for local
    /// sequence latents and observed sequence targets.
    pub(crate) prefix_values: BTreeMap<VarId, Vec<f64>>,
}

/// Attempts of a rejection step before the target region counts as unreachable.
pub(crate) const MAX_PRIOR_ATTEMPTS: usize = 4_096;

/// Forward-simulation effect handler generating `(params, y_sim)` from a [`Model`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PriorPredictive;

impl PriorPredictive {
    /// Forward-simulates all latent priors and observed likelihoods in declaration order
    /// using a deterministic Philox-4x32-10 [`Substream`].
    ///
    /// The draw follows the joint density of the model, `p(theta) 1[theta in support] p(y | theta)`:
    /// a latent that its prior puts outside its declared support, such as
    /// `tau: positive ~ normal(0, 1)`, discards the whole attempt.
    ///
    /// # Errors
    /// Returns an error string if required dimension/data bindings are missing, an
    /// expression or distribution parameter is unsupported/invalid, sampling fails, a
    /// parameter has no prior, two factors target the same element (their product is not a
    /// distribution one can simulate factor by factor), or no attempt falls into the support.
    pub fn sample(
        &self,
        model: &Model,
        data: &DataEnv,
        seed: u64,
    ) -> Result<PriorPredictiveSample, String> {
        Self::sample_counted(model, data, seed).map(|(draw, _)| draw)
    }

    /// [`Self::sample`] and the number of attempts it took.
    pub(crate) fn sample_counted(
        model: &Model,
        data: &DataEnv,
        seed: u64,
    ) -> Result<(PriorPredictiveSample, usize), String> {
        Self::sample_counted_with_prefix(model, data, None, seed)
    }

    /// Forward-simulates the suffix `t >= T` of one or more extended `Seq` dimensions,
    /// keeping the leading prefix `0..T` of local latents and observed targets fixed to
    /// `prefix`.
    pub(crate) fn sample_continuation(
        model: &Model,
        data: &DataEnv,
        prefix: &ContinuationPrefix,
        seed: u64,
    ) -> Result<PriorPredictiveSample, String> {
        Self::sample_counted_with_prefix(model, data, Some(prefix), seed).map(|(draw, _)| draw)
    }

    fn sample_counted_with_prefix(
        model: &Model,
        data: &DataEnv,
        prefix: Option<&ContinuationPrefix>,
        seed: u64,
    ) -> Result<(PriorPredictiveSample, usize), String> {
        for factor in &model.factors {
            match &factor.kind {
                FactorKind::Dist { .. } => {}
                FactorKind::Potential {
                    role: PotentialRole::FlatPrior { target },
                    ..
                } => {
                    let name = model.var(*target).map_or("?", |v| v.name.as_str());
                    return Err(format!(
                        "parameter `{name}` has an improper `flat()` prior and cannot be simulated"
                    ));
                }
                FactorKind::Potential { .. } => {
                    return Err(
                        "PriorPredictive cannot forward-simulate a `potential` or custom `dist` factor without a generative sampler"
                            .to_owned(),
                    );
                }
                FactorKind::LogQuad { .. } | FactorKind::Table { .. } => {
                    return Err(
                        "PriorPredictive requires an unlowered Level-1 model without LogQuad/Table factors"
                            .to_owned(),
                    );
                }
            }
        }
        let mut last_numerical_err: Option<String> = None;
        for attempt in 0..MAX_PRIOR_ATTEMPTS {
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, attempt as u64);
            if let Some(draw) =
                Self::attempt(model, data, prefix, &mut last_numerical_err, &mut rng)?
            {
                return Ok((draw, attempt + 1));
            }
        }
        if let Some(err) = last_numerical_err {
            return Err(format!(
                "none of {MAX_PRIOR_ATTEMPTS} prior draws succeeded (last numerical error: {err})"
            ));
        }
        Err(format!(
            "none of {MAX_PRIOR_ATTEMPTS} prior draws lies inside the parameter bounds"
        ))
    }

    /// One pass over the factors, or `None` if a latent left its support.
    #[allow(clippy::too_many_lines)]
    fn attempt(
        model: &Model,
        data: &DataEnv,
        prefix: Option<&ContinuationPrefix>,
        last_numerical_err: &mut Option<String>,
        rng: &mut Substream,
    ) -> Result<Option<PriorPredictiveSample>, String> {
        let dim_sizes = resolve_dim_sizes(model, data).map_err(outcome_to_string)?;

        let observed_target_ids: Vec<VarId> = model
            .factors
            .iter()
            .filter_map(|f| match &f.kind {
                FactorKind::Dist {
                    value,
                    role: FactorRole::Observed,
                    ..
                } => root_var_id(model, *value),
                _ => None,
            })
            .collect();

        let mut env = EffectEnv::from_data_only(model, data, dim_sizes, &observed_target_ids)?;
        let mut params = ParamEnv::new();
        let mut y_sim: BTreeMap<String, Vec<f64>> = BTreeMap::new();

        // Values of every parameter and observed target; states of a finite latent are whole.
        // A parameter element is NaN until it is drawn, so that reading it early is an error.
        let mut values: BTreeMap<VarId, Vec<f64>> = BTreeMap::new();
        let mut drawn: BTreeMap<VarId, Vec<bool>> = BTreeMap::new();
        let mut unchecked: Vec<VarId> = Vec::new();

        for var in &model.vars {
            if var.kind == VarKind::Param || observed_target_ids.contains(&var.id) {
                let len = var_len(&env, var);
                let undrawn = if var.kind == VarKind::Param || prefix.is_some() {
                    f64::NAN
                } else {
                    0.0
                };
                values.insert(var.id, vec![undrawn; len]);
                drawn.insert(var.id, vec![false; len]);
            }
        }

        if let Some(pref) = prefix {
            seed_continuation_prefix(model, pref, &mut env, &mut values, &mut drawn)?;
        }

        // First populate any deterministic variables that only depend on data.
        try_eval_deterministics(model, &mut env);

        let mut factor_idx = 0usize;
        while factor_idx < model.factors.len() {
            if let Some(pref) = prefix
                && let Some(group_end) = lockstep_group_end(model, factor_idx, pref)
            {
                let group = &model.factors[factor_idx..group_end];
                if !run_lockstep_continuation_group(
                    model,
                    group,
                    &mut env,
                    &mut values,
                    &mut drawn,
                    &mut unchecked,
                    last_numerical_err,
                    rng,
                )? {
                    return Ok(None);
                }
                factor_idx = group_end;
                continue;
            }

            let factor = &model.factors[factor_idx];
            factor_idx += 1;
            let FactorKind::Dist {
                family,
                value,
                args,
                role,
            } = &factor.kind
            else {
                return Err(
                    "PriorPredictive cannot forward-simulate a `potential` or custom `dist` factor without a generative sampler"
                        .to_owned(),
                );
            };

            let plate_shape: Vec<usize> =
                factor.plates.iter().map(|d| env.dim_sizes()[d]).collect();
            let total = shape_len(&plate_shape);
            let strides = compute_strides(&plate_shape);

            let var = root_var_id(model, *value)
                .and_then(|vid| model.var(vid))
                .filter(|var| values.contains_key(&var.id))
                .ok_or_else(|| {
                    format!(
                        "the target of `{}` is not a parameter or data variable",
                        family.as_str()
                    )
                })?;
            let latent = *role == FactorRole::Latent;
            let reads_target =
                |roots: &[ExprId]| any_reachable(model, roots, |k| is_ref_to(k, |v| v == var.id));
            let self_referencing = reads_target(&distribution_inputs(factor, args));
            let dependents: Vec<VarId> = (model.vars.iter())
                .filter(|v| v.kind == VarKind::Deterministic)
                .filter(|v| v.init.is_some_and(|init| reads_target(&[init])))
                .map(|v| v.id)
                .collect();

            for flat in 0..total {
                let coords = unflatten(flat, &strides, &plate_shape);
                env.plate_indices_mut().clear();
                for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                    env.plate_indices_mut().insert(dim, coord);
                }

                let target = Target::resolve(model, *value, &mut env)?;
                let indices = target.indices();
                if prefix.is_some() {
                    let seen = &drawn[&var.id];
                    let all_drawn = indices.iter().all(|&i| seen[i]);
                    if all_drawn {
                        continue;
                    }
                    if indices.iter().any(|&i| seen[i]) {
                        return Err(format!(
                            "continuation event for `{}` straddles the observed prefix boundary",
                            var.name
                        ));
                    }
                }

                // Refresh deterministics that may depend on previously sampled latents.
                try_eval_deterministics(model, &mut env);

                let mut arg_tensors = Vec::with_capacity(args.len() + 1);
                for &aid in args {
                    arg_tensors.push(env.eval_expr(aid).map_err(outcome_to_string)?);
                }
                if !latent
                    && matches!(
                        *family,
                        DistFamily::Multinomial
                            | DistFamily::MultinomialLogit
                            | DistFamily::DirichletMultinomial
                    )
                    && let Some(total_n) =
                        observed_multinomial_total(&var.name, &indices, &data.ints, &data.reals)
                {
                    arg_tensors.push(Tensor::scalar(Scalar::Real(total_n)));
                }

                if latent {
                    check_prior_event(var, *family, &target)?;
                }
                let Some(sampled) = sample_prior_predictive_factor(
                    *family,
                    &arg_tensors,
                    Some(&target.event_shape()),
                    factor,
                    latent,
                    &mut env,
                    last_numerical_err,
                    rng,
                )?
                else {
                    return Ok(None);
                };

                if indices.len() != sampled.len() {
                    return Err(format!(
                        "`{}` draws {} values for the {} elements of its target in `{}`",
                        family.as_str(),
                        sampled.len(),
                        indices.len(),
                        var.name
                    ));
                }
                let buf = values.entry(var.id).or_default();
                let seen = drawn.entry(var.id).or_default();
                for (index, v) in indices.into_iter().zip(sampled) {
                    if std::mem::replace(&mut seen[index], true) {
                        return Err(format!(
                            "`{}[{index}]` is the target of more than one `~` or `observe`; the \
                             product of their densities cannot be simulated",
                            var.name
                        ));
                    }
                    buf[index] = v;
                }
                if self_referencing {
                    env.bind(var, buf, &dependents);
                }
            }
            env.plate_indices_mut().clear();

            if !latent {
                if let Some(buf) = values.get(&var.id) {
                    env.bind(var, buf, &dependents);
                }
                continue;
            }
            let complete = drawn[&var.id].iter().all(|&d| d);
            if let Some(buf) = values.get_mut(&var.id) {
                if prefix.is_none()
                    && let Support::Ordered(dim) | Support::PositiveOrdered(dim) = var.ty.support
                    && complete
                    && is_exchangeable(model, factor, dim)
                {
                    for event in buf.chunks_mut(env.dim_sizes()[&dim].max(1)) {
                        event.sort_by(f64::total_cmp);
                    }
                }
                env.bind(var, buf, &dependents);
                // Reject before a later factor reads the value, unless its bounds are not drawn.
                if complete {
                    match check_support(&mut env, var, buf) {
                        Ok(()) => {}
                        Err(Outcome::OutsideSupport) => return Ok(None),
                        Err(_) => unchecked.push(var.id),
                    }
                }
            }
        }

        for var in &model.vars {
            if var.kind == VarKind::Param && drawn[&var.id].iter().any(|&d| !d) {
                return Err(format!(
                    "parameter `{}` has no prior to simulate from",
                    var.name
                ));
            }
            if prefix.is_some()
                && observed_target_ids.contains(&var.id)
                && drawn[&var.id].iter().any(|&d| !d)
            {
                return Err(format!(
                    "observed target `{}` has undrawn continuation entries",
                    var.name
                ));
            }
        }
        try_eval_deterministics(model, &mut env);
        for var in unchecked.into_iter().filter_map(|vid| model.var(vid)) {
            match check_support(&mut env, var, &values[&var.id]) {
                Ok(()) => {}
                Err(Outcome::OutsideSupport) => return Ok(None),
                Err(fault) => return Err(outcome_to_string(fault)),
            }
        }

        for var in &model.vars {
            let Some(vals) = values.remove(&var.id) else {
                continue;
            };
            let name = var.name.clone();
            if var.kind != VarKind::Param {
                y_sim.insert(name, vals);
            } else if matches!(var.ty.support, Support::Finite(_)) {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let states = vals.iter().map(|&v| v as usize).collect();
                params.discrete.insert(name, states);
            } else {
                params.reals.insert(name, vals);
            }
        }

        Ok(Some(PriorPredictiveSample { params, y_sim }))
    }
}

/// Copies fixed prefix entries into the extended `values`/`drawn` buffers and binds them
/// into `env` so `t = T` transitions read the exact posterior terminal state / observed lag.
fn seed_continuation_prefix(
    model: &Model,
    prefix: &ContinuationPrefix,
    env: &mut EffectEnv<'_>,
    values: &mut BTreeMap<VarId, Vec<f64>>,
    drawn: &mut BTreeMap<VarId, Vec<bool>>,
) -> Result<(), String> {
    for (&var_id, pref_vals) in &prefix.prefix_values {
        let Some(var) = model.var(var_id) else {
            return Err(format!("unknown continuation prefix variable {var_id:?}"));
        };
        if !values.contains_key(&var_id) {
            continue;
        }
        let full_shape = var_shape(&var.ty.dims, env.dim_sizes());
        let old_shape: Vec<usize> = var
            .ty
            .dims
            .iter()
            .map(|d| {
                prefix
                    .prefix_dim_lens
                    .get(d)
                    .copied()
                    .unwrap_or_else(|| env.dim_sizes()[d])
            })
            .collect();
        let old_len = shape_len(&old_shape);
        if pref_vals.len() != old_len {
            return Err(format!(
                "continuation prefix for `{}` has {} elements, expected {old_len} for shape {old_shape:?}",
                var.name,
                pref_vals.len()
            ));
        }
        let old_strides = compute_strides(&old_shape);
        let full_strides = compute_strides(&full_shape);
        let buf = values.get_mut(&var_id).expect("var present in values");
        let seen = drawn.get_mut(&var_id).expect("var present in drawn");
        for (old_flat, &val) in pref_vals.iter().enumerate() {
            let coords = unflatten(old_flat, &old_strides, &old_shape);
            let new_flat: usize = coords.iter().zip(&full_strides).map(|(&c, &s)| c * s).sum();
            buf[new_flat] = val;
            seen[new_flat] = true;
        }
        env.bind(var, buf, &[]);
    }
    Ok(())
}

/// Detects consecutive factors sharing the same `Seq`-continued plates where an earlier
/// factor reads the target of a later factor (e.g. latent state depending on `y[t - 1]`).
fn lockstep_group_end(model: &Model, start: usize, prefix: &ContinuationPrefix) -> Option<usize> {
    let first = model.factors.get(start)?;
    if first.plates.is_empty()
        || !first
            .plates
            .iter()
            .any(|d| prefix.prefix_dim_lens.contains_key(d))
    {
        return None;
    }
    let mut end = start + 1;
    while end < model.factors.len() && model.factors[end].plates == first.plates {
        end += 1;
    }
    if end - start < 2 {
        return None;
    }
    let group = &model.factors[start..end];
    let mut targets = Vec::with_capacity(group.len());
    for factor in group {
        let FactorKind::Dist { value, .. } = &factor.kind else {
            return None;
        };
        targets.push(root_var_id(model, *value)?);
    }
    let has_back_dep = group.iter().enumerate().any(|(i, factor)| {
        let FactorKind::Dist { args, .. } = &factor.kind else {
            return false;
        };
        let inputs = distribution_inputs(factor, args);
        targets[i + 1..]
            .iter()
            .any(|&later_var| any_reachable(model, &inputs, |k| is_ref_to(k, |v| v == later_var)))
    });
    has_back_dep.then_some(end)
}

/// Runs a lockstep group of `Seq`-plated factors step-by-step in `flat` order so feedback
/// like `z[t] <- y[t - 1]` and `y[t] <- z[t]` sees each newly simulated step immediately.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn run_lockstep_continuation_group(
    model: &Model,
    group: &[Factor],
    env: &mut EffectEnv<'_>,
    values: &mut BTreeMap<VarId, Vec<f64>>,
    drawn: &mut BTreeMap<VarId, Vec<bool>>,
    unchecked: &mut Vec<VarId>,
    last_numerical_err: &mut Option<String>,
    rng: &mut Substream,
) -> Result<bool, String> {
    let plates = &group[0].plates;
    let plate_shape: Vec<usize> = plates.iter().map(|d| env.dim_sizes()[d]).collect();
    let total = shape_len(&plate_shape);
    let strides = compute_strides(&plate_shape);

    let mut meta = Vec::with_capacity(group.len());
    for factor in group {
        let FactorKind::Dist {
            family,
            value,
            args,
            role,
        } = &factor.kind
        else {
            return Err("lockstep continuation only supports Dist factors".to_owned());
        };
        let var = root_var_id(model, *value)
            .and_then(|vid| model.var(vid))
            .filter(|var| values.contains_key(&var.id))
            .ok_or_else(|| {
                format!(
                    "the target of `{}` is not a parameter or data variable",
                    family.as_str()
                )
            })?;
        let reads_target =
            |roots: &[ExprId]| any_reachable(model, roots, |k| is_ref_to(k, |v| v == var.id));
        let dependents: Vec<VarId> = (model.vars.iter())
            .filter(|v| v.kind == VarKind::Deterministic)
            .filter(|v| v.init.is_some_and(|init| reads_target(&[init])))
            .map(|v| v.id)
            .collect();
        meta.push((
            factor,
            *family,
            *value,
            args.as_slice(),
            *role == FactorRole::Latent,
            var,
            dependents,
        ));
    }

    for flat in 0..total {
        let coords = unflatten(flat, &strides, &plate_shape);
        env.plate_indices_mut().clear();
        for (&dim, &coord) in plates.iter().zip(&coords) {
            env.plate_indices_mut().insert(dim, coord);
        }
        for &(factor, family, value, args, latent, var, ref dependents) in &meta {
            let target = Target::resolve(model, value, env)?;
            let indices = target.indices();
            let all_drawn = indices.iter().all(|&i| drawn[&var.id][i]);
            if all_drawn {
                continue;
            }
            if indices.iter().any(|&i| drawn[&var.id][i]) {
                return Err(format!(
                    "continuation event for `{}` straddles the observed prefix boundary",
                    var.name
                ));
            }
            try_eval_deterministics(model, env);
            let mut arg_tensors = Vec::with_capacity(args.len());
            for &aid in args {
                arg_tensors.push(env.eval_expr(aid).map_err(outcome_to_string)?);
            }
            if latent {
                check_prior_event(var, family, &target)?;
            }
            let Some(sampled) = sample_prior_predictive_factor(
                family,
                &arg_tensors,
                Some(&target.event_shape()),
                factor,
                latent,
                env,
                last_numerical_err,
                rng,
            )?
            else {
                return Ok(false);
            };
            if indices.len() != sampled.len() {
                return Err(format!(
                    "`{}` draws {} values for the {} elements of its target in `{}`",
                    family.as_str(),
                    sampled.len(),
                    indices.len(),
                    var.name
                ));
            }
            let buf = values.entry(var.id).or_default();
            let seen = drawn.entry(var.id).or_default();
            for (index, v) in indices.into_iter().zip(sampled) {
                if std::mem::replace(&mut seen[index], true) {
                    return Err(format!(
                        "`{}[{index}]` is the target of more than one `~` or `observe`; the \
                         product of their densities cannot be simulated",
                        var.name
                    ));
                }
                buf[index] = v;
            }
            env.bind(var, buf, dependents);
        }
    }
    env.plate_indices_mut().clear();

    for &(_, _, _, _, latent, var, ref dependents) in &meta {
        let complete = drawn[&var.id].iter().all(|&d| d);
        if let Some(buf) = values.get(&var.id) {
            env.bind(var, buf, dependents);
            if latent && complete {
                match check_support(env, var, buf) {
                    Ok(()) => {}
                    Err(Outcome::OutsideSupport) => return Ok(false),
                    Err(_) => unchecked.push(var.id),
                }
            }
        }
    }
    Ok(true)
}

/// Samples one factor event inside [`PriorPredictive`].
///
/// For untruncated latent draws, a numerical boundary/underflow error records
/// `last_numerical_err` and returns `Ok(None)` so the caller rejects and retries the full
/// joint attempt. Observed draws use capped per-event boundary redraws so rare rounding onto
/// an open boundary (e.g. `beta(50, 0.05)`) does not fail simulation while genuinely
/// unrepresentable distributions (e.g. `log_normal(-1000, 1)`) still return `Err`.
#[allow(clippy::too_many_arguments)]
fn sample_prior_predictive_factor(
    family: DistFamily,
    args: &[Tensor],
    event_shape: Option<&[usize]>,
    factor: &Factor,
    latent: bool,
    env: &mut EffectEnv<'_>,
    last_numerical_err: &mut Option<String>,
    rng: &mut Substream,
) -> Result<Option<Vec<f64>>, String> {
    let untruncated = factor
        .modifier
        .as_ref()
        .and_then(DistModifier::trunc_bounds)
        .is_none();
    let res = if latent {
        sample_modified_checked(family, args, event_shape, factor, env, rng)
    } else {
        sample_modified_with_redraw(family, args, event_shape, factor, env, rng)
    };
    match res {
        Ok(draw) => Ok(Some(draw)),
        Err(SampleError::Numerical(msg)) if latent && untruncated => {
            *last_numerical_err = Some(msg);
            Ok(None)
        }
        Err(e) => Err(format!(
            "PriorPredictive sampling failed for {}: {}",
            family.as_str(),
            e.into_message()
        )),
    }
}

/// Draws one event of `factor`, honouring `| trunc(lo, hi)` by rejection, or by inversion of the
/// CDF where the region is too improbable for that.
///
/// Untruncated draws apply a capped boundary redraw (`MAX_BOUNDARY_REDRAWS`) so occasional
/// floating-point rounding onto an open support boundary does not fail prediction, while
/// invalid parameters and genuinely unrepresentable distributions still return `Err`.
/// `mi` and `weight` do not change what is drawn, and `cens` yields the uncensored value.
pub(crate) fn sample_modified(
    family: DistFamily,
    args: &[Tensor],
    event_shape: Option<&[usize]>,
    factor: &Factor,
    env: &mut EffectEnv<'_>,
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    sample_modified_with_redraw(family, args, event_shape, factor, env, rng)
        .map_err(SampleError::into_message)
}

/// Like [`sample_modified_checked`], using capped per-event boundary redraws when untruncated.
fn sample_modified_with_redraw(
    family: DistFamily,
    args: &[Tensor],
    event_shape: Option<&[usize]>,
    factor: &Factor,
    env: &mut EffectEnv<'_>,
    rng: &mut Substream,
) -> Result<Vec<f64>, SampleError> {
    if factor
        .modifier
        .as_ref()
        .and_then(DistModifier::trunc_bounds)
        .is_none()
    {
        return sample_dist_with_redraw(family, args, event_shape, rng, factor.span);
    }
    sample_modified_checked(family, args, event_shape, factor, env, rng)
}

/// Like [`sample_modified`], preserving whether a failure came from invalid arguments/bounds or
/// from numerical overflow/underflow/boundary rounding on valid parameters.
pub(crate) fn sample_modified_checked(
    family: DistFamily,
    args: &[Tensor],
    event_shape: Option<&[usize]>,
    factor: &Factor,
    env: &mut EffectEnv<'_>,
    rng: &mut Substream,
) -> Result<Vec<f64>, SampleError> {
    let Some(bounds) = factor
        .modifier
        .as_ref()
        .and_then(DistModifier::trunc_bounds)
    else {
        return sample_dist_checked(family, args, event_shape, rng, factor.span);
    };
    let mut eval_bound = |expr: Option<ExprId>, which: &str| -> Result<Option<f64>, SampleError> {
        let Some(e) = expr else {
            return Ok(None);
        };
        let value = env
            .eval_expr(e)
            .and_then(|t| t.to_scalar(factor.span))
            .and_then(|s| s.as_f64(factor.span))
            .map_err(|o| SampleError::Invalid(outcome_to_string(o)))?;
        if !value.is_finite() {
            return Err(SampleError::Invalid(format!(
                "non-finite {which} truncation bound in `{}`: {value}",
                family.as_str()
            )));
        }
        Ok(Some(value))
    };
    let lo = eval_bound(bounds.lo, "lower")?;
    let hi = eval_bound(bounds.hi, "upper")?;
    if let (Some(a), Some(b)) = (lo, hi)
        && a > b
    {
        return Err(SampleError::Invalid(format!(
            "empty truncation interval `trunc({a}, {b})` in `{}`",
            family.as_str()
        )));
    }
    let in_interval = |v: f64| lo.is_none_or(|a| v >= a) && hi.is_none_or(|b| v <= b);
    let mut numerical_err: Option<String> = None;
    let mut inversion_tried = false;
    for _ in 0..MAX_PRIOR_ATTEMPTS {
        match sample_dist_checked(family, args, event_shape, rng, factor.span) {
            Ok(draw) => {
                if draw.iter().all(|&v| in_interval(v)) {
                    return Ok(draw);
                }
            }
            Err(SampleError::Invalid(e)) => return Err(SampleError::Invalid(e)),
            Err(SampleError::Numerical(e)) => {
                numerical_err = Some(e);
                if !inversion_tried {
                    inversion_tried = true;
                    match sample_truncated_by_inversion(family, args, (lo, hi), rng, factor.span) {
                        InversionResult::Draw(draw) => return Ok(vec![draw]),
                        InversionResult::Unreachable => {
                            return Err(SampleError::Numerical(numerical_err.unwrap_or_default()));
                        }
                        InversionResult::Unsupported => {}
                    }
                }
            }
        }
    }
    // The region may be far in a tail and still have a density, as when a posterior draw puts
    // the location of a truncated likelihood well outside its bounds.
    if !inversion_tried
        && let InversionResult::Draw(draw) =
            sample_truncated_by_inversion(family, args, (lo, hi), rng, factor.span)
    {
        return Ok(vec![draw]);
    }
    if let Some(err) = numerical_err {
        return Err(SampleError::Numerical(err));
    }
    let fmt_bound = |b: Option<f64>| b.map_or_else(|| "_".to_owned(), |v| v.to_string());
    Err(SampleError::Numerical(format!(
        "none of {MAX_PRIOR_ATTEMPTS} draws lies inside `trunc({}, {})`",
        fmt_bound(lo),
        fmt_bound(hi),
    )))
}

/// Output of the [`PointwiseLogLik`] effect handler for PSIS-LOO / WAIC.
#[derive(Debug, Clone)]
pub struct PointwiseLogLikResult {
    /// Per-observation log-likelihoods concatenated across all [`FactorRole::Observed`] factors.
    pub log_lik: Vec<f64>,
    /// Total observed log-likelihood (`sum(log_lik)`).
    pub total: f64,
    /// Per-factor breakdown of pointwise log-likelihood vectors.
    pub by_factor: Vec<(FactorId, Vec<f64>)>,
}

/// Effect handler evaluating per-observation `log_lik[i]` across all observed likelihood
/// factors (including modified `| cens`, `| weight`, `| trunc`, `| mi`, and custom `dist`
/// observations) via [`EvalContext`], guaranteeing bit-for-bit parity with [`RefInterpreter`].
///
/// Missing entries skipped by `| mi(is_missing)` (or synthesized `real?` missingness) are
/// excluded from `log_lik` and `by_factor` so `n_obs`, SE, Pareto-k, and stacking reflect
/// only observed data points.
#[derive(Debug, Clone, Copy, Default)]
pub struct PointwiseLogLik;

impl PointwiseLogLik {
    /// Evaluates pointwise log-likelihoods for all observed likelihood factors of `model`
    /// at `(data, params)`.
    ///
    /// # Errors
    /// Returns an error string if data/parameter bindings are missing, support checks fail,
    /// the model contains an ambiguous data-dependent raw `potential` or lowered
    /// `LogQuad`/`Table` factor, or any observed factor evaluates to `OutsideSupport` or a fault.
    pub fn eval(
        &self,
        model: &Model,
        data: &DataEnv,
        params: &ParamEnv,
    ) -> Result<PointwiseLogLikResult, String> {
        let mut ctx = EvalContext::build(model, data, params).map_err(outcome_to_string)?;
        ctx.check_supports().map_err(outcome_to_string)?;
        ctx.eval_deterministics().map_err(outcome_to_string)?;

        let mut all_log_lik = Vec::new();
        let mut by_factor = Vec::new();
        let mut total = 0.0_f64;

        for factor in &model.factors {
            if !classify_observed_factor(model, factor)? {
                continue;
            }
            let raw_ll = ctx.eval_factor_pointwise(factor).map_err(|other| {
                format!(
                    "PointwiseLogLik failed on factor {:?}: {}",
                    factor.id,
                    outcome_to_string(other)
                )
            })?;
            let factor_ll: Vec<f64> = raw_ll.into_iter().flatten().collect();
            total += factor_ll.iter().sum::<f64>();
            all_log_lik.extend_from_slice(&factor_ll);
            by_factor.push((factor.id, factor_ll));
        }

        if !total.is_finite() {
            return Err("PointwiseLogLik produced non-finite total log-likelihood".to_owned());
        }

        Ok(PointwiseLogLikResult {
            log_lik: all_log_lik,
            total,
            by_factor,
        })
    }
}

/// Classifies `factor` as an observed likelihood (`Ok(true)`), a prior (`Ok(false)`),
/// or an ambiguous/unsupported factor (`Err`).
///
/// Uses explicit IR roles (`FactorRole` on `Dist` and `PotentialRole` on `Potential`)
/// so custom `dist` priors with data hyperparameters (`theta ~ my_dist(m0, s0)`) are never
/// misclassified as observations, while raw data-dependent `potential(...)` statements and
/// lowered `LogQuad`/`Table` factors fail closed instead of being silently misclassified.
fn classify_observed_factor(model: &Model, factor: &Factor) -> Result<bool, String> {
    let depends_on_data = |roots: &[ExprId]| {
        any_reachable(model, roots, |k| {
            is_ref_to(k, |vid| {
                model.var(vid).is_some_and(|v| v.kind == VarKind::Data)
            })
        })
    };
    match &factor.kind {
        FactorKind::Dist { role, .. } => Ok(*role == FactorRole::Observed),
        FactorKind::Potential {
            role: PotentialRole::Observed { .. },
            ..
        } => Ok(true),
        FactorKind::Potential {
            role: PotentialRole::Prior { .. } | PotentialRole::FlatPrior { .. },
            ..
        } => Ok(false),
        FactorKind::Potential {
            expr,
            role: PotentialRole::Raw,
            ..
        } => {
            if depends_on_data(&[*expr]) {
                Err(format!(
                    "PointwiseLogLik cannot classify raw `potential` factor {:?} that depends on data \
                     (ambiguous prior penalty vs. observed likelihood); use `observe y ~ custom_dist(...)` \
                     or `param ~ custom_dist(...)` instead",
                    factor.id
                ))
            } else {
                Ok(false)
            }
        }
        FactorKind::LogQuad { .. } | FactorKind::Table { .. } => Err(format!(
            "PointwiseLogLik does not support lowered factor {:?} (LogQuad/Table); evaluate on the unlowered Level-1 Model",
            factor.id
        )),
    }
}

/// Pearl-style `do` / fixed-parameter intervention handler over an immutable [`Model`].
///
/// Intervened latent variables are promoted from [`VarKind::Param`] to [`VarKind::Data`],
/// their [`FactorRole::Latent`] prior factors are cut/removed, and the conditioned model
/// is evaluated via [`RefInterpreter`] without ever mutating the original [`Model`].
#[derive(Debug, Clone, Default)]
pub struct Condition {
    /// Fixed parameter interventions keyed by variable name.
    pub interventions: BTreeMap<String, Vec<f64>>,
}

impl Condition {
    /// Creates an empty intervention set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            interventions: BTreeMap::new(),
        }
    }

    /// Creates a [`Condition`] handler from an explicit map of interventions.
    #[must_use]
    pub const fn from_map(interventions: BTreeMap<String, Vec<f64>>) -> Self {
        Self { interventions }
    }

    /// Fixes a scalar latent parameter to `value`.
    #[must_use]
    pub fn fix_scalar(mut self, name: impl Into<String>, value: f64) -> Self {
        self.interventions.insert(name.into(), vec![value]);
        self
    }

    /// Fixes a vector/tensor latent parameter to `values`.
    #[must_use]
    pub fn fix_values(mut self, name: impl Into<String>, values: Vec<f64>) -> Self {
        self.interventions.insert(name.into(), values);
        self
    }

    /// Returns a new conditioned [`Model`] with all intervened variables turned into
    /// [`VarKind::Data`] and their [`FactorRole::Latent`] priors cut/removed.
    ///
    /// # Errors
    /// Returns an error string if an intervention references an unknown variable name.
    pub fn apply(&self, model: &Model) -> Result<Model, String> {
        let mut intervened_ids = Vec::with_capacity(self.interventions.len());
        for name in self.interventions.keys() {
            let var = model.var_by_name(name).ok_or_else(|| {
                format!("Condition intervention targets unknown variable `{name}`")
            })?;
            intervened_ids.push(var.id);
        }

        let mut cond = model.clone();
        for var in &mut cond.vars {
            if self.interventions.contains_key(&var.name) {
                var.kind = VarKind::Data;
            }
        }
        cond.factors.retain(|f| match &f.kind {
            FactorKind::Dist {
                value,
                role: FactorRole::Latent,
                ..
            } => root_var_id(model, *value).is_none_or(|vid| !intervened_ids.contains(&vid)),
            FactorKind::Potential {
                role: PotentialRole::Prior { target, .. } | PotentialRole::FlatPrior { target },
                ..
            } => !intervened_ids.contains(target),
            _ => true,
        });
        Ok(cond)
    }

    /// Evaluates the conditioned log-density on `model` using [`RefInterpreter`],
    /// leaving the caller's `model`, `data`, and `params` unmutated.
    ///
    /// # Errors
    /// Returns an error string if an intervention references an unknown variable name.
    pub fn eval_log_density(
        &self,
        model: &Model,
        data: &DataEnv,
        params: &ParamEnv,
    ) -> Result<Outcome, String> {
        let cond_model = self.apply(model)?;
        let mut aug_data = data.clone();
        let mut aug_params = params.clone();

        for (name, vals) in &self.interventions {
            // Check declared parameter support bounds before clamping as Data.
            if let Some(var) = model.var_by_name(name)
                && !matches!(var.ty.support, Support::Real)
            {
                let dim_sizes = resolve_dim_sizes(model, data).map_err(outcome_to_string)?;
                let mut check_env = EffectEnv::from_data_only(model, &aug_data, dim_sizes, &[])?;
                match check_support(&mut check_env, var, vals) {
                    Ok(()) => {}
                    Err(outcome) => return Ok(outcome),
                }
            }
            aug_data.reals.insert(name.clone(), vals.clone());
            aug_params.reals.remove(name);
        }

        Ok(RefInterpreter::new(&cond_model).eval_log_density(&aug_data, &aug_params))
    }
}

// ---------------------------------------------------------------------------
// Shared internal environment & expression evaluator (reusing numenomics-ref)
// ---------------------------------------------------------------------------

pub(crate) fn outcome_to_string(outcome: Outcome) -> String {
    match outcome {
        Outcome::Finite(v) => format!("unexpected finite outcome {v}"),
        Outcome::OutsideSupport => "outside target support".to_owned(),
        Outcome::Fault {
            kind,
            message,
            site,
        } => format!("{kind} at {site:?}: {message}"),
    }
}

pub(crate) fn shape_len(shape: &[usize]) -> usize {
    shape
        .iter()
        .product::<usize>()
        .max(usize::from(shape.is_empty()))
}

pub(crate) fn var_shape(dims: &[DimId], dim_sizes: &BTreeMap<DimId, usize>) -> Vec<usize> {
    dims.iter().map(|d| dim_sizes[d]).collect()
}

pub(crate) fn resolve_dim_sizes(
    model: &Model,
    data: &DataEnv,
) -> Result<BTreeMap<DimId, usize>, Outcome> {
    let mut map = BTreeMap::new();
    for dim in &model.dims {
        let size = match &dim.size {
            Size::Static(n) => *n,
            Size::Dynamic(name) => *data.dim_sizes.get(name).ok_or_else(|| Outcome::Fault {
                site: dim.span,
                kind: FaultKind::MissingBinding,
                message: format!("missing concrete size for dimension `{name}`"),
            })?,
        };
        map.insert(dim.id, size);
    }
    Ok(map)
}

pub(crate) fn root_var_id(model: &Model, expr: ExprId) -> Option<VarId> {
    let node = model.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(*vid),
        ExprKind::Gather { source, .. } => root_var_id(model, *source),
        _ => None,
    }
}

/// Direct operand expressions of one node, including those inside a [`LinOp`],
/// user-defined symbolic ODE RHS (`UserOdeDef::rhs`), or user-defined algebraic
/// residual (`UserAlgebraDef::residual`).
pub(crate) fn operands(model: &Model, kind: &ExprKind) -> Vec<ExprId> {
    match kind {
        ExprKind::Atom { .. } => Vec::new(),
        ExprKind::LinOp(op) => {
            let mut out = Vec::new();
            op.collect_exprs(&mut out);
            out
        }
        ExprKind::Map { args, .. } => args.clone(),
        ExprKind::Call { kernel, args } => {
            let mut out = args.clone();
            if let Some((_, ode_id)) = parse_user_ode_kernel(&kernel.0)
                && let Some(ode) = model.user_ode(ode_id)
            {
                out.push(ode.rhs);
            }
            if let Some(alg_id) = parse_user_algebra_kernel(&kernel.0)
                && let Some(alg) = model.user_algebra(alg_id)
            {
                out.push(alg.residual);
            }
            out
        }
        ExprKind::Reduce { arg, .. } => vec![*arg],
        ExprKind::Gather { source, index, .. } => vec![*source, *index],
        ExprKind::Contract { inputs, .. } => inputs.iter().map(|(id, _)| *id).collect(),
        ExprKind::Scan { init, body, .. } => vec![*init, *body],
    }
}

/// Whether any node reachable from `roots` satisfies `pred`, looking through the
/// definitions of deterministic variables and user-defined ODE RHS expressions.
pub fn any_reachable(model: &Model, roots: &[ExprId], pred: impl Fn(&ExprKind) -> bool) -> bool {
    any_reachable_outside(model, roots, None, pred)
}

/// [`any_reachable`] over the paths that do not pass through `skip`.
pub(crate) fn any_reachable_outside(
    model: &Model,
    roots: &[ExprId],
    skip: Option<ExprId>,
    pred: impl Fn(&ExprKind) -> bool,
) -> bool {
    let mut stack = roots.to_vec();
    let mut visited: BTreeSet<ExprId> = skip.into_iter().collect();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = model.exprs.get(id) else {
            continue;
        };
        if pred(&node.kind) {
            return true;
        }
        if let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = node.kind
            && let Some(var) = model.var(vid)
            && var.kind == VarKind::Deterministic
        {
            stack.extend(var.init);
        }
        stack.extend(operands(model, &node.kind));
    }
    false
}

/// Matches a direct reference to a variable accepted by `pred`.
pub(crate) fn is_ref_to(kind: &ExprKind, pred: impl Fn(VarId) -> bool) -> bool {
    matches!(kind, ExprKind::Atom { atom: Atom::Ref(vid), .. } if pred(*vid))
}

pub(crate) fn try_eval_deterministics(model: &Model, env: &mut EffectEnv<'_>) {
    for var in &model.vars {
        if var.kind == VarKind::Deterministic
            && !env.vars().contains_key(&var.id)
            && let Some(init) = var.init
            && let Ok(t) = env.eval_expr(init)
        {
            env.vars_mut().insert(var.id, t);
        }
    }
}

pub(crate) fn try_eval_deterministics_subset(
    model: &Model,
    env: &mut EffectEnv<'_>,
    var_ids: &[VarId],
) {
    for &vid in var_ids {
        if let Some(var) = model.var(vid)
            && var.kind == VarKind::Deterministic
            && !env.vars().contains_key(&var.id)
            && let Some(init) = var.init
            && let Ok(t) = env.eval_expr(init)
        {
            env.vars_mut().insert(var.id, t);
        }
    }
}

pub(crate) struct EffectEnv<'a> {
    ctx: EvalContext<'a>,
    /// Seed for `*_rng` generated-quantity calls; `None` where a model must stay
    /// deterministic (densities, predictions).
    pub(crate) rng_seed: Option<u64>,
}

impl<'a> EffectEnv<'a> {
    pub(crate) const fn new(
        model: &'a Model,
        dim_sizes: BTreeMap<DimId, usize>,
        vars: BTreeMap<VarId, Tensor>,
    ) -> Self {
        Self {
            ctx: EvalContext::new(model, dim_sizes, vars),
            rng_seed: None,
        }
    }

    #[allow(dead_code)]
    pub(crate) const fn model(&self) -> &'a Model {
        self.ctx.model()
    }

    pub(crate) const fn dim_sizes(&self) -> &BTreeMap<DimId, usize> {
        self.ctx.dim_sizes()
    }

    pub(crate) const fn vars(&self) -> &BTreeMap<VarId, Tensor> {
        self.ctx.vars()
    }

    pub(crate) const fn vars_mut(&mut self) -> &mut BTreeMap<VarId, Tensor> {
        self.ctx.vars_mut()
    }

    pub(crate) const fn plate_indices_mut(&mut self) -> &mut BTreeMap<DimId, usize> {
        self.ctx.plate_indices_mut()
    }

    /// Binds simulated values of `var`; an undrawn state becomes the invalid index -1.
    ///
    /// `dependents` are the definitions that read `var`. Their cached values came from its old
    /// value, so they are dropped and evaluated again.
    fn bind(&mut self, var: &VarDecl, values: &[f64], dependents: &[VarId]) {
        for dependent in dependents {
            self.ctx.vars_mut().remove(dependent);
        }
        let dims = var.ty.dims.clone();
        let shape = var_shape(&dims, self.ctx.dim_sizes());
        let tensor = if matches!(var.ty.support, Support::Finite(_))
            || matches!(var.ty.dtype, Dtype::Int | Dtype::Index(_))
        {
            #[allow(clippy::cast_possible_truncation)]
            let states: Vec<i64> = (values.iter())
                .map(|&v| if v.is_nan() { -1 } else { v.round() as i64 })
                .collect();
            Tensor::from_i64(dims, shape, &states)
        } else {
            Tensor::from_f64(dims, shape, values)
        };
        self.ctx.vars_mut().insert(var.id, tensor);
    }

    fn from_data_only(
        model: &'a Model,
        data: &DataEnv,
        dim_sizes: BTreeMap<DimId, usize>,
        skip_var_ids: &[VarId],
    ) -> Result<Self, String> {
        let mut vars = BTreeMap::new();
        for var in &model.vars {
            if var.kind != VarKind::Data || skip_var_ids.contains(&var.id) {
                continue;
            }
            let shape = var_shape(&var.ty.dims, &dim_sizes);
            let expected = shape_len(&shape);
            let tensor = bind_data_var(var, data, shape, expected)?;
            vars.insert(var.id, tensor);
        }
        Ok(Self::new(model, dim_sizes, vars))
    }

    pub(crate) fn build_for_data(
        model: &'a Model,
        data: &DataEnv,
        data_vars: Option<&BTreeSet<VarId>>,
    ) -> Result<Self, Outcome> {
        Ok(Self {
            ctx: EvalContext::build_for_data(model, data, data_vars)?,
            rng_seed: None,
        })
    }

    pub(crate) fn bind_params(
        &mut self,
        params: &ParamEnv,
        param_vars: Option<&BTreeSet<VarId>>,
    ) -> Result<(), Outcome> {
        self.ctx.bind_params(params, param_vars)
    }

    pub(crate) const fn set_allow_log_zero(&mut self, allow: bool) {
        self.ctx.set_allow_log_zero(allow);
    }

    pub(crate) fn eval_expr(&mut self, expr_id: ExprId) -> Result<Tensor, Outcome> {
        let seed = self.rng_seed;
        let model = self.ctx.model();
        self.ctx
            .eval_expr_with_kernel(expr_id, |call_id, kernel, args, plate_indices, site| {
                let arity = rng_family(kernel)?.rng_arity().min(args.len());
                let step_key = plate_step_key(&own_scan_steps(model, call_id, plate_indices));
                Some(eval_rng_call(
                    model,
                    call_id,
                    kernel,
                    &args[..arity],
                    step_key,
                    seed,
                    site,
                ))
            })
    }
}

/// The active coordinates of the scans that a `*_rng` call was written in (the step indices
/// among its arguments, see [`ExprKind::Call`]), without those of scans that only read it.
fn own_scan_steps(
    model: &Model,
    call: ExprId,
    active: &BTreeMap<DimId, usize>,
) -> BTreeMap<DimId, usize> {
    let args = model
        .exprs
        .get(call)
        .map_or_else(Vec::new, |node| operands(model, &node.kind));
    args.into_iter()
        .filter_map(|arg| match model.exprs.get(arg)?.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(dim),
                ..
            } => Some((dim, *active.get(&dim)?)),
            _ => None,
        })
        .collect()
}

/// Deterministic 64-bit substream step key from scan coordinates.
///
/// Returns `0` outside scans (preserving single-stream call-site semantics for top-level
/// `emit` quantities) and distinct mixed keys for every `(dim, coord)` tuple inside
/// `scan`/`scan_all` so repeated steps draw independent variates.
fn plate_step_key(plate_indices: &BTreeMap<DimId, usize>) -> u64 {
    if plate_indices.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (&dim, &coord) in plate_indices {
        h ^= u64::from(dim.0);
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= coord as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Draws `family_rng(args...)`, vectorized over the shared dimension of its arguments.
///
/// The Philox substream is keyed by `(expr_id, step_key)`, so a random quantity that several
/// emits or scan steps refer to shares one value per posterior draw, while a call written
/// inside a `scan` or `scan_all` draws an independent variate at each step.
#[allow(clippy::too_many_arguments)]
fn eval_rng_call(
    model: &Model,
    expr_id: ExprId,
    kernel: &str,
    args: &[Tensor],
    step_key: u64,
    rng_seed: Option<u64>,
    site: SourceSpan,
) -> Result<Tensor, Outcome> {
    let fault = |message: String| Outcome::Fault {
        site,
        kind: FaultKind::UnsupportedOperation,
        message,
    };
    let family = rng_family(kernel).ok_or_else(|| fault(format!("unknown `{kernel}`")))?;
    let seed = rng_seed.ok_or_else(|| {
        fault(format!(
            "`{kernel}` is only available in `emit` generated quantities"
        ))
    })?;
    if args.len() != family.rng_arity() {
        return Err(fault(format!(
            "`{kernel}` expects {} argument(s), got {}",
            family.rng_arity(),
            args.len()
        )));
    }
    let mut rng = Substream::new(
        seed,
        PhaseDomain::StanGeneratedQuantities,
        expr_id.0,
        step_key,
    );

    // Families with a vector or matrix argument draw one event from the whole argument.
    if family.event_rank() > 0
        || matches!(
            family,
            DistFamily::Categorical
                | DistFamily::CategoricalLogit
                | DistFamily::OrderedLogistic
                | DistFamily::OrderedProbit
                | DistFamily::OrderedSratio
                | DistFamily::OrderedCratio
                | DistFamily::OrderedAcat
        )
    {
        let draw = sample_dist_with_redraw(family, args, None, &mut rng, site)
            .map_err(|e| fault(e.into_message()))?;
        return Ok(if family.event_rank() == 0 {
            Tensor::from_f64(Vec::new(), Vec::new(), &draw)
        } else if family.event_rank() == 2 {
            let dim = draw.len().isqrt();
            let resolved = resolve_lkj_call_dim(model, expr_id, dim);
            Tensor::from_f64(vec![resolved, resolved], vec![dim, dim], &draw)
        } else {
            let dims = args.iter().find_map(|a| a.dims.first().copied());
            Tensor::from_f64(dims.into_iter().collect(), vec![draw.len()], &draw)
        });
    }

    let shape_of = args.iter().find(|a| !a.is_scalar()).cloned();
    let len = shape_of.as_ref().map_or(1, |t| t.data.len());
    if let Some(bad) = args
        .iter()
        .find(|a| !a.is_scalar() && Some(&a.dims) != shape_of.as_ref().map(|t| &t.dims))
    {
        return Err(fault(format!(
            "`{kernel}` arguments must be scalars or share one shape, got {:?}",
            bad.shape
        )));
    }
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let elem: Vec<Tensor> = args
            .iter()
            .map(|a| Tensor::scalar(a.data[if a.is_scalar() { 0 } else { idx }]))
            .collect();
        out.extend(
            sample_dist_with_redraw(family, &elem, None, &mut rng, site)
                .map_err(|e| fault(e.into_message()))?,
        );
    }
    let (dims, shape) = shape_of.map_or_else(Default::default, |t| (t.dims, t.shape));
    Ok(Tensor::from_f64(dims, shape, &out))
}

fn bind_data_var(
    var: &numenomics_model::VarDecl,
    data: &DataEnv,
    shape: Vec<usize>,
    expected: usize,
) -> Result<Tensor, String> {
    match var.ty.dtype {
        Dtype::Index(_) | Dtype::Int => {
            let raw = data
                .ints
                .get(&var.name)
                .ok_or_else(|| format!("missing integer/index data `{}`", var.name))?;
            if raw.len() != expected {
                return Err(format!(
                    "data `{}` expected {expected} elements, got {}",
                    var.name,
                    raw.len()
                ));
            }
            Ok(Tensor::from_i64(var.ty.dims.clone(), shape, raw))
        }
        Dtype::Bool => {
            let bools: Vec<Scalar> = if let Some(raw) = data.ints.get(&var.name) {
                raw.iter().map(|&v| Scalar::Bool(v != 0)).collect()
            } else if let Some(raw) = data.reals.get(&var.name) {
                raw.iter().map(|&v| Scalar::Bool(v != 0.0)).collect()
            } else {
                return Err(format!("missing boolean data `{}`", var.name));
            };
            if bools.len() != expected {
                return Err(format!(
                    "data `{}` expected {expected} elements, got {}",
                    var.name,
                    bools.len()
                ));
            }
            Ok(Tensor {
                dims: var.ty.dims.clone(),
                shape,
                data: bools,
            })
        }
        Dtype::Real => {
            let raw = data
                .reals
                .get(&var.name)
                .ok_or_else(|| format!("missing real data `{}`", var.name))?;
            if raw.len() != expected {
                return Err(format!(
                    "data `{}` expected {expected} elements, got {}",
                    var.name,
                    raw.len()
                ));
            }
            Ok(Tensor::from_f64(var.ty.dims.clone(), shape, raw))
        }
    }
}

/// Family sampled by a `<family>_rng` generated-quantity kernel name.
pub(crate) fn rng_family(kernel: &str) -> Option<DistFamily> {
    DistFamily::from_name(kernel.strip_suffix("_rng")?)
}

/// Resolves the [`DimId`] for a 2D `lkj_corr_chol_rng(dim_arg, eta)` tensor so its `dims`
/// match the model's `K × K` dimension identifiers (matching `check.rs::resolve_lkj_rng_dim`).
fn resolve_lkj_call_dim(model: &Model, expr_id: ExprId, dim_size: usize) -> DimId {
    if let Some(ExprKind::Call { args, .. }) = model.exprs.get(expr_id).map(|n| &n.kind)
        && let Some(&dim_arg) = args.first()
        && let Some(arg_node) = model.exprs.get(dim_arg)
    {
        match &arg_node.kind {
            ExprKind::Reduce {
                op: ReduceOp::Sum,
                arg,
                dims,
            } => {
                if let [d] = dims.as_slice() {
                    return *d;
                }
                if let Some(fill) = model.exprs.get(*arg)
                    && let ExprKind::Atom {
                        atom: Atom::Fill { .. },
                        dims: fill_dims,
                    } = &fill.kind
                    && let [d] = fill_dims.as_slice()
                {
                    return *d;
                }
            }
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(n)),
                ..
            } if *n >= 1 => {
                if let Ok(target) = usize::try_from(*n)
                    && let Some(found) = model
                        .dims
                        .iter()
                        .find(|d| d.size == Size::Static(target) && d.kind == DimKind::Seq)
                        .or_else(|| model.dims.iter().find(|d| d.size == Size::Static(target)))
                        .map(|d| d.id)
                {
                    return found;
                }
            }
            _ => {}
        }
    }
    if let Some(found) = model
        .dims
        .iter()
        .find(|d| d.size == Size::Static(dim_size) && d.kind == DimKind::Seq)
        .or_else(|| model.dims.iter().find(|d| d.size == Size::Static(dim_size)))
        .map(|d| d.id)
    {
        return found;
    }
    DimId(u32::try_from(model.dims.len()).unwrap_or(0))
}

/// Sums observed counts for a multinomial / Dirichlet-multinomial event from caller-supplied
/// data arrays so PPC and template-backed prior predictive simulation preserve each event's
/// total trial count `N`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn observed_multinomial_total(
    var_name: &str,
    indices: &[usize],
    ints: &BTreeMap<String, Vec<i64>>,
    reals: &BTreeMap<String, Vec<f64>>,
) -> Option<f64> {
    if let Some(raw) = ints.get(var_name) {
        let mut sum = 0.0_f64;
        for &idx in indices {
            let v = *raw.get(idx)?;
            if v < 0 {
                return None;
            }
            sum += v as f64;
        }
        return Some(sum);
    }
    if let Some(raw) = reals.get(var_name) {
        let mut sum = 0.0_f64;
        for &idx in indices {
            let v = *raw.get(idx)?;
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
                return None;
            }
            sum += v;
        }
        return Some(sum);
    }
    None
}

/// Converts a reconstructed draw into named constrained parameters, moving finite-support
/// latents to [`ParamEnv::discrete`]. `fallback` supplies discrete values a draw lacks.
pub(crate) fn draw_to_param_env(model: &Model, draw: &Draw, fallback: &ParamEnv) -> ParamEnv {
    let mut reals = draw.values.clone();
    let mut discrete = fallback.discrete.clone();
    for (name, indices) in &draw.discrete {
        reals.remove(name);
        discrete.insert(name.clone(), indices.clone());
    }
    for var in &model.vars {
        if var.kind == VarKind::Param
            && matches!(var.ty.support, Support::Finite(_))
            && let Some(vals) = reals.remove(&var.name)
        {
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let indices: Vec<usize> = vals.into_iter().map(|v| v.round() as usize).collect();
            discrete.insert(var.name.clone(), indices);
        }
    }
    ParamEnv { reals, discrete }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    #[test]
    fn lockstep_continuation_group_retries_vague_prior_and_redraws_observed_boundary() {
        let src = r"
model feedback[seq T](y: real[T]) {
    plate t in T {
        z[t]: positive ~ gamma(0.001, select(t > 0, 0.001 + 0.0 * y[t - 1], 0.001))
    }
    plate t in T {
        observe y[t] ~ beta(50.0 + 0.0 * z[t], 0.05)
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let t_dim = model.dims.iter().find(|d| d.name == "T").expect("T dim").id;
        let z_var = model.var_by_name("z").expect("z var").id;
        let y_var = model.var_by_name("y").expect("y var").id;

        let prefix = ContinuationPrefix {
            prefix_dim_lens: BTreeMap::from([(t_dim, 2)]),
            prefix_values: BTreeMap::from([(z_var, vec![1.0, 1.0]), (y_var, vec![0.9, 0.9])]),
        };
        assert!(
            lockstep_group_end(&model, 0, &prefix).is_some(),
            "model must enter run_lockstep_continuation_group"
        );

        let ext_data = DataEnv::new().with_dim("T", 4);
        for seed in 0..100_u64 {
            let sample = PriorPredictive::sample_continuation(&model, &ext_data, &prefix, seed)
                .unwrap_or_else(|e| panic!("lockstep continuation failed on seed {seed}: {e}"));
            let z = &sample.params.reals["z"];
            let y = &sample.y_sim["y"];
            assert_eq!(z.len(), 4);
            assert_eq!(y.len(), 4);
            assert!(
                z.iter().all(|&v| v.is_finite() && v > 0.0),
                "seed {seed}: invalid z={z:?}"
            );
            assert!(
                y.iter().all(|&v| v.is_finite() && v > 0.0 && v < 1.0),
                "seed {seed}: invalid y={y:?}"
            );
        }
    }
}
