//! Blood-style evidence-passing PPL effect handlers over immutable Level 1 [`Model`].
//!
//! All three handlers operate on `&Model` without ever mutating the generative graph:
//! - [`PriorPredictive`]: deterministic forward simulation of `(params, y_sim)`.
//! - [`PointwiseLogLik`]: per-observation `log_lik[i]` across all [`FactorRole::Observed`]
//!   factors for PSIS-LOO / WAIC.
//! - [`Condition`]: Pearl-style `do` / fixed-parameter interventions that cut intervened
//!   latent priors cleanly and evaluate via [`RefInterpreter`].

use crate::dist_sample::sample_dist;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{
    Atom, DimId, DistFamily, DistModifier, Draw, Dtype, ExprId, ExprKind, Factor, FactorId,
    FactorKind, FactorRole, FaultKind, LinOp, Literal, MapOp, Model, Outcome, Size, SourceSpan,
    Support, VarId, VarKind, is_ode_kernel,
};
use numenomics_ref::math::{
    dirichlet_logp, log_sum_exp, mv_normal_chol_logp, mv_normal_logp, mv_normal_prec_logp,
    scalar_dist_logp, sigmoid, softplus,
};
use numenomics_ref::ode::eval_ode_kernel;
use numenomics_ref::tensor::{Scalar, Tensor, compute_strides, eval_contract, unflatten};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use std::collections::{BTreeMap, BTreeSet};

/// Result of running the [`PriorPredictive`] effect handler.
#[derive(Debug, Clone)]
pub struct PriorPredictiveSample {
    /// Forward-simulated constrained latent parameters.
    pub params: ParamEnv,
    /// Forward-simulated observations keyed by observed variable name.
    pub y_sim: BTreeMap<String, Vec<f64>>,
}

/// Attempts of a rejection step before the target region counts as unreachable.
const MAX_PRIOR_ATTEMPTS: usize = 4_096;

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
        self.sample_counted(model, data, seed).map(|(draw, _)| draw)
    }

    /// [`Self::sample`] and the number of attempts it took.
    pub(crate) fn sample_counted(
        self,
        model: &Model,
        data: &DataEnv,
        seed: u64,
    ) -> Result<(PriorPredictiveSample, usize), String> {
        for attempt in 0..MAX_PRIOR_ATTEMPTS {
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, attempt as u64);
            if let Some(draw) = Self::attempt(model, data, &mut rng)? {
                return Ok((draw, attempt + 1));
            }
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

        // Pre-allocate storage for all Param and Observed target tensors.
        let mut latent_bufs: BTreeMap<VarId, Vec<f64>> = BTreeMap::new();
        let mut obs_bufs: BTreeMap<VarId, Vec<f64>> = BTreeMap::new();
        let mut discrete_bufs: BTreeMap<VarId, Vec<usize>> = BTreeMap::new();
        let mut drawn: BTreeMap<VarId, Vec<bool>> = BTreeMap::new();
        let mut unchecked: Vec<VarId> = Vec::new();

        for var in &model.vars {
            let shape = var_shape(var.ty.dims.as_slice(), &env.dim_sizes);
            let len = shape_len(&shape);
            if var.kind == VarKind::Param {
                drawn.insert(var.id, vec![false; len]);
                if matches!(var.ty.support, Support::Finite(_)) {
                    discrete_bufs.insert(var.id, vec![0usize; len]);
                } else {
                    latent_bufs.insert(var.id, vec![0.0_f64; len]);
                }
            }
        }

        // First populate any deterministic variables that only depend on data.
        try_eval_deterministics(model, &mut env);

        for factor in &model.factors {
            let FactorKind::Dist {
                family,
                value,
                args,
                role,
            } = &factor.kind
            else {
                continue;
            };

            let plate_shape: Vec<usize> = factor.plates.iter().map(|d| env.dim_sizes[d]).collect();
            let total = shape_len(&plate_shape);
            let strides = compute_strides(&plate_shape);

            // Identify target variable and optional index coordinates.
            let target_var_id = root_var_id(model, *value);
            let self_referencing = target_var_id
                .is_some_and(|vid| any_reachable(model, args, |k| is_ref_to(k, |v| v == vid)));

            for flat in 0..total {
                let coords = unflatten(flat, &strides, &plate_shape);
                env.plate_indices.clear();
                for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                    env.plate_indices.insert(dim, coord);
                }

                // Refresh deterministics that may depend on previously sampled latents.
                try_eval_deterministics(model, &mut env);

                let mut arg_tensors = Vec::with_capacity(args.len());
                for &aid in args {
                    arg_tensors.push(env.eval_expr(aid).map_err(outcome_to_string)?);
                }

                let target_shape = target_var_id
                    .and_then(|vid| model.var(vid))
                    .map(|var| var_shape(&var.ty.dims, &env.dim_sizes));
                let sampled = sample_modified(
                    *family,
                    &arg_tensors,
                    target_shape.as_deref(),
                    factor,
                    &mut env,
                    rng,
                )
                .map_err(|e| {
                    format!(
                        "PriorPredictive sampling failed for {}: {e}",
                        family.as_str()
                    )
                })?;

                if let Some(vid) = target_var_id {
                    let var = model
                        .var(vid)
                        .ok_or_else(|| format!("unknown target var {vid:?}"))?;
                    let shape = var_shape(&var.ty.dims, &env.dim_sizes);
                    let var_strides = compute_strides(&shape);
                    let write_offset =
                        resolve_target_offset(model, *value, &mut env, &var_strides)?;
                    mark_drawn(
                        drawn
                            .entry(vid)
                            .or_insert_with(|| vec![false; shape_len(&shape)]),
                        write_offset,
                        sampled.len(),
                        &var.name,
                    )?;

                    match role {
                        FactorRole::Latent => {
                            if matches!(var.ty.support, Support::Finite(_)) {
                                let buf = discrete_bufs
                                    .entry(vid)
                                    .or_insert_with(|| vec![0usize; shape_len(&shape)]);
                                for (k, &v) in sampled.iter().enumerate() {
                                    #[allow(
                                        clippy::cast_sign_loss,
                                        clippy::cast_possible_truncation
                                    )]
                                    {
                                        buf[write_offset + k] = v.round() as usize;
                                    }
                                }
                                if self_referencing {
                                    let i64_vals: Vec<i64> = buf
                                        .iter()
                                        .map(|&u| i64::try_from(u).unwrap_or(0))
                                        .collect();
                                    env.vars.insert(
                                        vid,
                                        Tensor::from_i64(var.ty.dims.clone(), shape, &i64_vals),
                                    );
                                }
                            } else {
                                let buf = latent_bufs
                                    .entry(vid)
                                    .or_insert_with(|| vec![0.0_f64; shape_len(&shape)]);
                                buf[write_offset..write_offset + sampled.len()]
                                    .copy_from_slice(&sampled);
                                if self_referencing {
                                    env.vars.insert(
                                        vid,
                                        Tensor::from_f64(var.ty.dims.clone(), shape, buf),
                                    );
                                }
                            }
                        }
                        FactorRole::Observed => {
                            let buf = obs_bufs
                                .entry(vid)
                                .or_insert_with(|| vec![0.0_f64; shape_len(&shape)]);
                            buf[write_offset..write_offset + sampled.len()]
                                .copy_from_slice(&sampled);
                        }
                    }
                }
            }
            env.plate_indices.clear();

            // Commit the completed latent tensor once per factor (O(N), not O(N^2)).
            if matches!(role, FactorRole::Latent)
                && !self_referencing
                && let Some(vid) = target_var_id
                && let Some(var) = model.var(vid)
            {
                let shape = var_shape(&var.ty.dims, &env.dim_sizes);
                if matches!(var.ty.support, Support::Finite(_)) {
                    if let Some(buf) = discrete_bufs.get(&vid) {
                        let i64_vals: Vec<i64> =
                            buf.iter().map(|&u| i64::try_from(u).unwrap_or(0)).collect();
                        env.vars
                            .insert(vid, Tensor::from_i64(var.ty.dims.clone(), shape, &i64_vals));
                    }
                } else if let Some(buf) = latent_bufs.get_mut(&vid) {
                    if matches!(var.ty.support, Support::Ordered(_)) && shape.len() == 1 {
                        buf.sort_by(f64::total_cmp);
                    }
                    env.vars
                        .insert(vid, Tensor::from_f64(var.ty.dims.clone(), shape, buf));
                }
            }

            // Reject before a later factor reads the value, unless its bounds are not drawn yet.
            if matches!(role, FactorRole::Latent)
                && let Some(var) = target_var_id.and_then(|vid| model.var(vid))
                && let Some(buf) = latent_bufs.get(&var.id)
                && drawn[&var.id].iter().all(|&d| d)
            {
                match check_support_for_values(&mut env, &var.ty.support, buf, var.span) {
                    Ok(()) => {}
                    Err(Outcome::OutsideSupport) => return Ok(None),
                    Err(_) => unchecked.push(var.id),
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
        }
        try_eval_deterministics(model, &mut env);
        for var in unchecked.into_iter().filter_map(|vid| model.var(vid)) {
            match check_support_for_values(
                &mut env,
                &var.ty.support,
                &latent_bufs[&var.id],
                var.span,
            ) {
                Ok(()) => {}
                Err(Outcome::OutsideSupport) => return Ok(None),
                Err(fault) => return Err(outcome_to_string(fault)),
            }
        }

        for var in &model.vars {
            if let Some(vals) = latent_bufs.remove(&var.id) {
                params.reals.insert(var.name.clone(), vals);
            }
            if let Some(vals) = discrete_bufs.remove(&var.id) {
                params.discrete.insert(var.name.clone(), vals);
            }
            if let Some(vals) = obs_bufs.remove(&var.id) {
                y_sim.insert(var.name.clone(), vals);
            }
        }

        Ok(Some(PriorPredictiveSample { params, y_sim }))
    }
}

/// Marks `len` elements of `name` from `offset` as drawn, each at most once.
fn mark_drawn(drawn: &mut [bool], offset: usize, len: usize, name: &str) -> Result<(), String> {
    let size = drawn.len();
    let elements = drawn
        .get_mut(offset..offset + len)
        .ok_or_else(|| format!("draw for `{name}` ends at {}, past {size}", offset + len))?;
    if elements.iter().any(|&d| d) {
        return Err(format!(
            "`{name}[{offset}]` is the target of more than one `~` or `observe`; the product of \
             their densities cannot be simulated"
        ));
    }
    elements.fill(true);
    Ok(())
}

/// Draws one event of `factor`, honouring `| trunc(lo, hi)` by rejection.
///
/// `mi` and `weight` do not change what is drawn, and `cens` yields the uncensored value.
fn sample_modified(
    family: DistFamily,
    args: &[Tensor],
    target_shape: Option<&[usize]>,
    factor: &Factor,
    env: &mut EffectEnv<'_>,
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    let Some(DistModifier::Trunc(bounds)) = &factor.modifier else {
        return sample_dist(family, args, target_shape, rng, factor.span);
    };
    let mut bound = |expr: Option<ExprId>, open: f64| {
        expr.map_or(Ok(open), |e| {
            env.eval_expr(e)
                .and_then(|t| t.to_scalar(factor.span))
                .and_then(|s| s.as_f64(factor.span))
                .map_err(outcome_to_string)
        })
    };
    let (lo, hi) = (
        bound(bounds.lo, f64::NEG_INFINITY)?,
        bound(bounds.hi, f64::INFINITY)?,
    );
    for _ in 0..MAX_PRIOR_ATTEMPTS {
        let draw = sample_dist(family, args, target_shape, rng, factor.span)?;
        if draw.iter().all(|v| (lo..=hi).contains(v)) {
            return Ok(draw);
        }
    }
    Err(format!(
        "none of {MAX_PRIOR_ATTEMPTS} draws lies inside `trunc({lo}, {hi})`"
    ))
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

/// Effect handler evaluating per-observation `log_lik[i]` across all [`FactorRole::Observed`]
/// factors using the exact same `numenomics_ref::math` kernels as [`RefInterpreter`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PointwiseLogLik;

impl PointwiseLogLik {
    /// Evaluates pointwise log-likelihoods for all [`FactorRole::Observed`] factors of `model`
    /// at `(data, params)`.
    ///
    /// # Errors
    /// Returns an error string if data/parameter bindings are missing, support checks fail,
    /// or any factor evaluates to `OutsideSupport` or a fault.
    pub fn eval(
        &self,
        model: &Model,
        data: &DataEnv,
        params: &ParamEnv,
    ) -> Result<PointwiseLogLikResult, String> {
        let dim_sizes = resolve_dim_sizes(model, data).map_err(outcome_to_string)?;
        let mut env =
            EffectEnv::build(model, data, params, dim_sizes).map_err(outcome_to_string)?;
        env.eval_deterministics().map_err(outcome_to_string)?;

        let mut all_log_lik = Vec::new();
        let mut by_factor = Vec::new();
        let mut total = 0.0_f64;

        for factor in &model.factors {
            let FactorKind::Dist {
                family,
                value,
                args,
                role: FactorRole::Observed,
            } = &factor.kind
            else {
                continue;
            };

            let plate_shape: Vec<usize> = factor.plates.iter().map(|d| env.dim_sizes[d]).collect();
            let count = shape_len(&plate_shape);
            let strides = compute_strides(&plate_shape);
            let mut factor_ll = Vec::with_capacity(count);

            for flat in 0..count {
                let coords = unflatten(flat, &strides, &plate_shape);
                env.plate_indices.clear();
                for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                    env.plate_indices.insert(dim, coord);
                }

                let outcome = env.eval_dist_instance(*family, *value, args, factor.span);
                match outcome {
                    Outcome::Finite(v) => {
                        total += v;
                        factor_ll.push(v);
                    }
                    other => {
                        return Err(format!(
                            "PointwiseLogLik failed on factor {:?} obs {flat}: {}",
                            factor.id,
                            outcome_to_string(other)
                        ));
                    }
                }
            }
            env.plate_indices.clear();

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
                match check_support_for_values(&mut check_env, &var.ty.support, vals, var.span) {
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

pub(crate) fn resolve_target_offset(
    model: &Model,
    expr: ExprId,
    env: &mut EffectEnv<'_>,
    var_strides: &[usize],
) -> Result<usize, String> {
    let node = model
        .exprs
        .get(expr)
        .ok_or_else(|| format!("invalid target expr {expr:?}"))?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(_), ..
        } => Ok(0),
        ExprKind::Gather {
            source,
            axis,
            index,
            ..
        } => {
            let base = resolve_target_offset(model, *source, env, var_strides)?;
            let idx = env
                .eval_expr(*index)
                .map_err(outcome_to_string)?
                .to_scalar(node.span)
                .and_then(|s| s.as_i64(node.span))
                .map_err(outcome_to_string)?;
            if idx < 0 {
                return Err(format!("negative target index {idx}"));
            }
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let u = idx as usize;
            let stride = var_strides.get(*axis).copied().unwrap_or(1);
            Ok(base + u * stride)
        }
        other => Err(format!(
            "unsupported distribution target expression {other:?}"
        )),
    }
}

fn check_support_for_values(
    env: &mut EffectEnv<'_>,
    support: &Support,
    values: &[f64],
    site: SourceSpan,
) -> Result<(), Outcome> {
    match *support {
        Support::Lower(lo_id) => {
            let lo = env.eval_expr(lo_id)?.to_scalar(site)?.as_f64(site)?;
            if values.iter().any(|&v| v <= lo) {
                return Err(Outcome::OutsideSupport);
            }
        }
        Support::Upper(hi_id) => {
            let hi = env.eval_expr(hi_id)?.to_scalar(site)?.as_f64(site)?;
            if values.iter().any(|&v| v >= hi) {
                return Err(Outcome::OutsideSupport);
            }
        }
        Support::Interval(lower, upper) => {
            let lo = env.eval_expr(lower)?.to_scalar(site)?.as_f64(site)?;
            let hi = env.eval_expr(upper)?.to_scalar(site)?.as_f64(site)?;
            if values.iter().any(|&v| v <= lo || v >= hi) {
                return Err(Outcome::OutsideSupport);
            }
        }
        Support::Ordered(dim) | Support::ZeroSum(dim) | Support::UnitVector(dim) => {
            let inside = |event: &[f64]| match support {
                Support::Ordered(_) => event.windows(2).all(|w| w[0] < w[1]),
                Support::ZeroSum(_) => event.iter().sum::<f64>().abs() <= 1e-6,
                _ => (event.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() <= 1e-6,
            };
            if !values.chunks(env.dim_sizes[&dim].max(1)).all(inside) {
                return Err(Outcome::OutsideSupport);
            }
        }
        _ => {}
    }
    Ok(())
}

/// Direct operand expressions of one node, including those inside a [`LinOp`].
pub(crate) fn operands(kind: &ExprKind) -> Vec<ExprId> {
    match kind {
        ExprKind::Atom { .. } => Vec::new(),
        ExprKind::LinOp(op) => {
            let mut out = Vec::new();
            op.collect_exprs(&mut out);
            out
        }
        ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => args.clone(),
        ExprKind::Reduce { arg, .. } => vec![*arg],
        ExprKind::Gather { source, index, .. } => vec![*source, *index],
        ExprKind::Contract { inputs, .. } => inputs.iter().map(|(id, _)| *id).collect(),
        ExprKind::Scan { init, body, .. } => vec![*init, *body],
    }
}

/// Whether any node reachable from `roots` satisfies `pred`, looking through the
/// definitions of deterministic variables.
pub fn any_reachable(model: &Model, roots: &[ExprId], pred: impl Fn(&ExprKind) -> bool) -> bool {
    let mut stack = roots.to_vec();
    let mut visited = BTreeSet::new();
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
        stack.extend(operands(&node.kind));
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
            && !env.vars.contains_key(&var.id)
            && let Some(init) = var.init
            && let Ok(t) = env.eval_expr(init)
        {
            env.vars.insert(var.id, t);
        }
    }
}

pub(crate) struct EffectEnv<'a> {
    pub(crate) model: &'a Model,
    pub(crate) dim_sizes: BTreeMap<DimId, usize>,
    pub(crate) vars: BTreeMap<VarId, Tensor>,
    pub(crate) plate_indices: BTreeMap<DimId, usize>,
    /// Seed for `*_rng` generated-quantity calls; `None` where a model must stay
    /// deterministic (densities, predictions).
    pub(crate) rng_seed: Option<u64>,
}

impl<'a> EffectEnv<'a> {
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
        Ok(Self {
            model,
            dim_sizes,
            vars,
            plate_indices: BTreeMap::new(),
            rng_seed: None,
        })
    }

    pub(crate) fn build(
        model: &'a Model,
        data: &DataEnv,
        params: &ParamEnv,
        dim_sizes: BTreeMap<DimId, usize>,
    ) -> Result<Self, Outcome> {
        let mut vars = BTreeMap::new();
        for var in &model.vars {
            let shape = var_shape(&var.ty.dims, &dim_sizes);
            let expected = shape_len(&shape);
            match var.kind {
                VarKind::Data => {
                    let t = bind_data_var(var, data, shape, expected).map_err(|msg| {
                        Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::MissingBinding,
                            message: msg,
                        }
                    })?;
                    vars.insert(var.id, t);
                }
                VarKind::Param => {
                    if matches!(var.ty.support, Support::Finite(_)) {
                        let raw = params
                            .discrete
                            .get(&var.name)
                            .ok_or_else(|| Outcome::Fault {
                                site: var.span,
                                kind: FaultKind::MissingBinding,
                                message: format!("missing discrete parameter `{}`", var.name),
                            })?;
                        if raw.len() != expected {
                            return Err(Outcome::Fault {
                                site: var.span,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "param `{}` expected {expected} elements, got {}",
                                    var.name,
                                    raw.len()
                                ),
                            });
                        }
                        let i64_vals: Vec<i64> =
                            raw.iter().map(|&u| i64::try_from(u).unwrap_or(0)).collect();
                        vars.insert(
                            var.id,
                            Tensor::from_i64(var.ty.dims.clone(), shape, &i64_vals),
                        );
                    } else {
                        let raw = params.reals.get(&var.name).ok_or_else(|| Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::MissingBinding,
                            message: format!("missing parameter `{}`", var.name),
                        })?;
                        if raw.len() != expected {
                            return Err(Outcome::Fault {
                                site: var.span,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "param `{}` expected {expected} elements, got {}",
                                    var.name,
                                    raw.len()
                                ),
                            });
                        }
                        vars.insert(var.id, Tensor::from_f64(var.ty.dims.clone(), shape, raw));
                    }
                }
                VarKind::Deterministic | VarKind::Local => {}
            }
        }
        Ok(Self {
            model,
            dim_sizes,
            vars,
            plate_indices: BTreeMap::new(),
            rng_seed: None,
        })
    }

    fn eval_deterministics(&mut self) -> Result<(), Outcome> {
        for var in &self.model.vars {
            if var.kind == VarKind::Deterministic {
                let init = var.init.ok_or_else(|| Outcome::Fault {
                    site: var.span,
                    kind: FaultKind::MissingBinding,
                    message: format!("deterministic var `{}` missing init expression", var.name),
                })?;
                let val = self.eval_expr(init)?;
                self.vars.insert(var.id, val);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn eval_dist_instance(
        &mut self,
        family: DistFamily,
        value_id: ExprId,
        arg_ids: &[ExprId],
        site: SourceSpan,
    ) -> Outcome {
        let val_t = match self.eval_expr(value_id) {
            Ok(t) => t,
            Err(o) => return o,
        };
        let mut arg_ts = Vec::with_capacity(arg_ids.len());
        for &aid in arg_ids {
            match self.eval_expr(aid) {
                Ok(t) => arg_ts.push(t),
                Err(o) => return o,
            }
        }

        match family {
            DistFamily::Categorical => {
                let k = match val_t.to_scalar(site).and_then(|s| s.as_i64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let probs = match arg_ts[0].to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let sum: f64 = probs.iter().sum();
                if probs.iter().any(|&p| p <= 0.0 || !p.is_finite()) || (sum - 1.0).abs() > 1e-6 {
                    return Outcome::OutsideSupport;
                }
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                if k < 0 || (k as usize) >= probs.len() {
                    return Outcome::OutsideSupport;
                }
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                Outcome::Finite(probs[k as usize].ln())
            }
            DistFamily::CategoricalLogit => {
                let k = match val_t.to_scalar(site).and_then(|s| s.as_i64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let logits = match arg_ts[0].to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                if k < 0 || (k as usize) >= logits.len() {
                    return Outcome::OutsideSupport;
                }
                let lse = log_sum_exp(&logits);
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let logp = logits[k as usize] - lse;
                if logp.is_finite() {
                    Outcome::Finite(logp)
                } else {
                    Outcome::Fault {
                        site,
                        kind: FaultKind::NaN,
                        message: "non-finite categorical_logit logp".into(),
                    }
                }
            }
            DistFamily::Dirichlet => {
                let (Ok(x), Ok(a)) = (val_t.to_f64_vec(site), arg_ts[0].to_f64_vec(site)) else {
                    return Outcome::Fault {
                        site,
                        kind: FaultKind::DomainError,
                        message: "non-real dirichlet arguments".into(),
                    };
                };
                dirichlet_logp(&x, &a, site)
            }
            DistFamily::MvNormal | DistFamily::MvNormalChol | DistFamily::MvNormalPrec => {
                let x = match val_t.to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let mu = if arg_ts[0].is_scalar() {
                    let m0 = match arg_ts[0].to_scalar(site).and_then(|s| s.as_f64(site)) {
                        Ok(v) => v,
                        Err(o) => return o,
                    };
                    vec![m0; x.len()]
                } else {
                    match arg_ts[0].to_f64_vec(site) {
                        Ok(v) => v,
                        Err(o) => return o,
                    }
                };
                let mat = match arg_ts[1].to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                match family {
                    DistFamily::MvNormal => mv_normal_logp(&x, &mu, &mat, site),
                    DistFamily::MvNormalChol => mv_normal_chol_logp(&x, &mu, &mat, site),
                    DistFamily::MvNormalPrec => mv_normal_prec_logp(&x, &mu, &mat, site),
                    _ => unreachable!(),
                }
            }
            _ => {
                let x = match val_t.to_scalar(site).and_then(|s| s.as_f64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let mut f_args = Vec::with_capacity(arg_ts.len());
                for at in &arg_ts {
                    match at.to_scalar(site).and_then(|s| s.as_f64(site)) {
                        Ok(v) => f_args.push(v),
                        Err(o) => return o,
                    }
                }
                scalar_dist_logp(family, x, &f_args, site)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn eval_expr(&mut self, expr_id: ExprId) -> Result<Tensor, Outcome> {
        let node = self
            .model
            .exprs
            .get(expr_id)
            .ok_or_else(|| Outcome::Fault {
                site: self.model.span,
                kind: FaultKind::IndexOutOfBounds,
                message: format!("invalid ExprId {expr_id:?}"),
            })?;
        let site = node.span;

        match &node.kind {
            ExprKind::Atom { atom, dims } => match *atom {
                Atom::Const(Literal::Real(v)) => Ok(Tensor::scalar(Scalar::Real(v))),
                Atom::Const(Literal::Int(v)) => Ok(Tensor::scalar(Scalar::Int(v))),
                Atom::Const(Literal::Bool(v)) => Ok(Tensor::scalar(Scalar::Bool(v))),
                Atom::Ref(vid) => self.vars.get(&vid).cloned().ok_or_else(|| Outcome::Fault {
                    site,
                    kind: FaultKind::MissingBinding,
                    message: format!("unbound variable {vid:?}"),
                }),
                Atom::PlateIndex(dim) => {
                    let idx = self.plate_indices.get(&dim).ok_or_else(|| Outcome::Fault {
                        site,
                        kind: FaultKind::MissingBinding,
                        message: format!("unbound plate index {dim:?}"),
                    })?;
                    Ok(Tensor::scalar(Scalar::Int(
                        i64::try_from(*idx).unwrap_or(0),
                    )))
                }
                Atom::Fill { value } => {
                    let shape = var_shape(dims, &self.dim_sizes);
                    let len = shape_len(&shape);
                    let s = match value {
                        Literal::Real(v) => Scalar::Real(v),
                        Literal::Int(v) => Scalar::Int(v),
                        Literal::Bool(v) => Scalar::Bool(v),
                    };
                    Ok(Tensor {
                        dims: dims.clone(),
                        shape,
                        data: vec![s; len],
                    })
                }
            },
            ExprKind::Map { op, args } => self.eval_map(*op, args, site),
            ExprKind::Reduce { op, arg, dims } => {
                let t = self.eval_expr(*arg)?;
                t.reduce(*op, dims, site)
            }
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let src = self.eval_expr(*source)?;
                let idx_t = self.eval_expr(*index)?;
                src.gather(*dim, *axis, &idx_t, site)
            }
            ExprKind::Contract { inputs, output } => {
                let mut resolved = Vec::with_capacity(inputs.len());
                for (id, labels) in inputs {
                    resolved.push((self.eval_expr(*id)?, labels.as_slice()));
                }
                let refs: Vec<(&Tensor, &[u8])> = resolved.iter().map(|(t, l)| (t, *l)).collect();
                eval_contract(&refs, output, site)
            }
            ExprKind::LinOp(op) => self.materialize_linop(op, site),
            ExprKind::Call { kernel, args } if is_ode_kernel(&kernel.0) => {
                let args = args
                    .iter()
                    .map(|&a| self.eval_expr(a))
                    .collect::<Result<Vec<_>, _>>()?;
                eval_ode_kernel(&kernel.0, &args, site)
            }
            ExprKind::Call { kernel, args } if rng_family(&kernel.0).is_some() => {
                self.eval_rng_call(expr_id, &kernel.0, args, site)
            }
            other => Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("effect handler does not support expr {other:?}"),
            }),
        }
    }

    /// Draws `family_rng(args...)`, vectorized over the shared dimension of its arguments.
    ///
    /// The Philox substream is keyed by the call's [`ExprId`], so a random quantity that
    /// several emits refer to has one value per posterior draw.
    fn eval_rng_call(
        &mut self,
        expr_id: ExprId,
        kernel: &str,
        args: &[ExprId],
        site: SourceSpan,
    ) -> Result<Tensor, Outcome> {
        let fault = |message: String| Outcome::Fault {
            site,
            kind: FaultKind::UnsupportedOperation,
            message,
        };
        let family = rng_family(kernel).ok_or_else(|| fault(format!("unknown `{kernel}`")))?;
        let seed = self.rng_seed.ok_or_else(|| {
            fault(format!(
                "`{kernel}` is only available in `emit` generated quantities"
            ))
        })?;
        if args.len() != family.arity() {
            return Err(fault(format!(
                "`{kernel}` expects {} argument(s), got {}",
                family.arity(),
                args.len()
            )));
        }
        let args = args
            .iter()
            .map(|&a| self.eval_expr(a))
            .collect::<Result<Vec<_>, _>>()?;
        let mut rng = Substream::new(seed, PhaseDomain::StanGeneratedQuantities, expr_id.0, 0);

        // Families with a vector or matrix argument draw one event from the whole argument.
        if family.event_rank() > 0
            || matches!(
                family,
                DistFamily::Categorical
                    | DistFamily::CategoricalLogit
                    | DistFamily::OrderedLogistic
            )
        {
            let draw = sample_dist(family, &args, None, &mut rng, site).map_err(fault)?;
            return Ok(if family.event_rank() == 0 {
                Tensor::from_f64(Vec::new(), Vec::new(), &draw)
            } else {
                let dims = args.iter().rev().find_map(|a| a.dims.first().copied());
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
            out.extend(sample_dist(family, &elem, None, &mut rng, site).map_err(fault)?);
        }
        let (dims, shape) = shape_of.map_or_else(Default::default, |t| (t.dims, t.shape));
        Ok(Tensor::from_f64(dims, shape, &out))
    }

    fn materialize_linop(&mut self, op: &LinOp, site: SourceSpan) -> Result<Tensor, Outcome> {
        match op {
            LinOp::Diag { dim, diag } => {
                let dim_len = self.dim_sizes[dim];
                let diag_t = self.eval_expr(*diag)?;
                let mut mat = vec![0.0_f64; dim_len * dim_len];
                if diag_t.is_scalar() {
                    let val = diag_t.to_scalar(site)?.as_f64(site)?;
                    for idx in 0..dim_len {
                        mat[idx * dim_len + idx] = val;
                    }
                } else {
                    let vals = diag_t.to_f64_vec(site)?;
                    if vals.len() != dim_len {
                        return Err(Outcome::Fault {
                            site,
                            kind: FaultKind::DimensionMismatch,
                            message: format!("Diag length {} != {dim_len}", vals.len()),
                        });
                    }
                    for (idx, &val) in vals.iter().enumerate() {
                        mat[idx * dim_len + idx] = val;
                    }
                }
                Ok(Tensor::from_f64(
                    vec![*dim, *dim],
                    vec![dim_len, dim_len],
                    &mat,
                ))
            }
            LinOp::Dense { dim, matrix } => {
                let dim_len = self.dim_sizes[dim];
                let mat_t = self.eval_expr(*matrix)?;
                if mat_t.shape != [dim_len, dim_len] {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::DimensionMismatch,
                        message: format!("Dense shape {:?} != [{dim_len}, {dim_len}]", mat_t.shape),
                    });
                }
                Ok(mat_t)
            }
            other => Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("effect handler does not support LinOp {other:?}"),
            }),
        }
    }

    fn eval_map(
        &mut self,
        op: MapOp,
        args: &[ExprId],
        site: SourceSpan,
    ) -> Result<Tensor, Outcome> {
        match op {
            MapOp::Select => {
                let cond = self.eval_expr(args[0])?;
                if cond.is_scalar() {
                    return if cond.to_scalar(site)?.as_bool(site)? {
                        self.eval_expr(args[1])
                    } else {
                        self.eval_expr(args[2])
                    };
                }
                let then_t = self.eval_expr(args[1])?;
                let else_t = self.eval_expr(args[2])?;
                let mut out = Vec::with_capacity(cond.data.len());
                for (idx, &cond_val) in cond.data.iter().enumerate() {
                    if cond_val.as_bool(site)? {
                        out.push(then_t.data[if then_t.is_scalar() { 0 } else { idx }]);
                    } else {
                        out.push(else_t.data[if else_t.is_scalar() { 0 } else { idx }]);
                    }
                }
                Ok(Tensor {
                    dims: then_t.dims,
                    shape: then_t.shape,
                    data: out,
                })
            }
            MapOp::Expand(dim) => {
                let t = self.eval_expr(args[0])?;
                let len = self.dim_sizes[&dim];
                Ok(t.expand(dim, len))
            }
            MapOp::Neg
            | MapOp::Exp
            | MapOp::Log
            | MapOp::Log1p
            | MapOp::Sqrt
            | MapOp::Abs
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Logit
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Square
            | MapOp::Inv
            | MapOp::Relu
            | MapOp::Not => {
                let a = self.eval_expr(args[0])?;
                let mut out = a;
                for s in &mut out.data {
                    *s = eval_unary(op, *s, site)?;
                }
                Ok(out)
            }
            _ => {
                let a = self.eval_expr(args[0])?;
                let b = self.eval_expr(args[1])?;
                Tensor::zip_map(&a, &b, site, |x, y| eval_binary(op, x, y, site))
            }
        }
    }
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
        Dtype::Real | Dtype::Bool => {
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

fn eval_unary(op: MapOp, s: Scalar, site: SourceSpan) -> Result<Scalar, Outcome> {
    if op == MapOp::Not {
        return Ok(Scalar::Bool(!s.as_bool(site)?));
    }
    let x = s.as_f64(site)?;
    let y = match op {
        MapOp::Neg => -x,
        MapOp::Exp => x.exp(),
        MapOp::Log => x.ln(),
        MapOp::Log1p => x.ln_1p(),
        MapOp::Sqrt => x.sqrt(),
        MapOp::Abs => x.abs(),
        MapOp::Tanh => x.tanh(),
        MapOp::Sigmoid => sigmoid(x),
        MapOp::Softplus => softplus(x),
        MapOp::Logit => (x / (1.0 - x)).ln(),
        MapOp::Sin => x.sin(),
        MapOp::Cos => x.cos(),
        MapOp::Square => x * x,
        MapOp::Inv => 1.0 / x,
        MapOp::Relu => x.max(0.0),
        _ => unreachable!(),
    };
    Ok(Scalar::Real(y))
}

fn eval_binary(op: MapOp, lhs: Scalar, rhs: Scalar, site: SourceSpan) -> Result<Scalar, Outcome> {
    // Preserve integer arithmetic for Seq index math like `t - 1`, `t == 0`, `t > 0`.
    if let (Scalar::Int(ia), Scalar::Int(ib)) = (lhs, rhs) {
        match op {
            MapOp::Add => return Ok(Scalar::Int(ia + ib)),
            MapOp::Sub => return Ok(Scalar::Int(ia - ib)),
            MapOp::Mul => return Ok(Scalar::Int(ia * ib)),
            MapOp::Eq => return Ok(Scalar::Bool(ia == ib)),
            MapOp::Ne => return Ok(Scalar::Bool(ia != ib)),
            MapOp::Lt => return Ok(Scalar::Bool(ia < ib)),
            MapOp::Le => return Ok(Scalar::Bool(ia <= ib)),
            MapOp::Gt => return Ok(Scalar::Bool(ia > ib)),
            MapOp::Ge => return Ok(Scalar::Bool(ia >= ib)),
            _ => {}
        }
    }
    match op {
        MapOp::And => Ok(Scalar::Bool(lhs.as_bool(site)? && rhs.as_bool(site)?)),
        MapOp::Or => Ok(Scalar::Bool(lhs.as_bool(site)? || rhs.as_bool(site)?)),
        _ => {
            let a = lhs.as_f64(site)?;
            let b = rhs.as_f64(site)?;
            Ok(match op {
                MapOp::Add => Scalar::Real(a + b),
                MapOp::Sub => Scalar::Real(a - b),
                MapOp::Mul => Scalar::Real(a * b),
                MapOp::Div => Scalar::Real(a / b),
                MapOp::Pow => Scalar::Real(a.powf(b)),
                MapOp::Lt => Scalar::Bool(a < b),
                MapOp::Le => Scalar::Bool(a <= b),
                MapOp::Gt => Scalar::Bool(a > b),
                MapOp::Ge => Scalar::Bool(a >= b),
                #[allow(clippy::float_cmp)]
                MapOp::Eq => Scalar::Bool(a == b),
                #[allow(clippy::float_cmp)]
                MapOp::Ne => Scalar::Bool(a != b),
                _ => unreachable!(),
            })
        }
    }
}

/// Family sampled by a `<family>_rng` generated-quantity kernel name.
pub(crate) fn rng_family(kernel: &str) -> Option<DistFamily> {
    DistFamily::from_name(kernel.strip_suffix("_rng")?)
}

/// Converts a reconstructed draw into named constrained parameters, moving finite-support
/// latents to [`ParamEnv::discrete`]. `fallback` supplies discrete values a draw lacks.
pub(crate) fn draw_to_param_env(model: &Model, draw: &Draw, fallback: &ParamEnv) -> ParamEnv {
    let mut reals = draw.values.clone();
    let mut discrete = fallback.discrete.clone();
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
