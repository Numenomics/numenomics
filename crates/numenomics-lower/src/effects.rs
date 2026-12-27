//! Blood-style evidence-passing PPL effect handlers over immutable Level 1 [`Model`].
//!
//! All three handlers operate on `&Model` without ever mutating the generative graph:
//! - [`PriorPredictive`]: deterministic forward simulation of `(params, y_sim)`.
//! - [`PointwiseLogLik`]: per-observation `log_lik[i]` across all [`FactorRole::Observed`]
//!   factors for PSIS-LOO / WAIC.
//! - [`Condition`]: Pearl-style `do` / fixed-parameter interventions that cut intervened
//!   latent priors cleanly and evaluate via [`RefInterpreter`].

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_model::{
    Atom, DimId, DistFamily, Dtype, ExprId, ExprKind, FactorId, FactorKind, FactorRole, FaultKind,
    LinOp, Literal, MapOp, Model, Outcome, Size, SourceSpan, Support, VarId, VarKind,
};
use numenomics_ref::math::{
    cholesky_lower, dirichlet_logp, log_sum_exp, mv_normal_chol_logp, mv_normal_logp,
    mv_normal_prec_logp, scalar_dist_logp, sigmoid, softplus,
};
use numenomics_ref::tensor::{Scalar, Tensor, compute_strides, eval_contract, unflatten};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Result of running the [`PriorPredictive`] effect handler.
#[derive(Debug, Clone)]
pub struct PriorPredictiveSample {
    /// Forward-simulated constrained latent parameters.
    pub params: ParamEnv,
    /// Forward-simulated observations keyed by observed variable name.
    pub y_sim: BTreeMap<String, Vec<f64>>,
}

/// Forward-simulation effect handler generating `(params, y_sim)` from a [`Model`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PriorPredictive;

impl PriorPredictive {
    /// Forward-simulates all latent priors and observed likelihoods in declaration order
    /// using a deterministic Philox-4x32-10 [`Substream`].
    ///
    /// # Errors
    /// Returns an error string if required dimension/data bindings are missing, an
    /// expression or distribution parameter is unsupported/invalid, or sampling fails.
    #[allow(clippy::too_many_lines)]
    pub fn sample(
        &self,
        model: &Model,
        data: &DataEnv,
        seed: u64,
    ) -> Result<PriorPredictiveSample, String> {
        let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);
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

        for var in &model.vars {
            let shape = var_shape(var.ty.dims.as_slice(), &env.dim_sizes);
            let len = shape_len(&shape);
            if var.kind == VarKind::Param {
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
                .is_some_and(|vid| args.iter().any(|&a| expr_mentions_var(model, a, vid)));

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
                let sampled = sample_dist(
                    *family,
                    &arg_tensors,
                    target_shape.as_deref(),
                    &mut rng,
                    factor.span,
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

        Ok(PriorPredictiveSample { params, y_sim })
    }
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

fn outcome_to_string(outcome: Outcome) -> String {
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

fn shape_len(shape: &[usize]) -> usize {
    shape
        .iter()
        .product::<usize>()
        .max(usize::from(shape.is_empty()))
}

fn var_shape(dims: &[DimId], dim_sizes: &BTreeMap<DimId, usize>) -> Vec<usize> {
    dims.iter().map(|d| dim_sizes[d]).collect()
}

fn resolve_dim_sizes(model: &Model, data: &DataEnv) -> Result<BTreeMap<DimId, usize>, Outcome> {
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

fn root_var_id(model: &Model, expr: ExprId) -> Option<VarId> {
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

fn resolve_target_offset(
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
        _ => {}
    }
    Ok(())
}

fn expr_mentions_var(model: &Model, expr_id: ExprId, target: VarId) -> bool {
    let Some(node) = model.exprs.get(expr_id) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => *vid == target,
        ExprKind::Atom { .. } | ExprKind::LinOp(_) => false,
        ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
            args.iter().any(|&a| expr_mentions_var(model, a, target))
        }
        ExprKind::Reduce { arg, .. } => expr_mentions_var(model, *arg, target),
        ExprKind::Gather { source, index, .. } => {
            expr_mentions_var(model, *source, target) || expr_mentions_var(model, *index, target)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|(id, _)| expr_mentions_var(model, *id, target)),
        ExprKind::Scan { init, body, .. } => {
            expr_mentions_var(model, *init, target) || expr_mentions_var(model, *body, target)
        }
    }
}

fn try_eval_deterministics(model: &Model, env: &mut EffectEnv<'_>) {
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

struct EffectEnv<'a> {
    model: &'a Model,
    dim_sizes: BTreeMap<DimId, usize>,
    vars: BTreeMap<VarId, Tensor>,
    plate_indices: BTreeMap<DimId, usize>,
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
        })
    }

    fn build(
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
    fn eval_expr(&mut self, expr_id: ExprId) -> Result<Tensor, Outcome> {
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
            other => Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("effect handler does not support expr {other:?}"),
            }),
        }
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

// ---------------------------------------------------------------------------
// Deterministic distribution samplers for PriorPredictive
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn sample_dist(
    family: DistFamily,
    args: &[Tensor],
    target_shape: Option<&[usize]>,
    rng: &mut Substream,
    site: SourceSpan,
) -> Result<Vec<f64>, String> {
    let sarg = |i: usize| -> Result<f64, String> {
        args.get(i)
            .ok_or_else(|| format!("missing arg {i} for {}", family.as_str()))?
            .to_scalar(site)
            .and_then(|s| s.as_f64(site))
            .map_err(outcome_to_string)
    };

    match family {
        DistFamily::Normal => Ok(vec![sarg(0)? + sarg(1)? * rng.normal_f64()]),
        DistFamily::HalfNormal => Ok(vec![(sarg(0)? * rng.normal_f64()).abs()]),
        DistFamily::StudentT => {
            let (nu, mu, sigma) = (sarg(0)?, sarg(1)?, sarg(2)?);
            let z = rng.normal_f64();
            let g = sample_gamma(0.5 * nu, 0.5, rng);
            Ok(vec![mu + sigma * z / (g / nu).sqrt()])
        }
        DistFamily::HalfStudentT => {
            let (nu, sigma) = (sarg(0)?, sarg(1)?);
            let z = rng.normal_f64();
            let g = sample_gamma(0.5 * nu, 0.5, rng);
            Ok(vec![(sigma * z / (g / nu).sqrt()).abs()])
        }
        DistFamily::Cauchy => {
            let u = rng.uniform_f64_half_open().clamp(1e-12, 1.0 - 1e-12);
            Ok(vec![sarg(0)? + sarg(1)? * (PI * (u - 0.5)).tan()])
        }
        DistFamily::HalfCauchy => {
            let u = rng.uniform_f64_half_open().clamp(1e-12, 1.0 - 1e-12);
            Ok(vec![(sarg(0)? * (PI * (u - 0.5)).tan()).abs()])
        }
        DistFamily::Exponential => {
            let rate = sarg(0)?;
            let u = (1.0 - rng.uniform_f64_half_open()).max(1e-15);
            Ok(vec![-u.ln() / rate])
        }
        DistFamily::Gamma => Ok(vec![sample_gamma(sarg(0)?, sarg(1)?, rng)]),
        DistFamily::InvGamma => Ok(vec![
            1.0 / sample_gamma(sarg(0)?, sarg(1)?, rng).max(1e-300),
        ]),
        DistFamily::Beta => {
            let x = sample_gamma(sarg(0)?, 1.0, rng);
            let y = sample_gamma(sarg(1)?, 1.0, rng);
            Ok(vec![x / (x + y)])
        }
        DistFamily::Uniform => {
            let (lo, hi) = (sarg(0)?, sarg(1)?);
            Ok(vec![lo + (hi - lo) * rng.uniform_f64_half_open()])
        }
        DistFamily::LogNormal => Ok(vec![(sarg(0)? + sarg(1)? * rng.normal_f64()).exp()]),
        DistFamily::Bernoulli => {
            let p = sarg(0)?;
            Ok(vec![if rng.uniform_f64_half_open() < p {
                1.0
            } else {
                0.0
            }])
        }
        DistFamily::BernoulliLogit => {
            let p = sigmoid(sarg(0)?);
            Ok(vec![if rng.uniform_f64_half_open() < p {
                1.0
            } else {
                0.0
            }])
        }
        DistFamily::Binomial => {
            let (n, p) = (sarg(0)?, sarg(1)?);
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let trials = n.round() as usize;
            let mut k = 0usize;
            for _ in 0..trials {
                if rng.uniform_f64_half_open() < p {
                    k += 1;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![k as f64])
        }
        DistFamily::BinomialLogit => {
            let (n, p) = (sarg(0)?, sigmoid(sarg(1)?));
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let trials = n.round() as usize;
            let mut k = 0usize;
            for _ in 0..trials {
                if rng.uniform_f64_half_open() < p {
                    k += 1;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![k as f64])
        }
        DistFamily::Poisson =>
        {
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![sample_poisson(sarg(0)?, rng) as f64])
        }
        DistFamily::PoissonLog =>
        {
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![sample_poisson(sarg(0)?.exp(), rng) as f64])
        }
        DistFamily::Categorical => {
            let probs = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let u = rng.uniform_f64_half_open();
            let mut acc = 0.0_f64;
            for (k, &p) in probs.iter().enumerate() {
                acc += p;
                if u < acc {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![k as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![(probs.len().saturating_sub(1)) as f64])
        }
        DistFamily::CategoricalLogit => {
            let logits = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let lse = log_sum_exp(&logits);
            let u = rng.uniform_f64_half_open();
            let mut acc = 0.0_f64;
            for (k, &l) in logits.iter().enumerate() {
                acc += (l - lse).exp();
                if u < acc {
                    #[allow(clippy::cast_precision_loss)]
                    return Ok(vec![k as f64]);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            Ok(vec![(logits.len().saturating_sub(1)) as f64])
        }
        DistFamily::Dirichlet => {
            let alphas = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let mut gs: Vec<f64> = alphas.iter().map(|&a| sample_gamma(a, 1.0, rng)).collect();
            let sum: f64 = gs.iter().sum();
            for v in &mut gs {
                *v /= sum;
            }
            Ok(gs)
        }
        DistFamily::MvNormal => {
            let mu = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let cov = args[1].to_f64_vec(site).map_err(outcome_to_string)?;
            let d = mu.len();
            let chol = cholesky_lower(d, &cov)
                .ok_or_else(|| "MvNormal covariance is not positive definite".to_owned())?;
            sample_mv_normal_chol(&mu, &chol, rng)
        }
        DistFamily::MvNormalChol => {
            let mu = args[0].to_f64_vec(site).map_err(outcome_to_string)?;
            let chol = args[1].to_f64_vec(site).map_err(outcome_to_string)?;
            sample_mv_normal_chol(&mu, &chol, rng)
        }
        DistFamily::LkjCorrChol => {
            let eta = sarg(0)?;
            let dim = target_shape
                .and_then(|s| (s.len() == 2 && s[0] == s[1]).then_some(s[0]))
                .ok_or_else(|| {
                    "lkj_corr_chol requires a square [K, K] target variable".to_owned()
                })?;
            sample_lkj_corr_chol(dim, eta, rng)
        }
        other => Err(format!(
            "PriorPredictive does not yet support sampling from {}",
            other.as_str()
        )),
    }
}

/// Samples a `dim x dim` lower-triangular Cholesky correlation factor from
/// `LKJ_corr_chol(eta)` via the exact onion-method polar/Beta decomposition
/// (Lewandowski, Kurowicka, and Joe 2009, Section 3.2).
fn sample_lkj_corr_chol(dim: usize, eta: f64, rng: &mut Substream) -> Result<Vec<f64>, String> {
    if dim == 0 {
        return Err("lkj_corr_chol requires dimension k >= 1".to_owned());
    }
    if !eta.is_finite() || eta <= 0.0 {
        return Err(format!("lkj_corr_chol requires finite eta > 0, got {eta}"));
    }
    let mut chol = vec![0.0_f64; dim * dim];
    chol[0] = 1.0;
    for row in 1..dim {
        #[allow(clippy::cast_precision_loss)]
        let shape_a = 0.5 * (row as f64);
        #[allow(clippy::cast_precision_loss)]
        let shape_b = 0.5 * ((dim - 1 - row) as f64) + eta;
        let gamma_a = sample_gamma(shape_a, 1.0, rng);
        let gamma_b = sample_gamma(shape_b, 1.0, rng);
        let gamma_sum = gamma_a + gamma_b;
        let sq_radius = if gamma_sum > 0.0 {
            (gamma_a / gamma_sum).clamp(0.0, 1.0 - 1e-15)
        } else {
            0.0
        };
        let radius = sq_radius.sqrt();

        // Sample a unit direction uniformly on S^{row - 1}.
        let mut dir = vec![0.0_f64; row];
        let mut norm_sq = 0.0_f64;
        for entry in &mut dir {
            let draw = rng.normal_f64();
            *entry = draw;
            norm_sq += draw * draw;
        }
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for (col, &entry) in dir.iter().enumerate() {
                chol[row * dim + col] = radius * (entry / norm);
            }
        } else {
            chol[row * dim] = radius;
        }
        chol[row * dim + row] = (1.0 - sq_radius).max(1e-15).sqrt();
    }
    Ok(chol)
}

fn sample_mv_normal_chol(
    mu: &[f64],
    chol: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    let d = mu.len();
    if chol.len() != d * d {
        return Err(format!(
            "Cholesky factor expected len {}, got {}",
            d * d,
            chol.len()
        ));
    }
    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    let mut out = mu.to_vec();
    for i in 0..d {
        let mut acc = 0.0_f64;
        for j in 0..=i {
            acc += chol[i * d + j] * z[j];
        }
        out[i] += acc;
    }
    Ok(out)
}

/// Marsaglia-Tsang sampler for `Gamma(shape, rate)`.
#[allow(clippy::many_single_char_names)]
fn sample_gamma(shape: f64, rate: f64, rng: &mut Substream) -> f64 {
    if shape < 1.0 {
        let g = sample_gamma(shape + 1.0, 1.0, rng);
        let u = rng.uniform_f64_half_open().max(1e-300);
        return g * u.powf(1.0 / shape) / rate;
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = rng.uniform_f64_half_open();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v / rate;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v / rate;
        }
    }
}

/// Knuth / transformed rejection sampler for `Poisson(lambda)`.
fn sample_poisson(lambda: f64, rng: &mut Substream) -> u64 {
    if lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let l = (-lambda).exp();
        let mut k = 0_u64;
        let mut p = 1.0_f64;
        loop {
            k += 1;
            p *= rng.uniform_f64_half_open();
            if p <= l {
                return k - 1;
            }
        }
    }
    // Normal approximation fallback for very large lambda in prior predictive checks.
    let draw = lambda + lambda.sqrt() * rng.normal_f64();
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    {
        draw.max(0.0).round() as u64
    }
}
