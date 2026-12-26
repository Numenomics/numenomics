//! Data-load sufficient statistics, fast reduced-space evaluator (`Posterior`/`Evaluator`),
//! and exact Gaussian conditional reconstruction kernel `K(q, seed)` for Gate 2.

use crate::plan::{CompiledPlan, resolve_dim_len};
use numenomics_cert::ObsIndexSpec;
use numenomics_model::{
    Atom, BijectorKind, DistFamily, Draw, Evaluator, ExprId, ExprKind, FactorKind, Facts,
    FaultKind, Layout, Literal, Outcome, Posterior, SourceSpan, VarId, VarLayout,
};
use std::collections::BTreeMap;
use std::f64::consts::{LN_2, PI};

/// Bound concrete data for executing a [`CompiledPlan`].
#[derive(Debug, Clone, Default)]
pub struct BoundData {
    /// Concrete sizes of dynamic dimensions.
    pub dim_sizes: BTreeMap<String, usize>,
    /// Real-valued data arrays keyed by variable name.
    pub reals: BTreeMap<String, Vec<f64>>,
    /// Integer / `IndexMap` data arrays keyed by variable name.
    pub ints: BTreeMap<String, Vec<i64>>,
}

impl BoundData {
    /// Creates an empty data bundle.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dim_sizes: BTreeMap::new(),
            reals: BTreeMap::new(),
            ints: BTreeMap::new(),
        }
    }

    /// Binds a dynamic dimension size.
    #[must_use]
    pub fn with_dim(mut self, name: impl Into<String>, size: usize) -> Self {
        self.dim_sizes.insert(name.into(), size);
        self
    }

    /// Binds real data values.
    #[must_use]
    pub fn with_reals(mut self, name: impl Into<String>, vals: Vec<f64>) -> Self {
        self.reals.insert(name.into(), vals);
        self
    }

    /// Binds `usize` `IndexMap` entries.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn with_indices(mut self, name: impl Into<String>, indices: &[usize]) -> Self {
        self.ints
            .insert(name.into(), indices.iter().map(|&i| i as i64).collect());
        self
    }
}

/// Precomputed data-load sufficient statistics for one eliminated `BlockDiag` Gaussian block.
#[derive(Debug, Clone)]
struct BlockSuffStats {
    eliminated_name: String,
    group_count: usize,
    /// Per-group observation counts `n_g`.
    n_g: Vec<usize>,
    /// Per-group observation sums `∑_{i ∈ g} y_i`.
    sum_y_g: Vec<f64>,
    /// Per-group sum of squares `∑_{i ∈ g} y_i^2`.
    sum_y2_g: Vec<f64>,
    /// Optional known per-group observation sd `se_g` (for `DirectPlate` with data `se`).
    known_se_g: Option<Vec<f64>>,
    /// Prior mean binding (scalar var index in reduced layout, or constant).
    prior_mean: ScalarParamRef,
    /// Prior sd binding.
    prior_sd: ScalarParamRef,
    /// Observation sd binding (used when `known_se_g` is `None`).
    obs_sd: ScalarParamRef,
}

#[derive(Debug, Clone, Copy)]
enum ScalarParamRef {
    Const(f64),
    StateIdx(usize),
}

impl ScalarParamRef {
    fn eval(self, theta: &[f64]) -> f64 {
        match self {
            Self::Const(c) => c,
            Self::StateIdx(i) => theta[i],
        }
    }

    fn add_grad(self, grad: f64, g_theta: &mut [f64]) {
        if let Self::StateIdx(i) = self {
            g_theta[i] += grad;
        }
    }
}

/// Surviving scalar prior factor on reduced state variables.
#[derive(Debug, Clone)]
struct ScalarPrior {
    var_idx: usize,
    family: DistFamily,
    args: Vec<ScalarParamRef>,
    span: SourceSpan,
}

/// Surviving scalar bijector transform on a reduced coordinate.
#[derive(Debug, Clone, Copy)]
enum ScalarBijector {
    Identity,
    LowerExp(f64),
    UpperNegExp(f64),
    IntervalLogit(f64, f64),
}

/// Data-bound reduced posterior produced by Gate 2 (`10,003 → 3 → 10,003`).
///
/// Implements [`Posterior`], evaluating the exact reduced marginal log-density
/// and exact analytic gradient in `O(G)` time and reconstructing all eliminated
/// coordinates via the exact conditional Gaussian kernel `K(q, seed)`.
#[derive(Debug, Clone)]
pub struct ReducedPosterior {
    plan: CompiledPlan,
    layout: Layout,
    facts: Facts,
    bijectors: Vec<ScalarBijector>,
    priors: Vec<ScalarPrior>,
    blocks: Vec<BlockSuffStats>,
}

impl ReducedPosterior {
    /// Binds concrete data to `plan`, computing Pass 2 sufficient statistics once
    /// and validating all `IndexMap` bounds at data load (RFC §8 Rule 4).
    ///
    /// # Errors
    /// Returns an error string if required data bindings are missing, shapes mismatch,
    /// or any `IndexMap` entry is out of bounds.
    #[allow(clippy::too_many_lines)]
    pub fn bind(plan: CompiledPlan, data: &BoundData) -> Result<Self, String> {
        let mut vars = Vec::new();
        let mut var_idx_map: BTreeMap<VarId, usize> = BTreeMap::new();
        let mut offset = 0usize;

        for v in &plan.post_constrained.state_vars {
            let shape: Vec<usize> =
                v.ty.dims
                    .iter()
                    .map(|&d| resolve_dim_len(&plan.model, d, &data.dim_sizes))
                    .collect();
            let len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            if len != 1 {
                return Err(format!(
                    "Gate 2 ReducedPosterior currently supports scalar surviving params; `{}` has len {len}",
                    v.name
                ));
            }
            var_idx_map.insert(v.id, offset);
            vars.push(VarLayout {
                name: v.name.clone(),
                dims: v.ty.dims.clone(),
                shape,
                offset,
                len,
            });
            offset += len;
        }

        let unconstrained = plan.optimize >= 6;
        let layout = Layout {
            vars,
            total_dim: offset,
            unconstrained,
        };

        // Resolve per-coordinate Pass 6 bijectors
        let mut bijectors = vec![ScalarBijector::Identity; offset];
        if unconstrained {
            for bt in &plan.bijectors {
                if let Some(&idx) = var_idx_map.get(&bt.var) {
                    bijectors[idx] = match bt.bijector {
                        BijectorKind::Identity => ScalarBijector::Identity,
                        BijectorKind::LowerExp { lower } => {
                            ScalarBijector::LowerExp(const_f64(&plan, lower)?)
                        }
                        BijectorKind::UpperNegExp { upper } => {
                            ScalarBijector::UpperNegExp(const_f64(&plan, upper)?)
                        }
                        BijectorKind::IntervalLogit { lower, upper } => {
                            ScalarBijector::IntervalLogit(
                                const_f64(&plan, lower)?,
                                const_f64(&plan, upper)?,
                            )
                        }
                        ref other => {
                            return Err(format!(
                                "Gate 2 ReducedPosterior does not yet support vector bijector {other:?}"
                            ));
                        }
                    };
                }
            }
        }

        // Resolve surviving scalar priors
        let mut priors = Vec::new();
        for f in &plan.post_constrained.factors {
            if let FactorKind::Dist {
                family,
                value,
                args,
                ..
            } = &f.kind
            {
                let Some(vid) = extract_var_ref(&plan, *value) else {
                    return Err(format!(
                        "unsupported non-var surviving Dist factor {:?}",
                        f.id
                    ));
                };
                let Some(&var_idx) = var_idx_map.get(&vid) else {
                    return Err(format!(
                        "surviving factor references unknown state var {vid:?}"
                    ));
                };
                let mut resolved_args = Vec::with_capacity(args.len());
                for &aid in args {
                    resolved_args.push(resolve_scalar_expr(&plan, aid, &var_idx_map)?);
                }
                priors.push(ScalarPrior {
                    var_idx,
                    family: *family,
                    args: resolved_args,
                    span: f.span,
                });
            }
        }

        // Compute Pass 2 sufficient statistics ONCE for each eliminated BlockDiag block
        let mut blocks = Vec::with_capacity(plan.eliminations.len());
        for elim in &plan.eliminations {
            let group_count = resolve_dim_len(&plan.model, elim.plate_dim, &data.dim_sizes);
            let y = data
                .reals
                .get(&elim.obs_var_name)
                .ok_or_else(|| format!("missing observed data `{}`", elim.obs_var_name))?;

            let mut n_g = vec![0usize; group_count];
            let mut sum_y_g = vec![0.0_f64; group_count];
            let mut sum_sq_y_g = vec![0.0_f64; group_count];

            match &elim.obs_index {
                ObsIndexSpec::DirectPlate => {
                    if y.len() != group_count {
                        return Err(format!(
                            "observed `{}` len {} != plate dim `{}` len {group_count}",
                            elim.obs_var_name,
                            y.len(),
                            elim.plate_dim_name
                        ));
                    }
                    for g in 0..group_count {
                        n_g[g] = 1;
                        sum_y_g[g] = y[g];
                        sum_sq_y_g[g] = y[g] * y[g];
                    }
                }
                ObsIndexSpec::IndexedMap { obs_dim, .. } => {
                    let obs_count = resolve_dim_len(&plan.model, *obs_dim, &data.dim_sizes);
                    let im_name = elim
                        .index_map_name
                        .as_deref()
                        .ok_or_else(|| "missing index map name".to_owned())?;
                    let idx_map = data
                        .ints
                        .get(im_name)
                        .ok_or_else(|| format!("missing index map data `{im_name}`"))?;
                    if y.len() != obs_count || idx_map.len() != obs_count {
                        return Err(format!(
                            "data length mismatch: y={}, {im_name}={}, expected {obs_count}",
                            y.len(),
                            idx_map.len()
                        ));
                    }
                    for (&yi, &raw_g) in y.iter().zip(idx_map) {
                        #[allow(clippy::cast_possible_wrap)]
                        if raw_g < 0 || raw_g >= group_count as i64 {
                            return Err(format!(
                                "IndexMap `{im_name}` entry {raw_g} out of bounds for `{}` (size {group_count})",
                                elim.plate_dim_name
                            ));
                        }
                        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                        let g = raw_g as usize;
                        n_g[g] += 1;
                        sum_y_g[g] += yi;
                        sum_sq_y_g[g] += yi * yi;
                    }
                }
            }

            let prior_mean = resolve_scalar_expr(&plan, elim.prior_mean, &var_idx_map)?;
            let prior_sd = resolve_scalar_expr(&plan, elim.prior_sd, &var_idx_map)?;

            // obs_sd may be a scalar param/const (`sigma`) OR a known per-group data vector (`se[s]`)
            let (obs_sd, known_se_g) =
                if let Some(se_name) = extract_gathered_data_name(&plan, elim.obs_sd) {
                    let se_vals = data
                        .reals
                        .get(&se_name)
                        .ok_or_else(|| format!("missing data `{se_name}`"))?;
                    if se_vals.len() != group_count {
                        return Err(format!(
                            "data `{se_name}` len {} != {group_count}",
                            se_vals.len()
                        ));
                    }
                    if se_vals.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
                        return Err(format!("data `{se_name}` must be strictly positive"));
                    }
                    (ScalarParamRef::Const(1.0), Some(se_vals.clone()))
                } else {
                    (resolve_scalar_expr(&plan, elim.obs_sd, &var_idx_map)?, None)
                };

            blocks.push(BlockSuffStats {
                eliminated_name: elim.eliminated_name.clone(),
                group_count,
                n_g,
                sum_y_g,
                sum_y2_g: sum_sq_y_g,
                known_se_g,
                prior_mean,
                prior_sd,
                obs_sd,
            });
        }

        let facts = Facts {
            plate_count: plan.model.dims.len(),
            has_discrete_latents: false,
            notes: vec![plan.explain(&data.dim_sizes)],
        };

        Ok(Self {
            plan,
            layout,
            facts,
            bijectors,
            priors,
            blocks,
        })
    }

    /// Returns the underlying [`CompiledPlan`].
    #[must_use]
    pub const fn plan(&self) -> &CompiledPlan {
        &self.plan
    }

    /// Computes exact analytical conditional Gaussian posterior `(mean_g, sd_g)`
    /// for each group in eliminated block `block_idx` given coordinate vector `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length or lies outside support.
    pub fn conditional_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("block {block_idx} out of range"))?;
        let mu = blk.prior_mean.eval(&theta);
        let tau = blk.prior_sd.eval(&theta);
        if tau <= 0.0 || !tau.is_finite() {
            return Err("tau must be strictly positive".into());
        }
        let inv_tau2 = 1.0 / (tau * tau);

        let mut moments = Vec::with_capacity(blk.group_count);
        if let Some(se_g) = &blk.known_se_g {
            for g in 0..blk.group_count {
                let inv_se2 = 1.0 / (se_g[g] * se_g[g]);
                let prec = inv_tau2 + inv_se2;
                let lin = mu * inv_tau2 + blk.sum_y_g[g] * inv_se2;
                moments.push((lin / prec, (1.0 / prec).sqrt()));
            }
        } else {
            let sigma = blk.obs_sd.eval(&theta);
            if sigma <= 0.0 || !sigma.is_finite() {
                return Err("sigma must be strictly positive".into());
            }
            let inv_sig2 = 1.0 / (sigma * sigma);
            for g in 0..blk.group_count {
                #[allow(clippy::cast_precision_loss)]
                let ng = blk.n_g[g] as f64;
                let prec = inv_tau2 + ng * inv_sig2;
                let lin = mu * inv_tau2 + blk.sum_y_g[g] * inv_sig2;
                moments.push((lin / prec, (1.0 / prec).sqrt()));
            }
        }
        Ok(moments)
    }

    fn unconstrain_to_constrained(&self, q: &[f64]) -> Result<(Vec<f64>, f64), String> {
        if q.len() != self.layout.total_dim {
            return Err(format!(
                "expected q of len {}, got {}",
                self.layout.total_dim,
                q.len()
            ));
        }
        let mut theta = vec![0.0; q.len()];
        let mut log_jac = 0.0;
        for (i, (&qi, &bij)) in q.iter().zip(&self.bijectors).enumerate() {
            if !qi.is_finite() {
                return Err("non-finite coordinate in q".into());
            }
            match bij {
                ScalarBijector::Identity => theta[i] = qi,
                ScalarBijector::LowerExp(lo) => {
                    theta[i] = lo + qi.exp();
                    log_jac += qi;
                }
                ScalarBijector::UpperNegExp(hi) => {
                    theta[i] = hi - qi.exp();
                    log_jac += qi;
                }
                ScalarBijector::IntervalLogit(lo, hi) => {
                    let s = sigmoid(qi);
                    theta[i] = lo + (hi - lo) * s;
                    log_jac += (hi - lo).ln() + s.ln() + (1.0 - s).ln();
                }
            }
        }
        Ok((theta, log_jac))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_value_grad_impl(&self, q: &[f64], g_out: &mut [f64]) -> Outcome {
        let d = self.layout.total_dim;
        if q.len() != d || g_out.len() != d {
            return Outcome::Fault {
                site: self.plan.model.span,
                kind: FaultKind::DimensionMismatch,
                message: format!("expected len {d}, got ({}, {})", q.len(), g_out.len()),
            };
        }
        for &qi in q {
            if !qi.is_finite() {
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: if qi.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite input coordinate".into(),
                };
            }
        }

        let mut theta = vec![0.0; d];
        let mut dx_du = vec![1.0; d];
        let mut dlogjac_du = vec![0.0; d];
        let mut logp = 0.0;

        for (i, (&qi, &bij)) in q.iter().zip(&self.bijectors).enumerate() {
            match bij {
                ScalarBijector::Identity => {
                    theta[i] = qi;
                }
                ScalarBijector::LowerExp(lo) => {
                    let ex = qi.exp();
                    theta[i] = lo + ex;
                    dx_du[i] = ex;
                    dlogjac_du[i] = 1.0;
                    logp += qi;
                }
                ScalarBijector::UpperNegExp(hi) => {
                    let ex = qi.exp();
                    theta[i] = hi - ex;
                    dx_du[i] = -ex;
                    dlogjac_du[i] = 1.0;
                    logp += qi;
                }
                ScalarBijector::IntervalLogit(lo, hi) => {
                    let s = sigmoid(qi);
                    let width = hi - lo;
                    theta[i] = lo + width * s;
                    dx_du[i] = width * s * (1.0 - s);
                    dlogjac_du[i] = 1.0 - 2.0 * s;
                    logp += width.ln() + s.ln() + (1.0 - s).ln();
                }
            }
        }

        let mut g_theta = vec![0.0; d];

        // 1. Surviving scalar priors + exact derivatives
        for pr in &self.priors {
            let x = theta[pr.var_idx];
            match scalar_prior_val_grad(pr.family, x, &pr.args, &theta, pr.span) {
                Ok((lp, dx)) => {
                    logp += lp;
                    g_theta[pr.var_idx] += dx;
                }
                Err(outcome) => return outcome,
            }
        }

        // 2. Eliminated BlockDiag LogQuad marginal log-density + exact analytic gradient
        let half_ln_2pi = 0.5 * (2.0 * PI).ln();
        for blk in &self.blocks {
            let mu = blk.prior_mean.eval(&theta);
            let tau = blk.prior_sd.eval(&theta);
            if tau <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let tau2 = tau * tau;
            let inv_tau2 = 1.0 / tau2;
            let ln_tau = tau.ln();

            let mut d_mu = 0.0;
            let mut d_tau = 0.0;
            let mut d_sigma = 0.0;

            if let Some(se_g) = &blk.known_se_g {
                for g in 0..blk.group_count {
                    let se = se_g[g];
                    let var = tau2 + se * se;
                    let diff = blk.sum_y_g[g] - mu;
                    logp += -half_ln_2pi - 0.5 * var.ln() - 0.5 * diff * diff / var;
                    d_mu += diff / var;
                    d_tau += tau * (diff * diff / (var * var) - 1.0 / var);
                }
            } else {
                let sigma = blk.obs_sd.eval(&theta);
                if sigma <= 0.0 {
                    return Outcome::OutsideSupport;
                }
                let sig2 = sigma * sigma;
                let inv_sig2 = 1.0 / sig2;
                let ln_sigma = sigma.ln();

                // Exact marginalization per school g (from Lean 4 `logQuad_blockDiag_sound`):
                // P_g = 1/τ^2 + n_g/σ^2
                // b_g = μ/τ^2 + sum_y_g/σ^2
                // c_g = -μ^2/(2τ^2) - ln τ - ½ ln(2π) - sum_y2_g/(2σ^2) - n_g(ln σ + ½ ln(2π))
                // marg_g = ½ b_g^2 / P_g + ½ ln(2π) - ½ ln P_g + c_g
                for g in 0..blk.group_count {
                    #[allow(clippy::cast_precision_loss)]
                    let ng = blk.n_g[g] as f64;
                    let p_g = inv_tau2 + ng * inv_sig2;
                    let b_g = mu * inv_tau2 + blk.sum_y_g[g] * inv_sig2;
                    let m_g = b_g / p_g;

                    let c_g = -0.5 * mu * mu * inv_tau2
                        - ln_tau
                        - half_ln_2pi
                        - 0.5 * blk.sum_y2_g[g] * inv_sig2
                        - ng * (ln_sigma + half_ln_2pi);
                    logp += 0.5 * b_g * m_g + half_ln_2pi - 0.5 * p_g.ln() + c_g;

                    // Exact reverse-mode derivatives of marg_g:
                    // d(marg)/db = m_g
                    // d(marg)/dP = -0.5 * (m_g^2 + 1/P_g)
                    let grad_lin = m_g;
                    let grad_prec = -0.5 * (m_g * m_g + 1.0 / p_g);

                    // wrt mu: db/dmu = 1/τ^2, dc/dmu = -μ/τ^2
                    d_mu += (grad_lin - mu) * inv_tau2;

                    // wrt tau: d(1/τ^2)/dτ = -2/τ^3
                    let d_inv_tau2 = -2.0 / (tau2 * tau);
                    d_tau += grad_prec * d_inv_tau2 + grad_lin * (mu * d_inv_tau2)
                        - 0.5 * mu * mu * d_inv_tau2
                        - 1.0 / tau;

                    // wrt sigma: d(1/σ^2)/dσ = -2/σ^3
                    let d_inv_sig2 = -2.0 / (sig2 * sigma);
                    d_sigma += grad_prec * (ng * d_inv_sig2)
                        + grad_lin * (blk.sum_y_g[g] * d_inv_sig2)
                        - 0.5 * blk.sum_y2_g[g] * d_inv_sig2
                        - ng / sigma;
                }
            }

            blk.prior_mean.add_grad(d_mu, &mut g_theta);
            blk.prior_sd.add_grad(d_tau, &mut g_theta);
            if blk.known_se_g.is_none() {
                blk.obs_sd.add_grad(d_sigma, &mut g_theta);
            }
        }

        // Chain rule from constrained theta to coordinate frame q + Jacobian grad
        for i in 0..d {
            g_out[i] = g_theta[i] * dx_du[i] + dlogjac_du[i];
            if !g_out[i].is_finite() {
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: FaultKind::NaN,
                    message: format!("non-finite gradient at coord {i}"),
                };
            }
        }

        if logp.is_finite() {
            Outcome::Finite(logp)
        } else {
            Outcome::Fault {
                site: self.plan.model.span,
                kind: if logp.is_nan() {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: "non-finite marginal log-density".into(),
            }
        }
    }
}

/// Worker-local stateless evaluator for [`ReducedPosterior`].
#[derive(Debug, Clone)]
pub struct ReducedEvaluator {
    posterior: ReducedPosterior,
}

impl Evaluator for ReducedEvaluator {
    fn dim(&self) -> usize {
        self.posterior.layout.total_dim
    }

    fn value_grad(&mut self, q: &[f64], g: &mut [f64]) -> Outcome {
        self.posterior.eval_value_grad_impl(q, g)
    }
}

impl Posterior for ReducedPosterior {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn evaluator(&self) -> Box<dyn Evaluator> {
        Box::new(ReducedEvaluator {
            posterior: self.clone(),
        })
    }

    fn facts(&self) -> &Facts {
        &self.facts
    }

    fn reconstruct(&self, q: &[f64], seed: u64) -> Result<Draw, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let mut draw = Draw::default();

        // 1. Store surviving constrained state variables under original names
        for (i, vl) in self.layout.vars.iter().enumerate() {
            draw.values.insert(vl.name.clone(), vec![theta[i]]);
        }

        // 2. Exact conditional Gaussian reconstruction K(q, seed) for every eliminated block
        let mut rng = SplitMix64::new(seed);
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let moments = self.conditional_moments(q, b_idx)?;
            let mut samples = Vec::with_capacity(moments.len());
            for (mean, sd) in moments {
                let z = rng.next_standard_normal();
                samples.push(mean + sd * z);
            }
            draw.values.insert(blk.eliminated_name.clone(), samples);
        }

        // 3. Populate `emit` quantities that directly alias a reconstructed variable
        for emit in &self.plan.model.emits {
            if let Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) = self.plan.model.exprs.get(emit.expr).map(|n| &n.kind)
                && let Some(var) = self.plan.model.var(*vid)
                && let Some(vals) = draw.values.get(&var.name).cloned()
            {
                draw.values.insert(emit.name.clone(), vals);
            }
        }

        Ok(draw)
    }
}

fn scalar_prior_val_grad(
    family: DistFamily,
    x: f64,
    args: &[ScalarParamRef],
    theta: &[f64],
    site: SourceSpan,
) -> Result<(f64, f64), Outcome> {
    match family {
        DistFamily::Normal => {
            let mu = args[0].eval(theta);
            let s = args[1].eval(theta);
            if s <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let z = (x - mu) / s;
            let lp = -0.5 * (2.0 * PI).ln() - s.ln() - 0.5 * z * z;
            let dx = -(x - mu) / (s * s);
            Ok((lp, dx))
        }
        DistFamily::HalfNormal => {
            let s = args[0].eval(theta);
            if x <= 0.0 || s <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let z = x / s;
            let lp = LN_2 - 0.5 * (2.0 * PI).ln() - s.ln() - 0.5 * z * z;
            let dx = -x / (s * s);
            Ok((lp, dx))
        }
        DistFamily::HalfCauchy => {
            let s = args[0].eval(theta);
            if x <= 0.0 || s <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let z = x / s;
            let lp = LN_2 - PI.ln() - s.ln() - (z * z).ln_1p();
            let dx = -(2.0 * x) / (s * s + x * x);
            Ok((lp, dx))
        }
        DistFamily::Exponential => {
            let rate = args[0].eval(theta);
            if x <= 0.0 || rate <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let lp = rate.ln() - rate * x;
            let dx = -rate;
            Ok((lp, dx))
        }
        DistFamily::StudentT => {
            let nu = args[0].eval(theta);
            let mu = args[1].eval(theta);
            let s = args[2].eval(theta);
            if nu <= 0.0 || s <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let z = (x - mu) / s;
            let half_p1 = f64::midpoint(nu, 1.0);
            let lp = lgamma_simple(half_p1)
                - lgamma_simple(0.5 * nu)
                - 0.5 * (nu * PI).ln()
                - s.ln()
                - half_p1 * (z * z / nu).ln_1p();
            let dx = -(nu + 1.0) * (x - mu) / (nu * s * s + (x - mu) * (x - mu));
            Ok((lp, dx))
        }
        other => Err(Outcome::Fault {
            site,
            kind: FaultKind::UnsupportedOperation,
            message: format!(
                "unsupported surviving scalar prior `{}` in Gate 2 evaluator",
                other.as_str()
            ),
        }),
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[allow(clippy::excessive_precision)]
fn lgamma_simple(z: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let zm1 = z - 1.0;
    let mut x = C[0];
    for (i, &ci) in C.iter().enumerate().skip(1) {
        #[allow(clippy::cast_precision_loss)]
        let denom = zm1 + (i as f64);
        x += ci / denom;
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

fn const_f64(plan: &CompiledPlan, expr: ExprId) -> Result<f64, String> {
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
        _ => Err(format!("expected constant bound expression at {expr:?}")),
    }
}

fn extract_var_ref(plan: &CompiledPlan, expr: ExprId) -> Option<VarId> {
    match plan.post_constrained.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(vid),
        _ => None,
    }
}

fn resolve_scalar_expr(
    plan: &CompiledPlan,
    expr: ExprId,
    var_idx_map: &BTreeMap<VarId, usize>,
) -> Result<ScalarParamRef, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(ScalarParamRef::Const(*v)),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(ScalarParamRef::Const(*v as f64)),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => var_idx_map
            .get(vid)
            .copied()
            .map(ScalarParamRef::StateIdx)
            .ok_or_else(|| format!("unresolved scalar variable {vid:?}")),
        _ => Err(format!(
            "unsupported scalar expression {expr:?} in Gate 2 evaluator"
        )),
    }
}

fn extract_gathered_data_name(plan: &CompiledPlan, expr: ExprId) -> Option<String> {
    let ExprKind::Gather { source, .. } = plan.pre_density.exprs.get(expr)?.kind else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = plan.pre_density.exprs.get(source)?.kind
    else {
        return None;
    };
    plan.pre_density
        .data_vars
        .iter()
        .find(|v| v.id == vid)
        .map(|v| v.name.clone())
}

/// Deterministic, zero-dependency PRNG + Box-Muller for exact conditional reconstruction.
struct SplitMix64 {
    state: u64,
    spare: Option<f64>,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_open01(&mut self) -> f64 {
        // Uniform in (0, 1) using top 53 bits, strictly avoiding 0.0 for log(u)
        #[allow(clippy::cast_precision_loss)]
        let u = ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
        u
    }

    fn next_standard_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}
