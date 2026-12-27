//! Data-load sufficient statistics, fast reduced-space evaluator (`Posterior`/`Evaluator`),
//! and exact Gaussian conditional reconstruction kernel `K(q, seed)` for Gate 2.

use crate::plan::{CompiledPlan, resolve_dim_len};
use numenomics_cert::ObsIndexSpec;
use numenomics_model::{
    Atom, BijectorKind, DistFamily, Draw, Evaluator, ExprId, ExprKind, FactorKind, Facts,
    FaultKind, Layout, Literal, Outcome, Posterior, SourceSpan, Support, VarId, VarLayout,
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

    /// Binds integer data values (e.g., binary `0`/`1` or count observations).
    #[must_use]
    pub fn with_ints(mut self, name: impl Into<String>, vals: Vec<i64>) -> Self {
        self.ints.insert(name.into(), vals);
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

/// Surviving prior factor on reduced state variables (scalar, broadcast, or vector).
#[derive(Debug, Clone)]
enum PriorKind {
    /// Scalar distribution applied elementwise over `[c_offset .. c_offset + c_len]`.
    Elementwise(Vec<ScalarParamRef>),
    /// `dirichlet(alpha)` on a `Simplex(K)` variable.
    Dirichlet(Vec<f64>),
    /// `lkj_corr_chol(eta)` kernel on a `CholCorr(K)` variable.
    LkjCorrChol { dim: usize, eta: f64 },
}

#[derive(Debug, Clone)]
struct PriorFactor {
    c_offset: usize,
    c_len: usize,
    family: DistFamily,
    kind: PriorKind,
    span: SourceSpan,
}

/// Typed Pass 6 bijector transform for a surviving state variable.
#[derive(Debug, Clone, Copy)]
enum VarBijector {
    Identity,
    LowerExp(f64),
    UpperNegExp(f64),
    IntervalLogit(f64, f64),
    OrderedExp { dim: usize },
    Simplex { dim: usize },
    ZeroSum { dim: usize },
    CholCorr { dim: usize },
}

impl VarBijector {
    const fn unconstrained_len(self, constrained_len: usize) -> usize {
        match self {
            Self::Identity | Self::OrderedExp { .. } => constrained_len,
            Self::LowerExp(_) | Self::UpperNegExp(_) | Self::IntervalLogit(_, _) => 1,
            Self::Simplex { dim } | Self::ZeroSum { dim } => dim.saturating_sub(1),
            Self::CholCorr { dim } => dim * dim.saturating_sub(1) / 2,
        }
    }

    fn forward(self, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
        match self {
            Self::Identity => {
                x_out.copy_from_slice(u);
                Ok(0.0)
            }
            Self::LowerExp(lo) => {
                x_out[0] = lo + u[0].exp();
                Ok(u[0])
            }
            Self::UpperNegExp(hi) => {
                x_out[0] = hi - u[0].exp();
                Ok(u[0])
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                if width <= 0.0 || !width.is_finite() {
                    return Err("interval bijector requires hi > lo".into());
                }
                let val = u[0];
                x_out[0] = lo + width * sigmoid(val);
                Ok(width.ln() - softplus(-val) - softplus(val))
            }
            Self::OrderedExp { dim } => ordered_forward(dim, u, x_out),
            Self::Simplex { dim } => simplex_forward(dim, u, x_out),
            Self::ZeroSum { dim } => {
                zero_sum_forward(dim, u, x_out);
                Ok(0.0)
            }
            Self::CholCorr { dim } => chol_corr_forward(dim, u, x_out),
        }
    }

    fn inverse(self, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
        match self {
            Self::Identity => {
                u_out.copy_from_slice(x);
                Ok(())
            }
            Self::LowerExp(lo) => {
                let diff = x[0] - lo;
                if diff <= 0.0 || !diff.is_finite() {
                    return Err(format!("LowerExp inverse: value {} <= {lo}", x[0]));
                }
                u_out[0] = diff.ln();
                Ok(())
            }
            Self::UpperNegExp(hi) => {
                let diff = hi - x[0];
                if diff <= 0.0 || !diff.is_finite() {
                    return Err(format!("UpperNegExp inverse: value {} >= {hi}", x[0]));
                }
                u_out[0] = diff.ln();
                Ok(())
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                if width <= 0.0 || x[0] <= lo || x[0] >= hi || !x[0].is_finite() {
                    return Err(format!(
                        "IntervalLogit inverse: value {} outside ({lo}, {hi})",
                        x[0]
                    ));
                }
                let prob = (x[0] - lo) / width;
                u_out[0] = (prob / (1.0 - prob)).ln();
                Ok(())
            }
            Self::OrderedExp { dim } => ordered_inverse(dim, x, u_out),
            Self::Simplex { dim } => simplex_inverse(dim, x, u_out),
            Self::ZeroSum { dim } => zero_sum_inverse(dim, x, u_out),
            Self::CholCorr { dim } => chol_corr_inverse(dim, x, u_out),
        }
    }

    fn vjp(self, u: &[f64], x: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        match self {
            Self::Identity => {
                grad_u_out.copy_from_slice(grad_x);
            }
            Self::LowerExp(_) => {
                grad_u_out[0] = grad_x[0] * u[0].exp() + 1.0;
            }
            Self::UpperNegExp(_) => {
                grad_u_out[0] = -grad_x[0] * u[0].exp() + 1.0;
            }
            Self::IntervalLogit(lo, hi) => {
                let sig = sigmoid(u[0]);
                let width = hi - lo;
                grad_u_out[0] = grad_x[0] * width * sig * (1.0 - sig) + (1.0 - 2.0 * sig);
            }
            Self::OrderedExp { dim } => ordered_vjp(dim, u, grad_x, grad_u_out),
            Self::Simplex { dim } => simplex_vjp(dim, u, grad_x, grad_u_out),
            Self::ZeroSum { dim } => zero_sum_transpose(dim, grad_x, grad_u_out),
            Self::CholCorr { dim } => chol_corr_vjp(dim, u, x, grad_x, grad_u_out),
        }
    }
}

/// Mapping between unconstrained sampling coordinates `q` and constrained state `theta`.
#[derive(Debug, Clone)]
struct VarStorage {
    name: String,
    c_offset: usize,
    c_len: usize,
    u_offset: usize,
    u_len: usize,
    bijector: VarBijector,
}

/// Pass 5 non-centered hierarchical Gaussian block (`theta[g] = loc + scale * z[g]`).
#[derive(Debug, Clone)]
struct NonCenterBlock {
    centered_name: String,
    z_offset: usize,
    group_count: usize,
    loc: ScalarParamRef,
    scale: ScalarParamRef,
}

/// Observation likelihood term referencing a non-centered latent vector `theta`.
#[derive(Debug, Clone)]
struct NonCenterObsFactor {
    block_idx: usize,
    family: DistFamily,
    /// Per-observation group index into `block_idx`'s plate.
    group_idx: Vec<usize>,
    /// Per-observation response value (`f64`).
    y: Vec<f64>,
    /// Optional scalar observation sd (used for `DistFamily::Normal`).
    obs_sd: Option<ScalarParamRef>,
    /// Optional per-group known observation sd (used for `DistFamily::Normal` with data `se[g]`).
    known_se_g: Option<Vec<f64>>,
    span: SourceSpan,
}

/// Data-bound reduced posterior produced by Gate 2 (`10,003 → 3 → 10,003`)
/// and Gate 4 Pass 5 automatic non-centering.
///
/// Implements [`Posterior`], evaluating the exact reduced marginal log-density
/// (or non-centered joint log-density) and exact analytic gradient, and
/// reconstructing all eliminated or non-centered coordinates via `K(q, seed)`.
#[derive(Debug, Clone)]
pub struct ReducedPosterior {
    plan: CompiledPlan,
    layout: Layout,
    constrained_dim: usize,
    facts: Facts,
    storage: Vec<VarStorage>,
    priors: Vec<PriorFactor>,
    blocks: Vec<BlockSuffStats>,
    nc_blocks: Vec<NonCenterBlock>,
    nc_obs: Vec<NonCenterObsFactor>,
}

impl ReducedPosterior {
    /// Binds concrete data to `plan`, computing Pass 2 sufficient statistics once
    /// and validating all `IndexMap` bounds at data load (RFC §8 Rule 4).
    ///
    /// # Errors
    /// Returns an error string if required data bindings are missing, shapes mismatch,
    /// any bijector/support is unsupported, or any `IndexMap` entry is out of bounds.
    #[allow(clippy::too_many_lines)]
    pub fn bind(plan: CompiledPlan, data: &BoundData) -> Result<Self, String> {
        let mut vars = Vec::new();
        let mut storage = Vec::new();
        let mut var_c_offset_map: BTreeMap<VarId, usize> = BTreeMap::new();
        let mut var_storage_map: BTreeMap<VarId, usize> = BTreeMap::new();
        let mut c_offset = 0usize;
        let mut u_offset = 0usize;

        let nc_z_ids: Vec<VarId> = plan
            .non_centerings
            .iter()
            .map(|nc| nc.non_centered_var)
            .collect();
        let nc_std_prior_ids: Vec<numenomics_model::FactorId> = plan
            .non_centerings
            .iter()
            .map(|nc| nc.std_prior_factor_id)
            .collect();

        let unconstrained = plan.optimize >= 6;
        let bijector_map: BTreeMap<VarId, &BijectorKind> = plan
            .bijectors
            .iter()
            .map(|bt| (bt.var, &bt.bijector))
            .collect();

        for v in &plan.post_constrained.state_vars {
            let shape: Vec<usize> =
                v.ty.dims
                    .iter()
                    .map(|&d| resolve_dim_len(&plan.model, d, &data.dim_sizes))
                    .collect();
            let c_len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));

            let bijector = if !unconstrained || nc_z_ids.contains(&v.id) {
                if c_len != 1 && !nc_z_ids.contains(&v.id) {
                    return Err(format!(
                        "ReducedPosterior does not support unconstrained vector parameter `{}` (len {c_len}) without a Pass 6 bijector",
                        v.name
                    ));
                }
                VarBijector::Identity
            } else if let Some(&bij_kind) = bijector_map.get(&v.id) {
                resolve_var_bijector(&plan, data, &v.name, c_len, bij_kind)?
            } else if matches!(v.ty.support, Support::Real | Support::Finite(_)) {
                if c_len != 1 {
                    return Err(format!(
                        "ReducedPosterior currently supports scalar surviving params, Pass 5 non-centered vectors, or Pass 6 vector bijectors; `{}` has len {c_len}",
                        v.name
                    ));
                }
                VarBijector::Identity
            } else {
                return Err(format!(
                    "ReducedPosterior does not yet support bijector for `{}` ({:?})",
                    v.name, v.ty.support
                ));
            };

            let u_len = bijector.unconstrained_len(c_len);
            var_c_offset_map.insert(v.id, c_offset);
            var_storage_map.insert(v.id, storage.len());
            storage.push(VarStorage {
                name: v.name.clone(),
                c_offset,
                c_len,
                u_offset,
                u_len,
                bijector,
            });
            vars.push(VarLayout {
                name: v.name.clone(),
                dims: v.ty.dims.clone(),
                shape,
                offset: u_offset,
                len: u_len,
            });
            c_offset += c_len;
            u_offset += u_len;
        }

        let constrained_dim = c_offset;
        let layout = Layout {
            vars,
            total_dim: u_offset,
            unconstrained,
        };

        // Build Pass 5 non-centered block descriptors
        let mut nc_blocks = Vec::with_capacity(plan.non_centerings.len());
        let mut nc_centered_to_idx: BTreeMap<VarId, usize> = BTreeMap::new();
        for (b_idx, nc) in plan.non_centerings.iter().enumerate() {
            let group_count = resolve_dim_len(&plan.model, nc.plate_dim, &data.dim_sizes);
            let z_offset = var_c_offset_map[&nc.non_centered_var];
            let loc = resolve_scalar_expr(&plan, nc.loc, &var_c_offset_map)?;
            let scale = resolve_scalar_expr(&plan, nc.scale, &var_c_offset_map)?;
            nc_centered_to_idx.insert(nc.centered_var, b_idx);
            nc_blocks.push(NonCenterBlock {
                centered_name: nc.centered_name.clone(),
                z_offset,
                group_count,
                loc,
                scale,
            });
        }

        // Resolve surviving priors and non-centered observation likelihoods
        let mut priors = Vec::new();
        let mut nc_obs = Vec::new();
        for f in &plan.post_constrained.factors {
            if nc_std_prior_ids.contains(&f.id) {
                continue;
            }
            if let FactorKind::Dist {
                family,
                value,
                args,
                role,
            } = &f.kind
            {
                if *role == numenomics_model::FactorRole::Observed {
                    if let Some(obs_factor) = bind_nc_obs_factor(
                        &plan,
                        f,
                        *family,
                        *value,
                        args,
                        &nc_centered_to_idx,
                        &var_c_offset_map,
                        data,
                    )? {
                        nc_obs.push(obs_factor);
                        continue;
                    }
                    return Err(format!(
                        "unsupported surviving Observed Dist factor {:?}",
                        f.id
                    ));
                }
                let vid = extract_var_ref(&plan, *value)
                    .or_else(|| {
                        if f.plates.len() == 1 {
                            extract_plate_gather_var(&plan, *value, f.plates[0])
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| {
                        format!("unsupported non-var surviving Dist factor {:?}", f.id)
                    })?;
                let Some(&st_idx) = var_storage_map.get(&vid) else {
                    return Err(format!(
                        "surviving factor references unknown state var {vid:?}"
                    ));
                };
                let st = &storage[st_idx];
                let kind = match *family {
                    DistFamily::Dirichlet => {
                        if args.len() != 1 {
                            return Err(format!(
                                "dirichlet factor {:?} expects 1 arg, got {}",
                                f.id,
                                args.len()
                            ));
                        }
                        let alpha = resolve_dirichlet_alpha(&plan, args[0], st.c_len)?;
                        PriorKind::Dirichlet(alpha)
                    }
                    DistFamily::LkjCorrChol => {
                        if args.len() != 1 {
                            return Err(format!(
                                "lkj_corr_chol factor {:?} expects 1 arg, got {}",
                                f.id,
                                args.len()
                            ));
                        }
                        let VarBijector::CholCorr { dim } = st.bijector else {
                            return Err(format!(
                                "lkj_corr_chol factor {:?} requires CholCorr variable",
                                f.id
                            ));
                        };
                        let eta = const_f64(&plan, args[0])?;
                        if eta <= 0.0 || !eta.is_finite() {
                            return Err(format!(
                                "lkj_corr_chol concentration eta must be > 0, got {eta}"
                            ));
                        }
                        PriorKind::LkjCorrChol { dim, eta }
                    }
                    _ => {
                        let mut resolved_args = Vec::with_capacity(args.len());
                        for &aid in args {
                            resolved_args.push(resolve_scalar_expr(&plan, aid, &var_c_offset_map)?);
                        }
                        PriorKind::Elementwise(resolved_args)
                    }
                };
                priors.push(PriorFactor {
                    c_offset: st.c_offset,
                    c_len: st.c_len,
                    family: *family,
                    kind,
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

            let prior_mean = resolve_scalar_expr(&plan, elim.prior_mean, &var_c_offset_map)?;
            let prior_sd = resolve_scalar_expr(&plan, elim.prior_sd, &var_c_offset_map)?;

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
                    (
                        resolve_scalar_expr(&plan, elim.obs_sd, &var_c_offset_map)?,
                        None,
                    )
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
            constrained_dim,
            facts,
            storage,
            priors,
            blocks,
            nc_blocks,
            nc_obs,
        })
    }

    /// Returns the total dimension in constrained parameter space.
    #[must_use]
    pub const fn constrained_dim(&self) -> usize {
        self.constrained_dim
    }

    /// Transforms an unconstrained coordinate vector `q` into `(constrained_theta, log_abs_det_jacobian)`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length or contains non-finite values.
    pub fn forward_transform(&self, q: &[f64]) -> Result<(Vec<f64>, f64), String> {
        self.unconstrain_to_constrained(q)
    }

    /// Transforms a constrained parameter vector `theta` back into unconstrained coordinates `q`.
    ///
    /// # Errors
    /// Returns an error string if `theta` has the wrong length or lies outside support.
    pub fn inverse_transform(&self, theta: &[f64]) -> Result<Vec<f64>, String> {
        if theta.len() != self.constrained_dim {
            return Err(format!(
                "expected theta of len {}, got {}",
                self.constrained_dim,
                theta.len()
            ));
        }
        let mut q = vec![0.0_f64; self.layout.total_dim];
        for st in &self.storage {
            let x_slice = &theta[st.c_offset..st.c_offset + st.c_len];
            let u_slice = &mut q[st.u_offset..st.u_offset + st.u_len];
            st.bijector.inverse(x_slice, u_slice)?;
        }
        Ok(q)
    }

    /// Computes the Pass 5 non-centering Jacobian term `∑ G_k * ln(scale_k)` at `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length or any scale is non-positive.
    pub fn non_center_jacobian(&self, q: &[f64]) -> Result<f64, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let mut jac = 0.0;
        for blk in &self.nc_blocks {
            let scale = blk.scale.eval(&theta);
            if scale <= 0.0 || !scale.is_finite() {
                return Err("non-centered scale must be strictly positive".into());
            }
            #[allow(clippy::cast_precision_loss)]
            let g_f = blk.group_count as f64;
            jac += g_f * scale.ln();
        }
        Ok(jac)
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
        for &qi in q {
            if !qi.is_finite() {
                return Err("non-finite coordinate in q".into());
            }
        }
        let mut theta = vec![0.0; self.constrained_dim];
        let mut log_jac = 0.0;
        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &mut theta[st.c_offset..st.c_offset + st.c_len];
            log_jac += st.bijector.forward(u_slice, x_slice)?;
        }
        Ok((theta, log_jac))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_value_grad_impl(&self, q: &[f64], g_out: &mut [f64]) -> Outcome {
        let u_dim = self.layout.total_dim;
        let c_dim = self.constrained_dim;
        if q.len() != u_dim || g_out.len() != u_dim {
            return Outcome::Fault {
                site: self.plan.model.span,
                kind: FaultKind::DimensionMismatch,
                message: format!("expected len {u_dim}, got ({}, {})", q.len(), g_out.len()),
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

        let mut theta = vec![0.0; c_dim];
        let mut logp = 0.0;

        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &mut theta[st.c_offset..st.c_offset + st.c_len];
            match st.bijector.forward(u_slice, x_slice) {
                Ok(jac) => logp += jac,
                Err(msg) => {
                    return Outcome::Fault {
                        site: self.plan.model.span,
                        kind: FaultKind::DomainError,
                        message: msg,
                    };
                }
            }
        }

        let mut g_theta = vec![0.0; c_dim];

        // 1. Surviving priors (scalar, elementwise broadcast, Dirichlet, LKJ Cholesky)
        for pr in &self.priors {
            match &pr.kind {
                PriorKind::Elementwise(args) => {
                    for k in 0..pr.c_len {
                        let c_idx = pr.c_offset + k;
                        let x = theta[c_idx];
                        match scalar_prior_val_grad(pr.family, x, args, &theta, pr.span) {
                            Ok((lp, dx)) => {
                                logp += lp;
                                g_theta[c_idx] += dx;
                            }
                            Err(outcome) => return outcome,
                        }
                    }
                }
                PriorKind::Dirichlet(alpha) => {
                    let x_slice = &theta[pr.c_offset..pr.c_offset + pr.c_len];
                    let sum_alpha: f64 = alpha.iter().sum();
                    let mut sum_x = 0.0;
                    for (&xi, &ai) in x_slice.iter().zip(alpha) {
                        if xi <= 0.0 || ai <= 0.0 {
                            return Outcome::OutsideSupport;
                        }
                        sum_x += xi;
                    }
                    if (sum_x - 1.0).abs() > 1e-6 {
                        return Outcome::OutsideSupport;
                    }
                    logp += lgamma_simple(sum_alpha);
                    for (k, (&xi, &ai)) in x_slice.iter().zip(alpha).enumerate() {
                        logp += (ai - 1.0) * xi.ln() - lgamma_simple(ai);
                        g_theta[pr.c_offset + k] += (ai - 1.0) / xi;
                    }
                }
                PriorKind::LkjCorrChol { dim, eta } => {
                    // LKJ Cholesky log-density kernel (exact up to additive constant in K, eta).
                    for row in 1..*dim {
                        let diag_idx = pr.c_offset + row * *dim + row;
                        let diag = theta[diag_idx];
                        if diag <= 0.0 {
                            return Outcome::OutsideSupport;
                        }
                        #[allow(clippy::cast_precision_loss)]
                        let exponent = ((*dim - 1 - row) as f64) + 2.0 * *eta - 2.0;
                        logp += exponent * diag.ln();
                        g_theta[diag_idx] += exponent / diag;
                    }
                }
            }
        }

        // 2. Pass 5 non-centered standard-normal priors: z[g] ~ normal(0, 1)
        let half_ln_2pi = 0.5 * (2.0 * PI).ln();
        for blk in &self.nc_blocks {
            for g in 0..blk.group_count {
                let zg = theta[blk.z_offset + g];
                logp += -half_ln_2pi - 0.5 * zg * zg;
                g_theta[blk.z_offset + g] -= zg;
            }
        }

        // 2b. Surviving observed likelihoods referencing non-centered latents
        for obs in &self.nc_obs {
            let blk = &self.nc_blocks[obs.block_idx];
            let loc = blk.loc.eval(&theta);
            let scale = blk.scale.eval(&theta);
            if scale <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let mut d_loc = 0.0;
            let mut d_scale = 0.0;
            let mut d_sigma = 0.0;
            match obs.family {
                DistFamily::BernoulliLogit => {
                    for (&g, &yi) in obs.group_idx.iter().zip(&obs.y) {
                        let zg = theta[blk.z_offset + g];
                        let eta = loc + scale * zg;
                        logp += yi * (-softplus(-eta)) + (1.0 - yi) * (-softplus(eta));
                        let d_eta = yi - sigmoid(eta);
                        d_loc += d_eta;
                        d_scale += d_eta * zg;
                        g_theta[blk.z_offset + g] += d_eta * scale;
                    }
                }
                DistFamily::PoissonLog => {
                    for (&g, &yi) in obs.group_idx.iter().zip(&obs.y) {
                        let zg = theta[blk.z_offset + g];
                        let eta = loc + scale * zg;
                        let lam = eta.exp();
                        logp += yi * eta - lam - lgamma_simple(yi + 1.0);
                        let d_eta = yi - lam;
                        d_loc += d_eta;
                        d_scale += d_eta * zg;
                        g_theta[blk.z_offset + g] += d_eta * scale;
                    }
                }
                DistFamily::Normal => {
                    for (i, (&g, &yi)) in obs.group_idx.iter().zip(&obs.y).enumerate() {
                        let sd = if let Some(se_g) = &obs.known_se_g {
                            se_g[g]
                        } else if let Some(sr) = obs.obs_sd {
                            let s = sr.eval(&theta);
                            if s <= 0.0 {
                                return Outcome::OutsideSupport;
                            }
                            s
                        } else {
                            return Outcome::Fault {
                                site: obs.span,
                                kind: FaultKind::MissingBinding,
                                message: "missing observation scale for non-centered Normal".into(),
                            };
                        };
                        let zg = theta[blk.z_offset + g];
                        let eta = loc + scale * zg;
                        let diff = yi - eta;
                        let inv_sd2 = 1.0 / (sd * sd);
                        logp += -half_ln_2pi - sd.ln() - 0.5 * diff * diff * inv_sd2;
                        let d_eta = diff * inv_sd2;
                        d_loc += d_eta;
                        d_scale += d_eta * zg;
                        g_theta[blk.z_offset + g] += d_eta * scale;
                        if obs.known_se_g.is_none() && i < obs.y.len() {
                            d_sigma += (diff * diff * inv_sd2 - 1.0) / sd;
                        }
                    }
                    if let Some(sr) = obs.obs_sd {
                        sr.add_grad(d_sigma, &mut g_theta);
                    }
                }
                other => {
                    return Outcome::Fault {
                        site: obs.span,
                        kind: FaultKind::UnsupportedOperation,
                        message: format!(
                            "unsupported non-centered observation family `{}`",
                            other.as_str()
                        ),
                    };
                }
            }
            blk.loc.add_grad(d_loc, &mut g_theta);
            blk.scale.add_grad(d_scale, &mut g_theta);
        }

        // 3. Eliminated BlockDiag LogQuad marginal log-density + exact analytic gradient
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

        // Reverse-mode pullback from constrained theta to unconstrained q + Jacobian grad
        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &theta[st.c_offset..st.c_offset + st.c_len];
            let grad_x = &g_theta[st.c_offset..st.c_offset + st.c_len];
            let grad_u = &mut g_out[st.u_offset..st.u_offset + st.u_len];
            st.bijector.vjp(u_slice, x_slice, grad_x, grad_u);
        }
        for (i, &gi) in g_out.iter().enumerate() {
            if !gi.is_finite() {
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
        for st in &self.storage {
            draw.values.insert(
                st.name.clone(),
                theta[st.c_offset..st.c_offset + st.c_len].to_vec(),
            );
        }

        // 1b. Exact deterministic reconstruction for Pass 5 non-centered blocks:
        //     theta[g] = loc + scale * z[g]
        for blk in &self.nc_blocks {
            let loc = blk.loc.eval(&theta);
            let scale = blk.scale.eval(&theta);
            let mut vals = Vec::with_capacity(blk.group_count);
            for g in 0..blk.group_count {
                vals.push(loc + scale * theta[blk.z_offset + g]);
            }
            draw.values.insert(blk.centered_name.clone(), vals);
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
        DistFamily::Cauchy => {
            let loc = args[0].eval(theta);
            let scale = args[1].eval(theta);
            if scale <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let diff = x - loc;
            let z = diff / scale;
            let lp = -PI.ln() - scale.ln() - (z * z).ln_1p();
            let dx = -2.0 * diff / (scale * scale + diff * diff);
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
        DistFamily::HalfStudentT
        | DistFamily::Beta
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::LogNormal
        | DistFamily::Uniform => scalar_prior_ext_val_grad(family, x, args, theta),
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

fn scalar_prior_ext_val_grad(
    family: DistFamily,
    x: f64,
    args: &[ScalarParamRef],
    theta: &[f64],
) -> Result<(f64, f64), Outcome> {
    match family {
        DistFamily::HalfStudentT => {
            let nu = args[0].eval(theta);
            let sigma = args[1].eval(theta);
            if x <= 0.0 || nu <= 0.0 || sigma <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let z = x / sigma;
            let half_p1 = f64::midpoint(nu, 1.0);
            let lp = LN_2 + lgamma_simple(half_p1)
                - lgamma_simple(0.5 * nu)
                - 0.5 * (nu * PI).ln()
                - sigma.ln()
                - half_p1 * (z * z / nu).ln_1p();
            let dx = -(nu + 1.0) * x / (nu * sigma * sigma + x * x);
            Ok((lp, dx))
        }
        DistFamily::Beta => {
            let alpha = args[0].eval(theta);
            let beta = args[1].eval(theta);
            if x <= 0.0 || x >= 1.0 || alpha <= 0.0 || beta <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let lp = lgamma_simple(alpha + beta) - lgamma_simple(alpha) - lgamma_simple(beta)
                + (alpha - 1.0) * x.ln()
                + (beta - 1.0) * (-x).ln_1p();
            let dx = (alpha - 1.0) / x - (beta - 1.0) / (1.0 - x);
            Ok((lp, dx))
        }
        DistFamily::Gamma => {
            let alpha = args[0].eval(theta);
            let beta = args[1].eval(theta);
            if x <= 0.0 || alpha <= 0.0 || beta <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let lp = alpha * beta.ln() - lgamma_simple(alpha) + (alpha - 1.0) * x.ln() - beta * x;
            let dx = (alpha - 1.0) / x - beta;
            Ok((lp, dx))
        }
        DistFamily::InvGamma => {
            let alpha = args[0].eval(theta);
            let beta = args[1].eval(theta);
            if x <= 0.0 || alpha <= 0.0 || beta <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let lp = alpha * beta.ln() - lgamma_simple(alpha) - (alpha + 1.0) * x.ln() - beta / x;
            let dx = -(alpha + 1.0) / x + beta / (x * x);
            Ok((lp, dx))
        }
        DistFamily::LogNormal => {
            let mu = args[0].eval(theta);
            let sigma = args[1].eval(theta);
            if x <= 0.0 || sigma <= 0.0 {
                return Err(Outcome::OutsideSupport);
            }
            let lx = x.ln();
            let z = (lx - mu) / sigma;
            let lp = -lx - 0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z;
            let dx = -(1.0 + (lx - mu) / (sigma * sigma)) / x;
            Ok((lp, dx))
        }
        DistFamily::Uniform => {
            let lo = args[0].eval(theta);
            let hi = args[1].eval(theta);
            if hi <= lo || x < lo || x > hi {
                return Err(Outcome::OutsideSupport);
            }
            Ok((-(hi - lo).ln(), 0.0))
        }
        _ => unreachable!(),
    }
}

fn resolve_var_bijector(
    plan: &CompiledPlan,
    data: &BoundData,
    var_name: &str,
    c_len: usize,
    bij_kind: &BijectorKind,
) -> Result<VarBijector, String> {
    match bij_kind {
        BijectorKind::Identity => Ok(VarBijector::Identity),
        BijectorKind::LowerExp { lower } => {
            if c_len != 1 {
                return Err(format!("LowerExp requires scalar var `{var_name}`"));
            }
            Ok(VarBijector::LowerExp(const_f64(plan, *lower)?))
        }
        BijectorKind::UpperNegExp { upper } => {
            if c_len != 1 {
                return Err(format!("UpperNegExp requires scalar var `{var_name}`"));
            }
            Ok(VarBijector::UpperNegExp(const_f64(plan, *upper)?))
        }
        BijectorKind::IntervalLogit { lower, upper } => {
            if c_len != 1 {
                return Err(format!("IntervalLogit requires scalar var `{var_name}`"));
            }
            Ok(VarBijector::IntervalLogit(
                const_f64(plan, *lower)?,
                const_f64(plan, *upper)?,
            ))
        }
        BijectorKind::OrderedExp { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if c_len != dim_len {
                return Err(format!(
                    "OrderedExp `{var_name}` constrained len {c_len} != dim len {dim_len}"
                ));
            }
            Ok(VarBijector::OrderedExp { dim: dim_len })
        }
        BijectorKind::Simplex { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if dim_len == 0 || c_len != dim_len {
                return Err(format!(
                    "Simplex `{var_name}` constrained len {c_len} != dim len {dim_len} (must be >= 1)"
                ));
            }
            Ok(VarBijector::Simplex { dim: dim_len })
        }
        BijectorKind::ZeroSum { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if dim_len == 0 || c_len != dim_len {
                return Err(format!(
                    "ZeroSum `{var_name}` constrained len {c_len} != dim len {dim_len} (must be >= 1)"
                ));
            }
            Ok(VarBijector::ZeroSum { dim: dim_len })
        }
        BijectorKind::CholCorr { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if dim_len == 0 || c_len != dim_len * dim_len {
                return Err(format!(
                    "CholCorr `{var_name}` constrained len {c_len} != {dim_len}*{dim_len}"
                ));
            }
            Ok(VarBijector::CholCorr { dim: dim_len })
        }
        other => Err(format!(
            "ReducedPosterior does not yet support bijector {other:?} for `{var_name}`"
        )),
    }
}

fn resolve_dirichlet_alpha(
    plan: &CompiledPlan,
    expr: ExprId,
    expected_len: usize,
) -> Result<Vec<f64>, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Real(val),
                }
                | Atom::Const(Literal::Real(val)),
            ..
        }) => Ok(vec![*val; expected_len]),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Int(val),
                }
                | Atom::Const(Literal::Int(val)),
            ..
        }) => Ok(vec![*val as f64; expected_len]),
        _ => Err(format!(
            "unsupported dirichlet concentration expression at {expr:?}"
        )),
    }
}

// ============================================================================
// Pass 6 Multi-Dimensional Bijectors (forward, inverse, log|det J|, exact VJP)
// ============================================================================

fn ordered_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Ok(0.0);
    }
    x_out[0] = u[0];
    let mut log_jac = 0.0;
    for idx in 1..dim {
        x_out[idx] = x_out[idx - 1] + u[idx].exp();
        log_jac += u[idx];
    }
    if x_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("OrderedExp forward overflowed".into());
    }
    Ok(log_jac)
}

fn ordered_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if !x[0].is_finite() {
        return Err("OrderedExp inverse: non-finite element".into());
    }
    u_out[0] = x[0];
    for idx in 1..dim {
        let diff = x[idx] - x[idx - 1];
        if diff <= 0.0 || !diff.is_finite() {
            return Err(format!(
                "OrderedExp inverse: vector not strictly increasing at index {idx}"
            ));
        }
        u_out[idx] = diff.ln();
    }
    Ok(())
}

fn ordered_vjp(dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut suffix = 0.0;
    for idx in (1..dim).rev() {
        suffix += grad_x[idx];
        grad_u_out[idx] = suffix * u[idx].exp() + 1.0;
    }
    suffix += grad_x[0];
    grad_u_out[0] = suffix;
}

fn simplex_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("Simplex requires dim >= 1".into());
    }
    if dim == 1 {
        x_out[0] = 1.0;
        return Ok(0.0);
    }
    let k_minus_1 = dim - 1;
    let mut rem = 1.0;
    let mut log_rem = 0.0;
    let mut log_jac = 0.0;
    for idx in 0..k_minus_1 {
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        let shifted = u[idx] - shift;
        let stick = sigmoid(shifted);
        x_out[idx] = rem * stick;
        log_jac += log_rem - softplus(-shifted) - softplus(shifted);
        log_rem -= softplus(shifted);
        rem *= 1.0 - stick;
    }
    x_out[k_minus_1] = rem;
    if x_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("Simplex forward produced non-finite value".into());
    }
    Ok(log_jac)
}

fn simplex_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("Simplex requires dim >= 1".into());
    }
    let mut sum = 0.0;
    for &xi in x {
        if xi <= 0.0 || !xi.is_finite() {
            return Err("Simplex inverse: entries must be strictly positive and finite".into());
        }
        sum += xi;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(format!("Simplex inverse: sum={sum} != 1.0"));
    }
    let k_minus_1 = dim - 1;
    let mut rem = 1.0;
    for idx in 0..k_minus_1 {
        let stick = x[idx] / rem;
        if stick <= 0.0 || stick >= 1.0 || !stick.is_finite() {
            return Err(format!(
                "Simplex inverse: invalid stick proportion {stick} at index {idx}"
            ));
        }
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        u_out[idx] = (stick / (1.0 - stick)).ln() + shift;
        rem *= 1.0 - stick;
    }
    Ok(())
}

fn simplex_vjp(dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim <= 1 {
        return;
    }
    let k_minus_1 = dim - 1;
    let mut rems = Vec::with_capacity(k_minus_1);
    let mut sticks = Vec::with_capacity(k_minus_1);
    let mut rem = 1.0;
    for (idx, &u_val) in u.iter().enumerate().take(k_minus_1) {
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        let stick = sigmoid(u_val - shift);
        rems.push(rem);
        sticks.push(stick);
        rem *= 1.0 - stick;
    }
    let mut grad_rem = grad_x[k_minus_1];
    let mut grad_log_rem = 0.0;
    for idx in (0..k_minus_1).rev() {
        let stick = sticks[idx];
        let rem_k = rems[idx];
        let gx = grad_x[idx];
        let grad_stick = rem_k * (gx - grad_rem);
        grad_u_out[idx] =
            grad_stick * stick * (1.0 - stick) + (1.0 - 2.0 * stick) - grad_log_rem * stick;
        grad_rem = grad_rem * (1.0 - stick) + gx * stick;
        grad_log_rem += 1.0;
    }
}

fn zero_sum_forward(dim: usize, u: &[f64], x_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut suffix = 0.0;
    for idx in (0..dim.saturating_sub(1)).rev() {
        #[allow(clippy::cast_precision_loss)]
        let mult = (idx + 1) as f64;
        let scaled = u[idx] / (mult * (mult + 1.0)).sqrt();
        x_out[idx + 1] = suffix - mult * scaled;
        suffix += scaled;
    }
    x_out[0] = suffix;
}

fn zero_sum_transpose(dim: usize, vec_x: &[f64], out_u: &mut [f64]) {
    if dim <= 1 {
        return;
    }
    let mut prefix = 0.0;
    for idx in 0..(dim - 1) {
        prefix += vec_x[idx];
        #[allow(clippy::cast_precision_loss)]
        let mult = (idx + 1) as f64;
        out_u[idx] = (prefix - mult * vec_x[idx + 1]) / (mult * (mult + 1.0)).sqrt();
    }
}

fn zero_sum_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("ZeroSum inverse: non-finite entry".into());
    }
    let sum: f64 = x.iter().sum();
    if sum.abs() > 1e-6 {
        return Err(format!("ZeroSum inverse: sum={sum} != 0.0"));
    }
    zero_sum_transpose(dim, x, u_out);
    Ok(())
}

fn log1m_tanh_sq(u: f64) -> f64 {
    let abs_u = u.abs();
    2.0 * (LN_2 - abs_u - (-2.0 * abs_u).exp().ln_1p())
}

fn chol_corr_forward(dim: usize, u: &[f64], mat_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("CholCorr requires dim >= 1".into());
    }
    mat_out.fill(0.0);
    mat_out[0] = 1.0;
    let mut u_idx = 0usize;
    let mut log_jac = 0.0;
    for row in 1..dim {
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let u_val = u[u_idx];
            let z_val = u_val.tanh();
            mat_out[row * dim + col] = z_val * rem_sq.sqrt();
            #[allow(clippy::cast_precision_loss)]
            let coeff = 1.0 + 0.5 * ((row - 1 - col) as f64);
            log_jac += coeff * log1m_tanh_sq(u_val);
            rem_sq *= 1.0 - z_val * z_val;
            u_idx += 1;
        }
        mat_out[row * dim + row] = rem_sq.sqrt();
    }
    if mat_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("CholCorr forward produced non-finite value".into());
    }
    Ok(log_jac)
}

fn chol_corr_inverse(dim: usize, mat: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("CholCorr requires dim >= 1".into());
    }
    if (mat[0] - 1.0).abs() > 1e-6 {
        return Err(format!("CholCorr inverse: L[0,0]={} != 1.0", mat[0]));
    }
    for (col, &entry) in mat.iter().enumerate().take(dim).skip(1) {
        if entry.abs() > 1e-6 {
            return Err(format!(
                "CholCorr inverse: non-zero upper-triangular entry at (0, {col})"
            ));
        }
    }
    let mut u_idx = 0usize;
    for row in 1..dim {
        if mat[row * dim + row] <= 0.0 || !mat[row * dim + row].is_finite() {
            return Err(format!(
                "CholCorr inverse: non-positive diagonal at row {row}"
            ));
        }
        for col in (row + 1)..dim {
            if mat[row * dim + col].abs() > 1e-6 {
                return Err(format!(
                    "CholCorr inverse: non-zero upper-triangular entry at ({row}, {col})"
                ));
            }
        }
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let z_val = mat[row * dim + col] / rem_sq.sqrt();
            if z_val.abs() >= 1.0 || !z_val.is_finite() {
                return Err(format!(
                    "CholCorr inverse: invalid partial correlation {z_val} at ({row}, {col})"
                ));
            }
            u_out[u_idx] = z_val.atanh();
            rem_sq *= 1.0 - z_val * z_val;
            u_idx += 1;
        }
    }
    Ok(())
}

fn chol_corr_vjp(dim: usize, u: &[f64], mat: &[f64], grad_mat: &[f64], grad_u_out: &mut [f64]) {
    let mut row_u_offset = 0usize;
    for row in 1..dim {
        let mut rem_sqs = Vec::with_capacity(row);
        let mut zs = Vec::with_capacity(row);
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let z_val = u[row_u_offset + col].tanh();
            rem_sqs.push(rem_sq);
            zs.push(z_val);
            rem_sq *= 1.0 - z_val * z_val;
        }
        let diag = mat[row * dim + row];
        let mut grad_rem_sq = 0.5 * grad_mat[row * dim + row] / diag;
        for col in (0..row).rev() {
            let z_val = zs[col];
            let rem_k = rem_sqs[col];
            let sqrt_rem = rem_k.sqrt();
            let one_minus_z2 = 1.0 - z_val * z_val;
            let grad_entry = grad_mat[row * dim + col];
            let grad_z = grad_entry * sqrt_rem - 2.0 * z_val * rem_k * grad_rem_sq;
            #[allow(clippy::cast_precision_loss)]
            let coeff = 1.0 + 0.5 * ((row - 1 - col) as f64);
            grad_u_out[row_u_offset + col] = grad_z * one_minus_z2 - 2.0 * coeff * z_val;
            grad_rem_sq = grad_rem_sq * one_minus_z2 + 0.5 * grad_entry * z_val / sqrt_rem;
        }
        row_u_offset += row;
    }
}

fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn bind_nc_obs_factor(
    plan: &CompiledPlan,
    f: &numenomics_model::Factor,
    family: DistFamily,
    value: ExprId,
    args: &[ExprId],
    nc_centered_to_idx: &BTreeMap<VarId, usize>,
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Option<NonCenterObsFactor>, String> {
    if nc_centered_to_idx.is_empty() || f.plates.len() != 1 || f.modifier.is_some() {
        return Ok(None);
    }
    if !matches!(
        family,
        DistFamily::BernoulliLogit | DistFamily::PoissonLog | DistFamily::Normal
    ) {
        return Ok(None);
    }
    let obs_plate = f.plates[0];
    let obs_count = resolve_dim_len(&plan.model, obs_plate, &data.dim_sizes);
    let Some(obs_var_id) = extract_plate_gather_var(plan, value, obs_plate) else {
        return Ok(None);
    };
    let obs_var_name = plan
        .post_constrained
        .data_vars
        .iter()
        .find(|v| v.id == obs_var_id)
        .ok_or_else(|| format!("missing observed data var {obs_var_id:?}"))?
        .name
        .clone();

    // Parse linear predictor expression `alpha[school[i]]` or `alpha[g]`.
    let lin_expr = args[0];
    let ExprKind::Gather {
        source,
        dim: target_dim,
        axis: 0,
        index,
    } = plan
        .post_constrained
        .exprs
        .get(lin_expr)
        .map(|n| &n.kind)
        .ok_or_else(|| format!("missing expr {lin_expr:?}"))?
    else {
        return Ok(None);
    };
    let Some(ExprKind::Atom {
        atom: Atom::Ref(alpha_vid),
        ..
    }) = plan.post_constrained.exprs.get(*source).map(|n| &n.kind)
    else {
        return Ok(None);
    };
    let Some(&block_idx) = nc_centered_to_idx.get(alpha_vid) else {
        return Ok(None);
    };
    let group_count = resolve_dim_len(&plan.model, *target_dim, &data.dim_sizes);

    let group_idx: Vec<usize> = if obs_plate == *target_dim
        && matches!(
            plan.post_constrained.exprs.get(*index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == obs_plate
        ) {
        (0..obs_count).collect()
    } else if let Some(im_vid) = extract_plate_gather_var(plan, *index, obs_plate) {
        let im_name = plan
            .post_constrained
            .data_vars
            .iter()
            .find(|v| v.id == im_vid)
            .ok_or_else(|| format!("missing index map var {im_vid:?}"))?
            .name
            .clone();
        let raw_idx = data
            .ints
            .get(&im_name)
            .ok_or_else(|| format!("missing index map data `{im_name}`"))?;
        if raw_idx.len() != obs_count {
            return Err(format!(
                "index map `{im_name}` len {} != {obs_count}",
                raw_idx.len()
            ));
        }
        let mut out = Vec::with_capacity(obs_count);
        for &g_raw in raw_idx {
            #[allow(clippy::cast_possible_wrap)]
            if g_raw < 0 || g_raw >= group_count as i64 {
                return Err(format!(
                    "IndexMap `{im_name}` entry {g_raw} out of bounds for size {group_count}"
                ));
            }
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            out.push(g_raw as usize);
        }
        out
    } else {
        return Ok(None);
    };

    let y: Vec<f64> = if let Some(rv) = data.reals.get(&obs_var_name) {
        rv.clone()
    } else if let Some(iv) = data.ints.get(&obs_var_name) {
        #[allow(clippy::cast_precision_loss)]
        iv.iter().map(|&v| v as f64).collect()
    } else {
        return Err(format!("missing observed data `{obs_var_name}`"));
    };
    if y.len() != obs_count {
        return Err(format!(
            "observed `{obs_var_name}` len {} != {obs_count}",
            y.len()
        ));
    }

    let (obs_sd, known_se_g) = if family == DistFamily::Normal {
        if let Some(se_name) = extract_gathered_data_name(plan, args[1]) {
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
            (None, Some(se_vals.clone()))
        } else {
            (Some(resolve_scalar_expr(plan, args[1], var_idx_map)?), None)
        }
    } else {
        (None, None)
    };

    Ok(Some(NonCenterObsFactor {
        block_idx,
        family,
        group_idx,
        y,
        obs_sd,
        known_se_g,
        span: f.span,
    }))
}

fn extract_plate_gather_var(
    plan: &CompiledPlan,
    expr: ExprId,
    dim: numenomics_model::DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = plan.post_constrained.exprs.get(expr)?.kind
    else {
        return None;
    };
    if gdim != dim {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = plan.post_constrained.exprs.get(source)?.kind
    else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::PlateIndex(p),
        ..
    } = plan.post_constrained.exprs.get(index)?.kind
    else {
        return None;
    };
    (p == dim).then_some(vid)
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
    if z < 0.5 {
        let sin_val = (PI * z).sin();
        return PI.ln() - sin_val.abs().ln() - lgamma_simple(1.0 - z);
    }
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
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => const_f64(plan, args[0]).map(|v| -v),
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
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => const_f64(plan, args[0]).map(|v| ScalarParamRef::Const(-v)),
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
