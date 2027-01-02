//! Zero-shared-kernel direct Reference Interpreter over `numenomics_model::Model`.

use crate::env::{DataEnv, ParamEnv};
use crate::math::{
    bessel_ive, cauchit_inv, check_symmetric_covariance, cholesky_lower, cloglog_inv,
    dirichlet_logp, dirichlet_multinomial_logp, erfcx_fn, is_valid_chol_corr_matrix,
    is_valid_spd_matrix, lgamma, lkj_corr_chol_logp, log_add_exp, log_bessel_i0, log_diff_exp,
    log_mix_with_opts, log_sum_exp, matrix_inverse_ref, multinomial_logit_logp, multinomial_logp,
    mv_normal_chol_logp, mv_normal_logp, mv_normal_mix_logp, mv_normal_prec_logp,
    mv_student_t_chol_logp, mv_student_t_logp, mv_student_t_mix_logp, ordered_acat_logp,
    ordered_cratio_logp, ordered_logistic_logp, ordered_probit_logp, ordered_sratio_logp,
    phi_approx, qr_thin_ref, scalar_dist_cens_logp, scalar_dist_logp, scalar_dist_trunc_logp,
    sigmoid, softplus, solve_lower, std_normal_lcdf, symmetric_eigen_jacobi, tan_half_inv,
    wiener_lccdf_logp,
};
use crate::tensor::{
    Scalar, Tensor, axis_positions, combine_broadcast_dims, combine_broadcast_dims_nary,
    compute_strides, eval_contract, unflatten,
};
use numenomics_core::circulant_gp::{
    CirculantConfig, CirculantEmbedding1D, CirculantEmbedding2D, CirculantError, StationaryKernel,
    detect_uniform_grid_2d_row_major, validate_uniform_grid_1d,
};
use numenomics_model::{
    ALGEBRA_SOLVER_DEFAULT_F_TOL, ALGEBRA_SOLVER_DEFAULT_MAX_STEPS, ALGEBRA_SOLVER_DEFAULT_REL_TOL,
    Atom, CIRCULANT_GP_WHITEN_KERNEL, DensityKernel, DimId, DistFamily, DistModifier, Dtype,
    Evaluator, ExprId, ExprKind, FactorKind, FaultKind, GpKernel, HELMERT_COLLAPSED_PRIOR_KERNEL,
    HELMERT_ZERO_MEAN_PRIOR_KERNEL, Layout, LinOp, LinalgKernel, Literal, MATRIX_INVERSE_KERNEL,
    MapOp, Model, ODE_BDF_DEFAULT_ATOL, ODE_BDF_DEFAULT_MAX_STEPS, ODE_BDF_DEFAULT_RTOL,
    ODE_RK45_DEFAULT_ATOL, ODE_RK45_DEFAULT_MAX_STEPS, ODE_RK45_DEFAULT_RTOL, Outcome,
    PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL, PotentialRole, QR_THIN_Q_KERNEL,
    QR_THIN_R_KERNEL, SCATTER_KERNEL, ScanOutput, Size, SourceSpan, Support,
    THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL, THIN_QR_R_AST_INV_KERNEL,
    VEC_LIKE_KERNEL, VarId, VarKind, VarLayout, expr_uses_plate_index, infer_expr_dims,
    is_ode_kernel, parse_user_algebra_kernel, parse_user_ode_kernel, project_broadcast_flat_index,
};
use std::collections::{BTreeMap, BTreeSet};

/// Direct, zero-shared-kernel Reference Interpreter for [`Model`].
#[derive(Debug, Clone, Copy)]
pub struct RefInterpreter<'a> {
    model: &'a Model,
}

impl<'a> RefInterpreter<'a> {
    /// Creates a Reference Interpreter bound to an immutable [`Model`].
    #[must_use]
    pub const fn new(model: &'a Model) -> Self {
        Self { model }
    }

    /// Evaluates the exact joint constrained log-density `log p(params, data)`.
    #[must_use]
    pub fn eval_log_density(&self, data: &DataEnv, params: &ParamEnv) -> Outcome {
        let mut ctx = match EvalContext::build(self.model, data, params) {
            Ok(c) => c,
            Err(outcome) => return outcome,
        };

        if let Err(outcome) = ctx.check_supports() {
            return outcome;
        }
        if let Err(outcome) = ctx.eval_deterministics() {
            return outcome;
        }

        let mut total = 0.0_f64;
        for factor in &self.model.factors {
            match ctx.eval_factor(factor) {
                Outcome::Finite(v) => total += v,
                other => return other,
            }
        }
        if total.is_finite() {
            Outcome::Finite(total)
        } else {
            Outcome::Fault {
                site: self.model.span,
                kind: if total.is_nan() {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: "non-finite total log-density".into(),
            }
        }
    }

    /// Evaluates the exact marginal log-density `log ∑_z exp(log p(θ, z, data))`
    /// by summing over all unbound `Support::Finite` discrete latent variables,
    /// enforcing an explicit state-space budget `max_states` (RFC §8 Rule 3).
    #[must_use]
    pub fn eval_marginal_log_density(
        &self,
        data: &DataEnv,
        params: &ParamEnv,
        max_states: usize,
    ) -> Outcome {
        let dim_sizes = match resolve_dim_sizes(self.model, data) {
            Ok(ds) => ds,
            Err(outcome) => return outcome,
        };

        // Collect all Finite(dim) Param variables not fixed in `params.discrete`
        let mut unbound: Vec<(String, usize, usize)> = Vec::new(); // (name, elem_count, num_states)
        let mut total_configs: usize = 1;
        for var in &self.model.vars {
            if var.kind != VarKind::Param {
                continue;
            }
            if let Support::Finite(state_dim) = var.ty.support
                && !params.discrete.contains_key(&var.name)
            {
                let k = dim_sizes[&state_dim];
                let n_elems: usize = var.ty.dims.iter().map(|d| dim_sizes[d]).product::<usize>();
                for _ in 0..n_elems {
                    let Some(next) = total_configs.checked_mul(k) else {
                        return Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::BudgetExceeded,
                            message: format!(
                                "discrete state space overflowed budget ({max_states}) on `{}`",
                                var.name
                            ),
                        };
                    };
                    total_configs = next;
                    if total_configs > max_states {
                        return Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::BudgetExceeded,
                            message: format!(
                                "discrete state space ({total_configs}) exceeds budget {max_states} on `{}`",
                                var.name
                            ),
                        };
                    }
                }
                unbound.push((var.name.clone(), n_elems, k));
            }
        }

        if unbound.is_empty() {
            return self.eval_log_density(data, params);
        }

        let mut logps = Vec::with_capacity(total_configs);
        let mut trial = params.clone();
        for config_idx in 0..total_configs {
            let mut rem = config_idx;
            for (name, n_elems, k) in &unbound {
                let mut vals = vec![0usize; *n_elems];
                for v in vals.iter_mut().rev() {
                    *v = rem % *k;
                    rem /= *k;
                }
                trial.discrete.insert(name.clone(), vals);
            }
            match self.eval_log_density(data, &trial) {
                Outcome::Finite(v) => logps.push(v),
                Outcome::OutsideSupport => logps.push(f64::NEG_INFINITY),
                fault @ Outcome::Fault { .. } => return fault,
            }
        }

        let res = log_sum_exp(&logps);
        if res == f64::NEG_INFINITY {
            Outcome::OutsideSupport
        } else if res.is_finite() {
            Outcome::Finite(res)
        } else {
            Outcome::Fault {
                site: self.model.span,
                kind: FaultKind::NaN,
                message: "non-finite marginalized log-density".into(),
            }
        }
    }

    /// Independent central finite-difference gradient oracle `(f(x+h) - f(x-h)) / (2h)`
    /// over all continuous parameters in `params`.
    ///
    /// # Errors
    /// Returns the non-finite [`Outcome`] if evaluation at `params` or any perturbed point fails.
    pub fn eval_grad_fd(
        &self,
        data: &DataEnv,
        params: &ParamEnv,
        eps: f64,
    ) -> Result<(f64, BTreeMap<String, Vec<f64>>), Outcome> {
        self.eval_grad_fd_with(data, params, eps, |p| self.eval_log_density(data, p))
    }

    /// Independent central finite-difference gradient oracle over the exact
    /// discrete-marginalized log-density.
    ///
    /// # Errors
    /// Returns the non-finite [`Outcome`] if evaluation fails or exceeds `max_states`.
    pub fn eval_marginal_grad_fd(
        &self,
        data: &DataEnv,
        params: &ParamEnv,
        max_states: usize,
        eps: f64,
    ) -> Result<(f64, BTreeMap<String, Vec<f64>>), Outcome> {
        self.eval_grad_fd_with(data, params, eps, |p| {
            self.eval_marginal_log_density(data, p, max_states)
        })
    }

    fn eval_grad_fd_with<F>(
        self,
        _data: &DataEnv,
        params: &ParamEnv,
        eps: f64,
        f: F,
    ) -> Result<(f64, BTreeMap<String, Vec<f64>>), Outcome>
    where
        F: Fn(&ParamEnv) -> Outcome,
    {
        let base = match f(params) {
            Outcome::Finite(v) => v,
            other => return Err(other),
        };
        let mut grads = BTreeMap::new();
        let mut perturbed = params.clone();

        for var in &self.model.vars {
            if var.kind != VarKind::Param || var.ty.support.is_finite() {
                continue;
            }
            let Some(vals) = params.reals.get(&var.name) else {
                continue;
            };
            let mut g = vec![0.0_f64; vals.len()];
            for i in 0..vals.len() {
                let orig = vals[i];
                let step = eps * (1.0 + orig.abs());

                perturbed.reals.get_mut(&var.name).expect("exists")[i] = orig + step;
                let plus = match f(&perturbed) {
                    Outcome::Finite(v) => v,
                    other => return Err(other),
                };

                perturbed.reals.get_mut(&var.name).expect("exists")[i] = orig - step;
                let minus = match f(&perturbed) {
                    Outcome::Finite(v) => v,
                    other => return Err(other),
                };

                perturbed.reals.get_mut(&var.name).expect("exists")[i] = orig;
                g[i] = (plus - minus) / (2.0 * step);
            }
            grads.insert(var.name.clone(), g);
        }
        Ok((base, grads))
    }

    /// Evaluates all `Model.emits` generated quantities directly from `Model`.
    ///
    /// # Errors
    /// Returns [`Outcome`] if data/params are invalid or expression evaluation faults.
    pub fn eval_emits(
        &self,
        data: &DataEnv,
        params: &ParamEnv,
    ) -> Result<BTreeMap<String, Vec<f64>>, Outcome> {
        let mut ctx = EvalContext::build(self.model, data, params)?;
        ctx.eval_deterministics()?;
        // Permit exact `log(0) = -inf` (e.g. out-of-support `*_lpdf`/`*_lpmf` guards)
        // while evaluating `emit` generated quantities without affecting density evaluation.
        ctx.set_allow_log_zero(true);
        let mut out = BTreeMap::new();
        for emit in &self.model.emits {
            let t = ctx.eval_expr(emit.expr)?;
            out.insert(emit.name.clone(), t.to_f64_vec(emit.span)?);
        }
        Ok(out)
    }

    /// Builds a flat continuous coordinate [`Layout`] and pure [`BoundRefEvaluator`]
    /// implementing `numenomics_model::Evaluator`.
    ///
    /// # Errors
    /// Returns [`Outcome`] if required dimension sizes are missing from `data`.
    pub fn bind_evaluator(
        &self,
        data: DataEnv,
        fixed_discrete: BTreeMap<String, Vec<usize>>,
        fd_eps: f64,
    ) -> Result<BoundRefEvaluator, Outcome> {
        let dim_sizes = resolve_dim_sizes(self.model, &data)?;
        let mut vars = Vec::new();
        let mut offset = 0usize;
        for var in &self.model.vars {
            if var.kind != VarKind::Param || var.ty.support.is_finite() {
                continue;
            }
            let shape: Vec<usize> = var.ty.dims.iter().map(|d| dim_sizes[d]).collect();
            let len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            vars.push(VarLayout {
                name: var.name.clone(),
                dims: var.ty.dims.clone(),
                shape,
                offset,
                len,
            });
            offset += len;
        }
        let layout = Layout {
            vars,
            total_dim: offset,
            unconstrained: false,
        };
        Ok(BoundRefEvaluator {
            model: self.model.clone(),
            data,
            fixed_discrete,
            layout,
            fd_eps,
        })
    }
}

/// Owned, data-bound Reference Interpreter implementing `numenomics_model::Evaluator`.
#[derive(Debug, Clone)]
pub struct BoundRefEvaluator {
    model: Model,
    data: DataEnv,
    fixed_discrete: BTreeMap<String, Vec<usize>>,
    layout: Layout,
    fd_eps: f64,
}

impl BoundRefEvaluator {
    /// Coordinate layout of this bound evaluator.
    #[must_use]
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    fn unpack_q(&self, q: &[f64]) -> ParamEnv {
        let mut env = ParamEnv {
            reals: BTreeMap::new(),
            discrete: self.fixed_discrete.clone(),
        };
        for vl in &self.layout.vars {
            env.reals
                .insert(vl.name.clone(), q[vl.offset..vl.offset + vl.len].to_vec());
        }
        env
    }
}

impl Evaluator for BoundRefEvaluator {
    fn dim(&self) -> usize {
        self.layout.total_dim
    }

    fn value_grad(&mut self, q: &[f64], g: &mut [f64]) -> Outcome {
        if q.len() != self.layout.total_dim || g.len() != self.layout.total_dim {
            return Outcome::Fault {
                site: self.model.span,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "expected q/g length {}, got ({}, {})",
                    self.layout.total_dim,
                    q.len(),
                    g.len()
                ),
            };
        }
        let params = self.unpack_q(q);
        let interp = RefInterpreter::new(&self.model);
        match interp.eval_grad_fd(&self.data, &params, self.fd_eps) {
            Ok((val, grad_map)) => {
                for vl in &self.layout.vars {
                    if let Some(vg) = grad_map.get(&vl.name) {
                        g[vl.offset..vl.offset + vl.len].copy_from_slice(vg);
                    }
                }
                Outcome::Finite(val)
            }
            Err(outcome) => outcome,
        }
    }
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

type KernelHook<'k> = dyn FnMut(
        ExprId,
        &str,
        &[Tensor],
        &BTreeMap<DimId, usize>,
        SourceSpan,
    ) -> Option<Result<Tensor, Outcome>>
    + 'k;

/// Mutable evaluation context for direct interpretation of a [`Model`].
///
/// Shared by [`RefInterpreter`] and downstream effect handlers so expression,
/// `LinOp`, `Scan`, distribution, and modifier semantics stay bit-for-bit identical.
#[derive(Debug)]
pub struct EvalContext<'a> {
    model: &'a Model,
    dim_sizes: BTreeMap<DimId, usize>,
    vars: BTreeMap<VarId, Tensor>,
    plate_indices: BTreeMap<DimId, usize>,
    /// Active per-lane coordinate slices during vectorized `select` / `&&` / `||` short-circuit
    /// evaluation (supports repeated axes like `[N, N]` by storing coordinates in axis order).
    slice_coords: BTreeMap<DimId, Vec<usize>>,
    /// Enables exact `-inf` (`log(0)`) results from `MapOp::LogDiffExp` and `-inf` propagation
    /// through additive/log-domain ops during `emit` evaluation only. Never set for density
    /// evaluation (`eval_log_density` / `eval_grad_fd` / `eval_vg`).
    allow_log_zero: bool,
}

impl<'a> EvalContext<'a> {
    /// Creates an evaluation context from explicit pre-bound variables (for partial
    /// forward simulation or out-of-sample prediction).
    #[must_use]
    pub const fn new(
        model: &'a Model,
        dim_sizes: BTreeMap<DimId, usize>,
        vars: BTreeMap<VarId, Tensor>,
    ) -> Self {
        Self {
            model,
            dim_sizes,
            vars,
            plate_indices: BTreeMap::new(),
            slice_coords: BTreeMap::new(),
            allow_log_zero: false,
        }
    }

    /// Controls whether exact `log(0) = -inf` values (from `log_diff_exp(a, a)` and
    /// propagation through log-domain / additive ops) are returned as `f64::NEG_INFINITY`
    /// instead of faulting with `FaultKind::Infinity`. Intended strictly for `emit` evaluation.
    pub const fn set_allow_log_zero(&mut self, allow: bool) {
        self.allow_log_zero = allow;
    }

    /// Reference to the immutable [`Model`] being evaluated.
    #[must_use]
    pub const fn model(&self) -> &'a Model {
        self.model
    }

    /// Resolved concrete sizes of every model dimension.
    #[must_use]
    pub const fn dim_sizes(&self) -> &BTreeMap<DimId, usize> {
        &self.dim_sizes
    }

    /// Currently bound variable values.
    #[must_use]
    pub const fn vars(&self) -> &BTreeMap<VarId, Tensor> {
        &self.vars
    }

    /// Mutable access to bound variable values.
    pub const fn vars_mut(&mut self) -> &mut BTreeMap<VarId, Tensor> {
        &mut self.vars
    }

    /// Active enclosing plate coordinates keyed by [`DimId`].
    #[must_use]
    pub const fn plate_indices(&self) -> &BTreeMap<DimId, usize> {
        &self.plate_indices
    }

    /// Mutable access to active enclosing plate coordinates.
    pub const fn plate_indices_mut(&mut self) -> &mut BTreeMap<DimId, usize> {
        &mut self.plate_indices
    }

    /// Builds a fully bound evaluation context from `(data, params)`.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if required dimensions, data, or parameters are missing,
    /// mismatched, out of index bounds, or non-finite.
    pub fn build(model: &'a Model, data: &DataEnv, params: &ParamEnv) -> Result<Self, Outcome> {
        let mut ctx = Self::build_for_data(model, data, None)?;
        ctx.bind_params(params, None)?;
        Ok(ctx)
    }

    /// Builds an evaluation context binding only `VarKind::Data` variables (filtered to
    /// `data_vars` when `Some`, or all data variables when `None`).
    ///
    /// Call [`Self::bind_params`] to bind or update parameter values across multiple draws
    /// without re-validating or reallocating data tensors and `Stage::Data` deterministics.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if required dimensions or requested data variables are
    /// missing, mismatched, or out of index bounds.
    #[allow(clippy::too_many_lines)]
    pub fn build_for_data(
        model: &'a Model,
        data: &DataEnv,
        data_vars: Option<&BTreeSet<VarId>>,
    ) -> Result<Self, Outcome> {
        let dim_sizes = resolve_dim_sizes(model, data)?;
        let mut vars = BTreeMap::new();

        for var in &model.vars {
            if var.kind != VarKind::Data {
                continue;
            }
            if let Some(filter) = data_vars
                && !filter.contains(&var.id)
            {
                continue;
            }
            let shape: Vec<usize> = var.ty.dims.iter().map(|d| dim_sizes[d]).collect();
            let expected_len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            let tensor = match var.ty.dtype {
                Dtype::Index(target_dim) => {
                    let raw = data.ints.get(&var.name).ok_or_else(|| Outcome::Fault {
                        site: var.span,
                        kind: FaultKind::MissingBinding,
                        message: format!("missing index data `{}`", var.name),
                    })?;
                    if raw.len() != expected_len {
                        return Err(Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::DimensionMismatch,
                            message: format!(
                                "data `{}` expected {expected_len} elements, got {}",
                                var.name,
                                raw.len()
                            ),
                        });
                    }
                    // RFC §8 Rule 4: bounds checked once at data load via typed IndexMap!
                    let limit = dim_sizes[&target_dim];
                    for &idx in raw {
                        #[allow(clippy::cast_possible_wrap)]
                        if idx < 0 || idx >= limit as i64 {
                            return Err(Outcome::Fault {
                                site: var.span,
                                kind: FaultKind::IndexOutOfBounds,
                                message: format!(
                                    "IndexMap `{}` entry {idx} out of bounds for dim {target_dim:?} (size {limit})",
                                    var.name
                                ),
                            });
                        }
                    }
                    Tensor::from_i64(var.ty.dims.clone(), shape, raw)
                }
                Dtype::Int => {
                    let raw = data.ints.get(&var.name).ok_or_else(|| Outcome::Fault {
                        site: var.span,
                        kind: FaultKind::MissingBinding,
                        message: format!("missing integer data `{}`", var.name),
                    })?;
                    if raw.len() != expected_len {
                        return Err(Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::DimensionMismatch,
                            message: format!(
                                "data `{}` expected {expected_len} elements, got {}",
                                var.name,
                                raw.len()
                            ),
                        });
                    }
                    Tensor::from_i64(var.ty.dims.clone(), shape, raw)
                }
                Dtype::Bool => {
                    let bools: Vec<bool> = if let Some(raw_i) = data.ints.get(&var.name) {
                        if raw_i.len() != expected_len {
                            return Err(Outcome::Fault {
                                site: var.span,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "data `{}` expected {expected_len} elements, got {}",
                                    var.name,
                                    raw_i.len()
                                ),
                            });
                        }
                        raw_i.iter().map(|&v| v != 0).collect()
                    } else if let Some(raw_f) = data.reals.get(&var.name) {
                        if raw_f.len() != expected_len {
                            return Err(Outcome::Fault {
                                site: var.span,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "data `{}` expected {expected_len} elements, got {}",
                                    var.name,
                                    raw_f.len()
                                ),
                            });
                        }
                        raw_f.iter().map(|&v| v != 0.0).collect()
                    } else {
                        return Err(Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::MissingBinding,
                            message: format!("missing boolean data `{}`", var.name),
                        });
                    };
                    Tensor {
                        dims: var.ty.dims.clone(),
                        shape,
                        data: bools.into_iter().map(Scalar::Bool).collect(),
                    }
                }
                Dtype::Real => {
                    let raw = data.reals.get(&var.name).ok_or_else(|| Outcome::Fault {
                        site: var.span,
                        kind: FaultKind::MissingBinding,
                        message: format!("missing real data `{}`", var.name),
                    })?;
                    if raw.len() != expected_len {
                        return Err(Outcome::Fault {
                            site: var.span,
                            kind: FaultKind::DimensionMismatch,
                            message: format!(
                                "data `{}` expected {expected_len} elements, got {}",
                                var.name,
                                raw.len()
                            ),
                        });
                    }
                    Tensor::from_f64(var.ty.dims.clone(), shape, raw)
                }
            };
            vars.insert(var.id, tensor);
        }

        Ok(Self {
            model,
            dim_sizes,
            vars,
            plate_indices: BTreeMap::new(),
            slice_coords: BTreeMap::new(),
            allow_log_zero: false,
        })
    }

    /// Binds or updates `VarKind::Param` values in place (filtered to `param_vars` when `Some`,
    /// or all model parameters when `None`).
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if any requested parameter is missing, mismatched in length,
    /// or contains a non-finite value.
    pub fn bind_params(
        &mut self,
        params: &ParamEnv,
        param_vars: Option<&BTreeSet<VarId>>,
    ) -> Result<(), Outcome> {
        for var in &self.model.vars {
            if var.kind != VarKind::Param {
                continue;
            }
            if let Some(filter) = param_vars
                && !filter.contains(&var.id)
            {
                continue;
            }
            let shape: Vec<usize> = var.ty.dims.iter().map(|d| self.dim_sizes[d]).collect();
            let expected_len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            if let Support::Finite(_) = var.ty.support {
                let raw = params
                    .discrete
                    .get(&var.name)
                    .ok_or_else(|| Outcome::Fault {
                        site: var.span,
                        kind: FaultKind::MissingBinding,
                        message: format!("missing discrete latent `{}`", var.name),
                    })?;
                if raw.len() != expected_len {
                    return Err(Outcome::Fault {
                        site: var.span,
                        kind: FaultKind::DimensionMismatch,
                        message: format!(
                            "discrete latent `{}` expected {expected_len} elements, got {}",
                            var.name,
                            raw.len()
                        ),
                    });
                }
                #[allow(clippy::cast_possible_wrap)]
                let ints: Vec<i64> = raw.iter().map(|&u| u as i64).collect();
                self.vars
                    .insert(var.id, Tensor::from_i64(var.ty.dims.clone(), shape, &ints));
            } else {
                let raw = params.reals.get(&var.name).ok_or_else(|| Outcome::Fault {
                    site: var.span,
                    kind: FaultKind::MissingBinding,
                    message: format!("missing parameter `{}`", var.name),
                })?;
                if raw.len() != expected_len {
                    return Err(Outcome::Fault {
                        site: var.span,
                        kind: FaultKind::DimensionMismatch,
                        message: format!(
                            "parameter `{}` expected {expected_len} elements, got {}",
                            var.name,
                            raw.len()
                        ),
                    });
                }
                for &v in raw {
                    if !v.is_finite() {
                        return Err(Outcome::Fault {
                            site: var.span,
                            kind: if v.is_nan() {
                                FaultKind::NaN
                            } else {
                                FaultKind::Infinity
                            },
                            message: format!("non-finite parameter value in `{}`", var.name),
                        });
                    }
                }
                self.vars
                    .insert(var.id, Tensor::from_f64(var.ty.dims.clone(), shape, raw));
            }
        }
        Ok(())
    }

    /// Validates all declared parameter support constraints.
    ///
    /// # Errors
    /// Returns [`Outcome::OutsideSupport`] if any parameter violates its declared support,
    /// or [`Outcome::Fault`] if evaluating a support bound fails.
    #[allow(clippy::too_many_lines)]
    pub fn check_supports(&mut self) -> Result<(), Outcome> {
        for var in &self.model.vars {
            if var.kind != VarKind::Param {
                continue;
            }
            let tensor = self.vars[&var.id].clone();
            match var.ty.support {
                Support::Real => {}
                Support::Lower(lo_id) => {
                    let lo_vals = self.eval_support_bound_per_elem(lo_id, &tensor, var.span)?;
                    for (&s, lo) in tensor.data.iter().zip(lo_vals) {
                        if s.as_f64(var.span)? <= lo {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::Upper(hi_id) => {
                    let hi_vals = self.eval_support_bound_per_elem(hi_id, &tensor, var.span)?;
                    for (&s, hi) in tensor.data.iter().zip(hi_vals) {
                        if s.as_f64(var.span)? >= hi {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::Interval(lo_id, hi_id) => {
                    let lo_vals = self.eval_support_bound_per_elem(lo_id, &tensor, var.span)?;
                    let hi_vals = self.eval_support_bound_per_elem(hi_id, &tensor, var.span)?;
                    for ((&s, lo), hi) in tensor.data.iter().zip(lo_vals).zip(hi_vals) {
                        let v = s.as_f64(var.span)?;
                        if lo >= hi || v <= lo || v >= hi {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::Ordered(dim) => {
                    let k = self.dim_sizes[&dim];
                    if k == 0 {
                        return Err(Outcome::OutsideSupport);
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(k) {
                        for w in chunk.windows(2) {
                            if w[1] <= w[0] {
                                return Err(Outcome::OutsideSupport);
                            }
                        }
                    }
                }
                Support::PositiveOrdered(dim) => {
                    let k = self.dim_sizes[&dim];
                    if k == 0 {
                        return Err(Outcome::OutsideSupport);
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(k) {
                        if chunk.first().is_some_and(|&v| v <= 0.0) {
                            return Err(Outcome::OutsideSupport);
                        }
                        for w in chunk.windows(2) {
                            if w[1] <= w[0] {
                                return Err(Outcome::OutsideSupport);
                            }
                        }
                    }
                }
                Support::Simplex(dim) => {
                    let k = self.dim_sizes[&dim];
                    if k == 0 {
                        return Err(Outcome::OutsideSupport);
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(k) {
                        if chunk.iter().any(|&v| v <= 0.0) {
                            return Err(Outcome::OutsideSupport);
                        }
                        let sum: f64 = chunk.iter().sum();
                        if (sum - 1.0).abs() > 1e-6 {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::ZeroSum(dim) => {
                    let k = self.dim_sizes[&dim];
                    if k == 0 {
                        continue;
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(k) {
                        let sum: f64 = chunk.iter().sum();
                        if !sum.is_finite() || sum.abs() > 1e-6 {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::UnitVector(dim) => {
                    let k = self.dim_sizes[&dim];
                    if k == 0 {
                        return Err(Outcome::OutsideSupport);
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(k) {
                        let norm_sq: f64 = chunk.iter().map(|v| v * v).sum();
                        if (norm_sq - 1.0).abs() > 1e-6 {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::Spd(dim) => {
                    let k = self.dim_sizes[&dim];
                    if k == 0 {
                        return Err(Outcome::OutsideSupport);
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(k * k) {
                        if !is_valid_spd_matrix(k, chunk) {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::CholCorr(dim) => {
                    let k = self.dim_sizes[&dim];
                    if k == 0 {
                        return Err(Outcome::OutsideSupport);
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(k * k) {
                        if !is_valid_chol_corr_matrix(k, chunk) {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
                Support::CholCov(rows_dim, cols_dim) => {
                    let m = self.dim_sizes[&rows_dim];
                    let n = self.dim_sizes[&cols_dim];
                    if m == 0 || n == 0 || n > m {
                        return Err(Outcome::OutsideSupport);
                    }
                    let vals = tensor.to_f64_vec(var.span)?;
                    for chunk in vals.chunks_exact(m * n) {
                        for i in 0..m {
                            for j in 0..n {
                                let v = chunk[i * n + j];
                                if i < j && v.abs() > 1e-6 {
                                    return Err(Outcome::OutsideSupport);
                                }
                                if i == j && v <= 0.0 {
                                    return Err(Outcome::OutsideSupport);
                                }
                            }
                        }
                    }
                }
                Support::Finite(dim) => {
                    let k = self.dim_sizes[&dim];
                    for &s in &tensor.data {
                        let v = s.as_i64(var.span)?;
                        #[allow(clippy::cast_possible_wrap)]
                        if v < 0 || v >= k as i64 {
                            return Err(Outcome::OutsideSupport);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates a scalar, vector/array-broadcast, or plate-indexed support bound expression
    /// into one `f64` per element of `var_tensor`.
    fn eval_support_bound_per_elem(
        &mut self,
        bound_id: ExprId,
        var_tensor: &Tensor,
        span: SourceSpan,
    ) -> Result<Vec<f64>, Outcome> {
        let total = var_tensor.data.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let strides = compute_strides(&var_tensor.shape);
        let project = |bound_t: &Tensor, coords: &[usize]| -> Result<f64, Outcome> {
            if bound_t.dims.is_empty() && bound_t.data.len() == 1 {
                return bound_t.data[0].as_f64(span);
            }
            let idx = project_broadcast_flat_index(
                &bound_t.dims,
                &bound_t.shape,
                &var_tensor.dims,
                coords,
            )
            .map_err(|message| Outcome::Fault {
                site: span,
                kind: FaultKind::DimensionMismatch,
                message,
            })?;
            bound_t.data[idx].as_f64(span)
        };
        if !expr_uses_plate_index(&self.model.exprs, bound_id) {
            let bound_t = self.eval_expr(bound_id)?;
            if bound_t.dims.is_empty() && bound_t.data.len() == 1 {
                return Ok(vec![bound_t.data[0].as_f64(span)?; total]);
            }
            let mut out = Vec::with_capacity(total);
            for flat in 0..total {
                let coords = unflatten(flat, &strides, &var_tensor.shape);
                out.push(project(&bound_t, &coords)?);
            }
            return Ok(out);
        }
        let saved_plates = std::mem::take(&mut self.plate_indices);
        let mut out = Vec::with_capacity(total);
        let result = (|| -> Result<(), Outcome> {
            for flat in 0..total {
                let coords = unflatten(flat, &strides, &var_tensor.shape);
                self.plate_indices.clear();
                for (&dim, &coord) in var_tensor.dims.iter().zip(&coords) {
                    self.plate_indices.entry(dim).or_insert(coord);
                }
                let bound_t = self.eval_expr(bound_id)?;
                out.push(project(&bound_t, &coords)?);
            }
            Ok(())
        })();
        self.plate_indices = saved_plates;
        result?;
        Ok(out)
    }

    /// Evaluates all [`VarKind::Deterministic`] variables in declaration order.
    ///
    /// # Errors
    /// Returns [`Outcome`] if evaluating any deterministic initializer fails.
    pub fn eval_deterministics(&mut self) -> Result<(), Outcome> {
        for var in &self.model.vars {
            if var.kind == VarKind::Deterministic
                && let Some(init_id) = var.init
            {
                let val = self.eval_expr(init_id)?;
                self.vars.insert(var.id, val);
            }
        }
        Ok(())
    }

    /// Evaluates only the specified [`VarKind::Deterministic`] variables in the supplied order.
    ///
    /// # Errors
    /// Returns [`Outcome`] if evaluating any requested deterministic initializer fails.
    pub fn eval_deterministics_subset(&mut self, var_ids: &[VarId]) -> Result<(), Outcome> {
        for &vid in var_ids {
            if let Some(var) = self.model.var(vid)
                && var.kind == VarKind::Deterministic
                && let Some(init_id) = var.init
            {
                let val = self.eval_expr(init_id)?;
                self.vars.insert(var.id, val);
            }
        }
        Ok(())
    }

    /// Evaluates every plate instance of `factor`, returning one `Option<f64>` per plate
    /// coordinate in row-major order.
    ///
    /// Entries skipped by `| mi(is_missing)` (or synthesized `real?` missingness, on both
    /// built-in `Dist` and custom-`dist` `Potential` factors) return `None` without
    /// evaluating the underlying observation density so downstream diagnostics (PSIS-LOO,
    /// WAIC, SE, Pareto-k) exclude missing observations rather than padding zeros.
    ///
    /// # Errors
    /// Returns the first non-finite [`Outcome`] (`OutsideSupport` or `Fault`) encountered.
    pub fn eval_factor_pointwise(
        &mut self,
        factor: &numenomics_model::Factor,
    ) -> Result<Vec<Option<f64>>, Outcome> {
        for (i, &dim) in factor.plates.iter().enumerate() {
            if factor.plates[..i].contains(&dim) {
                return Err(Outcome::Fault {
                    site: factor.span,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "factor {:?} has duplicate plate dimension {dim:?}: nested plates over the same DimId are forbidden (plate indices are keyed by DimId)",
                        factor.id
                    ),
                });
            }
        }
        let plate_shape: Vec<usize> = factor.plates.iter().map(|d| self.dim_sizes[d]).collect();
        let total: usize = plate_shape
            .iter()
            .product::<usize>()
            .max(usize::from(plate_shape.is_empty()));
        let strides = compute_strides(&plate_shape);

        let mi_expr = match (&factor.kind, &factor.modifier) {
            (FactorKind::Dist { .. }, Some(modifier)) => modifier.missing_indicator(),
            (
                FactorKind::Potential {
                    role: PotentialRole::Observed { is_missing, .. },
                    ..
                },
                _,
            ) => *is_missing,
            _ => None,
        };

        let mut values = Vec::with_capacity(total);
        for flat in 0..total {
            let coords = unflatten(flat, &strides, &plate_shape);
            self.plate_indices.clear();
            for (&dim, &coord) in factor.plates.iter().zip(&coords) {
                self.plate_indices.insert(dim, coord);
            }
            if let Some(miss_id) = mi_expr {
                let is_missing = match self
                    .eval_expr(miss_id)
                    .and_then(|t| t.to_scalar(factor.span))
                    .and_then(|s| s.as_bool(factor.span))
                {
                    Ok(b) => b,
                    Err(other) => {
                        self.plate_indices.clear();
                        return Err(other);
                    }
                };
                if is_missing {
                    values.push(None);
                    continue;
                }
            }
            match self.eval_factor_instance(factor) {
                Outcome::Finite(v) => values.push(Some(v)),
                other => {
                    self.plate_indices.clear();
                    return Err(other);
                }
            }
        }
        self.plate_indices.clear();
        Ok(values)
    }

    /// Evaluates the summed log-density contribution of `factor` across all of its plates.
    pub fn eval_factor(&mut self, factor: &numenomics_model::Factor) -> Outcome {
        match self.eval_factor_pointwise(factor) {
            Ok(values) => {
                let acc: f64 = values.into_iter().flatten().sum();
                if acc.is_finite() {
                    Outcome::Finite(acc)
                } else {
                    Outcome::Fault {
                        site: factor.span,
                        kind: if acc.is_nan() {
                            FaultKind::NaN
                        } else {
                            FaultKind::Infinity
                        },
                        message: "non-finite factor contribution".into(),
                    }
                }
            }
            Err(other) => other,
        }
    }

    /// Evaluates one plate instance of `factor` under the current `plate_indices`.
    pub fn eval_factor_instance(&mut self, factor: &numenomics_model::Factor) -> Outcome {
        match &factor.kind {
            FactorKind::Dist {
                family,
                value,
                args,
                ..
            } => self.eval_dist_instance(
                *family,
                *value,
                args,
                factor.modifier.as_ref(),
                factor.span,
            ),
            FactorKind::LogQuad {
                block,
                precision,
                linear,
                constant,
            } => self.eval_logquad_instance(block, precision, *linear, *constant, factor.span),
            FactorKind::Table {
                finite_vars,
                logits,
            } => self.eval_table_instance(finite_vars, *logits, factor.span),
            FactorKind::Potential { expr, .. } => match self.eval_expr(*expr) {
                Ok(t) => match t.to_scalar(factor.span).and_then(|s| s.as_f64(factor.span)) {
                    Ok(v) if v.is_finite() => Outcome::Finite(v),
                    Ok(v) => Outcome::Fault {
                        site: factor.span,
                        kind: if v.is_nan() {
                            FaultKind::NaN
                        } else {
                            FaultKind::Infinity
                        },
                        message: "non-finite Potential value".into(),
                    },
                    Err(o) => o,
                },
                Err(o) => o,
            },
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_dist_instance(
        &mut self,
        family: DistFamily,
        value_id: ExprId,
        arg_ids: &[ExprId],
        modifier: Option<&DistModifier>,
        site: SourceSpan,
    ) -> Outcome {
        // Check `| mi(is_missing)` FIRST so missing entries never read `value` (safe with NaN!).
        if let Some(is_missing) = modifier.and_then(DistModifier::missing_indicator) {
            let miss = match self
                .eval_expr(is_missing)
                .and_then(|t| t.to_scalar(site))
                .and_then(|s| s.as_bool(site))
            {
                Ok(b) => b,
                Err(o) => return o,
            };
            if miss {
                return Outcome::Finite(0.0);
            }
        }

        // Validate `| weight(w)` before evaluating the inner (possibly censored/truncated) density.
        let weight = if let Some(w_id) = modifier.and_then(DistModifier::weight_expr) {
            let w = match self
                .eval_expr(w_id)
                .and_then(|t| t.to_scalar(site))
                .and_then(|s| s.as_f64(site))
            {
                Ok(v) => v,
                Err(o) => return o,
            };
            if !w.is_finite() {
                return Outcome::Fault {
                    site,
                    kind: FaultKind::NaN,
                    message: "non-finite weight in distribution modifier".into(),
                };
            }
            if w < 0.0 {
                return Outcome::OutsideSupport;
            }
            Some(w)
        } else {
            None
        };

        let base = self.eval_dist_core(
            family,
            value_id,
            arg_ids,
            modifier.and_then(DistModifier::cens_bounds),
            modifier.and_then(DistModifier::trunc_bounds),
            site,
        );

        let Some(w) = weight else {
            return base;
        };
        let w_is_zero = w.to_bits() == 0.0_f64.to_bits() || w.to_bits() == (-0.0_f64).to_bits();
        match base {
            Outcome::Finite(_)
            | Outcome::Fault {
                kind: FaultKind::Infinity,
                ..
            } if w_is_zero => Outcome::Finite(0.0),
            Outcome::Finite(lp) => {
                let weighted = w * lp;
                if weighted.is_finite() {
                    Outcome::Finite(weighted)
                } else {
                    Outcome::Fault {
                        site,
                        kind: if weighted.is_nan() {
                            FaultKind::NaN
                        } else {
                            FaultKind::Infinity
                        },
                        message: "non-finite weighted log-density".into(),
                    }
                }
            }
            other => other,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_dist_core(
        &mut self,
        family: DistFamily,
        value_id: ExprId,
        arg_ids: &[ExprId],
        cens: Option<&numenomics_model::Bounds>,
        trunc: Option<&numenomics_model::Bounds>,
        site: SourceSpan,
    ) -> Outcome {
        // For censoring modifiers, evaluate bounds and args without requiring finite `value`.
        if let Some(bounds) = cens {
            let mut f_args = Vec::with_capacity(arg_ids.len());
            for &aid in arg_ids {
                match self
                    .eval_expr(aid)
                    .and_then(|t| t.to_scalar(site))
                    .and_then(|s| s.as_f64(site))
                {
                    Ok(v) => f_args.push(v),
                    Err(o) => return o,
                }
            }
            let lo = match bounds.lo {
                Some(eid) => match self
                    .eval_expr(eid)
                    .and_then(|t| t.to_scalar(site))
                    .and_then(|s| s.as_f64(site))
                {
                    Ok(v) => Some(v),
                    Err(o) => return o,
                },
                None => None,
            };
            let hi = match bounds.hi {
                Some(eid) => match self
                    .eval_expr(eid)
                    .and_then(|t| t.to_scalar(site))
                    .and_then(|s| s.as_f64(site))
                {
                    Ok(v) => Some(v),
                    Err(o) => return o,
                },
                None => None,
            };
            return scalar_dist_cens_logp(family, &f_args, lo, hi, site);
        }

        if trunc.is_some()
            && matches!(
                family,
                DistFamily::Categorical
                    | DistFamily::CategoricalLogit
                    | DistFamily::Dirichlet
                    | DistFamily::LkjCorrChol
                    | DistFamily::Multinomial
                    | DistFamily::MultinomialLogit
                    | DistFamily::DirichletMultinomial
                    | DistFamily::OrderedLogistic
                    | DistFamily::OrderedProbit
                    | DistFamily::OrderedSratio
                    | DistFamily::OrderedCratio
                    | DistFamily::OrderedAcat
                    | DistFamily::MvNormal
                    | DistFamily::MvNormalChol
                    | DistFamily::MvNormalPrec
                    | DistFamily::MvStudentT
                    | DistFamily::MvStudentTChol
            )
        {
            return Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("trunc modifier is not supported for {}", family.as_str()),
            };
        }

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
            DistFamily::LkjCorrChol => {
                let k = val_t.shape.first().copied().unwrap_or(0);
                let l = match val_t.to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let eta = match arg_ts[0].to_scalar(site).and_then(|s| s.as_f64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                lkj_corr_chol_logp(k, &l, eta, site)
            }
            DistFamily::Multinomial
            | DistFamily::MultinomialLogit
            | DistFamily::DirichletMultinomial => {
                let mut counts = Vec::with_capacity(val_t.data.len());
                for &s in &val_t.data {
                    match s.as_i64(site) {
                        Ok(v) => counts.push(v),
                        Err(o) => return o,
                    }
                }
                let param = match arg_ts[0].to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                match family {
                    DistFamily::Multinomial => multinomial_logp(&counts, &param, site),
                    DistFamily::MultinomialLogit => multinomial_logit_logp(&counts, &param, site),
                    DistFamily::DirichletMultinomial => {
                        dirichlet_multinomial_logp(&counts, &param, site)
                    }
                    _ => unreachable!(),
                }
            }
            DistFamily::OrderedLogistic
            | DistFamily::OrderedProbit
            | DistFamily::OrderedSratio
            | DistFamily::OrderedCratio
            | DistFamily::OrderedAcat => {
                let y = match val_t.to_scalar(site).and_then(|s| s.as_i64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let eta = match arg_ts[0].to_scalar(site).and_then(|s| s.as_f64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let c = match arg_ts[1].to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                match family {
                    DistFamily::OrderedLogistic => ordered_logistic_logp(y, eta, &c, site),
                    DistFamily::OrderedProbit => ordered_probit_logp(y, eta, &c, site),
                    DistFamily::OrderedSratio => ordered_sratio_logp(y, eta, &c, site),
                    DistFamily::OrderedCratio => ordered_cratio_logp(y, eta, &c, site),
                    DistFamily::OrderedAcat => ordered_acat_logp(y, eta, &c, site),
                    _ => unreachable!(),
                }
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
            DistFamily::MvStudentT | DistFamily::MvStudentTChol => {
                let x = match val_t.to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let nu = match arg_ts[0].to_scalar(site).and_then(|s| s.as_f64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let mu = if arg_ts[1].is_scalar() {
                    let m0 = match arg_ts[1].to_scalar(site).and_then(|s| s.as_f64(site)) {
                        Ok(v) => v,
                        Err(o) => return o,
                    };
                    vec![m0; x.len()]
                } else {
                    match arg_ts[1].to_f64_vec(site) {
                        Ok(v) => v,
                        Err(o) => return o,
                    }
                };
                let mat = match arg_ts[2].to_f64_vec(site) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                match family {
                    DistFamily::MvStudentT => mv_student_t_logp(&x, nu, &mu, &mat, site),
                    DistFamily::MvStudentTChol => mv_student_t_chol_logp(&x, nu, &mu, &mat, site),
                    _ => unreachable!(),
                }
            }
            _ => {
                let x = match val_t.to_scalar(site).and_then(|s| s.as_f64(site)) {
                    Ok(v) => v,
                    Err(o) => return o,
                };
                let mut f_args = Vec::with_capacity(arg_ts.len());
                for t in &arg_ts {
                    match t.to_scalar(site).and_then(|s| s.as_f64(site)) {
                        Ok(v) => f_args.push(v),
                        Err(o) => return o,
                    }
                }
                if let Some(bounds) = trunc {
                    let lo = match bounds.lo {
                        Some(eid) => match self
                            .eval_expr(eid)
                            .and_then(|t| t.to_scalar(site))
                            .and_then(|s| s.as_f64(site))
                        {
                            Ok(v) => Some(v),
                            Err(o) => return o,
                        },
                        None => None,
                    };
                    let hi = match bounds.hi {
                        Some(eid) => match self
                            .eval_expr(eid)
                            .and_then(|t| t.to_scalar(site))
                            .and_then(|s| s.as_f64(site))
                        {
                            Ok(v) => Some(v),
                            Err(o) => return o,
                        },
                        None => None,
                    };
                    scalar_dist_trunc_logp(family, x, &f_args, lo, hi, site)
                } else {
                    scalar_dist_logp(family, x, &f_args, site)
                }
            }
        }
    }

    fn eval_logquad_instance(
        &mut self,
        block: &[VarId],
        precision: &LinOp,
        linear_id: ExprId,
        const_id: ExprId,
        site: SourceSpan,
    ) -> Outcome {
        let mut x = Vec::new();
        for &vid in block {
            let Some(t) = self.vars.get(&vid) else {
                return Outcome::Fault {
                    site,
                    kind: FaultKind::MissingBinding,
                    message: format!("missing LogQuad block var {vid:?}"),
                };
            };
            match t.to_f64_vec(site) {
                Ok(vs) => x.extend(vs),
                Err(o) => return o,
            }
        }
        let p_tensor = match self.materialize_linop(precision, site, None) {
            Ok(t) => t,
            Err(o) => return o,
        };
        let p_mat = match p_tensor.to_f64_vec(site) {
            Ok(v) => v,
            Err(o) => return o,
        };
        let b_vec = match self.eval_expr(linear_id).and_then(|t| t.to_f64_vec(site)) {
            Ok(v) => v,
            Err(o) => return o,
        };
        let c = match self
            .eval_expr(const_id)
            .and_then(|t| t.to_scalar(site))
            .and_then(|s| s.as_f64(site))
        {
            Ok(v) => v,
            Err(o) => return o,
        };
        let n = x.len();
        if p_mat.len() != n * n || b_vec.len() != n {
            return Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: "LogQuad block / precision / linear length mismatch".into(),
            };
        }
        let mut quad = 0.0;
        let mut lin = 0.0;
        for i in 0..n {
            lin += b_vec[i] * x[i];
            let mut px_i = 0.0;
            for j in 0..n {
                px_i += p_mat[i * n + j] * x[j];
            }
            quad += x[i] * px_i;
        }
        let res = -0.5 * quad + lin + c;
        if res.is_finite() {
            Outcome::Finite(res)
        } else {
            Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: "non-finite LogQuad log-density".into(),
            }
        }
    }

    fn eval_table_instance(
        &mut self,
        finite_vars: &[VarId],
        logits_id: ExprId,
        site: SourceSpan,
    ) -> Outcome {
        let mut cur = match self.eval_expr(logits_id) {
            Ok(t) => t,
            Err(o) => return o,
        };
        for &vid in finite_vars {
            let Some(val_t) = self.vars.get(&vid).cloned() else {
                return Outcome::Fault {
                    site,
                    kind: FaultKind::MissingBinding,
                    message: format!("missing Table finite var {vid:?}"),
                };
            };
            let Some(&dim) = cur.dims.first() else {
                return Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: "Table logits tensor rank smaller than finite_vars".into(),
                };
            };
            cur = match cur.gather(dim, 0, &val_t, site) {
                Ok(t) => t,
                Err(o) => return o,
            };
        }
        match cur.to_scalar(site).and_then(|s| s.as_f64(site)) {
            Ok(v) if v.is_finite() => Outcome::Finite(v),
            Ok(_) => Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: "non-finite Table logit".into(),
            },
            Err(o) => o,
        }
    }

    /// Evaluates an expression node in the current context.
    ///
    /// # Errors
    /// Returns [`Outcome`] on unbound variables, domain/dimension faults, or unsupported ops.
    pub fn eval_expr(&mut self, id: ExprId) -> Result<Tensor, Outcome> {
        self.eval_expr_inner(id, None)
    }

    /// Evaluates an expression node, delegating unregistered [`ExprKind::Call`] kernels
    /// (such as `<family>_rng` generated-quantity calls) to `custom_kernel`, which also
    /// receives the active enclosing plate/scan coordinates.
    ///
    /// # Errors
    /// Returns [`Outcome`] on unbound variables, domain/dimension faults, or unsupported ops.
    pub fn eval_expr_with_kernel<F>(
        &mut self,
        id: ExprId,
        mut custom_kernel: F,
    ) -> Result<Tensor, Outcome>
    where
        F: FnMut(
            ExprId,
            &str,
            &[Tensor],
            &BTreeMap<DimId, usize>,
            SourceSpan,
        ) -> Option<Result<Tensor, Outcome>>,
    {
        self.eval_expr_inner(id, Some(&mut custom_kernel))
    }

    fn expr_depends_on_param(&self, id: ExprId, depth: usize) -> bool {
        if depth > 64 {
            return true;
        }
        let Some(node) = self.model.exprs.get(id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } => match *atom {
                Atom::Ref(vid) => self.model.var(vid).is_some_and(|var| match var.kind {
                    VarKind::Param => true,
                    VarKind::Data => false,
                    VarKind::Deterministic => {
                        var.ty.stage >= numenomics_model::Stage::Param
                            || var
                                .init
                                .is_some_and(|e| self.expr_depends_on_param(e, depth + 1))
                    }
                    VarKind::Local => var.ty.stage >= numenomics_model::Stage::Param,
                }),
                Atom::Const(_) | Atom::Fill { .. } | Atom::PlateIndex(_) => false,
            },
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => args
                .iter()
                .any(|&a| self.expr_depends_on_param(a, depth + 1)),
            ExprKind::Reduce { arg, .. } => self.expr_depends_on_param(*arg, depth + 1),
            ExprKind::Gather { source, index, .. } => {
                self.expr_depends_on_param(*source, depth + 1)
                    || self.expr_depends_on_param(*index, depth + 1)
            }
            ExprKind::Contract { inputs, .. } => inputs
                .iter()
                .any(|&(e, _)| self.expr_depends_on_param(e, depth + 1)),
            ExprKind::Scan { init, body, .. } => {
                self.expr_depends_on_param(*init, depth + 1)
                    || self.expr_depends_on_param(*body, depth + 1)
            }
            ExprKind::LinOp(_) => true,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_expr_inner(
        &mut self,
        id: ExprId,
        mut custom_kernel: Option<&mut KernelHook<'_>>,
    ) -> Result<Tensor, Outcome> {
        let node = self
            .model
            .exprs
            .get(id)
            .ok_or_else(|| Outcome::Fault {
                site: SourceSpan::SYNTHETIC,
                kind: FaultKind::UnsupportedOperation,
                message: format!("unknown expr {id:?}"),
            })?
            .clone();
        let site = node.span;

        match node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => Ok(Tensor::scalar(literal_to_scalar(lit))),
                Atom::Fill { value } => {
                    let out_dims = filter_sliced_dims(&dims, &self.slice_coords);
                    let shape: Vec<usize> = out_dims.iter().map(|d| self.dim_sizes[d]).collect();
                    let n: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    Ok(Tensor {
                        dims: out_dims,
                        shape,
                        data: vec![literal_to_scalar(value); n],
                    })
                }
                Atom::Ref(vid) => {
                    let t = self.vars.get(&vid).ok_or_else(|| Outcome::Fault {
                        site,
                        kind: FaultKind::MissingBinding,
                        message: format!("unbound variable {vid:?}"),
                    })?;
                    Ok(slice_tensor(t, &self.slice_coords))
                }
                Atom::PlateIndex(dim) => {
                    let idx = *self.plate_indices.get(&dim).ok_or_else(|| Outcome::Fault {
                        site,
                        kind: FaultKind::MissingBinding,
                        message: format!("plate index for {dim:?} evaluated outside plate"),
                    })?;
                    #[allow(clippy::cast_possible_wrap)]
                    Ok(Tensor::scalar(Scalar::Int(idx as i64)))
                }
            },
            ExprKind::Map { op, args } => self.eval_map(op, &args, site, custom_kernel),
            ExprKind::Reduce { op, arg, dims } => {
                let saved: Vec<(DimId, Vec<usize>)> = dims
                    .iter()
                    .filter_map(|d| self.slice_coords.remove(d).map(|c| (*d, c)))
                    .collect();
                let res = self.eval_expr_inner(arg, custom_kernel);
                for (d, c) in saved {
                    self.slice_coords.insert(d, c);
                }
                let reduced = res?.reduce_with_opts(op, &dims, site, self.allow_log_zero)?;
                Ok(slice_tensor(&reduced, &self.slice_coords))
            }
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                // Zero-clone fast path when gathering directly from a variable with no active slice.
                if self.slice_coords.is_empty()
                    && let Some(ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        ..
                    }) = self.model.exprs.get(source).map(|n| &n.kind)
                {
                    let vid = *vid;
                    let idx = self.eval_expr_inner(index, custom_kernel)?;
                    let src = self.vars.get(&vid).ok_or_else(|| Outcome::Fault {
                        site,
                        kind: FaultKind::MissingBinding,
                        message: format!("unbound variable {vid:?}"),
                    })?;
                    return src.gather(dim, axis, &idx, site);
                }
                let saved = self.slice_coords.remove(&dim);
                let src_res = self.eval_expr_inner(source, custom_kernel.as_deref_mut());
                if let Some(c) = saved {
                    self.slice_coords.insert(dim, c);
                }
                let src = src_res?;
                let idx = self.eval_expr_inner(index, custom_kernel)?;
                let gathered = src.gather(dim, axis, &idx, site)?;
                Ok(slice_tensor(&gathered, &self.slice_coords))
            }
            ExprKind::Contract { inputs, output } => {
                let saved = std::mem::take(&mut self.slice_coords);
                let res = (|| {
                    let mut evaluated = Vec::with_capacity(inputs.len());
                    for (eid, labels) in &inputs {
                        evaluated.push((
                            self.eval_expr_inner(*eid, custom_kernel.as_deref_mut())?,
                            labels.as_slice(),
                        ));
                    }
                    let refs: Vec<(&Tensor, &[u8])> =
                        evaluated.iter().map(|(t, l)| (t, *l)).collect();
                    eval_contract(&refs, &output, site)
                })();
                self.slice_coords = saved;
                Ok(slice_tensor(&res?, &self.slice_coords))
            }
            ExprKind::LinOp(op) => {
                let saved = std::mem::take(&mut self.slice_coords);
                let res = self.materialize_linop(&op, site, custom_kernel);
                self.slice_coords = saved;
                Ok(slice_tensor(&res?, &self.slice_coords))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => {
                let saved_slices = std::mem::take(&mut self.slice_coords);
                let target_step = if output == ScanOutput::All {
                    saved_slices.get(&seq_dim).and_then(|v| v.first().copied())
                } else {
                    None
                };
                let res = (|| {
                    let len = self.dim_sizes[&seq_dim];
                    let mut carry = self.eval_expr_inner(init, custom_kernel.as_deref_mut())?;
                    // Causal prefix optimization: when `ScanOutput::All` is sliced at `seq_dim = k`,
                    // axis 0 is always `seq_dim` so step `k` only depends on steps `0..=k` and
                    // must not fault on unused later steps `k + 1..len`.
                    let causal_stop = target_step.filter(|&t| t < len);
                    let run_len = causal_stop.map_or(len, |t| t + 1);
                    let prev_plate = self.plate_indices.get(&seq_dim).copied();
                    let prev_carry = self.vars.get(&carry_var).cloned();
                    let mut all_steps = if output == ScanOutput::All && causal_stop.is_none() {
                        Vec::with_capacity(len * carry.data.len())
                    } else {
                        Vec::new()
                    };
                    // Execute the scan loop in a fallible closure so `carry_var` and
                    // `plate_indices[seq_dim]` are restored on every exit path, including faults.
                    let loop_res: Result<Tensor, Outcome> = (|| {
                        for t in 0..run_len {
                            self.plate_indices.insert(seq_dim, t);
                            self.vars.insert(carry_var, carry);
                            carry = self.eval_expr_inner(body, custom_kernel.as_deref_mut())?;
                            if output == ScanOutput::All && causal_stop.is_none() {
                                all_steps.extend_from_slice(&carry.data);
                            }
                        }
                        Ok(carry)
                    })();
                    if let Some(old_carry) = prev_carry {
                        self.vars.insert(carry_var, old_carry);
                    } else {
                        self.vars.remove(&carry_var);
                    }
                    if let Some(old) = prev_plate {
                        self.plate_indices.insert(seq_dim, old);
                    } else {
                        self.plate_indices.remove(&seq_dim);
                    }
                    let carry = loop_res?;
                    if causal_stop.is_some() {
                        Ok((carry, true))
                    } else if output == ScanOutput::All {
                        let mut out_dims = vec![seq_dim];
                        out_dims.extend_from_slice(&carry.dims);
                        let mut out_shape = vec![len];
                        out_shape.extend_from_slice(&carry.shape);
                        Ok((
                            Tensor {
                                dims: out_dims,
                                shape: out_shape,
                                data: all_steps,
                            },
                            false,
                        ))
                    } else {
                        Ok((carry, false))
                    }
                })();
                self.slice_coords = saved_slices;
                let (tensor, already_sliced_seq) = res?;
                if already_sliced_seq {
                    let popped = pop_front_slice_coord(&mut self.slice_coords, seq_dim);
                    let out = slice_tensor(&tensor, &self.slice_coords);
                    if let Some(v) = popped {
                        push_front_slice_coord(&mut self.slice_coords, seq_dim, v);
                    }
                    Ok(out)
                } else {
                    Ok(slice_tensor(&tensor, &self.slice_coords))
                }
            }
            ExprKind::Call { kernel, args } => {
                let saved_slices = std::mem::take(&mut self.slice_coords);
                let res = (|| {
                    if is_ode_kernel(&kernel.0) {
                        let active = [
                            args.first()
                                .is_some_and(|&a| self.expr_depends_on_param(a, 0)),
                            args.get(3)
                                .is_some_and(|&a| self.expr_depends_on_param(a, 0)),
                        ];
                        let mut evaluated = Vec::with_capacity(args.len());
                        for a in args {
                            evaluated.push(self.eval_expr_inner(a, custom_kernel.as_deref_mut())?);
                        }
                        crate::ode::eval_ode_kernel_with_active(&kernel.0, &evaluated, active, site)
                    } else if let Some((stiff, ode_id)) = parse_user_ode_kernel(&kernel.0) {
                        self.eval_user_ode(&kernel.0, stiff, ode_id, &args, site)
                    } else if let Some(alg_id) = parse_user_algebra_kernel(&kernel.0) {
                        self.eval_user_algebra(&kernel.0, alg_id, &args, site)
                    } else if kernel.0 == VEC_LIKE_KERNEL {
                        if args.len() < 2 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{VEC_LIKE_KERNEL}` expects template vector and at least 1 element"
                                ),
                            });
                        }
                        let tmpl = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        if tmpl.dims.len() != 1 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{VEC_LIKE_KERNEL}` template must be 1D, got shape {:?}",
                                    tmpl.shape
                                ),
                            });
                        }
                        let expected_len = tmpl.shape[0];
                        if args.len() - 1 != expected_len {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{VEC_LIKE_KERNEL}` expected {expected_len} element(s), got {}",
                                    args.len() - 1
                                ),
                            });
                        }
                        let mut data = Vec::with_capacity(expected_len);
                        for &a in &args[1..] {
                            let s = self
                                .eval_expr_inner(a, custom_kernel.as_deref_mut())?
                                .to_scalar(site)?;
                            data.push(Scalar::Real(s.as_f64(site)?));
                        }
                        Ok(Tensor {
                            dims: tmpl.dims,
                            shape: tmpl.shape,
                            data,
                        })
                    } else if kernel.0 == SCATTER_KERNEL {
                        if args.len() != 3 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{SCATTER_KERNEL}` expects 3 arguments, got {}",
                                    args.len()
                                ),
                            });
                        }
                        let base = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        let indices =
                            self.eval_expr_inner(args[1], custom_kernel.as_deref_mut())?;
                        let values = self.eval_expr_inner(args[2], custom_kernel.as_deref_mut())?;
                        if base.dims.len() != 1 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{SCATTER_KERNEL}` base must be 1D, got shape {:?}",
                                    base.shape
                                ),
                            });
                        }
                        if indices.data.len() != values.data.len() {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{SCATTER_KERNEL}` indices len {} != values len {}",
                                    indices.data.len(),
                                    values.data.len()
                                ),
                            });
                        }
                        let len = base.shape[0];
                        let all_int = base.data.iter().all(|s| matches!(s, Scalar::Int(_)))
                            && values.data.iter().all(|s| matches!(s, Scalar::Int(_)));
                        let mut out: Vec<Scalar> = if all_int {
                            base.data
                        } else {
                            base.data
                                .iter()
                                .map(|s| s.as_f64(site).map(Scalar::Real))
                                .collect::<Result<Vec<_>, _>>()?
                        };
                        for (idx_s, val_s) in indices.data.iter().zip(&values.data) {
                            let raw_idx = idx_s.as_i64(site)?;
                            let Ok(idx) = usize::try_from(raw_idx) else {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::IndexOutOfBounds,
                                    message: format!(
                                        "`{SCATTER_KERNEL}` negative index {raw_idx} out of bounds for len {len}"
                                    ),
                                });
                            };
                            if idx >= len {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::IndexOutOfBounds,
                                    message: format!(
                                        "`{SCATTER_KERNEL}` index {idx} out of bounds for len {len}"
                                    ),
                                });
                            }
                            out[idx] = if all_int {
                                *val_s
                            } else {
                                Scalar::Real(val_s.as_f64(site)?)
                            };
                        }
                        Ok(Tensor {
                            dims: base.dims,
                            shape: base.shape,
                            data: out,
                        })
                    } else if kernel.0 == QR_THIN_Q_KERNEL
                        || kernel.0 == QR_THIN_R_KERNEL
                        || kernel.0 == THIN_QR_Q_AST_KERNEL
                        || kernel.0 == THIN_QR_R_AST_INV_KERNEL
                        || kernel.0 == THIN_QR_LOG_ABS_DET_INV_KERNEL
                    {
                        if args.len() != 1 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{}` expects 1 matrix argument, got {}",
                                    kernel.0,
                                    args.len()
                                ),
                            });
                        }
                        let mat = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        if mat.dims.len() != 2 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{}` requires a 2D matrix, got shape {:?}",
                                    kernel.0, mat.shape
                                ),
                            });
                        }
                        let raw: Vec<f64> = mat
                            .data
                            .iter()
                            .map(|s| s.as_f64(site))
                            .collect::<Result<Vec<_>, _>>()?;
                        let (q, r) = qr_thin_ref(mat.shape[0], mat.shape[1], &raw, site)?;
                        if kernel.0 == QR_THIN_Q_KERNEL {
                            Ok(Tensor {
                                dims: mat.dims,
                                shape: mat.shape,
                                data: q.into_iter().map(Scalar::Real).collect(),
                            })
                        } else if kernel.0 == QR_THIN_R_KERNEL {
                            let k_dim = mat.dims[1];
                            let k_len = mat.shape[1];
                            Ok(Tensor {
                                dims: vec![k_dim, k_dim],
                                shape: vec![k_len, k_len],
                                data: r.into_iter().map(Scalar::Real).collect(),
                            })
                        } else {
                            if mat.shape[0] < 2 {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DimensionMismatch,
                                    message: format!(
                                        "`{}` requires N >= 2, got {}",
                                        kernel.0, mat.shape[0]
                                    ),
                                });
                            }
                            #[allow(clippy::cast_precision_loss)]
                            let c = ((mat.shape[0] - 1) as f64).sqrt();
                            let p = mat.shape[1];
                            if kernel.0 == THIN_QR_Q_AST_KERNEL {
                                Ok(Tensor {
                                    dims: mat.dims,
                                    shape: mat.shape,
                                    data: q.into_iter().map(|v| Scalar::Real(c * v)).collect(),
                                })
                            } else {
                                let r_ast: Vec<f64> = r.into_iter().map(|v| v / c).collect();
                                if kernel.0 == THIN_QR_LOG_ABS_DET_INV_KERNEL {
                                    let mut log_det = 0.0_f64;
                                    for i in 0..p {
                                        log_det -= r_ast[i * p + i].abs().ln();
                                    }
                                    Ok(Tensor::scalar(Scalar::Real(log_det)))
                                } else {
                                    let r_ast_inv = matrix_inverse_ref(p, &r_ast, site)?;
                                    let k_dim = mat.dims[1];
                                    Ok(Tensor {
                                        dims: vec![k_dim, k_dim],
                                        shape: vec![p, p],
                                        data: r_ast_inv.into_iter().map(Scalar::Real).collect(),
                                    })
                                }
                            }
                        }
                    } else if kernel.0 == HELMERT_COLLAPSED_PRIOR_KERNEL {
                        if args.len() != 5 && args.len() != 6 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{HELMERT_COLLAPSED_PRIOR_KERNEL}` expects 5 or 6 arguments, got {}",
                                    args.len()
                                ),
                            });
                        }
                        let mu_eff = self
                            .eval_expr_inner(args[0], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let u_zs_t = self.eval_expr_inner(args[1], custom_kernel.as_deref_mut())?;
                        let u_zs = u_zs_t.to_f64_vec(site)?;
                        let mu_0 = self
                            .eval_expr_inner(args[2], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let tau_0 = self
                            .eval_expr_inner(args[3], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let sigma = self
                            .eval_expr_inner(args[4], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let non_centered_zs = args.len() == 6
                            && self
                                .eval_expr_inner(args[5], custom_kernel.as_deref_mut())?
                                .to_scalar(site)?
                                .as_f64(site)?
                                != 0.0;
                        let k = u_zs.len();
                        if !(tau_0 > 0.0 && tau_0.is_finite() && sigma > 0.0 && sigma.is_finite()) {
                            return Err(Outcome::OutsideSupport);
                        }
                        let ln_2pi = (2.0 * std::f64::consts::PI).ln();
                        if k == 0 {
                            let v_tot = tau_0 * tau_0;
                            let lp_mu = -0.5 * (ln_2pi + v_tot.ln())
                                - 0.5 * (mu_eff - mu_0) * (mu_eff - mu_0) / v_tot;
                            return Ok(Tensor::scalar(Scalar::Real(lp_mu)));
                        }
                        #[allow(clippy::cast_precision_loss)]
                        let k_f = k as f64;
                        let v_tot = tau_0 * tau_0 + (sigma * sigma) / k_f;
                        let lp_mu = -0.5 * (ln_2pi + v_tot.ln())
                            - 0.5 * (mu_eff - mu_0) * (mu_eff - mu_0) / v_tot;
                        let lp_v = if k == 1 {
                            0.0
                        } else {
                            #[allow(clippy::cast_precision_loss)]
                            let g_f = (k - 1) as f64;
                            let sum_sq: f64 = u_zs.iter().map(|v| v * v).sum();
                            if non_centered_zs {
                                -0.5 * g_f * ln_2pi - 0.5 * sum_sq
                            } else {
                                -0.5 * g_f * ln_2pi
                                    - g_f * sigma.ln()
                                    - 0.5 * sum_sq / (sigma * sigma)
                            }
                        };
                        Ok(Tensor::scalar(Scalar::Real(lp_mu + lp_v)))
                    } else if kernel.0 == HELMERT_ZERO_MEAN_PRIOR_KERNEL {
                        if args.len() != 2 && args.len() != 3 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` expects 2 or 3 arguments, got {}",
                                    args.len()
                                ),
                            });
                        }
                        let u_zs_t = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        let u_zs = u_zs_t.to_f64_vec(site)?;
                        let sigma = self
                            .eval_expr_inner(args[1], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let non_centered_zs = args.len() == 3
                            && self
                                .eval_expr_inner(args[2], custom_kernel.as_deref_mut())?
                                .to_scalar(site)?
                                .as_f64(site)?
                                != 0.0;
                        if !(sigma > 0.0 && sigma.is_finite()) {
                            return Err(Outcome::OutsideSupport);
                        }
                        let k = u_zs.len();
                        let lp_v = if k <= 1 {
                            0.0
                        } else {
                            let ln_2pi = (2.0 * std::f64::consts::PI).ln();
                            #[allow(clippy::cast_precision_loss)]
                            let g_f = (k - 1) as f64;
                            let sum_sq: f64 = u_zs.iter().map(|v| v * v).sum();
                            if non_centered_zs {
                                -0.5 * g_f * ln_2pi - 0.5 * sum_sq
                            } else {
                                -0.5 * g_f * ln_2pi
                                    - g_f * sigma.ln()
                                    - 0.5 * sum_sq / (sigma * sigma)
                            }
                        };
                        Ok(Tensor::scalar(Scalar::Real(lp_v)))
                    } else if kernel.0 == CIRCULANT_GP_WHITEN_KERNEL {
                        if args.len() != 10 && args.len() != 11 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{CIRCULANT_GP_WHITEN_KERNEL}` expects 10 or 11 arguments, got {}",
                                    args.len()
                                ),
                            });
                        }
                        let w_t = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        let x_t = self.eval_expr_inner(args[1], custom_kernel.as_deref_mut())?;
                        let alpha = self
                            .eval_expr_inner(args[2], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let rho = self
                            .eval_expr_inner(args[3], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let jitter = self
                            .eval_expr_inner(args[4], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?;
                        let k_tag = self
                            .eval_expr_inner(args[5], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_i64(site)?;
                        let m1_raw = self
                            .eval_expr_inner(args[6], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_i64(site)?;
                        let m2_raw = self
                            .eval_expr_inner(args[7], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_i64(site)?;
                        let n1_raw = self
                            .eval_expr_inner(args[8], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_i64(site)?;
                        let n2_raw = self
                            .eval_expr_inner(args[9], custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_i64(site)?;

                        if !(alpha > 0.0 && alpha.is_finite() && rho > 0.0 && rho.is_finite()) {
                            return Err(Outcome::OutsideSupport);
                        }
                        if !(jitter >= 0.0 && jitter.is_finite()) {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DomainError,
                                message: format!(
                                    "`{CIRCULANT_GP_WHITEN_KERNEL}` jitter must be finite and >= 0, got {jitter}"
                                ),
                            });
                        }
                        let k_u8 = u8::try_from(k_tag).map_err(|_| Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: format!("invalid GpKernel tag {k_tag}"),
                        })?;
                        let gp_kernel = GpKernel::from_tag(k_u8).ok_or_else(|| Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: format!("unknown GpKernel tag {k_tag}"),
                        })?;
                        let stat_kernel = match gp_kernel {
                            GpKernel::Rbf => StationaryKernel::Rbf,
                            GpKernel::Matern32 => StationaryKernel::Matern32,
                            GpKernel::Matern52 => StationaryKernel::Matern52,
                            GpKernel::OrnsteinUhlenbeck => StationaryKernel::OrnsteinUhlenbeck,
                            GpKernel::Periodic => {
                                if args.len() != 11 {
                                    return Err(Outcome::Fault {
                                        site,
                                        kind: FaultKind::DimensionMismatch,
                                        message: format!(
                                            "`{CIRCULANT_GP_WHITEN_KERNEL}` Periodic kernel requires 11 arguments"
                                        ),
                                    });
                                }
                                let period = self
                                    .eval_expr_inner(args[10], custom_kernel.as_deref_mut())?
                                    .to_scalar(site)?
                                    .as_f64(site)?;
                                if !(period > 0.0 && period.is_finite()) {
                                    return Err(Outcome::OutsideSupport);
                                }
                                StationaryKernel::Periodic { period }
                            }
                            GpKernel::Linear | GpKernel::WhiteNoise => {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DomainError,
                                    message: format!(
                                        "`{CIRCULANT_GP_WHITEN_KERNEL}` unsupported kernel {gp_kernel:?}"
                                    ),
                                });
                            }
                        };
                        let m1 = usize::try_from(m1_raw).map_err(|_| Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: format!("invalid embed_m1 {m1_raw}"),
                        })?;
                        let m2 = usize::try_from(m2_raw).map_err(|_| Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: format!("invalid embed_m2 {m2_raw}"),
                        })?;
                        let grid_n1 = usize::try_from(n1_raw).map_err(|_| Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: format!("invalid grid_n1 {n1_raw}"),
                        })?;
                        let grid_n2 = usize::try_from(n2_raw).map_err(|_| Outcome::Fault {
                            site,
                            kind: FaultKind::DomainError,
                            message: format!("invalid grid_n2 {n2_raw}"),
                        })?;
                        let w_vals = w_t.to_f64_vec(site)?;
                        let x_vals = x_t.to_f64_vec(site)?;
                        let Some(&latent_dim) = x_t.dims.first() else {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{CIRCULANT_GP_WHITEN_KERNEL}` inputs X must have at least 1 dimension"
                                ),
                            });
                        };
                        let d = x_t.shape[0];
                        let cfg = CirculantConfig::non_periodic();
                        let map_circ_err = |e: CirculantError| match e {
                            CirculantError::EmbeddingNotPsd { .. } => Outcome::Fault {
                                site,
                                kind: FaultKind::NonPositiveDefinite,
                                message: e.to_string(),
                            },
                            other => Outcome::Fault {
                                site,
                                kind: FaultKind::DomainError,
                                message: other.to_string(),
                            },
                        };
                        let mut f_out = vec![0.0_f64; d];
                        if m2 == 0 {
                            if grid_n2 != 0 || grid_n1 != d {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DimensionMismatch,
                                    message: format!(
                                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 1D bound grid D={d} != witness ({grid_n1}, {grid_n2})"
                                    ),
                                });
                            }
                            if (x_t.shape.as_slice() != [d] && x_t.shape.as_slice() != [d, 1])
                                || x_vals.len() != d
                            {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DimensionMismatch,
                                    message: format!(
                                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 1D inputs X must have shape [{d}] or [{d}, 1] (len {d}), got shape {:?} (len {})",
                                        x_t.shape,
                                        x_vals.len()
                                    ),
                                });
                            }
                            if w_vals.len() != m1 {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DimensionMismatch,
                                    message: format!(
                                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 1D w len {} != m1={m1}",
                                        w_vals.len()
                                    ),
                                });
                            }
                            let spacing =
                                validate_uniform_grid_1d(&x_vals, cfg.grid_rtol, cfg.grid_atol)
                                    .map_err(map_circ_err)?;
                            let emb = CirculantEmbedding1D::from_uniform_fixed_embed(
                                d,
                                m1,
                                spacing,
                                stat_kernel,
                                alpha,
                                rho,
                                jitter,
                                false,
                                cfg.min_eig_tol,
                            )
                            .map_err(map_circ_err)?;
                            let mut scratch = emb.make_scratch();
                            emb.forward_into(&w_vals, &mut f_out, &mut scratch);
                        } else {
                            if x_t.shape.as_slice() != [d, 2]
                                || d.checked_mul(2) != Some(x_vals.len())
                            {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DimensionMismatch,
                                    message: format!(
                                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 2D inputs X must have shape [{d}, 2] (len {}), got shape {:?} (len {})",
                                        d.saturating_mul(2),
                                        x_t.shape,
                                        x_vals.len()
                                    ),
                                });
                            }
                            if w_vals.len() != m1.saturating_mul(m2) {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DimensionMismatch,
                                    message: format!(
                                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 2D w len {} != m1*m2={}",
                                        w_vals.len(),
                                        m1.saturating_mul(m2)
                                    ),
                                });
                            }
                            let (n1, n2, hx, hy) = detect_uniform_grid_2d_row_major(
                                &x_vals,
                                cfg.grid_rtol,
                                cfg.grid_atol,
                            )
                            .map_err(map_circ_err)?;
                            if n1 != grid_n1 || n2 != grid_n2 || n1.checked_mul(n2) != Some(d) {
                                return Err(Outcome::Fault {
                                    site,
                                    kind: FaultKind::DimensionMismatch,
                                    message: format!(
                                        "`{CIRCULANT_GP_WHITEN_KERNEL}` 2D bound grid ({n1}x{n2}, D={d}) != witness ({grid_n1}x{grid_n2})"
                                    ),
                                });
                            }
                            let emb = CirculantEmbedding2D::from_uniform_fixed_embed(
                                n1,
                                n2,
                                m1,
                                m2,
                                hx,
                                hy,
                                stat_kernel,
                                alpha,
                                rho,
                                jitter,
                                false,
                                cfg.min_eig_tol,
                            )
                            .map_err(map_circ_err)?;
                            let mut scratch = emb.make_scratch();
                            emb.forward_into(&w_vals, &mut f_out, &mut scratch);
                        }
                        Ok(Tensor::from_f64(vec![latent_dim], vec![d], &f_out))
                    } else if kernel.0 == PARTIAL_CENTER_FWD_KERNEL {
                        if args.len() < 4 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{PARTIAL_CENTER_FWD_KERNEL}` expects at least 4 arguments, got {}",
                                    args.len()
                                ),
                            });
                        }
                        let loc_t = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        let scale_t =
                            self.eval_expr_inner(args[1], custom_kernel.as_deref_mut())?;
                        let z_t = self.eval_expr_inner(args[2], custom_kernel.as_deref_mut())?;
                        let loc_v = loc_t.to_f64_vec(site)?;
                        let scale_v = scale_t.to_f64_vec(site)?;
                        let z_v = z_t.to_f64_vec(site)?;
                        let mut alphas = Vec::with_capacity(args.len() - 3);
                        for &a_expr in &args[3..] {
                            alphas.push(
                                self.eval_expr_inner(a_expr, custom_kernel.as_deref_mut())?
                                    .to_scalar(site)?
                                    .as_f64(site)?,
                            );
                        }
                        let g_len = z_v.len();
                        if alphas.len() != 1 && alphas.len() != g_len {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{PARTIAL_CENTER_FWD_KERNEL}` alpha len {} != 1 or {g_len}",
                                    alphas.len()
                                ),
                            });
                        }
                        let mut out = Vec::with_capacity(g_len);
                        for g in 0..g_len {
                            let mu_g = if loc_v.len() == 1 { loc_v[0] } else { loc_v[g] };
                            let s_g = if scale_v.len() == 1 {
                                scale_v[0]
                            } else {
                                scale_v[g]
                            };
                            if !(s_g > 0.0 && s_g.is_finite()) {
                                return Err(Outcome::OutsideSupport);
                            }
                            let alpha_g = if alphas.len() == 1 {
                                alphas[0]
                            } else {
                                alphas[g]
                            };
                            #[allow(clippy::float_cmp)]
                            let scale_pow = if alpha_g == 0.0 {
                                1.0
                            } else if alpha_g == 1.0 {
                                s_g
                            } else {
                                s_g.powf(alpha_g)
                            };
                            out.push(Scalar::Real(mu_g + scale_pow * z_v[g]));
                        }
                        Ok(Tensor {
                            dims: z_t.dims,
                            shape: z_t.shape,
                            data: out,
                        })
                    } else if kernel.0 == PARTIAL_CENTER_PRIOR_KERNEL {
                        if args.len() < 3 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` expects at least 3 arguments, got {}",
                                    args.len()
                                ),
                            });
                        }
                        let z_t = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        let scale_t =
                            self.eval_expr_inner(args[1], custom_kernel.as_deref_mut())?;
                        let z_v = z_t.to_f64_vec(site)?;
                        let scale_v = scale_t.to_f64_vec(site)?;
                        let mut alphas = Vec::with_capacity(args.len() - 2);
                        for &a_expr in &args[2..] {
                            alphas.push(
                                self.eval_expr_inner(a_expr, custom_kernel.as_deref_mut())?
                                    .to_scalar(site)?
                                    .as_f64(site)?,
                            );
                        }
                        let g_len = z_v.len();
                        if alphas.len() != 1 && alphas.len() != g_len {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` alpha len {} != 1 or {g_len}",
                                    alphas.len()
                                ),
                            });
                        }
                        let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
                        let mut lp = 0.0_f64;
                        for g in 0..g_len {
                            let s_g = if scale_v.len() == 1 {
                                scale_v[0]
                            } else {
                                scale_v[g]
                            };
                            if !(s_g > 0.0 && s_g.is_finite()) {
                                return Err(Outcome::OutsideSupport);
                            }
                            let alpha_g = if alphas.len() == 1 {
                                alphas[0]
                            } else {
                                alphas[g]
                            };
                            let one_m_a = 1.0 - alpha_g;
                            #[allow(clippy::float_cmp)]
                            let prior_sd = if one_m_a == 0.0 {
                                1.0
                            } else if one_m_a == 1.0 {
                                s_g
                            } else {
                                s_g.powf(one_m_a)
                            };
                            let ratio = z_v[g] / prior_sd;
                            lp += -half_ln_2pi - one_m_a * s_g.ln() - 0.5 * ratio * ratio;
                        }
                        Ok(Tensor::scalar(Scalar::Real(lp)))
                    } else if kernel.0 == MATRIX_INVERSE_KERNEL {
                        if args.len() != 1 {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{MATRIX_INVERSE_KERNEL}` expects 1 square matrix argument, got {}",
                                    args.len()
                                ),
                            });
                        }
                        let mat = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
                        if mat.dims.len() != 2 || mat.shape[0] != mat.shape[1] {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "`{MATRIX_INVERSE_KERNEL}` requires a 2D square matrix, got shape {:?}",
                                    mat.shape
                                ),
                            });
                        }
                        let raw: Vec<f64> = mat
                            .data
                            .iter()
                            .map(|s| s.as_f64(site))
                            .collect::<Result<Vec<_>, _>>()?;
                        let inv = matrix_inverse_ref(mat.shape[0], &raw, site)?;
                        Ok(Tensor {
                            dims: mat.dims,
                            shape: mat.shape,
                            data: inv.into_iter().map(Scalar::Real).collect(),
                        })
                    } else if let Some(density) = DensityKernel::from_name(&kernel.0) {
                        let mut evaluated = Vec::with_capacity(args.len());
                        for a in args {
                            evaluated.push(self.eval_expr_inner(a, custom_kernel.as_deref_mut())?);
                        }
                        eval_density_kernel(density, &evaluated, site)
                    } else if let Some(linalg) = LinalgKernel::from_name(&kernel.0) {
                        let mut evaluated = Vec::with_capacity(args.len());
                        for a in args {
                            evaluated.push(self.eval_expr_inner(a, custom_kernel.as_deref_mut())?);
                        }
                        eval_linalg_kernel(linalg, &evaluated, site)
                    } else if custom_kernel.is_some() {
                        let mut evaluated = Vec::with_capacity(args.len());
                        for a in args {
                            evaluated.push(self.eval_expr_inner(a, custom_kernel.as_deref_mut())?);
                        }
                        if let Some(res) = custom_kernel.and_then(|hook| {
                            hook(id, &kernel.0, &evaluated, &self.plate_indices, site)
                        }) {
                            res
                        } else {
                            Err(Outcome::Fault {
                                site,
                                kind: FaultKind::UnsupportedOperation,
                                message: format!(
                                    "unregistered kernel call `{kernel}` in reference interpreter"
                                ),
                            })
                        }
                    } else {
                        Err(Outcome::Fault {
                            site,
                            kind: FaultKind::UnsupportedOperation,
                            message: format!(
                                "unregistered kernel call `{kernel}` in reference interpreter"
                            ),
                        })
                    }
                })();
                self.slice_coords = saved_slices;
                Ok(slice_tensor(&res?, &self.slice_coords))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_user_ode(
        &mut self,
        kernel: &str,
        stiff: bool,
        ode_id: u32,
        args: &[ExprId],
        site: SourceSpan,
    ) -> Result<Tensor, Outcome> {
        if args.len() != 3 && args.len() != 6 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "user ODE kernel `{kernel}` expects 3 or 6 arguments (y0, t0, ts[, rtol, atol, max_steps]), got {}",
                    args.len()
                ),
            });
        }
        let y0_t = self.eval_expr(args[0])?;
        let init_time_t = self.eval_expr(args[1])?;
        let grid_times_t = self.eval_expr(args[2])?;
        let (rtol, atol, max_steps) = if args.len() == 6 {
            self.eval_solver_tols(kernel, &args[3..6], site)?
        } else if stiff {
            (
                ODE_BDF_DEFAULT_RTOL,
                ODE_BDF_DEFAULT_ATOL,
                ODE_BDF_DEFAULT_MAX_STEPS,
            )
        } else {
            (
                ODE_RK45_DEFAULT_RTOL,
                ODE_RK45_DEFAULT_ATOL,
                ODE_RK45_DEFAULT_MAX_STEPS,
            )
        };
        if y0_t.dims.len() != 1 || grid_times_t.dims.len() != 1 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!("user ODE kernel `{kernel}` expects 1D y0 and ts tensors"),
            });
        }
        let state_dim = y0_t.dims[0];
        let time_dim = grid_times_t.dims[0];
        let y0 = y0_t.to_f64_vec(site)?;
        let t0 = init_time_t.to_scalar(site)?.as_f64(site)?;
        let ts = grid_times_t.to_f64_vec(site)?;
        crate::ode::validate_time_grid(t0, &ts, site)?;
        crate::ode::validate_finite_slice(&y0, "y0", kernel, site)?;

        let Some(ode_def) = self.model.user_ode(ode_id).cloned() else {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::MissingBinding,
                message: format!("missing UserOdeDef id {ode_id} for `{kernel}`"),
            });
        };
        if ode_def.stiff != stiff {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("stiffness mismatch for user ODE kernel `{kernel}`"),
            });
        }

        let prev_time = self.vars.get(&ode_def.time_var).cloned();
        let prev_state = self.vars.get(&ode_def.state_var).cloned();
        let state_shape = vec![y0.len()];
        let time_var = ode_def.time_var;
        let state_var = ode_def.state_var;
        let rhs_expr = ode_def.rhs;
        let rhs_dim = ode_def.state_dim;

        let mut eval_rhs = |t: f64, y: &[f64], dy: &mut [f64]| -> Result<(), Outcome> {
            self.vars.insert(time_var, Tensor::scalar(Scalar::Real(t)));
            self.vars.insert(
                state_var,
                Tensor::from_f64(vec![rhs_dim], state_shape.clone(), y),
            );
            let out = self.eval_expr(rhs_expr)?;
            if out.shape != state_shape {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "user ODE RHS `{kernel}` expected shape {state_shape:?}, got {:?}",
                        out.shape
                    ),
                });
            }
            for (dst, &src) in dy.iter_mut().zip(&out.data) {
                let v = src.as_f64(site)?;
                if !v.is_finite() {
                    return Err(Outcome::Fault {
                        site,
                        kind: if v.is_nan() {
                            FaultKind::NaN
                        } else {
                            FaultKind::Infinity
                        },
                        message: format!("non-finite entry from user ODE RHS `{kernel}`"),
                    });
                }
                *dst = v;
            }
            Ok(())
        };

        let result = if stiff {
            crate::ode::solve_sdirk4_general_with_tol(
                &y0,
                t0,
                &ts,
                rtol,
                atol,
                max_steps,
                site,
                &mut eval_rhs,
            )
        } else {
            crate::ode::solve_dopri5_with_tol(
                &y0,
                t0,
                &ts,
                rtol,
                atol,
                max_steps,
                site,
                &mut eval_rhs,
            )
        };

        if let Some(prev) = prev_time {
            self.vars.insert(time_var, prev);
        } else {
            self.vars.remove(&time_var);
        }
        if let Some(prev) = prev_state {
            self.vars.insert(state_var, prev);
        } else {
            self.vars.remove(&state_var);
        }

        let out_data = result?;
        Ok(Tensor::from_f64(
            vec![time_dim, state_dim],
            vec![ts.len(), y0.len()],
            &out_data,
        ))
    }

    fn eval_solver_tols(
        &mut self,
        kernel: &str,
        tol_args: &[ExprId],
        site: SourceSpan,
    ) -> Result<(f64, f64, usize), Outcome> {
        let tol1 = self.eval_expr(tol_args[0])?.to_scalar(site)?.as_f64(site)?;
        let tol2 = self.eval_expr(tol_args[1])?.to_scalar(site)?.as_f64(site)?;
        let max_steps_f = self.eval_expr(tol_args[2])?.to_scalar(site)?.as_f64(site)?;
        if !tol1.is_finite() || tol1 <= 0.0 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!(
                    "solver kernel `{kernel}` first tolerance must be finite and > 0, got {tol1}"
                ),
            });
        }
        if !tol2.is_finite() || tol2 <= 0.0 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!(
                    "solver kernel `{kernel}` second tolerance must be finite and > 0, got {tol2}"
                ),
            });
        }
        let max_safe = f64::from(u32::MAX);
        if !max_steps_f.is_finite()
            || max_steps_f < 1.0
            || max_steps_f.fract() != 0.0
            || max_steps_f > max_safe
        {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!(
                    "solver kernel `{kernel}` max_steps must be a positive integer >= 1, got {max_steps_f}"
                ),
            });
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok((tol1, tol2, max_steps_f as usize))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_user_algebra(
        &mut self,
        kernel: &str,
        alg_id: u32,
        args: &[ExprId],
        site: SourceSpan,
    ) -> Result<Tensor, Outcome> {
        if args.len() != 1 && args.len() != 4 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "algebra solver kernel `{kernel}` expects 1 or 4 arguments (y_guess[, rel_tol, f_tol, max_steps]), got {}",
                    args.len()
                ),
            });
        }
        let y_guess_t = self.eval_expr(args[0])?;
        let (rel_tol, f_tol, max_steps) = if args.len() == 4 {
            self.eval_solver_tols(kernel, &args[1..4], site)?
        } else {
            (
                ALGEBRA_SOLVER_DEFAULT_REL_TOL,
                ALGEBRA_SOLVER_DEFAULT_F_TOL,
                ALGEBRA_SOLVER_DEFAULT_MAX_STEPS,
            )
        };
        if y_guess_t.dims.len() != 1 {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!("algebra solver kernel `{kernel}` expects 1D y_guess tensor"),
            });
        }
        let state_dim = y_guess_t.dims[0];
        let y_guess = y_guess_t.to_f64_vec(site)?;
        crate::ode::validate_finite_slice(&y_guess, "y_guess", kernel, site)?;

        let Some(alg_def) = self.model.user_algebra(alg_id).cloned() else {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::MissingBinding,
                message: format!("missing UserAlgebraDef id {alg_id} for `{kernel}`"),
            });
        };

        let prev_state = self.vars.get(&alg_def.state_var).cloned();
        let state_shape = vec![y_guess.len()];
        let state_var = alg_def.state_var;
        let res_expr = alg_def.residual;
        let res_dim = alg_def.state_dim;

        let mut eval_res = |y: &[f64], f_out: &mut [f64]| -> Result<(), Outcome> {
            self.vars.insert(
                state_var,
                Tensor::from_f64(vec![res_dim], state_shape.clone(), y),
            );
            let out = self.eval_expr(res_expr)?;
            if out.shape != state_shape {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "algebra solver residual `{kernel}` expected shape {state_shape:?}, got {:?}",
                        out.shape
                    ),
                });
            }
            for (dst, &src) in f_out.iter_mut().zip(&out.data) {
                let v = src.as_f64(site)?;
                if !v.is_finite() {
                    return Err(Outcome::Fault {
                        site,
                        kind: if v.is_nan() {
                            FaultKind::NaN
                        } else {
                            FaultKind::Infinity
                        },
                        message: format!(
                            "non-finite entry from algebra solver residual `{kernel}`"
                        ),
                    });
                }
                *dst = v;
            }
            Ok(())
        };

        let result = crate::ode::solve_algebra_newton_ref(
            &y_guess,
            rel_tol,
            f_tol,
            max_steps,
            site,
            &mut eval_res,
        );

        if let Some(prev) = prev_state {
            self.vars.insert(state_var, prev);
        } else {
            self.vars.remove(&state_var);
        }

        let out_data = result?;
        Ok(Tensor::from_f64(vec![state_dim], state_shape, &out_data))
    }

    fn infer_sliced_dims_shape(
        &self,
        expr_id: ExprId,
        site: SourceSpan,
    ) -> Result<(Vec<DimId>, Vec<usize>), Outcome> {
        let raw_dims = infer_expr_dims(&self.model.exprs, expr_id, &|vid| {
            self.vars
                .get(&vid)
                .map(|t| t.dims.clone())
                .or_else(|| self.model.var(vid).map(|v| v.ty.dims.clone()))
        })
        .map_err(|message| Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message,
        })?;
        let dims = filter_sliced_dims(&raw_dims, &self.slice_coords);
        let shape = dims
            .iter()
            .map(|d| {
                self.dim_sizes
                    .get(d)
                    .copied()
                    .ok_or_else(|| Outcome::Fault {
                        site,
                        kind: FaultKind::MissingBinding,
                        message: format!("unbound dim {d:?} in select branch"),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((dims, shape))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_select(
        &mut self,
        args: &[ExprId],
        site: SourceSpan,
        mut custom_kernel: Option<&mut KernelHook<'_>>,
    ) -> Result<Tensor, Outcome> {
        let cond = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
        if cond.is_scalar() {
            let take_then = cond.to_scalar(site)?.as_bool(site)?;
            let (taken_id, untaken_id) = if take_then {
                (args[1], args[2])
            } else {
                (args[2], args[1])
            };
            let taken = self.eval_expr_inner(taken_id, custom_kernel)?;
            let (untaken_dims, untaken_shape) = self.infer_sliced_dims_shape(untaken_id, site)?;
            let (out_dims, out_shape) = combine_broadcast_dims(
                &taken.dims,
                &taken.shape,
                &untaken_dims,
                &untaken_shape,
                site,
            )?;
            return taken.broadcast_to(&out_dims, &out_shape, site);
        }

        let mut cond_bools = Vec::with_capacity(cond.data.len());
        let (mut any_true, mut any_false) = (false, false);
        for &c in &cond.data {
            let b = c.as_bool(site)?;
            any_true |= b;
            any_false |= !b;
            cond_bools.push(b);
        }

        // Uniform vector condition: never evaluate the untaken branch (RFC §8 Rule 2).
        if !any_false || !any_true {
            let (taken_id, untaken_id) = if any_true {
                (args[1], args[2])
            } else {
                (args[2], args[1])
            };
            let taken = self.eval_expr_inner(taken_id, custom_kernel)?;
            let (untaken_dims, untaken_shape) = self.infer_sliced_dims_shape(untaken_id, site)?;
            let (out_dims, out_shape) = combine_broadcast_dims_nary(
                &[
                    (&cond.dims, &cond.shape),
                    (&taken.dims, &taken.shape),
                    (&untaken_dims, &untaken_shape),
                ],
                site,
            )?;
            return taken.broadcast_to(&out_dims, &out_shape, site);
        }

        // Mixed vector condition: evaluate each lane's taken branch under positional coordinate
        // slicing (supporting repeated axes like `[N, N]`) so untaken lane faults never fire.
        let (then_dims, then_shape) = self.infer_sliced_dims_shape(args[1], site)?;
        let (else_dims, else_shape) = self.infer_sliced_dims_shape(args[2], site)?;
        let (out_dims, out_shape) = combine_broadcast_dims_nary(
            &[
                (&cond.dims, &cond.shape),
                (&then_dims, &then_shape),
                (&else_dims, &else_shape),
            ],
            site,
        )?;
        let cond_pos = axis_positions(&cond.dims, &out_dims, site)?;
        let mut rem_axes = Vec::new();
        let mut rem_dims = Vec::new();
        let mut rem_shape = Vec::new();
        for (ax, (&d, &len)) in out_dims.iter().zip(&out_shape).enumerate() {
            if !cond_pos.contains(&ax) {
                rem_axes.push(ax);
                rem_dims.push(d);
                rem_shape.push(len);
            }
        }
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = vec![Scalar::Real(0.0); out_total];
        let cond_strides = compute_strides(&cond.shape);
        let out_strides = compute_strides(&out_shape);
        let rem_strides = compute_strides(&rem_shape);

        for (c_flat, &take_then) in cond_bools.iter().enumerate() {
            let c_coords = unflatten(c_flat, &cond_strides, &cond.shape);
            push_slice_coords(&mut self.slice_coords, &cond.dims, &c_coords);
            let taken_id = if take_then { args[1] } else { args[2] };
            let lane_res = self.eval_expr_inner(taken_id, custom_kernel.as_deref_mut());
            pop_slice_coords(&mut self.slice_coords, &cond.dims);
            let lane_t = lane_res?.broadcast_to(&rem_dims, &rem_shape, site)?;
            let base_off: usize = cond_pos
                .iter()
                .zip(&c_coords)
                .map(|(&ax, &coord)| coord * out_strides[ax])
                .sum();
            for (r_flat, &val) in lane_t.data.iter().enumerate() {
                let r_coords = unflatten(r_flat, &rem_strides, &rem_shape);
                let mut out_flat = base_off;
                for (&ax, &rc) in rem_axes.iter().zip(&r_coords) {
                    out_flat += rc * out_strides[ax];
                }
                out_data[out_flat] = val;
            }
        }
        Ok(Tensor {
            dims: out_dims,
            shape: out_shape,
            data: out_data,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn eval_short_circuit_bool(
        &mut self,
        op: MapOp,
        args: &[ExprId],
        site: SourceSpan,
        mut custom_kernel: Option<&mut KernelHook<'_>>,
    ) -> Result<Tensor, Outcome> {
        let short_val = op == MapOp::Or;
        let lhs = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
        let mut lhs_bools = Vec::with_capacity(lhs.data.len());
        let (mut any_short, mut any_eval_rhs) = (false, false);
        for &s in &lhs.data {
            let b = s.as_bool(site)?;
            if b == short_val {
                any_short = true;
            } else {
                any_eval_rhs = true;
            }
            lhs_bools.push(b);
        }

        // Uniform short-circuit (scalar or vector): never evaluate RHS, preserve combined dims.
        if !any_eval_rhs {
            let (rhs_dims, rhs_shape) = self.infer_sliced_dims_shape(args[1], site)?;
            let (out_dims, out_shape) =
                combine_broadcast_dims(&lhs.dims, &lhs.shape, &rhs_dims, &rhs_shape, site)?;
            return lhs.broadcast_to(&out_dims, &out_shape, site);
        }

        // Uniform pass-through (scalar or vector): evaluate RHS once and broadcast with LHS dims.
        if !any_short {
            let rhs = self.eval_expr_inner(args[1], custom_kernel)?;
            for &s in &rhs.data {
                let _ = s.as_bool(site)?;
            }
            let (out_dims, out_shape) =
                combine_broadcast_dims(&lhs.dims, &lhs.shape, &rhs.dims, &rhs.shape, site)?;
            return rhs.broadcast_to(&out_dims, &out_shape, site);
        }

        // Mixed vector LHS: slice per lane along LHS dims (including repeated axes like `[N, N]`)
        // so short-circuited lanes never evaluate RHS.
        let (rhs_dims, rhs_shape) = self.infer_sliced_dims_shape(args[1], site)?;
        let (out_dims, out_shape) =
            combine_broadcast_dims(&lhs.dims, &lhs.shape, &rhs_dims, &rhs_shape, site)?;
        let lhs_pos = axis_positions(&lhs.dims, &out_dims, site)?;
        let (mut rem_axes, mut rem_dims, mut rem_shape) = (Vec::new(), Vec::new(), Vec::new());
        for (ax, (&d, &len)) in out_dims.iter().zip(&out_shape).enumerate() {
            if !lhs_pos.contains(&ax) {
                rem_axes.push(ax);
                rem_dims.push(d);
                rem_shape.push(len);
            }
        }
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = vec![Scalar::Bool(short_val); out_total];
        let lhs_strides = compute_strides(&lhs.shape);
        let out_strides = compute_strides(&out_shape);
        let rem_strides = compute_strides(&rem_shape);

        for (l_flat, &lb) in lhs_bools.iter().enumerate() {
            if lb == short_val {
                continue;
            }
            let l_coords = unflatten(l_flat, &lhs_strides, &lhs.shape);
            push_slice_coords(&mut self.slice_coords, &lhs.dims, &l_coords);
            let lane_res = self.eval_expr_inner(args[1], custom_kernel.as_deref_mut());
            pop_slice_coords(&mut self.slice_coords, &lhs.dims);
            let lane_raw = lane_res?;
            for &s in &lane_raw.data {
                let _ = s.as_bool(site)?;
            }
            let lane_t = lane_raw.broadcast_to(&rem_dims, &rem_shape, site)?;
            let base_off: usize = lhs_pos
                .iter()
                .zip(&l_coords)
                .map(|(&ax, &coord)| coord * out_strides[ax])
                .sum();
            for (r_flat, &val) in lane_t.data.iter().enumerate() {
                let r_coords = unflatten(r_flat, &rem_strides, &rem_shape);
                let mut out_flat = base_off;
                for (&ax, &rc) in rem_axes.iter().zip(&r_coords) {
                    out_flat += rc * out_strides[ax];
                }
                out_data[out_flat] = val;
            }
        }
        Ok(Tensor {
            dims: out_dims,
            shape: out_shape,
            data: out_data,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn eval_map(
        &mut self,
        op: MapOp,
        args: &[ExprId],
        site: SourceSpan,
        mut custom_kernel: Option<&mut KernelHook<'_>>,
    ) -> Result<Tensor, Outcome> {
        if args.len() != op.arity() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "MapOp {op:?} expects {} arg(s), got {}",
                    op.arity(),
                    args.len()
                ),
            });
        }
        // Guarded Select: ONLY evaluate the taken branch when condition is scalar! (RFC §8 Rule 2)
        // Still broadcast the taken branch to the combined static layout of both branches.
        if op == MapOp::Select {
            return self.eval_select(args, site, custom_kernel);
        }

        // Short-circuit logical `&&` and `||` (scalar and per-lane vector, preserving full dims).
        if matches!(op, MapOp::And | MapOp::Or) {
            return self.eval_short_circuit_bool(op, args, site, custom_kernel);
        }

        if op == MapOp::LogMix {
            let p_t = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
            let lp1_t = self.eval_expr_inner(args[1], custom_kernel.as_deref_mut())?;
            let lp2_t = self.eval_expr_inner(args[2], custom_kernel)?;
            let allow_log_zero = self.allow_log_zero;
            return eval_ternary_map(&p_t, &lp1_t, &lp2_t, site, |p, lp1, lp2| {
                log_mix_with_opts(
                    p.as_f64(site)?,
                    lp1.as_f64(site)?,
                    lp2.as_f64(site)?,
                    site,
                    allow_log_zero,
                )
                .map(Scalar::Real)
            });
        }

        if let MapOp::Expand(dim) = op {
            let inner = self.eval_expr_inner(args[0], custom_kernel)?;
            if inner.dims.contains(&dim) || self.slice_coords.contains_key(&dim) {
                return Ok(inner);
            }
            let len = self.dim_sizes[&dim];
            return Ok(inner.expand(dim, len));
        }

        if op.arity() == 1 {
            let a = self.eval_expr_inner(args[0], custom_kernel)?;
            let mut out = Vec::with_capacity(a.data.len());
            for &s in &a.data {
                let res = match op {
                    MapOp::Not => Scalar::Bool(!s.as_bool(site)?),
                    MapOp::Neg => match s {
                        Scalar::Int(i) => Scalar::Int(-i),
                        Scalar::Real(v) => Scalar::Real(-v),
                        Scalar::Bool(_) => {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DomainError,
                                message: "cannot negate Bool".into(),
                            });
                        }
                    },
                    _ => {
                        let x = s.as_f64(site)?;
                        let y = eval_unary_f64(op, x, site)?;
                        Scalar::Real(y)
                    }
                };
                out.push(res);
            }
            return Ok(Tensor {
                dims: a.dims,
                shape: a.shape,
                data: out,
            });
        }

        // Binary ops
        let lhs = self.eval_expr_inner(args[0], custom_kernel.as_deref_mut())?;
        let rhs = self.eval_expr_inner(args[1], custom_kernel)?;
        let allow_log_zero = self.allow_log_zero;
        Tensor::zip_map(&lhs, &rhs, site, |a, b| {
            eval_binary_scalar(op, a, b, site, allow_log_zero)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn materialize_linop(
        &mut self,
        op: &LinOp,
        site: SourceSpan,
        mut custom_kernel: Option<&mut KernelHook<'_>>,
    ) -> Result<Tensor, Outcome> {
        match op {
            LinOp::Diag { dim, diag } => {
                let n = self.dim_sizes[dim];
                let d_t = self.eval_expr_inner(*diag, custom_kernel)?;
                let mut mat = vec![0.0_f64; n * n];
                if d_t.is_scalar() {
                    let v = d_t.to_scalar(site)?.as_f64(site)?;
                    for i in 0..n {
                        mat[i * n + i] = v;
                    }
                } else {
                    let vs = d_t.to_f64_vec(site)?;
                    if vs.len() != n {
                        return Err(Outcome::Fault {
                            site,
                            kind: FaultKind::DimensionMismatch,
                            message: format!("Diag length {} != {n}", vs.len()),
                        });
                    }
                    for i in 0..n {
                        mat[i * n + i] = vs[i];
                    }
                }
                Ok(Tensor::from_f64(vec![*dim, *dim], vec![n, n], &mat))
            }
            LinOp::Dense { dim, matrix } => {
                let n = self.dim_sizes[dim];
                let m = self.eval_expr_inner(*matrix, custom_kernel)?;
                if m.shape != [n, n] {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::DimensionMismatch,
                        message: format!("Dense shape {:?} != [{n}, {n}]", m.shape),
                    });
                }
                Ok(m)
            }
            LinOp::Sparse {
                dim,
                rows,
                cols,
                values,
            } => {
                let n = self.dim_sizes[dim];
                let vals = self
                    .eval_expr_inner(*values, custom_kernel)?
                    .to_f64_vec(site)?;
                let mut mat = vec![0.0_f64; n * n];
                for ((&r, &c), &v) in rows.iter().zip(cols).zip(&vals) {
                    if r >= n || c >= n {
                        return Err(Outcome::Fault {
                            site,
                            kind: FaultKind::IndexOutOfBounds,
                            message: "sparse LinOp index out of bounds".into(),
                        });
                    }
                    mat[r * n + c] += v;
                }
                Ok(Tensor::from_f64(vec![*dim, *dim], vec![n, n], &mat))
            }
            LinOp::LowRank { dim, factor, diag } => {
                let n = self.dim_sizes[dim];
                let u_t = self.eval_expr_inner(*factor, custom_kernel.as_deref_mut())?;
                let u = u_t.to_f64_vec(site)?;
                let r = u_t.shape.get(1).copied().unwrap_or(0);
                let d_t = self.eval_expr_inner(*diag, custom_kernel)?;
                let mut mat = vec![0.0_f64; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut acc = 0.0;
                        for k in 0..r {
                            acc += u[i * r + k] * u[j * r + k];
                        }
                        mat[i * n + j] = acc;
                    }
                    let di = if d_t.is_scalar() {
                        d_t.to_scalar(site)?.as_f64(site)?
                    } else {
                        d_t.data[i].as_f64(site)?
                    };
                    mat[i * n + i] += di;
                }
                Ok(Tensor::from_f64(vec![*dim, *dim], vec![n, n], &mat))
            }
            LinOp::Kernel {
                dim,
                kernel,
                inputs,
                params,
            } => {
                let n = self.dim_sizes[dim];
                let x_t = self.eval_expr_inner(*inputs, custom_kernel.as_deref_mut())?;
                let x = x_t.to_f64_vec(site)?;
                let feat_dim = if x_t.shape.len() == 2 {
                    x_t.shape[1]
                } else {
                    1
                };
                let mut ps = Vec::with_capacity(params.len());
                for &pid in params {
                    ps.push(
                        self.eval_expr_inner(pid, custom_kernel.as_deref_mut())?
                            .to_scalar(site)?
                            .as_f64(site)?,
                    );
                }
                let mut mat = vec![0.0_f64; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut sq_dist = 0.0;
                        let mut dot = 0.0;
                        for f in 0..feat_dim {
                            let xi = x[i * feat_dim + f];
                            let xj = x[j * feat_dim + f];
                            let d = xi - xj;
                            sq_dist += d * d;
                            dot += xi * xj;
                        }
                        let k_ij = match kernel {
                            GpKernel::Rbf => {
                                let (alpha, ell) = (ps[0], ps[1]);
                                if alpha <= 0.0 || ell <= 0.0 {
                                    return Err(Outcome::OutsideSupport);
                                }
                                (alpha * alpha) * (-0.5 * sq_dist / (ell * ell)).exp()
                            }
                            GpKernel::Matern32 => {
                                let (alpha, ell) = (ps[0], ps[1]);
                                if alpha <= 0.0 || ell <= 0.0 {
                                    return Err(Outcome::OutsideSupport);
                                }
                                let r = 3.0_f64.sqrt() * sq_dist.sqrt() / ell;
                                (alpha * alpha) * (1.0 + r) * (-r).exp()
                            }
                            GpKernel::Matern52 => {
                                let (alpha, ell) = (ps[0], ps[1]);
                                if alpha <= 0.0 || ell <= 0.0 {
                                    return Err(Outcome::OutsideSupport);
                                }
                                let r = 5.0_f64.sqrt() * sq_dist.sqrt() / ell;
                                (alpha * alpha) * (1.0 + r + r * r / 3.0) * (-r).exp()
                            }
                            GpKernel::Linear => (ps[0] * ps[0]) * dot,
                            GpKernel::WhiteNoise => {
                                if i == j {
                                    ps[0] * ps[0]
                                } else {
                                    0.0
                                }
                            }
                            GpKernel::OrnsteinUhlenbeck => {
                                let (alpha, rho) = (ps[0], ps[1]);
                                if alpha <= 0.0 || rho <= 0.0 {
                                    return Err(Outcome::OutsideSupport);
                                }
                                (alpha * alpha) * (-sq_dist.sqrt() / rho).exp()
                            }
                            GpKernel::Periodic => {
                                let (alpha, rho, period) = (ps[0], ps[1], ps[2]);
                                if alpha <= 0.0 || rho <= 0.0 || period <= 0.0 {
                                    return Err(Outcome::OutsideSupport);
                                }
                                let s = (std::f64::consts::PI * sq_dist.sqrt() / period).sin();
                                (alpha * alpha) * (-2.0 * s * s / (rho * rho)).exp()
                            }
                        };
                        mat[i * n + j] = k_ij;
                    }
                }
                Ok(Tensor::from_f64(vec![*dim, *dim], vec![n, n], &mat))
            }
            LinOp::Sum(ops) => {
                let mut acc =
                    self.materialize_linop(&ops[0], site, custom_kernel.as_deref_mut())?;
                let mut acc_f = acc.to_f64_vec(site)?;
                for other in ops.iter().skip(1) {
                    let t = self.materialize_linop(other, site, custom_kernel.as_deref_mut())?;
                    if t.shape != acc.shape {
                        return Err(Outcome::Fault {
                            site,
                            kind: FaultKind::DimensionMismatch,
                            message: "LinOp::Sum shape mismatch".into(),
                        });
                    }
                    let tf = t.to_f64_vec(site)?;
                    for (a, b) in acc_f.iter_mut().zip(tf) {
                        *a += b;
                    }
                }
                acc.data = acc_f.into_iter().map(Scalar::Real).collect();
                Ok(acc)
            }
            LinOp::Scale { scalar, op } => {
                let c = self
                    .eval_expr_inner(*scalar, custom_kernel.as_deref_mut())?
                    .to_scalar(site)?
                    .as_f64(site)?;
                let mut t = self.materialize_linop(op, site, custom_kernel)?;
                let tf = t.to_f64_vec(site)?;
                t.data = tf.into_iter().map(|v| Scalar::Real(c * v)).collect();
                Ok(t)
            }
            LinOp::Congruence { design, inner } => {
                let a_t = self.eval_expr_inner(*design, custom_kernel.as_deref_mut())?;
                let a = a_t.to_f64_vec(site)?;
                let (m, n) = (a_t.shape[0], a_t.shape[1]);
                let col_dim = a_t.dims[1];
                let inner_mat = match inner {
                    Some(op_m) => Some(
                        self.materialize_linop(op_m, site, custom_kernel)?
                            .to_f64_vec(site)?,
                    ),
                    None => None,
                };
                let mut out = vec![0.0_f64; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut sum = 0.0;
                        if let Some(m_mat) = &inner_mat {
                            for r in 0..m {
                                let mut ma_rj = 0.0;
                                for k in 0..m {
                                    ma_rj += m_mat[r * m + k] * a[k * n + j];
                                }
                                sum += a[r * n + i] * ma_rj;
                            }
                        } else {
                            for r in 0..m {
                                sum += a[r * n + i] * a[r * n + j];
                            }
                        }
                        out[i * n + j] = sum;
                    }
                }
                Ok(Tensor::from_f64(vec![col_dim, col_dim], vec![n, n], &out))
            }
            LinOp::Kron(a, b) => {
                let ta = self.materialize_linop(a, site, custom_kernel.as_deref_mut())?;
                let tb = self.materialize_linop(b, site, custom_kernel)?;
                if ta.shape.len() != 2
                    || ta.shape[0] != ta.shape[1]
                    || tb.shape.len() != 2
                    || tb.shape[0] != tb.shape[1]
                {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::DimensionMismatch,
                        message: format!(
                            "LinOp::Kron requires two square 2D matrices, got {:?} and {:?}",
                            ta.shape, tb.shape
                        ),
                    });
                }
                let n1 = ta.shape[0];
                let n2 = tb.shape[0];
                let n = n1 * n2;
                let a_vals = ta.to_f64_vec(site)?;
                let b_vals = tb.to_f64_vec(site)?;
                let mut out = vec![0.0_f64; n * n];
                for i1 in 0..n1 {
                    for i2 in 0..n2 {
                        let row = (i1 * n2 + i2) * n;
                        for j1 in 0..n1 {
                            let a_ij = a_vals[i1 * n1 + j1];
                            let col_base = j1 * n2;
                            for j2 in 0..n2 {
                                out[row + col_base + j2] = a_ij * b_vals[i2 * n2 + j2];
                            }
                        }
                    }
                }
                let d1 = ta.dims[0];
                let d2 = tb.dims[0];
                Ok(Tensor::from_f64(vec![d1, d2, d1, d2], vec![n, n], &out))
            }
            LinOp::BlockDiag { .. } | LinOp::StateSpace { .. } => Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!(
                    "LinOp variant {op:?} materialization not yet implemented in Gate 1 ref"
                ),
            }),
        }
    }
}

const fn literal_to_scalar(lit: Literal) -> Scalar {
    match lit {
        Literal::Real(v) => Scalar::Real(v),
        Literal::Int(i) => Scalar::Int(i),
        Literal::Bool(b) => Scalar::Bool(b),
    }
}

#[allow(clippy::too_many_lines)]
fn eval_unary_f64(op: MapOp, x: f64, site: SourceSpan) -> Result<f64, Outcome> {
    let y = match op {
        MapOp::Exp => x.exp(),
        MapOp::Log => {
            if x <= 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!("log({x}) domain error"),
                });
            }
            x.ln()
        }
        MapOp::Log1p => {
            if x <= -1.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!("log1p({x}) domain error"),
                });
            }
            x.ln_1p()
        }
        MapOp::Sqrt => {
            if x < 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!("sqrt({x}) domain error"),
                });
            }
            x.sqrt()
        }
        MapOp::Abs => x.abs(),
        MapOp::Tanh => x.tanh(),
        MapOp::Sigmoid => sigmoid(x),
        MapOp::Softplus | MapOp::Log1pExp => softplus(x),
        MapOp::Logit => {
            if x <= 0.0 || x >= 1.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!("logit({x}) domain error"),
                });
            }
            (x / (1.0 - x)).ln()
        }
        MapOp::Sin => x.sin(),
        MapOp::Cos => x.cos(),
        MapOp::Square => x * x,
        MapOp::Inv => {
            if x == 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DivisionByZero,
                    message: "division by zero in inv(0)".into(),
                });
            }
            1.0 / x
        }
        MapOp::Relu => x.max(0.0),
        MapOp::Atan => x.atan(),
        MapOp::Expm1 => x.exp_m1(),
        MapOp::Lgamma => {
            if x <= 0.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!("lgamma({x}) domain error"),
                });
            }
            lgamma(x)
        }
        MapOp::NormalCdf => std_normal_lcdf(x).exp(),
        MapOp::PhiApprox => phi_approx(x),
        MapOp::Erfcx => erfcx_fn(x),
        MapOp::LogBesselI0 => log_bessel_i0(x),
        MapOp::CauchitInv => cauchit_inv(x),
        MapOp::CloglogInv => cloglog_inv(x),
        MapOp::TanHalfInv => tan_half_inv(x),
        MapOp::Floor => x.floor(),
        MapOp::Ceil => x.ceil(),
        _ => {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("unexpected unary op {op:?}"),
            });
        }
    };
    if y.is_finite() {
        Ok(y)
    } else {
        Err(Outcome::Fault {
            site,
            kind: if y.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: format!("non-finite result in {op:?}({x})"),
        })
    }
}

fn eval_ternary_map<F>(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    site: SourceSpan,
    mut f: F,
) -> Result<Tensor, Outcome>
where
    F: FnMut(Scalar, Scalar, Scalar) -> Result<Scalar, Outcome>,
{
    if a.is_scalar() && b.is_scalar() && c.is_scalar() {
        return Ok(Tensor::scalar(f(a.data[0], b.data[0], c.data[0])?));
    }
    if a.dims == b.dims && b.dims == c.dims {
        if a.shape != b.shape || b.shape != c.shape {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "ternary shape mismatch {:?} vs {:?} vs {:?}",
                    a.shape, b.shape, c.shape
                ),
            });
        }
        let mut out = Vec::with_capacity(a.data.len());
        for ((&va, &vb), &vc) in a.data.iter().zip(&b.data).zip(&c.data) {
            out.push(f(va, vb, vc)?);
        }
        return Ok(Tensor {
            dims: a.dims.clone(),
            shape: a.shape.clone(),
            data: out,
        });
    }
    // General strict order-preserving subsequence broadcast across 3 operands (matches Pass 0).
    let (out_dims, out_shape) = combine_broadcast_dims_nary(
        &[
            (&a.dims, &a.shape),
            (&b.dims, &b.shape),
            (&c.dims, &c.shape),
        ],
        site,
    )?;
    let out_strides = compute_strides(&out_shape);
    let a_strides = a.strides();
    let b_strides = b.strides();
    let c_strides = c.strides();
    let a_map = axis_positions(&a.dims, &out_dims, site)?;
    let b_map = axis_positions(&b.dims, &out_dims, site)?;
    let c_map = axis_positions(&c.dims, &out_dims, site)?;
    let total: usize = out_shape.iter().product();
    let mut out_data = Vec::with_capacity(total);
    for flat in 0..total {
        let coords = unflatten(flat, &out_strides, &out_shape);
        let ai = broadcast_flat(&coords, &a_map, &a_strides);
        let bi = broadcast_flat(&coords, &b_map, &b_strides);
        let ci = broadcast_flat(&coords, &c_map, &c_strides);
        out_data.push(f(a.data[ai], b.data[bi], c.data[ci])?);
    }
    Ok(Tensor {
        dims: out_dims,
        shape: out_shape,
        data: out_data,
    })
}

fn broadcast_flat(coords: &[usize], axis_map: &[usize], strides: &[usize]) -> usize {
    axis_map
        .iter()
        .zip(strides)
        .map(|(&ax, &st)| coords[ax] * st)
        .sum()
}

#[allow(clippy::too_many_lines)]
fn eval_binary_scalar(
    op: MapOp,
    a: Scalar,
    b: Scalar,
    site: SourceSpan,
    allow_log_zero: bool,
) -> Result<Scalar, Outcome> {
    // Preserve integer arithmetic for Seq index math like `t - 1`, `t == 0`
    if let (Scalar::Int(ia), Scalar::Int(ib)) = (a, b) {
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

    if let (Scalar::Bool(ba), Scalar::Bool(bb)) = (a, b) {
        match op {
            MapOp::And => return Ok(Scalar::Bool(ba && bb)),
            MapOp::Or => return Ok(Scalar::Bool(ba || bb)),
            MapOp::Eq => return Ok(Scalar::Bool(ba == bb)),
            MapOp::Ne => return Ok(Scalar::Bool(ba != bb)),
            _ => {}
        }
    }

    if matches!(op, MapOp::And | MapOp::Or) {
        let ba = a.as_bool(site)?;
        let bb = b.as_bool(site)?;
        return Ok(Scalar::Bool(if op == MapOp::And {
            ba && bb
        } else {
            ba || bb
        }));
    }

    let fa = a.as_f64(site)?;
    let fb = b.as_f64(site)?;
    #[allow(clippy::float_cmp)]
    // IEEE-754 float equality contract: -0.0 == +0.0 across all backends.
    match op {
        MapOp::Lt => return Ok(Scalar::Bool(fa < fb)),
        MapOp::Le => return Ok(Scalar::Bool(fa <= fb)),
        MapOp::Gt => return Ok(Scalar::Bool(fa > fb)),
        MapOp::Ge => return Ok(Scalar::Bool(fa >= fb)),
        MapOp::Eq => return Ok(Scalar::Bool(fa == fb)),
        MapOp::Ne => return Ok(Scalar::Bool(fa != fb)),
        _ => {}
    }

    let res = match op {
        MapOp::Add => fa + fb,
        MapOp::Sub => fa - fb,
        MapOp::Mul => fa * fb,
        MapOp::Div => {
            if fb.to_bits() == 0.0_f64.to_bits() || fb.to_bits() == (-0.0_f64).to_bits() {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DivisionByZero,
                    message: "division by zero".into(),
                });
            }
            fa / fb
        }
        MapOp::Pow => fa.powf(fb),
        MapOp::Hypot => fa.hypot(fb),
        MapOp::BesselIve => {
            if !fa.is_finite() || fa.fract() != 0.0 || fa.abs() > 10_000.0 {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!(
                        "bessel_ive({fa}, {fb}) requires finite integer order v in [-10000, 10000]"
                    ),
                });
            }
            bessel_ive(fa, fb)
        }
        MapOp::LogAddExp => log_add_exp(fa, fb),
        MapOp::LogDiffExp => {
            if fa < fb {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!("log_diff_exp({fa}, {fb}) requires a >= b"),
                });
            }
            log_diff_exp(fa, fb)
        }
        _ => {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("unexpected binary op {op:?}"),
            });
        }
    };
    if res.is_finite() {
        Ok(Scalar::Real(res))
    } else if allow_log_zero
        && res == f64::NEG_INFINITY
        && (op == MapOp::LogDiffExp
            || (matches!(op, MapOp::Add | MapOp::Sub | MapOp::Mul | MapOp::LogAddExp)
                && (fa == f64::NEG_INFINITY || fb == f64::NEG_INFINITY)))
    {
        Ok(Scalar::Real(f64::NEG_INFINITY))
    } else {
        Err(Outcome::Fault {
            site,
            kind: if res.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: format!("non-finite result in {op:?}({fa}, {fb})"),
        })
    }
}

#[allow(clippy::too_many_lines)]
fn eval_density_kernel(
    density: DensityKernel,
    args: &[Tensor],
    site: SourceSpan,
) -> Result<Tensor, Outcome> {
    if args.len() != density.arity() {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: format!(
                "`{}` expects {} argument(s) {}, got {}",
                density.as_str(),
                density.arity(),
                density.signature(),
                args.len()
            ),
        });
    }
    let outcome = match density {
        DensityKernel::NormalLpdf => {
            let mut common_dims: Option<&[DimId]> = None;
            for arg in args {
                if !arg.dims.is_empty() {
                    if let Some(prev) = common_dims {
                        if prev != arg.dims.as_slice() {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "normal_lpdf argument dims {:?} do not match {:?}",
                                    arg.dims, prev
                                ),
                            });
                        }
                    } else {
                        common_dims = Some(&arg.dims);
                    }
                }
            }
            let xs = args[0].to_f64_vec(site)?;
            let mus = args[1].to_f64_vec(site)?;
            let sds = args[2].to_f64_vec(site)?;
            if xs.is_empty() || mus.is_empty() || sds.is_empty() {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: "normal_lpdf arguments must be non-empty".into(),
                });
            }
            let n = xs.len().max(mus.len()).max(sds.len());
            for (label, len) in [("x", xs.len()), ("mu", mus.len()), ("sigma", sds.len())] {
                if len != 1 && len != n {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::DimensionMismatch,
                        message: format!(
                            "normal_lpdf broadcast mismatch: `{label}` has len {len}, expected 1 or {n}"
                        ),
                    });
                }
            }
            let mut acc = 0.0_f64;
            for i in 0..n {
                let x = if xs.len() == 1 { xs[0] } else { xs[i] };
                let mu = if mus.len() == 1 { mus[0] } else { mus[i] };
                let sd = if sds.len() == 1 { sds[0] } else { sds[i] };
                match scalar_dist_logp(DistFamily::Normal, x, &[mu, sd], site) {
                    Outcome::Finite(v) => acc += v,
                    other => return Err(other),
                }
            }
            if acc.is_finite() {
                Outcome::Finite(acc)
            } else {
                Outcome::Fault {
                    site,
                    kind: if acc.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite normal_lpdf result".into(),
                }
            }
        }
        DensityKernel::MvNormalLpdf => {
            let x = args[0].to_f64_vec(site)?;
            let mu = args[1].to_f64_vec(site)?;
            let cov = args[2].to_f64_vec(site)?;
            mv_normal_logp(&x, &mu, &cov, site)
        }
        DensityKernel::MvNormalCholLpdf => {
            let x = args[0].to_f64_vec(site)?;
            let mu = args[1].to_f64_vec(site)?;
            let l = args[2].to_f64_vec(site)?;
            mv_normal_chol_logp(&x, &mu, &l, site)
        }
        DensityKernel::MvStudentTLpdf => {
            let x = args[0].to_f64_vec(site)?;
            let nu = args[1].to_scalar(site)?.as_f64(site)?;
            let mu = args[2].to_f64_vec(site)?;
            let cov = args[3].to_f64_vec(site)?;
            mv_student_t_logp(&x, nu, &mu, &cov, site)
        }
        DensityKernel::MvStudentTCholLpdf => {
            let x = args[0].to_f64_vec(site)?;
            let nu = args[1].to_scalar(site)?.as_f64(site)?;
            let mu = args[2].to_f64_vec(site)?;
            let l = args[3].to_f64_vec(site)?;
            mv_student_t_chol_logp(&x, nu, &mu, &l, site)
        }
        DensityKernel::MvNormalMixLpdf => {
            let x = args[0].to_f64_vec(site)?;
            let log_w = args[1].to_f64_vec(site)?;
            let mu = args[2].to_f64_vec(site)?;
            let cov = args[3].to_f64_vec(site)?;
            mv_normal_mix_logp(&x, &log_w, &mu, &cov, site)
        }
        DensityKernel::MvStudentTMixLpdf => {
            let x = args[0].to_f64_vec(site)?;
            let log_w = args[1].to_f64_vec(site)?;
            let nu = args[2].to_scalar(site)?.as_f64(site)?;
            let mu = args[3].to_f64_vec(site)?;
            let cov = args[4].to_f64_vec(site)?;
            mv_student_t_mix_logp(&x, &log_w, nu, &mu, &cov, site)
        }
        DensityKernel::WienerLccdf => {
            let mut common_dims: Option<&[DimId]> = None;
            for arg in args {
                if !arg.dims.is_empty() {
                    if let Some(prev) = common_dims {
                        if prev != arg.dims.as_slice() {
                            return Err(Outcome::Fault {
                                site,
                                kind: FaultKind::DimensionMismatch,
                                message: format!(
                                    "wiener_lccdf argument dims {:?} do not match {:?}",
                                    arg.dims, prev
                                ),
                            });
                        }
                    } else {
                        common_dims = Some(&arg.dims);
                    }
                }
            }
            let ys = args[0].to_f64_vec(site)?;
            let alphas = args[1].to_f64_vec(site)?;
            let taus = args[2].to_f64_vec(site)?;
            let betas = args[3].to_f64_vec(site)?;
            let deltas = args[4].to_f64_vec(site)?;
            if ys.is_empty()
                || alphas.is_empty()
                || taus.is_empty()
                || betas.is_empty()
                || deltas.is_empty()
            {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: "wiener_lccdf arguments must be non-empty".into(),
                });
            }
            let n = ys
                .len()
                .max(alphas.len())
                .max(taus.len())
                .max(betas.len())
                .max(deltas.len());
            for (label, len) in [
                ("y", ys.len()),
                ("alpha", alphas.len()),
                ("tau", taus.len()),
                ("beta", betas.len()),
                ("delta", deltas.len()),
            ] {
                if len != 1 && len != n {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::DimensionMismatch,
                        message: format!(
                            "wiener_lccdf broadcast mismatch: `{label}` has len {len}, expected 1 or {n}"
                        ),
                    });
                }
            }
            let mut acc = 0.0_f64;
            for i in 0..n {
                let y = if ys.len() == 1 { ys[0] } else { ys[i] };
                let alpha = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[i]
                };
                let tau = if taus.len() == 1 { taus[0] } else { taus[i] };
                let beta = if betas.len() == 1 { betas[0] } else { betas[i] };
                let delta = if deltas.len() == 1 {
                    deltas[0]
                } else {
                    deltas[i]
                };
                match wiener_lccdf_logp(y, alpha, tau, beta, delta, site) {
                    Outcome::Finite(v) => acc += v,
                    other => return Err(other),
                }
            }
            if acc.is_finite() {
                Outcome::Finite(acc)
            } else {
                Outcome::Fault {
                    site,
                    kind: if acc.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite wiener_lccdf result".into(),
                }
            }
        }
    };
    match outcome {
        Outcome::Finite(v) => Ok(Tensor::scalar(Scalar::Real(v))),
        other => Err(other),
    }
}

fn check_all_finite_vec(data: &[f64], label: &str, site: SourceSpan) -> Result<(), Outcome> {
    if let Some(&bad) = data.iter().find(|v| !v.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: if bad.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: format!("non-finite entry in `{label}`"),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn eval_linalg_kernel(
    linalg: LinalgKernel,
    args: &[Tensor],
    site: SourceSpan,
) -> Result<Tensor, Outcome> {
    let name = linalg.as_str();
    let arg_dims: Vec<&[DimId]> = args.iter().map(|t| t.dims.as_slice()).collect();
    let out_dims = linalg.infer_dims(&arg_dims).map_err(|msg| Outcome::Fault {
        site,
        kind: FaultKind::DimensionMismatch,
        message: msg,
    })?;
    match linalg {
        LinalgKernel::Cholesky => {
            let n = args[0].shape[0];
            let a = args[0].to_f64_vec(site)?;
            check_symmetric_covariance(n, &a, name, site)?;
            let Some(l) = cholesky_lower(n, &a) else {
                return Err(Outcome::OutsideSupport);
            };
            check_all_finite_vec(&l, name, site)?;
            Ok(Tensor {
                dims: out_dims,
                shape: vec![n, n],
                data: l.into_iter().map(Scalar::Real).collect(),
            })
        }
        LinalgKernel::SolveLower => {
            let n = args[0].shape[0];
            let l = args[0].to_f64_vec(site)?;
            let b = args[1].to_f64_vec(site)?;
            check_all_finite_vec(&l, name, site)?;
            check_all_finite_vec(&b, name, site)?;
            // General lower-triangular solve requires finite nonzero diagonal `L_ii != 0`
            // (upper triangle ignored, matching `ArrayMap::SolveLower` and Stan `mdivide_left_tri_low`).
            for i in 0..n {
                if l[i * n + i] == 0.0 || !l[i * n + i].is_finite() {
                    return Err(Outcome::OutsideSupport);
                }
            }
            if args[1].shape.len() == 1 {
                let Some(y) = solve_lower(n, &l, &b) else {
                    return Err(Outcome::OutsideSupport);
                };
                check_all_finite_vec(&y, name, site)?;
                Ok(Tensor {
                    dims: out_dims,
                    shape: vec![n],
                    data: y.into_iter().map(Scalar::Real).collect(),
                })
            } else {
                let c = args[1].shape[1];
                let mut out = vec![0.0_f64; n * c];
                let mut col_rhs = vec![0.0_f64; n];
                for j in 0..c {
                    for i in 0..n {
                        col_rhs[i] = b[i * c + j];
                    }
                    let Some(col_sol) = solve_lower(n, &l, &col_rhs) else {
                        return Err(Outcome::OutsideSupport);
                    };
                    for i in 0..n {
                        out[i * c + j] = col_sol[i];
                    }
                }
                check_all_finite_vec(&out, name, site)?;
                Ok(Tensor {
                    dims: out_dims,
                    shape: vec![n, c],
                    data: out.into_iter().map(Scalar::Real).collect(),
                })
            }
        }
        LinalgKernel::LowerSelfTranspose => {
            let n = args[0].shape[0];
            let l = args[0].to_f64_vec(site)?;
            check_all_finite_vec(&l, name, site)?;
            let mut out = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..=i {
                    let mut s = 0.0_f64;
                    for k in 0..=j {
                        s += l[i * n + k] * l[j * n + k];
                    }
                    out[i * n + j] = s;
                    out[j * n + i] = s;
                }
            }
            check_all_finite_vec(&out, name, site)?;
            Ok(Tensor {
                dims: out_dims,
                shape: vec![n, n],
                data: out.into_iter().map(Scalar::Real).collect(),
            })
        }
        LinalgKernel::EigenvaluesSym | LinalgKernel::EigenvectorsSym => {
            let n = args[0].shape[0];
            let a = args[0].to_f64_vec(site)?;
            check_symmetric_covariance(n, &a, name, site)?;
            let Some((vals, vecs)) = symmetric_eigen_jacobi(n, &a) else {
                return Err(Outcome::OutsideSupport);
            };
            if linalg == LinalgKernel::EigenvaluesSym {
                Ok(Tensor {
                    dims: out_dims,
                    shape: vec![n],
                    data: vals.into_iter().map(Scalar::Real).collect(),
                })
            } else {
                Ok(Tensor {
                    dims: out_dims,
                    shape: vec![n, n],
                    data: vecs.into_iter().map(Scalar::Real).collect(),
                })
            }
        }
        LinalgKernel::LogDeterminant => {
            let n = args[0].shape[0];
            let a = args[0].to_f64_vec(site)?;
            check_symmetric_covariance(n, &a, name, site)?;
            let Some(l) = cholesky_lower(n, &a) else {
                return Err(Outcome::OutsideSupport);
            };
            let log_det: f64 = 2.0 * (0..n).map(|i| l[i * n + i].ln()).sum::<f64>();
            if !log_det.is_finite() {
                return Err(Outcome::OutsideSupport);
            }
            Ok(Tensor::scalar(Scalar::Real(log_det)))
        }
        LinalgKernel::QuadForm => {
            let n = args[0].shape[0];
            let a = args[0].to_f64_vec(site)?;
            let b = args[1].to_f64_vec(site)?;
            check_all_finite_vec(&a, name, site)?;
            check_all_finite_vec(&b, name, site)?;
            if args[1].shape.len() == 1 {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    let mut row_dot = 0.0_f64;
                    for j in 0..n {
                        row_dot += a[i * n + j] * b[j];
                    }
                    acc += b[i] * row_dot;
                }
                check_all_finite_vec(&[acc], name, site)?;
                Ok(Tensor::scalar(Scalar::Real(acc)))
            } else {
                let c = args[1].shape[1];
                let mut ab = vec![0.0_f64; n * c];
                for i in 0..n {
                    for k in 0..c {
                        let mut s = 0.0_f64;
                        for j in 0..n {
                            s += a[i * n + j] * b[j * c + k];
                        }
                        ab[i * c + k] = s;
                    }
                }
                let mut out = vec![0.0_f64; c * c];
                for p in 0..c {
                    for q in 0..c {
                        let mut s = 0.0_f64;
                        for i in 0..n {
                            s += b[i * c + p] * ab[i * c + q];
                        }
                        out[p * c + q] = s;
                    }
                }
                check_all_finite_vec(&out, name, site)?;
                Ok(Tensor {
                    dims: out_dims,
                    shape: vec![c, c],
                    data: out.into_iter().map(Scalar::Real).collect(),
                })
            }
        }
        LinalgKernel::Tcrossprod => {
            let (r, c) = (args[0].shape[0], args[0].shape[1]);
            let a = args[0].to_f64_vec(site)?;
            check_all_finite_vec(&a, name, site)?;
            let mut out = vec![0.0_f64; r * r];
            for i in 0..r {
                for j in 0..=i {
                    let mut s = 0.0_f64;
                    for k in 0..c {
                        s += a[i * c + k] * a[j * c + k];
                    }
                    out[i * r + j] = s;
                    out[j * r + i] = s;
                }
            }
            check_all_finite_vec(&out, name, site)?;
            Ok(Tensor {
                dims: out_dims,
                shape: vec![r, r],
                data: out.into_iter().map(Scalar::Real).collect(),
            })
        }
        LinalgKernel::Crossprod => {
            let (r, c) = (args[0].shape[0], args[0].shape[1]);
            let a = args[0].to_f64_vec(site)?;
            check_all_finite_vec(&a, name, site)?;
            let mut out = vec![0.0_f64; c * c];
            for i in 0..c {
                for j in 0..=i {
                    let mut s = 0.0_f64;
                    for k in 0..r {
                        s += a[k * c + i] * a[k * c + j];
                    }
                    out[i * c + j] = s;
                    out[j * c + i] = s;
                }
            }
            check_all_finite_vec(&out, name, site)?;
            Ok(Tensor {
                dims: out_dims,
                shape: vec![c, c],
                data: out.into_iter().map(Scalar::Real).collect(),
            })
        }
        LinalgKernel::DiagPreMultiply => {
            let (r, c) = (args[1].shape[0], args[1].shape[1]);
            let v = args[0].to_f64_vec(site)?;
            let m = args[1].to_f64_vec(site)?;
            check_all_finite_vec(&v, name, site)?;
            check_all_finite_vec(&m, name, site)?;
            let mut out = vec![0.0_f64; r * c];
            for i in 0..r {
                let vi = v[i];
                for j in 0..c {
                    out[i * c + j] = vi * m[i * c + j];
                }
            }
            check_all_finite_vec(&out, name, site)?;
            Ok(Tensor {
                dims: out_dims,
                shape: vec![r, c],
                data: out.into_iter().map(Scalar::Real).collect(),
            })
        }
        LinalgKernel::DiagPostMultiply => {
            let (r, c) = (args[0].shape[0], args[0].shape[1]);
            let m = args[0].to_f64_vec(site)?;
            let v = args[1].to_f64_vec(site)?;
            check_all_finite_vec(&m, name, site)?;
            check_all_finite_vec(&v, name, site)?;
            let mut out = vec![0.0_f64; r * c];
            for i in 0..r {
                for j in 0..c {
                    out[i * c + j] = m[i * c + j] * v[j];
                }
            }
            check_all_finite_vec(&out, name, site)?;
            Ok(Tensor {
                dims: out_dims,
                shape: vec![r, c],
                data: out.into_iter().map(Scalar::Real).collect(),
            })
        }
        LinalgKernel::Trace => {
            let n = args[0].shape[0];
            let a = args[0].to_f64_vec(site)?;
            check_all_finite_vec(&a, name, site)?;
            let tr: f64 = (0..n).map(|i| a[i * n + i]).sum();
            check_all_finite_vec(&[tr], name, site)?;
            Ok(Tensor::scalar(Scalar::Real(tr)))
        }
        LinalgKernel::Diagonal => {
            let n = args[0].shape[0];
            let a = args[0].to_f64_vec(site)?;
            check_all_finite_vec(&a, name, site)?;
            let diag: Vec<Scalar> = (0..n).map(|i| Scalar::Real(a[i * n + i])).collect();
            Ok(Tensor {
                dims: out_dims,
                shape: vec![n],
                data: diag,
            })
        }
        LinalgKernel::CumulativeSum => {
            let n = args[0].shape[0];
            let x = args[0].to_f64_vec(site)?;
            check_all_finite_vec(&x, name, site)?;
            let mut out = Vec::with_capacity(n);
            let mut acc = 0.0_f64;
            for &xi in &x {
                acc += xi;
                out.push(acc);
            }
            check_all_finite_vec(&out, name, site)?;
            Ok(Tensor {
                dims: out_dims,
                shape: vec![n],
                data: out.into_iter().map(Scalar::Real).collect(),
            })
        }
        LinalgKernel::Variance | LinalgKernel::Sd => {
            let x = args[0].to_f64_vec(site)?;
            check_all_finite_vec(&x, name, site)?;
            if x.is_empty() {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: format!("`{name}` requires a non-empty tensor"),
                });
            }
            #[allow(clippy::cast_precision_loss)]
            let n = x.len() as f64;
            let mean = x.iter().sum::<f64>() / n;
            let ss: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum();
            let denom = if x.len() > 1 { n - 1.0 } else { 1.0 };
            let var = ss / denom;
            let res = if linalg == LinalgKernel::Sd {
                var.sqrt()
            } else {
                var
            };
            check_all_finite_vec(&[res], name, site)?;
            Ok(Tensor::scalar(Scalar::Real(res)))
        }
    }
}

/// Slices a tensor along any uniquely-occurring dimension fixed in `slice`.
fn push_slice_coords(slice: &mut BTreeMap<DimId, Vec<usize>>, dims: &[DimId], coords: &[usize]) {
    for (&d, &coord) in dims.iter().zip(coords) {
        slice.entry(d).or_default().push(coord);
    }
}

fn pop_slice_coords(slice: &mut BTreeMap<DimId, Vec<usize>>, dims: &[DimId]) {
    for &d in dims.iter().rev() {
        if let Some(v) = slice.get_mut(&d) {
            v.pop();
            if v.is_empty() {
                slice.remove(&d);
            }
        }
    }
}

fn pop_front_slice_coord(slice: &mut BTreeMap<DimId, Vec<usize>>, dim: DimId) -> Option<usize> {
    let v = slice.get_mut(&dim)?;
    let first = v.remove(0);
    if v.is_empty() {
        slice.remove(&dim);
    }
    Some(first)
}

fn push_front_slice_coord(slice: &mut BTreeMap<DimId, Vec<usize>>, dim: DimId, coord: usize) {
    slice.entry(dim).or_default().insert(0, coord);
}

fn filter_sliced_dims(raw_dims: &[DimId], slice: &BTreeMap<DimId, Vec<usize>>) -> Vec<DimId> {
    if slice.is_empty() {
        return raw_dims.to_vec();
    }
    let mut occ: BTreeMap<DimId, usize> = BTreeMap::new();
    raw_dims
        .iter()
        .copied()
        .filter(|&d| {
            let cur = *occ.entry(d).or_insert(0);
            *occ.entry(d).or_insert(0) += 1;
            cur >= slice.get(&d).map_or(0, Vec::len)
        })
        .collect()
}

fn slice_tensor(t: &Tensor, slice: &BTreeMap<DimId, Vec<usize>>) -> Tensor {
    if slice.is_empty() || t.dims.is_empty() {
        return t.clone();
    }
    let mut kept_axes = Vec::new();
    let mut fixed_axes = Vec::new();
    let mut out_dims = Vec::new();
    let mut out_shape = Vec::new();
    let mut occ: BTreeMap<DimId, usize> = BTreeMap::new();
    for (ax, (&d, &len)) in t.dims.iter().zip(&t.shape).enumerate() {
        let cur = *occ.entry(d).or_insert(0);
        *occ.entry(d).or_insert(0) += 1;
        if let Some(coords) = slice.get(&d)
            && cur < coords.len()
        {
            fixed_axes.push((ax, coords[cur]));
        } else {
            kept_axes.push(ax);
            out_dims.push(d);
            out_shape.push(len);
        }
    }
    if fixed_axes.is_empty() {
        return t.clone();
    }
    let src_strides = t.strides();
    let base_off: usize = fixed_axes
        .iter()
        .map(|&(ax, coord)| coord * src_strides[ax])
        .sum();
    let out_total: usize = out_shape
        .iter()
        .product::<usize>()
        .max(usize::from(out_shape.is_empty()));
    let out_strides = compute_strides(&out_shape);
    let mut data = Vec::with_capacity(out_total);
    for flat in 0..out_total {
        let coords = unflatten(flat, &out_strides, &out_shape);
        let mut src_flat = base_off;
        for (&ax, &c) in kept_axes.iter().zip(&coords) {
            src_flat += c * src_strides[ax];
        }
        data.push(t.data[src_flat]);
    }
    Tensor {
        dims: out_dims,
        shape: out_shape,
        data,
    }
}
