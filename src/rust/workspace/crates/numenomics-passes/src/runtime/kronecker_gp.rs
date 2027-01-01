//! Pass 4 certified separable Kronecker 2D GP (`K = K_1 ⊗ K_2`, `C = K_1 ⊗ K_2 + sigma^2 I`)
//! `O(n_1^3 + n_2^3 + n_1 n_2 (n_1 + n_2))` spectral evaluator, exact analytic reverse-mode
//! gradients, and exact spectral conditional sampler (`pudding@8c71b251`, `KroneckerGpV010.lean`).

#![forbid(unsafe_code)]

use super::BoundData;
use super::priors::{ScalarParamRef, resolve_scalar_expr};
use crate::kronecker_gp::KroneckerGpElimination;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_core::dense::symmetric_eigen;
use numenomics_core::rng::Substream;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_model::{
    Atom, ExprId, ExprKind, FaultKind, GpKernel, Literal, Outcome, SourceSpan, VarId,
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Prior mean representation `m(theta)` on `[n1, n2]`.
#[derive(Debug, Clone)]
pub(super) enum KronGpMeanRef {
    Zero,
    ConstScalar(f64),
    ConstGrid(Vec<f64>),
    StateScalar(usize),
    StateGrid(usize),
}

impl KronGpMeanRef {
    #[inline]
    fn eval_at(&self, theta: &[f64], idx: usize) -> f64 {
        match self {
            Self::Zero => 0.0,
            Self::ConstScalar(c) => *c,
            Self::ConstGrid(v) => v[idx],
            Self::StateScalar(off) => theta[*off],
            Self::StateGrid(off) => theta[*off + idx],
        }
    }

    #[inline]
    fn add_grad(&self, grad_m: &[f64], g_theta: &mut [f64]) {
        match self {
            Self::Zero | Self::ConstScalar(_) | Self::ConstGrid(_) => {}
            Self::StateScalar(off) => {
                g_theta[*off] += grad_m.iter().sum::<f64>();
            }
            Self::StateGrid(off) => {
                for (i, &g) in grad_m.iter().enumerate() {
                    g_theta[*off + i] += g;
                }
            }
        }
    }
}

/// Precomputed data-bound axis factor for a Kronecker 2D GP.
#[derive(Debug, Clone)]
pub(super) struct KronAxisFactor {
    pub(super) n: usize,
    pub(super) kernel: GpKernel,
    /// Pairwise Euclidean distances `r_{ij} = ||x_i - x_j||_2` (row-major `n x n`).
    pub(super) dist: Vec<f64>,
    /// Pairwise squared Euclidean distances `r_{ij}^2` (row-major `n x n`).
    pub(super) sq_dist: Vec<f64>,
    /// Hyperparameters: `[alpha, ell]` or `[alpha, ell, period]`.
    pub(super) params: Vec<ScalarParamRef>,
    /// Optional strictly positive `Stage::Data` jitter added to the factor diagonal (`0.0` if absent).
    pub(super) jitter: f64,
}

/// Precomputed data-bound representation of one certified Pass 4 Kronecker 2D GP block.
#[derive(Debug, Clone)]
pub(super) struct KroneckerGpBlock {
    pub(super) eliminated_name: Option<String>,
    pub(super) obs_var_name: String,
    pub(super) axis1: KronAxisFactor,
    pub(super) axis2: KronAxisFactor,
    /// Observed response grid `y` flattened row-major (`n1 * n2`).
    pub(super) y: Vec<f64>,
    pub(super) prior_mean: KronGpMeanRef,
    pub(super) sigma: ScalarParamRef,
}

/// Reusable scratch buffers for zero-allocation Kronecker 2D GP spectral evaluation.
#[derive(Debug, Default, Clone)]
pub(super) struct KroneckerGpScratch {
    k1: Vec<f64>,
    u1: Vec<f64>,
    lam1: Vec<f64>,
    work1: Vec<f64>,
    k2: Vec<f64>,
    u2: Vec<f64>,
    lam2: Vec<f64>,
    work2: Vec<f64>,
    resid: Vec<f64>,
    tmp: Vec<f64>,
    z_spec: Vec<f64>,
    w_spec: Vec<f64>,
    grad_m: Vec<f64>,
    m1: Vec<f64>,
    b1: Vec<f64>,
    p1: Vec<f64>,
    m2: Vec<f64>,
    b2: Vec<f64>,
    p2: Vec<f64>,
}

impl KroneckerGpScratch {
    fn ensure_dims(&mut self, n1: usize, n2: usize) {
        let n1n1 = n1 * n1;
        let n2n2 = n2 * n2;
        let n12 = n1 * n2;
        if self.k1.len() < n1n1 {
            self.k1.resize(n1n1, 0.0);
            self.u1.resize(n1n1, 0.0);
            self.m1.resize(n1n1, 0.0);
            self.b1.resize(n1n1, 0.0);
            self.p1.resize(n1n1, 0.0);
        }
        if self.lam1.len() < n1 {
            self.lam1.resize(n1, 0.0);
        }
        if self.work1.len() < 2 * n1 {
            self.work1.resize(2 * n1, 0.0);
        }
        if self.k2.len() < n2n2 {
            self.k2.resize(n2n2, 0.0);
            self.u2.resize(n2n2, 0.0);
            self.m2.resize(n2n2, 0.0);
            self.b2.resize(n2n2, 0.0);
            self.p2.resize(n2n2, 0.0);
        }
        if self.lam2.len() < n2 {
            self.lam2.resize(n2, 0.0);
        }
        if self.work2.len() < 2 * n2 {
            self.work2.resize(2 * n2, 0.0);
        }
        if self.resid.len() < n12 {
            self.resid.resize(n12, 0.0);
            self.tmp.resize(n12, 0.0);
            self.z_spec.resize(n12, 0.0);
            self.w_spec.resize(n12, 0.0);
            self.grad_m.resize(n12, 0.0);
        }
    }
}

/// Evaluates the exact symmetric kernel matrix `K` (`n x n`) for any Lean-verified PSD kernel
/// in `KroneckerGpV010.lean` (`Rbf`, `OrnsteinUhlenbeck`, `Matern32`, `Matern52`, 1D `Periodic`).
///
/// Returns `false` if any hyperparameter is non-positive or non-finite.
#[allow(clippy::too_many_lines)]
pub fn fill_kernel_matrix(
    kernel: GpKernel,
    dist: &[f64],
    sq_dist: &[f64],
    n: usize,
    params: &[f64],
    jitter: f64,
    out: &mut [f64],
) -> bool {
    if params.iter().any(|&p| !(p > 0.0 && p.is_finite())) {
        return false;
    }
    let alpha = params[0];
    let ell = params[1];
    let a2 = alpha * alpha;
    let diag_val = a2 + jitter;

    match kernel {
        GpKernel::Rbf => {
            for i in 0..n {
                out[i * n + i] = diag_val;
                for j in 0..i {
                    let r = dist[i * n + j];
                    let v = if r == 0.0 {
                        a2
                    } else {
                        let u = r / ell;
                        if u > 40.0 || !u.is_finite() {
                            0.0
                        } else {
                            a2 * (-0.5 * u * u).exp()
                        }
                    };
                    out[i * n + j] = v;
                    out[j * n + i] = v;
                }
            }
        }
        GpKernel::OrnsteinUhlenbeck => {
            for i in 0..n {
                out[i * n + i] = diag_val;
                for j in 0..i {
                    let r = dist[i * n + j];
                    let v = if r == 0.0 {
                        a2
                    } else {
                        let u = r / ell;
                        if u > 750.0 || !u.is_finite() {
                            0.0
                        } else {
                            a2 * (-u).exp()
                        }
                    };
                    out[i * n + j] = v;
                    out[j * n + i] = v;
                }
            }
        }
        GpKernel::Matern32 => {
            let s3 = 3.0_f64.sqrt();
            for i in 0..n {
                out[i * n + i] = diag_val;
                for j in 0..i {
                    let r = dist[i * n + j];
                    let v = if r == 0.0 {
                        a2
                    } else {
                        let a = s3 * (r / ell);
                        if a > 750.0 || !a.is_finite() {
                            0.0
                        } else {
                            a2 * (1.0 + a) * (-a).exp()
                        }
                    };
                    out[i * n + j] = v;
                    out[j * n + i] = v;
                }
            }
        }
        GpKernel::Matern52 => {
            let s5 = 5.0_f64.sqrt();
            for i in 0..n {
                out[i * n + i] = diag_val;
                for j in 0..i {
                    let r = dist[i * n + j];
                    let v = if r == 0.0 {
                        a2
                    } else {
                        let a = s5 * (r / ell);
                        if a > 750.0 || !a.is_finite() {
                            0.0
                        } else {
                            a2 * (1.0 + a + a * a / 3.0) * (-a).exp()
                        }
                    };
                    out[i * n + j] = v;
                    out[j * n + i] = v;
                }
            }
        }
        GpKernel::Periodic => {
            let period = params[2];
            for i in 0..n {
                out[i * n + i] = diag_val;
                for j in 0..i {
                    let r = dist[i * n + j];
                    let v = if r == 0.0 {
                        a2
                    } else {
                        let theta = PI * (r / period);
                        let s = theta.sin().abs();
                        if s == 0.0 {
                            a2
                        } else {
                            let u = s / ell;
                            if u > 30.0 || !u.is_finite() {
                                0.0
                            } else {
                                a2 * (-2.0 * u * u).exp()
                            }
                        }
                    };
                    out[i * n + j] = v;
                    out[j * n + i] = v;
                }
            }
        }
        _ => return false,
    }
    let _ = sq_dist;
    true
}

/// Contracts symmetric cotangent matrix `b` (`n x n`, representing `d log p / d K`) with exact
/// kernel derivatives `(dK/d alpha, dK/d ell, [dK/d period])`, strictly excluding diagonal jitter.
#[must_use]
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
pub fn contract_kernel_cotangent(
    kernel: GpKernel,
    dist: &[f64],
    sq_dist: &[f64],
    n: usize,
    params: &[f64],
    b: &[f64],
) -> [f64; 3] {
    let alpha = params[0];
    let ell = params[1];
    let a2 = alpha * alpha;
    let mut g_alpha = 0.0_f64;
    let mut g_ell = 0.0_f64;
    let mut g_period = 0.0_f64;

    // Diagonal terms: `R[i, i] = 1`, `dK_ii / d alpha = 2 * alpha`, `dK_ii / d ell = 0`.
    let mut trace_b = 0.0_f64;
    for i in 0..n {
        trace_b += b[i * n + i];
    }
    g_alpha += 2.0 * alpha * trace_b;

    let _ = sq_dist;
    match kernel {
        GpKernel::Rbf => {
            for i in 0..n {
                for j in 0..i {
                    let bij2 = 2.0 * b[i * n + j];
                    let r = dist[i * n + j];
                    if r == 0.0 {
                        g_alpha += bij2 * (2.0 * alpha);
                        continue;
                    }
                    let u = r / ell;
                    if u > 40.0 || !u.is_finite() {
                        continue;
                    }
                    let r_ij = (-0.5 * u * u).exp();
                    let dr_dell = (r_ij * (u * u)) / ell;
                    if dr_dell.is_finite() {
                        g_ell += bij2 * (a2 * dr_dell);
                    }
                    g_alpha += bij2 * (2.0 * alpha * r_ij);
                }
            }
        }
        GpKernel::OrnsteinUhlenbeck => {
            for i in 0..n {
                for j in 0..i {
                    let bij2 = 2.0 * b[i * n + j];
                    let r = dist[i * n + j];
                    if r == 0.0 {
                        g_alpha += bij2 * (2.0 * alpha);
                        continue;
                    }
                    let u = r / ell;
                    if u > 750.0 || !u.is_finite() {
                        continue;
                    }
                    let r_ij = (-u).exp();
                    let dr_dell = (r_ij * u) / ell;
                    if dr_dell.is_finite() {
                        g_ell += bij2 * (a2 * dr_dell);
                    }
                    g_alpha += bij2 * (2.0 * alpha * r_ij);
                }
            }
        }
        GpKernel::Matern32 => {
            let s3 = 3.0_f64.sqrt();
            for i in 0..n {
                for j in 0..i {
                    let bij2 = 2.0 * b[i * n + j];
                    let r = dist[i * n + j];
                    if r == 0.0 {
                        g_alpha += bij2 * (2.0 * alpha);
                        continue;
                    }
                    let a = s3 * (r / ell);
                    if a > 750.0 || !a.is_finite() {
                        continue;
                    }
                    let ea = (-a).exp();
                    let r_ij = (1.0 + a) * ea;
                    let dr_dell = (a * a * ea) / ell;
                    if dr_dell.is_finite() {
                        g_ell += bij2 * (a2 * dr_dell);
                    }
                    g_alpha += bij2 * (2.0 * alpha * r_ij);
                }
            }
        }
        GpKernel::Matern52 => {
            let s5 = 5.0_f64.sqrt();
            for i in 0..n {
                for j in 0..i {
                    let bij2 = 2.0 * b[i * n + j];
                    let r = dist[i * n + j];
                    if r == 0.0 {
                        g_alpha += bij2 * (2.0 * alpha);
                        continue;
                    }
                    let a = s5 * (r / ell);
                    if a > 750.0 || !a.is_finite() {
                        continue;
                    }
                    let ea = (-a).exp();
                    let r_ij = (1.0 + a + a * a / 3.0) * ea;
                    let dr_dell = (a * a * (1.0 + a) * ea) / (3.0 * ell);
                    if dr_dell.is_finite() {
                        g_ell += bij2 * (a2 * dr_dell);
                    }
                    g_alpha += bij2 * (2.0 * alpha * r_ij);
                }
            }
        }
        GpKernel::Periodic => {
            let period = params[2];
            for i in 0..n {
                for j in 0..i {
                    let bij2 = 2.0 * b[i * n + j];
                    let r = dist[i * n + j];
                    if r == 0.0 {
                        g_alpha += bij2 * (2.0 * alpha);
                        continue;
                    }
                    let theta = PI * (r / period);
                    if !theta.is_finite() {
                        continue;
                    }
                    let (s, c) = theta.sin_cos();
                    if s == 0.0 {
                        g_alpha += bij2 * (2.0 * alpha);
                        continue;
                    }
                    let u = s.abs() / ell;
                    if u > 30.0 || !u.is_finite() {
                        continue;
                    }
                    let r_ij = (-2.0 * u * u).exp();
                    let dr_dell = (4.0 * r_ij * u * u) / ell;
                    let dr_dp = (4.0 * r_ij * (s / ell) * (c / ell) * theta) / period;
                    g_alpha += bij2 * (2.0 * alpha * r_ij);
                    if dr_dell.is_finite() {
                        g_ell += bij2 * (a2 * dr_dell);
                    }
                    if dr_dp.is_finite() {
                        g_period += bij2 * (a2 * dr_dp);
                    }
                }
            }
        }
        _ => {}
    }

    [g_alpha, g_ell, g_period]
}

/// Binds one certified [`KroneckerGpElimination`] to concrete data.
pub(super) fn bind_kronecker_gp_block(
    elim: &KroneckerGpElimination,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<KroneckerGpBlock, String> {
    let n1 = resolve_dim_len_checked(&plan.model, elim.dim1, &data.dim_sizes)?;
    let n2 = resolve_dim_len_checked(&plan.model, elim.dim2, &data.dim_sizes)?;

    let axis1 = bind_axis_factor(
        n1,
        elim.kernel1,
        &elim.inputs1_name,
        &elim.dim1_name,
        &elim.params1,
        elim.jitter1,
        plan,
        var_c_offset_map,
        data,
    )?;
    let axis2 = bind_axis_factor(
        n2,
        elim.kernel2,
        &elim.inputs2_name,
        &elim.dim2_name,
        &elim.params2,
        elim.jitter2,
        plan,
        var_c_offset_map,
        data,
    )?;

    let y = data.reals.get(&elim.obs_var_name).ok_or_else(|| {
        format!(
            "missing data `{}` for Kronecker GP response",
            elim.obs_var_name
        )
    })?;
    let kernel1 = crate::kronecker_gp::map_gp_kernel_to_cert(elim.kernel1)
        .ok_or_else(|| format!("unsupported Kronecker GP kernel1 {:?}", elim.kernel1))?;
    let kernel2 = crate::kronecker_gp::map_gp_kernel_to_cert(elim.kernel2)
        .ok_or_else(|| format!("unsupported Kronecker GP kernel2 {:?}", elim.kernel2))?;
    if !crate::kronecker_gp::check_kronecker_gp_production_gate(
        &numenomics_cert::KroneckerGpInput {
            n1,
            n2,
            total_obs: y.len(),
            kernel1,
            kernel2,
            hyperparams_positive: true,
            noise_positive: true,
            period_positive1: true,
            period_positive2: true,
        },
    ) {
        return Err(format!(
            "Kronecker GP response `{}` len {} invalid for grid {} * {} ({})",
            elim.obs_var_name,
            y.len(),
            n1,
            n2,
            n1.saturating_mul(n2)
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "non-finite entry in Kronecker GP response `{}`",
            elim.obs_var_name
        ));
    }

    let prior_mean = resolve_kron_mean(plan, elim.prior_mean, n1 * n2, var_c_offset_map, data)?;
    let sigma = resolve_scalar_expr(plan, elim.obs_sd, var_c_offset_map, data)?;

    Ok(KroneckerGpBlock {
        eliminated_name: elim.eliminated_name.clone(),
        obs_var_name: elim.obs_var_name.clone(),
        axis1,
        axis2,
        y: y.clone(),
        prior_mean,
        sigma,
    })
}

#[allow(clippy::too_many_arguments)]
fn bind_axis_factor(
    n: usize,
    kernel: GpKernel,
    inputs_name: &str,
    dim_name: &str,
    param_exprs: &[ExprId],
    jitter_expr: Option<ExprId>,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<KronAxisFactor, String> {
    let x_vals = data
        .reals
        .get(inputs_name)
        .ok_or_else(|| format!("missing data `{inputs_name}` for Kronecker GP inputs"))?;
    let feat_dim = if n == 0 || x_vals.len() == n {
        1
    } else if x_vals.len().is_multiple_of(n) {
        x_vals.len() / n
    } else {
        return Err(format!(
            "Kronecker GP inputs `{inputs_name}` len {} is not a multiple of `{dim_name}` ({n})",
            x_vals.len()
        ));
    };
    if kernel == GpKernel::Periodic && feat_dim != 1 {
        return Err(format!(
            "Periodic Kronecker GP factor `{inputs_name}` requires 1D inputs, got feat_dim={feat_dim}"
        ));
    }
    if x_vals.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "non-finite entry in Kronecker GP inputs `{inputs_name}`"
        ));
    }
    let mut dist = vec![0.0_f64; n * n];
    let mut sq_dist = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..i {
            let mut acc = 0.0_f64;
            for f in 0..feat_dim {
                let d = x_vals[i * feat_dim + f] - x_vals[j * feat_dim + f];
                acc += d * d;
            }
            sq_dist[i * n + j] = acc;
            sq_dist[j * n + i] = acc;
            let r = acc.sqrt();
            dist[i * n + j] = r;
            dist[j * n + i] = r;
        }
    }
    let mut params = Vec::with_capacity(param_exprs.len());
    for &p in param_exprs {
        params.push(resolve_scalar_expr(plan, p, var_c_offset_map, data)?);
    }
    let jitter = match jitter_expr {
        None => 0.0,
        Some(je) => {
            let j = resolve_const_data_scalar(plan, je, data)?;
            if !(j > 0.0 && j.is_finite()) {
                return Err(format!("Kronecker GP factor jitter must be > 0, got {j}"));
            }
            j
        }
    };
    Ok(KronAxisFactor {
        n,
        kernel,
        dist,
        sq_dist,
        params,
        jitter,
    })
}

fn resolve_const_data_scalar(
    plan: &CompiledPlan,
    expr: ExprId,
    data: &BoundData,
) -> Result<f64, String> {
    let d = &plan.post_constrained;
    let mut cur = expr;
    for _ in 0..32 {
        let node = d
            .exprs
            .get(cur)
            .ok_or_else(|| format!("dangling Kronecker GP jitter expr {cur:?}"))?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } if dims.is_empty() => return Ok(*v),
            #[allow(clippy::cast_precision_loss)]
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } if dims.is_empty() => return Ok(*v as f64),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } if dims.is_empty() => {
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    let rv = data
                        .reals
                        .get(&dv.name)
                        .ok_or_else(|| format!("missing data `{}` for jitter", dv.name))?;
                    if rv.len() != 1 {
                        return Err(format!("jitter `{}` must be scalar", dv.name));
                    }
                    return Ok(rv[0]);
                }
                if let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid)
                    && let Some(init) = det.init
                {
                    cur = init;
                    continue;
                }
                return Err("Kronecker GP jitter must be Stage::Data scalar".into());
            }
            _ => return Err("unsupported Kronecker GP jitter expression".into()),
        }
    }
    Err("Kronecker GP jitter resolution exceeded depth limit".into())
}

fn resolve_kron_mean(
    plan: &CompiledPlan,
    expr: ExprId,
    n12: usize,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<KronGpMeanRef, String> {
    let d = &plan.post_constrained;
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        }) => {
            if !v.is_finite() {
                return Err(format!("non-finite Kronecker GP prior mean {v}"));
            }
            Ok(if *v == 0.0 {
                KronGpMeanRef::Zero
            } else {
                KronGpMeanRef::ConstScalar(*v)
            })
        }
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        }) => Ok(if *v == 0 {
            KronGpMeanRef::Zero
        } else {
            KronGpMeanRef::ConstScalar(*v as f64)
        }),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => {
            if let Some(sv) = d.state_vars.iter().find(|v| v.id == *vid) {
                let &off = var_c_offset_map
                    .get(vid)
                    .ok_or_else(|| format!("missing state offset for `{}`", sv.name))?;
                if sv.ty.dims.is_empty() {
                    return Ok(KronGpMeanRef::StateScalar(off));
                }
                if sv.ty.dims.len() == 2 {
                    return Ok(KronGpMeanRef::StateGrid(off));
                }
            }
            if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                let rv = data
                    .reals
                    .get(&dv.name)
                    .ok_or_else(|| format!("missing data `{}` for prior mean", dv.name))?;
                if rv.len() == 1 {
                    return Ok(if rv[0] == 0.0 {
                        KronGpMeanRef::Zero
                    } else {
                        KronGpMeanRef::ConstScalar(rv[0])
                    });
                }
                if rv.len() == n12 {
                    return Ok(KronGpMeanRef::ConstGrid(rv.clone()));
                }
            }
            Err(format!("unsupported Kronecker GP prior mean var {vid:?}"))
        }
        _ => Err(format!("unsupported Kronecker GP prior mean expr {expr:?}")),
    }
}

/// Evaluates the exact marginal log-density `log N(vec(y) | vec(m), K_1 ⊗ K_2 + sigma^2 I)` and
/// accumulates exact analytic gradients into `g_theta` in `O(n_1^3 + n_2^3 + n_1 n_2 (n_1 + n_2))`
/// time, matching `NumenomicsPPL.KroneckerGpV010` 1-for-1!
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub(super) fn kronecker_gp_block_val_grad(
    blk: &KroneckerGpBlock,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
    scratch: &mut KroneckerGpScratch,
) -> Result<f64, Outcome> {
    let n1 = blk.axis1.n;
    let n2 = blk.axis2.n;
    let n12 = n1 * n2;
    if n12 == 0 {
        return Ok(0.0);
    }

    let sigma = blk.sigma.eval(theta);
    if !(sigma > 0.0 && sigma.is_finite()) {
        return Err(Outcome::OutsideSupport);
    }
    let p1_vals: Vec<f64> = blk.axis1.params.iter().map(|p| p.eval(theta)).collect();
    let p2_vals: Vec<f64> = blk.axis2.params.iter().map(|p| p.eval(theta)).collect();

    scratch.ensure_dims(n1, n2);
    let n1n1 = n1 * n1;
    let n2n2 = n2 * n2;

    if !fill_kernel_matrix(
        blk.axis1.kernel,
        &blk.axis1.dist,
        &blk.axis1.sq_dist,
        n1,
        &p1_vals,
        blk.axis1.jitter,
        &mut scratch.k1[..n1n1],
    ) || !fill_kernel_matrix(
        blk.axis2.kernel,
        &blk.axis2.dist,
        &blk.axis2.sq_dist,
        n2,
        &p2_vals,
        blk.axis2.jitter,
        &mut scratch.k2[..n2n2],
    ) {
        return Err(Outcome::OutsideSupport);
    }

    // 1. Symmetric eigendecompositions `K_1 = U_1 diag(lam1) U_1^T` and `K_2 = U_2 diag(lam2) U_2^T`
    //    in `O(n_1^3 + n_2^3)`. Column `k` of `u` stores eigenvector `k`: `U[row, k] = u[k * n + row]`.
    if !symmetric_eigen(
        &mut scratch.k1[..n1n1],
        &mut scratch.lam1[..n1],
        &mut scratch.u1[..n1n1],
        &mut scratch.work1[..2 * n1],
    ) || !symmetric_eigen(
        &mut scratch.k2[..n2n2],
        &mut scratch.lam2[..n2],
        &mut scratch.u2[..n2n2],
        &mut scratch.work2[..2 * n2],
    ) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: format!(
                "Kronecker GP eigendecomposition failed for `{}`",
                blk.obs_var_name
            ),
        });
    }

    // Clamp tiny FP roundoff negative eigenvalues of PSD kernels; reject genuine indefiniteness.
    if !clamp_psd_eigs(&mut scratch.lam1[..n1]) || !clamp_psd_eigs(&mut scratch.lam2[..n2]) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: format!(
                "Kronecker GP factor matrix is not positive semidefinite for `{}`",
                blk.obs_var_name
            ),
        });
    }

    let lam1 = &scratch.lam1[..n1];
    let lam2 = &scratch.lam2[..n2];
    let u1 = &scratch.u1[..n1n1];
    let u2 = &scratch.u2[..n2n2];

    // 2. Residual grid `R[a, b] = y[a, b] - m[a, b]` and Roth matrix-sandwich contraction
    //    `Z = U_1^T R U_2` (`kron_mulVec_eq_matrix_sandwich`).
    let resid = &mut scratch.resid[..n12];
    for idx in 0..n12 {
        let r = blk.y[idx] - blk.prior_mean.eval_at(theta, idx);
        if !r.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: format!("non-finite Kronecker GP residual at index {idx}"),
            });
        }
        resid[idx] = r;
    }

    // `tmp[i, b] = sum_a U_1[a, i] * R[a, b]` (`U_1[a, i] = u1[i * n1 + a]`).
    let tmp = &mut scratch.tmp[..n12];
    for i in 0..n1 {
        let u1_col = &u1[i * n1..(i + 1) * n1];
        let tmp_row = &mut tmp[i * n2..(i + 1) * n2];
        tmp_row.fill(0.0);
        for (a, &u1_ai) in u1_col.iter().enumerate() {
            let r_row = &resid[a * n2..(a + 1) * n2];
            for b in 0..n2 {
                tmp_row[b] += u1_ai * r_row[b];
            }
        }
    }
    // `Z[i, j] = sum_b tmp[i, b] * U_2[b, j]` (`U_2[b, j] = u2[j * n2 + b]`).
    let z_spec = &mut scratch.z_spec[..n12];
    for i in 0..n1 {
        let tmp_row = &tmp[i * n2..(i + 1) * n2];
        let z_row = &mut z_spec[i * n2..(i + 1) * n2];
        for j in 0..n2 {
            let u2_col = &u2[j * n2..(j + 1) * n2];
            let mut s = 0.0_f64;
            for b in 0..n2 {
                s += tmp_row[b] * u2_col[b];
            }
            z_row[j] = s;
        }
    }

    // 3. Spectral log-det, quadratic form, `W[i, j] = Z[i, j] / d[i, j]`, and `g_sigma`.
    let s2 = sigma * sigma;
    let mut log_det = 0.0_f64;
    let mut quad = 0.0_f64;
    let mut sum_w2_minus_dinv = 0.0_f64;
    let w_spec = &mut scratch.w_spec[..n12];
    for (i, &l1) in lam1.iter().enumerate().take(n1) {
        let row = i * n2;
        for j in 0..n2 {
            let d_ij = l1 * lam2[j] + s2;
            let inv_d = 1.0 / d_ij;
            let z_ij = z_spec[row + j];
            let w_ij = z_ij * inv_d;
            w_spec[row + j] = w_ij;
            log_det += d_ij.ln();
            quad += z_ij * w_ij;
            sum_w2_minus_dinv += w_ij * w_ij - inv_d;
        }
    }
    let logp = -(n12 as f64) * HALF_LN_2PI - 0.5 * log_det - 0.5 * quad;

    // 4. Gradient w.r.t. `sigma`: `sigma * sum_{i,j} (W_{ij}^2 - 1/d_{ij})`.
    blk.sigma.add_grad(sigma * sum_w2_minus_dinv, g_theta);

    // 5. Gradient w.r.t. prior mean `m`: `A = U_1 W U_2^T` (only needed if `prior_mean` is a state var).
    if matches!(
        blk.prior_mean,
        KronGpMeanRef::StateScalar(_) | KronGpMeanRef::StateGrid(_)
    ) {
        // `tmp[i, b] = sum_j W[i, j] * U_2[b, j]`.
        for i in 0..n1 {
            let w_row = &w_spec[i * n2..(i + 1) * n2];
            let tmp_row = &mut tmp[i * n2..(i + 1) * n2];
            tmp_row.fill(0.0);
            for (j, &w_ij) in w_row.iter().enumerate() {
                let u2_col = &u2[j * n2..(j + 1) * n2];
                for b in 0..n2 {
                    tmp_row[b] += w_ij * u2_col[b];
                }
            }
        }
        // `grad_m[a, b] = sum_i U_1[a, i] * tmp[i, b]`.
        let grad_m = &mut scratch.grad_m[..n12];
        grad_m.fill(0.0);
        for i in 0..n1 {
            let u1_col = &u1[i * n1..(i + 1) * n1];
            let tmp_row = &tmp[i * n2..(i + 1) * n2];
            for (a, &u1_ai) in u1_col.iter().enumerate() {
                let gm_row = &mut grad_m[a * n2..(a + 1) * n2];
                for b in 0..n2 {
                    gm_row[b] += u1_ai * tmp_row[b];
                }
            }
        }
        blk.prior_mean.add_grad(grad_m, g_theta);
    }

    // 6. Exact cotangent `B_1 = 0.5 * U_1 (W diag(lam2) W^T - diag(s_1)) U_1^T` for axis 1.
    let m1 = &mut scratch.m1[..n1n1];
    for i in 0..n1 {
        let wi = &w_spec[i * n2..(i + 1) * n2];
        for ip in 0..=i {
            let wip = &w_spec[ip * n2..(ip + 1) * n2];
            let mut acc = 0.0_f64;
            for j in 0..n2 {
                acc += wi[j] * lam2[j] * wip[j];
            }
            if i == ip {
                let l1 = lam1[i];
                let mut s1 = 0.0_f64;
                for &l2 in lam2 {
                    s1 += l2 / (l1 * l2 + s2);
                }
                acc -= s1;
            }
            m1[i * n1 + ip] = acc;
            m1[ip * n1 + i] = acc;
        }
    }
    spectral_sandwich_sym(n1, u1, m1, &mut scratch.p1[..n1n1], &mut scratch.b1[..n1n1]);
    let g1 = contract_kernel_cotangent(
        blk.axis1.kernel,
        &blk.axis1.dist,
        &blk.axis1.sq_dist,
        n1,
        &p1_vals,
        &scratch.b1[..n1n1],
    );
    for (idx, p) in blk.axis1.params.iter().enumerate() {
        p.add_grad(g1[idx], g_theta);
    }

    // 7. Exact cotangent `B_2 = 0.5 * U_2 (W^T diag(lam1) W - diag(s_2)) U_2^T` for axis 2.
    let m2 = &mut scratch.m2[..n2n2];
    for j in 0..n2 {
        for jp in 0..=j {
            let mut acc = 0.0_f64;
            for i in 0..n1 {
                acc += w_spec[i * n2 + j] * lam1[i] * w_spec[i * n2 + jp];
            }
            if j == jp {
                let l2 = lam2[j];
                let mut s2_val = 0.0_f64;
                for &l1 in lam1 {
                    s2_val += l1 / (l1 * l2 + s2);
                }
                acc -= s2_val;
            }
            m2[j * n2 + jp] = acc;
            m2[jp * n2 + j] = acc;
        }
    }
    spectral_sandwich_sym(n2, u2, m2, &mut scratch.p2[..n2n2], &mut scratch.b2[..n2n2]);
    let g2 = contract_kernel_cotangent(
        blk.axis2.kernel,
        &blk.axis2.dist,
        &blk.axis2.sq_dist,
        n2,
        &p2_vals,
        &scratch.b2[..n2n2],
    );
    for (idx, p) in blk.axis2.params.iter().enumerate() {
        p.add_grad(g2[idx], g_theta);
    }

    Ok(logp)
}

/// Computes `out = 0.5 * U M U^T` where `U` has columns stored contiguously (`U[a, i] = u[i * n + a]`)
/// and `M` is symmetric row-major `n x n`.
fn spectral_sandwich_sym(n: usize, u: &[f64], m: &[f64], p_buf: &mut [f64], out: &mut [f64]) {
    // `P[a, k] = sum_i U[a, i] * M[i, k]`.
    p_buf.fill(0.0);
    for i in 0..n {
        let u_col = &u[i * n..(i + 1) * n];
        let m_row = &m[i * n..(i + 1) * n];
        for (a, &u_ai) in u_col.iter().enumerate() {
            let p_row = &mut p_buf[a * n..(a + 1) * n];
            for k in 0..n {
                p_row[k] += u_ai * m_row[k];
            }
        }
    }
    // `out[a, b] = 0.5 * sum_k P[a, k] * U[b, k]` (symmetric).
    for a in 0..n {
        let p_row = &p_buf[a * n..(a + 1) * n];
        for b in 0..=a {
            let mut acc = 0.0_f64;
            for k in 0..n {
                acc += p_row[k] * u[k * n + b];
            }
            let val = 0.5 * acc;
            out[a * n + b] = val;
            out[b * n + a] = val;
        }
    }
}

fn clamp_psd_eigs(eigs: &mut [f64]) -> bool {
    let max_eig = eigs.iter().copied().fold(0.0_f64, f64::max);
    let tol = (1e-8 * max_eig.max(1.0)).max(1e-10);
    for lam in eigs.iter_mut() {
        if !lam.is_finite() || *lam < -tol {
            return false;
        }
        if *lam < 0.0 {
            *lam = 0.0;
        }
    }
    true
}

/// Exact spectral conditional reconstruction `f | y, theta` for a latent Kronecker 2D GP
/// (`f: real[n1, n2] ~ N(m, K_1 ⊗ K_2)`, `y | f ~ N(f, sigma^2 I)`) in `O(n_1^3 + n_2^3 + n_1 n_2 (n_1 + n_2))`!
#[allow(clippy::too_many_lines)]
pub(super) fn reconstruct_kronecker_gp_into(
    blk: &KroneckerGpBlock,
    theta: &[f64],
    rng: &mut Substream,
    scratch: &mut KroneckerGpScratch,
    out: &mut [f64],
) -> Result<(), String> {
    let n1 = blk.axis1.n;
    let n2 = blk.axis2.n;
    let n12 = n1 * n2;
    debug_assert_eq!(out.len(), n12);
    if n12 == 0 {
        return Ok(());
    }

    let sigma = blk.sigma.eval(theta);
    if !(sigma > 0.0 && sigma.is_finite()) {
        return Err("Kronecker GP sigma outside positive support during reconstruction".into());
    }
    let p1_vals: Vec<f64> = blk.axis1.params.iter().map(|p| p.eval(theta)).collect();
    let p2_vals: Vec<f64> = blk.axis2.params.iter().map(|p| p.eval(theta)).collect();

    scratch.ensure_dims(n1, n2);
    let n1n1 = n1 * n1;
    let n2n2 = n2 * n2;

    if !fill_kernel_matrix(
        blk.axis1.kernel,
        &blk.axis1.dist,
        &blk.axis1.sq_dist,
        n1,
        &p1_vals,
        blk.axis1.jitter,
        &mut scratch.k1[..n1n1],
    ) || !fill_kernel_matrix(
        blk.axis2.kernel,
        &blk.axis2.dist,
        &blk.axis2.sq_dist,
        n2,
        &p2_vals,
        blk.axis2.jitter,
        &mut scratch.k2[..n2n2],
    ) {
        return Err("Kronecker GP hyperparameters outside positive support".into());
    }

    if !symmetric_eigen(
        &mut scratch.k1[..n1n1],
        &mut scratch.lam1[..n1],
        &mut scratch.u1[..n1n1],
        &mut scratch.work1[..2 * n1],
    ) || !symmetric_eigen(
        &mut scratch.k2[..n2n2],
        &mut scratch.lam2[..n2],
        &mut scratch.u2[..n2n2],
        &mut scratch.work2[..2 * n2],
    ) {
        return Err("Kronecker GP eigendecomposition failed during reconstruction".into());
    }
    if !clamp_psd_eigs(&mut scratch.lam1[..n1]) || !clamp_psd_eigs(&mut scratch.lam2[..n2]) {
        return Err("Kronecker GP factor matrix not PSD during reconstruction".into());
    }

    let lam1 = &scratch.lam1[..n1];
    let lam2 = &scratch.lam2[..n2];
    let u1 = &scratch.u1[..n1n1];
    let u2 = &scratch.u2[..n2n2];

    // Project `Z = U_1^T (Y - M) U_2`.
    let resid = &mut scratch.resid[..n12];
    for idx in 0..n12 {
        resid[idx] = blk.y[idx] - blk.prior_mean.eval_at(theta, idx);
    }
    let tmp = &mut scratch.tmp[..n12];
    for i in 0..n1 {
        let u1_col = &u1[i * n1..(i + 1) * n1];
        let tmp_row = &mut tmp[i * n2..(i + 1) * n2];
        tmp_row.fill(0.0);
        for (a, &u1_ai) in u1_col.iter().enumerate() {
            let r_row = &resid[a * n2..(a + 1) * n2];
            for b in 0..n2 {
                tmp_row[b] += u1_ai * r_row[b];
            }
        }
    }

    // Draw independent spectral conditional coordinates `F_tilde[i, j] ~ N(mu_tilde, v_tilde)`.
    let s2 = sigma * sigma;
    let w_spec = &mut scratch.w_spec[..n12];
    for i in 0..n1 {
        let tmp_row = &tmp[i * n2..(i + 1) * n2];
        let l1 = lam1[i];
        let w_row = &mut w_spec[i * n2..(i + 1) * n2];
        for j in 0..n2 {
            let u2_col = &u2[j * n2..(j + 1) * n2];
            let mut z_ij = 0.0_f64;
            for b in 0..n2 {
                z_ij += tmp_row[b] * u2_col[b];
            }
            let lam_ij = l1 * lam2[j];
            let d_ij = lam_ij + s2;
            let mu_tilde = (lam_ij / d_ij) * z_ij;
            let sd_tilde = ((lam_ij * s2) / d_ij).max(0.0).sqrt();
            w_row[j] = mu_tilde + sd_tilde * rng.normal_f64();
        }
    }

    // Back-transform `F = M + U_1 F_tilde U_2^T`.
    for i in 0..n1 {
        let w_row = &w_spec[i * n2..(i + 1) * n2];
        let tmp_row = &mut tmp[i * n2..(i + 1) * n2];
        tmp_row.fill(0.0);
        for (j, &w_ij) in w_row.iter().enumerate() {
            let u2_col = &u2[j * n2..(j + 1) * n2];
            for b in 0..n2 {
                tmp_row[b] += w_ij * u2_col[b];
            }
        }
    }
    out.fill(0.0);
    for i in 0..n1 {
        let u1_col = &u1[i * n1..(i + 1) * n1];
        let tmp_row = &tmp[i * n2..(i + 1) * n2];
        for (a, &u1_ai) in u1_col.iter().enumerate() {
            let out_row = &mut out[a * n2..(a + 1) * n2];
            for b in 0..n2 {
                out_row[b] += u1_ai * tmp_row[b];
            }
        }
    }
    for (idx, dst) in out.iter_mut().enumerate() {
        *dst += blk.prior_mean.eval_at(theta, idx);
        if !dst.is_finite() {
            return Err(format!(
                "non-finite Kronecker GP reconstruction at index {idx}"
            ));
        }
    }
    Ok(())
}

/// Evaluates exact conditional posterior moments `(mu_post, cov_post)` of `f | y, theta`
/// for auditing and parity tests (`mu_post` len `n1*n2`, `cov_post` len `(n1*n2)^2`).
#[allow(clippy::too_many_lines)]
pub(super) fn kronecker_gp_conditional_moments(
    blk: &KroneckerGpBlock,
    theta: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n1 = blk.axis1.n;
    let n2 = blk.axis2.n;
    let n12 = n1 * n2;
    let sigma = blk.sigma.eval(theta);
    if !(sigma > 0.0 && sigma.is_finite()) {
        return Err("Kronecker GP sigma outside positive support".into());
    }
    let p1_vals: Vec<f64> = blk.axis1.params.iter().map(|p| p.eval(theta)).collect();
    let p2_vals: Vec<f64> = blk.axis2.params.iter().map(|p| p.eval(theta)).collect();
    let mut k1 = vec![0.0_f64; n1 * n1];
    let mut k2 = vec![0.0_f64; n2 * n2];
    if !fill_kernel_matrix(
        blk.axis1.kernel,
        &blk.axis1.dist,
        &blk.axis1.sq_dist,
        n1,
        &p1_vals,
        blk.axis1.jitter,
        &mut k1,
    ) || !fill_kernel_matrix(
        blk.axis2.kernel,
        &blk.axis2.dist,
        &blk.axis2.sq_dist,
        n2,
        &p2_vals,
        blk.axis2.jitter,
        &mut k2,
    ) {
        return Err("Kronecker GP hyperparameters outside positive support".into());
    }
    let mut lam1 = vec![0.0_f64; n1];
    let mut u1 = vec![0.0_f64; n1 * n1];
    let mut work1 = vec![0.0_f64; 2 * n1];
    let mut lam2 = vec![0.0_f64; n2];
    let mut u2 = vec![0.0_f64; n2 * n2];
    let mut work2 = vec![0.0_f64; 2 * n2];
    if !symmetric_eigen(&mut k1, &mut lam1, &mut u1, &mut work1)
        || !symmetric_eigen(&mut k2, &mut lam2, &mut u2, &mut work2)
        || !clamp_psd_eigs(&mut lam1)
        || !clamp_psd_eigs(&mut lam2)
    {
        return Err("Kronecker GP eigendecomposition failed".into());
    }

    let s2 = sigma * sigma;
    // Project `Z = U_1^T (Y - M) U_2`.
    let mut resid = vec![0.0_f64; n12];
    for idx in 0..n12 {
        resid[idx] = blk.y[idx] - blk.prior_mean.eval_at(theta, idx);
    }
    let mut tmp = vec![0.0_f64; n12];
    for i in 0..n1 {
        for a in 0..n1 {
            let u1_ai = u1[i * n1 + a];
            for b in 0..n2 {
                tmp[i * n2 + b] += u1_ai * resid[a * n2 + b];
            }
        }
    }
    let mut mu_tilde = vec![0.0_f64; n12];
    let mut var_tilde = vec![0.0_f64; n12];
    for i in 0..n1 {
        for j in 0..n2 {
            let mut z_ij = 0.0_f64;
            for b in 0..n2 {
                z_ij += tmp[i * n2 + b] * u2[j * n2 + b];
            }
            let lam_ij = lam1[i] * lam2[j];
            let d_ij = lam_ij + s2;
            mu_tilde[i * n2 + j] = (lam_ij / d_ij) * z_ij;
            var_tilde[i * n2 + j] = (lam_ij * s2) / d_ij;
        }
    }
    // `mu_post = M + U_1 mu_tilde U_2^T`.
    tmp.fill(0.0);
    for i in 0..n1 {
        for j in 0..n2 {
            let mt = mu_tilde[i * n2 + j];
            for b in 0..n2 {
                tmp[i * n2 + b] += mt * u2[j * n2 + b];
            }
        }
    }
    let mut mu_post = vec![0.0_f64; n12];
    for i in 0..n1 {
        for a in 0..n1 {
            let u1_ai = u1[i * n1 + a];
            for b in 0..n2 {
                mu_post[a * n2 + b] += u1_ai * tmp[i * n2 + b];
            }
        }
    }
    for (idx, m) in mu_post.iter_mut().enumerate().take(n12) {
        *m += blk.prior_mean.eval_at(theta, idx);
    }

    // `cov_post = (U_1 ⊗ U_2) diag(var_tilde) (U_1 ⊗ U_2)^T`.
    let mut cov_post = vec![0.0_f64; n12 * n12];
    for p in 0..n12 {
        let a = p / n2;
        let b = p % n2;
        for q in 0..=p {
            let ap = q / n2;
            let bp = q % n2;
            let mut acc = 0.0_f64;
            for i in 0..n1 {
                let u1_prod = u1[i * n1 + a] * u1[i * n1 + ap];
                let row = i * n2;
                for j in 0..n2 {
                    acc += u1_prod * u2[j * n2 + b] * u2[j * n2 + bp] * var_tilde[row + j];
                }
            }
            cov_post[p * n12 + q] = acc;
            cov_post[q * n12 + p] = acc;
        }
    }
    Ok((mu_post, cov_post))
}
