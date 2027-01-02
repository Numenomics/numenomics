//! General `ModelGraph` v2 (`numenomics-model`) -> `numenomics-ir::CompiledDensity`
//! lowering for surviving uncollapsed factors, vector/matrix latents, dependent support
//! bounds, GPs, scans, ODEs, and `compile_black_box` (Regime 3) execution.
//!
//! Keeps all `numenomics-ir::density_builder` types strictly encapsulated inside this
//! module and never shares evaluation kernels with the independent `numenomics-ref`
//! Reference Interpreter.

use crate::conjugate::NonGaussianConjugateElimination;
use crate::dynamic_block::{DynamicBlockElimination, extract_sole_obs_group_index_var};
use crate::logquad_multi_obs::MultiObsBlockDiagElimination;
use crate::non_center::{NonCenterRewrite, PartialCenterRewrite};
use crate::plan::{AblatablePass, CompiledPlan, CoordinateSpace, resolve_dim_len_checked};
use crate::runtime::BoundData;
use crate::runtime::bijectors::{
    UNIT_VECTOR_MIN_NORM_SQ, checked_chol_cov_packed_len, checked_lower_tri_len,
    checked_strict_lower_tri_len, decode_flat_coords,
};
use crate::thin_qr::{ThinQrConfig, ThinQrDesignReport, ThinQrRewrite, stan_scaled_thin_qr};
use numenomics_cert::{ConjugateFamily, ConjugateObsAccess, DynamicBlockTermAccess, ObsIndexSpec};
use numenomics_core::dense::{matrix_inverse_row_major, qr_thin_row_major};
use numenomics_core::special::{HALF_LN_2PI, LN_PI, lgamma};
use numenomics_ir::density_builder::{
    BranchCmp, CompiledVectorMap, NativeDensityBuilder, packed_lower_idx,
};
use numenomics_ir::graph::{Expr, FactorKind as IrFactorKind, UnOp};
use numenomics_ir::sparse_gaussian::{SparseGaussianPlan, SparseGaussianWorkspace};
use numenomics_ir::{CompiledDensity, ProgramScratch};
use numenomics_model::{
    ALGEBRA_SOLVER_DEFAULT_F_TOL, ALGEBRA_SOLVER_DEFAULT_MAX_STEPS, ALGEBRA_SOLVER_DEFAULT_REL_TOL,
    Atom, BijectorKind, Bounds, Density, DensityKernel, DimId, DistFamily, DistModifier, Dtype,
    ExprId, ExprKind, Factor, FactorId, FactorKind, GpKernel, HELMERT_COLLAPSED_PRIOR_KERNEL,
    HELMERT_ZERO_MEAN_PRIOR_KERNEL, LinOp, LinalgKernel, Literal, MATRIX_INVERSE_KERNEL, MapOp,
    Model, ODE_BDF_DEFAULT_ATOL, ODE_BDF_DEFAULT_MAX_STEPS, ODE_BDF_DEFAULT_RTOL, ODE_BDF_TWO_POOL,
    ODE_RK45_DEFAULT_ATOL, ODE_RK45_DEFAULT_MAX_STEPS, ODE_RK45_DEFAULT_RTOL,
    ODE_RK45_LOTKA_VOLTERRA, ODE_RK45_ONE_COMP_MM, ODE_RK45_SIR, PARTIAL_CENTER_FWD_KERNEL,
    PARTIAL_CENTER_PRIOR_KERNEL, QR_THIN_Q_KERNEL, QR_THIN_R_KERNEL, ReduceOp, SCATTER_KERNEL,
    ScanOutput, Support, THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL,
    THIN_QR_R_AST_INV_KERNEL, VEC_LIKE_KERNEL, VarDecl, VarId, VarKind, expr_uses_plate_index,
    project_broadcast_flat_index,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};
use std::sync::Arc;

/// Tolerance for symmetry of covariance matrices and zero upper triangle of Cholesky factors.
const MATRIX_STRUCTURE_TOL: f64 = 1e-8;

/// Minimum multiply-add work before emitting a fused BLAS/SIMD `ConstMatMul` or `MatMul`.
const MIN_MATMUL_WORK: usize = 64;

/// Lowered dynamic comparison `(cmp, lhs_id, rhs_id, lhs_tensor, rhs_tensor)`.
type DirectDynamicCmp = (BranchCmp, ExprId, ExprId, SymTensor, SymTensor);

/// Untaken-lane finite witness tensor `(dims, shape, values)`.
type UntakenWitnessTensor = (Vec<DimId>, Vec<usize>, Vec<f64>);

/// Symbolic row-major tensor of `numenomics-ir` [`Expr`] elements.
#[derive(Clone, Debug)]
struct SymTensor {
    dims: Vec<DimId>,
    shape: Vec<usize>,
    data: Vec<Expr>,
}

impl SymTensor {
    fn scalar(expr: Expr) -> Self {
        Self {
            dims: Vec::new(),
            shape: Vec::new(),
            data: vec![expr],
        }
    }

    fn from_vec(dims: Vec<DimId>, shape: Vec<usize>, data: Vec<Expr>) -> Self {
        Self { dims, shape, data }
    }

    fn is_scalar(&self) -> bool {
        self.dims.is_empty() && self.data.len() == 1
    }

    fn as_scalar(&self) -> Result<&Expr, String> {
        if self.data.len() == 1 {
            Ok(&self.data[0])
        } else {
            Err(format!(
                "expected scalar tensor, got shape {:?}",
                self.shape
            ))
        }
    }
}

/// Compiled pure-Rust evaluator for Pass 5 non-centered reconstruction
/// (`theta -> [centered_0..., centered_1..., ..., nc_log_jacobian]`).
#[derive(Debug, Clone)]
pub(crate) struct NcReconEvaluator {
    /// `(centered_name, offset, len)` slices inside `map`'s output vector.
    pub(crate) slices: Vec<(String, usize, usize)>,
    /// Compiled map from constrained surviving `theta` (`total_c_dim`) to
    /// reconstructed centered coordinates plus the total Pass 5 log-Jacobian.
    pub(crate) map: CompiledVectorMap,
}

impl NcReconEvaluator {
    pub(crate) fn eval_into_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "nc_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }

    pub(crate) fn eval_centered(&self, theta: &[f64]) -> Result<Vec<(String, Vec<f64>)>, String> {
        let mut flat_out = vec![0.0_f64; self.map.out_dim()];
        let mut scratch = ProgramScratch::default();
        self.eval_into_with_scratch(theta, &mut flat_out, &mut scratch)?;
        Ok(self
            .slices
            .iter()
            .map(|(name, off, len)| (name.clone(), flat_out[*off..*off + *len].to_vec()))
            .collect())
    }

    pub(crate) fn eval_jacobian(&self, theta: &[f64]) -> Result<f64, String> {
        let mut flat_out = vec![0.0_f64; self.map.out_dim()];
        let mut scratch = ProgramScratch::default();
        self.eval_into_with_scratch(theta, &mut flat_out, &mut scratch)?;
        let jac = flat_out.last().copied().unwrap_or(0.0);
        if !jac.is_finite() {
            return Err("non-centered scale must be strictly positive".into());
        }
        Ok(jac)
    }
}

/// Compiled pure-Rust evaluator for Pass 4 multi-observation affine-Gaussian conditional
/// moments (`theta -> [(mean_g, sd_g) for each group g of each eliminated block]`).
#[derive(Debug, Clone)]
pub(crate) struct MultiObsReconEvaluator {
    /// `(eliminated_name, offset, group_count)` slices inside `map`'s output vector
    /// (each group occupies 2 consecutive slots: `[mean_g, sd_g]`).
    pub(crate) blocks: Vec<(String, usize, usize)>,
    /// Compiled map from constrained surviving `theta` (`total_c_dim`) to
    /// flattened `[mean_0, sd_0, mean_1, sd_1, ...]`.
    pub(crate) map: CompiledVectorMap,
}

impl MultiObsReconEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "multi_obs_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }

    pub(crate) fn eval_moments(
        &self,
        theta: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let &(ref name, off, group_count) = self
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("multi-obs block {block_idx} out of range"))?;
        let mut flat_out = vec![0.0_f64; self.map.out_dim()];
        let mut scratch = ProgramScratch::default();
        self.eval_flat_with_scratch(theta, &mut flat_out, &mut scratch)?;
        let mut moments = Vec::with_capacity(group_count);
        for g in 0..group_count {
            let mean = flat_out[off + 2 * g];
            let sd = flat_out[off + 2 * g + 1];
            if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                return Err(format!(
                    "invalid conditional moments for `{name}[{g}]`: mean={mean}, sd={sd}"
                ));
            }
            moments.push((mean, sd));
        }
        Ok(moments)
    }
}

/// One bound dynamic sparse Gaussian block inside [`DynamicBlockReconEvaluator`].
#[derive(Debug, Clone)]
pub(crate) struct DynamicBlockReconBlock {
    /// Cached AMD-ordered symbolic simplicial Cholesky plan.
    pub(crate) plan: Arc<SparseGaussianPlan>,
    /// Forward permutation `orig = perm_fwd[perm]`.
    pub(crate) perm_fwd: Vec<usize>,
    /// Offset of `q_lower[0..plan.a_nnz()]` inside `map`'s output vector.
    pub(crate) q_offset: usize,
    /// Offset of `b[0..plan.dim()]` inside `map`'s output vector.
    pub(crate) b_offset: usize,
    /// Optional `(mu_offset, tau_offset)` inside `map`'s output vector when conditional draws
    /// are sampled in whitened coordinates `z | y, θ` and mapped via
    /// `x[orig] = mu[orig] + tau[orig] * z[orig]` (zero division by `tau^2`, exact even when
    /// `tau = 1e-200`).
    pub(crate) whitened_affine: Option<(usize, usize)>,
    /// Eliminated variables in original unpermuted coordinate order: `(name, orig_offset, len)`.
    pub(crate) vars: Vec<(String, usize, usize)>,
}

/// Compiled pure-Rust evaluator for Pass 4 dynamic sparse Gaussian conditional sampling
/// (`theta -> [(q_lower, b) for each dynamic block]`, followed by exact triangular solve
/// `L^T x = L^T m + z`, `z ~ N(0, I)`).
#[derive(Debug, Clone)]
pub(crate) struct DynamicBlockReconEvaluator {
    pub(crate) blocks: Vec<DynamicBlockReconBlock>,
    pub(crate) map: CompiledVectorMap,
}

impl DynamicBlockReconEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "dynamic_block_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }

    pub(crate) fn sample_block_into(
        &self,
        block_idx: usize,
        flat_params: &[f64],
        z_std_normal: &[f64],
        ws: &mut SparseGaussianWorkspace,
        x_perm_buf: &mut [f64],
        x_orig_out: &mut [f64],
    ) -> Result<(), String> {
        let blk = self
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("dynamic block {block_idx} out of range"))?;
        let dim = blk.plan.dim();
        let a_nnz = blk.plan.a_nnz();
        let q_lower = &flat_params[blk.q_offset..blk.q_offset + a_nnz];
        let linear_b = &flat_params[blk.b_offset..blk.b_offset + dim];
        if blk
            .plan
            .sample_conditional(q_lower, linear_b, &z_std_normal[..dim], ws, x_perm_buf)
            .is_none()
        {
            return Err(format!(
                "dynamic block {block_idx} conditional Cholesky/solve failed (non-SPD or non-finite)"
            ));
        }
        for (p, &orig_idx) in blk.perm_fwd.iter().enumerate() {
            x_orig_out[orig_idx] = x_perm_buf[p];
        }
        if let Some((mu_off, tau_off)) = blk.whitened_affine {
            let mu_slice = &flat_params[mu_off..mu_off + dim];
            let tau_slice = &flat_params[tau_off..tau_off + dim];
            for k in 0..dim {
                let mu_k = mu_slice[k];
                let tau_k = tau_slice[k];
                if !mu_k.is_finite() || !tau_k.is_finite() || tau_k <= 0.0 {
                    return Err(format!(
                        "dynamic block {block_idx} invalid whitened affine params at coord {k}: mu={mu_k}, tau={tau_k}"
                    ));
                }
                x_orig_out[k] = mu_k + tau_k * x_orig_out[k];
            }
        }
        Ok(())
    }
}

/// Precomputed data-load sufficient statistics for one Pass 4 non-Gaussian conjugate elimination.
struct BoundConjugateStats {
    group_count: usize,
    event_len: usize,
    /// Per-group (or per-(group, category)) count sums `S_{y,g}`.
    sum_y: Vec<f64>,
    /// Per-group auxiliary sum: failures `∑(n - y)` for Beta-Binomial, exposures `∑ e_i` for
    /// Gamma-Poisson, unused for Dirichlet-Multinomial.
    sum_aux: Vec<f64>,
    /// Per-group total trials/counts `∑ n_i`.
    sum_n: Vec<f64>,
    /// Exact combinatorial/exposure log constant `C_g` (`ExactNorm`).
    log_const: Vec<f64>,
    /// True if any bound count/trial/exposure violates distribution support.
    outside_support: bool,
}

/// One bound non-Gaussian conjugate block inside [`ConjugateReconEvaluator`].
#[derive(Debug, Clone)]
pub(crate) struct ConjugateReconBlock {
    pub(crate) family: ConjugateFamily,
    pub(crate) eliminated_name: String,
    /// Number of independent groups `G` (`1` for an unplated scalar or simplex latent).
    pub(crate) group_count: usize,
    /// Number of simplex categories `K` for `DirichletMultinomial` (`1` for scalar families).
    pub(crate) event_len: usize,
    /// Start offset of this block's posterior parameters inside `map`'s output vector:
    /// - `BetaBinomial`: `2 * group_count` slots (`[alpha'_0, beta'_0, ...]`)
    /// - `GammaPoisson`: `2 * group_count` slots (`[shape'_0, rate'_0, ...]`)
    /// - `DirichletMultinomial`: `group_count * event_len` slots (`[alpha'_{0,0}, ...]`)
    pub(crate) param_offset: usize,
}

/// Compiled pure-Rust evaluator for Pass 4 non-Gaussian conjugate posterior parameters
/// (`theta -> posterior Beta / Gamma / Dirichlet hyperparameters`).
#[derive(Debug, Clone)]
pub(crate) struct ConjugateReconEvaluator {
    pub(crate) blocks: Vec<ConjugateReconBlock>,
    pub(crate) map: CompiledVectorMap,
}

impl ConjugateReconEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "conjugate_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }
}

/// Result of lowering `plan.post_constrained` (minus certified Pass 3/4/5 factors)
/// into a batched SIMD [`CompiledDensity`].
#[derive(Debug, Clone)]
pub(crate) struct LoweredDensity {
    pub(crate) compiled: CompiledDensity,
    /// True if a static/data observation violated distribution support or truncation bounds
    /// (`log p == -inf` everywhere).
    pub(crate) always_outside_support: bool,
    /// Ordered unconstrained variable layout `(name, c_offset, c_len, u_offset, u_len)`.
    pub(crate) vars: Vec<LoweredVar>,
    /// Compiled map from unconstrained `q` -> constrained surviving `theta` (used by
    /// `forward_transform`, `reconstruct`, and hybrid Pass 3/4 evaluations).
    pub(crate) forward_map: CompiledVectorMap,
    /// Optional compiled evaluator for Pass 5 non-centered reconstruction and log-Jacobian
    /// (supports nested/plate-indexed `loc` and `scale` expressions).
    pub(crate) nc_recon: Option<NcReconEvaluator>,
    /// Optional compiled evaluator for Pass 4 multi-observation affine-Gaussian conditional
    /// moments `(mean_g, sd_g)` (supports arbitrary offsets, slopes, per-group priors, and masks).
    pub(crate) multi_obs_recon: Option<MultiObsReconEvaluator>,
    /// Optional compiled evaluator for Pass 4 dynamic sparse Gaussian conditional sampling.
    pub(crate) dynamic_block_recon: Option<DynamicBlockReconEvaluator>,
    /// Optional compiled evaluator for Pass 4 non-Gaussian conjugate posterior redraw parameters.
    pub(crate) conjugate_recon: Option<ConjugateReconEvaluator>,
    pub(crate) total_u_dim: usize,
    pub(crate) total_c_dim: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct LoweredVar {
    pub(crate) id: VarId,
    pub(crate) name: String,
    pub(crate) dims: Vec<DimId>,
    pub(crate) shape: Vec<usize>,
    pub(crate) c_offset: usize,
    pub(crate) c_len: usize,
    pub(crate) u_offset: usize,
    pub(crate) u_len: usize,
}

/// Compiled pure-Rust evaluator for all `model.emits` given full original constrained
/// continuous parameters.
#[derive(Debug, Clone)]
pub(crate) struct EmitsEvaluator {
    pub(crate) param_order: Vec<(String, usize)>,
    pub(crate) emit_slices: Vec<(String, usize, usize)>,
    pub(crate) map: CompiledVectorMap,
}

impl EmitsEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        input: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) {
        self.map.eval_with_scratch(input, flat_out, scratch);
    }

    pub(crate) fn eval(
        &self,
        values: &BTreeMap<String, Vec<f64>>,
    ) -> Result<BTreeMap<String, Vec<f64>>, String> {
        let mut input = Vec::with_capacity(self.map.dim());
        for (name, len) in &self.param_order {
            let vals = values
                .get(name)
                .ok_or_else(|| format!("missing reconstructed parameter `{name}` for emit eval"))?;
            if vals.len() != *len {
                return Err(format!(
                    "reconstructed parameter `{name}` len {} != expected {len}",
                    vals.len()
                ));
            }
            input.extend_from_slice(vals);
        }
        let mut flat_out = vec![0.0_f64; self.map.out_dim()];
        let mut scratch = ProgramScratch::default();
        self.eval_flat_with_scratch(&input, &mut flat_out, &mut scratch);
        let mut out = BTreeMap::new();
        for (name, offset, len) in &self.emit_slices {
            out.insert(name.clone(), flat_out[*offset..*offset + *len].to_vec());
        }
        Ok(out)
    }
}

/// Lowers `plan.post_constrained` (excluding factors in `claimed_factors`) into a
/// [`CompiledDensity`] with exact reverse-mode AD and Pass 6 bijectors (including
/// parameter-dependent bounds in topological dependency order).
///
/// # Errors
/// Returns an explicit error string if any dynamic dimension is missing, any data array
/// is missing or out of bounds, or any expression/distribution/kernel is unsupported.
#[allow(clippy::too_many_lines)]
pub(crate) fn lower_post_constrained(
    plan: &CompiledPlan,
    data: &BoundData,
    claimed_factors: &BTreeSet<FactorId>,
) -> Result<LoweredDensity, String> {
    let density = &plan.post_constrained;
    let dim_sizes = resolve_all_dims(&plan.model, data)?;
    let unconstrained = plan.coordinates == CoordinateSpace::Unconstrained;

    // 1. Validate executable `plan.bijectors` against `derive_bijectors(post_constrained)` and
    //    assign canonical declaration-order offsets for every surviving state variable.
    if unconstrained {
        let mut seen = BTreeSet::new();
        for bt in &plan.bijectors {
            if !seen.insert(bt.var) {
                return Err(format!("duplicate bijector entry for {:?}", bt.var));
            }
        }
        let expected_bijectors = crate::logquad::derive_bijectors(density);
        if plan.bijectors != expected_bijectors {
            return Err(
                "plan.bijectors does not match derive_bijectors(post_constrained)".to_owned(),
            );
        }
    } else {
        if !plan.bijectors.is_empty() {
            return Err("constrained-coordinate plan must not carry Pass 6 bijectors".to_owned());
        }
        if !plan.helmert_zero_means.is_empty() {
            return Err(
                "HelmertZeroMean requires Pass 6 ZeroSum bijectors (`optimize >= 6` or `with_charts`)"
                    .to_owned(),
            );
        }
    }
    let bijector_map: BTreeMap<VarId, &BijectorKind> = plan
        .bijectors
        .iter()
        .map(|bt| (bt.var, &bt.bijector))
        .collect();
    for hz in &plan.helmert_zero_means {
        if bijector_map.get(&hz.u_zs_var).copied()
            != Some(&BijectorKind::ZeroSum { dim: hz.plate_dim })
        {
            return Err(format!(
                "HelmertZeroMean `{}` missing exact ZeroSum bijector on `{}`",
                hz.group_name, hz.u_zs_name
            ));
        }
    }

    let mut lowered_vars = Vec::with_capacity(density.state_vars.len());
    let mut c_offset = 0usize;
    let mut u_offset = 0usize;
    for v in &density.state_vars {
        if matches!(v.ty.support, Support::Finite(_)) {
            return Err(format!(
                "cannot lower un-marginalized discrete finite latent `{}` into continuous CompiledDensity",
                v.name
            ));
        }
        let shape: Vec<usize> = v.ty.dims.iter().map(|d| dim_sizes[d]).collect();
        let c_len: usize = shape
            .iter()
            .product::<usize>()
            .max(usize::from(shape.is_empty()));
        let u_len = if unconstrained {
            unconstrained_len_for_var(v, bijector_map.get(&v.id).copied(), c_len, &dim_sizes)?
        } else {
            c_len
        };
        lowered_vars.push(LoweredVar {
            id: v.id,
            name: v.name.clone(),
            dims: v.ty.dims.clone(),
            shape,
            c_offset,
            c_len,
            u_offset,
            u_len,
        });
        c_offset += c_len;
        u_offset += u_len;
    }
    let total_constrained_dim = c_offset;
    let total_unconstrained_dim = u_offset;

    // 2. Build lowering context on `NativeDensityBuilder::over_reals(total_unconstrained_dim)`
    //    (and a mirror factor-free builder to compile `forward_map: q -> theta`).
    let mut ctx = LowerCtx::new(
        density,
        &plan.model,
        &dim_sizes,
        data,
        total_unconstrained_dim,
        unconstrained,
    )?;
    ctx.builder
        .set_opt_flags(plan.ablated_passes.program_opt_flags());
    ctx.enable_batched_mv_normal = !plan.ablated_passes.contains(AblatablePass::BatchedMvNormal);
    ctx.enable_check_elision = !plan.ablated_passes.contains(AblatablePass::CheckElision);
    let mut fwd_ctx = LowerCtx::new(
        density,
        &plan.model,
        &dim_sizes,
        data,
        total_unconstrained_dim,
        unconstrained,
    )?;
    fwd_ctx
        .builder
        .set_opt_flags(plan.ablated_passes.program_opt_flags());

    // 3. Lower state variables in topological support-bound dependency order.
    let topo_order = topo_sort_state_vars(density, &plan.model)?;
    let mut fwd_jac_terms = Vec::new();
    for idx in topo_order {
        let v = &density.state_vars[idx];
        let lv = &lowered_vars[idx];
        let bij = if unconstrained {
            bijector_map.get(&v.id).copied()
        } else {
            None
        };
        let _ = ctx.lower_state_var(v, lv, bij, true)?;
        let lj = fwd_ctx.lower_state_var(v, lv, bij, false)?;
        fwd_jac_terms.extend(lj);
    }

    // 4. Compile `forward_map: q -> [theta[0..total_constrained_dim], log_abs_det_jacobian]` in canonical order.
    let mut theta_and_jac = Vec::with_capacity(total_constrained_dim + 1);
    for lv in &lowered_vars {
        let t = fwd_ctx
            .vars
            .get(&lv.id)
            .ok_or_else(|| format!("missing lowered var `{}`", lv.name))?;
        theta_and_jac.extend(t.data.iter().cloned());
    }
    theta_and_jac.push(sum_exprs(fwd_jac_terms));
    let forward_map = fwd_ctx.builder.finish_vector_map(&theta_and_jac)?;
    drop(fwd_ctx.vars);

    // 5. Lower all `deterministic_vars` in topological dependency order (using plate-free
    //    vectorized `nc.loc` / `nc.scale` for Pass 5 non-centered bindings).
    let nc_by_centered: BTreeMap<VarId, &NonCenterRewrite> = plan
        .non_centerings
        .iter()
        .map(|nc| (nc.centered_var, nc))
        .collect();
    let pc_by_centered: BTreeMap<VarId, &PartialCenterRewrite> = plan
        .partial_centerings
        .iter()
        .map(|pc| (pc.centered_var, pc))
        .collect();
    let qr_by_beta: BTreeMap<VarId, &ThinQrRewrite> = plan
        .thin_qr_rewrites
        .iter()
        .map(|qr| (qr.beta_var, qr))
        .collect();
    let det_topo_order = topo_sort_deterministic_vars(density, &plan.model, &nc_by_centered)?;
    for &idx in &det_topo_order {
        let dv = &density.deterministic_vars[idx];
        let _ = ctx.lower_det_var(dv, &nc_by_centered, &pc_by_centered, &qr_by_beta)?;
    }

    // 5b. When Pass 5 deterministic reparameterizations (non-centerings, partial centerings,
    //     or thin-QR) are present, compile a direct constrained-space reconstruction map
    //     `theta -> [reconstructed_0..., ..., pass5_log_jacobian]`.
    let nc_recon = if plan.non_centerings.is_empty()
        && plan.partial_centerings.is_empty()
        && plan.thin_qr_rewrites.is_empty()
    {
        None
    } else {
        let mut nc_ctx = LowerCtx::new(
            density,
            &plan.model,
            &dim_sizes,
            data,
            total_constrained_dim,
            false,
        )?;
        for lv in &lowered_vars {
            let slots: Vec<Expr> = (lv.c_offset..lv.c_offset + lv.c_len)
                .map(Expr::slot)
                .collect();
            nc_ctx.vars.insert(
                lv.id,
                SymTensor::from_vec(lv.dims.clone(), lv.shape.clone(), slots),
            );
        }
        // The constrained reconstruction sees exactly the same data. Move
        // the cached decompositions across builders without copying Q.
        nc_ctx.thin_qr_cache = std::mem::take(&mut ctx.thin_qr_cache);
        let mut nc_jac_terms = Vec::new();
        for &idx in &det_topo_order {
            let dv = &density.deterministic_vars[idx];
            if let Some(jac_terms) =
                nc_ctx.lower_det_var(dv, &nc_by_centered, &pc_by_centered, &qr_by_beta)?
            {
                nc_jac_terms.extend(jac_terms);
            }
        }
        ctx.thin_qr_cache = nc_ctx.thin_qr_cache;
        let mut slices = Vec::with_capacity(
            plan.non_centerings.len() + plan.partial_centerings.len() + plan.thin_qr_rewrites.len(),
        );
        let mut out_exprs = Vec::new();
        for qr in &plan.thin_qr_rewrites {
            let t = nc_ctx
                .vars
                .get(&qr.beta_var)
                .ok_or_else(|| format!("missing lowered thin-QR variable `{}`", qr.beta_name))?;
            let off = out_exprs.len();
            let len = t.data.len();
            out_exprs.extend(t.data.iter().cloned());
            slices.push((qr.beta_name.clone(), off, len));
        }
        for pc in &plan.partial_centerings {
            let t = nc_ctx.vars.get(&pc.centered_var).ok_or_else(|| {
                format!(
                    "missing lowered partial-centered variable `{}`",
                    pc.centered_name
                )
            })?;
            let off = out_exprs.len();
            let len = t.data.len();
            out_exprs.extend(t.data.iter().cloned());
            slices.push((pc.centered_name.clone(), off, len));
        }
        for nc in &plan.non_centerings {
            let t = nc_ctx.vars.get(&nc.centered_var).ok_or_else(|| {
                format!(
                    "missing lowered non-centered variable `{}`",
                    nc.centered_name
                )
            })?;
            let off = out_exprs.len();
            let len = t.data.len();
            out_exprs.extend(t.data.iter().cloned());
            slices.push((nc.centered_name.clone(), off, len));
        }
        out_exprs.push(sum_exprs(nc_jac_terms));
        let map = nc_ctx.builder.finish_vector_map(&out_exprs)?;
        Some(NcReconEvaluator { slices, map })
    };

    // 5c. When Pass 4 multi-observation affine-Gaussian eliminations are present, compile a
    //     direct constrained-space conditional moments map `theta -> [(mean_g, sd_g)...]`.
    let multi_obs_recon = if plan.multi_obs_eliminations.is_empty() {
        None
    } else {
        let mut mo_ctx = LowerCtx::new(
            density,
            &plan.model,
            &dim_sizes,
            data,
            total_constrained_dim,
            false,
        )?;
        for lv in &lowered_vars {
            let slots: Vec<Expr> = (lv.c_offset..lv.c_offset + lv.c_len)
                .map(Expr::slot)
                .collect();
            mo_ctx.vars.insert(
                lv.id,
                SymTensor::from_vec(lv.dims.clone(), lv.shape.clone(), slots),
            );
        }
        for &idx in &det_topo_order {
            let dv = &density.deterministic_vars[idx];
            let _ = mo_ctx.lower_det_var(dv, &nc_by_centered, &pc_by_centered, &qr_by_beta)?;
        }
        let mut blocks = Vec::with_capacity(plan.multi_obs_eliminations.len());
        let mut out_exprs = Vec::new();
        for elim in &plan.multi_obs_eliminations {
            let group_count = dim_sizes[&elim.plate_dim];
            let off = out_exprs.len();
            let moment_exprs = mo_ctx.lower_multi_obs_moments(elim, data)?;
            out_exprs.extend(moment_exprs);
            blocks.push((elim.eliminated_name.clone(), off, group_count));
        }
        let map = mo_ctx.builder.finish_vector_map(&out_exprs)?;
        Some(MultiObsReconEvaluator { blocks, map })
    };

    // 5d. When Pass 4 dynamic sparse Gaussian block eliminations are present, build their
    //     AMD-ordered `SparseGaussianPlan`s once and compile a direct constrained-space
    //     parameter map `theta -> [(q_lower, b)...]` for exact `L^T` conditional back-sampling.
    let mut dynamic_block_plans = Vec::with_capacity(plan.dynamic_block_eliminations.len());
    for elim in &plan.dynamic_block_eliminations {
        dynamic_block_plans.push(build_dynamic_block_plan(elim, &dim_sizes, data)?);
    }
    let dynamic_block_recon = if plan.dynamic_block_eliminations.is_empty() {
        None
    } else {
        let mut db_ctx = LowerCtx::new(
            density,
            &plan.model,
            &dim_sizes,
            data,
            total_constrained_dim,
            false,
        )?;
        for lv in &lowered_vars {
            let slots: Vec<Expr> = (lv.c_offset..lv.c_offset + lv.c_len)
                .map(Expr::slot)
                .collect();
            db_ctx.vars.insert(
                lv.id,
                SymTensor::from_vec(lv.dims.clone(), lv.shape.clone(), slots),
            );
        }
        for &idx in &det_topo_order {
            let dv = &density.deterministic_vars[idx];
            let _ = db_ctx.lower_det_var(dv, &nc_by_centered, &pc_by_centered, &qr_by_beta)?;
        }
        let mut blocks = Vec::with_capacity(plan.dynamic_block_eliminations.len());
        let mut out_exprs = Vec::new();
        for (elim, bound) in plan
            .dynamic_block_eliminations
            .iter()
            .zip(&dynamic_block_plans)
        {
            let (q_lower, linear_b, whitened_affine) = if let Some((q_w, b_w, mu_w, tau_w)) =
                db_ctx.try_lower_dynamic_block_whitened_recon_system(elim, data, bound)?
            {
                let q_offset = out_exprs.len();
                out_exprs.extend(q_w);
                let b_offset = out_exprs.len();
                out_exprs.extend(b_w);
                let mu_offset = out_exprs.len();
                out_exprs.extend(mu_w);
                let tau_offset = out_exprs.len();
                out_exprs.extend(tau_w);
                blocks.push(DynamicBlockReconBlock {
                    plan: Arc::clone(&bound.plan),
                    perm_fwd: bound.perm_fwd.clone(),
                    q_offset,
                    b_offset,
                    whitened_affine: Some((mu_offset, tau_offset)),
                    vars: bound.vars.clone(),
                });
                continue;
            } else {
                let (q_l, b_l, _base) = db_ctx.lower_dynamic_block_system(elim, data, bound)?;
                (q_l, b_l, None)
            };
            let q_offset = out_exprs.len();
            out_exprs.extend(q_lower);
            let b_offset = out_exprs.len();
            out_exprs.extend(linear_b);
            blocks.push(DynamicBlockReconBlock {
                plan: Arc::clone(&bound.plan),
                perm_fwd: bound.perm_fwd.clone(),
                q_offset,
                b_offset,
                whitened_affine,
                vars: bound.vars.clone(),
            });
        }
        let map = db_ctx.builder.finish_vector_map(&out_exprs)?;
        Some(DynamicBlockReconEvaluator { blocks, map })
    };

    // 5e. When Pass 4 non-Gaussian conjugate eliminations are present, compute data-load
    //     sufficient statistics once and compile a direct constrained-space posterior-parameter
    //     map `theta -> [posterior_params...]` for exact fiberwise conditional redraws.
    let mut bound_conjugates = Vec::with_capacity(plan.conjugate_eliminations.len());
    for elim in &plan.conjugate_eliminations {
        bound_conjugates.push(ctx.bind_conjugate_stats(elim, data)?);
    }
    let conjugate_recon = if plan.conjugate_eliminations.is_empty() {
        None
    } else {
        let mut conj_ctx = LowerCtx::new(
            density,
            &plan.model,
            &dim_sizes,
            data,
            total_constrained_dim,
            false,
        )?;
        for lv in &lowered_vars {
            let slots: Vec<Expr> = (lv.c_offset..lv.c_offset + lv.c_len)
                .map(Expr::slot)
                .collect();
            conj_ctx.vars.insert(
                lv.id,
                SymTensor::from_vec(lv.dims.clone(), lv.shape.clone(), slots),
            );
        }
        for &idx in &det_topo_order {
            let dv = &density.deterministic_vars[idx];
            let _ = conj_ctx.lower_det_var(dv, &nc_by_centered, &pc_by_centered, &qr_by_beta)?;
        }
        let mut blocks = Vec::with_capacity(plan.conjugate_eliminations.len());
        let mut out_exprs = Vec::new();
        for (elim, stats) in plan.conjugate_eliminations.iter().zip(&bound_conjugates) {
            let param_offset = out_exprs.len();
            let param_exprs = conj_ctx.lower_conjugate_recon_params(elim, stats)?;
            out_exprs.extend(param_exprs);
            blocks.push(ConjugateReconBlock {
                family: elim.family,
                eliminated_name: elim.eliminated_name.clone(),
                group_count: stats.group_count,
                event_len: stats.event_len,
                param_offset,
            });
        }
        let map = conj_ctx.builder.finish_vector_map(&out_exprs)?;
        Some(ConjugateReconEvaluator { blocks, map })
    };

    // 6. Lower EVERY surviving factor not in `claimed_factors` (strict claim-every-factor invariant).
    for f in &density.factors {
        if claimed_factors.contains(&f.id) {
            continue;
        }
        ctx.lower_factor(f)?;
    }

    // 6b. Lower exact marginalized log-densities for every Pass 4 multi-observation affine-Gaussian
    //     elimination (filtering missing entries statically at bind time before touching `y`).
    for elim in &plan.multi_obs_eliminations {
        ctx.lower_multi_obs_marginal(elim, data)?;
    }

    // 6c. Lower exact marginalized log-densities for every Pass 4 dynamic sparse Gaussian block
    //     elimination using `ArrayMap::GaussMarginal` (exact Takahashi selected-inverse VJP).
    for (elim, bound) in plan
        .dynamic_block_eliminations
        .iter()
        .zip(&dynamic_block_plans)
    {
        ctx.lower_dynamic_block_marginal(elim, data, bound)?;
    }

    // 6d. Lower exact marginalized log-PMFs for every Pass 4 non-Gaussian conjugate elimination
    //     (`NumenomicsPPL.V010StructuralPasses` Section 1, exact `ExactNorm` normalization).
    for (elim, stats) in plan.conjugate_eliminations.iter().zip(&bound_conjugates) {
        ctx.lower_conjugate_marginal(elim, stats)?;
    }

    let always_outside_support = ctx.always_outside_support;
    // After lowering, only the builder owns live inputs. Release the
    // symbolic design and decomposition before allocating optimizer scratch.
    drop(ctx.vars);
    drop(ctx.thin_qr_cache);
    let compiled = ctx.builder.finish()?;
    Ok(LoweredDensity {
        compiled,
        always_outside_support,
        vars: lowered_vars,
        forward_map,
        nc_recon,
        multi_obs_recon,
        dynamic_block_recon,
        conjugate_recon,
        total_u_dim: total_unconstrained_dim,
        total_c_dim: total_constrained_dim,
    })
}

/// Lowers `plan.post_constrained` directly in post-affine-peel coordinates `u = A @ z + b`,
/// binding `peeled_var` directly to `Expr::slot(0..dim)` instead of evaluating `A @ z + b`.
///
/// Caller must have verified that `plan.post_constrained.state_vars` has a single unconstrained
/// real vector `z` of length `dim`, that `peeled_var` is a deterministic vector of length `dim`
/// equal to `A @ z + b`, and that no other deterministic variable or factor reads `z` directly.
///
/// # Errors
/// Returns an error string if dimensions/data are missing or lowering fails.
fn collect_modifier_exprs(m: &DistModifier, out: &mut Vec<ExprId>) {
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            if let Some(lo) = b.lo {
                out.push(lo);
            }
            if let Some(hi) = b.hi {
                out.push(hi);
            }
        }
        DistModifier::Mi { is_missing } => out.push(*is_missing),
        DistModifier::Weight(w) => out.push(*w),
        DistModifier::Chain(items) => {
            for item in items {
                collect_modifier_exprs(item, out);
            }
        }
    }
}

/// Collects all deterministic variable IDs in `density` that are transitively reachable from
/// active (unclaimed) factors or state-variable support bounds.
///
/// Traverses `density.exprs` iteratively with a shared visited `ExprId` set so deeply shared
/// DAGs run in `O(|DAG|)` time. Reconstruction-only deterministic variables (such as
/// `z = thin_qr.r_ast_inv(A) @ theta` when no factor reads `z` directly) are omitted so leading
/// affine peeling can safely skip them.
#[allow(clippy::too_many_lines)]
pub(crate) fn collect_live_det_vars(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    claimed_factors: &BTreeSet<FactorId>,
) -> BTreeSet<VarId> {
    let det_by_id: BTreeMap<VarId, ExprId> = density
        .deterministic_vars
        .iter()
        .filter_map(|dv| dv.init.map(|init| (dv.id, init)))
        .collect();
    let mut visited_exprs = vec![false; density.exprs.len()];
    let mut expr_stack = Vec::new();
    let mut var_stack = Vec::new();

    for sv in &density.state_vars {
        expr_stack.extend(sv.ty.support.bound_exprs());
    }
    for f in &density.factors {
        if claimed_factors.contains(&f.id) {
            continue;
        }
        match &f.kind {
            FactorKind::Dist { value, args, .. } => {
                expr_stack.push(*value);
                expr_stack.extend(args.iter().copied());
            }
            FactorKind::Potential { expr, .. } => {
                expr_stack.push(*expr);
            }
            FactorKind::LogQuad {
                block,
                precision,
                linear,
                constant,
            } => {
                var_stack.extend(block.iter().copied());
                precision.collect_exprs(&mut expr_stack);
                expr_stack.push(*linear);
                expr_stack.push(*constant);
            }
            FactorKind::Table {
                finite_vars,
                logits,
            } => {
                var_stack.extend(finite_vars.iter().copied());
                expr_stack.push(*logits);
            }
        }
        if let Some(m) = &f.modifier {
            collect_modifier_exprs(m, &mut expr_stack);
        }
    }

    let mut live = BTreeSet::new();
    loop {
        while let Some(eid) = expr_stack.pop() {
            let idx = eid.0 as usize;
            if idx >= visited_exprs.len() || visited_exprs[idx] {
                continue;
            }
            visited_exprs[idx] = true;
            let Some(node) = density.exprs.get(eid) else {
                continue;
            };
            match &node.kind {
                ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    ..
                } => var_stack.push(*vid),
                ExprKind::Atom { .. } => {}
                ExprKind::Map { args, .. } => expr_stack.extend(args.iter().copied()),
                ExprKind::Call { kernel, args } => {
                    expr_stack.extend(args.iter().copied());
                    if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                        && let Some(ode) = model.user_ode(ode_id)
                    {
                        expr_stack.push(ode.rhs);
                    }
                    if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                        && let Some(alg) = model.user_algebra(alg_id)
                    {
                        expr_stack.push(alg.residual);
                    }
                }
                ExprKind::Reduce { arg, .. } => expr_stack.push(*arg),
                ExprKind::Gather { source, index, .. } => {
                    expr_stack.push(*source);
                    expr_stack.push(*index);
                }
                ExprKind::Contract { inputs, .. } => {
                    expr_stack.extend(inputs.iter().map(|(e, _)| *e));
                }
                ExprKind::Scan { init, body, .. } => {
                    expr_stack.push(*init);
                    expr_stack.push(*body);
                }
                ExprKind::LinOp(lo) => lo.collect_exprs(&mut expr_stack),
            }
        }
        let Some(vid) = var_stack.pop() else {
            break;
        };
        if let Some(&init) = det_by_id.get(&vid)
            && live.insert(vid)
        {
            expr_stack.push(init);
        }
    }
    live
}

pub(crate) fn lower_post_constrained_peeled(
    plan: &CompiledPlan,
    data: &BoundData,
    claimed_factors: &BTreeSet<FactorId>,
    peeled_var: VarId,
    dim: usize,
) -> Result<CompiledDensity, String> {
    let density = &plan.post_constrained;
    let dim_sizes = resolve_all_dims(&plan.model, data)?;
    let mut ctx = LowerCtx::new(density, &plan.model, &dim_sizes, data, dim, true)?;
    ctx.builder
        .set_opt_flags(plan.ablated_passes.program_opt_flags());
    ctx.enable_batched_mv_normal = !plan.ablated_passes.contains(AblatablePass::BatchedMvNormal);
    ctx.enable_check_elision = !plan.ablated_passes.contains(AblatablePass::CheckElision);

    let nc_by_centered: BTreeMap<VarId, &NonCenterRewrite> = plan
        .non_centerings
        .iter()
        .map(|nc| (nc.centered_var, nc))
        .collect();
    let live_dets = collect_live_det_vars(density, &plan.model, claimed_factors);
    let det_topo_order = topo_sort_deterministic_vars(density, &plan.model, &nc_by_centered)?;
    let empty_pc = BTreeMap::new();
    let empty_qr = BTreeMap::new();
    for &idx in &det_topo_order {
        let dv = &density.deterministic_vars[idx];
        if dv.id == peeled_var {
            let shape: Vec<usize> = dv.ty.dims.iter().map(|d| dim_sizes[d]).collect();
            let slots: Vec<Expr> = (0..dim).map(Expr::slot).collect();
            ctx.vars
                .insert(dv.id, SymTensor::from_vec(dv.ty.dims.clone(), shape, slots));
            continue;
        }
        if !live_dets.contains(&dv.id) {
            continue;
        }
        let _ = ctx.lower_det_var(dv, &nc_by_centered, &empty_pc, &empty_qr)?;
    }

    for f in &density.factors {
        if claimed_factors.contains(&f.id) {
            continue;
        }
        ctx.lower_factor(f)?;
    }
    if ctx.always_outside_support {
        return Err("peeled density is always outside support".into());
    }
    ctx.builder.finish()
}

/// Evaluates a certified `Stage::Data` scalar missingness indicator expression over
/// `0..plate_len` for `plate_dim` without reading masked observed values (100% NaN-safe).
///
/// # Errors
/// Returns an error string if dimensions/data are missing or the mask evaluates to a non-constant
/// or non-finite value.
pub(crate) fn eval_static_data_mask_over_plate(
    plan: &CompiledPlan,
    data: &BoundData,
    plate_dim: DimId,
    plate_len: usize,
    mask_expr: ExprId,
) -> Result<Vec<bool>, String> {
    let density = &plan.post_constrained;
    let dim_sizes = resolve_all_dims(&plan.model, data)?;
    let mut ctx = LowerCtx::new(density, &plan.model, &dim_sizes, data, 0, false)?;
    let empty_nc = BTreeMap::new();
    let empty_partial = BTreeMap::new();
    let empty_qr = BTreeMap::new();
    let det_topo_order = topo_sort_deterministic_vars(density, &plan.model, &empty_nc)?;
    for &idx in &det_topo_order {
        let dv = &density.deterministic_vars[idx];
        if matches!(
            dv.ty.stage,
            numenomics_model::Stage::Static | numenomics_model::Stage::Data
        ) {
            let _ = ctx.lower_det_var(dv, &empty_nc, &empty_partial, &empty_qr)?;
        }
    }
    let mut out = Vec::with_capacity(plate_len);
    for t in 0..plate_len {
        ctx.plate_indices.insert(plate_dim, t);
        out.push(ctx.eval_static_missing_indicator(mask_expr)?);
    }
    Ok(out)
}

/// Compiles a pure-Rust [`EmitsEvaluator`] for deterministic `model.emits` (and, when
/// `include_stan_tp` is `true`, scalar/1D non-SPD `deterministic_vars` matching Stan
/// `transformed parameters`) given full original constrained continuous parameters.
/// Returns `Ok(None)` if no outputs are requested.
///
/// # Errors
/// Returns an error string if dimensions/data are missing or an emit expression is unsupported.
pub(crate) fn compile_emits_evaluator(
    model: &Model,
    data: &BoundData,
    include_stan_tp: bool,
) -> Result<Option<EmitsEvaluator>, String> {
    type ParamSlice = (VarId, Vec<DimId>, Vec<usize>, usize, usize);
    let non_rng_emits: Vec<_> = model
        .emits
        .iter()
        .filter(|emit| !expr_uses_rng(model, emit.expr))
        .collect();
    if !include_stan_tp && non_rng_emits.is_empty() {
        return Ok(None);
    }
    let density = model.to_constrained_density();
    let has_scalar_or_vec_det = include_stan_tp
        && density.deterministic_vars.iter().any(|dv| {
            dv.init.is_some() && dv.ty.dims.len() <= 1 && !matches!(dv.ty.support, Support::Spd(_))
        });
    if non_rng_emits.is_empty() && !has_scalar_or_vec_det {
        return Ok(None);
    }
    let dim_sizes = resolve_all_dims(model, data)?;

    let mut param_order = Vec::new();
    let mut total_dim = 0usize;
    let mut param_slices: Vec<ParamSlice> = Vec::new();
    let mut existing_names: BTreeSet<String> = BTreeSet::new();
    for v in &model.vars {
        if v.kind != VarKind::Param || matches!(v.ty.support, Support::Finite(_)) {
            continue;
        }
        let shape: Vec<usize> = v.ty.dims.iter().map(|d| dim_sizes[d]).collect();
        let len: usize = shape
            .iter()
            .product::<usize>()
            .max(usize::from(shape.is_empty()));
        param_order.push((v.name.clone(), len));
        existing_names.insert(v.name.clone());
        param_slices.push((v.id, v.ty.dims.clone(), shape, total_dim, len));
        total_dim += len;
    }

    let needed_det_vars = if include_stan_tp {
        None
    } else {
        let roots: Vec<ExprId> = non_rng_emits.iter().map(|e| e.expr).collect();
        Some(collect_referenced_vars(model, &roots))
    };

    let mut ctx = LowerCtx::new(&density, model, &dim_sizes, data, total_dim, false)?;
    for (vid, dims, shape, off, len) in param_slices {
        let data_exprs: Vec<Expr> = (off..off + len).map(Expr::slot).collect();
        ctx.vars
            .insert(vid, SymTensor::from_vec(dims, shape, data_exprs));
    }
    let det_topo_order = topo_sort_deterministic_vars(&density, model, &BTreeMap::new())?;
    let mut det_tensors: Vec<(String, SymTensor)> = Vec::new();
    for &idx in &det_topo_order {
        let dv = &density.deterministic_vars[idx];
        if let Some(needed) = &needed_det_vars
            && !needed.contains(&dv.id)
        {
            continue;
        }
        if let Some(init) = dv.init
            && let Ok(t) = ctx.lower_expr(init)
        {
            if include_stan_tp
                && dv.ty.dims.len() <= 1
                && !matches!(dv.ty.support, Support::Spd(_))
                && !existing_names.contains(&dv.name)
            {
                det_tensors.push((dv.name.clone(), t.clone()));
            }
            ctx.vars.insert(dv.id, t);
        }
    }

    let mut emit_slices = Vec::with_capacity(non_rng_emits.len() + det_tensors.len());
    let mut out_exprs = Vec::new();
    let mut emitted_names: BTreeSet<String> = BTreeSet::new();
    for emit in non_rng_emits {
        let t = ctx.lower_expr(emit.expr)?;
        let off = out_exprs.len();
        let len = t.data.len();
        out_exprs.extend(t.data);
        emit_slices.push((emit.name.clone(), off, len));
        emitted_names.insert(emit.name.clone());
    }
    for (name, t) in det_tensors {
        if emitted_names.contains(&name) {
            continue;
        }
        let off = out_exprs.len();
        let len = t.data.len();
        out_exprs.extend(t.data);
        emit_slices.push((name, off, len));
    }
    if out_exprs.is_empty() {
        return Ok(None);
    }
    let map = ctx.builder.finish_vector_map(&out_exprs)?;
    Ok(Some(EmitsEvaluator {
        param_order,
        emit_slices,
        map,
    }))
}

fn collect_referenced_vars(model: &Model, roots: &[ExprId]) -> BTreeSet<VarId> {
    let mut stack = roots.to_vec();
    let mut seen_exprs = BTreeSet::new();
    let mut seen_vars = BTreeSet::new();
    while let Some(eid) = stack.pop() {
        if !seen_exprs.insert(eid) {
            continue;
        }
        let Some(node) = model.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Map { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Call { kernel, args } => {
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = model.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = model.user_algebra(alg_id)
                {
                    stack.push(alg.residual);
                }
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if seen_vars.insert(*vid)
                    && let Some(v) = model.var(*vid)
                    && let Some(init) = v.init
                {
                    stack.push(init);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                stack.extend(inputs.iter().map(|(e, _)| *e));
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(linop) => linop.collect_exprs(&mut stack),
        }
    }
    seen_vars
}

fn expr_uses_rng(model: &Model, root: ExprId) -> bool {
    let mut stack = vec![root];
    let mut seen_exprs = BTreeSet::new();
    let mut seen_vars = BTreeSet::new();
    while let Some(eid) = stack.pop() {
        if !seen_exprs.insert(eid) {
            continue;
        }
        let Some(node) = model.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Call { kernel, args } => {
                if kernel.0.ends_with("_rng") {
                    return true;
                }
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = model.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = model.user_algebra(alg_id)
                {
                    stack.push(alg.residual);
                }
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if seen_vars.insert(*vid)
                    && let Some(v) = model.var(*vid)
                    && let Some(init) = v.init
                {
                    stack.push(init);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => stack.extend(args.iter().copied()),
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                stack.extend(inputs.iter().map(|(e, _)| *e));
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(linop) => linop.collect_exprs(&mut stack),
        }
    }
    false
}

fn resolve_all_dims(model: &Model, data: &BoundData) -> Result<BTreeMap<DimId, usize>, String> {
    let mut out = BTreeMap::new();
    for d in &model.dims {
        let sz = resolve_dim_len_checked(model, d.id, &data.dim_sizes)?;
        out.insert(d.id, sz);
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn unconstrained_len_for_var(
    v: &VarDecl,
    bij: Option<&BijectorKind>,
    c_len: usize,
    dim_sizes: &BTreeMap<DimId, usize>,
) -> Result<usize, String> {
    match bij {
        None
        | Some(
            BijectorKind::Identity
            | BijectorKind::LowerExp { .. }
            | BijectorKind::UpperNegExp { .. }
            | BijectorKind::IntervalLogit { .. },
        ) => Ok(c_len),
        Some(
            BijectorKind::OrderedExp { dim }
            | BijectorKind::PositiveOrdered { dim }
            | BijectorKind::UnitVector { dim },
        ) => {
            let k = dim_sizes[dim];
            if k == 0 || !c_len.is_multiple_of(k) || v.ty.dims.last() != Some(dim) {
                return Err(format!(
                    "{bij:?} `{}` invalid len {c_len} for trailing dim {k}",
                    v.name
                ));
            }
            Ok(c_len)
        }
        Some(BijectorKind::Simplex { dim } | BijectorKind::ZeroSum { dim }) => {
            let k = dim_sizes[dim];
            if matches!(bij, Some(BijectorKind::ZeroSum { .. }))
                && k == 0
                && c_len == 0
                && v.ty.dims.last() == Some(dim)
            {
                return Ok(0);
            }
            if k == 0 || !c_len.is_multiple_of(k) || v.ty.dims.last() != Some(dim) {
                return Err(format!(
                    "{bij:?} `{}` invalid len {c_len} for trailing dim {k}",
                    v.name
                ));
            }
            Ok((c_len / k) * k.saturating_sub(1))
        }
        Some(BijectorKind::CholCorr { dim }) => {
            let k = dim_sizes[dim];
            let mat_len = k.checked_mul(k).ok_or_else(|| {
                format!("CholCorr `{}` matrix size {k}*{k} overflows usize", v.name)
            })?;
            let packed = checked_strict_lower_tri_len(k).ok_or_else(|| {
                format!(
                    "CholCorr `{}` packed size for dim {k} overflows usize",
                    v.name
                )
            })?;
            let n = v.ty.dims.len();
            if k == 0
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || v.ty.dims[n - 2] != *dim
                || v.ty.dims[n - 1] != *dim
            {
                return Err(format!(
                    "CholCorr `{}` invalid len {c_len} for trailing {k}x{k}",
                    v.name
                ));
            }
            (c_len / mat_len)
                .checked_mul(packed)
                .ok_or_else(|| format!("CholCorr `{}` unconstrained len overflows usize", v.name))
        }
        Some(BijectorKind::SpdChol { rows, cols }) => {
            let m = dim_sizes[rows];
            let k = dim_sizes[cols];
            let mat_len = m.checked_mul(k).ok_or_else(|| {
                format!("SpdChol `{}` matrix size {m}*{k} overflows usize", v.name)
            })?;
            let n = v.ty.dims.len();
            if m == 0
                || k == 0
                || k > m
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || v.ty.dims[n - 2] != *rows
                || v.ty.dims[n - 1] != *cols
            {
                return Err(format!(
                    "SpdChol `{}` requires rows >= cols >= 1 and trailing [{m}, {k}], got len {c_len}",
                    v.name
                ));
            }
            let packed = checked_chol_cov_packed_len(m, k).ok_or_else(|| {
                format!(
                    "SpdChol `{}` packed size for {m}x{k} overflows usize",
                    v.name
                )
            })?;
            (c_len / mat_len)
                .checked_mul(packed)
                .ok_or_else(|| format!("SpdChol `{}` unconstrained len overflows usize", v.name))
        }
        Some(BijectorKind::Spd { dim }) => {
            let k = dim_sizes[dim];
            let mat_len = k
                .checked_mul(k)
                .ok_or_else(|| format!("Spd `{}` matrix size {k}*{k} overflows usize", v.name))?;
            let packed = checked_lower_tri_len(k).ok_or_else(|| {
                format!("Spd `{}` packed size for dim {k} overflows usize", v.name)
            })?;
            let n = v.ty.dims.len();
            if k == 0
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || v.ty.dims[n - 2] != *dim
                || v.ty.dims[n - 1] != *dim
            {
                return Err(format!(
                    "Spd `{}` invalid len {c_len} for trailing {k}x{k}",
                    v.name
                ));
            }
            (c_len / mat_len)
                .checked_mul(packed)
                .ok_or_else(|| format!("Spd `{}` unconstrained len overflows usize", v.name))
        }
    }
}

fn topo_sort_state_vars(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
) -> Result<Vec<usize>, String> {
    fn dfs(
        u: usize,
        deps: &[Vec<usize>],
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), String> {
        state[u] = 1;
        for &d in &deps[u] {
            match state[d] {
                1 => return Err("cyclic support bound dependency".into()),
                0 => dfs(d, deps, state, order)?,
                _ => {}
            }
        }
        state[u] = 2;
        order.push(u);
        Ok(())
    }
    let n = density.state_vars.len();
    let id_to_idx: BTreeMap<VarId, usize> = density
        .state_vars
        .iter()
        .enumerate()
        .map(|(i, v)| (v.id, i))
        .collect();
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, v) in density.state_vars.iter().enumerate() {
        let mut refs = Vec::new();
        for b_expr in v.ty.support.bound_exprs() {
            collect_vars_in_expr(density, model, b_expr, &mut refs);
        }
        for r in refs {
            if let Some(&dep_idx) = id_to_idx.get(&r)
                && dep_idx != i
                && !deps[i].contains(&dep_idx)
            {
                deps[i].push(dep_idx);
            }
        }
    }
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut order = Vec::with_capacity(n);
    for i in 0..n {
        if state[i] == 0 {
            dfs(i, &deps, &mut state, &mut order)?;
        }
    }
    Ok(order)
}

fn topo_sort_deterministic_vars(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    nc_by_centered: &BTreeMap<VarId, &NonCenterRewrite>,
) -> Result<Vec<usize>, String> {
    fn dfs(
        u: usize,
        deps: &[Vec<usize>],
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), String> {
        state[u] = 1;
        for &d in &deps[u] {
            match state[d] {
                1 => return Err("cyclic deterministic variable dependency".into()),
                0 => dfs(d, deps, state, order)?,
                _ => {}
            }
        }
        state[u] = 2;
        order.push(u);
        Ok(())
    }

    let n = density.deterministic_vars.len();
    let id_to_idx: BTreeMap<VarId, usize> = density
        .deterministic_vars
        .iter()
        .enumerate()
        .map(|(i, v)| (v.id, i))
        .collect();
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, dv) in density.deterministic_vars.iter().enumerate() {
        let mut refs = Vec::new();
        if let Some(init) = dv.init {
            collect_direct_vars_in_expr(density, model, init, &mut refs);
        }
        if let Some(nc) = nc_by_centered.get(&dv.id) {
            collect_direct_vars_in_expr(density, model, nc.loc, &mut refs);
            collect_direct_vars_in_expr(density, model, nc.scale, &mut refs);
            refs.push(nc.non_centered_var);
        }
        for r in refs {
            if let Some(&dep_idx) = id_to_idx.get(&r)
                && !deps[i].contains(&dep_idx)
            {
                deps[i].push(dep_idx);
            }
        }
    }
    let mut state = vec![0u8; n];
    let mut order = Vec::with_capacity(n);
    for i in 0..n {
        if state[i] == 0 {
            dfs(i, &deps, &mut state, &mut order)?;
        }
    }
    Ok(order)
}

fn extract_certified_nc_init(
    density: &Density<numenomics_model::Constrained>,
    init: ExprId,
    z_var: VarId,
) -> Option<(ExprId, ExprId)> {
    let ExprKind::Map {
        op: MapOp::Add,
        args,
    } = &density.exprs.get(init)?.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let ExprKind::Map {
        op: MapOp::Mul,
        args: mul_args,
    } = &density.exprs.get(args[1])?.kind
    else {
        return None;
    };
    if mul_args.len() != 2 {
        return None;
    }
    matches!(
        density.exprs.get(mul_args[1]).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == z_var
    )
    .then_some((args[0], mul_args[0]))
}

fn collect_direct_vars_in_expr(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    expr: ExprId,
    out: &mut Vec<VarId>,
) {
    let mut visited_exprs = std::collections::HashSet::new();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !visited_exprs.insert(id) {
            continue;
        }
        let Some(node) = density.exprs.get(id) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => out.push(*vid),
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => stack.extend(args.iter().copied()),
            ExprKind::Call { kernel, args } => {
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = model.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = model.user_algebra(alg_id)
                {
                    stack.push(alg.residual);
                }
            }
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                stack.extend(inputs.iter().map(|(e, _)| *e));
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(lo) => lo.collect_exprs(&mut stack),
        }
    }
}

fn collect_vars_in_expr(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    expr: ExprId,
    out: &mut Vec<VarId>,
) {
    let mut visited_exprs = BTreeSet::new();
    let mut visited_vars = BTreeSet::new();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !visited_exprs.insert(id) {
            continue;
        }
        let Some(node) = density.exprs.get(id) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited_vars.insert(*vid) {
                    out.push(*vid);
                    if let Some(dv) = density.deterministic_vars.iter().find(|v| v.id == *vid)
                        && let Some(init) = dv.init
                    {
                        stack.push(init);
                    }
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Call { kernel, args } => {
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = model.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = model.user_algebra(alg_id)
                {
                    stack.push(alg.residual);
                }
            }
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                stack.extend(inputs.iter().map(|&(e, _)| e));
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                stack.extend(exprs);
            }
        }
    }
}

fn expr_contains_user_ode(
    density: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    lowered_vars: &BTreeMap<VarId, SymTensor>,
) -> bool {
    let mut stack = vec![expr];
    let mut visited = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = density.exprs.get(id) else {
            continue;
        };
        match &node.kind {
            ExprKind::Call { kernel, args } => {
                if numenomics_model::parse_user_ode_kernel(&kernel.0).is_some()
                    || numenomics_model::parse_user_algebra_kernel(&kernel.0).is_some()
                {
                    return true;
                }
                stack.extend(args.iter().copied());
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                // Already lowered into `self.vars` in parent scope: do not re-traverse its DAG.
                if !lowered_vars.contains_key(vid)
                    && let Some(dv) = density.deterministic_vars.iter().find(|v| v.id == *vid)
                    && let Some(init) = dv.init
                {
                    stack.push(init);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => stack.extend(args.iter().copied()),
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                stack.extend(inputs.iter().map(|&(e, _)| e));
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                stack.extend(exprs);
            }
        }
    }
    false
}

/// Outcome of checking a single support constraint on a lowered expression.
///
/// Runtime `AssertPosFinite` witnesses yield `0.0` (zero derivative) inside support and an
/// internal `NaN` on violation without short-circuiting straight-line ops; public soundness
/// relies on `CompiledDensity` rejecting non-finite objectives before reverse-mode AD or HVP.
enum SupportWitness {
    /// Statically verified inside support at bind/lower time: emits zero runtime ops.
    Valid,
    /// Statically violated at bind/lower time: factor is `-inf` (`OutsideSupport`) everywhere.
    OutsideSupport,
    /// Runtime additive witness (`0.0` with zero derivative inside support; `NaN` or `-inf`
    /// outside support), keeping the factor body flat on the main tape for CSE & SIMD batching.
    Runtime(Expr),
}

/// Accumulates static and branchless runtime support witnesses for one distribution factor.
#[derive(Default)]
struct WitnessAccum {
    outside: bool,
    terms: Vec<Expr>,
}

impl WitnessAccum {
    fn push(&mut self, witness: SupportWitness) {
        match witness {
            SupportWitness::Valid => {}
            SupportWitness::OutsideSupport => self.outside = true,
            SupportWitness::Runtime(e) => self.terms.push(e),
        }
    }

    fn apply(self, lp: Expr) -> Expr {
        if self.outside || lp.as_const().is_some_and(|v| !v.is_finite()) {
            Expr::c(f64::NEG_INFINITY)
        } else if self.terms.is_empty() {
            lp
        } else {
            lp + sum_exprs(self.terms)
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
struct LowerCtx<'a> {
    density: &'a Density<numenomics_model::Constrained>,
    model: &'a Model,
    dim_sizes: &'a BTreeMap<DimId, usize>,
    builder: NativeDensityBuilder,
    vars: BTreeMap<VarId, SymTensor>,
    /// Pre-captured static/plate-indexed subexpressions (e.g. `x[i]` inside a `CondBranch`)
    /// so branches capture only the single element slot instead of the entire array `x`.
    expr_overrides: BTreeMap<ExprId, SymTensor>,
    plate_indices: BTreeMap<DimId, usize>,
    /// Active per-lane coordinate slices during vectorized `select` / `&&` / `||` lowering
    /// (supports repeated axes like `[N, N]` by storing coordinates in axis order).
    slice_dims: BTreeMap<DimId, Vec<usize>>,
    /// Number of occurrences per dimension already pre-sliced out of captured tensors in this
    /// isolated branch context.
    presliced_dims: BTreeMap<DimId, usize>,
    /// Maps `var_id` -> unconstrained `Expr::slot(u)` tensor for `IntervalLogit(0, 1)` vars
    /// carrying the exact `(dims, shape)` of `vars[var_id]`, so `Beta`, `LogMix`, and `1 - a`
    /// dependent bounds stay finite at extreme `u` and match `val_t` stride-for-stride.
    unit_u_tensors: BTreeMap<VarId, SymTensor>,
    /// Data variables whose actual bound values were verified strictly positive and finite.
    positive_data_vars: BTreeSet<VarId>,
    /// `true` when any `| mi(...)`-guarded real data variable contained a non-finite entry.
    has_mi_nonfinite_data: bool,
    /// `true` when lowering in unconstrained space (Pass 6 bijectors enforce param supports).
    unconstrained: bool,
    /// `true` when currently lowering an unconditional top-level factor whose witnesses are
    /// guaranteed to execute on every posterior evaluation (never inside `CondBranch`/`log_mix`).
    unconditional_factor: bool,
    /// Bound `Expr::Slot(sid)` handles for which `UnOp::AssertPosFinite` has ALREADY been
    /// unconditionally emitted into the top-level log-density. Subsequent identical checks on
    /// the same SSA handle are elided without ever weakening IEEE-754 boundary soundness
    /// (`exp(-1000) == 0.0`, `sigmoid(40.0) == 1.0`).
    asserted_pos_finite: BTreeSet<usize>,
    /// Enable batched `MvNormalChol`/`MvNormal` (`SolveLowerMulti` + hoisted `log_det`).
    enable_batched_mv_normal: bool,
    /// Enable `AssertPosFinite` check deduplication / bijector-check elision.
    enable_check_elision: bool,
    /// Cached Stan-scaled thin-QR decompositions keyed by the design matrix `ExprId` so
    /// row-dot models (`dot(Q_ast[i], theta)`) and `Q_ast` / `R_ast^{-1}` / `log_abs_det_inv`
    /// compute QR exactly once per design matrix and enforce the same rank & condition-number
    /// checks at bind time as at compile time.
    thin_qr_cache: BTreeMap<ExprId, (Vec<DimId>, Vec<usize>, ThinQrDesignReport)>,
    /// Plate dimension and vector of predicted values by row-dot site.
    row_products: BTreeMap<ExprId, (DimId, Vec<Expr>)>,
    always_outside_support: bool,
}

impl<'a> LowerCtx<'a> {
    #[allow(clippy::too_many_lines)]
    fn new(
        density: &'a Density<numenomics_model::Constrained>,
        model: &'a Model,
        dim_sizes: &'a BTreeMap<DimId, usize>,
        data: &BoundData,
        total_u_dim: usize,
        unconstrained: bool,
    ) -> Result<Self, String> {
        let mut vars = BTreeMap::new();
        let mut positive_data_vars = BTreeSet::new();
        let mut has_mi_nonfinite_data = false;
        let mi_guarded = collect_mi_guarded_data_vars(model);

        for dv in &density.data_vars {
            let shape: Vec<usize> = dv.ty.dims.iter().map(|d| dim_sizes[d]).collect();
            let expected_len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            match dv.ty.dtype {
                Dtype::Index(target_dim) => {
                    let raw = data
                        .ints
                        .get(&dv.name)
                        .ok_or_else(|| format!("missing index data `{}`", dv.name))?;
                    if raw.len() != expected_len {
                        return Err(format!(
                            "index data `{}` len {} != expected {expected_len}",
                            dv.name,
                            raw.len()
                        ));
                    }
                    let limit = dim_sizes[&target_dim];
                    for &idx in raw {
                        #[allow(clippy::cast_possible_wrap)]
                        if idx < 0 || idx >= limit as i64 {
                            return Err(format!(
                                "IndexMap `{}` entry {idx} out of bounds for dim size {limit}",
                                dv.name
                            ));
                        }
                    }
                    #[allow(clippy::cast_precision_loss)]
                    let exprs: Vec<Expr> = raw.iter().map(|&v| Expr::c(v as f64)).collect();
                    vars.insert(dv.id, SymTensor::from_vec(dv.ty.dims.clone(), shape, exprs));
                }
                Dtype::Int | Dtype::Bool => {
                    let raw = data
                        .ints
                        .get(&dv.name)
                        .ok_or_else(|| format!("missing int data `{}`", dv.name))?;
                    if raw.len() != expected_len {
                        return Err(format!(
                            "int data `{}` len {} != expected {expected_len}",
                            dv.name,
                            raw.len()
                        ));
                    }
                    if dv.ty.dtype == Dtype::Int && !raw.is_empty() && raw.iter().all(|&v| v > 0) {
                        positive_data_vars.insert(dv.id);
                    }
                    #[allow(clippy::cast_precision_loss)]
                    let exprs: Vec<Expr> = raw.iter().map(|&v| Expr::c(v as f64)).collect();
                    vars.insert(dv.id, SymTensor::from_vec(dv.ty.dims.clone(), shape, exprs));
                }
                Dtype::Real => {
                    let converted;
                    let raw = if let Some(rv) = data.reals.get(&dv.name) {
                        rv
                    } else if let Some(iv) = data.ints.get(&dv.name) {
                        #[allow(clippy::cast_precision_loss)]
                        {
                            converted = iv.iter().map(|&v| v as f64).collect::<Vec<_>>();
                            &converted
                        }
                    } else {
                        return Err(format!("missing real data `{}`", dv.name));
                    };
                    if raw.len() != expected_len {
                        return Err(format!(
                            "real data `{}` len {} != expected {expected_len}",
                            dv.name,
                            raw.len()
                        ));
                    }
                    if raw.iter().any(|v| !v.is_finite()) {
                        if !mi_guarded.contains(&dv.id) {
                            return Err(format!("non-finite entry in real data `{}`", dv.name));
                        }
                        has_mi_nonfinite_data = true;
                    }
                    if !raw.is_empty() && raw.iter().all(|v| v.is_finite() && *v > 0.0) {
                        positive_data_vars.insert(dv.id);
                    }
                    let exprs: Vec<Expr> = raw.iter().copied().map(Expr::c).collect();
                    vars.insert(dv.id, SymTensor::from_vec(dv.ty.dims.clone(), shape, exprs));
                }
            }
        }

        Ok(Self {
            density,
            model,
            dim_sizes,
            builder: NativeDensityBuilder::over_reals(total_u_dim),
            vars,
            expr_overrides: BTreeMap::new(),
            plate_indices: BTreeMap::new(),
            slice_dims: BTreeMap::new(),
            presliced_dims: BTreeMap::new(),
            unit_u_tensors: BTreeMap::new(),
            positive_data_vars,
            has_mi_nonfinite_data,
            unconstrained,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: true,
            enable_check_elision: true,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        })
    }

    fn child_builder(&self, dim: usize) -> NativeDensityBuilder {
        let mut b = NativeDensityBuilder::over_reals(dim);
        b.set_opt_flags(self.builder.opt_flags());
        b
    }

    fn get_or_compute_thin_qr(
        &mut self,
        x_expr: ExprId,
        kernel: &str,
    ) -> Result<&(Vec<DimId>, Vec<usize>, ThinQrDesignReport), String> {
        if !self.thin_qr_cache.contains_key(&x_expr) {
            let owned;
            let mat = if self.slice_dims.is_empty()
                && !self.expr_overrides.contains_key(&x_expr)
                && let Some(ExprKind::Atom {
                    atom: Atom::Ref(id),
                    ..
                }) = self.density.exprs.get(x_expr).map(|e| &e.kind)
                && let Some(t) = self.vars.get(id)
            {
                t
            } else {
                owned = self.lower_expr(x_expr)?;
                &owned
            };
            if mat.dims.len() != 2 {
                return Err(format!(
                    "`{kernel}` requires a 2D matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|e| {
                    e.as_const()
                        .ok_or_else(|| format!("`{kernel}` requires a Static or Data stage matrix"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let report = stan_scaled_thin_qr(
                &raw,
                mat.shape[0],
                mat.shape[1],
                ThinQrConfig {
                    force: true,
                    ..ThinQrConfig::default()
                },
            )
            .map_err(|reason| format!("`{kernel}`: {reason}"))?;
            self.thin_qr_cache
                .insert(x_expr, (mat.dims.clone(), mat.shape.clone(), report));
        }
        Ok(&self.thin_qr_cache[&x_expr])
    }

    /// Lowers one deterministic variable into `self.vars` from its certified `dv.init`.
    /// For Pass 5 non-centered bindings, verifies `dv.init` matches the certified affine
    /// form `loc + scale * z` and returns the per-block log-Jacobian terms `∑ ln(scale_g)`.
    #[allow(clippy::too_many_lines)]
    fn lower_det_var(
        &mut self,
        dv: &VarDecl,
        nc_by_centered: &BTreeMap<VarId, &NonCenterRewrite>,
        pc_by_centered: &BTreeMap<VarId, &PartialCenterRewrite>,
        qr_by_beta: &BTreeMap<VarId, &ThinQrRewrite>,
    ) -> Result<Option<Vec<Expr>>, String> {
        let init = dv
            .init
            .ok_or_else(|| format!("deterministic var `{}` missing init expr", dv.name))?;
        if let Some(nc) = nc_by_centered.get(&dv.id) {
            let (cert_loc, cert_scale) = extract_certified_nc_init(
                self.density,
                init,
                nc.non_centered_var,
            )
            .ok_or_else(|| {
                format!(
                    "non-centered deterministic `{}` init does not match certified affine form",
                    dv.name
                )
            })?;
            if cert_loc != nc.loc || cert_scale != nc.scale {
                return Err(format!(
                    "non-centered metadata for `{}` diverges from certified deterministic init",
                    dv.name
                ));
            }
            let tensor = self.lower_expr(init)?;
            let g_len = self.dim_sizes[&nc.plate_dim];
            if tensor.data.len() != g_len {
                return Err(format!(
                    "non-centered variable `{}` lowered len {} != plate dim `{}` len {g_len}",
                    nc.centered_name,
                    tensor.data.len(),
                    nc.plate_dim_name
                ));
            }
            self.vars.insert(dv.id, tensor);

            let scale_t = self.lower_expr(cert_scale)?;
            if scale_t.data.len() != 1 && scale_t.data.len() != g_len {
                return Err(format!(
                    "non-centered scale for `{}` len {} != 1 or {g_len}",
                    nc.centered_name,
                    scale_t.data.len()
                ));
            }
            let mut jac_terms = Vec::new();
            if g_len > 0 {
                if scale_t.data.len() == 1 {
                    #[allow(clippy::cast_precision_loss)]
                    let g_f = g_len as f64;
                    jac_terms.push(Expr::c(g_f) * scale_t.data[0].clone().ln());
                } else {
                    for s in &scale_t.data {
                        jac_terms.push(s.clone().ln());
                    }
                }
            }
            return Ok(Some(jac_terms));
        }

        if let Some(pc) = pc_by_centered.get(&dv.id) {
            let tensor = self.lower_expr(init)?;
            let g_len = self.dim_sizes[&pc.plate_dim];
            if tensor.data.len() != g_len {
                return Err(format!(
                    "partial-centered variable `{}` lowered len {} != plate dim `{}` len {g_len}",
                    pc.centered_name,
                    tensor.data.len(),
                    pc.plate_dim_name
                ));
            }
            self.vars.insert(dv.id, tensor);

            let scale_t = self.lower_expr(pc.scale)?;
            if scale_t.data.len() != 1 && scale_t.data.len() != g_len {
                return Err(format!(
                    "partial-centered scale for `{}` len {} != 1 or {g_len}",
                    pc.centered_name,
                    scale_t.data.len()
                ));
            }
            let mut jac_terms = Vec::new();
            for g in 0..g_len {
                let alpha_g = if pc.alphas.len() == 1 {
                    pc.alphas[0]
                } else {
                    pc.alphas[g]
                };
                if alpha_g != 0.0 {
                    let s_g = if scale_t.data.len() == 1 {
                        scale_t.data[0].clone()
                    } else {
                        scale_t.data[g].clone()
                    };
                    jac_terms.push(Expr::c(alpha_g) * s_g.ln());
                }
            }
            return Ok(Some(jac_terms));
        }

        if let Some(qr) = qr_by_beta.get(&dv.id) {
            let tensor = self.lower_expr(init)?;
            self.vars.insert(dv.id, tensor);
            // Constant Jacobian `-sum_i ln |R_ast[i, i]|` for `beta = R_ast^{-1} theta`.
            let Some(ExprKind::Call { kernel, args }) =
                self.density.exprs.get(qr.r_ast_inv_expr).map(|e| &e.kind)
            else {
                return Err("missing thin-QR inverse expression".into());
            };
            if kernel.0 != THIN_QR_R_AST_INV_KERNEL
                || args.len() != 1
                || !matches!(self.density.exprs.get(args[0]).map(|e| &e.kind), Some(ExprKind::Atom { atom: Atom::Ref(id), .. }) if *id == qr.design_var)
            {
                return Err("inconsistent thin-QR inverse design".into());
            }
            let (_, _, report) = self.get_or_compute_thin_qr(args[0], THIN_QR_R_AST_INV_KERNEL)?;
            let log_det_inv = report.log_abs_det_inv;
            return Ok(Some(vec![Expr::c(log_det_inv)]));
        }

        let tensor = self.lower_expr(init)?;
        self.vars.insert(dv.id, tensor);
        Ok(None)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_state_var(
        &mut self,
        v: &VarDecl,
        lv: &LoweredVar,
        bij: Option<&BijectorKind>,
        add_jacobian: bool,
    ) -> Result<Vec<Expr>, String> {
        let mut jac_terms: Vec<Expr> = Vec::new();
        let data: Vec<Expr> = match bij {
            None | Some(BijectorKind::Identity) => (lv.u_offset..lv.u_offset + lv.u_len)
                .map(Expr::slot)
                .collect(),
            Some(BijectorKind::LowerExp { lower }) => {
                let lo_elems = self.lower_bound_for_var(*lower, &lv.dims, &lv.shape, lv.c_len)?;
                let mut out = Vec::with_capacity(lv.c_len);
                for (k, lo) in lo_elems.into_iter().enumerate() {
                    let u = Expr::slot(lv.u_offset + k);
                    let x = self.builder.bind(&(lo + u.clone().exp()))?;
                    out.push(x);
                    jac_terms.push(u);
                }
                out
            }
            Some(BijectorKind::UpperNegExp { upper }) => {
                let hi_elems = self.lower_bound_for_var(*upper, &lv.dims, &lv.shape, lv.c_len)?;
                let mut out = Vec::with_capacity(lv.c_len);
                for (k, hi) in hi_elems.into_iter().enumerate() {
                    let u = Expr::slot(lv.u_offset + k);
                    let x = self.builder.bind(&(hi - u.clone().exp()))?;
                    out.push(x);
                    jac_terms.push(u);
                }
                out
            }
            Some(BijectorKind::IntervalLogit { lower, upper }) => {
                let lo_elems = self.lower_bound_for_var(*lower, &lv.dims, &lv.shape, lv.c_len)?;
                // Special stability check: when `upper` is `1 - alpha` where `alpha` is a
                // `unit` IntervalLogit(0, 1) variable with slot `u_a`, compute `1 - alpha`
                // directly as `sigmoid(-u_a)` to avoid cancellation at large positive `u_a`.
                let hi_elems = if let Some(hi_t) = self.try_lower_one_minus_unit(*upper)? {
                    project_sym_tensor_elems(&hi_t, &lv.dims, &lv.shape, lv.c_len)?
                } else {
                    self.lower_bound_for_var(*upper, &lv.dims, &lv.shape, lv.c_len)?
                };
                let is_pure_unit = lo_elems.iter().all(|e| e.as_const() == Some(0.0))
                    && hi_elems.iter().all(|e| e.as_const() == Some(1.0));
                if is_pure_unit {
                    let u_data: Vec<Expr> = (lv.u_offset..lv.u_offset + lv.c_len)
                        .map(Expr::slot)
                        .collect();
                    self.unit_u_tensors.insert(
                        v.id,
                        SymTensor::from_vec(lv.dims.clone(), lv.shape.clone(), u_data),
                    );
                }
                let mut out = Vec::with_capacity(lv.c_len);
                for (k, (lo, hi)) in lo_elems.into_iter().zip(hi_elems).enumerate() {
                    let u = Expr::slot(lv.u_offset + k);
                    let sig = self.builder.bind(&u.clone().sigmoid())?;
                    let x = if is_pure_unit {
                        sig
                    } else {
                        let w = self.builder.bind(&(hi - lo.clone()))?;
                        if let Some(c) = w.as_const() {
                            if c <= 0.0 || !c.is_finite() {
                                jac_terms.push(Expr::c(f64::NEG_INFINITY));
                            } else {
                                jac_terms.push(w.clone().ln());
                            }
                        } else {
                            jac_terms.push(w.clone().apply(UnOp::AssertPosFinite) + w.clone().ln());
                        }
                        self.builder.bind(&(lo + w * sig))?
                    };
                    // Exact overflow-safe branch-wise log-sigmoid (`vecIntervalLogitJac_log_abs_det`):
                    // `log(sigmoid(u) * (1 - sigmoid(u))) = logSigmoid(u) + logSigmoid(-u)`.
                    let neg_u = -u.clone();
                    jac_terms.push(u.log_sigmoid() + neg_u.log_sigmoid());
                    out.push(x);
                }
                out
            }
            Some(BijectorKind::OrderedExp { dim }) => {
                let k_dim = self.dim_sizes[dim];
                if k_dim == 0 || !lv.c_len.is_multiple_of(k_dim) {
                    return Err(format!("OrderedExp `{}` shape mismatch", v.name));
                }
                let rows = lv.c_len / k_dim;
                let mut out = Vec::with_capacity(lv.c_len);
                #[allow(clippy::cast_precision_loss)]
                let inv_k = 1.0 / k_dim as f64;
                for r in 0..rows {
                    let base = lv.u_offset + r * k_dim;
                    let u0 = Expr::slot(base);
                    let mut cum = Vec::with_capacity(k_dim);
                    cum.push(Expr::c(0.0));
                    let mut prev = Expr::c(0.0);
                    for j in 1..k_dim {
                        let u = Expr::slot(base + j);
                        let gap = self.builder.bind(&u.clone().softplus())?;
                        prev = self.builder.bind(&(prev + gap))?;
                        cum.push(prev.clone());
                        let neg_u = -u;
                        jac_terms.push(-(neg_u.softplus()));
                    }
                    let mean_c = self
                        .builder
                        .bind(&(Expr::c(inv_k) * sum_exprs(cum.clone())))?;
                    let shift = self.builder.bind(&(u0 - mean_c))?;
                    for c in cum {
                        let x = self.builder.bind(&(shift.clone() + c))?;
                        out.push(x);
                    }
                }
                out
            }
            Some(BijectorKind::PositiveOrdered { dim }) => {
                let k_dim = self.dim_sizes[dim];
                if k_dim == 0 || !lv.c_len.is_multiple_of(k_dim) {
                    return Err(format!("PositiveOrdered `{}` shape mismatch", v.name));
                }
                let rows = lv.c_len / k_dim;
                let mut out = Vec::with_capacity(lv.c_len);
                for r in 0..rows {
                    let base = lv.u_offset + r * k_dim;
                    let mut acc = Expr::c(0.0);
                    for j in 0..k_dim {
                        let u = Expr::slot(base + j);
                        let step = self.builder.bind(&u.clone().exp())?;
                        if j == 0 {
                            acc = step;
                            jac_terms.push(acc.clone().apply(UnOp::AssertPosFinite));
                        } else {
                            let next = self.builder.bind(&(acc.clone() + step))?;
                            let gap = self.builder.bind(&(next.clone() - acc))?;
                            jac_terms.push(gap.apply(UnOp::AssertPosFinite));
                            acc = next;
                        }
                        out.push(acc.clone());
                        jac_terms.push(u);
                    }
                }
                out
            }
            Some(BijectorKind::Simplex { dim }) => {
                let k_dim = self.dim_sizes[dim];
                let rows = lv.c_len / k_dim;
                let u_row = k_dim.saturating_sub(1);
                let mut out = Vec::with_capacity(lv.c_len);
                for r in 0..rows {
                    let u_base = lv.u_offset + r * u_row;
                    let mut rem = Expr::c(1.0);
                    for j in 0..u_row {
                        #[allow(clippy::cast_precision_loss)]
                        let offset = ((k_dim - 1 - j) as f64).ln();
                        let u = Expr::slot(u_base + j);
                        let logit = self.builder.bind(&(u - Expr::c(offset)))?;
                        let z = self.builder.bind(&logit.clone().sigmoid())?;
                        let omz = self.builder.bind(&(-logit.clone()).sigmoid())?;
                        let xj = self.builder.bind(&(rem.clone() * z))?;
                        out.push(xj);
                        // log|det J| += ln(rem) + ln(z) + ln(1 - z)
                        if j > 0 {
                            jac_terms.push(rem.clone().ln());
                        }
                        jac_terms.push(logit.clone().log_sigmoid() + (-logit).log_sigmoid());
                        rem = self.builder.bind(&(rem * omz))?;
                    }
                    out.push(rem);
                }
                out
            }
            Some(BijectorKind::ZeroSum { dim }) => {
                let k_dim = self.dim_sizes[dim];
                if let Some(rows) = lv.c_len.checked_div(k_dim) {
                    let u_row = k_dim.saturating_sub(1);
                    // Exact O(K) suffix-sum plated orthonormal Helmert transform
                    // (`platedZeroSumFwd` in `BijectorsV010.lean`), exact isometry with `log|det J| = 0`.
                    let mut out = Vec::with_capacity(lv.c_len);
                    for r in 0..rows {
                        let u_base = lv.u_offset + r * u_row;
                        let mut row_out = vec![Expr::c(0.0); k_dim];
                        if k_dim > 1 {
                            let mut suffix = Expr::c(0.0);
                            for i in (1..k_dim).rev() {
                                #[allow(clippy::cast_precision_loss)]
                                let jf = i as f64;
                                let pos = 1.0 / (jf * (jf + 1.0)).sqrt();
                                let neg = -jf * pos;
                                let u = Expr::slot(u_base + (i - 1));
                                row_out[i] = self
                                    .builder
                                    .bind(&(suffix.clone() + Expr::c(neg) * u.clone()))?;
                                suffix = self.builder.bind(&(suffix + Expr::c(pos) * u))?;
                            }
                            row_out[0] = suffix;
                        }
                        out.extend(row_out);
                    }
                    out
                } else {
                    Vec::new()
                }
            }
            Some(BijectorKind::CholCorr { dim }) => {
                let n = self.dim_sizes[dim];
                let mat_len = n.checked_mul(n).filter(|&m| m > 0).ok_or_else(|| {
                    format!("CholCorr matrix size {n}*{n} invalid or overflows usize")
                })?;
                let count = lv.c_len / mat_len;
                let mut out = Vec::with_capacity(lv.c_len);
                let mut u_idx = lv.u_offset;
                for _ in 0..count {
                    let mut mat = vec![Expr::c(0.0); mat_len];
                    for i in 0..n {
                        let mut half_log_scale = Expr::c(0.0);
                        for j in 0..i {
                            let u = Expr::slot(u_idx);
                            u_idx += 1;
                            let two_u = Expr::c(2.0) * u;
                            let z = self
                                .builder
                                .bind(&(Expr::c(2.0) * two_u.clone().sigmoid() - Expr::c(1.0)))?;
                            let half_l = self.builder.bind(
                                &(Expr::c(LN_2) + Expr::c(0.5) * two_u.clone() - two_u.softplus()),
                            )?;
                            let entry = self.builder.bind(&(z * half_log_scale.clone().exp()))?;
                            mat[i * n + j] = entry;
                            jac_terms.push(Expr::c(2.0) * half_l.clone());
                            if j > 0 {
                                jac_terms.push(half_log_scale.clone());
                            }
                            half_log_scale = self.builder.bind(&(half_log_scale + half_l))?;
                        }
                        mat[i * n + i] = self.builder.bind(&half_log_scale.exp())?;
                    }
                    out.extend(mat);
                }
                out
            }
            Some(BijectorKind::SpdChol { rows, cols }) => {
                let m = self.dim_sizes[rows];
                let n = self.dim_sizes[cols];
                let mat_len = m.checked_mul(n).filter(|&l| l > 0).ok_or_else(|| {
                    format!("SpdChol matrix size {m}*{n} invalid or overflows usize")
                })?;
                let count = lv.c_len / mat_len;
                let mut out = Vec::with_capacity(lv.c_len);
                let mut u_idx = lv.u_offset;
                for _ in 0..count {
                    let mut mat = vec![Expr::c(0.0); mat_len];
                    for i in 0..m {
                        let max_j = i.min(n - 1);
                        for j in 0..=max_j {
                            let u = Expr::slot(u_idx);
                            u_idx += 1;
                            if i == j {
                                let diag = self.builder.bind(&u.clone().exp())?;
                                jac_terms.push(diag.clone().apply(UnOp::AssertPosFinite));
                                mat[i * n + j] = diag;
                                jac_terms.push(u);
                            } else {
                                mat[i * n + j] = u;
                            }
                        }
                    }
                    out.extend(mat);
                }
                out
            }
            Some(BijectorKind::Spd { dim }) => {
                let d = self.dim_sizes[dim];
                let mat_len = d
                    .checked_mul(d)
                    .filter(|&l| l > 0)
                    .ok_or_else(|| format!("Spd matrix size {d}*{d} invalid or overflows usize"))?;
                let count = lv.c_len / mat_len;
                let mut out = Vec::with_capacity(lv.c_len);
                let mut u_idx = lv.u_offset;
                for _ in 0..count {
                    let mut l_mat = vec![Expr::c(0.0); mat_len];
                    for i in 0..d {
                        for j in 0..=i {
                            let u = Expr::slot(u_idx);
                            u_idx += 1;
                            if i == j {
                                let diag = self.builder.bind(&u.clone().exp())?;
                                jac_terms.push(diag.clone().apply(UnOp::AssertPosFinite));
                                l_mat[i * d + j] = diag;
                                #[allow(clippy::cast_precision_loss)]
                                let weight = (d - i + 1) as f64;
                                jac_terms.push(Expr::c(weight) * u);
                            } else {
                                l_mat[i * d + j] = u;
                            }
                        }
                    }
                    #[allow(clippy::cast_precision_loss)]
                    jac_terms.push(Expr::c((d as f64) * LN_2));
                    let mut sigma = vec![Expr::c(0.0); d * d];
                    for i in 0..d {
                        for j in 0..=i {
                            if i == j {
                                let diag_sq =
                                    self.builder.bind(&l_mat[i * d + i].clone().square())?;
                                let entry = if i == 0 {
                                    diag_sq
                                } else {
                                    let off_sq = self.builder.bind(&sum_exprs(
                                        (0..i).map(|k| l_mat[i * d + k].clone().square()).collect(),
                                    ))?;
                                    let sum = self.builder.bind(&(off_sq.clone() + diag_sq))?;
                                    let resid = self.builder.bind(&(sum.clone() - off_sq))?;
                                    jac_terms.push(resid.apply(UnOp::AssertPosFinite));
                                    sum
                                };
                                jac_terms.push(entry.clone().apply(UnOp::AssertPosFinite));
                                sigma[i * d + i] = entry;
                            } else {
                                let dot = sum_exprs(
                                    (0..=j)
                                        .map(|k| {
                                            l_mat[i * d + k].clone() * l_mat[j * d + k].clone()
                                        })
                                        .collect(),
                                );
                                let entry = self.builder.bind(&dot)?;
                                sigma[i * d + j] = entry.clone();
                                sigma[j * d + i] = entry;
                            }
                        }
                    }
                    // Verify the rounded `Σ = L Lᵀ` itself is strictly positive definite via
                    // Cholesky pivots; `AssertPosFinite` has zero derivative inside support, so
                    // exact Bartlett + pullback AD gradients are preserved verbatim.
                    let mut chol = vec![Expr::c(0.0); d * d];
                    for i in 0..d {
                        for j in 0..i {
                            let num = if j == 0 {
                                sigma[i * d + j].clone()
                            } else {
                                let dot = self.builder.bind(&sum_exprs(
                                    (0..j)
                                        .map(|k| chol[i * d + k].clone() * chol[j * d + k].clone())
                                        .collect(),
                                ))?;
                                self.builder.bind(&(sigma[i * d + j].clone() - dot))?
                            };
                            chol[i * d + j] =
                                self.builder.bind(&(num / chol[j * d + j].clone()))?;
                        }
                        let pivot = if i == 0 {
                            sigma[0].clone()
                        } else {
                            let norm_sq = self.builder.bind(&sum_exprs(
                                (0..i).map(|k| chol[i * d + k].clone().square()).collect(),
                            ))?;
                            self.builder.bind(&(sigma[i * d + i].clone() - norm_sq))?
                        };
                        jac_terms.push(pivot.clone().apply(UnOp::AssertPosFinite));
                        if i + 1 < d {
                            chol[i * d + i] = self.builder.bind(&pivot.sqrt())?;
                        }
                    }
                    out.extend(sigma);
                }
                out
            }
            Some(BijectorKind::UnitVector { dim }) => {
                let k_dim = self.dim_sizes[dim];
                let rows = lv.c_len / k_dim;
                let mut out = Vec::with_capacity(lv.c_len);
                for r in 0..rows {
                    let base = lv.u_offset + r * k_dim;
                    let norm_sq = self.builder.bind(&sum_exprs(
                        (0..k_dim).map(|j| Expr::slot(base + j).square()).collect(),
                    ))?;
                    let guard = (norm_sq.clone() - Expr::c(UNIT_VECTOR_MIN_NORM_SQ))
                        .apply(UnOp::AssertPosFinite);
                    let inv_norm = self.builder.bind(&norm_sq.clone().sqrt().recip())?;
                    for j in 0..k_dim {
                        let xj = self
                            .builder
                            .bind(&(Expr::slot(base + j) * inv_norm.clone()))?;
                        out.push(xj);
                    }
                    // Radial Gaussian potential `-0.5 * ‖z‖₂²` (`unitVecRadialPotential`).
                    jac_terms.push(guard + Expr::c(-0.5) * norm_sq);
                }
                out
            }
        };

        if add_jacobian && !jac_terms.is_empty() {
            if self.enable_check_elision {
                for term in &jac_terms {
                    record_top_level_assert_pos_finite(term, &mut self.asserted_pos_finite);
                }
            }
            let lj = sum_exprs(jac_terms.clone());
            self.builder.add_log_density(&lj)?;
        }
        self.vars.insert(
            v.id,
            SymTensor::from_vec(lv.dims.clone(), lv.shape.clone(), data),
        );
        Ok(jac_terms)
    }

    /// Lowers a support bound expression for every element of a state variable, supporting
    /// scalar bounds, vector/array bounds broadcast by `DimId`, and plate-indexed bounds
    /// (`x[m]: interval(lo[m], hi[m])`).
    fn lower_bound_for_var(
        &mut self,
        bound: ExprId,
        var_dims: &[DimId],
        var_shape: &[usize],
        c_len: usize,
    ) -> Result<Vec<Expr>, String> {
        if !expr_uses_plate_index(&self.density.exprs, bound) {
            let t = self.lower_expr(bound)?;
            return project_sym_tensor_elems(&t, var_dims, var_shape, c_len);
        }
        let saved_plates = self.plate_indices.clone();
        let mut out = Vec::with_capacity(c_len);
        for flat in 0..c_len {
            let coords = decode_flat_coords(flat, var_shape);
            self.plate_indices = saved_plates.clone();
            for (&dim, &coord) in var_dims.iter().zip(&coords) {
                self.plate_indices.entry(dim).or_insert(coord);
            }
            let t = self.lower_expr(bound)?;
            out.push(project_sym_tensor_elem(&t, var_dims, &coords)?);
        }
        self.plate_indices = saved_plates;
        Ok(out)
    }

    /// Recognizes `1.0 - v` where `v` is a scalar `IntervalLogit(0, 1)` variable and returns
    /// `sigmoid(-u_v)` directly to prevent catastrophic cancellation when `u_v >> 0`.
    fn try_lower_one_minus_unit(&mut self, expr: ExprId) -> Result<Option<SymTensor>, String> {
        let Some(ExprKind::Map {
            op: MapOp::Sub,
            args,
        }) = self.density.exprs.get(expr).map(|n| &n.kind)
        else {
            return Ok(None);
        };
        if args.len() != 2 {
            return Ok(None);
        }
        let is_one = matches!(
            self.density.exprs.get(args[0]).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Real(c)),
                ..
            }) if (*c - 1.0).abs() == 0.0
        ) || matches!(
            self.density.exprs.get(args[0]).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Const(Literal::Int(1)),
                ..
            })
        );
        if !is_one {
            return Ok(None);
        }
        if let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) = self.density.exprs.get(args[1]).map(|n| &n.kind)
            && let Some(u_tensor) = self.unit_u_tensors.get(vid)
            && u_tensor.data.len() == 1
        {
            let om = self.builder.bind(&(-u_tensor.data[0].clone()).sigmoid())?;
            return Ok(Some(SymTensor::scalar(om)));
        }
        Ok(None)
    }

    fn lower_expr(&mut self, id: ExprId) -> Result<SymTensor, String> {
        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor = false;
        let res = self.lower_expr_inner(id);
        self.unconditional_factor = prev_uncond;
        res
    }

    #[allow(clippy::too_many_lines)]
    fn lower_expr_inner(&mut self, id: ExprId) -> Result<SymTensor, String> {
        if let Some(pre) = self.expr_overrides.get(&id) {
            return Ok(slice_sym_tensor(pre, &self.slice_dims));
        }
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?;
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => Ok(SymTensor::scalar(Expr::c(lit_to_f64(lit)))),
                Atom::PlateIndex(d) => {
                    let idx = *self
                        .plate_indices
                        .get(d)
                        .ok_or_else(|| format!("unbound plate index {d:?}"))?;
                    #[allow(clippy::cast_precision_loss)]
                    Ok(SymTensor::scalar(Expr::c(idx as f64)))
                }
                Atom::Fill { value } => {
                    let out_dims = filter_sliced_dims(dims, &self.slice_dims, &self.presliced_dims);
                    let shape: Vec<usize> = out_dims.iter().map(|d| self.dim_sizes[d]).collect();
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = Expr::c(lit_to_f64(value));
                    Ok(SymTensor::from_vec(out_dims, shape, vec![c; len]))
                }
                Atom::Ref(vid) => {
                    let t = self
                        .vars
                        .get(vid)
                        .ok_or_else(|| format!("unresolved variable reference {vid:?}"))?;
                    Ok(slice_sym_tensor(t, &self.slice_dims))
                }
            },
            ExprKind::Map { op, args } => {
                if matches!(
                    op,
                    MapOp::Not
                        | MapOp::And
                        | MapOp::Or
                        | MapOp::Lt
                        | MapOp::Le
                        | MapOp::Gt
                        | MapOp::Ge
                        | MapOp::Eq
                        | MapOp::Ne
                ) {
                    self.lower_bool_map(*op, args)
                } else {
                    self.lower_map(*op, args)
                }
            }
            ExprKind::Reduce { op, arg, dims } => {
                let saved: Vec<(DimId, Vec<usize>)> = dims
                    .iter()
                    .filter_map(|d| self.slice_dims.remove(d).map(|c| (*d, c)))
                    .collect();
                let res = self.lower_reduce(*op, *arg, dims);
                for (d, c) in saved {
                    self.slice_dims.insert(d, c);
                }
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                if self.slice_dims.is_empty() {
                    self.lower_gather(*source, *dim, *axis, *index)
                } else {
                    let saved = self.slice_dims.remove(dim);
                    let src_res = self.lower_expr(*source);
                    if let Some(c) = saved {
                        self.slice_dims.insert(*dim, c);
                    }
                    let src = src_res?;
                    let idx_t = self.lower_expr(*index)?;
                    let gathered = gather_tensor(&src, *dim, *axis, &idx_t)?;
                    Ok(slice_sym_tensor(&gathered, &self.slice_dims))
                }
            }
            ExprKind::Contract { inputs, output } => {
                if self.slice_dims.is_empty()
                    && self.expr_overrides.is_empty()
                    && output.is_empty()
                    && let Some((dim, values)) = self.row_products.get(&id)
                    && let Some(value) = self
                        .plate_indices
                        .get(dim)
                        .and_then(|i| values.get(*i))
                        .cloned()
                {
                    return Ok(SymTensor::scalar(value));
                }
                let saved = std::mem::take(&mut self.slice_dims);
                let res = self.lower_contract(inputs, output);
                self.slice_dims = saved;
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
            ExprKind::LinOp(lo) => {
                let saved = std::mem::take(&mut self.slice_dims);
                let res = self.lower_linop(lo);
                self.slice_dims = saved;
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => {
                let saved = std::mem::take(&mut self.slice_dims);
                let target_step = if *output == ScanOutput::All {
                    saved.get(seq_dim).and_then(|v| v.first().copied())
                } else {
                    None
                };
                let res = self.lower_scan(*seq_dim, *init, *carry_var, *body, *output, target_step);
                self.slice_dims = saved;
                let (tensor, already_sliced_seq) = res?;
                if already_sliced_seq {
                    let popped = pop_front_slice_dim(&mut self.slice_dims, *seq_dim);
                    let out = slice_sym_tensor(&tensor, &self.slice_dims);
                    if let Some(v) = popped {
                        push_front_slice_dim(&mut self.slice_dims, *seq_dim, v);
                    }
                    Ok(out)
                } else {
                    Ok(slice_sym_tensor(&tensor, &self.slice_dims))
                }
            }
            ExprKind::Call { kernel, args } => {
                let saved = std::mem::take(&mut self.slice_dims);
                let res = self.lower_call(kernel.0.as_str(), args);
                self.slice_dims = saved;
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_map(&mut self, op: MapOp, args: &[ExprId]) -> Result<SymTensor, String> {
        if op == MapOp::Select {
            return self.lower_select(args);
        }
        if op == MapOp::LogMix {
            return self.lower_log_mix(args);
        }
        if let MapOp::Expand(dim) = op {
            let src = self.lower_expr(args[0])?;
            // `expand(x, dim)` is idempotent (matches `check.rs` and `RefInterpreter`):
            // if `dim` is already present in `src` (or currently sliced/pre-sliced), it is a no-op.
            if src.dims.contains(&dim)
                || self.slice_dims.contains_key(&dim)
                || self.presliced_dims.contains_key(&dim)
            {
                return Ok(src);
            }
            let sz = self.dim_sizes[&dim];
            let mut dims = src.dims.clone();
            dims.push(dim);
            let mut shape = src.shape.clone();
            shape.push(sz);
            let mut data = Vec::with_capacity(src.data.len() * sz);
            for e in &src.data {
                for _ in 0..sz {
                    data.push(e.clone());
                }
            }
            return Ok(SymTensor::from_vec(dims, shape, data));
        }

        let mut evaluated = Vec::with_capacity(args.len());
        for &a in args {
            evaluated.push(self.lower_expr(a)?);
        }

        // Broadcast across scalar/matching-shape/order-preserving subsequence tensors.
        let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        // A data-only vector shifted by a scalar is common in centered
        // designs. Reuse its buffer without allocating a broadcast tuple or
        // interning a temporary tape node per observation. Non-finite inputs
        // still go through the ordinary missing-data and domain checks.
        if let [values, shift] = evaluated.as_mut_slice()
            && matches!(op, MapOp::Sub | MapOp::Add | MapOp::Mul)
            && total >= MIN_MATMUL_WORK
            && values.dims == out_dims
            && shift.is_scalar()
            && let Expr::Const(c) = shift.data[0]
            && c.is_finite()
            && values
                .data
                .iter()
                .all(|e| matches!(e, Expr::Const(v) if v.is_finite()))
        {
            for e in &mut values.data {
                if let Expr::Const(v) = e {
                    *v = match op {
                        MapOp::Sub => *v - c,
                        MapOp::Add => *v + c,
                        _ => *v * c,
                    };
                }
            }
            return Ok(SymTensor::from_vec(
                out_dims,
                out_shape,
                std::mem::take(&mut values.data),
            ));
        }
        let mut out_data = Vec::with_capacity(total);

        for flat in 0..total {
            let elems: Vec<Expr> = evaluated
                .iter()
                .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                .collect::<Result<_, _>>()?;
            if self.has_mi_nonfinite_data
                && elems
                    .iter()
                    .any(|x| x.as_const().is_some_and(|c| !c.is_finite()))
            {
                return Err(format!("non-finite operand in `{op:?}` from unmasked data"));
            }
            let e = match op {
                MapOp::Neg => -elems[0].clone(),
                MapOp::Exp => elems[0].clone().exp(),
                MapOp::Log => {
                    let x = elems[0].clone();
                    if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
                        x.ln()
                    } else {
                        x.clone().apply(UnOp::AssertPosFinite) + x.ln()
                    }
                }
                MapOp::Log1p => {
                    let x = elems[0].clone();
                    if x.as_const().is_some_and(|c| c > -1.0 && c.is_finite()) {
                        x.apply(UnOp::Ln1p)
                    } else {
                        (Expr::c(1.0) + x.clone()).apply(UnOp::AssertPosFinite)
                            + x.apply(UnOp::Ln1p)
                    }
                }
                MapOp::Sqrt => elems[0].clone().sqrt(),
                MapOp::Abs => elems[0].clone().abs(),
                MapOp::Tanh => {
                    let x = elems[0].clone();
                    let x_fin = if x.as_const().is_some_and(f64::is_finite) {
                        x
                    } else {
                        self.builder.bind(&(assert_finite_expr(x.clone()) + x))?
                    };
                    let two_x = Expr::c(2.0) * x_fin;
                    Expr::c(2.0) * two_x.sigmoid() - Expr::c(1.0)
                }
                MapOp::Sigmoid => elems[0].clone().sigmoid(),
                MapOp::Softplus | MapOp::Log1pExp => elems[0].clone().softplus(),
                MapOp::Logit => {
                    let x = elems[0].clone();
                    if x.as_const()
                        .is_some_and(|c| c > 0.0 && c < 1.0 && c.is_finite())
                    {
                        x.clone().ln() - (-x).apply(UnOp::Ln1p)
                    } else {
                        x.clone().apply(UnOp::AssertPosFinite)
                            + (Expr::c(1.0) - x.clone()).apply(UnOp::AssertPosFinite)
                            + x.clone().ln()
                            - (-x).apply(UnOp::Ln1p)
                    }
                }
                MapOp::Sin => elems[0].clone().apply(UnOp::Sin),
                MapOp::Cos => elems[0].clone().apply(UnOp::Cos),
                MapOp::Atan => elems[0].clone().apply(UnOp::Atan),
                MapOp::CauchitInv => {
                    let x = elems[0].clone();
                    let neg_tail = (-x.clone().recip()).apply(UnOp::Atan)
                        * Expr::c(std::f64::consts::FRAC_1_PI);
                    let main_branch = Expr::c(0.5)
                        + x.clone().apply(UnOp::Atan) * Expr::c(std::f64::consts::FRAC_1_PI);
                    self.cond_or(BranchCmp::Lt, x, Expr::c(-1.0), neg_tail, main_branch)?
                }
                MapOp::TanHalfInv => Expr::c(2.0) * elems[0].clone().apply(UnOp::Atan),
                MapOp::Square => elems[0].clone().square(),
                MapOp::Inv => {
                    let x = elems[0].clone();
                    if let Some(c) = x.as_const() {
                        let r = 1.0 / c;
                        if c != 0.0 && c.is_finite() && r.is_finite() {
                            Expr::c(r)
                        } else {
                            Expr::c(f64::NAN)
                        }
                    } else {
                        let q = self.builder.bind(&x.clone().recip())?;
                        x.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone()) + q
                    }
                }
                MapOp::Relu => elems[0].clone().fmax(Expr::c(0.0)),
                MapOp::Expm1 => elems[0].clone().apply(UnOp::Expm1),
                MapOp::Lgamma => {
                    let x = elems[0].clone();
                    x.clone().apply(UnOp::AssertPosFinite) + x.apply(UnOp::Lgamma)
                }
                MapOp::NormalCdf => elems[0].clone().normal_lcdf().exp(),
                MapOp::Erfcx => self.erfcx_expr(&elems[0])?,
                MapOp::LogBesselI0 => self.log_bessel_i0_expr(elems[0].clone())?,
                MapOp::PhiApprox => {
                    let x = elems[0].clone();
                    let arg = Expr::c(0.07056) * x.clone().powi(3) + Expr::c(1.5976) * x;
                    arg.sigmoid()
                }
                MapOp::CloglogInv => -(-elems[0].clone().exp()).apply(UnOp::Expm1),
                MapOp::Add => elems[0].clone() + elems[1].clone(),
                MapOp::Sub => elems[0].clone() - elems[1].clone(),
                MapOp::Mul => elems[0].clone() * elems[1].clone(),
                MapOp::Div => {
                    let a = elems[0].clone();
                    let b = elems[1].clone();
                    if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
                        let q = ca / cb;
                        if ca.is_finite() && cb != 0.0 && cb.is_finite() && q.is_finite() {
                            Expr::c(q)
                        } else {
                            Expr::c(f64::NAN)
                        }
                    } else {
                        let q = self.builder.bind(&(a / b.clone()))?;
                        let guard = if b.as_const().is_some_and(|c| c != 0.0 && c.is_finite()) {
                            assert_finite_expr(q.clone())
                        } else {
                            b.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone())
                        };
                        guard + q
                    }
                }
                MapOp::Pow => {
                    if let (Some(b), Some(p)) = (elems[0].as_const(), elems[1].as_const()) {
                        Expr::c(b.powf(p))
                    } else if let Some(p) = elems[1].as_const() {
                        let p_round = p.round();
                        #[allow(clippy::cast_precision_loss)]
                        let max_int_exp = (i64::MAX / 2) as f64;
                        if p.is_finite()
                            && (p_round - p).abs() == 0.0
                            && p_round.abs() <= max_int_exp
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            let pi = p_round as i64;
                            self.pow_int(elems[0].clone(), pi)?
                        } else if (p - 0.5).abs() == 0.0 {
                            elems[0].clone().sqrt()
                        } else {
                            (elems[1].clone() * elems[0].clone().ln()).exp()
                        }
                    } else {
                        (elems[1].clone() * elems[0].clone().ln()).exp()
                    }
                }
                MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                MapOp::LogDiffExp => elems[0].clone().log_diff_exp(elems[1].clone()),
                MapOp::Hypot => self.builder.hypot(elems[0].clone(), elems[1].clone())?,
                MapOp::BesselIve => Self::bessel_ive_expr(&elems[0], &elems[1])?,
                MapOp::Floor => self.builder.floor(elems[0].clone())?,
                MapOp::Ceil => self.builder.ceil(elems[0].clone())?,
                other => {
                    return Err(format!(
                        "MapOp::{other:?} is not yet supported in CompiledDensity lowering"
                    ));
                }
            };
            let bound = self.builder.bind(&e)?;
            out_data.push(bound);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    fn var_static_dims(&self, vid: VarId) -> Option<Vec<DimId>> {
        if let Some(t) = self.vars.get(&vid) {
            return Some(t.dims.clone());
        }
        self.density
            .state_vars
            .iter()
            .chain(&self.density.data_vars)
            .chain(&self.density.deterministic_vars)
            .find(|v| v.id == vid)
            .map(|v| v.ty.dims.clone())
    }

    /// Evaluates a constant/plate-indexed integer index expression without touching `self.builder`.
    fn try_eval_static_index(
        &self,
        id: ExprId,
        shadowed_dims: &BTreeSet<DimId>,
        shadowed_vars: &BTreeSet<VarId>,
    ) -> Option<SymTensor> {
        if let Some(pre) = self.expr_overrides.get(&id) {
            return pre
                .data
                .iter()
                .all(|e| e.as_const().is_some())
                .then(|| pre.clone());
        }
        let node = self.density.exprs.get(id)?;
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => Some(SymTensor::scalar(Expr::c(lit_to_f64(lit)))),
                Atom::PlateIndex(d) => {
                    if shadowed_dims.contains(d) {
                        return None;
                    }
                    let idx = *self.plate_indices.get(d)?;
                    #[allow(clippy::cast_precision_loss)]
                    Some(SymTensor::scalar(Expr::c(idx as f64)))
                }
                Atom::Fill { value } => {
                    let shape: Vec<usize> = dims
                        .iter()
                        .map(|d| self.dim_sizes.get(d).copied())
                        .collect::<Option<_>>()?;
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = Expr::c(lit_to_f64(value));
                    Some(SymTensor::from_vec(dims.clone(), shape, vec![c; len]))
                }
                Atom::Ref(vid) => {
                    if shadowed_vars.contains(vid) {
                        return None;
                    }
                    let t = self.vars.get(vid)?;
                    t.data
                        .iter()
                        .all(|e| e.as_const().is_some())
                        .then(|| t.clone())
                }
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let t = self.try_eval_static_gather(
                    *source,
                    *dim,
                    *axis,
                    *index,
                    shadowed_dims,
                    shadowed_vars,
                )?;
                t.data.iter().all(|e| e.as_const().is_some()).then_some(t)
            }
            ExprKind::Map { op, args } => {
                let mut evaled = Vec::with_capacity(args.len());
                for &a in args {
                    evaled.push(self.try_eval_static_index(a, shadowed_dims, shadowed_vars)?);
                }
                let (out_dims, out_shape) = broadcast_shape(&evaled).ok()?;
                let total: usize = out_shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(out_shape.is_empty()));
                let mut out_data = Vec::with_capacity(total);
                for flat in 0..total {
                    let mut vals = Vec::with_capacity(evaled.len());
                    for t in &evaled {
                        let c = index_broadcast(t, &out_dims, &out_shape, flat)
                            .ok()?
                            .as_const()?;
                        vals.push(c);
                    }
                    let v = match op {
                        MapOp::Neg => -vals[0],
                        MapOp::Add => vals[0] + vals[1],
                        MapOp::Sub => vals[0] - vals[1],
                        MapOp::Mul => vals[0] * vals[1],
                        _ => return None,
                    };
                    out_data.push(Expr::c(v));
                }
                Some(SymTensor::from_vec(out_dims, out_shape, out_data))
            }
            _ => None,
        }
    }

    /// Resolves a `Gather` chain rooted at a parent variable (`x[i]`, `u[i, j]`, `alpha[g[i]]`)
    /// directly against `&self.vars` in `O(output_size)` without cloning the parent array.
    fn try_eval_static_gather(
        &self,
        source: ExprId,
        dim: DimId,
        axis_occ: usize,
        index: ExprId,
        shadowed_dims: &BTreeSet<DimId>,
        shadowed_vars: &BTreeSet<VarId>,
    ) -> Option<SymTensor> {
        let idx_t = self.try_eval_static_index(index, shadowed_dims, shadowed_vars)?;
        if let Some(pre) = self.expr_overrides.get(&source) {
            return gather_tensor(pre, dim, axis_occ, &idx_t).ok();
        }
        match &self.density.exprs.get(source)?.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if shadowed_vars.contains(vid) {
                    return None;
                }
                let src = self.vars.get(vid)?;
                gather_tensor(src, dim, axis_occ, &idx_t).ok()
            }
            ExprKind::Gather {
                source: inner_src,
                dim: inner_dim,
                axis: inner_axis,
                index: inner_idx,
            } => {
                let src = self.try_eval_static_gather(
                    *inner_src,
                    *inner_dim,
                    *inner_axis,
                    *inner_idx,
                    shadowed_dims,
                    shadowed_vars,
                )?;
                gather_tensor(&src, dim, axis_occ, &idx_t).ok()
            }
            _ => None,
        }
    }

    /// Walks a branch expression DAG in `O(|branch AST|)` time (memoized by `ExprId`, never
    /// expanding deterministic variables already lowered in `self.vars`), collecting only:
    /// - single-element (or narrow slice) static/plate-indexed gathers into `raw_overrides`
    /// - remaining whole-variable references into `scope_vars`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn collect_branch_captures(
        &self,
        expr: ExprId,
        shadowed_dims: &mut BTreeSet<DimId>,
        shadowed_vars: &mut BTreeSet<VarId>,
        visited_exprs: &mut BTreeSet<ExprId>,
        scope_vars: &mut BTreeSet<VarId>,
        raw_overrides: &mut BTreeMap<ExprId, SymTensor>,
        allow_overrides: bool,
    ) {
        if !visited_exprs.insert(expr) {
            return;
        }
        if allow_overrides
            && shadowed_dims.is_empty()
            && let Some(pre) = self.expr_overrides.get(&expr)
        {
            raw_overrides.entry(expr).or_insert_with(|| pre.clone());
            return;
        }
        let Some(node) = self.density.exprs.get(expr) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if !shadowed_vars.contains(vid) {
                    scope_vars.insert(*vid);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                if allow_overrides
                    && shadowed_dims.is_empty()
                    && let Some(gathered) = self.try_eval_static_gather(
                        *source,
                        *dim,
                        *axis,
                        *index,
                        shadowed_dims,
                        shadowed_vars,
                    )
                {
                    raw_overrides.insert(expr, gathered);
                    return;
                }
                self.collect_branch_captures(
                    *source,
                    shadowed_dims,
                    shadowed_vars,
                    visited_exprs,
                    scope_vars,
                    raw_overrides,
                    allow_overrides,
                );
                self.collect_branch_captures(
                    *index,
                    shadowed_dims,
                    shadowed_vars,
                    visited_exprs,
                    scope_vars,
                    raw_overrides,
                    allow_overrides,
                );
            }
            ExprKind::Map { args, .. } => {
                for &a in args {
                    self.collect_branch_captures(
                        a,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
            }
            ExprKind::Call { kernel, args } => {
                for &a in args {
                    self.collect_branch_captures(
                        a,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = self.model.user_ode(ode_id)
                {
                    let ins_t = shadowed_vars.insert(ode.time_var);
                    let ins_y = shadowed_vars.insert(ode.state_var);
                    let mut rhs_visited = BTreeSet::new();
                    self.collect_branch_captures(
                        ode.rhs,
                        shadowed_dims,
                        shadowed_vars,
                        &mut rhs_visited,
                        scope_vars,
                        raw_overrides,
                        false,
                    );
                    if ins_t {
                        shadowed_vars.remove(&ode.time_var);
                    }
                    if ins_y {
                        shadowed_vars.remove(&ode.state_var);
                    }
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = self.model.user_algebra(alg_id)
                {
                    let ins_y = shadowed_vars.insert(alg.state_var);
                    let mut res_visited = BTreeSet::new();
                    self.collect_branch_captures(
                        alg.residual,
                        shadowed_dims,
                        shadowed_vars,
                        &mut res_visited,
                        scope_vars,
                        raw_overrides,
                        false,
                    );
                    if ins_y {
                        shadowed_vars.remove(&alg.state_var);
                    }
                }
            }
            ExprKind::Reduce { arg, .. } => self.collect_branch_captures(
                *arg,
                shadowed_dims,
                shadowed_vars,
                visited_exprs,
                scope_vars,
                raw_overrides,
                allow_overrides,
            ),
            ExprKind::Contract { inputs, .. } => {
                for &(e, _) in inputs {
                    self.collect_branch_captures(
                        e,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
            }
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                ..
            } => {
                self.collect_branch_captures(
                    *init,
                    shadowed_dims,
                    shadowed_vars,
                    visited_exprs,
                    scope_vars,
                    raw_overrides,
                    allow_overrides,
                );
                let inserted_dim = shadowed_dims.insert(*seq_dim);
                let inserted_var = shadowed_vars.insert(*carry_var);
                // Use a fresh visited set for the shadowed scan body so shared ExprIds
                // captured as outer overrides still have their base arrays added to `scope_vars`.
                let mut body_visited = BTreeSet::new();
                self.collect_branch_captures(
                    *body,
                    shadowed_dims,
                    shadowed_vars,
                    &mut body_visited,
                    scope_vars,
                    raw_overrides,
                    false,
                );
                if inserted_dim {
                    shadowed_dims.remove(seq_dim);
                }
                if inserted_var {
                    shadowed_vars.remove(carry_var);
                }
            }
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                for e in exprs {
                    self.collect_branch_captures(
                        e,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
            }
        }
    }

    /// Builds branch-isolated child contexts collecting captures across `exprs` and
    /// optionally pre-slicing captured tensors along `lane_slice` when no expression
    /// reduces/gathers/scans over those dims (preserving `O(1)` captures and `CondBranchBatch`
    /// fusion across vectorized lanes).
    #[allow(clippy::too_many_lines)]
    fn isolated_branch_ctxs_for(
        &self,
        exprs: &[ExprId],
        lane_slice: &BTreeMap<DimId, Vec<usize>>,
    ) -> (Vec<Expr>, Self, Self) {
        let has_user_ode = exprs
            .iter()
            .any(|&e| expr_contains_user_ode(self.density, e, &self.vars));
        let mut scope_vars = BTreeSet::new();
        let mut raw_overrides = BTreeMap::new();
        if has_user_ode {
            scope_vars.extend(self.vars.keys().copied());
        } else {
            let mut shadowed_dims = BTreeSet::new();
            let mut shadowed_vars = BTreeSet::new();
            let mut visited_exprs = BTreeSet::new();
            for &e in exprs {
                self.collect_branch_captures(
                    e,
                    &mut shadowed_dims,
                    &mut shadowed_vars,
                    &mut visited_exprs,
                    &mut scope_vars,
                    &mut raw_overrides,
                    true,
                );
            }
        }

        let mut combined_slice = self.slice_dims.clone();
        for (&d, coords) in lane_slice {
            combined_slice.entry(d).or_default().extend(coords);
        }
        let can_preslice = !lane_slice.is_empty()
            && !exprs
                .iter()
                .any(|&e| expr_uses_full_dims(self.density, e, lane_slice, &self.expr_overrides));

        let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
        let mut captured: Vec<Expr> = Vec::new();
        let mut sliced_overrides = BTreeMap::new();
        for (eid, t) in raw_overrides {
            let st = if can_preslice {
                slice_sym_tensor(&t, lane_slice)
            } else {
                t
            };
            for e in &st.data {
                collect_expr_slots(e, &mut seen, &mut captured);
            }
            sliced_overrides.insert(eid, st);
        }
        let mut sliced_vars = BTreeMap::new();
        let mut sliced_unit_u = BTreeMap::new();
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                let st = if can_preslice {
                    slice_sym_tensor(t, lane_slice)
                } else {
                    t.clone()
                };
                for e in &st.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
                sliced_vars.insert(vid, st);
            }
            if let Some(ut) = self.unit_u_tensors.get(&vid) {
                let st = if can_preslice {
                    slice_sym_tensor(ut, lane_slice)
                } else {
                    ut.clone()
                };
                for e in &st.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
                sliced_unit_u.insert(vid, st);
            }
        }

        let mut remapped_overrides = BTreeMap::new();
        for (eid, t) in sliced_overrides {
            let data = t.data.iter().map(|e| remap_expr_slots(e, &seen)).collect();
            remapped_overrides.insert(eid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut remapped_vars = BTreeMap::new();
        for (vid, t) in sliced_vars {
            let data = t.data.iter().map(|e| remap_expr_slots(e, &seen)).collect();
            remapped_vars.insert(vid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut remapped_unit_u = BTreeMap::new();
        for (vid, ut) in sliced_unit_u {
            let data = ut.data.iter().map(|e| remap_expr_slots(e, &seen)).collect();
            remapped_unit_u.insert(vid, SymTensor::from_vec(ut.dims, ut.shape, data));
        }

        let child_slice = if can_preslice {
            self.slice_dims.clone()
        } else {
            combined_slice
        };
        let mut child_presliced = self.presliced_dims.clone();
        if can_preslice {
            for (&d, coords) in lane_slice {
                *child_presliced.entry(d).or_insert(0) += coords.len();
            }
        }
        let n_cap = captured.len();
        let then_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(n_cap),
            vars: remapped_vars.clone(),
            expr_overrides: remapped_overrides.clone(),
            plate_indices: self.plate_indices.clone(),
            slice_dims: child_slice.clone(),
            presliced_dims: child_presliced.clone(),
            unit_u_tensors: remapped_unit_u.clone(),
            positive_data_vars: self.positive_data_vars.clone(),
            has_mi_nonfinite_data: self.has_mi_nonfinite_data,
            unconstrained: self.unconstrained,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: false,
            enable_check_elision: false,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        };
        let else_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(n_cap),
            vars: remapped_vars,
            expr_overrides: remapped_overrides,
            plate_indices: self.plate_indices.clone(),
            slice_dims: child_slice,
            presliced_dims: child_presliced,
            unit_u_tensors: remapped_unit_u,
            positive_data_vars: self.positive_data_vars.clone(),
            has_mi_nonfinite_data: self.has_mi_nonfinite_data,
            unconstrained: self.unconstrained,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: false,
            enable_check_elision: false,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        };
        (captured, then_ctx, else_ctx)
    }

    fn infer_sliced_dims_shape(&self, expr_id: ExprId) -> Result<(Vec<DimId>, Vec<usize>), String> {
        let raw_dims = numenomics_model::infer_expr_dims(&self.density.exprs, expr_id, &|vid| {
            self.var_static_dims(vid)
        })?;
        let dims = filter_sliced_dims(&raw_dims, &self.slice_dims, &self.presliced_dims);
        let shape = dims
            .iter()
            .map(|d| {
                self.dim_sizes
                    .get(d)
                    .copied()
                    .ok_or_else(|| format!("unbound dim {d:?} in select branch"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((dims, shape))
    }

    fn lower_expr_or_oob(
        branch_ctx: &mut Self,
        expr_id: ExprId,
        n_cap: usize,
    ) -> Result<SymTensor, String> {
        match branch_ctx.lower_expr(expr_id) {
            Ok(t) => Ok(t),
            Err(err) if is_gather_oob_error(&err) => {
                let (dims, shape) = branch_ctx.infer_sliced_dims_shape(expr_id)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                branch_ctx.builder = branch_ctx.child_builder(n_cap);
                Ok(SymTensor::from_vec(
                    dims,
                    shape,
                    vec![Expr::c(f64::NAN); total],
                ))
            }
            Err(err) => Err(err),
        }
    }

    /// Recognizes a direct (or negated) comparison `a <op> b` that is dynamic, returning
    /// `(cmp, lhs_id, rhs_id, lhs_tensor, rhs_tensor)` so `select` and `&&`/`||` can branch
    /// directly on `(lhs, rhs)` without allocating an intermediate `{0, 1}` boolean slot.
    fn try_direct_dynamic_cmp_with_ids(
        &mut self,
        expr_id: ExprId,
    ) -> Result<Option<DirectDynamicCmp>, String> {
        if self.expr_overrides.contains_key(&expr_id) {
            return Ok(None);
        }
        let Some(node) = self.density.exprs.get(expr_id) else {
            return Ok(None);
        };
        let (cmp, lhs_id, rhs_id) = match &node.kind {
            ExprKind::Map { op, args } if args.len() == 2 => {
                let Some(cmp) = map_op_to_branch_cmp(*op) else {
                    return Ok(None);
                };
                (cmp, args[0], args[1])
            }
            ExprKind::Map {
                op: MapOp::Not,
                args,
            } if args.len() == 1 && !self.expr_overrides.contains_key(&args[0]) => {
                let Some(ExprKind::Map {
                    op: inner_op,
                    args: inner_args,
                }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                else {
                    return Ok(None);
                };
                let Some(inner_cmp) = map_op_to_branch_cmp(*inner_op) else {
                    return Ok(None);
                };
                if inner_args.len() != 2 {
                    return Ok(None);
                }
                (invert_branch_cmp(inner_cmp), inner_args[0], inner_args[1])
            }
            _ => return Ok(None),
        };
        let lhs_raw = self.lower_expr(lhs_id)?;
        let rhs_raw = self.lower_expr(rhs_id)?;
        if lhs_raw.data.iter().all(|e| e.as_const().is_some())
            && rhs_raw.data.iter().all(|e| e.as_const().is_some())
        {
            return Ok(None);
        }
        let lhs_t = self.guard_cmp_tensor_finite(lhs_id, lhs_raw)?;
        let rhs_t = self.guard_cmp_tensor_finite(rhs_id, rhs_raw)?;
        Ok(Some((cmp, lhs_id, rhs_id, lhs_t, rhs_t)))
    }

    fn try_direct_dynamic_cmp(
        &mut self,
        expr_id: ExprId,
    ) -> Result<Option<(BranchCmp, SymTensor, SymTensor)>, String> {
        Ok(self
            .try_direct_dynamic_cmp_with_ids(expr_id)?
            .map(|(cmp, _, _, lhs_t, rhs_t)| (cmp, lhs_t, rhs_t)))
    }

    /// Converts non-finite (`±inf`) comparison operands from potentially overflowing/faulting
    /// user expressions (e.g. `log(0.0) = -inf`, `1/0 = +inf`) into `NaN` so user-level
    /// comparisons match `RefInterpreter` instead of treating `-inf > -10` as `false`.
    fn guard_cmp_tensor_finite(
        &mut self,
        expr_id: ExprId,
        mut t: SymTensor,
    ) -> Result<SymTensor, String> {
        if expr_is_always_finite_cmp_operand(self.density, expr_id) {
            return Ok(t);
        }
        for e in &mut t.data {
            if let Some(c) = e.as_const() {
                if !c.is_finite() {
                    *e = Expr::c(f64::NAN);
                }
            } else {
                let bound = self.builder.bind(e)?;
                *e = assert_finite_expr(bound.clone()) + bound;
            }
        }
        Ok(t)
    }

    fn lower_bool_map(&mut self, op: MapOp, args: &[ExprId]) -> Result<SymTensor, String> {
        match op {
            MapOp::Not => {
                if args.len() != 1 {
                    return Err("`Not` expects 1 argument".into());
                }
                let inner = self.lower_expr(args[0])?;
                let mut data = Vec::with_capacity(inner.data.len());
                for e in inner.data {
                    if let Some(c) = e.as_const() {
                        data.push(Expr::c(if c.is_nan() {
                            f64::NAN
                        } else if c == 0.0 {
                            1.0
                        } else {
                            0.0
                        }));
                    } else {
                        data.push(self.builder.bind(&(Expr::c(1.0) - e))?);
                    }
                }
                Ok(SymTensor::from_vec(inner.dims, inner.shape, data))
            }
            MapOp::And | MapOp::Or => {
                if args.len() != 2 {
                    return Err(format!("`{op:?}` expects 2 arguments"));
                }
                self.lower_short_circuit_bool(op, args[0], args[1])
            }
            _ => {
                let cmp = map_op_to_branch_cmp(op)
                    .ok_or_else(|| format!("unsupported boolean MapOp {op:?}"))?;
                if args.len() != 2 {
                    return Err(format!("comparison `{op:?}` expects 2 arguments"));
                }
                let lhs_raw = self.lower_expr(args[0])?;
                let rhs_raw = self.lower_expr(args[1])?;
                let lhs = self.guard_cmp_tensor_finite(args[0], lhs_raw)?;
                let rhs = self.guard_cmp_tensor_finite(args[1], rhs_raw)?;
                let (out_dims, out_shape) = zip_map_shape(&lhs, &rhs)?;
                let total: usize = out_shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(out_shape.is_empty()));
                let mut out_data = Vec::with_capacity(total);
                for flat in 0..total {
                    let le = index_broadcast(&lhs, &out_dims, &out_shape, flat)?;
                    let re = index_broadcast(&rhs, &out_dims, &out_shape, flat)?;
                    if let (Some(a), Some(b)) = (le.as_const(), re.as_const()) {
                        let v = if !a.is_finite() || !b.is_finite() {
                            f64::NAN
                        } else if eval_const_cmp(cmp, a, b) {
                            1.0
                        } else {
                            0.0
                        };
                        out_data.push(Expr::c(v));
                    } else {
                        let mut out = self.builder.cond_branch(
                            cmp,
                            le,
                            re,
                            &[],
                            &[Expr::c(1.0)],
                            &[Expr::c(0.0)],
                        )?;
                        out_data.push(
                            out.pop()
                                .ok_or_else(|| "cond_branch returned empty output".to_owned())?,
                        );
                    }
                }
                Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_short_circuit_bool(
        &mut self,
        op: MapOp,
        lhs_id: ExprId,
        rhs_id: ExprId,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let (rhs_dims, rhs_shape) = self.infer_sliced_dims_shape(rhs_id)?;

        // Fast path: fuse direct dynamic comparison `a <op> b` on LHS into 1 `CondBranch`
        // (eliminating the extra comparison branch so depth-D chains emit O(D) branches).
        if let Some((cmp, lhs_a, lhs_b)) = self.try_direct_dynamic_cmp(lhs_id)? {
            let (cond_dims, cond_shape) = zip_map_shape(&lhs_a, &lhs_b)?;
            let (out_dims, out_shape) =
                broadcast_dims_nary(&[(&cond_dims, &cond_shape), (&rhs_dims, &rhs_shape)])?;
            if cond_dims.is_empty() {
                return self.lower_scalar_short_circuit_bool(
                    op,
                    cmp,
                    lhs_a.as_scalar()?.clone(),
                    lhs_b.as_scalar()?.clone(),
                    rhs_id,
                    out_dims,
                    out_shape,
                );
            }
            return self.lower_dynamic_vector_bool_isolated(
                op,
                cmp,
                &lhs_a,
                &lhs_b,
                &cond_dims,
                &cond_shape,
                rhs_id,
                out_dims,
                out_shape,
            );
        }

        let lhs = self.lower_expr(lhs_id)?;
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(&lhs.dims, &lhs.shape), (&rhs_dims, &rhs_shape)])?;
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));

        if lhs.data.iter().all(|e| e.as_const().is_some()) {
            let (mut any_short, mut any_eval, mut any_nan) = (false, false, false);
            for e in &lhs.data {
                let c = e.as_const().unwrap_or(0.0);
                if c.is_nan() {
                    any_nan = true;
                } else if (c != 0.0) == (op == MapOp::Or) {
                    any_short = true;
                } else {
                    any_eval = true;
                }
            }
            if !any_nan && !any_eval {
                // Uniform short-circuit (e.g. `false && (x > 0)`): preserve full combined dims!
                return Ok(SymTensor::from_vec(
                    out_dims,
                    out_shape,
                    vec![Expr::c(short_val); out_total],
                ));
            }
            if !any_nan && !any_short {
                let rhs = self.lower_expr(rhs_id)?;
                return broadcast_sym_tensor(&rhs, &out_dims, &out_shape);
            }
            if !lhs.is_scalar() {
                return self.lower_static_mixed_vector_bool(op, &lhs, rhs_id, out_dims, out_shape);
            }
            if any_nan {
                return Ok(SymTensor::from_vec(
                    out_dims,
                    out_shape,
                    vec![Expr::c(f64::NAN); out_total],
                ));
            }
        }

        if lhs.is_scalar() {
            return self.lower_scalar_short_circuit_bool(
                op,
                BranchCmp::Gt,
                lhs.as_scalar()?.clone(),
                Expr::c(0.5),
                rhs_id,
                out_dims,
                out_shape,
            );
        }

        let half = SymTensor::scalar(Expr::c(0.5));
        self.lower_dynamic_vector_bool_isolated(
            op,
            BranchCmp::Gt,
            &lhs,
            &half,
            &lhs.dims,
            &lhs.shape,
            rhs_id,
            out_dims,
            out_shape,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_scalar_short_circuit_bool(
        &mut self,
        op: MapOp,
        cmp: BranchCmp,
        lhs_e: Expr,
        rhs_cmp_e: Expr,
        rhs_id: ExprId,
        out_dims: Vec<DimId>,
        out_shape: Vec<usize>,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let empty = BTreeMap::new();
        let (captured, mut rhs_ctx, short_ctx) = self.isolated_branch_ctxs_for(&[rhs_id], &empty);
        let n_cap = captured.len();
        let rhs_t = Self::lower_expr_or_oob(&mut rhs_ctx, rhs_id, n_cap)?;
        let rhs_b = broadcast_sym_tensor(&rhs_t, &out_dims, &out_shape)?;
        let rhs_map = rhs_ctx.builder.finish_vector_map(&rhs_b.data)?;
        let short_map = short_ctx
            .builder
            .finish_vector_map(&vec![Expr::c(short_val); out_total])?;
        let (then_map, else_map) = if op == MapOp::And {
            (rhs_map, short_map)
        } else {
            (short_map, rhs_map)
        };
        let out = self
            .builder
            .cond_branch_maps(cmp, lhs_e, rhs_cmp_e, &captured, then_map, else_map)?;
        Ok(SymTensor::from_vec(out_dims, out_shape, out))
    }

    fn lower_static_mixed_vector_bool(
        &mut self,
        op: MapOp,
        lhs: &SymTensor,
        rhs_id: ExprId,
        out_dims: Vec<DimId>,
        out_shape: Vec<usize>,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let lhs_pos = sym_axis_positions(&lhs.dims, &out_dims)?;
        let (rem_axes, rem_dims, rem_shape) = remaining_axes(&out_dims, &out_shape, &lhs_pos);
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = vec![Expr::c(short_val); out_total];
        let lhs_strides = row_major_strides(&lhs.shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);
        let rem_total: usize = rem_shape
            .iter()
            .product::<usize>()
            .max(usize::from(rem_shape.is_empty()));

        for (l_flat, le) in lhs.data.iter().enumerate() {
            let c = le.as_const().unwrap_or(0.0);
            let l_coords = unflatten_coords(l_flat, &lhs_strides, &lhs.shape);
            let base_off: usize = lhs_pos
                .iter()
                .zip(&l_coords)
                .map(|(&ax, &coord)| coord * out_strides[ax])
                .sum();
            if c.is_nan() {
                scatter_lane(
                    &mut out_data,
                    base_off,
                    &rem_axes,
                    &rem_strides,
                    &rem_shape,
                    &out_strides,
                    vec![Expr::c(f64::NAN); rem_total],
                );
                continue;
            }
            if (c != 0.0) == (op == MapOp::Or) {
                continue;
            }
            push_slice_dims(&mut self.slice_dims, &lhs.dims, &l_coords);
            let lane_res = self.lower_expr(rhs_id);
            pop_slice_dims(&mut self.slice_dims, &lhs.dims);
            let lane_t = broadcast_sym_tensor(&lane_res?, &rem_dims, &rem_shape)?;
            scatter_lane(
                &mut out_data,
                base_off,
                &rem_axes,
                &rem_strides,
                &rem_shape,
                &out_strides,
                lane_t.data,
            );
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_dynamic_vector_bool_isolated(
        &mut self,
        op: MapOp,
        cmp: BranchCmp,
        lhs_a: &SymTensor,
        lhs_b: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        rhs_id: ExprId,
        out_dims: Vec<DimId>,
        out_shape: Vec<usize>,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let cond_pos = sym_axis_positions(cond_dims, &out_dims)?;
        let (rem_axes, rem_dims, rem_shape) = remaining_axes(&out_dims, &out_shape, &cond_pos);
        let cond_total: usize = cond_shape
            .iter()
            .product::<usize>()
            .max(usize::from(cond_shape.is_empty()));
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let rem_total: usize = rem_shape
            .iter()
            .product::<usize>()
            .max(usize::from(rem_shape.is_empty()));
        let mut out_data = vec![Expr::c(short_val); out_total];
        let cond_strides = row_major_strides(cond_shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);

        let hoisted = self.hoist_safe_lane_invariant_reduces(&[rhs_id], cond_dims)?;
        let loop_res: Result<(), String> = (|| {
            for c_flat in 0..cond_total {
                let c_coords = unflatten_coords(c_flat, &cond_strides, cond_shape);
                let mut lane_slice: BTreeMap<DimId, Vec<usize>> = BTreeMap::new();
                push_slice_dims(&mut lane_slice, cond_dims, &c_coords);
                let (captured, mut rhs_ctx, short_ctx) =
                    self.isolated_branch_ctxs_for(&[rhs_id], &lane_slice);
                let n_cap = captured.len();
                let rhs_t = Self::lower_expr_or_oob(&mut rhs_ctx, rhs_id, n_cap)?;
                let rhs_b = broadcast_sym_tensor(&rhs_t, &rem_dims, &rem_shape)?;
                let rhs_map = rhs_ctx.builder.finish_vector_map(&rhs_b.data)?;
                let short_map = short_ctx
                    .builder
                    .finish_vector_map(&vec![Expr::c(short_val); rem_total])?;
                let (then_map, else_map) = if op == MapOp::And {
                    (rhs_map, short_map)
                } else {
                    (short_map, rhs_map)
                };
                let le = index_broadcast(lhs_a, cond_dims, cond_shape, c_flat)?;
                let re = index_broadcast(lhs_b, cond_dims, cond_shape, c_flat)?;
                let lane_out = self
                    .builder
                    .cond_branch_maps(cmp, le, re, &captured, then_map, else_map)?;
                let base_off: usize = cond_pos
                    .iter()
                    .zip(&c_coords)
                    .map(|(&ax, &coord)| coord * out_strides[ax])
                    .sum();
                scatter_lane(
                    &mut out_data,
                    base_off,
                    &rem_axes,
                    &rem_strides,
                    &rem_shape,
                    &out_strides,
                    lane_out,
                );
            }
            Ok(())
        })();
        self.restore_overrides(hoisted);
        loop_res?;
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_select(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err("select expects 3 arguments".into());
        }
        let (cond_id, then_id, else_id) = (args[0], args[1], args[2]);

        // Direct dynamic comparison fast path: emit ranged lane-masked `SelectBatch` when
        // both branches are proven non-faulting (with input masking), failing closed to
        // `CondBranch` / `CondBranchBatch` otherwise.
        if let Some((cmp, lhs_id, rhs_id, lhs_t, rhs_t)) =
            self.try_direct_dynamic_cmp_with_ids(cond_id)?
        {
            return self.lower_dynamic_select_with_cmp(
                cmp,
                &lhs_t,
                &rhs_t,
                Some((lhs_id, rhs_id)),
                then_id,
                else_id,
            );
        }

        // General path: evaluate boolean condition linearly (`O(D)` branches for nested
        // `&&`/`||`/`!`, preserving full combined dims on static short-circuiting).
        let cond_t = self.lower_expr(cond_id)?;
        if cond_t.data.iter().all(|e| e.as_const().is_some()) {
            return self.lower_static_select(&cond_t, then_id, else_id);
        }
        let half = SymTensor::scalar(Expr::c(0.5));
        self.lower_dynamic_select_with_cmp(BranchCmp::Gt, &cond_t, &half, None, then_id, else_id)
    }

    fn lower_dynamic_select_with_cmp(
        &mut self,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cmp_ids: Option<(ExprId, ExprId)>,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        if let Some(masked) =
            self.try_lower_masked_dynamic_select(cmp, lhs_t, rhs_t, cmp_ids, then_id, else_id)?
        {
            return Ok(masked);
        }

        let all_exprs = [then_id, else_id];
        if lhs_t.is_scalar() && rhs_t.is_scalar() {
            let empty = BTreeMap::new();
            let (captured, mut then_ctx, mut else_ctx) =
                self.isolated_branch_ctxs_for(&all_exprs, &empty);
            let n_cap = captured.len();
            let then_t = Self::lower_expr_or_oob(&mut then_ctx, then_id, n_cap)?;
            let else_t = Self::lower_expr_or_oob(&mut else_ctx, else_id, n_cap)?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[
                (&then_t.dims, &then_t.shape),
                (&else_t.dims, &else_t.shape),
            ])?;
            let then_b_t = broadcast_sym_tensor(&then_t, &out_dims, &out_shape)?;
            let else_b_t = broadcast_sym_tensor(&else_t, &out_dims, &out_shape)?;
            let then_map = then_ctx.builder.finish_vector_map(&then_b_t.data)?;
            let else_map = else_ctx.builder.finish_vector_map(&else_b_t.data)?;
            let lhs = lhs_t.as_scalar()?.clone();
            let rhs = rhs_t.as_scalar()?.clone();
            let out = self
                .builder
                .cond_branch_maps(cmp, lhs, rhs, &captured, then_map, else_map)?;
            return Ok(SymTensor::from_vec(out_dims, out_shape, out));
        }

        let (cond_dims, cond_shape) = zip_map_shape(lhs_t, rhs_t)?;
        self.lower_dynamic_vector_select_isolated(
            cmp,
            lhs_t,
            rhs_t,
            &cond_dims,
            &cond_shape,
            then_id,
            else_id,
        )
    }

    /// Attempts to lower dynamic `select(cmp(lhs, rhs), then_id, else_id)` into straight-line
    /// lane-masked [`ArrayMap::SelectBatch`] ops.
    ///
    /// **Safety invariant (mask inputs, not just outputs):**
    /// 1. Every dynamic leaf inside an arm is masked to `0.0` on untaken lanes so neither `NaN`
    ///    nor extreme finite values (`1e200`) in unselected lanes can overflow or poison VJP/HVP.
    /// 2. Every potentially faulting/overflowing op (`Log`, `Log1p`, `Sqrt`, `Inv`, `Div`, `Exp`,
    ///    `Expm1`, `Logit`, `Lgamma`) masks its input(s) to a smooth finite interior point before
    ///    evaluation and before any `AssertPosFinite` witness.
    /// 3. A read-only untaken-lane finite witness verifies that every intermediate value (and
    ///    `2 * x` for `Square`) is strictly finite on untaken lanes before emitting a single node.
    /// 4. Whenever non-faulting cannot be proven structurally, returns `Ok(None)` so the caller
    ///    fails closed to `CondBranch` / `CondBranchBatch`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn try_lower_masked_dynamic_select(
        &mut self,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cmp_ids: Option<(ExprId, ExprId)>,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<Option<SymTensor>, String> {
        if self.has_mi_nonfinite_data {
            return Ok(None);
        }
        let Some((cond_dims, cond_shape)) = zip_map_shape(lhs_t, rhs_t).ok() else {
            return Ok(None);
        };
        // Check structural eligibility and exact untaken-lane finiteness before mutating `builder`.
        let mut witness_memo = BTreeMap::new();
        if !self.verify_masked_select_branch(then_id, cmp_ids, &mut witness_memo)
            || !self.verify_masked_select_branch(else_id, cmp_ids, &mut witness_memo)
        {
            return Ok(None);
        }

        // Fast CSE-preserving unmasked path: when BOTH branches contain strictly total ops
        // (zero domain-faulting ops and zero `AssertPosFinite` witnesses) and only reference
        // finite data, state variables (checked finite at entry), or `lhs_id`/`rhs_id` (already
        // finite-checked by `guard_cmp_tensor_finite`), evaluate directly without redundant
        // leaf-mask `SelectBatch`es so common subexpressions (e.g. `-0.5 * r * r - log_s`) share
        // across both branches while `Program::reverse_impl` guards `0 * Inf`/`0 * NaN`.
        let direct_total = self.branch_is_direct_total_safe(then_id, cmp_ids)
            && self.branch_is_direct_total_safe(else_id, cmp_ids);

        let (then_t, else_t) = if direct_total {
            let mut shared_memo = BTreeMap::new();
            let t = self.lower_direct_total_select_expr(
                then_id,
                lhs_t,
                rhs_t,
                cmp_ids,
                &mut shared_memo,
            )?;
            let e = self.lower_direct_total_select_expr(
                else_id,
                lhs_t,
                rhs_t,
                cmp_ids,
                &mut shared_memo,
            )?;
            (t, e)
        } else {
            let mut then_memo = BTreeMap::new();
            let mut else_memo = BTreeMap::new();
            let t = self.lower_masked_select_expr(
                then_id,
                cmp,
                lhs_t,
                rhs_t,
                &cond_dims,
                &cond_shape,
                cmp_ids,
                true,
                &mut then_memo,
            )?;
            let e = self.lower_masked_select_expr(
                else_id,
                cmp,
                lhs_t,
                rhs_t,
                &cond_dims,
                &cond_shape,
                cmp_ids,
                false,
                &mut else_memo,
            )?;
            (t, e)
        };

        let (out_dims, out_shape) = broadcast_dims_nary(&[
            (&cond_dims, &cond_shape),
            (&then_t.dims, &then_t.shape),
            (&else_t.dims, &else_t.shape),
        ])?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut lhs_vec = Vec::with_capacity(total);
        let mut rhs_vec = Vec::with_capacity(total);
        let mut then_vec = Vec::with_capacity(total);
        let mut else_vec = Vec::with_capacity(total);
        for flat in 0..total {
            lhs_vec.push(index_broadcast(lhs_t, &out_dims, &out_shape, flat)?);
            rhs_vec.push(index_broadcast(rhs_t, &out_dims, &out_shape, flat)?);
            then_vec.push(index_broadcast(&then_t, &out_dims, &out_shape, flat)?);
            else_vec.push(index_broadcast(&else_t, &out_dims, &out_shape, flat)?);
        }
        let out_data = self
            .builder
            .select_batch(cmp, &lhs_vec, &rhs_vec, &then_vec, &else_vec)?;
        Ok(Some(SymTensor::from_vec(out_dims, out_shape, out_data)))
    }

    /// Returns `true` iff `root` uses strictly total, witness-free ops over finite constants,
    /// `lhs_id`/`rhs_id` (already evaluated and finite-guarded for the condition), or validated
    /// `state_vars`/`data_vars` (no computed `det_vars` outside `lhs_id`/`rhs_id`, no `Tanh`
    /// finiteness witness, and no domain-faulting ops).
    fn branch_is_direct_total_safe(&self, root: ExprId, cmp_ids: Option<(ExprId, ExprId)>) -> bool {
        let mut seen = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some((lhs_id, rhs_id)) = cmp_ids
                && (id == lhs_id || id == rhs_id)
            {
                continue;
            }
            if self.expr_overrides.contains_key(&id) {
                return false;
            }
            let Some(node) = self.density.exprs.get(id) else {
                return false;
            };
            match &node.kind {
                ExprKind::Atom { atom, .. } => match atom {
                    Atom::Const(_) | Atom::PlateIndex(_) | Atom::Fill { .. } => {}
                    Atom::Ref(vid) => {
                        let is_state_or_data = self
                            .density
                            .state_vars
                            .iter()
                            .chain(&self.density.data_vars)
                            .any(|v| v.id == *vid);
                        if !is_state_or_data {
                            return false;
                        }
                    }
                },
                ExprKind::Gather { source, .. } => {
                    let Some(ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        ..
                    }) = self.density.exprs.get(*source).map(|n| &n.kind)
                    else {
                        return false;
                    };
                    let is_state_or_data = self
                        .density
                        .state_vars
                        .iter()
                        .chain(&self.density.data_vars)
                        .any(|v| v.id == *vid);
                    if !is_state_or_data {
                        return false;
                    }
                }
                ExprKind::Map { op, args } => {
                    if !matches!(
                        op,
                        MapOp::Neg
                            | MapOp::Abs
                            | MapOp::Sigmoid
                            | MapOp::Softplus
                            | MapOp::Log1pExp
                            | MapOp::Sin
                            | MapOp::Cos
                            | MapOp::Atan
                            | MapOp::TanHalfInv
                            | MapOp::Relu
                            | MapOp::NormalCdf
                            | MapOp::LogAddExp
                            | MapOp::Expand(_)
                            | MapOp::Add
                            | MapOp::Sub
                            | MapOp::Mul
                            | MapOp::Square
                    ) {
                        return false;
                    }
                    stack.extend(args.iter().copied());
                }
                _ => return false,
            }
        }
        true
    }

    /// Lowers a strictly total-safe select arm reusing `lhs_t`/`rhs_t` and sharing CSE across
    /// both arms via `memo`.
    fn lower_direct_total_select_expr(
        &mut self,
        id: ExprId,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cmp_ids: Option<(ExprId, ExprId)>,
        memo: &mut BTreeMap<ExprId, SymTensor>,
    ) -> Result<SymTensor, String> {
        if let Some(cached) = memo.get(&id) {
            return Ok(cached.clone());
        }
        if let Some((lhs_id, rhs_id)) = cmp_ids {
            if id == lhs_id {
                memo.insert(id, lhs_t.clone());
                return Ok(lhs_t.clone());
            }
            if id == rhs_id {
                memo.insert(id, rhs_t.clone());
                return Ok(rhs_t.clone());
            }
        }
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?
            .clone();
        let result = match &node.kind {
            ExprKind::Atom { .. } | ExprKind::Gather { .. } => self.lower_expr(id)?,
            ExprKind::Map { op, args } => {
                if let MapOp::Expand(dim) = *op {
                    let src =
                        self.lower_direct_total_select_expr(args[0], lhs_t, rhs_t, cmp_ids, memo)?;
                    if src.dims.contains(&dim)
                        || self.slice_dims.contains_key(&dim)
                        || self.presliced_dims.contains_key(&dim)
                    {
                        src
                    } else {
                        let sz = self.dim_sizes[&dim];
                        let mut dims = src.dims.clone();
                        dims.push(dim);
                        let mut shape = src.shape.clone();
                        shape.push(sz);
                        let mut data = Vec::with_capacity(src.data.len() * sz);
                        for e in &src.data {
                            for _ in 0..sz {
                                data.push(e.clone());
                            }
                        }
                        SymTensor::from_vec(dims, shape, data)
                    }
                } else {
                    let mut evaluated = Vec::with_capacity(args.len());
                    for &a in args {
                        evaluated.push(
                            self.lower_direct_total_select_expr(a, lhs_t, rhs_t, cmp_ids, memo)?,
                        );
                    }
                    let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
                    let total: usize = out_shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(out_shape.is_empty()));
                    let mut out_data = Vec::with_capacity(total);
                    for flat in 0..total {
                        let elems: Vec<Expr> = evaluated
                            .iter()
                            .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                            .collect::<Result<_, _>>()?;
                        let e = match op {
                            MapOp::Neg => -elems[0].clone(),
                            MapOp::Abs => elems[0].clone().abs(),
                            MapOp::Sigmoid => elems[0].clone().sigmoid(),
                            MapOp::Softplus | MapOp::Log1pExp => elems[0].clone().softplus(),
                            MapOp::Sin => elems[0].clone().apply(UnOp::Sin),
                            MapOp::Cos => elems[0].clone().apply(UnOp::Cos),
                            MapOp::Atan => elems[0].clone().apply(UnOp::Atan),
                            MapOp::TanHalfInv => Expr::c(2.0) * elems[0].clone().apply(UnOp::Atan),
                            MapOp::Square => elems[0].clone().square(),
                            MapOp::Relu => elems[0].clone().fmax(Expr::c(0.0)),
                            MapOp::NormalCdf => elems[0].clone().normal_lcdf().exp(),
                            MapOp::Add => elems[0].clone() + elems[1].clone(),
                            MapOp::Sub => elems[0].clone() - elems[1].clone(),
                            MapOp::Mul => elems[0].clone() * elems[1].clone(),
                            MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                            other => {
                                return Err(format!(
                                    "unexpected MapOp::{other:?} in direct total select lowering"
                                ));
                            }
                        };
                        out_data.push(self.builder.bind(&e)?);
                    }
                    SymTensor::from_vec(out_dims, out_shape, out_data)
                }
            }
            _ => return Err("unexpected ExprKind in direct total select lowering".into()),
        };
        memo.insert(id, result.clone());
        Ok(result)
    }

    /// Read-only structural eligibility and exact untaken-lane finite witness for masked select.
    ///
    /// Returns `true` iff every node in `root` is an eligible elementwise op / statically
    /// in-bounds gather / finite atom AND evaluating the expression on untaken lanes (where
    /// every dynamic leaf is `0.0` and every maskable unsafe op receives its safe interior
    /// constant) produces strictly finite intermediates and finite `Square` derivatives on
    /// every element.
    #[allow(clippy::too_many_lines)]
    fn verify_masked_select_branch(
        &self,
        root: ExprId,
        cmp_ids: Option<(ExprId, ExprId)>,
        memo: &mut BTreeMap<ExprId, UntakenWitnessTensor>,
    ) -> bool {
        if memo.contains_key(&root) {
            return true;
        }
        if let Some((lhs_id, rhs_id)) = cmp_ids
            && (root == lhs_id || root == rhs_id)
        {
            let Ok((dims, shape)) = self.infer_sliced_dims_shape(root) else {
                return false;
            };
            let total: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            memo.insert(root, (dims, shape, vec![0.0; total]));
            return true;
        }
        if let Some(pre) = self.expr_overrides.get(&root) {
            let sliced = slice_sym_tensor(pre, &self.slice_dims);
            let mut vals = Vec::with_capacity(sliced.data.len());
            for e in &sliced.data {
                if let Some(c) = e.as_const() {
                    if !c.is_finite() {
                        return false;
                    }
                    vals.push(c);
                } else {
                    vals.push(0.0);
                }
            }
            memo.insert(root, (sliced.dims, sliced.shape, vals));
            return true;
        }
        let Some(node) = self.density.exprs.get(root) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => {
                    let v = lit_to_f64(lit);
                    if !v.is_finite() {
                        return false;
                    }
                    memo.insert(root, (Vec::new(), Vec::new(), vec![v]));
                    true
                }
                Atom::PlateIndex(d) => {
                    let Some(&idx) = self.plate_indices.get(d) else {
                        return false;
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let v = idx as f64;
                    memo.insert(root, (Vec::new(), Vec::new(), vec![v]));
                    true
                }
                Atom::Fill { value } => {
                    let v = lit_to_f64(value);
                    if !v.is_finite() {
                        return false;
                    }
                    let out_dims = filter_sliced_dims(dims, &self.slice_dims, &self.presliced_dims);
                    let mut shape = Vec::with_capacity(out_dims.len());
                    for d in &out_dims {
                        let Some(&sz) = self.dim_sizes.get(d) else {
                            return false;
                        };
                        shape.push(sz);
                    }
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    memo.insert(root, (out_dims, shape, vec![v; len]));
                    true
                }
                Atom::Ref(vid) => {
                    let Some(t) = self.vars.get(vid) else {
                        return false;
                    };
                    let sliced = slice_sym_tensor(t, &self.slice_dims);
                    let mut vals = Vec::with_capacity(sliced.data.len());
                    for e in &sliced.data {
                        if let Some(c) = e.as_const() {
                            if !c.is_finite() {
                                return false;
                            }
                            vals.push(c);
                        } else {
                            // Dynamic leaves are masked to 0.0 on untaken lanes.
                            vals.push(0.0);
                        }
                    }
                    memo.insert(root, (sliced.dims, sliced.shape, vals));
                    true
                }
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                if self.expr_overrides.contains_key(source) {
                    return false;
                }
                let Some(ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    ..
                }) = self.density.exprs.get(*source).map(|n| &n.kind)
                else {
                    return false;
                };
                let Some(src) = self.vars.get(vid) else {
                    return false;
                };
                let empty_dims = BTreeSet::new();
                let empty_vars = BTreeSet::new();
                let Some(idx_t) = self.try_eval_static_index(*index, &empty_dims, &empty_vars)
                else {
                    return false;
                };
                let Ok(gathered) = gather_tensor(src, *dim, *axis, &idx_t) else {
                    return false;
                };
                let sliced = slice_sym_tensor(&gathered, &self.slice_dims);
                let mut vals = Vec::with_capacity(sliced.data.len());
                for e in &sliced.data {
                    if let Some(c) = e.as_const() {
                        if !c.is_finite() {
                            return false;
                        }
                        vals.push(c);
                    } else {
                        vals.push(0.0);
                    }
                }
                memo.insert(root, (sliced.dims, sliced.shape, vals));
                true
            }
            ExprKind::Map { op, args } => {
                if let MapOp::Expand(dim) = *op {
                    if args.len() != 1 || !self.verify_masked_select_branch(args[0], cmp_ids, memo)
                    {
                        return false;
                    }
                    let (src_dims, src_shape, src_vals) = memo[&args[0]].clone();
                    if src_dims.contains(&dim)
                        || self.slice_dims.contains_key(&dim)
                        || self.presliced_dims.contains_key(&dim)
                    {
                        memo.insert(root, (src_dims, src_shape, src_vals));
                        return true;
                    }
                    let Some(&sz) = self.dim_sizes.get(&dim) else {
                        return false;
                    };
                    let mut out_dims = src_dims;
                    out_dims.push(dim);
                    let mut out_shape = src_shape;
                    out_shape.push(sz);
                    let mut out_vals = Vec::with_capacity(src_vals.len() * sz);
                    for v in src_vals {
                        for _ in 0..sz {
                            out_vals.push(v);
                        }
                    }
                    memo.insert(root, (out_dims, out_shape, out_vals));
                    return true;
                }
                if !matches!(
                    op,
                    MapOp::Neg
                        | MapOp::Abs
                        | MapOp::Tanh
                        | MapOp::Sigmoid
                        | MapOp::Softplus
                        | MapOp::Log1pExp
                        | MapOp::Sin
                        | MapOp::Cos
                        | MapOp::Atan
                        | MapOp::TanHalfInv
                        | MapOp::Relu
                        | MapOp::NormalCdf
                        | MapOp::LogAddExp
                        | MapOp::Add
                        | MapOp::Sub
                        | MapOp::Mul
                        | MapOp::Square
                        | MapOp::Log
                        | MapOp::Log1p
                        | MapOp::Sqrt
                        | MapOp::Inv
                        | MapOp::Div
                        | MapOp::Exp
                        | MapOp::Expm1
                        | MapOp::Logit
                        | MapOp::Lgamma
                        | MapOp::Erfcx
                        | MapOp::BesselIve
                ) {
                    return false;
                }
                for &a in args {
                    if !self.verify_masked_select_branch(a, cmp_ids, memo) {
                        return false;
                    }
                }
                let shapes: Vec<(&[DimId], &[usize])> = args
                    .iter()
                    .map(|a| {
                        let (d, s, _) = &memo[a];
                        (d.as_slice(), s.as_slice())
                    })
                    .collect();
                let Ok((out_dims, out_shape)) = broadcast_dims_nary(&shapes) else {
                    return false;
                };
                let total: usize = out_shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(out_shape.is_empty()));
                let mut out_vals = Vec::with_capacity(total);
                let out_strides = row_major_strides(&out_shape);
                let arg_strides: Vec<Vec<usize>> =
                    args.iter().map(|a| row_major_strides(&memo[a].1)).collect();
                let arg_axes: Vec<Vec<usize>> = match args
                    .iter()
                    .map(|a| sym_axis_positions(&memo[a].0, &out_dims))
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(ax) => ax,
                    Err(_) => return false,
                };
                for flat in 0..total {
                    let coords = unflatten_coords(flat, &out_strides, &out_shape);
                    let mut av = [0.0_f64; 2];
                    for (k, &a_id) in args.iter().enumerate() {
                        let mut a_flat = 0_usize;
                        for (ax_idx, &out_ax) in arg_axes[k].iter().enumerate() {
                            a_flat += coords[out_ax] * arg_strides[k][ax_idx];
                        }
                        av[k] = memo[&a_id].2[a_flat];
                    }
                    // On untaken lanes, maskable unsafe ops receive their safe interior point
                    // (or keep a provably safe finite constant).
                    let val = match op {
                        MapOp::Neg => -av[0],
                        MapOp::Abs => av[0].abs(),
                        MapOp::Tanh => av[0].tanh(),
                        MapOp::Sigmoid => numenomics_core::special::sigmoid(av[0]),
                        MapOp::Softplus | MapOp::Log1pExp => {
                            numenomics_core::special::softplus(av[0])
                        }
                        MapOp::Sin => av[0].sin(),
                        MapOp::Cos => av[0].cos(),
                        MapOp::Atan => av[0].atan(),
                        MapOp::TanHalfInv => 2.0 * av[0].atan(),
                        MapOp::Relu => av[0].max(0.0),
                        MapOp::NormalCdf => numenomics_core::special::normal_lcdf(av[0]).exp(),
                        MapOp::LogAddExp => numenomics_core::special::log_add_exp(av[0], av[1]),
                        MapOp::Add => av[0] + av[1],
                        MapOp::Sub => av[0] - av[1],
                        MapOp::Mul => av[0] * av[1],
                        MapOp::Square => {
                            if !(av[0] + av[0]).is_finite() {
                                return false;
                            }
                            av[0] * av[0]
                        }
                        MapOp::Log => {
                            if av[0] > 0.0 && av[0].is_finite() {
                                av[0].ln()
                            } else {
                                0.0 // masked to 1.0 -> ln(1.0) = 0.0
                            }
                        }
                        MapOp::Log1p => {
                            if av[0] > -1.0 && av[0].is_finite() {
                                av[0].ln_1p()
                            } else {
                                0.0 // masked to 0.0 -> ln1p(0.0) = 0.0
                            }
                        }
                        MapOp::Sqrt => {
                            if av[0] > 0.0 && av[0].is_finite() {
                                av[0].sqrt()
                            } else {
                                1.0 // masked to 1.0 -> sqrt(1.0) = 1.0
                            }
                        }
                        MapOp::Inv => {
                            let r = 1.0 / av[0];
                            if av[0] != 0.0 && av[0].is_finite() && r.is_finite() {
                                r
                            } else {
                                1.0 // masked to 1.0 -> 1.0 / 1.0 = 1.0
                            }
                        }
                        MapOp::Div => {
                            // Numerator masked to 0.0 (if dynamic/unsafe), denominator to 1.0.
                            let safe_b = if av[1].abs() >= 1e-150 && av[1].abs() <= 1e150 {
                                av[1]
                            } else {
                                1.0
                            };
                            av[0] / safe_b
                        }
                        MapOp::Exp => {
                            let e = av[0].exp();
                            if e.is_finite() { e } else { 1.0 }
                        }
                        MapOp::Expm1 => {
                            let e = av[0].exp_m1();
                            if e.is_finite() { e } else { 0.0 }
                        }
                        MapOp::Logit => {
                            if av[0] > 0.0 && av[0] < 1.0 {
                                av[0].ln() - (-av[0]).ln_1p()
                            } else {
                                0.0 // masked to 0.5 -> logit(0.5) = 0.0
                            }
                        }
                        MapOp::Lgamma => {
                            if av[0] > 0.0 && av[0].is_finite() {
                                let lg = lgamma(av[0]);
                                if lg.is_finite() { lg } else { 0.0 }
                            } else {
                                0.0 // masked to 1.0 -> lgamma(1.0) = 0.0
                            }
                        }
                        MapOp::Erfcx => {
                            let e = numenomics_core::special::erfcx(av[0]);
                            if e.is_finite() { e } else { 1.0 }
                        }
                        MapOp::BesselIve => {
                            let e = numenomics_core::special::bessel_ive(av[0], av[1]);
                            if e.is_finite() { e } else { 0.0 }
                        }
                        _ => return false,
                    };
                    if !val.is_finite() {
                        return false;
                    }
                    out_vals.push(val);
                }
                memo.insert(root, (out_dims, out_shape, out_vals));
                true
            }
            ExprKind::Reduce { .. }
            | ExprKind::Contract { .. }
            | ExprKind::LinOp(_)
            | ExprKind::Scan { .. }
            | ExprKind::Call { .. } => false,
        }
    }

    /// Masks `tensor` against `cmp(lhs_t, rhs_t)` so untaken lanes carry `safe_const`,
    /// preserving any element that already satisfies `skip_const(c)`.
    #[allow(clippy::too_many_arguments)]
    fn mask_tensor_for_select(
        &mut self,
        tensor: &SymTensor,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        active_on_then: bool,
        safe_const: f64,
        skip_const: impl Fn(f64) -> bool,
    ) -> Result<SymTensor, String> {
        if tensor
            .data
            .iter()
            .all(|e| e.as_const().is_some_and(&skip_const))
        {
            return Ok(tensor.clone());
        }
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(&tensor.dims, &tensor.shape), (cond_dims, cond_shape)])?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut lhs_vec = Vec::with_capacity(total);
        let mut rhs_vec = Vec::with_capacity(total);
        let mut then_vec = Vec::with_capacity(total);
        let mut else_vec = Vec::with_capacity(total);
        let mut mask_positions = Vec::with_capacity(total);
        let mut out_data = Vec::with_capacity(total);
        let safe_e = Expr::c(safe_const);
        for flat in 0..total {
            let elem = index_broadcast(tensor, &out_dims, &out_shape, flat)?;
            if elem.as_const().is_some_and(&skip_const) {
                out_data.push(elem);
            } else {
                mask_positions.push(flat);
                out_data.push(Expr::c(0.0));
                lhs_vec.push(index_broadcast(lhs_t, &out_dims, &out_shape, flat)?);
                rhs_vec.push(index_broadcast(rhs_t, &out_dims, &out_shape, flat)?);
                if active_on_then {
                    then_vec.push(elem);
                    else_vec.push(safe_e.clone());
                } else {
                    then_vec.push(safe_e.clone());
                    else_vec.push(elem);
                }
            }
        }
        if !mask_positions.is_empty() {
            let masked = self
                .builder
                .select_batch(cmp, &lhs_vec, &rhs_vec, &then_vec, &else_vec)?;
            for (pos, e) in mask_positions.into_iter().zip(masked) {
                out_data[pos] = e;
            }
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    /// Lowers a verified select arm expression with branch-boundary leaf masking and
    /// unsafe-operator input masking, memoized by `ExprId` so shared subexpressions
    /// (including `lhs_id`/`rhs_id` from the condition) are computed and masked once.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_masked_select_expr(
        &mut self,
        id: ExprId,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        cmp_ids: Option<(ExprId, ExprId)>,
        active_on_then: bool,
        memo: &mut BTreeMap<ExprId, SymTensor>,
    ) -> Result<SymTensor, String> {
        if let Some(cached) = memo.get(&id) {
            return Ok(cached.clone());
        }
        if let Some((lhs_id, rhs_id)) = cmp_ids {
            if id == lhs_id {
                let masked = self.mask_tensor_for_select(
                    lhs_t,
                    cmp,
                    lhs_t,
                    rhs_t,
                    cond_dims,
                    cond_shape,
                    active_on_then,
                    0.0,
                    f64::is_finite,
                )?;
                memo.insert(id, masked.clone());
                return Ok(masked);
            }
            if id == rhs_id {
                let masked = self.mask_tensor_for_select(
                    rhs_t,
                    cmp,
                    lhs_t,
                    rhs_t,
                    cond_dims,
                    cond_shape,
                    active_on_then,
                    0.0,
                    f64::is_finite,
                )?;
                memo.insert(id, masked.clone());
                return Ok(masked);
            }
        }
        if let Some(pre) = self.expr_overrides.get(&id).cloned() {
            let sliced = slice_sym_tensor(&pre, &self.slice_dims);
            let masked = self.mask_tensor_for_select(
                &sliced,
                cmp,
                lhs_t,
                rhs_t,
                cond_dims,
                cond_shape,
                active_on_then,
                0.0,
                f64::is_finite,
            )?;
            memo.insert(id, masked.clone());
            return Ok(masked);
        }
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?
            .clone();
        let result = match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => SymTensor::scalar(Expr::c(lit_to_f64(lit))),
                Atom::PlateIndex(d) => {
                    let idx = *self
                        .plate_indices
                        .get(d)
                        .ok_or_else(|| format!("unbound plate index {d:?}"))?;
                    #[allow(clippy::cast_precision_loss)]
                    SymTensor::scalar(Expr::c(idx as f64))
                }
                Atom::Fill { value } => {
                    let out_dims = filter_sliced_dims(dims, &self.slice_dims, &self.presliced_dims);
                    let shape: Vec<usize> = out_dims.iter().map(|d| self.dim_sizes[d]).collect();
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = Expr::c(lit_to_f64(value));
                    SymTensor::from_vec(out_dims, shape, vec![c; len])
                }
                Atom::Ref(vid) => {
                    let t = self
                        .vars
                        .get(vid)
                        .ok_or_else(|| format!("unresolved variable reference {vid:?}"))?
                        .clone();
                    let sliced = slice_sym_tensor(&t, &self.slice_dims);
                    self.mask_tensor_for_select(
                        &sliced,
                        cmp,
                        lhs_t,
                        rhs_t,
                        cond_dims,
                        cond_shape,
                        active_on_then,
                        0.0,
                        f64::is_finite,
                    )?
                }
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let gathered = self.lower_gather(*source, *dim, *axis, *index)?;
                let sliced = slice_sym_tensor(&gathered, &self.slice_dims);
                self.mask_tensor_for_select(
                    &sliced,
                    cmp,
                    lhs_t,
                    rhs_t,
                    cond_dims,
                    cond_shape,
                    active_on_then,
                    0.0,
                    f64::is_finite,
                )?
            }
            ExprKind::Map { op, args } => {
                if let MapOp::Expand(dim) = *op {
                    let src = self.lower_masked_select_expr(
                        args[0],
                        cmp,
                        lhs_t,
                        rhs_t,
                        cond_dims,
                        cond_shape,
                        cmp_ids,
                        active_on_then,
                        memo,
                    )?;
                    if src.dims.contains(&dim)
                        || self.slice_dims.contains_key(&dim)
                        || self.presliced_dims.contains_key(&dim)
                    {
                        src
                    } else {
                        let sz = self.dim_sizes[&dim];
                        let mut dims = src.dims.clone();
                        dims.push(dim);
                        let mut shape = src.shape.clone();
                        shape.push(sz);
                        let mut data = Vec::with_capacity(src.data.len() * sz);
                        for e in &src.data {
                            for _ in 0..sz {
                                data.push(e.clone());
                            }
                        }
                        SymTensor::from_vec(dims, shape, data)
                    }
                } else {
                    let mut evaluated = Vec::with_capacity(args.len());
                    for &a in args {
                        evaluated.push(self.lower_masked_select_expr(
                            a,
                            cmp,
                            lhs_t,
                            rhs_t,
                            cond_dims,
                            cond_shape,
                            cmp_ids,
                            active_on_then,
                            memo,
                        )?);
                    }
                    // Mask unsafe op inputs BEFORE applying the op or any domain witnesses.
                    match op {
                        MapOp::Log => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c > 0.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Log1p => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c > -1.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Sqrt => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c > 0.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Inv => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c != 0.0 && c.is_finite() && (1.0 / c).is_finite(),
                            )?;
                        }
                        MapOp::Div => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && c.abs() <= 1e150,
                            )?;
                            evaluated[1] = self.mask_tensor_for_select(
                                &evaluated[1],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c.is_finite() && c.abs() >= 1e-150 && c.abs() <= 1e150,
                            )?;
                        }
                        MapOp::Exp => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && c.exp().is_finite(),
                            )?;
                        }
                        MapOp::Expm1 => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && c.exp_m1().is_finite(),
                            )?;
                        }
                        MapOp::Logit => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.5,
                                |c| c > 0.0 && c < 1.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Lgamma => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c > 0.0 && c.is_finite() && lgamma(c).is_finite(),
                            )?;
                        }
                        MapOp::Erfcx => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && numenomics_core::special::erfcx(c).is_finite(),
                            )?;
                        }
                        _ => {}
                    }
                    let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
                    let total: usize = out_shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(out_shape.is_empty()));
                    let mut out_data = Vec::with_capacity(total);
                    for flat in 0..total {
                        let elems: Vec<Expr> = evaluated
                            .iter()
                            .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                            .collect::<Result<_, _>>()?;
                        let e = match op {
                            MapOp::Neg => -elems[0].clone(),
                            MapOp::Exp => elems[0].clone().exp(),
                            MapOp::Log => {
                                let x = elems[0].clone();
                                if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
                                    x.ln()
                                } else {
                                    x.clone().apply(UnOp::AssertPosFinite) + x.ln()
                                }
                            }
                            MapOp::Log1p => {
                                let x = elems[0].clone();
                                if x.as_const().is_some_and(|c| c > -1.0 && c.is_finite()) {
                                    x.apply(UnOp::Ln1p)
                                } else {
                                    (Expr::c(1.0) + x.clone()).apply(UnOp::AssertPosFinite)
                                        + x.apply(UnOp::Ln1p)
                                }
                            }
                            MapOp::Sqrt => elems[0].clone().sqrt(),
                            MapOp::Abs => elems[0].clone().abs(),
                            MapOp::Tanh => {
                                let x = elems[0].clone();
                                let x_fin = if x.as_const().is_some_and(f64::is_finite) {
                                    x
                                } else {
                                    self.builder.bind(&(assert_finite_expr(x.clone()) + x))?
                                };
                                let two_x = Expr::c(2.0) * x_fin;
                                Expr::c(2.0) * two_x.sigmoid() - Expr::c(1.0)
                            }
                            MapOp::Sigmoid => elems[0].clone().sigmoid(),
                            MapOp::Softplus | MapOp::Log1pExp => elems[0].clone().softplus(),
                            MapOp::Logit => {
                                let x = elems[0].clone();
                                if x.as_const()
                                    .is_some_and(|c| c > 0.0 && c < 1.0 && c.is_finite())
                                {
                                    x.clone().ln() - (-x).apply(UnOp::Ln1p)
                                } else {
                                    x.clone().apply(UnOp::AssertPosFinite)
                                        + (Expr::c(1.0) - x.clone()).apply(UnOp::AssertPosFinite)
                                        + x.clone().ln()
                                        - (-x).apply(UnOp::Ln1p)
                                }
                            }
                            MapOp::Sin => elems[0].clone().apply(UnOp::Sin),
                            MapOp::Cos => elems[0].clone().apply(UnOp::Cos),
                            MapOp::Atan => elems[0].clone().apply(UnOp::Atan),
                            MapOp::TanHalfInv => Expr::c(2.0) * elems[0].clone().apply(UnOp::Atan),
                            MapOp::Square => elems[0].clone().square(),
                            MapOp::Inv => {
                                let x = elems[0].clone();
                                if let Some(c) = x.as_const() {
                                    let r = 1.0 / c;
                                    if c != 0.0 && c.is_finite() && r.is_finite() {
                                        Expr::c(r)
                                    } else {
                                        Expr::c(f64::NAN)
                                    }
                                } else {
                                    let q = self.builder.bind(&x.clone().recip())?;
                                    x.abs().apply(UnOp::AssertPosFinite)
                                        + assert_finite_expr(q.clone())
                                        + q
                                }
                            }
                            MapOp::Relu => elems[0].clone().fmax(Expr::c(0.0)),
                            MapOp::Expm1 => elems[0].clone().apply(UnOp::Expm1),
                            MapOp::Lgamma => {
                                let x = elems[0].clone();
                                x.clone().apply(UnOp::AssertPosFinite) + x.apply(UnOp::Lgamma)
                            }
                            MapOp::NormalCdf => elems[0].clone().normal_lcdf().exp(),
                            MapOp::Erfcx => self.erfcx_expr(&elems[0])?,
                            MapOp::BesselIve => Self::bessel_ive_expr(&elems[0], &elems[1])?,
                            MapOp::Add => elems[0].clone() + elems[1].clone(),
                            MapOp::Sub => elems[0].clone() - elems[1].clone(),
                            MapOp::Mul => elems[0].clone() * elems[1].clone(),
                            MapOp::Div => {
                                let a = elems[0].clone();
                                let b = elems[1].clone();
                                if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
                                    let q = ca / cb;
                                    if ca.is_finite()
                                        && cb != 0.0
                                        && cb.is_finite()
                                        && q.is_finite()
                                    {
                                        Expr::c(q)
                                    } else {
                                        Expr::c(f64::NAN)
                                    }
                                } else {
                                    let q = self.builder.bind(&(a / b.clone()))?;
                                    let guard = if b
                                        .as_const()
                                        .is_some_and(|c| c != 0.0 && c.is_finite())
                                    {
                                        assert_finite_expr(q.clone())
                                    } else {
                                        b.abs().apply(UnOp::AssertPosFinite)
                                            + assert_finite_expr(q.clone())
                                    };
                                    guard + q
                                }
                            }
                            MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                            other => {
                                return Err(format!(
                                    "unexpected MapOp::{other:?} in masked select lowering"
                                ));
                            }
                        };
                        out_data.push(self.builder.bind(&e)?);
                    }
                    SymTensor::from_vec(out_dims, out_shape, out_data)
                }
            }
            _ => {
                return Err("unexpected ExprKind in verified masked select lowering".into());
            }
        };
        memo.insert(id, result.clone());
        Ok(result)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_static_select(
        &mut self,
        cond_t: &SymTensor,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        let (mut any_true, mut any_false, mut any_nan) = (false, false, false);
        for e in &cond_t.data {
            let cv = e.as_const().unwrap_or(0.0);
            if cv.is_nan() {
                any_nan = true;
            } else if cv != 0.0 {
                any_true = true;
            } else {
                any_false = true;
            }
        }
        if !any_nan && (!any_false || !any_true) {
            let (taken_id, untaken_id) = if any_true {
                (then_id, else_id)
            } else {
                (else_id, then_id)
            };
            let taken_t = self.lower_expr(taken_id)?;
            let (untaken_dims, untaken_shape) = self.infer_sliced_dims_shape(untaken_id)?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[
                (&cond_t.dims, &cond_t.shape),
                (&taken_t.dims, &taken_t.shape),
                (&untaken_dims, &untaken_shape),
            ])?;
            return broadcast_sym_tensor(&taken_t, &out_dims, &out_shape);
        }
        if any_nan && cond_t.is_scalar() {
            let (td, ts) = self.infer_sliced_dims_shape(then_id)?;
            let (ed, es) = self.infer_sliced_dims_shape(else_id)?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[(&td, &ts), (&ed, &es)])?;
            let total: usize = out_shape
                .iter()
                .product::<usize>()
                .max(usize::from(out_shape.is_empty()));
            return Ok(SymTensor::from_vec(
                out_dims,
                out_shape,
                vec![Expr::c(f64::NAN); total],
            ));
        }
        self.lower_static_mixed_vector_select(cond_t, then_id, else_id)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_static_mixed_vector_select(
        &mut self,
        cond_t: &SymTensor,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        let (td, ts) = self.infer_sliced_dims_shape(then_id)?;
        let (ed, es) = self.infer_sliced_dims_shape(else_id)?;
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(&cond_t.dims, &cond_t.shape), (&td, &ts), (&ed, &es)])?;
        let cond_pos = sym_axis_positions(&cond_t.dims, &out_dims)?;
        let (rem_axes, rem_dims, rem_shape) = remaining_axes(&out_dims, &out_shape, &cond_pos);
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let rem_total: usize = rem_shape
            .iter()
            .product::<usize>()
            .max(usize::from(rem_shape.is_empty()));
        let mut out_data = vec![Expr::c(0.0); out_total];
        let cond_strides = row_major_strides(&cond_t.shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);

        for (c_flat, ce) in cond_t.data.iter().enumerate() {
            let cv = ce.as_const().unwrap_or(0.0);
            let c_coords = unflatten_coords(c_flat, &cond_strides, &cond_t.shape);
            let base_off: usize = cond_pos
                .iter()
                .zip(&c_coords)
                .map(|(&ax, &coord)| coord * out_strides[ax])
                .sum();
            if cv.is_nan() {
                scatter_lane(
                    &mut out_data,
                    base_off,
                    &rem_axes,
                    &rem_strides,
                    &rem_shape,
                    &out_strides,
                    vec![Expr::c(f64::NAN); rem_total],
                );
                continue;
            }
            let take_then = cv != 0.0;
            push_slice_dims(&mut self.slice_dims, &cond_t.dims, &c_coords);
            let lane_res = self.lower_expr(if take_then { then_id } else { else_id });
            pop_slice_dims(&mut self.slice_dims, &cond_t.dims);
            let lane_t = broadcast_sym_tensor(&lane_res?, &rem_dims, &rem_shape)?;
            scatter_lane(
                &mut out_data,
                base_off,
                &rem_axes,
                &rem_strides,
                &rem_shape,
                &out_strides,
                lane_t.data,
            );
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    /// Hoists domain-safe `Reduce` (`Sum`/`LogSumExp`) sub-expressions that reduce any axis
    /// in `cond_dims` once into the parent builder and binds them in `self.expr_overrides`,
    /// avoiding quadratic `O(N^2)` re-lowering and full-array captures inside vector `select`.
    fn hoist_safe_lane_invariant_reduces(
        &mut self,
        roots: &[ExprId],
        cond_dims: &[DimId],
    ) -> Result<Vec<(ExprId, Option<SymTensor>)>, String> {
        let mut to_hoist = Vec::new();
        let mut seen = BTreeSet::new();
        let mut stack: Vec<ExprId> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) || self.expr_overrides.contains_key(&id) {
                continue;
            }
            let Some(node) = self.density.exprs.get(id) else {
                continue;
            };
            match &node.kind {
                ExprKind::Reduce { op, arg, dims } => {
                    if matches!(op, ReduceOp::Sum | ReduceOp::LogSumExp)
                        && dims.iter().any(|d| cond_dims.contains(d))
                        && expr_is_domain_safe(self.density, id)
                    {
                        to_hoist.push(id);
                    } else if !dims.iter().any(|d| cond_dims.contains(d)) {
                        stack.push(*arg);
                    }
                }
                ExprKind::Map { op, args } => {
                    if matches!(op, MapOp::Select | MapOp::And | MapOp::Or) {
                        if let Some(&first) = args.first() {
                            stack.push(first);
                        }
                    } else {
                        stack.extend(args.iter().copied());
                    }
                }
                ExprKind::Atom { .. }
                | ExprKind::Gather { .. }
                | ExprKind::Contract { .. }
                | ExprKind::LinOp(_)
                | ExprKind::Scan { .. }
                | ExprKind::Call { .. } => {}
            }
        }
        let mut saved = Vec::with_capacity(to_hoist.len());
        for rid in to_hoist {
            let mut t = self.lower_expr(rid)?;
            for e in &mut t.data {
                *e = self.builder.bind(e)?;
            }
            saved.push((rid, self.expr_overrides.insert(rid, t)));
        }
        Ok(saved)
    }

    fn restore_overrides(&mut self, saved: Vec<(ExprId, Option<SymTensor>)>) {
        for (eid, prev) in saved.into_iter().rev() {
            if let Some(old) = prev {
                self.expr_overrides.insert(eid, old);
            } else {
                self.expr_overrides.remove(&eid);
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_dynamic_vector_select_isolated(
        &mut self,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        let (td, ts) = self.infer_sliced_dims_shape(then_id)?;
        let (ed, es) = self.infer_sliced_dims_shape(else_id)?;
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(cond_dims, cond_shape), (&td, &ts), (&ed, &es)])?;
        let cond_pos = sym_axis_positions(cond_dims, &out_dims)?;
        let (rem_axes, rem_dims, rem_shape) = remaining_axes(&out_dims, &out_shape, &cond_pos);
        let cond_total: usize = cond_shape
            .iter()
            .product::<usize>()
            .max(usize::from(cond_shape.is_empty()));
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = vec![Expr::c(0.0); out_total];
        let cond_strides = row_major_strides(cond_shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);

        let all_exprs = [then_id, else_id];
        let hoisted = self.hoist_safe_lane_invariant_reduces(&all_exprs, cond_dims)?;
        let loop_res: Result<(), String> = (|| {
            for c_flat in 0..cond_total {
                let c_coords = unflatten_coords(c_flat, &cond_strides, cond_shape);
                let mut lane_slice: BTreeMap<DimId, Vec<usize>> = BTreeMap::new();
                push_slice_dims(&mut lane_slice, cond_dims, &c_coords);
                let (captured, mut then_ctx, mut else_ctx) =
                    self.isolated_branch_ctxs_for(&all_exprs, &lane_slice);
                let n_cap = captured.len();
                let then_t = Self::lower_expr_or_oob(&mut then_ctx, then_id, n_cap)?;
                let else_t = Self::lower_expr_or_oob(&mut else_ctx, else_id, n_cap)?;
                let then_b_t = broadcast_sym_tensor(&then_t, &rem_dims, &rem_shape)?;
                let else_b_t = broadcast_sym_tensor(&else_t, &rem_dims, &rem_shape)?;
                let then_map = then_ctx.builder.finish_vector_map(&then_b_t.data)?;
                let else_map = else_ctx.builder.finish_vector_map(&else_b_t.data)?;
                let lhs_e = index_broadcast(lhs_t, cond_dims, cond_shape, c_flat)?;
                let rhs_e = index_broadcast(rhs_t, cond_dims, cond_shape, c_flat)?;
                let lane_out = self
                    .builder
                    .cond_branch_maps(cmp, lhs_e, rhs_e, &captured, then_map, else_map)?;
                let base_off: usize = cond_pos
                    .iter()
                    .zip(&c_coords)
                    .map(|(&ax, &coord)| coord * out_strides[ax])
                    .sum();
                scatter_lane(
                    &mut out_data,
                    base_off,
                    &rem_axes,
                    &rem_strides,
                    &rem_shape,
                    &out_strides,
                    lane_out,
                );
            }
            Ok(())
        })();
        self.restore_overrides(hoisted);
        loop_res?;
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    fn lower_log_mix(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err("log_mix expects 3 arguments (p, lp1, lp2)".into());
        }
        let lp1_t = self.lower_expr(args[1])?;
        let lp2_t = self.lower_expr(args[2])?;
        // Saturation-safe path if `p` is a scalar `unit` IntervalLogit(0, 1) variable.
        let unit_u = if let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
        {
            self.unit_u_tensors
                .get(vid)
                .and_then(|t| (t.data.len() == 1).then(|| t.data[0].clone()))
        } else {
            None
        };
        let (ln_p, ln_1mp) = if let Some(u) = unit_u {
            (
                SymTensor::scalar(self.builder.bind(&-(-u.clone()).softplus())?),
                SymTensor::scalar(self.builder.bind(&-u.softplus())?),
            )
        } else {
            let p_t = self.lower_expr(args[0])?;
            let lp_data: Vec<Expr> = p_t
                .data
                .iter()
                .map(|p| self.builder.bind(&p.clone().ln()))
                .collect::<Result<_, _>>()?;
            let l1mp_data: Vec<Expr> = p_t
                .data
                .iter()
                .map(|p| self.builder.bind(&(-p.clone()).apply(UnOp::Ln1p)))
                .collect::<Result<_, _>>()?;
            (
                SymTensor::from_vec(p_t.dims.clone(), p_t.shape.clone(), lp_data),
                SymTensor::from_vec(p_t.dims, p_t.shape, l1mp_data),
            )
        };
        let tensors = [ln_p, ln_1mp, lp1_t, lp2_t];
        let (out_dims, out_shape) = broadcast_shape(&tensors)?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = Vec::with_capacity(total);
        for flat in 0..total {
            let a = index_broadcast(&tensors[0], &out_dims, &out_shape, flat)?
                + index_broadcast(&tensors[2], &out_dims, &out_shape, flat)?;
            let b = index_broadcast(&tensors[1], &out_dims, &out_shape, flat)?
                + index_broadcast(&tensors[3], &out_dims, &out_shape, flat)?;
            out_data.push(self.builder.bind(&a.log_add_exp(b))?);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    fn lower_reduce(
        &mut self,
        op: ReduceOp,
        arg: ExprId,
        reduce_dims: &[DimId],
    ) -> Result<SymTensor, String> {
        let src = self.lower_expr(arg)?;
        if self.has_mi_nonfinite_data
            && src
                .data
                .iter()
                .any(|x| x.as_const().is_some_and(|c| !c.is_finite()))
        {
            return Err(format!(
                "non-finite operand in `{op:?}` reduction from unmasked data"
            ));
        }
        let mut red_remaining: Vec<DimId> = reduce_dims.to_vec();
        let mut kept_axes = Vec::new();
        let mut out_dims = Vec::new();
        let mut out_shape = Vec::new();
        let mut red_count = 1usize;
        for (ax, (&d, &s)) in src.dims.iter().zip(&src.shape).enumerate() {
            if let Some(pos) = red_remaining.iter().position(|&rd| rd == d) {
                red_remaining.remove(pos);
                red_count *= s;
            } else {
                kept_axes.push(ax);
                out_dims.push(d);
                out_shape.push(s);
            }
        }
        if !red_remaining.is_empty() {
            return Err(format!(
                "cannot reduce dims {red_remaining:?} missing from {:?}",
                src.dims
            ));
        }
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut buckets: Vec<Vec<Expr>> = vec![Vec::with_capacity(red_count); out_total];
        let src_strides = row_major_strides(&src.shape);
        let out_strides = row_major_strides(&out_shape);
        for (flat, expr) in src.data.into_iter().enumerate() {
            let mut out_flat = 0usize;
            for (out_ax, &src_ax) in kept_axes.iter().enumerate() {
                let coord = (flat / src_strides[src_ax]) % src.shape[src_ax];
                out_flat += coord * out_strides[out_ax];
            }
            buckets[out_flat].push(expr);
        }
        let mut out_data = Vec::with_capacity(out_total);
        for vals in buckets {
            if vals.is_empty() {
                return Err("cannot reduce empty tensor".into());
            }
            let reduced = match op {
                ReduceOp::Sum => sum_exprs(vals),
                ReduceOp::Mean => {
                    #[allow(clippy::cast_precision_loss)]
                    let n = vals.len() as f64;
                    sum_exprs(vals) * Expr::c(1.0 / n)
                }
                ReduceOp::Prod => vals.into_iter().reduce(|a, b| a * b).expect("non-empty"),
                ReduceOp::LogSumExp => vals
                    .into_iter()
                    .reduce(Expr::log_add_exp)
                    .expect("non-empty"),
                ReduceOp::Max => vals.into_iter().reduce(Expr::fmax).expect("non-empty"),
                ReduceOp::Min => vals.into_iter().reduce(Expr::fmin).expect("non-empty"),
            };
            out_data.push(self.builder.bind(&reduced)?);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    /// Exact `O(log |exp|)` binary exponentiation for any constant integer exponent,
    /// supporting negative bases identically at all integer powers (binding each square
    /// step to avoid DAG blowup).
    fn pow_int(&mut self, base: Expr, exp: i64) -> Result<Expr, String> {
        if exp == 0 {
            return Ok(Expr::c(1.0));
        }
        if exp == 1 {
            return Ok(base);
        }
        if exp == -1 {
            return Ok(base.recip());
        }
        let mut n = exp.unsigned_abs();
        let mut cur = self.builder.bind(&base)?;
        let mut acc: Option<Expr> = None;
        while n > 0 {
            if n & 1 == 1 {
                acc = Some(match acc {
                    None => cur.clone(),
                    Some(prev) => self.builder.bind(&(prev * cur.clone()))?,
                });
            }
            n >>= 1;
            if n > 0 {
                cur = self.builder.bind(&cur.square())?;
            }
        }
        let pos = acc.expect("exp != 0");
        if exp < 0 { Ok(pos.recip()) } else { Ok(pos) }
    }

    fn lower_gather(
        &mut self,
        source: ExprId,
        dim: DimId,
        axis_occ: usize,
        index: ExprId,
    ) -> Result<SymTensor, String> {
        // Borrow `self.vars[vid]` directly when gathering from a variable ref so plate loops
        // `x[i]` stay `O(1)` instead of cloning the whole `N`-element tensor per iteration.
        if !self.expr_overrides.contains_key(&source)
            && let Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) = self.density.exprs.get(source).map(|n| &n.kind)
        {
            let idx_t = self.lower_expr(index)?;
            let src = self
                .vars
                .get(vid)
                .ok_or_else(|| format!("unresolved variable reference {vid:?}"))?;
            return gather_tensor(src, dim, axis_occ, &idx_t);
        }
        // A scalar gather removes one axis. For a 2D transpose with
        // distinct dimensions the remaining vector is already in order.
        // In particular, centering K columns must not transpose X K times.
        if axis_occ == 0
            && !self.has_mi_nonfinite_data
            && self.expr_overrides.is_empty()
            && let Some(ExprKind::Contract { inputs, output }) =
                self.density.exprs.get(source).map(|e| &e.kind)
            && let [(base, labels)] = inputs.as_slice()
            && labels == &[0, 1]
            && output == &[1, 0]
            && let Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) = self.density.exprs.get(*base).map(|e| &e.kind)
            && self
                .vars
                .get(vid)
                .is_some_and(|t| t.dims.len() == 2 && t.dims[0] != t.dims[1])
            && let Some(idx) = self.try_eval_static_index(index, &BTreeSet::new(), &BTreeSet::new())
            && idx.is_scalar()
        {
            return gather_tensor(&self.vars[vid], dim, axis_occ, &idx);
        }
        // Fast path for row-dot Thin-QR (`Q_ast[i]` inside `plate i in N`): compute and cache
        // `stan_scaled_thin_qr` once per design matrix and slice only the `P` entries of row `i`.
        if !self.expr_overrides.contains_key(&source)
            && axis_occ == 0
            && let Some(ExprKind::Call { kernel, args }) =
                self.density.exprs.get(source).map(|n| &n.kind)
            && kernel.0 == THIN_QR_Q_AST_KERNEL
            && args.len() == 1
        {
            let x_expr = args[0];
            let idx_t = self.lower_expr(index)?;
            if idx_t.dims.is_empty()
                && let Some(raw_idx) = idx_t.data[0].as_const()
            {
                let (dims, shape, report) =
                    self.get_or_compute_thin_qr(x_expr, THIN_QR_Q_AST_KERNEL)?;
                if dims.len() == 2 && dims[0] == dim {
                    let n = shape[0];
                    let p = shape[1];
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    if !raw_idx.is_finite()
                        || raw_idx < 0.0
                        || raw_idx.fract() != 0.0
                        || (raw_idx as usize) >= n
                    {
                        return Err(format!(
                            "gather index {raw_idx} out of bounds for `{THIN_QR_Q_AST_KERNEL}` dim size {n}"
                        ));
                    }
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let row = raw_idx as usize;
                    let row_slice: Vec<Expr> = report.q_ast[row * p..(row + 1) * p]
                        .iter()
                        .copied()
                        .map(Expr::c)
                        .collect();
                    return Ok(SymTensor::from_vec(vec![dims[1]], vec![p], row_slice));
                }
            }
        }
        let src = self.lower_expr(source)?;
        let idx_t = self.lower_expr(index)?;
        gather_tensor(&src, dim, axis_occ, &idx_t)
    }

    /// Reuse one matrix-vector product across a full observation plate.
    /// The design may be stored in either order (brms centers by column).
    fn cache_row_product(&mut self, id: ExprId, plate: DimId) -> Result<(), String> {
        let kind = |e| self.density.exprs.get(e).map(|node| &node.kind);
        if let Some(ExprKind::Map {
            op: MapOp::Add | MapOp::Sub | MapOp::Neg,
            args,
        }) = kind(id)
        {
            for &arg in args {
                self.cache_row_product(arg, plate)?;
            }
            return Ok(());
        }
        let Some(ExprKind::Contract { inputs, output }) = kind(id) else {
            return Ok(());
        };
        let [(a, la), (b, lb)] = inputs.as_slice() else {
            return Ok(());
        };
        if !output.is_empty() || la.len() != 1 || la != lb || self.row_products.contains_key(&id) {
            return Ok(());
        }
        let (row, coef) = if matches!(kind(*a), Some(ExprKind::Gather { .. })) {
            (*a, *b)
        } else {
            (*b, *a)
        };
        let Some(ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        }) = kind(row)
        else {
            return Ok(());
        };
        if *dim != plate
            || !matches!(kind(*index), Some(ExprKind::Atom { atom: Atom::PlateIndex(p), .. }) if p==dim)
        {
            return Ok(());
        }
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) = kind(coef)
        else {
            return Ok(());
        };
        let Some(beta) = self.vars.get(vid) else {
            return Ok(());
        };
        let [feature] = beta.dims.as_slice() else {
            return Ok(());
        };
        let (n, p) = (self.dim_sizes[dim], self.dim_sizes[feature]);
        if dim == feature
            || n.saturating_mul(p) < MIN_MATMUL_WORK
            || !self.density.state_vars.iter().any(|v| v.id == *vid)
            || !beta.data.iter().all(|e| matches!(e, Expr::Slot(_)))
        {
            return Ok(());
        }
        let Some(cols) = self.design_columns(*source, *dim, *feature) else {
            return Ok(());
        };
        let values = self.builder.const_mat_mul(n, p, cols, 1, &beta.data)?;
        self.row_products.insert(id, (*dim, values));
        Ok(())
    }

    /// Return a finite, column-major design only for static operands.
    fn design_columns(&self, source: ExprId, obs: DimId, feature: DimId) -> Option<Vec<f64>> {
        let n = self.dim_sizes[&obs];
        let p = self.dim_sizes[&feature];
        let to_columns = |values: &[f64]| {
            let mut columns = vec![0.0; values.len()];
            for (row, entries) in values.chunks_exact(p).enumerate() {
                for (col, &value) in entries.iter().enumerate() {
                    columns[col * n + row] = value;
                }
            }
            columns
        };
        match &self.density.exprs.get(source)?.kind {
            ExprKind::Call { kernel, args }
                if kernel.0 == THIN_QR_Q_AST_KERNEL && args.len() == 1 =>
            {
                let (dims, _, report) = self.thin_qr_cache.get(&args[0])?;
                (dims == &[obs, feature]).then(|| to_columns(&report.q_ast))
            }
            ExprKind::Atom {
                atom: Atom::Ref(var),
                ..
            } => {
                let design = self.vars.get(var)?;
                let by_column = design.dims == [feature, obs];
                if !by_column && design.dims != [obs, feature] {
                    return None;
                }
                let mut columns = vec![0.0; design.data.len()];
                for (idx, elem) in design.data.iter().enumerate() {
                    let offset = if by_column {
                        idx
                    } else {
                        (idx % p) * n + idx / p
                    };
                    columns[offset] = elem.as_const().filter(|v| v.is_finite())?;
                }
                Some(columns)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_contract(
        &mut self,
        inputs: &[(ExprId, Vec<u8>)],
        output_labels: &[u8],
    ) -> Result<SymTensor, String> {
        let mut tensors = Vec::with_capacity(inputs.len());
        for &(eid, _) in inputs {
            let t = self.lower_expr(eid)?;
            if self.has_mi_nonfinite_data
                && t.data
                    .iter()
                    .any(|x| x.as_const().is_some_and(|c| !c.is_finite()))
            {
                return Err("non-finite operand in contraction from unmasked data".to_owned());
            }
            tensors.push(t);
        }

        // Fast zero-arithmetic path for 1-operand 2D transpose (`[0, 1] -> [1, 0]`).
        if inputs.len() == 1
            && inputs[0].1.as_slice() == [0, 1]
            && output_labels == [1, 0]
            && tensors[0].dims.len() == 2
        {
            let t = &tensors[0];
            let (nrows, ncols) = (t.shape[0], t.shape[1]);
            let mut out = Vec::with_capacity(nrows * ncols);
            for col in 0..ncols {
                for row in 0..nrows {
                    out.push(t.data[row * ncols + col].clone());
                }
            }
            return Ok(SymTensor::from_vec(
                vec![t.dims[1], t.dims[0]],
                vec![ncols, nrows],
                out,
            ));
        }

        // Fast BLAS/SIMD path for 2-operand matrix-vector (`[0, 1], [1] -> [0]`)
        // and matrix-matrix (`[0, 1], [1, 2] -> [0, 2]`).
        if inputs.len() == 2 {
            let lhs_t = &tensors[0];
            let rhs_t = &tensors[1];
            let la = &inputs[0].1;
            let lb = &inputs[1].1;
            if la.len() == 2
                && lb.len() == 1
                && output_labels.len() == 1
                && la[1] == lb[0]
                && la[0] == output_labels[0]
            {
                let (nrows, ncols) = (lhs_t.shape[0], lhs_t.shape[1]);
                if nrows * ncols >= MIN_MATMUL_WORK
                    && lhs_t.data.iter().all(|e| e.as_const().is_some())
                {
                    let mut x_cm = vec![0.0; nrows * ncols];
                    for row in 0..nrows {
                        for col in 0..ncols {
                            x_cm[row + nrows * col] =
                                lhs_t.data[row * ncols + col].as_const().unwrap();
                        }
                    }
                    let out = self
                        .builder
                        .const_mat_mul(nrows, ncols, x_cm, 1, &rhs_t.data)?;
                    return Ok(SymTensor::from_vec(vec![lhs_t.dims[0]], vec![nrows], out));
                }
            }
            if la.len() == 2
                && lb.len() == 2
                && output_labels.len() == 2
                && la[1] == lb[0]
                && la[0] == output_labels[0]
                && lb[1] == output_labels[1]
            {
                let (nrows, kdim, ncols) = (lhs_t.shape[0], lhs_t.shape[1], rhs_t.shape[1]);
                if nrows * kdim * ncols >= MIN_MATMUL_WORK {
                    let a_const = lhs_t.data.iter().all(|e| e.as_const().is_some());
                    let b_const = rhs_t.data.iter().all(|e| e.as_const().is_some());
                    let mut b_cm = Vec::with_capacity(kdim * ncols);
                    for col in 0..ncols {
                        for row in 0..kdim {
                            b_cm.push(rhs_t.data[row * ncols + col].clone());
                        }
                    }
                    let col_major_out = if a_const && !b_const {
                        let mut x_cm = vec![0.0; nrows * kdim];
                        for row in 0..nrows {
                            for col in 0..kdim {
                                x_cm[row + nrows * col] =
                                    lhs_t.data[row * kdim + col].as_const().unwrap();
                            }
                        }
                        self.builder
                            .const_mat_mul(nrows, kdim, x_cm, ncols, &b_cm)?
                    } else {
                        let mut a_cm = Vec::with_capacity(nrows * kdim);
                        for col in 0..kdim {
                            for row in 0..nrows {
                                a_cm.push(lhs_t.data[row * kdim + col].clone());
                            }
                        }
                        self.builder.mat_mul(
                            nrows,
                            kdim,
                            ncols,
                            [!a_const, !b_const],
                            &a_cm,
                            &b_cm,
                        )?
                    };
                    // Transpose column-major `nrows x ncols` back to row-major `nrows x ncols`.
                    let mut row_major_out = Vec::with_capacity(nrows * ncols);
                    for row in 0..nrows {
                        for col in 0..ncols {
                            row_major_out.push(col_major_out[row + nrows * col].clone());
                        }
                    }
                    return Ok(SymTensor::from_vec(
                        vec![lhs_t.dims[0], rhs_t.dims[1]],
                        vec![nrows, ncols],
                        row_major_out,
                    ));
                }
            }
        }

        // General Einstein contraction fallback.
        let mut label_dim: BTreeMap<u8, (DimId, usize)> = BTreeMap::new();
        for (t, (_, labels)) in tensors.iter().zip(inputs) {
            if t.dims.len() != labels.len() {
                return Err(format!(
                    "Contract rank mismatch: tensor {:?} vs labels {labels:?}",
                    t.dims
                ));
            }
            for ((&d, &s), &lbl) in t.dims.iter().zip(&t.shape).zip(labels) {
                if let Some(&(_, prev_s)) = label_dim.get(&lbl) {
                    if prev_s != s {
                        return Err(format!(
                            "Contract label {lbl} size mismatch {prev_s} vs {s}"
                        ));
                    }
                } else {
                    label_dim.insert(lbl, (d, s));
                }
            }
        }
        let out_dims: Vec<DimId> = output_labels.iter().map(|l| label_dim[l].0).collect();
        let out_shape: Vec<usize> = output_labels.iter().map(|l| label_dim[l].1).collect();
        let out_set: BTreeSet<u8> = output_labels.iter().copied().collect();
        let sum_labels: Vec<u8> = label_dim
            .keys()
            .copied()
            .filter(|l| !out_set.contains(l))
            .collect();
        let sum_shape: Vec<usize> = sum_labels.iter().map(|l| label_dim[l].1).collect();
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let sum_total: usize = sum_shape
            .iter()
            .product::<usize>()
            .max(usize::from(sum_shape.is_empty()));

        let out_strides = row_major_strides(&out_shape);
        let sum_strides = row_major_strides(&sum_shape);
        let t_strides: Vec<Vec<usize>> = tensors
            .iter()
            .map(|t| row_major_strides(&t.shape))
            .collect();

        let mut coords: BTreeMap<u8, usize> = BTreeMap::new();
        let mut out_data = Vec::with_capacity(out_total);
        for of in 0..out_total {
            for (ax, &lbl) in output_labels.iter().enumerate() {
                coords.insert(lbl, (of / out_strides[ax]) % out_shape[ax]);
            }
            let mut terms = Vec::with_capacity(sum_total);
            for sf in 0..sum_total {
                for (ax, &lbl) in sum_labels.iter().enumerate() {
                    coords.insert(lbl, (sf / sum_strides[ax]) % sum_shape[ax]);
                }
                let mut prod: Option<Expr> = None;
                for ((t, (_, labels)), strides) in tensors.iter().zip(inputs).zip(&t_strides) {
                    let mut idx = 0usize;
                    for (ax, &lbl) in labels.iter().enumerate() {
                        idx += coords[&lbl] * strides[ax];
                    }
                    let val = t.data[idx].clone();
                    prod = Some(match prod {
                        None => val,
                        Some(p) => p * val,
                    });
                }
                if let Some(p) = prod {
                    terms.push(p);
                }
            }
            let acc = self.builder.bind(&sum_exprs(terms))?;
            out_data.push(acc);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    fn lower_linop(&mut self, lo: &LinOp) -> Result<SymTensor, String> {
        match lo {
            LinOp::Diag { dim, diag } => {
                let n = self.dim_sizes[dim];
                let d_t = self.lower_expr(*diag)?;
                let mut mat = vec![Expr::c(0.0); n * n];
                for i in 0..n {
                    mat[i * n + i] = bcast_elem(&d_t, i)?;
                }
                Ok(SymTensor::from_vec(vec![*dim, *dim], vec![n, n], mat))
            }
            LinOp::Dense { matrix, .. } => self.lower_expr(*matrix),
            LinOp::Sum(ops) => {
                let mut iter = ops.iter();
                let first = iter.next().ok_or_else(|| "empty LinOp::Sum".to_owned())?;
                let mut acc = self.lower_linop(first)?;
                for next in iter {
                    let rhs = self.lower_linop(next)?;
                    if acc.shape != rhs.shape {
                        return Err("LinOp::Sum shape mismatch".into());
                    }
                    for (a, b) in acc.data.iter_mut().zip(rhs.data) {
                        *a = self.builder.bind(&(a.clone() + b))?;
                    }
                }
                Ok(acc)
            }
            LinOp::Scale { scalar, op } => {
                let s = self.lower_expr(*scalar)?.as_scalar()?.clone();
                let mut inner = self.lower_linop(op)?;
                for e in &mut inner.data {
                    *e = self.builder.bind(&(s.clone() * e.clone()))?;
                }
                Ok(inner)
            }
            LinOp::Kernel {
                dim,
                kernel,
                inputs,
                params,
            } => self.lower_gp_kernel(*dim, *kernel, *inputs, params),
            LinOp::Kron(a, b) => {
                let ta = self.lower_linop(a)?;
                let tb = self.lower_linop(b)?;
                if ta.shape.len() != 2
                    || ta.shape[0] != ta.shape[1]
                    || tb.shape.len() != 2
                    || tb.shape[0] != tb.shape[1]
                {
                    return Err(format!(
                        "LinOp::Kron requires square 2D operators, got {:?} and {:?}",
                        ta.shape, tb.shape
                    ));
                }
                let n1 = ta.shape[0];
                let n2 = tb.shape[0];
                let n = n1 * n2;
                let mut out = vec![Expr::c(0.0); n * n];
                for i1 in 0..n1 {
                    for i2 in 0..n2 {
                        let row = (i1 * n2 + i2) * n;
                        for j1 in 0..n1 {
                            let a_ij = &ta.data[i1 * n1 + j1];
                            let col_base = j1 * n2;
                            for j2 in 0..n2 {
                                let b_ij = &tb.data[i2 * n2 + j2];
                                out[row + col_base + j2] =
                                    self.builder.bind(&(a_ij.clone() * b_ij.clone()))?;
                            }
                        }
                    }
                }
                let d1 = ta.dims[0];
                let d2 = tb.dims[0];
                Ok(SymTensor::from_vec(vec![d1, d2, d1, d2], vec![n, n], out))
            }
            other => Err(format!(
                "LinOp::{other:?} is not yet supported in CompiledDensity lowering"
            )),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_gp_kernel(
        &mut self,
        dim: DimId,
        kernel: GpKernel,
        inputs: ExprId,
        params: &[ExprId],
    ) -> Result<SymTensor, String> {
        let n = self.dim_sizes[&dim];
        let x_t = self.lower_expr(inputs)?;
        let feat_dim = if x_t.shape.len() == 1 {
            1
        } else if x_t.shape.len() == 2 {
            x_t.shape[1]
        } else {
            return Err(format!("GP inputs rank {} unsupported", x_t.shape.len()));
        };
        let mut p_exprs = Vec::with_capacity(params.len());
        for &p in params {
            p_exprs.push(self.lower_expr(p)?.as_scalar()?.clone());
        }
        let mut mat = vec![Expr::c(0.0); n * n];
        match kernel {
            GpKernel::Rbf => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let inv_2l2 = self
                    .builder
                    .bind(&(Expr::c(-0.5) / p_exprs[1].clone().square()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let sq = squared_dist(&x_t.data, feat_dim, i, j);
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (sq * inv_2l2.clone()).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::Matern32 => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let sqrt3_inv_l = self
                    .builder
                    .bind(&(Expr::c(3.0_f64.sqrt()) / p_exprs[1].clone()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let s = self.builder.bind(&(r * sqrt3_inv_l.clone()))?;
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (Expr::c(1.0) + s.clone()) * (-s).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::Matern52 => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let sqrt5_inv_l = self
                    .builder
                    .bind(&(Expr::c(5.0_f64.sqrt()) / p_exprs[1].clone()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let s = self.builder.bind(&(r * sqrt5_inv_l.clone()))?;
                        let poly =
                            Expr::c(1.0) + s.clone() + Expr::c(1.0 / 3.0) * s.clone().square();
                        let kij = self.builder.bind(&(a2.clone() * poly * (-s).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::OrnsteinUhlenbeck => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let inv_l = self.builder.bind(&p_exprs[1].clone().recip())?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (-r * inv_l.clone()).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::WhiteNoise => {
                let s2 = self.builder.bind(&p_exprs[0].clone().square())?;
                for i in 0..n {
                    mat[i * n + i] = s2.clone();
                }
            }
            GpKernel::Linear => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                for i in 0..n {
                    for j in 0..=i {
                        let dot = sum_exprs(
                            (0..feat_dim)
                                .map(|f| {
                                    x_t.data[i * feat_dim + f].clone()
                                        * x_t.data[j * feat_dim + f].clone()
                                })
                                .collect(),
                        );
                        let kij = self.builder.bind(&(a2.clone() * dot))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::Periodic => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let inv_l2 = self
                    .builder
                    .bind(&(Expr::c(-2.0) / p_exprs[1].clone().square()))?;
                let pi_inv_p = self.builder.bind(&(Expr::c(PI) / p_exprs[2].clone()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let sn = (r * pi_inv_p.clone()).apply(UnOp::Sin);
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (inv_l2.clone() * sn.square()).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
        }
        Ok(SymTensor::from_vec(vec![dim, dim], vec![n, n], mat))
    }

    fn lower_scan(
        &mut self,
        seq_dim: DimId,
        init: ExprId,
        carry_var: VarId,
        body: ExprId,
        output: ScanOutput,
        target_step: Option<usize>,
    ) -> Result<(SymTensor, bool), String> {
        let len = self.dim_sizes[&seq_dim];
        let mut carry = self.lower_expr(init)?;
        // Causal prefix optimization: when `ScanOutput::All` is sliced at `seq_dim = k`,
        // axis 0 is always `seq_dim` so step `k` only depends on steps `0..=k` and must not
        // fault on unused later steps `k + 1..len`.
        let causal_stop = target_step.filter(|&t| t < len);
        let run_len = causal_stop.map_or(len, |t| t + 1);
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let prev_carry = self.vars.get(&carry_var).cloned();
        // Temporarily clear outer gather overrides while `seq_dim` / `carry_var` are rebound so
        // a shared `ExprId` (e.g. `x[i]`) cannot leak the outer plate's scalar override into the
        // scan body.
        let saved_overrides = std::mem::take(&mut self.expr_overrides);
        let mut all_steps = if output == ScanOutput::All && causal_stop.is_none() {
            Vec::with_capacity(len * carry.data.len())
        } else {
            Vec::new()
        };
        let mut loop_res: Result<(), String> = Ok(());
        for t in 0..run_len {
            self.plate_indices.insert(seq_dim, t);
            self.vars.insert(carry_var, carry);
            match self.lower_expr(body) {
                Ok(mut next_carry) => {
                    for e in &mut next_carry.data {
                        // A constant handle is its own bound value.
                        if matches!(e, Expr::Const(_)) {
                            continue;
                        }
                        match self.builder.bind(e) {
                            Ok(bound) => *e = bound,
                            Err(err) => {
                                loop_res = Err(err);
                                break;
                            }
                        }
                    }
                    carry = next_carry;
                    if loop_res.is_err() {
                        break;
                    }
                    if output == ScanOutput::All && causal_stop.is_none() {
                        all_steps.extend_from_slice(&carry.data);
                    }
                }
                Err(err) => {
                    carry = SymTensor::scalar(Expr::c(0.0));
                    loop_res = Err(err);
                    break;
                }
            }
        }
        self.expr_overrides = saved_overrides;
        if let Some(old) = prev_carry {
            self.vars.insert(carry_var, old);
        } else {
            self.vars.remove(&carry_var);
        }
        if let Some(old) = prev_plate {
            self.plate_indices.insert(seq_dim, old);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        loop_res?;
        if causal_stop.is_some() {
            Ok((carry, true))
        } else if output == ScanOutput::All {
            let mut dims = vec![seq_dim];
            dims.extend_from_slice(&carry.dims);
            let mut shape = vec![len];
            shape.extend_from_slice(&carry.shape);
            Ok((SymTensor::from_vec(dims, shape, all_steps), false))
        } else {
            Ok((carry, false))
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_call(&mut self, kernel: &str, args: &[ExprId]) -> Result<SymTensor, String> {
        if kernel == VEC_LIKE_KERNEL {
            if args.len() < 2 {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` expects template vector and at least 1 element"
                ));
            }
            let tmpl = self.lower_expr(args[0])?;
            if tmpl.dims.len() != 1 {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` template must be 1D, got shape {:?}",
                    tmpl.shape
                ));
            }
            let expected_len = tmpl.shape[0];
            if args.len() - 1 != expected_len {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` expected {expected_len} element(s), got {}",
                    args.len() - 1
                ));
            }
            let mut vals = Vec::with_capacity(expected_len);
            for &a in &args[1..] {
                let t = self.lower_expr(a)?;
                vals.push(t.as_scalar()?.clone());
            }
            return Ok(SymTensor::from_vec(tmpl.dims, tmpl.shape, vals));
        }
        if kernel == SCATTER_KERNEL {
            if args.len() != 3 {
                return Err(format!(
                    "`{SCATTER_KERNEL}` expects 3 arguments (base, indices, values), got {}",
                    args.len()
                ));
            }
            let base = self.lower_expr(args[0])?;
            let indices = self.lower_expr(args[1])?;
            let values = self.lower_expr(args[2])?;
            if base.dims.len() != 1 {
                return Err(format!(
                    "`{SCATTER_KERNEL}` base must be 1D, got shape {:?}",
                    base.shape
                ));
            }
            if indices.data.len() != values.data.len() {
                return Err(format!(
                    "`{SCATTER_KERNEL}` indices len {} != values len {}",
                    indices.data.len(),
                    values.data.len()
                ));
            }
            let len = base.shape[0];
            let mut out = base.data;
            for (idx_e, val_e) in indices.data.iter().zip(values.data) {
                let raw = idx_e
                    .as_const()
                    .ok_or_else(|| format!("`{SCATTER_KERNEL}` requires static/data indices"))?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 || (raw as usize) >= len {
                    return Err(format!(
                        "`{SCATTER_KERNEL}` index {raw} out of bounds for len {len}"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let idx = raw as usize;
                out[idx] = val_e;
            }
            return Ok(SymTensor::from_vec(base.dims, base.shape, out));
        }
        if kernel == QR_THIN_Q_KERNEL || kernel == QR_THIN_R_KERNEL {
            if args.len() != 1 {
                return Err(format!(
                    "`{kernel}` expects 1 matrix argument, got {}",
                    args.len()
                ));
            }
            let mat = self.lower_expr(args[0])?;
            if mat.dims.len() != 2 {
                return Err(format!(
                    "`{kernel}` requires a 2D matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|e| {
                    e.as_const()
                        .ok_or_else(|| format!("`{kernel}` requires a Static or Data stage matrix"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (q, r) = qr_thin_row_major(mat.shape[0], mat.shape[1], &raw)
                .map_err(|e| format!("`{kernel}`: {e}"))?;
            if kernel == QR_THIN_Q_KERNEL {
                return Ok(SymTensor::from_vec(
                    mat.dims,
                    mat.shape,
                    q.into_iter().map(Expr::c).collect(),
                ));
            }
            let k_dim = mat.dims[1];
            let k_len = mat.shape[1];
            return Ok(SymTensor::from_vec(
                vec![k_dim, k_dim],
                vec![k_len, k_len],
                r.into_iter().map(Expr::c).collect(),
            ));
        }
        if kernel == THIN_QR_Q_AST_KERNEL
            || kernel == THIN_QR_R_AST_INV_KERNEL
            || kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL
        {
            if args.len() != 1 {
                return Err(format!(
                    "`{kernel}` expects 1 matrix argument, got {}",
                    args.len()
                ));
            }
            let (dims, shape, report) = self.get_or_compute_thin_qr(args[0], kernel)?;
            if kernel == THIN_QR_Q_AST_KERNEL {
                return Ok(SymTensor::from_vec(
                    dims.clone(),
                    shape.clone(),
                    report.q_ast.iter().copied().map(Expr::c).collect(),
                ));
            }
            if kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL {
                return Ok(SymTensor::scalar(Expr::c(report.log_abs_det_inv)));
            }
            let k_dim = dims[1];
            let p = shape[1];
            return Ok(SymTensor::from_vec(
                vec![k_dim, k_dim],
                vec![p, p],
                report.r_ast_inv.iter().copied().map(Expr::c).collect(),
            ));
        }
        if kernel == HELMERT_COLLAPSED_PRIOR_KERNEL {
            if args.len() != 5 && args.len() != 6 {
                return Err(format!(
                    "`{HELMERT_COLLAPSED_PRIOR_KERNEL}` expects 5 or 6 args, got {}",
                    args.len()
                ));
            }
            let mu_eff = self.lower_expr(args[0])?.as_scalar()?.clone();
            let u_zs = self.lower_expr(args[1])?;
            let mu_0 = self.lower_expr(args[2])?.as_scalar()?.clone();
            let tau_0 = self.lower_expr(args[3])?.as_scalar()?.clone();
            let sigma = self.lower_expr(args[4])?.as_scalar()?.clone();
            let non_centered_zs = if args.len() == 6 {
                let flag = self
                    .lower_expr(args[5])?
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| {
                        format!(
                            "`{HELMERT_COLLAPSED_PRIOR_KERNEL}` 6th arg must be a static constant"
                        )
                    })?;
                flag != 0.0
            } else {
                false
            };
            let k = u_zs.data.len();
            if k == 0 {
                // Empty group dimension (`G = 0`): no group vector `u` or mean `m`;
                // `mu_eff == mu ~ N(mu_0, tau_0^2)` identically.
                let v_tot = self.builder.bind(&tau_0.square())?;
                let diff = mu_eff - mu_0;
                let lp_mu = Expr::c(-HALF_LN_2PI)
                    - Expr::c(0.5) * v_tot.clone().ln()
                    - Expr::c(0.5) * diff.square() / v_tot;
                let total = self.builder.bind(&lp_mu)?;
                return Ok(SymTensor::scalar(total));
            }
            #[allow(clippy::cast_precision_loss)]
            let k_f = k as f64;
            let s2 = self.builder.bind(&sigma.clone().square())?;
            let v_tot = self
                .builder
                .bind(&(tau_0.square() + s2.clone() * Expr::c(1.0 / k_f)))?;
            let diff = mu_eff - mu_0;
            let lp_mu = Expr::c(-HALF_LN_2PI)
                - Expr::c(0.5) * v_tot.clone().ln()
                - Expr::c(0.5) * diff.square() / v_tot;
            if k == 1 {
                let total = self.builder.bind(&lp_mu)?;
                return Ok(SymTensor::scalar(total));
            }
            #[allow(clippy::cast_precision_loss)]
            let g_f = (k - 1) as f64;
            let sum_sq = sum_exprs(u_zs.data.into_iter().map(Expr::square).collect());
            let lp_v = if non_centered_zs {
                Expr::c(-g_f * HALF_LN_2PI) - Expr::c(0.5) * sum_sq
            } else {
                Expr::c(-g_f * HALF_LN_2PI) - Expr::c(g_f) * sigma.ln() - Expr::c(0.5) * sum_sq / s2
            };
            let total = self.builder.bind(&(lp_mu + lp_v))?;
            return Ok(SymTensor::scalar(total));
        }
        if kernel == HELMERT_ZERO_MEAN_PRIOR_KERNEL {
            if args.len() != 2 && args.len() != 3 {
                return Err(format!(
                    "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` expects 2 or 3 args, got {}",
                    args.len()
                ));
            }
            let u_zs = self.lower_expr(args[0])?;
            let sigma = self.lower_expr(args[1])?.as_scalar()?.clone();
            let non_centered_zs = if args.len() == 3 {
                let flag = self
                    .lower_expr(args[2])?
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| {
                        format!(
                            "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` 3rd arg must be a static constant"
                        )
                    })?;
                flag != 0.0
            } else {
                false
            };
            let k = u_zs.data.len();
            if k <= 1 {
                let guard = if sigma.as_const().is_some() {
                    Expr::c(0.0)
                } else {
                    sigma.apply(UnOp::AssertPosFinite)
                };
                let total = self.builder.bind(&guard)?;
                return Ok(SymTensor::scalar(total));
            }
            #[allow(clippy::cast_precision_loss)]
            let g_f = (k - 1) as f64;
            let sum_sq = sum_exprs(u_zs.data.into_iter().map(Expr::square).collect());
            let lp_v = if non_centered_zs {
                let guard = if sigma.as_const().is_some() {
                    Expr::c(0.0)
                } else {
                    sigma.apply(UnOp::AssertPosFinite)
                };
                guard + Expr::c(-g_f * HALF_LN_2PI) - Expr::c(0.5) * sum_sq
            } else {
                let s2 = self.builder.bind(&sigma.clone().square())?;
                Expr::c(-g_f * HALF_LN_2PI) - Expr::c(g_f) * sigma.ln() - Expr::c(0.5) * sum_sq / s2
            };
            let total = self.builder.bind(&lp_v)?;
            return Ok(SymTensor::scalar(total));
        }
        if kernel == PARTIAL_CENTER_FWD_KERNEL {
            if args.len() < 4 {
                return Err(format!(
                    "`{PARTIAL_CENTER_FWD_KERNEL}` expects >= 4 args, got {}",
                    args.len()
                ));
            }
            let loc_t = self.lower_expr(args[0])?;
            let scale_t = self.lower_expr(args[1])?;
            let z_t = self.lower_expr(args[2])?;
            let mut alphas = Vec::with_capacity(args.len() - 3);
            for &a in &args[3..] {
                let a_val =
                    self.lower_expr(a)?.as_scalar()?.as_const().ok_or_else(|| {
                        format!("`{PARTIAL_CENTER_FWD_KERNEL}` alpha must be const")
                    })?;
                alphas.push(a_val);
            }
            let g_len = z_t.data.len();
            if alphas.len() != 1 && alphas.len() != g_len {
                return Err(format!(
                    "`{PARTIAL_CENTER_FWD_KERNEL}` alpha len {} != 1 or {g_len}",
                    alphas.len()
                ));
            }
            let mut out = Vec::with_capacity(g_len);
            for g in 0..g_len {
                let mu_g = bcast_elem(&loc_t, g)?;
                let s_g = bcast_elem(&scale_t, g)?;
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                #[allow(clippy::float_cmp)]
                let scaled_z = if alpha_g == 0.0 {
                    z_t.data[g].clone()
                } else if alpha_g == 1.0 {
                    s_g * z_t.data[g].clone()
                } else {
                    (Expr::c(alpha_g) * s_g.ln()).exp() * z_t.data[g].clone()
                };
                let val = self.builder.bind(&(mu_g + scaled_z))?;
                out.push(val);
            }
            return Ok(SymTensor::from_vec(z_t.dims, z_t.shape, out));
        }
        if kernel == PARTIAL_CENTER_PRIOR_KERNEL {
            if args.len() < 3 {
                return Err(format!(
                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` expects >= 3 args, got {}",
                    args.len()
                ));
            }
            let z_t = self.lower_expr(args[0])?;
            let scale_t = self.lower_expr(args[1])?;
            let mut alphas = Vec::with_capacity(args.len() - 2);
            for &a in &args[2..] {
                let a_val = self.lower_expr(a)?.as_scalar()?.as_const().ok_or_else(|| {
                    format!("`{PARTIAL_CENTER_PRIOR_KERNEL}` alpha must be const")
                })?;
                alphas.push(a_val);
            }
            let g_len = z_t.data.len();
            if alphas.len() != 1 && alphas.len() != g_len {
                return Err(format!(
                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` alpha len {} != 1 or {g_len}",
                    alphas.len()
                ));
            }
            let mut terms = Vec::with_capacity(g_len);
            for g in 0..g_len {
                let s_g = bcast_elem(&scale_t, g)?;
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                let one_m_a = 1.0 - alpha_g;
                let z2 = z_t.data[g].clone().square();
                #[allow(clippy::float_cmp)]
                let term = if one_m_a == 0.0 {
                    Expr::c(-HALF_LN_2PI) - Expr::c(0.5) * z2
                } else if one_m_a == 1.0 {
                    Expr::c(-HALF_LN_2PI) - s_g.clone().ln() - Expr::c(0.5) * z2 / s_g.square()
                } else {
                    let ln_s = self.builder.bind(&s_g.ln())?;
                    let inv_var = (Expr::c(-2.0 * one_m_a) * ln_s.clone()).exp();
                    Expr::c(-HALF_LN_2PI) - Expr::c(one_m_a) * ln_s - Expr::c(0.5) * z2 * inv_var
                };
                terms.push(self.builder.bind(&term)?);
            }
            return Ok(SymTensor::scalar(sum_exprs(terms)));
        }
        if kernel == MATRIX_INVERSE_KERNEL {
            if args.len() != 1 {
                return Err(format!(
                    "`{MATRIX_INVERSE_KERNEL}` expects 1 square matrix argument, got {}",
                    args.len()
                ));
            }
            let mat = self.lower_expr(args[0])?;
            if mat.dims.len() != 2 || mat.shape[0] != mat.shape[1] {
                return Err(format!(
                    "`{MATRIX_INVERSE_KERNEL}` requires a 2D square matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|e| {
                    e.as_const().ok_or_else(|| {
                        format!("`{MATRIX_INVERSE_KERNEL}` requires a Static or Data stage matrix")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let inv = matrix_inverse_row_major(mat.shape[0], &raw)
                .map_err(|e| format!("`{MATRIX_INVERSE_KERNEL}`: {e}"))?;
            return Ok(SymTensor::from_vec(
                mat.dims,
                mat.shape,
                inv.into_iter().map(Expr::c).collect(),
            ));
        }
        if let Some(density) = DensityKernel::from_name(kernel) {
            return match density {
                DensityKernel::NormalLpdf => self.lower_normal_lpdf_call(args),
                DensityKernel::MvNormalLpdf => self.lower_mv_normal_lpdf_call(args, false),
                DensityKernel::MvNormalCholLpdf => self.lower_mv_normal_lpdf_call(args, true),
                DensityKernel::MvStudentTLpdf => self.lower_mv_student_t_lpdf_call(args, false),
                DensityKernel::MvStudentTCholLpdf => self.lower_mv_student_t_lpdf_call(args, true),
                DensityKernel::MvNormalMixLpdf => self.lower_mv_normal_mix_lpdf_call(args),
                DensityKernel::MvStudentTMixLpdf => self.lower_mv_student_t_mix_lpdf_call(args),
                DensityKernel::WienerLccdf => self.lower_wiener_lccdf_call(args),
            };
        }
        if let Some(linalg) = LinalgKernel::from_name(kernel) {
            return self.lower_linalg_kernel_call(linalg, args);
        }
        if let Some((stiff, ode_id)) = numenomics_model::parse_user_ode_kernel(kernel) {
            return self.lower_ode_user(kernel, stiff, ode_id, args);
        }
        if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(kernel) {
            return self.lower_algebra_solver_user(kernel, alg_id, args);
        }
        if kernel == ODE_RK45_LOTKA_VOLTERRA {
            return self.lower_ode_rk45_lotka_volterra(args);
        }
        if kernel == ODE_RK45_SIR {
            return self.lower_ode_rk45_sir(args);
        }
        if kernel == ODE_RK45_ONE_COMP_MM {
            return self.lower_ode_rk45_one_comp_mm(args);
        }
        if kernel == ODE_BDF_TWO_POOL {
            return self.lower_ode_bdf_two_pool(args);
        }
        Err(format!(
            "unsupported kernel call `{kernel}` in CompiledDensity lowering"
        ))
    }

    fn lower_normal_lpdf_call(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err(format!(
                "normal_lpdf expects 3 args (x, mu, sigma), got {}",
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let mu_t = self.lower_expr(args[1])?;
        let sd_t = self.lower_expr(args[2])?;
        let mut common_dims: Option<&[DimId]> = None;
        for t in [&x_t, &mu_t, &sd_t] {
            if !t.dims.is_empty() {
                if let Some(prev) = common_dims {
                    if prev != t.dims.as_slice() {
                        return Err(format!(
                            "normal_lpdf argument dims {:?} do not match {:?}",
                            t.dims, prev
                        ));
                    }
                } else {
                    common_dims = Some(&t.dims);
                }
            }
        }
        if x_t.data.is_empty() || mu_t.data.is_empty() || sd_t.data.is_empty() {
            return Err("normal_lpdf arguments must be non-empty".to_owned());
        }
        let n = x_t.data.len().max(mu_t.data.len()).max(sd_t.data.len());
        for (label, len) in [
            ("x", x_t.data.len()),
            ("mu", mu_t.data.len()),
            ("sigma", sd_t.data.len()),
        ] {
            if len != 1 && len != n {
                return Err(format!(
                    "normal_lpdf broadcast mismatch: `{label}` has len {len}, expected 1 or {n}"
                ));
            }
        }
        // Lower `normal_lpdf` branchlessly using the first-class `UnOp::AssertPosFinite`
        // domain witness for ALL scales (whether provably positive or unconstrained).
        //
        // Edge-case parity with `RefInterpreter`:
        // - `AssertPosFinite(sd)` evaluates to `0.0` with exact zero derivative for every
        //   finite `sd > 0` (including subnormals down to `5e-324` up to `f64::MAX`), folds
        //   away for constant `sd > 0`, CSEs for shared dynamic `sd`, is preserved with fixed
        //   `+1.0` weight by `ProgramBuilder::linearize` (including under negation, `L - L`,
        //   and `0.0 * L`), and evaluates to `NaN` for `sd <= 0.0`, `sd == +inf`, or `NaN`.
        // - Unlike `cond_or(sd > 0, raw, -inf)` (whose `-inf` fallback is absorbed by
        //   `log_mix(p, -inf, finite)` into a finite value), `NaN` propagates out of `+`,
        //   `-`, `log_mix`, and `log_sum_exp`, causing `CompiledDensity` (`finite_or_rejected`)
        //   to return `Outcome::OutsideSupport` with zeroed gradient in both `eval_value` and
        //   `eval_value_grad`, matching `RefInterpreter` for every non-positive/non-finite scale.
        let mut terms = Vec::with_capacity(n);
        for i in 0..n {
            let x = if x_t.data.len() == 1 {
                &x_t.data[0]
            } else {
                &x_t.data[i]
            };
            let mu = if mu_t.data.len() == 1 {
                &mu_t.data[0]
            } else {
                &mu_t.data[i]
            };
            let sd = if sd_t.data.len() == 1 {
                &sd_t.data[0]
            } else {
                &sd_t.data[i]
            };
            let z = (x.clone() - mu.clone()) / sd.clone();
            let raw = Expr::c(-HALF_LN_2PI) - sd.clone().ln() - Expr::c(0.5) * z.square();
            if sd_t.data.len() == 1 {
                terms.push(raw);
            } else {
                terms.push(raw + sd.clone().apply(UnOp::AssertPosFinite));
            }
        }
        let mut total = sum_exprs(terms);
        if sd_t.data.len() == 1 {
            total = total + sd_t.data[0].clone().apply(UnOp::AssertPosFinite);
        }
        Ok(SymTensor::scalar(self.builder.bind(&total)?))
    }

    fn lower_wiener_lccdf_call(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 5 {
            return Err(format!(
                "wiener_lccdf expects 5 args (y, alpha, tau, beta, delta), got {}",
                args.len()
            ));
        }
        let y_t = self.lower_expr(args[0])?;
        let alpha_t = self.lower_expr(args[1])?;
        let tau_t = self.lower_expr(args[2])?;
        let beta_t = self.lower_expr(args[3])?;
        let delta_t = self.lower_expr(args[4])?;
        let mut common_dims: Option<&[DimId]> = None;
        for t in [&y_t, &alpha_t, &tau_t, &beta_t, &delta_t] {
            if !t.dims.is_empty() {
                if let Some(prev) = common_dims {
                    if prev != t.dims.as_slice() {
                        return Err(format!(
                            "wiener_lccdf argument dims {:?} do not match {:?}",
                            t.dims, prev
                        ));
                    }
                } else {
                    common_dims = Some(&t.dims);
                }
            }
        }
        if y_t.data.is_empty()
            || alpha_t.data.is_empty()
            || tau_t.data.is_empty()
            || beta_t.data.is_empty()
            || delta_t.data.is_empty()
        {
            return Err("wiener_lccdf arguments must be non-empty".to_owned());
        }
        let n = y_t
            .data
            .len()
            .max(alpha_t.data.len())
            .max(tau_t.data.len())
            .max(beta_t.data.len())
            .max(delta_t.data.len());
        for (label, len) in [
            ("y", y_t.data.len()),
            ("alpha", alpha_t.data.len()),
            ("tau", tau_t.data.len()),
            ("beta", beta_t.data.len()),
            ("delta", delta_t.data.len()),
        ] {
            if len != 1 && len != n {
                return Err(format!(
                    "wiener_lccdf broadcast mismatch: `{label}` has len {len}, expected 1 or {n}"
                ));
            }
        }
        let mut terms = Vec::with_capacity(n);
        for i in 0..n {
            let y = if y_t.data.len() == 1 {
                y_t.data[0].clone()
            } else {
                y_t.data[i].clone()
            };
            let alpha = if alpha_t.data.len() == 1 {
                alpha_t.data[0].clone()
            } else {
                alpha_t.data[i].clone()
            };
            let tau = if tau_t.data.len() == 1 {
                tau_t.data[0].clone()
            } else {
                tau_t.data[i].clone()
            };
            let beta = if beta_t.data.len() == 1 {
                beta_t.data[0].clone()
            } else {
                beta_t.data[i].clone()
            };
            let delta = if delta_t.data.len() == 1 {
                delta_t.data[0].clone()
            } else {
                delta_t.data[i].clone()
            };
            terms.push(self.wiener_lccdf_expr(y, alpha, tau, beta, delta)?);
        }
        let total = sum_exprs(terms);
        Ok(SymTensor::scalar(self.builder.bind(&total)?))
    }

    fn guard_symmetric_covariance(
        &mut self,
        dim: usize,
        mat: &[Expr],
        mut lp: Expr,
    ) -> Result<Expr, String> {
        for row in 0..dim {
            for col in (row + 1)..dim {
                let upper = mat[row * dim + col].clone();
                let lower_ij = mat[col * dim + row].clone();
                if let (Some(u), Some(l)) = (upper.as_const(), lower_ij.as_const()) {
                    if !u.is_finite()
                        || !l.is_finite()
                        || (u - l).abs() > MATRIX_STRUCTURE_TOL * (1.0 + u.abs().max(l.abs()))
                    {
                        return Ok(Expr::c(f64::NEG_INFINITY));
                    }
                    continue;
                }
                lp = self.cond_or(
                    BranchCmp::Lt,
                    upper.clone().abs(),
                    Expr::c(f64::INFINITY),
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
                lp = self.cond_or(
                    BranchCmp::Lt,
                    lower_ij.clone().abs(),
                    Expr::c(f64::INFINITY),
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
                let diff = (upper.clone() - lower_ij.clone()).abs();
                let upper_abs = upper.clone().abs();
                let lower_abs = lower_ij.clone().abs();
                let max_abs = self.cond_or(
                    BranchCmp::Gt,
                    upper_abs.clone(),
                    lower_abs.clone(),
                    upper_abs,
                    lower_abs,
                )?;
                let tol = Expr::c(MATRIX_STRUCTURE_TOL) + Expr::c(MATRIX_STRUCTURE_TOL) * max_abs;
                lp = self.cond_or(BranchCmp::Le, diff, tol, lp, Expr::c(f64::NEG_INFINITY))?;
            }
        }
        Ok(lp)
    }

    fn guard_lower_triangular_chol(
        &mut self,
        dim: usize,
        mat: &[Expr],
        mut lp: Expr,
    ) -> Result<Expr, String> {
        for row in 0..dim {
            let diag = mat[row * dim + row].clone();
            for col in (row + 1)..dim {
                let upper = mat[row * dim + col].clone();
                // Structurally zero upper-triangle entries (e.g. from `chol_corr` / `spd_chol`)
                // satisfy `|0| <= tol` unconditionally without emitting a `CondBranch`.
                if upper.as_const() == Some(0.0) {
                    continue;
                }
                let diag_col = mat[col * dim + col].clone();
                lp = self.cond_or(
                    BranchCmp::Lt,
                    upper.clone().abs(),
                    Expr::c(f64::INFINITY),
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
                let da = diag.clone().abs();
                let db = diag_col.abs();
                let diag_scale = self.cond_or(BranchCmp::Gt, da.clone(), db.clone(), da, db)?;
                let tol =
                    Expr::c(MATRIX_STRUCTURE_TOL) + Expr::c(MATRIX_STRUCTURE_TOL) * diag_scale;
                lp = self.cond_or(
                    BranchCmp::Le,
                    upper.abs(),
                    tol,
                    lp,
                    Expr::c(f64::NEG_INFINITY),
                )?;
            }
        }
        Ok(lp)
    }

    /// Validates and prepares the packed lower-triangular Cholesky factor `L` for `mv_normal`
    /// (`is_chol == false`, symmetric SPD covariance) or `mv_normal_chol` (`is_chol == true`,
    /// lower-triangular positive-diagonal factor).
    ///
    /// Returns `Ok(None)` when a constant matrix statically violates symmetry, lower-triangularity,
    /// finiteness, or positive-definiteness; otherwise returns `Ok(Some((l_packed, all_const)))`.
    fn prepare_mv_normal_chol(
        &mut self,
        dim: usize,
        mat: &[Expr],
        is_chol: bool,
    ) -> Result<Option<(Vec<Expr>, bool)>, String> {
        if is_chol {
            let mut all_c = true;
            let mut const_mat = Vec::with_capacity(dim * dim);
            let mut packed = Vec::with_capacity(dim * (dim + 1) / 2);
            for row in 0..dim {
                for col in 0..dim {
                    if let Some(val) = mat[row * dim + col].as_const() {
                        const_mat.push(val);
                    } else {
                        all_c = false;
                    }
                    if col <= row {
                        packed.push(mat[row * dim + col].clone());
                    }
                }
            }
            if all_c {
                if const_mat.iter().any(|v| !v.is_finite()) {
                    return Ok(None);
                }
                for row in 0..dim {
                    let diag_r = const_mat[row * dim + row];
                    if diag_r <= 0.0 {
                        return Ok(None);
                    }
                    for col in (row + 1)..dim {
                        let upper = const_mat[row * dim + col];
                        let diag_c = const_mat[col * dim + col];
                        let diag_scale = diag_r.abs().max(diag_c.abs());
                        if upper.abs() > MATRIX_STRUCTURE_TOL * (1.0 + diag_scale) {
                            return Ok(None);
                        }
                    }
                }
            }
            Ok(Some((packed, all_c)))
        } else {
            self.cholesky_lower_packed_or_const(dim, mat)
        }
    }

    fn guard_mv_normal_matrix(
        &mut self,
        dim: usize,
        mat: &[Expr],
        is_chol: bool,
        lp: Expr,
    ) -> Result<Expr, String> {
        if is_chol {
            self.guard_lower_triangular_chol(dim, mat, lp)
        } else {
            self.guard_symmetric_covariance(dim, mat, lp)
        }
    }

    fn cholesky_lower_packed_or_const(
        &mut self,
        dim: usize,
        mat: &[Expr],
    ) -> Result<Option<(Vec<Expr>, bool)>, String> {
        let mut lower = Vec::with_capacity(dim * (dim + 1) / 2);
        let mut all_const = true;
        let mut const_mat = Vec::with_capacity(dim * dim);
        for row in 0..dim {
            for col in 0..dim {
                if let Some(val) = mat[row * dim + col].as_const() {
                    const_mat.push(val);
                } else {
                    all_const = false;
                }
                if col <= row {
                    lower.push(mat[row * dim + col].clone());
                }
            }
        }
        if all_const {
            if const_mat.iter().any(|v| !v.is_finite()) {
                return Ok(None);
            }
            for row in 0..dim {
                for col in (row + 1)..dim {
                    let upper = const_mat[row * dim + col];
                    let lower_ij = const_mat[col * dim + row];
                    let scale = 1.0 + upper.abs().max(lower_ij.abs());
                    if (upper - lower_ij).abs() > MATRIX_STRUCTURE_TOL * scale {
                        return Ok(None);
                    }
                }
            }
            let mut chol = const_mat;
            if numenomics_core::simd::cholesky_in_place(&mut chol, dim).is_err() {
                return Ok(None);
            }
            let mut packed = Vec::with_capacity(dim * (dim + 1) / 2);
            for row in 0..dim {
                for col in 0..=row {
                    packed.push(Expr::c(chol[row * dim + col]));
                }
            }
            Ok(Some((packed, true)))
        } else {
            Ok(Some((self.builder.cholesky_op(dim, &lower)?, false)))
        }
    }

    fn lower_mv_normal_lpdf_call(
        &mut self,
        args: &[ExprId],
        is_chol: bool,
    ) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err(format!(
                "mv_normal{}_lpdf expects 3 args (x, mu, mat), got {}",
                if is_chol { "_chol" } else { "" },
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let mu_t = self.lower_expr(args[1])?;
        let mat_t = self.lower_expr(args[2])?;
        let dim = x_t.data.len();
        if dim == 0 || mu_t.data.len() != dim || mat_t.data.len() != dim * dim {
            return Err(format!(
                "mv_normal lpdf shape mismatch: x={dim}, mu={}, mat={}",
                mu_t.data.len(),
                mat_t.data.len()
            ));
        }
        let Some((l_packed, all_const)) = self.prepare_mv_normal_chol(dim, &mat_t.data, is_chol)?
        else {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        };
        let mut lp = self.mv_normal_chol_expr(dim, &x_t.data, &mu_t.data, &l_packed)?;
        if !all_const {
            lp = self.guard_mv_normal_matrix(dim, &mat_t.data, is_chol, lp)?;
        }
        Ok(SymTensor::scalar(self.builder.bind(&lp)?))
    }

    /// Branchless/branch-isolated symmetry witness for a square `dim x dim` matrix:
    /// evaluates to `0.0` when symmetric within `MATRIX_STRUCTURE_TOL` (and finite) and `NaN`
    /// otherwise, so non-symmetric dynamic matrices fail closed in any expression context.
    fn symmetry_nan_witness(&mut self, dim: usize, mat: &[Expr]) -> Result<Expr, String> {
        let mut witness: Option<Expr> = None;
        for row in 0..dim {
            for col in (row + 1)..dim {
                let upper = mat[row * dim + col].clone();
                let lower_ij = mat[col * dim + row].clone();
                if let (Some(u), Some(l)) = (upper.as_const(), lower_ij.as_const()) {
                    if !u.is_finite() || !l.is_finite() {
                        return Ok(Expr::c(f64::NAN));
                    }
                    let scale = 1.0 + u.abs().max(l.abs());
                    if (u - l).abs() > MATRIX_STRUCTURE_TOL * scale {
                        return Ok(Expr::c(f64::NAN));
                    }
                    continue;
                }
                let diff = (upper.clone() - lower_ij.clone()).abs();
                let upper_abs = upper.clone().abs();
                let lower_abs = lower_ij.clone().abs();
                let max_abs = upper_abs.fmax(lower_abs);
                let tol = Expr::c(MATRIX_STRUCTURE_TOL) + Expr::c(MATRIX_STRUCTURE_TOL) * max_abs;
                let pair_ok =
                    self.cond_or(BranchCmp::Le, diff, tol, Expr::c(0.0), Expr::c(f64::NAN))?;
                let finite_guard = assert_finite_expr(upper) + assert_finite_expr(lower_ij);
                let term = self.builder.bind(&(finite_guard + pair_ok))?;
                witness = Some(match witness {
                    Some(prev) => prev + term,
                    None => term,
                });
            }
        }
        Ok(witness.unwrap_or_else(|| Expr::c(0.0)))
    }

    /// Row-major dense matrix product `A (nrows x kdim) * B (kdim x ncols) -> (nrows x ncols)`
    /// lowered directly through `ArrayMap::ConstMatMul` / `ArrayMap::MatMul`.
    fn lower_matmul_row_major(
        &mut self,
        nrows: usize,
        kdim: usize,
        ncols: usize,
        mat_a: &[Expr],
        mat_b: &[Expr],
    ) -> Result<Vec<Expr>, String> {
        let a_const = mat_a.iter().all(|e| e.as_const().is_some());
        let b_const = mat_b.iter().all(|e| e.as_const().is_some());
        if a_const && b_const {
            let mut out = Vec::with_capacity(nrows * ncols);
            for i in 0..nrows {
                for j in 0..ncols {
                    let mut acc = 0.0_f64;
                    for p in 0..kdim {
                        acc += mat_a[i * kdim + p].as_const().unwrap()
                            * mat_b[p * ncols + j].as_const().unwrap();
                    }
                    out.push(Expr::c(acc));
                }
            }
            return Ok(out);
        }
        let mut b_cm = Vec::with_capacity(kdim * ncols);
        for col in 0..ncols {
            for row in 0..kdim {
                b_cm.push(mat_b[row * ncols + col].clone());
            }
        }
        let col_major_out = if a_const && !b_const {
            let mut x_cm = vec![0.0_f64; nrows * kdim];
            for row in 0..nrows {
                for col in 0..kdim {
                    x_cm[row + nrows * col] = mat_a[row * kdim + col].as_const().unwrap();
                }
            }
            self.builder
                .const_mat_mul(nrows, kdim, x_cm, ncols, &b_cm)?
        } else {
            let mut a_cm = Vec::with_capacity(nrows * kdim);
            for col in 0..kdim {
                for row in 0..nrows {
                    a_cm.push(mat_a[row * kdim + col].clone());
                }
            }
            self.builder
                .mat_mul(nrows, kdim, ncols, [!a_const, !b_const], &a_cm, &b_cm)?
        };
        let mut row_major_out = Vec::with_capacity(nrows * ncols);
        for row in 0..nrows {
            for col in 0..ncols {
                row_major_out.push(col_major_out[row + nrows * col].clone());
            }
        }
        Ok(row_major_out)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_linalg_kernel_call(
        &mut self,
        linalg: LinalgKernel,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        let mut lowered = Vec::with_capacity(args.len());
        for &a in args {
            lowered.push(self.lower_expr(a)?);
        }
        let dim_slices: Vec<&[DimId]> = lowered.iter().map(|t| t.dims.as_slice()).collect();
        let out_dims = linalg.infer_dims(&dim_slices)?;
        match linalg {
            LinalgKernel::Cholesky => {
                let a = &lowered[0];
                let n = a.shape[0];
                let Some((l_packed, all_const)) =
                    self.cholesky_lower_packed_or_const(n, &a.data)?
                else {
                    return Ok(SymTensor::from_vec(
                        out_dims,
                        vec![n, n],
                        vec![Expr::c(f64::NAN); n * n],
                    ));
                };
                let sym_guard = if all_const {
                    Expr::c(0.0)
                } else {
                    let g = self.symmetry_nan_witness(n, &a.data)?;
                    if g.as_const().is_some_and(f64::is_nan) {
                        return Ok(SymTensor::from_vec(
                            out_dims,
                            vec![n, n],
                            vec![Expr::c(f64::NAN); n * n],
                        ));
                    }
                    if g.as_const().is_none() {
                        self.builder.bind(&g)?
                    } else {
                        g
                    }
                };
                let has_dynamic_guard = !all_const && sym_guard.as_const().is_none();
                let mut out = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        let entry = match j.cmp(&i) {
                            std::cmp::Ordering::Less | std::cmp::Ordering::Equal => {
                                let v = l_packed[packed_lower_idx(i, j)].clone();
                                if has_dynamic_guard {
                                    self.builder.bind(&(v + sym_guard.clone()))?
                                } else {
                                    v
                                }
                            }
                            std::cmp::Ordering::Greater => {
                                if has_dynamic_guard {
                                    sym_guard.clone()
                                } else {
                                    Expr::c(0.0)
                                }
                            }
                        };
                        out.push(entry);
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![n, n], out))
            }
            LinalgKernel::SolveLower => {
                let l_mat = &lowered[0];
                let rhs = &lowered[1];
                let n = l_mat.shape[0];
                let mut l_packed = Vec::with_capacity(packed_lower_idx(n, 0));
                let mut const_bad = false;
                for i in 0..n {
                    for j in 0..=i {
                        let entry = l_mat.data[i * n + j].clone();
                        if i == j {
                            if let Some(cv) = entry.as_const() {
                                if !(cv != 0.0 && cv.is_finite()) {
                                    const_bad = true;
                                }
                                l_packed.push(entry);
                            } else {
                                // General lower-triangular solve allows negative nonzero diagonals;
                                // `|L_ii| > 0 && finite` rejects zero, NaN, and +/-inf branchlessly.
                                let guarded = self.builder.bind(
                                    &(entry.clone() + entry.abs().apply(UnOp::AssertPosFinite)),
                                )?;
                                l_packed.push(guarded);
                            }
                        } else {
                            l_packed.push(entry);
                        }
                    }
                }
                if const_bad {
                    let out_shape = rhs.shape.clone();
                    let len: usize = out_shape.iter().product();
                    return Ok(SymTensor::from_vec(
                        out_dims,
                        out_shape,
                        vec![Expr::c(f64::NAN); len],
                    ));
                }
                if rhs.shape.len() == 1 {
                    let sol = self.builder.solve_lower(n, &l_packed, &rhs.data)?;
                    Ok(SymTensor::from_vec(out_dims, vec![n], sol))
                } else {
                    let c = rhs.shape[1];
                    let mut rhs_cm = Vec::with_capacity(n * c);
                    for col in 0..c {
                        for row in 0..n {
                            rhs_cm.push(rhs.data[row * c + col].clone());
                        }
                    }
                    let sol_cm = if c == 1 {
                        self.builder.solve_lower(n, &l_packed, &rhs_cm)?
                    } else {
                        self.builder.solve_lower_multi(n, c, &l_packed, &rhs_cm)?
                    };
                    let mut sol_row_major = Vec::with_capacity(n * c);
                    for row in 0..n {
                        for col in 0..c {
                            sol_row_major.push(sol_cm[row + n * col].clone());
                        }
                    }
                    Ok(SymTensor::from_vec(out_dims, vec![n, c], sol_row_major))
                }
            }
            LinalgKernel::LowerSelfTranspose => {
                let l_mat = &lowered[0];
                let n = l_mat.shape[0];
                let mut l_packed = Vec::with_capacity(packed_lower_idx(n, 0));
                for i in 0..n {
                    for j in 0..=i {
                        l_packed.push(l_mat.data[i * n + j].clone());
                    }
                }
                let sym_packed = self.builder.lower_self_transpose(n, &l_packed)?;
                let mut out = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        out.push(sym_packed[packed_lower_idx(i.max(j), i.min(j))].clone());
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![n, n], out))
            }
            LinalgKernel::EigenvaluesSym | LinalgKernel::EigenvectorsSym => {
                let a = &lowered[0];
                let n = a.shape[0];
                let sym_guard = self.symmetry_nan_witness(n, &a.data)?;
                if sym_guard.as_const().is_some_and(f64::is_nan) {
                    let (shape, len) = if linalg == LinalgKernel::EigenvaluesSym {
                        (vec![n], n)
                    } else {
                        (vec![n, n], n * n)
                    };
                    return Ok(SymTensor::from_vec(
                        out_dims,
                        shape,
                        vec![Expr::c(f64::NAN); len],
                    ));
                }
                let mut lower = Vec::with_capacity(packed_lower_idx(n, 0));
                for i in 0..n {
                    for j in 0..=i {
                        lower.push(a.data[i * n + j].clone());
                    }
                }
                let (vals, vecs_cm) = self.builder.eigen_sym(n, &lower)?;
                let has_dynamic_guard = sym_guard.as_const().is_none();
                if linalg == LinalgKernel::EigenvaluesSym {
                    let out = if has_dynamic_guard {
                        vals.into_iter()
                            .map(|v| self.builder.bind(&(v + sym_guard.clone())))
                            .collect::<Result<Vec<_>, _>>()?
                    } else {
                        vals
                    };
                    Ok(SymTensor::from_vec(out_dims, vec![n], out))
                } else {
                    let mut out = Vec::with_capacity(n * n);
                    for i in 0..n {
                        for j in 0..n {
                            let v = vecs_cm[i + n * j].clone();
                            let entry = if has_dynamic_guard {
                                self.builder.bind(&(v + sym_guard.clone()))?
                            } else {
                                v
                            };
                            out.push(entry);
                        }
                    }
                    Ok(SymTensor::from_vec(out_dims, vec![n, n], out))
                }
            }
            LinalgKernel::LogDeterminant => {
                let a = &lowered[0];
                let n = a.shape[0];
                let Some((l_packed, all_const)) =
                    self.cholesky_lower_packed_or_const(n, &a.data)?
                else {
                    return Ok(SymTensor::scalar(Expr::c(f64::NAN)));
                };
                let log_det = Expr::c(2.0)
                    * sum_exprs(
                        (0..n)
                            .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                            .collect(),
                    );
                let res = if all_const {
                    log_det
                } else {
                    let sym_guard = self.symmetry_nan_witness(n, &a.data)?;
                    log_det + sym_guard
                };
                Ok(SymTensor::scalar(self.builder.bind(&res)?))
            }
            LinalgKernel::QuadForm => {
                let a = &lowered[0];
                let b = &lowered[1];
                let n = a.shape[0];
                if b.shape.len() == 1 {
                    let ab = self.lower_matmul_row_major(n, n, 1, &a.data, &b.data)?;
                    let dot = sum_exprs(
                        b.data
                            .iter()
                            .zip(ab)
                            .map(|(bi, abi)| bi.clone() * abi)
                            .collect(),
                    );
                    Ok(SymTensor::scalar(self.builder.bind(&dot)?))
                } else {
                    let c = b.shape[1];
                    let ab = self.lower_matmul_row_major(n, n, c, &a.data, &b.data)?;
                    let mut bt = Vec::with_capacity(c * n);
                    for col in 0..c {
                        for row in 0..n {
                            bt.push(b.data[row * c + col].clone());
                        }
                    }
                    let out = self.lower_matmul_row_major(c, n, c, &bt, &ab)?;
                    Ok(SymTensor::from_vec(out_dims, vec![c, c], out))
                }
            }
            LinalgKernel::Tcrossprod => {
                let a = &lowered[0];
                let (r, c) = (a.shape[0], a.shape[1]);
                let mut at = Vec::with_capacity(c * r);
                for col in 0..c {
                    for row in 0..r {
                        at.push(a.data[row * c + col].clone());
                    }
                }
                let out = self.lower_matmul_row_major(r, c, r, &a.data, &at)?;
                Ok(SymTensor::from_vec(out_dims, vec![r, r], out))
            }
            LinalgKernel::Crossprod => {
                let a = &lowered[0];
                let (r, c) = (a.shape[0], a.shape[1]);
                let mut at = Vec::with_capacity(c * r);
                for col in 0..c {
                    for row in 0..r {
                        at.push(a.data[row * c + col].clone());
                    }
                }
                let out = self.lower_matmul_row_major(c, r, c, &at, &a.data)?;
                Ok(SymTensor::from_vec(out_dims, vec![c, c], out))
            }
            LinalgKernel::DiagPreMultiply => {
                let v = &lowered[0];
                let m = &lowered[1];
                let (r, c) = (m.shape[0], m.shape[1]);
                let mut out = Vec::with_capacity(r * c);
                for i in 0..r {
                    let vi = v.data[i].clone();
                    for j in 0..c {
                        out.push(
                            self.builder
                                .bind(&(vi.clone() * m.data[i * c + j].clone()))?,
                        );
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![r, c], out))
            }
            LinalgKernel::DiagPostMultiply => {
                let m = &lowered[0];
                let v = &lowered[1];
                let (r, c) = (m.shape[0], m.shape[1]);
                let mut out = Vec::with_capacity(r * c);
                for i in 0..r {
                    for j in 0..c {
                        out.push(
                            self.builder
                                .bind(&(m.data[i * c + j].clone() * v.data[j].clone()))?,
                        );
                    }
                }
                Ok(SymTensor::from_vec(out_dims, vec![r, c], out))
            }
            LinalgKernel::Trace => {
                let a = &lowered[0];
                let n = a.shape[0];
                let tr = sum_exprs((0..n).map(|i| a.data[i * n + i].clone()).collect());
                Ok(SymTensor::scalar(self.builder.bind(&tr)?))
            }
            LinalgKernel::Diagonal => {
                let a = &lowered[0];
                let n = a.shape[0];
                let diag: Vec<Expr> = (0..n).map(|i| a.data[i * n + i].clone()).collect();
                Ok(SymTensor::from_vec(out_dims, vec![n], diag))
            }
            LinalgKernel::CumulativeSum => {
                let x = &lowered[0];
                let n = x.shape[0];
                let mut out = Vec::with_capacity(n);
                let mut acc: Option<Expr> = None;
                for xi in &x.data {
                    let next = match acc {
                        Some(prev) => self.builder.bind(&(prev + xi.clone()))?,
                        None => xi.clone(),
                    };
                    acc = Some(next.clone());
                    out.push(next);
                }
                Ok(SymTensor::from_vec(out_dims, vec![n], out))
            }
            LinalgKernel::Variance | LinalgKernel::Sd => {
                let x = &lowered[0];
                let len = x.data.len();
                if len == 0 {
                    return Err(format!("`{}` requires a non-empty tensor", linalg.as_str()));
                }
                #[allow(clippy::cast_precision_loss)]
                let n_f = len as f64;
                let mean = self
                    .builder
                    .bind(&(sum_exprs(x.data.clone()) / Expr::c(n_f)))?;
                let ss = sum_exprs(
                    x.data
                        .iter()
                        .map(|xi| (xi.clone() - mean.clone()).square())
                        .collect(),
                );
                let denom = if len > 1 { n_f - 1.0 } else { 1.0 };
                let var = ss / Expr::c(denom);
                let res = if linalg == LinalgKernel::Sd {
                    var.sqrt()
                } else {
                    var
                };
                Ok(SymTensor::scalar(self.builder.bind(&res)?))
            }
        }
    }

    /// Cancellation-free `ln(x / m)` for Pareto `x >= m > 0`: uses `ln1p((x - m) / m)` when
    /// `x < 2 * m` and `ln(x) - ln(m)` otherwise.
    fn pareto_log_ratio_expr(&mut self, x: &Expr, m: &Expr) -> Result<Expr, String> {
        if let (Some(xv), Some(mv)) = (x.as_const(), m.as_const()) {
            let val = if xv < 2.0 * mv {
                ((xv - mv) / mv).ln_1p()
            } else {
                xv.ln() - mv.ln()
            };
            return Ok(Expr::c(val));
        }
        let near = ((x.clone() - m.clone()) / m.clone()).apply(UnOp::Ln1p);
        let far = x.clone().ln() - m.clone().ln();
        self.cond_or(
            BranchCmp::Lt,
            x.clone(),
            Expr::c(2.0) * m.clone(),
            near,
            far,
        )
    }

    /// Cancellation-free multivariate Student-t log normalizing constant
    /// `ln Gamma((nu + d)/2) - ln Gamma(nu/2) - (d/2) * ln(nu * pi)` for `nu > 0, d >= 1`.
    fn mv_student_t_log_norm_const_expr(&mut self, nu: &Expr, dim: usize) -> Result<Expr, String> {
        #[allow(clippy::cast_precision_loss)]
        let d_f = dim as f64;
        let base = Expr::c(-0.5 * d_f * (2.0 * PI).ln());
        let m = dim / 2;
        if dim.is_multiple_of(2) {
            if m <= 1 {
                return Ok(base);
            }
            let terms: Vec<Expr> = (1..m)
                .map(|k| {
                    #[allow(clippy::cast_precision_loss)]
                    let num = (2 * k) as f64;
                    (Expr::c(num) / nu.clone()).apply(UnOp::Ln1p)
                })
                .collect();
            return Ok(base + sum_exprs(terms));
        }
        let stirling_r1 = |nu_e: &Expr| -> Expr {
            let t = Expr::c(2.0) / nu_e.clone();
            let t2 = t.clone().square();
            t * (Expr::c(-0.125)
                + t2.clone()
                    * (Expr::c(1.0 / 192.0)
                        + t2.clone() * (Expr::c(-1.0 / 640.0) + t2 * Expr::c(17.0 / 14336.0))))
        };
        let direct_r1 = |nu_e: &Expr| -> Expr {
            let half_nu = Expr::c(0.5) * nu_e.clone();
            (half_nu.clone() + Expr::c(0.5)).apply(UnOp::Lgamma)
                - half_nu.clone().apply(UnOp::Lgamma)
                - Expr::c(0.5) * half_nu.ln()
        };
        let r1 = if let Some(nu_c) = nu.as_const() {
            if nu_c >= 100.0 {
                stirling_r1(nu)
            } else {
                direct_r1(nu)
            }
        } else {
            self.cond_or(
                BranchCmp::Ge,
                nu.clone(),
                Expr::c(100.0),
                stirling_r1(nu),
                direct_r1(nu),
            )?
        };
        let mut terms = Vec::with_capacity(m + 1);
        terms.push(r1);
        for k in 0..m {
            #[allow(clippy::cast_precision_loss)]
            let num = (2 * k + 1) as f64;
            terms.push((Expr::c(num) / nu.clone()).apply(UnOp::Ln1p));
        }
        Ok(base + sum_exprs(terms))
    }

    /// Overflow-free `ln(1 + ||w||_2^2 / nu)` for `nu > 0` by scaling `w` by `max_i |w_i|`.
    fn mv_student_t_log1p_quad_div_expr(
        &mut self,
        whitened: &[Expr],
        nu: &Expr,
    ) -> Result<Expr, String> {
        if whitened.len() == 1 {
            return Ok(Self::lower_log1p_sq_div(whitened[0].clone(), nu.clone()));
        }
        let mut max_abs = whitened[0].clone().abs();
        for w in &whitened[1..] {
            max_abs = max_abs.fmax(w.clone().abs());
        }
        let max_abs = self.builder.bind(&max_abs)?;
        let direct = (sum_exprs(whitened.iter().map(|w| w.clone().square()).collect())
            / nu.clone())
        .apply(UnOp::Ln1p);
        if max_abs.as_const().is_some_and(|m| m <= 1e100)
            && nu.as_const().is_some_and(|v| v >= 1e-100)
        {
            return Ok(direct);
        }
        let m_pos = self.cond_or(
            BranchCmp::Gt,
            max_abs.clone(),
            Expr::c(0.0),
            max_abs.clone(),
            Expr::c(1.0),
        )?;
        let scaled_sq = self.builder.bind(&sum_exprs(
            whitened
                .iter()
                .map(|w| (w.clone() / m_pos.clone()).square())
                .collect(),
        ))?;
        let t = self.builder.bind(&(nu.clone().sqrt() / m_pos.clone()))?;
        let t_large = (scaled_sq.clone() / t.clone().square()).apply(UnOp::Ln1p);
        let t_small = Expr::c(2.0) * m_pos.ln() + scaled_sq.clone().ln() - nu.clone().ln()
            + (t.clone().square() / scaled_sq).apply(UnOp::Ln1p);
        let scaled_pos = self.cond_or(BranchCmp::Gt, t, Expr::c(1e-50), t_large, t_small)?;
        let scaled = self.cond_or(
            BranchCmp::Gt,
            max_abs.clone(),
            Expr::c(0.0),
            scaled_pos,
            Expr::c(0.0),
        )?;
        let when_m_small = self.cond_or(
            BranchCmp::Ge,
            nu.clone(),
            Expr::c(1e-100),
            direct,
            scaled.clone(),
        )?;
        self.cond_or(BranchCmp::Le, max_abs, Expr::c(1e100), when_m_small, scaled)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_mv_student_t_expr(
        &mut self,
        x_data: &[Expr],
        nu: Expr,
        mu_data: &[Expr],
        mat_data: &[Expr],
        is_chol: bool,
    ) -> Result<Expr, String> {
        let dim = x_data.len();
        if dim == 0 || (mu_data.len() != dim && mu_data.len() != 1) || mat_data.len() != dim * dim {
            return Err(format!(
                "mv_student_t{} shape mismatch: x={dim}, mu={}, mat={}",
                if is_chol { "_chol" } else { "" },
                mu_data.len(),
                mat_data.len()
            ));
        }
        if nu.as_const().is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Ok(Expr::c(f64::NEG_INFINITY));
        }
        let (l_packed, all_const) = if is_chol {
            let mut packed = Vec::with_capacity(packed_lower_idx(dim, 0));
            let mut all_c = true;
            let mut const_mat = Vec::with_capacity(dim * dim);
            for row in 0..dim {
                for col in 0..dim {
                    if let Some(val) = mat_data[row * dim + col].as_const() {
                        const_mat.push(val);
                    } else {
                        all_c = false;
                    }
                    if col <= row {
                        let entry = mat_data[row * dim + col].clone();
                        if row == col && entry.as_const().is_none() {
                            // Guard L_ii > 0 ahead of `solve_lower` so singular L_ii == 0 never divides by zero.
                            let safe_d = self
                                .builder
                                .bind(&(entry.clone() + entry.apply(UnOp::AssertPosFinite)))?;
                            packed.push(safe_d);
                        } else {
                            packed.push(entry);
                        }
                    }
                }
            }
            if all_c {
                if const_mat.iter().any(|v| !v.is_finite()) {
                    return Ok(Expr::c(f64::NEG_INFINITY));
                }
                for row in 0..dim {
                    let diag_r = const_mat[row * dim + row];
                    if diag_r <= 0.0 {
                        return Ok(Expr::c(f64::NEG_INFINITY));
                    }
                    for col in (row + 1)..dim {
                        let upper = const_mat[row * dim + col];
                        let diag_c = const_mat[col * dim + col];
                        let diag_scale = diag_r.abs().max(diag_c.abs());
                        if upper.abs() > MATRIX_STRUCTURE_TOL * (1.0 + diag_scale) {
                            return Ok(Expr::c(f64::NEG_INFINITY));
                        }
                    }
                }
            }
            (packed, all_c)
        } else {
            let Some(res) = self.cholesky_lower_packed_or_const(dim, mat_data)? else {
                return Ok(Expr::c(f64::NEG_INFINITY));
            };
            res
        };
        let mut diag_witnesses = WitnessAccum::default();
        for i in 0..dim {
            let diag = &l_packed[packed_lower_idx(i, i)];
            diag_witnesses.push(self.witness_pos_finite(diag)?);
        }
        if diag_witnesses.outside {
            return Ok(Expr::c(f64::NEG_INFINITY));
        }
        let diff: Vec<Expr> = (0..dim)
            .map(|i| {
                let mu_i = if mu_data.len() == 1 {
                    &mu_data[0]
                } else {
                    &mu_data[i]
                };
                x_data[i].clone() - mu_i.clone()
            })
            .collect();
        let whitened = self.builder.solve_lower(dim, &l_packed, &diff)?;
        let log_det = sum_exprs(
            (0..dim)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        );
        #[allow(clippy::cast_precision_loss)]
        let d_f = dim as f64;
        let safe_nu = if nu.as_const().is_some() {
            nu.clone()
        } else {
            self.cond_or(
                BranchCmp::Gt,
                nu.clone(),
                Expr::c(0.0),
                nu.clone(),
                Expr::c(1.0),
            )?
        };
        let half_nu_p_d = Expr::c(0.5) * (safe_nu.clone() + Expr::c(d_f));
        let log_norm = self.mv_student_t_log_norm_const_expr(&safe_nu, dim)?;
        let log1p_term = self.mv_student_t_log1p_quad_div_expr(&whitened, &safe_nu)?;
        let mut lp = log_norm - log_det - half_nu_p_d * log1p_term;
        lp = self.cond_or(
            BranchCmp::Gt,
            nu.clone(),
            Expr::c(0.0),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        lp = self.cond_or(
            BranchCmp::Lt,
            nu,
            Expr::c(f64::INFINITY),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        if !all_const {
            lp = if is_chol {
                self.guard_lower_triangular_chol(dim, mat_data, lp)?
            } else {
                self.guard_symmetric_covariance(dim, mat_data, lp)?
            };
        }
        lp = diag_witnesses.apply(lp);
        self.builder.bind(&lp)
    }

    fn lower_mv_student_t_lpdf_call(
        &mut self,
        args: &[ExprId],
        is_chol: bool,
    ) -> Result<SymTensor, String> {
        if args.len() != 4 {
            return Err(format!(
                "mv_student_t{}_lpdf expects 4 args, got {}",
                if is_chol { "_chol" } else { "" },
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let nu = self.lower_expr(args[1])?.as_scalar()?.clone();
        let mu_t = self.lower_expr(args[2])?;
        let mat_t = self.lower_expr(args[3])?;
        let lp = self.lower_mv_student_t_expr(&x_t.data, nu, &mu_t.data, &mat_t.data, is_chol)?;
        Ok(SymTensor::scalar(lp))
    }

    fn lower_mv_normal_mix_lpdf_call(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 4 {
            return Err(format!(
                "mv_normal_mix_lpdf expects 4 args (x, log_w, mu, Sigma), got {}",
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let lw_t = self.lower_expr(args[1])?;
        let mu_t = self.lower_expr(args[2])?;
        let cov_t = self.lower_expr(args[3])?;
        let dim = x_t.data.len();
        let n_comp = lw_t.data.len();
        if dim == 0
            || n_comp == 0
            || mu_t.data.len() != n_comp * dim
            || cov_t.data.len() != dim * dim
        {
            return Err(format!(
                "mv_normal_mix_lpdf shape mismatch: x={dim}, log_w={n_comp}, mu={}, Sigma={}",
                mu_t.data.len(),
                cov_t.data.len()
            ));
        }
        let Some((l_packed, all_const)) = self.cholesky_lower_packed_or_const(dim, &cov_t.data)?
        else {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        };
        let mut lps = Vec::with_capacity(n_comp);
        for comp in 0..n_comp {
            let comp_lp = self.mv_normal_chol_expr(
                dim,
                &x_t.data,
                &mu_t.data[comp * dim..(comp + 1) * dim],
                &l_packed,
            )?;
            lps.push(self.builder.bind(&(lw_t.data[comp].clone() + comp_lp))?);
        }
        let lse = self.builder.log_sum_exp_rows(1, n_comp, false, &lps)?;
        let mut lp = lse.into_iter().next().unwrap();
        if !all_const {
            lp = self.guard_symmetric_covariance(dim, &cov_t.data, lp)?;
        }
        Ok(SymTensor::scalar(lp))
    }

    fn lower_mv_student_t_mix_lpdf_call(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 5 {
            return Err(format!(
                "mv_student_t_mix_lpdf expects 5 args (x, log_w, nu, mu, Sigma), got {}",
                args.len()
            ));
        }
        let x_t = self.lower_expr(args[0])?;
        let lw_t = self.lower_expr(args[1])?;
        let nu = self.lower_expr(args[2])?.as_scalar()?.clone();
        let mu_t = self.lower_expr(args[3])?;
        let cov_t = self.lower_expr(args[4])?;
        let dim = x_t.data.len();
        let n_comp = lw_t.data.len();
        if dim == 0
            || n_comp == 0
            || mu_t.data.len() != n_comp * dim
            || cov_t.data.len() != dim * dim
        {
            return Err(format!(
                "mv_student_t_mix_lpdf shape mismatch: x={dim}, log_w={n_comp}, mu={}, Sigma={}",
                mu_t.data.len(),
                cov_t.data.len()
            ));
        }
        if nu.as_const().is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        }
        let Some((l_packed, all_const)) = self.cholesky_lower_packed_or_const(dim, &cov_t.data)?
        else {
            return Ok(SymTensor::scalar(Expr::c(f64::NEG_INFINITY)));
        };
        let log_det = self.builder.bind(&sum_exprs(
            (0..dim)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        ))?;
        #[allow(clippy::cast_precision_loss)]
        let d_f = dim as f64;
        let safe_nu = if nu.as_const().is_some() {
            nu.clone()
        } else {
            self.cond_or(
                BranchCmp::Gt,
                nu.clone(),
                Expr::c(0.0),
                nu.clone(),
                Expr::c(1.0),
            )?
        };
        let half_nu_p_d = self
            .builder
            .bind(&(Expr::c(0.5) * (safe_nu.clone() + Expr::c(d_f))))?;
        let log_norm = self.mv_student_t_log_norm_const_expr(&safe_nu, dim)?;
        let const_part = self.builder.bind(&(log_norm - log_det))?;
        let mut lps = Vec::with_capacity(n_comp);
        for comp in 0..n_comp {
            let mu_c = &mu_t.data[comp * dim..(comp + 1) * dim];
            let diff: Vec<Expr> = x_t
                .data
                .iter()
                .zip(mu_c)
                .map(|(xi, mi)| xi.clone() - mi.clone())
                .collect();
            let whitened = self.builder.solve_lower(dim, &l_packed, &diff)?;
            let log1p_term = self.mv_student_t_log1p_quad_div_expr(&whitened, &safe_nu)?;
            let comp_lp = const_part.clone() - half_nu_p_d.clone() * log1p_term;
            lps.push(self.builder.bind(&(lw_t.data[comp].clone() + comp_lp))?);
        }
        let lse = self.builder.log_sum_exp_rows(1, n_comp, false, &lps)?;
        let mut lp = lse.into_iter().next().unwrap();
        lp = self.cond_or(
            BranchCmp::Gt,
            nu.clone(),
            Expr::c(0.0),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        lp = self.cond_or(
            BranchCmp::Lt,
            nu,
            Expr::c(f64::INFINITY),
            lp,
            Expr::c(f64::NEG_INFINITY),
        )?;
        if !all_const {
            lp = self.guard_symmetric_covariance(dim, &cov_t.data, lp)?;
        }
        Ok(SymTensor::scalar(lp))
    }

    fn parse_ode_time_grid_and_tolerances(
        &mut self,
        kernel: &str,
        init_time_t: &SymTensor,
        grid_times_t: &SymTensor,
        tol_args: Option<&[ExprId]>,
    ) -> Result<(f64, Vec<f64>, f64, f64, usize), String> {
        let t0 = init_time_t
            .as_scalar()?
            .as_const()
            .ok_or_else(|| "ODE t0 must be constant".to_owned())?;
        if !t0.is_finite() {
            return Err(format!("{kernel} t0 must be finite, got {t0}"));
        }
        let mut ts = Vec::with_capacity(grid_times_t.data.len());
        let mut prev_t = t0;
        for (i, e) in grid_times_t.data.iter().enumerate() {
            let t = e
                .as_const()
                .ok_or_else(|| "ODE time grid ts must be constant".to_owned())?;
            let valid_order = if i == 0 { t > prev_t } else { t >= prev_t };
            if !(t.is_finite() && valid_order) {
                return Err(format!(
                    "{kernel} ts[{i}]={t} must be finite and {} {prev_t}",
                    if i == 0 {
                        "strictly greater than"
                    } else {
                        "greater than or equal to"
                    }
                ));
            }
            prev_t = t;
            ts.push(t);
        }
        if ts.is_empty() {
            return Err(format!("{kernel} time grid ts must be non-empty"));
        }
        let (rtol, atol, max_steps) = if let Some(tols) = tol_args {
            let rtol = self
                .lower_expr(tols[0])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} rtol must be constant"))?;
            let atol = self
                .lower_expr(tols[1])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} atol must be constant"))?;
            let max_steps_f = self
                .lower_expr(tols[2])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} max_steps must be constant"))?;
            if !rtol.is_finite() || rtol <= 0.0 {
                return Err(format!("{kernel} rtol must be finite and > 0, got {rtol}"));
            }
            if !atol.is_finite() || atol <= 0.0 {
                return Err(format!("{kernel} atol must be finite and > 0, got {atol}"));
            }
            let max_safe = f64::from(u32::MAX);
            if !max_steps_f.is_finite()
                || max_steps_f < 1.0
                || max_steps_f.fract() != 0.0
                || max_steps_f > max_safe
            {
                return Err(format!(
                    "{kernel} max_steps must be a positive integer >= 1, got {max_steps_f}"
                ));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let max_steps = max_steps_f as usize;
            (rtol, atol, max_steps)
        } else if kernel.starts_with("ode_bdf") {
            (
                ODE_BDF_DEFAULT_RTOL,
                ODE_BDF_DEFAULT_ATOL,
                ODE_BDF_DEFAULT_MAX_STEPS,
            )
        } else {
            // Explicit canonical default contract shared with `numenomics-ref`.
            (
                ODE_RK45_DEFAULT_RTOL,
                ODE_RK45_DEFAULT_ATOL,
                ODE_RK45_DEFAULT_MAX_STEPS,
            )
        };
        Ok((t0, ts, rtol, atol, max_steps))
    }

    fn parse_algebra_tolerances(
        &mut self,
        kernel: &str,
        tol_args: Option<&[ExprId]>,
    ) -> Result<(f64, f64, usize), String> {
        if let Some(tols) = tol_args {
            let rel_tol = self
                .lower_expr(tols[0])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} rel_tol must be constant"))?;
            let f_tol = self
                .lower_expr(tols[1])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} f_tol must be constant"))?;
            let max_steps_f = self
                .lower_expr(tols[2])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} max_steps must be constant"))?;
            if !rel_tol.is_finite() || rel_tol <= 0.0 {
                return Err(format!(
                    "{kernel} rel_tol must be finite and > 0, got {rel_tol}"
                ));
            }
            if !f_tol.is_finite() || f_tol <= 0.0 {
                return Err(format!(
                    "{kernel} f_tol must be finite and > 0, got {f_tol}"
                ));
            }
            let max_safe = f64::from(u32::MAX);
            if !max_steps_f.is_finite()
                || max_steps_f < 1.0
                || max_steps_f.fract() != 0.0
                || max_steps_f > max_safe
            {
                return Err(format!(
                    "{kernel} max_steps must be a positive integer >= 1, got {max_steps_f}"
                ));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Ok((rel_tol, f_tol, max_steps_f as usize))
        } else {
            Ok((
                ALGEBRA_SOLVER_DEFAULT_REL_TOL,
                ALGEBRA_SOLVER_DEFAULT_F_TOL,
                ALGEBRA_SOLVER_DEFAULT_MAX_STEPS,
            ))
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_ode_user(
        &mut self,
        kernel: &str,
        stiff: bool,
        ode_id: u32,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        if args.len() != 3 && args.len() != 6 {
            return Err(format!(
                "user ODE kernel `{kernel}` expects 3 or 6 args (y0, t0, ts[, rtol, atol, max_steps]), got {}",
                args.len()
            ));
        }
        let y0_t = self.lower_expr(args[0])?;
        let init_time_t = self.lower_expr(args[1])?;
        let grid_times_t = self.lower_expr(args[2])?;
        if y0_t.dims.len() != 1 || grid_times_t.dims.len() != 1 {
            return Err(format!(
                "user ODE kernel `{kernel}` expects 1D y0 and ts tensors, got {:?} and {:?}",
                y0_t.shape, grid_times_t.shape
            ));
        }
        let n_states = y0_t.data.len();
        if n_states == 0 {
            return Err(format!(
                "user ODE kernel `{kernel}` state vector y0 must be non-empty"
            ));
        }
        let ode_def = self
            .model
            .user_ode(ode_id)
            .cloned()
            .ok_or_else(|| format!("missing UserOdeDef id {ode_id} for `{kernel}`"))?;
        if ode_def.stiff != stiff {
            return Err(format!(
                "user ODE kernel `{kernel}` stiffness mismatch against UserOdeDef {ode_id}"
            ));
        }
        let state_dim = y0_t.dims[0];
        let time_dim = grid_times_t.dims[0];
        if state_dim != ode_def.state_dim {
            return Err(format!(
                "user ODE kernel `{kernel}` y0 dim {:?} does not match RHS state dim {:?}",
                state_dim, ode_def.state_dim
            ));
        }
        let tol_args = (args.len() == 6).then(|| &args[3..6]);
        let (t0, ts, rtol, atol, max_steps) =
            self.parse_ode_time_grid_and_tolerances(kernel, &init_time_t, &grid_times_t, tol_args)?;
        let n_times = ts.len();

        // Collect external variables and static-gather overrides referenced by `ode_def.rhs`
        // while shadowing the ODE-local time and state bindings.
        let mut shadowed_dims = BTreeSet::new();
        let mut shadowed_vars = BTreeSet::from([ode_def.time_var, ode_def.state_var]);
        let mut visited_exprs = BTreeSet::new();
        let mut scope_vars = BTreeSet::new();
        let mut raw_overrides = BTreeMap::new();
        self.collect_branch_captures(
            ode_def.rhs,
            &mut shadowed_dims,
            &mut shadowed_vars,
            &mut visited_exprs,
            &mut scope_vars,
            &mut raw_overrides,
            true,
        );

        let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
        let mut captured: Vec<Expr> = Vec::new();
        for t in raw_overrides.values() {
            for e in &t.data {
                collect_expr_slots(e, &mut seen, &mut captured);
            }
        }
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                for e in &t.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
            }
        }
        let slot_map: BTreeMap<usize, usize> = seen
            .into_iter()
            .map(|(outer_s, idx)| (outer_s, 1 + n_states + idx))
            .collect();

        let mut rhs_overrides = BTreeMap::new();
        for (eid, t) in raw_overrides {
            let data = t
                .data
                .iter()
                .map(|e| remap_expr_slots(e, &slot_map))
                .collect();
            rhs_overrides.insert(eid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut rhs_vars = BTreeMap::new();
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                let data = t
                    .data
                    .iter()
                    .map(|e| remap_expr_slots(e, &slot_map))
                    .collect();
                rhs_vars.insert(
                    vid,
                    SymTensor::from_vec(t.dims.clone(), t.shape.clone(), data),
                );
            }
        }
        // Bind ODE-local slots: slot 0 = `t`, slots 1..=n_states = `y`.
        rhs_vars.insert(ode_def.time_var, SymTensor::scalar(Expr::slot(0)));
        rhs_vars.insert(
            ode_def.state_var,
            SymTensor::from_vec(
                vec![ode_def.state_dim],
                vec![n_states],
                (1..=n_states).map(Expr::slot).collect(),
            ),
        );

        let n_params = captured.len();
        let mut rhs_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(1 + n_states + n_params),
            vars: rhs_vars,
            expr_overrides: rhs_overrides,
            plate_indices: self.plate_indices.clone(),
            slice_dims: BTreeMap::new(),
            presliced_dims: self.presliced_dims.clone(),
            unit_u_tensors: BTreeMap::new(),
            positive_data_vars: self.positive_data_vars.clone(),
            has_mi_nonfinite_data: self.has_mi_nonfinite_data,
            unconstrained: self.unconstrained,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: false,
            enable_check_elision: false,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        };
        let rhs_t = rhs_ctx.lower_expr(ode_def.rhs)?;
        if rhs_t.dims != [ode_def.state_dim] || rhs_t.data.len() != n_states {
            return Err(format!(
                "user ODE RHS `{kernel}` expected dims [{:?}] (len {n_states}), got {:?} (len {})",
                ode_def.state_dim,
                rhs_t.dims,
                rhs_t.data.len()
            ));
        }
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            captured.iter().any(|e| e.as_const().is_none()),
        ];
        let out = if stiff {
            let compiled_rhs =
                rhs_ctx
                    .builder
                    .finish_ode_rhs_bdf(n_states, n_params, active, &rhs_t.data)?;
            self.builder.bdf_compiled(
                t0,
                ts,
                rtol,
                atol,
                max_steps,
                &y0_t.data,
                &captured,
                compiled_rhs,
            )?
        } else {
            let compiled_rhs =
                rhs_ctx
                    .builder
                    .finish_ode_rhs(n_states, n_params, active, &rhs_t.data)?;
            self.builder.rk45_compiled(
                t0,
                ts,
                rtol,
                atol,
                max_steps,
                &y0_t.data,
                &captured,
                compiled_rhs,
            )?
        };
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, n_states],
            out,
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_algebra_solver_user(
        &mut self,
        kernel: &str,
        alg_id: u32,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        if args.len() != 1 && args.len() != 4 {
            return Err(format!(
                "algebra solver kernel `{kernel}` expects 1 or 4 args (y_guess[, rel_tol, f_tol, max_steps]), got {}",
                args.len()
            ));
        }
        let guess_t = self.lower_expr(args[0])?;
        if guess_t.dims.len() != 1 {
            return Err(format!(
                "algebra solver kernel `{kernel}` expects 1D y_guess tensor, got {:?}",
                guess_t.shape
            ));
        }
        let n_unknowns = guess_t.data.len();
        if n_unknowns == 0 {
            return Err(format!(
                "algebra solver kernel `{kernel}` initial guess y_guess must be non-empty"
            ));
        }
        let alg_def = self
            .model
            .user_algebra(alg_id)
            .cloned()
            .ok_or_else(|| format!("missing UserAlgebraDef id {alg_id} for `{kernel}`"))?;
        let state_dim = guess_t.dims[0];
        if state_dim != alg_def.state_dim {
            return Err(format!(
                "algebra solver kernel `{kernel}` y_guess dim {:?} does not match residual dim {:?}",
                state_dim, alg_def.state_dim
            ));
        }
        let tol_args = (args.len() == 4).then(|| &args[1..4]);
        let (rel_tol, f_tol, max_steps) = self.parse_algebra_tolerances(kernel, tol_args)?;

        let mut shadowed_dims = BTreeSet::new();
        let mut shadowed_vars = BTreeSet::from([alg_def.state_var]);
        let mut visited_exprs = BTreeSet::new();
        let mut scope_vars = BTreeSet::new();
        let mut raw_overrides = BTreeMap::new();
        self.collect_branch_captures(
            alg_def.residual,
            &mut shadowed_dims,
            &mut shadowed_vars,
            &mut visited_exprs,
            &mut scope_vars,
            &mut raw_overrides,
            true,
        );

        let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
        let mut captured: Vec<Expr> = Vec::new();
        for t in raw_overrides.values() {
            for e in &t.data {
                collect_expr_slots(e, &mut seen, &mut captured);
            }
        }
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                for e in &t.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
            }
        }
        let slot_map: BTreeMap<usize, usize> = seen
            .into_iter()
            .map(|(outer_s, idx)| (outer_s, n_unknowns + idx))
            .collect();

        let mut res_overrides = BTreeMap::new();
        for (eid, t) in raw_overrides {
            let data = t
                .data
                .iter()
                .map(|e| remap_expr_slots(e, &slot_map))
                .collect();
            res_overrides.insert(eid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut res_vars = BTreeMap::new();
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                let data = t
                    .data
                    .iter()
                    .map(|e| remap_expr_slots(e, &slot_map))
                    .collect();
                res_vars.insert(
                    vid,
                    SymTensor::from_vec(t.dims.clone(), t.shape.clone(), data),
                );
            }
        }
        // Bind algebra-local slots: slots 0..n_unknowns = `y`.
        res_vars.insert(
            alg_def.state_var,
            SymTensor::from_vec(
                vec![alg_def.state_dim],
                vec![n_unknowns],
                (0..n_unknowns).map(Expr::slot).collect(),
            ),
        );

        let n_params = captured.len();
        let mut res_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(n_unknowns + n_params),
            vars: res_vars,
            expr_overrides: res_overrides,
            plate_indices: self.plate_indices.clone(),
            slice_dims: BTreeMap::new(),
            presliced_dims: self.presliced_dims.clone(),
            unit_u_tensors: BTreeMap::new(),
            positive_data_vars: self.positive_data_vars.clone(),
            has_mi_nonfinite_data: self.has_mi_nonfinite_data,
            unconstrained: self.unconstrained,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: false,
            enable_check_elision: false,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        };
        let res_t = res_ctx.lower_expr(alg_def.residual)?;
        if res_t.dims != [alg_def.state_dim] || res_t.data.len() != n_unknowns {
            return Err(format!(
                "algebra solver residual `{kernel}` expected dims [{:?}] (len {n_unknowns}), got {:?} (len {})",
                alg_def.state_dim,
                res_t.dims,
                res_t.data.len()
            ));
        }
        let active_params = captured.iter().any(|e| e.as_const().is_none());
        let compiled_sys = res_ctx.builder.finish_algebra_system(
            n_unknowns,
            n_params,
            active_params,
            &res_t.data,
        )?;
        let out = self.builder.algebra_solver_compiled(
            rel_tol,
            f_tol,
            max_steps,
            &guess_t.data,
            &captured,
            compiled_sys,
        )?;
        Ok(SymTensor::from_vec(vec![state_dim], vec![n_unknowns], out))
    }

    /// Parses `(y0, t0, ts, theta[, rtol, atol, max_steps])` shared by built-in explicit RK45
    /// ODE kernels (`ode_rk45_lotka_volterra`, `ode_rk45_sir`, `ode_rk45_one_comp_mm`).
    #[allow(clippy::type_complexity)]
    fn parse_builtin_rk45_args(
        &mut self,
        kernel: &str,
        args: &[ExprId],
    ) -> Result<
        (
            SymTensor,
            SymTensor,
            DimId,
            DimId,
            f64,
            Vec<f64>,
            f64,
            f64,
            usize,
        ),
        String,
    > {
        if args.len() != 4 && args.len() != 7 {
            return Err(format!(
                "{kernel} expects 4 or 7 args (y0, t0, ts, theta[, rtol, atol, max_steps]), got {}",
                args.len()
            ));
        }
        let y0_t = self.lower_expr(args[0])?;
        let init_time_t = self.lower_expr(args[1])?;
        let grid_times_t = self.lower_expr(args[2])?;
        let params_t = self.lower_expr(args[3])?;
        if y0_t.dims.len() != 1 || grid_times_t.dims.len() != 1 || params_t.dims.len() != 1 {
            return Err(format!(
                "{kernel} expects 1D y0, ts, and theta tensors, got {:?}, {:?}, {:?}",
                y0_t.shape, grid_times_t.shape, params_t.shape
            ));
        }
        let tol_args = (args.len() == 7).then(|| &args[4..7]);
        let (t0, ts, rtol, atol, max_steps) =
            self.parse_ode_time_grid_and_tolerances(kernel, &init_time_t, &grid_times_t, tol_args)?;
        let time_dim = grid_times_t.dims[0];
        let state_dim = y0_t.dims[0];
        Ok((
            y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps,
        ))
    }

    /// Lowers `ode_rk45_lotka_volterra(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// When the 4-argument form omits `(rtol, atol, max_steps)`, uses the explicit canonical
    /// contract [`ODE_RK45_DEFAULT_RTOL`], [`ODE_RK45_DEFAULT_ATOL`], and
    /// [`ODE_RK45_DEFAULT_MAX_STEPS`] shared with `numenomics-ref`.
    #[allow(clippy::too_many_lines)]
    fn lower_ode_rk45_lotka_volterra(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_RK45_LOTKA_VOLTERRA, args)?;
        if y0_t.data.len() != 2 || params_t.data.len() != 4 {
            return Err(format!(
                "{ODE_RK45_LOTKA_VOLTERRA} expects y0 len 2 and theta len 4"
            ));
        }
        let n_times = ts.len();
        // Slots: 0 = t, 1 = u, 2 = v, 3 = alpha, 4 = beta, 5 = gamma, 6 = delta.
        let u = Expr::slot(1);
        let v = Expr::slot(2);
        let alpha = Expr::slot(3);
        let beta = Expr::slot(4);
        let gamma = Expr::slot(5);
        let delta = Expr::slot(6);
        let du = (alpha.clone() - beta.clone() * v.clone()) * u.clone();
        let dv = (-gamma.clone() + delta.clone() * u.clone()) * v.clone();
        // Jacobian wrt [u(0), v(1), alpha(2), beta(3), gamma(4), delta(5)]:
        let jac = vec![
            (0, 0, alpha - beta.clone() * v.clone()),
            (0, 1, -beta * u.clone()),
            (0, 2, u.clone()),
            (0, 3, -(u.clone() * v.clone())),
            (1, 0, delta.clone() * v.clone()),
            (1, 1, -gamma + delta * u.clone()),
            (1, 4, -v.clone()),
            (1, 5, u * v),
        ];
        let out = self.builder.rk45(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            &[du, dv],
            &jac,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, 2],
            out,
        ))
    }

    /// Lowers `ode_rk45_sir(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// - `y0 = [S, I, R]` (len 3), `theta = [beta, gamma, N]` (len 3).
    /// - Enforces `N > 0` via branchless [`UnOp::AssertPosFinite`] so `N <= 0` produces
    ///   non-finite `k1` and clean `OutsideSupport` with zeroed gradient.
    fn lower_ode_rk45_sir(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_RK45_SIR, args)?;
        if y0_t.data.len() != 3 || params_t.data.len() != 3 {
            return Err(format!(
                "{ODE_RK45_SIR} expects y0 len 3 and theta len 3, got ({}, {})",
                y0_t.data.len(),
                params_t.data.len()
            ));
        }
        let n_times = ts.len();
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            params_t.data.iter().any(|e| e.as_const().is_none()),
        ];
        // Slots: 0 = t, 1 = S, 2 = I, 3 = R, 4 = beta, 5 = gamma, 6 = N.
        let rhs_builder = self.child_builder(1 + 3 + 3);
        let s = Expr::slot(1);
        let i = Expr::slot(2);
        let beta = Expr::slot(4);
        let gamma = Expr::slot(5);
        let pop = Expr::slot(6);
        let pop_guard = pop.clone().apply(UnOp::AssertPosFinite);
        let infection = beta * s * i.clone() / pop;
        let recovery = gamma * i;
        let ds = pop_guard.clone() - infection.clone();
        let di = pop_guard.clone() + infection - recovery.clone();
        let dr = pop_guard + recovery;
        let compiled_rhs = rhs_builder.finish_ode_rhs(3, 3, active, &[ds, di, dr])?;
        let out = self.builder.rk45_compiled(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            compiled_rhs,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, 3],
            out,
        ))
    }

    /// Lowers `ode_rk45_one_comp_mm(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// Supports both variants matching `numenomics-ref`:
    /// - 2-state autonomous: `y0 = [D, C]` (len 2), `theta = [k_a, K_m, V_m]` (len 3):
    ///   `dD/dt = -k_a * D`, `dC/dt = k_a * D - V_m * C / (K_m + C)`.
    /// - 1-state non-autonomous: `y0 = [C]` (len 1), `theta = [k_a, K_m, V_m, D0]` (len 4):
    ///   `dC/dt = k_a * D0 * exp(-k_a * (t - t0)) - V_m * C / (K_m + C)`.
    ///
    /// Enforces `K_m + C > 0` via branchless [`UnOp::AssertPosFinite`] so violations at `t0`
    /// return `OutsideSupport` (zeroed gradient) and intermediate-stage overshoots trigger
    /// RK45 step-size reduction.
    fn lower_ode_rk45_one_comp_mm(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_RK45_ONE_COMP_MM, args)?;
        let n_states = y0_t.data.len();
        let n_params = params_t.data.len();
        let n_times = ts.len();
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            params_t.data.iter().any(|e| e.as_const().is_none()),
        ];
        let rhs_builder = self.child_builder(1 + n_states + n_params);
        let compiled_rhs = match (n_states, n_params) {
            (2, 3) => {
                // Slots: 0 = t, 1 = D, 2 = C, 3 = k_a, 4 = K_m, 5 = V_m.
                let depot = Expr::slot(1);
                let conc = Expr::slot(2);
                let k_a = Expr::slot(3);
                let k_m = Expr::slot(4);
                let v_m = Expr::slot(5);
                let denom = k_m + conc.clone();
                let denom_guard = denom.clone().apply(UnOp::AssertPosFinite);
                let dd = denom_guard.clone() - k_a.clone() * depot.clone();
                let dc = denom_guard + k_a * depot - v_m * conc / denom;
                rhs_builder.finish_ode_rhs(2, 3, active, &[dd, dc])?
            }
            (1, 4) => {
                // Slots: 0 = t, 1 = C, 2 = k_a, 3 = K_m, 4 = V_m, 5 = D0.
                let t = Expr::slot(0);
                let conc = Expr::slot(1);
                let k_a = Expr::slot(2);
                let k_m = Expr::slot(3);
                let v_m = Expr::slot(4);
                let d0 = Expr::slot(5);
                let denom = k_m + conc.clone();
                let denom_guard = denom.clone().apply(UnOp::AssertPosFinite);
                let absorption = k_a.clone() * d0 * (-(k_a * (t - Expr::c(t0)))).exp();
                let dc = denom_guard + absorption - v_m * conc / denom;
                rhs_builder.finish_ode_rhs(1, 4, active, &[dc])?
            }
            (ny, nt) => {
                return Err(format!(
                    "{ODE_RK45_ONE_COMP_MM} expects (y0 len 2, theta len 3) or (y0 len 1, theta len 4), got ({ny}, {nt})"
                ));
            }
        };
        let out = self.builder.rk45_compiled(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            compiled_rhs,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, n_states],
            out,
        ))
    }

    /// Lowers stiff `ode_bdf_two_pool(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// - `y0 = [C1, C2]` (len 2), `theta = [k1, k2, alpha21[, alpha12]]` (len 3 or 4).
    /// - `dC1/dt = -k1 * C1 + alpha12 * k2 * C2`, `dC2/dt = alpha21 * k1 * C1 - k2 * C2`.
    fn lower_ode_bdf_two_pool(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_BDF_TWO_POOL, args)?;
        let n_states = y0_t.data.len();
        let n_params = params_t.data.len();
        if n_states != 2 || (n_params != 3 && n_params != 4) {
            return Err(format!(
                "{ODE_BDF_TWO_POOL} expects y0 len 2 and theta len 3 or 4, got ({n_states}, {n_params})"
            ));
        }
        let n_times = ts.len();
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            params_t.data.iter().any(|e| e.as_const().is_none()),
        ];
        let rhs_builder = self.child_builder(1 + 2 + n_params);
        let c1 = Expr::slot(1);
        let c2 = Expr::slot(2);
        let k1 = Expr::slot(3);
        let k2 = Expr::slot(4);
        let alpha21 = Expr::slot(5);
        let dc1 = if n_params == 4 {
            let alpha12 = Expr::slot(6);
            -(k1.clone() * c1.clone()) + alpha12 * k2.clone() * c2.clone()
        } else {
            -(k1.clone() * c1.clone())
        };
        let dc2 = alpha21 * k1 * c1 - k2 * c2;
        let compiled_rhs = rhs_builder.finish_ode_rhs_bdf(2, n_params, active, &[dc1, dc2])?;
        let out = self.builder.bdf_compiled(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            compiled_rhs,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, 2],
            out,
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn lower_factor(&mut self, f: &Factor) -> Result<(), String> {
        let mut plate_lens = Vec::with_capacity(f.plates.len());
        for &p in &f.plates {
            plate_lens.push(self.dim_sizes[&p]);
        }
        if plate_lens.contains(&0) {
            return Ok(());
        }
        let total: usize = if plate_lens.is_empty() {
            1
        } else {
            plate_lens.iter().product()
        };

        if let [plate] = f.plates.as_slice()
            && let FactorKind::Dist {
                family: DistFamily::Normal,
                args,
                ..
            } = &f.kind
            && args.len() == 2
            && !self.has_mi_nonfinite_data
            && (f.modifier.is_none()
                || matches!(f.modifier, Some(DistModifier::Mi{is_missing}) if !expr_uses_plate_index(&self.density.exprs, is_missing) && !self.eval_static_missing_indicator(is_missing)?))
        {
            self.cache_row_product(args[0], *plate)?;
        }
        // Fast batched path for plated `MvNormalChol` / `MvNormal` sharing a plate-invariant
        // Cholesky factor `L` or covariance `Sigma`: hoists Cholesky, positive-diagonal check,
        // and `log_det(L)` once outside the plate and solves all `total` columns in a single
        // `ArrayMap::SolveLowerMulti { n, rhs: total }`.
        if self.enable_batched_mv_normal
            && total >= 2
            && f.modifier.is_none()
            && let FactorKind::Dist {
                family: fam @ (DistFamily::MvNormalChol | DistFamily::MvNormal),
                value,
                args,
                ..
            } = &f.kind
            && args.len() == 2
            && !expr_uses_plate_index(&self.density.exprs, args[1])
        {
            return self.lower_batched_mv_normal_factor(
                *fam,
                *value,
                args[0],
                args[1],
                &f.plates,
                &plate_lens,
                total,
            );
        }

        let strides = row_major_strides(&plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = f
            .plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor =
            f.modifier.is_none() && matches!(f.kind, FactorKind::Dist { .. });
        let loop_res = (|| -> Result<(), String> {
            for flat in 0..total {
                for (ax, &p) in f.plates.iter().enumerate() {
                    let idx = (flat / strides[ax]) % plate_lens[ax];
                    self.plate_indices.insert(p, idx);
                }
                match &f.kind {
                    FactorKind::Dist {
                        family,
                        value,
                        args,
                        ..
                    } => self.lower_dist_factor(*family, *value, args, f.modifier.as_ref())?,
                    FactorKind::Potential { expr, role, .. } => {
                        if f.modifier.is_some() {
                            return Err(format!(
                                "unexpected modifier on Potential factor {:?}",
                                f.id
                            ));
                        }
                        let is_observed_mi = matches!(
                            role,
                            numenomics_model::PotentialRole::Observed {
                                is_missing: Some(_),
                                ..
                            }
                        );
                        if let numenomics_model::PotentialRole::Observed {
                            is_missing: Some(is_missing),
                            ..
                        } = role
                            && self.eval_static_missing_indicator(*is_missing)?
                        {
                            continue;
                        }
                        let t = self.lower_expr(*expr)?;
                        if self.has_mi_nonfinite_data
                            && (t.data.iter().any(expr_contains_nan_const)
                                || (is_observed_mi
                                    && !t
                                        .data
                                        .iter()
                                        .all(|e| e.as_const() == Some(f64::NEG_INFINITY))
                                    && t.data.iter().any(expr_contains_nonfinite_const)))
                        {
                            return Err(
                                "non-finite constant in observed potential factor".to_owned()
                            );
                        }
                        let lp = sum_exprs(t.data);
                        if lp
                            .as_const()
                            .is_some_and(|v| v.is_infinite() && v.is_sign_negative())
                        {
                            self.always_outside_support = true;
                            continue;
                        }
                        self.builder.add_log_density(&lp)?;
                    }
                    FactorKind::LogQuad { .. } => {
                        return Err(format!(
                            "unsupported surviving LogQuad factor {:?} in CompiledDensity lowering",
                            f.id
                        ));
                    }
                    FactorKind::Table { .. } => {
                        return Err(format!(
                            "unsupported surviving Table factor {:?} in CompiledDensity lowering",
                            f.id
                        ));
                    }
                }
            }
            Ok(())
        })();
        self.row_products.clear();
        self.unconditional_factor = prev_uncond;
        for (p, prev) in saved {
            if let Some(v) = prev {
                self.plate_indices.insert(p, v);
            } else {
                self.plate_indices.remove(&p);
            }
        }
        loop_res
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn lower_batched_mv_normal_factor(
        &mut self,
        family: DistFamily,
        value_expr: ExprId,
        mu_expr: ExprId,
        mat_expr: ExprId,
        plates: &[DimId],
        plate_lens: &[usize],
        total: usize,
    ) -> Result<(), String> {
        let is_chol = matches!(family, DistFamily::MvNormalChol);
        let mat_t = self.lower_expr(mat_expr)?;
        if mat_t.data.iter().any(|e| {
            if self.has_mi_nonfinite_data {
                expr_contains_nonfinite_const(e)
            } else {
                e.as_const().is_some_and(|c| !c.is_finite())
            }
        }) {
            return Err("non-finite constant argument in distribution factor".to_owned());
        }

        let strides = row_major_strides(plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

        let mut n_opt: Option<usize> = None;
        let mut diff_col_major: Vec<Expr> = Vec::new();
        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor = false;
        let collect_res = (|| -> Result<(), String> {
            for flat in 0..total {
                for (ax, &p) in plates.iter().enumerate() {
                    let idx = (flat / strides[ax]) % plate_lens[ax];
                    self.plate_indices.insert(p, idx);
                }
                let val_t = self.lower_expr(value_expr)?;
                if val_t.data.iter().any(|e| {
                    if self.has_mi_nonfinite_data {
                        expr_contains_nonfinite_const(e)
                    } else {
                        e.as_const().is_some_and(|c| !c.is_finite())
                    }
                }) {
                    return Err("non-finite observed value in distribution factor".to_owned());
                }
                let mu_t = self.lower_expr(mu_expr)?;
                if mu_t.data.iter().any(|e| {
                    if self.has_mi_nonfinite_data {
                        expr_contains_nonfinite_const(e)
                    } else {
                        e.as_const().is_some_and(|c| !c.is_finite())
                    }
                }) {
                    return Err("non-finite constant argument in distribution factor".to_owned());
                }
                let n = val_t.data.len();
                if let Some(prev_n) = n_opt {
                    if prev_n != n {
                        return Err(format!(
                            "batched mv_normal dim mismatch across plate: {prev_n} vs {n}"
                        ));
                    }
                } else {
                    if n == 0 || mat_t.data.len() != n * n {
                        return Err(format!(
                            "mv_normal shape mismatch: x={n}, mat={}",
                            mat_t.data.len()
                        ));
                    }
                    n_opt = Some(n);
                    diff_col_major.reserve(total * n);
                }
                if mu_t.data.len() != n && mu_t.data.len() != 1 {
                    return Err(format!(
                        "mv_normal mean len {} incompatible with dim {n}",
                        mu_t.data.len()
                    ));
                }
                for i in 0..n {
                    let mu_i = if mu_t.data.len() == 1 {
                        &mu_t.data[0]
                    } else {
                        &mu_t.data[i]
                    };
                    diff_col_major.push(val_t.data[i].clone() - mu_i.clone());
                }
            }
            Ok(())
        })();
        self.unconditional_factor = prev_uncond;
        for (p, prev) in saved {
            if let Some(v) = prev {
                self.plate_indices.insert(p, v);
            } else {
                self.plate_indices.remove(&p);
            }
        }
        collect_res?;

        let n = n_opt.expect("total >= 2 guarantees n_opt is populated");
        let Some((l_packed, all_const)) = self.prepare_mv_normal_chol(n, &mat_t.data, is_chol)?
        else {
            self.always_outside_support = true;
            return Ok(());
        };

        // Hoist positive-diagonal check ONCE across all `total` plate observations.
        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor = true;
        let mut witnesses = WitnessAccum::default();
        for i in 0..n {
            let diag = &l_packed[packed_lower_idx(i, i)];
            witnesses.push(self.witness_pos_finite(diag)?);
        }
        self.unconditional_factor = prev_uncond;
        if witnesses.outside {
            self.always_outside_support = true;
            return Ok(());
        }

        // Single batched triangular solve `L Z = [y_0 - mu_0, ..., y_{N-1} - mu_{N-1}]`.
        let z = self
            .builder
            .solve_lower_multi(n, total, &l_packed, &diff_col_major)?;
        let quad = sum_exprs(z.into_iter().map(Expr::square).collect());
        let log_det = self.builder.bind(&sum_exprs(
            (0..n)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        ))?;
        #[allow(clippy::cast_precision_loss)]
        let total_f = total as f64;
        #[allow(clippy::cast_precision_loss)]
        let raw_lp = Expr::c(-0.5) * quad
            - Expr::c(total_f) * log_det
            - Expr::c(total_f * (n as f64) * HALF_LN_2PI);
        let mut lp = witnesses.apply(raw_lp);
        if !all_const {
            lp = self.guard_mv_normal_matrix(n, &mat_t.data, is_chol, lp)?;
        }
        self.emit_modified_scalar_lp(lp, None)
    }

    /// Evaluates a static `| mi(...)` missingness indicator, rejecting dynamic or non-finite
    /// values (such as `NaN` from `0.0 / 0.0`) before converting to `bool`.
    fn eval_static_missing_indicator(&mut self, is_missing: ExprId) -> Result<bool, String> {
        let m = self.lower_expr(is_missing)?;
        let mv = m
            .as_scalar()?
            .as_const()
            .ok_or_else(|| "dynamic `mi(...)` indicator is unsupported".to_owned())?;
        if !mv.is_finite() {
            return Err(format!("non-finite `mi(...)` indicator value: {mv}"));
        }
        Ok(mv != 0.0)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_dist_factor(
        &mut self,
        family: DistFamily,
        value_expr: ExprId,
        arg_exprs: &[ExprId],
        modifier: Option<&DistModifier>,
    ) -> Result<(), String> {
        // Handle `| mi(is_missing)` before evaluating `value_expr`.
        if let Some(is_missing) = modifier.and_then(DistModifier::missing_indicator)
            && self.eval_static_missing_indicator(is_missing)?
        {
            return Ok(());
        }

        let val_t = self.lower_expr(value_expr)?;
        if val_t.data.iter().any(|e| {
            if self.has_mi_nonfinite_data {
                expr_contains_nonfinite_const(e)
            } else {
                e.as_const().is_some_and(|c| !c.is_finite())
            }
        }) {
            return Err("non-finite observed value in distribution factor".to_owned());
        }
        let mut args_t = Vec::with_capacity(arg_exprs.len());
        for &a in arg_exprs {
            let t = self.lower_expr(a)?;
            if t.data.iter().any(|e| {
                if self.has_mi_nonfinite_data {
                    expr_contains_nonfinite_const(e)
                } else {
                    e.as_const().is_some_and(|c| !c.is_finite())
                }
            }) {
                return Err("non-finite constant argument in distribution factor".to_owned());
            }
            args_t.push(t);
        }

        // Fast direct `FactorKind` emission for unmodified scalar Normal / BernoulliLogit
        // so `CompiledDensity` unlocks QR Gaussian reduction & `ConstMatMul` GLM fusion!
        if modifier.is_none() {
            match family {
                DistFamily::Normal => {
                    let all = [val_t, args_t.remove(0), args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let fast_normal = crate::logquad::is_provably_positive_expr(
                        self.density,
                        arg_exprs[1],
                        &self.positive_data_vars,
                        self.unconstrained,
                    );
                    for flat in 0..total {
                        let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                        let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                        if fast_normal {
                            if self.builder.is_known_nonneg(&sig)? {
                                self.builder
                                    .add_factor(&IrFactorKind::Normal, &[x, mu, sig])?;
                            } else {
                                // `sig` is provably positive (e.g. dynamic `select(z > 0, 1, 2)`
                                // or dependent `interval(0, 1 - a)`) but outside `numenomics-ir`'s
                                // static interval analysis: emit branchless Normal + `AssertPosFinite`.
                                let raw = scalar_dist_expr(
                                    DistFamily::Normal,
                                    x,
                                    &[mu, sig.clone()],
                                    None,
                                )?;
                                let lp = raw + sig.apply(UnOp::AssertPosFinite);
                                self.builder.add_log_density(&lp)?;
                            }
                        } else {
                            let raw = scalar_dist_expr(
                                DistFamily::Normal,
                                x.clone(),
                                &[mu.clone(), sig.clone()],
                                None,
                            )?;
                            let guarded = self.apply_family_support_guards(
                                DistFamily::Normal,
                                &x,
                                &[mu, sig],
                                false,
                                raw,
                            )?;
                            self.emit_modified_scalar_lp(guarded, None)?;
                        }
                    }
                    return Ok(());
                }
                DistFamily::LogNormal => {
                    let all = [val_t, args_t.remove(0), args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let fast_x = crate::logquad::is_provably_positive_expr(
                        self.density,
                        value_expr,
                        &self.positive_data_vars,
                        self.unconstrained,
                    );
                    let fast_sig = crate::logquad::is_provably_positive_expr(
                        self.density,
                        arg_exprs[1],
                        &self.positive_data_vars,
                        self.unconstrained,
                    );
                    for flat in 0..total {
                        let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                        let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                        let x_pos = x.as_const().map_or(fast_x, |v| v > 0.0 && v.is_finite());
                        let sig_pos = sig
                            .as_const()
                            .map_or(fast_sig, |v| v > 0.0 && v.is_finite());
                        if x_pos
                            && sig_pos
                            && self.builder.is_known_nonneg(&x)?
                            && self.builder.is_known_nonneg(&sig)?
                        {
                            self.builder
                                .add_factor(&IrFactorKind::LogNormal, &[x, mu, sig])?;
                        } else {
                            let raw = scalar_dist_expr(
                                DistFamily::LogNormal,
                                x.clone(),
                                &[mu.clone(), sig.clone()],
                                None,
                            )?;
                            let guarded = self.apply_family_support_guards(
                                DistFamily::LogNormal,
                                &x,
                                &[mu, sig],
                                false,
                                raw,
                            )?;
                            self.emit_modified_scalar_lp(guarded, None)?;
                        }
                    }
                    return Ok(());
                }
                DistFamily::BernoulliLogit => {
                    let all = [val_t, args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    for flat in 0..total {
                        let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let eta = index_broadcast(&all[1], &dims, &shape, flat)?;
                        if let Some(yv) = y.as_const() {
                            let yi = if (yv - 1.0).abs() == 0.0 {
                                true
                            } else if yv == 0.0 {
                                false
                            } else {
                                return Err(format!(
                                    "bernoulli_logit outcome {yv} outside {{0, 1}}"
                                ));
                            };
                            self.builder
                                .add_factor(&IrFactorKind::BernoulliLogit { y: yi }, &[eta])?;
                        } else {
                            let lp = y * eta.clone() - eta.softplus();
                            self.builder.add_log_density(&lp)?;
                        }
                    }
                    return Ok(());
                }
                DistFamily::BinomialLogit => {
                    let all = [val_t, args_t.remove(0), args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    for flat in 0..total {
                        let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let n = index_broadcast(&all[1], &dims, &shape, flat)?;
                        let eta = index_broadcast(&all[2], &dims, &shape, flat)?;
                        if let (Some(yv), Some(nv)) = (y.as_const(), n.as_const())
                            && yv.is_finite()
                            && nv.is_finite()
                            && yv >= 0.0
                            && nv >= yv
                            && yv.fract() == 0.0
                            && nv.fract() == 0.0
                            && nv <= 9_007_199_254_740_992.0
                        {
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let (yi, ni) = (yv as u64, nv as u64);
                            self.builder.add_factor(
                                &IrFactorKind::BinomialLogit { y: yi, n: ni },
                                &[eta],
                            )?;
                        } else {
                            let raw = scalar_dist_expr(
                                DistFamily::BinomialLogit,
                                y.clone(),
                                &[n.clone(), eta.clone()],
                                None,
                            )?;
                            let guarded = self.apply_family_support_guards(
                                DistFamily::BinomialLogit,
                                &y,
                                &[n, eta],
                                false,
                                raw,
                            )?;
                            self.emit_modified_scalar_lp(guarded, None)?;
                        }
                    }
                    return Ok(());
                }
                _ => {}
            }
        }

        // Multivariate families
        match family {
            DistFamily::MvNormal | DistFamily::MvNormalChol => {
                let is_chol = matches!(family, DistFamily::MvNormalChol);
                let mu = &args_t[0];
                let mat = &args_t[1];
                let n = val_t.data.len();
                let Some((l_packed, all_const)) =
                    self.prepare_mv_normal_chol(n, &mat.data, is_chol)?
                else {
                    return self.emit_modified_scalar_lp(Expr::c(f64::NEG_INFINITY), modifier);
                };
                let mut lp = self.mv_normal_chol_expr(n, &val_t.data, &mu.data, &l_packed)?;
                if !all_const {
                    lp = self.guard_mv_normal_matrix(n, &mat.data, is_chol, lp)?;
                }
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::MvNormalPrec => {
                let mu = &args_t[0];
                let prec = &args_t[1];
                let n = val_t.data.len();
                let mut lower_p = Vec::with_capacity(packed_lower_idx(n, 0));
                for i in 0..n {
                    for j in 0..=i {
                        lower_p.push(prec.data[i * n + j].clone());
                    }
                }
                let r_packed = self.builder.cholesky_op(n, &lower_p)?;
                let diff: Vec<Expr> = (0..n)
                    .map(|i| val_t.data[i].clone() - mu.data[i].clone())
                    .collect();
                // quad = diff^T P diff, log|P| = 2 sum ln R_ii
                let mut quad_terms = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        quad_terms
                            .push(diff[i].clone() * prec.data[i * n + j].clone() * diff[j].clone());
                    }
                }
                let log_det_r = sum_exprs(
                    (0..n)
                        .map(|i| r_packed[packed_lower_idx(i, i)].clone().ln())
                        .collect(),
                );
                #[allow(clippy::cast_precision_loss)]
                let lp = Expr::c(-(n as f64) * HALF_LN_2PI) + log_det_r
                    - Expr::c(0.5) * sum_exprs(quad_terms);
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::MvStudentT | DistFamily::MvStudentTChol => {
                let nu = args_t[0].as_scalar()?.clone();
                let mu = &args_t[1];
                let mat = &args_t[2];
                let lp = self.lower_mv_student_t_expr(
                    &val_t.data,
                    nu,
                    &mu.data,
                    &mat.data,
                    family == DistFamily::MvStudentTChol,
                )?;
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::Dirichlet => {
                let alpha = &args_t[0];
                let k = alpha.data.len();
                if k == 0 || !val_t.data.len().is_multiple_of(k) {
                    return Err(format!(
                        "dirichlet value len {} is not a multiple of alpha len {k}",
                        val_t.data.len()
                    ));
                }
                let rows = val_t.data.len() / k;
                let mut witnesses = WitnessAccum::default();
                for a in &alpha.data {
                    witnesses.push(self.witness_pos_finite(a)?);
                }
                for r in 0..rows {
                    let row_slice = &val_t.data[r * k..(r + 1) * k];
                    let row_sum = sum_exprs(row_slice.to_vec());
                    witnesses.push(self.witness_outside_cmp(
                        BranchCmp::Gt,
                        &(row_sum - Expr::c(1.0)).abs(),
                        &Expr::c(1e-6),
                    )?);
                    for x in row_slice {
                        witnesses.push(self.witness_pos_finite(x)?);
                    }
                }
                if witnesses.outside {
                    return self.emit_modified_scalar_lp(Expr::c(f64::NEG_INFINITY), modifier);
                }
                let sum_alpha = self.builder.bind(&sum_exprs(alpha.data.clone()))?;
                let lg_sum = self.builder.bind(&sum_alpha.apply(UnOp::Lgamma))?;
                let mut lg_a = Vec::with_capacity(k);
                for a in &alpha.data {
                    lg_a.push(self.builder.bind(&a.clone().apply(UnOp::Lgamma))?);
                }
                let mut terms = Vec::with_capacity(rows * (k + 1));
                for r in 0..rows {
                    terms.push(lg_sum.clone());
                    for j in 0..k {
                        let x = val_t.data[r * k + j].clone();
                        terms.push(
                            (alpha.data[j].clone() - Expr::c(1.0)) * x.ln() - lg_a[j].clone(),
                        );
                    }
                }
                let lp = witnesses.apply(sum_exprs(terms));
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::LkjCorrChol => {
                let eta = args_t[0].as_scalar()?.clone();
                let n = val_t.data.len().isqrt();
                if n == 0 || n * n != val_t.data.len() {
                    return Err(format!(
                        "lkj_corr_chol expects square k*k matrix, got len {}",
                        val_t.data.len()
                    ));
                }
                let mut witnesses = WitnessAccum::default();
                witnesses.push(self.witness_pos_finite(&eta)?);
                // Match `numenomics-ref::math::lkj_corr_chol_logp` support checks on every row
                // (including row 0): positive diagonal, zero upper triangle, and unit row norms.
                for row in 0..n {
                    let diag = &val_t.data[row * n + row];
                    witnesses.push(self.witness_pos_finite(diag)?);
                    for col in (row + 1)..n {
                        let upper = &val_t.data[row * n + col];
                        witnesses.push(self.witness_outside_cmp(
                            BranchCmp::Gt,
                            &upper.clone().abs(),
                            &Expr::c(1e-6),
                        )?);
                    }
                    let row_norm_sq = sum_exprs(
                        (0..=row)
                            .map(|col| val_t.data[row * n + col].clone().square())
                            .collect(),
                    );
                    witnesses.push(self.witness_outside_cmp(
                        BranchCmp::Gt,
                        &(row_norm_sq - Expr::c(1.0)).abs(),
                        &Expr::c(1e-6),
                    )?);
                }
                if witnesses.outside {
                    return self.emit_modified_scalar_lp(Expr::c(f64::NEG_INFINITY), modifier);
                }
                let mut terms = Vec::new();
                #[allow(clippy::cast_precision_loss)]
                let half_km1_plus_eta = Expr::c(0.5 * ((n - 1) as f64)) + eta.clone();
                let lg_denom = self.builder.bind(&half_km1_plus_eta.apply(UnOp::Lgamma))?;
                for row in 1..n {
                    let diag = val_t.data[row * n + row].clone();
                    #[allow(clippy::cast_precision_loss)]
                    let row_f = row as f64;
                    #[allow(clippy::cast_precision_loss)]
                    let k_minus_row = (n - 1 - row) as f64;
                    let log_norm = Expr::c(0.5 * row_f * LN_PI)
                        + (Expr::c(0.5 * k_minus_row) + eta.clone()).apply(UnOp::Lgamma)
                        - lg_denom.clone();
                    let exponent = Expr::c(k_minus_row - 2.0) + Expr::c(2.0) * eta.clone();
                    terms.push(exponent * diag.ln() - log_norm);
                }
                let lp = witnesses.apply(sum_exprs(terms));
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedLogistic => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t.as_scalar()?.as_const().ok_or_else(|| {
                    "ordered_logistic outcome must be constant integer".to_owned()
                })?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "ordered_logistic outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                let lp = if k == 0 {
                    -(eta - cuts[0].clone()).softplus()
                } else if k == n_cuts {
                    -(-(eta - cuts[n_cuts - 1].clone())).softplus()
                } else if k < n_cuts {
                    // log(sigmoid(c_k - eta) - sigmoid(c_{k-1} - eta))
                    // = log_diff_exp(-softplus(eta - c_k), -softplus(eta - c_{k-1}))
                    let hi = -(eta.clone() - cuts[k].clone()).softplus();
                    let lo = -(eta - cuts[k - 1].clone()).softplus();
                    hi.log_diff_exp(lo)
                } else {
                    return Err(format!("ordered_logistic outcome {k} > n_cuts {n_cuts}"));
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedProbit => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| "ordered_probit outcome must be constant integer".to_owned())?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "ordered_probit outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                let lp = if k == 0 {
                    (cuts[0].clone() - eta).normal_lcdf()
                } else if k == n_cuts {
                    (eta - cuts[n_cuts - 1].clone()).normal_lcdf()
                } else if k < n_cuts {
                    let hi = (cuts[k].clone() - eta.clone()).normal_lcdf();
                    let lo = (cuts[k - 1].clone() - eta).normal_lcdf();
                    hi.log_diff_exp(lo)
                } else {
                    return Err(format!("ordered_probit outcome {k} > n_cuts {n_cuts}"));
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::Categorical => {
                let probs = &args_t[0].data;
                let k_val = val_t
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| "categorical outcome must be constant integer".to_owned())?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "categorical outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                if k >= probs.len() {
                    return Err(format!(
                        "categorical outcome {k} out of range {}",
                        probs.len()
                    ));
                }
                let mut witnesses = WitnessAccum::default();
                let sum_p = sum_exprs(probs.clone());
                witnesses.push(self.witness_outside_cmp(
                    BranchCmp::Gt,
                    &(sum_p - Expr::c(1.0)).abs(),
                    &Expr::c(1e-6),
                )?);
                for p in probs {
                    witnesses.push(self.witness_pos_finite(p)?);
                }
                let lp = witnesses.apply(probs[k].clone().ln());
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::CategoricalLogit => {
                let logits = &args_t[0].data;
                let k_val = val_t.as_scalar()?.as_const().ok_or_else(|| {
                    "categorical_logit outcome must be constant integer".to_owned()
                })?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "categorical_logit outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                if k >= logits.len() {
                    return Err(format!(
                        "categorical_logit outcome {k} out of range {}",
                        logits.len()
                    ));
                }
                let lse = logits
                    .iter()
                    .cloned()
                    .reduce(Expr::log_add_exp)
                    .ok_or_else(|| "empty logits".to_owned())?;
                let lp = logits[k].clone() - lse;
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::Multinomial => {
                let probs = &args_t[0].data;
                let counts = &val_t.data;
                if counts.len() != probs.len() || counts.is_empty() {
                    return Err(format!(
                        "multinomial count len {} != probs len {}",
                        counts.len(),
                        probs.len()
                    ));
                }
                let mut total_n = 0.0_f64;
                let mut terms = Vec::with_capacity(counts.len() + 1);
                let mut outside = false;
                for (c_expr, p_expr) in counts.iter().zip(probs) {
                    let yv = c_expr
                        .as_const()
                        .ok_or_else(|| "multinomial counts must be constant integers".to_owned())?;
                    if !yv.is_finite() || (yv - yv.round()).abs() > 1e-9 {
                        return Err(format!("multinomial count {yv} must be an integer"));
                    }
                    if yv < 0.0 {
                        outside = true;
                        break;
                    }
                    total_n += yv;
                    let c_lg = Expr::c(-lgamma(yv + 1.0));
                    if yv > 0.0 {
                        terms.push(Expr::c(yv) * p_expr.clone().ln() + c_lg);
                    } else {
                        terms.push(c_lg);
                    }
                }
                let lp = if outside {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    terms.push(Expr::c(lgamma(total_n + 1.0)));
                    let mut witnesses = WitnessAccum::default();
                    let sum_p = sum_exprs(probs.clone());
                    witnesses.push(self.witness_outside_cmp(
                        BranchCmp::Gt,
                        &(sum_p - Expr::c(1.0)).abs(),
                        &Expr::c(1e-6),
                    )?);
                    for p in probs {
                        witnesses.push(self.witness_pos_finite(p)?);
                    }
                    witnesses.apply(sum_exprs(terms))
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::MultinomialLogit => {
                let logits = &args_t[0].data;
                let counts = &val_t.data;
                if counts.len() != logits.len() || counts.is_empty() {
                    return Err(format!(
                        "multinomial_logit count len {} != logits len {}",
                        counts.len(),
                        logits.len()
                    ));
                }
                let lse = logits
                    .iter()
                    .cloned()
                    .reduce(Expr::log_add_exp)
                    .ok_or_else(|| "empty logits".to_owned())?;
                let mut total_n = 0.0_f64;
                let mut terms = Vec::with_capacity(counts.len() + 1);
                let mut outside = false;
                for (c_expr, l_expr) in counts.iter().zip(logits) {
                    let yv = c_expr.as_const().ok_or_else(|| {
                        "multinomial_logit counts must be constant integers".to_owned()
                    })?;
                    if !yv.is_finite() || (yv - yv.round()).abs() > 1e-9 {
                        return Err(format!("multinomial_logit count {yv} must be an integer"));
                    }
                    if yv < 0.0 {
                        outside = true;
                        break;
                    }
                    total_n += yv;
                    let c_lg = Expr::c(-lgamma(yv + 1.0));
                    if yv > 0.0 {
                        terms.push(Expr::c(yv) * (l_expr.clone() - lse.clone()) + c_lg);
                    } else {
                        terms.push(c_lg);
                    }
                }
                let lp = if outside {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    terms.push(Expr::c(lgamma(total_n + 1.0)));
                    sum_exprs(terms)
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::DirichletMultinomial => {
                let alpha = &args_t[0].data;
                let counts = &val_t.data;
                if counts.len() != alpha.len() || counts.is_empty() {
                    return Err(format!(
                        "dirichlet_multinomial count len {} != alpha len {}",
                        counts.len(),
                        alpha.len()
                    ));
                }
                let mut total_n = 0.0_f64;
                let mut terms = Vec::with_capacity(counts.len() + 2);
                let mut outside = false;
                for (c_expr, a_expr) in counts.iter().zip(alpha) {
                    let yv = c_expr.as_const().ok_or_else(|| {
                        "dirichlet_multinomial counts must be constant integers".to_owned()
                    })?;
                    if !yv.is_finite() || (yv - yv.round()).abs() > 1e-9 {
                        return Err(format!(
                            "dirichlet_multinomial count {yv} must be an integer"
                        ));
                    }
                    if yv < 0.0 {
                        outside = true;
                        break;
                    }
                    total_n += yv;
                    terms.push(
                        (Expr::c(yv) + a_expr.clone()).apply(UnOp::Lgamma)
                            - Expr::c(lgamma(yv + 1.0))
                            - a_expr.clone().apply(UnOp::Lgamma),
                    );
                }
                let lp = if outside {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    let sum_a = sum_exprs(alpha.clone());
                    terms.push(
                        Expr::c(lgamma(total_n + 1.0)) + sum_a.clone().apply(UnOp::Lgamma)
                            - (Expr::c(total_n) + sum_a).apply(UnOp::Lgamma),
                    );
                    let mut witnesses = WitnessAccum::default();
                    for a in alpha {
                        witnesses.push(self.witness_pos_finite(a)?);
                    }
                    witnesses.apply(sum_exprs(terms))
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedSratio | DistFamily::OrderedCratio => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t.as_scalar()?.as_const().ok_or_else(|| {
                    format!("{} outcome must be constant integer", family.as_str())
                })?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "{} outcome {k_val} must be non-negative integer",
                        family.as_str()
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                if k > n_cuts {
                    return Err(format!("{} outcome {k} > n_cuts {n_cuts}", family.as_str()));
                }
                let mut terms = Vec::with_capacity(k + 1);
                for cj in cuts.iter().take(k) {
                    terms.push(-(cj.clone() - eta.clone()).softplus());
                }
                if k < n_cuts {
                    terms.push(-(eta - cuts[k].clone()).softplus());
                }
                let lp = sum_exprs(terms);
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedAcat => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| "ordered_acat outcome must be constant integer".to_owned())?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "ordered_acat outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                if k > n_cuts {
                    return Err(format!("ordered_acat outcome {k} > n_cuts {n_cuts}"));
                }
                let mut unnorm = Vec::with_capacity(n_cuts + 1);
                unnorm.push(Expr::c(0.0));
                let mut acc = Expr::c(0.0);
                for cj in cuts {
                    acc = acc + (eta.clone() - cj.clone());
                    unnorm.push(acc.clone());
                }
                let lse = unnorm
                    .iter()
                    .cloned()
                    .reduce(Expr::log_add_exp)
                    .ok_or_else(|| "empty ordered_acat categories".to_owned())?;
                let lp = unnorm[k].clone() - lse;
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            _ => {}
        }

        // Check if `value_expr` refers directly (or via plate/axis gather) to a `unit`
        // IntervalLogit(0, 1) variable for saturation-safe `Beta` / `Kumaraswamy` priors.
        let unit_u_tensor = if matches!(
            family,
            DistFamily::Beta | DistFamily::BetaProportion | DistFamily::Kumaraswamy
        ) {
            self.resolve_unit_u_tensor(value_expr)
        } else {
            None
        };

        // Elementwise scalar distributions with full broadcasting + exact support & truncation guards.
        let mut all = Vec::with_capacity(1 + args_t.len());
        all.push(val_t);
        all.extend(args_t);
        let (dims, shape) = broadcast_shape(&all)?;
        let total: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };

        for flat in 0..total {
            let x = index_broadcast(&all[0], &dims, &shape, flat)?;
            let mut a = Vec::with_capacity(all.len() - 1);
            for t in &all[1..] {
                a.push(index_broadcast(t, &dims, &shape, flat)?);
            }
            let unit_u = match &unit_u_tensor {
                Some(ut) => Some(index_broadcast(ut, &dims, &shape, flat)?),
                None => None,
            };
            let base_lp = if let Some(bounds) = modifier.and_then(DistModifier::cens_bounds) {
                self.scalar_cens_logp(family, &a, bounds)?
            } else if let Some(bounds) = modifier.and_then(DistModifier::trunc_bounds) {
                let raw = self.lower_scalar_dist_expr(family, x.clone(), &a, unit_u.clone())?;
                let norm = self.scalar_trunc_log_norm(family, &a, bounds)?;
                if norm.as_const().is_some_and(|v| !v.is_finite()) {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    let diff = if modifier.and_then(DistModifier::weight_expr).is_some() {
                        let norm_b = self.builder.bind(&norm)?;
                        self.cond_or(
                            BranchCmp::Le,
                            norm_b.clone(),
                            Expr::c(-f64::MAX),
                            Expr::c(f64::NEG_INFINITY),
                            raw - norm_b,
                        )?
                    } else {
                        raw - norm
                    };
                    let mut guarded =
                        self.apply_family_support_guards(family, &x, &a, unit_u.is_some(), diff)?;
                    let mut bound_witnesses = WitnessAccum::default();
                    if let Some(lo_e) = bounds.lo {
                        let lo = self.lower_expr(lo_e)?.as_scalar()?.clone();
                        bound_witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &x, &lo)?);
                    }
                    if let Some(hi_e) = bounds.hi {
                        let hi = self.lower_expr(hi_e)?.as_scalar()?.clone();
                        bound_witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, &x, &hi)?);
                    }
                    guarded = bound_witnesses.apply(guarded);
                    guarded
                }
            } else {
                let raw = self.lower_scalar_dist_expr(family, x.clone(), &a, unit_u.clone())?;
                self.apply_family_support_guards(family, &x, &a, unit_u.is_some(), raw)?
            };
            self.emit_modified_scalar_lp(base_lp, modifier)?;
        }
        Ok(())
    }

    fn resolve_unit_u_tensor(&mut self, expr_id: ExprId) -> Option<SymTensor> {
        let kind = self.density.exprs.get(expr_id)?.kind.clone();
        match kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => self.unit_u_tensors.get(&vid).cloned(),
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let src_u = self.resolve_unit_u_tensor(source)?;
                let idx_t = self.lower_expr(index).ok()?;
                gather_tensor(&src_u, dim, axis, &idx_t).ok()
            }
            _ => None,
        }
    }

    /// Evaluates `valid` ONLY when `!(lhs <cmp> rhs)`; returns `fallback` when `lhs <cmp> rhs`.
    fn cond_or(
        &mut self,
        cmp: BranchCmp,
        lhs: Expr,
        rhs: Expr,
        when_true: Expr,
        when_false: Expr,
    ) -> Result<Expr, String> {
        if let (Some(a), Some(b)) = (lhs.as_const(), rhs.as_const()) {
            #[allow(clippy::float_cmp)]
            let cond = match cmp {
                BranchCmp::Lt => a < b,
                BranchCmp::Le => a <= b,
                BranchCmp::Gt => a > b,
                BranchCmp::Ge => a >= b,
                BranchCmp::Eq => a == b,
                BranchCmp::Ne => a != b,
            };
            return Ok(if cond { when_true } else { when_false });
        }
        let t_arr = [when_true];
        let f_arr = [when_false];
        let (captured, remapped) = capture_expr_slots(&[&t_arr, &f_arr]);
        let out = self
            .builder
            .cond_branch(cmp, lhs, rhs, &captured, &remapped[0], &remapped[1])?;
        Ok(out.into_iter().next().unwrap())
    }

    /// Evaluates `valid` ONLY when `!(lhs <cmp> rhs)`; returns `-inf` (`OutsideSupport`)
    /// without executing `valid` when `lhs <cmp> rhs` holds.
    fn guard_outside_neg_inf(
        &mut self,
        cmp: BranchCmp,
        lhs: Expr,
        rhs: Expr,
        valid: Expr,
    ) -> Result<Expr, String> {
        self.cond_or(cmp, lhs, rhs, Expr::c(f64::NEG_INFINITY), valid)
    }

    /// Branchless witness enforcing `x > 0.0 && x.is_finite()`.
    ///
    /// Constant (`Stage::Data` / `Static`) inputs are verified once at bind/lower time with
    /// zero runtime ops; dynamic inputs emit `UnOp::AssertPosFinite` (hash-consed / CSE'd
    /// when shared across a plate and SIMD-batched when varying, never creating a `CondBranch`).
    /// On violation, `AssertPosFinite` produces an internal `NaN` without short-circuiting
    /// straight-line ops; `CompiledDensity` rejects non-finite objectives before reverse AD/HVP.
    fn witness_pos_finite(&mut self, x: &Expr) -> Result<SupportWitness, String> {
        if let Some(c) = x.as_const() {
            return Ok(if c > 0.0 && c.is_finite() {
                SupportWitness::Valid
            } else {
                SupportWitness::OutsideSupport
            });
        }
        if self.enable_check_elision {
            let bound_x = self.builder.bind(x)?;
            if let Expr::Slot(sid) = bound_x {
                if self.asserted_pos_finite.contains(&sid) {
                    return Ok(SupportWitness::Valid);
                }
                if self.unconditional_factor {
                    let w = self.builder.bind(&bound_x.apply(UnOp::AssertPosFinite))?;
                    self.builder.add_log_density(&w)?;
                    self.asserted_pos_finite.insert(sid);
                    return Ok(SupportWitness::Valid);
                }
            }
            let w = self.builder.bind(&bound_x.apply(UnOp::AssertPosFinite))?;
            return Ok(SupportWitness::Runtime(w));
        }
        let w = self.builder.bind(&x.clone().apply(UnOp::AssertPosFinite))?;
        Ok(SupportWitness::Runtime(w))
    }

    /// Branchless open unit-interval witness enforcing `0.0 < x < 1.0` (both finite).
    ///
    /// Because `x > 0.0` is enforced alongside `1.0 - x > 0.0`, `1.0 - x` cannot overflow to
    /// `+inf` on any valid input, keeping `Beta`/`Bernoulli`/`Binomial`/`AsymLaplace`/`Wiener`
    /// completely branchless.
    fn push_unit_open_witnesses(
        &mut self,
        x: &Expr,
        witnesses: &mut WitnessAccum,
    ) -> Result<(), String> {
        witnesses.push(self.witness_pos_finite(x)?);
        let one_minus_x = Expr::c(1.0) - x.clone();
        witnesses.push(self.witness_pos_finite(&one_minus_x)?);
        Ok(())
    }

    /// Witness enforcing `lhs > rhs` with both operands finite, without false overflow rejection
    /// when `lhs - rhs = +inf` (e.g. finite dynamic bounds `lhs = 1e308, rhs = -1e308`).
    ///
    /// Specializes comparisons against `0.0` to branchless `UnOp::AssertPosFinite`, and lowers
    /// general dynamic pairs to a flat 0-capture standalone comparison (`Le -> -inf`, else `0.0`)
    /// paired with branchless `assert_finite_expr` checks on any dynamic operand so `(+inf,
    /// finite)`, `(finite, -inf)`, `(+inf, -inf)`, and `NaN` all fail closed identically to
    /// `RefInterpreter`.
    fn witness_gt(&mut self, lhs: &Expr, rhs: &Expr) -> Result<SupportWitness, String> {
        if let (Some(a), Some(b)) = (lhs.as_const(), rhs.as_const()) {
            return Ok(if a.is_finite() && b.is_finite() && a > b {
                SupportWitness::Valid
            } else {
                SupportWitness::OutsideSupport
            });
        }
        if lhs.as_const().is_some_and(|a| !a.is_finite())
            || rhs.as_const().is_some_and(|b| !b.is_finite())
        {
            return Ok(SupportWitness::OutsideSupport);
        }
        if rhs.as_const() == Some(0.0) {
            return self.witness_pos_finite(lhs);
        }
        if lhs.as_const() == Some(0.0) {
            return self.witness_pos_finite(&(-rhs.clone()));
        }
        let lb = self.builder.bind(lhs)?;
        let rb = self.builder.bind(rhs)?;
        let out = self.builder.cond_branch(
            BranchCmp::Le,
            lb.clone(),
            rb.clone(),
            &[],
            &[Expr::c(f64::NEG_INFINITY)],
            &[Expr::c(0.0)],
        )?;
        let mut witness = out.into_iter().next().unwrap();
        if lb.as_const().is_none() {
            let fin_l = self.builder.bind(&assert_finite_expr(lb))?;
            witness = witness + fin_l;
        }
        if rb.as_const().is_none() {
            let fin_r = self.builder.bind(&assert_finite_expr(rb))?;
            witness = witness + fin_r;
        }
        Ok(SupportWitness::Runtime(witness))
    }

    /// Support witness rejecting points where `lhs <cmp> rhs` holds (or either operand is
    /// non-finite), without wrapping the factor body inside a `CondBranch`.
    ///
    /// - Constant (`Stage::Data` / `Static`) comparisons are checked once at bind/lower time.
    /// - Strict zero-bound guards (`x <= 0` / `x >= 0` against `0.0`) lower to branchless
    ///   `UnOp::AssertPosFinite`.
    /// - Other dynamic comparisons emit a 0-capture standalone `CondBranch` (`-inf` vs `0.0`)
    ///   whose bound operands allow automatic CSE across invariant plates and single-batch
    ///   `CondBranchBatch` fusion across varying plates.
    fn witness_outside_cmp(
        &mut self,
        cmp: BranchCmp,
        lhs: &Expr,
        rhs: &Expr,
    ) -> Result<SupportWitness, String> {
        if let (Some(a), Some(b)) = (lhs.as_const(), rhs.as_const()) {
            let outside = !a.is_finite() || !b.is_finite() || eval_const_cmp(cmp, a, b);
            return Ok(if outside {
                SupportWitness::OutsideSupport
            } else {
                SupportWitness::Valid
            });
        }
        match cmp {
            BranchCmp::Le => self.witness_gt(lhs, rhs),
            BranchCmp::Ge => self.witness_gt(rhs, lhs),
            BranchCmp::Lt | BranchCmp::Gt | BranchCmp::Eq | BranchCmp::Ne => {
                let lb = self.builder.bind(lhs)?;
                let rb = self.builder.bind(rhs)?;
                let out = self.builder.cond_branch(
                    cmp,
                    lb,
                    rb,
                    &[],
                    &[Expr::c(f64::NEG_INFINITY)],
                    &[Expr::c(0.0)],
                )?;
                Ok(SupportWitness::Runtime(out.into_iter().next().unwrap()))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn collect_family_param_witnesses(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        witnesses: &mut WitnessAccum,
    ) -> Result<(), String> {
        match family {
            DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::LogNormal
            | DistFamily::NegBinomial2Log
            | DistFamily::SkewNormal
            | DistFamily::ShiftedLogNormal
            | DistFamily::GenExtremeValue
            | DistFamily::Logistic
            | DistFamily::Gumbel => {
                witnesses.push(self.witness_pos_finite(&args[1])?);
            }
            DistFamily::BetaProportion
            | DistFamily::ZeroInflatedPoisson
            | DistFamily::HurdlePoisson => {
                self.push_unit_open_witnesses(&args[0], witnesses)?;
                witnesses.push(self.witness_pos_finite(&args[1])?);
            }
            DistFamily::ZeroInflatedNegBinomial | DistFamily::HurdleNegBinomial => {
                self.push_unit_open_witnesses(&args[0], witnesses)?;
                witnesses.push(self.witness_pos_finite(&args[1])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::ExGaussian => {
                witnesses.push(self.witness_pos_finite(&args[1])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::AsymLaplace => {
                witnesses.push(self.witness_pos_finite(&args[1])?);
                self.push_unit_open_witnesses(&args[2], witnesses)?;
            }
            DistFamily::VonMises => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[1], &Expr::c(0.0))?);
            }
            DistFamily::BetaBinomialLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::Wiener => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
                witnesses.push(self.witness_pos_finite(&args[1])?);
                self.push_unit_open_witnesses(&args[2], witnesses)?;
            }
            DistFamily::HalfNormal
            | DistFamily::HalfCauchy
            | DistFamily::Exponential
            | DistFamily::Poisson => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
            }
            DistFamily::Bernoulli => {
                self.push_unit_open_witnesses(&args[0], witnesses)?;
            }
            DistFamily::Binomial => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
                self.push_unit_open_witnesses(&args[1], witnesses)?;
            }
            DistFamily::BinomialLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
            }
            DistFamily::BetaBinomial => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
                witnesses.push(self.witness_pos_finite(&args[1])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::StudentT => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::HalfStudentT
            | DistFamily::Beta
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::Weibull
            | DistFamily::ScaledInvChiSquare
            | DistFamily::NegBinomial2
            | DistFamily::BetaPrime
            | DistFamily::Kumaraswamy
            | DistFamily::Frechet
            | DistFamily::Gompertz
            | DistFamily::InvGaussian
            | DistFamily::Pareto => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
                witnesses.push(self.witness_pos_finite(&args[1])?);
            }
            DistFamily::Uniform => {
                witnesses.push(self.witness_gt(&args[1], &args[0])?);
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_family_param_guards(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        lp: Expr,
    ) -> Result<Expr, String> {
        let mut witnesses = WitnessAccum::default();
        self.collect_family_param_witnesses(family, args, &mut witnesses)?;
        Ok(witnesses.apply(lp))
    }

    fn apply_family_support_guards(
        &mut self,
        family: DistFamily,
        x: &Expr,
        args: &[Expr],
        has_unit_u: bool,
        lp: Expr,
    ) -> Result<Expr, String> {
        let mut witnesses = WitnessAccum::default();
        self.collect_family_param_witnesses(family, args, &mut witnesses)?;

        // Guard value `x` against family support so out-of-support observations or
        // wider-support parameters always evaluate to `-inf` (`OutsideSupport`).
        match family {
            DistFamily::HalfNormal
            | DistFamily::HalfCauchy
            | DistFamily::HalfStudentT
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::ScaledInvChiSquare
            | DistFamily::BetaPrime
            | DistFamily::Frechet
            | DistFamily::Gompertz
            | DistFamily::InvGaussian => {
                witnesses.push(self.witness_pos_finite(x)?);
            }
            DistFamily::Beta | DistFamily::BetaProportion | DistFamily::Kumaraswamy
                if !has_unit_u =>
            {
                self.push_unit_open_witnesses(x, &mut witnesses)?;
            }
            DistFamily::Uniform => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &args[0])?);
                witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &args[1])?);
            }
            DistFamily::ShiftedLogNormal => {
                witnesses.push(self.witness_gt(x, &args[2])?);
            }
            DistFamily::Wiener => {
                witnesses.push(self.witness_gt(x, &args[1])?);
            }
            DistFamily::Pareto => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &args[0])?);
            }
            DistFamily::Bernoulli | DistFamily::BernoulliLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
                witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &Expr::c(1.0))?);
            }
            DistFamily::Binomial
            | DistFamily::BinomialLogit
            | DistFamily::BetaBinomial
            | DistFamily::BetaBinomialLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
                witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &args[0])?);
            }
            DistFamily::Poisson
            | DistFamily::PoissonLog
            | DistFamily::NegBinomial2
            | DistFamily::NegBinomial2Log => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
            }
            DistFamily::ZeroInflatedPoisson
            | DistFamily::ZeroInflatedNegBinomial
            | DistFamily::HurdlePoisson
            | DistFamily::HurdleNegBinomial => {
                if let Some(yv) = x.as_const() {
                    if !(yv.is_finite() && yv >= 0.0 && yv.fract() == 0.0) {
                        witnesses.push(SupportWitness::OutsideSupport);
                    }
                } else {
                    witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
                    let fl = self.builder.floor(x.clone())?;
                    witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &fl)?);
                }
            }
            _ => {}
        }
        Ok(witnesses.apply(lp))
    }

    /// Branchless overflow-free `ln(1 + z^2)` via fused [`UnOp::Log1pSq`]
    /// (pudding `cauchy_log1p_large_z_recip`).
    fn lower_log1p_sq(z: Expr) -> Expr {
        z.apply(UnOp::Log1pSq)
    }

    /// Branchless overflow-free `ln(1 + z^2 / nu)` for `nu > 0` via fused [`BinOp::Log1pSqDiv`].
    fn lower_log1p_sq_div(z: Expr, nu: Expr) -> Expr {
        z.log1p_sq_div(nu)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_scalar_dist_expr(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
        unit_u: Option<Expr>,
    ) -> Result<Expr, String> {
        match family {
            DistFamily::Cauchy => {
                let z = (x - args[0].clone()) / args[1].clone();
                let tail = Self::lower_log1p_sq(z);
                Ok(Expr::c(-LN_PI) - args[1].clone().ln() - tail)
            }
            DistFamily::HalfCauchy => {
                let z = x / args[0].clone();
                let tail = Self::lower_log1p_sq(z);
                Ok(Expr::c(LN_2 - LN_PI) - args[0].clone().ln() - tail)
            }
            DistFamily::StudentT => {
                let (nu, mu, s) = (args[0].clone(), args[1].clone(), args[2].clone());
                let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
                let half_nu = Expr::c(0.5) * nu.clone();
                let z = (x - mu) / s.clone();
                let tail = Self::lower_log1p_sq_div(z, nu.clone());
                Ok(half_p1.clone().apply(UnOp::Lgamma)
                    - half_nu.apply(UnOp::Lgamma)
                    - Expr::c(0.5 * LN_PI)
                    - Expr::c(0.5) * nu.ln()
                    - s.ln()
                    - half_p1 * tail)
            }
            DistFamily::HalfStudentT => {
                let (nu, s) = (args[0].clone(), args[1].clone());
                let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
                let half_nu = Expr::c(0.5) * nu.clone();
                let z = x / s.clone();
                let tail = Self::lower_log1p_sq_div(z, nu.clone());
                Ok(
                    Expr::c(LN_2 - 0.5 * LN_PI) + half_p1.clone().apply(UnOp::Lgamma)
                        - half_nu.apply(UnOp::Lgamma)
                        - Expr::c(0.5) * nu.ln()
                        - s.ln()
                        - half_p1 * tail,
                )
            }
            DistFamily::ExGaussian => {
                let (mu, sigma, beta) = (args[0].clone(), args[1].clone(), args[2].clone());
                let safe_sigma = self.cond_or(
                    BranchCmp::Le,
                    sigma.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    sigma,
                )?;
                let safe_beta = self.cond_or(
                    BranchCmp::Le,
                    beta.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    beta,
                )?;
                let z = self.builder.bind(&((x - mu) / safe_sigma.clone()))?;
                let k = self.builder.bind(&(safe_sigma / safe_beta.clone()))?;
                let u = self
                    .builder
                    .bind(&((k.clone() - z.clone()) * Expr::c(FRAC_1_SQRT_2)))?;
                let u_nonneg = self.cond_or(
                    BranchCmp::Lt,
                    u.clone(),
                    Expr::c(0.0),
                    Expr::c(0.0),
                    u.clone(),
                )?;
                let ln_erfcx = self.log_erfcx_nonneg_expr(&u_nonneg)?;
                let pos_lp = -(Expr::c(2.0) * safe_beta.clone()).ln()
                    - Expr::c(0.5) * z.clone().square()
                    + ln_erfcx;
                let neg_lp = -safe_beta.ln() + Expr::c(0.5) * k.clone().square()
                    - k.clone() * z.clone()
                    + (z - k).normal_lcdf();
                self.cond_or(BranchCmp::Ge, u, Expr::c(0.0), pos_lp, neg_lp)
            }
            DistFamily::GenExtremeValue => {
                let (mu, sigma, xi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let safe_sigma = self.cond_or(
                    BranchCmp::Le,
                    sigma.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    sigma,
                )?;
                let z = self.builder.bind(&((x - mu) / safe_sigma.clone()))?;
                let ez = (-z.clone()).exp();
                let z2 = z.clone().square();
                let gumbel_lp = -safe_sigma.clone().ln() - z.clone() - ez.clone()
                    + xi.clone() * (Expr::c(0.5) * z2.clone() - z.clone() - Expr::c(0.5) * z2 * ez);
                let xi_abs = self.builder.bind(&xi.clone().abs())?;
                let xi_nz = self.cond_or(
                    BranchCmp::Lt,
                    xi_abs.clone(),
                    Expr::c(1e-8),
                    Expr::c(1.0),
                    xi,
                )?;
                let scaled_z = xi_nz.clone() * z;
                let t = Expr::c(1.0) + scaled_z.clone();
                let lt = scaled_z.apply(UnOp::Ln1p);
                let gen_body = -safe_sigma.ln()
                    - (Expr::c(1.0) + Expr::c(1.0) / xi_nz.clone()) * lt.clone()
                    - (-lt / xi_nz).exp();
                let gen_lp =
                    self.guard_outside_neg_inf(BranchCmp::Le, t, Expr::c(0.0), gen_body)?;
                self.cond_or(BranchCmp::Lt, xi_abs, Expr::c(1e-8), gumbel_lp, gen_lp)
            }
            DistFamily::VonMises => {
                let (mu, kappa) = (args[0].clone(), args[1].clone());
                let kappa_nonneg = self.cond_or(
                    BranchCmp::Lt,
                    kappa.clone(),
                    Expr::c(0.0),
                    Expr::c(0.0),
                    kappa.clone(),
                )?;
                let log_i0 = self.log_bessel_i0_expr(kappa_nonneg)?;
                Ok(Expr::c(-2.0 * HALF_LN_2PI) - log_i0 + kappa * (x - mu).apply(UnOp::Cos))
            }
            DistFamily::Wiener => {
                let (alpha, tau, beta, delta) = (
                    args[0].clone(),
                    args[1].clone(),
                    args[2].clone(),
                    args[3].clone(),
                );
                let safe_alpha = self.cond_or(
                    BranchCmp::Le,
                    alpha.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    alpha,
                )?;
                let raw_elapsed = x - tau;
                let safe_elapsed = self.cond_or(
                    BranchCmp::Le,
                    raw_elapsed.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    raw_elapsed,
                )?;
                let beta_pos = self.cond_or(
                    BranchCmp::Le,
                    beta.clone(),
                    Expr::c(0.0),
                    Expr::c(0.5),
                    beta,
                )?;
                let safe_beta = self.cond_or(
                    BranchCmp::Ge,
                    beta_pos.clone(),
                    Expr::c(1.0),
                    Expr::c(0.5),
                    beta_pos,
                )?;
                let t_star = self
                    .builder
                    .bind(&(safe_elapsed.clone() / safe_alpha.clone().square()))?;
                let w = self.builder.bind(&(Expr::c(1.0) - safe_beta))?;
                let log_f0 = self.wiener_f0_log_expr(t_star, w.clone())?;
                Ok(log_f0 + delta.clone() * safe_alpha.clone() * w
                    - Expr::c(0.5) * delta.square() * safe_elapsed
                    - Expr::c(2.0) * safe_alpha.ln())
            }
            DistFamily::Beta => {
                let (a, b) = (args[0].clone(), args[1].clone());
                let (ln_x, ln_1mx) = if let Some(u) = unit_u {
                    (-(-u.clone()).softplus(), -u.softplus())
                } else {
                    (x.clone().ln(), (-x).apply(UnOp::Ln1p))
                };
                // Exact graph-node identity simplification for Beta-proportion regression
                // `beta(kappa * p, kappa * (1 - p))`: hoists `lgamma(kappa)` outside observation
                // plates ONLY when both `p` terms are the exact same hash-consed DAG node.
                // Both `a` and `b` still pass through `AssertPosFinite` and `-lgamma(a) - lgamma(b)`.
                let a_plus_b = self
                    .builder
                    .complement_mul_sum(&a, &b)?
                    .unwrap_or_else(|| a.clone() + b.clone());
                Ok(a_plus_b.apply(UnOp::Lgamma)
                    - a.clone().apply(UnOp::Lgamma)
                    - b.clone().apply(UnOp::Lgamma)
                    + (a - Expr::c(1.0)) * ln_x
                    + (b - Expr::c(1.0)) * ln_1mx)
            }
            DistFamily::BetaProportion => {
                let (mu, kappa) = (args[0].clone(), args[1].clone());
                let (ln_x, ln_1mx) = if let Some(u) = unit_u {
                    (-(-u.clone()).softplus(), -u.softplus())
                } else {
                    (x.clone().ln(), (-x).apply(UnOp::Ln1p))
                };
                let alpha = self.builder.bind(&(mu.clone() * kappa.clone()))?;
                let beta = self.builder.bind(&((Expr::c(1.0) - mu) * kappa.clone()))?;
                Ok(kappa.apply(UnOp::Lgamma)
                    - alpha.clone().apply(UnOp::Lgamma)
                    - beta.clone().apply(UnOp::Lgamma)
                    + (alpha - Expr::c(1.0)) * ln_x
                    + (beta - Expr::c(1.0)) * ln_1mx)
            }
            DistFamily::Pareto => {
                let (m, alpha) = (args[0].clone(), args[1].clone());
                let log_ratio = self.pareto_log_ratio_expr(&x, &m)?;
                Ok(alpha.clone().ln() - m.ln() - (alpha + Expr::c(1.0)) * log_ratio)
            }
            DistFamily::Gumbel => {
                let (mu, beta) = (args[0].clone(), args[1].clone());
                let z = self.builder.bind(&((x - mu) / beta.clone()))?;
                let body = -(z.clone() + (-z.clone()).exp()) - beta.ln();
                self.cond_or(
                    BranchCmp::Ge,
                    z,
                    Expr::c(-f64::MAX.ln()),
                    body,
                    Expr::c(f64::NEG_INFINITY),
                )
            }
            DistFamily::ZeroInflatedPoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let log_1m_theta = self.builder.bind(&(-theta.clone()).apply(UnOp::Ln1p))?;
                let zero_lp = theta
                    .ln()
                    .log_add_exp(log_1m_theta.clone() - lambda.clone());
                let pos_lp = log_1m_theta + x.clone() * lambda.clone().ln()
                    - lambda
                    - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            DistFamily::NegBinomial2 => {
                if let Some(yv) = x.as_const()
                    && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
                {
                    return Err(format!(
                        "neg_binomial_2 observation must be a non-negative integer, got {yv}"
                    ));
                }
                let (mu, phi) = (args[0].clone(), args[1].clone());
                let log_p0 = self.lower_nb2_log_p0(mu.clone(), phi.clone())?;
                self.lower_nb2_log_pmf_with_log_p0(x, mu, phi, log_p0)
            }
            DistFamily::NegBinomial2Log => {
                if let Some(yv) = x.as_const()
                    && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
                {
                    return Err(format!(
                        "neg_binomial_2_log observation must be a non-negative integer, got {yv}"
                    ));
                }
                let (eta, phi) = (args[0].clone(), args[1].clone());
                self.lower_nb2_log_pmf_log_mu(x, eta, phi)
            }
            DistFamily::ZeroInflatedNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let log_1m_theta = self.builder.bind(&(-theta.clone()).apply(UnOp::Ln1p))?;
                let log_p0 = self.lower_nb2_log_p0(mu.clone(), phi.clone())?;
                let zero_lp = theta
                    .ln()
                    .log_add_exp(log_1m_theta.clone() + log_p0.clone());
                if x.as_const().is_some_and(|xv| xv <= 0.0) {
                    return Ok(zero_lp);
                }
                let nb2_lp = self.lower_nb2_log_pmf_with_log_p0(x.clone(), mu, phi, log_p0)?;
                let pos_lp = log_1m_theta + nb2_lp;
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            DistFamily::HurdlePoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let zero_lp = theta.clone().ln();
                let log_1m_p0 = Expr::c(0.0).log_diff_exp(-lambda.clone());
                let pos_lp = (-theta).apply(UnOp::Ln1p) + x.clone() * lambda.clone().ln()
                    - lambda
                    - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                    - log_1m_p0;
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            DistFamily::HurdleNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let zero_lp = theta.clone().ln();
                if x.as_const().is_some_and(|xv| xv <= 0.0) {
                    return Ok(zero_lp);
                }
                let log_p0 = self.lower_nb2_log_p0(mu.clone(), phi.clone())?;
                let log_1m_p0 = Expr::c(0.0).log_diff_exp(log_p0.clone());
                let nb2_lp = self.lower_nb2_log_pmf_with_log_p0(x.clone(), mu, phi, log_p0)?;
                let pos_lp = (-theta).apply(UnOp::Ln1p) + (nb2_lp - log_1m_p0);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            _ => scalar_dist_expr(family, x, args, unit_u),
        }
    }

    /// Overflow-safe, cancellation-free `ln(1 + num / den)` for `num > 0, den > 0` with exact AD.
    fn lower_log1p_ratio(&mut self, num: Expr, den: Expr) -> Result<Expr, String> {
        let gt_branch =
            num.clone().ln() - den.clone().ln() + (den.clone() / num.clone()).apply(UnOp::Ln1p);
        let le_branch = (num.clone() / den.clone()).apply(UnOp::Ln1p);
        self.cond_or(BranchCmp::Gt, num, den, gt_branch, le_branch)
    }

    /// Overflow- and cancellation-free `ln(mu * phi / (mu + phi))` for `mu > 0, phi > 0`.
    fn lower_log_harmonic_sum(&mut self, mu: Expr, phi: Expr) -> Result<Expr, String> {
        let gt_branch = phi.clone().ln() - (phi.clone() / mu.clone()).apply(UnOp::Ln1p);
        let le_branch = mu.clone().ln() - (mu.clone() / phi.clone()).apply(UnOp::Ln1p);
        self.cond_or(BranchCmp::Gt, mu, phi, gt_branch, le_branch)
    }

    /// Overflow- and underflow-safe `log P(Y = 0) = -phi * ln(1 + mu / phi)` for `NegBinomial2`.
    fn lower_nb2_log_p0(&mut self, mu: Expr, phi: Expr) -> Result<Expr, String> {
        let general = self.lower_log1p_ratio(mu.clone(), phi.clone())?;
        let threshold = self.builder.bind(&(Expr::c(1e-16) * phi.clone()))?;
        self.cond_or(BranchCmp::Le, mu.clone(), threshold, -mu, -phi * general)
    }

    /// Asymptotic rising-factorial residual `lgamma(x + phi) - lgamma(phi) - x * ln(phi)`
    /// for `phi > 1e5 * max(x, 1)` (3-term expansion, `< 1e-15` error, zero `phi^2` overflow).
    fn nb2_rising_factorial_asym(x: &Expr, phi: &Expr) -> Expr {
        let a = (x.clone() - Expr::c(1.0)) / phi.clone();
        let t1 = Expr::c(0.5) * x.clone() * a.clone();
        let x_over_phi = x.clone() / phi.clone();
        let c2 = (Expr::c(2.0) * x_over_phi.clone() - Expr::c(1.0) / phi.clone()) / Expr::c(6.0);
        let c3 = x_over_phi * (a / Expr::c(6.0));
        t1 * (Expr::c(1.0) - c2 + c3)
    }

    /// Overflow- and cancellation-free `NegBinomial2` log-PMF given precomputed `log_p0`.
    fn lower_nb2_log_pmf_with_log_p0(
        &mut self,
        x: Expr,
        mu: Expr,
        phi: Expr,
        log_p0: Expr,
    ) -> Result<Expr, String> {
        if let Some(xv) = x.as_const()
            && xv == 0.0
        {
            return Ok(log_p0);
        }
        let neg_lgamma_xp1 = if let Some(xv) = x.as_const() {
            Expr::c(-lgamma(xv + 1.0))
        } else {
            -(x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
        };
        let log_harm = self.lower_log_harmonic_sum(mu.clone(), phi.clone())?;
        let log1p_phi_over_mu = self.lower_log1p_ratio(phi.clone(), mu)?;
        let rising_asym = if x.as_const().is_some_and(|xv| xv <= 1.0) {
            Expr::c(0.0)
        } else {
            Self::nb2_rising_factorial_asym(&x, &phi)
        };
        let large_phi_lp =
            rising_asym + neg_lgamma_xp1.clone() + x.clone() * log_harm + log_p0.clone();
        let small_phi_lp = ((x.clone() + phi.clone()).apply(UnOp::Lgamma)
            - phi.clone().apply(UnOp::Lgamma))
            + neg_lgamma_xp1
            - x.clone() * log1p_phi_over_mu
            + log_p0;
        let threshold = if let Some(xv) = x.as_const() {
            Expr::c(1e5 * xv.max(1.0))
        } else {
            Expr::c(1e5) * x.fmax(Expr::c(1.0))
        };
        self.cond_or(BranchCmp::Gt, phi, threshold, large_phi_lp, small_phi_lp)
    }

    /// Overflow- and cancellation-free `NegBinomial2Log` log-PMF in log-mean parameterization
    /// (`mu = exp(eta)`), avoiding `log_phi - log_add_exp(eta, log_phi)` and
    /// `lgamma(x + phi) - lgamma(phi)` cancellation while preserving exact reverse-mode AD.
    fn lower_nb2_log_pmf_log_mu(&mut self, x: Expr, eta: Expr, phi: Expr) -> Result<Expr, String> {
        let log_phi = self.builder.bind(&phi.clone().ln())?;
        let diff = self.builder.bind(&(eta.clone() - log_phi.clone()))?;
        let log_p0 = self.cond_or(
            BranchCmp::Le,
            diff.clone(),
            Expr::c(-37.0),
            -eta.clone().exp(),
            -phi.clone() * diff.clone().softplus(),
        )?;
        if let Some(xv) = x.as_const()
            && xv == 0.0
        {
            return Ok(log_p0);
        }
        let neg_lgamma_xp1 = if let Some(xv) = x.as_const() {
            Expr::c(-lgamma(xv + 1.0))
        } else {
            -(x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
        };
        let log_harm = self.cond_or(
            BranchCmp::Gt,
            eta.clone(),
            log_phi.clone(),
            log_phi - (-diff.clone()).softplus(),
            eta - diff.clone().softplus(),
        )?;
        let neg_diff_sp = self.builder.bind(&(-diff).softplus())?;
        let threshold = if let Some(xv) = x.as_const() {
            Expr::c(1e5 * xv.max(1.0))
        } else {
            Expr::c(1e5) * x.clone().fmax(Expr::c(1.0))
        };
        if let (Some(pv), Some(tv)) = (phi.as_const(), threshold.as_const()) {
            let core = if pv > tv {
                let rising_asym = if x.as_const().is_some_and(|xv| xv <= 1.0) {
                    Expr::c(0.0)
                } else {
                    Self::nb2_rising_factorial_asym(&x, &phi)
                };
                rising_asym + x * log_harm
            } else {
                ((x.clone() + phi.clone()).apply(UnOp::Lgamma) - phi.apply(UnOp::Lgamma))
                    - x * neg_diff_sp
            };
            return Ok(core + neg_lgamma_xp1 + log_p0);
        }
        // Capture `x` as a column input rather than baking per-observation constants into the
        // branch bytecode so every positive count across a plate fuses into a single batched
        // `CondBranch` (`scalar_count == 0`, O(1) batches regardless of distinct `y[i]` values).
        let captured = [phi.clone(), x, log_harm, neg_diff_sp];
        let s_phi = Expr::slot(0);
        let s_x = Expr::slot(1);
        let s_log_harm = Expr::slot(2);
        let s_neg_diff_sp = Expr::slot(3);
        let large_phi_core =
            Self::nb2_rising_factorial_asym(&s_x, &s_phi) + s_x.clone() * s_log_harm;
        let small_phi_core = ((s_x.clone() + s_phi.clone()).apply(UnOp::Lgamma)
            - s_phi.apply(UnOp::Lgamma))
            - s_x * s_neg_diff_sp;
        let core = self
            .builder
            .cond_branch(
                BranchCmp::Gt,
                phi,
                threshold,
                &captured,
                &[large_phi_core],
                &[small_phi_core],
            )?
            .into_iter()
            .next()
            .unwrap();
        Ok(core + neg_lgamma_xp1 + log_p0)
    }

    /// Navarro-Fuss (2009) small-time / large-time series for `ln f_0(t_star | w)`
    /// (`t_star > 0`, `w in (0, 1)`), exact to `< 1e-15` with full reverse-mode AD.
    fn wiener_f0_log_expr(&mut self, t_star: Expr, w: Expr) -> Result<Expr, String> {
        let t_small = self.cond_or(
            BranchCmp::Ge,
            t_star.clone(),
            Expr::c(0.2),
            Expr::c(0.1),
            t_star.clone(),
        )?;
        let t_large = self.cond_or(
            BranchCmp::Lt,
            t_star.clone(),
            Expr::c(0.2),
            Expr::c(0.5),
            t_star.clone(),
        )?;

        let two_t = Expr::c(2.0) * t_small.clone();
        let w2 = w.clone().square();
        let one_minus_w = Expr::c(1.0) - w.clone();

        // Small-time branch (`t_star < 0.2`): 5 paired terms reach `< 1e-30` uniformly.
        let mut small_lo_acc = w.clone();
        for k in 1_u32..=5 {
            let offset = 2.0 * f64::from(k);
            let shifted_neg = Expr::c(offset) - w.clone();
            let log_ratio = (w2.clone() - shifted_neg.square()) / two_t.clone();
            let eps = Expr::c(2.0 * offset) * w.clone() / t_small.clone();
            let pair = (Expr::c(offset) + w.clone()) * (-eps).apply(UnOp::Expm1)
                + Expr::c(2.0) * w.clone();
            small_lo_acc = small_lo_acc + log_ratio.exp() * pair;
        }
        let delta0 = Expr::c(2.0) * one_minus_w.clone() / t_small.clone();
        let mut small_hi_acc = w.clone() * (-(-delta0.clone()).apply(UnOp::Expm1))
            - Expr::c(2.0) * one_minus_w.clone() * (-delta0).exp();
        for k in 1_u32..=5 {
            let kf = f64::from(k);
            let upper = w.clone() + Expr::c(2.0 * kf);
            let log_ratio = (w2.clone() - upper.clone().square()) / two_t.clone();
            let dk = Expr::c(2.0 * (2.0 * kf + 1.0)) * one_minus_w.clone() / t_small.clone();
            let pair = upper * (-(-dk.clone()).apply(UnOp::Expm1))
                - Expr::c(2.0) * one_minus_w.clone() * (-dk).exp();
            small_hi_acc = small_hi_acc + log_ratio.exp() * pair;
        }
        let small_acc = self.cond_or(
            BranchCmp::Le,
            w.clone(),
            Expr::c(0.5),
            small_lo_acc,
            small_hi_acc,
        )?;
        let small_lp =
            Expr::c(-HALF_LN_2PI) - Expr::c(1.5) * t_small.ln() - w2 / two_t + small_acc.ln();

        // Large-time branch (`t_star >= 0.2`): 9 Fourier terms reach `< 1e-26` uniformly.
        let half_pi2 = 0.5 * PI * PI;
        let base_large = Expr::c(half_pi2) * t_large.clone();
        let mut large_lo_terms = Vec::with_capacity(9);
        let mut large_hi_terms = Vec::with_capacity(9);
        for k in 1_u32..=9 {
            let kf = f64::from(k);
            let decay = (Expr::c(-half_pi2 * (kf * kf - 1.0)) * t_large.clone()).exp();
            large_lo_terms.push(
                Expr::c(kf) * (Expr::c(kf * PI) * w.clone()).apply(UnOp::Sin) * decay.clone(),
            );
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            large_hi_terms.push(
                Expr::c(sign * kf)
                    * (Expr::c(kf * PI) * one_minus_w.clone()).apply(UnOp::Sin)
                    * decay,
            );
        }
        let large_acc = self.cond_or(
            BranchCmp::Le,
            w,
            Expr::c(0.5),
            sum_exprs(large_lo_terms),
            sum_exprs(large_hi_terms),
        )?;
        let large_lp = Expr::c(LN_PI) - base_large + large_acc.ln();

        self.cond_or(BranchCmp::Lt, t_star, Expr::c(0.2), small_lp, large_lp)
    }

    /// Lean-backed right-censored two-boundary Wiener first-passage log-survival
    /// `wiener_lccdf(y, alpha, tau, beta, delta) = ln P(T > y)` with full reverse-mode AD
    /// (Lean `NumenomicsPPL.WienerSurvival`).
    #[allow(clippy::too_many_lines)]
    fn wiener_lccdf_expr(
        &mut self,
        y: Expr,
        alpha: Expr,
        tau: Expr,
        beta: Expr,
        delta: Expr,
    ) -> Result<Expr, String> {
        let domain_witness = alpha.clone().apply(UnOp::AssertPosFinite)
            + beta.clone().apply(UnOp::AssertPosFinite)
            + (Expr::c(1.0) - beta.clone()).apply(UnOp::AssertPosFinite);
        let safe_alpha = self.cond_or(
            BranchCmp::Le,
            alpha.clone(),
            Expr::c(0.0),
            Expr::c(1.0),
            alpha,
        )?;
        let beta_pos = self.cond_or(
            BranchCmp::Le,
            beta.clone(),
            Expr::c(0.0),
            Expr::c(0.5),
            beta,
        )?;
        let safe_beta = self.cond_or(
            BranchCmp::Ge,
            beta_pos.clone(),
            Expr::c(1.0),
            Expr::c(0.5),
            beta_pos,
        )?;
        let raw_elapsed = y - tau.clone();
        let safe_elapsed = self.cond_or(
            BranchCmp::Le,
            raw_elapsed.clone(),
            Expr::c(0.0),
            Expr::c(1.0),
            raw_elapsed.clone(),
        )?;
        let u = safe_elapsed / safe_alpha.clone().square();
        let mu = delta * safe_alpha;
        let surv_pos = self.wiener_log_survival_expr(u, safe_beta, mu)?;
        let surv = self.cond_or(
            BranchCmp::Le,
            raw_elapsed,
            Expr::c(0.0),
            Expr::c(0.0),
            surv_pos,
        )?;
        let with_tau_guard =
            self.cond_or(BranchCmp::Lt, tau, Expr::c(0.0), Expr::c(f64::NAN), surv)?;
        Ok(with_tau_guard + domain_witness)
    }

    /// Small-time `erfcx` drift-tilt factored series (`u < 0.25`) and overflow-free large-time
    /// shifted spectral series (`u >= 0.25`) for `ln S(u; w, mu)`.
    #[allow(clippy::too_many_lines)]
    fn wiener_log_survival_expr(&mut self, u: Expr, w: Expr, mu: Expr) -> Result<Expr, String> {
        let u_small = self.cond_or(
            BranchCmp::Ge,
            u.clone(),
            Expr::c(0.25),
            Expr::c(0.1),
            u.clone(),
        )?;
        let u_large = self.cond_or(
            BranchCmp::Lt,
            u.clone(),
            Expr::c(0.25),
            Expr::c(0.5),
            u.clone(),
        )?;

        let one_minus_w = Expr::c(1.0) - w.clone();
        let mu2 = mu.clone().square();
        let m_shift = (-(mu.clone() * w.clone())).fmax(mu.clone() * one_minus_w.clone());

        // --- Small-time branch (u < 0.25): k in -4..=4 reaches < 1e-30 uniformly ---
        let two_u = Expr::c(2.0) * u_small.clone();
        let inv_u = u_small.clone().recip();
        let inv_sqrt_2u = two_u.sqrt().recip();
        let mu_u = mu.clone() * u_small;

        // Exact cancellation-free boundary exponents:
        //   e_up0 = -(1 - w - mu*u)^2 / (2u) <= 0
        //   e_lo0 = -(w + mu*u)^2 / (2u) <= 0
        //   e_lo0 - e_up0 = (0.5 - w - mu*u) / u  (<= -0.5/u when mu*u >= 1 - w)
        //   e_up0 - e_lo0 = (mu*u + w - 0.5) / u  (<= -0.5/u when mu*u <= -w)
        // Computing boundary and shifted image exponents directly from factored squared
        // residuals avoids catastrophic cancellation of `mu*(1-w) - 0.5*mu^2*u - d^2/(2u)`
        // at tiny `u` and huge `|mu|`.
        let a_up0 = (one_minus_w.clone() - mu_u.clone()) * inv_sqrt_2u.clone();
        let a_lo0 = (w.clone() + mu_u.clone()) * inv_sqrt_2u.clone();
        let e_up0 = -a_up0.square();
        let e_lo0 = -a_lo0.square();
        let e_lo_minus_up = (Expr::c(0.5) - w.clone() - mu_u.clone()) * inv_u.clone();
        let e_up_minus_lo = (mu_u.clone() + w.clone() - Expr::c(0.5)) * inv_u.clone();

        let c_shift_pos = self.cond_or(
            BranchCmp::Ge,
            mu_u.clone(),
            one_minus_w.clone(),
            e_up0.clone(),
            Expr::c(0.0),
        )?;
        let c_shift = self.cond_or(
            BranchCmp::Le,
            mu_u.clone(),
            -w.clone(),
            e_lo0.clone(),
            c_shift_pos,
        )?;
        let e_up_shift_pos = self.cond_or(
            BranchCmp::Ge,
            mu_u.clone(),
            one_minus_w.clone(),
            Expr::c(0.0),
            e_up0,
        )?;
        let e_up_shift = self.cond_or(
            BranchCmp::Le,
            mu_u.clone(),
            -w.clone(),
            e_up_minus_lo,
            e_up_shift_pos,
        )?;
        let e_lo_shift_pos = self.cond_or(
            BranchCmp::Ge,
            mu_u.clone(),
            one_minus_w.clone(),
            e_lo_minus_up,
            e_lo0,
        )?;
        let e_lo_shift = self.cond_or(
            BranchCmp::Le,
            mu_u.clone(),
            -w.clone(),
            Expr::c(0.0),
            e_lo_shift_pos,
        )?;

        let mut small_terms = Vec::with_capacity(9);
        for k in -4_i32..=4 {
            let kf = f64::from(k);
            let two_k = 2.0 * kf;
            let d_dir_up = one_minus_w.clone() - Expr::c(two_k);
            let d_dir_lo = -w.clone() - Expr::c(two_k);
            let pref_dir = Expr::c(two_k) * mu.clone();
            // E1_dir(k) - e_up0 = -(d_dir_up^2 - (1-w)^2) / (2u) = -2k(k - (1-w)) / u <= 0
            // E0_dir(k) - e_lo0 = -(d_dir_lo^2 - w^2) / (2u)     = -2k(k + w) / u <= 0
            let delta_e1_dir = if k == 0 {
                Expr::c(0.0)
            } else {
                Expr::c(two_k) * (Expr::c(kf) - one_minus_w.clone()) * inv_u.clone()
            };
            let delta_e0_dir = if k == 0 {
                Expr::c(0.0)
            } else {
                Expr::c(two_k) * (Expr::c(kf) + w.clone()) * inv_u.clone()
            };
            let dir = self.wiener_erfcx_pair_expr(
                d_dir_up,
                d_dir_lo,
                pref_dir,
                delta_e1_dir,
                delta_e0_dir,
                &mu_u,
                &inv_sqrt_2u,
                &e_up_shift,
                &e_lo_shift,
                &c_shift,
            )?;

            let d_img_up = w.clone() + Expr::c(1.0 - two_k);
            let d_img_lo = w.clone() - Expr::c(two_k);
            let pref_img = Expr::c(2.0) * (Expr::c(kf) - w.clone()) * mu.clone();
            // E1_img(k) - e_up0 = -(d_img_up^2 - (1-w)^2) / (2u) = -2(k - 1)(k - w) / u <= 0
            // E0_img(k) - e_lo0 = -(d_img_lo^2 - w^2) / (2u)     = -2k(k - w) / u <= 0
            let delta_e1_img = if k == 1 {
                Expr::c(0.0)
            } else {
                Expr::c(2.0 * (kf - 1.0)) * (Expr::c(kf) - w.clone()) * inv_u.clone()
            };
            let delta_e0_img = if k == 0 {
                Expr::c(0.0)
            } else {
                Expr::c(two_k) * (Expr::c(kf) - w.clone()) * inv_u.clone()
            };
            let img = self.wiener_erfcx_pair_expr(
                d_img_up,
                d_img_lo,
                pref_img,
                delta_e1_img,
                delta_e0_img,
                &mu_u,
                &inv_sqrt_2u,
                &e_up_shift,
                &e_lo_shift,
                &c_shift,
            )?;

            small_terms.push(dir - img);
        }
        let small_lp = c_shift + sum_exprs(small_terms).ln();

        // --- Large-time branch (u >= 0.25): 9 shifted spectral modes reach < 1e-42 ---
        let half_pi2 = 0.5 * PI * PI;
        let exp_lo = (-(mu.clone() * w.clone()) - m_shift.clone()).exp();
        let exp_hi = (mu * one_minus_w.clone() - m_shift.clone()).exp();
        let bracket_odd = exp_lo.clone() + exp_hi.clone();
        let bracket_even = exp_lo - exp_hi;

        let mut large_lo_terms = Vec::with_capacity(9);
        let mut large_hi_terms = Vec::with_capacity(9);
        for k in 1_u32..=9 {
            let kf = f64::from(k);
            let k_pi = kf * PI;
            let decay = (Expr::c(-half_pi2 * (kf * kf - 1.0)) * u_large.clone()).exp();
            let denom = mu2.clone() + Expr::c(k_pi * k_pi);
            let bracket = if k % 2 == 1 {
                bracket_odd.clone()
            } else {
                bracket_even.clone()
            };
            let coeff = (Expr::c(2.0 * k_pi) * bracket * decay) / denom;
            large_lo_terms.push(coeff.clone() * (Expr::c(k_pi) * w.clone()).apply(UnOp::Sin));
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            large_hi_terms.push(
                Expr::c(sign) * coeff * (Expr::c(k_pi) * one_minus_w.clone()).apply(UnOp::Sin),
            );
        }
        let large_acc = self.cond_or(
            BranchCmp::Le,
            w,
            Expr::c(0.5),
            sum_exprs(large_lo_terms),
            sum_exprs(large_hi_terms),
        )?;
        let large_lp = m_shift - Expr::c(0.5) * (mu2 + Expr::c(PI * PI)) * u_large + large_acc.ln();

        self.cond_or(BranchCmp::Lt, u, Expr::c(0.25), small_lp, large_lp)
    }

    #[allow(clippy::too_many_arguments)]
    fn wiener_erfcx_pair_expr(
        &mut self,
        d1: Expr,
        d0: Expr,
        pref: Expr,
        delta_e1: Expr,
        delta_e0: Expr,
        mu_u: &Expr,
        inv_sqrt_2u: &Expr,
        e_up_shift: &Expr,
        e_lo_shift: &Expr,
        c_shift: &Expr,
    ) -> Result<Expr, String> {
        let a1 = (d1 - mu_u.clone()) * inv_sqrt_2u.clone();
        let a0 = (d0 - mu_u.clone()) * inv_sqrt_2u.clone();
        let e1 = e_up_shift.clone() - delta_e1;
        let e0 = e_lo_shift.clone() - delta_e0;

        // Match the outer `BranchCmp::Le` (`a1 <= 0.0 -> both_neg`) so `abs_a1 = -a1`
        // preserves the derivative sign at the exact boundary `a1 == 0.0`.
        let abs_a1 = self.cond_or(
            BranchCmp::Le,
            a1.clone(),
            Expr::c(0.0),
            -a1.clone(),
            a1.clone(),
        )?;
        let abs_a0 = self.cond_or(
            BranchCmp::Lt,
            a0.clone(),
            Expr::c(0.0),
            -a0.clone(),
            a0.clone(),
        )?;

        let ln_erfcx_a1 = self.log_erfcx_nonneg_expr(&abs_a1)?;
        let ln_erfcx_a0 = self.log_erfcx_nonneg_expr(&abs_a0)?;

        let t1 = Expr::c(0.5) * (e1 + ln_erfcx_a1).exp();
        let t0 = Expr::c(0.5) * (e0 + ln_erfcx_a0).exp();

        let both_neg = t1.clone() - t0.clone();
        let both_pos = t0.clone() - t1.clone();
        let unit = (pref - c_shift.clone()).exp();
        let straddle = unit - t1 - t0;

        let a1_pos_branch = self.cond_or(BranchCmp::Ge, a0, Expr::c(0.0), both_pos, straddle)?;
        self.cond_or(BranchCmp::Le, a1, Expr::c(0.0), both_neg, a1_pos_branch)
    }

    /// Minimax rational approximation for `ln(erfcx(u))` on `u >= 0` (max error `< 1e-15`).
    fn log_erfcx_nonneg_expr(&mut self, u: &Expr) -> Result<Expr, String> {
        const ERFCX_A_P: [f64; 9] = [
            1.0,
            1.644_894_167_916_815_6,
            1.357_243_524_582_673_5,
            6.905_315_841_111_569e-1,
            2.305_832_607_952_547e-1,
            5.022_352_302_755_958_6e-2,
            6.613_662_711_074_36e-3,
            4.091_407_375_353_481e-4,
            2.220_413_458_147_403e-11,
        ];
        const ERFCX_A_Q: [f64; 9] = [
            1.0,
            2.773_273_335_012_319_8,
            3.486_547_380_473_169_7,
            2.603_658_456_353_852,
            1.268_152_411_559_876_8,
            4.145_512_235_991_845e-1,
            8.938_219_950_729_796e-2,
            1.172_236_469_297_103_9e-2,
            7.251_850_400_003_839e-4,
        ];
        const ERFCX_B_P: [f64; 6] = [
            5.641_895_835_477_563e-1,
            1.233_570_565_336_460_2e1,
            8.597_049_790_628_853e1,
            2.210_575_617_120_144_3e2,
            1.780_687_045_242_591_2e2,
            2.023_146_812_434_916_7e1,
        ];
        const ERFCX_B_Q: [f64; 6] = [
            1.0,
            2.236_446_898_894_303e1,
            1.628_109_745_727_461_5e2,
            4.583_214_620_679_570_4e2,
            4.580_419_416_299_085e2,
            1.091_740_840_856_488_7e2,
        ];

        let horner = |coeffs: &[f64], x: &Expr| -> Expr {
            let mut acc = Expr::c(*coeffs.last().unwrap_or(&0.0));
            for &c in coeffs[..coeffs.len() - 1].iter().rev() {
                acc = acc * x.clone() + Expr::c(c);
            }
            acc
        };

        let u = self.builder.bind(u)?;
        let small_lp = (horner(&ERFCX_A_P, &u) / horner(&ERFCX_A_Q, &u)).ln();
        let s = (Expr::c(1.0) / u.clone()).square();
        let large_lp = (horner(&ERFCX_B_P, &s) / horner(&ERFCX_B_Q, &s)).ln() - u.clone().ln();
        self.cond_or(BranchCmp::Lt, u, Expr::c(4.0), small_lp, large_lp)
    }

    /// Evaluates `bessel_ive(v, x) = exp(-|x|) * I_v(x)` for a statically constant integer order `v`.
    fn bessel_ive_expr(v: &Expr, x: &Expr) -> Result<Expr, String> {
        if let (Some(cv), Some(cx)) = (v.as_const(), x.as_const()) {
            return Ok(Expr::c(numenomics_core::special::bessel_ive(cv, cx)));
        }
        let Some(cv) = v.as_const() else {
            return Err(
                "MapOp::BesselIve requires a statically constant integer order `v`".to_owned(),
            );
        };
        if !cv.is_finite() || cv.fract() != 0.0 || cv.abs() > 10_000.0 {
            return Err(format!(
                "MapOp::BesselIve requires a finite integer order `v` in [-10000, 10000], got {cv}"
            ));
        }
        #[allow(clippy::cast_possible_truncation)]
        let n = cv as i32;
        Ok(x.clone().apply(UnOp::BesselIve(n)))
    }

    /// Evaluates full-domain `erfcx(x) = exp(x^2) * erfc(x)` with exact AD (`< 1e-15`).
    fn erfcx_expr(&mut self, x: &Expr) -> Result<Expr, String> {
        let x = self.builder.bind(x)?;
        // Guard branch inputs with `cond_or` (not `fmax`, whose tie subgradient 0.5 at x=0
        // would halve first/second derivatives at the origin).
        let u_pos = self.cond_or(
            BranchCmp::Ge,
            x.clone(),
            Expr::c(0.0),
            x.clone(),
            Expr::c(0.0),
        )?;
        let pos_val = self.log_erfcx_nonneg_expr(&u_pos)?.exp();
        let u_neg = self.cond_or(
            BranchCmp::Lt,
            x.clone(),
            Expr::c(0.0),
            -x.clone(),
            Expr::c(0.0),
        )?;
        let neg_erfcx_abs = self.log_erfcx_nonneg_expr(&u_neg)?.exp();
        let neg_val = Expr::c(2.0) * x.clone().square().exp() - neg_erfcx_abs;
        self.cond_or(BranchCmp::Ge, x, Expr::c(0.0), pos_val, neg_val)
    }

    /// Evaluates `ln I_0(kappa)` for `kappa >= 0` with full AD accuracy (`< 1e-14`).
    fn log_bessel_i0_expr(&mut self, kappa: Expr) -> Result<Expr, String> {
        // I_0 is an even function: I_0(-x) = I_0(x). Bind |x| so both positive and
        // negative arguments use the exact small/asymptotic branches and signed AD.
        let ax = self.builder.bind(&kappa.clone().apply(UnOp::Abs))?;
        let horner = |coeffs: &[f64], x: &Expr| -> Expr {
            let mut acc = Expr::c(*coeffs.last().unwrap_or(&0.0));
            for &c in coeffs[..coeffs.len() - 1].iter().rev() {
                acc = acc * x.clone() + Expr::c(c);
            }
            acc
        };

        // Small-argument power series on [0, 20]: I_0(x) = sum_{k=0}^{44} (x^2 / 4)^k / (k!)^2.
        // Use `kappa.square()` directly (not `ax.square()`) so C^infinity 1st/2nd derivatives
        // at kappa = 0 are preserved instead of being zeroed by `abs'(0) = 0`.
        let mut small_coeffs = [0.0_f64; 45];
        small_coeffs[0] = 1.0;
        for k in 1_usize..small_coeffs.len() {
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            small_coeffs[k] = small_coeffs[k - 1] / (kf * kf);
        }
        let half_sq = Expr::c(0.25) * kappa.square();
        let small_lp = horner(&small_coeffs, &half_sq).ln();

        // Large-argument asymptotic expansion on (20, +inf):
        // ln I_0(x) = |x| - 0.5 ln(2*pi*|x|) + ln(sum_{k=0}^{16} a_k / |x|^k).
        let mut large_coeffs = [0.0_f64; 17];
        large_coeffs[0] = 1.0;
        for k in 1_usize..large_coeffs.len() {
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            let odd = 2.0 * kf - 1.0;
            large_coeffs[k] = large_coeffs[k - 1] * (odd * odd) / (8.0 * kf);
        }
        let inv = Expr::c(1.0) / ax.clone();
        let large_lp = ax.clone() - Expr::c(HALF_LN_2PI) - Expr::c(0.5) * ax.clone().ln()
            + horner(&large_coeffs, &inv).ln();

        self.cond_or(BranchCmp::Le, ax, Expr::c(20.0), small_lp, large_lp)
    }

    fn emit_modified_scalar_lp(
        &mut self,
        lp: Expr,
        modifier: Option<&DistModifier>,
    ) -> Result<(), String> {
        let final_lp = if let Some(w_expr) = modifier.and_then(DistModifier::weight_expr) {
            let w = self.lower_expr(w_expr)?.as_scalar()?.clone();
            if self.has_mi_nonfinite_data && expr_contains_nonfinite_const(&w) {
                return Err("non-finite weight in distribution modifier".to_owned());
            }
            if let Some(wv) = w.as_const() {
                if !wv.is_finite() || wv < 0.0 {
                    Expr::c(f64::NEG_INFINITY)
                } else if wv > 0.0 {
                    // Finite `w > 0` preserves `-inf` and `NaN` (`AssertPosFinite`) identically.
                    w * lp
                } else {
                    // Constant `w == 0`: preserve support/parameter guards inside `lp`.
                    let lp = self.builder.bind(&lp)?;
                    let ninf = Expr::c(f64::NEG_INFINITY);
                    self.guard_outside_neg_inf(BranchCmp::Le, lp.clone(), ninf, w * lp)?
                }
            } else {
                let lp = self.builder.bind(&lp)?;
                let ninf = Expr::c(f64::NEG_INFINITY);
                // Guard `-inf` ahead of `w * lp` so dynamic `w == 0` cannot fold
                // away support/parameter guards inside `lp` (use `Le`, not `Eq`, since
                // `-inf - -inf` is NaN).
                let weighted =
                    self.guard_outside_neg_inf(BranchCmp::Le, lp.clone(), ninf, w.clone() * lp)?;
                self.guard_outside_neg_inf(BranchCmp::Lt, w, Expr::c(0.0), weighted)?
            }
        } else {
            lp
        };
        if final_lp.as_const().is_some_and(|v| !v.is_finite()) {
            self.always_outside_support = true;
            return Ok(());
        }
        let bound = self.builder.bind(&final_lp)?;
        self.builder.add_log_density(&bound)
    }

    fn mv_normal_chol_expr(
        &mut self,
        n: usize,
        y: &[Expr],
        mu: &[Expr],
        l_packed: &[Expr],
    ) -> Result<Expr, String> {
        if mu.len() != n && mu.len() != 1 {
            return Err(format!(
                "mv_normal mean len {} incompatible with dim {n}",
                mu.len()
            ));
        }
        let mut witnesses = WitnessAccum::default();
        for i in 0..n {
            witnesses.push(self.witness_pos_finite(&l_packed[packed_lower_idx(i, i)])?);
        }
        if witnesses.outside {
            return Ok(Expr::c(f64::NEG_INFINITY));
        }
        let diff: Vec<Expr> = (0..n)
            .map(|i| {
                let mu_i = if mu.len() == 1 { &mu[0] } else { &mu[i] };
                y[i].clone() - mu_i.clone()
            })
            .collect();
        let z = self.builder.solve_lower(n, l_packed, &diff)?;
        let quad = sum_exprs(z.into_iter().map(Expr::square).collect());
        let log_det = sum_exprs(
            (0..n)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        );
        #[allow(clippy::cast_precision_loss)]
        let lp =
            witnesses.apply(Expr::c(-0.5) * quad - log_det - Expr::c((n as f64) * HALF_LN_2PI));
        self.builder.bind(&lp)
    }

    /// Tail-stable `log F_Cauchy(z)` via reciprocal symmetry `atan(u) + atan(1/u) = pi / 2`:
    /// - `|z| <= 1`: `log(0.5 + atan(z) / pi)` (no cancellation, `F(z) in [1/4, 3/4]`)
    /// - `z < -1`: `log(atan(-1 / z)) - log(pi)` (vanishing tail, no underflow or cancellation)
    /// - `z > 1`: `log1p(-atan(1 / z) / pi)` (near-1 tail, no cancellation)
    ///
    /// Guarded with `cond_or` so each branch only executes in its own domain (no untaken
    /// `1/0` or `log(0)` evaluation or AD adjoint contamination).
    fn cauchy_lcdf_expr(&mut self, z: &Expr) -> Result<Expr, String> {
        let z = self.builder.bind(z)?;
        let inv_pi = Expr::c(1.0 / PI);
        let mid = (Expr::c(0.5) + z.clone().apply(UnOp::Atan) * inv_pi.clone()).ln();
        let neg_tail = (-z.clone()).apply(UnOp::Recip).apply(UnOp::Atan).ln() - Expr::c(PI.ln());
        let pos_tail =
            (-(z.clone().apply(UnOp::Recip).apply(UnOp::Atan) * inv_pi)).apply(UnOp::Ln1p);
        let mid_only = self.cond_or(
            BranchCmp::Gt,
            z.clone().abs(),
            Expr::c(1.0),
            Expr::c(0.0),
            mid,
        )?;
        let neg_or_mid =
            self.cond_or(BranchCmp::Lt, z.clone(), Expr::c(-1.0), neg_tail, mid_only)?;
        self.cond_or(BranchCmp::Gt, z, Expr::c(1.0), pos_tail, neg_or_mid)
    }

    /// Tail-stable `log F_Laplace(z)` and `log S_Laplace(z)` with `cond_or` branch isolation
    /// so `exp(+|z|)` never overflows on untaken branches.
    fn laplace_lcdf_expr(&mut self, z: &Expr) -> Result<Expr, String> {
        let z = self.builder.bind(z)?;
        let neg_half = Expr::c(-LN_2) + z.clone();
        let pos_half = (Expr::c(-0.5) * (-z.clone()).exp()).apply(UnOp::Ln1p);
        self.cond_or(BranchCmp::Le, z, Expr::c(0.0), neg_half, pos_half)
    }

    /// Natural support classification for support-aware CDF/CCDF clamping.
    fn family_cdf_support(family: DistFamily, args: &[Expr]) -> Option<CdfSupport> {
        match family {
            DistFamily::Normal
            | DistFamily::StudentT
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel => Some(CdfSupport::Unbounded),
            DistFamily::HalfNormal
            | DistFamily::HalfCauchy
            | DistFamily::HalfStudentT
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::Frechet
            | DistFamily::Gompertz => Some(CdfSupport::LowerBounded(Expr::c(0.0))),
            DistFamily::Pareto => Some(CdfSupport::LowerBounded(args[0].clone())),
            DistFamily::ShiftedLogNormal => Some(CdfSupport::LowerBounded(args[2].clone())),
            DistFamily::Beta | DistFamily::BetaProportion => {
                Some(CdfSupport::Bounded(Expr::c(0.0), Expr::c(1.0)))
            }
            DistFamily::Uniform => Some(CdfSupport::Bounded(args[0].clone(), args[1].clone())),
            DistFamily::Poisson
            | DistFamily::NegBinomial2
            | DistFamily::ZeroInflatedPoisson
            | DistFamily::ZeroInflatedNegBinomial
            | DistFamily::HurdlePoisson
            | DistFamily::HurdleNegBinomial => Some(CdfSupport::DiscreteNonNeg),
            DistFamily::Binomial => Some(CdfSupport::DiscreteBounded(args[0].clone())),
            _ => None,
        }
    }

    /// Raw `log F(x)` assuming `x` is strictly inside the family's open natural support
    /// (or for discrete families, `x` is integer `k >= 0` and for `Binomial`, `k < n`).
    #[allow(clippy::too_many_lines)]
    fn scalar_dist_lcdf_raw(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        match family {
            DistFamily::Normal => Ok(((x - args[0].clone()) / args[1].clone()).normal_lcdf()),
            DistFamily::HalfNormal => {
                let z = self.builder.bind(&(x / args[0].clone()))?;
                let small = (z.clone() * Expr::c(FRAC_1_SQRT_2)).apply(UnOp::Erf).ln();
                let large = Expr::c(0.0).log_diff_exp(Expr::c(LN_2) + (-z.clone()).normal_lcdf());
                self.cond_or(BranchCmp::Lt, z, Expr::c(1.0), small, large)
            }
            DistFamily::StudentT => {
                self.builder
                    .student_t_lccdf(-x, args[0].clone(), -args[1].clone(), args[2].clone())
            }
            DistFamily::HalfStudentT => {
                self.builder
                    .half_student_t_lcdf(x, args[0].clone(), args[1].clone())
            }
            DistFamily::Cauchy => {
                let z = (x - args[0].clone()) / args[1].clone();
                self.cauchy_lcdf_expr(&z)
            }
            DistFamily::HalfCauchy => {
                let z = self.builder.bind(&(x / args[0].clone()))?;
                let two_over_pi = Expr::c(2.0 / PI);
                let small = (z.clone().apply(UnOp::Atan) * two_over_pi.clone()).ln();
                let large = (-(z.clone().apply(UnOp::Recip).apply(UnOp::Atan) * two_over_pi))
                    .apply(UnOp::Ln1p);
                self.cond_or(BranchCmp::Le, z, Expr::c(1.0), small, large)
            }
            DistFamily::Laplace => {
                let z = (x - args[0].clone()) / args[1].clone();
                self.laplace_lcdf_expr(&z)
            }
            DistFamily::Uniform => {
                Ok(((x - args[0].clone()) / (args[1].clone() - args[0].clone())).ln())
            }
            DistFamily::Exponential => {
                let neg_rx = -(args[0].clone() * x);
                Ok(Expr::c(0.0).log_diff_exp(neg_rx))
            }
            DistFamily::Gamma => self
                .builder
                .log_gamma_p(args[0].clone(), args[1].clone() * x),
            DistFamily::InvGamma => self
                .builder
                .log_gamma_q(args[0].clone(), args[1].clone() / x),
            DistFamily::Beta => self
                .builder
                .log_inc_beta(args[0].clone(), args[1].clone(), x),
            DistFamily::BetaProportion => {
                let alpha = args[0].clone() * args[1].clone();
                let beta = (Expr::c(1.0) - args[0].clone()) * args[1].clone();
                self.builder.log_inc_beta(alpha, beta, x)
            }
            DistFamily::Logistic => {
                let z = (x - args[0].clone()) / args[1].clone();
                Ok(-(-z).softplus())
            }
            DistFamily::Gumbel => {
                let z = self
                    .builder
                    .bind(&((x - args[0].clone()) / args[1].clone()))?;
                self.cond_or(
                    BranchCmp::Ge,
                    z.clone(),
                    Expr::c(-f64::MAX.ln()),
                    -(-z).exp(),
                    Expr::c(f64::NEG_INFINITY),
                )
            }
            DistFamily::ZeroInflatedPoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let p_lcdf = self.builder.log_gamma_q(x + Expr::c(1.0), lambda)?;
                Ok(theta
                    .clone()
                    .ln()
                    .log_add_exp((-theta).apply(UnOp::Ln1p) + p_lcdf))
            }
            DistFamily::ZeroInflatedNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let p_lcdf =
                    self.builder
                        .log_inc_beta_ratio(phi.clone(), x + Expr::c(1.0), phi, mu)?;
                Ok(theta
                    .clone()
                    .ln()
                    .log_add_exp((-theta).apply(UnOp::Ln1p) + p_lcdf))
            }
            DistFamily::HurdlePoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let p_lccdf = self
                    .builder
                    .log_gamma_p(x.clone() + Expr::c(1.0), lambda.clone())?;
                let lccdf = (-theta.clone()).apply(UnOp::Ln1p) + p_lccdf
                    - Expr::c(0.0).log_diff_exp(-lambda);
                let pos_lcdf = Expr::c(0.0).log_diff_exp(lccdf);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), theta.ln(), pos_lcdf)
            }
            DistFamily::HurdleNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let p_lccdf = self.builder.log_inc_beta_ratio(
                    x.clone() + Expr::c(1.0),
                    phi.clone(),
                    mu.clone(),
                    phi.clone(),
                )?;
                let log_p0 = self.lower_nb2_log_p0(mu, phi)?;
                let lccdf = (-theta.clone()).apply(UnOp::Ln1p) + p_lccdf
                    - Expr::c(0.0).log_diff_exp(log_p0);
                let pos_lcdf = Expr::c(0.0).log_diff_exp(lccdf);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), theta.ln(), pos_lcdf)
            }
            DistFamily::LogNormal => {
                Ok(((x.ln() - args[0].clone()) / args[1].clone()).normal_lcdf())
            }
            DistFamily::ShiftedLogNormal => Ok((((x - args[2].clone()).ln() - args[0].clone())
                / args[1].clone())
            .normal_lcdf()),
            DistFamily::Weibull => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                let neg_h = -((alpha * (x / sigma).ln()).exp());
                Ok(Expr::c(0.0).log_diff_exp(neg_h))
            }
            DistFamily::Frechet => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                Ok(-((-alpha * (x / sigma).ln()).exp()))
            }
            DistFamily::Gompertz => {
                let (eta, b) = (args[0].clone(), args[1].clone());
                let neg_u = -(eta * (b * x).apply(UnOp::Expm1));
                Ok(Expr::c(0.0).log_diff_exp(neg_u))
            }
            DistFamily::Pareto => {
                let (m, alpha) = (args[0].clone(), args[1].clone());
                let log_ratio = self.pareto_log_ratio_expr(&x, &m)?;
                Ok(Expr::c(0.0).log_diff_exp(-(alpha * log_ratio)))
            }
            DistFamily::Poisson => self.builder.log_gamma_q(x + Expr::c(1.0), args[0].clone()),
            DistFamily::Binomial => self.builder.log_inc_beta_comp(
                x.clone() + Expr::c(1.0),
                args[0].clone() - x,
                args[1].clone(),
            ),
            DistFamily::NegBinomial2 => self.builder.log_inc_beta_ratio(
                args[1].clone(),
                x + Expr::c(1.0),
                args[1].clone(),
                args[0].clone(),
            ),
            other => Err(format!(
                "lcdf for `{}` is not yet supported in CompiledDensity lowering",
                other.as_str()
            )),
        }
    }

    /// Raw `log(1 - F(x))` assuming `x` is strictly inside the family's open natural support
    /// (or for discrete families, `x` is integer `k >= 0` and for `Binomial`, `k < n`).
    #[allow(clippy::too_many_lines)]
    fn scalar_dist_lccdf_raw(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        match family {
            DistFamily::Normal => Ok(((x - args[0].clone()) / args[1].clone()).normal_lccdf()),
            DistFamily::HalfNormal => Ok(Expr::c(LN_2) + (-(x / args[0].clone())).normal_lcdf()),
            DistFamily::StudentT => {
                self.builder
                    .student_t_lccdf(x, args[0].clone(), args[1].clone(), args[2].clone())
            }
            DistFamily::HalfStudentT => {
                let lccdf = self.builder.student_t_lccdf(
                    x,
                    args[0].clone(),
                    Expr::c(0.0),
                    args[1].clone(),
                )?;
                Ok(Expr::c(LN_2) + lccdf)
            }
            DistFamily::Cauchy => {
                let neg_z = (args[0].clone() - x) / args[1].clone();
                self.cauchy_lcdf_expr(&neg_z)
            }
            DistFamily::HalfCauchy => {
                let neg_z = -(x / args[0].clone());
                let c = self.cauchy_lcdf_expr(&neg_z)?;
                Ok(Expr::c(LN_2) + c)
            }
            DistFamily::Laplace => {
                let neg_z = (args[0].clone() - x) / args[1].clone();
                self.laplace_lcdf_expr(&neg_z)
            }
            DistFamily::Uniform => {
                Ok(((args[1].clone() - x) / (args[1].clone() - args[0].clone())).ln())
            }
            DistFamily::Exponential => Ok(-(args[0].clone() * x)),
            DistFamily::Gamma => self
                .builder
                .log_gamma_q(args[0].clone(), args[1].clone() * x),
            DistFamily::InvGamma => self
                .builder
                .log_gamma_p(args[0].clone(), args[1].clone() / x),
            DistFamily::Beta => self
                .builder
                .log_inc_beta_comp(args[0].clone(), args[1].clone(), x),
            DistFamily::BetaProportion => {
                let alpha = args[0].clone() * args[1].clone();
                let beta = (Expr::c(1.0) - args[0].clone()) * args[1].clone();
                self.builder.log_inc_beta_comp(alpha, beta, x)
            }
            DistFamily::Logistic => {
                let z = (x - args[0].clone()) / args[1].clone();
                Ok(-z.softplus())
            }
            DistFamily::Gumbel => {
                let z = self
                    .builder
                    .bind(&((x - args[0].clone()) / args[1].clone()))?;
                let mid = Expr::c(0.0).log_diff_exp(-(-z.clone()).exp());
                let mid_or_hi =
                    self.cond_or(BranchCmp::Ge, z.clone(), Expr::c(37.0), -z.clone(), mid)?;
                self.cond_or(
                    BranchCmp::Lt,
                    z,
                    Expr::c(-f64::MAX.ln()),
                    Expr::c(0.0),
                    mid_or_hi,
                )
            }
            DistFamily::ZeroInflatedPoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let p_lccdf = self.builder.log_gamma_p(x + Expr::c(1.0), lambda)?;
                Ok((-theta).apply(UnOp::Ln1p) + p_lccdf)
            }
            DistFamily::ZeroInflatedNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let p_lccdf =
                    self.builder
                        .log_inc_beta_ratio(x + Expr::c(1.0), phi.clone(), mu, phi)?;
                Ok((-theta).apply(UnOp::Ln1p) + p_lccdf)
            }
            DistFamily::HurdlePoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let log_1m_theta = self.builder.bind(&(-theta).apply(UnOp::Ln1p))?;
                let p_lccdf = self
                    .builder
                    .log_gamma_p(x.clone() + Expr::c(1.0), lambda.clone())?;
                let pos_lccdf = log_1m_theta.clone() + p_lccdf - Expr::c(0.0).log_diff_exp(-lambda);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), log_1m_theta, pos_lccdf)
            }
            DistFamily::HurdleNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let log_1m_theta = self.builder.bind(&(-theta).apply(UnOp::Ln1p))?;
                let p_lccdf = self.builder.log_inc_beta_ratio(
                    x.clone() + Expr::c(1.0),
                    phi.clone(),
                    mu.clone(),
                    phi.clone(),
                )?;
                let log_p0 = self.lower_nb2_log_p0(mu, phi)?;
                let pos_lccdf = log_1m_theta.clone() + p_lccdf - Expr::c(0.0).log_diff_exp(log_p0);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), log_1m_theta, pos_lccdf)
            }
            DistFamily::LogNormal => {
                Ok(((x.ln() - args[0].clone()) / args[1].clone()).normal_lccdf())
            }
            DistFamily::ShiftedLogNormal => Ok((((x - args[2].clone()).ln() - args[0].clone())
                / args[1].clone())
            .normal_lccdf()),
            DistFamily::Weibull => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                Ok(-((alpha * (x / sigma).ln()).exp()))
            }
            DistFamily::Frechet => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                let neg_u = -((-alpha * (x / sigma).ln()).exp());
                Ok(Expr::c(0.0).log_diff_exp(neg_u))
            }
            DistFamily::Gompertz => {
                let (eta, b) = (args[0].clone(), args[1].clone());
                Ok(-(eta * (b * x).apply(UnOp::Expm1)))
            }
            DistFamily::Pareto => {
                let (m, alpha) = (args[0].clone(), args[1].clone());
                let log_ratio = self.pareto_log_ratio_expr(&x, &m)?;
                Ok(-(alpha * log_ratio))
            }
            DistFamily::Poisson => self.builder.log_gamma_p(x + Expr::c(1.0), args[0].clone()),
            DistFamily::Binomial => self.builder.log_inc_beta(
                x.clone() + Expr::c(1.0),
                args[0].clone() - x,
                args[1].clone(),
            ),
            DistFamily::NegBinomial2 => self.builder.log_inc_beta_ratio(
                x + Expr::c(1.0),
                args[1].clone(),
                args[0].clone(),
                args[1].clone(),
            ),
            other => Err(format!(
                "lccdf for `{}` is not yet supported in CompiledDensity lowering",
                other.as_str()
            )),
        }
    }

    /// Evaluates support-clamped `log F(x)` without ever executing `raw_lcdf` outside support.
    #[allow(clippy::too_many_lines)]
    fn scalar_lcdf_clamped(
        &mut self,
        family: DistFamily,
        x: &Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        let Some(support) = Self::family_cdf_support(family, args) else {
            return Err(format!(
                "lcdf for `{}` is not yet supported in CompiledDensity lowering",
                family.as_str()
            ));
        };
        let xb = self.builder.bind(x)?;
        match support {
            CdfSupport::Unbounded => self.scalar_dist_lcdf_raw(family, xb, args),
            CdfSupport::LowerBounded(lo) => {
                let lo = self.builder.bind(&lo)?;
                let x_safe = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    lo.clone() + Expr::c(1.0),
                )?;
                let raw = self.scalar_dist_lcdf_raw(family, x_safe, args)?;
                self.cond_or(BranchCmp::Le, xb, lo, Expr::c(f64::NEG_INFINITY), raw)
            }
            CdfSupport::Bounded(lo, hi) => {
                let lo = self.builder.bind(&lo)?;
                let hi = self.builder.bind(&hi)?;
                let hi_safe = self.cond_or(
                    BranchCmp::Gt,
                    hi.clone(),
                    lo.clone(),
                    hi.clone(),
                    lo.clone() + Expr::c(2.0),
                )?;
                let mid = self
                    .builder
                    .bind(&(Expr::c(0.5) * (lo.clone() + hi_safe.clone())))?;
                let x_above = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    mid.clone(),
                )?;
                let x_safe = self.cond_or(
                    BranchCmp::Lt,
                    x_above.clone(),
                    hi_safe.clone(),
                    x_above,
                    mid,
                )?;
                let raw_args = if family == DistFamily::Uniform {
                    vec![lo.clone(), hi_safe]
                } else {
                    args.to_vec()
                };
                let raw = self.scalar_dist_lcdf_raw(family, x_safe, &raw_args)?;
                let hi_clamped = self.cond_or(BranchCmp::Ge, xb.clone(), hi, Expr::c(0.0), raw)?;
                self.cond_or(
                    BranchCmp::Le,
                    xb,
                    lo,
                    Expr::c(f64::NEG_INFINITY),
                    hi_clamped,
                )
            }
            CdfSupport::DiscreteNonNeg => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let k_safe = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lcdf_raw(family, k_safe, args)?;
                self.cond_or(
                    BranchCmp::Lt,
                    k,
                    Expr::c(0.0),
                    Expr::c(f64::NEG_INFINITY),
                    raw,
                )
            }
            CdfSupport::DiscreteBounded(n) => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let n = self.builder.bind(&n)?;
                let n_safe = self.cond_or(
                    BranchCmp::Gt,
                    n.clone(),
                    Expr::c(0.0),
                    n.clone(),
                    Expr::c(1.0),
                )?;
                let k_ge0 = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let k_safe = self.cond_or(
                    BranchCmp::Lt,
                    k_ge0.clone(),
                    n_safe.clone(),
                    k_ge0,
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lcdf_raw(family, k_safe, &[n_safe, args[1].clone()])?;
                let hi_clamped = self.cond_or(BranchCmp::Ge, k.clone(), n, Expr::c(0.0), raw)?;
                self.cond_or(
                    BranchCmp::Lt,
                    k,
                    Expr::c(0.0),
                    Expr::c(f64::NEG_INFINITY),
                    hi_clamped,
                )
            }
        }
    }

    /// Evaluates support-clamped `log(1 - F(x))` without ever executing `raw_lccdf` outside support.
    #[allow(clippy::too_many_lines)]
    fn scalar_lccdf_clamped(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        if family == DistFamily::Wiener {
            return self.wiener_lccdf_expr(
                x,
                args[0].clone(),
                args[1].clone(),
                args[2].clone(),
                args[3].clone(),
            );
        }
        let Some(support) = Self::family_cdf_support(family, args) else {
            return Err(format!(
                "lccdf for `{}` is not yet supported in CompiledDensity lowering",
                family.as_str()
            ));
        };
        let xb = self.builder.bind(&x)?;
        match support {
            CdfSupport::Unbounded => self.scalar_dist_lccdf_raw(family, xb, args),
            CdfSupport::LowerBounded(lo) => {
                let lo = self.builder.bind(&lo)?;
                let x_safe = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    lo.clone() + Expr::c(1.0),
                )?;
                let raw = self.scalar_dist_lccdf_raw(family, x_safe, args)?;
                self.cond_or(BranchCmp::Le, xb, lo, Expr::c(0.0), raw)
            }
            CdfSupport::Bounded(lo, hi) => {
                let lo = self.builder.bind(&lo)?;
                let hi = self.builder.bind(&hi)?;
                let hi_safe = self.cond_or(
                    BranchCmp::Gt,
                    hi.clone(),
                    lo.clone(),
                    hi.clone(),
                    lo.clone() + Expr::c(2.0),
                )?;
                let mid = self
                    .builder
                    .bind(&(Expr::c(0.5) * (lo.clone() + hi_safe.clone())))?;
                let x_above = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    mid.clone(),
                )?;
                let x_safe = self.cond_or(
                    BranchCmp::Lt,
                    x_above.clone(),
                    hi_safe.clone(),
                    x_above,
                    mid,
                )?;
                let raw_args = if family == DistFamily::Uniform {
                    vec![lo.clone(), hi_safe]
                } else {
                    args.to_vec()
                };
                let raw = self.scalar_dist_lccdf_raw(family, x_safe, &raw_args)?;
                let hi_clamped = self.cond_or(
                    BranchCmp::Ge,
                    xb.clone(),
                    hi,
                    Expr::c(f64::NEG_INFINITY),
                    raw,
                )?;
                self.cond_or(BranchCmp::Le, xb, lo, Expr::c(0.0), hi_clamped)
            }
            CdfSupport::DiscreteNonNeg => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let k_safe = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lccdf_raw(family, k_safe, args)?;
                self.cond_or(BranchCmp::Lt, k, Expr::c(0.0), Expr::c(0.0), raw)
            }
            CdfSupport::DiscreteBounded(n) => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let n = self.builder.bind(&n)?;
                let n_safe = self.cond_or(
                    BranchCmp::Gt,
                    n.clone(),
                    Expr::c(0.0),
                    n.clone(),
                    Expr::c(1.0),
                )?;
                let k_ge0 = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let k_safe = self.cond_or(
                    BranchCmp::Lt,
                    k_ge0.clone(),
                    n_safe.clone(),
                    k_ge0,
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lccdf_raw(family, k_safe, &[n_safe, args[1].clone()])?;
                let hi_clamped =
                    self.cond_or(BranchCmp::Ge, k.clone(), n, Expr::c(f64::NEG_INFINITY), raw)?;
                self.cond_or(BranchCmp::Lt, k, Expr::c(0.0), Expr::c(0.0), hi_clamped)
            }
        }
    }

    /// Tail-switched `log(F(hi_safe) - F(lo_safe))`: uses `log_diff_exp(lccdf(lo), lccdf(hi))`
    /// in the upper half (`lcdf(lo) > -ln 2`) and `log_diff_exp(lcdf(hi), lcdf(lo))` in the
    /// lower half so neither deep lower nor deep upper tails suffer cancellation or underflow.
    fn scalar_interior_interval_log_prob(
        &mut self,
        family: DistFamily,
        lo_safe: Expr,
        hi_safe: Expr,
        args: &[Expr],
    ) -> Result<(Expr, Expr, Expr), String> {
        let l_lo = self.scalar_dist_lcdf_raw(family, lo_safe.clone(), args)?;
        let l_lo = self.builder.bind(&l_lo)?;
        let l_hi = self.scalar_dist_lcdf_raw(family, hi_safe.clone(), args)?;
        let l_hi = self.builder.bind(&l_hi)?;
        let u_lo = self.scalar_dist_lccdf_raw(family, lo_safe, args)?;
        let u_lo = self.builder.bind(&u_lo)?;
        let u_hi = self.scalar_dist_lccdf_raw(family, hi_safe, args)?;
        let u_hi = self.builder.bind(&u_hi)?;
        let upper_diff = u_lo.clone().log_diff_exp(u_hi);
        let lower_diff = l_hi.clone().log_diff_exp(l_lo.clone());
        let both = self.cond_or(BranchCmp::Gt, l_lo, Expr::c(-LN_2), upper_diff, lower_diff)?;
        Ok((both, l_hi, u_lo))
    }

    /// Evaluates support-clamped, tail-switched `log(F(hi) - F(lo))` (for one- or two-sided bounds).
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn scalar_interval_log_prob_expr(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        lo: Option<Expr>,
        hi: Option<Expr>,
    ) -> Result<Expr, String> {
        let raw = match (lo, hi) {
            (Some(lo), None) => self.scalar_lccdf_clamped(family, lo, args)?,
            (None, Some(hi)) => self.scalar_lcdf_clamped(family, &hi, args)?,
            (Some(lo), Some(hi)) => {
                let Some(support) = Self::family_cdf_support(family, args) else {
                    return Err(format!(
                        "interval CDF for `{}` is not yet supported in CompiledDensity lowering",
                        family.as_str()
                    ));
                };
                let lo_b = self.builder.bind(&lo)?;
                let hi_b = self.builder.bind(&hi)?;
                let interval_lp = match support {
                    CdfSupport::Unbounded => {
                        let (both, _, _) = self.scalar_interior_interval_log_prob(
                            family,
                            lo_b.clone(),
                            hi_b.clone(),
                            args,
                        )?;
                        both
                    }
                    CdfSupport::LowerBounded(a_min) => {
                        let a_min = self.builder.bind(&a_min)?;
                        let lo_safe = self.cond_or(
                            BranchCmp::Gt,
                            lo_b.clone(),
                            a_min.clone(),
                            lo_b.clone(),
                            a_min.clone() + Expr::c(1.0),
                        )?;
                        let hi_safe = self.cond_or(
                            BranchCmp::Gt,
                            hi_b.clone(),
                            a_min.clone(),
                            hi_b.clone(),
                            a_min.clone() + Expr::c(2.0),
                        )?;
                        let (both, l_hi, _) =
                            self.scalar_interior_interval_log_prob(family, lo_safe, hi_safe, args)?;
                        let when_hi_above =
                            self.cond_or(BranchCmp::Le, lo_b.clone(), a_min.clone(), l_hi, both)?;
                        self.cond_or(
                            BranchCmp::Le,
                            hi_b.clone(),
                            a_min,
                            Expr::c(f64::NEG_INFINITY),
                            when_hi_above,
                        )?
                    }
                    CdfSupport::Bounded(a_min, a_max) => {
                        let a_min = self.builder.bind(&a_min)?;
                        let a_max = self.builder.bind(&a_max)?;
                        let a_max_safe = self.cond_or(
                            BranchCmp::Gt,
                            a_max.clone(),
                            a_min.clone(),
                            a_max.clone(),
                            a_min.clone() + Expr::c(2.0),
                        )?;
                        let mid = self
                            .builder
                            .bind(&(Expr::c(0.5) * (a_min.clone() + a_max_safe.clone())))?;
                        let lo_gt = self.cond_or(
                            BranchCmp::Gt,
                            lo_b.clone(),
                            a_min.clone(),
                            lo_b.clone(),
                            mid.clone(),
                        )?;
                        let lo_safe = self.cond_or(
                            BranchCmp::Lt,
                            lo_gt.clone(),
                            a_max_safe.clone(),
                            lo_gt,
                            mid.clone(),
                        )?;
                        let hi_gt = self.cond_or(
                            BranchCmp::Gt,
                            hi_b.clone(),
                            a_min.clone(),
                            hi_b.clone(),
                            mid.clone(),
                        )?;
                        let hi_safe = self.cond_or(
                            BranchCmp::Lt,
                            hi_gt.clone(),
                            a_max_safe.clone(),
                            hi_gt,
                            mid,
                        )?;
                        let raw_args = if family == DistFamily::Uniform {
                            vec![a_min.clone(), a_max_safe]
                        } else {
                            args.to_vec()
                        };
                        let (both, l_hi, u_lo) = self.scalar_interior_interval_log_prob(
                            family, lo_safe, hi_safe, &raw_args,
                        )?;
                        let when_lo_below = self.cond_or(
                            BranchCmp::Ge,
                            hi_b.clone(),
                            a_max.clone(),
                            Expr::c(0.0),
                            l_hi,
                        )?;
                        let when_lo_in =
                            self.cond_or(BranchCmp::Ge, hi_b.clone(), a_max.clone(), u_lo, both)?;
                        let when_valid = self.cond_or(
                            BranchCmp::Le,
                            lo_b.clone(),
                            a_min.clone(),
                            when_lo_below,
                            when_lo_in,
                        )?;
                        let not_empty_hi = self.cond_or(
                            BranchCmp::Le,
                            hi_b.clone(),
                            a_min,
                            Expr::c(f64::NEG_INFINITY),
                            when_valid,
                        )?;
                        self.cond_or(
                            BranchCmp::Ge,
                            lo_b.clone(),
                            a_max,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_hi,
                        )?
                    }
                    CdfSupport::DiscreteNonNeg => {
                        let ka = self.builder.floor(lo_b.clone())?;
                        let ka = self.builder.bind(&ka)?;
                        let kb = self.builder.floor(hi_b.clone())?;
                        let kb = self.builder.bind(&kb)?;
                        let ka_safe = self.cond_or(
                            BranchCmp::Ge,
                            ka.clone(),
                            Expr::c(0.0),
                            ka.clone(),
                            Expr::c(0.0),
                        )?;
                        let kb_safe = self.cond_or(
                            BranchCmp::Ge,
                            kb.clone(),
                            Expr::c(0.0),
                            kb.clone(),
                            Expr::c(0.0),
                        )?;
                        let (both, l_hi, _) =
                            self.scalar_interior_interval_log_prob(family, ka_safe, kb_safe, args)?;
                        let when_kb_ge0 =
                            self.cond_or(BranchCmp::Lt, ka.clone(), Expr::c(0.0), l_hi, both)?;
                        let not_empty_kb = self.cond_or(
                            BranchCmp::Lt,
                            kb.clone(),
                            Expr::c(0.0),
                            Expr::c(f64::NEG_INFINITY),
                            when_kb_ge0,
                        )?;
                        self.cond_or(
                            BranchCmp::Le,
                            kb,
                            ka,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_kb,
                        )?
                    }
                    CdfSupport::DiscreteBounded(n) => {
                        let ka = self.builder.floor(lo_b.clone())?;
                        let ka = self.builder.bind(&ka)?;
                        let kb = self.builder.floor(hi_b.clone())?;
                        let kb = self.builder.bind(&kb)?;
                        let n = self.builder.bind(&n)?;
                        let n_safe = self.cond_or(
                            BranchCmp::Gt,
                            n.clone(),
                            Expr::c(0.0),
                            n.clone(),
                            Expr::c(1.0),
                        )?;
                        let ka_ge0 = self.cond_or(
                            BranchCmp::Ge,
                            ka.clone(),
                            Expr::c(0.0),
                            ka.clone(),
                            Expr::c(0.0),
                        )?;
                        let ka_safe = self.cond_or(
                            BranchCmp::Lt,
                            ka_ge0.clone(),
                            n_safe.clone(),
                            ka_ge0,
                            Expr::c(0.0),
                        )?;
                        let kb_ge0 = self.cond_or(
                            BranchCmp::Ge,
                            kb.clone(),
                            Expr::c(0.0),
                            kb.clone(),
                            Expr::c(0.0),
                        )?;
                        let kb_safe = self.cond_or(
                            BranchCmp::Lt,
                            kb_ge0.clone(),
                            n_safe.clone(),
                            kb_ge0,
                            Expr::c(0.0),
                        )?;
                        let safe_args = [n_safe, args[1].clone()];
                        let (both, l_hi, u_lo) = self.scalar_interior_interval_log_prob(
                            family, ka_safe, kb_safe, &safe_args,
                        )?;
                        let when_ka_neg =
                            self.cond_or(BranchCmp::Ge, kb.clone(), n.clone(), Expr::c(0.0), l_hi)?;
                        let when_ka_in =
                            self.cond_or(BranchCmp::Ge, kb.clone(), n.clone(), u_lo, both)?;
                        let when_valid = self.cond_or(
                            BranchCmp::Lt,
                            ka.clone(),
                            Expr::c(0.0),
                            when_ka_neg,
                            when_ka_in,
                        )?;
                        let not_empty_kb = self.cond_or(
                            BranchCmp::Lt,
                            kb.clone(),
                            Expr::c(0.0),
                            Expr::c(f64::NEG_INFINITY),
                            when_valid,
                        )?;
                        let not_empty_ka = self.cond_or(
                            BranchCmp::Ge,
                            ka.clone(),
                            n,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_kb,
                        )?;
                        self.cond_or(
                            BranchCmp::Le,
                            kb,
                            ka,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_ka,
                        )?
                    }
                };
                // Enforce `hi > lo` AND finiteness of both endpoints via `witness_gt(hi, lo)`
                // (branchless `AssertPosFinite`, rejecting `(+inf, finite)`, `(finite, -inf)`,
                // `(+inf, -inf)`, and `hi <= lo` without adding a `CondBranch`).
                let mut w = WitnessAccum::default();
                w.push(self.witness_gt(&hi_b, &lo_b)?);
                w.apply(interval_lp)
            }
            (None, None) => return Err("empty censoring bounds".into()),
        };
        if family == DistFamily::Wiener {
            let mut witnesses = WitnessAccum::default();
            witnesses.push(self.witness_pos_finite(&args[0])?);
            // Survival convention allows `tau == 0.0` (only `tau < 0.0` is outside support).
            witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[1], &Expr::c(0.0))?);
            self.push_unit_open_witnesses(&args[2], &mut witnesses)?;
            return Ok(witnesses.apply(raw));
        }
        self.apply_family_param_guards(family, args, raw)
    }

    fn lower_bound_scalar(&mut self, eid: ExprId) -> Result<Expr, String> {
        let e = self.lower_expr(eid)?.as_scalar()?.clone();
        if self.has_mi_nonfinite_data && expr_contains_nonfinite_const(&e) {
            return Err("non-finite censoring/truncation bound in modifier".to_owned());
        }
        Ok(e)
    }

    fn scalar_cens_logp(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        bounds: &Bounds,
    ) -> Result<Expr, String> {
        let lo = match bounds.lo {
            Some(eid) => Some(self.lower_bound_scalar(eid)?),
            None => None,
        };
        let hi = match bounds.hi {
            Some(eid) => Some(self.lower_bound_scalar(eid)?),
            None => None,
        };
        self.scalar_interval_log_prob_expr(family, args, lo, hi)
    }

    fn scalar_trunc_log_norm(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        bounds: &Bounds,
    ) -> Result<Expr, String> {
        if family == DistFamily::Wiener {
            return Err(
                "truncation (`| trunc(...)`) is not supported for defective upper-boundary `wiener`; use right-censoring `| cens(lo, _)` or `wiener_lccdf(...)`".into(),
            );
        }
        let lo = match bounds.lo {
            Some(eid) => {
                let raw = self.lower_bound_scalar(eid)?;
                if family.is_discrete() {
                    Some(self.builder.ceil(raw)? - Expr::c(1.0))
                } else {
                    Some(raw)
                }
            }
            None => None,
        };
        let hi = match bounds.hi {
            Some(eid) => {
                let raw = self.lower_bound_scalar(eid)?;
                if family.is_discrete() {
                    Some(self.builder.floor(raw)?)
                } else {
                    Some(raw)
                }
            }
            None => None,
        };
        self.scalar_interval_log_prob_expr(family, args, lo, hi)
    }
}

/// Natural support geometry of a scalar distribution for CDF/CCDF boundary clamping.
enum CdfSupport {
    Unbounded,
    LowerBounded(Expr),
    Bounded(Expr, Expr),
    DiscreteNonNeg,
    DiscreteBounded(Expr),
}

#[allow(clippy::too_many_lines)]
fn scalar_dist_expr(
    family: DistFamily,
    x: Expr,
    args: &[Expr],
    unit_u: Option<Expr>,
) -> Result<Expr, String> {
    match family {
        DistFamily::Normal => {
            let z = (x - args[0].clone()) / args[1].clone();
            Ok(Expr::c(-HALF_LN_2PI) - args[1].clone().ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::HalfNormal => {
            let z = x / args[0].clone();
            Ok(Expr::c(LN_2 - HALF_LN_2PI) - args[0].clone().ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::Cauchy => {
            let z = (x - args[0].clone()) / args[1].clone();
            Ok(Expr::c(-LN_PI) - args[1].clone().ln() - z.square().apply(UnOp::Ln1p))
        }
        DistFamily::HalfCauchy => {
            let z = x / args[0].clone();
            Ok(Expr::c(LN_2 - LN_PI) - args[0].clone().ln() - z.square().apply(UnOp::Ln1p))
        }
        DistFamily::Exponential => Ok(args[0].clone().ln() - args[0].clone() * x),
        DistFamily::StudentT => {
            let (nu, mu, s) = (args[0].clone(), args[1].clone(), args[2].clone());
            let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
            let half_nu = Expr::c(0.5) * nu.clone();
            let z = (x - mu) / s.clone();
            Ok(half_p1.clone().apply(UnOp::Lgamma)
                - half_nu.apply(UnOp::Lgamma)
                - Expr::c(0.5 * LN_PI)
                - Expr::c(0.5) * nu.clone().ln()
                - s.ln()
                - half_p1 * (z.square() / nu).apply(UnOp::Ln1p))
        }
        DistFamily::HalfStudentT => {
            let (nu, s) = (args[0].clone(), args[1].clone());
            let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
            let half_nu = Expr::c(0.5) * nu.clone();
            let z = x / s.clone();
            Ok(
                Expr::c(LN_2 - 0.5 * LN_PI) + half_p1.clone().apply(UnOp::Lgamma)
                    - half_nu.apply(UnOp::Lgamma)
                    - Expr::c(0.5) * nu.clone().ln()
                    - s.ln()
                    - half_p1 * (z.square() / nu).apply(UnOp::Ln1p),
            )
        }
        DistFamily::Beta => {
            let (a, b) = (args[0].clone(), args[1].clone());
            let (ln_x, ln_1mx) = if let Some(u) = unit_u {
                (-(-u.clone()).softplus(), -u.softplus())
            } else {
                (x.clone().ln(), (-x).apply(UnOp::Ln1p))
            };
            Ok((a.clone() + b.clone()).apply(UnOp::Lgamma)
                - a.clone().apply(UnOp::Lgamma)
                - b.clone().apply(UnOp::Lgamma)
                + (a - Expr::c(1.0)) * ln_x
                + (b - Expr::c(1.0)) * ln_1mx)
        }
        DistFamily::Kumaraswamy => {
            let (a, b) = (args[0].clone(), args[1].clone());
            let ln_x = if let Some(u) = unit_u {
                -(-u).softplus()
            } else {
                x.ln()
            };
            let ln_1mxa = Expr::c(0.0).log_diff_exp(a.clone() * ln_x.clone());
            Ok(a.clone().ln()
                + b.clone().ln()
                + (a - Expr::c(1.0)) * ln_x
                + (b - Expr::c(1.0)) * ln_1mxa)
        }
        DistFamily::Gamma => {
            let (a, b) = (args[0].clone(), args[1].clone());
            Ok(a.clone() * b.clone().ln() - a.clone().apply(UnOp::Lgamma)
                + (a - Expr::c(1.0)) * x.clone().ln()
                - b * x)
        }
        DistFamily::InvGamma => {
            let (a, b) = (args[0].clone(), args[1].clone());
            Ok(a.clone() * b.clone().ln()
                - a.clone().apply(UnOp::Lgamma)
                - (a + Expr::c(1.0)) * x.clone().ln()
                - b / x)
        }
        DistFamily::LogNormal => {
            let lx = x.ln();
            let z = (lx.clone() - args[0].clone()) / args[1].clone();
            Ok(-lx - Expr::c(HALF_LN_2PI) - args[1].clone().ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::Uniform => Ok(-(args[1].clone() - args[0].clone()).ln()),
        DistFamily::Bernoulli => {
            #[allow(clippy::float_cmp)]
            if let Some(yv) = x.as_const()
                && yv != 0.0
                && yv != 1.0
            {
                return Err(format!("bernoulli observation must be 0 or 1, got {yv}"));
            }
            let p = args[0].clone();
            Ok(x.clone() * p.clone().ln() + (Expr::c(1.0) - x) * (-p).apply(UnOp::Ln1p))
        }
        DistFamily::BernoulliLogit => {
            #[allow(clippy::float_cmp)]
            if let Some(yv) = x.as_const()
                && yv != 0.0
                && yv != 1.0
            {
                return Err(format!(
                    "bernoulli_logit observation must be 0 or 1, got {yv}"
                ));
            }
            let eta = args[0].clone();
            Ok(x * eta.clone() - eta.softplus())
        }
        DistFamily::Binomial => {
            if let Some(yv) = x.as_const() {
                if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                    return Err(format!(
                        "binomial observation must be a non-negative integer, got {yv}"
                    ));
                }
                if let Some(nv) = args[0].as_const()
                    && yv > nv
                {
                    return Err(format!("binomial observation {yv} exceeds trials {nv}"));
                }
            }
            let (n, p) = (args[0].clone(), args[1].clone());
            let lc = (n.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (n.clone() - x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
            Ok(lc + x.clone() * p.clone().ln() + (n - x) * (-p).apply(UnOp::Ln1p))
        }
        DistFamily::BinomialLogit => {
            if let Some(yv) = x.as_const() {
                if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                    return Err(format!(
                        "binomial_logit observation must be a non-negative integer, got {yv}"
                    ));
                }
                if let Some(nv) = args[0].as_const()
                    && yv > nv
                {
                    return Err(format!(
                        "binomial_logit observation {yv} exceeds trials {nv}"
                    ));
                }
            }
            let (n, eta) = (args[0].clone(), args[1].clone());
            let lc = (n.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (n.clone() - x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
            Ok(lc + x * eta.clone() - n * eta.softplus())
        }
        DistFamily::Poisson => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "poisson observation must be a non-negative integer, got {yv}"
                ));
            }
            let lam = args[0].clone();
            Ok(x.clone() * lam.clone().ln() - lam - (x + Expr::c(1.0)).apply(UnOp::Lgamma))
        }
        DistFamily::PoissonLog => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "poisson_log observation must be a non-negative integer, got {yv}"
                ));
            }
            let eta = args[0].clone();
            Ok(x.clone() * eta.clone() - eta.exp() - (x + Expr::c(1.0)).apply(UnOp::Lgamma))
        }
        DistFamily::NegBinomial2Log => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "neg_binomial_2_log observation must be a non-negative integer, got {yv}"
                ));
            }
            let (eta, phi) = (args[0].clone(), args[1].clone());
            let log_phi = phi.clone().ln();
            let log_mu_plus_phi = eta.clone().log_add_exp(log_phi.clone());
            let c = if let Some(yv) = x.as_const() {
                Expr::c(-lgamma(yv + 1.0))
            } else {
                -(x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
            };
            Ok(
                (x.clone() + phi.clone()).apply(UnOp::Lgamma) - phi.clone().apply(UnOp::Lgamma)
                    + c
                    + x * (eta - log_mu_plus_phi.clone())
                    + phi * (log_phi - log_mu_plus_phi),
            )
        }
        DistFamily::NegBinomial2 => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "neg_binomial_2 observation must be a non-negative integer, got {yv}"
                ));
            }
            let (mu, phi) = (args[0].clone(), args[1].clone());
            scalar_dist_expr(DistFamily::NegBinomial2Log, x, &[mu.ln(), phi], None)
        }
        DistFamily::Weibull => {
            let (alpha, sigma) = (args[0].clone(), args[1].clone());
            let ratio = x / sigma.clone();
            let log_ratio = ratio.ln();
            Ok(
                alpha.clone().ln() - sigma.ln()
                    + (alpha.clone() - Expr::c(1.0)) * log_ratio.clone()
                    - (alpha * log_ratio).exp(),
            )
        }
        DistFamily::Laplace => {
            let (mu, b) = (args[0].clone(), args[1].clone());
            Ok(Expr::c(-LN_2) - b.clone().ln() - (x - mu).abs() / b)
        }
        DistFamily::ScaledInvChiSquare => {
            let (nu, s) = (args[0].clone(), args[1].clone());
            let half_nu = Expr::c(0.5) * nu.clone();
            let beta = half_nu.clone() * s.square();
            scalar_dist_expr(DistFamily::InvGamma, x, &[half_nu, beta], None)
        }
        DistFamily::SkewNormal => {
            let (xi, omega, alpha) = (args[0].clone(), args[1].clone(), args[2].clone());
            let z = (x - xi) / omega.clone();
            Ok(
                Expr::c(LN_2 - HALF_LN_2PI) - omega.ln() - Expr::c(0.5) * z.clone().square()
                    + (alpha * z).normal_lcdf(),
            )
        }
        DistFamily::BetaBinomial => {
            let (n, a, b) = (args[0].clone(), args[1].clone(), args[2].clone());
            let lc = (n.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (n.clone() - x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
            Ok(lc
                + (x.clone() + a.clone()).apply(UnOp::Lgamma)
                + (n.clone() - x + b.clone()).apply(UnOp::Lgamma)
                - (n + a.clone() + b.clone()).apply(UnOp::Lgamma)
                + (a.clone() + b.clone()).apply(UnOp::Lgamma)
                - a.apply(UnOp::Lgamma)
                - b.apply(UnOp::Lgamma))
        }
        DistFamily::BetaBinomialLogit => {
            let (n, eta, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
            let alpha = (-(-eta.clone()).softplus()).exp() * phi.clone();
            let beta = (-eta.softplus()).exp() * phi;
            scalar_dist_expr(DistFamily::BetaBinomial, x, &[n, alpha, beta], None)
        }
        DistFamily::BetaPrime => {
            let (alpha, beta) = (args[0].clone(), args[1].clone());
            Ok((alpha.clone() - Expr::c(1.0)) * x.clone().ln()
                - (alpha.clone() + beta.clone()) * x.apply(UnOp::Ln1p)
                + (alpha.clone() + beta.clone()).apply(UnOp::Lgamma)
                - alpha.apply(UnOp::Lgamma)
                - beta.apply(UnOp::Lgamma))
        }
        DistFamily::Frechet => {
            let (alpha, sigma) = (args[0].clone(), args[1].clone());
            let lr = (x / sigma.clone()).ln();
            Ok(alpha.clone().ln()
                - sigma.ln()
                - (alpha.clone() + Expr::c(1.0)) * lr.clone()
                - (-alpha * lr).exp())
        }
        DistFamily::Gompertz => {
            let (eta, b) = (args[0].clone(), args[1].clone());
            let bx = b.clone() * x;
            Ok(b.ln() + eta.clone().ln() + bx.clone() - eta * bx.apply(UnOp::Expm1))
        }
        DistFamily::InvGaussian => {
            let (mu, lambda) = (args[0].clone(), args[1].clone());
            let diff = x.clone() - mu.clone();
            Ok(Expr::c(-HALF_LN_2PI) + Expr::c(0.5) * lambda.clone().ln()
                - Expr::c(1.5) * x.clone().ln()
                - lambda * diff.square() / (Expr::c(2.0) * mu.square() * x))
        }
        DistFamily::ShiftedLogNormal => {
            let (mu, sigma, ndt) = (args[0].clone(), args[1].clone(), args[2].clone());
            let ld = (x - ndt).ln();
            let z = (ld.clone() - mu) / sigma.clone();
            Ok(-ld - Expr::c(HALF_LN_2PI) - sigma.ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::AsymLaplace => {
            let (mu, sigma, p) = (args[0].clone(), args[1].clone(), args[2].clone());
            let u = x - mu;
            // rho_p(u) = u * (p - 1) for u < 0, u * p for u >= 0 == u * (p - 0.5) + 0.5 * |u|.
            let rho = u.clone() * (p.clone() - Expr::c(0.5)) + Expr::c(0.5) * u.abs();
            Ok(p.clone().ln() + (-p).apply(UnOp::Ln1p) - sigma.clone().ln() - rho / sigma)
        }
        DistFamily::Pareto => {
            let (m, alpha) = (args[0].clone(), args[1].clone());
            Ok(alpha.clone().ln() + alpha.clone() * m.ln() - (alpha + Expr::c(1.0)) * x.ln())
        }
        DistFamily::Logistic => {
            let (mu, s) = (args[0].clone(), args[1].clone());
            let az = ((x - mu) / s.clone()).abs();
            Ok(-s.ln() - az.clone() - Expr::c(2.0) * (-az).softplus())
        }
        other => Err(format!(
            "DistFamily `{}` is not yet supported in CompiledDensity lowering",
            other.as_str()
        )),
    }
}

fn is_gather_oob_error(err: &str) -> bool {
    err.starts_with("gather index ") && err.contains(" out of bounds for axis len ")
}

fn gather_tensor(
    src: &SymTensor,
    dim: DimId,
    axis_occ: usize,
    idx_t: &SymTensor,
) -> Result<SymTensor, String> {
    let mut occ = 0usize;
    let mut target_axis = None;
    for (ax, &d) in src.dims.iter().enumerate() {
        if d == dim {
            if occ == axis_occ {
                target_axis = Some(ax);
                break;
            }
            occ += 1;
        }
    }
    let target_axis = target_axis.ok_or_else(|| {
        format!(
            "gather axis ({dim:?}, {axis_occ}) not found in {:?}",
            src.dims
        )
    })?;
    let axis_len = src.shape[target_axis];

    let mut idx_vals = Vec::with_capacity(idx_t.data.len());
    for e in &idx_t.data {
        let v = e
            .as_const()
            .ok_or_else(|| "dynamic parameter-valued gather index is unsupported".to_owned())?;
        #[allow(clippy::cast_possible_truncation)]
        let vi = v.round() as i64;
        #[allow(clippy::cast_possible_wrap)]
        if vi < 0 || vi >= axis_len as i64 {
            return Err(format!(
                "gather index {vi} out of bounds for axis len {axis_len}"
            ));
        }
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        idx_vals.push(vi as usize);
    }

    let mut out_dims = Vec::new();
    let mut out_shape = Vec::new();
    for (ax, (&d, &s)) in src.dims.iter().zip(&src.shape).enumerate() {
        if ax == target_axis {
            out_dims.extend_from_slice(&idx_t.dims);
            out_shape.extend_from_slice(&idx_t.shape);
        } else {
            out_dims.push(d);
            out_shape.push(s);
        }
    }
    let outer: usize = src.shape[..target_axis].iter().product();
    let inner: usize = src.shape[target_axis + 1..].iter().product();
    let mut out_data = Vec::with_capacity(outer * idx_vals.len() * inner);
    for o in 0..outer {
        for &ix in &idx_vals {
            let base = (o * axis_len + ix) * inner;
            out_data.extend_from_slice(&src.data[base..base + inner]);
        }
    }
    Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
}

fn lit_to_f64(lit: &Literal) -> f64 {
    match *lit {
        Literal::Real(v) => v,
        #[allow(clippy::cast_precision_loss)]
        Literal::Int(v) => v as f64,
        Literal::Bool(b) => {
            if b {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// Sums `exprs` using pairwise balanced binary reduction (`O(log N)` tree depth) to avoid
/// stack overflow on recursive `Expr` traversal/drop at large `N` (e.g. `N = 7,305`) and improve
/// floating-point summation accuracy.
fn sum_exprs(mut exprs: Vec<Expr>) -> Expr {
    if exprs.is_empty() {
        return Expr::c(0.0);
    }
    while exprs.len() > 1 {
        let mut next = Vec::with_capacity(exprs.len().div_ceil(2));
        let mut iter = exprs.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(a + b);
            } else {
                next.push(a);
            }
        }
        exprs = next;
    }
    exprs.pop().unwrap_or_else(|| Expr::c(0.0))
}

fn project_sym_tensor_elem(
    t: &SymTensor,
    var_dims: &[DimId],
    var_coords: &[usize],
) -> Result<Expr, String> {
    if t.dims.is_empty() && t.data.len() == 1 {
        return Ok(t.data[0].clone());
    }
    let flat = project_broadcast_flat_index(&t.dims, &t.shape, var_dims, var_coords)?;
    t.data
        .get(flat)
        .cloned()
        .ok_or_else(|| format!("support bound index {flat} out of bounds {}", t.data.len()))
}

fn project_sym_tensor_elems(
    t: &SymTensor,
    var_dims: &[DimId],
    var_shape: &[usize],
    c_len: usize,
) -> Result<Vec<Expr>, String> {
    let mut out = Vec::with_capacity(c_len);
    for flat in 0..c_len {
        let coords = decode_flat_coords(flat, var_shape);
        out.push(project_sym_tensor_elem(t, var_dims, &coords)?);
    }
    Ok(out)
}

fn bcast_elem(t: &SymTensor, k: usize) -> Result<Expr, String> {
    if t.data.len() == 1 {
        Ok(t.data[0].clone())
    } else if k < t.data.len() {
        Ok(t.data[k].clone())
    } else {
        Err(format!("broadcast index {k} out of range {}", t.data.len()))
    }
}

fn squared_dist(data: &[Expr], feat_dim: usize, i: usize, j: usize) -> Expr {
    sum_exprs(
        (0..feat_dim)
            .map(|f| (data[i * feat_dim + f].clone() - data[j * feat_dim + f].clone()).square())
            .collect(),
    )
}

/// Strict binary broadcast layout matching Pass 0 and `numenomics-ref`'s `Tensor::zip_map`.
fn zip_map_shape(lhs: &SymTensor, rhs: &SymTensor) -> Result<(Vec<DimId>, Vec<usize>), String> {
    broadcast_dims_nary(&[(&lhs.dims, &lhs.shape), (&rhs.dims, &rhs.shape)])
}

fn broadcast_dims_nary(
    layouts: &[(&[DimId], &[usize])],
) -> Result<(Vec<DimId>, Vec<usize>), String> {
    let dim_lists: Vec<&[DimId]> = layouts.iter().map(|(d, _)| *d).collect();
    let out_dims = numenomics_model::combine_dims_nary(&dim_lists)?;
    if out_dims.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let out_shape = layouts
        .iter()
        .find(|(d, _)| *d == out_dims.as_slice())
        .map(|(_, s)| s.to_vec())
        .ok_or_else(|| format!("missing shape for broadcast dims {out_dims:?}"))?;
    for &(dims, shape) in layouts {
        if dims == out_dims.as_slice() {
            if shape != out_shape.as_slice() {
                return Err(format!(
                    "broadcast shape mismatch {out_shape:?} vs {shape:?} for dims {out_dims:?}"
                ));
            }
            continue;
        }
        let mut cursor = 0usize;
        for (&sd, &ss) in dims.iter().zip(shape) {
            let rel = out_dims[cursor..]
                .iter()
                .position(|&d| d == sd)
                .ok_or_else(|| format!("broadcast dim {sd:?} missing from {out_dims:?}"))?;
            let pos = cursor + rel;
            if out_shape[pos] != ss {
                return Err(format!(
                    "mismatched size for dim {sd:?} ({ss} vs {}) in broadcast",
                    out_shape[pos]
                ));
            }
            cursor = pos + 1;
        }
    }
    Ok((out_dims, out_shape))
}

fn broadcast_shape(tensors: &[SymTensor]) -> Result<(Vec<DimId>, Vec<usize>), String> {
    let layouts: Vec<(&[DimId], &[usize])> = tensors
        .iter()
        .map(|t| (t.dims.as_slice(), t.shape.as_slice()))
        .collect();
    broadcast_dims_nary(&layouts)
}

fn broadcast_sym_tensor(
    t: &SymTensor,
    out_dims: &[DimId],
    out_shape: &[usize],
) -> Result<SymTensor, String> {
    if t.dims == out_dims && t.shape == out_shape {
        return Ok(t.clone());
    }
    let total: usize = out_shape
        .iter()
        .product::<usize>()
        .max(usize::from(out_shape.is_empty()));
    let mut out_data = Vec::with_capacity(total);
    for flat in 0..total {
        out_data.push(index_broadcast(t, out_dims, out_shape, flat)?);
    }
    Ok(SymTensor::from_vec(
        out_dims.to_vec(),
        out_shape.to_vec(),
        out_data,
    ))
}

fn index_broadcast(
    t: &SymTensor,
    out_dims: &[DimId],
    out_shape: &[usize],
    flat: usize,
) -> Result<Expr, String> {
    if t.is_scalar() {
        return Ok(t.data[0].clone());
    }
    if t.dims == out_dims {
        return Ok(t.data[flat].clone());
    }
    let out_strides = row_major_strides(out_shape);
    let t_strides = row_major_strides(&t.shape);
    let mut t_flat = 0usize;
    let mut cursor = 0usize;
    for (t_ax, &td) in t.dims.iter().enumerate() {
        let rel = out_dims[cursor..]
            .iter()
            .position(|&od| od == td)
            .ok_or_else(|| format!("broadcast dim {td:?} missing from output"))?;
        let out_ax = cursor + rel;
        cursor = out_ax + 1;
        let coord = (flat / out_strides[out_ax]) % out_shape[out_ax];
        t_flat += coord * t_strides[t_ax];
    }
    Ok(t.data[t_flat].clone())
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn collect_expr_slots(expr: &Expr, seen: &mut BTreeMap<usize, usize>, captured: &mut Vec<Expr>) {
    match expr {
        Expr::Slot(s) => {
            if !seen.contains_key(s) {
                let idx = captured.len();
                seen.insert(*s, idx);
                captured.push(Expr::slot(*s));
            }
        }
        Expr::Un(_, inner) => collect_expr_slots(inner, seen, captured),
        Expr::Bin(_, a, b) => {
            collect_expr_slots(a, seen, captured);
            collect_expr_slots(b, seen, captured);
        }
        Expr::Const(_) | Expr::Hole => {}
    }
}

fn remap_expr_slots(expr: &Expr, mapping: &BTreeMap<usize, usize>) -> Expr {
    match expr {
        Expr::Slot(s) => Expr::slot(mapping[s]),
        Expr::Un(op, inner) => Expr::Un(*op, std::sync::Arc::new(remap_expr_slots(inner, mapping))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            std::sync::Arc::new(remap_expr_slots(a, mapping)),
            std::sync::Arc::new(remap_expr_slots(b, mapping)),
        ),
        Expr::Const(c) => Expr::Const(*c),
        Expr::Hole => Expr::Hole,
    }
}

fn capture_expr_slots(groups: &[&[Expr]]) -> (Vec<Expr>, Vec<Vec<Expr>>) {
    let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
    let mut captured: Vec<Expr> = Vec::new();
    for grp in groups {
        for e in *grp {
            collect_expr_slots(e, &mut seen, &mut captured);
        }
    }
    let remapped = groups
        .iter()
        .map(|grp| grp.iter().map(|e| remap_expr_slots(e, &seen)).collect())
        .collect();
    (captured, remapped)
}

fn expr_contains_const_pred(root: &Expr, pred: impl Fn(f64) -> bool) -> bool {
    let mut visited = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if !visited.insert(std::ptr::from_ref(e)) {
            continue;
        }
        match e {
            Expr::Const(c) if pred(*c) => return true,
            Expr::Const(_) | Expr::Slot(_) | Expr::Hole => {}
            Expr::Un(_, child) => stack.push(child.as_ref()),
            Expr::Bin(_, lhs, rhs) => {
                stack.push(lhs.as_ref());
                stack.push(rhs.as_ref());
            }
        }
    }
    false
}

fn expr_contains_nonfinite_const(root: &Expr) -> bool {
    expr_contains_const_pred(root, |c| !c.is_finite())
}

fn expr_contains_nan_const(root: &Expr) -> bool {
    expr_contains_const_pred(root, f64::is_nan)
}

#[allow(clippy::too_many_lines)]
fn collect_mi_guarded_data_vars(model: &Model) -> BTreeSet<VarId> {
    fn collect_all_expr_vars(model: &Model, expr: ExprId, out: &mut BTreeSet<VarId>) {
        let Some(node) = model.exprs.get(expr) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                out.insert(*vid);
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                for &a in args {
                    collect_all_expr_vars(model, a, out);
                }
            }
            ExprKind::Call { kernel, args } => {
                for &a in args {
                    collect_all_expr_vars(model, a, out);
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = model.user_ode(ode_id)
                {
                    collect_all_expr_vars(model, ode.rhs, out);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = model.user_algebra(alg_id)
                {
                    collect_all_expr_vars(model, alg.residual, out);
                }
            }
            ExprKind::Reduce { arg, .. } => collect_all_expr_vars(model, *arg, out),
            ExprKind::Gather { source, index, .. } => {
                collect_all_expr_vars(model, *source, out);
                collect_all_expr_vars(model, *index, out);
            }
            ExprKind::Contract { inputs, .. } => {
                for &(e, _) in inputs {
                    collect_all_expr_vars(model, e, out);
                }
            }
            ExprKind::LinOp(linop) => {
                let mut es = Vec::new();
                linop.collect_exprs(&mut es);
                for e in es {
                    collect_all_expr_vars(model, e, out);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                collect_all_expr_vars(model, *init, out);
                collect_all_expr_vars(model, *body, out);
            }
        }
    }

    let mut guarded_candidates = BTreeSet::new();
    let mut unguarded_uses = BTreeSet::new();

    for v in &model.vars {
        if let Some(init) = v.init {
            collect_all_expr_vars(model, init, &mut unguarded_uses);
        }
        for bound in v.ty.support.bound_exprs() {
            collect_all_expr_vars(model, bound, &mut unguarded_uses);
        }
    }
    for emit in &model.emits {
        collect_all_expr_vars(model, emit.expr, &mut unguarded_uses);
    }
    for f in &model.factors {
        let mi_expr = f
            .modifier
            .as_ref()
            .and_then(DistModifier::missing_indicator);
        let has_mi = mi_expr.is_some();
        if let Some(modifier) = &f.modifier {
            if let Some(mi) = mi_expr {
                collect_all_expr_vars(model, mi, &mut unguarded_uses);
                if let Some(w) = modifier.weight_expr() {
                    collect_all_expr_vars(model, w, &mut guarded_candidates);
                }
                if let Some(b) = modifier.cens_bounds() {
                    for e in b.exprs() {
                        collect_all_expr_vars(model, e, &mut guarded_candidates);
                    }
                }
                if let Some(b) = modifier.trunc_bounds() {
                    for e in b.exprs() {
                        collect_all_expr_vars(model, e, &mut guarded_candidates);
                    }
                }
            } else {
                for e in modifier.exprs() {
                    collect_all_expr_vars(model, e, &mut unguarded_uses);
                }
            }
        }
        match &f.kind {
            FactorKind::Dist { value, args, .. } => {
                if has_mi {
                    collect_all_expr_vars(model, *value, &mut guarded_candidates);
                    for &a in args {
                        collect_all_expr_vars(model, a, &mut guarded_candidates);
                    }
                } else {
                    collect_all_expr_vars(model, *value, &mut unguarded_uses);
                    for &a in args {
                        collect_all_expr_vars(model, a, &mut unguarded_uses);
                    }
                }
            }
            FactorKind::LogQuad {
                block,
                precision,
                linear,
                constant,
            } => {
                unguarded_uses.extend(block.iter().copied());
                let mut es = Vec::new();
                precision.collect_exprs(&mut es);
                for e in es {
                    collect_all_expr_vars(model, e, &mut unguarded_uses);
                }
                collect_all_expr_vars(model, *linear, &mut unguarded_uses);
                collect_all_expr_vars(model, *constant, &mut unguarded_uses);
            }
            FactorKind::Table {
                finite_vars,
                logits,
            } => {
                unguarded_uses.extend(finite_vars.iter().copied());
                collect_all_expr_vars(model, *logits, &mut unguarded_uses);
            }
            FactorKind::Potential { expr, scope, role } => match role {
                numenomics_model::PotentialRole::Observed {
                    is_missing: Some(m),
                    value,
                } => {
                    collect_all_expr_vars(model, *m, &mut unguarded_uses);
                    guarded_candidates.extend(scope.iter().copied());
                    collect_all_expr_vars(model, *expr, &mut guarded_candidates);
                    if let Some(v) = value {
                        collect_all_expr_vars(model, *v, &mut guarded_candidates);
                    }
                }
                numenomics_model::PotentialRole::FlatPrior { target }
                | numenomics_model::PotentialRole::Prior { target, .. } => {
                    unguarded_uses.extend(scope.iter().copied());
                    collect_all_expr_vars(model, *expr, &mut unguarded_uses);
                    unguarded_uses.insert(*target);
                }
                numenomics_model::PotentialRole::Observed {
                    is_missing: None,
                    value,
                } => {
                    unguarded_uses.extend(scope.iter().copied());
                    collect_all_expr_vars(model, *expr, &mut unguarded_uses);
                    if let Some(v) = value {
                        collect_all_expr_vars(model, *v, &mut unguarded_uses);
                    }
                }
                numenomics_model::PotentialRole::Raw => {
                    unguarded_uses.extend(scope.iter().copied());
                    collect_all_expr_vars(model, *expr, &mut unguarded_uses);
                }
            },
        }
    }

    let data_var_ids: BTreeSet<VarId> = model
        .vars
        .iter()
        .filter(|v| v.kind == VarKind::Data)
        .map(|v| v.id)
        .collect();
    guarded_candidates
        .into_iter()
        .filter(|vid| data_var_ids.contains(vid) && !unguarded_uses.contains(vid))
        .collect()
}

struct MultiObsTermExprs {
    y: Expr,
    offset: Expr,
    slope: Expr,
    scale: Expr,
}

impl LowerCtx<'_> {
    /// Collects per-group observed `(y, offset, slope, scale)` tuples for `elim`, filtering out
    /// missing entries statically at bind time BEFORE ever reading `y[i]` (100% NaN-safe).
    #[allow(clippy::too_many_lines)]
    fn collect_multi_obs_by_group(
        &mut self,
        elim: &MultiObsBlockDiagElimination,
        data: &BoundData,
    ) -> Result<Vec<Vec<MultiObsTermExprs>>, String> {
        let group_count = self.dim_sizes[&elim.plate_dim];
        let mut per_group: Vec<Vec<MultiObsTermExprs>> =
            (0..group_count).map(|_| Vec::new()).collect();

        for obs in &elim.obs_factors {
            let (obs_plate, group_idx): (DimId, Vec<usize>) = match &obs.obs_index {
                ObsIndexSpec::DirectPlate => (elim.plate_dim, (0..group_count).collect()),
                ObsIndexSpec::IndexedMap { obs_dim, .. } => {
                    let obs_count = self.dim_sizes[obs_dim];
                    let im_name = obs
                        .index_map_name
                        .as_deref()
                        .ok_or_else(|| "missing index map name".to_owned())?;
                    let raw_idx = data
                        .ints
                        .get(im_name)
                        .ok_or_else(|| format!("missing index map data `{im_name}`"))?;
                    if raw_idx.len() != obs_count {
                        return Err(format!(
                            "index map `{im_name}` len {} != {obs_count}",
                            raw_idx.len()
                        ));
                    }
                    let mut mapped = Vec::with_capacity(obs_count);
                    for &g in raw_idx {
                        let gu = usize::try_from(g)
                            .ok()
                            .filter(|&v| v < group_count)
                            .ok_or_else(|| {
                                format!(
                                    "IndexMap `{im_name}` entry {g} out of bounds for `{}` (size {group_count})",
                                    elim.plate_dim_name
                                )
                            })?;
                        mapped.push(gu);
                    }
                    (*obs_dim, mapped)
                }
            };
            let obs_count = group_idx.len();
            let y_raw: Vec<f64> = if let Some(rv) = data.reals.get(&obs.obs_var_name) {
                rv.clone()
            } else if let Some(iv) = data.ints.get(&obs.obs_var_name) {
                #[allow(clippy::cast_precision_loss)]
                iv.iter().map(|&v| v as f64).collect()
            } else {
                return Err(format!("missing observed data `{}`", obs.obs_var_name));
            };
            if y_raw.len() != obs_count {
                return Err(format!(
                    "observed `{}` len {} != plate dim `{}` len {obs_count}",
                    obs.obs_var_name,
                    y_raw.len(),
                    obs.obs_dim_name
                ));
            }

            let prev_idx = self.plate_indices.get(&obs_plate).copied();
            for (i, &g) in group_idx.iter().enumerate() {
                self.plate_indices.insert(obs_plate, i);
                // CRITICAL SOUNDNESS: evaluate `| mi(mask)` FIRST and skip missing entries
                // before ever touching `y_raw[i]` (which may be `NaN`!).
                if let Some(mask_expr) = obs.missing_mask
                    && self.eval_static_missing_indicator(mask_expr)?
                {
                    continue;
                }

                let yi = y_raw[i];
                if !yi.is_finite() {
                    return Err(format!(
                        "non-finite observed `{}` at index {i}: {yi}",
                        obs.obs_var_name
                    ));
                }
                let offset_expr = match obs.offset {
                    Some(off) => self.lower_expr(off)?.as_scalar()?.clone(),
                    None => Expr::c(0.0),
                };
                let slope_raw = match obs.slope {
                    Some(sl) => self.lower_expr(sl)?.as_scalar()?.clone(),
                    None => Expr::c(1.0),
                };
                let slope_expr = if obs.negate_slope {
                    -slope_raw
                } else {
                    slope_raw
                };
                let scale_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                if let Some(c) = scale_expr.as_const()
                    && (c <= 0.0 || !c.is_finite())
                {
                    return Err(format!(
                        "observation sd must be strictly positive and finite, got {c}"
                    ));
                }
                if self.has_mi_nonfinite_data
                    && (expr_contains_nonfinite_const(&offset_expr)
                        || expr_contains_nonfinite_const(&slope_expr)
                        || expr_contains_nonfinite_const(&scale_expr))
                {
                    return Err(format!(
                        "non-finite predictor/scale for `{}` at unmasked index {i}",
                        obs.obs_var_name
                    ));
                }
                per_group[g].push(MultiObsTermExprs {
                    y: Expr::c(yi),
                    offset: offset_expr,
                    slope: slope_expr,
                    scale: scale_expr,
                });
            }
            if let Some(old) = prev_idx {
                self.plate_indices.insert(obs_plate, old);
            } else {
                self.plate_indices.remove(&obs_plate);
            }
        }
        Ok(per_group)
    }

    /// Lowers the exact marginalized log-density for a Pass 4 multi-observation affine-Gaussian
    /// elimination into `self.builder`.
    ///
    /// Matches `NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound`:
    /// - All-missing group (`per_group[g].is_empty()`): exact marginal contribution `0.0`.
    /// - Observed group: centered around `mu_g`:
    ///   `logp_g = 0.5 * (tau^2 * r^2 / (1 + tau^2 * W) - ln(1 + tau^2 * W) - Q) - D`.
    #[allow(clippy::too_many_lines)]
    fn lower_multi_obs_marginal(
        &mut self,
        elim: &MultiObsBlockDiagElimination,
        data: &BoundData,
    ) -> Result<(), String> {
        let per_group = self.collect_multi_obs_by_group(elim, data)?;
        let prev_idx = self.plate_indices.get(&elim.plate_dim).copied();

        for (g, obs_list) in per_group.into_iter().enumerate() {
            self.plate_indices.insert(elim.plate_dim, g);
            let tau_g = self.lower_expr(elim.prior_sd)?.as_scalar()?.clone();
            if let Some(c) = tau_g.as_const()
                && (c <= 0.0 || !c.is_finite())
            {
                return Err(format!(
                    "prior sd must be strictly positive and finite, got {c}"
                ));
            }
            if obs_list.is_empty() {
                // All observations for group `g` are missing: prior integrates identically to 1
                // (marginal log-density contribution = 0.0).
                continue;
            }
            let mu_g = self.lower_expr(elim.prior_mean)?.as_scalar()?.clone();
            let mu_b = self.builder.bind(&mu_g)?;
            let tau_b = self.builder.bind(&tau_g)?;
            let tau2 = self.builder.bind(&(tau_b.clone() * tau_b))?;

            let mut w_terms = Vec::with_capacity(obs_list.len());
            let mut r_terms = Vec::with_capacity(obs_list.len());
            let mut q_terms = Vec::with_capacity(obs_list.len());
            let mut d_terms = Vec::with_capacity(obs_list.len());

            for term in obs_list {
                let scale_b = self.builder.bind(&term.scale)?;
                let inv_var = self
                    .builder
                    .bind(&(Expr::c(1.0) / (scale_b.clone() * scale_b.clone())))?;
                let slope_b = self.builder.bind(&term.slope)?;
                let resid = self
                    .builder
                    .bind(&(term.y - term.offset - slope_b.clone() * mu_b.clone()))?;
                let slope_inv_var = self.builder.bind(&(slope_b.clone() * inv_var.clone()))?;

                w_terms.push(slope_b * slope_inv_var.clone());
                r_terms.push(slope_inv_var * resid.clone());
                q_terms.push(resid.clone() * resid * inv_var);
                d_terms.push(scale_b.ln() + Expr::c(HALF_LN_2PI));
            }

            let w_g = self.builder.bind(&sum_exprs(w_terms))?;
            let r_g = self.builder.bind(&sum_exprs(r_terms))?;
            let q_g = sum_exprs(q_terms);
            let d_g = sum_exprs(d_terms);

            let spread = self.builder.bind(&(tau2.clone() * w_g))?;
            let one_plus_spread = self.builder.bind(&(Expr::c(1.0) + spread.clone()))?;
            let logp_g = Expr::c(0.5)
                * (tau2 * r_g.clone() * r_g / one_plus_spread - spread.apply(UnOp::Ln1p) - q_g)
                - d_g;
            self.builder.add_log_density(&logp_g)?;
        }

        if let Some(old) = prev_idx {
            self.plate_indices.insert(elim.plate_dim, old);
        } else {
            self.plate_indices.remove(&elim.plate_dim);
        }
        Ok(())
    }

    /// Lowers exact conditional Gaussian posterior moments `(mean_g, sd_g)` for each group
    /// `g in 0..G` into `self.builder` for [`MultiObsReconEvaluator`].
    fn lower_multi_obs_moments(
        &mut self,
        elim: &MultiObsBlockDiagElimination,
        data: &BoundData,
    ) -> Result<Vec<Expr>, String> {
        let per_group = self.collect_multi_obs_by_group(elim, data)?;
        let prev_idx = self.plate_indices.get(&elim.plate_dim).copied();
        let mut out = Vec::with_capacity(per_group.len() * 2);

        for (g, obs_list) in per_group.into_iter().enumerate() {
            self.plate_indices.insert(elim.plate_dim, g);
            let mu_g = self.lower_expr(elim.prior_mean)?.as_scalar()?.clone();
            let tau_g = self.lower_expr(elim.prior_sd)?.as_scalar()?.clone();
            if obs_list.is_empty() {
                // Exact prior conditional N(mu_g, tau_g^2) when all observations are missing.
                out.push(mu_g);
                out.push(tau_g);
                continue;
            }
            let tau_b = self.builder.bind(&tau_g)?;
            let tau2 = self.builder.bind(&(tau_b.clone() * tau_b.clone()))?;

            let mut w_terms = Vec::with_capacity(obs_list.len());
            let mut eta_obs_terms = Vec::with_capacity(obs_list.len());
            for term in obs_list {
                let scale_b = self.builder.bind(&term.scale)?;
                let inv_var = self
                    .builder
                    .bind(&(Expr::c(1.0) / (scale_b.clone() * scale_b)))?;
                let slope_b = self.builder.bind(&term.slope)?;
                let slope_inv_var = self.builder.bind(&(slope_b.clone() * inv_var))?;
                w_terms.push(slope_b * slope_inv_var.clone());
                eta_obs_terms.push(slope_inv_var * (term.y - term.offset));
            }

            let w_g = sum_exprs(w_terms);
            let eta_obs_g = sum_exprs(eta_obs_terms);
            let one_plus_spread = self.builder.bind(&(Expr::c(1.0) + tau2.clone() * w_g))?;
            let mean_g = (mu_g + tau2 * eta_obs_g) / one_plus_spread.clone();
            let sd_g = tau_b / one_plus_spread.sqrt();
            out.push(mean_g);
            out.push(sd_g);
        }

        if let Some(old) = prev_idx {
            self.plate_indices.insert(elim.plate_dim, old);
        } else {
            self.plate_indices.remove(&elim.plate_dim);
        }
        Ok(out)
    }

    /// Computes exact data-load sufficient statistics and validates all observation counts,
    /// exposures, and `IndexMap` bounds for a Pass 4 non-Gaussian conjugate elimination.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn bind_conjugate_stats(
        &mut self,
        elim: &NonGaussianConjugateElimination,
        data: &BoundData,
    ) -> Result<BoundConjugateStats, String> {
        let group_count = match elim.plate_dim {
            None => 1,
            Some(pdim) => self.dim_sizes[&pdim],
        };
        let event_len = match elim.event_dim {
            None => 1,
            Some(kdim) => self.dim_sizes[&kdim],
        };
        let pair = match elim.family {
            ConjugateFamily::BetaBinomial => numenomics_cert::ConjugatePair::BetaBinomial,
            ConjugateFamily::GammaPoisson => numenomics_cert::ConjugatePair::GammaPoisson,
            ConjugateFamily::DirichletMultinomial => {
                numenomics_cert::ConjugatePair::DirichletMultinomial
            }
        };
        let latent_dim = group_count.saturating_mul(event_len);
        let dim_gate = crate::conjugate::check_conjugate_collapse_production_gate(
            &numenomics_cert::ConjugateCollapseInput {
                pair,
                group_count,
                latent_dim,
                has_factor_modifiers: false,
                isolated_fiber: true,
                hyperparams_positive: true,
                obs_in_domain: true,
                support_bounds_ref_latent: false,
            },
        );
        if !dim_gate.admitted {
            return Err(format!(
                "conjugate elimination `{}` ({pair:?}) requires group_count >= 1 and valid latent_dim (got group_count={group_count}, event_len={event_len})",
                elim.eliminated_name
            ));
        }

        let mut stats = BoundConjugateStats {
            group_count,
            event_len,
            sum_y: vec![0.0_f64; group_count * event_len],
            sum_aux: vec![0.0_f64; group_count],
            sum_n: vec![0.0_f64; group_count],
            log_const: vec![0.0_f64; group_count],
            outside_support: false,
        };
        let mut obs_in_domain = true;
        let mut obs_domain_err: Option<String> = None;

        for obs in &elim.obs_factors {
            let obs_plate = match obs.access {
                ConjugateObsAccess::Shared { obs_dim } => obs_dim,
                ConjugateObsAccess::DirectPlate => elim.plate_dim,
                ConjugateObsAccess::IndexedMap { obs_dim, .. } => Some(obs_dim),
            };
            let obs_count = match obs_plate {
                None => 1,
                Some(od) => self.dim_sizes[&od],
            };

            let y_raw: Vec<f64> = if let Some(iv) = data.ints.get(&obs.obs_var_name) {
                iv.iter().map(|&v| v as f64).collect()
            } else if let Some(rv) = data.reals.get(&obs.obs_var_name) {
                rv.clone()
            } else {
                return Err(format!("missing observed data `{}`", obs.obs_var_name));
            };
            let expected_y_len = obs_count * event_len;
            if y_raw.len() != expected_y_len {
                return Err(format!(
                    "observed `{}` len {} != expected {expected_y_len}",
                    obs.obs_var_name,
                    y_raw.len()
                ));
            }

            let idx_map: Option<Vec<usize>> = if let ConjugateObsAccess::IndexedMap { .. } =
                obs.access
            {
                let idx_name = obs
                    .index_map_name
                    .as_deref()
                    .ok_or_else(|| "missing conjugate index map name".to_owned())?;
                let raw_idx = data
                    .ints
                    .get(idx_name)
                    .ok_or_else(|| format!("missing index map `{idx_name}`"))?;
                if raw_idx.len() != obs_count {
                    return Err(format!(
                        "index map `{idx_name}` len {} != obs len {obs_count}",
                        raw_idx.len()
                    ));
                }
                let mut out_idx = Vec::with_capacity(obs_count);
                for (i, &g) in raw_idx.iter().enumerate() {
                    if g < 0 {
                        return Err(format!(
                            "index map `{idx_name}[{i}]` = {g} is negative (out of bounds for 0..{group_count})"
                        ));
                    }
                    let gu = usize::try_from(g)
                        .map_err(|_| format!("index map `{idx_name}[{i}]` = {g} out of bounds"))?;
                    if gu >= group_count {
                        return Err(format!(
                            "index map `{idx_name}[{i}]` = {gu} >= group count {group_count}"
                        ));
                    }
                    out_idx.push(gu);
                }
                Some(out_idx)
            } else {
                None
            };

            let prev_idx = obs_plate.and_then(|od| self.plate_indices.get(&od).copied());
            for i in 0..obs_count {
                if let Some(od) = obs_plate {
                    self.plate_indices.insert(od, i);
                }
                let g = match &obs.access {
                    ConjugateObsAccess::Shared { .. } => 0,
                    ConjugateObsAccess::DirectPlate => i,
                    ConjugateObsAccess::IndexedMap { .. } => idx_map.as_ref().unwrap()[i],
                };
                match elim.family {
                    ConjugateFamily::BetaBinomial => {
                        let yv = y_raw[i];
                        let n_expr = obs
                            .aux_expr
                            .ok_or_else(|| "Beta-Binomial missing trial count n".to_owned())?;
                        let nv = self
                            .lower_expr(n_expr)?
                            .as_scalar()?
                            .as_const()
                            .ok_or_else(|| {
                                "Beta-Binomial trial count n must be constant/data".to_owned()
                            })?;
                        if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Beta-Binomial count `{}[{i}]` must be a non-negative integer, got {yv}",
                                    obs.obs_var_name
                                )
                            });
                            continue;
                        }
                        if !nv.is_finite() || nv < 0.0 || nv.fract() != 0.0 {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Beta-Binomial trial count n must be a non-negative integer, got {nv}"
                                )
                            });
                            continue;
                        }
                        if yv > nv {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Beta-Binomial count `{}[{i}]` = {yv} exceeds trials {nv}",
                                    obs.obs_var_name
                                )
                            });
                            continue;
                        }
                        let y_int = if yv == 0.0 { 0.0 } else { yv };
                        let n_int = if nv == 0.0 { 0.0 } else { nv };
                        let f_int = n_int - y_int;
                        stats.sum_y[g] += y_int;
                        stats.sum_aux[g] += f_int;
                        stats.sum_n[g] += n_int;
                        stats.log_const[g] +=
                            lgamma(n_int + 1.0) - lgamma(y_int + 1.0) - lgamma(f_int + 1.0);
                    }
                    ConjugateFamily::GammaPoisson => {
                        let yv = y_raw[i];
                        if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Gamma-Poisson count `{}[{i}]` must be a non-negative integer, got {yv}",
                                    obs.obs_var_name
                                )
                            });
                            continue;
                        }
                        let ev = if let Some(exp_expr) = obs.aux_expr {
                            let e_val = self
                                .lower_expr(exp_expr)?
                                .as_scalar()?
                                .as_const()
                                .ok_or_else(|| {
                                    "Gamma-Poisson exposure must be constant/data".to_owned()
                                })?;
                            if !e_val.is_finite() {
                                obs_in_domain = false;
                                obs_domain_err.get_or_insert_with(|| {
                                    format!("Gamma-Poisson exposure must be finite, got {e_val}")
                                });
                                continue;
                            }
                            e_val
                        } else {
                            1.0
                        };
                        let y_int = if yv == 0.0 { 0.0 } else { yv };
                        // Match `numenomics-ref` & `CompiledDensity` `DistFamily::Poisson` semantics:
                        // `rate = e_i * lam` must be strictly positive (`e_i <= 0.0 => OutsideSupport`).
                        if ev <= 0.0 {
                            stats.outside_support = true;
                        } else {
                            stats.sum_y[g] += y_int;
                            stats.sum_aux[g] += ev;
                            stats.sum_n[g] += 1.0;
                            let y_ln_e = if y_int > 0.0 { y_int * ev.ln() } else { 0.0 };
                            stats.log_const[g] += y_ln_e - lgamma(y_int + 1.0);
                        }
                    }
                    ConjugateFamily::DirichletMultinomial => {
                        let base = i * event_len;
                        let mut n_i = 0.0_f64;
                        let mut sum_lgamma_yk = 0.0_f64;
                        let mut row_valid = true;
                        for k in 0..event_len {
                            let yv = y_raw[base + k];
                            if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                                obs_in_domain = false;
                                row_valid = false;
                                obs_domain_err.get_or_insert_with(|| {
                                    format!(
                                        "Dirichlet-Multinomial count `{}[{i}, {k}]` must be a non-negative integer, got {yv}",
                                        obs.obs_var_name
                                    )
                                });
                                break;
                            }
                            let y_int = if yv == 0.0 { 0.0 } else { yv };
                            n_i += y_int;
                            sum_lgamma_yk += lgamma(y_int + 1.0);
                            stats.sum_y[g * event_len + k] += y_int;
                        }
                        if row_valid {
                            stats.sum_n[g] += n_i;
                            stats.log_const[g] += lgamma(n_i + 1.0) - sum_lgamma_yk;
                        }
                    }
                }
            }
            if let Some(od) = obs_plate {
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(od, old);
                } else {
                    self.plate_indices.remove(&od);
                }
            }
        }

        let obs_gate = crate::conjugate::check_conjugate_collapse_production_gate(
            &numenomics_cert::ConjugateCollapseInput {
                pair,
                group_count,
                latent_dim,
                has_factor_modifiers: false,
                isolated_fiber: true,
                hyperparams_positive: true,
                obs_in_domain,
                support_bounds_ref_latent: false,
            },
        );
        if !obs_gate.admitted {
            return Err(obs_domain_err.unwrap_or_else(|| {
                format!(
                    "conjugate elimination `{}` ({pair:?}) rejected out-of-domain observations",
                    elim.eliminated_name
                )
            }));
        }

        Ok(stats)
    }

    /// Cancellation-free log rising factorial `ln Gamma(a + k) - ln Gamma(a)` for positive `a`
    /// and an exact non-negative bind-time integer `k`.
    ///
    /// - `k == 0`: exact `0.0` (zero ops, zero derivative).
    /// - `1 <= k <= 64`: exact direct sum `sum_{j=0}^{k-1} ln(a + j)` (exact in both value and
    ///   reverse-mode AD derivative `sum_{j=0}^{k-1} 1/(a + j)` with zero cancellation even on
    ///   concentrated priors like `a = 1e16`).
    /// - `k > 64`: uses a 6-term normalized Faulhaber power-series expansion in `t = k / a` when
    ///   `a > 1000 * k` (full IEEE-754 precision in value and derivative, error `< 1e-18`), and
    ///   `lgamma(a + k) - lgamma(a)` otherwise (`a <= 1000 * k`, where cancellation is bounded).
    fn lower_log_rising_factorial(&mut self, a: &Expr, k: f64) -> Result<Expr, String> {
        if k == 0.0 {
            return Ok(Expr::c(0.0));
        }
        if k <= 64.0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ku = k as usize;
            let mut terms = Vec::with_capacity(ku);
            for j in 0..ku {
                #[allow(clippy::cast_precision_loss)]
                let term = if j == 0 {
                    a.clone().ln()
                } else {
                    (a.clone() + Expr::c(j as f64)).ln()
                };
                terms.push(term);
            }
            return Ok(sum_exprs(terms));
        }
        // For `k > 64` and `a > 1000 * k`, `t = k / a < 1e-3`, so:
        // `sum_{j=0}^{k-1} ln(a + j) = k * (ln(a) + sum_{m=1}^{6} (-1)^{m-1} * (c_m / m) * t^m)`
        // where `c_m = (1 / k^{m+1}) * sum_{j=0}^{k-1} j^m` are exact normalized Faulhaber coeffs.
        let r = 1.0 / k;
        let omr = 1.0 - r;
        let tmr = 2.0 - r;
        let c1 = 0.5 * omr;
        let c2 = omr * tmr / 6.0;
        let c3 = 0.25 * omr * omr;
        let c4 = omr * tmr * (3.0 - 3.0 * r - r * r) / 30.0;
        let c5 = omr * omr * (2.0 - 2.0 * r - r * r) / 12.0;
        let c6 = omr * tmr * (3.0 * omr * omr - 3.0 * r * r * omr + r * r * r * r) / 42.0;

        let t = self.builder.bind(&(Expr::c(k) / a.clone()))?;
        let poly = Expr::c(c1)
            + t.clone()
                * (Expr::c(-c2 / 2.0)
                    + t.clone()
                        * (Expr::c(c3 / 3.0)
                            + t.clone()
                                * (Expr::c(-c4 / 4.0)
                                    + t.clone()
                                        * (Expr::c(c5 / 5.0) + t.clone() * Expr::c(-c6 / 6.0)))));
        let asym = Expr::c(k) * (a.clone().ln() + t * poly);
        let direct_lgamma =
            (a.clone() + Expr::c(k)).apply(UnOp::Lgamma) - a.clone().apply(UnOp::Lgamma);
        self.cond_or(
            BranchCmp::Gt,
            a.clone(),
            Expr::c(1e3 * k),
            asym,
            direct_lgamma,
        )
    }

    /// Lowers the exact marginalized log-PMF for a Pass 4 non-Gaussian conjugate elimination
    /// (`NumenomicsPPL.V010StructuralPasses` Section 1, exact `ExactNorm` normalization).
    #[allow(clippy::too_many_lines)]
    fn lower_conjugate_marginal(
        &mut self,
        elim: &NonGaussianConjugateElimination,
        stats: &BoundConjugateStats,
    ) -> Result<(), String> {
        if stats.outside_support {
            self.always_outside_support = true;
            return Ok(());
        }
        let prev_idx = elim
            .plate_dim
            .and_then(|pd| self.plate_indices.get(&pd).copied());

        match elim.family {
            ConjugateFamily::BetaBinomial => {
                let p2 = elim
                    .prior_param2
                    .ok_or_else(|| "Beta-Binomial missing beta hyperparameter".to_owned())?;
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let a_raw = self.lower_expr(elim.prior_param1)?.as_scalar()?.clone();
                    let b_raw = self.lower_expr(p2)?.as_scalar()?.clone();
                    let a = self.builder.bind(&a_raw)?;
                    let b = self.builder.bind(&b_raw)?;
                    let mut witnesses = WitnessAccum::default();
                    witnesses.push(self.witness_pos_finite(&a)?);
                    witnesses.push(self.witness_pos_finite(&b)?);
                    let sy = stats.sum_y[g];
                    let sf = stats.sum_aux[g];
                    let sn = stats.sum_n[g];
                    let raw_lp = if sn == 0.0 {
                        Expr::c(stats.log_const[g])
                    } else {
                        let ab = self.builder.bind(&(a.clone() + b.clone()))?;
                        let num_a = self.lower_log_rising_factorial(&a, sy)?;
                        let num_b = self.lower_log_rising_factorial(&b, sf)?;
                        let den_ab = self.lower_log_rising_factorial(&ab, sn)?;
                        Expr::c(stats.log_const[g]) + num_a + num_b - den_ab
                    };
                    let lp = witnesses.apply(raw_lp);
                    self.builder.add_log_density(&lp)?;
                }
            }
            ConjugateFamily::GammaPoisson => {
                let p2 = elim
                    .prior_param2
                    .ok_or_else(|| "Gamma-Poisson missing rate hyperparameter".to_owned())?;
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let a_raw = self.lower_expr(elim.prior_param1)?.as_scalar()?.clone();
                    let b_raw = self.lower_expr(p2)?.as_scalar()?.clone();
                    let a = self.builder.bind(&a_raw)?;
                    let b = self.builder.bind(&b_raw)?;
                    let mut witnesses = WitnessAccum::default();
                    witnesses.push(self.witness_pos_finite(&a)?);
                    witnesses.push(self.witness_pos_finite(&b)?);
                    let sy = stats.sum_y[g];
                    let se = stats.sum_aux[g];
                    let raw_lp = if sy == 0.0 && se == 0.0 {
                        Expr::c(stats.log_const[g])
                    } else {
                        let rf = self.lower_log_rising_factorial(&a, sy)?;
                        let rate_term = if se == 0.0 {
                            Expr::c(0.0)
                        } else {
                            let se_expr = Expr::c(se);
                            let b_plus_e = self.builder.bind(&(b.clone() + se_expr.clone()))?;
                            let log_b_plus_e = self.builder.bind(&b_plus_e.ln())?;
                            let s_term = if sy == 0.0 {
                                Expr::c(0.0)
                            } else {
                                -(Expr::c(sy) * log_b_plus_e.clone())
                            };
                            // Cancellation-free `a * ln(b) - a * ln(b + E)`:
                            // - `E <= b`: `-a * ln1p(E / b)` (exact value & AD even at `a=b=1e16`).
                            // - `E > b`: `a * (ln(b) - ln(b + E))` (overflow-free, gap >= ln 2).
                            let small_e =
                                -(a.clone() * (se_expr.clone() / b.clone()).apply(UnOp::Ln1p));
                            let large_e = a.clone() * (b.clone().ln() - log_b_plus_e);
                            let alpha_rate =
                                self.cond_or(BranchCmp::Le, se_expr, b.clone(), small_e, large_e)?;
                            alpha_rate + s_term
                        };
                        Expr::c(stats.log_const[g]) + rf + rate_term
                    };
                    let lp = witnesses.apply(raw_lp);
                    self.builder.add_log_density(&lp)?;
                }
            }
            ConjugateFamily::DirichletMultinomial => {
                let k_len = stats.event_len;
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let alpha_t = self.lower_expr(elim.prior_param1)?;
                    if alpha_t.data.len() != k_len {
                        return Err(format!(
                            "Dirichlet-Multinomial `{}` alpha len {} != event_len {k_len}",
                            elim.eliminated_name,
                            alpha_t.data.len()
                        ));
                    }
                    let mut witnesses = WitnessAccum::default();
                    let mut bound_a = Vec::with_capacity(k_len);
                    for a_raw in &alpha_t.data {
                        let a = self.builder.bind(a_raw)?;
                        witnesses.push(self.witness_pos_finite(&a)?);
                        bound_a.push(a);
                    }
                    let sn = stats.sum_n[g];
                    let raw_lp = if sn == 0.0 {
                        Expr::c(stats.log_const[g])
                    } else {
                        let sum_a = self.builder.bind(&sum_exprs(bound_a.clone()))?;
                        let mut terms = Vec::with_capacity(k_len + 2);
                        terms.push(Expr::c(stats.log_const[g]));
                        terms.push(-self.lower_log_rising_factorial(&sum_a, sn)?);
                        for (k, a_k) in bound_a.into_iter().enumerate() {
                            let sy_k = stats.sum_y[g * k_len + k];
                            if sy_k != 0.0 {
                                terms.push(self.lower_log_rising_factorial(&a_k, sy_k)?);
                            }
                        }
                        sum_exprs(terms)
                    };
                    let lp = witnesses.apply(raw_lp);
                    self.builder.add_log_density(&lp)?;
                }
            }
        }

        if let Some(pd) = elim.plate_dim {
            if let Some(old) = prev_idx {
                self.plate_indices.insert(pd, old);
            } else {
                self.plate_indices.remove(&pd);
            }
        }
        Ok(())
    }

    /// Lowers exact posterior conditional parameters for [`ConjugateReconEvaluator`]:
    /// - `BetaBinomial`: `[α_g + S_{y,g}, β_g + S_{f,g}]` per group `g`
    /// - `GammaPoisson`: `[α_g + S_{y,g}, β_g + E_g]` per group `g`
    /// - `DirichletMultinomial`: `[α_{g,0} + S_{g,0}, ..., α_{g,K-1} + S_{g,K-1}]` per group `g`
    fn lower_conjugate_recon_params(
        &mut self,
        elim: &NonGaussianConjugateElimination,
        stats: &BoundConjugateStats,
    ) -> Result<Vec<Expr>, String> {
        let prev_idx = elim
            .plate_dim
            .and_then(|pd| self.plate_indices.get(&pd).copied());
        let mut out = Vec::new();
        match elim.family {
            ConjugateFamily::BetaBinomial | ConjugateFamily::GammaPoisson => {
                let p2 = elim
                    .prior_param2
                    .ok_or_else(|| "missing second conjugate prior param".to_owned())?;
                out.reserve(stats.group_count * 2);
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let a = self.lower_expr(elim.prior_param1)?.as_scalar()?.clone();
                    let b = self.lower_expr(p2)?.as_scalar()?.clone();
                    out.push(a + Expr::c(stats.sum_y[g]));
                    out.push(b + Expr::c(stats.sum_aux[g]));
                }
            }
            ConjugateFamily::DirichletMultinomial => {
                let k_len = stats.event_len;
                out.reserve(stats.group_count * k_len);
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let alpha_t = self.lower_expr(elim.prior_param1)?;
                    if alpha_t.data.len() != k_len {
                        return Err(format!(
                            "Dirichlet-Multinomial `{}` alpha len {} != event_len {k_len}",
                            elim.eliminated_name,
                            alpha_t.data.len()
                        ));
                    }
                    for (k, a_k) in alpha_t.data.into_iter().enumerate() {
                        out.push(a_k + Expr::c(stats.sum_y[g * k_len + k]));
                    }
                }
            }
        }
        if let Some(pd) = elim.plate_dim {
            if let Some(old) = prev_idx {
                self.plate_indices.insert(pd, old);
            } else {
                self.plate_indices.remove(&pd);
            }
        }
        Ok(out)
    }

    /// Lowers the dynamic sparse Gaussian precision `q_lower(θ)`, linear term `b(θ)`, and
    /// base scalar `base(θ)` for `elim` into `self.builder` using the precomputed AMD-ordered
    /// [`SparseGaussianPlan`].
    #[allow(clippy::too_many_lines)]
    fn lower_dynamic_block_system(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<(Vec<Expr>, Vec<Expr>, Expr), String> {
        let dim = bound.plan.dim();
        let a_nnz = bound.plan.a_nnz();
        let mut q_terms: Vec<Vec<Expr>> = (0..a_nnz).map(|_| Vec::new()).collect();
        let mut b_terms: Vec<Vec<Expr>> = (0..dim).map(|_| Vec::new()).collect();
        let mut base_terms: Vec<Expr> = Vec::new();

        // 1. Gaussian priors `P(θ)`, `b_prior(θ)`, `base_prior(θ)` for every eliminated var.
        for (v_idx, ev) in elim.vars.iter().enumerate() {
            let &(_, v_off, v_len) = &bound.vars[v_idx];
            if ev.is_non_centered {
                for k in 0..v_len {
                    let p = bound.perm_inv[v_off + k];
                    let diag_slot = bound
                        .plan
                        .find_a_slot(p, p)
                        .ok_or_else(|| format!("missing diagonal slot ({p}, {p})"))?;
                    q_terms[diag_slot].push(Expr::c(1.0));
                }
                #[allow(clippy::cast_precision_loss)]
                base_terms.push(Expr::c(-(v_len as f64) * HALF_LN_2PI));
            } else if let Some(mp) = &ev.markov_prior {
                if v_len == 0 {
                    continue;
                }
                let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
                // t = 0: `x[0] ~ normal(init_mean, init_sd)`
                self.plate_indices.insert(ev.plate_dim, 0);
                let mu0 = self.lower_expr(mp.init_mean)?.as_scalar()?.clone();
                let sd0_expr = mp.init_sd.unwrap_or(ev.prior_sd);
                let sd0 = self.lower_expr(sd0_expr)?.as_scalar()?.clone();
                let sd0_b = self.builder.bind(&sd0)?;
                let w0 = self
                    .builder
                    .bind(&(Expr::c(1.0) / (sd0_b.clone() * sd0_b.clone())))?;
                let p0 = bound.perm_inv[v_off];
                let d0_slot = bound
                    .plan
                    .find_a_slot(p0, p0)
                    .ok_or_else(|| format!("missing diagonal slot ({p0}, {p0})"))?;
                q_terms[d0_slot].push(w0.clone());
                if mu0.as_const() == Some(0.0) {
                    base_terms.push(Expr::c(-HALF_LN_2PI) - sd0_b.ln());
                } else {
                    let mu0_b = self.builder.bind(&mu0)?;
                    b_terms[p0].push(mu0_b.clone() * w0.clone());
                    base_terms.push(
                        Expr::c(-HALF_LN_2PI)
                            - sd0_b.ln()
                            - Expr::c(0.5) * mu0_b.clone() * mu0_b * w0,
                    );
                }

                // t = 1..v_len: `x[t] ~ normal(drift(t) + (±phi(t)) * x[t - 1], prior_sd(t))`
                for t in 1..v_len {
                    self.plate_indices.insert(ev.plate_dim, t);
                    let sd_t = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                    let step_sd_b = self.builder.bind(&sd_t)?;
                    let w_t = self
                        .builder
                        .bind(&(Expr::c(1.0) / (step_sd_b.clone() * step_sd_b.clone())))?;
                    let phi_raw = match mp.step_coef {
                        Some(coef_expr) => self.lower_expr(coef_expr)?.as_scalar()?.clone(),
                        None => Expr::c(1.0),
                    };
                    let phi_expr = if mp.negate_coef { -phi_raw } else { phi_raw };
                    let is_unit_phi = phi_expr.as_const() == Some(1.0);
                    let is_neg_unit_phi = phi_expr.as_const() == Some(-1.0);
                    let p_cur = bound.perm_inv[v_off + t];
                    let p_prev = bound.perm_inv[v_off + t - 1];
                    let d_cur = bound
                        .plan
                        .find_a_slot(p_cur, p_cur)
                        .ok_or_else(|| format!("missing diagonal slot ({p_cur}, {p_cur})"))?;
                    let d_prev = bound
                        .plan
                        .find_a_slot(p_prev, p_prev)
                        .ok_or_else(|| format!("missing diagonal slot ({p_prev}, {p_prev})"))?;
                    let (hi, lo) = if p_cur > p_prev {
                        (p_cur, p_prev)
                    } else {
                        (p_prev, p_cur)
                    };
                    let off_slot = bound
                        .plan
                        .find_a_slot(hi, lo)
                        .ok_or_else(|| format!("missing Markov off-diag slot ({hi}, {lo})"))?;

                    q_terms[d_cur].push(w_t.clone());
                    let phi_bound = if is_unit_phi {
                        q_terms[d_prev].push(w_t.clone());
                        q_terms[off_slot].push(-w_t.clone());
                        None
                    } else if is_neg_unit_phi {
                        q_terms[d_prev].push(w_t.clone());
                        q_terms[off_slot].push(w_t.clone());
                        None
                    } else {
                        let phi_b = self.builder.bind(&phi_expr)?;
                        let w_phi = self.builder.bind(&(w_t.clone() * phi_b.clone()))?;
                        q_terms[d_prev].push(w_phi.clone() * phi_b.clone());
                        q_terms[off_slot].push(-w_phi);
                        Some(phi_b)
                    };

                    if let Some(drift_expr) = mp.step_drift {
                        let d_t = self.lower_expr(drift_expr)?.as_scalar()?.clone();
                        if d_t.as_const() == Some(0.0) {
                            base_terms.push(Expr::c(-HALF_LN_2PI) - step_sd_b.ln());
                        } else {
                            let d_b = self.builder.bind(&d_t)?;
                            let w_d = self.builder.bind(&(w_t.clone() * d_b.clone()))?;
                            b_terms[p_cur].push(w_d.clone());
                            if is_unit_phi {
                                b_terms[p_prev].push(-w_d.clone());
                            } else if is_neg_unit_phi {
                                b_terms[p_prev].push(w_d.clone());
                            } else if let Some(ref phi_b) = phi_bound {
                                b_terms[p_prev].push(-(w_d.clone() * phi_b.clone()));
                            }
                            base_terms.push(
                                Expr::c(-HALF_LN_2PI) - step_sd_b.ln() - Expr::c(0.5) * w_d * d_b,
                            );
                        }
                    } else {
                        base_terms.push(Expr::c(-HALF_LN_2PI) - step_sd_b.ln());
                    }
                }
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(ev.plate_dim, old);
                } else {
                    self.plate_indices.remove(&ev.plate_dim);
                }
            } else {
                let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
                for k in 0..v_len {
                    self.plate_indices.insert(ev.plate_dim, k);
                    let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
                    let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                    let tau_b = self.builder.bind(&tau_k)?;
                    let inv_var = self
                        .builder
                        .bind(&(Expr::c(1.0) / (tau_b.clone() * tau_b.clone())))?;
                    let p = bound.perm_inv[v_off + k];
                    let diag_slot = bound
                        .plan
                        .find_a_slot(p, p)
                        .ok_or_else(|| format!("missing diagonal slot ({p}, {p})"))?;
                    q_terms[diag_slot].push(inv_var.clone());
                    if mu_k.as_const() == Some(0.0) {
                        base_terms.push(Expr::c(-HALF_LN_2PI) - tau_b.ln());
                    } else {
                        let mu_b = self.builder.bind(&mu_k)?;
                        b_terms[p].push(mu_b.clone() * inv_var.clone());
                        base_terms.push(
                            Expr::c(-HALF_LN_2PI)
                                - tau_b.ln()
                                - Expr::c(0.5) * mu_b.clone() * mu_b * inv_var,
                        );
                    }
                }
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(ev.plate_dim, old);
                } else {
                    self.plate_indices.remove(&ev.plate_dim);
                }
            }
        }

        // 2. Dynamic Gaussian observations: `Q += ∑_i w_i a_i a_i^T`, `b += ∑_i w_i r_i a_i`.
        for (obs_idx, obs) in elim.obs_factors.iter().enumerate() {
            let obs_count = self.dim_sizes[&obs.obs_dim];
            let y_raw: Vec<f64> = if let Some(rv) = data.reals.get(&obs.obs_var_name) {
                rv.clone()
            } else if let Some(iv) = data.ints.get(&obs.obs_var_name) {
                #[allow(clippy::cast_precision_loss)]
                iv.iter().map(|&v| v as f64).collect()
            } else {
                return Err(format!("missing observed data `{}`", obs.obs_var_name));
            };
            if y_raw.len() != obs_count {
                return Err(format!(
                    "observed `{}` len {} != plate dim `{}` len {obs_count}",
                    obs.obs_var_name,
                    y_raw.len(),
                    obs.obs_dim_name
                ));
            }
            // Evaluate static `| mi(mask)` BEFORE inspecting `y_raw[i]` (100% NaN-safe).
            let observed_indices: Vec<usize> = if let Some(mask_expr) = obs.missing_mask {
                let prev_idx = self.plate_indices.get(&obs.obs_dim).copied();
                let mut kept = Vec::with_capacity(obs_count);
                for i in 0..obs_count {
                    self.plate_indices.insert(obs.obs_dim, i);
                    if !self.eval_static_missing_indicator(mask_expr)? {
                        kept.push(i);
                    }
                }
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(obs.obs_dim, old);
                } else {
                    self.plate_indices.remove(&obs.obs_dim);
                }
                kept
            } else {
                (0..obs_count).collect()
            };
            for &i in &observed_indices {
                let yi = y_raw[i];
                if !yi.is_finite() {
                    return Err(format!(
                        "non-finite observed `{}` at index {i}: {yi}",
                        obs.obs_var_name
                    ));
                }
            }
            if observed_indices.is_empty() {
                continue;
            }

            // Pre-lower any plate-free `per_coord_scale` vectors for `MatVecDot` terms.
            let mut per_coord_vecs: Vec<Option<Vec<Expr>>> = Vec::with_capacity(obs.terms.len());
            for term in &obs.terms {
                if let DynamicBlockTermAccess::MatVecDot {
                    per_coord_scale: Some(pcs_expr),
                    ..
                } = term.access
                {
                    let tensor = self.lower_expr(pcs_expr)?;
                    let &(_, _, v_len) = &bound.vars[term.var_idx];
                    let vec = if tensor.data.len() == 1 {
                        let s = self.builder.bind(&tensor.data[0])?;
                        vec![s; v_len]
                    } else if tensor.data.len() == v_len {
                        let mut bound_v = Vec::with_capacity(v_len);
                        for e in &tensor.data {
                            bound_v.push(self.builder.bind(e)?);
                        }
                        bound_v
                    } else {
                        return Err(format!(
                            "per_coord_scale len {} != expected {v_len}",
                            tensor.data.len()
                        ));
                    };
                    per_coord_vecs.push(Some(vec));
                } else {
                    per_coord_vecs.push(None);
                }
            }

            let obs_bound = &bound.obs_data[obs_idx];
            // Fast O(a_nnz) hoisted sufficient-statistics path: when `obs_sd`, `offset`, and
            // every `term.scale` are invariant across `obs_dim` and each observation term targets
            // a distinct eliminated variable, hoist `G = A_data^T A_data`, `A_data^T y`,
            // `A_data^T 1`, `sum(y)`, `sum(y^2)` in pure `f64` once at bind time so IR size is
            // strictly `O(a_nnz)` (completely independent of `N`).
            let terms_disjoint_vars = {
                let mut seen = BTreeSet::new();
                obs.terms.iter().all(|t| seen.insert(t.var_idx))
            };
            let hoistable = terms_disjoint_vars
                && !expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
                && obs
                    .offset
                    .is_none_or(|off| !expr_uses_plate(self.density, off, obs.obs_dim, 0))
                && obs.terms.iter().all(|t| {
                    t.scale
                        .is_none_or(|s| !expr_uses_plate(self.density, s, obs.obs_dim, 0))
                });

            if hoistable {
                let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                let sigma_b = self.builder.bind(&sigma_expr)?;
                let w = self
                    .builder
                    .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;
                let offset_b = match obs.offset {
                    Some(off) => {
                        let e = self.lower_expr(off)?.as_scalar()?.clone();
                        Some(self.builder.bind(&e)?)
                    }
                    None => None,
                };

                #[allow(clippy::cast_precision_loss)]
                let n_f64 = observed_indices.len() as f64;
                let y_bar = observed_indices.iter().map(|&i| y_raw[i]).sum::<f64>() / n_f64;
                let sum_y_c: f64 = observed_indices.iter().map(|&i| y_raw[i] - y_bar).sum();
                let ss_y: f64 = observed_indices
                    .iter()
                    .map(|&i| {
                        let d = y_raw[i] - y_bar;
                        d * d
                    })
                    .sum();
                let delta_bar = match &offset_b {
                    None => Expr::c(y_bar),
                    Some(off) => self.builder.bind(&(Expr::c(y_bar) - off.clone()))?,
                };
                let resid_sq = Expr::c(ss_y)
                    + Expr::c(2.0 * sum_y_c) * delta_bar.clone()
                    + Expr::c(n_f64) * delta_bar.clone() * delta_bar.clone();
                base_terms.push(
                    Expr::c(-n_f64 * HALF_LN_2PI)
                        - Expr::c(n_f64) * sigma_b.ln()
                        - Expr::c(0.5) * w.clone() * resid_sq,
                );

                // Per-coordinate dynamic scale `coord_scale[p]` (bound once per coordinate).
                let mut coord_scale: Vec<Option<Expr>> = vec![None; dim];
                for (t_idx, term) in obs.terms.iter().enumerate() {
                    let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                    let is_unit_outer = term.scale.is_none() && !term.negate;
                    let outer_scale = if is_unit_outer {
                        Expr::c(1.0)
                    } else {
                        let raw_scale = match term.scale {
                            Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                            None => Expr::c(1.0),
                        };
                        if term.negate {
                            self.builder.bind(&(-raw_scale))?
                        } else {
                            self.builder.bind(&raw_scale)?
                        }
                    };
                    let pcs = per_coord_vecs[t_idx].as_deref();
                    for k in 0..v_len {
                        let p = bound.perm_inv[v_off + k];
                        let sc = match pcs {
                            Some(pv) if is_unit_outer => pv[k].clone(),
                            Some(pv) => {
                                self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?
                            }
                            None => outer_scale.clone(),
                        };
                        coord_scale[p] = Some(sc);
                    }
                }

                // Accumulate centered pure-f64 sufficient statistics over `observed_indices`:
                // `stat_cyc[p] = sum_i c_{i,p} * (y_i - y_bar)` avoids catastrophic cancellation
                // for arbitrary large shifts `y + 1e8`.
                let mut stat_c = vec![0.0_f64; dim];
                let mut stat_cyc = vec![0.0_f64; dim];
                let mut stat_g = vec![0.0_f64; a_nnz];
                let is_dense_a = a_nnz == dim * (dim + 1) / 2;
                let a_col_ptr = bound.plan.a_col_ptr();
                let mut row_f64: Vec<(usize, f64)> = Vec::new();
                for &i in &observed_indices {
                    let yi_c = y_raw[i] - y_bar;
                    row_f64.clear();
                    for (t_idx, term) in obs.terms.iter().enumerate() {
                        let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                        match &obs_bound.term_data[t_idx] {
                            BoundDynamicTermData::DirectPlate => {
                                row_f64.push((bound.perm_inv[v_off + i], 1.0));
                            }
                            BoundDynamicTermData::IndexedMap(idx_vec) => {
                                row_f64.push((bound.perm_inv[v_off + idx_vec[i]], 1.0));
                            }
                            BoundDynamicTermData::MatVecDot(x_row_major) => {
                                let row_start = i * v_len;
                                for k in 0..v_len {
                                    let x_ik = x_row_major[row_start + k];
                                    if x_ik != 0.0 {
                                        row_f64.push((bound.perm_inv[v_off + k], x_ik));
                                    }
                                }
                            }
                        }
                    }
                    row_f64.sort_unstable_by_key(|&(p, _)| p);
                    for (idx_a, &(pa, ca)) in row_f64.iter().enumerate() {
                        stat_c[pa] += ca;
                        stat_cyc[pa] += ca * yi_c;
                        let diag_slot = if is_dense_a {
                            a_col_ptr[pa]
                        } else {
                            bound
                                .plan
                                .find_a_slot(pa, pa)
                                .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?
                        };
                        stat_g[diag_slot] += ca * ca;
                        for &(pb, cb) in &row_f64[(idx_a + 1)..] {
                            let slot = if is_dense_a {
                                a_col_ptr[pa] + (pb - pa)
                            } else {
                                bound
                                    .plan
                                    .find_a_slot(pb, pa)
                                    .ok_or_else(|| format!("missing lower slot ({pb}, {pa})"))?
                            };
                            stat_g[slot] += ca * cb;
                        }
                    }
                }

                // Emit O(dim) linear terms and O(a_nnz) precision terms.
                for p in 0..dim {
                    if stat_c[p] == 0.0 && stat_cyc[p] == 0.0 {
                        continue;
                    }
                    let Some(ref sc) = coord_scale[p] else {
                        continue;
                    };
                    let rhs = Expr::c(stat_cyc[p]) + delta_bar.clone() * Expr::c(stat_c[p]);
                    if sc.as_const() == Some(1.0) {
                        b_terms[p].push(w.clone() * rhs);
                    } else {
                        b_terms[p].push(w.clone() * sc.clone() * rhs);
                    }
                }
                for col in 0..dim {
                    let Some(ref sc_c) = coord_scale[col] else {
                        continue;
                    };
                    let w_sc_c = if sc_c.as_const() == Some(1.0) {
                        w.clone()
                    } else {
                        self.builder.bind(&(w.clone() * sc_c.clone()))?
                    };
                    for slot in bound.plan.a_col_ptr()[col]..bound.plan.a_col_ptr()[col + 1] {
                        let g_val = stat_g[slot];
                        if g_val == 0.0 {
                            continue;
                        }
                        let row = bound.plan.a_row_idx()[slot];
                        let Some(ref sc_r) = coord_scale[row] else {
                            continue;
                        };
                        if sc_r.as_const() == Some(1.0) {
                            q_terms[slot].push(w_sc_c.clone() * Expr::c(g_val));
                        } else {
                            q_terms[slot].push(w_sc_c.clone() * sc_r.clone() * Expr::c(g_val));
                        }
                    }
                }
                continue;
            }

            // Group-hoisted O(G + a_nnz) fast path for group-level heteroscedastic models (e.g.
            // `gdsem_heteroscedastic` with `obs_sd = exp(eta_s[g1[i]])` at large `N = 2000`):
            // when `obs_sd` depends on `obs_dim` exclusively through a single `Index(G)[obs_dim]`
            // data map and `offset`/`term.scale` are `obs_dim`-invariant, aggregate centered
            // sufficient statistics per group `g in 0..G` so IR size is strictly independent of `N`.
            let group_hoist_var = if terms_disjoint_vars
                && obs
                    .offset
                    .is_none_or(|off| !expr_uses_plate(self.density, off, obs.obs_dim, 0))
                && obs.terms.iter().all(|t| {
                    t.scale
                        .is_none_or(|s| !expr_uses_plate(self.density, s, obs.obs_dim, 0))
                }) {
                extract_sole_obs_group_index_var(self.density, obs.obs_sd, obs.obs_dim)
            } else {
                None
            };

            if let Some((sd_group_var, sd_group_dim)) = group_hoist_var
                && let Some(g_count) = self.dim_sizes.get(&sd_group_dim).copied()
                && let Some(im_name) = self
                    .density
                    .data_vars
                    .iter()
                    .find(|v| v.id == sd_group_var)
                    .map(|v| v.name.as_str())
                && let Some(raw_g) = data.ints.get(im_name)
                && raw_g.len() == obs_count
            {
                let mut obs_by_group: Vec<Vec<usize>> = (0..g_count).map(|_| Vec::new()).collect();
                let mut valid_groups = true;
                for &i in &observed_indices {
                    let gv = raw_g[i];
                    if let Some(gu) = usize::try_from(gv).ok().filter(|&v| v < g_count) {
                        obs_by_group[gu].push(i);
                    } else {
                        valid_groups = false;
                        break;
                    }
                }
                if valid_groups {
                    let offset_b = match obs.offset {
                        Some(off) => {
                            let e = self.lower_expr(off)?.as_scalar()?.clone();
                            Some(self.builder.bind(&e)?)
                        }
                        None => None,
                    };
                    let mut coord_scale: Vec<Option<Expr>> = vec![None; dim];
                    for (t_idx, term) in obs.terms.iter().enumerate() {
                        let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                        let raw_scale = match term.scale {
                            Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                            None => Expr::c(1.0),
                        };
                        let outer_scale = if term.negate {
                            self.builder.bind(&(-raw_scale))?
                        } else {
                            self.builder.bind(&raw_scale)?
                        };
                        let pcs = per_coord_vecs[t_idx].as_deref();
                        for k in 0..v_len {
                            let p = bound.perm_inv[v_off + k];
                            let sc = match pcs {
                                Some(pv) => {
                                    self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?
                                }
                                None => outer_scale.clone(),
                            };
                            coord_scale[p] = Some(sc);
                        }
                    }

                    let prev_idx = self.plate_indices.get(&obs.obs_dim).copied();
                    let mut row_f64: Vec<(usize, f64)> = Vec::new();
                    for group_obs in &obs_by_group {
                        if group_obs.is_empty() {
                            continue;
                        }
                        let rep_i = group_obs[0];
                        self.plate_indices.insert(obs.obs_dim, rep_i);
                        let sigma_g = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                        let sigma_b = self.builder.bind(&sigma_g)?;
                        let w_g = self
                            .builder
                            .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;

                        #[allow(clippy::cast_precision_loss)]
                        let ng_f64 = group_obs.len() as f64;
                        let y_bar_g = group_obs.iter().map(|&i| y_raw[i]).sum::<f64>() / ng_f64;
                        let sum_y_c_g: f64 = group_obs.iter().map(|&i| y_raw[i] - y_bar_g).sum();
                        let ss_y_g: f64 = group_obs
                            .iter()
                            .map(|&i| {
                                let d = y_raw[i] - y_bar_g;
                                d * d
                            })
                            .sum();
                        let delta_bar_g = match &offset_b {
                            None => Expr::c(y_bar_g),
                            Some(off) => self.builder.bind(&(Expr::c(y_bar_g) - off.clone()))?,
                        };
                        let resid_sq_g = Expr::c(ss_y_g)
                            + Expr::c(2.0 * sum_y_c_g) * delta_bar_g.clone()
                            + Expr::c(ng_f64) * delta_bar_g.clone() * delta_bar_g.clone();
                        base_terms.push(
                            Expr::c(-ng_f64 * HALF_LN_2PI)
                                - Expr::c(ng_f64) * sigma_b.ln()
                                - Expr::c(0.5) * w_g.clone() * resid_sq_g,
                        );

                        let mut g_c: BTreeMap<usize, f64> = BTreeMap::new();
                        let mut g_cyc: BTreeMap<usize, f64> = BTreeMap::new();
                        let mut g_slots: BTreeMap<usize, f64> = BTreeMap::new();
                        for &i in group_obs {
                            let yi_c = y_raw[i] - y_bar_g;
                            row_f64.clear();
                            for (t_idx, term) in obs.terms.iter().enumerate() {
                                let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                                match &obs_bound.term_data[t_idx] {
                                    BoundDynamicTermData::DirectPlate => {
                                        row_f64.push((bound.perm_inv[v_off + i], 1.0));
                                    }
                                    BoundDynamicTermData::IndexedMap(idx_vec) => {
                                        row_f64.push((bound.perm_inv[v_off + idx_vec[i]], 1.0));
                                    }
                                    BoundDynamicTermData::MatVecDot(x_row_major) => {
                                        let row_start = i * v_len;
                                        for k in 0..v_len {
                                            let x_ik = x_row_major[row_start + k];
                                            if x_ik != 0.0 {
                                                row_f64.push((bound.perm_inv[v_off + k], x_ik));
                                            }
                                        }
                                    }
                                }
                            }
                            row_f64.sort_unstable_by_key(|&(p, _)| p);
                            for (idx_a, &(pa, ca)) in row_f64.iter().enumerate() {
                                *g_c.entry(pa).or_insert(0.0) += ca;
                                *g_cyc.entry(pa).or_insert(0.0) += ca * yi_c;
                                let diag_slot = bound
                                    .plan
                                    .find_a_slot(pa, pa)
                                    .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?;
                                *g_slots.entry(diag_slot).or_insert(0.0) += ca * ca;
                                for &(pb, cb) in &row_f64[(idx_a + 1)..] {
                                    let slot = bound.plan.find_a_slot(pb, pa).ok_or_else(|| {
                                        format!("missing lower slot ({pb}, {pa})")
                                    })?;
                                    *g_slots.entry(slot).or_insert(0.0) += ca * cb;
                                }
                            }
                        }
                        for (&p, &sc_val) in &g_c {
                            let cyc_val = g_cyc.get(&p).copied().unwrap_or(0.0);
                            if sc_val == 0.0 && cyc_val == 0.0 {
                                continue;
                            }
                            let Some(ref sc) = coord_scale[p] else {
                                continue;
                            };
                            let rhs = Expr::c(cyc_val) + delta_bar_g.clone() * Expr::c(sc_val);
                            b_terms[p].push(w_g.clone() * sc.clone() * rhs);
                        }
                        for (&slot, &g_val) in &g_slots {
                            if g_val == 0.0 {
                                continue;
                            }
                            let row = bound.plan.a_row_idx()[slot];
                            let col = match bound.plan.a_col_ptr().binary_search(&slot) {
                                Ok(c) => c,
                                Err(next_c) => next_c - 1,
                            };
                            let (Some(sc_r), Some(sc_c)) = (&coord_scale[row], &coord_scale[col])
                            else {
                                continue;
                            };
                            q_terms[slot]
                                .push(w_g.clone() * sc_r.clone() * sc_c.clone() * Expr::c(g_val));
                        }
                    }
                    if let Some(old) = prev_idx {
                        self.plate_indices.insert(obs.obs_dim, old);
                    } else {
                        self.plate_indices.remove(&obs.obs_dim);
                    }
                    continue;
                }
            }

            let prev_idx = self.plate_indices.get(&obs.obs_dim).copied();
            for &i in &observed_indices {
                let yi = y_raw[i];
                self.plate_indices.insert(obs.obs_dim, i);
                let sigma_i = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                let sigma_b = self.builder.bind(&sigma_i)?;
                let w_i = self
                    .builder
                    .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;
                let offset_i = match obs.offset {
                    Some(off) => self.lower_expr(off)?.as_scalar()?.clone(),
                    None => Expr::c(0.0),
                };
                let r_i = self.builder.bind(&(Expr::c(yi) - offset_i))?;
                base_terms.push(
                    Expr::c(-HALF_LN_2PI)
                        - sigma_b.ln()
                        - Expr::c(0.5) * w_i.clone() * r_i.clone() * r_i.clone(),
                );

                // Assemble sparse row `a_i` in permuted coordinates (merging any duplicate cols).
                let mut row_map: BTreeMap<usize, Vec<Expr>> = BTreeMap::new();
                for (t_idx, term) in obs.terms.iter().enumerate() {
                    let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                    let raw_scale = match term.scale {
                        Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                        None => Expr::c(1.0),
                    };
                    let outer_scale = if term.negate {
                        self.builder.bind(&(-raw_scale))?
                    } else {
                        self.builder.bind(&raw_scale)?
                    };

                    match &obs_bound.term_data[t_idx] {
                        BoundDynamicTermData::DirectPlate => {
                            let p = bound.perm_inv[v_off + i];
                            row_map.entry(p).or_default().push(outer_scale);
                        }
                        BoundDynamicTermData::IndexedMap(idx_vec) => {
                            let p = bound.perm_inv[v_off + idx_vec[i]];
                            row_map.entry(p).or_default().push(outer_scale);
                        }
                        BoundDynamicTermData::MatVecDot(x_row_major) => {
                            let row_start = i * v_len;
                            let pcs = per_coord_vecs[t_idx].as_deref();
                            for k in 0..v_len {
                                let x_ik = x_row_major[row_start + k];
                                if x_ik == 0.0 {
                                    continue;
                                }
                                let mut coeff = Expr::c(x_ik) * outer_scale.clone();
                                if let Some(pcs_v) = pcs {
                                    coeff = coeff * pcs_v[k].clone();
                                }
                                let coeff_b = self.builder.bind(&coeff)?;
                                let p = bound.perm_inv[v_off + k];
                                row_map.entry(p).or_default().push(coeff_b);
                            }
                        }
                    }
                }

                let mut row_entries: Vec<(usize, Expr)> = Vec::with_capacity(row_map.len());
                for (p, parts) in row_map {
                    let merged = if parts.len() == 1 {
                        parts.into_iter().next().unwrap()
                    } else {
                        self.builder.bind(&sum_exprs(parts))?
                    };
                    row_entries.push((p, merged));
                }

                let w_r = self.builder.bind(&(w_i.clone() * r_i))?;
                for (idx_a, &(pa, ref ca)) in row_entries.iter().enumerate() {
                    b_terms[pa].push(w_r.clone() * ca.clone());
                    let w_ca = self.builder.bind(&(w_i.clone() * ca.clone()))?;
                    let diag_slot = bound
                        .plan
                        .find_a_slot(pa, pa)
                        .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?;
                    q_terms[diag_slot].push(w_ca.clone() * ca.clone());
                    for &(pb, ref cb) in &row_entries[(idx_a + 1)..] {
                        // Since `row_entries` comes from a `BTreeMap`, `pb > pa`.
                        let slot = bound
                            .plan
                            .find_a_slot(pb, pa)
                            .ok_or_else(|| format!("missing lower slot ({pb}, {pa})"))?;
                        q_terms[slot].push(w_ca.clone() * cb.clone());
                    }
                }
            }

            if let Some(old) = prev_idx {
                self.plate_indices.insert(obs.obs_dim, old);
            } else {
                self.plate_indices.remove(&obs.obs_dim);
            }
        }

        let q_lower: Vec<Expr> = q_terms.into_iter().map(sum_exprs).collect();
        let linear_b: Vec<Expr> = b_terms.into_iter().map(sum_exprs).collect();
        let base = sum_exprs(base_terms);
        Ok((q_lower, linear_b, base))
    }

    /// Exact Woodbury dual marginal log-density for a single non-Markov `MatVecDot` block with
    /// `0 < N < P`:
    ///
    /// `y | θ ~ N(c + X (s ⊙ μ), Σ(θ))`,  `Σ(θ) = σ² I_N + X diag((s ⊙ τ)²) X^T`,
    ///
    /// evaluated in `O(N² P + N³)` using `ConstMatMul` + blocked `faer` `Cholesky(N)` + `SolveLower(N)`.
    #[allow(clippy::too_many_lines)]
    fn try_lower_dynamic_block_woodbury_marginal(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<bool, String> {
        if elim.vars.len() != 1 || elim.obs_factors.len() != 1 {
            return Ok(false);
        }
        let ev = &elim.vars[0];
        let obs = &elim.obs_factors[0];
        if ev.markov_prior.is_some()
            || obs.missing_mask.is_some()
            || obs.terms.len() != 1
            || expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
            || obs
                .offset
                .is_some_and(|off| expr_uses_plate(self.density, off, obs.obs_dim, 0))
            || obs.terms[0]
                .scale
                .is_some_and(|s| expr_uses_plate(self.density, s, obs.obs_dim, 0))
        {
            return Ok(false);
        }
        let term = &obs.terms[0];
        let DynamicBlockTermAccess::MatVecDot {
            per_coord_scale, ..
        } = term.access
        else {
            return Ok(false);
        };
        let obs_count = self.dim_sizes[&obs.obs_dim];
        let &(_, _, v_len) = &bound.vars[0];
        if obs_count == 0 || obs_count >= v_len {
            return Ok(false);
        }
        let BoundDynamicTermData::MatVecDot(ref x_row_major) = bound.obs_data[0].term_data[0]
        else {
            return Ok(false);
        };

        let y_raw: Vec<f64> = if let Some(rv) = data.reals.get(&obs.obs_var_name) {
            rv.clone()
        } else if let Some(iv) = data.ints.get(&obs.obs_var_name) {
            #[allow(clippy::cast_precision_loss)]
            iv.iter().map(|&v| v as f64).collect()
        } else {
            return Err(format!("missing observed data `{}`", obs.obs_var_name));
        };
        if y_raw.len() != obs_count {
            return Err(format!(
                "observed `{}` len {} != plate dim `{}` len {obs_count}",
                obs.obs_var_name,
                y_raw.len(),
                obs.obs_dim_name
            ));
        }
        for (i, &yi) in y_raw.iter().enumerate() {
            if !yi.is_finite() {
                return Err(format!(
                    "non-finite observed `{}` at index {i}: {yi}",
                    obs.obs_var_name
                ));
            }
        }

        // Lower `sigma^2`, optional `offset`, and per-coordinate scale `s[j]`.
        let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
        let sigma_b = self.builder.bind(&sigma_expr)?;
        let mut scale_guards = vec![sigma_b.clone().apply(UnOp::AssertPosFinite)];
        let sigma2 = self.builder.bind(&(sigma_b.clone() * sigma_b))?;
        let offset_b = match obs.offset {
            Some(off) => {
                let e = self.lower_expr(off)?.as_scalar()?.clone();
                Some(self.builder.bind(&e)?)
            }
            None => None,
        };
        let is_unit_outer = term.scale.is_none() && !term.negate;
        let outer_scale = if is_unit_outer {
            Expr::c(1.0)
        } else {
            let raw_scale = match term.scale {
                Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                None => Expr::c(1.0),
            };
            if term.negate {
                self.builder.bind(&(-raw_scale))?
            } else {
                self.builder.bind(&raw_scale)?
            }
        };
        let pcs_vec: Option<Vec<Expr>> = if let Some(pcs_expr) = per_coord_scale {
            let tensor = self.lower_expr(pcs_expr)?;
            if tensor.data.len() == 1 {
                let s = self.builder.bind(&tensor.data[0])?;
                Some(vec![s; v_len])
            } else if tensor.data.len() == v_len {
                let mut bound_v = Vec::with_capacity(v_len);
                for e in &tensor.data {
                    bound_v.push(self.builder.bind(e)?);
                }
                Some(bound_v)
            } else {
                return Err(format!(
                    "per_coord_scale len {} != expected {v_len}",
                    tensor.data.len()
                ));
            }
        } else {
            None
        };

        let mut scales = Vec::with_capacity(v_len);
        for k in 0..v_len {
            let sc = match pcs_vec.as_deref() {
                Some(pv) if is_unit_outer => pv[k].clone(),
                Some(pv) => self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?,
                None => outer_scale.clone(),
            };
            scales.push(sc);
        }

        // Prior moments `(mu_j, tau_j)` -> effective variance `v_j = (s_j * tau_j)^2` and
        // shifted mean `s_j * mu_j`.
        let mut var_diag = Vec::with_capacity(v_len);
        let mut scaled_mu = Vec::with_capacity(v_len);
        let mut has_nonzero_mu = false;
        if ev.is_non_centered {
            for sc in &scales {
                var_diag.push(self.builder.bind(&(sc.clone() * sc.clone()))?);
            }
        } else {
            let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
            for (k, sc) in scales.iter().enumerate() {
                self.plate_indices.insert(ev.plate_dim, k);
                let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
                let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                let tau_b = self.builder.bind(&tau_k)?;
                scale_guards.push(tau_b.clone().apply(UnOp::AssertPosFinite));
                let d_k = if sc.as_const() == Some(1.0) {
                    tau_b
                } else {
                    self.builder.bind(&(sc.clone() * tau_b))?
                };
                var_diag.push(self.builder.bind(&(d_k.clone() * d_k))?);
                if mu_k.as_const() != Some(0.0) {
                    has_nonzero_mu = true;
                }
                scaled_mu.push(sc.clone() * mu_k);
            }
            if let Some(old) = prev_idx {
                self.plate_indices.insert(ev.plate_dim, old);
            } else {
                self.plate_indices.remove(&ev.plate_dim);
            }
        }

        // Transpose `X` (`N x P` row-major) into column-major (`N x P`) for `ConstMatMul`.
        let mut x_col_major = vec![0.0_f64; obs_count * v_len];
        for i in 0..obs_count {
            let row_off = i * v_len;
            for j in 0..v_len {
                x_col_major[j * obs_count + i] = x_row_major[row_off + j];
            }
        }

        let prior_mean_proj: Option<Vec<Expr>> = if has_nonzero_mu {
            Some(self.builder.const_mat_mul(
                obs_count,
                v_len,
                x_col_major.clone(),
                1,
                &scaled_mu,
            )?)
        } else {
            None
        };

        let mut resid = Vec::with_capacity(obs_count);
        for (i, &yi) in y_raw.iter().enumerate() {
            let mut r = match &offset_b {
                None => Expr::c(yi),
                Some(off) => Expr::c(yi) - off.clone(),
            };
            if let Some(ref mp) = prior_mean_proj {
                r = r - mp[i].clone();
            }
            resid.push(self.builder.bind(&r)?);
        }

        // `B = diag(v) X^T` (`P x N` column-major): column `i` has `B[j, i] = v_j * X[i, j]`.
        let mut b_col_major = Vec::with_capacity(v_len * obs_count);
        for i in 0..obs_count {
            let row_off = i * v_len;
            for (j, vj) in var_diag.iter().enumerate() {
                let x_ij = x_row_major[row_off + j];
                if x_ij == 0.0 {
                    b_col_major.push(Expr::c(0.0));
                } else {
                    b_col_major.push(vj.clone() * Expr::c(x_ij));
                }
            }
        }
        // `C = X B = X diag(v) X^T` (`N x N` column-major, `faer` BLAS-3 GEMM + VJP).
        let c_mat =
            self.builder
                .const_mat_mul(obs_count, v_len, x_col_major, obs_count, &b_col_major)?;

        // Row-packed lower triangle of `Sigma = sigma^2 I_N + C`.
        let mut sigma_packed = Vec::with_capacity(obs_count * (obs_count + 1) / 2);
        for i in 0..obs_count {
            for j in 0..=i {
                let entry = c_mat[j * obs_count + i].clone();
                if i == j {
                    sigma_packed.push(entry + sigma2.clone());
                } else {
                    sigma_packed.push(entry);
                }
            }
        }

        let l_packed = self.builder.cholesky_op(obs_count, &sigma_packed)?;
        let z = self.builder.solve_lower(obs_count, &l_packed, &resid)?;
        let mut diag_lns = Vec::with_capacity(obs_count);
        let mut quad_terms = Vec::with_capacity(obs_count);
        for i in 0..obs_count {
            diag_lns.push(l_packed[packed_lower_idx(i, i)].clone().ln());
            quad_terms.push(z[i].clone() * z[i].clone());
        }
        #[allow(clippy::cast_precision_loss)]
        let lp = Expr::c(-(obs_count as f64) * HALF_LN_2PI)
            - sum_exprs(diag_lns)
            - Expr::c(0.5) * sum_exprs(quad_terms)
            + sum_exprs(scale_guards);
        self.builder.add_log_density(&lp)?;
        Ok(true)
    }

    /// Whitened conditional reconstruction system for a single centered non-Markov `MatVecDot`
    /// block (`x = mu + tau ⊙ z`, `z ~ N(0, I_P)`):
    ///
    /// Returns `Some((q_tilde_lower, b_tilde, mu_orig, tau_orig))` where
    /// `Q_tilde = I_P + (1/σ²) diag(s ⊙ τ) G diag(s ⊙ τ)` and
    /// `b_tilde = (1/σ²) diag(s ⊙ τ) X^T (y - c - X(s ⊙ μ))`, with zero division by `τ_k²`
    /// (numerically exact even when `τ_k = 1e-200`).
    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    fn try_lower_dynamic_block_whitened_recon_system(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<Option<(Vec<Expr>, Vec<Expr>, Vec<Expr>, Vec<Expr>)>, String> {
        if elim.vars.len() != 1 || elim.obs_factors.len() != 1 {
            return Ok(None);
        }
        let ev = &elim.vars[0];
        let obs = &elim.obs_factors[0];
        if ev.is_non_centered
            || ev.markov_prior.is_some()
            || obs.missing_mask.is_some()
            || obs.terms.len() != 1
            || expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
            || obs
                .offset
                .is_some_and(|off| expr_uses_plate(self.density, off, obs.obs_dim, 0))
            || obs.terms[0]
                .scale
                .is_some_and(|s| expr_uses_plate(self.density, s, obs.obs_dim, 0))
        {
            return Ok(None);
        }
        let term = &obs.terms[0];
        let DynamicBlockTermAccess::MatVecDot {
            per_coord_scale, ..
        } = term.access
        else {
            return Ok(None);
        };
        let obs_count = self.dim_sizes[&obs.obs_dim];
        let &(_, _, v_len) = &bound.vars[0];
        if obs_count == 0 || v_len == 0 {
            return Ok(None);
        }
        let BoundDynamicTermData::MatVecDot(ref x_row_major) = bound.obs_data[0].term_data[0]
        else {
            return Ok(None);
        };

        let y_raw: Vec<f64> = if let Some(rv) = data.reals.get(&obs.obs_var_name) {
            rv.clone()
        } else if let Some(iv) = data.ints.get(&obs.obs_var_name) {
            #[allow(clippy::cast_precision_loss)]
            iv.iter().map(|&v| v as f64).collect()
        } else {
            return Err(format!("missing observed data `{}`", obs.obs_var_name));
        };
        if y_raw.len() != obs_count {
            return Err(format!(
                "observed `{}` len {} != plate dim `{}` len {obs_count}",
                obs.obs_var_name,
                y_raw.len(),
                obs.obs_dim_name
            ));
        }
        for (i, &yi) in y_raw.iter().enumerate() {
            if !yi.is_finite() {
                return Err(format!(
                    "non-finite observed `{}` at index {i}: {yi}",
                    obs.obs_var_name
                ));
            }
        }

        let dim = bound.plan.dim();
        let a_nnz = bound.plan.a_nnz();
        let is_dense_a = a_nnz == dim * (dim + 1) / 2;
        let a_col_ptr = bound.plan.a_col_ptr();
        let a_row_idx = bound.plan.a_row_idx();

        #[allow(clippy::cast_precision_loss)]
        let n_f64 = obs_count as f64;
        let y_bar = y_raw.iter().sum::<f64>() / n_f64;

        let mut stat_c = vec![0.0_f64; dim];
        let mut stat_cyc = vec![0.0_f64; dim];
        let mut stat_g = vec![0.0_f64; a_nnz];
        let mut row_f64: Vec<(usize, f64)> = Vec::with_capacity(v_len);
        for (i, &yi) in y_raw.iter().enumerate() {
            let yi_c = yi - y_bar;
            row_f64.clear();
            let row_start = i * v_len;
            for k in 0..v_len {
                let x_ik = x_row_major[row_start + k];
                if x_ik != 0.0 {
                    row_f64.push((bound.perm_inv[k], x_ik));
                }
            }
            row_f64.sort_unstable_by_key(|&(p, _)| p);
            for (idx_a, &(pa, ca)) in row_f64.iter().enumerate() {
                stat_c[pa] += ca;
                stat_cyc[pa] += ca * yi_c;
                let diag_slot = if is_dense_a {
                    a_col_ptr[pa]
                } else {
                    bound
                        .plan
                        .find_a_slot(pa, pa)
                        .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?
                };
                stat_g[diag_slot] += ca * ca;
                for &(pb, cb) in &row_f64[(idx_a + 1)..] {
                    let slot = if is_dense_a {
                        a_col_ptr[pa] + (pb - pa)
                    } else {
                        bound
                            .plan
                            .find_a_slot(pb, pa)
                            .ok_or_else(|| format!("missing lower slot ({pb}, {pa})"))?
                    };
                    stat_g[slot] += ca * cb;
                }
            }
        }

        let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
        let sigma_b = self.builder.bind(&sigma_expr)?;
        let sigma_guard = sigma_b.clone().apply(UnOp::AssertPosFinite);
        let w = self
            .builder
            .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b) + sigma_guard))?;
        let offset_b = match obs.offset {
            Some(off) => {
                let e = self.lower_expr(off)?.as_scalar()?.clone();
                Some(self.builder.bind(&e)?)
            }
            None => None,
        };
        let delta_bar = match &offset_b {
            None => Expr::c(y_bar),
            Some(off) => self.builder.bind(&(Expr::c(y_bar) - off.clone()))?,
        };

        let is_unit_outer = term.scale.is_none() && !term.negate;
        let outer_scale = if is_unit_outer {
            Expr::c(1.0)
        } else {
            let raw_scale = match term.scale {
                Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                None => Expr::c(1.0),
            };
            if term.negate {
                self.builder.bind(&(-raw_scale))?
            } else {
                self.builder.bind(&raw_scale)?
            }
        };
        let pcs_vec: Option<Vec<Expr>> = if let Some(pcs_expr) = per_coord_scale {
            let tensor = self.lower_expr(pcs_expr)?;
            if tensor.data.len() == 1 {
                let s = self.builder.bind(&tensor.data[0])?;
                Some(vec![s; v_len])
            } else if tensor.data.len() == v_len {
                let mut bound_v = Vec::with_capacity(v_len);
                for e in &tensor.data {
                    bound_v.push(self.builder.bind(e)?);
                }
                Some(bound_v)
            } else {
                return Err(format!(
                    "per_coord_scale len {} != expected {v_len}",
                    tensor.data.len()
                ));
            }
        } else {
            None
        };

        let mut mu_orig = Vec::with_capacity(v_len);
        let mut tau_orig = Vec::with_capacity(v_len);
        let mut scaled_mu = Vec::with_capacity(v_len);
        let mut has_nonzero_mu = false;
        let mut d_perm = vec![Expr::c(0.0); dim];
        let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
        for k in 0..v_len {
            self.plate_indices.insert(ev.plate_dim, k);
            let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
            let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
            let mu_b = self.builder.bind(&mu_k)?;
            let tau_b = self.builder.bind(&tau_k)?;
            let sc = match pcs_vec.as_deref() {
                Some(pv) if is_unit_outer => pv[k].clone(),
                Some(pv) => self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?,
                None => outer_scale.clone(),
            };
            if mu_k.as_const() != Some(0.0) {
                has_nonzero_mu = true;
            }
            scaled_mu.push(sc.clone() * mu_b.clone());
            let d_k = if sc.as_const() == Some(1.0) {
                tau_b.clone()
            } else {
                self.builder.bind(&(sc * tau_b.clone()))?
            };
            d_perm[bound.perm_inv[k]] = d_k;
            mu_orig.push(mu_b);
            tau_orig.push(tau_b);
        }
        if let Some(old) = prev_idx {
            self.plate_indices.insert(ev.plate_dim, old);
        } else {
            self.plate_indices.remove(&ev.plate_dim);
        }

        // When `prior_mean != 0`, compute `r = y - offset - X (s ⊙ μ)` and `X^T r` directly
        // (zero catastrophic cancellation when `y ≈ X (s ⊙ μ)` at `1e8` scale!).
        let direct_xtr: Option<Vec<Expr>> = if has_nonzero_mu {
            let mut x_col_major = vec![0.0_f64; obs_count * v_len];
            for i in 0..obs_count {
                let row_off = i * v_len;
                for j in 0..v_len {
                    x_col_major[j * obs_count + i] = x_row_major[row_off + j];
                }
            }
            let x_mu = self
                .builder
                .const_mat_mul(obs_count, v_len, x_col_major, 1, &scaled_mu)?;
            let mut resid = Vec::with_capacity(obs_count);
            for (i, &yi) in y_raw.iter().enumerate() {
                let r = match &offset_b {
                    None => Expr::c(yi) - x_mu[i].clone(),
                    Some(off) => Expr::c(yi) - off.clone() - x_mu[i].clone(),
                };
                resid.push(self.builder.bind(&r)?);
            }
            // `x_row_major` (`N x P` row-major) is identical to `X^T` (`P x N` column-major).
            Some(
                self.builder
                    .const_mat_mul(v_len, obs_count, x_row_major.clone(), 1, &resid)?,
            )
        } else {
            None
        };

        let mut w_d = Vec::with_capacity(dim);
        let mut b_tilde = Vec::with_capacity(dim);
        for p in 0..dim {
            let wd_p = self.builder.bind(&(w.clone() * d_perm[p].clone()))?;
            let rhs_p = match &direct_xtr {
                Some(xtr) => xtr[bound.perm_fwd[p]].clone(),
                None => Expr::c(stat_cyc[p]) + delta_bar.clone() * Expr::c(stat_c[p]),
            };
            b_tilde.push(wd_p.clone() * rhs_p);
            w_d.push(wd_p);
        }

        let mut q_tilde_lower = vec![Expr::c(0.0); a_nnz];
        for (col, wd_c) in w_d.iter().enumerate() {
            let start = a_col_ptr[col];
            let end = a_col_ptr[col + 1];
            for (slot, &row) in (start..end).zip(&a_row_idx[start..end]) {
                let g_val = stat_g[slot];
                let entry = if g_val == 0.0 {
                    if row == col {
                        Expr::c(1.0)
                    } else {
                        Expr::c(0.0)
                    }
                } else {
                    let prod = wd_c.clone() * d_perm[row].clone() * Expr::c(g_val);
                    if row == col {
                        Expr::c(1.0) + prod
                    } else {
                        prod
                    }
                };
                q_tilde_lower[slot] = entry;
            }
        }

        Ok(Some((q_tilde_lower, b_tilde, mu_orig, tau_orig)))
    }

    /// Exact whitened primal marginal log-density for a single non-Markov `MatVecDot` block
    /// with `1 <= P <= N`:
    ///
    /// Substitutes `x = μ + τ ⊙ z` (`z ~ N(0, I_P)`) so
    /// `Q_tilde = I_P + (1/σ²) diag(s ⊙ τ) (X^T X) diag(s ⊙ τ)` and residual
    /// `r = y - c - X (s ⊙ μ)` (evaluated strictly in `O(P^2)` via hoisted `G = X^T X`),
    /// avoiding any division by `τ_k²` (exact even when `τ_k = 1e-200` with nonzero `μ`!) and
    /// factoring `Q_tilde` via `Cholesky(P)` + `SolveLower(P)`.
    #[allow(clippy::too_many_lines)]
    fn try_lower_dynamic_block_whitened_primal_marginal(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<bool, String> {
        if elim.vars.len() != 1 || elim.obs_factors.len() != 1 {
            return Ok(false);
        }
        let ev = &elim.vars[0];
        let obs = &elim.obs_factors[0];
        if ev.markov_prior.is_some()
            || obs.missing_mask.is_some()
            || obs.terms.len() != 1
            || expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
            || obs
                .offset
                .is_some_and(|off| expr_uses_plate(self.density, off, obs.obs_dim, 0))
            || obs.terms[0]
                .scale
                .is_some_and(|s| expr_uses_plate(self.density, s, obs.obs_dim, 0))
        {
            return Ok(false);
        }
        let term = &obs.terms[0];
        let DynamicBlockTermAccess::MatVecDot {
            per_coord_scale, ..
        } = term.access
        else {
            return Ok(false);
        };
        let obs_count = self.dim_sizes[&obs.obs_dim];
        let &(_, _, v_len) = &bound.vars[0];
        if obs_count == 0 || v_len == 0 || obs_count < v_len {
            return Ok(false);
        }
        let BoundDynamicTermData::MatVecDot(ref x_row_major) = bound.obs_data[0].term_data[0]
        else {
            return Ok(false);
        };

        let y_raw: Vec<f64> = if let Some(rv) = data.reals.get(&obs.obs_var_name) {
            rv.clone()
        } else if let Some(iv) = data.ints.get(&obs.obs_var_name) {
            #[allow(clippy::cast_precision_loss)]
            iv.iter().map(|&v| v as f64).collect()
        } else {
            return Err(format!("missing observed data `{}`", obs.obs_var_name));
        };
        if y_raw.len() != obs_count {
            return Err(format!(
                "observed `{}` len {} != plate dim `{}` len {obs_count}",
                obs.obs_var_name,
                y_raw.len(),
                obs.obs_dim_name
            ));
        }
        for (i, &yi) in y_raw.iter().enumerate() {
            if !yi.is_finite() {
                return Err(format!(
                    "non-finite observed `{}` at index {i}: {yi}",
                    obs.obs_var_name
                ));
            }
        }

        // Centered pure-f64 sufficient statistics hoisted once at bind time (`O(N * P^2)`).
        #[allow(clippy::cast_precision_loss)]
        let n_f64 = obs_count as f64;
        let y_bar = y_raw.iter().sum::<f64>() / n_f64;
        let sum_y_c: f64 = y_raw.iter().map(|&yi| yi - y_bar).sum();
        let ss_y: f64 = y_raw
            .iter()
            .map(|&yi| {
                let d = yi - y_bar;
                d * d
            })
            .sum();

        let mut stat_c = vec![0.0_f64; v_len];
        let mut stat_cyc = vec![0.0_f64; v_len];
        let dense_nnz = v_len * (v_len + 1) / 2;
        let mut stat_g = vec![0.0_f64; dense_nnz];
        for (i, &yi) in y_raw.iter().enumerate() {
            let yi_c = yi - y_bar;
            let row = &x_row_major[i * v_len..(i + 1) * v_len];
            for r in 0..v_len {
                let xr = row[r];
                if xr == 0.0 {
                    continue;
                }
                stat_c[r] += xr;
                stat_cyc[r] += xr * yi_c;
                let base_idx = packed_lower_idx(r, 0);
                for c in 0..=r {
                    stat_g[base_idx + c] += xr * row[c];
                }
            }
        }

        let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
        let sigma_b = self.builder.bind(&sigma_expr)?;
        let mut scale_guards = vec![sigma_b.clone().apply(UnOp::AssertPosFinite)];
        let w = self
            .builder
            .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;
        let offset_b = match obs.offset {
            Some(off) => {
                let e = self.lower_expr(off)?.as_scalar()?.clone();
                Some(self.builder.bind(&e)?)
            }
            None => None,
        };
        let delta_bar = match &offset_b {
            None => Expr::c(y_bar),
            Some(off) => self.builder.bind(&(Expr::c(y_bar) - off.clone()))?,
        };
        let resid_sq_0 = Expr::c(ss_y)
            + Expr::c(2.0 * sum_y_c) * delta_bar.clone()
            + Expr::c(n_f64) * delta_bar.clone() * delta_bar.clone();

        // Effective whitened scale `d[k] = (±scale) * pcs[k] * tau[k]` and optional prior mean
        // shift `scaled_mu[k] = (±scale) * pcs[k] * mu[k]`.
        let is_unit_outer = term.scale.is_none() && !term.negate;
        let outer_scale = if is_unit_outer {
            Expr::c(1.0)
        } else {
            let raw_scale = match term.scale {
                Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                None => Expr::c(1.0),
            };
            if term.negate {
                self.builder.bind(&(-raw_scale))?
            } else {
                self.builder.bind(&raw_scale)?
            }
        };
        let pcs_vec: Option<Vec<Expr>> = if let Some(pcs_expr) = per_coord_scale {
            let tensor = self.lower_expr(pcs_expr)?;
            if tensor.data.len() == 1 {
                let s = self.builder.bind(&tensor.data[0])?;
                Some(vec![s; v_len])
            } else if tensor.data.len() == v_len {
                let mut bound_v = Vec::with_capacity(v_len);
                for e in &tensor.data {
                    bound_v.push(self.builder.bind(e)?);
                }
                Some(bound_v)
            } else {
                return Err(format!(
                    "per_coord_scale len {} != expected {v_len}",
                    tensor.data.len()
                ));
            }
        } else {
            None
        };

        let mut d_scales = Vec::with_capacity(v_len);
        let mut scaled_mu = Vec::with_capacity(v_len);
        let mut has_nonzero_mu = false;
        let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
        for k in 0..v_len {
            let base_sc = match pcs_vec.as_deref() {
                Some(pv) if is_unit_outer => pv[k].clone(),
                Some(pv) => self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?,
                None => outer_scale.clone(),
            };
            if ev.is_non_centered {
                d_scales.push(base_sc);
            } else {
                self.plate_indices.insert(ev.plate_dim, k);
                let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
                let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                let tau_b = self.builder.bind(&tau_k)?;
                scale_guards.push(tau_b.clone().apply(UnOp::AssertPosFinite));
                if mu_k.as_const() != Some(0.0) {
                    has_nonzero_mu = true;
                }
                let smu_k = if base_sc.as_const() == Some(1.0) {
                    self.builder.bind(&mu_k)?
                } else {
                    self.builder.bind(&(base_sc.clone() * mu_k))?
                };
                scaled_mu.push(smu_k);
                let d_k = if base_sc.as_const() == Some(1.0) {
                    tau_b
                } else {
                    self.builder.bind(&(base_sc * tau_b))?
                };
                d_scales.push(d_k);
            }
        }
        if !ev.is_non_centered {
            if let Some(old) = prev_idx {
                self.plate_indices.insert(ev.plate_dim, old);
            } else {
                self.plate_indices.remove(&ev.plate_dim);
            }
        }

        // When `prior_mean == 0`, use the strictly `O(P^2)` centered sufficient-statistics path
        // (zero `O(N)` IR nodes for HSGP / Horseshoe). When `prior_mean != 0`, form the exact
        // residual `r = y - c - X (s ⊙ μ)` directly so `‖r‖² = ∑ r_i²` and `X^T r` have zero
        // catastrophic cancellation even when `y ≈ X (s ⊙ μ)` at `1e8` scale!
        let (resid_sq, xtr_shifted) = if has_nonzero_mu {
            let mut x_col_major = vec![0.0_f64; obs_count * v_len];
            for i in 0..obs_count {
                let row_off = i * v_len;
                for j in 0..v_len {
                    x_col_major[j * obs_count + i] = x_row_major[row_off + j];
                }
            }
            let x_mu = self
                .builder
                .const_mat_mul(obs_count, v_len, x_col_major, 1, &scaled_mu)?;
            let mut resid = Vec::with_capacity(obs_count);
            let mut sq_terms = Vec::with_capacity(obs_count);
            for (i, &yi) in y_raw.iter().enumerate() {
                let r = match &offset_b {
                    None => Expr::c(yi) - x_mu[i].clone(),
                    Some(off) => Expr::c(yi) - off.clone() - x_mu[i].clone(),
                };
                let r_b = self.builder.bind(&r)?;
                sq_terms.push(r_b.clone() * r_b.clone());
                resid.push(r_b);
            }
            // `x_row_major` (`N x P` row-major) is identical to `X^T` (`P x N` column-major).
            let xtr =
                self.builder
                    .const_mat_mul(v_len, obs_count, x_row_major.clone(), 1, &resid)?;
            (sum_exprs(sq_terms), xtr)
        } else {
            let mut xtr0 = Vec::with_capacity(v_len);
            for k in 0..v_len {
                let rhs_k = Expr::c(stat_cyc[k]) + delta_bar.clone() * Expr::c(stat_c[k]);
                xtr0.push(self.builder.bind(&rhs_k)?);
            }
            (resid_sq_0, xtr0)
        };
        let base_obs = Expr::c(-n_f64 * HALF_LN_2PI)
            - Expr::c(n_f64) * sigma_b.ln()
            - Expr::c(0.5) * w.clone() * resid_sq;

        // Assemble row-packed `Q_tilde = I_P + w * diag(d) G diag(d)` and `b_tilde = w * d ⊙ (X^T r)`.
        let mut w_d = Vec::with_capacity(v_len);
        let mut b_tilde = Vec::with_capacity(v_len);
        for k in 0..v_len {
            let wd_k = self.builder.bind(&(w.clone() * d_scales[k].clone()))?;
            b_tilde.push(wd_k.clone() * xtr_shifted[k].clone());
            w_d.push(wd_k);
        }
        let mut q_packed = Vec::with_capacity(dense_nnz);
        for (r, d_r) in d_scales.iter().enumerate() {
            let base_idx = packed_lower_idx(r, 0);
            for (c, wd_c) in w_d.iter().enumerate().take(r + 1) {
                let g_rc = stat_g[base_idx + c];
                let entry = if g_rc == 0.0 {
                    if r == c { Expr::c(1.0) } else { Expr::c(0.0) }
                } else {
                    let prod = wd_c.clone() * d_r.clone() * Expr::c(g_rc);
                    if r == c { Expr::c(1.0) + prod } else { prod }
                };
                q_packed.push(entry);
            }
        }

        let l_packed = self.builder.cholesky_op(v_len, &q_packed)?;
        let u = self.builder.solve_lower(v_len, &l_packed, &b_tilde)?;
        let mut diag_lns = Vec::with_capacity(v_len);
        let mut quad_terms = Vec::with_capacity(v_len);
        for j in 0..v_len {
            diag_lns.push(l_packed[packed_lower_idx(j, j)].clone().ln());
            quad_terms.push(u[j].clone() * u[j].clone());
        }
        let total = base_obs + Expr::c(0.5) * sum_exprs(quad_terms) - sum_exprs(diag_lns)
            + sum_exprs(scale_guards);
        self.builder.add_log_density(&total)?;
        Ok(true)
    }

    /// Lowers the exact marginalized log-density for a Pass 4 dynamic sparse Gaussian block
    /// into `self.builder`:
    /// - Single-var homoscedastic `MatVecDot` with `N < P`: exact `N x N` Woodbury dual
    ///   (`ConstMatMul` + `faer` `Cholesky(N)` + `SolveLower(N)`).
    /// - Single-var zero-mean homoscedastic `MatVecDot` with `16 <= P <= N`: exact whitened
    ///   `P x P` blocked `faer` `Cholesky(P)` + `SolveLower(P)` (zero division by `tau_k^2`).
    /// - Dense precision blocks with `dim >= 16`: blocked `faer` `Cholesky(dim)` + `SolveLower(dim)`.
    /// - Sparse / tridiagonal SSM / small blocks: [`NativeDensityBuilder::gauss_marginal`]
    ///   (exact `DynamicBlock.dynamicBlock_logMarginal_deriv` + `TakahashiSelectedInverse` VJP).
    fn lower_dynamic_block_marginal(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<(), String> {
        if self.try_lower_dynamic_block_woodbury_marginal(elim, data, bound)? {
            return Ok(());
        }
        if self.try_lower_dynamic_block_whitened_primal_marginal(elim, data, bound)? {
            return Ok(());
        }
        let (q_lower, linear_b, base) = self.lower_dynamic_block_system(elim, data, bound)?;
        let dim = bound.plan.dim();
        let dense_nnz = dim * (dim + 1) / 2;
        if dim >= 16 && bound.plan.a_nnz() == dense_nnz {
            let mut q_packed = vec![Expr::c(0.0); dense_nnz];
            let a_col_ptr = bound.plan.a_col_ptr();
            let a_row_idx = bound.plan.a_row_idx();
            for col in 0..dim {
                let start = a_col_ptr[col];
                let end = a_col_ptr[col + 1];
                for (&row, q_val) in a_row_idx[start..end].iter().zip(&q_lower[start..end]) {
                    q_packed[packed_lower_idx(row, col)] = q_val.clone();
                }
            }
            let l_packed = self.builder.cholesky_op(dim, &q_packed)?;
            let u = self.builder.solve_lower(dim, &l_packed, &linear_b)?;
            let mut diag_lns = Vec::with_capacity(dim);
            let mut quad_terms = Vec::with_capacity(dim);
            for j in 0..dim {
                diag_lns.push(l_packed[packed_lower_idx(j, j)].clone().ln());
                quad_terms.push(u[j].clone() * u[j].clone());
            }
            #[allow(clippy::cast_precision_loss)]
            let marg = Expr::c(0.5) * sum_exprs(quad_terms) - sum_exprs(diag_lns)
                + Expr::c((dim as f64) * HALF_LN_2PI);
            let total = base + marg;
            self.builder.add_log_density(&total)?;
            return Ok(());
        }
        let marg = self
            .builder
            .gauss_marginal(Arc::clone(&bound.plan), &q_lower, &linear_b)?;
        let total = base + marg;
        self.builder.add_log_density(&total)?;
        Ok(())
    }
}

fn expr_uses_plate(
    d: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    plate: DimId,
    depth: usize,
) -> bool {
    if depth > 32 {
        return true;
    }
    let Some(node) = d.exprs.get(expr) else {
        return true;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => *dim == plate,
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::Fill { .. },
            ..
        } => false,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_some_and(|init| expr_uses_plate(d, init, plate, depth + 1)),
        ExprKind::Map { args, .. } => args
            .iter()
            .any(|&a| expr_uses_plate(d, a, plate, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .any(|&a| expr_uses_plate(d, a, plate, depth + 1))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_uses_plate(d, ode.rhs, plate, depth + 1))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| expr_uses_plate(d, alg.residual, plate, depth + 1))
        }
        ExprKind::Gather { source, index, .. } => {
            expr_uses_plate(d, *source, plate, depth + 1)
                || expr_uses_plate(d, *index, plate, depth + 1)
        }
        ExprKind::Reduce { arg, .. } => expr_uses_plate(d, *arg, plate, depth + 1),
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_uses_plate(d, e, plate, depth + 1)),
        // Fail-closed on any other expression node (Scan, LinOp, Select, etc.).
        _ => true,
    }
}

enum BoundDynamicTermData {
    DirectPlate,
    IndexedMap(Vec<usize>),
    MatVecDot(Vec<f64>),
}

struct BoundDynamicObsData {
    term_data: Vec<BoundDynamicTermData>,
}

struct BoundDynamicBlockPlan {
    plan: Arc<SparseGaussianPlan>,
    perm_fwd: Vec<usize>,
    perm_inv: Vec<usize>,
    vars: Vec<(String, usize, usize)>,
    obs_data: Vec<BoundDynamicObsData>,
}

#[allow(clippy::too_many_lines)]
fn build_dynamic_block_plan(
    elim: &DynamicBlockElimination,
    dim_sizes: &BTreeMap<DimId, usize>,
    data: &BoundData,
) -> Result<BoundDynamicBlockPlan, String> {
    let mut vars = Vec::with_capacity(elim.vars.len());
    let mut total_dim = 0usize;
    for ev in &elim.vars {
        let len = *dim_sizes
            .get(&ev.plate_dim)
            .ok_or_else(|| format!("missing dim size for `{}`", ev.plate_dim_name))?;
        vars.push((ev.name.clone(), total_dim, len));
        total_dim += len;
    }
    if total_dim == 0 {
        return Err("dynamic block has zero total dimension".to_owned());
    }

    let dense_tri_len = total_dim * (total_dim + 1) / 2;
    let mut seen_dense: Option<Vec<bool>> = if total_dim <= 512 {
        Some(vec![false; dense_tri_len])
    } else {
        None
    };
    let mut seen_sparse: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut sym_pairs: Vec<(usize, usize)> = Vec::with_capacity(total_dim * 2);
    let mut max_bw = 0usize;
    let mut push_pair = |r: usize, c: usize| -> usize {
        let (row, col) = if r >= c { (r, c) } else { (c, r) };
        let inserted = if let Some(ref mut bmp) = seen_dense {
            let idx = packed_lower_idx(row, col);
            if bmp[idx] {
                false
            } else {
                bmp[idx] = true;
                true
            }
        } else {
            seen_sparse.insert((row, col))
        };
        if inserted {
            max_bw = max_bw.max(row - col);
            sym_pairs.push((row, col));
        }
        sym_pairs.len()
    };

    for j in 0..total_dim {
        push_pair(j, j);
    }
    // First-order Markov priors couple consecutive time indices `(t, t - 1)`.
    for (v_idx, ev) in elim.vars.iter().enumerate() {
        if ev.markov_prior.is_some() {
            let &(_, v_off, v_len) = &vars[v_idx];
            for t in 1..v_len {
                push_pair(v_off + t, v_off + t - 1);
            }
        }
    }

    let mut obs_data = Vec::with_capacity(elim.obs_factors.len());
    for obs in &elim.obs_factors {
        let obs_count = *dim_sizes
            .get(&obs.obs_dim)
            .ok_or_else(|| format!("missing dim size for `{}`", obs.obs_dim_name))?;
        let mut term_data = Vec::with_capacity(obs.terms.len());
        for term in &obs.terms {
            let &(_, _, v_len) = &vars[term.var_idx];
            match term.access {
                DynamicBlockTermAccess::Scalar => {
                    return Err(
                        "scalar dynamic block access is unsupported in 1D block builder".to_owned(),
                    );
                }
                DynamicBlockTermAccess::DirectPlate => {
                    if v_len != obs_count {
                        return Err(format!(
                            "DirectPlate length mismatch: {v_len} != {obs_count}"
                        ));
                    }
                    term_data.push(BoundDynamicTermData::DirectPlate);
                }
                DynamicBlockTermAccess::IndexedMap { index_map_var } => {
                    let im_name = elim
                        .rewrite
                        .post
                        .data_vars
                        .iter()
                        .find(|v| v.id == index_map_var)
                        .map(|v| v.name.as_str())
                        .ok_or_else(|| format!("missing data_var {index_map_var:?}"))?;
                    let raw = data
                        .ints
                        .get(im_name)
                        .ok_or_else(|| format!("missing index map data `{im_name}`"))?;
                    if raw.len() != obs_count {
                        return Err(format!(
                            "index map `{im_name}` len {} != {obs_count}",
                            raw.len()
                        ));
                    }
                    let mut mapped = Vec::with_capacity(obs_count);
                    for &g in raw {
                        let gu = usize::try_from(g).ok().filter(|&v| v < v_len).ok_or_else(
                            || {
                                format!(
                                    "IndexMap `{im_name}` entry {g} out of bounds for size {v_len}"
                                )
                            },
                        )?;
                        mapped.push(gu);
                    }
                    term_data.push(BoundDynamicTermData::IndexedMap(mapped));
                }
                DynamicBlockTermAccess::MatVecDot { design_var, .. } => {
                    let x_name = elim
                        .rewrite
                        .post
                        .data_vars
                        .iter()
                        .find(|v| v.id == design_var)
                        .map(|v| v.name.as_str())
                        .ok_or_else(|| format!("missing design data_var {design_var:?}"))?;
                    let raw = data
                        .reals
                        .get(x_name)
                        .ok_or_else(|| format!("missing design matrix `{x_name}`"))?;
                    let expected = obs_count * v_len;
                    if raw.len() != expected {
                        return Err(format!(
                            "design matrix `{x_name}` len {} != expected {expected}",
                            raw.len()
                        ));
                    }
                    if raw.iter().any(|v| !v.is_finite()) {
                        return Err(format!("non-finite entry in design matrix `{x_name}`"));
                    }
                    term_data.push(BoundDynamicTermData::MatVecDot(raw.clone()));
                }
            }
        }

        let mut touched = Vec::new();
        for i in 0..obs_count {
            touched.clear();
            for (t_idx, term) in obs.terms.iter().enumerate() {
                let &(_, v_off, v_len) = &vars[term.var_idx];
                match &term_data[t_idx] {
                    BoundDynamicTermData::DirectPlate => touched.push(v_off + i),
                    BoundDynamicTermData::IndexedMap(idx_vec) => touched.push(v_off + idx_vec[i]),
                    BoundDynamicTermData::MatVecDot(x_mat) => {
                        let row_start = i * v_len;
                        for k in 0..v_len {
                            if x_mat[row_start + k] != 0.0 {
                                touched.push(v_off + k);
                            }
                        }
                    }
                }
            }
            touched.sort_unstable();
            touched.dedup();
            let mut is_full = false;
            for a in 0..touched.len() {
                for b in (a + 1)..touched.len() {
                    if push_pair(touched[b], touched[a]) == dense_tri_len {
                        is_full = true;
                    }
                }
            }
            if is_full {
                break;
            }
        }
        obs_data.push(BoundDynamicObsData { term_data });
    }

    // Preserve identity ordering for:
    // - bandwidth <= 1 (tridiagonal/diagonal SSM -> activates zero-fill O(T) canonical
    //   `SparseGaussianPlan` Cholesky, solve, and Takahashi VJP);
    // - complete dense cliques (`sym_pairs.len() == dense_tri_len` -> AMD is a no-op).
    let (plan, perm_fwd, perm_inv) = if max_bw <= 1 || sym_pairs.len() == dense_tri_len {
        let plan = SparseGaussianPlan::try_new(total_dim, &sym_pairs)
            .ok_or_else(|| "failed to build SparseGaussianPlan for dynamic block".to_owned())?;
        (plan, (0..total_dim).collect(), (0..total_dim).collect())
    } else {
        SparseGaussianPlan::try_new_amd(total_dim, &sym_pairs)
            .ok_or_else(|| "failed to build AMD SparseGaussianPlan for dynamic block".to_owned())?
    };
    Ok(BoundDynamicBlockPlan {
        plan: Arc::new(plan),
        perm_fwd,
        perm_inv,
        vars,
        obs_data,
    })
}

const fn map_op_to_branch_cmp(op: MapOp) -> Option<BranchCmp> {
    match op {
        MapOp::Lt => Some(BranchCmp::Lt),
        MapOp::Le => Some(BranchCmp::Le),
        MapOp::Gt => Some(BranchCmp::Gt),
        MapOp::Ge => Some(BranchCmp::Ge),
        MapOp::Eq => Some(BranchCmp::Eq),
        MapOp::Ne => Some(BranchCmp::Ne),
        _ => None,
    }
}

const fn invert_branch_cmp(cmp: BranchCmp) -> BranchCmp {
    match cmp {
        BranchCmp::Lt => BranchCmp::Ge,
        BranchCmp::Le => BranchCmp::Gt,
        BranchCmp::Gt => BranchCmp::Le,
        BranchCmp::Ge => BranchCmp::Lt,
        BranchCmp::Eq => BranchCmp::Ne,
        BranchCmp::Ne => BranchCmp::Eq,
    }
}

#[allow(clippy::float_cmp)]
fn eval_const_cmp(cmp: BranchCmp, a: f64, b: f64) -> bool {
    match cmp {
        BranchCmp::Lt => a < b,
        BranchCmp::Le => a <= b,
        BranchCmp::Gt => a > b,
        BranchCmp::Ge => a >= b,
        BranchCmp::Eq => a == b,
        BranchCmp::Ne => a != b,
    }
}

fn remaining_axes(
    out_dims: &[DimId],
    out_shape: &[usize],
    fixed_pos: &[usize],
) -> (Vec<usize>, Vec<DimId>, Vec<usize>) {
    let (mut rem_axes, mut rem_dims, mut rem_shape) = (Vec::new(), Vec::new(), Vec::new());
    for (ax, (&d, &len)) in out_dims.iter().zip(out_shape).enumerate() {
        if !fixed_pos.contains(&ax) {
            rem_axes.push(ax);
            rem_dims.push(d);
            rem_shape.push(len);
        }
    }
    (rem_axes, rem_dims, rem_shape)
}

fn scatter_lane(
    out_data: &mut [Expr],
    base_off: usize,
    rem_axes: &[usize],
    rem_strides: &[usize],
    rem_shape: &[usize],
    out_strides: &[usize],
    lane_vals: Vec<Expr>,
) {
    for (r_flat, val) in lane_vals.into_iter().enumerate() {
        let r_coords = unflatten_coords(r_flat, rem_strides, rem_shape);
        let mut out_flat = base_off;
        for (&ax, &rc) in rem_axes.iter().zip(&r_coords) {
            out_flat += rc * out_strides[ax];
        }
        out_data[out_flat] = val;
    }
}

/// Evaluates to `0.0` (with zero 1st/2nd derivatives) for every finite `f64` (including
/// `±f64::MAX`, since `f64::MAX + 1.0 == f64::MAX`), and `NaN` for `±inf` or `NaN`.
fn assert_finite_expr(e: Expr) -> Expr {
    (e.abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite)
}

/// Returns `true` iff `root` is trivially guaranteed finite on finite parameter inputs (ONLY
/// finite literals, plate indices, validated `state_vars`/`data_vars`, `Gather` of trivially
/// finite arrays, and sign/abs/relu/expand — never arithmetic ops like `Add`/`Sub`/`Sum` that
/// can overflow to `±inf`), so user-level comparisons need no extra `|v| < +inf` guard.
fn expr_is_always_finite_cmp_operand(
    density: &Density<numenomics_model::Constrained>,
    root: ExprId,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = density.exprs.get(id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(lit) | Atom::Fill { value: lit } => {
                    if !lit_to_f64(lit).is_finite() {
                        return false;
                    }
                }
                Atom::PlateIndex(_) => {}
                Atom::Ref(vid) => {
                    if let Some(dv) = density.deterministic_vars.iter().find(|v| v.id == *vid) {
                        if let Some(init) = dv.init {
                            stack.push(init);
                        } else {
                            return false;
                        }
                    } else if !density
                        .state_vars
                        .iter()
                        .chain(&density.data_vars)
                        .any(|v| v.id == *vid)
                    {
                        return false;
                    }
                }
            },
            ExprKind::Gather { source, .. } => stack.push(*source),
            ExprKind::Map { op, args } => {
                if !matches!(op, MapOp::Neg | MapOp::Abs | MapOp::Relu | MapOp::Expand(_)) {
                    return false;
                }
                stack.extend(args.iter().copied());
            }
            ExprKind::Reduce { .. }
            | ExprKind::Contract { .. }
            | ExprKind::LinOp(_)
            | ExprKind::Scan { .. }
            | ExprKind::Call { .. } => return false,
        }
    }
    true
}

/// Returns `true` iff evaluating `root` on any finite parameter inputs cannot produce a
/// domain fault or overflow (`NaN` / `±inf`), making it safe to hoist out of conditional
/// vector `select` branches.
fn expr_is_domain_safe(density: &Density<numenomics_model::Constrained>, root: ExprId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = density.exprs.get(id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(lit) | Atom::Fill { value: lit } => {
                    if !lit_to_f64(lit).is_finite() {
                        return false;
                    }
                }
                Atom::PlateIndex(_) => {}
                Atom::Ref(vid) => {
                    if let Some(dv) = density.deterministic_vars.iter().find(|v| v.id == *vid) {
                        if let Some(init) = dv.init {
                            stack.push(init);
                        } else {
                            return false;
                        }
                    } else if !density
                        .state_vars
                        .iter()
                        .chain(&density.data_vars)
                        .any(|v| v.id == *vid)
                    {
                        return false;
                    }
                }
            },
            ExprKind::Reduce { op, arg, .. } => {
                if !matches!(op, ReduceOp::Sum | ReduceOp::LogSumExp) {
                    return false;
                }
                stack.push(*arg);
            }
            ExprKind::Map { op, args } => {
                if !matches!(
                    op,
                    MapOp::Neg
                        | MapOp::Add
                        | MapOp::Sub
                        | MapOp::Abs
                        | MapOp::Tanh
                        | MapOp::Sigmoid
                        | MapOp::Softplus
                        | MapOp::Log1pExp
                        | MapOp::Sin
                        | MapOp::Cos
                        | MapOp::Atan
                        | MapOp::Relu
                        | MapOp::NormalCdf
                        | MapOp::PhiApprox
                        | MapOp::LogAddExp
                        | MapOp::Expand(_)
                ) {
                    return false;
                }
                stack.extend(args.iter().copied());
            }
            ExprKind::Gather { .. }
            | ExprKind::Contract { .. }
            | ExprKind::LinOp(_)
            | ExprKind::Scan { .. }
            | ExprKind::Call { .. } => return false,
        }
    }
    true
}

fn push_slice_dims(slice: &mut BTreeMap<DimId, Vec<usize>>, dims: &[DimId], coords: &[usize]) {
    for (&d, &coord) in dims.iter().zip(coords) {
        slice.entry(d).or_default().push(coord);
    }
}

fn pop_slice_dims(slice: &mut BTreeMap<DimId, Vec<usize>>, dims: &[DimId]) {
    for &d in dims.iter().rev() {
        if let Some(v) = slice.get_mut(&d) {
            v.pop();
            if v.is_empty() {
                slice.remove(&d);
            }
        }
    }
}

fn pop_front_slice_dim(slice: &mut BTreeMap<DimId, Vec<usize>>, dim: DimId) -> Option<usize> {
    let v = slice.get_mut(&dim)?;
    let first = v.remove(0);
    if v.is_empty() {
        slice.remove(&dim);
    }
    Some(first)
}

fn push_front_slice_dim(slice: &mut BTreeMap<DimId, Vec<usize>>, dim: DimId, coord: usize) {
    slice.entry(dim).or_default().insert(0, coord);
}

fn filter_sliced_dims(
    raw_dims: &[DimId],
    slice: &BTreeMap<DimId, Vec<usize>>,
    presliced: &BTreeMap<DimId, usize>,
) -> Vec<DimId> {
    if slice.is_empty() && presliced.is_empty() {
        return raw_dims.to_vec();
    }
    let mut occ: BTreeMap<DimId, usize> = BTreeMap::new();
    raw_dims
        .iter()
        .copied()
        .filter(|&d| {
            let cur = *occ.entry(d).or_insert(0);
            *occ.entry(d).or_insert(0) += 1;
            let n_sliced =
                slice.get(&d).map_or(0, Vec::len) + presliced.get(&d).copied().unwrap_or(0);
            cur >= n_sliced
        })
        .collect()
}

/// Slices a `SymTensor` positionally along dimensions fixed in `slice` (supporting repeated
/// axes like `[N, N]` by consuming coordinates left-to-right per `DimId`).
fn slice_sym_tensor(t: &SymTensor, slice: &BTreeMap<DimId, Vec<usize>>) -> SymTensor {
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
    let src_strides = row_major_strides(&t.shape);
    let base_off: usize = fixed_axes
        .iter()
        .map(|&(ax, coord)| coord * src_strides[ax])
        .sum();
    let out_total: usize = out_shape
        .iter()
        .product::<usize>()
        .max(usize::from(out_shape.is_empty()));
    let out_strides = row_major_strides(&out_shape);
    let mut data = Vec::with_capacity(out_total);
    for flat in 0..out_total {
        let coords = unflatten_coords(flat, &out_strides, &out_shape);
        let mut src_flat = base_off;
        for (&ax, &c) in kept_axes.iter().zip(&coords) {
            src_flat += c * src_strides[ax];
        }
        data.push(t.data[src_flat].clone());
    }
    SymTensor::from_vec(out_dims, out_shape, data)
}

/// Returns `true` if `expr` contains a non-pointwise op (`Reduce`, `Gather`, `Scan`,
/// `Contract`, `LinOp`, `Call`) that may require full unsliced axes from `slice`.
fn expr_uses_full_dims(
    density: &Density<numenomics_model::Constrained>,
    root: ExprId,
    slice: &BTreeMap<DimId, Vec<usize>>,
    overrides: &BTreeMap<ExprId, SymTensor>,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) || overrides.contains_key(&id) {
            continue;
        }
        let Some(node) = density.exprs.get(id) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Reduce { dims, arg, .. } => {
                if dims.iter().any(|d| slice.contains_key(d)) {
                    return true;
                }
                stack.push(*arg);
            }
            ExprKind::Gather {
                dim, source, index, ..
            } => {
                if slice.contains_key(dim) {
                    return true;
                }
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { .. }
            | ExprKind::LinOp(_)
            | ExprKind::Scan { .. }
            | ExprKind::Call { .. } => return true,
        }
    }
    false
}

fn unflatten_coords(flat: usize, strides: &[usize], shape: &[usize]) -> Vec<usize> {
    let mut coords = Vec::with_capacity(shape.len());
    for (&s, &len) in strides.iter().zip(shape) {
        coords.push(if len == 0 { 0 } else { (flat / s) % len });
    }
    coords
}

fn sym_axis_positions(sub: &[DimId], sup: &[DimId]) -> Result<Vec<usize>, String> {
    if sub == sup {
        return Ok((0..sub.len()).collect());
    }
    let mut map = Vec::with_capacity(sub.len());
    let mut start = 0usize;
    for &d in sub {
        let rel = sup[start..]
            .iter()
            .position(|&x| x == d)
            .ok_or_else(|| format!("dim {d:?} not found in order in target dims {sup:?}"))?;
        let pos = start + rel;
        map.push(pos);
        start = pos + 1;
    }
    Ok(map)
}

/// Records every `UnOp::AssertPosFinite(Expr::Slot(sid))` appearing directly as an additive
/// top-level term in `expr` so downstream unconditional factors can elide duplicate checks
/// on the exact same SSA handle.
fn record_top_level_assert_pos_finite(expr: &Expr, asserted: &mut BTreeSet<usize>) {
    match expr {
        Expr::Un(UnOp::AssertPosFinite, inner) => {
            if let Expr::Slot(sid) = inner.as_ref() {
                asserted.insert(*sid);
            }
        }
        Expr::Bin(numenomics_ir::graph::BinOp::Add, lhs, rhs) => {
            record_top_level_assert_pos_finite(lhs, asserted);
            record_top_level_assert_pos_finite(rhs, asserted);
        }
        _ => {}
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp
)]
mod wave1c_tests {
    use super::*;
    use crate::plan::{AblatablePass, CompileOptions, compile_plan};
    use crate::runtime::ReducedPosterior;
    use numenomics_model::{Outcome, Posterior};
    use numenomics_syntax::{ModuleRegistry, compile_source};

    fn mv_normal_chol_model_and_data(n_obs: usize, dim: usize) -> (Model, BoundData) {
        let src = r"
model plated_mvn[N, D](y: real[N, D]) {
    mu: real[D] ~ normal(0, 2)
    L: chol_corr[D] ~ lkj_corr_chol(2.0)
    plate i in N {
        observe y[i] ~ mv_normal_chol(mu, L)
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let mut data = BoundData::default();
        data.dim_sizes.insert("N".to_owned(), n_obs);
        data.dim_sizes.insert("D".to_owned(), dim);
        let y: Vec<f64> = (0..n_obs * dim)
            .map(|k| ((k as f64) * 0.37 - 1.1).sin())
            .collect();
        data.reals.insert("y".to_owned(), y);
        (model, data)
    }

    #[test]
    fn batched_mv_normal_chol_matches_unbatched_value_grad_and_hvp_and_rejects_bad_diag() {
        let (model, data) = mv_normal_chol_model_and_data(32, 4);
        let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
        let plan_off = compile_plan(
            &model,
            CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal),
        )
        .expect("plan off");

        let lowered_on =
            lower_post_constrained(&plan_on, &data, &BTreeSet::new()).expect("lower on");
        let lowered_off =
            lower_post_constrained(&plan_off, &data, &BTreeSet::new()).expect("lower off");
        let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
        let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
        let mut ev_on = post_on.evaluator();
        let mut ev_off = post_off.evaluator();
        let d = ev_on.dim();
        assert_eq!(d, ev_off.dim());

        let q: Vec<f64> = (0..d).map(|i| -0.4 + 0.13 * (i as f64)).collect();
        let v: Vec<f64> = (0..d).map(|i| 0.3 * ((i as f64) * 0.7).cos()).collect();

        let (mut g_on, mut g_off) = (vec![0.0; d], vec![0.0; d]);
        let lp_on = match ev_on.value_grad(&q, &mut g_on) {
            Outcome::Finite(v) => v,
            other => panic!("expected Finite, got {other:?}"),
        };
        let lp_off = match ev_off.value_grad(&q, &mut g_off) {
            Outcome::Finite(v) => v,
            other => panic!("expected Finite, got {other:?}"),
        };
        assert!(
            (lp_on - lp_off).abs() < 1e-12 * lp_off.abs().max(1.0),
            "lp: on={lp_on} off={lp_off}"
        );
        for i in 0..d {
            assert!(
                (g_on[i] - g_off[i]).abs() < 1e-12 * g_off[i].abs().max(1.0),
                "grad[{i}]: on={} off={}",
                g_on[i],
                g_off[i]
            );
        }

        // Verify batched lowering does not increase scalar IR ops and matches central
        // finite-difference gradients + directional Hessian along `v`.
        assert!(
            lowered_on.compiled.stats().operations <= lowered_off.compiled.stats().operations,
            "batched MvNormalChol should not increase IR ops ({} vs {})",
            lowered_on.compiled.stats().operations,
            lowered_off.compiled.stats().operations
        );
        let eps = 1e-6;
        let qp: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a + eps * b).collect();
        let qm: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a - eps * b).collect();
        let (mut gp_on, mut gm_on, mut gp_off, mut gm_off) =
            (vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d]);
        assert!(matches!(
            ev_on.value_grad(&qp, &mut gp_on),
            Outcome::Finite(_)
        ));
        assert!(matches!(
            ev_on.value_grad(&qm, &mut gm_on),
            Outcome::Finite(_)
        ));
        assert!(matches!(
            ev_off.value_grad(&qp, &mut gp_off),
            Outcome::Finite(_)
        ));
        assert!(matches!(
            ev_off.value_grad(&qm, &mut gm_off),
            Outcome::Finite(_)
        ));
        for i in 0..d {
            let hvp_on = (gp_on[i] - gm_on[i]) / (2.0 * eps);
            let hvp_off = (gp_off[i] - gm_off[i]) / (2.0 * eps);
            assert!(
                (hvp_on - hvp_off).abs() < 1e-6 * hvp_off.abs().max(1.0),
                "fd-hvp[{i}]: on={hvp_on} off={hvp_off}"
            );
        }

        // Adversarial non-positive-diagonal L rejection (tanh(1000) == 1.0 -> L_11 == 0.0!).
        let mut q_underflow = q.clone();
        q_underflow[4] = 1000.0;
        let mut g_bad = vec![0.0; d];
        assert!(
            matches!(
                ev_on.value_grad(&q_underflow, &mut g_bad),
                Outcome::OutsideSupport
            ),
            "batched MvNormalChol MUST reject saturated CholCorr zero diagonal"
        );

        // Adversarial explicit constrained negative/zero diagonal L rejection.
        let bad_src = r"
model bad_chol[N, D](y: real[N, D], L: real[D, D]) {
    mu: real[D] ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ mv_normal_chol(mu, L)
    }
}
";
        let bad_model = compile_source(bad_src, &ModuleRegistry::new(), None).expect("compile");
        let mut bad_data = BoundData::default();
        bad_data.dim_sizes.insert("N".to_owned(), 4);
        bad_data.dim_sizes.insert("D".to_owned(), 2);
        bad_data.reals.insert("y".to_owned(), vec![0.1; 8]);
        bad_data
            .reals
            .insert("L".to_owned(), vec![1.0, 0.0, 0.2, 0.0]); // L[1,1] == 0.0!
        let bad_plan = compile_plan(&bad_model, CompileOptions::default()).expect("plan");
        let bad_post = ReducedPosterior::bind(bad_plan, &bad_data).expect("bind");
        let mut bad_ev = bad_post.evaluator();
        let mut gb = vec![0.0; 2];
        assert!(
            matches!(
                bad_ev.value_grad(&[0.0, 0.0], &mut gb),
                Outcome::OutsideSupport
            ),
            "batched MvNormalChol MUST reject constant L with zero diagonal"
        );
    }

    #[test]
    fn mv_normal_and_chol_reject_non_symmetric_and_upper_triangular_matrices() {
        // P1 #4: Exact Astra counterexample — `N=2, D=2`, observations `[1, 0]`, zero mean,
        // matrix `[[1, 99], [0, 1]]` MUST be rejected in both batched AND unbatched
        // `mv_normal` and `mv_normal_chol` (for both constant data and dynamic parameters).
        for &(dist_name, n_obs, ablate_batched) in &[
            ("mv_normal", 2_usize, false),
            ("mv_normal", 2_usize, true),
            ("mv_normal", 1_usize, false),
            ("mv_normal_chol", 2_usize, false),
            ("mv_normal_chol", 2_usize, true),
            ("mv_normal_chol", 1_usize, false),
        ] {
            let src = format!(
                r"
model bad_mat[N, D](y: real[N, D], M: real[D, D]) {{
    mu: real[D] ~ normal(0, 2)
    plate i in N {{
        observe y[i] ~ {dist_name}(mu, M)
    }}
}}
"
            );
            let model = compile_source(&src, &ModuleRegistry::new(), None).expect("compile");
            let mut data = BoundData::default();
            data.dim_sizes.insert("N".to_owned(), n_obs);
            data.dim_sizes.insert("D".to_owned(), 2);
            let mut y = Vec::with_capacity(n_obs * 2);
            for _ in 0..n_obs {
                y.extend_from_slice(&[1.0, 0.0]);
            }
            data.reals.insert("y".to_owned(), y);
            data.reals.insert("M".to_owned(), vec![1.0, 99.0, 0.0, 1.0]);

            let opts = if ablate_batched {
                CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal)
            } else {
                CompileOptions::default()
            };
            let plan = compile_plan(&model, opts).expect("plan");
            let post = ReducedPosterior::bind(plan, &data).expect("bind");
            let mut ev = post.evaluator();
            let mut g = vec![0.0; 2];
            assert!(
                matches!(ev.value_grad(&[0.0, 0.0], &mut g), Outcome::OutsideSupport),
                "{dist_name} N={n_obs} ablate_batched={ablate_batched} MUST reject [[1, 99], [0, 1]]"
            );
        }

        // Dynamic parameter matrix `[[1, u], [0, 1]]`: rejected at `u = 99`, accepted at `u = 0`.
        for &(dist_name, ablate_batched) in &[
            ("mv_normal", false),
            ("mv_normal", true),
            ("mv_normal_chol", false),
            ("mv_normal_chol", true),
        ] {
            let src = format!(
                r"
model dyn_mat[N, D](y: real[N, D], mu0: real[D], base: real[D, D], mask: real[D, D]) {{
    u: real ~ normal(0, 100)
    M: real[D, D] = base + u * mask
    plate i in N {{
        observe y[i] ~ {dist_name}(mu0, M)
    }}
}}
"
            );
            let model = compile_source(&src, &ModuleRegistry::new(), None).expect("compile");
            let mut data = BoundData::default();
            data.dim_sizes.insert("N".to_owned(), 2);
            data.dim_sizes.insert("D".to_owned(), 2);
            data.reals.insert("y".to_owned(), vec![1.0, 0.0, 1.0, 0.0]);
            data.reals.insert("mu0".to_owned(), vec![0.0, 0.0]);
            data.reals
                .insert("base".to_owned(), vec![1.0, 0.0, 0.0, 1.0]);
            data.reals
                .insert("mask".to_owned(), vec![0.0, 1.0, 0.0, 0.0]);
            let opts = if ablate_batched {
                CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal)
            } else {
                CompileOptions::default()
            };
            let plan = compile_plan(&model, opts).expect("plan");
            let post = ReducedPosterior::bind(plan, &data).expect("bind");
            let mut ev = post.evaluator();
            let mut g = [0.0];
            assert!(
                matches!(ev.value_grad(&[99.0], &mut g), Outcome::OutsideSupport),
                "dynamic {dist_name} ablate_batched={ablate_batched} MUST reject u=99"
            );
            assert!(
                matches!(ev.value_grad(&[0.0], &mut g), Outcome::Finite(_)),
                "dynamic {dist_name} ablate_batched={ablate_batched} MUST accept u=0"
            );
        }
    }

    #[test]
    fn ablate_pass_threads_into_peeled_and_branch_builders() {
        // P2 #7a: Affine-peeled model (`u = L @ z + b`) MUST respect `--ablate-pass` flags
        // inside `lower_post_constrained_peeled` (reflected in structural fingerprint).
        let peeled_src = r"
model peeled_ablate[K, N](L: real[K, K], b: real[K], y: real[N, K], M: real[K, K]) {
    z: real[K] ~ flat()
    u: real[K] = L @ z + b
    plate i in N {
        observe y[i] ~ mv_normal_chol(u, M)
    }
}
";
        let peeled_model =
            compile_source(peeled_src, &ModuleRegistry::new(), None).expect("compile");
        let mut peeled_data = BoundData::default();
        peeled_data.dim_sizes.insert("K".to_owned(), 2);
        peeled_data.dim_sizes.insert("N".to_owned(), 4);
        peeled_data
            .reals
            .insert("L".to_owned(), vec![1.0, 0.0, 0.3, 1.0]);
        peeled_data.reals.insert("b".to_owned(), vec![0.2, -0.1]);
        peeled_data.reals.insert(
            "y".to_owned(),
            vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.2, 0.0, 0.6],
        );
        peeled_data
            .reals
            .insert("M".to_owned(), vec![1.0, 0.0, 0.2, 0.9]);

        let plan_on = compile_plan(&peeled_model, CompileOptions::default()).expect("plan on");
        let plan_off_hoist = compile_plan(
            &peeled_model,
            CompileOptions::default().with_ablated_pass(AblatablePass::HoistInvDiv),
        )
        .expect("plan off hoist");
        let plan_off_mv = compile_plan(
            &peeled_model,
            CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal),
        )
        .expect("plan off mv");
        let post_on = ReducedPosterior::bind(plan_on, &peeled_data).expect("bind on");
        let post_off_hoist =
            ReducedPosterior::bind(plan_off_hoist, &peeled_data).expect("bind off hoist");
        let post_off_mv = ReducedPosterior::bind(plan_off_mv, &peeled_data).expect("bind off mv");
        let cd_on = post_on
            .build_model_graph(&peeled_data, "num")
            .expect("mg on")
            .compile_peeled_density()
            .expect("peeled on")
            .expect("peeled on compiles");
        let cd_off_hoist = post_off_hoist
            .build_model_graph(&peeled_data, "num")
            .expect("mg off hoist")
            .compile_peeled_density()
            .expect("peeled off hoist")
            .expect("peeled off hoist compiles");
        let cd_off_mv = post_off_mv
            .build_model_graph(&peeled_data, "num")
            .expect("mg off mv")
            .compile_peeled_density()
            .expect("peeled off mv")
            .expect("peeled off mv compiles");
        assert_ne!(
            cd_on.structural_fingerprint(),
            cd_off_hoist.structural_fingerprint(),
            "lower_post_constrained_peeled must thread HoistInvDiv ablation"
        );
        assert_ne!(
            cd_on.structural_fingerprint(),
            cd_off_mv.structural_fingerprint(),
            "lower_post_constrained_peeled must thread BatchedMvNormal ablation"
        );

        // P2 #7b: Branch builders (`select(...)`) MUST inherit parent `ProgramOptFlags`.
        let branch_src = r"
model branch_ablate[N](y: real[N]) {
    mu ~ normal(0, 2)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ normal(select(mu > 0.0, mu / sigma, (mu + 1.0) / sigma), 1.0)
    }
}
";
        let branch_model =
            compile_source(branch_src, &ModuleRegistry::new(), None).expect("compile");
        let mut branch_data = BoundData::default();
        branch_data.dim_sizes.insert("N".to_owned(), 6);
        branch_data
            .reals
            .insert("y".to_owned(), vec![0.1, 0.2, -0.3, 0.4, -0.1, 0.5]);
        let bplan_on = compile_plan(&branch_model, CompileOptions::default()).expect("plan on");
        let bplan_off = compile_plan(
            &branch_model,
            CompileOptions::default().with_ablated_pass(AblatablePass::HoistInvDiv),
        )
        .expect("plan off");
        let lowered_on = super::lower_post_constrained(
            &bplan_on,
            &branch_data,
            &std::collections::BTreeSet::new(),
        )
        .expect("lower on");
        let lowered_off = super::lower_post_constrained(
            &bplan_off,
            &branch_data,
            &std::collections::BTreeSet::new(),
        )
        .expect("lower off");
        assert_ne!(
            lowered_on.compiled.structural_fingerprint(),
            lowered_off.compiled.structural_fingerprint(),
            "branch builders must inherit parent ProgramOptFlags"
        );
    }

    #[test]
    fn check_elision_preserves_ieee754_underflow_and_overflow_boundaries() {
        // Soundness trap test: `sigma: positive` (`exp(-1000) == 0.0`) and `p: unit`
        // (`sigmoid(40.0) == 1.0`) MUST STILL be rejected as OutsideSupport with check elision on!
        let src = r"
model boundary_check[N](y: real[N], k: int[N]) {
    sigma: positive ~ half_normal(2.0)
    p: unit ~ beta(2.0, 2.0)
    plate i in N {
        observe y[i] ~ student_t(4.0, 0.0, sigma)
        observe k[i] ~ bernoulli(p)
    }
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let mut data = BoundData::default();
        data.dim_sizes.insert("N".to_owned(), 100);
        data.reals.insert("y".to_owned(), vec![0.5; 100]);
        data.ints.insert("k".to_owned(), vec![1; 100]);

        let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
        let plan_off = compile_plan(
            &model,
            CompileOptions::default().with_ablated_pass(AblatablePass::CheckElision),
        )
        .expect("plan off");
        let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
        let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
        let mut ev_on = post_on.evaluator();
        let mut ev_off = post_off.evaluator();

        // Interior point: exact value + gradient parity.
        let q = [0.3, -0.4];
        let (mut g_on, mut g_off) = ([0.0; 2], [0.0; 2]);
        let lp_on = match ev_on.value_grad(&q, &mut g_on) {
            Outcome::Finite(v) => v,
            other => panic!("expected Finite, got {other:?}"),
        };
        let lp_off = match ev_off.value_grad(&q, &mut g_off) {
            Outcome::Finite(v) => v,
            other => panic!("expected Finite, got {other:?}"),
        };
        assert!((lp_on - lp_off).abs() < 1e-12 * lp_off.abs().max(1.0));
        for i in 0..2 {
            assert!((g_on[i] - g_off[i]).abs() < 1e-12 * g_off[i].abs().max(1.0));
        }

        // Adversarial IEEE-754 underflow: exp(-1000.0) == 0.0 MUST be rejected!
        let mut g = [0.0; 2];
        assert!(
            matches!(
                ev_on.value_grad(&[-1000.0, 0.0], &mut g),
                Outcome::OutsideSupport
            ),
            "check elision MUST NOT elide exp(-1000) == 0.0 check"
        );
        // Adversarial IEEE-754 saturation: sigmoid(40.0) == 1.0 MUST be rejected!
        assert!(
            matches!(
                ev_on.value_grad(&[0.0, 40.0], &mut g),
                Outcome::OutsideSupport
            ),
            "check elision MUST NOT elide sigmoid(40.0) == 1.0 check"
        );
        // Adversarial IEEE-754 saturation: sigmoid(-1000.0) == 0.0 MUST be rejected!
        assert!(
            matches!(
                ev_on.value_grad(&[0.0, -1000.0], &mut g),
                Outcome::OutsideSupport
            ),
            "check elision MUST NOT elide sigmoid(-1000.0) == 0.0 check"
        );
    }

    #[test]
    #[ignore = "empirical 5-seed ablation for Batched MvNormalChol & Check Elision"]
    fn bench_wave1c_mv_normal_and_check_elision_ablation() {
        use std::hint::black_box;
        use std::time::Instant;

        for &(n_obs, dim) in &[(32, 4), (128, 4), (256, 8), (512, 8)] {
            let (model, data) = mv_normal_chol_model_and_data(n_obs, dim);
            let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
            let plan_off = compile_plan(
                &model,
                CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal),
            )
            .expect("plan off");
            let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
            let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
            let mut ev_on = post_on.evaluator();
            let mut ev_off = post_off.evaluator();
            let d = ev_on.dim();
            let iters = (40_000 / n_obs).max(200);
            let (mut b_ns, mut o_ns) = (Vec::with_capacity(5), Vec::with_capacity(5));
            let mut g = vec![0.0; d];
            for seed in 0..5 {
                let q: Vec<f64> = (0..d)
                    .map(|i| -0.3 + 0.05 * f64::from(seed) + 0.07 * (i as f64))
                    .collect();
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = black_box(ev_off.value_grad(black_box(&q), black_box(&mut g)));
                }
                b_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    let _ = black_box(ev_on.value_grad(black_box(&q), black_box(&mut g)));
                }
                o_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            }
            b_ns.sort_by(f64::total_cmp);
            o_ns.sort_by(f64::total_cmp);
            println!(
                "batched_mv_normal N={n_obs:3} D={dim}: base={:8.1}ns  opt={:8.1}ns  speedup={:.2}x",
                b_ns[2],
                o_ns[2],
                b_ns[2] / o_ns[2]
            );
        }

        // Check elision ablation on plated Student-t model.
        for &n_obs in &[128_usize, 512, 2048] {
            let src = r"
model plated_t[N](y: real[N]) {
    mu ~ normal(0, 2)
    sigma: positive ~ half_normal(2)
    nu: lower(2.0) ~ gamma(2.0, 0.1)
    plate i in N {
        observe y[i] ~ student_t(nu, mu, sigma)
    }
}
";
            let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
            let mut data = BoundData::default();
            data.dim_sizes.insert("N".to_owned(), n_obs);
            data.reals.insert(
                "y".to_owned(),
                (0..n_obs).map(|i| ((i as f64) * 0.23).sin()).collect(),
            );
            let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
            let plan_off = compile_plan(
                &model,
                CompileOptions::default().with_ablated_pass(AblatablePass::CheckElision),
            )
            .expect("plan off");
            let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
            let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
            let mut ev_on = post_on.evaluator();
            let mut ev_off = post_off.evaluator();
            let iters = (100_000 / n_obs).max(200);
            let (mut b_ns, mut o_ns) = (Vec::with_capacity(5), Vec::with_capacity(5));
            let mut g = [0.0; 3];
            for seed in 0..5 {
                let q = [0.1 * f64::from(seed), 0.2, 1.5];
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = black_box(ev_off.value_grad(black_box(&q), black_box(&mut g)));
                }
                b_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    let _ = black_box(ev_on.value_grad(black_box(&q), black_box(&mut g)));
                }
                o_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            }
            b_ns.sort_by(f64::total_cmp);
            o_ns.sort_by(f64::total_cmp);
            println!(
                "check_elision     N={n_obs:4}    : base={:8.1}ns  opt={:8.1}ns  speedup={:.2}x",
                b_ns[2],
                o_ns[2],
                b_ns[2] / o_ns[2]
            );
        }
    }
}
