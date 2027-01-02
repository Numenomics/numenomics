//! General `ModelGraph` v2 (`numenomics-model`) -> `numenomics-ir::CompiledDensity`
//! lowering for surviving uncollapsed factors, vector/matrix latents, dependent support
//! bounds, GPs, scans, ODEs, and `compile_black_box` (Regime 3) execution.
//!
//! Keeps all `numenomics-ir::density_builder` types strictly encapsulated inside this
//! module and never shares evaluation kernels with the independent `numenomics-ref`
//! Reference Interpreter.

mod branch;
mod calls;
mod dists;
mod dynamic_block;
mod expr;
mod factors;
mod ode_algebra;
mod recon;
mod select;
mod special;
mod state;
mod tensor;
#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp
)]
mod wave1c_tests;

pub(crate) use dynamic_block::{DynamicBlockReconBlock, DynamicBlockReconEvaluator};
pub(crate) use recon::{
    ConjugateReconBlock, ConjugateReconEvaluator, MultiObsReconEvaluator, Nc2dReconEvaluator,
    NcReconEvaluator,
};

use self::dynamic_block::build_dynamic_block_plan;
use self::state::{
    collect_referenced_vars, expr_uses_rng, resolve_all_density_dims, resolve_all_dims,
    topo_sort_deterministic_vars, topo_sort_state_vars, unconstrained_len_for_var,
};
use self::tensor::sum_exprs;
use crate::non_center::{NonCenterRewrite, PartialCenterRewrite};
use crate::plan::{AblatablePass, CompiledPlan, CoordinateSpace};
use crate::runtime::BoundData;
use crate::thin_qr::{ThinQrDesignReport, ThinQrRewrite};
use numenomics_ir::density_builder::{BranchCmp, CompiledVectorMap, NativeDensityBuilder};
use numenomics_ir::graph::Expr;
use numenomics_ir::{CompiledDensity, ProgramScratch};
use numenomics_model::{
    Atom, BijectorKind, Density, DimId, DistModifier, ExprId, ExprKind, FactorId, FactorKind,
    Model, Stage, Support, VarDecl, VarId, VarKind,
};
use std::collections::{BTreeMap, BTreeSet};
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
    /// Optional compiled evaluator for Pass 4 2D non-centered `BlockDiag(M)` conditional
    /// reconstruction `(mean_g[0..M], chol_lower_g)`.
    pub(crate) nc_2d_recon: Option<Nc2dReconEvaluator>,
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
    let dim_sizes = resolve_all_density_dims(density, &plan.model, data)?;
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
    let nc_recon =
        if plan.non_centerings.is_empty()
            && plan.partial_centerings.is_empty()
            && plan.thin_qr_rewrites.is_empty()
            && plan.circulant_gp_rewrites.is_empty()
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
                plan.non_centerings.len()
                    + plan.partial_centerings.len()
                    + plan.thin_qr_rewrites.len()
                    + plan.circulant_gp_rewrites.len(),
            );
            let mut out_exprs = Vec::new();
            for cg in &plan.circulant_gp_rewrites {
                let t = nc_ctx.vars.get(&cg.gp_var).ok_or_else(|| {
                    format!("missing lowered circulant GP variable `{}`", cg.gp_name)
                })?;
                let off = out_exprs.len();
                let len = t.data.len();
                out_exprs.extend(t.data.iter().cloned());
                slices.push((cg.gp_name.clone(), off, len));
            }
            for qr in &plan.thin_qr_rewrites {
                let t = nc_ctx.vars.get(&qr.beta_var).ok_or_else(|| {
                    format!("missing lowered thin-QR variable `{}`", qr.beta_name)
                })?;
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

    // 5c2. When Pass 4 2D non-centered `BlockDiag(M)` eliminations are present, compile a direct
    //      constrained-space conditional moments & lower-Cholesky map `theta -> [(mean_g, C_g)...]`.
    let nc_2d_recon = if plan.nc_2d_eliminations.is_empty() {
        None
    } else {
        let mut nc2d_ctx = LowerCtx::new(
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
            nc2d_ctx.vars.insert(
                lv.id,
                SymTensor::from_vec(lv.dims.clone(), lv.shape.clone(), slots),
            );
        }
        for &idx in &det_topo_order {
            let dv = &density.deterministic_vars[idx];
            let _ = nc2d_ctx.lower_det_var(dv, &nc_by_centered, &pc_by_centered, &qr_by_beta)?;
        }
        let mut blocks = Vec::with_capacity(plan.nc_2d_eliminations.len());
        let mut out_exprs = Vec::new();
        for elim in &plan.nc_2d_eliminations {
            let feature_count = dim_sizes[&elim.feature_dim];
            let group_count = dim_sizes[&elim.group_dim];
            let off = out_exprs.len();
            let moment_exprs = nc2d_ctx.lower_nc_2d_moments(elim, data)?;
            out_exprs.extend(moment_exprs);
            blocks.push((
                elim.eliminated_name.clone(),
                off,
                feature_count,
                group_count,
            ));
        }
        let map = nc2d_ctx.builder.finish_vector_map(&out_exprs)?;
        Some(Nc2dReconEvaluator { blocks, map })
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

    // 6b2. Lower exact marginalized log-densities for every Pass 4 2D non-centered `BlockDiag(M)`
    //      elimination (`brms` `z_1[M_1, N_1]` uncorrelated and correlated varying slopes).
    for elim in &plan.nc_2d_eliminations {
        ctx.lower_nc_2d_marginal(elim, data)?;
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
        nc_2d_recon,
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
    let dim_sizes = resolve_all_density_dims(density, &plan.model, data)?;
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
    let dim_sizes = resolve_all_density_dims(density, &plan.model, data)?;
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

/// Concrete evaluated `Stage::Data` 2D matrix tensor.
pub(crate) struct EvaluatedDataMatrix {
    pub(crate) dims: Vec<DimId>,
    pub(crate) shape: Vec<usize>,
    pub(crate) values: Vec<f64>,
}

/// Evaluates a strictly `Stage::Data` deterministic 2D variable `target_var` in `density`
/// concretely against `data`, binding only the transitive `data_vars` and dimensions it
/// depends on.
///
/// # Errors
/// Returns an error if any required dimension or data variable is missing, if a cycle or
/// parameter dependency is encountered, or if any resulting entry is non-constant.
#[allow(clippy::too_many_lines)]
pub(crate) fn eval_data_stage_var_matrix(
    density: &Density<numenomics_model::Constrained>,
    target_var: VarId,
    data: &BoundData,
) -> Result<EvaluatedDataMatrix, String> {
    fn collect_expr_refs_and_dims(
        density: &Density<numenomics_model::Constrained>,
        expr: ExprId,
        bound_vars: &mut Vec<VarId>,
        refs: &mut Vec<VarId>,
        needed_dims: &mut BTreeSet<DimId>,
    ) {
        let Some(node) = density.exprs.get(expr) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom { atom, dims } => {
                needed_dims.extend(dims.iter().copied());
                match atom {
                    Atom::Ref(vid) => {
                        if !bound_vars.contains(vid) {
                            refs.push(*vid);
                        }
                    }
                    Atom::PlateIndex(d) => {
                        needed_dims.insert(*d);
                    }
                    Atom::Const(_) | Atom::Fill { .. } => {}
                }
            }
            ExprKind::Map { op, args } => {
                if let numenomics_model::MapOp::Expand(d) = op {
                    needed_dims.insert(*d);
                }
                for &a in args {
                    collect_expr_refs_and_dims(density, a, bound_vars, refs, needed_dims);
                }
            }
            ExprKind::Call { kernel, args } => {
                for &a in args {
                    collect_expr_refs_and_dims(density, a, bound_vars, refs, needed_dims);
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = density.user_ode(ode_id)
                {
                    needed_dims.insert(ode.state_dim);
                    let prev = bound_vars.len();
                    bound_vars.push(ode.time_var);
                    bound_vars.push(ode.state_var);
                    collect_expr_refs_and_dims(density, ode.rhs, bound_vars, refs, needed_dims);
                    bound_vars.truncate(prev);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = density.user_algebra(alg_id)
                {
                    needed_dims.insert(alg.state_dim);
                    bound_vars.push(alg.state_var);
                    collect_expr_refs_and_dims(
                        density,
                        alg.residual,
                        bound_vars,
                        refs,
                        needed_dims,
                    );
                    bound_vars.pop();
                }
            }
            ExprKind::Reduce { dims, arg, .. } => {
                needed_dims.extend(dims.iter().copied());
                collect_expr_refs_and_dims(density, *arg, bound_vars, refs, needed_dims);
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                needed_dims.insert(*dim);
                collect_expr_refs_and_dims(density, *source, bound_vars, refs, needed_dims);
                collect_expr_refs_and_dims(density, *index, bound_vars, refs, needed_dims);
            }
            ExprKind::Contract { inputs, .. } => {
                for &(e, _) in inputs {
                    collect_expr_refs_and_dims(density, e, bound_vars, refs, needed_dims);
                }
            }
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                ..
            } => {
                needed_dims.insert(*seq_dim);
                collect_expr_refs_and_dims(density, *init, bound_vars, refs, needed_dims);
                bound_vars.push(*carry_var);
                collect_expr_refs_and_dims(density, *body, bound_vars, refs, needed_dims);
                bound_vars.pop();
            }
            ExprKind::LinOp(lo) => {
                let mut child = Vec::new();
                lo.collect_exprs(&mut child);
                for c in child {
                    collect_expr_refs_and_dims(density, c, bound_vars, refs, needed_dims);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_det(
        density: &Density<numenomics_model::Constrained>,
        vid: VarId,
        det_by_id: &BTreeMap<VarId, usize>,
        data_ids: &BTreeSet<VarId>,
        state_ids: &BTreeSet<VarId>,
        active: &mut BTreeSet<VarId>,
        done: &mut BTreeSet<VarId>,
        det_order: &mut Vec<usize>,
        needed_data: &mut BTreeSet<VarId>,
        needed_dims: &mut BTreeSet<DimId>,
    ) -> Result<(), String> {
        if done.contains(&vid) {
            return Ok(());
        }
        if !active.insert(vid) {
            return Err("cyclic deterministic variable dependency".into());
        }
        let Some(&idx) = det_by_id.get(&vid) else {
            return Err(format!("unknown deterministic var {vid:?}"));
        };
        let dv = &density.deterministic_vars[idx];
        needed_dims.extend(dv.ty.dims.iter().copied());
        let Some(init) = dv.init else {
            return Err(format!("deterministic var `{}` missing init", dv.name));
        };
        let mut bound_vars = Vec::new();
        let mut refs = Vec::new();
        collect_expr_refs_and_dims(density, init, &mut bound_vars, &mut refs, needed_dims);
        for r in refs {
            if state_ids.contains(&r) {
                return Err(format!(
                    "deterministic var `{}` depends on state variable {r:?}",
                    dv.name
                ));
            }
            if data_ids.contains(&r) {
                needed_data.insert(r);
            } else if det_by_id.contains_key(&r) {
                dfs_det(
                    density,
                    r,
                    det_by_id,
                    data_ids,
                    state_ids,
                    active,
                    done,
                    det_order,
                    needed_data,
                    needed_dims,
                )?;
            } else {
                return Err(format!(
                    "deterministic var `{}` references unresolved var {r:?}",
                    dv.name
                ));
            }
        }
        active.remove(&vid);
        done.insert(vid);
        det_order.push(idx);
        Ok(())
    }

    let det_by_id: BTreeMap<VarId, usize> = density
        .deterministic_vars
        .iter()
        .enumerate()
        .map(|(idx, dv)| (dv.id, idx))
        .collect();
    let data_ids: BTreeSet<VarId> = density.data_vars.iter().map(|v| v.id).collect();
    let state_ids: BTreeSet<VarId> = density.state_vars.iter().map(|v| v.id).collect();

    let mut active = BTreeSet::new();
    let mut done = BTreeSet::new();
    let mut det_order = Vec::new();
    let mut needed_data = BTreeSet::new();
    let mut needed_dims = BTreeSet::new();
    dfs_det(
        density,
        target_var,
        &det_by_id,
        &data_ids,
        &state_ids,
        &mut active,
        &mut done,
        &mut det_order,
        &mut needed_data,
        &mut needed_dims,
    )?;

    for dv in &density.data_vars {
        if needed_data.contains(&dv.id) {
            needed_dims.extend(dv.ty.dims.iter().copied());
            if let numenomics_model::Dtype::Index(target_dim) = dv.ty.dtype {
                needed_dims.insert(target_dim);
            }
        }
    }

    let mut dim_sizes = BTreeMap::new();
    for d in &density.dims {
        match &d.size {
            numenomics_model::Size::Static(n) => {
                dim_sizes.insert(d.id, *n);
            }
            numenomics_model::Size::Dynamic(name) => {
                if let Some(&n) = data
                    .dim_sizes
                    .get(name)
                    .or_else(|| data.dim_sizes.get(&d.name))
                {
                    dim_sizes.insert(d.id, n);
                } else if needed_dims.contains(&d.id) {
                    return Err(format!("dynamic dim `{}` not bound", d.name));
                }
            }
        }
    }
    for d in &needed_dims {
        if !dim_sizes.contains_key(d) {
            return Err(format!("unknown dim {d:?}"));
        }
    }

    let mut ctx = LowerCtx::new_data_only(density, &dim_sizes, data, &needed_data)?;
    for idx in det_order {
        let dv = &density.deterministic_vars[idx];
        let init = dv
            .init
            .ok_or_else(|| format!("deterministic var `{}` missing init", dv.name))?;
        let tensor = ctx.lower_expr(init)?;
        ctx.vars.insert(dv.id, tensor);
    }

    let mat = ctx
        .vars
        .get(&target_var)
        .ok_or_else(|| format!("missing evaluated design matrix {target_var:?}"))?;
    if mat.dims.len() != 2 {
        return Err(format!(
            "design matrix must be 2D, got shape {:?}",
            mat.shape
        ));
    }
    let vals: Vec<f64> = mat
        .data
        .iter()
        .map(|e| {
            e.as_const().ok_or_else(|| {
                "design matrix expression did not fold to constant f64 values".to_owned()
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(EvaluatedDataMatrix {
        dims: mat.dims.clone(),
        shape: mat.shape.clone(),
        values: vals,
    })
}

/// Whether a deterministic variable should be materialized as a public posterior quantity
/// by [`compile_emits_evaluator`] (matching Stan `transformed parameters` and user-level `.num`
/// `Stage::Param` bindings, while excluding `.num` `let` / Stan `model {}` internal locals and
/// constant `Stage::Static` / `Stage::Data` deterministics).
fn is_public_emitted_det(dv: &VarDecl) -> bool {
    !dv.internal
        && dv.ty.stage >= Stage::Param
        && dv.init.is_some()
        && dv.ty.dims.len() <= 1
        && !matches!(dv.ty.support, Support::Spd(_))
}

fn collect_public_det_ids(
    model: &Model,
    density: &Density<numenomics_model::Constrained>,
    include_stan_tp: bool,
) -> BTreeSet<VarId> {
    if !include_stan_tp {
        return BTreeSet::new();
    }
    let param_names: BTreeSet<&str> = model
        .vars
        .iter()
        .filter(|v| v.kind == VarKind::Param && !matches!(v.ty.support, Support::Finite(_)))
        .map(|v| v.name.as_str())
        .collect();
    density
        .deterministic_vars
        .iter()
        .filter(|dv| is_public_emitted_det(dv) && !param_names.contains(dv.name.as_str()))
        .map(|dv| dv.id)
        .collect()
}

/// Compiles a pure-Rust [`EmitsEvaluator`] for deterministic `model.emits` (and, when
/// `include_stan_tp` is `true`, public scalar/1D non-SPD `Stage::Param` `deterministic_vars`
/// matching Stan `transformed parameters`) given full original constrained continuous parameters.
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
    let public_det_ids = collect_public_det_ids(model, &density, include_stan_tp);
    if non_rng_emits.is_empty() && public_det_ids.is_empty() {
        return Ok(None);
    }
    let dim_sizes = resolve_all_dims(model, data)?;

    let mut param_order = Vec::new();
    let mut total_dim = 0usize;
    let mut param_slices: Vec<ParamSlice> = Vec::new();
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
        param_slices.push((v.id, v.ty.dims.clone(), shape, total_dim, len));
        total_dim += len;
    }

    let mut roots: Vec<ExprId> = non_rng_emits.iter().map(|e| e.expr).collect();
    for dv in &density.deterministic_vars {
        if public_det_ids.contains(&dv.id)
            && let Some(init) = dv.init
        {
            roots.push(init);
        }
    }
    let needed_det_vars = collect_referenced_vars(model, &roots);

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
        let is_public = public_det_ids.contains(&dv.id);
        if !is_public && !needed_det_vars.contains(&dv.id) {
            continue;
        }
        if let Some(init) = dv.init
            && let Ok(t) = ctx.lower_expr(init)
        {
            if is_public {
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
