//! Native Level-2 [`Density<Constrained>`] -> PPL-agnostic [`numenomics_ir::ModelGraph`]
//! bridge with Pass 0 leading affine peeling (`u = A @ z + b`), Pass 1 structural funnel
//! extraction, Pass 2 certified Schur / Woodbury block extraction, and `has_log_sum_exp`
//! detection.
//!
//! Operates strictly on `plan.post_constrained` when no Pass 3/4 runtime marginalization
//! blocks are active, so `ModelGraph::dim` always matches `ReducedPosterior::layout().total_dim`
//! and every non-representable construct degrades soundly to an [`OpaqueLeafSpec`] over its
//! exact slot dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;
use std::sync::Arc;

use numenomics_core::dense::{matrix_inverse_row_major, qr_thin_row_major};
use numenomics_ir::density_builder::BranchCmp;
use numenomics_ir::graph::{
    BinOp, CompiledOpaqueSpec, CompiledSubDensity, CondBranchFactorSpec, Expr, FactorGraph,
    FactorKind as IrFactorKind, LinearGaussianSpec, LocalTape, NoiseKind, OffsetKind,
    OpaqueLeafSpec, TNode, UnOp,
};
use numenomics_ir::schema::VarType;
use numenomics_ir::sparse_gaussian::{fit_sv_laplace_obs_quadratic, is_graph_connected};
use numenomics_ir::{
    AffinePeel, Bym2GuardedTransportSpec, Bym2LikelihoodSpec, CompiledDensity, CompiledScalarExpr,
    EssAsisGpSpec, EssAsisKernelSpec, EssAsisLikelihoodSpec, EssAsisPriorParam, ModelGraph,
    SvLatentParam, SvTridiagTransportSpec, TapeScratch,
};
use numenomics_model::{
    Atom, BijectorKind, Density, DensityKernel, DimId, DistFamily, DistModifier, Dtype, ExprId,
    ExprKind, Factor, FactorId, FactorKind, FactorRole, GpKernel, HELMERT_ZERO_MEAN_PRIOR_KERNEL,
    LinOp, Literal, MATRIX_INVERSE_KERNEL, MapOp, Model, PARTIAL_CENTER_FWD_KERNEL,
    PARTIAL_CENTER_PRIOR_KERNEL, QR_THIN_Q_KERNEL, QR_THIN_R_KERNEL, ReduceOp, SCATTER_KERNEL,
    ScanOutput, Support, THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL,
    THIN_QR_R_AST_INV_KERNEL, VEC_LIKE_KERNEL, VarDecl, VarId, expr_uses_plate_index,
    project_broadcast_flat_index,
};

use crate::lower_density::{
    collect_live_det_vars, lower_post_constrained, lower_post_constrained_peeled,
};
use crate::plan::{CompiledPlan, CoordinateSpace, resolve_dim_len_checked};
use crate::runtime::BoundData;
use crate::runtime::bijectors::{
    UNIT_VECTOR_MIN_NORM_SQ, checked_chol_cov_packed_len, checked_lower_tri_len,
    checked_strict_lower_tri_len, decode_flat_coords,
};
use crate::thin_qr::{ThinQrConfig, ThinQrDesignReport, stan_scaled_thin_qr};

/// Element of a symbolic tensor lowered for `FactorGraph` construction.
#[derive(Clone, Debug)]
enum FgVal {
    /// Exact white-box `numenomics-ir` expression over unconstrained/peeled coordinates.
    Pure(Expr),
    /// Non-representable construct (e.g. dynamic non-minmax `select`, ODE, Cholesky),
    /// carrying the exact conservative set of unconstrained coordinates it depends on.
    Opaque(BTreeSet<usize>),
}

impl FgVal {
    fn as_const(&self) -> Option<f64> {
        match self {
            Self::Pure(e) => e.as_const(),
            Self::Opaque(_) => None,
        }
    }

    fn collect_slots(&self, out: &mut BTreeSet<usize>) {
        match self {
            Self::Pure(e) => collect_expr_slots(e, out),
            Self::Opaque(deps) => out.extend(deps.iter().copied()),
        }
    }
}

#[derive(Clone, Debug)]
struct FgTensor {
    dims: Vec<DimId>,
    shape: Vec<usize>,
    data: Vec<FgVal>,
}

impl FgTensor {
    fn scalar(val: FgVal) -> Self {
        Self {
            dims: Vec::new(),
            shape: Vec::new(),
            data: vec![val],
        }
    }

    fn from_vec(dims: Vec<DimId>, shape: Vec<usize>, data: Vec<FgVal>) -> Self {
        Self { dims, shape, data }
    }

    fn is_scalar(&self) -> bool {
        self.dims.is_empty() && self.data.len() == 1
    }

    fn as_scalar(&self) -> Result<&FgVal, String> {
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

fn fg_bcast_elem(t: &FgTensor, idx: usize) -> Result<&FgVal, String> {
    if t.data.len() == 1 {
        Ok(&t.data[0])
    } else if idx < t.data.len() {
        Ok(&t.data[idx])
    } else {
        Err(format!(
            "broadcast index {idx} out of bounds for tensor len {}",
            t.data.len()
        ))
    }
}

/// Build a PPL-agnostic [`ModelGraph`] for `plan` bound to `data`, returning `None` if
/// `plan` is not in unconstrained coordinates, has Pass 3/4 runtime eliminations, or fails
/// structural lifting.
#[allow(clippy::too_many_lines)]
pub(crate) fn build_native_model_graph(
    plan: &CompiledPlan,
    data: &BoundData,
    source_ppl: &str,
    expected_dim: usize,
) -> Option<ModelGraph> {
    if plan.coordinates != CoordinateSpace::Unconstrained || expected_dim == 0 {
        return None;
    }
    if !plan.hmm_marginals.is_empty()
        || !plan.eliminations.is_empty()
        || !plan.multi_obs_eliminations.is_empty()
        || !plan.mv_eliminations.is_empty()
        || !plan.nc_mv_eliminations.is_empty()
        || !plan.dense_gp_eliminations.is_empty()
        || !plan.kronecker_gp_eliminations.is_empty()
        || !plan.dynamic_block_eliminations.is_empty()
        || !plan.conjugate_eliminations.is_empty()
        || !plan.helmert_collapses.is_empty()
    {
        return None;
    }

    let density = &plan.post_constrained;
    if density.state_vars.is_empty()
        || density
            .state_vars
            .iter()
            .any(|v| matches!(v.ty.support, Support::Finite(_)))
    {
        return None;
    }

    let dim_sizes = resolve_all_dims(&plan.model, data).ok()?;
    if plan
        .helmert_zero_means
        .iter()
        .any(|hz| dim_sizes.get(&hz.plate_dim).copied().unwrap_or(0) < 2)
    {
        return None;
    }
    // This optional lift expands each scalar into a separate symbolic
    // value before it builds any factors. Keep using the exact compiled
    // posterior when even that first copy would exceed the lift budget.
    if !fits_symbolic_input_budget(density, &dim_sizes) {
        return None;
    }
    let data_vars = load_data_tensors(density, &dim_sizes, data).ok()?;
    let bijector_map: BTreeMap<VarId, &BijectorKind> = plan
        .bijectors
        .iter()
        .map(|bt| (bt.var, &bt.bijector))
        .collect();

    // Try Pass 0 leading affine peel (`u = A @ z + b`) when `z` is the sole unconstrained
    // continuous vector state variable (unless disabled via `--ablate-pass affine_peel`).
    let peeled_match = if plan
        .ablated_passes
        .contains(crate::plan::AblatablePass::AffinePeel)
    {
        None
    } else {
        detect_leading_affine_peel(density, &plan.model, &dim_sizes, &data_vars, &bijector_map)
    };

    let mut fg = FactorGraph::new();
    let mut ctx = FgLowerCtx {
        plan: Some(plan),
        data: Some(data),
        expected_dim,
        density,
        model: &plan.model,
        dim_sizes: &dim_sizes,
        vars: data_vars,
        plate_indices: BTreeMap::new(),
        unit_u_tensors: BTreeMap::new(),
        zero_sum_unconstrained_slots: BTreeMap::new(),
        thin_qr_cache: BTreeMap::new(),
        non_normal_slots: BTreeSet::new(),
        has_log_sum_exp: false,
        fg: &mut fg,
        factor_counter: 0,
    };

    let (affine_peel, peeled_var_id) = if let Some((peel, u_var_id)) = peeled_match {
        let d = peel.dim;
        if d != expected_dim {
            return None;
        }
        ctx.fg
            .add_block(&peel.peeled_var, VarType::Continuous, &[d], false)
            .ok()?;
        (Some(peel), Some(u_var_id))
    } else {
        // Unpeeled model: register each surviving state var as a continuous block of length
        // `u_len` and lower its Pass 6 bijector + log-Jacobian into unconstrained coordinates.
        let mut u_offset = 0usize;
        let mut var_layouts: Vec<(usize, usize, Vec<usize>)> =
            Vec::with_capacity(density.state_vars.len());
        let mut var_slot_ranges: BTreeMap<VarId, (usize, usize)> = BTreeMap::new();
        for v in &density.state_vars {
            let shape: Vec<usize> = v.ty.dims.iter().map(|d| dim_sizes[d]).collect();
            let c_len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            let bij = bijector_map.get(&v.id).copied();
            let u_len = unconstrained_len_for_var(v, bij, c_len, &dim_sizes).ok()?;
            let blk_shape: Vec<usize> = if u_len == 1 && v.ty.dims.is_empty() {
                Vec::new()
            } else {
                vec![u_len]
            };
            ctx.fg
                .add_block(
                    &v.name,
                    VarType::Continuous,
                    &blk_shape,
                    !v.ty.dims.is_empty(),
                )
                .ok()?;
            var_layouts.push((u_offset, u_len, shape));
            var_slot_ranges.insert(v.id, (u_offset, u_len));
            u_offset += u_len;
        }
        if u_offset != expected_dim {
            return None;
        }
        for f in &density.factors {
            if let FactorKind::Dist { family, value, .. } = &f.kind
                && (*family != DistFamily::Normal || f.modifier.is_some())
                && let Some(vid) = extract_root_var_ref(density, *value)
                && let Some(&(off, len)) = var_slot_ranges.get(&vid)
            {
                ctx.non_normal_slots.extend(off..off + len);
            }
        }
        let topo_state = topo_sort_state_vars(density).ok()?;
        for idx in topo_state {
            let v = &density.state_vars[idx];
            let (u_off, u_len, ref shape) = var_layouts[idx];
            let bij = bijector_map.get(&v.id).copied();
            ctx.lower_state_var(v, u_off, u_len, shape, bij).ok()?;
        }
        (None, None)
    };

    // Lower deterministic variables in topological order (binding `peeled_var_id` to
    // `[Slot(0), ..., Slot(dim - 1)]` directly when peeled and skipping dead
    // reconstruction-only deterministics such as `z = thin_qr.r_ast_inv(A) @ theta`).
    let live_dets =
        peeled_var_id.map(|_| collect_live_det_vars(density, &plan.model, &BTreeSet::new()));
    let det_order = topo_sort_deterministic_vars(density).ok()?;
    for idx in det_order {
        let dv = &density.deterministic_vars[idx];
        if peeled_var_id == Some(dv.id) {
            let shape: Vec<usize> = dv.ty.dims.iter().map(|d| dim_sizes[d]).collect();
            let slots: Vec<FgVal> = (0..expected_dim)
                .map(|i| FgVal::Pure(Expr::slot(i)))
                .collect();
            ctx.vars
                .insert(dv.id, FgTensor::from_vec(dv.ty.dims.clone(), shape, slots));
            continue;
        }
        if let Some(ref live) = live_dets
            && !live.contains(&dv.id)
        {
            continue;
        }
        let init = dv.init?;
        let t = ctx.lower_expr(init).ok()?;
        ctx.vars.insert(dv.id, t);
    }

    // Lower every factor into `FactorGraph`.
    for f in &density.factors {
        ctx.lower_factor(f).ok()?;
    }

    let sv_transport = if affine_peel.is_none() {
        ctx.detect_sv_tridiag_transport(&bijector_map, expected_dim)
    } else {
        None
    };
    let bym2_transport = if affine_peel.is_none() && sv_transport.is_none() {
        ctx.detect_bym2_guarded_transport(&bijector_map, expected_dim)
    } else {
        None
    };
    let ess_asis_gp = if affine_peel.is_none() && sv_transport.is_none() && bym2_transport.is_none()
    {
        ctx.detect_ess_asis_gp(&bijector_map, expected_dim)
    } else {
        None
    };

    let has_log_sum_exp = ctx.has_log_sum_exp;
    if fg.dim() != expected_dim {
        return None;
    }

    let mut mg =
        ModelGraph::from_lifted_factor_graph(source_ppl, fg, affine_peel, has_log_sum_exp, || {
            peeled_var_id.and_then(|u_var_id| {
                lower_post_constrained_peeled(plan, data, &BTreeSet::new(), u_var_id, expected_dim)
                    .ok()
            })
        });
    if mg.dim == expected_dim {
        mg.sv_tridiag_transport = sv_transport;
        mg.bym2_guarded_transport = bym2_transport;
        if let Some(spec) = ess_asis_gp {
            // Structurally verify complete factor coverage against `mg.graph` and bind
            // provenance to `mg.structural_fingerprint()`; fail closed on any mismatch.
            let _ = mg.verify_and_attach_ess_asis_gp(spec);
        }
        Some(mg)
    } else {
        None
    }
}

fn fits_symbolic_input_budget(
    density: &Density<numenomics_model::Constrained>,
    sizes: &BTreeMap<DimId, usize>,
) -> bool {
    const MAX_INPUT_BYTES: usize = 512 * 1024 * 1024;
    let mut remaining = MAX_INPUT_BYTES / size_of::<FgVal>();
    for var in &density.data_vars {
        let Some(count) = var
            .ty
            .dims
            .iter()
            .try_fold(1_usize, |n, d| n.checked_mul(*sizes.get(d)?))
        else {
            return false;
        };
        let Some(left) = remaining.checked_sub(count) else {
            return false;
        };
        remaining = left;
    }
    true
}

/// Detect Pass 0 leading affine reparameterization `u = A @ z + b` on `density`.
fn detect_leading_affine_peel(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    dim_sizes: &BTreeMap<DimId, usize>,
    data_vars: &BTreeMap<VarId, FgTensor>,
    bijector_map: &BTreeMap<VarId, &BijectorKind>,
) -> Option<(AffinePeel, VarId)> {
    if density.state_vars.len() != 1 {
        return None;
    }
    let z_var = &density.state_vars[0];
    if !matches!(z_var.ty.support, Support::Real) || z_var.ty.dims.len() != 1 {
        return None;
    }
    if let Some(bij) = bijector_map.get(&z_var.id)
        && !matches!(bij, BijectorKind::Identity)
    {
        return None;
    }
    let d = *dim_sizes.get(&z_var.ty.dims[0])?;
    if d < 2 {
        return None;
    }

    // Look for a deterministic vector `u` of shape `[d]` matching `A @ z (+|- b)`.
    for dv in &density.deterministic_vars {
        let Some(init) = dv.init else {
            continue;
        };
        if dv.ty.dims.len() != 1 || dim_sizes.get(&dv.ty.dims[0]).copied() != Some(d) {
            continue;
        }
        let Some((matrix_a, shift_b)) =
            match_affine_init(density, init, z_var.id, d, dim_sizes, data_vars)
        else {
            continue;
        };
        // Verify nothing live in `density` reads `z_var.id` directly.
        if other_code_reads_var(density, model, z_var.id, dv.id) {
            continue;
        }
        if let Some(peel) = AffinePeel::new(matrix_a, shift_b, d, &dv.name) {
            return Some((peel, dv.id));
        }
    }
    None
}

/// Match `A @ z`, `A @ z + b`, `b + A @ z`, or `A @ z - b` where `A` is a constant `d x d`
/// row-major matrix and `b` is a constant `d`-vector (or scalar broadcast to `d`).
fn match_affine_init(
    density: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    z_var: VarId,
    d: usize,
    dim_sizes: &BTreeMap<DimId, usize>,
    data_vars: &BTreeMap<VarId, FgTensor>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let node = density.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Contract { inputs, output } => {
            let a = match_const_matvec(density, inputs, output, z_var, d, dim_sizes, data_vars)?;
            Some((a, vec![0.0; d]))
        }
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            if let Some(a) = match_contract_expr(density, args[0], z_var, d, dim_sizes, data_vars)
                && let Some(b) = eval_const_vec(density, args[1], d, dim_sizes, data_vars)
            {
                return Some((a, b));
            }
            if let Some(a) = match_contract_expr(density, args[1], z_var, d, dim_sizes, data_vars)
                && let Some(b) = eval_const_vec(density, args[0], d, dim_sizes, data_vars)
            {
                return Some((a, b));
            }
            None
        }
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            let a = match_contract_expr(density, args[0], z_var, d, dim_sizes, data_vars)?;
            let mut b = eval_const_vec(density, args[1], d, dim_sizes, data_vars)?;
            for x in &mut b {
                *x = -*x;
            }
            Some((a, b))
        }
        _ => None,
    }
}

fn match_contract_expr(
    density: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    z_var: VarId,
    d: usize,
    dim_sizes: &BTreeMap<DimId, usize>,
    data_vars: &BTreeMap<VarId, FgTensor>,
) -> Option<Vec<f64>> {
    let ExprKind::Contract { inputs, output } = &density.exprs.get(expr)?.kind else {
        return None;
    };
    match_const_matvec(density, inputs, output, z_var, d, dim_sizes, data_vars)
}

fn match_const_matvec(
    density: &Density<numenomics_model::Constrained>,
    inputs: &[(ExprId, Vec<u8>)],
    output: &[u8],
    z_var: VarId,
    d: usize,
    dim_sizes: &BTreeMap<DimId, usize>,
    data_vars: &BTreeMap<VarId, FgTensor>,
) -> Option<Vec<f64>> {
    if inputs.len() != 2 || output.len() != 1 {
        return None;
    }
    let (a_expr, la) = &inputs[0];
    let (z_expr, lb) = &inputs[1];
    if la.len() != 2 || lb.len() != 1 || la[1] != lb[0] || la[0] != output[0] {
        return None;
    }
    let is_z = matches!(
        density.exprs.get(*z_expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == z_var
    );
    if !is_z {
        return None;
    }
    eval_const_matrix(density, *a_expr, d, dim_sizes, data_vars)
}

fn eval_const_matrix(
    density: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    d: usize,
    dim_sizes: &BTreeMap<DimId, usize>,
    data_vars: &BTreeMap<VarId, FgTensor>,
) -> Option<Vec<f64>> {
    let (shape, vals) = eval_const_tensor(density, expr, dim_sizes, data_vars)?;
    if shape != [d, d] || vals.len() != d * d || vals.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some(vals)
}

fn eval_const_vec(
    density: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    d: usize,
    dim_sizes: &BTreeMap<DimId, usize>,
    data_vars: &BTreeMap<VarId, FgTensor>,
) -> Option<Vec<f64>> {
    let (shape, vals) = eval_const_tensor(density, expr, dim_sizes, data_vars)?;
    if vals.iter().any(|x| !x.is_finite()) {
        return None;
    }
    if shape == [d] && vals.len() == d {
        Some(vals)
    } else if shape.is_empty() && vals.len() == 1 {
        Some(vec![vals[0]; d])
    } else {
        None
    }
}

fn eval_const_tensor(
    density: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    dim_sizes: &BTreeMap<DimId, usize>,
    data_vars: &BTreeMap<VarId, FgTensor>,
) -> Option<(Vec<usize>, Vec<f64>)> {
    let node = density.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            let t = data_vars.get(vid)?;
            let mut vals = Vec::with_capacity(t.data.len());
            for v in &t.data {
                vals.push(v.as_const()?);
            }
            Some((t.shape.clone(), vals))
        }
        ExprKind::Atom {
            atom: Atom::Const(lit),
            ..
        } => Some((Vec::new(), vec![lit_to_f64(lit)])),
        ExprKind::Atom {
            atom: Atom::Fill { value },
            dims,
        } => {
            let mut shape = Vec::with_capacity(dims.len());
            for d in dims {
                shape.push(*dim_sizes.get(d)?);
            }
            let len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            Some((shape, vec![lit_to_f64(value); len]))
        }
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => {
            let (shape, mut vals) = eval_const_tensor(density, args[0], dim_sizes, data_vars)?;
            for v in &mut vals {
                *v = -*v;
            }
            Some((shape, vals))
        }
        ExprKind::Call { kernel, args }
            if args.len() == 1
                && (kernel.0 == THIN_QR_Q_AST_KERNEL
                    || kernel.0 == THIN_QR_R_AST_INV_KERNEL
                    || kernel.0 == THIN_QR_LOG_ABS_DET_INV_KERNEL) =>
        {
            let (shape, raw) = eval_const_tensor(density, args[0], dim_sizes, data_vars)?;
            if shape.len() != 2 {
                return None;
            }
            let (n, p) = (shape[0], shape[1]);
            let report = stan_scaled_thin_qr(
                &raw,
                n,
                p,
                ThinQrConfig {
                    force: true,
                    ..ThinQrConfig::default()
                },
            )
            .ok()?;
            if kernel.0 == THIN_QR_Q_AST_KERNEL {
                Some((vec![n, p], report.q_ast))
            } else if kernel.0 == THIN_QR_R_AST_INV_KERNEL {
                Some((vec![p, p], report.r_ast_inv))
            } else {
                Some((Vec::new(), vec![report.log_abs_det_inv]))
            }
        }
        _ => None,
    }
}

fn other_code_reads_var(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    z_var: VarId,
    allowed_det: VarId,
) -> bool {
    let live_dets = collect_live_det_vars(density, model, &BTreeSet::new());
    for sv in &density.state_vars {
        for b in sv.ty.support.bound_exprs() {
            if expr_references_var(density, b, z_var) {
                return true;
            }
        }
    }
    for dv in &density.deterministic_vars {
        if dv.id == allowed_det || !live_dets.contains(&dv.id) {
            continue;
        }
        if let Some(init) = dv.init
            && expr_references_var(density, init, z_var)
        {
            return true;
        }
    }
    for f in &density.factors {
        match &f.kind {
            FactorKind::Dist { value, args, .. } => {
                if expr_references_var(density, *value, z_var)
                    || args.iter().any(|&a| expr_references_var(density, a, z_var))
                {
                    return true;
                }
            }
            FactorKind::Potential { expr, .. } => {
                if expr_references_var(density, *expr, z_var) {
                    return true;
                }
            }
            FactorKind::LogQuad {
                block,
                precision,
                linear,
                constant,
            } => {
                if block.contains(&z_var)
                    || expr_references_var(density, *linear, z_var)
                    || expr_references_var(density, *constant, z_var)
                {
                    return true;
                }
                let mut exprs = Vec::new();
                precision.collect_exprs(&mut exprs);
                if exprs
                    .iter()
                    .any(|&e| expr_references_var(density, e, z_var))
                {
                    return true;
                }
            }
            FactorKind::Table { .. } => return true,
        }
        if let Some(m) = &f.modifier {
            for e in modifier_exprs(m) {
                if expr_references_var(density, e, z_var) {
                    return true;
                }
            }
        }
    }
    false
}

fn modifier_exprs(m: &DistModifier) -> Vec<ExprId> {
    let mut out = Vec::new();
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            if let Some(l) = b.lo {
                out.push(l);
            }
            if let Some(u) = b.hi {
                out.push(u);
            }
        }
        DistModifier::Mi { is_missing } => out.push(*is_missing),
        DistModifier::Weight(w) => out.push(*w),
        DistModifier::Chain(items) => {
            for item in items {
                out.extend(modifier_exprs(item));
            }
        }
    }
    out
}

fn expr_references_var(
    density: &Density<numenomics_model::Constrained>,
    root: ExprId,
    target: VarId,
) -> bool {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(eid) = stack.pop() {
        if !visited.insert(eid) {
            continue;
        }
        let Some(node) = density.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if *vid == target {
                    return true;
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Call { kernel, args } => {
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = density.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = density.user_algebra(alg_id)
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
    false
}

struct FgLowerCtx<'a> {
    plan: Option<&'a CompiledPlan>,
    data: Option<&'a BoundData>,
    expected_dim: usize,
    density: &'a Density<numenomics_model::Constrained>,
    model: &'a Model,
    dim_sizes: &'a BTreeMap<DimId, usize>,
    vars: BTreeMap<VarId, FgTensor>,
    plate_indices: BTreeMap<DimId, usize>,
    unit_u_tensors: BTreeMap<VarId, FgTensor>,
    zero_sum_unconstrained_slots: BTreeMap<VarId, (usize, usize)>,
    thin_qr_cache: BTreeMap<ExprId, (Vec<DimId>, Vec<usize>, ThinQrDesignReport)>,
    non_normal_slots: BTreeSet<usize>,
    has_log_sum_exp: bool,
    fg: &'a mut FactorGraph,
    factor_counter: usize,
}

impl FgLowerCtx<'_> {
    fn next_label(&mut self, prefix: &str) -> String {
        let id = self.factor_counter;
        self.factor_counter += 1;
        format!("{prefix}_{id}")
    }

    /// Lower `expr` and collect every coordinate it depends on into `out`.
    ///
    /// If lowering fails (e.g. indexing into an opaque ODE solution tensor), conservatively
    /// records **all** unconstrained slots (`0..self.fg.n_slots()`) so downstream Schur or
    /// Woodbury extraction can never falsely eliminate a coordinate touched by the factor.
    fn collect_expr_deps_or_all(&mut self, expr: ExprId, out: &mut BTreeSet<usize>) {
        match self.lower_expr(expr) {
            Ok(t) => {
                for v in &t.data {
                    v.collect_slots(out);
                }
            }
            Err(_) => {
                out.extend(0..self.fg.n_slots());
            }
        }
    }

    fn emit_opaque_deps(&mut self, name: &str, deps: &BTreeSet<usize>) -> Result<(), String> {
        // Always emit an `OpaqueLeaf` even when `deps` is empty (parameter-independent opaque
        // factors such as constant `mv_normal`, `ode_rk45`, or constant marginals) so
        // `FactorGraph::has_opaque()` stays true and `ModelGraph::compile_density()` fails closed
        // instead of silently dropping constant log-density mass under `ExactNorm`.
        let args: Vec<Expr> = deps.iter().map(|&s| Expr::slot(s)).collect();
        let label = self.next_label("opaque");
        self.fg
            .add_factor(
                label,
                IrFactorKind::OpaqueLeaf(OpaqueLeafSpec {
                    name: name.to_owned(),
                    handle: None,
                }),
                &args,
            )
            .map_err(|e| format!("opaque factor `{name}`: {e}"))?;
        Ok(())
    }

    fn emit_expr_factor(&mut self, label_prefix: &str, val: &FgVal) -> Result<(), String> {
        match val {
            FgVal::Pure(e) => {
                if e.as_const() == Some(0.0) {
                    return Ok(());
                }
                let label = self.next_label(label_prefix);
                self.fg
                    .add_factor(label, IrFactorKind::Expression, std::slice::from_ref(e))
                    .map_err(|err| format!("add expression factor: {err}"))?;
                Ok(())
            }
            FgVal::Opaque(deps) => self.emit_opaque_deps(label_prefix, deps),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_state_var(
        &mut self,
        v: &VarDecl,
        u_offset: usize,
        u_len: usize,
        shape: &[usize],
        bij: Option<&BijectorKind>,
    ) -> Result<(), String> {
        let c_len: usize = shape
            .iter()
            .product::<usize>()
            .max(usize::from(shape.is_empty()));
        let mut jac_terms: Vec<FgVal> = Vec::new();
        let data: Vec<FgVal> = match bij {
            None | Some(BijectorKind::Identity) => (u_offset..u_offset + u_len)
                .map(|i| FgVal::Pure(Expr::slot(i)))
                .collect(),
            Some(BijectorKind::LowerExp { lower }) => {
                let lo_elems = self.lower_bound_for_var(*lower, &v.ty.dims, shape, c_len)?;
                let mut out = Vec::with_capacity(c_len);
                for (k, lo) in lo_elems.into_iter().enumerate() {
                    let u = Expr::slot(u_offset + k);
                    out.push(fg_bin(lo, FgVal::Pure(u.clone().exp()), |a, b| a + b));
                    jac_terms.push(FgVal::Pure(u));
                }
                out
            }
            Some(BijectorKind::UpperNegExp { upper }) => {
                let hi_elems = self.lower_bound_for_var(*upper, &v.ty.dims, shape, c_len)?;
                let mut out = Vec::with_capacity(c_len);
                for (k, hi) in hi_elems.into_iter().enumerate() {
                    let u = Expr::slot(u_offset + k);
                    out.push(fg_bin(hi, FgVal::Pure(u.clone().exp()), |a, b| a - b));
                    jac_terms.push(FgVal::Pure(u));
                }
                out
            }
            Some(BijectorKind::IntervalLogit { lower, upper }) => {
                let lo_elems = self.lower_bound_for_var(*lower, &v.ty.dims, shape, c_len)?;
                let hi_elems = self.lower_bound_for_var(*upper, &v.ty.dims, shape, c_len)?;
                let is_pure_unit = lo_elems.iter().all(|e| e.as_const() == Some(0.0))
                    && hi_elems.iter().all(|e| e.as_const() == Some(1.0));
                if is_pure_unit {
                    let u_data: Vec<FgVal> = (u_offset..u_offset + c_len)
                        .map(|i| FgVal::Pure(Expr::slot(i)))
                        .collect();
                    self.unit_u_tensors.insert(
                        v.id,
                        FgTensor::from_vec(v.ty.dims.clone(), shape.to_vec(), u_data),
                    );
                }
                let mut out = Vec::with_capacity(c_len);
                for (k, (lo, hi)) in lo_elems.into_iter().zip(hi_elems).enumerate() {
                    let u = Expr::slot(u_offset + k);
                    let sig = FgVal::Pure(u.clone().sigmoid());
                    let x = if is_pure_unit {
                        sig
                    } else {
                        let w = fg_bin(hi, lo.clone(), |a, b| a - b);
                        jac_terms.push(fg_un(w.clone(), Expr::ln));
                        fg_bin(lo, fg_bin(w, sig, |a, b| a * b), |a, b| a + b)
                    };
                    jac_terms.push(FgVal::Pure(u.clone().log_sigmoid() + (-u).log_sigmoid()));
                    out.push(x);
                }
                out
            }
            Some(BijectorKind::OrderedExp { dim }) => {
                let k_dim = self.dim_sizes[dim];
                if k_dim == 0 || !c_len.is_multiple_of(k_dim) {
                    return Err(format!("OrderedExp `{}` shape mismatch", v.name));
                }
                let rows = c_len / k_dim;
                let mut out = Vec::with_capacity(c_len);
                #[allow(clippy::cast_precision_loss)]
                let inv_k = 1.0 / k_dim as f64;
                for r in 0..rows {
                    let base = u_offset + r * k_dim;
                    let u0 = Expr::slot(base);
                    let mut cum = Vec::with_capacity(k_dim);
                    cum.push(Expr::c(0.0));
                    let mut prev = Expr::c(0.0);
                    for j in 1..k_dim {
                        let u = Expr::slot(base + j);
                        let gap = u.clone().softplus();
                        prev = prev + gap;
                        cum.push(prev.clone());
                        jac_terms.push(FgVal::Pure(-(-u).softplus()));
                    }
                    let mean_c = Expr::c(inv_k) * sum_pure_exprs(cum.clone());
                    let shift = u0 - mean_c;
                    for c in cum {
                        out.push(FgVal::Pure(shift.clone() + c));
                    }
                }
                out
            }
            Some(BijectorKind::PositiveOrdered { dim }) => {
                let k_dim = self.dim_sizes[dim];
                if k_dim == 0 || !c_len.is_multiple_of(k_dim) {
                    return Err(format!("PositiveOrdered `{}` shape mismatch", v.name));
                }
                let rows = c_len / k_dim;
                let mut out = Vec::with_capacity(c_len);
                for r in 0..rows {
                    let base = u_offset + r * k_dim;
                    let mut acc = Expr::c(0.0);
                    for j in 0..k_dim {
                        let u = Expr::slot(base + j);
                        let step = u.clone().exp();
                        if j == 0 {
                            acc = step;
                            jac_terms.push(FgVal::Pure(acc.clone().apply(UnOp::AssertPosFinite)));
                        } else {
                            let next = acc.clone() + step;
                            let gap = next.clone() - acc;
                            jac_terms.push(FgVal::Pure(gap.apply(UnOp::AssertPosFinite)));
                            acc = next;
                        }
                        out.push(FgVal::Pure(acc.clone()));
                        jac_terms.push(FgVal::Pure(u));
                    }
                }
                out
            }
            Some(BijectorKind::Simplex { dim }) => {
                let k_dim = self.dim_sizes[dim];
                let rows = c_len / k_dim;
                let u_row = k_dim.saturating_sub(1);
                let mut out = Vec::with_capacity(c_len);
                for r in 0..rows {
                    let u_base = u_offset + r * u_row;
                    let mut rem = Expr::c(1.0);
                    for j in 0..u_row {
                        #[allow(clippy::cast_precision_loss)]
                        let offset = ((k_dim - 1 - j) as f64).ln();
                        let u = Expr::slot(u_base + j);
                        let logit = u - Expr::c(offset);
                        let z = logit.clone().sigmoid();
                        let omz = (-logit.clone()).sigmoid();
                        out.push(FgVal::Pure(rem.clone() * z));
                        if j > 0 {
                            jac_terms.push(FgVal::Pure(rem.clone().ln()));
                        }
                        jac_terms.push(FgVal::Pure(
                            logit.clone().log_sigmoid() + (-logit).log_sigmoid(),
                        ));
                        rem = rem * omz;
                    }
                    out.push(FgVal::Pure(rem));
                }
                out
            }
            Some(BijectorKind::ZeroSum { dim }) => {
                let k_dim = self.dim_sizes[dim];
                if k_dim == 0 {
                    if c_len == 0 {
                        Vec::new()
                    } else {
                        return Err(format!(
                            "ZeroSum `{}` has dim len 0 with c_len {c_len}",
                            v.name
                        ));
                    }
                } else if !c_len.is_multiple_of(k_dim) {
                    return Err(format!("ZeroSum `{}` shape mismatch", v.name));
                } else if k_dim < 2
                    && self
                        .plan
                        .is_some_and(|p| p.helmert_zero_means.iter().any(|hz| hz.u_zs_var == v.id))
                {
                    return Err(format!(
                        "HelmertZeroMean `{}` requires dim len >= 2, got {k_dim}",
                        v.name
                    ));
                } else {
                    let rows = c_len / k_dim;
                    let z_u_len = k_dim.saturating_sub(1);
                    if rows == 1 && v.ty.dims.len() == 1 {
                        self.zero_sum_unconstrained_slots
                            .insert(v.id, (u_offset, z_u_len));
                    }
                    let mut out = Vec::with_capacity(c_len);
                    for r in 0..rows {
                        let u_base = u_offset + r * z_u_len;
                        let mut row_out = vec![Expr::c(0.0); k_dim];
                        for j in 0..z_u_len {
                            #[allow(clippy::cast_precision_loss)]
                            let jf = (j + 1) as f64;
                            let u = Expr::slot(u_base + j);
                            let pos = 1.0 / (jf * (jf + 1.0)).sqrt();
                            let neg = -jf * pos;
                            for slot in row_out.iter_mut().take(j + 1) {
                                *slot = slot.clone() + Expr::c(pos) * u.clone();
                            }
                            row_out[j + 1] = row_out[j + 1].clone() + Expr::c(neg) * u;
                        }
                        out.extend(row_out.into_iter().map(FgVal::Pure));
                    }
                    out
                }
            }
            Some(BijectorKind::CholCorr { dim }) => {
                let n = self.dim_sizes[dim];
                let count = c_len / (n * n);
                let mut out = Vec::with_capacity(c_len);
                let mut u_idx = u_offset;
                for _ in 0..count {
                    let mut mat = vec![Expr::c(0.0); n * n];
                    for i in 0..n {
                        let mut half_log_scale = Expr::c(0.0);
                        for j in 0..i {
                            let u = Expr::slot(u_idx);
                            u_idx += 1;
                            let two_u = Expr::c(2.0) * u;
                            let z = Expr::c(2.0) * two_u.clone().sigmoid() - Expr::c(1.0);
                            let half_l =
                                Expr::c(LN_2) + Expr::c(0.5) * two_u.clone() - two_u.softplus();
                            mat[i * n + j] = z * half_log_scale.clone().exp();
                            jac_terms.push(FgVal::Pure(Expr::c(2.0) * half_l.clone()));
                            if j > 0 {
                                jac_terms.push(FgVal::Pure(half_log_scale.clone()));
                            }
                            half_log_scale = half_log_scale + half_l;
                        }
                        mat[i * n + i] = half_log_scale.exp();
                    }
                    out.extend(mat.into_iter().map(FgVal::Pure));
                }
                out
            }
            Some(BijectorKind::SpdChol { rows, cols }) => {
                let m = self.dim_sizes[rows];
                let n = self.dim_sizes[cols];
                let count = c_len / (m * n);
                let mut out = Vec::with_capacity(c_len);
                let mut u_idx = u_offset;
                for _ in 0..count {
                    let mut mat = vec![Expr::c(0.0); m * n];
                    for i in 0..m {
                        let max_j = i.min(n - 1);
                        for j in 0..=max_j {
                            let u = Expr::slot(u_idx);
                            u_idx += 1;
                            if i == j {
                                let diag = u.clone().exp();
                                jac_terms
                                    .push(FgVal::Pure(diag.clone().apply(UnOp::AssertPosFinite)));
                                mat[i * n + j] = diag;
                                jac_terms.push(FgVal::Pure(u));
                            } else {
                                mat[i * n + j] = u;
                            }
                        }
                    }
                    out.extend(mat.into_iter().map(FgVal::Pure));
                }
                out
            }
            Some(BijectorKind::Spd { dim }) => {
                let d = self.dim_sizes[dim];
                let count = c_len / (d * d);
                let mut out = Vec::with_capacity(c_len);
                let mut u_idx = u_offset;
                for _ in 0..count {
                    let mut l_mat = vec![Expr::c(0.0); d * d];
                    for i in 0..d {
                        for j in 0..=i {
                            let u = Expr::slot(u_idx);
                            u_idx += 1;
                            if i == j {
                                let diag = u.clone().exp();
                                jac_terms
                                    .push(FgVal::Pure(diag.clone().apply(UnOp::AssertPosFinite)));
                                l_mat[i * d + j] = diag;
                                #[allow(clippy::cast_precision_loss)]
                                let weight = (d - i + 1) as f64;
                                jac_terms.push(FgVal::Pure(Expr::c(weight) * u));
                            } else {
                                l_mat[i * d + j] = u;
                            }
                        }
                    }
                    #[allow(clippy::cast_precision_loss)]
                    jac_terms.push(FgVal::Pure(Expr::c((d as f64) * LN_2)));
                    let mut sigma = vec![Expr::c(0.0); d * d];
                    for i in 0..d {
                        for j in 0..=i {
                            if i == j {
                                let diag_sq = l_mat[i * d + i].clone().square();
                                let entry = if i == 0 {
                                    diag_sq
                                } else {
                                    let off_sq = sum_pure_exprs(
                                        (0..i).map(|k| l_mat[i * d + k].clone().square()).collect(),
                                    );
                                    let sum = off_sq.clone() + diag_sq;
                                    let resid = sum.clone() - off_sq;
                                    jac_terms.push(FgVal::Pure(resid.apply(UnOp::AssertPosFinite)));
                                    sum
                                };
                                jac_terms
                                    .push(FgVal::Pure(entry.clone().apply(UnOp::AssertPosFinite)));
                                sigma[i * d + i] = entry;
                            } else {
                                let dot = sum_pure_exprs(
                                    (0..=j)
                                        .map(|k| {
                                            l_mat[i * d + k].clone() * l_mat[j * d + k].clone()
                                        })
                                        .collect(),
                                );
                                sigma[i * d + j] = dot.clone();
                                sigma[j * d + i] = dot;
                            }
                        }
                    }
                    // Verify the rounded `Σ = L Lᵀ` itself is strictly positive definite via
                    // Cholesky pivots (`AssertPosFinite` has zero derivative inside support).
                    // Cap pure symbolic Cholesky expansion at `d <= 6` to keep AST size bounded;
                    // larger matrices emit an opaque dependency witness while `lower_density.rs`
                    // enforces the exact SSA-bound `O(D³)` Cholesky check for every dimension.
                    if d <= 6 {
                        let mut chol = vec![Expr::c(0.0); d * d];
                        for i in 0..d {
                            for j in 0..i {
                                let num = if j == 0 {
                                    sigma[i * d + j].clone()
                                } else {
                                    let dot = sum_pure_exprs(
                                        (0..j)
                                            .map(|k| {
                                                chol[i * d + k].clone() * chol[j * d + k].clone()
                                            })
                                            .collect(),
                                    );
                                    sigma[i * d + j].clone() - dot
                                };
                                chol[i * d + j] = num / chol[j * d + j].clone();
                            }
                            let pivot = if i == 0 {
                                sigma[0].clone()
                            } else {
                                let norm_sq = sum_pure_exprs(
                                    (0..i).map(|k| chol[i * d + k].clone().square()).collect(),
                                );
                                sigma[i * d + i].clone() - norm_sq
                            };
                            jac_terms.push(FgVal::Pure(pivot.clone().apply(UnOp::AssertPosFinite)));
                            if i + 1 < d {
                                chol[i * d + i] = pivot.sqrt();
                            }
                        }
                    } else {
                        let mat_u_len = d * (d + 1) / 2;
                        let mat_start = u_idx - mat_u_len;
                        jac_terms.push(FgVal::Opaque((mat_start..u_idx).collect()));
                    }
                    out.extend(sigma.into_iter().map(FgVal::Pure));
                }
                out
            }
            Some(BijectorKind::UnitVector { dim }) => {
                let k_dim = self.dim_sizes[dim];
                let rows = c_len / k_dim;
                let mut out = Vec::with_capacity(c_len);
                for r in 0..rows {
                    let base = u_offset + r * k_dim;
                    let norm_sq =
                        sum_pure_exprs((0..k_dim).map(|j| Expr::slot(base + j).square()).collect());
                    let guard = (norm_sq.clone() - Expr::c(UNIT_VECTOR_MIN_NORM_SQ))
                        .apply(UnOp::AssertPosFinite);
                    let inv_norm = norm_sq.clone().sqrt().recip();
                    for j in 0..k_dim {
                        out.push(FgVal::Pure(Expr::slot(base + j) * inv_norm.clone()));
                    }
                    jac_terms.push(FgVal::Pure(guard + Expr::c(-0.5) * norm_sq));
                }
                out
            }
        };

        if !jac_terms.is_empty() {
            let lj = sum_fg_vals(jac_terms);
            self.emit_expr_factor("jac", &lj)?;
        }
        self.vars.insert(
            v.id,
            FgTensor::from_vec(v.ty.dims.clone(), shape.to_vec(), data),
        );
        Ok(())
    }

    fn lower_bound_for_var(
        &mut self,
        bound: ExprId,
        var_dims: &[DimId],
        var_shape: &[usize],
        c_len: usize,
    ) -> Result<Vec<FgVal>, String> {
        if !expr_uses_plate_index(&self.density.exprs, bound) {
            let t = self.lower_expr(bound)?;
            let mut out = Vec::with_capacity(c_len);
            for flat in 0..c_len {
                let coords = decode_flat_coords(flat, var_shape);
                out.push(project_fg_tensor_elem(&t, var_dims, &coords)?);
            }
            return Ok(out);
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
            out.push(project_fg_tensor_elem(&t, var_dims, &coords)?);
        }
        self.plate_indices = saved_plates;
        Ok(out)
    }

    fn lower_expr(&mut self, id: ExprId) -> Result<FgTensor, String> {
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?;
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => Ok(FgTensor::scalar(FgVal::Pure(Expr::c(lit_to_f64(lit))))),
                Atom::PlateIndex(d) => {
                    let idx = *self
                        .plate_indices
                        .get(d)
                        .ok_or_else(|| format!("unbound plate index {d:?}"))?;
                    #[allow(clippy::cast_precision_loss)]
                    Ok(FgTensor::scalar(FgVal::Pure(Expr::c(idx as f64))))
                }
                Atom::Fill { value } => {
                    let shape: Vec<usize> = dims.iter().map(|d| self.dim_sizes[d]).collect();
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = FgVal::Pure(Expr::c(lit_to_f64(value)));
                    Ok(FgTensor::from_vec(dims.clone(), shape, vec![c; len]))
                }
                Atom::Ref(vid) => self
                    .vars
                    .get(vid)
                    .cloned()
                    .ok_or_else(|| format!("unresolved var {vid:?}")),
            },
            ExprKind::Map { op, args } => self.lower_map(*op, args),
            ExprKind::Reduce { op, arg, dims } => self.lower_reduce(*op, *arg, dims),
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => self.lower_gather(*source, *dim, *axis, *index),
            ExprKind::Contract { inputs, output } => self.lower_contract(inputs, output),
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => self.lower_scan(*seq_dim, *init, *carry_var, *body, *output),
            ExprKind::Call { kernel, args } => self.lower_call(kernel.0.as_str(), args),
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                let mut deps = BTreeSet::new();
                for e in exprs {
                    self.collect_expr_deps_or_all(e, &mut deps);
                }
                Ok(FgTensor::scalar(FgVal::Opaque(deps)))
            }
        }
    }

    fn get_or_compute_thin_qr(
        &mut self,
        x_expr: ExprId,
        kernel: &str,
    ) -> Result<&(Vec<DimId>, Vec<usize>, ThinQrDesignReport), String> {
        if !self.thin_qr_cache.contains_key(&x_expr) {
            let mat = self.lower_expr(x_expr)?;
            if mat.dims.len() != 2 {
                return Err(format!(
                    "`{kernel}` requires a 2D matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|v| {
                    v.as_const()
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
                .insert(x_expr, (mat.dims, mat.shape, report));
        }
        Ok(&self.thin_qr_cache[&x_expr])
    }

    fn lower_gather(
        &mut self,
        source: ExprId,
        dim: DimId,
        axis: usize,
        index: ExprId,
    ) -> Result<FgTensor, String> {
        // Fast path for row-dot Thin-QR (`Q_ast[i]` inside `plate i in N`): compute and cache
        // `stan_scaled_thin_qr` once per design matrix and slice only row `i`.
        if axis == 0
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
                    let row_slice: Vec<FgVal> = report.q_ast[row * p..(row + 1) * p]
                        .iter()
                        .copied()
                        .map(|c| FgVal::Pure(Expr::c(c)))
                        .collect();
                    return Ok(FgTensor::from_vec(vec![dims[1]], vec![p], row_slice));
                }
            }
        }
        let src_ref = expr_ref_var(self.density, source);
        let idx_ref = expr_ref_var(self.density, index);
        match (src_ref, idx_ref) {
            (Some(src_vid), Some(idx_vid)) => {
                let src = self
                    .vars
                    .get(&src_vid)
                    .ok_or_else(|| format!("unresolved var {src_vid:?}"))?;
                let idx_t = self
                    .vars
                    .get(&idx_vid)
                    .ok_or_else(|| format!("unresolved var {idx_vid:?}"))?;
                gather_tensor(src, dim, axis, idx_t)
            }
            (Some(src_vid), None) => {
                if !self.vars.contains_key(&src_vid) {
                    return Err(format!("unresolved var {src_vid:?}"));
                }
                let idx_t = self.lower_expr(index)?;
                let src = self
                    .vars
                    .get(&src_vid)
                    .ok_or_else(|| format!("unresolved var {src_vid:?}"))?;
                gather_tensor(src, dim, axis, &idx_t)
            }
            (None, Some(idx_vid)) => {
                let src = self.lower_expr(source)?;
                let idx_t = self
                    .vars
                    .get(&idx_vid)
                    .ok_or_else(|| format!("unresolved var {idx_vid:?}"))?;
                gather_tensor(&src, dim, axis, idx_t)
            }
            (None, None) => {
                let src = self.lower_expr(source)?;
                let idx_t = self.lower_expr(index)?;
                gather_tensor(&src, dim, axis, &idx_t)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_map(&mut self, op: MapOp, args: &[ExprId]) -> Result<FgTensor, String> {
        if op == MapOp::Select {
            return self.lower_select(args);
        }
        if op == MapOp::LogMix {
            self.has_log_sum_exp = true;
            return self.lower_log_mix(args);
        }
        if op == MapOp::LogAddExp {
            self.has_log_sum_exp = true;
        }
        if let MapOp::Expand(dim) = op {
            let src = self.lower_expr(args[0])?;
            if src.dims.contains(&dim) {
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
            return Ok(FgTensor::from_vec(dims, shape, data));
        }

        let mut evaluated = Vec::with_capacity(args.len());
        for &a in args {
            evaluated.push(self.lower_expr(a)?);
        }
        let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = Vec::with_capacity(total);

        for flat in 0..total {
            let elems: Vec<FgVal> = evaluated
                .iter()
                .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                .collect::<Result<_, _>>()?;
            let val = match op {
                MapOp::Neg => fg_un(elems[0].clone(), |x| -x),
                MapOp::Exp => fg_un(elems[0].clone(), Expr::exp),
                MapOp::Log => fg_un(elems[0].clone(), |x| {
                    if let Expr::Un(UnOp::Exp, inner) = &x
                        && matches!(inner.as_ref(), Expr::Un(UnOp::NormalLcdf, _))
                    {
                        log_normal_cdf_expr((**inner).clone(), false)
                    } else if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
                        x.ln()
                    } else {
                        x.clone().apply(UnOp::AssertPosFinite) + x.ln()
                    }
                }),
                MapOp::Log1p => fg_un(elems[0].clone(), |x| {
                    if x.as_const().is_some_and(|c| c > -1.0 && c.is_finite()) {
                        x.apply(UnOp::Ln1p)
                    } else {
                        (Expr::c(1.0) + x.clone()).apply(UnOp::AssertPosFinite)
                            + x.apply(UnOp::Ln1p)
                    }
                }),
                MapOp::Sqrt => fg_un(elems[0].clone(), Expr::sqrt),
                MapOp::Abs => fg_un(elems[0].clone(), Expr::abs),
                MapOp::Tanh => fg_un(elems[0].clone(), |x| {
                    let x_fin = if x.as_const().is_some_and(f64::is_finite) {
                        x
                    } else {
                        assert_finite_expr(x.clone()) + x
                    };
                    Expr::c(2.0) * (Expr::c(2.0) * x_fin).sigmoid() - Expr::c(1.0)
                }),
                MapOp::Sigmoid => fg_un(elems[0].clone(), Expr::sigmoid),
                MapOp::Softplus | MapOp::Log1pExp => fg_un(elems[0].clone(), Expr::softplus),
                MapOp::Logit => fg_un(elems[0].clone(), |x| {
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
                }),
                MapOp::Sin => fg_un(elems[0].clone(), |x| x.apply(UnOp::Sin)),
                MapOp::Cos => fg_un(elems[0].clone(), |x| x.apply(UnOp::Cos)),
                MapOp::Atan => fg_un(elems[0].clone(), |x| x.apply(UnOp::Atan)),
                MapOp::TanHalfInv => {
                    fg_un(elems[0].clone(), |x| Expr::c(2.0) * x.apply(UnOp::Atan))
                }
                MapOp::Square => fg_un(elems[0].clone(), Expr::square),
                MapOp::Inv => fg_un(elems[0].clone(), |x| {
                    if let Some(c) = x.as_const() {
                        let r = 1.0 / c;
                        if c != 0.0 && c.is_finite() && r.is_finite() {
                            Expr::c(r)
                        } else {
                            Expr::c(f64::NAN)
                        }
                    } else {
                        let q = x.clone().recip();
                        x.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone()) + q
                    }
                }),
                MapOp::Relu => fg_un(elems[0].clone(), |x| x.fmax(Expr::c(0.0))),
                MapOp::Expm1 => fg_un(elems[0].clone(), |x| x.apply(UnOp::Expm1)),
                MapOp::Lgamma => fg_un(elems[0].clone(), |x| {
                    x.clone().apply(UnOp::AssertPosFinite) + x.apply(UnOp::Lgamma)
                }),
                MapOp::NormalCdf => fg_un(elems[0].clone(), |x| x.normal_lcdf().exp()),
                MapOp::PhiApprox => fg_un(elems[0].clone(), |x| {
                    (Expr::c(0.07056) * x.clone().powi(3) + Expr::c(1.5976) * x).sigmoid()
                }),
                MapOp::CloglogInv => fg_un(elems[0].clone(), |x| -(-x.exp()).apply(UnOp::Expm1)),
                MapOp::Add => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| a + b),
                MapOp::Sub => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| a - b),
                MapOp::Mul => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| {
                    if expr_eq_bounded(&a, &b, 64) {
                        a.square()
                    } else {
                        a * b
                    }
                }),
                MapOp::Div => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| {
                    if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
                        let q = ca / cb;
                        if ca.is_finite() && cb != 0.0 && cb.is_finite() && q.is_finite() {
                            Expr::c(q)
                        } else {
                            Expr::c(f64::NAN)
                        }
                    } else {
                        let q = a / b.clone();
                        let guard = if b.as_const().is_some_and(|c| c != 0.0 && c.is_finite()) {
                            assert_finite_expr(q.clone())
                        } else {
                            b.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone())
                        };
                        guard + q
                    }
                }),
                MapOp::Pow => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| {
                    if let (Some(av), Some(bv)) = (a.as_const(), b.as_const()) {
                        Expr::c(av.powf(bv))
                    } else if let Some(p) = b.as_const() {
                        let r = p.round();
                        if p.is_finite() && (r - p).abs() == 0.0 && r.abs() <= 16.0 {
                            #[allow(clippy::cast_possible_truncation)]
                            a.powi(r as i32)
                        } else if (p - 0.5).abs() == 0.0 {
                            a.sqrt()
                        } else {
                            (b * a.ln()).exp()
                        }
                    } else {
                        (b * a.ln()).exp()
                    }
                }),
                MapOp::LogAddExp => fg_bin(elems[0].clone(), elems[1].clone(), Expr::log_add_exp),
                MapOp::LogDiffExp => fg_bin(elems[0].clone(), elems[1].clone(), Expr::log_diff_exp),
                MapOp::BesselIve => {
                    if let Some(cv) = elems[0].as_const()
                        && cv.is_finite()
                        && cv.fract() == 0.0
                        && cv.abs() <= 10_000.0
                    {
                        #[allow(clippy::cast_possible_truncation)]
                        let n = cv as i32;
                        fg_un(elems[1].clone(), |x| x.apply(UnOp::BesselIve(n)))
                    } else {
                        opaque_of(&elems)
                    }
                }
                MapOp::Not => {
                    if let Some(c) = elems[0].as_const() {
                        FgVal::Pure(Expr::c(if c == 0.0 { 1.0 } else { 0.0 }))
                    } else {
                        opaque_of(&elems)
                    }
                }
                MapOp::Lt
                | MapOp::Le
                | MapOp::Gt
                | MapOp::Ge
                | MapOp::Eq
                | MapOp::Ne
                | MapOp::And
                | MapOp::Or => {
                    if let (Some(a), Some(b)) = (elems[0].as_const(), elems[1].as_const()) {
                        #[allow(clippy::float_cmp)]
                        let res = match op {
                            MapOp::Lt => a < b,
                            MapOp::Le => a <= b,
                            MapOp::Gt => a > b,
                            MapOp::Ge => a >= b,
                            MapOp::Eq => a == b,
                            MapOp::Ne => a != b,
                            MapOp::And => a != 0.0 && b != 0.0,
                            MapOp::Or => a != 0.0 || b != 0.0,
                            _ => unreachable!(),
                        };
                        FgVal::Pure(Expr::c(if res { 1.0 } else { 0.0 }))
                    } else {
                        opaque_of(&elems)
                    }
                }
                _ => opaque_of(&elems),
            };
            out_data.push(val);
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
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

    #[allow(clippy::too_many_lines)]
    fn lower_select(&mut self, args: &[ExprId]) -> Result<FgTensor, String> {
        if args.len() != 3 {
            return Err("select expects 3 arguments".into());
        }
        // 1. Static/data condition: evaluate only the taken branch for scalar conditions,
        //    still broadcasting to the full combined branch shape.
        if let Ok(cond_t) = self.lower_expr(args[0])
            && cond_t.data.iter().all(|e| e.as_const().is_some())
        {
            if cond_t.is_scalar() {
                let cv = cond_t.data[0].as_const().unwrap_or(0.0);
                let (taken_id, untaken_id) = if cv == 0.0 {
                    (args[2], args[1])
                } else {
                    (args[1], args[2])
                };
                let taken_t = self.lower_expr(taken_id)?;
                let untaken_dims =
                    numenomics_model::infer_expr_dims(&self.density.exprs, untaken_id, &|vid| {
                        self.var_static_dims(vid)
                    })?;
                let untaken_shape = untaken_dims
                    .iter()
                    .map(|d| {
                        self.dim_sizes
                            .get(d)
                            .copied()
                            .ok_or_else(|| format!("unbound dim {d:?} in select branch"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (out_dims, out_shape) = broadcast_dims_nary(&[
                    (&taken_t.dims, &taken_t.shape),
                    (&untaken_dims, &untaken_shape),
                ])?;
                return broadcast_fg_tensor(&taken_t, &out_dims, &out_shape);
            }
            let then_t = self.lower_expr(args[1])?;
            let else_t = self.lower_expr(args[2])?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[
                (&cond_t.dims, &cond_t.shape),
                (&then_t.dims, &then_t.shape),
                (&else_t.dims, &else_t.shape),
            ])?;
            let total: usize = out_shape
                .iter()
                .product::<usize>()
                .max(usize::from(out_shape.is_empty()));
            let mut out_data = Vec::with_capacity(total);
            for flat in 0..total {
                let cv = index_broadcast(&cond_t, &out_dims, &out_shape, flat)?
                    .as_const()
                    .unwrap_or(0.0);
                let elem = if cv == 0.0 {
                    index_broadcast(&else_t, &out_dims, &out_shape, flat)?
                } else {
                    index_broadcast(&then_t, &out_dims, &out_shape, flat)?
                };
                out_data.push(elem);
            }
            return Ok(FgTensor::from_vec(out_dims, out_shape, out_data));
        }

        // 2. Dynamic comparison: recognize smooth `min` / `max` idioms (including 3-way `lse3`)
        //    so Horseshoe regularized scales and HMM log-sum-exp stay 100% white-box.
        let then_t = self.lower_expr(args[1])?;
        let else_t = self.lower_expr(args[2])?;
        if let Some(ExprKind::Map { op, args: cmp_args }) =
            self.density.exprs.get(args[0]).map(|n| &n.kind)
            && cmp_args.len() == 2
            && then_t.is_scalar()
            && else_t.is_scalar()
            && let (Ok(lhs_t), Ok(rhs_t)) =
                (self.lower_expr(cmp_args[0]), self.lower_expr(cmp_args[1]))
            && lhs_t.is_scalar()
            && rhs_t.is_scalar()
            && let (FgVal::Pure(lhs), FgVal::Pure(rhs), FgVal::Pure(te), FgVal::Pure(ee)) = (
                &lhs_t.data[0],
                &rhs_t.data[0],
                &then_t.data[0],
                &else_t.data[0],
            )
            && let Some(minmax) = match_select_minmax(*op, lhs, rhs, te, ee)
        {
            return Ok(FgTensor::scalar(FgVal::Pure(minmax)));
        }

        // 3. Conservative opaque fallback preserving exact slot dependencies and broadcast layout.
        let mut deps = BTreeSet::new();
        self.collect_expr_deps_or_all(args[0], &mut deps);
        for v in then_t.data.iter().chain(&else_t.data) {
            v.collect_slots(&mut deps);
        }
        let cond_dims = numenomics_model::infer_expr_dims(&self.density.exprs, args[0], &|vid| {
            self.var_static_dims(vid)
        })
        .unwrap_or_default();
        let cond_shape = cond_dims
            .iter()
            .map(|d| self.dim_sizes.get(d).copied().unwrap_or(1))
            .collect::<Vec<_>>();
        let (out_dims, out_shape) = broadcast_dims_nary(&[
            (&cond_dims, &cond_shape),
            (&then_t.dims, &then_t.shape),
            (&else_t.dims, &else_t.shape),
        ])?;
        let n: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        Ok(FgTensor::from_vec(
            out_dims,
            out_shape,
            vec![FgVal::Opaque(deps); n],
        ))
    }

    fn lower_log_mix(&mut self, args: &[ExprId]) -> Result<FgTensor, String> {
        if args.len() != 3 {
            return Err("log_mix expects 3 arguments".into());
        }
        let lp1_t = self.lower_expr(args[1])?;
        let lp2_t = self.lower_expr(args[2])?;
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
        let (ln_p, ln_1mp) = if let Some(FgVal::Pure(u)) = unit_u {
            (
                FgTensor::scalar(FgVal::Pure(-(-u.clone()).softplus())),
                FgTensor::scalar(FgVal::Pure(-u.softplus())),
            )
        } else {
            let p_t = self.lower_expr(args[0])?;
            let lp_data: Vec<FgVal> = p_t
                .data
                .iter()
                .map(|p| fg_un(p.clone(), Expr::ln))
                .collect();
            let l1mp_data: Vec<FgVal> = p_t
                .data
                .iter()
                .map(|p| fg_un(p.clone(), |x| (-x).apply(UnOp::Ln1p)))
                .collect();
            (
                FgTensor::from_vec(p_t.dims.clone(), p_t.shape.clone(), lp_data),
                FgTensor::from_vec(p_t.dims, p_t.shape, l1mp_data),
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
            let a = fg_bin(
                index_broadcast(&tensors[0], &out_dims, &out_shape, flat)?,
                index_broadcast(&tensors[2], &out_dims, &out_shape, flat)?,
                |x, y| x + y,
            );
            let b = fg_bin(
                index_broadcast(&tensors[1], &out_dims, &out_shape, flat)?,
                index_broadcast(&tensors[3], &out_dims, &out_shape, flat)?,
                |x, y| x + y,
            );
            out_data.push(fg_bin(a, b, Expr::log_add_exp));
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
    }

    fn lower_reduce(
        &mut self,
        op: ReduceOp,
        arg: ExprId,
        reduce_dims: &[DimId],
    ) -> Result<FgTensor, String> {
        if op == ReduceOp::LogSumExp {
            self.has_log_sum_exp = true;
        }
        let src = self.lower_expr(arg)?;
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
        let mut buckets: Vec<Vec<FgVal>> = vec![Vec::with_capacity(red_count); out_total];
        let src_strides = row_major_strides(&src.shape);
        let out_strides = row_major_strides(&out_shape);
        for (flat, val) in src.data.into_iter().enumerate() {
            let mut out_flat = 0usize;
            for (out_ax, &src_ax) in kept_axes.iter().enumerate() {
                let coord = (flat / src_strides[src_ax]) % src.shape[src_ax];
                out_flat += coord * out_strides[out_ax];
            }
            buckets[out_flat].push(val);
        }
        let mut out_data = Vec::with_capacity(out_total);
        for vals in buckets {
            if vals.is_empty() {
                return Err("cannot reduce empty tensor".into());
            }
            let reduced = match op {
                ReduceOp::Sum => sum_fg_vals(vals),
                ReduceOp::Mean => {
                    #[allow(clippy::cast_precision_loss)]
                    let inv_n = 1.0 / vals.len() as f64;
                    fg_un(sum_fg_vals(vals), move |x| x * Expr::c(inv_n))
                }
                ReduceOp::Prod => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, |x, y| x * y))
                    .expect("non-empty"),
                ReduceOp::LogSumExp => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, Expr::log_add_exp))
                    .expect("non-empty"),
                ReduceOp::Max => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, Expr::fmax))
                    .expect("non-empty"),
                ReduceOp::Min => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, Expr::fmin))
                    .expect("non-empty"),
            };
            out_data.push(reduced);
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
    }

    fn lower_contract(
        &mut self,
        inputs: &[(ExprId, Vec<u8>)],
        output_labels: &[u8],
    ) -> Result<FgTensor, String> {
        let mut tensors = Vec::with_capacity(inputs.len());
        for &(eid, _) in inputs {
            tensors.push(self.lower_expr(eid)?);
        }

        let mut label_dim: BTreeMap<u8, (DimId, usize)> = BTreeMap::new();
        for (t, (_, labels)) in tensors.iter().zip(inputs) {
            if t.dims.len() != labels.len() {
                return Err("Contract rank mismatch".into());
            }
            for ((&d, &s), &lbl) in t.dims.iter().zip(&t.shape).zip(labels) {
                label_dim.entry(lbl).or_insert((d, s));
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
            let mut terms = Vec::new();
            for sf in 0..sum_total {
                for (ax, &lbl) in sum_labels.iter().enumerate() {
                    coords.insert(lbl, (sf / sum_strides[ax]) % sum_shape[ax]);
                }
                let mut prod: Option<FgVal> = None;
                let mut zero = false;
                for ((t, (_, labels)), strides) in tensors.iter().zip(inputs).zip(&t_strides) {
                    let mut idx = 0usize;
                    for (ax, &lbl) in labels.iter().enumerate() {
                        idx += coords[&lbl] * strides[ax];
                    }
                    let val = t.data[idx].clone();
                    if val.as_const() == Some(0.0) {
                        zero = true;
                        break;
                    }
                    prod = Some(match prod {
                        None => val,
                        Some(p) => fg_bin(p, val, |a, b| a * b),
                    });
                }
                if !zero && let Some(p) = prod {
                    terms.push(p);
                }
            }
            out_data.push(if terms.is_empty() {
                FgVal::Pure(Expr::c(0.0))
            } else {
                sum_fg_vals(terms)
            });
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
    }

    fn lower_scan(
        &mut self,
        seq_dim: DimId,
        init: ExprId,
        carry_var: VarId,
        body: ExprId,
        output: ScanOutput,
    ) -> Result<FgTensor, String> {
        // Pure symbolic unrolling budget for stateful scans: `Expr` shares subtrees via `Arc`,
        // so linear/scalar recurrences (`stochastic_volatility`, `arma11`, `garch11`, etc.) stay
        // compact and hash-cons back to `O(T)` in `CompiledDensity` (`fuse_recurrences_pass`).
        // Scans exceeding the step/element budget or growing past the per-step tree size/depth
        // cap degrade soundly to opaque dependency witnesses.
        const MAX_STATEFUL_SCAN_STEPS: usize = 512;
        const MAX_STATEFUL_SCAN_ELEMS: usize = 512;
        const MAX_SCAN_EXPR_TREE_NODES: usize = 32_768;
        const MAX_SCAN_EXPR_DEPTH: usize = 4_096;

        let len = self.dim_sizes[&seq_dim];
        let mut carry = self.lower_expr(init)?;
        let is_stateful = expr_references_var(self.density, body, carry_var);
        let mut collapse_opaque = is_stateful
            && (len > MAX_STATEFUL_SCAN_STEPS
                || len.saturating_mul(carry.data.len()) > MAX_STATEFUL_SCAN_ELEMS);
        if collapse_opaque {
            carry = collapse_tensor_to_opaque(&carry);
        }
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let prev_carry = self.vars.get(&carry_var).cloned();
        let mut all_steps = if output == ScanOutput::All {
            Vec::with_capacity(len * carry.data.len())
        } else {
            Vec::new()
        };
        for step in 0..len {
            self.plate_indices.insert(seq_dim, step);
            self.vars.insert(carry_var, carry);
            carry = self.lower_expr(body)?;
            if !collapse_opaque && is_stateful {
                let too_large = carry.data.iter().any(|v| match v {
                    FgVal::Pure(e) => {
                        !expr_dag_within_budget(e, MAX_SCAN_EXPR_TREE_NODES, MAX_SCAN_EXPR_DEPTH)
                    }
                    FgVal::Opaque(_) => false,
                });
                if too_large {
                    collapse_opaque = true;
                }
            }
            if collapse_opaque {
                carry = collapse_tensor_to_opaque(&carry);
            }
            if output == ScanOutput::All {
                all_steps.extend(carry.data.iter().cloned());
            }
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(seq_dim, p);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        if let Some(c) = prev_carry {
            self.vars.insert(carry_var, c);
        } else {
            self.vars.remove(&carry_var);
        }
        match output {
            ScanOutput::Final => Ok(carry),
            ScanOutput::All => {
                let mut dims = vec![seq_dim];
                dims.extend(carry.dims);
                let mut shape = vec![len];
                shape.extend(carry.shape);
                Ok(FgTensor::from_vec(dims, shape, all_steps))
            }
        }
    }

    fn collect_user_ode_rhs_deps(&mut self, ode_id: u32, deps: &mut BTreeSet<usize>) {
        if let Some(ode) = self
            .density
            .user_ode(ode_id)
            .or_else(|| self.model.user_ode(ode_id))
            .cloned()
        {
            let state_len = self.dim_sizes.get(&ode.state_dim).copied().unwrap_or(0);
            let prev_time = self.vars.insert(
                ode.time_var,
                FgTensor::scalar(FgVal::Opaque(BTreeSet::new())),
            );
            let prev_state = self.vars.insert(
                ode.state_var,
                FgTensor::from_vec(
                    vec![ode.state_dim],
                    vec![state_len],
                    vec![FgVal::Opaque(BTreeSet::new()); state_len],
                ),
            );
            self.collect_expr_deps_or_all(ode.rhs, deps);
            if let Some(prev) = prev_time {
                self.vars.insert(ode.time_var, prev);
            } else {
                self.vars.remove(&ode.time_var);
            }
            if let Some(prev) = prev_state {
                self.vars.insert(ode.state_var, prev);
            } else {
                self.vars.remove(&ode.state_var);
            }
        } else {
            deps.extend(0..self.fg.n_slots());
        }
    }

    fn collect_user_algebra_deps(&mut self, alg_id: u32, deps: &mut BTreeSet<usize>) {
        if let Some(alg) = self
            .density
            .user_algebra(alg_id)
            .or_else(|| self.model.user_algebra(alg_id))
            .cloned()
        {
            let state_len = self.dim_sizes.get(&alg.state_dim).copied().unwrap_or(0);
            let prev_state = self.vars.insert(
                alg.state_var,
                FgTensor::from_vec(
                    vec![alg.state_dim],
                    vec![state_len],
                    vec![FgVal::Opaque(BTreeSet::new()); state_len],
                ),
            );
            self.collect_expr_deps_or_all(alg.residual, deps);
            if let Some(prev) = prev_state {
                self.vars.insert(alg.state_var, prev);
            } else {
                self.vars.remove(&alg.state_var);
            }
        } else {
            deps.extend(0..self.fg.n_slots());
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lower_call(&mut self, kernel: &str, args: &[ExprId]) -> Result<FgTensor, String> {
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
            return Ok(FgTensor::from_vec(tmpl.dims, tmpl.shape, vals));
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
            if base.dims.len() != 1 || indices.data.len() != values.data.len() {
                return Err(format!("`{SCATTER_KERNEL}` shape mismatch"));
            }
            let len = base.shape[0];
            let mut out = base.data;
            for (idx_v, val_v) in indices.data.iter().zip(values.data) {
                let raw = idx_v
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
                out[idx] = val_v;
            }
            return Ok(FgTensor::from_vec(base.dims, base.shape, out));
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
                return Ok(FgTensor::from_vec(
                    dims.clone(),
                    shape.clone(),
                    report
                        .q_ast
                        .iter()
                        .copied()
                        .map(|c| FgVal::Pure(Expr::c(c)))
                        .collect(),
                ));
            }
            if kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL {
                return Ok(FgTensor::scalar(FgVal::Pure(Expr::c(
                    report.log_abs_det_inv,
                ))));
            }
            let k_dim = dims[1];
            let p = shape[1];
            return Ok(FgTensor::from_vec(
                vec![k_dim, k_dim],
                vec![p, p],
                report
                    .r_ast_inv
                    .iter()
                    .copied()
                    .map(|c| FgVal::Pure(Expr::c(c)))
                    .collect(),
            ));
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
                let mu_g = fg_bcast_elem(&loc_t, g)?;
                let s_g = fg_bcast_elem(&scale_t, g)?;
                let z_g = &z_t.data[g];
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                let val =
                    if let (FgVal::Pure(me), FgVal::Pure(se), FgVal::Pure(ze)) = (mu_g, s_g, z_g) {
                        #[allow(clippy::float_cmp)]
                        let scaled_z = if alpha_g == 0.0 {
                            ze.clone()
                        } else if alpha_g == 1.0 {
                            se.clone() * ze.clone()
                        } else {
                            (Expr::c(alpha_g) * se.clone().ln()).exp() * ze.clone()
                        };
                        FgVal::Pure(me.clone() + scaled_z)
                    } else {
                        let mut deps = BTreeSet::new();
                        mu_g.collect_slots(&mut deps);
                        s_g.collect_slots(&mut deps);
                        z_g.collect_slots(&mut deps);
                        FgVal::Opaque(deps)
                    };
                out.push(val);
            }
            return Ok(FgTensor::from_vec(z_t.dims, z_t.shape, out));
        }
        if kernel == HELMERT_ZERO_MEAN_PRIOR_KERNEL {
            if args.len() != 2 && args.len() != 3 {
                return Err(format!(
                    "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` expects 2 or 3 args, got {}",
                    args.len()
                ));
            }
            let u_zs = self.lower_expr(args[0])?;
            let sigma_t = self.lower_expr(args[1])?;
            let sigma_val = sigma_t.as_scalar()?;
            let non_centered_zs = if args.len() == 3 {
                let flag = self
                    .lower_expr(args[2])?
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| {
                        format!("`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` 3rd arg must be const")
                    })?;
                flag != 0.0
            } else {
                false
            };
            let k = u_zs.data.len();
            if k <= 1 {
                let val = match sigma_val {
                    FgVal::Pure(se) => {
                        if let Some(c) = se.as_const() {
                            if !(c > 0.0 && c.is_finite()) {
                                return Err(format!(
                                    "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` requires sigma > 0"
                                ));
                            }
                            FgVal::Pure(Expr::c(0.0))
                        } else {
                            FgVal::Pure(se.clone().apply(UnOp::AssertPosFinite))
                        }
                    }
                    FgVal::Opaque(deps) => FgVal::Opaque(deps.clone()),
                };
                return Ok(FgTensor::scalar(val));
            }
            let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
            #[allow(clippy::cast_precision_loss)]
            let g_f = (k - 1) as f64;
            let mut pure_sq = Vec::with_capacity(k);
            let mut all_pure = true;
            for item in &u_zs.data {
                if let FgVal::Pure(e) = item {
                    pure_sq.push(e.clone().square());
                } else {
                    all_pure = false;
                    break;
                }
            }
            if all_pure && let FgVal::Pure(se) = sigma_val {
                let sum_sq = sum_pure_exprs(pure_sq);
                let expr = if non_centered_zs {
                    let guard = if let Some(c) = se.as_const() {
                        if !(c > 0.0 && c.is_finite()) {
                            return Err(format!(
                                "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` requires sigma > 0"
                            ));
                        }
                        Expr::c(0.0)
                    } else {
                        se.clone().apply(UnOp::AssertPosFinite)
                    };
                    guard + Expr::c(-g_f * half_ln_2pi) - Expr::c(0.5) * sum_sq
                } else {
                    Expr::c(-g_f * half_ln_2pi)
                        - Expr::c(g_f) * se.clone().ln()
                        - Expr::c(0.5) * sum_sq / se.clone().square()
                };
                return Ok(FgTensor::scalar(FgVal::Pure(expr)));
            }
            let mut deps = BTreeSet::new();
            for item in &u_zs.data {
                item.collect_slots(&mut deps);
            }
            sigma_val.collect_slots(&mut deps);
            return Ok(FgTensor::scalar(FgVal::Opaque(deps)));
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
            let mut sum_pure: Option<Expr> = Some(Expr::c(0.0));
            let mut opaque_deps = BTreeSet::new();
            for g in 0..g_len {
                let s_g = fg_bcast_elem(&scale_t, g)?;
                let z_g = &z_t.data[g];
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                let one_m_a = 1.0 - alpha_g;
                if let (Some(acc), FgVal::Pure(ze), FgVal::Pure(se)) = (sum_pure.as_mut(), z_g, s_g)
                {
                    let z2 = ze.clone().square();
                    #[allow(clippy::float_cmp)]
                    let term = if one_m_a == 0.0 {
                        Expr::c(-numenomics_core::special::HALF_LN_2PI) - Expr::c(0.5) * z2
                    } else if one_m_a == 1.0 {
                        Expr::c(-numenomics_core::special::HALF_LN_2PI)
                            - se.clone().ln()
                            - Expr::c(0.5) * z2 / se.clone().square()
                    } else {
                        let ln_s = se.clone().ln();
                        let inv_var = (Expr::c(-2.0 * one_m_a) * ln_s.clone()).exp();
                        Expr::c(-numenomics_core::special::HALF_LN_2PI)
                            - Expr::c(one_m_a) * ln_s
                            - Expr::c(0.5) * z2 * inv_var
                    };
                    *acc = if g == 0 { term } else { acc.clone() + term };
                } else {
                    if let Some(prev) = sum_pure.take() {
                        collect_expr_slots(&prev, &mut opaque_deps);
                    }
                    z_g.collect_slots(&mut opaque_deps);
                    s_g.collect_slots(&mut opaque_deps);
                }
            }
            return Ok(FgTensor::scalar(
                sum_pure.map_or(FgVal::Opaque(opaque_deps), FgVal::Pure),
            ));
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
                .map(|v| {
                    v.as_const()
                        .ok_or_else(|| format!("`{kernel}` requires a Static or Data stage matrix"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (q, r) = qr_thin_row_major(mat.shape[0], mat.shape[1], &raw)
                .map_err(|e| format!("`{kernel}`: {e}"))?;
            return if kernel == QR_THIN_Q_KERNEL {
                Ok(FgTensor::from_vec(
                    mat.dims,
                    mat.shape,
                    q.into_iter().map(|c| FgVal::Pure(Expr::c(c))).collect(),
                ))
            } else {
                let k_dim = mat.dims[1];
                let k_len = mat.shape[1];
                Ok(FgTensor::from_vec(
                    vec![k_dim, k_dim],
                    vec![k_len, k_len],
                    r.into_iter().map(|c| FgVal::Pure(Expr::c(c))).collect(),
                ))
            };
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
                .map(|v| {
                    v.as_const().ok_or_else(|| {
                        format!("`{MATRIX_INVERSE_KERNEL}` requires a Static or Data stage matrix")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let inv = matrix_inverse_row_major(mat.shape[0], &raw)
                .map_err(|e| format!("`{MATRIX_INVERSE_KERNEL}`: {e}"))?;
            return Ok(FgTensor::from_vec(
                mat.dims,
                mat.shape,
                inv.into_iter().map(|c| FgVal::Pure(Expr::c(c))).collect(),
            ));
        }
        if matches!(
            DensityKernel::from_name(kernel),
            Some(DensityKernel::NormalLpdf)
        ) && args.len() == 3
        {
            let x_t = self.lower_expr(args[0])?;
            let mu_t = self.lower_expr(args[1])?;
            let sd_t = self.lower_expr(args[2])?;
            let n = x_t.data.len().max(mu_t.data.len()).max(sd_t.data.len());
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
                let val = match (x, mu, sd) {
                    (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                        let z = (xe.clone() - me.clone()) / se.clone();
                        FgVal::Pure(
                            Expr::c(-numenomics_core::special::HALF_LN_2PI)
                                - se.clone().ln()
                                - Expr::c(0.5) * z.square(),
                        )
                    }
                    _ => opaque_of(&[x.clone(), mu.clone(), sd.clone()]),
                };
                terms.push(val);
            }
            return Ok(FgTensor::scalar(sum_fg_vals(terms)));
        }
        // Any other kernel call (e.g. mv_normal_lpdf, ode_rk45_*, ode_*.user:*): collect exact
        // slot deps, including variables captured inside `UserOdeDef::rhs`.
        let mut deps = BTreeSet::new();
        for &a in args {
            self.collect_expr_deps_or_all(a, &mut deps);
        }
        let user_ode = numenomics_model::parse_user_ode_kernel(kernel);
        if let Some((_, ode_id)) = user_ode {
            self.collect_user_ode_rhs_deps(ode_id, &mut deps);
        }
        let user_alg = numenomics_model::parse_user_algebra_kernel(kernel);
        if let Some(alg_id) = user_alg {
            self.collect_user_algebra_deps(alg_id, &mut deps);
        }
        if (user_ode.is_some() || numenomics_model::is_ode_kernel(kernel))
            && args.len() >= 3
            && let (Ok(y0_t), Ok(ts_t)) = (self.lower_expr(args[0]), self.lower_expr(args[2]))
            && y0_t.dims.len() == 1
            && ts_t.dims.len() == 1
        {
            let n_times = ts_t.data.len();
            let n_states = y0_t.data.len();
            return Ok(FgTensor::from_vec(
                vec![ts_t.dims[0], y0_t.dims[0]],
                vec![n_times, n_states],
                vec![FgVal::Opaque(deps); n_times * n_states],
            ));
        }
        if user_alg.is_some()
            && !args.is_empty()
            && let Ok(guess_t) = self.lower_expr(args[0])
            && guess_t.dims.len() == 1
        {
            let n_states = guess_t.data.len();
            return Ok(FgTensor::from_vec(
                vec![guess_t.dims[0]],
                vec![n_states],
                vec![FgVal::Opaque(deps); n_states],
            ));
        }
        Ok(FgTensor::scalar(FgVal::Opaque(deps)))
    }

    fn lower_factor(&mut self, f: &Factor) -> Result<(), String> {
        let mut plate_lens = Vec::with_capacity(f.plates.len());
        for &p in &f.plates {
            plate_lens.push(self.dim_sizes[&p]);
        }
        if plate_lens.contains(&0) {
            return Ok(());
        }
        // Recognize plated or vectorized constant-design Gaussian regressions
        // (`observe Y[i] ~ normal(mu[i], sigma)` with shared `sigma` and affine `mu[i]`)
        // and emit a single hoistable `FactorKind::LinearGaussian` instead of `N` scalar
        // `Normal` factors.
        if f.modifier.is_none()
            && let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            && args.len() == 2
        {
            if self.try_lower_linear_gaussian_factor(
                *value,
                args[0],
                args[1],
                &f.plates,
                &plate_lens,
            )? {
                return Ok(());
            }
            if self.try_lower_plated_varying_scale_normal_factor(
                *value,
                args[0],
                args[1],
                &f.plates,
                &plate_lens,
            )? {
                return Ok(());
            }
        }
        let total: usize = if plate_lens.is_empty() {
            1
        } else {
            plate_lens.iter().product()
        };
        let strides = row_major_strides(&plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = f
            .plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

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
                } => self.lower_dist_factor(f.id, *family, *value, args, f.modifier.as_ref())?,
                FactorKind::Potential { expr, .. } => {
                    self.lower_potential_expr(*expr)?;
                }
                FactorKind::LogQuad { .. } | FactorKind::Table { .. } => {
                    return Err("unsupported surviving LogQuad/Table factor".into());
                }
            }
        }

        for (p, prev) in saved {
            if let Some(v) = prev {
                self.plate_indices.insert(p, v);
            } else {
                self.plate_indices.remove(&p);
            }
        }
        Ok(())
    }

    /// Coalesces a plated varying-scale `Normal(y_const, mu_const, sig[t])` factor whose
    /// per-step scale `sig[t]` is a deep shared DAG (e.g. `scan_all` stochastic volatility
    /// `observe y[t] ~ normal(0, exp(0.5 * h[t]))`) into one `FactorKind::Expression` so the
    /// shared recurrence DAG is serialized once (`O(T)` tape nodes) instead of once per step
    /// (`O(T^2)` tape nodes).
    #[allow(clippy::too_many_lines)]
    fn try_lower_plated_varying_scale_normal_factor(
        &mut self,
        value_expr: ExprId,
        mu_expr: ExprId,
        sig_expr: ExprId,
        plates: &[DimId],
        plate_lens: &[usize],
    ) -> Result<bool, String> {
        let total_outer: usize = plate_lens.iter().product();
        if plates.is_empty()
            || total_outer < 16
            || !expr_uses_any_plate(self.density, sig_expr, plates)
        {
            return Ok(false);
        }
        let strides = row_major_strides(plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();
        let restore_plates = |ctx: &mut Self, saved: Vec<(DimId, Option<usize>)>| {
            for (p, prev) in saved {
                if let Some(v) = prev {
                    ctx.plate_indices.insert(p, v);
                } else {
                    ctx.plate_indices.remove(&p);
                }
            }
        };

        // Probe the last plate iteration first: only coalesce when `sig` is actually a deep
        // shared DAG (depth > 16) and `value` / `mu` are finite constants.
        for (ax, &p) in plates.iter().enumerate() {
            self.plate_indices.insert(p, plate_lens[ax] - 1);
        }
        let probe_deep = match (
            self.lower_expr(value_expr),
            self.lower_expr(mu_expr),
            self.lower_expr(sig_expr),
        ) {
            (Ok(vt), Ok(mt), Ok(st))
                if vt.is_scalar()
                    && mt.is_scalar()
                    && st.is_scalar()
                    && vt.data[0].as_const().is_some_and(f64::is_finite)
                    && mt.data[0].as_const().is_some_and(f64::is_finite) =>
            {
                matches!(&st.data[0], FgVal::Pure(se) if {
                    let (sz, deep) = se.bounded_size_and_depth(128, 16);
                    sz > 64 || deep
                })
            }
            _ => false,
        };
        if !probe_deep {
            restore_plates(self, saved);
            return Ok(false);
        }

        let mut terms: Vec<Expr> = Vec::with_capacity(total_outer);
        for flat in 0..total_outer {
            for (ax, &p) in plates.iter().enumerate() {
                let idx = (flat / strides[ax]) % plate_lens[ax];
                self.plate_indices.insert(p, idx);
            }
            let (Ok(vt), Ok(mt), Ok(st)) = (
                self.lower_expr(value_expr),
                self.lower_expr(mu_expr),
                self.lower_expr(sig_expr),
            ) else {
                restore_plates(self, saved);
                return Ok(false);
            };
            if !vt.is_scalar() || !mt.is_scalar() || !st.is_scalar() {
                restore_plates(self, saved);
                return Ok(false);
            }
            let (Some(xv), Some(mv), FgVal::Pure(sig)) = (
                vt.data[0].as_const().filter(|v| v.is_finite()),
                mt.data[0].as_const().filter(|v| v.is_finite()),
                &st.data[0],
            ) else {
                restore_plates(self, saved);
                return Ok(false);
            };
            let diff = xv - mv;
            if !diff.is_finite() {
                restore_plates(self, saved);
                return Ok(false);
            }
            // Compute standardized residual `z = (y - mu) / sigma` BEFORE squaring so extreme
            // matched scales (`y = sigma = 1e-200` or `1e200`) neither underflow nor overflow
            // `diff^2`. Emit `(-0.5 * z) * z` rather than `UnOp::Square` so structural extraction
            // passes (`extract_funnel_edges`, `extract_woodbury_blocks`) skip this constant-outcome
            // varying-scale term in `O(1)` without re-simplifying deep scan DAGs.
            let quad = if diff == 0.0 {
                Expr::c(0.0)
            } else {
                let z = Expr::c(diff) / sig.clone();
                (Expr::c(-0.5) * z.clone()) * z
            };
            let log_sig = if let Expr::Un(UnOp::Exp, inner) = sig {
                (**inner).clone()
            } else {
                sig.clone().ln()
            };
            let term = Expr::c(-numenomics_core::special::HALF_LN_2PI) - log_sig
                + quad
                + sig.clone().apply(UnOp::AssertPosFinite);
            terms.push(term);
        }
        restore_plates(self, saved);

        let sum = sum_pure_exprs(terms);
        let label = self.next_label("normal_scan_expr");
        self.fg
            .add_factor(label, IrFactorKind::Expression, std::slice::from_ref(&sum))
            .map_err(|e| format!("add coalesced Normal scan expression factor: {e}"))?;
        Ok(true)
    }

    /// Recognizes a plated or vectorized `Normal(y | mu, sigma)` factor whose observations
    /// `y` are finite constants, whose `sigma` is a single shared pure expression, and whose
    /// mean `mu` is affine in unconstrained continuous slots (plus an optional row-invariant
    /// scalar offset), emitting one hoistable [`IrFactorKind::LinearGaussian`] factor.
    ///
    /// Returns `Ok(true)` if emitted, `Ok(false)` to fall back losslessly to scalar `Normal`s.
    #[allow(clippy::too_many_lines)]
    fn try_lower_linear_gaussian_factor(
        &mut self,
        value_expr: ExprId,
        mu_expr: ExprId,
        sig_expr: ExprId,
        plates: &[DimId],
        plate_lens: &[usize],
    ) -> Result<bool, String> {
        const MAX_LINEAR_GAUSSIAN_DESIGN_ELEMS: usize = 8_000_000;

        if !plates.is_empty() && expr_uses_any_plate(self.density, sig_expr, plates) {
            return Ok(false);
        }
        let sig_t = self.lower_expr(sig_expr)?;
        if !sig_t.is_scalar() {
            return Ok(false);
        }
        let FgVal::Pure(sig_e) = sig_t.data[0].clone() else {
            return Ok(false);
        };

        let total_outer: usize = if plate_lens.is_empty() {
            1
        } else {
            plate_lens.iter().product()
        };
        let strides = row_major_strides(plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

        let restore_plates = |ctx: &mut Self, saved: Vec<(DimId, Option<usize>)>| {
            for (p, prev) in saved {
                if let Some(v) = prev {
                    ctx.plate_indices.insert(p, v);
                } else {
                    ctx.plate_indices.remove(&p);
                }
            }
        };

        let mut ys: Vec<f64> = Vec::with_capacity(total_outer);
        let mut row_terms: Vec<Vec<(usize, f64)>> = Vec::with_capacity(total_outer);
        let mut all_slots: BTreeSet<usize> = BTreeSet::new();
        let mut expected_residual: Option<Vec<(f64, Expr)>> = None;
        let mut scratch_slots: Vec<(usize, f64)> = Vec::new();
        let mut scratch_residual: Vec<(f64, Expr)> = Vec::new();

        for flat in 0..total_outer {
            for (ax, &p) in plates.iter().enumerate() {
                let idx = (flat / strides[ax]) % plate_lens[ax];
                self.plate_indices.insert(p, idx);
            }
            let val_t = self.lower_expr(value_expr)?;
            if val_t
                .data
                .iter()
                .any(|v| !v.as_const().is_some_and(f64::is_finite))
            {
                restore_plates(self, saved);
                return Ok(false);
            }
            let mu_t = self.lower_expr(mu_expr)?;
            let pair = [val_t, mu_t];
            let (dims, shape) = broadcast_shape(&pair)?;
            let total_inner: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            if total_outer == 1 && total_inner < 2 {
                restore_plates(self, saved);
                return Ok(false);
            }
            for inner_flat in 0..total_inner {
                let y_val = index_broadcast(&pair[0], &dims, &shape, inner_flat)?;
                let Some(yv) = y_val.as_const().filter(|v| v.is_finite()) else {
                    restore_plates(self, saved);
                    return Ok(false);
                };
                let mu_val = index_broadcast(&pair[1], &dims, &shape, inner_flat)?;
                let FgVal::Pure(mu_e) = mu_val else {
                    restore_plates(self, saved);
                    return Ok(false);
                };
                let mut const_acc = 0.0_f64;
                scratch_slots.clear();
                scratch_residual.clear();
                if !decompose_affine_expr(
                    &mu_e,
                    1.0,
                    &mut const_acc,
                    &mut scratch_slots,
                    &mut scratch_residual,
                    512,
                ) || !const_acc.is_finite()
                {
                    restore_plates(self, saved);
                    return Ok(false);
                }
                let adj_y = yv - const_acc;
                if !adj_y.is_finite() {
                    restore_plates(self, saved);
                    return Ok(false);
                }
                // Coalesce duplicate slots in this row.
                scratch_slots.sort_unstable_by_key(|&(s, _)| s);
                let mut coalesced: Vec<(usize, f64)> = Vec::with_capacity(scratch_slots.len());
                for &(s, c) in &scratch_slots {
                    if let Some(last) = coalesced.last_mut()
                        && last.0 == s
                    {
                        last.1 += c;
                    } else {
                        coalesced.push((s, c));
                    }
                }
                coalesced.retain(|&(_, c)| c != 0.0);
                if coalesced.iter().any(|&(_, c)| !c.is_finite()) {
                    restore_plates(self, saved);
                    return Ok(false);
                }
                match &expected_residual {
                    None => expected_residual = Some(scratch_residual.clone()),
                    Some(exp_res) => {
                        if !residual_terms_equal(exp_res, &scratch_residual) {
                            restore_plates(self, saved);
                            return Ok(false);
                        }
                    }
                }
                for &(s, _) in &coalesced {
                    all_slots.insert(s);
                }
                ys.push(adj_y);
                row_terms.push(coalesced);
            }
        }
        restore_plates(self, saved);

        let n = ys.len();
        if n < 2 || all_slots.is_empty() {
            return Ok(false);
        }

        // Promote any non-Gaussian scalar intercept slot (coefficient == 1.0 in every row,
        // e.g. `Intercept ~ student_t(...)` in `pdb_diamonds`) into `OffsetKind::Scalar`
        // provided at least one regression column remains, so both Stage-0/Schur and
        // Woodbury blocks see only the Gaussian regression design columns.
        let mut unit_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for terms in &row_terms {
            for &(s, c) in terms {
                if c.to_bits() == 1.0_f64.to_bits() {
                    *unit_counts.entry(s).or_insert(0) += 1;
                }
            }
        }
        let mut offset_slots: Vec<usize> = all_slots
            .iter()
            .copied()
            .filter(|s| {
                self.non_normal_slots.contains(s) && unit_counts.get(s).copied().unwrap_or(0) == n
            })
            .collect();
        if offset_slots.len() >= all_slots.len() {
            offset_slots.clear();
        }
        let offset_slot_set: BTreeSet<usize> = offset_slots.iter().copied().collect();
        let col_slots: Vec<usize> = all_slots
            .into_iter()
            .filter(|s| !offset_slot_set.contains(s))
            .collect();
        let p = col_slots.len();
        if p == 0 {
            return Ok(false);
        }
        let Some(design_elems) = n.checked_mul(p) else {
            return Ok(false);
        };
        if design_elems > MAX_LINEAR_GAUSSIAN_DESIGN_ELEMS {
            return Ok(false);
        }

        let slot_to_col: BTreeMap<usize, usize> =
            col_slots.iter().enumerate().map(|(j, &s)| (s, j)).collect();
        // Sparsity guard: avoid densifying sparse crossed-effects or group-indexed indicator
        // designs (e.g. `200 x 100` with 2 nonzeros/row) into dense `LinearGaussian` matrices,
        // which would obscure diagonal/block-arrowhead Schur structure and slow compilation.
        let mut nnz = 0usize;
        let mut max_row_nnz = 0usize;
        for terms in &row_terms {
            let row_nnz = terms
                .iter()
                .filter(|&&(s, _)| slot_to_col.contains_key(&s))
                .count();
            nnz += row_nnz;
            max_row_nnz = max_row_nnz.max(row_nnz);
        }
        if (p >= 2 && max_row_nnz <= 1) || nnz.saturating_mul(4) < design_elems {
            return Ok(false);
        }

        let mut design = vec![0.0_f64; design_elems];
        for (r, terms) in row_terms.iter().enumerate() {
            let row = &mut design[r * p..(r + 1) * p];
            for &(s, c) in terms {
                if let Some(&j) = slot_to_col.get(&s) {
                    row[j] += c;
                }
            }
        }

        let mut offset_expr_terms: Vec<Expr> = Vec::new();
        for s in offset_slots {
            offset_expr_terms.push(Expr::slot(s));
        }
        if let Some(res) = expected_residual {
            for (scale, e) in res {
                if scale.to_bits() == 1.0_f64.to_bits() {
                    offset_expr_terms.push(e);
                } else if scale.to_bits() == (-1.0_f64).to_bits() {
                    offset_expr_terms.push(-e);
                } else if scale != 0.0 {
                    offset_expr_terms.push(Expr::c(scale) * e);
                }
            }
        }

        let mut args: Vec<Expr> = col_slots.into_iter().map(Expr::slot).collect();
        let offset = if offset_expr_terms.is_empty() {
            OffsetKind::None
        } else {
            args.push(sum_pure_exprs(offset_expr_terms));
            OffsetKind::Scalar
        };
        args.push(sig_e);

        let spec = LinearGaussianSpec {
            y: ys,
            design,
            n,
            p,
            offset,
            noise: NoiseKind::SharedSigma,
            hoisted: None,
        };
        let label = self.next_label("linear_gaussian");
        self.fg
            .add_factor(label, IrFactorKind::LinearGaussian(Box::new(spec)), &args)
            .map_err(|e| format!("add LinearGaussian factor: {e}"))?;
        Ok(true)
    }

    /// Recursively splits additive `Potential` expressions so every `normal_lpdf(x, mu, sig)`
    /// term (including those inside static `select(is_obs[i] == 1, normal_lpdf(...), 0.0)`)
    /// becomes a native [`IrFactorKind::Normal`] factor and every dynamic `select` potential
    /// (including constant-weighted terms like `y[n] * lp_pos + (1.0 - y[n]) * lp_neg`) becomes
    /// [`IrFactorKind::SelectExpression`] or short-circuiting [`IrFactorKind::CondBranchExpression`].
    fn lower_potential_expr(&mut self, expr: ExprId) -> Result<(), String> {
        self.lower_potential_expr_scaled(expr, 1.0)
    }

    #[allow(clippy::too_many_lines)]
    fn lower_potential_expr_scaled(&mut self, expr: ExprId, scale: f64) -> Result<(), String> {
        let Some(node) = self.density.exprs.get(expr) else {
            return Err(format!("missing ExprId {expr:?}"));
        };
        let is_unit_scale = scale.to_bits() == 1.0_f64.to_bits();
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                self.lower_potential_expr_scaled(args[0], scale)?;
                self.lower_potential_expr_scaled(args[1], scale)?;
                return Ok(());
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                self.lower_potential_expr_scaled(args[0], scale)?;
                self.lower_potential_expr_scaled(args[1], -scale)?;
                return Ok(());
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => {
                self.lower_potential_expr_scaled(args[0], -scale)?;
                return Ok(());
            }
            ExprKind::Map {
                op: MapOp::Mul,
                args,
            } if args.len() == 2 => {
                if let Some(c) = self.try_eval_const_scalar(args[0])
                    && (scale * c).is_finite()
                {
                    return self.lower_potential_expr_scaled(args[1], scale * c);
                }
                if let Some(c) = self.try_eval_const_scalar(args[1])
                    && (scale * c).is_finite()
                {
                    return self.lower_potential_expr_scaled(args[0], scale * c);
                }
            }
            ExprKind::Map {
                op: MapOp::Select,
                args,
            } if args.len() == 3 => {
                if let Ok(cond_t) = self.lower_expr(args[0])
                    && cond_t.is_scalar()
                    && let Some(cv) = cond_t.data[0].as_const()
                {
                    let branch = if cv == 0.0 { args[2] } else { args[1] };
                    return self.lower_potential_expr_scaled(branch, scale);
                }
                if is_unit_scale
                    && self.try_lower_dynamic_select_potential(args[0], args[1], args[2])?
                {
                    return Ok(());
                }
                if self.try_lower_cond_branch_potential(args[0], args[1], args[2], scale)? {
                    return Ok(());
                }
            }
            ExprKind::Call { kernel, args }
                if is_unit_scale && kernel.0 == PARTIAL_CENTER_PRIOR_KERNEL && args.len() >= 3 =>
            {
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
                for g in 0..g_len {
                    let s_g = fg_bcast_elem(&scale_t, g)?;
                    let z_g = &z_t.data[g];
                    let alpha_g = if alphas.len() == 1 {
                        alphas[0]
                    } else {
                        alphas[g]
                    };
                    let one_m_a = 1.0 - alpha_g;
                    if let (FgVal::Pure(ze), FgVal::Pure(se)) = (z_g, s_g) {
                        #[allow(clippy::float_cmp)]
                        let sd = if one_m_a == 0.0 {
                            Expr::c(1.0)
                        } else if one_m_a == 1.0 {
                            se.clone()
                        } else {
                            (Expr::c(one_m_a) * se.clone().ln()).exp()
                        };
                        let label = self.next_label("partial_center_prior");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::Normal,
                                &[ze.clone(), Expr::c(0.0), sd],
                            )
                            .map_err(|e| format!("add partial_center Normal factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        z_g.collect_slots(&mut deps);
                        s_g.collect_slots(&mut deps);
                        self.emit_opaque_deps(PARTIAL_CENTER_PRIOR_KERNEL, &deps)?;
                    }
                }
                return Ok(());
            }
            ExprKind::Call { kernel, args }
                if is_unit_scale
                    && kernel.0 == HELMERT_ZERO_MEAN_PRIOR_KERNEL
                    && (args.len() == 2 || args.len() == 3) =>
            {
                let sigma_t = self.lower_expr(args[1])?;
                let sigma_val = sigma_t.as_scalar()?;
                let non_centered_zs = if args.len() == 3 {
                    let flag = self
                        .lower_expr(args[2])?
                        .as_scalar()?
                        .as_const()
                        .ok_or_else(|| {
                            format!("`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` 3rd arg must be const")
                        })?;
                    flag != 0.0
                } else {
                    false
                };
                if let Some(ExprKind::Atom {
                    atom: Atom::Ref(u_zs_var),
                    dims,
                }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                    && dims.is_empty()
                    && let Some(&(u_base, z_u_len)) =
                        self.zero_sum_unconstrained_slots.get(u_zs_var)
                {
                    if let FgVal::Pure(se) = sigma_val {
                        if non_centered_zs {
                            if let Some(c) = se.as_const() {
                                if !(c > 0.0 && c.is_finite()) {
                                    return Err(format!(
                                        "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` requires sigma > 0"
                                    ));
                                }
                            } else {
                                let guard_label = self.next_label("helmert_zero_mean_sigma_pos");
                                self.fg
                                    .add_factor(
                                        guard_label,
                                        IrFactorKind::Expression,
                                        &[se.clone().apply(UnOp::AssertPosFinite)],
                                    )
                                    .map_err(|e| {
                                        format!("add helmert_zero_mean sigma guard: {e}")
                                    })?;
                            }
                            for j in 0..z_u_len {
                                let label = self.next_label("helmert_zero_mean_prior");
                                self.fg
                                    .add_factor(
                                        label,
                                        IrFactorKind::StdNormal,
                                        &[Expr::slot(u_base + j)],
                                    )
                                    .map_err(|e| {
                                        format!("add helmert_zero_mean StdNormal factor: {e}")
                                    })?;
                            }
                            return Ok(());
                        }
                        if z_u_len == 0 {
                            if se.as_const().is_none() {
                                let guard_label = self.next_label("helmert_zero_mean_sigma_pos");
                                self.fg
                                    .add_factor(
                                        guard_label,
                                        IrFactorKind::Expression,
                                        &[se.clone().apply(UnOp::AssertPosFinite)],
                                    )
                                    .map_err(|e| {
                                        format!("add helmert_zero_mean sigma guard: {e}")
                                    })?;
                            }
                            return Ok(());
                        }
                        for j in 0..z_u_len {
                            let label = self.next_label("helmert_zero_mean_prior");
                            self.fg
                                .add_factor(
                                    label,
                                    IrFactorKind::Normal,
                                    &[Expr::slot(u_base + j), Expr::c(0.0), se.clone()],
                                )
                                .map_err(|e| format!("add helmert_zero_mean Normal factor: {e}"))?;
                        }
                        return Ok(());
                    }
                    let mut deps = BTreeSet::new();
                    for j in 0..z_u_len {
                        deps.insert(u_base + j);
                    }
                    sigma_val.collect_slots(&mut deps);
                    self.emit_opaque_deps(HELMERT_ZERO_MEAN_PRIOR_KERNEL, &deps)?;
                    return Ok(());
                }
            }
            ExprKind::Call { kernel, args }
                if is_unit_scale
                    && matches!(
                        DensityKernel::from_name(kernel.0.as_str()),
                        Some(DensityKernel::NormalLpdf)
                    )
                    && args.len() == 3 =>
            {
                let x_t = self.lower_expr(args[0])?;
                let mu_t = self.lower_expr(args[1])?;
                let sd_t = self.lower_expr(args[2])?;
                let n = x_t.data.len().max(mu_t.data.len()).max(sd_t.data.len());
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
                    if let (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) = (x, mu, sd) {
                        let label = self.next_label("normal");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::Normal,
                                &[xe.clone(), me.clone(), se.clone()],
                            )
                            .map_err(|e| format!("add Normal factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        x.collect_slots(&mut deps);
                        mu.collect_slots(&mut deps);
                        sd.collect_slots(&mut deps);
                        self.emit_opaque_deps("normal_lpdf", &deps)?;
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        let t = self.lower_expr(expr)?;
        for v in &t.data {
            if is_unit_scale {
                self.emit_expr_factor("potential", v)?;
            } else {
                // Preserve `FgVal::Opaque` unchanged (never drop opaque factors even at scale 0)
                // and preserve IEEE `0.0 * (non-finite) = NaN` via `assert_finite_expr`.
                let scaled = fg_un(v.clone(), |e| {
                    if scale == 0.0 {
                        assert_finite_expr(e)
                    } else {
                        Expr::c(scale) * e
                    }
                });
                self.emit_expr_factor("potential", &scaled)?;
            }
        }
        Ok(())
    }

    /// Read-only fast evaluator for static/data scalar constant expressions (e.g. `y[n]`,
    /// `1.0 - y[n]`, constant weights) used to split weighted `potential` terms without
    /// eagerly lowering dynamic branches.
    fn try_eval_const_scalar(&self, expr: ExprId) -> Option<f64> {
        let node = self.density.exprs.get(expr)?;
        match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(lit) => {
                    let v = lit_to_f64(lit);
                    v.is_finite().then_some(v)
                }
                Atom::PlateIndex(d) =>
                {
                    #[allow(clippy::cast_precision_loss)]
                    self.plate_indices.get(d).map(|&idx| idx as f64)
                }
                Atom::Ref(vid) => {
                    let t = self.vars.get(vid)?;
                    if t.is_scalar() {
                        t.data[0].as_const().filter(|v| v.is_finite())
                    } else {
                        None
                    }
                }
                Atom::Fill { .. } => None,
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let src_vid = expr_ref_var(self.density, *source)?;
                let src = self.vars.get(&src_vid)?;
                let idx_val = self.try_eval_const_scalar(*index)?;
                let idx_t = FgTensor::scalar(FgVal::Pure(Expr::c(idx_val)));
                let gathered = gather_tensor(src, *dim, *axis, &idx_t).ok()?;
                if gathered.is_scalar() {
                    gathered.data[0].as_const().filter(|v| v.is_finite())
                } else {
                    None
                }
            }
            ExprKind::Map { op, args } => match (op, args.as_slice()) {
                (MapOp::Neg, [a]) => Some(-self.try_eval_const_scalar(*a)?),
                (MapOp::Add, [a, b]) => {
                    let v = self.try_eval_const_scalar(*a)? + self.try_eval_const_scalar(*b)?;
                    v.is_finite().then_some(v)
                }
                (MapOp::Sub, [a, b]) => {
                    let v = self.try_eval_const_scalar(*a)? - self.try_eval_const_scalar(*b)?;
                    v.is_finite().then_some(v)
                }
                (MapOp::Mul, [a, b]) => {
                    let v = self.try_eval_const_scalar(*a)? * self.try_eval_const_scalar(*b)?;
                    v.is_finite().then_some(v)
                }
                (MapOp::Div, [a, b]) => {
                    let bv = self.try_eval_const_scalar(*b)?;
                    if bv == 0.0 {
                        return None;
                    }
                    let v = self.try_eval_const_scalar(*a)? / bv;
                    v.is_finite().then_some(v)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Lowers a dynamic `scale * select(cmp(lhs, rhs), then_expr, else_expr)` potential into a
    /// short-circuiting [`IrFactorKind::CondBranchExpression`] when both branches lower cleanly
    /// over captured pure outer expressions, failing closed (`Ok(false)`) to `OpaqueLeaf` on any
    /// unsupported or opaque construct.
    #[allow(clippy::too_many_lines)]
    fn try_lower_cond_branch_potential(
        &mut self,
        cond_id: ExprId,
        then_id: ExprId,
        else_id: ExprId,
        scale: f64,
    ) -> Result<bool, String> {
        if !scale.is_finite() {
            return Ok(false);
        }
        let Some((cmp, lhs_id, rhs_id)) = self.extract_direct_cmp(cond_id) else {
            return Ok(false);
        };
        let Ok(lhs_t) = self.lower_expr(lhs_id) else {
            return Ok(false);
        };
        let Ok(rhs_t) = self.lower_expr(rhs_id) else {
            return Ok(false);
        };
        if !lhs_t.is_scalar() || !rhs_t.is_scalar() {
            return Ok(false);
        }
        let (FgVal::Pure(lhs_e), FgVal::Pure(rhs_e)) = (&lhs_t.data[0], &rhs_t.data[0]) else {
            return Ok(false);
        };
        if lhs_e.as_const().is_some() && rhs_e.as_const().is_some() {
            return Ok(false);
        }

        let mut captures: Vec<Expr> = Vec::new();
        let mut expr_caps: BTreeMap<ExprId, usize> = BTreeMap::new();
        let mut var_caps: BTreeMap<VarId, usize> = BTreeMap::new();
        if lhs_e.as_const().is_none() {
            let slot = captures.len();
            captures.push(lhs_e.clone());
            expr_caps.insert(lhs_id, slot);
        }
        if rhs_e.as_const().is_none() && !expr_caps.contains_key(&rhs_id) {
            let slot = captures.len();
            captures.push(rhs_e.clone());
            expr_caps.insert(rhs_id, slot);
        }

        // Track any statically proven finite lower bound `Slot(s) >= lb` on the active arm so
        // `log(normal_cdf(Slot(s)))` with `lb >= -37.0` (`normal_cdf(-37) ≈ 5.7e-300 > 0`) lowers
        // directly to `NormalLcdf(Slot(s))` without redundant `exp` + `AssertPosFinite`.
        let then_known_lb: Option<(usize, f64)> = match cmp {
            BranchCmp::Ge | BranchCmp::Gt => expr_caps
                .get(&lhs_id)
                .copied()
                .zip(rhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Le | BranchCmp::Lt => expr_caps
                .get(&rhs_id)
                .copied()
                .zip(lhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Eq | BranchCmp::Ne => None,
        };
        let else_known_lb: Option<(usize, f64)> = match cmp {
            BranchCmp::Lt | BranchCmp::Le => expr_caps
                .get(&lhs_id)
                .copied()
                .zip(rhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Gt | BranchCmp::Ge => expr_caps
                .get(&rhs_id)
                .copied()
                .zip(lhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Eq | BranchCmp::Ne => None,
        };

        let mut then_memo = BTreeMap::new();
        let Some(mut then_expr) = self.lower_cond_branch_arm(
            then_id,
            then_known_lb,
            &mut captures,
            &mut expr_caps,
            &mut var_caps,
            &mut then_memo,
        ) else {
            return Ok(false);
        };
        let mut else_memo = BTreeMap::new();
        let Some(mut else_expr) = self.lower_cond_branch_arm(
            else_id,
            else_known_lb,
            &mut captures,
            &mut expr_caps,
            &mut var_caps,
            &mut else_memo,
        ) else {
            return Ok(false);
        };

        // When `scale == 0.0` and an arm is provably bounded & finite on every finite input
        // satisfying its guard (`NormalLcdf(Slot(s))` with `Slot(s) >= -37.0` lies in
        // `[-690, 0]`), `0.0 * arm == 0.0` is an exact IEEE-754 identity, while the opposite arm
        // stays intact to preserve overflow/domain rejection on extreme inputs.
        if scale == 0.0 {
            if let Some((ks, lb)) = then_known_lb
                && lb >= -37.0
                && matches!(&then_expr, Expr::Un(UnOp::NormalLcdf, inner) if **inner == Expr::Slot(ks))
            {
                then_expr = Expr::c(0.0);
            }
            if let Some((ks, lb)) = else_known_lb
                && lb >= -37.0
                && matches!(&else_expr, Expr::Un(UnOp::NormalLcdf, inner) if **inner == Expr::Slot(ks))
            {
                else_expr = Expr::c(0.0);
            }
        }

        let mut then_tape = LocalTape::new();
        let then_root = then_tape.push_expr(&then_expr);
        let mut else_tape = LocalTape::new();
        let else_root = else_tape.push_expr(&else_expr);

        let guard_cmp_val = |e: Expr| -> Expr {
            if let Some(c) = e.as_const() {
                if c.is_finite() { e } else { Expr::c(f64::NAN) }
            } else {
                assert_finite_expr(e.clone()) + e
            }
        };

        let mut factor_args = Vec::with_capacity(2 + captures.len());
        factor_args.push(guard_cmp_val(lhs_e.clone()));
        factor_args.push(guard_cmp_val(rhs_e.clone()));
        factor_args.extend(captures.iter().cloned());

        let spec = CondBranchFactorSpec {
            cmp,
            scale,
            n_captured: captures.len(),
            then_tape,
            then_root,
            else_tape,
            else_root,
        };
        let label = self.next_label("cond_branch_potential");
        self.fg
            .add_factor(
                label,
                IrFactorKind::CondBranchExpression(Box::new(spec)),
                &factor_args,
            )
            .map_err(|e| format!("add CondBranchExpression factor: {e}"))?;
        Ok(true)
    }

    /// Lowers one arm of a short-circuiting [`IrFactorKind::CondBranchExpression`] into a scalar
    /// [`Expr`] over capture slots `0..captures.len()`, capturing outer pure values on demand so
    /// plated branch bodies share identical templates across all lanes.
    #[allow(clippy::too_many_lines)]
    fn lower_cond_branch_arm(
        &mut self,
        id: ExprId,
        known_lb: Option<(usize, f64)>,
        captures: &mut Vec<Expr>,
        expr_caps: &mut BTreeMap<ExprId, usize>,
        var_caps: &mut BTreeMap<VarId, usize>,
        memo: &mut BTreeMap<ExprId, Expr>,
    ) -> Option<Expr> {
        if let Some(cached) = memo.get(&id) {
            return Some(cached.clone());
        }
        if let Some(&cap_slot) = expr_caps.get(&id) {
            let e = Expr::slot(cap_slot);
            memo.insert(id, e.clone());
            return Some(e);
        }
        let node = self.density.exprs.get(id)?.clone();
        let out = match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(lit) => Expr::c(lit_to_f64(lit)),
                Atom::PlateIndex(d) =>
                {
                    #[allow(clippy::cast_precision_loss)]
                    Expr::c(*self.plate_indices.get(d)? as f64)
                }
                Atom::Ref(vid) => {
                    let t = self.vars.get(vid)?;
                    if !t.is_scalar() {
                        return None;
                    }
                    let FgVal::Pure(e) = &t.data[0] else {
                        return None;
                    };
                    if e.as_const().is_some() {
                        e.clone()
                    } else if let Some(&slot) = var_caps.get(vid) {
                        Expr::slot(slot)
                    } else {
                        let slot = captures.len();
                        captures.push(e.clone());
                        var_caps.insert(*vid, slot);
                        Expr::slot(slot)
                    }
                }
                Atom::Fill { .. } => return None,
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let gathered = self.lower_gather(*source, *dim, *axis, *index).ok()?;
                if !gathered.is_scalar() {
                    return None;
                }
                let FgVal::Pure(e) = &gathered.data[0] else {
                    return None;
                };
                // Always capture gathered values (including per-row data constants) so all plate
                // iterations emit an identical branch template and fuse into one `CondBranchBatch`.
                let slot = captures.len();
                captures.push(e.clone());
                expr_caps.insert(id, slot);
                Expr::slot(slot)
            }
            ExprKind::Map { op, args } => {
                if *op == MapOp::Log
                    && args.len() == 1
                    && let Some(ExprKind::Map {
                        op: MapOp::NormalCdf,
                        args: inner_args,
                    }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                    && inner_args.len() == 1
                {
                    let x = self.lower_cond_branch_arm(
                        inner_args[0],
                        known_lb,
                        captures,
                        expr_caps,
                        var_caps,
                        memo,
                    )?;
                    let proven_normal =
                        known_lb.is_some_and(|(ks, lb)| lb >= -37.0 && x == Expr::Slot(ks));
                    let e = log_normal_cdf_expr(x.normal_lcdf(), proven_normal);
                    memo.insert(id, e.clone());
                    return Some(e);
                }
                if *op == MapOp::Select && args.len() == 3 {
                    if let Ok(cond_t) = self.lower_expr(args[0])
                        && cond_t.is_scalar()
                        && let Some(cv) = cond_t.data[0].as_const()
                    {
                        let chosen = if cv == 0.0 { args[2] } else { args[1] };
                        let e = self.lower_cond_branch_arm(
                            chosen, known_lb, captures, expr_caps, var_caps, memo,
                        )?;
                        memo.insert(id, e.clone());
                        return Some(e);
                    }
                    if let Some(ExprKind::Map {
                        op: cmp_op,
                        args: cmp_args,
                    }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                        && cmp_args.len() == 2
                    {
                        let lhs = self.lower_cond_branch_arm(
                            cmp_args[0],
                            known_lb,
                            captures,
                            expr_caps,
                            var_caps,
                            memo,
                        )?;
                        let rhs = self.lower_cond_branch_arm(
                            cmp_args[1],
                            known_lb,
                            captures,
                            expr_caps,
                            var_caps,
                            memo,
                        )?;
                        let te = self.lower_cond_branch_arm(
                            args[1], known_lb, captures, expr_caps, var_caps, memo,
                        )?;
                        let ee = self.lower_cond_branch_arm(
                            args[2], known_lb, captures, expr_caps, var_caps, memo,
                        )?;
                        let minmax = match_select_minmax(*cmp_op, &lhs, &rhs, &te, &ee)?;
                        memo.insert(id, minmax.clone());
                        return Some(minmax);
                    }
                    return None;
                }
                if *op == MapOp::LogAddExp {
                    self.has_log_sum_exp = true;
                }
                let mut elems = Vec::with_capacity(args.len());
                for &a in args {
                    elems.push(
                        self.lower_cond_branch_arm(
                            a, known_lb, captures, expr_caps, var_caps, memo,
                        )?,
                    );
                }
                match op {
                    MapOp::Neg => -elems[0].clone(),
                    MapOp::Exp => elems[0].clone().exp(),
                    MapOp::Log => {
                        let x = elems[0].clone();
                        if let Expr::Un(UnOp::Exp, inner) = &x
                            && matches!(inner.as_ref(), Expr::Un(UnOp::NormalLcdf, _))
                        {
                            log_normal_cdf_expr((**inner).clone(), false)
                        } else if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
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
                            assert_finite_expr(x.clone()) + x
                        };
                        Expr::c(2.0) * (Expr::c(2.0) * x_fin).sigmoid() - Expr::c(1.0)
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
                            let q = x.clone().recip();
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
                    MapOp::PhiApprox => {
                        let x = elems[0].clone();
                        (Expr::c(0.07056) * x.clone().powi(3) + Expr::c(1.5976) * x).sigmoid()
                    }
                    MapOp::CloglogInv => -(-elems[0].clone().exp()).apply(UnOp::Expm1),
                    MapOp::Add => elems[0].clone() + elems[1].clone(),
                    MapOp::Sub => elems[0].clone() - elems[1].clone(),
                    MapOp::Mul => {
                        let (a, b) = (elems[0].clone(), elems[1].clone());
                        if expr_eq_bounded(&a, &b, 64) {
                            a.square()
                        } else {
                            a * b
                        }
                    }
                    MapOp::Div => {
                        let (a, b) = (elems[0].clone(), elems[1].clone());
                        if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
                            let q = ca / cb;
                            if ca.is_finite() && cb != 0.0 && cb.is_finite() && q.is_finite() {
                                Expr::c(q)
                            } else {
                                Expr::c(f64::NAN)
                            }
                        } else {
                            let q = a / b.clone();
                            let guard = if b.as_const().is_some_and(|c| c != 0.0 && c.is_finite()) {
                                assert_finite_expr(q.clone())
                            } else {
                                b.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone())
                            };
                            guard + q
                        }
                    }
                    MapOp::Pow => {
                        let (a, b) = (elems[0].clone(), elems[1].clone());
                        if let (Some(av), Some(bv)) = (a.as_const(), b.as_const()) {
                            Expr::c(av.powf(bv))
                        } else if let Some(p) = b.as_const() {
                            let r = p.round();
                            if p.is_finite() && (r - p).abs() == 0.0 && r.abs() <= 16.0 {
                                #[allow(clippy::cast_possible_truncation)]
                                a.powi(r as i32)
                            } else if (p - 0.5).abs() == 0.0 {
                                a.sqrt()
                            } else {
                                (b * a.ln()).exp()
                            }
                        } else {
                            (b * a.ln()).exp()
                        }
                    }
                    MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                    MapOp::LogDiffExp => elems[0].clone().log_diff_exp(elems[1].clone()),
                    MapOp::BesselIve => {
                        let cv = elems[0].as_const()?;
                        if !cv.is_finite() || cv.fract() != 0.0 || cv.abs() > 10_000.0 {
                            return None;
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let n = cv as i32;
                        elems[1].clone().apply(UnOp::BesselIve(n))
                    }
                    _ => return None,
                }
            }
            ExprKind::Reduce { .. }
            | ExprKind::Contract { .. }
            | ExprKind::Scan { .. }
            | ExprKind::Call { .. }
            | ExprKind::LinOp(_) => return None,
        };
        memo.insert(id, out.clone());
        Some(out)
    }

    /// Lowers a dynamic `select(cmp(lhs, rhs), then_expr, else_expr)` potential into
    /// [`IrFactorKind::SelectExpression`] when both branches are structurally non-faulting
    /// total expressions (failing closed to `Ok(false)` -> `Opaque` whenever non-faulting
    /// cannot be proven).
    fn try_lower_dynamic_select_potential(
        &mut self,
        cond_id: ExprId,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<bool, String> {
        let Some((cmp, lhs_id, rhs_id)) = self.extract_direct_cmp(cond_id) else {
            return Ok(false);
        };
        if !self.fg_expr_is_total_safe(then_id, lhs_id, rhs_id)
            || !self.fg_expr_is_total_safe(else_id, lhs_id, rhs_id)
        {
            return Ok(false);
        }
        let Ok(lhs_t) = self.lower_expr(lhs_id) else {
            return Ok(false);
        };
        let Ok(rhs_t) = self.lower_expr(rhs_id) else {
            return Ok(false);
        };
        if lhs_t.data.iter().all(|e| e.as_const().is_some())
            && rhs_t.data.iter().all(|e| e.as_const().is_some())
        {
            return Ok(false);
        }
        let Ok(then_t) = self.lower_expr(then_id) else {
            return Ok(false);
        };
        let Ok(else_t) = self.lower_expr(else_id) else {
            return Ok(false);
        };
        if !lhs_t
            .data
            .iter()
            .chain(&rhs_t.data)
            .chain(&then_t.data)
            .chain(&else_t.data)
            .all(|v| matches!(v, FgVal::Pure(_)))
        {
            return Ok(false);
        }
        let (out_dims, out_shape) = broadcast_dims_nary(&[
            (&lhs_t.dims, &lhs_t.shape),
            (&rhs_t.dims, &rhs_t.shape),
            (&then_t.dims, &then_t.shape),
            (&else_t.dims, &else_t.shape),
        ])?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let guard_cmp_val = |e: Expr| -> Expr {
            if let Some(c) = e.as_const() {
                if c.is_finite() { e } else { Expr::c(f64::NAN) }
            } else {
                assert_finite_expr(e.clone()) + e
            }
        };
        for flat in 0..total {
            let (FgVal::Pure(le), FgVal::Pure(re), FgVal::Pure(te), FgVal::Pure(ee)) = (
                index_broadcast(&lhs_t, &out_dims, &out_shape, flat)?,
                index_broadcast(&rhs_t, &out_dims, &out_shape, flat)?,
                index_broadcast(&then_t, &out_dims, &out_shape, flat)?,
                index_broadcast(&else_t, &out_dims, &out_shape, flat)?,
            ) else {
                unreachable!("verified pure above");
            };
            let label = self.next_label("select_potential");
            self.fg
                .add_factor(
                    label,
                    IrFactorKind::SelectExpression { cmp },
                    &[guard_cmp_val(le), guard_cmp_val(re), te, ee],
                )
                .map_err(|e| format!("add SelectExpression factor: {e}"))?;
        }
        Ok(true)
    }

    fn extract_direct_cmp(&self, expr_id: ExprId) -> Option<(BranchCmp, ExprId, ExprId)> {
        let map_cmp = |op: MapOp| -> Option<BranchCmp> {
            match op {
                MapOp::Lt => Some(BranchCmp::Lt),
                MapOp::Le => Some(BranchCmp::Le),
                MapOp::Gt => Some(BranchCmp::Gt),
                MapOp::Ge => Some(BranchCmp::Ge),
                MapOp::Eq => Some(BranchCmp::Eq),
                MapOp::Ne => Some(BranchCmp::Ne),
                _ => None,
            }
        };
        let invert = |c: BranchCmp| -> BranchCmp {
            match c {
                BranchCmp::Lt => BranchCmp::Ge,
                BranchCmp::Le => BranchCmp::Gt,
                BranchCmp::Gt => BranchCmp::Le,
                BranchCmp::Ge => BranchCmp::Lt,
                BranchCmp::Eq => BranchCmp::Ne,
                BranchCmp::Ne => BranchCmp::Eq,
            }
        };
        let node = self.density.exprs.get(expr_id)?;
        match &node.kind {
            ExprKind::Map { op, args } if args.len() == 2 => {
                Some((map_cmp(*op)?, args[0], args[1]))
            }
            ExprKind::Map {
                op: MapOp::Not,
                args,
            } if args.len() == 1 => {
                let ExprKind::Map {
                    op: inner_op,
                    args: inner_args,
                } = &self.density.exprs.get(args[0])?.kind
                else {
                    return None;
                };
                if inner_args.len() != 2 {
                    return None;
                }
                Some((invert(map_cmp(*inner_op)?), inner_args[0], inner_args[1]))
            }
            _ => None,
        }
    }

    /// Returns `true` iff `root` only uses strictly non-faulting total operations (plus
    /// already-evaluated comparison operands `lhs_id`/`rhs_id`), finite atoms, and
    /// statically indexed gathers so eager evaluation in `FactorKind::SelectExpression`
    /// cannot domain-fault or inject `NaN`.
    fn fg_expr_is_total_safe(&self, root: ExprId, lhs_id: ExprId, rhs_id: ExprId) -> bool {
        let mut seen = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) || id == lhs_id || id == rhs_id {
                continue;
            }
            let Some(node) = self.density.exprs.get(id) else {
                return false;
            };
            match &node.kind {
                ExprKind::Atom { atom, .. } => match atom {
                    Atom::Const(lit) | Atom::Fill { value: lit } => {
                        if !lit_to_f64(lit).is_finite() {
                            return false;
                        }
                    }
                    Atom::PlateIndex(d) => {
                        if !self.plate_indices.contains_key(d) {
                            return false;
                        }
                    }
                    Atom::Ref(vid) => {
                        let Some(t) = self.vars.get(vid) else {
                            return false;
                        };
                        if !t.data.iter().all(|v| match v {
                            FgVal::Pure(e) => e.as_const().is_none_or(f64::is_finite),
                            FgVal::Opaque(_) => false,
                        }) {
                            return false;
                        }
                    }
                },
                ExprKind::Gather { source, index, .. } => {
                    let Some(ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        ..
                    }) = self.density.exprs.get(*source).map(|n| &n.kind)
                    else {
                        return false;
                    };
                    if !self.vars.contains_key(vid) {
                        return false;
                    }
                    // Allow plate-index or constant-data gathers only.
                    let Some(idx_node) = self.density.exprs.get(*index) else {
                        return false;
                    };
                    match &idx_node.kind {
                        ExprKind::Atom {
                            atom: Atom::PlateIndex(d),
                            ..
                        } if self.plate_indices.contains_key(d) => {}
                        ExprKind::Atom {
                            atom: Atom::Const(_),
                            ..
                        } => {}
                        _ => return false,
                    }
                }
                ExprKind::Map { op, args } => {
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
                ExprKind::Reduce { .. }
                | ExprKind::Contract { .. }
                | ExprKind::LinOp(_)
                | ExprKind::Scan { .. }
                | ExprKind::Call { .. } => return false,
            }
        }
        true
    }

    #[allow(clippy::too_many_lines)]
    fn lower_dist_factor(
        &mut self,
        factor_id: FactorId,
        family: DistFamily,
        value_expr: ExprId,
        arg_exprs: &[ExprId],
        modifier: Option<&DistModifier>,
    ) -> Result<(), String> {
        if let Some(is_missing) = modifier.and_then(DistModifier::missing_indicator) {
            let m = self.lower_expr(is_missing)?;
            if m.is_scalar()
                && let Some(mv) = m.data[0].as_const()
                && mv != 0.0
            {
                return Ok(());
            }
        }
        let val_t = self.lower_expr(value_expr)?;
        let mut args_t = Vec::with_capacity(arg_exprs.len());
        for &a in arg_exprs {
            args_t.push(self.lower_expr(a)?);
        }

        if modifier.is_some() {
            let mut deps = BTreeSet::new();
            for v in &val_t.data {
                v.collect_slots(&mut deps);
            }
            for t in &args_t {
                for v in &t.data {
                    v.collect_slots(&mut deps);
                }
            }
            if let Some(m) = modifier {
                for e in modifier_exprs(m) {
                    self.collect_expr_deps_or_all(e, &mut deps);
                }
            }
            return self.emit_opaque_deps(family.as_str(), &deps);
        }

        match family {
            DistFamily::Normal if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let label = self.next_label("normal");
                            self.fg
                                .add_factor(label, IrFactorKind::Normal, &[xe, me, se])
                                .map_err(|e| format!("add Normal factor: {e}"))?;
                        }
                        (x, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("normal", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::BernoulliLogit if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let eta = index_broadcast(&all[1], &dims, &shape, flat)?;
                    if let (Some(yv), FgVal::Pure(ee)) = (y.as_const(), &eta) {
                        let yi = (yv - 1.0).abs() == 0.0;
                        let label = self.next_label("bern_logit");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::BernoulliLogit { y: yi },
                                std::slice::from_ref(ee),
                            )
                            .map_err(|e| format!("add BernoulliLogit factor: {e}"))?;
                    } else {
                        let lp = fg_bin(
                            fg_bin(y, eta.clone(), |a, b| a * b),
                            fg_un(eta, Expr::softplus),
                            |a, b| a - b,
                        );
                        self.emit_expr_factor("bern_logit", &lp)?;
                    }
                }
                Ok(())
            }
            DistFamily::HalfNormal if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let lp = fg_bin(x, sig, |xe, se| {
                        let z = xe / se.clone();
                        Expr::c(LN_2 - numenomics_core::special::HALF_LN_2PI)
                            - se.ln()
                            - Expr::c(0.5) * z.square()
                    });
                    self.emit_expr_factor("half_normal", &lp)?;
                }
                Ok(())
            }
            DistFamily::Exponential if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let rate = index_broadcast(&all[1], &dims, &shape, flat)?;
                    match (x, rate) {
                        (FgVal::Pure(xe), FgVal::Pure(re)) => {
                            let label = self.next_label("exp");
                            self.fg
                                .add_factor(label, IrFactorKind::Exponential, &[xe, re])
                                .map_err(|e| format!("add Exponential factor: {e}"))?;
                        }
                        (x, rate) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            rate.collect_slots(&mut deps);
                            self.emit_opaque_deps("exponential", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::Cauchy if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let label = self.next_label("cauchy");
                            self.fg
                                .add_factor(label, IrFactorKind::Cauchy, &[xe, me, se])
                                .map_err(|e| format!("add Cauchy factor: {e}"))?;
                        }
                        (x, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("cauchy", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::StudentT if args_t.len() == 3 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let nu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[2], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[3], &dims, &shape, flat)?;
                    match (x, nu, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(ne), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let label = self.next_label("student_t");
                            self.fg
                                .add_factor(label, IrFactorKind::StudentT, &[xe, ne, me, se])
                                .map_err(|e| format!("add StudentT factor: {e}"))?;
                        }
                        (x, nu, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            nu.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("student_t", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::HalfStudentT if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let nu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, nu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(ne), FgVal::Pure(se)) => {
                            let guard = positive_support_half_norm_expr(&xe);
                            let label = self.next_label("half_student_t");
                            self.fg
                                .add_factor(
                                    label,
                                    IrFactorKind::StudentT,
                                    &[xe, ne, Expr::c(0.0), se],
                                )
                                .map_err(|e| format!("add HalfStudentT factor: {e}"))?;
                            self.emit_expr_factor("half_student_t_norm", &FgVal::Pure(guard))?;
                        }
                        (x, nu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            nu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("half_student_t", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::HalfCauchy if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[1], &dims, &shape, flat)?;
                    match (x, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(se)) => {
                            let guard = positive_support_half_norm_expr(&xe);
                            let label = self.next_label("half_cauchy");
                            self.fg
                                .add_factor(label, IrFactorKind::Cauchy, &[xe, Expr::c(0.0), se])
                                .map_err(|e| format!("add HalfCauchy factor: {e}"))?;
                            self.emit_expr_factor("half_cauchy_norm", &FgVal::Pure(guard))?;
                        }
                        (x, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("half_cauchy", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::Gamma if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let alpha = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let beta = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, alpha, beta) {
                        (FgVal::Pure(xe), FgVal::Pure(ae), FgVal::Pure(be)) => {
                            let witness = positive_support_witness_expr(&[&xe, &ae, &be]);
                            let label = self.next_label("gamma");
                            self.fg
                                .add_factor(label, IrFactorKind::Gamma, &[xe, ae, be])
                                .map_err(|e| format!("add Gamma factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("gamma_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, alpha, beta) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            alpha.collect_slots(&mut deps);
                            beta.collect_slots(&mut deps);
                            self.emit_opaque_deps("gamma", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::InvGamma if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let alpha = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let beta = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, alpha, beta) {
                        (FgVal::Pure(xe), FgVal::Pure(ae), FgVal::Pure(be)) => {
                            let witness = positive_support_witness_expr(&[&xe, &ae, &be]);
                            let label = self.next_label("inv_gamma");
                            self.fg
                                .add_factor(label, IrFactorKind::InvGamma, &[xe, ae, be])
                                .map_err(|e| format!("add InvGamma factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("inv_gamma_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, alpha, beta) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            alpha.collect_slots(&mut deps);
                            beta.collect_slots(&mut deps);
                            self.emit_opaque_deps("inv_gamma", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::Beta if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let a = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let b = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, a, b) {
                        (FgVal::Pure(xe), FgVal::Pure(ae), FgVal::Pure(be)) => {
                            let one_minus_x = Expr::c(1.0) - xe.clone();
                            let witness =
                                positive_support_witness_expr(&[&xe, &one_minus_x, &ae, &be]);
                            let label = self.next_label("beta");
                            self.fg
                                .add_factor(label, IrFactorKind::Beta, &[xe, ae, be])
                                .map_err(|e| format!("add Beta factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("beta_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, a, b) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            a.collect_slots(&mut deps);
                            b.collect_slots(&mut deps);
                            self.emit_opaque_deps("beta", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::LogNormal if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let witness = positive_support_witness_expr(&[&xe, &se]);
                            let label = self.next_label("log_normal");
                            self.fg
                                .add_factor(label, IrFactorKind::LogNormal, &[xe, me, se])
                                .map_err(|e| format!("add LogNormal factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("log_normal_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("log_normal", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::PoissonLog if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let eta = index_broadcast(&all[1], &dims, &shape, flat)?;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    if let (Some(yv), FgVal::Pure(ee)) = (y.as_const(), &eta)
                        && yv.is_finite()
                        && yv >= 0.0
                        && yv.fract() == 0.0
                    {
                        let label = self.next_label("poisson_log");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::PoissonLog { k: yv as u64 },
                                std::slice::from_ref(ee),
                            )
                            .map_err(|e| format!("add PoissonLog factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        y.collect_slots(&mut deps);
                        eta.collect_slots(&mut deps);
                        self.emit_opaque_deps("poisson_log", &deps)?;
                    }
                }
                Ok(())
            }
            DistFamily::BinomialLogit if args_t.len() == 2 => {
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
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    if let (Some(yv), Some(nv), FgVal::Pure(ee)) =
                        (y.as_const(), n.as_const(), &eta)
                        && yv.is_finite()
                        && nv.is_finite()
                        && yv >= 0.0
                        && nv >= 0.0
                        && yv <= nv
                        && yv.fract() == 0.0
                        && nv.fract() == 0.0
                    {
                        let label = self.next_label("binomial_logit");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::BinomialLogit {
                                    y: yv as u64,
                                    n: nv as u64,
                                },
                                std::slice::from_ref(ee),
                            )
                            .map_err(|e| format!("add BinomialLogit factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        y.collect_slots(&mut deps);
                        n.collect_slots(&mut deps);
                        eta.collect_slots(&mut deps);
                        self.emit_opaque_deps("binomial_logit", &deps)?;
                    }
                }
                Ok(())
            }
            DistFamily::MvNormal | DistFamily::MvNormalChol => {
                let mut deps = BTreeSet::new();
                for v in &val_t.data {
                    v.collect_slots(&mut deps);
                }
                for t in &args_t {
                    for v in &t.data {
                        v.collect_slots(&mut deps);
                    }
                }
                if deps.is_empty() {
                    return self.emit_opaque_deps(family.as_str(), &deps);
                }
                let arg_to_slot: Vec<usize> = deps.iter().copied().collect();
                let args: Vec<Expr> = arg_to_slot.iter().map(|&s| Expr::slot(s)).collect();
                let all_ids: BTreeSet<FactorId> =
                    self.density.factors.iter().map(|f| f.id).collect();
                let mut all_except = all_ids.clone();
                all_except.remove(&factor_id);
                let compiled_sub = if let (Some(plan), Some(data)) = (self.plan, self.data) {
                    match (
                        lower_post_constrained(plan, data, &all_except),
                        lower_post_constrained(plan, data, &all_ids),
                    ) {
                        (Ok(with_f), Ok(jac_only))
                            if with_f.compiled.dim() == self.expected_dim
                                && jac_only.compiled.dim() == self.expected_dim =>
                        {
                            CompiledSubDensity::try_new(
                                Arc::new(with_f.compiled),
                                Some(Arc::new(jac_only.compiled)),
                                arg_to_slot,
                                self.expected_dim,
                            )
                            .ok()
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(sub) = compiled_sub {
                    let label = self.next_label("compiled_opaque");
                    self.fg
                        .add_factor(
                            label,
                            IrFactorKind::CompiledOpaque(CompiledOpaqueSpec::new(
                                family.as_str(),
                                sub,
                            )),
                            &args,
                        )
                        .map_err(|e| {
                            format!("compiled opaque factor `{}`: {e}", family.as_str())
                        })?;
                } else {
                    self.emit_opaque_deps(family.as_str(), &deps)?;
                }
                Ok(())
            }
            _ => {
                let mut deps = BTreeSet::new();
                for v in &val_t.data {
                    v.collect_slots(&mut deps);
                }
                for t in &args_t {
                    for v in &t.data {
                        v.collect_slots(&mut deps);
                    }
                }
                self.emit_opaque_deps(family.as_str(), &deps)
            }
        }
    }

    /// Detect stationary AR(1) stochastic volatility latent structure (`h_std ~ N(0, 1)`,
    /// `h[0] = mu + h_std[0] * sigma / sqrt(1 - phi^2)`,
    /// `h[t] = mu + phi * (h[t-1] - mu) + h_std[t] * sigma`,
    /// `y[t] ~ normal(0, exp(0.5 * h[t]))`) and extract a certified [`SvTridiagTransportSpec`]
    /// with Stage-0 Laplace observation quadratic `(D, b)`.
    #[allow(clippy::too_many_lines)]
    fn detect_sv_tridiag_transport(
        &mut self,
        bijector_map: &BTreeMap<VarId, &BijectorKind>,
        expected_dim: usize,
    ) -> Option<SvTridiagTransportSpec> {
        // 1. Find a 1D deterministic `scan_all` variable `h` over a sequence dimension `T >= 4`.
        for dv in &self.density.deterministic_vars {
            let Some(init_id) = dv.init else {
                continue;
            };
            if dv.ty.dims.len() != 1 {
                continue;
            }
            let seq_dim = dv.ty.dims[0];
            let t_len = *self.dim_sizes.get(&seq_dim)?;
            if t_len < 4 {
                continue;
            }
            let Some(node) = self.density.exprs.get(init_id) else {
                continue;
            };
            let ExprKind::Scan {
                seq_dim: scan_dim,
                init: scan_init,
                carry_var,
                body,
                output: ScanOutput::All,
            } = node.kind
            else {
                continue;
            };
            if scan_dim != seq_dim {
                continue;
            }

            // 2. Match observation factor `observe y[t] ~ normal(0, exp(0.5 * h[t]))` (plated
            //    or vectorized over `seq_dim`) and extract the finite constant vector `y[0..T]`.
            let Some(y_obs) = self.match_sv_normal_obs_factor(dv.id, seq_dim, t_len, expected_dim)
            else {
                continue;
            };

            // 3. Find a 1D unconstrained `Real[seq_dim]` state variable `h_std` with `Identity`
            //    bijector, `Normal(0, 1)` prior, and stationary AR(1) recurrence in `(scan_init, body)`.
            for sv in &self.density.state_vars {
                if !matches!(sv.ty.support, Support::Real)
                    || sv.ty.dims.len() != 1
                    || sv.ty.dims[0] != seq_dim
                {
                    continue;
                }
                if let Some(bij) = bijector_map.get(&sv.id)
                    && !matches!(bij, BijectorKind::Identity)
                {
                    continue;
                }
                let Some(latent_tensor) = self.vars.get(&sv.id) else {
                    continue;
                };
                if latent_tensor.data.len() != t_len {
                    continue;
                }
                let mut latent_coords = Vec::with_capacity(t_len);
                let mut all_slots = true;
                for v in &latent_tensor.data {
                    if let FgVal::Pure(Expr::Slot(s)) = v {
                        latent_coords.push(*s);
                    } else {
                        all_slots = false;
                        break;
                    }
                }
                if !all_slots || latent_coords.len() != t_len {
                    continue;
                }
                if !self.has_std_normal_prior_on(sv.id, seq_dim, &latent_coords) {
                    continue;
                }

                // 4. Algebraically extract `(mu, phi, sigma)` via `LocalTape::affine`, prove
                //    `|phi(theta)| < 1` structurally, and verify recurrence time-invariance across
                //    all steps `t in 0..T` plus stationarity `s0 = sigma / sqrt(1 - phi^2)` and
                //    `c = (1 - phi) * mu` at diverse hyperparameter probes.
                let Some((mu_expr, phi_expr, sigma_expr)) = self.extract_sv_ar1_params(
                    seq_dim,
                    scan_init,
                    carry_var,
                    body,
                    &latent_coords,
                    expected_dim,
                ) else {
                    continue;
                };

                let Some((obs_prec, obs_linear)) = fit_sv_laplace_obs_quadratic(&y_obs) else {
                    continue;
                };
                return Some(SvTridiagTransportSpec {
                    n_steps: t_len,
                    latent_coords,
                    mu_expr,
                    phi_expr,
                    sigma_expr,
                    obs_prec,
                    obs_linear,
                    parameterization: SvLatentParam::NonCenteredInnovations,
                    requires_affine_peel: false,
                });
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    fn match_sv_normal_obs_factor(
        &mut self,
        h_var: VarId,
        seq_dim: DimId,
        t_len: usize,
        expected_dim: usize,
    ) -> Option<Vec<f64>> {
        let prev_h = self.vars.get(&h_var).cloned();
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let probe_slots: Vec<FgVal> = (0..t_len)
            .map(|t| FgVal::Pure(Expr::slot(expected_dim + t)))
            .collect();
        self.vars.insert(
            h_var,
            FgTensor::from_vec(vec![seq_dim], vec![t_len], probe_slots),
        );

        let is_exp_half_h = |expr: &Expr, slot: usize| -> bool {
            let mut deps = Vec::new();
            expr.collect_slots(&mut deps);
            deps.sort_unstable();
            deps.dedup();
            if deps != [slot] {
                return false;
            }
            for &h_val in &[-1.8_f64, -0.3, 0.0, 1.4] {
                let got = expr.eval_f64(&|s| if s == slot { h_val } else { 0.0 });
                let want = (0.5 * h_val).exp();
                if !got.is_finite() || (got - want).abs() > 1e-12 * want.max(1.0) {
                    return false;
                }
            }
            true
        };

        let mut matched_y: Option<Vec<f64>> = None;
        for f in &self.density.factors {
            if f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            if f.plates.as_slice() == [seq_dim] {
                // Plated: `plate t in T { observe y[t] ~ normal(0, exp(0.5 * h[t])) }`.
                // Verify `loc == 0`, `sd == exp(0.5 * h[t])`, and finite constant `y[t]`
                // across ALL `t in 0..t_len` so late-onset covariates/multipliers fail closed.
                let mut ok = true;
                let mut y_vec = Vec::with_capacity(t_len);
                for t in 0..t_len {
                    self.plate_indices.insert(seq_dim, t);
                    let (Ok(val_t), Ok(loc_t), Ok(sd_t)) = (
                        self.lower_expr(*value),
                        self.lower_expr(args[0]),
                        self.lower_expr(args[1]),
                    ) else {
                        ok = false;
                        break;
                    };
                    if val_t.data.len() != 1
                        || loc_t.data.len() != 1
                        || sd_t.data.len() != 1
                        || loc_t.data[0].as_const() != Some(0.0)
                    {
                        ok = false;
                        break;
                    }
                    let FgVal::Pure(ref sd_e) = sd_t.data[0] else {
                        ok = false;
                        break;
                    };
                    if !is_exp_half_h(sd_e, expected_dim + t) {
                        ok = false;
                        break;
                    }
                    let Some(yt) = val_t.data[0].as_const() else {
                        ok = false;
                        break;
                    };
                    if !yt.is_finite() {
                        ok = false;
                        break;
                    }
                    y_vec.push(yt);
                }
                if ok && y_vec.len() == t_len && y_vec.iter().any(|&v| v != 0.0) {
                    matched_y = Some(y_vec);
                    break;
                }
            } else if f.plates.is_empty() {
                // Vectorized: `observe y ~ normal(0, exp(0.5 * h))`.
                self.plate_indices.remove(&seq_dim);
                let (Ok(val_t), Ok(loc_t), Ok(sd_t)) = (
                    self.lower_expr(*value),
                    self.lower_expr(args[0]),
                    self.lower_expr(args[1]),
                ) else {
                    continue;
                };
                if val_t.data.len() != t_len || sd_t.data.len() != t_len {
                    continue;
                }
                let loc_zero = loc_t.data.iter().all(|v| v.as_const() == Some(0.0))
                    && (loc_t.data.len() == 1 || loc_t.data.len() == t_len);
                if !loc_zero {
                    continue;
                }
                let sd_ok = (0..t_len).all(|t| {
                    matches!(&sd_t.data[t], FgVal::Pure(e) if is_exp_half_h(e, expected_dim + t))
                });
                if !sd_ok {
                    continue;
                }
                let mut y_vec = Vec::with_capacity(t_len);
                let mut ok = true;
                for v in &val_t.data {
                    if let Some(yt) = v.as_const()
                        && yt.is_finite()
                    {
                        y_vec.push(yt);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && y_vec.len() == t_len && y_vec.iter().any(|&v| v != 0.0) {
                    matched_y = Some(y_vec);
                    break;
                }
            }
        }

        if let Some(h) = prev_h {
            self.vars.insert(h_var, h);
        } else {
            self.vars.remove(&h_var);
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(seq_dim, p);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        matched_y
    }

    fn has_std_normal_prior_on(
        &mut self,
        var_id: VarId,
        seq_dim: DimId,
        latent_coords: &[usize],
    ) -> bool {
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let mut found = false;
        for f in &self.density.factors {
            if f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            if f.plates.is_empty() && expr_ref_var(self.density, *value) == Some(var_id) {
                self.plate_indices.remove(&seq_dim);
                if let (Ok(loc_t), Ok(sd_t)) = (self.lower_expr(args[0]), self.lower_expr(args[1]))
                    && loc_t.data.iter().all(|v| v.as_const() == Some(0.0))
                    && sd_t.data.iter().all(|v| v.as_const() == Some(1.0))
                {
                    found = true;
                    break;
                }
            } else if f.plates.as_slice() == [seq_dim] {
                let mut all_ok = true;
                for (t, &slot) in latent_coords.iter().enumerate() {
                    self.plate_indices.insert(seq_dim, t);
                    let val_ok = self.lower_expr(*value).is_ok_and(|vt| {
                        matches!(vt.data.as_slice(), [FgVal::Pure(Expr::Slot(s))] if *s == slot)
                    });
                    if !val_ok
                        || !matches!(
                            (self.lower_expr(args[0]), self.lower_expr(args[1])),
                            (Ok(loc_t), Ok(sd_t))
                                if loc_t.data.len() == 1
                                    && sd_t.data.len() == 1
                                    && loc_t.data[0].as_const() == Some(0.0)
                                    && sd_t.data[0].as_const() == Some(1.0)
                        )
                    {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    found = true;
                    break;
                }
            }
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(seq_dim, p);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        found
    }

    #[allow(clippy::too_many_lines)]
    fn extract_sv_ar1_params(
        &mut self,
        seq_dim: DimId,
        scan_init: ExprId,
        carry_var: VarId,
        body: ExprId,
        latent_coords: &[usize],
        expected_dim: usize,
    ) -> Option<(CompiledScalarExpr, CompiledScalarExpr, CompiledScalarExpr)> {
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let prev_carry = self.vars.get(&carry_var).cloned();
        let prev_slot = expected_dim;

        // Lower `scan_init` at `t = 0` and `body` across ALL `t in 0..t_len` inside a closure so
        // `plate_indices` and `vars[carry_var]` are ALWAYS restored on every exit path.
        let lowered = (|| -> Option<(Expr, Expr, Vec<Expr>)> {
            self.plate_indices.insert(seq_dim, 0);
            let h0_t = self.lower_expr(scan_init).ok()?;
            let FgVal::Pure(h0_expr) = h0_t.as_scalar().ok()?.clone() else {
                return None;
            };

            self.vars.insert(
                carry_var,
                FgTensor::scalar(FgVal::Pure(Expr::slot(prev_slot))),
            );
            self.plate_indices.insert(seq_dim, 0);
            let b0_t = self.lower_expr(body).ok()?;
            let FgVal::Pure(b0_expr) = b0_t.as_scalar().ok()?.clone() else {
                return None;
            };

            let mut step_bodies = Vec::with_capacity(latent_coords.len().saturating_sub(1));
            for t in 1..latent_coords.len() {
                self.plate_indices.insert(seq_dim, t);
                let step_t = self.lower_expr(body).ok()?;
                let FgVal::Pure(step_expr) = step_t.as_scalar().ok()?.clone() else {
                    return None;
                };
                step_bodies.push(step_expr);
            }
            Some((h0_expr, b0_expr, step_bodies))
        })();

        if let Some(p) = prev_plate {
            self.plate_indices.insert(seq_dim, p);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        if let Some(c) = prev_carry {
            self.vars.insert(carry_var, c);
        } else {
            self.vars.remove(&carry_var);
        }
        let (h0_expr, b0_expr, step_bodies) = lowered?;
        if step_bodies.is_empty() {
            return None;
        }

        let latent_set: BTreeSet<usize> = latent_coords.iter().copied().collect();
        let has_forbidden = |e: &Expr| -> bool {
            let mut slots = Vec::new();
            e.collect_slots(&mut slots);
            slots
                .iter()
                .any(|&s| s == prev_slot || s >= expected_dim || latent_set.contains(&s))
        };

        // Decompose `h0_expr = mu0 + s0 * h_std[0]` (stripping `AssertPosFinite` domain guards
        // emitted by `lower_expr`'s `Div` lowering so `LocalTape::affine` sees the exact linear
        // dependence on `h_std[0]`).
        let h0_clean = strip_assert_guards(&h0_expr);
        let b1_clean = strip_assert_guards(&step_bodies[0]);

        let mut t0 = LocalTape::new();
        let r0 = t0.push_expr(&h0_clean);
        let a0 = t0.affine(r0, &|s| (s == latent_coords[0]).then_some(0))?;
        let mu0_e = t0.to_expr(a0.offset);
        let s0_node = a0.terms.iter().find(|&&(k, _)| k == 0)?.1;
        let s0_e = t0.to_expr(s0_node);
        if has_forbidden(&mu0_e) || has_forbidden(&s0_e) {
            return None;
        }

        // Decompose `b1_expr = c1 + phi1 * prev + sig1 * h_std[1]`.
        let mut t1 = LocalTape::new();
        let r1 = t1.push_expr(&b1_clean);
        let a1 = t1.affine(r1, &|s| {
            if s == prev_slot {
                Some(0)
            } else if s == latent_coords[1] {
                Some(1)
            } else {
                None
            }
        })?;
        let c1_e = t1.to_expr(a1.offset);
        let phi1_e = t1.to_expr(a1.terms.iter().find(|&&(k, _)| k == 0)?.1);
        let sig1_e = t1.to_expr(a1.terms.iter().find(|&&(k, _)| k == 1)?.1);
        if has_forbidden(&c1_e) || has_forbidden(&phi1_e) || has_forbidden(&sig1_e) {
            return None;
        }

        let mu_c = CompiledScalarExpr::from_expr(&mu0_e);
        let s0_c = CompiledScalarExpr::from_expr(&s0_e);
        let c1_c = CompiledScalarExpr::from_expr(&c1_e);
        let phi_step1 = CompiledScalarExpr::from_expr(&phi1_e);
        let sig_step1 = CompiledScalarExpr::from_expr(&sig1_e);

        // Require a structural range proof that `|phi(theta)| < 1` for ALL `theta in R^d` so the
        // transport never silently truncates unconstrained persistence parameters.
        if !phi_step1.is_proved_abs_lt_one() {
            return None;
        }

        // Verify recurrence time-invariance across ALL `t in 2..t_len`: fast structural equality
        // under slot remap `h_std[1] -> h_std[t]`, falling back to affine decomposition + probe
        // comparison if constant-folding differed at a step.
        let mut extra_steps = Vec::new();
        for t in 2..latent_coords.len() {
            let step_clean = strip_assert_guards(&step_bodies[t - 1]);
            let mut budget = 4096usize;
            if expr_eq_remapped_slot(
                &b1_clean,
                &step_clean,
                latent_coords[1],
                latent_coords[t],
                &mut budget,
            ) {
                continue;
            }
            let mut step_tape = LocalTape::new();
            let step_root = step_tape.push_expr(&step_clean);
            let step_aff = step_tape.affine(step_root, &|s| {
                if s == prev_slot {
                    Some(0)
                } else if s == latent_coords[t] {
                    Some(1)
                } else {
                    None
                }
            })?;
            let step_c_expr = step_tape.to_expr(step_aff.offset);
            let step_phi_expr = step_tape.to_expr(step_aff.terms.iter().find(|&&(k, _)| k == 0)?.1);
            let step_sig_expr = step_tape.to_expr(step_aff.terms.iter().find(|&&(k, _)| k == 1)?.1);
            if has_forbidden(&step_c_expr)
                || has_forbidden(&step_phi_expr)
                || has_forbidden(&step_sig_expr)
            {
                return None;
            }
            extra_steps.push((
                CompiledScalarExpr::from_expr(&step_c_expr),
                CompiledScalarExpr::from_expr(&step_phi_expr),
                CompiledScalarExpr::from_expr(&step_sig_expr),
            ));
        }

        // Verify stationarity + `b0 == h0` + time-invariance at diverse hyperparameter probes
        // (including negative shifts so sign-unconstrained `sigma(theta)` is validated on both
        // sides of zero).
        let mut scratch = TapeScratch::default();
        let mut any_nonzero_sig = false;
        let probe_shifts = [0.0_f64, 0.35, -0.7, -1.35, 1.15];
        for (p_idx, &shift) in probe_shifts.iter().enumerate() {
            let mut u = vec![0.0_f64; expected_dim];
            for (i, ui) in u.iter_mut().enumerate() {
                if latent_set.contains(&i) {
                    *ui = 0.23 * (f64::from(u32::try_from(i % 3).unwrap_or(0)) - 1.0);
                } else {
                    *ui = shift
                        + 0.17 * (f64::from(u32::try_from((i + p_idx) % 5).unwrap_or(0)) - 2.0);
                }
            }
            let mu = mu_c.eval_val(&u, &mut scratch);
            let s0 = s0_c.eval_val(&u, &mut scratch);
            let c1 = c1_c.eval_val(&u, &mut scratch);
            let phi = phi_step1.eval_val(&u, &mut scratch);
            let sig = sig_step1.eval_val(&u, &mut scratch);

            if !mu.is_finite()
                || !s0.is_finite()
                || !c1.is_finite()
                || !phi.is_finite()
                || phi.abs() >= 1.0
                || !sig.is_finite()
            {
                return None;
            }
            if sig != 0.0 {
                any_nonzero_sig = true;
            }
            let expected_init_sd = sig / ((1.0 - phi) * (1.0 + phi)).sqrt();
            let expected_intercept = (1.0 - phi) * mu;
            if (s0 - expected_init_sd).abs() > 1e-10 * (1.0 + expected_init_sd.abs())
                || (c1 - expected_intercept).abs() > 1e-10 * (1.0 + expected_intercept.abs())
            {
                return None;
            }
            for (ct_c, phit_c, sigt_c) in &extra_steps {
                let ct = ct_c.eval_val(&u, &mut scratch);
                let phit = phit_c.eval_val(&u, &mut scratch);
                let sigt = sigt_c.eval_val(&u, &mut scratch);
                if (c1 - ct).abs() > 1e-12 * (1.0 + c1.abs())
                    || (phi - phit).abs() > 1e-12 * (1.0 + phi.abs())
                    || (sig - sigt).abs() > 1e-12 * (1.0 + sig.abs())
                {
                    return None;
                }
            }
            // Verify `b0_expr` equals `h0_expr` at `t = 0` (regardless of `prev_slot`).
            let h0_v = h0_expr.eval_f64(&|s| if s < expected_dim { u[s] } else { 3.7 });
            let b0_v = b0_expr.eval_f64(&|s| if s < expected_dim { u[s] } else { 3.7 });
            if !h0_v.is_finite()
                || !b0_v.is_finite()
                || (h0_v - b0_v).abs() > 1e-10 * (1.0 + h0_v.abs())
            {
                return None;
            }
        }

        any_nonzero_sig.then_some((mu_c, phi_step1, sig_step1))
    }

    /// Purely structural IR detector for Lean-backed `guarded` semi-BYM2 spatial transport
    /// (`Cascade.Transforms.GuardedRoot`, `GuardedTransport`, `PriorWarps`).
    ///
    /// Scope: **offset-only** BYM2 spatial models with direct scalar coordinates `(beta0,
    /// log sigma, logit rho)` (models with per-node covariates or coupled global expressions
    /// decline cleanly). Matches (with zero model-name, dim-count, or dataset-constant dispatch):
    /// 1. Two distinct 1D unconstrained `Real[R]` fields (`phi`, `theta`) with `N >= 4` and
    ///    `Identity` bijectors.
    /// 2. Connected ICAR / graph-Laplacian pairwise edge factor on `phi` (`weight > 0`).
    /// 3. Positive soft sum-to-zero constraint on `phi` (`kappa > 0`).
    /// 4. IID `Normal(0, 1)` prior on `theta`.
    /// 5. Scalar hyperparameters `beta0` (direct `Real` intercept), `sigma` (direct `Exp`
    ///    positive scale), and `rho` (independent direct `Sigmoid` unit-interval mixing weight),
    ///    with `PoissonLog` or constant-precision `Gaussian` likelihood whose linear predictor is
    ///    `offset[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i])`
    ///    for every region `i in 0..N` (`c > 0`, constant `offset[i]`).
    /// 6. Strict exclusivity: no other factor in the model references `phi` or `theta`.
    #[allow(clippy::too_many_lines)]
    fn detect_bym2_guarded_transport(
        &mut self,
        bijector_map: &BTreeMap<VarId, &BijectorKind>,
        expected_dim: usize,
    ) -> Option<Bym2GuardedTransportSpec> {
        // Collect all 1D unconstrained `Real[dim]` state variables with `Identity` bijector and
        // length `N >= 4`.
        let mut field_candidates: Vec<(VarId, DimId, Vec<usize>)> = Vec::new();
        for sv in &self.density.state_vars {
            if !matches!(sv.ty.support, Support::Real) || sv.ty.dims.len() != 1 {
                continue;
            }
            if let Some(bij) = bijector_map.get(&sv.id)
                && !matches!(bij, BijectorKind::Identity)
            {
                continue;
            }
            let reg_dim = sv.ty.dims[0];
            let Some(&n_nodes) = self.dim_sizes.get(&reg_dim) else {
                continue;
            };
            if n_nodes < 4 || expected_dim <= 2 * n_nodes {
                continue;
            }
            let Some(tensor) = self.vars.get(&sv.id) else {
                continue;
            };
            if tensor.data.len() != n_nodes {
                continue;
            }
            let mut coords = Vec::with_capacity(n_nodes);
            let mut ok = true;
            for v in &tensor.data {
                if let FgVal::Pure(Expr::Slot(s)) = v {
                    coords.push(*s);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && coords.len() == n_nodes {
                field_candidates.push((sv.id, reg_dim, coords));
            }
        }
        if field_candidates.len() < 2 {
            return None;
        }

        // Collect all scalar state variables with pure lowered expressions (candidates for
        // `sigma > 0` and `rho in (0, 1)`).
        let mut scalar_vars: Vec<(VarId, CompiledScalarExpr)> = Vec::new();
        for sv in &self.density.state_vars {
            if !sv.ty.dims.is_empty() {
                continue;
            }
            let Some(t) = self.vars.get(&sv.id) else {
                continue;
            };
            if let [FgVal::Pure(expr)] = t.data.as_slice() {
                let clean = strip_assert_guards(expr);
                scalar_vars.push((sv.id, CompiledScalarExpr::from_expr(&clean)));
            }
        }

        for (phi_var, reg_dim, phi_coords) in &field_candidates {
            let n_nodes = phi_coords.len();
            let phi_slot_to_node: BTreeMap<usize, usize> = phi_coords
                .iter()
                .enumerate()
                .map(|(node, &slot)| (slot, node))
                .collect();

            // 1. Match connected ICAR pairwise edge factor on `phi`.
            let Some((icar_fidx, edges)) = self.match_bym2_icar_factor(n_nodes, &phi_slot_to_node)
            else {
                continue;
            };

            // 2. Match positive soft sum-to-zero constraint on `phi`.
            let Some((soft_sum_fidx, soft_sum_prec)) =
                self.match_bym2_soft_sum_factor(icar_fidx, n_nodes, &phi_slot_to_node)
            else {
                continue;
            };

            // 3. Pair with an IID `Normal(0, 1)` field `theta` on the same dimension.
            for (theta_var, t_dim, theta_coords) in &field_candidates {
                if theta_var == phi_var || t_dim != reg_dim {
                    continue;
                }
                let Some(theta_prior_fidx) =
                    self.find_std_normal_prior_factor(*theta_var, *reg_dim, theta_coords)
                else {
                    continue;
                };

                // 4. Match PoissonLog or constant-precision Gaussian likelihood and algebraically
                //    extract `(beta0, sigma, rho, scaling_factor, likelihood)`.
                let Some((lik_fidx, beta0_expr, sigma_expr, rho_expr, scaling_factor, likelihood)) =
                    self.match_bym2_likelihood_factor(
                        *reg_dim,
                        phi_coords,
                        theta_coords,
                        &[icar_fidx, soft_sum_fidx, theta_prior_fidx],
                        &scalar_vars,
                        expected_dim,
                    )
                else {
                    continue;
                };

                // 5. Exclusivity check: no other factor may transitively reference `phi` or `theta`.
                let allowed = [icar_fidx, soft_sum_fidx, theta_prior_fidx, lik_fidx];
                let exclusive = self.density.factors.iter().enumerate().all(|(idx, f)| {
                    allowed.contains(&idx)
                        || !factor_transitively_refs_any(self.density, f, &[*phi_var, *theta_var])
                });
                if !exclusive {
                    continue;
                }

                let beta0_coord = beta0_expr.single_identity_slot();
                let sigma_log_coord = sigma_expr.single_exp_slot();
                let rho_logit_coord = rho_expr
                    .single_sigmoid_slot()
                    .filter(|r| !beta0_expr.deps.contains(r) && !sigma_expr.deps.contains(r));
                if beta0_coord.is_none() || sigma_log_coord.is_none() || rho_logit_coord.is_none() {
                    continue;
                }

                return Some(Bym2GuardedTransportSpec {
                    n_nodes,
                    phi_coords: phi_coords.clone(),
                    theta_coords: theta_coords.clone(),
                    edges,
                    soft_sum_prec,
                    scaling_factor,
                    beta0_expr,
                    beta0_coord,
                    sigma_expr,
                    sigma_log_coord,
                    rho_expr,
                    rho_logit_coord,
                    likelihood,
                    requires_affine_peel: false,
                });
            }
        }
        None
    }

    fn find_std_normal_prior_factor(
        &mut self,
        var_id: VarId,
        reg_dim: DimId,
        latent_coords: &[usize],
    ) -> Option<usize> {
        let prev_plate = self.plate_indices.get(&reg_dim).copied();
        let mut found = None;
        for (fidx, f) in self.density.factors.iter().enumerate() {
            if f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            if f.plates.is_empty() && expr_ref_var(self.density, *value) == Some(var_id) {
                self.plate_indices.remove(&reg_dim);
                if let (Ok(loc_t), Ok(sd_t)) = (self.lower_expr(args[0]), self.lower_expr(args[1]))
                    && loc_t.data.iter().all(|v| v.as_const() == Some(0.0))
                    && sd_t.data.iter().all(|v| v.as_const() == Some(1.0))
                {
                    found = Some(fidx);
                    break;
                }
            } else if f.plates.as_slice() == [reg_dim] {
                let mut all_ok = true;
                for (t, &slot) in latent_coords.iter().enumerate() {
                    self.plate_indices.insert(reg_dim, t);
                    let val_ok = self.lower_expr(*value).is_ok_and(|vt| {
                        matches!(vt.data.as_slice(), [FgVal::Pure(Expr::Slot(s))] if *s == slot)
                    });
                    if !val_ok
                        || !matches!(
                            (self.lower_expr(args[0]), self.lower_expr(args[1])),
                            (Ok(loc_t), Ok(sd_t))
                                if loc_t.data.len() == 1
                                    && sd_t.data.len() == 1
                                    && loc_t.data[0].as_const() == Some(0.0)
                                    && sd_t.data[0].as_const() == Some(1.0)
                        )
                    {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    found = Some(fidx);
                    break;
                }
            }
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(reg_dim, p);
        } else {
            self.plate_indices.remove(&reg_dim);
        }
        found
    }

    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    fn match_bym2_icar_factor(
        &mut self,
        n_nodes: usize,
        phi_slot_to_node: &BTreeMap<usize, usize>,
    ) -> Option<(usize, Vec<(usize, usize, f64)>)> {
        for (fidx, f) in self.density.factors.iter().enumerate() {
            if f.modifier.is_some() {
                continue;
            }
            let mut edge_weights: BTreeMap<(usize, usize), f64> = BTreeMap::new();
            let matched = match &f.kind {
                FactorKind::Potential { expr: log_p, .. } => {
                    if f.plates.is_empty() {
                        match self.lower_expr(*log_p) {
                            Ok(t) if t.data.len() == 1 => match &t.data[0] {
                                FgVal::Pure(e) => extract_icar_potential_edges(
                                    e,
                                    phi_slot_to_node,
                                    &mut edge_weights,
                                ),
                                FgVal::Opaque(_) => false,
                            },
                            _ => false,
                        }
                    } else if f.plates.len() == 1 {
                        let edge_dim = f.plates[0];
                        let Some(&n_edges) = self.dim_sizes.get(&edge_dim) else {
                            continue;
                        };
                        if n_edges == 0 {
                            continue;
                        }
                        let prev = self.plate_indices.get(&edge_dim).copied();
                        let mut ok = true;
                        for e_idx in 0..n_edges {
                            self.plate_indices.insert(edge_dim, e_idx);
                            match self.lower_expr(*log_p) {
                                Ok(t) if t.data.len() == 1 => match &t.data[0] {
                                    FgVal::Pure(e) => {
                                        if !extract_icar_potential_edges(
                                            e,
                                            phi_slot_to_node,
                                            &mut edge_weights,
                                        ) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    FgVal::Opaque(_) => {
                                        ok = false;
                                        break;
                                    }
                                },
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if let Some(p) = prev {
                            self.plate_indices.insert(edge_dim, p);
                        } else {
                            self.plate_indices.remove(&edge_dim);
                        }
                        ok
                    } else {
                        false
                    }
                }
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    ..
                } if args.len() == 2 => {
                    if f.plates.is_empty() {
                        match (
                            self.lower_expr(*value),
                            self.lower_expr(args[0]),
                            self.lower_expr(args[1]),
                        ) {
                            (Ok(vt), Ok(lt), Ok(st))
                                if !vt.data.is_empty()
                                    && lt.data.iter().all(|v| v.as_const() == Some(0.0))
                                    && (st.data.len() == 1 || st.data.len() == vt.data.len()) =>
                            {
                                let mut ok = true;
                                for (k, val) in vt.data.iter().enumerate() {
                                    let sd_val = if st.data.len() == 1 {
                                        &st.data[0]
                                    } else {
                                        &st.data[k]
                                    };
                                    let Some(sd) =
                                        sd_val.as_const().filter(|s| s.is_finite() && *s > 0.0)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let FgVal::Pure(expr) = val else {
                                        ok = false;
                                        break;
                                    };
                                    let Some((u_node, v_node, coeff)) =
                                        match_phi_pair_diff(expr, phi_slot_to_node)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let weight = (coeff / sd) * (coeff / sd);
                                    if !weight.is_finite() || weight <= 0.0 {
                                        ok = false;
                                        break;
                                    }
                                    *edge_weights.entry((u_node, v_node)).or_insert(0.0) += weight;
                                }
                                ok
                            }
                            _ => false,
                        }
                    } else if f.plates.len() == 1 {
                        let edge_dim = f.plates[0];
                        let Some(&n_edges) = self.dim_sizes.get(&edge_dim) else {
                            continue;
                        };
                        if n_edges == 0 {
                            continue;
                        }
                        let prev = self.plate_indices.get(&edge_dim).copied();
                        let mut ok = true;
                        for e_idx in 0..n_edges {
                            self.plate_indices.insert(edge_dim, e_idx);
                            match (
                                self.lower_expr(*value),
                                self.lower_expr(args[0]),
                                self.lower_expr(args[1]),
                            ) {
                                (Ok(vt), Ok(lt), Ok(st))
                                    if vt.data.len() == 1
                                        && lt.data.len() == 1
                                        && st.data.len() == 1
                                        && lt.data[0].as_const() == Some(0.0) =>
                                {
                                    let Some(sd) =
                                        st.data[0].as_const().filter(|s| s.is_finite() && *s > 0.0)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let FgVal::Pure(expr) = &vt.data[0] else {
                                        ok = false;
                                        break;
                                    };
                                    let Some((u_node, v_node, coeff)) =
                                        match_phi_pair_diff(expr, phi_slot_to_node)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let weight = (coeff / sd) * (coeff / sd);
                                    if !weight.is_finite() || weight <= 0.0 {
                                        ok = false;
                                        break;
                                    }
                                    *edge_weights.entry((u_node, v_node)).or_insert(0.0) += weight;
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if let Some(p) = prev {
                            self.plate_indices.insert(edge_dim, p);
                        } else {
                            self.plate_indices.remove(&edge_dim);
                        }
                        ok
                    } else {
                        false
                    }
                }
                _ => false,
            };

            if matched && edge_weights.len() + 1 >= n_nodes {
                let edges: Vec<(usize, usize, f64)> = edge_weights
                    .into_iter()
                    .map(|((u, v), w)| (u, v, w))
                    .collect();
                if is_graph_connected(n_nodes, &edges) {
                    return Some((fidx, edges));
                }
            }
        }
        None
    }

    fn match_bym2_soft_sum_factor(
        &mut self,
        icar_fidx: usize,
        n_nodes: usize,
        phi_slot_to_node: &BTreeMap<usize, usize>,
    ) -> Option<(usize, f64)> {
        for (fidx, f) in self.density.factors.iter().enumerate() {
            if fidx == icar_fidx || f.modifier.is_some() || !f.plates.is_empty() {
                continue;
            }
            match &f.kind {
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    ..
                } if args.len() == 2 => {
                    let (Ok(vt), Ok(lt), Ok(st)) = (
                        self.lower_expr(*value),
                        self.lower_expr(args[0]),
                        self.lower_expr(args[1]),
                    ) else {
                        continue;
                    };
                    if vt.data.len() != 1 || lt.data.len() != 1 || st.data.len() != 1 {
                        continue;
                    }
                    let Some(sd) = st.data[0].as_const().filter(|s| s.is_finite() && *s > 0.0)
                    else {
                        continue;
                    };
                    let sum_expr = if lt.data[0].as_const() == Some(0.0) {
                        &vt.data[0]
                    } else if vt.data[0].as_const() == Some(0.0) {
                        &lt.data[0]
                    } else {
                        continue;
                    };
                    let FgVal::Pure(e) = sum_expr else {
                        continue;
                    };
                    if let Some(c_sum) = match_uniform_phi_sum(e, n_nodes, phi_slot_to_node) {
                        let kappa = (c_sum / sd) * (c_sum / sd);
                        if kappa.is_finite() && kappa > 0.0 {
                            return Some((fidx, kappa));
                        }
                    }
                }
                FactorKind::Potential { expr: log_p, .. } => {
                    let Ok(t) = self.lower_expr(*log_p) else {
                        continue;
                    };
                    if let [FgVal::Pure(e)] = t.data.as_slice()
                        && let Some(kappa) = match_soft_sum_potential(e, n_nodes, phi_slot_to_node)
                    {
                        return Some((fidx, kappa));
                    }
                }
                _ => {}
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    fn match_bym2_likelihood_factor(
        &mut self,
        reg_dim: DimId,
        phi_coords: &[usize],
        theta_coords: &[usize],
        excluded_fidx: &[usize],
        scalar_vars: &[(VarId, CompiledScalarExpr)],
        expected_dim: usize,
    ) -> Option<(
        usize,
        CompiledScalarExpr,
        CompiledScalarExpr,
        CompiledScalarExpr,
        f64,
        Bym2LikelihoodSpec,
    )> {
        let n_nodes = phi_coords.len();
        let latent_set: BTreeSet<usize> = phi_coords
            .iter()
            .chain(theta_coords.iter())
            .copied()
            .collect();
        let prev_plate = self.plate_indices.get(&reg_dim).copied();

        for (fidx, f) in self.density.factors.iter().enumerate() {
            if excluded_fidx.contains(&fidx) || f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            let is_poisson_log = *family == DistFamily::PoissonLog && args.len() == 1;
            let is_gaussian = *family == DistFamily::Normal && args.len() == 2;
            if !is_poisson_log && !is_gaussian {
                continue;
            }

            // Extract constant `y[0..N]`, optional constant `obs_prec[0..N]`, and `eta[0..N]`.
            #[allow(clippy::type_complexity)]
            let extracted: Option<(Vec<f64>, Option<Vec<f64>>, Vec<Expr>)> = if f.plates.is_empty()
            {
                self.plate_indices.remove(&reg_dim);
                let (Ok(yt), Ok(et)) = (self.lower_expr(*value), self.lower_expr(args[0])) else {
                    continue;
                };
                if yt.data.len() != n_nodes || et.data.len() != n_nodes {
                    None
                } else {
                    let y_vec: Option<Vec<f64>> = yt
                        .data
                        .iter()
                        .map(|v| v.as_const().filter(|x| x.is_finite()))
                        .collect();
                    let eta_vec: Option<Vec<Expr>> = et
                        .data
                        .into_iter()
                        .map(|v| match v {
                            FgVal::Pure(e) => Some(e),
                            FgVal::Opaque(_) => None,
                        })
                        .collect();
                    let prec_vec = if is_gaussian {
                        let Ok(st) = self.lower_expr(args[1]) else {
                            continue;
                        };
                        if st.data.len() != 1 && st.data.len() != n_nodes {
                            None
                        } else {
                            let mut pv = Vec::with_capacity(n_nodes);
                            let mut ok = true;
                            for i in 0..n_nodes {
                                let sv = if st.data.len() == 1 {
                                    &st.data[0]
                                } else {
                                    &st.data[i]
                                };
                                if let Some(sd) =
                                    sv.as_const().filter(|s| s.is_finite() && *s > 0.0)
                                {
                                    let p = (sd * sd).recip();
                                    if p.is_finite() && p > 0.0 {
                                        pv.push(p);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            ok.then_some(Some(pv))
                        }
                    } else {
                        Some(None)
                    };
                    match (y_vec, prec_vec, eta_vec) {
                        (Some(y), Some(p), Some(e)) => Some((y, p, e)),
                        _ => None,
                    }
                }
            } else if f.plates.as_slice() == [reg_dim] {
                let mut y_vec = Vec::with_capacity(n_nodes);
                let mut eta_vec = Vec::with_capacity(n_nodes);
                let mut prec_vec = is_gaussian.then(|| Vec::with_capacity(n_nodes));
                let mut ok = true;
                for i in 0..n_nodes {
                    self.plate_indices.insert(reg_dim, i);
                    let (Ok(yt), Ok(et)) = (self.lower_expr(*value), self.lower_expr(args[0]))
                    else {
                        ok = false;
                        break;
                    };
                    if yt.data.len() != 1 || et.data.len() != 1 {
                        ok = false;
                        break;
                    }
                    let Some(yi) = yt.data[0].as_const().filter(|x| x.is_finite()) else {
                        ok = false;
                        break;
                    };
                    let FgVal::Pure(ei) = et.data[0].clone() else {
                        ok = false;
                        break;
                    };
                    y_vec.push(yi);
                    eta_vec.push(ei);
                    if let Some(pv) = &mut prec_vec {
                        let Ok(st) = self.lower_expr(args[1]) else {
                            ok = false;
                            break;
                        };
                        if st.data.len() != 1 {
                            ok = false;
                            break;
                        }
                        let Some(sd) = st.data[0].as_const().filter(|s| s.is_finite() && *s > 0.0)
                        else {
                            ok = false;
                            break;
                        };
                        let p = (sd * sd).recip();
                        if !p.is_finite() || p <= 0.0 {
                            ok = false;
                            break;
                        }
                        pv.push(p);
                    }
                }
                ok.then_some((y_vec, prec_vec, eta_vec))
            } else {
                None
            };

            let Some((y_vec, obs_prec_opt, eta_vec)) = extracted else {
                continue;
            };
            if is_poisson_log
                && (y_vec.iter().any(|&v| v < 0.0) || y_vec.iter().sum::<f64>() <= 0.0)
            {
                continue;
            }

            // Decompose EVERY `eta[i] = base[i] + a[i] * theta[i] + b[i] * phi[i]`.
            let has_latent = |e: &Expr| -> bool {
                let mut slots = Vec::new();
                e.collect_slots(&mut slots);
                slots
                    .iter()
                    .any(|s| *s >= expected_dim || latent_set.contains(s))
            };

            let mut base_exprs = Vec::with_capacity(n_nodes);
            let mut a0_expr: Option<Expr> = None;
            let mut b0_expr: Option<Expr> = None;
            let mut extra_ab: Vec<(CompiledScalarExpr, CompiledScalarExpr)> = Vec::new();
            let mut all_affine_ok = true;
            for i in 0..n_nodes {
                let clean = strip_assert_guards(&eta_vec[i]);
                let mut tape = LocalTape::new();
                let root = tape.push_expr(&clean);
                let ti = theta_coords[i];
                let pi = phi_coords[i];
                let Some(aff) = tape.affine(root, &|s| {
                    if s == ti {
                        Some(0)
                    } else if s == pi {
                        Some(1)
                    } else {
                        None
                    }
                }) else {
                    all_affine_ok = false;
                    break;
                };
                let (Some(&(_, a_node)), Some(&(_, b_node))) = (
                    aff.terms.iter().find(|&&(k, _)| k == 0),
                    aff.terms.iter().find(|&&(k, _)| k == 1),
                ) else {
                    all_affine_ok = false;
                    break;
                };
                let base_i = tape.to_expr(aff.offset);
                let a_i = tape.to_expr(a_node);
                let b_i = tape.to_expr(b_node);
                if has_latent(&base_i) || has_latent(&a_i) || has_latent(&b_i) {
                    all_affine_ok = false;
                    break;
                }
                match (&a0_expr, &b0_expr) {
                    (None, None) => {
                        a0_expr = Some(a_i);
                        b0_expr = Some(b_i);
                    }
                    (Some(a0), Some(b0)) => {
                        let mut b1 = 4096usize;
                        let mut b2 = 4096usize;
                        let same_a =
                            expr_eq_remapped_slot(a0, &a_i, usize::MAX, usize::MAX, &mut b1);
                        let same_b =
                            expr_eq_remapped_slot(b0, &b_i, usize::MAX, usize::MAX, &mut b2);
                        if !same_a || !same_b {
                            extra_ab.push((
                                CompiledScalarExpr::from_expr(&a_i),
                                CompiledScalarExpr::from_expr(&b_i),
                            ));
                        }
                    }
                    _ => unreachable!(),
                }
                base_exprs.push(base_i);
            }
            if !all_affine_ok {
                continue;
            }
            let (Some(a0_e), Some(b0_e)) = (a0_expr, b0_expr) else {
                continue;
            };
            let a0_c = CompiledScalarExpr::from_expr(&a0_e);
            let b0_c = CompiledScalarExpr::from_expr(&b0_e);

            // Split `base[i] = offset[i] + beta0(g)` and verify constant offsets across all `i`.
            let (first_offset, beta0_e) = split_const_and_residual(&base_exprs[0]);
            if !first_offset.is_finite() {
                continue;
            }
            let beta0_c = CompiledScalarExpr::from_expr(&beta0_e);
            let mut offsets = Vec::with_capacity(n_nodes);
            offsets.push(first_offset);
            let mut extra_bases: Vec<(usize, CompiledScalarExpr)> = Vec::new();
            let mut bases_ok = true;
            for (i, base_expr) in base_exprs.iter().enumerate().take(n_nodes).skip(1) {
                let (off_i, rem_i) = split_const_and_residual(base_expr);
                if !off_i.is_finite() {
                    bases_ok = false;
                    break;
                }
                let mut budget = 4096usize;
                if expr_eq_remapped_slot(&beta0_e, &rem_i, usize::MAX, usize::MAX, &mut budget) {
                    offsets.push(off_i);
                } else {
                    offsets.push(0.0);
                    extra_bases.push((i, CompiledScalarExpr::from_expr(base_expr)));
                }
            }
            if !bases_ok {
                continue;
            }

            // Match `(a0_c, b0_c)` against a pair of scalar state vars `(sigma > 0, rho in (0, 1))`.
            let mut scratch = TapeScratch::default();
            let mut matched_pair: Option<(CompiledScalarExpr, CompiledScalarExpr, f64)> = None;
            'pair_search: for (s_vid, s_expr) in scalar_vars {
                if !s_expr.is_proved_strictly_positive()
                    || s_expr.deps.iter().any(|d| latent_set.contains(d))
                {
                    continue;
                }
                for (r_vid, r_expr) in scalar_vars {
                    if r_vid == s_vid
                        || !r_expr.is_proved_unit_interval()
                        || r_expr.deps.iter().any(|d| latent_set.contains(d))
                    {
                        continue;
                    }
                    let mut allowed_deps: BTreeSet<usize> = BTreeSet::new();
                    allowed_deps.extend(s_expr.deps.iter().copied());
                    allowed_deps.extend(r_expr.deps.iter().copied());
                    if !a0_c.deps.iter().all(|d| allowed_deps.contains(d))
                        || !b0_c.deps.iter().all(|d| allowed_deps.contains(d))
                    {
                        continue;
                    }

                    // Probe across 12 diverse global states spanning extreme `sigma` and `rho`.
                    let mut scaling_factor: Option<f64> = None;
                    let mut pair_ok = true;
                    let s_shifts = [
                        -2.5_f64, -1.2, -0.4, 0.0, 0.5, 1.3, 2.2, -0.8, 0.9, -1.9, 1.7, 0.25,
                    ];
                    let r_shifts = [
                        -3.2_f64, -1.7, -0.5, 0.0, 0.6, 1.8, 3.1, 2.4, -2.6, 0.9, -0.9, 1.1,
                    ];
                    let mut u = vec![0.0_f64; expected_dim];
                    for p_idx in 0..s_shifts.len() {
                        for (coord, ui) in u.iter_mut().enumerate() {
                            if latent_set.contains(&coord) {
                                *ui = 0.0;
                            } else if s_expr.deps.contains(&coord) {
                                *ui = s_shifts[p_idx];
                            } else if r_expr.deps.contains(&coord) {
                                *ui = r_shifts[p_idx];
                            } else {
                                let rem = u32::try_from((coord + p_idx) % 7).unwrap_or(0);
                                *ui = 0.37 * f64::from(rem) - 1.1;
                            }
                        }
                        let sig = s_expr.eval_val(&u, &mut scratch);
                        let rho = r_expr.eval_val(&u, &mut scratch);
                        let a_val = a0_c.eval_val(&u, &mut scratch);
                        let b_val = b0_c.eval_val(&u, &mut scratch);
                        if !(sig.is_finite()
                            && sig > 0.0
                            && rho.is_finite()
                            && rho > 0.0
                            && rho < 1.0
                            && a_val.is_finite()
                            && b_val.is_finite()
                            && b_val > 0.0)
                        {
                            pair_ok = false;
                            break;
                        }
                        let c_est = (sig * sig * rho) / (b_val * b_val);
                        if !c_est.is_finite() || c_est <= 0.0 {
                            pair_ok = false;
                            break;
                        }
                        let c = *scaling_factor.get_or_insert(c_est);
                        let want_a = sig * (1.0 - rho).sqrt();
                        let want_b = sig * (rho / c).sqrt();
                        if (a_val - want_a).abs() > 1e-11 * (1.0 + want_a.abs())
                            || (b_val - want_b).abs() > 1e-11 * (1.0 + want_b.abs())
                        {
                            pair_ok = false;
                            break;
                        }
                        for (ac, bc) in &extra_ab {
                            let ai = ac.eval_val(&u, &mut scratch);
                            let bi = bc.eval_val(&u, &mut scratch);
                            if (ai - a_val).abs() > 1e-11 * (1.0 + a_val.abs())
                                || (bi - b_val).abs() > 1e-11 * (1.0 + b_val.abs())
                            {
                                pair_ok = false;
                                break;
                            }
                        }
                        if !pair_ok {
                            break;
                        }
                        if !extra_bases.is_empty() {
                            let base0_val = beta0_c.eval_val(&u, &mut scratch);
                            for &(idx_i, ref base_ic) in &extra_bases {
                                let node_val = base_ic.eval_val(&u, &mut scratch);
                                let diff = node_val - base0_val;
                                if !diff.is_finite() {
                                    pair_ok = false;
                                    break;
                                }
                                if p_idx == 0 {
                                    offsets[idx_i] = diff;
                                } else if (diff - offsets[idx_i]).abs()
                                    > 1e-11 * (1.0 + offsets[idx_i].abs())
                                {
                                    pair_ok = false;
                                    break;
                                }
                            }
                            if !pair_ok {
                                break;
                            }
                        }
                    }
                    if pair_ok && let Some(c) = scaling_factor {
                        matched_pair = Some((s_expr.clone(), r_expr.clone(), c));
                        break 'pair_search;
                    }
                }
            }

            if let Some((sigma_expr, rho_expr, scaling_factor)) = matched_pair {
                if let Some(p) = prev_plate {
                    self.plate_indices.insert(reg_dim, p);
                } else {
                    self.plate_indices.remove(&reg_dim);
                }
                let likelihood = if let Some(obs_prec) = obs_prec_opt {
                    Bym2LikelihoodSpec::Gaussian {
                        y: y_vec,
                        offset: offsets,
                        obs_prec,
                    }
                } else {
                    Bym2LikelihoodSpec::PoissonLog {
                        y: y_vec,
                        offset: offsets,
                    }
                };
                return Some((
                    fidx,
                    beta0_c,
                    sigma_expr,
                    rho_expr,
                    scaling_factor,
                    likelihood,
                ));
            }
        }

        if let Some(p) = prev_plate {
            self.plate_indices.insert(reg_dim, p);
        } else {
            self.plate_indices.remove(&reg_dim);
        }
        None
    }

    /// Detect an uncollapsed latent-Gaussian GP / GMRF block with non-Gaussian observation
    /// likelihood (`f ~ mv_normal(μ(φ), K(φ))` or `mv_normal_chol(μ(φ), L(φ))`,
    /// `y | f, φ ~ L(y | f, φ)`) eligible for Cascade Layer-2 `ESS + ASIS` (`C3-A3`).
    ///
    /// Fails closed (`None`) whenever:
    /// - any factor carries an unsupported distribution modifier,
    /// - `dim_f < 4` or `dim_f > 512` or `dim_phi == 0` or `dim_phi > 8`,
    /// - the likelihood is conjugate Gaussian (owned by Pass-4 dense GP / `gp_collapse.rs`),
    /// - any extra factor touches `f`, or `phi_prior_graph` cannot be cleanly compiled.
    #[allow(clippy::too_many_lines)]
    fn detect_ess_asis_gp(
        &mut self,
        bijector_map: &BTreeMap<VarId, &BijectorKind>,
        expected_dim: usize,
    ) -> Option<EssAsisGpSpec> {
        const MIN_LATENT_DIM: usize = 4;
        const MAX_LATENT_DIM: usize = 512;
        const MAX_PHI_DIM: usize = 8;

        // Fail closed if any factor in the model carries an unsupported modifier.
        if self.density.factors.iter().any(|f| f.modifier.is_some()) {
            return None;
        }

        // Scan candidate 1D unconstrained `Real[N]` latent Gaussian fields `f`.
        for sv in &self.density.state_vars {
            if !matches!(sv.ty.support, Support::Real) || sv.ty.dims.len() != 1 {
                continue;
            }
            if let Some(bij) = bijector_map.get(&sv.id)
                && !matches!(bij, BijectorKind::Identity)
            {
                continue;
            }
            let f_dim = sv.ty.dims[0];
            let Some(&n_latent) = self.dim_sizes.get(&f_dim) else {
                continue;
            };
            if !(MIN_LATENT_DIM..=MAX_LATENT_DIM).contains(&n_latent) {
                continue;
            }
            let Some(d_phi) = expected_dim.checked_sub(n_latent) else {
                continue;
            };
            if d_phi == 0 || d_phi > MAX_PHI_DIM {
                continue;
            }
            let Some(f_tensor) = self.vars.get(&sv.id) else {
                continue;
            };
            if f_tensor.data.len() != n_latent {
                continue;
            }
            let mut latent_coords = Vec::with_capacity(n_latent);
            let mut ok_slots = true;
            for v in &f_tensor.data {
                if let FgVal::Pure(Expr::Slot(s)) = v {
                    latent_coords.push(*s);
                } else {
                    ok_slots = false;
                    break;
                }
            }
            if !ok_slots || latent_coords.len() != n_latent {
                continue;
            }
            let latent_set: BTreeSet<usize> = latent_coords.iter().copied().collect();
            if latent_set.len() != n_latent {
                continue;
            }
            let phi_coords: Vec<usize> = (0..expected_dim)
                .filter(|c| !latent_set.contains(c))
                .collect();
            if phi_coords.len() != d_phi {
                continue;
            }
            let phi_pos: BTreeMap<usize, usize> = phi_coords
                .iter()
                .enumerate()
                .map(|(k, &c)| (c, k))
                .collect();

            // 1. Find the unique `mv_normal` or `mv_normal_chol` latent prior factor on `sv.id`.
            let mut prior_match: Option<(usize, EssAsisPriorParam, ExprId, ExprId)> = None;
            let mut prior_conflict = false;
            for (fi, f) in self.density.factors.iter().enumerate() {
                if let FactorKind::Dist {
                    role: FactorRole::Latent,
                    family,
                    value,
                    args,
                } = &f.kind
                    && f.plates.is_empty()
                    && args.len() == 2
                    && extract_root_var_ref(self.density, *value) == Some(sv.id)
                {
                    let param = match family {
                        DistFamily::MvNormal => EssAsisPriorParam::Covariance,
                        DistFamily::MvNormalChol => EssAsisPriorParam::Cholesky,
                        _ => {
                            prior_conflict = true;
                            break;
                        }
                    };
                    if prior_match.is_some() {
                        prior_conflict = true;
                        break;
                    }
                    prior_match = Some((fi, param, args[0], args[1]));
                }
            }
            if prior_conflict {
                continue;
            }
            let Some((prior_fidx, prior_param, mean_id, mat_id)) = prior_match else {
                continue;
            };

            // 2. Lower prior mean `μ(φ)` depending solely on `phi_coords`.
            let Ok(mean_t) = self.lower_expr(mean_id) else {
                continue;
            };
            let mean_vals: Vec<Expr> = if mean_t.data.len() == 1 {
                let FgVal::Pure(e) = &mean_t.data[0] else {
                    continue;
                };
                let Some(remapped) = remap_pure_phi_expr(e, &phi_pos) else {
                    continue;
                };
                vec![remapped; n_latent]
            } else if mean_t.data.len() == n_latent {
                let mut out = Vec::with_capacity(n_latent);
                let mut ok = true;
                for v in &mean_t.data {
                    if let FgVal::Pure(e) = v
                        && let Some(remapped) = remap_pure_phi_expr(e, &phi_pos)
                    {
                        out.push(remapped);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                out
            } else {
                continue;
            };
            let mean_exprs: Vec<CompiledScalarExpr> = mean_vals
                .iter()
                .map(CompiledScalarExpr::from_expr)
                .collect();

            // 3. Match covariance `K(φ)` or Cholesky factor `L(φ)`.
            let Some(kernel) = self.match_ess_asis_kernel(mat_id, prior_param, n_latent, &phi_pos)
            else {
                continue;
            };

            // 4. Collect all other factors referencing `sv.id` — must be exactly one non-Gaussian
            //    observed likelihood factor!
            let touching_others: Vec<usize> = self
                .density
                .factors
                .iter()
                .enumerate()
                .filter_map(|(fi, f)| {
                    (fi != prior_fidx && factor_transitively_refs_any(self.density, f, &[sv.id]))
                        .then_some(fi)
                })
                .collect();
            if touching_others.len() != 1 {
                continue;
            }
            let lik_fidx = touching_others[0];
            let Some(likelihood) = self.match_ess_asis_likelihood(
                lik_fidx,
                f_dim,
                &latent_coords,
                &latent_set,
                &phi_pos,
            ) else {
                continue;
            };

            // 5. Build `phi_prior_graph` over `0..d_phi` from all `self.fg` factors disjoint from
            //    `latent_set` (captures both `φ` priors and Pass-6 support bijector Jacobians).
            let Some(phi_prior_graph) = build_phi_prior_graph(self.fg, &latent_set, &phi_pos)
            else {
                continue;
            };

            let spec = EssAsisGpSpec::new_unverified(
                n_latent,
                latent_coords,
                phi_coords,
                prior_param,
                mean_exprs,
                kernel,
                likelihood,
                phi_prior_graph,
                None,
                false,
                false,
            );
            if spec.is_valid_partition(expected_dim) && spec.validate_expr_tapes() {
                return Some(spec);
            }
        }
        None
    }

    /// Resolve a deterministic alias chain `Atom::Ref(dv)` -> `dv.init` to inspect its
    /// underlying `LinOp` / `Map` expression tree.
    fn unwrap_det_expr(&self, mut expr_id: ExprId) -> ExprId {
        for _ in 0..16 {
            let Some(node) = self.density.exprs.get(expr_id) else {
                break;
            };
            if let ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } = node.kind
                && let Some(dv) = self.density.deterministic_vars.iter().find(|d| d.id == vid)
                && let Some(init) = dv.init
            {
                expr_id = init;
                continue;
            }
            break;
        }
        expr_id
    }

    /// Match a constant nonnegative diagonal jitter vector of length `n_latent` from a
    /// `LinOp::Diag` expression.
    fn match_const_diag_jitter(&mut self, diag_id: ExprId, n_latent: usize) -> Option<Vec<f64>> {
        let t = self.lower_expr(diag_id).ok()?;
        if t.data.len() == 1 {
            let j = t.data[0].as_const()?;
            (j.is_finite() && j >= 0.0).then(|| vec![j; n_latent])
        } else if t.data.len() == n_latent {
            let mut out = Vec::with_capacity(n_latent);
            for v in &t.data {
                let j = v.as_const()?;
                if !j.is_finite() || j < 0.0 {
                    return None;
                }
                out.push(j);
            }
            Some(out)
        } else {
            None
        }
    }

    /// Build a `LinOp::Kernel` + additive diagonal jitter into [`EssAsisKernelSpec`].
    fn build_ess_asis_linop_kernel(
        &mut self,
        kernel: GpKernel,
        inputs_id: ExprId,
        params: &[ExprId],
        diag_jitter: Vec<f64>,
        n_latent: usize,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisKernelSpec> {
        if params.len() != 2 {
            return None;
        }
        let amp_t = self.lower_expr(params[0]).ok()?;
        let ell_t = self.lower_expr(params[1]).ok()?;
        if amp_t.data.len() != 1 || ell_t.data.len() != 1 {
            return None;
        }
        let (FgVal::Pure(amp_e), FgVal::Pure(ell_e)) = (&amp_t.data[0], &ell_t.data[0]) else {
            return None;
        };
        let amp_phi = remap_pure_phi_expr(amp_e, phi_pos)?;
        let ell_phi = remap_pure_phi_expr(ell_e, phi_pos)?;
        let amplitude_expr = CompiledScalarExpr::from_expr(&amp_phi);
        let length_scale_expr = CompiledScalarExpr::from_expr(&ell_phi);

        let inp_t = self.lower_expr(inputs_id).ok()?;
        let (rows, cols) = match inp_t.shape.as_slice() {
            [r] if *r == n_latent => (*r, 1_usize),
            [r, c] if *r == n_latent && *c >= 1 => (*r, *c),
            _ => return None,
        };
        let mut coords = Vec::with_capacity(rows * cols);
        for v in &inp_t.data {
            let x = v.as_const()?;
            if !x.is_finite() {
                return None;
            }
            coords.push(x);
        }
        let mut sq_dist = vec![0.0_f64; n_latent * n_latent];
        for i in 0..n_latent {
            for j in 0..i {
                let mut s2 = 0.0_f64;
                for k in 0..cols {
                    let d = coords[i * cols + k] - coords[j * cols + k];
                    s2 += d * d;
                }
                sq_dist[i * n_latent + j] = s2;
                sq_dist[j * n_latent + i] = s2;
            }
        }
        match kernel {
            GpKernel::Rbf => Some(EssAsisKernelSpec::Rbf {
                sq_dist,
                diag_jitter,
                amplitude_expr,
                length_scale_expr,
            }),
            GpKernel::Matern32 => {
                let dist = sq_dist.into_iter().map(f64::sqrt).collect();
                Some(EssAsisKernelSpec::Matern32 {
                    dist,
                    diag_jitter,
                    amplitude_expr,
                    length_scale_expr,
                })
            }
            GpKernel::Matern52 => {
                let dist = sq_dist.into_iter().map(f64::sqrt).collect();
                Some(EssAsisKernelSpec::Matern52 {
                    dist,
                    diag_jitter,
                    amplitude_expr,
                    length_scale_expr,
                })
            }
            _ => None,
        }
    }

    /// Match a GP covariance or Cholesky factor expression into [`EssAsisKernelSpec`].
    #[allow(clippy::too_many_lines)]
    fn match_ess_asis_kernel(
        &mut self,
        raw_mat_id: ExprId,
        prior_param: EssAsisPriorParam,
        n_latent: usize,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisKernelSpec> {
        let mat_id = self.unwrap_det_expr(raw_mat_id);
        let node = self.density.exprs.get(mat_id)?.clone();

        match prior_param {
            EssAsisPriorParam::Covariance => {
                // Case A: `LinOp::Kernel` or `LinOp::Sum([Kernel, Diag])`.
                if let ExprKind::LinOp(lo) = &node.kind {
                    match lo {
                        LinOp::Kernel {
                            kernel,
                            inputs,
                            params,
                            ..
                        } => {
                            return self.build_ess_asis_linop_kernel(
                                *kernel,
                                *inputs,
                                params,
                                vec![0.0; n_latent],
                                n_latent,
                                phi_pos,
                            );
                        }
                        LinOp::Sum(ops) => {
                            let mut kern: Option<(GpKernel, ExprId, Vec<ExprId>)> = None;
                            let mut jitter = vec![0.0_f64; n_latent];
                            let mut ok = true;
                            for op in ops {
                                match op {
                                    LinOp::Kernel {
                                        kernel,
                                        inputs,
                                        params,
                                        ..
                                    } if kern.is_none() => {
                                        kern = Some((*kernel, *inputs, params.clone()));
                                    }
                                    LinOp::Diag { diag, .. } => {
                                        let Some(jv) =
                                            self.match_const_diag_jitter(*diag, n_latent)
                                        else {
                                            ok = false;
                                            break;
                                        };
                                        for (dst, val) in jitter.iter_mut().zip(jv) {
                                            *dst += val;
                                        }
                                    }
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok && let Some((k, inp, params)) = kern {
                                return self.build_ess_asis_linop_kernel(
                                    k, inp, &params, jitter, n_latent, phi_pos,
                                );
                            }
                        }
                        LinOp::Scale { scalar, op } => {
                            if let LinOp::Dense { matrix, .. } = op.as_ref() {
                                return self.match_scaled_base_matrix(
                                    *scalar,
                                    *matrix,
                                    vec![0.0; n_latent],
                                    false,
                                    n_latent,
                                    phi_pos,
                                );
                            }
                        }
                        _ => {}
                    }
                }
                // Case B: `MapOp::Add(k_expr, diag_expr)` where one operand is `LinOp::Kernel`
                // and the other is `LinOp::Diag`.
                if let ExprKind::Map {
                    op: MapOp::Add,
                    args,
                } = &node.kind
                    && args.len() == 2
                {
                    let a0 = self.unwrap_det_expr(args[0]);
                    let a1 = self.unwrap_det_expr(args[1]);
                    let k0 = self.density.exprs.get(a0).map(|n| n.kind.clone());
                    let k1 = self.density.exprs.get(a1).map(|n| n.kind.clone());
                    match (k0, k1) {
                        (
                            Some(ExprKind::LinOp(LinOp::Kernel {
                                kernel,
                                inputs,
                                params,
                                ..
                            })),
                            Some(ExprKind::LinOp(LinOp::Diag { diag, .. })),
                        )
                        | (
                            Some(ExprKind::LinOp(LinOp::Diag { diag, .. })),
                            Some(ExprKind::LinOp(LinOp::Kernel {
                                kernel,
                                inputs,
                                params,
                                ..
                            })),
                        ) => {
                            let jitter = self.match_const_diag_jitter(diag, n_latent)?;
                            return self.build_ess_asis_linop_kernel(
                                kernel, inputs, &params, jitter, n_latent, phi_pos,
                            );
                        }
                        _ => {}
                    }
                }
                // Case C: `MapOp::Mul(scale, const_mat)` for scaled constant covariance.
                if let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &node.kind
                    && args.len() == 2
                {
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[0],
                        args[1],
                        vec![0.0; n_latent],
                        false,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[1],
                        args[0],
                        vec![0.0; n_latent],
                        false,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                }
                None
            }
            EssAsisPriorParam::Cholesky => {
                // `scale(φ) * L_0` or `LinOp::Scale(scale, Dense(L_0))` or constant `L_0`.
                if let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &node.kind
                    && args.len() == 2
                {
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[0],
                        args[1],
                        vec![0.0; n_latent],
                        true,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                    if let Some(spec) = self.match_scaled_base_matrix(
                        args[1],
                        args[0],
                        vec![0.0; n_latent],
                        true,
                        n_latent,
                        phi_pos,
                    ) {
                        return Some(spec);
                    }
                }
                if let ExprKind::LinOp(LinOp::Scale { scalar, op }) = &node.kind
                    && let LinOp::Dense { matrix, .. } = op.as_ref()
                {
                    return self.match_scaled_base_matrix(
                        *scalar,
                        *matrix,
                        vec![0.0; n_latent],
                        true,
                        n_latent,
                        phi_pos,
                    );
                }
                None
            }
        }
    }

    fn match_scaled_base_matrix(
        &mut self,
        scale_id: ExprId,
        mat_id: ExprId,
        diag_jitter: Vec<f64>,
        is_cholesky: bool,
        n_latent: usize,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisKernelSpec> {
        let s_t = self.lower_expr(scale_id).ok()?;
        let m_t = self.lower_expr(mat_id).ok()?;
        if s_t.data.len() != 1 || m_t.shape != [n_latent, n_latent] {
            return None;
        }
        let FgVal::Pure(se) = &s_t.data[0] else {
            return None;
        };
        let scale_phi = remap_pure_phi_expr(se, phi_pos)?;
        let mut base_matrix = Vec::with_capacity(n_latent * n_latent);
        for v in &m_t.data {
            let x = v.as_const()?;
            if !x.is_finite() {
                return None;
            }
            base_matrix.push(x);
        }
        if is_cholesky {
            for i in 0..n_latent {
                if base_matrix[i * n_latent + i] <= 0.0
                    || !base_matrix[i * n_latent + i].is_finite()
                {
                    return None;
                }
                for j in (i + 1)..n_latent {
                    if base_matrix[i * n_latent + j].abs() > 1e-12 {
                        return None;
                    }
                }
            }
        }
        Some(EssAsisKernelSpec::ScaledBaseMatrix {
            base_matrix,
            diag_jitter,
            scale_expr: CompiledScalarExpr::from_expr(&scale_phi),
            is_cholesky,
        })
    }

    /// Match a non-Gaussian observed likelihood `y | f, φ ~ L(y | f, φ)` on `f`.
    #[allow(clippy::too_many_lines)]
    fn match_ess_asis_likelihood(
        &mut self,
        lik_fidx: usize,
        f_dim: DimId,
        latent_coords: &[usize],
        latent_set: &BTreeSet<usize>,
        phi_pos: &BTreeMap<usize, usize>,
    ) -> Option<EssAsisLikelihoodSpec> {
        let f = self.density.factors[lik_fidx].clone();
        if f.modifier.is_some() {
            return None;
        }
        let FactorKind::Dist {
            role: FactorRole::Observed,
            family,
            value,
            args,
        } = &f.kind
        else {
            return None;
        };
        if !matches!(
            family,
            DistFamily::PoissonLog
                | DistFamily::BernoulliLogit
                | DistFamily::BinomialLogit
                | DistFamily::StudentT
        ) {
            return None;
        }
        let n = latent_coords.len();
        let is_plated = if f.plates.is_empty() {
            false
        } else if f.plates.len() == 1 && f.plates[0] == f_dim {
            true
        } else {
            return None;
        };

        // Helper to lower a scalar-per-site (plated) or length-N (vectorized) argument.
        let lower_site_vec = |ctx: &mut Self, expr_id: ExprId| -> Option<Vec<FgVal>> {
            if is_plated {
                let prev = ctx.plate_indices.get(&f_dim).copied();
                let mut out = Vec::with_capacity(n);
                let mut ok = true;
                for i in 0..n {
                    ctx.plate_indices.insert(f_dim, i);
                    match ctx.lower_expr(expr_id) {
                        Ok(t) if t.data.len() == 1 => out.push(t.data[0].clone()),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if let Some(p) = prev {
                    ctx.plate_indices.insert(f_dim, p);
                } else {
                    ctx.plate_indices.remove(&f_dim);
                }
                ok.then_some(out)
            } else {
                let t = ctx.lower_expr(expr_id).ok()?;
                if t.data.len() == n {
                    Some(t.data)
                } else if t.data.len() == 1 {
                    Some(vec![t.data[0].clone(); n])
                } else {
                    None
                }
            }
        };

        let y_vals = lower_site_vec(self, *value)?;
        let mut y = Vec::with_capacity(n);
        for v in &y_vals {
            let yv = v.as_const()?;
            if !yv.is_finite() {
                return None;
            }
            y.push(yv);
        }

        // Extract `eta[i] = offset[i] + shared_shift(φ) + 1.0 * f[i]`.
        let extract_etas = |eta_vals: &[FgVal]| -> Option<(Vec<f64>, Option<CompiledScalarExpr>)> {
            let mut offsets = Vec::with_capacity(n);
            let mut shared_shift: Option<Option<Expr>> = None;
            for (i, v) in eta_vals.iter().enumerate() {
                let FgVal::Pure(e) = v else {
                    return None;
                };
                let (off_i, shift_i) =
                    extract_unit_f_linear_predictor(e, latent_coords[i], latent_set, phi_pos)?;
                offsets.push(off_i);
                match &shared_shift {
                    None => shared_shift = Some(shift_i),
                    Some(prev) if prev == &shift_i => {}
                    Some(_) => return None,
                }
            }
            let shift_expr = shared_shift
                .flatten()
                .map(|e| CompiledScalarExpr::from_expr(&e));
            Some((offsets, shift_expr))
        };

        match family {
            DistFamily::PoissonLog if args.len() == 1 => {
                if y.iter().any(|&c| c < 0.0 || c.fract() != 0.0) {
                    return None;
                }
                let eta_vals = lower_site_vec(self, args[0])?;
                let (log_offset, linear_shift_expr) = extract_etas(&eta_vals)?;
                Some(EssAsisLikelihoodSpec::PoissonLog {
                    counts: y,
                    log_offset,
                    linear_shift_expr,
                })
            }
            DistFamily::BernoulliLogit if args.len() == 1 => {
                if y.iter().any(|&c| c != 0.0 && (c - 1.0).abs() != 0.0) {
                    return None;
                }
                let eta_vals = lower_site_vec(self, args[0])?;
                let (offset, linear_shift_expr) = extract_etas(&eta_vals)?;
                Some(EssAsisLikelihoodSpec::BernoulliLogit {
                    y,
                    offset,
                    linear_shift_expr,
                })
            }
            DistFamily::BinomialLogit if args.len() == 2 => {
                let n_vals = lower_site_vec(self, args[0])?;
                let mut trials = Vec::with_capacity(n);
                for (i, v) in n_vals.iter().enumerate() {
                    let tv = v.as_const()?;
                    if !tv.is_finite() || tv < 0.0 || tv.fract() != 0.0 || y[i] < 0.0 || y[i] > tv {
                        return None;
                    }
                    trials.push(tv);
                }
                let eta_vals = lower_site_vec(self, args[1])?;
                let (offset, linear_shift_expr) = extract_etas(&eta_vals)?;
                Some(EssAsisLikelihoodSpec::BinomialLogit {
                    successes: y,
                    trials,
                    offset,
                    linear_shift_expr,
                })
            }
            DistFamily::StudentT if args.len() == 3 => {
                let df_vals = lower_site_vec(self, args[0])?;
                let loc_vals = lower_site_vec(self, args[1])?;
                let scale_vals = lower_site_vec(self, args[2])?;
                let (offset, linear_shift_expr) = extract_etas(&loc_vals)?;
                let df_phi = extract_shared_phi_scalar(&df_vals, phi_pos)?;
                let scale_phi = extract_shared_phi_scalar(&scale_vals, phi_pos)?;
                Some(EssAsisLikelihoodSpec::StudentT {
                    y,
                    offset,
                    df_expr: CompiledScalarExpr::from_expr(&df_phi),
                    scale_expr: CompiledScalarExpr::from_expr(&scale_phi),
                    linear_shift_expr,
                })
            }
            _ => None,
        }
    }
}

/// Strip assert guards and remap every slot of `expr` into `0..d_phi` via `phi_pos`, returning
/// `None` if `expr` references any coordinate outside `phi_pos`.
fn remap_pure_phi_expr(expr: &Expr, phi_pos: &BTreeMap<usize, usize>) -> Option<Expr> {
    let clean = strip_assert_guards(expr);
    let mut slots = Vec::new();
    clean.collect_slots(&mut slots);
    if !slots.iter().all(|s| phi_pos.contains_key(s)) {
        return None;
    }
    Some(clean.map_slots(&|s| phi_pos[&s]))
}

/// Verify all elements of `vals` are identical pure `φ`-only expressions and return the
/// remapped `0..d_phi` expression.
fn extract_shared_phi_scalar(vals: &[FgVal], phi_pos: &BTreeMap<usize, usize>) -> Option<Expr> {
    let FgVal::Pure(first_e) = vals.first()? else {
        return None;
    };
    let first = remap_pure_phi_expr(first_e, phi_pos)?;
    for v in &vals[1..] {
        let FgVal::Pure(e) = v else {
            return None;
        };
        if remap_pure_phi_expr(e, phi_pos)? != first {
            return None;
        }
    }
    Some(first)
}

/// Match `expr == const_offset + optional_phi_shift(φ) + 1.0 * Slot(f_slot)` with zero
/// dependence on any other latent slot in `latent_set`.
fn extract_unit_f_linear_predictor(
    expr: &Expr,
    f_slot: usize,
    latent_set: &BTreeSet<usize>,
    phi_pos: &BTreeMap<usize, usize>,
) -> Option<(f64, Option<Expr>)> {
    let clean = strip_assert_guards(expr);
    let mut const_offset = 0.0_f64;
    let mut f_coeff = 0.0_f64;
    let mut phi_terms: Vec<Expr> = Vec::new();
    let mut stack: Vec<(bool, &Expr)> = vec![(false, &clean)];
    while let Some((neg, cur)) = stack.pop() {
        match cur {
            Expr::Const(c) => {
                const_offset += if neg { -*c } else { *c };
            }
            Expr::Un(UnOp::AssertPosFinite, _) => {}
            Expr::Un(UnOp::Neg, a) => stack.push((!neg, a)),
            Expr::Bin(BinOp::Add, a, b) => {
                stack.push((neg, b));
                stack.push((neg, a));
            }
            Expr::Bin(BinOp::Sub, a, b) => {
                stack.push((!neg, b));
                stack.push((neg, a));
            }
            Expr::Slot(s) if *s == f_slot => {
                f_coeff += if neg { -1.0 } else { 1.0 };
            }
            other => {
                if let Some(c) = eval_slot_free_const(other) {
                    const_offset += if neg { -c } else { c };
                } else {
                    let mut slots = Vec::new();
                    other.collect_slots(&mut slots);
                    if slots.iter().any(|s| latent_set.contains(s)) {
                        return None;
                    }
                    let remapped = remap_pure_phi_expr(other, phi_pos)?;
                    phi_terms.push(if neg { -remapped } else { remapped });
                }
            }
        }
    }
    if (f_coeff - 1.0).abs() > 1e-12 || !const_offset.is_finite() {
        return None;
    }
    let shift = if phi_terms.is_empty() {
        None
    } else {
        let mut it = phi_terms.into_iter();
        let first = it.next()?;
        Some(it.fold(first, |acc, e| acc + e))
    };
    Some((const_offset, shift))
}

/// Reconstruct an [`Expr`] from a [`LocalTape`] node id, remapping slots via `phi_pos`.
fn tape_node_to_phi_expr(
    tape: &LocalTape,
    root: u32,
    phi_pos: &BTreeMap<usize, usize>,
) -> Option<Expr> {
    fn rec(
        tape: &LocalTape,
        idx: usize,
        phi_pos: &BTreeMap<usize, usize>,
        built: &mut [Option<Expr>],
    ) -> Option<Expr> {
        if let Some(e) = &built[idx] {
            return Some(e.clone());
        }
        let expr = match tape.nodes[idx] {
            TNode::Const(c) => Expr::Const(c),
            TNode::Slot(s) => Expr::Slot(*phi_pos.get(&s)?),
            TNode::Hole => return None,
            TNode::Un(op, a) => Expr::Un(
                op,
                std::sync::Arc::new(rec(tape, a as usize, phi_pos, built)?),
            ),
            TNode::Bin(op, a, b) => Expr::Bin(
                op,
                std::sync::Arc::new(rec(tape, a as usize, phi_pos, built)?),
                std::sync::Arc::new(rec(tape, b as usize, phi_pos, built)?),
            ),
        };
        built[idx] = Some(expr.clone());
        Some(expr)
    }
    let mut built: Vec<Option<Expr>> = vec![None; tape.nodes.len()];
    rec(tape, root as usize, phi_pos, &mut built)
}

/// Build the `φ`-only prior `FactorGraph` over `0..d_phi` from `fg`, verifying compilation.
fn build_phi_prior_graph(
    fg: &FactorGraph,
    latent_set: &BTreeSet<usize>,
    phi_pos: &BTreeMap<usize, usize>,
) -> Option<FactorGraph> {
    let d_phi = phi_pos.len();
    let mut out = FactorGraph::new();
    out.add_block("phi", VarType::Continuous, &[d_phi], false)
        .ok()?;
    for f in fg.factors() {
        if f.scope.iter().any(|c| latent_set.contains(c)) {
            continue;
        }
        if matches!(
            f.kind,
            IrFactorKind::OpaqueLeaf(_) | IrFactorKind::CompiledOpaque(_)
        ) {
            return None;
        }
        let mut mapped_args = Vec::with_capacity(f.args.len());
        for &arg in &f.args {
            mapped_args.push(tape_node_to_phi_expr(&f.tape, arg, phi_pos)?);
        }
        out.add_factor(f.label.clone(), f.kind.clone(), &mapped_args)
            .ok()?;
    }
    CompiledDensity::compile(&out).ok()?;
    Some(out)
}

/// Iteratively decompose a linear combination of unconstrained slots (ignoring zero-valued
/// `AssertPosFinite` guards). Returns `None` if any non-linear or opaque operation is found.
fn decompose_linear_slots_iter(root: &Expr) -> Option<(f64, BTreeMap<usize, f64>)> {
    let mut const_acc = 0.0_f64;
    let mut coeffs: BTreeMap<usize, f64> = BTreeMap::new();
    let mut stack: Vec<(f64, &Expr)> = vec![(1.0, root)];
    let mut steps = 0usize;
    while let Some((scale, expr)) = stack.pop() {
        steps += 1;
        if steps > 200_000 || !scale.is_finite() {
            return None;
        }
        if scale == 0.0 {
            continue;
        }
        match expr {
            Expr::Const(c) => {
                if !c.is_finite() {
                    return None;
                }
                const_acc += scale * c;
            }
            Expr::Slot(s) => {
                *coeffs.entry(*s).or_insert(0.0) += scale;
            }
            Expr::Un(UnOp::AssertPosFinite, _) => {}
            Expr::Un(UnOp::Neg, a) => stack.push((-scale, a)),
            Expr::Bin(BinOp::Add, a, b) => {
                stack.push((scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Sub, a, b) => {
                stack.push((-scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Mul, a, b) => {
                if let Some(c) = eval_slot_free_const(a) {
                    stack.push((scale * c, b));
                } else {
                    let c = eval_slot_free_const(b)?;
                    stack.push((scale * c, a));
                }
            }
            Expr::Bin(BinOp::Div, a, b) => {
                let c = eval_slot_free_const(b)?;
                if !c.is_finite() || c == 0.0 {
                    return None;
                }
                stack.push((scale / c, a));
            }
            _ => return None,
        }
    }
    coeffs.retain(|_, v| *v != 0.0);
    if !const_acc.is_finite() || coeffs.values().any(|v| !v.is_finite()) {
        return None;
    }
    Some((const_acc, coeffs))
}

/// Match `c * (phi[u] - phi[v])` with `u < v` and nonzero `c`. Returns `(u, v, c)`.
fn match_phi_pair_diff(
    expr: &Expr,
    phi_slot_to_node: &BTreeMap<usize, usize>,
) -> Option<(usize, usize, f64)> {
    let (const_acc, coeffs) = decompose_linear_slots_iter(expr)?;
    if const_acc.abs() > 1e-12 || coeffs.len() != 2 {
        return None;
    }
    let mut it = coeffs.into_iter();
    let (s1, c1) = it.next()?;
    let (s2, c2) = it.next()?;
    let &n1 = phi_slot_to_node.get(&s1)?;
    let &n2 = phi_slot_to_node.get(&s2)?;
    if n1 == n2 || c1 == 0.0 || (c1 + c2).abs() > 1e-11 * c1.abs() {
        return None;
    }
    if n1 < n2 {
        Some((n1, n2, c1))
    } else {
        Some((n2, n1, c2))
    }
}

/// Iteratively extract pairwise ICAR edge terms `-0.5 * w * (phi[u] - phi[v])^2` from a
/// potential expression `expr`, failing closed on any non-Laplacian term.
fn extract_icar_potential_edges(
    root: &Expr,
    phi_slot_to_node: &BTreeMap<usize, usize>,
    edges: &mut BTreeMap<(usize, usize), f64>,
) -> bool {
    let mut stack: Vec<(f64, &Expr)> = vec![(1.0, root)];
    let mut steps = 0usize;
    let mut found_any = false;
    while let Some((scale, expr)) = stack.pop() {
        steps += 1;
        if steps > 400_000 || !scale.is_finite() {
            return false;
        }
        if scale == 0.0 {
            continue;
        }
        match expr {
            Expr::Un(UnOp::AssertPosFinite, _) => {}
            Expr::Un(UnOp::Neg, a) => stack.push((-scale, a)),
            Expr::Bin(BinOp::Add, a, b) => {
                stack.push((scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Sub, a, b) => {
                stack.push((-scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Mul, a, b) => {
                if let Some(c) = eval_slot_free_const(a) {
                    stack.push((scale * c, b));
                } else if let Some(c) = eval_slot_free_const(b) {
                    stack.push((scale * c, a));
                } else if let (Some((u1, v1, c1)), Some((u2, v2, c2))) = (
                    match_phi_pair_diff(a, phi_slot_to_node),
                    match_phi_pair_diff(b, phi_slot_to_node),
                ) {
                    if u1 != u2 || v1 != v2 {
                        return false;
                    }
                    let w = -2.0 * scale * c1 * c2;
                    if !w.is_finite() || w <= 0.0 {
                        return false;
                    }
                    *edges.entry((u1, v1)).or_insert(0.0) += w;
                    found_any = true;
                } else {
                    return false;
                }
            }
            Expr::Bin(BinOp::Div, a, b) => {
                let Some(c) = eval_slot_free_const(b).filter(|x| x.is_finite() && *x != 0.0) else {
                    return false;
                };
                stack.push((scale / c, a));
            }
            Expr::Un(UnOp::Square | UnOp::PowI(2), inner) => {
                let Some((u, v, c)) = match_phi_pair_diff(inner, phi_slot_to_node) else {
                    return false;
                };
                let w = -2.0 * scale * c * c;
                if !w.is_finite() || w <= 0.0 {
                    return false;
                }
                *edges.entry((u, v)).or_insert(0.0) += w;
                found_any = true;
            }
            _ => return false,
        }
    }
    found_any
}

/// Match `c_sum * sum_{i=0}^{N-1} phi[i]` with uniform nonzero `c_sum` across all `N` nodes.
fn match_uniform_phi_sum(
    expr: &Expr,
    n_nodes: usize,
    phi_slot_to_node: &BTreeMap<usize, usize>,
) -> Option<f64> {
    let (const_acc, coeffs) = decompose_linear_slots_iter(expr)?;
    if const_acc.abs() > 1e-12 || coeffs.len() != n_nodes {
        return None;
    }
    let mut ref_c: Option<f64> = None;
    for (slot, c) in coeffs {
        if !phi_slot_to_node.contains_key(&slot) || c == 0.0 {
            return None;
        }
        match ref_c {
            None => ref_c = Some(c),
            Some(rc) if (c - rc).abs() <= 1e-11 * rc.abs() => {}
            _ => return None,
        }
    }
    ref_c
}

/// Match `const - 0.5 * kappa * (sum phi)^2` potential factor, returning `Some(kappa > 0)`.
fn match_soft_sum_potential(
    root: &Expr,
    n_nodes: usize,
    phi_slot_to_node: &BTreeMap<usize, usize>,
) -> Option<f64> {
    let (_const_part, rem) = split_const_and_residual(root);
    let mut scale = 1.0_f64;
    let mut cur = &rem;
    loop {
        match cur {
            Expr::Un(UnOp::Neg, a) => {
                scale = -scale;
                cur = a;
            }
            Expr::Bin(BinOp::Mul, a, b) => {
                if let Some(c) = eval_slot_free_const(a) {
                    scale *= c;
                    cur = b;
                } else if let Some(c) = eval_slot_free_const(b) {
                    scale *= c;
                    cur = a;
                } else {
                    let c1 = match_uniform_phi_sum(a, n_nodes, phi_slot_to_node)?;
                    let c2 = match_uniform_phi_sum(b, n_nodes, phi_slot_to_node)?;
                    let kappa = -2.0 * scale * c1 * c2;
                    return (kappa.is_finite() && kappa > 0.0).then_some(kappa);
                }
            }
            Expr::Bin(BinOp::Div, a, b) => {
                let c = eval_slot_free_const(b)?;
                if !c.is_finite() || c == 0.0 {
                    return None;
                }
                scale /= c;
                cur = a;
            }
            Expr::Un(UnOp::Square | UnOp::PowI(2), inner) => {
                let c = match_uniform_phi_sum(inner, n_nodes, phi_slot_to_node)?;
                let kappa = -2.0 * scale * c * c;
                return (kappa.is_finite() && kappa > 0.0).then_some(kappa);
            }
            _ => return None,
        }
    }
}

/// Evaluate an expression to a finite constant iff it references zero unconstrained slots.
fn eval_slot_free_const(expr: &Expr) -> Option<f64> {
    let mut slots = Vec::new();
    expr.collect_slots(&mut slots);
    if !slots.is_empty() {
        return None;
    }
    let val = expr.eval_f64(&|_| 0.0);
    val.is_finite().then_some(val)
}

/// Split an expression into its top-level additive constant and remaining non-constant expression.
fn split_const_and_residual(expr: &Expr) -> (f64, Expr) {
    let mut const_sum = 0.0_f64;
    let mut non_const: Vec<Expr> = Vec::new();
    let mut stack: Vec<(bool, &Expr)> = vec![(false, expr)];
    while let Some((neg, cur)) = stack.pop() {
        match cur {
            Expr::Const(c) => {
                const_sum += if neg { -*c } else { *c };
            }
            Expr::Un(UnOp::AssertPosFinite, _) => {}
            Expr::Un(UnOp::Neg, a) => stack.push((!neg, a)),
            Expr::Bin(BinOp::Add, a, b) => {
                stack.push((neg, b));
                stack.push((neg, a));
            }
            Expr::Bin(BinOp::Sub, a, b) => {
                stack.push((!neg, b));
                stack.push((neg, a));
            }
            other => {
                if let Some(c) = eval_slot_free_const(other) {
                    const_sum += if neg { -c } else { c };
                } else {
                    let e = if neg { -other.clone() } else { other.clone() };
                    non_const.push(e);
                }
            }
        }
    }
    let rem = if non_const.is_empty() {
        Expr::c(0.0)
    } else {
        let mut it = non_const.into_iter();
        let first = it.next().unwrap_or_else(|| Expr::c(0.0));
        it.fold(first, |acc, e| acc + e)
    };
    (const_sum, rem)
}

/// Returns `true` iff `factor` transitively references any `VarId` in `targets` (through
/// `deterministic_vars` definitions as well).
fn factor_transitively_refs_any(
    density: &Density<numenomics_model::Constrained>,
    factor: &Factor,
    targets: &[VarId],
) -> bool {
    let det_inits: BTreeMap<VarId, ExprId> = density
        .deterministic_vars
        .iter()
        .filter_map(|dv| dv.init.map(|e| (dv.id, e)))
        .collect();
    let mut expr_stack: Vec<ExprId> = Vec::new();
    match &factor.kind {
        FactorKind::Dist { value, args, .. } => {
            expr_stack.push(*value);
            expr_stack.extend(args.iter().copied());
        }
        FactorKind::Potential { expr: log_p, .. } => expr_stack.push(*log_p),
        FactorKind::LogQuad { .. } | FactorKind::Table { .. } => return true,
    }
    if let Some(m) = &factor.modifier {
        let mut mod_stack = vec![m];
        while let Some(cur) = mod_stack.pop() {
            match cur {
                DistModifier::Trunc(b) | DistModifier::Cens(b) => {
                    expr_stack.extend(b.exprs());
                }
                DistModifier::Mi { is_missing } => expr_stack.push(*is_missing),
                DistModifier::Weight(w) => expr_stack.push(*w),
                DistModifier::Chain(ms) => mod_stack.extend(ms.iter()),
            }
        }
    }

    let mut visited_exprs: BTreeSet<ExprId> = BTreeSet::new();
    let mut visited_dets: BTreeSet<VarId> = BTreeSet::new();
    while let Some(eid) = expr_stack.pop() {
        if !visited_exprs.insert(eid) {
            continue;
        }
        let Some(node) = density.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if targets.contains(vid) {
                    return true;
                }
                if let Some(&init_e) = det_inits.get(vid)
                    && visited_dets.insert(*vid)
                {
                    expr_stack.push(init_e);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                expr_stack.extend(args.iter().copied());
            }
            ExprKind::Call { kernel, args } => {
                expr_stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = density.user_ode(ode_id)
                {
                    expr_stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = density.user_algebra(alg_id)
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
                for &(e, _) in inputs {
                    expr_stack.push(e);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                expr_stack.push(*init);
                expr_stack.push(*body);
            }
            ExprKind::LinOp(lo) => lo.collect_exprs(&mut expr_stack),
        }
    }
    false
}

/// Bounded structural equality between `a` and `b` after remapping `Slot(from_slot)` in `a` to
/// `Slot(to_slot)` in `b`. Returns `false` if structurally unequal or if the node budget runs out.
fn expr_eq_remapped_slot(
    a: &Expr,
    b: &Expr,
    from_slot: usize,
    to_slot: usize,
    budget: &mut usize,
) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    match (a, b) {
        (Expr::Const(x), Expr::Const(y)) => x.to_bits() == y.to_bits(),
        (Expr::Slot(sa), Expr::Slot(sb)) => {
            if *sa == from_slot {
                *sb == to_slot
            } else {
                *sa == *sb && *sb != to_slot
            }
        }
        (Expr::Hole, Expr::Hole) => true,
        (Expr::Un(op_a, ca), Expr::Un(op_b, cb)) => {
            op_a == op_b && expr_eq_remapped_slot(ca, cb, from_slot, to_slot, budget)
        }
        (Expr::Bin(op_a, la, ra), Expr::Bin(op_b, lb, rb)) => {
            op_a == op_b
                && expr_eq_remapped_slot(la, lb, from_slot, to_slot, budget)
                && expr_eq_remapped_slot(ra, rb, from_slot, to_slot, budget)
        }
        _ => false,
    }
}

/// Strip zero-valued domain guards (`AssertFinite`, `AssertPosFinite`, `AssertNonNegFinite`,
/// `AssertUnitOpen`) from an [`Expr`] so algebraic affine decomposition sees the underlying
/// smooth expression.
fn strip_assert_guards(expr: &Expr) -> Expr {
    match expr {
        Expr::Const(_) | Expr::Slot(_) | Expr::Hole => expr.clone(),
        Expr::Un(UnOp::AssertPosFinite, _) => Expr::c(0.0),
        Expr::Un(op, a) => strip_assert_guards(a).apply(*op),
        Expr::Bin(BinOp::Add, a, b) => {
            let sa = strip_assert_guards(a);
            let sb = strip_assert_guards(b);
            if sa.as_const() == Some(0.0) {
                sb
            } else if sb.as_const() == Some(0.0) {
                sa
            } else {
                sa + sb
            }
        }
        Expr::Bin(op, a, b) => {
            let sa = strip_assert_guards(a);
            let sb = strip_assert_guards(b);
            match op {
                BinOp::Add => sa + sb,
                BinOp::Sub => sa - sb,
                BinOp::Mul => sa * sb,
                BinOp::Div => sa / sb,
                BinOp::LogAddExp => sa.log_add_exp(sb),
                BinOp::LogDiffExp => sa.log_diff_exp(sb),
                BinOp::Max => sa.fmax(sb),
                BinOp::Min => sa.fmin(sb),
                BinOp::Log1pSqDiv => sa.log1p_sq_div(sb),
            }
        }
    }
}

/// Recognize smooth `min` / `max` patterns inside dynamic `select(lhs cmp rhs, te, ee)`,
/// including 3-way `select(a > b, max(a, c), max(b, c))` -> `max(max(a, b), c)`.
fn match_select_minmax(op: MapOp, lhs: &Expr, rhs: &Expr, te: &Expr, ee: &Expr) -> Option<Expr> {
    match op {
        MapOp::Lt | MapOp::Le => {
            if expr_eq_bounded(te, lhs, 64) && expr_eq_bounded(ee, rhs, 64) {
                return Some(lhs.clone().fmin(rhs.clone()));
            }
            if expr_eq_bounded(te, rhs, 64) && expr_eq_bounded(ee, lhs, 64) {
                return Some(lhs.clone().fmax(rhs.clone()));
            }
            if let (
                Expr::Bin(numenomics_ir::graph::BinOp::Min, ta, tb),
                Expr::Bin(numenomics_ir::graph::BinOp::Min, ea, eb),
            ) = (te, ee)
                && let Some(shared) = shared_other(lhs, rhs, ta, tb, ea, eb)
            {
                return Some(lhs.clone().fmin(rhs.clone()).fmin(shared));
            }
            None
        }
        MapOp::Gt | MapOp::Ge => {
            if expr_eq_bounded(te, lhs, 64) && expr_eq_bounded(ee, rhs, 64) {
                return Some(lhs.clone().fmax(rhs.clone()));
            }
            if expr_eq_bounded(te, rhs, 64) && expr_eq_bounded(ee, lhs, 64) {
                return Some(lhs.clone().fmin(rhs.clone()));
            }
            if let (
                Expr::Bin(numenomics_ir::graph::BinOp::Max, ta, tb),
                Expr::Bin(numenomics_ir::graph::BinOp::Max, ea, eb),
            ) = (te, ee)
                && let Some(shared) = shared_other(lhs, rhs, ta, tb, ea, eb)
            {
                return Some(lhs.clone().fmax(rhs.clone()).fmax(shared));
            }
            None
        }
        _ => None,
    }
}

fn shared_other(
    lhs: &Expr,
    rhs: &Expr,
    ta: &Expr,
    tb: &Expr,
    ea: &Expr,
    eb: &Expr,
) -> Option<Expr> {
    let t_other = if expr_eq_bounded(ta, lhs, 64) {
        tb
    } else if expr_eq_bounded(tb, lhs, 64) {
        ta
    } else {
        return None;
    };
    let e_other = if expr_eq_bounded(ea, rhs, 64) {
        eb
    } else if expr_eq_bounded(eb, rhs, 64) {
        ea
    } else {
        return None;
    };
    expr_eq_bounded(t_other, e_other, 64).then(|| t_other.clone())
}

/// Structural equality on [`Expr`] bounded by `max_nodes` comparisons so shared DAGs
/// can never trigger exponential recursion.
fn expr_eq_bounded(a: &Expr, b: &Expr, max_nodes: usize) -> bool {
    fn go(a: &Expr, b: &Expr, budget: &mut usize) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if std::ptr::eq(a, b) {
            return true;
        }
        match (a, b) {
            (Expr::Const(x), Expr::Const(y)) => x.to_bits() == y.to_bits(),
            (Expr::Slot(x), Expr::Slot(y)) => x == y,
            (Expr::Hole, Expr::Hole) => true,
            (Expr::Un(op1, x1), Expr::Un(op2, x2)) => op1 == op2 && go(x1, x2, budget),
            (Expr::Bin(op1, l1, r1), Expr::Bin(op2, l2, r2)) => {
                op1 == op2 && go(l1, l2, budget) && go(r1, r2, budget)
            }
            _ => false,
        }
    }
    let mut budget = max_nodes;
    go(a, b, &mut budget)
}

fn collapse_tensor_to_opaque(t: &FgTensor) -> FgTensor {
    let data = t
        .data
        .iter()
        .map(|v| {
            let mut deps = BTreeSet::new();
            v.collect_slots(&mut deps);
            FgVal::Opaque(deps)
        })
        .collect();
    FgTensor::from_vec(t.dims.clone(), t.shape.clone(), data)
}

/// Largest IEEE-754 `f64` `v` for which `f64::exp(v) == 0.0` (while `f64::exp(v.next_up())`
/// is `f64::from_bits(1) > 0.0`, preserving the full subnormal range down to `~-745.133`).
const LN_HALF_MIN_SUBNORMAL: f64 = -745.133_219_101_941_2;

/// Lowers `log(normal_cdf(x))` directly from `lcdf = NormalLcdf(x)` without going through
/// `vmath::exp` (which flushes subnormal tails `lcdf < -708.4` to `0.0`). When `proven_normal`
/// is false, pairs `lcdf` with an exact IEEE-754 subnormal-preserving domain witness
/// `AssertPosFinite(lcdf - LN_HALF_MIN_SUBNORMAL)` so `lcdf <= -745.1332191019412` still rejects
/// while representable subnormal tails (`x = -38.4`, `-38.0`, ...) stay finite and smooth.
fn log_normal_cdf_expr(lcdf: Expr, proven_normal: bool) -> Expr {
    if proven_normal {
        lcdf
    } else {
        (lcdf.clone() - Expr::c(LN_HALF_MIN_SUBNORMAL)).apply(UnOp::AssertPosFinite) + lcdf
    }
}

/// Returns `true` iff the shared `Arc<Expr>` DAG rooted at `root` has at most `max_nodes`
/// distinct nodes and maximum path depth at most `max_depth`.
///
/// Computes exact memoized subtree heights in iterative post-order so a shared subtree reachable
/// via both a short path and a deeper path always reports its true maximum path depth.
fn expr_dag_within_budget(root: &Expr, max_nodes: usize, max_depth: usize) -> bool {
    let mut heights: std::collections::HashMap<*const Expr, usize> =
        std::collections::HashMap::new();
    let mut discovered: std::collections::HashSet<*const Expr> = std::collections::HashSet::new();
    let mut stack: Vec<(*const Expr, &Expr, bool)> = vec![(std::ptr::from_ref(root), root, false)];
    while let Some((ptr, node, expanded)) = stack.pop() {
        if heights.contains_key(&ptr) {
            continue;
        }
        if expanded {
            let h = match node {
                Expr::Const(_) | Expr::Slot(_) | Expr::Hole => 0,
                Expr::Un(_, a) => 1 + heights[&std::sync::Arc::as_ptr(a)],
                Expr::Bin(_, a, b) => {
                    1 + heights[&std::sync::Arc::as_ptr(a)].max(heights[&std::sync::Arc::as_ptr(b)])
                }
            };
            if h > max_depth {
                return false;
            }
            heights.insert(ptr, h);
        } else {
            if discovered.insert(ptr) && discovered.len() > max_nodes {
                return false;
            }
            stack.push((ptr, node, true));
            match node {
                Expr::Const(_) | Expr::Slot(_) | Expr::Hole => {}
                Expr::Un(_, a) => {
                    let pa = std::sync::Arc::as_ptr(a);
                    if !heights.contains_key(&pa) {
                        stack.push((pa, a.as_ref(), false));
                    }
                }
                Expr::Bin(_, a, b) => {
                    let pa = std::sync::Arc::as_ptr(a);
                    let pb = std::sync::Arc::as_ptr(b);
                    if !heights.contains_key(&pa) {
                        stack.push((pa, a.as_ref(), false));
                    }
                    if !heights.contains_key(&pb) {
                        stack.push((pb, b.as_ref(), false));
                    }
                }
            }
        }
    }
    true
}

fn assert_finite_expr(e: Expr) -> Expr {
    (e.abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite)
}

/// `+ln(2)` half-distribution normalizing constant paired with a strict positivity witness
/// (`AssertPosFinite`) whenever `x` is not statically a positive finite constant.
fn positive_support_half_norm_expr(x: &Expr) -> Expr {
    if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
        Expr::c(LN_2)
    } else {
        Expr::c(LN_2) + x.clone().apply(UnOp::AssertPosFinite)
    }
}

/// Sums `AssertPosFinite` positivity witnesses for every operand that is not statically a
/// strictly positive finite constant, returning `None` when all operands are statically positive.
fn positive_support_witness_expr(exprs: &[&Expr]) -> Option<Expr> {
    let witnesses: Vec<Expr> = exprs
        .iter()
        .filter(|e| !e.as_const().is_some_and(|c| c > 0.0 && c.is_finite()))
        .map(|e| (*e).clone().apply(UnOp::AssertPosFinite))
        .collect();
    if witnesses.is_empty() {
        None
    } else {
        Some(sum_pure_exprs(witnesses))
    }
}

/// Unwinds nested `Gather` nodes to find the base `VarId` targeted by a `Dist` factor.
fn extract_root_var_ref(
    density: &Density<numenomics_model::Constrained>,
    mut expr_id: ExprId,
) -> Option<VarId> {
    loop {
        match &density.exprs.get(expr_id)?.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => return Some(*vid),
            ExprKind::Gather { source, .. } => expr_id = *source,
            _ => return None,
        }
    }
}

/// Returns `true` iff `root` transitively references any `Atom::PlateIndex(d)` in `plates`.
fn expr_uses_any_plate(
    density: &Density<numenomics_model::Constrained>,
    root: ExprId,
    plates: &[DimId],
) -> bool {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(eid) = stack.pop() {
        if !visited.insert(eid) {
            continue;
        }
        let Some(node) = density.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(d),
                ..
            } => {
                if plates.contains(d) {
                    return true;
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Call { kernel, args } => {
                stack.extend(args.iter().copied());
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = density.user_ode(ode_id)
                {
                    stack.push(ode.rhs);
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = density.user_algebra(alg_id)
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
    false
}

/// Decomposes an `Expr` into `const_acc + sum_k coeff_k * Slot(k) + sum_m scale_m * residual_m`.
fn decompose_affine_expr(
    expr: &Expr,
    scale: f64,
    const_acc: &mut f64,
    slots: &mut Vec<(usize, f64)>,
    residual: &mut Vec<(f64, Expr)>,
    depth_left: usize,
) -> bool {
    if depth_left == 0 || !scale.is_finite() {
        return false;
    }
    if scale == 0.0 {
        return true;
    }
    match expr {
        Expr::Const(c) => {
            if !c.is_finite() {
                return false;
            }
            *const_acc += scale * c;
            true
        }
        Expr::Slot(s) => {
            slots.push((*s, scale));
            true
        }
        Expr::Hole => false,
        Expr::Un(UnOp::Neg, a) => {
            decompose_affine_expr(a, -scale, const_acc, slots, residual, depth_left - 1)
        }
        Expr::Bin(BinOp::Add, a, b) => {
            decompose_affine_expr(a, scale, const_acc, slots, residual, depth_left - 1)
                && decompose_affine_expr(b, scale, const_acc, slots, residual, depth_left - 1)
        }
        Expr::Bin(BinOp::Sub, a, b) => {
            decompose_affine_expr(a, scale, const_acc, slots, residual, depth_left - 1)
                && decompose_affine_expr(b, -scale, const_acc, slots, residual, depth_left - 1)
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            if let Some(c) = a.as_const().filter(|v| v.is_finite()) {
                decompose_affine_expr(b, scale * c, const_acc, slots, residual, depth_left - 1)
            } else if let Some(c) = b.as_const().filter(|v| v.is_finite()) {
                decompose_affine_expr(a, scale * c, const_acc, slots, residual, depth_left - 1)
            } else {
                residual.push((scale, expr.clone()));
                true
            }
        }
        Expr::Bin(BinOp::Div, a, b) => {
            if let Some(c) = b.as_const().filter(|v| *v != 0.0 && v.is_finite()) {
                decompose_affine_expr(a, scale / c, const_acc, slots, residual, depth_left - 1)
            } else {
                residual.push((scale, expr.clone()));
                true
            }
        }
        _ => {
            residual.push((scale, expr.clone()));
            true
        }
    }
}

fn residual_terms_equal(a: &[(f64, Expr)], b: &[(f64, Expr)]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|((sa, ea), (sb, eb))| {
            sa.to_bits() == sb.to_bits() && expr_eq_bounded(ea, eb, 128)
        })
}

fn fg_un(v: FgVal, f: impl FnOnce(Expr) -> Expr) -> FgVal {
    match v {
        FgVal::Pure(e) => FgVal::Pure(f(e)),
        FgVal::Opaque(deps) => FgVal::Opaque(deps),
    }
}

fn fg_bin(a: FgVal, b: FgVal, f: impl FnOnce(Expr, Expr) -> Expr) -> FgVal {
    match (a, b) {
        (FgVal::Pure(ea), FgVal::Pure(eb)) => FgVal::Pure(f(ea, eb)),
        (a, b) => opaque_of(&[a, b]),
    }
}

fn opaque_of(vals: &[FgVal]) -> FgVal {
    let mut deps = BTreeSet::new();
    for v in vals {
        v.collect_slots(&mut deps);
    }
    FgVal::Opaque(deps)
}

fn sum_pure_exprs(mut items: Vec<Expr>) -> Expr {
    if items.is_empty() {
        return Expr::c(0.0);
    }
    while items.len() > 1 {
        let mut next = Vec::with_capacity(items.len().div_ceil(2));
        let mut iter = items.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(a + b);
            } else {
                next.push(a);
            }
        }
        items = next;
    }
    items.pop().expect("non-empty")
}

fn sum_fg_vals(vals: Vec<FgVal>) -> FgVal {
    if vals.iter().all(|v| matches!(v, FgVal::Pure(_))) {
        let pure: Vec<Expr> = vals
            .into_iter()
            .filter_map(|v| match v {
                FgVal::Pure(e) if e.as_const() != Some(0.0) => Some(e),
                _ => None,
            })
            .collect();
        FgVal::Pure(sum_pure_exprs(pure))
    } else {
        opaque_of(&vals)
    }
}

fn collect_expr_slots(root: &Expr, out: &mut BTreeSet<usize>) {
    let mut stack = vec![root];
    let mut seen: BTreeSet<*const Expr> = BTreeSet::new();
    while let Some(e) = stack.pop() {
        if !seen.insert(std::ptr::from_ref(e)) {
            continue;
        }
        match e {
            Expr::Slot(s) => {
                out.insert(*s);
            }
            Expr::Const(_) | Expr::Hole => {}
            Expr::Un(_, a) => stack.push(a),
            Expr::Bin(_, a, b) => {
                stack.push(a);
                stack.push(b);
            }
        }
    }
}

fn resolve_all_dims(model: &Model, data: &BoundData) -> Result<BTreeMap<DimId, usize>, String> {
    let mut out = BTreeMap::new();
    for d in &model.dims {
        let sz = resolve_dim_len_checked(model, d.id, &data.dim_sizes)?;
        out.insert(d.id, sz);
    }
    Ok(out)
}

fn load_data_tensors(
    density: &Density<numenomics_model::Constrained>,
    dim_sizes: &BTreeMap<DimId, usize>,
    data: &BoundData,
) -> Result<BTreeMap<VarId, FgTensor>, String> {
    let mut vars = BTreeMap::new();
    for dv in &density.data_vars {
        let shape: Vec<usize> = dv.ty.dims.iter().map(|d| dim_sizes[d]).collect();
        let expected_len: usize = shape
            .iter()
            .product::<usize>()
            .max(usize::from(shape.is_empty()));
        match dv.ty.dtype {
            Dtype::Index(_) | Dtype::Int | Dtype::Bool => {
                let raw = data
                    .ints
                    .get(&dv.name)
                    .ok_or_else(|| format!("missing int data `{}`", dv.name))?;
                if raw.len() != expected_len {
                    return Err(format!("int data `{}` len mismatch", dv.name));
                }
                #[allow(clippy::cast_precision_loss)]
                let exprs: Vec<FgVal> = raw
                    .iter()
                    .map(|&v| FgVal::Pure(Expr::c(v as f64)))
                    .collect();
                vars.insert(dv.id, FgTensor::from_vec(dv.ty.dims.clone(), shape, exprs));
            }
            Dtype::Real => {
                let raw = if let Some(rv) = data.reals.get(&dv.name) {
                    rv.clone()
                } else if let Some(iv) = data.ints.get(&dv.name) {
                    #[allow(clippy::cast_precision_loss)]
                    iv.iter().map(|&v| v as f64).collect()
                } else {
                    return Err(format!("missing real data `{}`", dv.name));
                };
                if raw.len() != expected_len {
                    return Err(format!("real data `{}` len mismatch", dv.name));
                }
                let exprs: Vec<FgVal> = raw.into_iter().map(|v| FgVal::Pure(Expr::c(v))).collect();
                vars.insert(dv.id, FgTensor::from_vec(dv.ty.dims.clone(), shape, exprs));
            }
        }
    }
    Ok(vars)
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
            if k == 0 || c_len == 0 || !c_len.is_multiple_of(k) || v.ty.dims.last() != Some(dim) {
                return Err(format!("{bij:?} `{}` invalid len", v.name));
            }
            Ok(c_len)
        }
        Some(BijectorKind::Simplex { dim }) => {
            let k = dim_sizes[dim];
            if k == 0 || c_len == 0 || !c_len.is_multiple_of(k) || v.ty.dims.last() != Some(dim) {
                return Err(format!("{bij:?} `{}` invalid len", v.name));
            }
            Ok((c_len / k) * k.saturating_sub(1))
        }
        Some(BijectorKind::ZeroSum { dim }) => {
            let k = dim_sizes[dim];
            if k == 0 && c_len == 0 && v.ty.dims.last() == Some(dim) {
                return Ok(0);
            }
            if k == 0 || c_len == 0 || !c_len.is_multiple_of(k) || v.ty.dims.last() != Some(dim) {
                return Err(format!("ZeroSum `{}` invalid len", v.name));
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
                || c_len == 0
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || v.ty.dims[n - 2] != *dim
                || v.ty.dims[n - 1] != *dim
            {
                return Err(format!("CholCorr `{}` invalid len", v.name));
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
                || c_len == 0
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || v.ty.dims[n - 2] != *rows
                || v.ty.dims[n - 1] != *cols
            {
                return Err(format!("SpdChol `{}` invalid len", v.name));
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
                || c_len == 0
                || !c_len.is_multiple_of(mat_len)
                || n < 2
                || v.ty.dims[n - 2] != *dim
                || v.ty.dims[n - 1] != *dim
            {
                return Err(format!("Spd `{}` invalid len", v.name));
            }
            (c_len / mat_len)
                .checked_mul(packed)
                .ok_or_else(|| format!("Spd `{}` unconstrained len overflows usize", v.name))
        }
    }
}

fn project_fg_tensor_elem(
    t: &FgTensor,
    var_dims: &[DimId],
    var_coords: &[usize],
) -> Result<FgVal, String> {
    if t.dims.is_empty() && t.data.len() == 1 {
        return Ok(t.data[0].clone());
    }
    let flat = project_broadcast_flat_index(&t.dims, &t.shape, var_dims, var_coords)?;
    t.data
        .get(flat)
        .cloned()
        .ok_or_else(|| format!("support bound index {flat} out of bounds {}", t.data.len()))
}

fn topo_sort_state_vars(
    density: &Density<numenomics_model::Constrained>,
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
    let mut deps = vec![Vec::new(); n];
    for (i, v) in density.state_vars.iter().enumerate() {
        let mut refs = Vec::new();
        for b in v.ty.support.bound_exprs() {
            collect_direct_vars(density, b, &mut refs);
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
    let mut state = vec![0u8; n];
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
    let mut deps = vec![Vec::new(); n];
    for (i, dv) in density.deterministic_vars.iter().enumerate() {
        let mut refs = Vec::new();
        if let Some(init) = dv.init {
            collect_direct_vars(density, init, &mut refs);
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

fn collect_direct_vars(
    density: &Density<numenomics_model::Constrained>,
    expr: ExprId,
    out: &mut Vec<VarId>,
) {
    let Some(node) = density.exprs.get(expr) else {
        return;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => out.push(*vid),
        ExprKind::Atom { .. } => {}
        ExprKind::Map { args, .. } => {
            for &a in args {
                collect_direct_vars(density, a, out);
            }
        }
        ExprKind::Call { kernel, args } => {
            for &a in args {
                collect_direct_vars(density, a, out);
            }
            if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                && let Some(ode) = density.user_ode(ode_id)
            {
                collect_direct_vars(density, ode.rhs, out);
            }
            if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                && let Some(alg) = density.user_algebra(alg_id)
            {
                collect_direct_vars(density, alg.residual, out);
            }
        }
        ExprKind::Reduce { arg, .. } => collect_direct_vars(density, *arg, out),
        ExprKind::Gather { source, index, .. } => {
            collect_direct_vars(density, *source, out);
            collect_direct_vars(density, *index, out);
        }
        ExprKind::Contract { inputs, .. } => {
            for &(e, _) in inputs {
                collect_direct_vars(density, e, out);
            }
        }
        ExprKind::Scan { init, body, .. } => {
            collect_direct_vars(density, *init, out);
            collect_direct_vars(density, *body, out);
        }
        ExprKind::LinOp(lo) => {
            let mut exprs = Vec::new();
            lo.collect_exprs(&mut exprs);
            for e in exprs {
                collect_direct_vars(density, e, out);
            }
        }
    }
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

fn broadcast_shape(tensors: &[FgTensor]) -> Result<(Vec<DimId>, Vec<usize>), String> {
    let layouts: Vec<(&[DimId], &[usize])> = tensors
        .iter()
        .map(|t| (t.dims.as_slice(), t.shape.as_slice()))
        .collect();
    broadcast_dims_nary(&layouts)
}

fn broadcast_fg_tensor(
    t: &FgTensor,
    out_dims: &[DimId],
    out_shape: &[usize],
) -> Result<FgTensor, String> {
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
    Ok(FgTensor::from_vec(
        out_dims.to_vec(),
        out_shape.to_vec(),
        out_data,
    ))
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn index_broadcast(
    t: &FgTensor,
    out_dims: &[DimId],
    out_shape: &[usize],
    flat: usize,
) -> Result<FgVal, String> {
    if t.dims.is_empty() {
        return Ok(t.data[0].clone());
    }
    if t.dims == out_dims && t.shape == out_shape {
        return Ok(t.data[flat].clone());
    }
    let out_strides = row_major_strides(out_shape);
    let t_strides = row_major_strides(&t.shape);
    let mut t_flat = 0usize;
    let mut cursor = 0usize;
    for (ax, &td) in t.dims.iter().enumerate() {
        let rel = out_dims[cursor..]
            .iter()
            .position(|&od| od == td)
            .ok_or_else(|| format!("broadcast dim {td:?} not in output dims"))?;
        let out_ax = cursor + rel;
        cursor = out_ax + 1;
        let coord = (flat / out_strides[out_ax]) % out_shape[out_ax];
        t_flat += coord * t_strides[ax];
    }
    Ok(t.data[t_flat].clone())
}

fn expr_ref_var(
    density: &Density<numenomics_model::Constrained>,
    expr_id: ExprId,
) -> Option<VarId> {
    density.exprs.get(expr_id).and_then(|n| match &n.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(*vid),
        _ => None,
    })
}

fn gather_tensor(
    src: &FgTensor,
    dim: DimId,
    axis_occ: usize,
    idx_t: &FgTensor,
) -> Result<FgTensor, String> {
    let src_axis = src
        .dims
        .iter()
        .enumerate()
        .filter(|(_, d)| **d == dim)
        .nth(axis_occ)
        .map(|(i, _)| i)
        .ok_or_else(|| format!("Gather dim {dim:?} occ {axis_occ} not found"))?;
    let axis_len = src.shape[src_axis];

    let mut out_dims = Vec::with_capacity(src.dims.len() - 1 + idx_t.dims.len());
    let mut out_shape = Vec::with_capacity(src.shape.len() - 1 + idx_t.shape.len());
    for (ax, (&d, &s)) in src.dims.iter().zip(&src.shape).enumerate() {
        if ax == src_axis {
            out_dims.extend_from_slice(&idx_t.dims);
            out_shape.extend_from_slice(&idx_t.shape);
        } else {
            out_dims.push(d);
            out_shape.push(s);
        }
    }
    let out_total: usize = out_shape
        .iter()
        .product::<usize>()
        .max(usize::from(out_shape.is_empty()));
    let out_strides = row_major_strides(&out_shape);
    let src_strides = row_major_strides(&src.shape);
    let idx_strides = row_major_strides(&idx_t.shape);
    let idx_rank = idx_t.shape.len();

    let mut out_data = Vec::with_capacity(out_total);
    for of in 0..out_total {
        let mut idx_flat = 0usize;
        for ia in 0..idx_rank {
            let coord = (of / out_strides[src_axis + ia]) % out_shape[src_axis + ia];
            idx_flat += coord * idx_strides[ia];
        }
        let raw_idx = idx_t.data[idx_flat]
            .as_const()
            .ok_or_else(|| "dynamic gather index is unsupported".to_owned())?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let gathered_i = raw_idx.round() as isize;
        #[allow(clippy::cast_possible_wrap)]
        if gathered_i < 0 || gathered_i >= axis_len as isize {
            return Err(format!(
                "Gather index {gathered_i} out of bounds {axis_len}"
            ));
        }
        #[allow(clippy::cast_sign_loss)]
        let gathered_u = gathered_i as usize;
        let mut s_flat = gathered_u * src_strides[src_axis];
        for (ax, &s_stride) in src_strides.iter().enumerate() {
            if ax == src_axis {
                continue;
            }
            let out_ax = if ax < src_axis { ax } else { ax - 1 + idx_rank };
            let coord = (of / out_strides[out_ax]) % out_shape[out_ax];
            s_flat += coord * s_stride;
        }
        out_data.push(src.data[s_flat].clone());
    }
    Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
}

fn lit_to_f64(lit: &Literal) -> f64 {
    match lit {
        Literal::Real(x) => *x,
        #[allow(clippy::cast_precision_loss)]
        Literal::Int(i) => *i as f64,
        Literal::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_model::{DimKind, Size, SourceSpan};

    #[test]
    fn large_design_declines_optional_symbolic_copy_before_allocation() {
        let model = numenomics_syntax::compile_source(
            "model demo[N,P](X: real[N,P]) { a ~ normal(0,1) }",
            &numenomics_syntax::ModuleRegistry::new(),
            None,
        )
        .unwrap();
        let d = model.to_constrained_density();
        let dims = &d.data_vars[0].ty.dims;
        let fits =
            |n, p| fits_symbolic_input_budget(&d, &BTreeMap::from([(dims[0], n), (dims[1], p)]));
        assert!(fits(8_000, 90));
        assert!(!fits(400_000, 90));
        assert!(!fits(usize::MAX, 2));
    }

    fn assert_fg_val_eq(a: &FgVal, b: &FgVal) {
        match (a, b) {
            (FgVal::Pure(ea), FgVal::Pure(eb)) => {
                assert_eq!(format!("{ea:?}"), format!("{eb:?}"));
            }
            (FgVal::Opaque(da), FgVal::Opaque(db)) => assert_eq!(da, db),
            _ => panic!("FgVal variant mismatch: {a:?} vs {b:?}"),
        }
    }

    fn assert_fg_tensor_eq(a: &FgTensor, b: &FgTensor) {
        assert_eq!(a.dims, b.dims);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.data.len(), b.data.len());
        for (va, vb) in a.data.iter().zip(&b.data) {
            assert_fg_val_eq(va, vb);
        }
    }

    fn assert_gather_matches_owned(
        ctx: &mut FgLowerCtx<'_>,
        gather_expr: ExprId,
        source: ExprId,
        dim: DimId,
        axis: usize,
        index: ExprId,
    ) {
        let fast = ctx.lower_expr(gather_expr);
        let owned = ctx.lower_expr(source).and_then(|src| {
            ctx.lower_expr(index)
                .and_then(|idx| gather_tensor(&src, dim, axis, &idx))
        });
        match (fast, owned) {
            (Ok(tf), Ok(to)) => assert_fg_tensor_eq(&tf, &to),
            (Err(ef), Err(eo)) => assert_eq!(ef, eo, "error message mismatch"),
            (f, o) => panic!("fast vs owned result mismatch: fast={f:?}, owned={o:?}"),
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn borrowed_gather_matches_owned_across_1d_multidim_nested_and_error_cases() {
        let span = SourceSpan::SYNTHETIC;
        let mut model = Model::new("gather_test", None, span);
        let d0 = model.add_dim("D0", Size::Static(3), DimKind::Set, span);
        let d1 = model.add_dim("D1", Size::Static(4), DimKind::Set, span);
        let d2 = model.add_dim("D2", Size::Static(2), DimKind::Set, span);
        let d_obs = model.add_dim("Obs", Size::Static(3), DimKind::Set, span);

        let v_id = VarId(0);
        let mat_id = VarId(1);
        let sq_id = VarId(2);
        let t3_id = VarId(3);
        let idx_scalar_id = VarId(4);
        let idx_vec_id = VarId(5);
        let idx_2d_id = VarId(6);
        let idx_oob_id = VarId(7);
        let missing_id = VarId(99);

        let mut density = model.to_constrained_density();

        let e_ref = |d: &mut Density<numenomics_model::Constrained>, vid: VarId| {
            d.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    dims: Vec::new(),
                },
                span,
            )
        };
        let e_const = |d: &mut Density<numenomics_model::Constrained>, x: f64| {
            d.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(x)),
                    dims: Vec::new(),
                },
                span,
            )
        };
        let e_plate = |d: &mut Density<numenomics_model::Constrained>, dim: DimId| {
            d.exprs.push(
                ExprKind::Atom {
                    atom: Atom::PlateIndex(dim),
                    dims: Vec::new(),
                },
                span,
            )
        };

        let ref_v = e_ref(&mut density, v_id);
        let ref_mat = e_ref(&mut density, mat_id);
        let ref_sq = e_ref(&mut density, sq_id);
        let ref_t3 = e_ref(&mut density, t3_id);
        let ref_idx_scalar = e_ref(&mut density, idx_scalar_id);
        let ref_idx_vec = e_ref(&mut density, idx_vec_id);
        let ref_idx_2d = e_ref(&mut density, idx_2d_id);
        let ref_idx_oob = e_ref(&mut density, idx_oob_id);
        let ref_missing = e_ref(&mut density, missing_id);

        let c_0 = e_const(&mut density, 0.0);
        let c_1 = e_const(&mut density, 1.0);
        let c_2 = e_const(&mut density, 2.0);
        let c_neg1 = e_const(&mut density, -1.0);
        let c_oob = e_const(&mut density, 4.0);
        let plate_obs = e_plate(&mut density, d_obs);

        // 1D: (Ref, Const), (Ref, PlateIndex), (Ref, Ref scalar), (Ref, Ref vector)
        let g_1d_const = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: c_2,
            },
            span,
        );
        let g_1d_plate = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: plate_obs,
            },
            span,
        );
        let g_1d_ref_scalar = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: ref_idx_scalar,
            },
            span,
        );
        let g_1d_ref_vec = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: ref_idx_vec,
            },
            span,
        );

        // 2D matrix [D0=3, D1=4]: gather axis 0 and axis 1
        let g_2d_ax0 = density.exprs.push(
            ExprKind::Gather {
                source: ref_mat,
                dim: d0,
                axis: 0,
                index: c_1,
            },
            span,
        );
        let g_2d_ax1 = density.exprs.push(
            ExprKind::Gather {
                source: ref_mat,
                dim: d1,
                axis: 0,
                index: ref_idx_vec,
            },
            span,
        );
        // 2D square matrix [D0=3, D0=3]: repeated dim, axis_occ = 0 and axis_occ = 1
        let g_sq_occ0 = density.exprs.push(
            ExprKind::Gather {
                source: ref_sq,
                dim: d0,
                axis: 0,
                index: c_1,
            },
            span,
        );
        let g_sq_occ1 = density.exprs.push(
            ExprKind::Gather {
                source: ref_sq,
                dim: d0,
                axis: 1,
                index: c_2,
            },
            span,
        );

        // 3D tensor [D2=2, D0=3, D1=4]: gather middle axis with 2D index tensor
        let g_3d_mid = density.exprs.push(
            ExprKind::Gather {
                source: ref_t3,
                dim: d0,
                axis: 0,
                index: ref_idx_2d,
            },
            span,
        );

        // Nested gather 1: Gather(Ref(v), index = Gather(Ref(idx_vec), index = PlateIndex(Obs)))
        let inner_idx_gather = density.exprs.push(
            ExprKind::Gather {
                source: ref_idx_vec,
                dim: d_obs,
                axis: 0,
                index: plate_obs,
            },
            span,
        );
        let g_nested_idx = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: inner_idx_gather,
            },
            span,
        );

        // Nested gather 2: Gather(Gather(Ref(mat), D0, 0, c_1), D1, 0, c_2)
        let g_nested_src = density.exprs.push(
            ExprKind::Gather {
                source: g_2d_ax0,
                dim: d1,
                axis: 0,
                index: c_2,
            },
            span,
        );

        // Non-ref source + Ref index: Gather(Map(Add, Ref(v), 1.0), D0, 0, Ref(idx_vec))
        let v_plus_1 = density.exprs.push(
            ExprKind::Map {
                op: MapOp::Add,
                args: vec![ref_v, c_1],
            },
            span,
        );
        let g_expr_src_ref_idx = density.exprs.push(
            ExprKind::Gather {
                source: v_plus_1,
                dim: d0,
                axis: 0,
                index: ref_idx_vec,
            },
            span,
        );

        // Error cases: negative OOB, >= axis_len OOB, ref OOB, unresolved source, unresolved index
        let g_oob_neg = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: c_neg1,
            },
            span,
        );
        let g_oob_hi = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: c_oob,
            },
            span,
        );
        let g_oob_ref = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: ref_idx_oob,
            },
            span,
        );
        let g_missing_src = density.exprs.push(
            ExprKind::Gather {
                source: ref_missing,
                dim: d0,
                axis: 0,
                index: c_oob, // also OOB: unresolved source must take precedence
            },
            span,
        );
        let g_missing_idx = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d0,
                axis: 0,
                index: ref_missing,
            },
            span,
        );
        let g_missing_dim = density.exprs.push(
            ExprKind::Gather {
                source: ref_v,
                dim: d2,
                axis: 0,
                index: c_0,
            },
            span,
        );

        let dim_sizes = BTreeMap::from([(d0, 3), (d1, 4), (d2, 2), (d_obs, 3)]);
        let mut vars = BTreeMap::new();
        vars.insert(
            v_id,
            FgTensor::from_vec(
                vec![d0],
                vec![3],
                (0..3).map(|i| FgVal::Pure(Expr::slot(i))).collect(),
            ),
        );
        vars.insert(
            mat_id,
            FgTensor::from_vec(
                vec![d0, d1],
                vec![3, 4],
                (0..12).map(|i| FgVal::Pure(Expr::slot(i))).collect(),
            ),
        );
        vars.insert(
            sq_id,
            FgTensor::from_vec(
                vec![d0, d0],
                vec![3, 3],
                (0..9).map(|i| FgVal::Pure(Expr::slot(100 + i))).collect(),
            ),
        );
        vars.insert(
            t3_id,
            FgTensor::from_vec(
                vec![d2, d0, d1],
                vec![2, 3, 4],
                (0..24).map(|i| FgVal::Pure(Expr::slot(200 + i))).collect(),
            ),
        );
        vars.insert(idx_scalar_id, FgTensor::scalar(FgVal::Pure(Expr::c(1.0))));
        vars.insert(
            idx_vec_id,
            FgTensor::from_vec(
                vec![d_obs],
                vec![3],
                vec![
                    FgVal::Pure(Expr::c(2.0)),
                    FgVal::Pure(Expr::c(0.0)),
                    FgVal::Pure(Expr::c(1.0)),
                ],
            ),
        );
        vars.insert(
            idx_2d_id,
            FgTensor::from_vec(
                vec![d2, d_obs],
                vec![2, 3],
                [0.0, 2.0, 1.0, 2.0, 1.0, 0.0]
                    .into_iter()
                    .map(|x| FgVal::Pure(Expr::c(x)))
                    .collect(),
            ),
        );
        vars.insert(idx_oob_id, FgTensor::scalar(FgVal::Pure(Expr::c(3.0))));

        let mut fg = FactorGraph::new();
        let mut ctx = FgLowerCtx {
            plan: None,
            data: None,
            expected_dim: 0,
            density: &density,
            model: &model,
            dim_sizes: &dim_sizes,
            vars,
            plate_indices: BTreeMap::from([(d_obs, 2)]),
            unit_u_tensors: BTreeMap::new(),
            zero_sum_unconstrained_slots: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            non_normal_slots: BTreeSet::new(),
            has_log_sum_exp: false,
            fg: &mut fg,
            factor_counter: 0,
        };

        let cases = [
            (g_1d_const, ref_v, d0, 0, c_2),
            (g_1d_plate, ref_v, d0, 0, plate_obs),
            (g_1d_ref_scalar, ref_v, d0, 0, ref_idx_scalar),
            (g_1d_ref_vec, ref_v, d0, 0, ref_idx_vec),
            (g_2d_ax0, ref_mat, d0, 0, c_1),
            (g_2d_ax1, ref_mat, d1, 0, ref_idx_vec),
            (g_sq_occ0, ref_sq, d0, 0, c_1),
            (g_sq_occ1, ref_sq, d0, 1, c_2),
            (g_3d_mid, ref_t3, d0, 0, ref_idx_2d),
            (g_nested_idx, ref_v, d0, 0, inner_idx_gather),
            (g_nested_src, g_2d_ax0, d1, 0, c_2),
            (g_expr_src_ref_idx, v_plus_1, d0, 0, ref_idx_vec),
            (g_oob_neg, ref_v, d0, 0, c_neg1),
            (g_oob_hi, ref_v, d0, 0, c_oob),
            (g_oob_ref, ref_v, d0, 0, ref_idx_oob),
            (g_missing_src, ref_missing, d0, 0, c_oob),
            (g_missing_idx, ref_v, d0, 0, ref_missing),
            (g_missing_dim, ref_v, d2, 0, c_0),
        ];
        for (gather_e, src_e, dim, axis, idx_e) in cases {
            assert_gather_matches_owned(&mut ctx, gather_e, src_e, dim, axis, idx_e);
        }

        // Spot-check that error cases really errored with expected diagnostics.
        assert!(
            ctx.lower_expr(g_oob_neg)
                .unwrap_err()
                .contains("out of bounds")
        );
        assert!(
            ctx.lower_expr(g_oob_hi)
                .unwrap_err()
                .contains("out of bounds")
        );
        assert!(
            ctx.lower_expr(g_oob_ref)
                .unwrap_err()
                .contains("out of bounds")
        );
        assert!(
            ctx.lower_expr(g_missing_src)
                .unwrap_err()
                .contains("unresolved var")
        );
        assert!(
            ctx.lower_expr(g_missing_idx)
                .unwrap_err()
                .contains("unresolved var")
        );
        assert!(
            ctx.lower_expr(g_missing_dim)
                .unwrap_err()
                .contains("not found")
        );
    }

    fn bind_num(src: &str, data: &BoundData) -> (crate::ReducedPosterior, ModelGraph) {
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
        let plan =
            crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
        let post = crate::ReducedPosterior::bind(plan, data).expect("bind posterior");
        let mg = post
            .build_model_graph(data, "num")
            .expect("build_model_graph");
        (post, mg)
    }

    fn assert_mg_parity(post: &crate::ReducedPosterior, mg: &ModelGraph, probes: &[Vec<f64>]) {
        use numenomics_ir::DensityScratch;
        use numenomics_model::{Outcome, Posterior};

        let cd = mg.compile_density().expect("compile_density");
        let mut sc = DensityScratch::default();
        let mut eval = post.evaluator();
        for q in probes {
            let mut g_post = vec![0.0; q.len()];
            let Outcome::Finite(lp_post) = eval.value_grad(q, &mut g_post) else {
                panic!("posterior eval failed at {q:?}");
            };
            let mut g_cd = vec![0.0; q.len()];
            let lp_cd = cd.log_density_grad(q, &mut g_cd, &mut sc);
            assert!(
                (lp_cd - lp_post).abs() < 1e-12 * (1.0 + lp_post.abs()),
                "CompiledDensity logp mismatch at {q:?}: cd={lp_cd} post={lp_post}"
            );
            for (i, (&a, &b)) in g_cd.iter().zip(&g_post).enumerate() {
                assert!(
                    (a - b).abs() < 1e-11 * (1.0 + b.abs()),
                    "CompiledDensity grad[{i}] mismatch at {q:?}: cd={a} post={b}"
                );
            }
            let mut g_fg = vec![0.0; q.len()];
            let lp_fg = mg
                .graph
                .eval_log_density_grad(q, &mut g_fg)
                .expect("FactorGraph eval_log_density_grad");
            assert!(
                (lp_fg - lp_post).abs() < 1e-12 * (1.0 + lp_post.abs()),
                "FactorGraph logp mismatch at {q:?}: fg={lp_fg} post={lp_post}"
            );
            for (i, (&a, &b)) in g_fg.iter().zip(&g_post).enumerate() {
                assert!(
                    (a - b).abs() < 1e-11 * (1.0 + b.abs()),
                    "FactorGraph grad[{i}] mismatch at {q:?}: fg={a} post={b}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn half_and_positive_scalar_priors_lower_to_l2_with_exact_parity() {
        let src = r"
model all_priors {
    s_t: positive ~ half_student_t(3.0, 10.0)
    s_c: positive ~ half_cauchy(5.0)
    g: positive ~ gamma(2.5, 1.7)
    ig: positive ~ inv_gamma(3.0, 2.0)
    p: unit ~ beta(2.0, 4.0)
    ln: positive ~ log_normal(0.5, 0.75)
}
";
        let (post, mg) = bind_num(src, &BoundData::new());
        assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
        assert!(!mg.graph.has_opaque());
        assert_eq!(
            mg.density_audit_provenance(false),
            numenomics_ir::DensityAuditProvenance::DirectFromGraph
        );
        assert_mg_parity(
            &post,
            &mg,
            &[
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![-0.7, 0.4, -0.2, 0.9, -1.1, 0.3],
                vec![1.3, -1.2, 0.8, -0.6, 0.7, -0.9],
            ],
        );

        // Negative controls on support: unconstrained `x: real` with ALL SIX newly lowered
        // scalar priors must evaluate to `-inf` (never `NaN` or finite) outside their support
        // in both `FactorGraph::eval_log_density` and `FactorGraph::eval_log_density_grad`,
        // matching `ReducedPosterior`.
        let oos_cases: &[(&str, &[f64], &[f64])] = &[
            (
                "model unc_half_t { x: real ~ half_student_t(3.0, 10.0) }",
                &[-2.0, 0.0],
                &[0.5, 2.5],
            ),
            (
                "model unc_half_c { x: real ~ half_cauchy(5.0) }",
                &[-1.5, 0.0],
                &[0.4, 3.0],
            ),
            (
                "model unc_gamma1 { x: real ~ gamma(1.0, 2.0) }",
                &[-0.7, 0.0],
                &[0.5, 2.0],
            ),
            (
                "model unc_gamma2 { x: real ~ gamma(2.5, 1.7) }",
                &[-0.7, 0.0],
                &[0.5, 2.0],
            ),
            (
                "model unc_inv_gamma { x: real ~ inv_gamma(2.0, 1.0) }",
                &[-0.7, 0.0],
                &[0.5, 2.0],
            ),
            (
                "model unc_beta1 { x: real ~ beta(1.0, 1.0) }",
                &[-0.3, 0.0, 1.0, 1.5],
                &[0.25, 0.75],
            ),
            (
                "model unc_beta2 { x: real ~ beta(2.0, 4.0) }",
                &[-0.3, 0.0, 1.0, 1.5],
                &[0.25, 0.75],
            ),
            (
                "model unc_log_norm { x: real ~ log_normal(0.0, 1.0) }",
                &[-0.7, 0.0],
                &[0.5, 2.0],
            ),
        ];
        for &(case_src, bad_xs, good_xs) in oos_cases {
            let (u_post, u_mg) = bind_num(case_src, &BoundData::new());
            assert_eq!(u_mg.lift_level, numenomics_ir::LiftLevel::L2);
            let mut u_eval = numenomics_model::Posterior::evaluator(&u_post);
            for &bad_x in bad_xs {
                let lp_fg = u_mg
                    .graph
                    .eval_log_density(&[bad_x])
                    .expect("eval_log_density");
                assert!(
                    !lp_fg.is_finite(),
                    "{case_src}: eval_log_density at {bad_x} must be non-finite (outside support), got {lp_fg}"
                );
                let mut g_fg = [1.0];
                let lp_fg_g = u_mg
                    .graph
                    .eval_log_density_grad(&[bad_x], &mut g_fg)
                    .expect("eval_log_density_grad");
                assert!(
                    !lp_fg_g.is_finite(),
                    "{case_src}: eval_log_density_grad at {bad_x} must be non-finite (outside support), got {lp_fg_g}"
                );
                assert_eq!(g_fg[0], 0.0, "{case_src}: out-of-support grad must be 0.0");
                if let Ok(u_cd) = u_mg.compile_density() {
                    let mut sc = numenomics_ir::DensityScratch::default();
                    let mut g_cd = [1.0];
                    let lp_cd = u_cd.log_density_grad(&[bad_x], &mut g_cd, &mut sc);
                    assert_eq!(
                        lp_cd,
                        f64::NEG_INFINITY,
                        "{case_src}: CompiledDensity at {bad_x} must return -inf, got {lp_cd}"
                    );
                }
                let mut g_post = [0.0];
                assert!(
                    matches!(
                        u_eval.value_grad(&[bad_x], &mut g_post),
                        numenomics_model::Outcome::OutsideSupport
                    ),
                    "{case_src}: ReducedPosterior must be OutsideSupport at {bad_x}"
                );
            }
            for &good_x in good_xs {
                let mut g_fg = [0.0];
                let lp_fg = u_mg
                    .graph
                    .eval_log_density_grad(&[good_x], &mut g_fg)
                    .expect("in-support fg eval");
                let mut g_post = [0.0];
                let numenomics_model::Outcome::Finite(lp_post) =
                    u_eval.value_grad(&[good_x], &mut g_post)
                else {
                    panic!("{case_src}: expected Finite at {good_x}");
                };
                assert!(
                    (lp_fg - lp_post).abs() < 1e-12 * (1.0 + lp_post.abs()),
                    "{case_src} lp mismatch at {good_x}: fg={lp_fg} post={lp_post}"
                );
                assert!(
                    (g_fg[0] - g_post[0]).abs() < 1e-11 * (1.0 + g_post[0].abs()),
                    "{case_src} grad mismatch at {good_x}: fg={} post={}",
                    g_fg[0],
                    g_post[0]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn linear_regression_patterns_emit_hoistable_linear_gaussian_and_fallback_cleanly() {
        let n = 40_usize;
        let k = 6_usize;
        let xc: Vec<f64> = (0..n * k)
            .map(|idx| (((idx * 7 + 3) as f64) * 0.19).sin())
            .collect();
        let y: Vec<f64> = (0..n).map(|i| 7.5 + ((i as f64) * 0.13).cos()).collect();
        let data = BoundData::new()
            .with_dim("N", n)
            .with_dim("Kc", k)
            .with_reals("Xc", xc)
            .with_reals("Y", y);

        // 1. Diamonds pattern: `Intercept ~ student_t`, `sigma ~ half_student_t`, `mu = Intercept + Xc @ b`.
        let diamonds_src = r"
model diamonds_unit[N, Kc](Xc: real[N, Kc], Y: real[N]) {
    b: real[Kc] ~ normal(0.0, 1.0)
    Intercept ~ student_t(3.0, 8.0, 10.0)
    sigma: positive ~ half_student_t(3.0, 10.0)
    mu = Intercept + Xc @ b
    plate i in N {
        observe Y[i] ~ normal(mu[i], sigma)
    }
}
";
        let (post, mg) = bind_num(diamonds_src, &data);
        assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
        assert_eq!(mg.hoisted_linear_predictors, 1);
        let lg_specs: Vec<&LinearGaussianSpec> = mg
            .graph
            .factors()
            .iter()
            .filter_map(|f| match &f.kind {
                IrFactorKind::LinearGaussian(s) => Some(s.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(lg_specs.len(), 1);
        assert_eq!(lg_specs[0].n, n);
        assert_eq!(
            lg_specs[0].p, k,
            "student_t Intercept promoted to Scalar offset"
        );
        assert_eq!(lg_specs[0].offset, OffsetKind::Scalar);
        assert_eq!(mg.schur_blocks.len(), 1);
        assert_eq!(mg.schur_blocks[0].elim_coords.len(), k);
        assert!(mg.schur_blocks[0].sparse_prec_exprs.is_some());
        assert_mg_parity(
            &post,
            &mg,
            &[vec![0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 7.6, -1.5]],
        );

        // 2. Gaussian intercept + inline `dot(Xc[i], b)`: intercept stays in design (`p = k + 1`).
        let gauss_int_src = r"
model gauss_int[N, Kc](Xc: real[N, Kc], Y: real[N]) {
    alpha ~ normal(0.0, 5.0)
    b: real[Kc] ~ normal(0.0, 1.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe Y[i] ~ normal(alpha + dot(Xc[i], b), sigma)
    }
}
";
        let (post2, mg2) = bind_num(gauss_int_src, &data);
        assert_eq!(mg2.hoisted_linear_predictors, 1);
        let lg2 = mg2
            .graph
            .factors()
            .iter()
            .find_map(|f| match &f.kind {
                IrFactorKind::LinearGaussian(s) => Some(s.as_ref()),
                _ => None,
            })
            .expect("LinearGaussian factor");
        assert_eq!(lg2.p, k + 1);
        assert_eq!(lg2.offset, OffsetKind::None);
        assert_mg_parity(
            &post2,
            &mg2,
            &[vec![7.2, 0.1, -0.2, 0.3, -0.1, 0.2, -0.3, -0.8]],
        );

        // 3. Nonlinear scalar offset `mu = exp(log_alpha) + Xc @ b` with `half_cauchy` noise.
        let vec_offset_src = r"
model vec_offset[N, Kc](Xc: real[N, Kc], Y: real[N]) {
    b: real[Kc] ~ normal(0.0, 1.0)
    log_alpha ~ normal(0.0, 2.0)
    sigma: positive ~ half_cauchy(5.0)
    mu = exp(log_alpha) + Xc @ b
    plate i in N {
        observe Y[i] ~ normal(mu[i], sigma)
    }
}
";
        let (post3, mg3) = bind_num(vec_offset_src, &data);
        assert_eq!(mg3.hoisted_linear_predictors, 1);
        let lg3 = mg3
            .graph
            .factors()
            .iter()
            .find_map(|f| match &f.kind {
                IrFactorKind::LinearGaussian(s) => Some(s.as_ref()),
                _ => None,
            })
            .expect("LinearGaussian factor");
        assert_eq!(lg3.p, k);
        assert_eq!(lg3.offset, OffsetKind::Scalar);
        assert_mg_parity(
            &post3,
            &mg3,
            &[vec![0.2, -0.1, 0.3, -0.2, 0.1, -0.3, 1.2, -0.5]],
        );

        // 4. Fallback control: nonlinear mean `sin(dot(Xc[i], b))` must not emit LinearGaussian
        //    and must still match `ReducedPosterior` exactly.
        let nonlin_src = r"
model nonlin_reg[N, Kc](Xc: real[N, Kc], Y: real[N]) {
    b: real[Kc] ~ normal(0.0, 1.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe Y[i] ~ normal(sin(dot(Xc[i], b)), sigma)
    }
}
";
        let (post4, mg4) = bind_num(nonlin_src, &data);
        assert_eq!(mg4.hoisted_linear_predictors, 0);
        assert_mg_parity(&post4, &mg4, &[vec![0.2, -0.1, 0.3, -0.2, 0.1, -0.3, -0.4]]);

        // 5. Sparsity guard: sparse crossed-effects design (`200 x 100`, 2 nonzeros/row -> 2% dense)
        //    must stay sparse (0 `LinearGaussian` factors) so diagonal Schur blocks are preserved.
        let crossed_src = r"
model sparse_crossed[N, G1, G2](g1: index[G1][N], g2: index[G2][N], y: real[N]) {
    a: real[G1] ~ normal(0.0, 1.0)
    b: real[G2] ~ normal(0.0, 1.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe y[i] ~ normal(a[g1[i]] + b[g2[i]], sigma)
    }
}
";
        let (nc, g1_len, g2_len) = (200_usize, 50_usize, 50_usize);
        let g1_idx: Vec<usize> = (0..nc).map(|i| i % g1_len).collect();
        let g2_idx: Vec<usize> = (0..nc).map(|i| (i * 7 + 3) % g2_len).collect();
        let yc: Vec<f64> = (0..nc).map(|i| ((i as f64) * 0.23).sin()).collect();
        let crossed_data = BoundData::new()
            .with_dim("N", nc)
            .with_dim("G1", g1_len)
            .with_dim("G2", g2_len)
            .with_indices("g1", &g1_idx)
            .with_indices("g2", &g2_idx)
            .with_reals("y", yc);
        let (post5, mg5) = bind_num(crossed_src, &crossed_data);
        assert_eq!(
            mg5.hoisted_linear_predictors, 0,
            "sparse 200x100 crossed-effects design must not densify into LinearGaussian"
        );
        assert!(
            mg5.graph
                .factors()
                .iter()
                .all(|f| !matches!(f.kind, IrFactorKind::LinearGaussian(_))),
            "sparse crossed-effects design must keep scalar Normal factors"
        );
        assert!(
            mg5.schur_blocks.iter().any(|b| b.is_diagonal),
            "sparse crossed-effects design must preserve diagonal Schur blocks"
        );
        let q5: Vec<f64> = (0..mg5.dim)
            .map(|i| 0.05 * ((i as f64) * 0.19).cos())
            .collect();
        assert_mg_parity(&post5, &mg5, &[q5]);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn partial_centering_lowers_to_l2_model_graph_with_exact_parity() {
        use numenomics_model::Posterior;

        // Non-Gaussian hierarchical GLMM: Pass 4 Gaussian collapse does not apply, so Pass 5
        // continuous partial centering fires with per-group alphas across heterogeneous counts.
        let src = r"
model hier_glmm_pc[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.5)
    plate j in G {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(alpha[g[i]])
    }
}
";
        let mut g_idx = Vec::new();
        let mut y_vals = Vec::new();
        let counts = [1_usize, 2, 5, 12, 20];
        for (grp, &cnt) in counts.iter().enumerate() {
            for k in 0..cnt {
                g_idx.push(grp);
                y_vals.push(i64::from((grp + k) % 2 == 0));
            }
        }
        let data = BoundData::new()
            .with_dim("G", counts.len())
            .with_dim("N", g_idx.len())
            .with_indices("g", &g_idx)
            .with_ints("y", y_vals);
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
        let plan =
            crate::compile_plan_for_data(&model, crate::CompileOptions::default(), Some(&data))
                .expect("compile_plan_for_data");
        assert!(
            !plan.partial_centerings.is_empty(),
            "expected partial_center to fire on heterogeneous hierarchical GLMM"
        );
        let post = crate::ReducedPosterior::bind(plan, &data).expect("bind posterior");
        let mg = post
            .build_model_graph(&data, "num")
            .expect("partial_center plan must build ModelGraph");
        assert_eq!(mg.dim, post.layout().total_dim);
        let q1: Vec<f64> = (0..mg.dim)
            .map(|i| 0.15 * ((i as f64) + 1.0).sin())
            .collect();
        let q2: Vec<f64> = (0..mg.dim)
            .map(|i| -0.25 + 0.1 * ((i as f64) * 0.7).cos())
            .collect();
        assert_mg_parity(&post, &mg, &[q1, q2]);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn thin_qr_regression_lowers_to_l2_model_graph_with_exact_parity() {
        use numenomics_model::Posterior;

        let src = r"
model collinear_lm[N, P](X: real[N, P], y: real[N]) {
    alpha ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 3.0)
    sigma: positive ~ half_normal(2.0)
    mu = alpha + X @ beta
    plate i in N {
        observe y[i] ~ normal(mu[i], sigma)
    }
}
";
        let n_obs = 16_usize;
        let n_pred = 3_usize;
        let mut x_vals = Vec::with_capacity(n_obs * n_pred);
        let mut y_vals = Vec::with_capacity(n_obs);
        for row in 0..n_obs {
            let t_row = (row as f64 - 7.5) / 5.0;
            let x0 = t_row;
            let x1 = 0.95 * t_row + 0.08 * ((row as f64) * 0.9).sin();
            let x2 = -0.85 * t_row + 0.12 * ((row as f64) * 1.3).cos();
            x_vals.extend_from_slice(&[x0, x1, x2]);
            y_vals.push(0.5 + 1.2 * x0 - 0.4 * x1 + 0.2 * x2 + 0.1 * ((row as f64) * 0.5).sin());
        }
        let data = BoundData::new()
            .with_dim("N", n_obs)
            .with_dim("P", n_pred)
            .with_reals("X", x_vals)
            .with_reals("y", y_vals);
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
        let plan =
            crate::compile_plan_for_data(&model, crate::CompileOptions::default(), Some(&data))
                .expect("compile_plan_for_data");
        assert!(
            !plan.thin_qr_rewrites.is_empty(),
            "expected thin_qr to fire on collinear design matrix"
        );
        let post = crate::ReducedPosterior::bind(plan, &data).expect("bind posterior");
        let mg = post
            .build_model_graph(&data, "num")
            .expect("thin_qr plan must build ModelGraph");
        assert_eq!(mg.dim, post.layout().total_dim);
        let q1: Vec<f64> = (0..mg.dim)
            .map(|i| 0.2 * ((i as f64) * 0.8 + 0.3).sin())
            .collect();
        let q2: Vec<f64> = (0..mg.dim)
            .map(|i| -0.15 + 0.12 * ((i as f64) * 1.1).cos())
            .collect();
        assert_mg_parity(&post, &mg, &[q1, q2]);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn thin_qr_with_leading_affine_peel_lowers_and_matches_peeled_density_parity() {
        use numenomics_model::Posterior;

        let src = r"
model salted_peel_qr[seq D = 5](A: real[D, D], b: real[D], log_abs_det_A: real) {
    z: real[D] ~ flat()
    u = A @ z + b
    mu = u[0]
    log_tau = u[1]
    tau = exp(log_tau)
    potential(z) += normal_lpdf(mu, 0.0, 2.0)
        + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
        + normal_lpdf(u[2], mu, tau)
        + normal_lpdf(u[3], mu, tau)
        + normal_lpdf(u[4], mu, tau)
        + log_abs_det_A
}
";
        let dim = 5_usize;
        let mut flat_a = vec![0.0_f64; dim * dim];
        for row in 0..dim {
            flat_a[row * dim + row] = 1.2 + 0.05 * (row % 5) as f64;
            if row + 1 < dim {
                flat_a[(row + 1) * dim + row] = 0.15 * if row % 2 == 0 { 1.0 } else { -1.0 };
                flat_a[row * dim + (row + 1)] = 0.07;
            }
        }
        let shift: Vec<f64> = (0..dim).map(|i| -0.25 + 0.1 * (i % 4) as f64).collect();
        let orig_peel =
            AffinePeel::new(flat_a.clone(), shift.clone(), dim, "u").expect("invertible A");
        let data = BoundData::new()
            .with_reals("A", flat_a)
            .with_reals("b", shift)
            .with_reals("log_abs_det_A", vec![orig_peel.log_abs_det_a]);
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
        let plan =
            crate::compile_plan_for_data(&model, crate::CompileOptions::default(), Some(&data))
                .expect("compile_plan_for_data");
        assert!(
            !plan.thin_qr_rewrites.is_empty(),
            "expected thin_qr on 5x5 salted matrix"
        );
        let post = crate::ReducedPosterior::bind(plan, &data).expect("bind posterior");
        let mg = post
            .build_model_graph(&data, "num")
            .expect("thin_qr + affine peel must still build ModelGraph");
        let peel = mg
            .affine_peel
            .as_ref()
            .expect("expected Pass 0 affine peel after Thin-QR");
        assert_eq!(
            mg.funnel_edges.len(),
            3,
            "expected 3 funnel edges in u-space"
        );

        let peeled_cd = mg
            .compile_peeled_density()
            .expect("peeled density present")
            .expect("compile_peeled_density");
        let mut sc = numenomics_ir::DensityScratch::default();
        let mut eval = post.evaluator();
        let theta = vec![0.1, -0.2, 0.3, -0.15, 0.25];
        let mut g_post = vec![0.0; dim];
        let numenomics_model::Outcome::Finite(lp_post) = eval.value_grad(&theta, &mut g_post)
        else {
            panic!("posterior eval failed");
        };
        let mut u_vec = vec![0.0; dim];
        for row in 0..dim {
            let mut acc = peel.shift_b[row];
            for col in 0..dim {
                acc += peel.matrix_a[row * dim + col] * theta[col];
            }
            u_vec[row] = acc;
        }
        let mut g_u = vec![0.0; dim];
        let lp_u = peeled_cd.log_density_grad(&u_vec, &mut g_u, &mut sc);
        assert!(
            (lp_u - lp_post).abs() < 1e-11 * (1.0 + lp_post.abs()),
            "peeled logp mismatch: lp_u={lp_u}, lp_post={lp_post}"
        );
        let mut g_theta_from_peel = vec![0.0; dim];
        for col in 0..dim {
            let mut acc = 0.0;
            for row in 0..dim {
                acc += peel.matrix_a[row * dim + col] * g_u[row];
            }
            g_theta_from_peel[col] = acc;
        }
        for col in 0..dim {
            assert!(
                (g_theta_from_peel[col] - g_post[col]).abs() < 1e-11 * (1.0 + g_post[col].abs()),
                "peeled grad[{col}] mismatch: peel={} post={}",
                g_theta_from_peel[col],
                g_post[col]
            );
        }
    }

    #[test]
    fn build_native_model_graph_bails_out_on_multi_obs_eliminations() {
        let src = r"
model multi_obs_peel[G](y1: real[G], y2: real[G]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    sigma: positive ~ half_normal(2)
    plate g in G {
        alpha[g] ~ normal(mu, tau)
        observe y1[g] ~ normal(alpha[g], sigma)
        observe y2[g] ~ normal(alpha[g], sigma)
    }
}
";
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
        let plan =
            crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
        assert!(
            !plan.multi_obs_eliminations.is_empty(),
            "expected multi_obs_eliminations to fire on multi_obs_peel"
        );
        let bound = BoundData::new()
            .with_dim("G", 3)
            .with_reals("y1", vec![0.5, -0.3, 1.2])
            .with_reals("y2", vec![0.7, -0.1, 0.9]);
        let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
        assert!(
            post.build_model_graph(&bound, "num").is_none(),
            "build_native_model_graph MUST return None when multi_obs_eliminations is non-empty"
        );
    }

    #[test]
    fn parameter_independent_opaque_factor_emits_opaque_leaf_and_fails_compile_density_closed() {
        // A constant (parameter-independent) truncated observation has empty parameter `deps`.
        // `emit_opaque_deps` must still emit an `OpaqueLeaf` so `mg.compile_density()` fails
        // closed instead of silently dropping constant log-density mass under `ExactNorm`.
        let src = r"
model const_opaque_mass(y_const: real, y_obs: real) {
    mu ~ normal(0, 2)
    observe y_obs ~ normal(mu, 1)
    observe y_const ~ normal(0.0, 1.0) | trunc(-2.0, 2.0)
}
";
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
        let plan =
            crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
        let bound = BoundData::new()
            .with_reals("y_const", vec![0.25])
            .with_reals("y_obs", vec![0.5]);
        let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
        let mg = post
            .build_model_graph(&bound, "num")
            .expect("build_model_graph");
        assert!(
            mg.graph.has_opaque(),
            "parameter-independent opaque factor MUST mark FactorGraph::has_opaque() = true"
        );
        assert!(
            mg.compile_density().is_err(),
            "ModelGraph::compile_density() MUST fail closed on parameter-independent opaque factor"
        );
    }

    #[test]
    fn constant_mv_normal_and_mv_normal_chol_fail_compile_density_closed() {
        // Constant `mv_normal` and `mv_normal_chol` observations contribute a non-zero constant
        // log-density (`-0.5 * (2*ln(2*pi) + 1^2 + 2^2) ≈ -4.337877` nats) with empty parameter
        // dependencies. Both MUST emit an `OpaqueLeaf` so `mg.compile_density()` fails closed
        // instead of silently dropping constant mass under `ExactNorm`.
        let reg = numenomics_syntax::ModuleRegistry::new();
        for (name, dist_call) in [
            ("const_mvn", "observe y ~ mv_normal(m0, S0)"),
            ("const_mvn_chol", "observe y ~ mv_normal_chol(m0, S0)"),
        ] {
            let src = format!(
                r"
model {name}[D = 2](y: real[D], m0: real[D], S0: real[D, D]) {{
    mu ~ normal(0, 2)
    {dist_call}
}}
"
            );
            let model = numenomics_syntax::compile_source(&src, &reg, Some(name)).expect("compile");
            let plan = crate::compile_plan(&model, crate::CompileOptions::default())
                .expect("compile_plan");
            let bound = BoundData::new()
                .with_reals("y", vec![1.0, 2.0])
                .with_reals("m0", vec![0.0, 0.0])
                .with_reals("S0", vec![1.0, 0.0, 0.0, 1.0]);
            let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
            let mg = post
                .build_model_graph(&bound, "num")
                .expect("build_model_graph");
            assert!(
                mg.graph.has_opaque(),
                "{name}: constant multivariate normal factor MUST mark FactorGraph::has_opaque() = true"
            );
            assert!(
                mg.compile_density().is_err(),
                "{name}: ModelGraph::compile_density() MUST fail closed instead of dropping constant log-density mass"
            );
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::similar_names
    )]
    fn probit_potential_with_normal_cdf_and_select_compiles_to_l2_with_exact_parity() {
        // Mirrors `v09_german_credit_probit.num`: `potential` using `normal_cdf` + `select`
        // with asymptotic tail `else` arm (`1/(z*z)` and `log(-z)`), weighted by `y[n]` and
        // `1 - y[n]`. Verifies L2 compilation (`!has_opaque()`), `CondBranchBatch` fusion,
        // exact value & reverse-AD parity vs `ReducedPosterior`, `RefInterpreter`, and FD on
        // both all-`then` and mixed `then`/`else` points, plus extreme overflow rejection.
        let src = r"
model probit_select_test[N, P](X: real[N, P], y: real[N]) {
    weights: real[P] ~ normal(0.0, 2.0)
    eta = X @ weights
    plate n in N {
        z = eta[n]
        nz = -z
        iz2 = 1.0 / (z * z)
        iz2_neg = 1.0 / (nz * nz)
        lp_pos = select(
            z >= -20.0,
            log(normal_cdf(z)),
            -0.5 * z * z - log(-z) - 0.9189385332046727
                + log1p(-1.0 * iz2 + 2.5 * iz2 * iz2)
        )
        lp_neg = select(
            nz >= -20.0,
            log(normal_cdf(nz)),
            -0.5 * nz * nz - log(-nz) - 0.9189385332046727
                + log1p(-1.0 * iz2_neg + 2.5 * iz2_neg * iz2_neg)
        )
        potential(weights) += y[n] * lp_pos + (1.0 - y[n]) * lp_neg
    }
}
";
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
        let n = 24usize;
        let p = 5usize;
        let mut x = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            for j in 0..p {
                let v = if j + 1 == p {
                    1.0
                } else {
                    ((i as f64) * 0.43 + (j as f64) * 1.17).sin() * 1.5
                };
                x.push(v);
            }
            y.push(if i % 3 == 0 { 1.0 } else { 0.0 });
        }
        let x_ref = x.clone();
        let y_ref = y.clone();
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_dim("P", p)
            .with_reals("X", x)
            .with_reals("y", y);
        let plan = crate::compile_plan_with_data(&model, crate::CompileOptions::default(), &bound)
            .expect("compile_plan");
        let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
        let mg = post
            .build_model_graph(&bound, "num")
            .expect("build_model_graph");
        assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
        assert!(
            !mg.graph.has_opaque(),
            "probit potential with normal_cdf/select must not emit OpaqueLeaf"
        );
        let cd = mg.compile_density().expect("compile_density");
        let cb = cd.cond_branch_summary();
        assert_eq!(
            cb.batch_count, 2,
            "expected active + zero-scale batches: {cb:?}"
        );
        assert_eq!(cb.max_batch_lanes, n);
        assert_eq!(cb.select_batch_count, 0);

        let ref_data = numenomics_ref::DataEnv::default()
            .with_dim("N", n)
            .with_dim("P", p)
            .with_reals("X", x_ref)
            .with_reals("y", y_ref);
        let ref_interp = numenomics_ref::RefInterpreter::new(&model);
        let eval_ref = |qv: &[f64]| -> f64 {
            let params = numenomics_ref::ParamEnv::default().with_reals("weights", qv.to_vec());
            match ref_interp.eval_log_density(&ref_data, &params) {
                numenomics_model::Outcome::Finite(v) => v,
                other => panic!("unexpected RefInterpreter outcome: {other:?}"),
            }
        };
        let mut dsc = numenomics_ir::DensityScratch::default();
        let mut rsc = crate::ReducedScratch::default();
        let dim = post.layout.total_dim;
        assert_eq!(dim, p);

        for (label, q) in [
            ("interior_all_then", vec![0.2, -0.3, 0.15, -0.1, 0.05]),
            ("mixed_then_else_tails", vec![15.0, -14.0, 12.0, -11.0, 4.0]),
        ] {
            let mut g_cd = vec![0.0; dim];
            let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut dsc);
            let mut g_red = vec![0.0; dim];
            let lp_red = match post.eval_value_grad(&q, &mut g_red, &mut rsc) {
                numenomics_model::Outcome::Finite(v) => v,
                other => panic!("{label}: unexpected ReducedPosterior outcome {other:?}"),
            };
            let lp_ref = eval_ref(&q);
            assert!(
                (lp_cd - lp_red).abs() < 1e-10,
                "{label}: lp_cd={lp_cd} vs lp_red={lp_red}"
            );
            assert!(
                (lp_cd - lp_ref).abs() < 1e-10,
                "{label}: lp_cd={lp_cd} vs lp_ref={lp_ref}"
            );
            for j in 0..dim {
                assert!(
                    (g_cd[j] - g_red[j]).abs() < 1e-10,
                    "{label}[{j}]: g_cd={} vs g_red={}",
                    g_cd[j],
                    g_red[j]
                );
                // Central finite-difference check on `RefInterpreter`.
                let eps = 1e-6;
                let (mut qp, mut qm) = (q.clone(), q.clone());
                qp[j] += eps;
                qm[j] -= eps;
                let fd = (eval_ref(&qp) - eval_ref(&qm)) / (2.0 * eps);
                let scale = fd.abs().max(1.0);
                assert!(
                    (g_cd[j] - fd).abs() < 1e-6 * scale,
                    "{label}[{j}]: g_cd={} vs fd={fd}",
                    g_cd[j]
                );
            }
        }

        // Extreme input triggering overflow in asymptotic tail MUST reject cleanly (including
        // on `scale == 0.0` complement lanes).
        let q_ovf = vec![1e200; dim];
        let mut g_ovf = vec![0.0; dim];
        let lp_ovf = cd.log_density_grad(&q_ovf, &mut g_ovf, &mut dsc);
        assert!(!lp_ovf.is_finite(), "overflow must reject: {lp_ovf}");
        assert!(!matches!(
            post.eval_value_grad(&q_ovf, &mut g_ovf, &mut rsc),
            numenomics_model::Outcome::Finite(_)
        ));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::similar_names
    )]
    fn scan_all_stochastic_volatility_and_nonlinear_recurrence_compile_to_l2_with_exact_parity() {
        let reg = numenomics_syntax::ModuleRegistry::new();

        // 1. Stationary AR(1) stochastic volatility with T = 40 (> old len=8 opaque cliff).
        let sv_src = r"
model sv_scan_l2[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
        let t_sv = 40usize;
        let y_sv: Vec<f64> = (0..t_sv).map(|i| ((i as f64) * 0.37).sin() * 1.1).collect();
        let y_sv_ref = y_sv.clone();
        let sv_bound = BoundData::new().with_dim("T", t_sv).with_reals("y", y_sv);
        let sv_model = numenomics_syntax::compile_source(sv_src, &reg, None).expect("compile sv");
        let sv_plan =
            crate::compile_plan_with_data(&sv_model, crate::CompileOptions::default(), &sv_bound)
                .expect("plan sv");
        let sv_post = crate::ReducedPosterior::bind(sv_plan, &sv_bound).expect("bind sv");
        let sv_mg = sv_post.build_model_graph(&sv_bound, "num").expect("mg sv");
        assert_eq!(sv_mg.lift_level, numenomics_ir::LiftLevel::L2);
        assert!(!sv_mg.graph.has_opaque());
        assert!(
            sv_mg.sv_tridiag_transport.is_some(),
            "SV tridiag transport must remain active after L2 scan_all lowering"
        );
        let sv_cd = sv_mg.compile_density().expect("compile_density sv");
        let sv_ref_data = numenomics_ref::DataEnv::default()
            .with_dim("T", t_sv)
            .with_reals("y", y_sv_ref);
        let sv_ref = numenomics_ref::RefInterpreter::new(&sv_model);

        let dim_sv = sv_post.layout.total_dim;
        let q_sv: Vec<f64> = (0..dim_sv)
            .map(|i| 0.15 * ((i as f64) * 0.23).cos())
            .collect();
        let mut g_cd = vec![0.0; dim_sv];
        let mut g_red = vec![0.0; dim_sv];
        let mut dsc = numenomics_ir::DensityScratch::default();
        let mut rsc = crate::ReducedScratch::default();
        let lp_cd = sv_cd.log_density_grad(&q_sv, &mut g_cd, &mut dsc);
        let lp_red = match sv_post.eval_value_grad(&q_sv, &mut g_red, &mut rsc) {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("unexpected sv ReducedPosterior outcome: {other:?}"),
        };
        let phi_u = q_sv[1];
        let phi_unit = 1.0 / (1.0 + (-phi_u).exp());
        let sigma_u = q_sv[2];
        let sigma = sigma_u.exp();
        let sv_jac = phi_unit.ln() + (1.0 - phi_unit).ln() + sigma_u;
        let sv_params = numenomics_ref::ParamEnv::default()
            .with_real("mu", q_sv[0])
            .with_real("phi_unit", phi_unit)
            .with_real("sigma", sigma)
            .with_reals("h_std", q_sv[3..].to_vec());
        let lp_ref = match sv_ref.eval_log_density(&sv_ref_data, &sv_params) {
            numenomics_model::Outcome::Finite(v) => v + sv_jac,
            other => panic!("unexpected sv RefInterpreter outcome: {other:?}"),
        };
        assert!(
            (lp_cd - lp_red).abs() < 1e-10,
            "sv lp_cd={lp_cd} vs lp_red={lp_red}"
        );
        assert!(
            (lp_cd - lp_ref).abs() < 1e-10,
            "sv lp_cd={lp_cd} vs lp_ref={lp_ref}"
        );
        for j in 0..dim_sv {
            assert!(
                (g_cd[j] - g_red[j]).abs() < 1e-10,
                "sv grad[{j}]: cd={} vs red={}",
                g_cd[j],
                g_red[j]
            );
        }

        // 2. General nonlinear stateful `scan_all` (T = 24, no SV transport).
        let nl_src = r"
model nonlinear_scan_l2[seq T](y: real[T]) {
    alpha ~ normal(0, 1)
    eps: real[T] ~ normal(0, 1)
    s0 = alpha + 0.5 * eps[0]
    s = scan_all t in T init s0 with |prev| {
        select(t == 0, s0, 0.6 * prev + 0.25 * tanh(prev) + 0.4 * eps[t])
    }
    plate t in T {
        observe y[t] ~ normal(s[t], 0.8)
    }
}
";
        let t_nl = 24usize;
        let y_nl: Vec<f64> = (0..t_nl).map(|i| ((i as f64) * 0.51).sin()).collect();
        let y_nl_ref = y_nl.clone();
        let nl_bound = BoundData::new().with_dim("T", t_nl).with_reals("y", y_nl);
        let nl_model = numenomics_syntax::compile_source(nl_src, &reg, None).expect("compile nl");
        let nl_plan =
            crate::compile_plan_with_data(&nl_model, crate::CompileOptions::default(), &nl_bound)
                .expect("plan nl");
        let nl_post = crate::ReducedPosterior::bind(nl_plan, &nl_bound).expect("bind nl");
        let nl_mg = nl_post.build_model_graph(&nl_bound, "num").expect("mg nl");
        assert_eq!(nl_mg.lift_level, numenomics_ir::LiftLevel::L2);
        assert!(!nl_mg.graph.has_opaque());
        assert!(nl_mg.sv_tridiag_transport.is_none());
        let nl_cd = nl_mg.compile_density().expect("compile_density nl");
        let nl_ref_data = numenomics_ref::DataEnv::default()
            .with_dim("T", t_nl)
            .with_reals("y", y_nl_ref);
        let nl_ref = numenomics_ref::RefInterpreter::new(&nl_model);

        let dim_nl = nl_post.layout.total_dim;
        let q_nl: Vec<f64> = (0..dim_nl)
            .map(|i| 0.2 * ((i as f64) * 0.41).sin())
            .collect();
        let mut g_nl_cd = vec![0.0; dim_nl];
        let mut g_nl_red = vec![0.0; dim_nl];
        let lp_nl_cd = nl_cd.log_density_grad(&q_nl, &mut g_nl_cd, &mut dsc);
        let lp_nl_red = match nl_post.eval_value_grad(&q_nl, &mut g_nl_red, &mut rsc) {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("unexpected nl ReducedPosterior outcome: {other:?}"),
        };
        let nl_params = numenomics_ref::ParamEnv::default()
            .with_real("alpha", q_nl[0])
            .with_reals("eps", q_nl[1..].to_vec());
        let lp_nl_ref = match nl_ref.eval_log_density(&nl_ref_data, &nl_params) {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("unexpected nl RefInterpreter outcome: {other:?}"),
        };
        assert!(
            (lp_nl_cd - lp_nl_red).abs() < 1e-10,
            "nl lp_cd={lp_nl_cd} vs lp_red={lp_nl_red}"
        );
        assert!(
            (lp_nl_cd - lp_nl_ref).abs() < 1e-10,
            "nl lp_cd={lp_nl_cd} vs lp_ref={lp_nl_ref}"
        );
        for j in 0..dim_nl {
            assert!(
                (g_nl_cd[j] - g_nl_red[j]).abs() < 1e-10,
                "nl grad[{j}]: cd={} vs red={}",
                g_nl_cd[j],
                g_nl_red[j]
            );
        }
    }

    #[test]
    fn oversized_scan_all_and_unsupported_potential_fail_closed() {
        let reg = numenomics_syntax::ModuleRegistry::new();

        // 1. Stateful `scan_all` exceeding `MAX_STATEFUL_SCAN_STEPS = 512` MUST fail closed
        //    to `OpaqueLeaf` (never silently dropped or OOM).
        let big_scan_src = r"
model big_scan_fail_closed[seq T](y: real[T]) {
    eps: real[T] ~ normal(0, 1)
    s0 = eps[0]
    s = scan_all t in T init s0 with |prev| {
        select(t == 0, s0, 0.7 * prev + eps[t])
    }
    plate t in T {
        observe y[t] ~ normal(s[t], 1.0)
    }
}
";
        let t_big = 540usize;
        let bound_big = BoundData::new()
            .with_dim("T", t_big)
            .with_reals("y", vec![0.1; t_big]);
        let model_big =
            numenomics_syntax::compile_source(big_scan_src, &reg, None).expect("compile big");
        let plan_big =
            crate::compile_plan_with_data(&model_big, crate::CompileOptions::default(), &bound_big)
                .expect("plan big");
        let post_big = crate::ReducedPosterior::bind(plan_big, &bound_big).expect("bind big");
        let mg_big = post_big
            .build_model_graph(&bound_big, "num")
            .expect("mg big");
        assert!(
            mg_big.graph.has_opaque(),
            "oversized stateful scan_all must emit OpaqueLeaf"
        );
        assert!(
            mg_big.compile_density().is_err(),
            "oversized stateful scan_all must fail compile_density closed"
        );

        // 2. Unsupported opaque `potential` (`normal_lpdf` with unconstrained sign-free scale)
        //    MUST fail closed (`compile_density().is_err()`).
        let unc_pot_src = r"
model unc_pot_fail_closed {
    x ~ normal(0, 1)
    s ~ normal(1, 0.5)
    potential(x) += normal_lpdf(0.5, x, s)
}
";
        let model_unc =
            numenomics_syntax::compile_source(unc_pot_src, &reg, None).expect("compile unc");
        let bound_empty = BoundData::new();
        let plan_unc =
            crate::compile_plan(&model_unc, crate::CompileOptions::default()).expect("plan unc");
        let post_unc = crate::ReducedPosterior::bind(plan_unc, &bound_empty).expect("bind unc");
        let mg_unc = post_unc
            .build_model_graph(&bound_empty, "num")
            .expect("mg unc");
        assert!(
            mg_unc.compile_density().is_err(),
            "unconstrained-scale potential must fail compile_density closed"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::similar_names)]
    fn coalesced_normal_scan_handles_extreme_matched_scales_1e_neg200_and_1e200() {
        // Astra R1 P1 #1: `try_lower_plated_varying_scale_normal_factor` must standardize
        // `(y - mu) / sigma` BEFORE squaring so matched extreme scales `y = sigma = 1e-200`
        // and `y = sigma = 1e200` neither underflow nor overflow `diff^2`.
        let reg = numenomics_syntax::ModuleRegistry::new();
        let src = r"
model extreme_scale_scan[seq T](y: real[T]) {
    mu ~ normal(0, 10000)
    h_std: real[T] ~ normal(0, 1)
    h0 = mu + 0.01 * h_std[0]
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + 0.5 * (prev - mu) + 0.01 * h_std[t])
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
        let t_len = 24usize;
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
        let log10_200 = 200.0 * std::f64::consts::LN_10;

        for (label, y_val, mu_val) in [
            ("tiny_1e_neg200", 1e-200_f64, -2.0 * log10_200),
            ("huge_1e200", 1e200_f64, 2.0 * log10_200),
        ] {
            let y_vec = vec![y_val; t_len];
            let bound = BoundData::new()
                .with_dim("T", t_len)
                .with_reals("y", y_vec.clone());
            let plan =
                crate::compile_plan_with_data(&model, crate::CompileOptions::default(), &bound)
                    .expect("plan");
            let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
            let mg = post.build_model_graph(&bound, "num").expect("mg");
            assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
            assert!(!mg.graph.has_opaque());
            let cd = mg.compile_density().expect("compile_density");

            let dim = post.layout.total_dim;
            let mut q = vec![0.0_f64; dim];
            q[0] = mu_val;

            let mut dsc = numenomics_ir::DensityScratch::default();
            let mut g_cd = vec![0.0; dim];
            let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut dsc);

            let ref_data = numenomics_ref::DataEnv::default()
                .with_dim("T", t_len)
                .with_reals("y", y_vec);
            let ref_interp = numenomics_ref::RefInterpreter::new(&model);
            let eval_ref = |qv: &[f64]| -> f64 {
                let params = numenomics_ref::ParamEnv::default()
                    .with_real("mu", qv[0])
                    .with_reals("h_std", qv[1..].to_vec());
                match ref_interp.eval_log_density(&ref_data, &params) {
                    numenomics_model::Outcome::Finite(v) => v,
                    other => panic!("{label}: unexpected RefInterpreter outcome: {other:?}"),
                }
            };
            let lp_ref = eval_ref(&q);
            assert!(
                lp_cd.is_finite() && (lp_cd - lp_ref).abs() < 1e-8 * lp_ref.abs().max(1.0),
                "{label}: lp_cd={lp_cd} vs lp_ref={lp_ref}"
            );

            // At `y == sigma = exp(0.5 * mu)` with `h_std == 0`, each likelihood term has
            // `z = 1` so `d/d(mu) [-0.5*mu - 0.5*z^2] = -0.5 + 0.5*1^2 = 0.0`, leaving only
            // the prior gradient `-mu / 10000^2`!
            let expected_dmu = -mu_val / (10000.0 * 10000.0);
            assert!(
                (g_cd[0] - expected_dmu).abs() < 1e-9,
                "{label}: d/d(mu)={:.12e} vs expected={expected_dmu:.12e}",
                g_cd[0]
            );
            // Also verify `d/d(h_std[0])` against central finite differences on `RefInterpreter`.
            let eps = 1e-6;
            for j in [0usize, 1, t_len] {
                let (mut qp, mut qm) = (q.clone(), q.clone());
                qp[j] += eps;
                qm[j] -= eps;
                let fd = (eval_ref(&qp) - eval_ref(&qm)) / (2.0 * eps);
                assert!(
                    (g_cd[j] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                    "{label}[{j}]: g_cd={} vs fd={fd}",
                    g_cd[j]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn batched_log_normal_cdf_preserves_ieee_subnormal_tails() {
        // Astra R1 P1 #2: unbounded / `lb < -37` batched `log(normal_cdf(x))` (>= 8 lanes,
        // including zero-scaled complementary arms) must preserve representable IEEE subnormal
        // tails (`x = -38.4`, `-38.0`) instead of flushing `< -708` to `0.0` via `vmath::exp`,
        // while still rejecting underflow (`x = -40.0`).
        let reg = numenomics_syntax::ModuleRegistry::new();
        let src = r"
model batched_subnormal_cdf[N](y: real[N]) {
    z: real[N] ~ normal(0, 100)
    plate n in N {
        zn = z[n]
        lp_pos = select(zn >= -50.0, log(normal_cdf(zn)), -1000.0)
        lp_neg = select(zn >= -50.0, log(normal_cdf(zn)), -1000.0)
        potential(z) += y[n] * lp_pos + (1.0 - y[n]) * lp_neg
    }
}
";
        let n = 10usize; // >= 8 lanes exercises the batched vector path
        let y_vec: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("y", y_vec.clone());
        let plan = crate::compile_plan_with_data(&model, crate::CompileOptions::default(), &bound)
            .expect("plan");
        let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
        let mg = post.build_model_graph(&bound, "num").expect("mg");
        assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
        assert!(!mg.graph.has_opaque());
        let cd = mg.compile_density().expect("compile_density");
        assert!(cd.cond_branch_summary().batch_count >= 1);

        let ref_data = numenomics_ref::DataEnv::default()
            .with_dim("N", n)
            .with_reals("y", y_vec);
        let ref_interp = numenomics_ref::RefInterpreter::new(&model);
        let mut dsc = numenomics_ir::DensityScratch::default();

        for x in [-40.0_f64, -38.4, -38.0, -37.01, -37.0, -36.99, 0.0, 40.0] {
            let q = vec![x; n];
            let mut g_cd = vec![0.0; n];
            let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut dsc);
            let params = numenomics_ref::ParamEnv::default().with_reals("z", q.clone());
            let ref_out = ref_interp.eval_log_density(&ref_data, &params);
            match ref_out {
                numenomics_model::Outcome::Finite(lp_ref) => {
                    assert!(
                        lp_cd.is_finite(),
                        "x={x}: CompiledDensity rejected finite RefInterpreter point (lp_ref={lp_ref})"
                    );
                    // Subnormal `exp(normal_lcdf(-38.4))` has ~4-bit mantissa quantization
                    // (`~0.027` per lane) in `RefInterpreter`'s `log(exp(lcdf))`, while smooth
                    // `normal_lcdf(x)` is exact to `< 1e-7` everywhere else.
                    let tol = if x < -38.0 { 0.05 * n as f64 } else { 1e-7 };
                    assert!(
                        (lp_cd - lp_ref).abs() < tol,
                        "x={x}: lp_cd={lp_cd} vs lp_ref={lp_ref} (tol={tol})"
                    );
                    let mut g_fg = vec![0.0; n];
                    let lp_fg = mg
                        .graph
                        .eval_log_density_grad(&q, &mut g_fg)
                        .expect("fg eval");
                    assert!(
                        (lp_cd - lp_fg).abs() < 1e-10,
                        "x={x}: cd={lp_cd} fg={lp_fg}"
                    );
                    for j in 0..n {
                        assert!(
                            (g_cd[j] - g_fg[j]).abs() < 1e-10,
                            "x={x} grad[{j}]: cd={} fg={}",
                            g_cd[j],
                            g_fg[j]
                        );
                    }
                }
                _ => {
                    assert!(
                        !lp_cd.is_finite(),
                        "x={x}: CompiledDensity accepted non-finite RefInterpreter point (lp_cd={lp_cd})"
                    );
                }
            }
        }
    }

    #[test]
    fn expr_dag_within_budget_tracks_max_depth_on_shared_subtree() {
        // Astra R1 P2 #6: a shared subtree `S` reachable via both a short path (depth 1 + 3 = 4)
        // and a deep path (depth 1 + 5 + 3 = 9) MUST report max depth 9 regardless of child order.
        let mut s = Expr::slot(0);
        for _ in 0..3 {
            s = s.sigmoid(); // height 3, 4 distinct nodes
        }
        let mut deep = s.clone();
        for _ in 0..5 {
            deep = -deep; // height 8, +5 distinct nodes
        }
        // `s.clone()` shares its inner `Arc` child (height 2, 3 nodes) while creating a distinct
        // outer `Arc` in each parent, yielding 3 + 1 + 1 + 5 + 1 = 11 distinct DAG nodes (vs 15
        // expanded tree nodes) and exact max path depth 9.
        let root_short_left = s.clone() + deep.clone();
        let root_short_right = deep + s;

        for root in [&root_short_left, &root_short_right] {
            assert!(
                !expr_dag_within_budget(root, 100, 8),
                "depth 9 DAG must exceed max_depth=8"
            );
            assert!(
                expr_dag_within_budget(root, 100, 9),
                "depth 9 DAG must fit max_depth=9"
            );
            assert!(
                !expr_dag_within_budget(root, 10, 100),
                "11-node DAG must exceed max_nodes=10"
            );
            assert!(
                expr_dag_within_budget(root, 11, 100),
                "11-node DAG must fit max_nodes=11"
            );
        }
    }

    #[test]
    fn build_native_model_graph_guards_dynamic_k_lt_2_without_div_by_zero() {
        // Astra R1 P1 #3: data-independent `HelmertZeroMean` compiled with dynamic `K` alongside
        // a surviving scalar parameter MUST return `None` cleanly (no division-by-zero panic) when
        // lifted against `K = 0` or `K = 1`.
        let src = r"
model hzm_dyn_mg[K](y: real[K]) {
    mu ~ normal(0, 2)
    u: real[K] ~ normal(0, 1)
    u_c = u - mean(u)
    plate k in K {
        observe y[k] ~ normal(mu + u_c[k], 1)
    }
}
";
        let reg = numenomics_syntax::ModuleRegistry::new();
        let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
        let plan =
            crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
        assert_eq!(plan.helmert_zero_means.len(), 1);

        let bound_k0 = BoundData::new().with_dim("K", 0).with_reals("y", vec![]);
        assert!(
            build_native_model_graph(&plan, &bound_k0, "num", 1).is_none(),
            "build_native_model_graph MUST bail out cleanly for HelmertZeroMean at K=0"
        );
        let bound_k1 = BoundData::new().with_dim("K", 1).with_reals("y", vec![0.2]);
        assert!(
            build_native_model_graph(&plan, &bound_k1, "num", 1).is_none(),
            "build_native_model_graph MUST bail out cleanly for HelmertZeroMean at K=1"
        );

        // Also guard a direct `zero_sum[K]` parameter with `K = 0` alongside a surviving scalar
        // parameter so `BijectorKind::ZeroSum` never panics on `c_len / k_dim`.
        let zs_src = r"
model zs_empty_mg[K](y: real) {
    mu ~ normal(0, 2)
    z: zero_sum[K] ~ normal(0, 1)
    observe y ~ normal(mu, 1)
}
";
        let zs_model = numenomics_syntax::compile_source(zs_src, &reg, None).expect("compile zs");
        let zs_plan = crate::compile_plan(&zs_model, crate::CompileOptions::default())
            .expect("compile zs plan");
        let zs_bound = BoundData::new().with_dim("K", 0).with_reals("y", vec![0.5]);
        let _ = build_native_model_graph(&zs_plan, &zs_bound, "num", 1);
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn compiled_density_4wide_parity_for_scan_all_and_cond_branch_normal_lcdf() {
        let reg = numenomics_syntax::ModuleRegistry::new();

        // 1. Stateful `scan_all` L2 model compiled to `CompiledDensity`.
        let nl_src = r"
model nonlinear_scan_4wide[seq T](y: real[T]) {
    alpha ~ normal(0, 1)
    eps: real[T] ~ normal(0, 1)
    s0 = alpha + 0.5 * eps[0]
    s = scan_all t in T init s0 with |prev| {
        select(t == 0, s0, 0.6 * prev + 0.25 * tanh(prev) + 0.4 * eps[t])
    }
    plate t in T {
        observe y[t] ~ normal(s[t], 0.8)
    }
}
";
        let t_nl = 16usize;
        let y_nl: Vec<f64> = (0..t_nl).map(|i| ((i as f64) * 0.51).sin()).collect();
        let nl_bound = BoundData::new().with_dim("T", t_nl).with_reals("y", y_nl);
        let nl_model = numenomics_syntax::compile_source(nl_src, &reg, None).expect("compile nl");
        let nl_plan =
            crate::compile_plan_with_data(&nl_model, crate::CompileOptions::default(), &nl_bound)
                .expect("plan nl");
        let nl_post = crate::ReducedPosterior::bind(nl_plan, &nl_bound).expect("bind nl");
        let nl_mg = nl_post.build_model_graph(&nl_bound, "num").expect("mg nl");
        let nl_cd = nl_mg.compile_density().expect("compile_density nl");
        assert!(
            nl_cd.supports_native_4wide(),
            "scan_all L2 model should execute on the native 4-wide path"
        );

        let dim = nl_cd.dim();
        let mut theta4 = vec![[0.0_f64; 4]; dim];
        for (j, row) in theta4.iter_mut().enumerate() {
            for (w, val) in row.iter_mut().enumerate() {
                *val = 0.25 * (((j * 4 + w + 1) as f64) * 0.37).sin();
            }
        }
        let mut sc1 = numenomics_ir::DensityScratch::default();
        let mut sc4 = numenomics_ir::DensityScratch4Wide::default();
        let mut grad4 = vec![[0.0_f64; 4]; dim];
        let lp4 = nl_cd.log_density_grad_4wide(&theta4, &mut grad4, &mut sc4);
        let lp4_v = nl_cd.log_density_4wide(&theta4, &mut sc4);
        let mut theta1 = vec![0.0_f64; dim];
        let mut grad1 = vec![0.0_f64; dim];
        for w in 0..4 {
            for j in 0..dim {
                theta1[j] = theta4[j][w];
            }
            let lp1 = nl_cd.log_density_grad(&theta1, &mut grad1, &mut sc1);
            assert!(
                (lp4[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
                "scan_all lane {w} lp mismatch: 4wide={} vs scalar={lp1}",
                lp4[w]
            );
            assert!(
                (lp4_v[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
                "scan_all lane {w} lp_v mismatch"
            );
            for j in 0..dim {
                assert!(
                    (grad4[j][w] - grad1[j]).abs() <= 1e-12 * grad1[j].abs().max(1.0),
                    "scan_all lane {w} grad[{j}] mismatch: {} vs {}",
                    grad4[j][w],
                    grad1[j]
                );
            }
        }

        // 2. Plated probit `CondBranchExpression` (`log(normal_cdf)` fast arm + asymptotic else).
        let probit_src = r"
model probit_cb_4wide[N](x: real[N], y: real[N]) {
    a ~ normal(0, 2)
    b ~ normal(0, 2)
    plate i in N {
        eta = a + b * x[i]
        neta = -eta
        lp_pos = select(eta >= -20.0, log(normal_cdf(eta)), -0.5 * eta * eta - log(-eta))
        lp_neg = select(neta >= -20.0, log(normal_cdf(neta)), -0.5 * neta * neta - log(-neta))
        potential(a, b) += y[i] * lp_pos + (1.0 - y[i]) * lp_neg
    }
}
";
        let n_obs = 12usize;
        let x_obs: Vec<f64> = (0..n_obs).map(|i| -1.5 + 0.3 * (i as f64)).collect();
        let y_obs: Vec<f64> = (0..n_obs)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let p_bound = BoundData::new()
            .with_dim("N", n_obs)
            .with_reals("x", x_obs)
            .with_reals("y", y_obs);
        let p_model =
            numenomics_syntax::compile_source(probit_src, &reg, None).expect("compile probit");
        let p_plan =
            crate::compile_plan_with_data(&p_model, crate::CompileOptions::default(), &p_bound)
                .expect("plan probit");
        let p_post = crate::ReducedPosterior::bind(p_plan, &p_bound).expect("bind probit");
        let p_mg = p_post
            .build_model_graph(&p_bound, "num")
            .expect("mg probit");
        let p_cd = p_mg.compile_density().expect("compile_density probit");
        let p_theta4 = [[-25.0, 0.2, 25.0, -0.5], [1.0, 0.8, 1.0, -1.2]];
        let mut p_grad4 = vec![[0.0_f64; 4]; 2];
        let p_lp4 = p_cd.log_density_grad_4wide(&p_theta4, &mut p_grad4, &mut sc4);
        let p_lp4_v = p_cd.log_density_4wide(&p_theta4, &mut sc4);
        for w in 0..4 {
            let th = [p_theta4[0][w], p_theta4[1][w]];
            let mut g1 = [0.0; 2];
            let lp1 = p_cd.log_density_grad(&th, &mut g1, &mut sc1);
            assert!(
                (p_lp4[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
                "probit CondBranch lane {w} lp mismatch: {} vs {lp1}",
                p_lp4[w]
            );
            assert!(
                (p_lp4_v[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
                "probit CondBranch lane {w} lp_v mismatch"
            );
            for j in 0..2 {
                assert!(
                    (p_grad4[j][w] - g1[j]).abs() <= 1e-12 * g1[j].abs().max(1.0),
                    "probit CondBranch lane {w} grad[{j}] mismatch: {} vs {}",
                    p_grad4[j][w],
                    g1[j]
                );
            }
        }
    }
}
