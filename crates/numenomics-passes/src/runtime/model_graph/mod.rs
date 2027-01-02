//! Native Level-2 [`Density<Constrained>`] -> PPL-agnostic [`numenomics_ir::ModelGraph`]
//! bridge with Pass 0 leading affine peeling (`u = A @ z + b`), Pass 1 structural funnel
//! extraction, Pass 2 certified Schur / Woodbury block extraction, and `has_log_sum_exp`
//! detection.
//!
//! Operates strictly on `plan.post_constrained` when no Pass 3/4 runtime marginalization
//! blocks are active, so `ModelGraph::dim` always matches `ReducedPosterior::layout().total_dim`
//! and every non-representable construct degrades soundly to an [`OpaqueLeafSpec`] over its
//! exact slot dependencies.

mod expr;
mod factors;
mod gp;
mod helpers;
mod potential;
#[cfg(test)]
mod tests;
mod transport;

use self::helpers::{
    collect_expr_slots, extract_root_var_ref, fg_bin, fg_un, lit_to_f64, load_data_tensors,
    project_fg_tensor_elem, resolve_all_dims, sum_fg_vals, sum_pure_exprs,
    topo_sort_deterministic_vars, topo_sort_state_vars, unconstrained_len_for_var,
};
use crate::lower_density::{collect_live_det_vars, lower_post_constrained_peeled};
use crate::plan::{CompiledPlan, CoordinateSpace};
use crate::runtime::BoundData;
use crate::runtime::bijectors::{UNIT_VECTOR_MIN_NORM_SQ, decode_flat_coords};
use crate::thin_qr::{ThinQrConfig, ThinQrDesignReport, stan_scaled_thin_qr};
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind as IrFactorKind, OpaqueLeafSpec, UnOp};
use numenomics_ir::schema::VarType;
use numenomics_ir::{AffinePeel, ModelGraph};
use numenomics_model::{
    Atom, BijectorKind, Density, DimId, DistFamily, DistModifier, ExprId, ExprKind, FactorKind,
    MapOp, Model, Support, THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL,
    THIN_QR_R_AST_INV_KERNEL, VarDecl, VarId, expr_uses_plate_index,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;

/// Element of a symbolic tensor lowered for `FactorGraph` construction.
#[derive(Clone, Debug)]
pub(super) enum FgVal {
    /// Exact white-box `numenomics-ir` expression over unconstrained/peeled coordinates.
    Pure(Expr),
    /// Non-representable construct (e.g. dynamic non-minmax `select`, ODE, Cholesky),
    /// carrying the exact conservative set of unconstrained coordinates it depends on.
    Opaque(BTreeSet<usize>),
}

impl FgVal {
    pub(super) fn as_const(&self) -> Option<f64> {
        match self {
            Self::Pure(e) => e.as_const(),
            Self::Opaque(_) => None,
        }
    }

    pub(super) fn collect_slots(&self, out: &mut BTreeSet<usize>) {
        match self {
            Self::Pure(e) => collect_expr_slots(e, out),
            Self::Opaque(deps) => out.extend(deps.iter().copied()),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct FgTensor {
    pub(super) dims: Vec<DimId>,
    pub(super) shape: Vec<usize>,
    pub(super) data: Vec<FgVal>,
}

impl FgTensor {
    pub(super) fn scalar(val: FgVal) -> Self {
        Self {
            dims: Vec::new(),
            shape: Vec::new(),
            data: vec![val],
        }
    }

    pub(super) fn from_vec(dims: Vec<DimId>, shape: Vec<usize>, data: Vec<FgVal>) -> Self {
        Self { dims, shape, data }
    }

    pub(super) fn is_scalar(&self) -> bool {
        self.dims.is_empty() && self.data.len() == 1
    }

    pub(super) fn as_scalar(&self) -> Result<&FgVal, String> {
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

pub(super) fn fg_bcast_elem(t: &FgTensor, idx: usize) -> Result<&FgVal, String> {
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

pub(super) fn fits_symbolic_input_budget(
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
pub(super) fn detect_leading_affine_peel(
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
pub(super) fn match_affine_init(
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

pub(super) fn match_contract_expr(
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

pub(super) fn match_const_matvec(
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

pub(super) fn eval_const_matrix(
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

pub(super) fn eval_const_vec(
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

pub(super) fn eval_const_tensor(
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

pub(super) fn other_code_reads_var(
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

pub(super) fn modifier_exprs(m: &DistModifier) -> Vec<ExprId> {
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

pub(super) fn expr_references_var(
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

pub(super) struct FgLowerCtx<'a> {
    pub(super) plan: Option<&'a CompiledPlan>,
    pub(super) data: Option<&'a BoundData>,
    pub(super) expected_dim: usize,
    pub(super) density: &'a Density<numenomics_model::Constrained>,
    pub(super) model: &'a Model,
    pub(super) dim_sizes: &'a BTreeMap<DimId, usize>,
    pub(super) vars: BTreeMap<VarId, FgTensor>,
    pub(super) plate_indices: BTreeMap<DimId, usize>,
    pub(super) unit_u_tensors: BTreeMap<VarId, FgTensor>,
    pub(super) zero_sum_unconstrained_slots: BTreeMap<VarId, (usize, usize)>,
    pub(super) thin_qr_cache: BTreeMap<ExprId, (Vec<DimId>, Vec<usize>, ThinQrDesignReport)>,
    pub(super) non_normal_slots: BTreeSet<usize>,
    pub(super) has_log_sum_exp: bool,
    pub(super) fg: &'a mut FactorGraph,
    pub(super) factor_counter: usize,
}

impl FgLowerCtx<'_> {
    pub(super) fn next_label(&mut self, prefix: &str) -> String {
        let id = self.factor_counter;
        self.factor_counter += 1;
        format!("{prefix}_{id}")
    }

    /// Lower `expr` and collect every coordinate it depends on into `out`.
    ///
    /// If lowering fails (e.g. indexing into an opaque ODE solution tensor), conservatively
    /// records **all** unconstrained slots (`0..self.fg.n_slots()`) so downstream Schur or
    /// Woodbury extraction can never falsely eliminate a coordinate touched by the factor.
    pub(super) fn collect_expr_deps_or_all(&mut self, expr: ExprId, out: &mut BTreeSet<usize>) {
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

    pub(super) fn emit_opaque_deps(
        &mut self,
        name: &str,
        deps: &BTreeSet<usize>,
    ) -> Result<(), String> {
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

    pub(super) fn emit_expr_factor(
        &mut self,
        label_prefix: &str,
        val: &FgVal,
    ) -> Result<(), String> {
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
    pub(super) fn lower_state_var(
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

    pub(super) fn lower_bound_for_var(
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
}
