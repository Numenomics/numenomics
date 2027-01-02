use super::tensor::{
    project_sym_tensor_elem, project_sym_tensor_elems, record_top_level_assert_pos_finite,
    sum_exprs,
};
use super::{LowerCtx, LoweredVar, SymTensor};
use crate::non_center::{NonCenterRewrite, PartialCenterRewrite};
use crate::plan::resolve_dim_len_checked;
use crate::runtime::BoundData;
use crate::runtime::bijectors::{
    UNIT_VECTOR_MIN_NORM_SQ, checked_chol_cov_packed_len, checked_lower_tri_len,
    checked_strict_lower_tri_len, decode_flat_coords,
};
use crate::thin_qr::{ThinQrConfig, ThinQrDesignReport, ThinQrRewrite, stan_scaled_thin_qr};
use numenomics_ir::density_builder::NativeDensityBuilder;
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{
    Atom, BijectorKind, Density, DimId, DistModifier, Dtype, ExprId, ExprKind, FactorKind, Literal,
    MapOp, Model, THIN_QR_R_AST_INV_KERNEL, VarDecl, VarId, VarKind, expr_uses_plate_index,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;

pub(super) fn collect_referenced_vars(model: &Model, roots: &[ExprId]) -> BTreeSet<VarId> {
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

pub(super) fn expr_uses_rng(model: &Model, root: ExprId) -> bool {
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

pub(super) fn resolve_all_dims(
    model: &Model,
    data: &BoundData,
) -> Result<BTreeMap<DimId, usize>, String> {
    let mut out = BTreeMap::new();
    for d in &model.dims {
        let sz = resolve_dim_len_checked(model, d.id, &data.dim_sizes)?;
        out.insert(d.id, sz);
    }
    Ok(out)
}

pub(super) fn resolve_all_density_dims(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    data: &BoundData,
) -> Result<BTreeMap<DimId, usize>, String> {
    let mut out = resolve_all_dims(model, data)?;
    for d in &density.dims {
        if out.contains_key(&d.id) {
            continue;
        }
        let sz = match &d.size {
            numenomics_model::Size::Static(n) => *n,
            numenomics_model::Size::Dynamic(name) => data
                .dim_sizes
                .get(name)
                .or_else(|| data.dim_sizes.get(&d.name))
                .copied()
                .ok_or_else(|| format!("missing concrete size for dynamic dimension `{name}`"))?,
        };
        out.insert(d.id, sz);
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
pub(super) fn unconstrained_len_for_var(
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

pub(super) fn topo_sort_state_vars(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
) -> Result<Vec<usize>, String> {
    pub(super) fn dfs(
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

pub(super) fn topo_sort_deterministic_vars(
    density: &Density<numenomics_model::Constrained>,
    model: &Model,
    nc_by_centered: &BTreeMap<VarId, &NonCenterRewrite>,
) -> Result<Vec<usize>, String> {
    pub(super) fn dfs(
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

pub(super) fn extract_certified_nc_init(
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

pub(super) fn collect_direct_vars_in_expr(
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

pub(super) fn collect_vars_in_expr(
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

pub(super) fn expr_contains_user_ode(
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

#[allow(clippy::too_many_lines)]
pub(super) fn collect_mi_guarded_data_vars(model: &Model) -> BTreeSet<VarId> {
    pub(super) fn collect_all_expr_vars(model: &Model, expr: ExprId, out: &mut BTreeSet<VarId>) {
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

impl<'a> LowerCtx<'a> {
    #[allow(clippy::too_many_lines)]
    pub(super) fn new(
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

    /// Lightweight `Stage::Data`-only context that binds only the requested subset of
    /// `density.data_vars` (used for compile-time evaluation of parameter-free deterministic
    /// design matrices without touching unrelated/masked observed response arrays).
    #[allow(clippy::too_many_lines)]
    pub(super) fn new_data_only(
        density: &'a Density<numenomics_model::Constrained>,
        dim_sizes: &'a BTreeMap<DimId, usize>,
        data: &BoundData,
        needed_data_vars: &BTreeSet<VarId>,
    ) -> Result<Self, String> {
        let mut vars = BTreeMap::new();
        let mut positive_data_vars = BTreeSet::new();

        for dv in &density.data_vars {
            if !needed_data_vars.contains(&dv.id) {
                continue;
            }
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
            dim_sizes,
            builder: NativeDensityBuilder::over_reals(0),
            vars,
            expr_overrides: BTreeMap::new(),
            plate_indices: BTreeMap::new(),
            slice_dims: BTreeMap::new(),
            presliced_dims: BTreeMap::new(),
            unit_u_tensors: BTreeMap::new(),
            positive_data_vars,
            has_mi_nonfinite_data: false,
            unconstrained: false,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: false,
            enable_check_elision: false,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        })
    }

    pub(super) fn child_builder(&self, dim: usize) -> NativeDensityBuilder {
        let mut b = NativeDensityBuilder::over_reals(dim);
        b.set_opt_flags(self.builder.opt_flags());
        b
    }

    pub(super) fn get_or_compute_thin_qr(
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
    pub(super) fn lower_det_var(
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
            if let Some(m_dim) = pc.unit_leading_dim {
                let m_len = self.dim_sizes[&m_dim];
                if m_len != 1 {
                    return Err(format!(
                        "partial-centered variable `{}` requires unit leading dim {m_dim:?} == 1, got {m_len}",
                        pc.centered_name
                    ));
                }
            }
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
                let jac_exp = if pc.from_non_centered {
                    -(1.0 - alpha_g)
                } else {
                    alpha_g
                };
                if jac_exp != 0.0 {
                    let s_g = if scale_t.data.len() == 1 {
                        scale_t.data[0].clone()
                    } else {
                        scale_t.data[g].clone()
                    };
                    jac_terms.push(Expr::c(jac_exp) * s_g.ln());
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
                || !crate::thin_qr::is_thin_qr_design_mat_expr(
                    self.density,
                    args[0],
                    qr.design_var,
                    qr.transposed,
                )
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
    pub(super) fn lower_state_var(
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
    pub(super) fn lower_bound_for_var(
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
    pub(super) fn try_lower_one_minus_unit(
        &mut self,
        expr: ExprId,
    ) -> Result<Option<SymTensor>, String> {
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
}
