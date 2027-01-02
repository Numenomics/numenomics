use super::SymTensor;
use crate::runtime::bijectors::decode_flat_coords;
use numenomics_ir::density_builder::BranchCmp;
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{
    Atom, Density, DimId, ExprId, ExprKind, Literal, MapOp, ReduceOp, project_broadcast_flat_index,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn is_gather_oob_error(err: &str) -> bool {
    err.starts_with("gather index ") && err.contains(" out of bounds for axis len ")
}

pub(super) fn gather_tensor(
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

pub(super) fn lit_to_f64(lit: &Literal) -> f64 {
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
pub(super) fn sum_exprs(mut exprs: Vec<Expr>) -> Expr {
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

pub(super) fn project_sym_tensor_elem(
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

pub(super) fn project_sym_tensor_elems(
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

pub(super) fn bcast_elem(t: &SymTensor, k: usize) -> Result<Expr, String> {
    if t.data.len() == 1 {
        Ok(t.data[0].clone())
    } else if k < t.data.len() {
        Ok(t.data[k].clone())
    } else {
        Err(format!("broadcast index {k} out of range {}", t.data.len()))
    }
}

pub(super) fn squared_dist(data: &[Expr], feat_dim: usize, i: usize, j: usize) -> Expr {
    sum_exprs(
        (0..feat_dim)
            .map(|f| (data[i * feat_dim + f].clone() - data[j * feat_dim + f].clone()).square())
            .collect(),
    )
}

/// Strict binary broadcast layout matching Pass 0 and `numenomics-ref`'s `Tensor::zip_map`.
pub(super) fn zip_map_shape(
    lhs: &SymTensor,
    rhs: &SymTensor,
) -> Result<(Vec<DimId>, Vec<usize>), String> {
    broadcast_dims_nary(&[(&lhs.dims, &lhs.shape), (&rhs.dims, &rhs.shape)])
}

pub(super) fn broadcast_dims_nary(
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

pub(super) fn broadcast_shape(tensors: &[SymTensor]) -> Result<(Vec<DimId>, Vec<usize>), String> {
    let layouts: Vec<(&[DimId], &[usize])> = tensors
        .iter()
        .map(|t| (t.dims.as_slice(), t.shape.as_slice()))
        .collect();
    broadcast_dims_nary(&layouts)
}

pub(super) fn broadcast_sym_tensor(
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

pub(super) fn index_broadcast(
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

pub(super) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

pub(super) fn collect_expr_slots(
    expr: &Expr,
    seen: &mut BTreeMap<usize, usize>,
    captured: &mut Vec<Expr>,
) {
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

pub(super) fn remap_expr_slots(expr: &Expr, mapping: &BTreeMap<usize, usize>) -> Expr {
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

pub(super) fn capture_expr_slots(groups: &[&[Expr]]) -> (Vec<Expr>, Vec<Vec<Expr>>) {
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

pub(super) fn expr_contains_const_pred(root: &Expr, pred: impl Fn(f64) -> bool) -> bool {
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

pub(super) fn expr_contains_nonfinite_const(root: &Expr) -> bool {
    expr_contains_const_pred(root, |c| !c.is_finite())
}

pub(super) fn expr_contains_nan_const(root: &Expr) -> bool {
    expr_contains_const_pred(root, f64::is_nan)
}

pub(super) fn expr_uses_plate(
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
        // Fail-closed on any other expression node (Scan, Select, etc.).
        _ => true,
    }
}

pub(super) const fn map_op_to_branch_cmp(op: MapOp) -> Option<BranchCmp> {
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

pub(super) const fn invert_branch_cmp(cmp: BranchCmp) -> BranchCmp {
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
pub(super) fn eval_const_cmp(cmp: BranchCmp, a: f64, b: f64) -> bool {
    match cmp {
        BranchCmp::Lt => a < b,
        BranchCmp::Le => a <= b,
        BranchCmp::Gt => a > b,
        BranchCmp::Ge => a >= b,
        BranchCmp::Eq => a == b,
        BranchCmp::Ne => a != b,
    }
}

pub(super) fn remaining_axes(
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

pub(super) fn scatter_lane(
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
pub(super) fn assert_finite_expr(e: Expr) -> Expr {
    (e.abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite)
}

/// Returns `true` iff `root` is trivially guaranteed finite on finite parameter inputs (ONLY
/// finite literals, plate indices, validated `state_vars`/`data_vars`, `Gather` of trivially
/// finite arrays, and sign/abs/relu/expand — never arithmetic ops like `Add`/`Sub`/`Sum` that
/// can overflow to `±inf`), so user-level comparisons need no extra `|v| < +inf` guard.
pub(super) fn expr_is_always_finite_cmp_operand(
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
pub(super) fn expr_is_domain_safe(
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

pub(super) fn push_slice_dims(
    slice: &mut BTreeMap<DimId, Vec<usize>>,
    dims: &[DimId],
    coords: &[usize],
) {
    for (&d, &coord) in dims.iter().zip(coords) {
        slice.entry(d).or_default().push(coord);
    }
}

pub(super) fn pop_slice_dims(slice: &mut BTreeMap<DimId, Vec<usize>>, dims: &[DimId]) {
    for &d in dims.iter().rev() {
        if let Some(v) = slice.get_mut(&d) {
            v.pop();
            if v.is_empty() {
                slice.remove(&d);
            }
        }
    }
}

pub(super) fn pop_front_slice_dim(
    slice: &mut BTreeMap<DimId, Vec<usize>>,
    dim: DimId,
) -> Option<usize> {
    let v = slice.get_mut(&dim)?;
    let first = v.remove(0);
    if v.is_empty() {
        slice.remove(&dim);
    }
    Some(first)
}

pub(super) fn push_front_slice_dim(
    slice: &mut BTreeMap<DimId, Vec<usize>>,
    dim: DimId,
    coord: usize,
) {
    slice.entry(dim).or_default().insert(0, coord);
}

pub(super) fn filter_sliced_dims(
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
pub(super) fn slice_sym_tensor(t: &SymTensor, slice: &BTreeMap<DimId, Vec<usize>>) -> SymTensor {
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
pub(super) fn expr_uses_full_dims(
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

pub(super) fn unflatten_coords(flat: usize, strides: &[usize], shape: &[usize]) -> Vec<usize> {
    let mut coords = Vec::with_capacity(shape.len());
    for (&s, &len) in strides.iter().zip(shape) {
        coords.push(if len == 0 { 0 } else { (flat / s) % len });
    }
    coords
}

pub(super) fn sym_axis_positions(sub: &[DimId], sup: &[DimId]) -> Result<Vec<usize>, String> {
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
pub(super) fn record_top_level_assert_pos_finite(expr: &Expr, asserted: &mut BTreeSet<usize>) {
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
