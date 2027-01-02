//! Read-only expression and factor traversal helpers for certificate verification.
//!
//! Provides variable capture/reference walks, plate-index scope checks, scalarity and
//! positivity predicates, data-mask checks, observation scale classification, and
//! modifier-matching combinators. Strictly leaf-level: zero dependencies on sibling
//! verifier submodules.

use crate::cert::ObsIndexSpec;
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistModifier, Dtype, ExprId, ExprKind, Factor, FactorKind,
    Literal, MapOp, ReduceOp, Stage, Support, VarId,
};
use std::collections::BTreeSet;

/// Recursively collects every `VarId` referenced by `expr` in `d`, descending transitively
/// through `deterministic_vars` and `user_odes` (matching `numenomics_passes::logquad::collect_expr_vars`).
pub(super) fn collect_expr_vars(d: &Density<Constrained>, expr: ExprId, out: &mut Vec<VarId>) {
    let mut visited = BTreeSet::new();
    collect_expr_vars_inner(d, expr, out, &mut visited);
}

fn collect_expr_vars_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    out: &mut Vec<VarId>,
    visited: &mut BTreeSet<VarId>,
) {
    let Some(node) = d.exprs.get(expr) else {
        return;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            out.push(*vid);
            if !visited.insert(*vid) {
                return;
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                collect_expr_vars_inner(d, init, out, visited);
            }
        }
        ExprKind::Atom { .. } => {}
        ExprKind::Map { args, .. } => {
            for &a in args {
                collect_expr_vars_inner(d, a, out, visited);
            }
        }
        ExprKind::Call { kernel, args } => {
            for &a in args {
                collect_expr_vars_inner(d, a, out, visited);
            }
            if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                && let Some(ode) = d.user_ode(ode_id)
            {
                collect_expr_vars_inner(d, ode.rhs, out, visited);
            }
            if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                && let Some(alg) = d.user_algebra(alg_id)
            {
                collect_expr_vars_inner(d, alg.residual, out, visited);
            }
        }
        ExprKind::Reduce { arg, .. } => collect_expr_vars_inner(d, *arg, out, visited),
        ExprKind::Gather { source, index, .. } => {
            collect_expr_vars_inner(d, *source, out, visited);
            collect_expr_vars_inner(d, *index, out, visited);
        }
        ExprKind::Contract { inputs, .. } => {
            for &(e, _) in inputs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            for e in exprs {
                collect_expr_vars_inner(d, e, out, visited);
            }
        }
        ExprKind::Scan { init, body, .. } => {
            collect_expr_vars_inner(d, *init, out, visited);
            collect_expr_vars_inner(d, *body, out, visited);
        }
    }
}

pub(super) fn expr_refs_var(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    let mut visited = Vec::new();
    expr_refs_var_inner(d, expr, target, &mut visited)
}

fn expr_refs_var_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    target: VarId,
    visited: &mut Vec<VarId>,
) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if *vid == target {
                return true;
            }
            if visited.contains(vid) {
                return false;
            }
            visited.push(*vid);
            d.deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
                .is_some_and(|init| expr_refs_var_inner(d, init, target, visited))
        }
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args
            .iter()
            .any(|&a| expr_refs_var_inner(d, a, target, visited)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .any(|&a| expr_refs_var_inner(d, a, target, visited))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_refs_var_inner(d, ode.rhs, target, visited))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| expr_refs_var_inner(d, alg.residual, target, visited))
        }
        ExprKind::Reduce { arg, .. } => expr_refs_var_inner(d, *arg, target, visited),
        ExprKind::Gather { source, index, .. } => {
            expr_refs_var_inner(d, *source, target, visited)
                || expr_refs_var_inner(d, *index, target, visited)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| expr_refs_var_inner(d, e, target, visited)),
        ExprKind::LinOp(op) => {
            let mut exprs = Vec::new();
            op.collect_exprs(&mut exprs);
            exprs
                .iter()
                .any(|&e| expr_refs_var_inner(d, e, target, visited))
        }
        ExprKind::Scan { init, body, .. } => {
            expr_refs_var_inner(d, *init, target, visited)
                || expr_refs_var_inner(d, *body, target, visited)
        }
    }
}

pub(super) fn factor_refs_var(d: &Density<Constrained>, factor: &Factor, target: VarId) -> bool {
    if factor.modifier.as_ref().is_some_and(|modifier| {
        modifier
            .exprs()
            .into_iter()
            .any(|e| expr_refs_var(d, e, target))
    }) {
        return true;
    }
    match &factor.kind {
        FactorKind::Dist { value, args, .. } => {
            expr_refs_var(d, *value, target) || args.iter().any(|&a| expr_refs_var(d, a, target))
        }
        FactorKind::LogQuad {
            block,
            precision,
            linear,
            constant,
        } => {
            let mut linop_exprs = Vec::new();
            precision.collect_exprs(&mut linop_exprs);
            block.contains(&target)
                || expr_refs_var(d, *linear, target)
                || expr_refs_var(d, *constant, target)
                || linop_exprs.iter().any(|&e| expr_refs_var(d, e, target))
        }
        FactorKind::Table {
            finite_vars,
            logits,
        } => finite_vars.contains(&target) || expr_refs_var(d, *logits, target),
        FactorKind::Potential { expr, scope, role } => {
            scope.contains(&target)
                || expr_refs_var(d, *expr, target)
                || matches!(
                    role,
                    numenomics_model::PotentialRole::FlatPrior { target: v }
                        | numenomics_model::PotentialRole::Prior { target: v, .. }
                        if *v == target
                )
                || matches!(
                    role,
                    numenomics_model::PotentialRole::Observed {
                        is_missing,
                        value,
                    } if is_missing.is_some_and(|miss| expr_refs_var(d, miss, target))
                        || value.is_some_and(|val| expr_refs_var(d, val, target))
                )
        }
    }
}

pub(super) fn support_bounds_ref_var(d: &Density<Constrained>, target: VarId) -> bool {
    d.state_vars
        .iter()
        .chain(&d.deterministic_vars)
        .filter(|v| v.id != target)
        .any(|v| {
            v.ty.support
                .bound_exprs()
                .into_iter()
                .any(|e| expr_refs_var(d, e, target))
        })
}

pub(super) fn expr_has_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(_),
            ..
        } => true,
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args.iter().any(|&a| a < expr && expr_has_plate_index(d, a)),
        ExprKind::Call { kernel, args } => {
            args.iter().any(|&a| a < expr && expr_has_plate_index(d, a))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| ode.rhs < expr && expr_has_plate_index(d, ode.rhs))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| alg.residual < expr && expr_has_plate_index(d, alg.residual))
        }
        ExprKind::Reduce { arg, .. } => *arg < expr && expr_has_plate_index(d, *arg),
        ExprKind::Gather { source, index, .. } => {
            (*source < expr && expr_has_plate_index(d, *source))
                || (*index < expr && expr_has_plate_index(d, *index))
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .any(|&(e, _)| e < expr && expr_has_plate_index(d, e)),
        ExprKind::Scan { init, body, .. } => {
            (*init < expr && expr_has_plate_index(d, *init))
                || (*body < expr && expr_has_plate_index(d, *body))
        }
        ExprKind::LinOp(lo) => {
            let mut exprs = Vec::new();
            lo.collect_exprs(&mut exprs);
            exprs
                .iter()
                .any(|&e| e < expr && expr_has_plate_index(d, e))
        }
    }
}

pub(super) fn expr_has_free_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        bound: &mut Vec<DimId>,
        visited: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return true;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => !bound.contains(p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let has = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                    .is_some_and(|init| walk(d, init, bound, visited));
                visited.pop();
                has
            }
            ExprKind::Atom { .. } => false,
            ExprKind::Map { args, .. } => args.iter().any(|&a| walk(d, a, bound, visited)),
            ExprKind::Call { kernel, args } => {
                args.iter().any(|&a| walk(d, a, bound, visited))
                    || numenomics_model::parse_user_ode_kernel(&kernel.0)
                        .and_then(|(_, ode_id)| d.user_ode(ode_id))
                        .is_some_and(|ode| walk(d, ode.rhs, bound, visited))
                    || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                        .and_then(|alg_id| d.user_algebra(alg_id))
                        .is_some_and(|alg| walk(d, alg.residual, bound, visited))
            }
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, bound, visited) || walk(d, *index, bound, visited)
            }
            ExprKind::Reduce { dims, arg, .. } => {
                let prev = bound.len();
                bound.extend_from_slice(dims);
                let has = walk(d, *arg, bound, visited);
                bound.truncate(prev);
                has
            }
            ExprKind::Contract { inputs, .. } => {
                inputs.iter().any(|&(e, _)| walk(d, e, bound, visited))
            }
            ExprKind::LinOp(op) => {
                let mut exprs = Vec::new();
                op.collect_exprs(&mut exprs);
                exprs.into_iter().any(|e| walk(d, e, bound, visited))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                if walk(d, *init, bound, visited) {
                    return true;
                }
                bound.push(*seq_dim);
                let has = walk(d, *body, bound, visited);
                bound.pop();
                has
            }
        }
    }
    let mut bound = Vec::new();
    let mut visited = Vec::new();
    walk(d, expr, &mut bound, &mut visited)
}

/// Checks that every `Atom::PlateIndex` reachable in `expr` (including through deterministic
/// bindings) is either `allowed_plate` or bound by an enclosing `Reduce`.
pub(super) fn expr_plate_indices_subset(
    d: &Density<Constrained>,
    expr: ExprId,
    allowed_plate: DimId,
) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        allowed_plate: DimId,
        bound: &mut Vec<DimId>,
        visited_vars: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => *p == allowed_plate || bound.contains(p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if visited_vars.contains(vid) {
                    return true;
                }
                visited_vars.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                    .is_none_or(|init| walk(d, init, allowed_plate, bound, visited_vars));
                visited_vars.pop();
                ok
            }
            ExprKind::Atom { .. } => true,
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| walk(d, a, allowed_plate, bound, visited_vars)),
            ExprKind::Call { kernel, args } => {
                args.iter()
                    .all(|&a| walk(d, a, allowed_plate, bound, visited_vars))
                    && numenomics_model::parse_user_ode_kernel(&kernel.0)
                        .and_then(|(_, ode_id)| d.user_ode(ode_id))
                        .is_none_or(|ode| walk(d, ode.rhs, allowed_plate, bound, visited_vars))
                    && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                        .and_then(|alg_id| d.user_algebra(alg_id))
                        .is_none_or(|alg| walk(d, alg.residual, allowed_plate, bound, visited_vars))
            }
            ExprKind::Reduce { dims, arg, .. } => {
                let prev_len = bound.len();
                bound.extend_from_slice(dims);
                let ok = walk(d, *arg, allowed_plate, bound, visited_vars);
                bound.truncate(prev_len);
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                walk(d, *source, allowed_plate, bound, visited_vars)
                    && walk(d, *index, allowed_plate, bound, visited_vars)
            }
            ExprKind::Contract { inputs, .. } => inputs
                .iter()
                .all(|&(e, _)| walk(d, e, allowed_plate, bound, visited_vars)),
            ExprKind::LinOp(linop) => {
                let mut linop_exprs = Vec::new();
                linop.collect_exprs(&mut linop_exprs);
                linop_exprs
                    .into_iter()
                    .all(|e| walk(d, e, allowed_plate, bound, visited_vars))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                body,
                ..
            } => {
                let init_ok = walk(d, *init, allowed_plate, bound, visited_vars);
                bound.push(*seq_dim);
                let body_ok = walk(d, *body, allowed_plate, bound, visited_vars);
                bound.pop();
                init_ok && body_ok
            }
        }
    }
    let mut bound = Vec::new();
    let mut visited = Vec::new();
    walk(d, expr, allowed_plate, &mut bound, &mut visited)
}

pub(super) fn dense_gp_expr_dims(d: &Density<Constrained>, expr: ExprId) -> Option<Vec<DimId>> {
    let mut visited = Vec::new();
    dense_gp_expr_dims_inner(d, expr, &mut visited)
}

fn dense_gp_expr_dims_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
) -> Option<Vec<DimId>> {
    let node = d.exprs.get(expr)?;
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if let Some(v) = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .chain(&d.deterministic_vars)
                .find(|v| v.id == *vid)
            {
                return Some(v.ty.dims.clone());
            }
            if visited.contains(vid) {
                return None;
            }
            visited.push(*vid);
            let res = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
                .and_then(|init| dense_gp_expr_dims_inner(d, init, visited));
            visited.pop();
            res
        }
        ExprKind::Atom { dims, .. } => Some(dims.clone()),
        ExprKind::Gather { source, dim, .. } => {
            let mut dims = dense_gp_expr_dims_inner(d, *source, visited)?;
            if let Some(pos) = dims.iter().position(|&x| x == *dim) {
                dims.remove(pos);
            }
            Some(dims)
        }
        ExprKind::Map { op, args } => {
            if let MapOp::Expand(dim) = op {
                let mut dims = dense_gp_expr_dims_inner(d, *args.first()?, visited)?;
                if !dims.contains(dim) {
                    dims.push(*dim);
                }
                return Some(dims);
            }
            let mut best = Vec::new();
            for &a in args {
                let ad = dense_gp_expr_dims_inner(d, a, visited)?;
                if ad.len() > best.len() {
                    best = ad;
                }
            }
            Some(best)
        }
        ExprKind::LinOp(op) => op.primary_dim().map(|dim| vec![dim, dim]),
        _ => None,
    }
}

pub(super) fn dynamic_expr_is_scalar_in_plate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: Option<DimId>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(dims) = dense_gp_expr_dims(d, expr) else {
        return false;
    };
    if !dims.is_empty() {
        return false;
    }
    // Also ensure any free PlateIndex inside `expr` matches `obs_dim` (never unbound).
    dynamic_expr_plate_indices_subset(d, expr, obs_dim, depth)
}

pub(super) fn dynamic_expr_plate_indices_subset(
    d: &Density<Constrained>,
    expr: ExprId,
    allowed: Option<DimId>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => allowed == Some(*dim),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_none_or(|init| dynamic_expr_plate_indices_subset(d, init, allowed, depth + 1)),
        ExprKind::Atom { .. } => true,
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| dynamic_expr_plate_indices_subset(d, a, allowed, depth + 1)),
        ExprKind::Call { kernel, args } => {
            args.iter()
                .all(|&a| dynamic_expr_plate_indices_subset(d, a, allowed, depth + 1))
                && numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_none_or(|ode| {
                        dynamic_expr_plate_indices_subset(d, ode.rhs, allowed, depth + 1)
                    })
                && numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_none_or(|alg| {
                        dynamic_expr_plate_indices_subset(d, alg.residual, allowed, depth + 1)
                    })
        }
        ExprKind::Gather { source, index, .. } => {
            dynamic_expr_plate_indices_subset(d, *source, allowed, depth + 1)
                && dynamic_expr_plate_indices_subset(d, *index, allowed, depth + 1)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(e, _)| dynamic_expr_plate_indices_subset(d, e, allowed, depth + 1)),
        _ => false,
    }
}

#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
pub(super) fn is_const_num(d: &Density<Constrained>, expr: ExprId, target: f64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => *v == target,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => (*v as f64) == target,
        _ => false,
    }
}

pub(super) fn is_const_real_val(d: &Density<Constrained>, expr: ExprId, expected: f64) -> bool {
    d.exprs.get(expr).is_some_and(|node| match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } => dims.is_empty() && v.to_bits() == expected.to_bits(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        } => {
            dims.is_empty()
                && i32::try_from(*v).is_ok_and(|iv| f64::from(iv).to_bits() == expected.to_bits())
        }
        _ => false,
    })
}

pub(super) fn is_var_ref(d: &Density<Constrained>, expr: ExprId, target: VarId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) if *vid == target
    )
}

/// Checks that `expr` in `post` is a direct scalar/vector variable reference `Atom::Ref(var_id)`.
pub(super) fn is_direct_var_ref(post: &Density<Constrained>, expr: ExprId, var_id: VarId) -> bool {
    post.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Ref(id),
                dims,
            } if *id == var_id && dims.is_empty()
        )
    })
}

pub(super) fn is_plate_index(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
}

pub(super) fn is_plate_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    dim: DimId,
) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = node.kind
    else {
        return false;
    };
    gdim == dim
        && matches!(
            d.exprs.get(source).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(v),
                ..
            }) if *v == var
        )
        && matches!(
            d.exprs.get(index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim
        )
}

pub(super) fn matches_indexed_ref(
    d: &Density<Constrained>,
    expr: ExprId,
    target_var: VarId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
) -> bool {
    match *obs_index {
        ObsIndexSpec::DirectPlate => is_plate_gather(d, expr, target_var, plate_dim),
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => {
            let Some(node) = d.exprs.get(expr) else {
                return false;
            };
            let ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            } = node.kind
            else {
                return false;
            };
            dim == plate_dim
                && is_var_ref(d, source, target_var)
                && is_plate_gather(d, index, index_map_var, obs_dim)
        }
    }
}

/// Checks that `expr` in `post` matches `Some(expected)` by `ExprId`, or `None` by constant `default`.
pub(super) fn matches_opt_expr_or_const(
    post: &Density<Constrained>,
    expr: ExprId,
    expected: Option<ExprId>,
    default_val: f64,
) -> bool {
    match expected {
        Some(exp) => expr == exp,
        None => is_const_num(post, expr, default_val),
    }
}

pub(super) fn is_algebraically_positive(d: &Density<Constrained>, expr: ExprId) -> bool {
    let mut visited = Vec::new();
    classify_positivity(d, expr, &mut visited, 0).0
}

pub(super) fn const_real_value(d: &Density<Constrained>, expr: ExprId) -> Option<f64> {
    let mut visited = Vec::new();
    const_real_value_inner(d, expr, &mut visited, 0)
}

fn const_real_value_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
    depth: usize,
) -> Option<f64> {
    if depth > 64 {
        return None;
    }
    match d.exprs.get(expr).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(c))
                | Atom::Fill {
                    value: Literal::Real(c),
                },
            ..
        } if c.is_finite() => Some(*c),
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(c))
                | Atom::Fill {
                    value: Literal::Int(c),
                },
            ..
        } =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(*c as f64)
        }
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if visited.contains(vid) {
                return None;
            }
            let init = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)?;
            visited.push(*vid);
            let res = const_real_value_inner(d, init, visited, depth + 1);
            visited.pop();
            res
        }
        ExprKind::Gather { source, .. } => const_real_value_inner(d, *source, visited, depth + 1),
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => const_real_value_inner(d, args[0], visited, depth + 1).map(|v| -v),
        ExprKind::Map {
            op: MapOp::Expand(_),
            args,
        } if args.len() == 1 => const_real_value_inner(d, args[0], visited, depth + 1),
        _ => None,
    }
}

/// Conservatively verifies that `expr` exists in `d.exprs`, contains no non-finite real
/// constants (`NaN`, `±inf`), has no dangling variable/dimension references or deterministic
/// cycles, and uses only total finite-preserving ops (or guarded domain ops).
///
/// Prevents unsound positivity proofs such as `exp(-inf) == 0.0`, `softplus(NaN) == NaN`,
/// `sigmoid(-inf) == 0.0`, or `select(NaN, 1.0, 2.0)`.
#[allow(clippy::too_many_lines)]
pub(super) fn is_finite_expr_cert(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
    depth: usize,
    allow_bool: bool,
) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } => v.is_finite(),
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(_))
                | Atom::Fill {
                    value: Literal::Int(_),
                },
            ..
        } => true,
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Bool(_))
                | Atom::Fill {
                    value: Literal::Bool(_),
                },
            ..
        } => allow_bool,
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim),
            ..
        } => d.dims.iter().any(|dd| dd.id == *dim),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if let Some(v) = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .find(|v| v.id == *vid)
            {
                return matches!(v.ty.dtype, Dtype::Real | Dtype::Int | Dtype::Index(_))
                    || (allow_bool && v.ty.dtype == Dtype::Bool);
            }
            if let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) {
                if visited.contains(vid) {
                    return false;
                }
                let Some(init) = det.init else {
                    return false;
                };
                visited.push(*vid);
                let ok = is_finite_expr_cert(d, init, visited, depth + 1, allow_bool);
                visited.pop();
                return ok;
            }
            false
        }
        ExprKind::Gather { source, index, .. } => {
            is_finite_expr_cert(d, *source, visited, depth + 1, allow_bool)
                && is_finite_expr_cert(d, *index, visited, depth + 1, false)
        }
        ExprKind::Map { op, args } => match op {
            MapOp::Neg
            | MapOp::Exp
            | MapOp::Abs
            | MapOp::Tanh
            | MapOp::Sigmoid
            | MapOp::Softplus
            | MapOp::Log1pExp
            | MapOp::Sin
            | MapOp::Cos
            | MapOp::Square
            | MapOp::Relu
            | MapOp::Expand(_)
                if args.len() == 1 =>
            {
                is_finite_expr_cert(d, args[0], visited, depth + 1, false)
            }
            MapOp::Not if allow_bool && args.len() == 1 => {
                is_finite_expr_cert(d, args[0], visited, depth + 1, true)
            }
            MapOp::Sqrt if args.len() == 1 => classify_positivity(d, args[0], visited, depth + 1).1,
            MapOp::Log if args.len() == 1 => classify_positivity(d, args[0], visited, depth + 1).0,
            MapOp::Inv if args.len() == 1 => {
                classify_positivity(d, args[0], visited, depth + 1).0
                    || const_real_value_inner(d, args[0], visited, depth + 1)
                        .is_some_and(|c| c != 0.0)
            }
            MapOp::Add | MapOp::Sub | MapOp::Mul if args.len() == 2 => {
                is_finite_expr_cert(d, args[0], visited, depth + 1, false)
                    && is_finite_expr_cert(d, args[1], visited, depth + 1, false)
            }
            MapOp::Div if args.len() == 2 => {
                is_finite_expr_cert(d, args[0], visited, depth + 1, false)
                    && (classify_positivity(d, args[1], visited, depth + 1).0
                        || const_real_value_inner(d, args[1], visited, depth + 1)
                            .is_some_and(|c| c != 0.0))
            }
            MapOp::Pow if args.len() == 2 => {
                classify_positivity(d, args[0], visited, depth + 1).0
                    && const_real_value_inner(d, args[1], visited, depth + 1).is_some()
            }
            MapOp::Lt | MapOp::Le | MapOp::Gt | MapOp::Ge | MapOp::Eq | MapOp::Ne
                if allow_bool && args.len() == 2 =>
            {
                is_finite_expr_cert(d, args[0], visited, depth + 1, false)
                    && is_finite_expr_cert(d, args[1], visited, depth + 1, false)
            }
            MapOp::And | MapOp::Or if allow_bool && args.len() == 2 => {
                is_finite_expr_cert(d, args[0], visited, depth + 1, true)
                    && is_finite_expr_cert(d, args[1], visited, depth + 1, true)
            }
            MapOp::Select if args.len() == 3 => {
                is_finite_expr_cert(d, args[0], visited, depth + 1, true)
                    && is_finite_expr_cert(d, args[1], visited, depth + 1, allow_bool)
                    && is_finite_expr_cert(d, args[2], visited, depth + 1, allow_bool)
            }
            _ => false,
        },
        ExprKind::Reduce { op, arg, .. } => {
            matches!(
                op,
                ReduceOp::Sum
                    | ReduceOp::Prod
                    | ReduceOp::Mean
                    | ReduceOp::Max
                    | ReduceOp::Min
                    | ReduceOp::LogSumExp
            ) && is_finite_expr_cert(d, *arg, visited, depth + 1, false)
        }
        ExprKind::Contract { inputs, .. } => {
            !inputs.is_empty()
                && inputs
                    .iter()
                    .all(|&(e, _)| is_finite_expr_cert(d, e, visited, depth + 1, false))
        }
        _ => false,
    }
}

/// Returns `(is_strictly_positive, is_nonnegative)` in the TCB without trusting declared
/// `Support` annotations on `VarKind::Deterministic` variables (always recursing acyclically
/// into `det.init`).
#[allow(clippy::too_many_lines)]
fn classify_positivity(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
    depth: usize,
) -> (bool, bool) {
    if depth > 64 {
        return (false, false);
    }
    let Some(node) = d.exprs.get(expr) else {
        return (false, false);
    };
    match &node.kind {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } => {
            let finite = v.is_finite();
            (finite && *v > 0.0, finite && *v >= 0.0)
        }
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => (*v > 0, *v >= 0),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *vid) {
                if visited.contains(vid) {
                    return (false, false);
                }
                let Some(init) = det.init else {
                    return (false, false);
                };
                visited.push(*vid);
                let res = classify_positivity(d, init, visited, depth + 1);
                visited.pop();
                return res;
            }
            let pos = var_has_nonneg_lower_support(d, *vid);
            (pos, pos)
        }
        ExprKind::Gather { source, index, .. } => {
            if !is_finite_expr_cert(d, *index, visited, depth + 1, false) {
                return (false, false);
            }
            classify_positivity(d, *source, visited, depth + 1)
        }
        ExprKind::Map { op, args } => match op {
            MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid if args.len() == 1 => {
                if is_finite_expr_cert(d, args[0], visited, depth + 1, false) {
                    (true, true)
                } else {
                    (false, false)
                }
            }
            MapOp::Expand(_) if args.len() == 1 => {
                classify_positivity(d, args[0], visited, depth + 1)
            }
            MapOp::Square if args.len() == 1 => {
                if !is_finite_expr_cert(d, args[0], visited, depth + 1, false) {
                    return (false, false);
                }
                let (pos, _) = classify_positivity(d, args[0], visited, depth + 1);
                (pos, true)
            }
            MapOp::Abs | MapOp::Relu if args.len() == 1 => {
                if is_finite_expr_cert(d, args[0], visited, depth + 1, false) {
                    (false, true)
                } else {
                    (false, false)
                }
            }
            MapOp::Sqrt | MapOp::Inv if args.len() == 1 => {
                let (pos, nonneg) = classify_positivity(d, args[0], visited, depth + 1);
                (
                    pos,
                    if matches!(op, MapOp::Sqrt) {
                        nonneg
                    } else {
                        pos
                    },
                )
            }
            MapOp::Add if args.len() == 2 => {
                let (pa, na) = classify_positivity(d, args[0], visited, depth + 1);
                let (pb, nb) = classify_positivity(d, args[1], visited, depth + 1);
                ((pa && nb) || (na && pb), na && nb)
            }
            MapOp::Mul if args.len() == 2 => {
                let (pa, na) = classify_positivity(d, args[0], visited, depth + 1);
                let (pb, nb) = classify_positivity(d, args[1], visited, depth + 1);
                (pa && pb, na && nb)
            }
            MapOp::Div if args.len() == 2 => {
                let (pa, na) = classify_positivity(d, args[0], visited, depth + 1);
                let (pb, _) = classify_positivity(d, args[1], visited, depth + 1);
                (pa && pb, na && pb)
            }
            MapOp::Pow if args.len() == 2 => {
                let (pa, _) = classify_positivity(d, args[0], visited, depth + 1);
                if pa && const_real_value_inner(d, args[1], visited, depth + 1).is_some() {
                    (true, true)
                } else {
                    (false, false)
                }
            }
            MapOp::Select if args.len() == 3 => {
                if !is_finite_expr_cert(d, args[0], visited, depth + 1, true) {
                    return (false, false);
                }
                let (pt, nt) = classify_positivity(d, args[1], visited, depth + 1);
                let (pe, ne) = classify_positivity(d, args[2], visited, depth + 1);
                (pt && pe, nt && ne)
            }
            _ => (false, false),
        },
        _ => (false, false),
    }
}

pub(super) fn var_has_nonneg_lower_support(d: &Density<Constrained>, vid: VarId) -> bool {
    // Never trust declared supports on `deterministic_vars` (no Pass-6 bijector); callers
    // must recurse into `det.init` with cycle tracking.
    // On `state_vars`, Pass 6 bijectors enforce strict open intervals (`LowerExp`,
    // `IntervalSigmoid`, `Simplex`, `PositiveOrdered`).
    if let Some(v) = d.state_vars.iter().find(|v| v.id == vid) {
        return match v.ty.support {
            Support::Lower(lo) => const_real_value(d, lo).is_some_and(|c| c >= 0.0),
            Support::Interval(lo, hi) => matches!(
                (const_real_value(d, lo), const_real_value(d, hi)),
                (Some(a), Some(b)) if a >= 0.0 && b > a
            ),
            Support::Simplex(_) | Support::PositiveOrdered(_) => true,
            _ => false,
        };
    }
    // On `data_vars`, `Support::Lower(lo)` represents the open domain `(lo, +∞)` (including
    // `: positive` -> `Support::Lower(0.0)`, validated strictly `> 0.0` by every Pass 3/4/5
    // runtime binder), and `Support::Interval(lo, hi)` requires strict `hi > lo`.
    // Restrict `Simplex` and `PositiveOrdered` strictly to bijector-enforced `state_vars`.
    if let Some(v) = d.data_vars.iter().find(|v| v.id == vid) {
        return match v.ty.support {
            Support::Lower(lo) => const_real_value(d, lo).is_some_and(|c| c >= 0.0),
            Support::Interval(lo, hi) => matches!(
                (const_real_value(d, lo), const_real_value(d, hi)),
                (Some(a), Some(b)) if a >= 0.0 && b > a
            ),
            _ => false,
        };
    }
    false
}

/// Checks that `expr` is strictly `Stage::Data` (`Bool`/`Int` typed, scalar in `obs_plate`,
/// referencing no `state_vars`, no opaque calls, and no plate index outside `obs_plate`).
///
/// When `obs_plate` is `None`, rejects any `PlateIndex` (requires a plate-free scalar `Bool`/`Int`
/// data expression).
#[must_use]
pub fn is_strictly_data_mask_opt(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: Option<DimId>,
) -> bool {
    is_strictly_data_mask_inner(d, expr, obs_plate)
        && dynamic_expr_is_scalar_in_plate(d, expr, obs_plate, 0)
}

/// Checks that `expr` is strictly `Stage::Data` (`Bool`/`Int` typed, referencing no `state_vars`,
/// no opaque calls, and no plate index outside `obs_plate`).
pub(super) fn is_strictly_data_mask(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: DimId,
) -> bool {
    is_strictly_data_mask_inner(d, expr, Some(obs_plate))
}

#[allow(clippy::too_many_lines)]
fn is_strictly_data_mask_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: Option<DimId>,
) -> bool {
    fn is_data_only(
        d: &Density<Constrained>,
        expr: ExprId,
        obs_plate: Option<DimId>,
        visited_vars: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => obs_plate == Some(*p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if d.data_vars
                    .iter()
                    .any(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                {
                    return true;
                }
                if visited_vars.contains(vid) {
                    return false;
                }
                visited_vars.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                    .and_then(|v| v.init)
                    .is_some_and(|init| is_data_only(d, init, obs_plate, visited_vars));
                visited_vars.pop();
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                *source < expr
                    && *index < expr
                    && is_data_only(d, *source, obs_plate, visited_vars)
                    && is_data_only(d, *index, obs_plate, visited_vars)
            }
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| a < expr && is_data_only(d, a, obs_plate, visited_vars)),
            _ => false,
        }
    }

    fn is_bool_or_int_dtype(d: &Density<Constrained>, expr: ExprId) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(_) | Literal::Int(_)),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => d
                .data_vars
                .iter()
                .chain(&d.deterministic_vars)
                .find(|v| v.id == *vid)
                .is_some_and(|v| matches!(v.ty.dtype, Dtype::Bool | Dtype::Int)),
            ExprKind::Gather { source, .. } => *source < expr && is_bool_or_int_dtype(d, *source),
            ExprKind::Map {
                op: MapOp::Select,
                args,
            } if args.len() == 3 => {
                args[1] < expr
                    && args[2] < expr
                    && is_bool_or_int_dtype(d, args[1])
                    && is_bool_or_int_dtype(d, args[2])
            }
            ExprKind::Map { op, .. } => matches!(
                op,
                MapOp::Not
                    | MapOp::And
                    | MapOp::Or
                    | MapOp::Eq
                    | MapOp::Ne
                    | MapOp::Lt
                    | MapOp::Le
                    | MapOp::Gt
                    | MapOp::Ge
            ),
            _ => false,
        }
    }

    let mut visited = Vec::new();
    is_data_only(d, expr, obs_plate, &mut visited) && is_bool_or_int_dtype(d, expr)
}

/// How a certified observation scale `obs_sd` maps an observation to its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObsScaleSpec {
    /// One scalar constant, latent parameter, or data value shared by all observations.
    Scalar,
    /// Data vector over the observation plate: `se[i]`.
    PerObservation(VarId),
    /// Data vector over the eliminated plate, gathered like the mean: `se[g[i]]`
    /// (or `se[g]` when the two plates coincide, reported as [`Self::PerObservation`]).
    PerGroup(VarId),
}

/// Classifies the indexing of `obs_sd` in an observation whose mean is `alpha[...]` under
/// `obs_index`. Returns `None` for every form the elimination theorem does not cover.
///
/// The checker and the data binder share this function, so the scale that a certificate
/// approves is the scale that the evaluator reads.
#[must_use]
pub fn classify_obs_scale(
    d: &Density<Constrained>,
    obs_sd: ExprId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
) -> Option<ObsScaleSpec> {
    let (source, dim, index) = match &d.exprs.get(obs_sd)?.kind {
        ExprKind::Atom {
            atom: Atom::Const(_),
            ..
        } => return Some(ObsScaleSpec::Scalar),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            return d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .any(|v| v.id == *vid && v.ty.dims.is_empty())
                .then_some(ObsScaleSpec::Scalar);
        }
        ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        } => (*source, *dim, *index),
        _ => return None,
    };
    let ExprKind::Atom {
        atom: Atom::Ref(scale_var),
        ..
    } = d.exprs.get(source)?.kind
    else {
        return None;
    };
    if !d
        .data_vars
        .iter()
        .any(|v| v.id == scale_var && v.ty.dims == [dim])
    {
        return None;
    }
    let obs_dim = match *obs_index {
        ObsIndexSpec::DirectPlate => plate_dim,
        ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
    };
    if dim == obs_dim && is_plate_index(d, index, obs_dim) {
        return Some(ObsScaleSpec::PerObservation(scale_var));
    }
    match *obs_index {
        ObsIndexSpec::IndexedMap { index_map_var, .. }
            if dim == plate_dim && is_plate_gather(d, index, index_map_var, obs_dim) =>
        {
            Some(ObsScaleSpec::PerGroup(scale_var))
        }
        _ => None,
    }
}

pub(super) fn modifiers_match_with_fn(
    m1: Option<&DistModifier>,
    m2: Option<&DistModifier>,
    check: &dyn Fn(ExprId, ExprId) -> bool,
) -> bool {
    match (m1, m2) {
        (None, None) => true,
        (Some(DistModifier::Trunc(b1)), Some(DistModifier::Trunc(b2)))
        | (Some(DistModifier::Cens(b1)), Some(DistModifier::Cens(b2))) => {
            let l_ok = match (b1.lo, b2.lo) {
                (None, None) => true,
                (Some(a), Some(b)) => check(a, b),
                _ => false,
            };
            let u_ok = match (b1.hi, b2.hi) {
                (None, None) => true,
                (Some(a), Some(b)) => check(a, b),
                _ => false,
            };
            l_ok && u_ok
        }
        (Some(DistModifier::Weight(a)), Some(DistModifier::Weight(b)))
        | (Some(DistModifier::Mi { is_missing: a }), Some(DistModifier::Mi { is_missing: b })) => {
            check(*a, *b)
        }
        (Some(DistModifier::Chain(v1)), Some(DistModifier::Chain(v2))) => {
            v1.len() == v2.len()
                && v1
                    .iter()
                    .zip(v2)
                    .all(|(x, y)| modifiers_match_with_fn(Some(x), Some(y), check))
        }
        _ => false,
    }
}
