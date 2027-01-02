use super::{FgTensor, FgVal};
use crate::plan::resolve_dim_len_checked;
use crate::runtime::BoundData;
use crate::runtime::bijectors::{
    checked_chol_cov_packed_len, checked_lower_tri_len, checked_strict_lower_tri_len,
};
use numenomics_ir::graph::{BinOp, Expr, UnOp};
use numenomics_model::{
    Atom, BijectorKind, Density, DimId, DistModifier, Dtype, ExprId, ExprKind, Factor, FactorKind,
    Literal, MapOp, Model, VarDecl, VarId, project_broadcast_flat_index,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;

/// Evaluate an expression to a finite constant iff it references zero unconstrained slots.
pub(super) fn eval_slot_free_const(expr: &Expr) -> Option<f64> {
    let mut slots = Vec::new();
    expr.collect_slots(&mut slots);
    if !slots.is_empty() {
        return None;
    }
    let val = expr.eval_f64(&|_| 0.0);
    val.is_finite().then_some(val)
}

/// Split an expression into its top-level additive constant and remaining non-constant expression.
pub(super) fn split_const_and_residual(expr: &Expr) -> (f64, Expr) {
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
pub(super) fn factor_transitively_refs_any(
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
pub(super) fn expr_eq_remapped_slot(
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
pub(super) fn strip_assert_guards(expr: &Expr) -> Expr {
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
pub(super) fn match_select_minmax(
    op: MapOp,
    lhs: &Expr,
    rhs: &Expr,
    te: &Expr,
    ee: &Expr,
) -> Option<Expr> {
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

pub(super) fn shared_other(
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
pub(super) fn expr_eq_bounded(a: &Expr, b: &Expr, max_nodes: usize) -> bool {
    pub(super) fn go(a: &Expr, b: &Expr, budget: &mut usize) -> bool {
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

pub(super) fn collapse_tensor_to_opaque(t: &FgTensor) -> FgTensor {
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
pub(super) const LN_HALF_MIN_SUBNORMAL: f64 = -745.133_219_101_941_2;

/// Lowers `log(normal_cdf(x))` directly from `lcdf = NormalLcdf(x)` without going through
/// `vmath::exp` (which flushes subnormal tails `lcdf < -708.4` to `0.0`). When `proven_normal`
/// is false, pairs `lcdf` with an exact IEEE-754 subnormal-preserving domain witness
/// `AssertPosFinite(lcdf - LN_HALF_MIN_SUBNORMAL)` so `lcdf <= -745.1332191019412` still rejects
/// while representable subnormal tails (`x = -38.4`, `-38.0`, ...) stay finite and smooth.
pub(super) fn log_normal_cdf_expr(lcdf: Expr, proven_normal: bool) -> Expr {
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
pub(super) fn expr_dag_within_budget(root: &Expr, max_nodes: usize, max_depth: usize) -> bool {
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

pub(super) fn assert_finite_expr(e: Expr) -> Expr {
    (e.abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite)
}

/// `+ln(2)` half-distribution normalizing constant paired with a strict positivity witness
/// (`AssertPosFinite`) whenever `x` is not statically a positive finite constant.
pub(super) fn positive_support_half_norm_expr(x: &Expr) -> Expr {
    if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
        Expr::c(LN_2)
    } else {
        Expr::c(LN_2) + x.clone().apply(UnOp::AssertPosFinite)
    }
}

/// Sums `AssertPosFinite` positivity witnesses for every operand that is not statically a
/// strictly positive finite constant, returning `None` when all operands are statically positive.
pub(super) fn positive_support_witness_expr(exprs: &[&Expr]) -> Option<Expr> {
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
pub(super) fn extract_root_var_ref(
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
pub(super) fn expr_uses_any_plate(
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
pub(super) fn decompose_affine_expr(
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

pub(super) fn residual_terms_equal(a: &[(f64, Expr)], b: &[(f64, Expr)]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|((sa, ea), (sb, eb))| {
            sa.to_bits() == sb.to_bits() && expr_eq_bounded(ea, eb, 128)
        })
}

pub(super) fn fg_un(v: FgVal, f: impl FnOnce(Expr) -> Expr) -> FgVal {
    match v {
        FgVal::Pure(e) => FgVal::Pure(f(e)),
        FgVal::Opaque(deps) => FgVal::Opaque(deps),
    }
}

pub(super) fn fg_bin(a: FgVal, b: FgVal, f: impl FnOnce(Expr, Expr) -> Expr) -> FgVal {
    match (a, b) {
        (FgVal::Pure(ea), FgVal::Pure(eb)) => FgVal::Pure(f(ea, eb)),
        (a, b) => opaque_of(&[a, b]),
    }
}

pub(super) fn opaque_of(vals: &[FgVal]) -> FgVal {
    let mut deps = BTreeSet::new();
    for v in vals {
        v.collect_slots(&mut deps);
    }
    FgVal::Opaque(deps)
}

pub(super) fn sum_pure_exprs(mut items: Vec<Expr>) -> Expr {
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

pub(super) fn sum_fg_vals(vals: Vec<FgVal>) -> FgVal {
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

pub(super) fn collect_expr_slots(root: &Expr, out: &mut BTreeSet<usize>) {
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

pub(super) fn load_data_tensors(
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

pub(super) fn project_fg_tensor_elem(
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

pub(super) fn topo_sort_state_vars(
    density: &Density<numenomics_model::Constrained>,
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

pub(super) fn topo_sort_deterministic_vars(
    density: &Density<numenomics_model::Constrained>,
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

pub(super) fn collect_direct_vars(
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

pub(super) fn broadcast_shape(tensors: &[FgTensor]) -> Result<(Vec<DimId>, Vec<usize>), String> {
    let layouts: Vec<(&[DimId], &[usize])> = tensors
        .iter()
        .map(|t| (t.dims.as_slice(), t.shape.as_slice()))
        .collect();
    broadcast_dims_nary(&layouts)
}

pub(super) fn broadcast_fg_tensor(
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

pub(super) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

pub(super) fn index_broadcast(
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

pub(super) fn expr_ref_var(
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

pub(super) fn gather_tensor(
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

pub(super) fn lit_to_f64(lit: &Literal) -> f64 {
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
