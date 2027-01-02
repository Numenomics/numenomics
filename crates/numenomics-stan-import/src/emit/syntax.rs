use super::Res;
use crate::StanImportError;
use crate::ast::{
    StanBaseType, StanBinOp, StanDecl, StanExpr, StanIndex, StanNum, StanProgram, StanStmt,
};
use crate::expr::{BinOp, Expr, Node, Plate, VarKind};
use crate::refusal::{Refusal, refuse};
use std::collections::BTreeSet;

// ---- Syntax helpers --------------------------------------------------------

pub(super) fn is_zero(expr: &StanExpr) -> bool {
    matches!(expr, StanExpr::Num(n) if n.is_zero())
}

pub(super) fn is_one(expr: &StanExpr) -> bool {
    matches!(strip_parens(expr), StanExpr::Num(n) if n.is_one())
}

pub(super) fn is_two(expr: &StanExpr) -> bool {
    matches!(strip_parens(expr), StanExpr::Num(StanNum::Int(2)))
}

pub(super) fn literal_int_index(expr: &StanExpr) -> Option<i64> {
    match strip_parens(expr) {
        StanExpr::Num(StanNum::Int(n)) => Some(*n),
        _ => None,
    }
}

pub(super) fn has_unsupported_writes(name: &str, stmts: &[StanStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        StanStmt::Unsupported { body, .. } => Writes::of(name, body).total() > 0,
        StanStmt::For { body, .. } => has_unsupported_writes(name, body),
        StanStmt::If {
            then_body,
            else_body,
            ..
        } => has_unsupported_writes(name, then_body) || has_unsupported_writes(name, else_body),
        _ => false,
    })
}

/// Checks whether every write to `name` in `stmts` is a supported SSA local update:
/// - at the declaration's own loop depth (`enclosing_loops.is_empty()`):
///   - whole-variable assignment (`x = expr`) or `x += expr` (once assigned),
///   - 1D scatter assignment (`x[idx] = val`) when `rank == 1 && assigned`, or
///   - updates inside top-level `if`/`else` branches (validated by `if_stmt`);
/// - inside one or more nested `for` loops (`!enclosing_loops.is_empty()`):
///   - elementwise `Assign` (`x[i]` / `x[i, j]`) or `IndexPlusEq` (`x[i] += ...`)
///     whose indices are plain identifiers matching a permutation of `enclosing_loops`
///     (with `len <= rank`), never inside `if` or `Unsupported` blocks.
pub(super) fn all_writes_are_mutable_local(
    name: &str,
    rank: usize,
    initialized: bool,
    stmts: &[StanStmt],
) -> bool {
    fn check(
        name: &str,
        rank: usize,
        assigned: &mut bool,
        enclosing_loops: &mut Vec<String>,
        stmts: &[StanStmt],
    ) -> bool {
        for stmt in stmts {
            match stmt {
                StanStmt::Assign {
                    target, indices, ..
                } if target == name => {
                    if enclosing_loops.is_empty() {
                        let scatter_ok = rank == 1
                            && *assigned
                            && matches!(indices.as_slice(), [StanIndex::At(_)]);
                        if !indices.is_empty() && !scatter_ok {
                            return false;
                        }
                        *assigned = true;
                    } else {
                        let Some(idx_vars) = plain_ident_indices(indices) else {
                            return false;
                        };
                        if idx_vars.len() > rank
                            || !matches_loop_permutation(&idx_vars, enclosing_loops)
                        {
                            return false;
                        }
                        *assigned = true;
                    }
                }
                StanStmt::VarPlusEq { name: target, .. } if target == name => {
                    if !enclosing_loops.is_empty() || !*assigned {
                        return false;
                    }
                }
                StanStmt::IndexPlusEq {
                    target, indices, ..
                } if target == name => {
                    if enclosing_loops.is_empty() || !*assigned {
                        return false;
                    }
                    let Some(idx_vars) = plain_ident_indices(indices) else {
                        return false;
                    };
                    if idx_vars.len() > rank
                        || !matches_loop_permutation(&idx_vars, enclosing_loops)
                    {
                        return false;
                    }
                }
                StanStmt::For {
                    var, start, body, ..
                } => {
                    let w = Writes::of(name, body);
                    if w.total() > 0 {
                        if !is_one(start) {
                            return false;
                        }
                        enclosing_loops.push(var.clone());
                        let ok = check(name, rank, assigned, enclosing_loops, body);
                        enclosing_loops.pop();
                        if !ok {
                            return false;
                        }
                    }
                }
                StanStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    let w_then = Writes::of(name, then_body).total();
                    let w_else = Writes::of(name, else_body).total();
                    if w_then + w_else > 0 {
                        // Conditional indexed updates inside a loop are always refused.
                        if !enclosing_loops.is_empty() {
                            return false;
                        }
                        let mut then_assigned = *assigned;
                        let mut else_assigned = *assigned;
                        if !check(name, rank, &mut then_assigned, enclosing_loops, then_body)
                            || !check(name, rank, &mut else_assigned, enclosing_loops, else_body)
                        {
                            return false;
                        }
                        *assigned = then_assigned && else_assigned;
                    }
                }
                StanStmt::Unsupported { body, .. } if Writes::of(name, body).total() > 0 => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }
    let mut assigned = initialized;
    let mut enclosing_loops = Vec::new();
    check(name, rank, &mut assigned, &mut enclosing_loops, stmts)
}

fn matches_loop_permutation(idx_vars: &[&str], enclosing_loops: &[String]) -> bool {
    if idx_vars.len() != enclosing_loops.len() {
        return false;
    }
    let idx_set: BTreeSet<&str> = idx_vars.iter().copied().collect();
    let loop_set: BTreeSet<&str> = enclosing_loops.iter().map(String::as_str).collect();
    idx_set.len() == idx_vars.len() && idx_set == loop_set
}

/// Checks loop-iteration independence for every non-local container written via indexed
/// `Assign` or `IndexPlusEq` inside a `for (loop_var in 1:D)` body.
///
/// For any outer variable `target` written inside `body` with `loop_var` as a plain index on
/// axis `k`, every write to `target` in `body` must index axis `k` with `loop_var`, and every
/// read of `target` anywhere in `body` (before, during, or after the writes) must also index
/// axis `k` with `loop_var` (never bare `target`, never `target[loop_var - 1]`, etc.).
///
/// Returns `(target, error)` pairs for any violations so non-GQ blocks can fail immediately
/// while `generated quantities` can taint only the offending variables.
pub(super) fn check_loop_indexed_writes(
    body: &[StanStmt],
    loop_var: &str,
) -> Vec<(String, StanImportError)> {
    let mut local_decls = BTreeSet::new();
    for_each_decl(body, &mut |d| {
        local_decls.insert(d.name.clone());
    });
    let mut writes: std::collections::BTreeMap<&str, Vec<(&[StanIndex], usize)>> =
        std::collections::BTreeMap::new();
    collect_indexed_writes(body, &local_decls, &mut writes);

    let mut errors = Vec::new();
    for (target, target_writes) in writes {
        // Find whether any write uses `loop_var` directly as a plain index on some axis.
        let mut expected_axis: Option<usize> = None;
        let mut consistent = true;
        let mut bad_line = 0usize;
        for &(indices, line) in &target_writes {
            let mut matching_axes = indices.iter().enumerate().filter_map(|(axis, idx)| {
                matches!(idx, StanIndex::At(e) if matches!(strip_parens(e), StanExpr::Ident(id) if id == loop_var))
                    .then_some(axis)
            });
            match (matching_axes.next(), matching_axes.next()) {
                (Some(axis), None) => match expected_axis {
                    None => expected_axis = Some(axis),
                    Some(prev) if prev == axis => {}
                    Some(_) => {
                        consistent = false;
                        bad_line = line;
                        break;
                    }
                },
                (Some(_), Some(_)) => {
                    // Diagonal write like `A[i, i] = ...` is never a full-slice update.
                    consistent = false;
                    bad_line = line;
                    break;
                }
                (None, _) => {
                    if expected_axis.is_some() {
                        consistent = false;
                        bad_line = line;
                        break;
                    }
                }
            }
        }
        let Some(axis) = expected_axis else {
            continue;
        };
        if !consistent {
            errors.push((
                target.to_owned(),
                Refusal::new(
                    format!("mismatched loop index on {target}"),
                    format!(
                        "all writes to `{target}` inside `for ({loop_var} in ...)` must target the exact same index `{loop_var}` on axis {}",
                        axis + 1
                    ),
                )
                .at(bad_line),
            ));
            continue;
        }
        if let Some(read_line) = stmts_have_disallowed_axis_read(body, target, axis, loop_var) {
            errors.push((
                target.to_owned(),
                Refusal::new(
                    format!("cross-iteration read of {target}"),
                    format!(
                        "inside `for ({loop_var} in ...)`, `{target}` is updated at `{loop_var}` and cannot be read whole or at a different index"
                    ),
                )
                .at(read_line),
            ));
        }
    }
    errors
}

fn collect_indexed_writes<'a>(
    stmts: &'a [StanStmt],
    local_decls: &BTreeSet<String>,
    out: &mut std::collections::BTreeMap<&'a str, Vec<(&'a [StanIndex], usize)>>,
) {
    for stmt in stmts {
        match stmt {
            StanStmt::Assign {
                target,
                indices,
                line,
                ..
            } if !indices.is_empty() && !local_decls.contains(target) => {
                out.entry(target.as_str())
                    .or_default()
                    .push((indices.as_slice(), *line));
            }
            StanStmt::IndexPlusEq {
                target,
                indices,
                line,
                ..
            } if !local_decls.contains(target) => {
                out.entry(target.as_str())
                    .or_default()
                    .push((indices.as_slice(), *line));
            }
            StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
                collect_indexed_writes(body, local_decls, out);
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_indexed_writes(then_body, local_decls, out);
                collect_indexed_writes(else_body, local_decls, out);
            }
            _ => {}
        }
    }
}

fn indices_have_disallowed_axis_read(
    indices: &[StanIndex],
    target: &str,
    axis: usize,
    loop_var: &str,
) -> bool {
    indices.iter().any(|idx| match idx {
        StanIndex::At(e) => expr_has_disallowed_axis_read(e, target, axis, loop_var),
        StanIndex::Range { start, end } => {
            start
                .as_ref()
                .is_some_and(|e| expr_has_disallowed_axis_read(e, target, axis, loop_var))
                || end
                    .as_ref()
                    .is_some_and(|e| expr_has_disallowed_axis_read(e, target, axis, loop_var))
        }
        StanIndex::All => false,
    })
}

fn expr_has_disallowed_axis_read(
    expr: &StanExpr,
    target: &str,
    axis: usize,
    loop_var: &str,
) -> bool {
    match expr {
        StanExpr::Ident(id) => id == target,
        StanExpr::Num(_) => false,
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            expr_has_disallowed_axis_read(expr, target, axis, loop_var)
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            expr_has_disallowed_axis_read(lhs, target, axis, loop_var)
                || expr_has_disallowed_axis_read(rhs, target, axis, loop_var)
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => args
            .iter()
            .any(|a| expr_has_disallowed_axis_read(a, target, axis, loop_var)),
        StanExpr::DistCall { value, args, .. } => {
            expr_has_disallowed_axis_read(value, target, axis, loop_var)
                || args
                    .iter()
                    .any(|a| expr_has_disallowed_axis_read(a, target, axis, loop_var))
        }
        StanExpr::Index { base, indices } => {
            if matches!(strip_parens(base), StanExpr::Ident(id) if id == target) {
                let matches_axis = matches!(
                    indices.get(axis),
                    Some(StanIndex::At(e)) if matches!(strip_parens(e), StanExpr::Ident(id) if id == loop_var)
                );
                !matches_axis || indices_have_disallowed_axis_read(indices, target, axis, loop_var)
            } else {
                expr_has_disallowed_axis_read(base, target, axis, loop_var)
                    || indices_have_disallowed_axis_read(indices, target, axis, loop_var)
            }
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            expr_has_disallowed_axis_read(cond, target, axis, loop_var)
                || expr_has_disallowed_axis_read(then, target, axis, loop_var)
                || expr_has_disallowed_axis_read(otherwise, target, axis, loop_var)
        }
    }
}

#[allow(clippy::too_many_lines)]
fn stmts_have_disallowed_axis_read(
    stmts: &[StanStmt],
    target: &str,
    axis: usize,
    loop_var: &str,
) -> Option<usize> {
    for stmt in stmts {
        match stmt {
            StanStmt::Decl(decl) => {
                if decl
                    .init
                    .as_ref()
                    .is_some_and(|e| expr_has_disallowed_axis_read(e, target, axis, loop_var))
                    || decl
                        .ty
                        .all_dims()
                        .into_iter()
                        .any(|e| expr_has_disallowed_axis_read(e, target, axis, loop_var))
                    || [&decl.ty.constraint.lower, &decl.ty.constraint.upper]
                        .into_iter()
                        .flatten()
                        .any(|e| expr_has_disallowed_axis_read(e, target, axis, loop_var))
                {
                    return Some(decl.line);
                }
            }
            StanStmt::Assign {
                indices,
                value,
                line,
                ..
            } => {
                if expr_has_disallowed_axis_read(value, target, axis, loop_var)
                    || indices_have_disallowed_axis_read(indices, target, axis, loop_var)
                {
                    return Some(*line);
                }
            }
            StanStmt::Sample {
                target: sample_target,
                args,
                trunc,
                line,
                ..
            } => {
                if expr_has_disallowed_axis_read(sample_target, target, axis, loop_var)
                    || args
                        .iter()
                        .any(|a| expr_has_disallowed_axis_read(a, target, axis, loop_var))
                    || trunc.as_ref().is_some_and(|t| {
                        [&t.lower, &t.upper]
                            .into_iter()
                            .flatten()
                            .any(|e| expr_has_disallowed_axis_read(e, target, axis, loop_var))
                    })
                {
                    return Some(*line);
                }
            }
            StanStmt::CheckGrainsize { expr, line }
            | StanStmt::TargetPlusEq { expr, line }
            | StanStmt::VarPlusEq { expr, line, .. }
            | StanStmt::Return { expr, line } => {
                if expr_has_disallowed_axis_read(expr, target, axis, loop_var) {
                    return Some(*line);
                }
            }
            StanStmt::IndexPlusEq {
                target: upd,
                indices,
                value,
                line,
            } => {
                if expr_has_disallowed_axis_read(value, target, axis, loop_var)
                    || (upd != target
                        && indices_have_disallowed_axis_read(indices, target, axis, loop_var))
                {
                    return Some(*line);
                }
            }
            StanStmt::For {
                start,
                end,
                body,
                line,
                ..
            } => {
                if expr_has_disallowed_axis_read(start, target, axis, loop_var)
                    || expr_has_disallowed_axis_read(end, target, axis, loop_var)
                {
                    return Some(*line);
                }
                if let Some(bad) = stmts_have_disallowed_axis_read(body, target, axis, loop_var) {
                    return Some(bad);
                }
            }
            StanStmt::If {
                cond,
                then_body,
                else_body,
                line,
            } => {
                if expr_has_disallowed_axis_read(cond, target, axis, loop_var) {
                    return Some(*line);
                }
                if let Some(bad) =
                    stmts_have_disallowed_axis_read(then_body, target, axis, loop_var)
                {
                    return Some(bad);
                }
                if let Some(bad) =
                    stmts_have_disallowed_axis_read(else_body, target, axis, loop_var)
                {
                    return Some(bad);
                }
            }
            StanStmt::Unsupported { body, .. } => {
                if let Some(bad) = stmts_have_disallowed_axis_read(body, target, axis, loop_var) {
                    return Some(bad);
                }
            }
        }
    }
    None
}

fn count_ident_in_expr(expr: &StanExpr, name: &str) -> usize {
    match expr {
        StanExpr::Ident(id) => usize::from(id == name),
        StanExpr::Num(_) => 0,
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            count_ident_in_expr(expr, name)
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            count_ident_in_expr(lhs, name) + count_ident_in_expr(rhs, name)
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => {
            args.iter().map(|a| count_ident_in_expr(a, name)).sum()
        }
        StanExpr::DistCall { value, args, .. } => {
            count_ident_in_expr(value, name)
                + args
                    .iter()
                    .map(|a| count_ident_in_expr(a, name))
                    .sum::<usize>()
        }
        StanExpr::Index { base, indices } => {
            count_ident_in_expr(base, name) + count_ident_in_indices(indices, name)
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            count_ident_in_expr(cond, name)
                + count_ident_in_expr(then, name)
                + count_ident_in_expr(otherwise, name)
        }
    }
}

fn count_ident_in_indices(indices: &[StanIndex], name: &str) -> usize {
    indices
        .iter()
        .map(|idx| match idx {
            StanIndex::At(e) => count_ident_in_expr(e, name),
            StanIndex::Range { start, end } => {
                start.as_ref().map_or(0, |e| count_ident_in_expr(e, name))
                    + end.as_ref().map_or(0, |e| count_ident_in_expr(e, name))
            }
            StanIndex::All => 0,
        })
        .sum()
}

/// Counts syntactic reads of `target` in `stmts` prior to the next statement that overwrites
/// `target`. Used to hoist a plate-local `Node::Local` when an intermediate SSA element value is
/// read two or more times inside plated uses (e.g. `plate i in N { ... }` and vectorized
/// likelihoods) without cluttering single-use link chains (`p[i] = a + b * x[i]; p[i] = inv_logit(p[i]);`).
/// Note that whole-container vector lifting (`lift_comps`) unwraps `Node::Local` definitions when
/// materializing a vectorized expression outside a plate.
pub(super) fn count_ident_reads_before_overwrite(target: &str, stmts: &[StanStmt]) -> usize {
    fn walk(target: &str, stmts: &[StanStmt]) -> (usize, bool) {
        let mut total = 0usize;
        for stmt in stmts {
            match stmt {
                StanStmt::Decl(d) => {
                    if let Some(init) = &d.init {
                        total = total.saturating_add(count_ident_in_expr(init, target));
                    }
                    if d.name == target {
                        return (total, true);
                    }
                }
                StanStmt::Assign {
                    target: t,
                    indices,
                    value,
                    ..
                } => {
                    total = total.saturating_add(count_ident_in_expr(value, target));
                    if t == target {
                        return (total, true);
                    }
                    total = total.saturating_add(count_ident_in_indices(indices, target));
                }
                StanStmt::IndexPlusEq {
                    target: t,
                    indices,
                    value,
                    ..
                } => {
                    total = total.saturating_add(count_ident_in_expr(value, target));
                    if t == target {
                        total = total.saturating_add(1);
                        return (total, true);
                    }
                    total = total.saturating_add(count_ident_in_indices(indices, target));
                }
                StanStmt::VarPlusEq { name: t, expr, .. } => {
                    total = total.saturating_add(count_ident_in_expr(expr, target));
                    if t == target {
                        total = total.saturating_add(1);
                        return (total, true);
                    }
                }
                StanStmt::Sample {
                    target: st,
                    args,
                    trunc,
                    ..
                } => {
                    total = total.saturating_add(count_ident_in_expr(st, target));
                    for a in args {
                        total = total.saturating_add(count_ident_in_expr(a, target));
                    }
                    if let Some(tr) = trunc {
                        for e in [&tr.lower, &tr.upper].into_iter().flatten() {
                            total = total.saturating_add(count_ident_in_expr(e, target));
                        }
                    }
                }
                StanStmt::TargetPlusEq { expr, .. }
                | StanStmt::CheckGrainsize { expr, .. }
                | StanStmt::Return { expr, .. } => {
                    total = total.saturating_add(count_ident_in_expr(expr, target));
                }
                StanStmt::For {
                    start, end, body, ..
                } => {
                    total = total
                        .saturating_add(count_ident_in_expr(start, target))
                        .saturating_add(count_ident_in_expr(end, target));
                    let (inner, overwritten) = walk(target, body);
                    if inner > 0 {
                        total = total.saturating_add(inner.saturating_mul(2));
                    }
                    if overwritten {
                        return (total, true);
                    }
                }
                StanStmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    total = total.saturating_add(count_ident_in_expr(cond, target));
                    let (ct, ot) = walk(target, then_body);
                    let (ce, oe) = walk(target, else_body);
                    total = total.saturating_add(ct).saturating_add(ce);
                    if ot && oe {
                        return (total, true);
                    }
                }
                StanStmt::Unsupported { .. } => {}
            }
        }
        (total, false)
    }

    walk(target, stmts).0
}

/// Extracts `rhs` from `name = name + rhs` or `name = rhs + name` (when `rhs` does not mention `name`).
pub(super) fn extract_self_add<'a>(name: &str, value: &'a StanExpr) -> Option<&'a StanExpr> {
    if let StanExpr::Binary {
        op: StanBinOp::Add,
        lhs,
        rhs,
    } = strip_parens(value)
    {
        if matches!(strip_parens(lhs), StanExpr::Ident(id) if id == name)
            && !expr_mentions_ident(rhs, name)
        {
            return Some(rhs);
        }
        if matches!(strip_parens(rhs), StanExpr::Ident(id) if id == name)
            && !expr_mentions_ident(lhs, name)
        {
            return Some(lhs);
        }
    }
    None
}

pub(super) fn expr_mentions_ident(expr: &StanExpr, name: &str) -> bool {
    match expr {
        StanExpr::Ident(id) => id == name,
        StanExpr::Num(_) => false,
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            expr_mentions_ident(expr, name)
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            expr_mentions_ident(lhs, name) || expr_mentions_ident(rhs, name)
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => {
            args.iter().any(|a| expr_mentions_ident(a, name))
        }
        StanExpr::DistCall { value, args, .. } => {
            expr_mentions_ident(value, name) || args.iter().any(|a| expr_mentions_ident(a, name))
        }
        StanExpr::Index { base, indices } => {
            expr_mentions_ident(base, name)
                || indices.iter().any(|idx| match idx {
                    StanIndex::At(e) => expr_mentions_ident(e, name),
                    StanIndex::Range { start, end } => {
                        start.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
                            || end.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
                    }
                    StanIndex::All => false,
                })
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            expr_mentions_ident(cond, name)
                || expr_mentions_ident(then, name)
                || expr_mentions_ident(otherwise, name)
        }
    }
}

/// Refuses any loop that updates an outer container `target[k] += ...` while also
/// reading `target` anywhere in the loop body (before or after the update, directly
/// or through locals/other assignments) except as `target[k]` with the exact same
/// loop-variable indices.
pub(super) fn check_index_plus_eq_loop_reads(body: &[StanStmt]) -> Res<()> {
    let mut local_decls = BTreeSet::new();
    for_each_decl(body, &mut |d| {
        local_decls.insert(d.name.clone());
    });
    let mut updates: Vec<(&str, &[StanIndex], usize)> = Vec::new();
    collect_index_plus_eqs(body, &local_decls, &mut updates);
    for (target, indices, line) in updates {
        let Some(expected_vars) = plain_ident_indices(indices) else {
            return refuse(
                format!("partial or unlooped indexed += on {target}"),
                "update every element once in a `for` loop over the container's full size",
            )
            .map_err(|r| r.at(line));
        };
        if let Some(bad_line) = stmts_have_disallowed_read(body, target, &expected_vars) {
            return refuse(
                format!("reading {target} in a loop that updates {target} with +="),
                "do not read other elements or the whole container inside a loop that updates it with `+=`; read it after the loop finishes",
            )
            .map_err(|r| r.at(bad_line));
        }
    }
    Ok(())
}

fn collect_index_plus_eqs<'a>(
    stmts: &'a [StanStmt],
    local_decls: &BTreeSet<String>,
    out: &mut Vec<(&'a str, &'a [StanIndex], usize)>,
) {
    for stmt in stmts {
        match stmt {
            StanStmt::IndexPlusEq {
                target,
                indices,
                line,
                ..
            } if !local_decls.contains(target) => {
                out.push((target.as_str(), indices.as_slice(), *line));
            }
            StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
                collect_index_plus_eqs(body, local_decls, out);
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_index_plus_eqs(then_body, local_decls, out);
                collect_index_plus_eqs(else_body, local_decls, out);
            }
            _ => {}
        }
    }
}

fn plain_ident_indices(indices: &[StanIndex]) -> Option<Vec<&str>> {
    if indices.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(indices.len());
    for idx in indices {
        match idx {
            StanIndex::At(e) => match strip_parens(e) {
                StanExpr::Ident(name) => out.push(name.as_str()),
                _ => return None,
            },
            StanIndex::All | StanIndex::Range { .. } => return None,
        }
    }
    Some(out)
}

fn indices_have_disallowed_read(
    indices: &[StanIndex],
    target: &str,
    expected_vars: &[&str],
) -> bool {
    indices.iter().any(|idx| match idx {
        StanIndex::At(e) => expr_has_disallowed_read(e, target, expected_vars),
        StanIndex::Range { start, end } => {
            start
                .as_ref()
                .is_some_and(|e| expr_has_disallowed_read(e, target, expected_vars))
                || end
                    .as_ref()
                    .is_some_and(|e| expr_has_disallowed_read(e, target, expected_vars))
        }
        StanIndex::All => false,
    })
}

fn expr_has_disallowed_read(expr: &StanExpr, target: &str, expected_vars: &[&str]) -> bool {
    match expr {
        StanExpr::Ident(id) => id == target,
        StanExpr::Num(_) => false,
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            expr_has_disallowed_read(expr, target, expected_vars)
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            expr_has_disallowed_read(lhs, target, expected_vars)
                || expr_has_disallowed_read(rhs, target, expected_vars)
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => args
            .iter()
            .any(|a| expr_has_disallowed_read(a, target, expected_vars)),
        StanExpr::DistCall { value, args, .. } => {
            expr_has_disallowed_read(value, target, expected_vars)
                || args
                    .iter()
                    .any(|a| expr_has_disallowed_read(a, target, expected_vars))
        }
        StanExpr::Index { base, indices } => {
            if matches!(strip_parens(base), StanExpr::Ident(id) if id == target) {
                plain_ident_indices(indices).as_deref() != Some(expected_vars)
            } else {
                expr_has_disallowed_read(base, target, expected_vars)
                    || indices_have_disallowed_read(indices, target, expected_vars)
            }
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            expr_has_disallowed_read(cond, target, expected_vars)
                || expr_has_disallowed_read(then, target, expected_vars)
                || expr_has_disallowed_read(otherwise, target, expected_vars)
        }
    }
}

#[allow(clippy::too_many_lines)]
fn stmts_have_disallowed_read(
    stmts: &[StanStmt],
    target: &str,
    expected_vars: &[&str],
) -> Option<usize> {
    for stmt in stmts {
        match stmt {
            StanStmt::Decl(decl) => {
                if decl
                    .init
                    .as_ref()
                    .is_some_and(|e| expr_has_disallowed_read(e, target, expected_vars))
                    || decl
                        .ty
                        .all_dims()
                        .into_iter()
                        .any(|e| expr_has_disallowed_read(e, target, expected_vars))
                    || [&decl.ty.constraint.lower, &decl.ty.constraint.upper]
                        .into_iter()
                        .flatten()
                        .any(|e| expr_has_disallowed_read(e, target, expected_vars))
                {
                    return Some(decl.line);
                }
            }
            StanStmt::Assign {
                indices,
                value,
                line,
                ..
            } => {
                if indices_have_disallowed_read(indices, target, expected_vars)
                    || expr_has_disallowed_read(value, target, expected_vars)
                {
                    return Some(*line);
                }
            }
            StanStmt::Sample {
                target: sample_target,
                args,
                trunc,
                line,
                ..
            } => {
                if expr_has_disallowed_read(sample_target, target, expected_vars)
                    || args
                        .iter()
                        .any(|a| expr_has_disallowed_read(a, target, expected_vars))
                    || trunc.as_ref().is_some_and(|t| {
                        [&t.lower, &t.upper]
                            .into_iter()
                            .flatten()
                            .any(|e| expr_has_disallowed_read(e, target, expected_vars))
                    })
                {
                    return Some(*line);
                }
            }
            StanStmt::CheckGrainsize { expr, line }
            | StanStmt::TargetPlusEq { expr, line }
            | StanStmt::VarPlusEq { expr, line, .. }
            | StanStmt::Return { expr, line } => {
                if expr_has_disallowed_read(expr, target, expected_vars) {
                    return Some(*line);
                }
            }
            StanStmt::IndexPlusEq {
                target: upd,
                indices,
                value,
                line,
            } => {
                if expr_has_disallowed_read(value, target, expected_vars)
                    || (upd != target
                        && indices_have_disallowed_read(indices, target, expected_vars))
                {
                    return Some(*line);
                }
            }
            StanStmt::For {
                start,
                end,
                body,
                line,
                ..
            } => {
                if expr_has_disallowed_read(start, target, expected_vars)
                    || expr_has_disallowed_read(end, target, expected_vars)
                {
                    return Some(*line);
                }
                if let Some(bad) = stmts_have_disallowed_read(body, target, expected_vars) {
                    return Some(bad);
                }
            }
            StanStmt::If {
                cond,
                then_body,
                else_body,
                line,
            } => {
                if expr_has_disallowed_read(cond, target, expected_vars) {
                    return Some(*line);
                }
                if let Some(bad) = stmts_have_disallowed_read(then_body, target, expected_vars) {
                    return Some(bad);
                }
                if let Some(bad) = stmts_have_disallowed_read(else_body, target, expected_vars) {
                    return Some(bad);
                }
            }
            StanStmt::Unsupported { body, .. } => {
                if let Some(bad) = stmts_have_disallowed_read(body, target, expected_vars) {
                    return Some(bad);
                }
            }
        }
    }
    None
}

/// Checks whether all assignments to `name` in `stmts` write distinct 1-based literal
/// slots `1..=k` on the last index position.
pub(super) fn is_static_element_build(name: &str, k: usize, stmts: &[StanStmt]) -> bool {
    fn collect(name: &str, stmts: &[StanStmt], seen: &mut BTreeSet<i64>) -> bool {
        for stmt in stmts {
            match stmt {
                StanStmt::Assign {
                    target, indices, ..
                } if target == name => {
                    let Some(StanIndex::At(last)) = indices.last() else {
                        return false;
                    };
                    let Some(n) = literal_int_index(last) else {
                        return false;
                    };
                    if !seen.insert(n) {
                        return false;
                    }
                }
                StanStmt::For { body, .. } => {
                    if !collect(name, body, seen) {
                        return false;
                    }
                }
                StanStmt::If {
                    then_body,
                    else_body,
                    ..
                } if Writes::of(name, then_body).total() + Writes::of(name, else_body).total()
                    > 0 =>
                {
                    return false;
                }
                StanStmt::Unsupported { body, .. } if Writes::of(name, body).total() > 0 => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }
    let mut seen = BTreeSet::new();
    collect(name, stmts, &mut seen)
        && seen.len() == k
        && (1..=i64::try_from(k).expect("k fits i64")).all(|i| seen.contains(&i))
}

pub(super) fn match_2d_init_at_plate(indices: &[StanIndex], plate_var: &str) -> Option<usize> {
    match indices {
        [StanIndex::At(a), StanIndex::At(b)]
            if matches!(strip_parens(a), StanExpr::Ident(id) if id == plate_var) && is_one(b) =>
        {
            Some(1)
        }
        [StanIndex::At(a), StanIndex::At(b)]
            if is_one(a) && matches!(strip_parens(b), StanExpr::Ident(id) if id == plate_var) =>
        {
            Some(0)
        }
        _ => None,
    }
}

pub(super) fn match_2d_step_at_plate_and_time(
    indices: &[StanIndex],
    plate_var: &str,
    time_var: &str,
) -> Option<usize> {
    match indices {
        [StanIndex::At(a), StanIndex::At(b)]
            if matches!(strip_parens(a), StanExpr::Ident(id) if id == plate_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var) =>
        {
            Some(1)
        }
        [StanIndex::At(a), StanIndex::At(b)]
            if matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == plate_var) =>
        {
            Some(0)
        }
        _ => None,
    }
}

pub(super) fn match_2d_whole_slice_init(indices: &[StanIndex]) -> Option<usize> {
    match indices {
        [StanIndex::At(a)] | [StanIndex::At(a), StanIndex::All] if is_one(a) => Some(0),
        [StanIndex::All, StanIndex::At(b)] if is_one(b) => Some(1),
        _ => None,
    }
}

pub(super) fn matches_2d_whole_slice_at_var(
    indices: &[StanIndex],
    time_var: &str,
    time_axis: usize,
) -> bool {
    match (time_axis, indices) {
        (0, [StanIndex::At(a)] | [StanIndex::At(a), StanIndex::All]) => {
            matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var)
        }
        (1, [StanIndex::All, StanIndex::At(b)]) => {
            matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var)
        }
        _ => false,
    }
}

pub(super) fn matches_2d_elem_at_vars(
    indices: &[StanIndex],
    time_var: &str,
    other_var: &str,
    time_axis: usize,
) -> bool {
    match (time_axis, indices) {
        (0, [StanIndex::At(a), StanIndex::At(b)]) => {
            matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == other_var)
        }
        (1, [StanIndex::At(a), StanIndex::At(b)]) => {
            matches!(strip_parens(a), StanExpr::Ident(id) if id == other_var)
                && matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var)
        }
        _ => false,
    }
}

pub(super) fn extract_2d_static_init_slot(indices: &[StanIndex], time_axis: usize) -> Option<i64> {
    match (time_axis, indices) {
        (0, [StanIndex::At(a), StanIndex::At(b)]) if is_one(a) => literal_int_index(b),
        (1, [StanIndex::At(a), StanIndex::At(b)]) if is_one(b) => literal_int_index(a),
        _ => None,
    }
}

pub(super) fn extract_2d_static_slot_at_var(
    indices: &[StanIndex],
    time_var: &str,
    time_axis: usize,
) -> Option<i64> {
    match (time_axis, indices) {
        (0, [StanIndex::At(a), StanIndex::At(b)]) if matches!(strip_parens(a), StanExpr::Ident(id) if id == time_var) => {
            literal_int_index(b)
        }
        (1, [StanIndex::At(a), StanIndex::At(b)]) if matches!(strip_parens(b), StanExpr::Ident(id) if id == time_var) => {
            literal_int_index(a)
        }
        _ => None,
    }
}

/// If `stmt` is a 2D recurrence loop updating `name`, returns its `time_axis` (`0` or `1`).
fn recurrence_2d_loop_axis(name: &str, stmt: &StanStmt) -> Option<usize> {
    let StanStmt::For {
        var, start, body, ..
    } = stmt
    else {
        return None;
    };
    if is_two(start) {
        let mut saw_axis: Option<usize> = None;
        for s in body {
            match s {
                StanStmt::Assign {
                    target, indices, ..
                } if target == name => {
                    let axis = if matches_2d_whole_slice_at_var(indices, var, 0)
                        || extract_2d_static_slot_at_var(indices, var, 0).is_some()
                    {
                        0
                    } else if matches_2d_whole_slice_at_var(indices, var, 1)
                        || extract_2d_static_slot_at_var(indices, var, 1).is_some()
                    {
                        1
                    } else {
                        return None;
                    };
                    if let Some(prev) = saw_axis
                        && prev != axis
                    {
                        return None;
                    }
                    saw_axis = Some(axis);
                }
                StanStmt::For {
                    var: ivar,
                    start: istart,
                    body: ibody,
                    ..
                } if is_one(istart) => {
                    for is in ibody {
                        if let StanStmt::Assign {
                            target, indices, ..
                        } = is
                            && target == name
                        {
                            let axis = if matches_2d_elem_at_vars(indices, var, ivar, 0) {
                                0
                            } else if matches_2d_elem_at_vars(indices, var, ivar, 1) {
                                1
                            } else {
                                return None;
                            };
                            if let Some(prev) = saw_axis
                                && prev != axis
                            {
                                return None;
                            }
                            saw_axis = Some(axis);
                        }
                    }
                }
                _ => {}
            }
        }
        return saw_axis;
    }
    if is_one(start) {
        let mut saw_axis: Option<usize> = None;
        for s in body {
            if let StanStmt::For {
                var: tvar,
                start: tstart,
                body: tbody,
                ..
            } = s
                && is_two(tstart)
            {
                for ts in tbody {
                    if let StanStmt::Assign {
                        target, indices, ..
                    } = ts
                        && target == name
                    {
                        let axis = match_2d_step_at_plate_and_time(indices, var, tvar)?;
                        if let Some(prev) = saw_axis
                            && prev != axis
                        {
                            return None;
                        }
                        saw_axis = Some(axis);
                    }
                }
            }
        }
        return saw_axis;
    }
    None
}

pub(super) fn has_2d_recurrence_loop_for(name: &str, rest: &[StanStmt]) -> Option<usize> {
    rest.iter()
        .find_map(|stmt| recurrence_2d_loop_axis(name, stmt))
}

#[allow(clippy::too_many_lines)]
pub(super) fn is_recurrence_in_rest(name: &str, rest: &[StanStmt]) -> bool {
    // 1. Existing 1D recurrence: `name[1] = ...` followed by `for (t in 2:T) name[t] = ...`
    //    with no other writes to `name`.
    for (idx, stmt) in rest.iter().enumerate() {
        let w = Writes::of(name, std::slice::from_ref(stmt));
        if w.total() == 0 {
            continue;
        }
        // 1D init followed by 1D recurrence loop (exactly 2 total writes).
        if let StanStmt::Assign {
            target, indices, ..
        } = stmt
            && target == name
            && let [StanIndex::At(i)] = indices.as_slice()
            && is_one(i)
            && Writes::of(name, &rest[idx + 1..]).total() == 1
            && has_recurrence_loop_for(name, &rest[idx + 1..])
        {
            return true;
        }
        // 2D combined outer-plate recurrence: single `for (c in 1:C)` containing `name[c, 1]`
        // and `for (t in 2:T) name[c, t]` (or `[1, c]`/`[t, c]`), with no other writes to `name`.
        if let StanStmt::For {
            var: pvar,
            start: pstart,
            body: pbody,
            ..
        } = stmt
            && is_one(pstart)
            && w.assigned == 2
            && Writes::of(name, &rest[idx + 1..]).total() == 0
        {
            let mut init_axis = None;
            let mut step_axis = None;
            for ps in pbody {
                if let StanStmt::Assign {
                    target, indices, ..
                } = ps
                    && target == name
                {
                    init_axis = match_2d_init_at_plate(indices, pvar);
                } else if let StanStmt::For {
                    var: tvar,
                    start: tstart,
                    body: tbody,
                    ..
                } = ps
                    && is_two(tstart)
                {
                    for ts in tbody {
                        if let StanStmt::Assign {
                            target, indices, ..
                        } = ts
                            && target == name
                        {
                            step_axis = match_2d_step_at_plate_and_time(indices, pvar, tvar);
                        }
                    }
                }
            }
            if init_axis.is_some() && init_axis == step_axis {
                return true;
            }
        }
        // 2D separated init(s) followed by a single 2D recurrence loop, with no other writes.
        let Some(time_axis) = has_2d_recurrence_loop_for(name, &rest[idx + 1..]) else {
            return false;
        };
        let mut saw_loop = false;
        for later in &rest[idx..] {
            let lw = Writes::of(name, std::slice::from_ref(later));
            if lw.total() == 0 {
                continue;
            }
            if saw_loop {
                return false;
            }
            if recurrence_2d_loop_axis(name, later) == Some(time_axis) {
                saw_loop = true;
                continue;
            }
            let valid_init = match later {
                StanStmt::Assign {
                    target, indices, ..
                } if target == name => {
                    match_2d_whole_slice_init(indices) == Some(time_axis)
                        || extract_2d_static_init_slot(indices, time_axis).is_some()
                }
                StanStmt::For {
                    var: pvar,
                    start: pstart,
                    body: pbody,
                    ..
                } if is_one(pstart) && lw.assigned == 1 => pbody.iter().any(|ps| {
                    matches!(
                        ps,
                        StanStmt::Assign { target, indices, .. }
                            if target == name && match_2d_init_at_plate(indices, pvar) == Some(time_axis)
                    )
                }),
                _ => false,
            };
            if !valid_init {
                return false;
            }
        }
        return saw_loop;
    }
    false
}

pub(super) fn has_recurrence_loop_for(name: &str, rest: &[StanStmt]) -> bool {
    rest.iter().any(|stmt| {
        if let StanStmt::For {
            var, start, body, ..
        } = stmt
            && is_two(start)
        {
            body.iter().any(|s| {
                matches!(
                    s,
                    StanStmt::Assign { target, indices, .. }
                        if target == name
                            && matches!(indices.as_slice(), [StanIndex::At(i)] if matches!(strip_parens(i), StanExpr::Ident(id) if id == var))
                )
            })
        } else {
            false
        }
    })
}

pub(super) fn collect_lagged_targets<'a>(
    expr: &'a StanExpr,
    loop_var: &str,
    candidates: &BTreeSet<&str>,
    out: &mut BTreeSet<&'a str>,
) {
    match expr {
        StanExpr::Index { base, indices } => {
            if let StanExpr::Ident(name) = strip_parens(base)
                && candidates.contains(name.as_str())
                && let [StanIndex::At(idx)] = indices.as_slice()
                && matches!(
                    strip_parens(idx),
                    StanExpr::Binary {
                        op: StanBinOp::Sub,
                        lhs,
                        rhs,
                    } if matches!(strip_parens(lhs), StanExpr::Ident(id) if id == loop_var) && is_one(rhs)
                )
            {
                out.insert(name.as_str());
            }
            collect_lagged_targets(base, loop_var, candidates, out);
            for idx in indices {
                match idx {
                    StanIndex::At(e) => collect_lagged_targets(e, loop_var, candidates, out),
                    StanIndex::Range { start, end } => {
                        if let Some(s) = start {
                            collect_lagged_targets(s, loop_var, candidates, out);
                        }
                        if let Some(e) = end {
                            collect_lagged_targets(e, loop_var, candidates, out);
                        }
                    }
                    StanIndex::All => {}
                }
            }
        }
        StanExpr::Unary { expr: e, .. } | StanExpr::Paren(e) | StanExpr::Transpose(e) => {
            collect_lagged_targets(e, loop_var, candidates, out);
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            collect_lagged_targets(lhs, loop_var, candidates, out);
            collect_lagged_targets(rhs, loop_var, candidates, out);
        }
        StanExpr::Call { args, .. } => {
            for a in args {
                collect_lagged_targets(a, loop_var, candidates, out);
            }
        }
        StanExpr::DistCall { value, args, .. } => {
            collect_lagged_targets(value, loop_var, candidates, out);
            for a in args {
                collect_lagged_targets(a, loop_var, candidates, out);
            }
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            collect_lagged_targets(cond, loop_var, candidates, out);
            collect_lagged_targets(then, loop_var, candidates, out);
            collect_lagged_targets(otherwise, loop_var, candidates, out);
        }
        StanExpr::Literal { elements, .. } => {
            for e in elements {
                collect_lagged_targets(e, loop_var, candidates, out);
            }
        }
        StanExpr::Num(_) | StanExpr::Ident(_) => {}
    }
}

pub(super) fn extract_data_residual(
    init: &Expr,
    step: &Expr,
    plate: &Plate,
) -> Option<(Expr, Expr, Expr)> {
    let Node::Bin(BinOp::Sub, lhs_1, rhs_1) = &init.node else {
        return None;
    };
    let Node::Bin(BinOp::Sub, lhs_t, rhs_t) = &step.node else {
        return None;
    };
    let Node::Index {
        base: base_1,
        subs: subs_1,
    } = &lhs_1.node
    else {
        return None;
    };
    let Node::Index {
        base: base_t,
        subs: subs_t,
    } = &lhs_t.node
    else {
        return None;
    };
    if base_1 != base_t || base_1.depends_on_param() || base_1.ty.dims() != [plate.dim.clone()] {
        return None;
    }
    let [Some(idx_1)] = subs_1.as_slice() else {
        return None;
    };
    let [Some(idx_t)] = subs_t.as_slice() else {
        return None;
    };
    if !matches!(idx_1.node, Node::Int(1)) || !matches!(&idx_t.node, Node::Plate(p) if p == plate) {
        return None;
    }
    Some(((**base_1).clone(), (**rhs_1).clone(), (**rhs_t).clone()))
}

pub(super) fn replace_carry_with_expr(
    expr: Expr,
    carry: &str,
    replacement: &Expr,
) -> Result<Expr, Refusal> {
    if let Node::Var {
        name,
        kind: VarKind::Carry { .. },
        ..
    } = &expr.node
        && name == carry
    {
        return Ok(replacement.clone());
    }
    expr.map_children(&mut |child| replace_carry_with_expr(child, carry, replacement))
}

pub(super) fn strip_parens(mut expr: &StanExpr) -> &StanExpr {
    while let StanExpr::Paren(inner) = expr {
        expr = inner;
    }
    expr
}

/// Whether every element is a `softmax`, which is always a simplex.
pub(super) fn is_softmax(value: &Expr) -> bool {
    match &value.node {
        Node::Whole("softmax", _) => true,
        Node::Local { def: inner, .. } | Node::Comp { body: inner, .. } => is_softmax(inner),
        _ => false,
    }
}

/// How often later statements write a variable.
#[derive(Default)]
pub(super) struct Writes {
    pub(super) assigned: usize,
    pub(super) accumulated: usize,
    pub(super) index_accumulated: usize,
}

impl Writes {
    pub(super) fn of(name: &str, stmts: &[StanStmt]) -> Self {
        let mut writes = Self::default();
        writes.count(name, stmts);
        writes
    }

    pub(super) const fn total(&self) -> usize {
        self.assigned + self.accumulated + self.index_accumulated
    }

    fn count(&mut self, name: &str, stmts: &[StanStmt]) {
        for stmt in stmts {
            match stmt {
                StanStmt::Assign {
                    target,
                    indices,
                    value,
                    ..
                } if target == name => {
                    if indices.is_empty() && extract_self_add(name, value).is_some() {
                        self.accumulated += 1;
                    } else {
                        self.assigned += 1;
                    }
                }
                StanStmt::VarPlusEq { name: target, .. } if target == name => {
                    self.accumulated += 1;
                }
                StanStmt::IndexPlusEq { target, .. } if target == name => {
                    self.index_accumulated += 1;
                }
                StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
                    self.count(name, body);
                }
                StanStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.count(name, then_body);
                    self.count(name, else_body);
                }
                _ => {}
            }
        }
    }
}

pub(crate) fn for_each_decl<'a>(stmts: &'a [StanStmt], f: &mut dyn FnMut(&'a StanDecl)) {
    for stmt in stmts {
        match stmt {
            StanStmt::Decl(decl) => f(decl),
            StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
                for_each_decl(body, f);
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                for_each_decl(then_body, f);
                for_each_decl(else_body, f);
            }
            _ => {}
        }
    }
}

pub(super) fn collect_written_names(stmt: &StanStmt, out: &mut BTreeSet<String>) {
    match stmt {
        StanStmt::Decl(d) => {
            out.insert(d.name.clone());
        }
        StanStmt::Assign { target, .. } | StanStmt::IndexPlusEq { target, .. } => {
            out.insert(target.clone());
        }
        StanStmt::VarPlusEq { name, .. } => {
            out.insert(name.clone());
        }
        StanStmt::For { body, .. } | StanStmt::Unsupported { body, .. } => {
            for s in body {
                collect_written_names(s, out);
            }
        }
        StanStmt::If {
            then_body,
            else_body,
            ..
        } => {
            for s in then_body.iter().chain(else_body) {
                collect_written_names(s, out);
            }
        }
        StanStmt::Sample { .. }
        | StanStmt::CheckGrainsize { .. }
        | StanStmt::TargetPlusEq { .. }
        | StanStmt::Return { .. } => {}
    }
}

pub(super) fn statement_blocks(program: &StanProgram) -> [&[StanStmt]; 4] {
    [
        &program.transformed_data,
        &program.transformed_parameters,
        &program.model,
        &program.generated_quantities,
    ]
}

/// Data and parameter names, and all declared names.
pub(crate) fn declared_names(program: &StanProgram) -> Res<(BTreeSet<String>, BTreeSet<String>)> {
    let mut globals = BTreeSet::new();
    for decl in program.data.iter().chain(&program.parameters) {
        if !globals.insert(decl.name.clone()) {
            return Err(redeclared(&decl.name, decl.line));
        }
    }
    let mut names = globals.clone();
    let mut clash = None;
    for block in statement_blocks(program) {
        for_each_decl(block, &mut |d| {
            if globals.contains(&d.name) {
                clash.get_or_insert(d);
            }
            names.insert(d.name.clone());
        });
    }
    match clash {
        Some(decl) => Err(redeclared(&decl.name, decl.line)),
        None => Ok((globals, names)),
    }
}

pub(super) fn redeclared(name: &str, line: usize) -> StanImportError {
    StanImportError::Parse {
        line,
        message: format!("`{name}` is already declared"),
    }
}

/// Names used directly as a size, a loop bound, or an index upper bound.
pub(super) fn referenced_dims(program: &StanProgram) -> BTreeSet<String> {
    let mut dims = BTreeSet::new();
    let mut decl = |d: &StanDecl| {
        let index_bound = (d.ty.base == StanBaseType::Int
            && d.ty.constraint.lower.as_ref().is_some_and(is_one))
        .then_some(d.ty.constraint.upper.as_ref())
        .flatten();
        for size in d.ty.all_dims().into_iter().chain(index_bound) {
            if let StanExpr::Ident(name) = size {
                dims.insert(name.clone());
            }
        }
    };
    program
        .data
        .iter()
        .chain(&program.parameters)
        .for_each(&mut decl);
    for block in statement_blocks(program) {
        for_each_decl(block, &mut decl);
    }
    for block in statement_blocks(program) {
        loop_bounds(block, &mut dims);
    }
    dims
}

fn loop_bounds(stmts: &[StanStmt], dims: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            StanStmt::For { end, body, .. } => {
                if let StanExpr::Ident(name) = end {
                    dims.insert(name.clone());
                }
                loop_bounds(body, dims);
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                loop_bounds(then_body, dims);
                loop_bounds(else_body, dims);
            }
            StanStmt::Unsupported { body, .. } => loop_bounds(body, dims),
            _ => {}
        }
    }
}
