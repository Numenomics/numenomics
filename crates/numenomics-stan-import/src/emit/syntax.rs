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
/// - whole-variable assignment (`x = expr`) or whole `x += expr` at the same nesting level
///   (including inside data-constant `if`/`else` branches),
/// - 1D scatter assignment (`x[idx] = val`) when `rank_one && initialized`, or
/// - full-loop indexed additive update (`for (...) x[n] += expr`) when `initialized`.
pub(super) fn all_writes_are_mutable_local(
    name: &str,
    rank_one: bool,
    initialized: bool,
    stmts: &[StanStmt],
) -> bool {
    for stmt in stmts {
        match stmt {
            StanStmt::Assign {
                target, indices, ..
            } if target == name => {
                let scatter_ok =
                    rank_one && initialized && matches!(indices.as_slice(), [StanIndex::At(_)]);
                if !indices.is_empty() && !scatter_ok {
                    return false;
                }
            }
            StanStmt::VarPlusEq { name: target, .. } if target == name => {
                if !initialized {
                    return false;
                }
            }
            StanStmt::IndexPlusEq { target, .. } if target == name => {
                // `IndexPlusEq` is valid inside a `for` loop, not at top level without a loop.
                return false;
            }
            StanStmt::For { body, .. } => {
                let w = Writes::of(name, body);
                if w.total() > 0
                    && !(initialized
                        && w.assigned == 0
                        && w.accumulated == 0
                        && w.index_accumulated > 0)
                {
                    return false;
                }
            }
            StanStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if !all_writes_are_mutable_local(name, rank_one, initialized, then_body)
                    || !all_writes_are_mutable_local(name, rank_one, initialized, else_body)
                {
                    return false;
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
