//! General structural lowering for two canonical `brms` loop patterns:
//!
//! 1. **Data-only index-partitioning loops** (`brms` `cens()` survival models):
//!    `for (n in 1:N) { if (P_1(n)) { N_1 += 1; J_1[N_1] = n; } else if (P_2(n)) { ... } }`
//!    in `transformed data`, lowered to `| mi(!P_k(i))` masked observation plates when
//!    consumed by aligned `d_lpdf` / `d_lccdf` / `d_lcdf` statements in `model`.
//!
//! 2. **Lagged residual recurrences** (`brms` `ar(p)` / `ma(q)` / `arma(p, q)` models):
//!    `matrix[N, L] Err = rep_matrix(0, N, L); vector[N] err; for (n in 1:N) { ... }`
//!    with optional pre-residual `mu[n] += ...`, `err[n] = ...`, inner lag shift
//!    `for (i in 1:J_lag[n]) Err[n + 1, i] = err[n + 1 - i];`, and optional post-residual
//!    `mu[n] += ...`, lowered to a vector-carry `scan_all` recurrence plus a zero-parameter
//!    data bounds/Markov guard on `J_lag`.

use super::syntax::{
    Writes, expr_mentions_ident, extract_self_add, has_unsupported_writes, is_one, is_zero,
    replace_carry_with_expr, strip_parens,
};
use super::{Block, Emitter, LeafKind, Res};
use crate::ast::{StanBaseType, StanBinOp, StanDecl, StanExpr, StanIndex, StanStmt, StanUnOp};
use crate::expr::{BinOp, DataPartition, Expr, Node, Plate, Scalar, Ty, VarKind};
use crate::range::{Need, Range};
use crate::refusal::{Refusal, refuse};
use crate::translate::{LaggedErrCarry, Name, assign};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

// ============================================================================
// Part 1: General Data-Only Index-Partitioning Loops (`brms` `cens()`)
// ============================================================================

struct PartitionBranch<'a> {
    /// Index of the enclosing top-level `if / else if / else` chain in the loop body.
    chain_id: usize,
    /// Earlier `if` / `else if` conditions in the same chain that were FALSE on this path.
    negated: Vec<&'a StanExpr>,
    /// Condition of this branch (`None` for a trailing `else` branch).
    cond: Option<&'a StanExpr>,
    counter: &'a str,
    array: &'a str,
    line: usize,
}

/// Checks whether a statement is `counter += 1;` or `counter = counter + 1;` / `1 + counter`.
fn match_counter_increment(stmt: &StanStmt) -> Option<&str> {
    match stmt {
        StanStmt::VarPlusEq { name, expr, .. } if is_one(expr) => Some(name.as_str()),
        StanStmt::Assign {
            target,
            indices,
            value,
            ..
        } if indices.is_empty() && extract_self_add(target, value).is_some_and(is_one) => {
            Some(target.as_str())
        }
        _ => None,
    }
}

/// Matches the 2-statement leaf body `{ N_k += 1; J_k[N_k] = loop_var; }`.
fn match_partition_leaf<'a>(stmts: &'a [StanStmt], loop_var: &str) -> Option<(&'a str, &'a str)> {
    let [inc, store] = stmts else {
        return None;
    };
    let counter = match_counter_increment(inc)?;
    let StanStmt::Assign {
        target,
        indices,
        value,
        ..
    } = store
    else {
        return None;
    };
    let [StanIndex::At(idx_expr)] = indices.as_slice() else {
        return None;
    };
    if !matches!(strip_parens(idx_expr), StanExpr::Ident(id) if id == counter) {
        return None;
    }
    if !matches!(strip_parens(value), StanExpr::Ident(id) if id == loop_var) {
        return None;
    }
    Some((counter, target.as_str()))
}

/// Flattens an `if / else if / else` chain into guarded leaf partition branches.
fn collect_if_chain_branches<'a>(
    stmt: &'a StanStmt,
    chain_id: usize,
    loop_var: &str,
    prior_negated: &mut Vec<&'a StanExpr>,
    out: &mut Vec<PartitionBranch<'a>>,
) -> bool {
    let StanStmt::If {
        cond,
        then_body,
        else_body,
        line,
    } = stmt
    else {
        return false;
    };
    let Some((counter, array)) = match_partition_leaf(then_body, loop_var) else {
        return false;
    };
    out.push(PartitionBranch {
        chain_id,
        negated: prior_negated.clone(),
        cond: Some(cond),
        counter,
        array,
        line: *line,
    });
    if else_body.is_empty() {
        return true;
    }
    prior_negated.push(cond);
    let ok = if let [nested @ StanStmt::If { .. }] = else_body.as_slice() {
        collect_if_chain_branches(nested, chain_id, loop_var, prior_negated, out)
    } else if let Some((ec, ea)) = match_partition_leaf(else_body, loop_var) {
        out.push(PartitionBranch {
            chain_id,
            negated: prior_negated.clone(),
            cond: None,
            counter: ec,
            array: ea,
            line: *line,
        });
        true
    } else {
        false
    };
    prior_negated.pop();
    ok
}

/// Extracts all partition branches from a `for (n in 1:N)` body if every top-level
/// statement is a valid partition `if` / `else if` / `else` chain.
fn extract_partition_branches<'a>(
    body: &'a [StanStmt],
    loop_var: &str,
) -> Option<Vec<PartitionBranch<'a>>> {
    if body.is_empty() {
        return None;
    }
    let mut branches = Vec::new();
    for (chain_id, stmt) in body.iter().enumerate() {
        let mut negated = Vec::new();
        if !collect_if_chain_branches(stmt, chain_id, loop_var, &mut negated, &mut branches) {
            return None;
        }
    }
    (!branches.is_empty()).then_some(branches)
}

/// Whether `name` (declared `int name = 0;` in `transformed data`) is written solely
/// as a partition counter inside a single top-level `for (n in 1:N)` partition loop.
pub(super) fn is_data_partition_counter(decl: &StanDecl, rest: &[StanStmt]) -> bool {
    if decl.ty.base != StanBaseType::Int
        || !decl.ty.is_scalar()
        || !decl.init.as_ref().is_some_and(is_zero)
    {
        return false;
    }
    let name = &decl.name;
    let mut found_loop = false;
    for stmt in rest {
        let w = Writes::of(name, std::slice::from_ref(stmt));
        if w.total() == 0 {
            continue;
        }
        if found_loop {
            return false;
        }
        let StanStmt::For {
            var, start, body, ..
        } = stmt
        else {
            return false;
        };
        if !is_one(start) {
            return false;
        }
        let Some(branches) = extract_partition_branches(body, var) else {
            return false;
        };
        if !branches.iter().any(|b| b.counter == name) {
            return false;
        }
        found_loop = true;
    }
    found_loop
}

fn eq_int(e: &Expr) -> Option<(&Expr, i32)> {
    let Node::Bin(BinOp::Eq, a, b) = &e.node else {
        return None;
    };
    if let Some(k) = b.const_int() {
        Some((a.as_ref(), k))
    } else if let Some(k) = a.const_int() {
        Some((b.as_ref(), k))
    } else {
        None
    }
}

/// Returns `true` when `own` is `lhs == k2` and `prior` is `lhs == k1` with `k1 != k2`,
/// so `!prior` is logically implied by `own` and can be dropped without changing semantics.
fn implied_by_disjoint_eq(prior: &Expr, own: &Expr) -> bool {
    let (Some((lhs_p, kp)), Some((lhs_o, ko))) = (eq_int(prior), eq_int(own)) else {
        return false;
    };
    lhs_p == lhs_o && kp != ko
}

impl Emitter {
    /// Recognizes and lowers a `transformed data` data-only index-partitioning loop:
    /// `for (n in 1:N) { if (P_1(n)) { N_1 += 1; J_1[N_1] = n; } else if ... }`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_data_partition_loop(
        &mut self,
        var: &str,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        if self.block != Block::TransformedData
            || !self.loops.is_empty()
            || !self.if_guards.is_empty()
        {
            return Ok(false);
        }
        let Some(branches) = extract_partition_branches(body, var) else {
            return Ok(false);
        };
        let Ok(dim) = self.scope.dims.resolve(end) else {
            return Ok(false);
        };

        // Verify every branch targets a valid `(PartitionCounterPending, Declared int[dim])`
        // pair with a 1-to-1 counter <-> array correspondence, and never reuses the same
        // partition pair across two separate top-level `if` chains (which could both fire for
        // the same `n` and duplicate indices in Stan).
        let mut counter_to_array: BTreeMap<&str, &str> = BTreeMap::new();
        let mut array_to_counter: BTreeMap<&str, &str> = BTreeMap::new();
        let mut pair_chain: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        for b in &branches {
            if !matches!(
                self.scope.names.get(b.counter),
                Some(Name::PartitionCounterPending)
            ) {
                return Ok(false);
            }
            let Some(Name::Declared { ty, depth: 0, .. }) = self.scope.names.get(b.array) else {
                return Ok(false);
            };
            if ty.scalar != Scalar::Int || ty.dims() != [dim.clone()] {
                return Ok(false);
            }
            if let Some(&prev_arr) = counter_to_array.get(b.counter)
                && prev_arr != b.array
            {
                return refuse(
                    format!("inconsistent partition counter {}", b.counter),
                    "each partition counter must pair with exactly one index array",
                )
                .map_err(|r| r.at(b.line));
            }
            if let Some(&prev_cnt) = array_to_counter.get(b.array)
                && prev_cnt != b.counter
            {
                return refuse(
                    format!("inconsistent partition index array {}", b.array),
                    "each partition index array must pair with exactly one counter",
                )
                .map_err(|r| r.at(b.line));
            }
            if let Some(&prev_chain) = pair_chain.get(&(b.counter, b.array))
                && prev_chain != b.chain_id
            {
                return refuse(
                    format!(
                        "duplicate partition target ({}, {}) across separate `if` statements",
                        b.counter, b.array
                    ),
                    "combine conditions targeting the same partition array into one `if / else if` chain or a single `||` condition so each index is added at most once",
                )
                .map_err(|r| r.at(b.line));
            }
            counter_to_array.insert(b.counter, b.array);
            array_to_counter.insert(b.array, b.counter);
            pair_chain.insert((b.counter, b.array), b.chain_id);
        }

        self.check_recurrence_loop_var(var, line)?;
        let plate = Plate {
            var: var.to_owned(),
            dim: dim.clone(),
        };
        let shadowed = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&plate)));

        let mut pair_preds: BTreeMap<(&str, &str), Expr> = BTreeMap::new();
        let translate_res: Res<()> = (|| {
            for b in &branches {
                let b_at = |r: Refusal| r.at(b.line);
                let own_expr = b
                    .cond
                    .map(|c| self.scope.condition(c, b.line))
                    .transpose()?;
                let mut prior_exprs = Vec::with_capacity(b.negated.len());
                for p in &b.negated {
                    prior_exprs.push(self.scope.condition(p, b.line)?);
                }
                for e in own_expr.iter().chain(prior_exprs.iter()) {
                    if e.depends_on_param() {
                        return refuse(
                            "parameter-dependent data partition predicate",
                            "index-partitioning predicates must depend only on `data`",
                        )
                        .map_err(b_at);
                    }
                    if !e.is_defined(Need::EveryDraw) {
                        return refuse(
                            "possibly undefined data partition predicate",
                            "index-partitioning predicates must be defined for every element",
                        )
                        .map_err(b_at);
                    }
                }
                let mut eff: Option<Expr> = None;
                for p in prior_exprs {
                    if own_expr
                        .as_ref()
                        .is_some_and(|own| implied_by_disjoint_eq(&p, own))
                    {
                        continue;
                    }
                    let neg_p = p.simplify_not();
                    eff = Some(match eff.take() {
                        Some(prev) => Expr::bin(BinOp::And, prev, neg_p).map_err(b_at)?,
                        None => neg_p,
                    });
                }
                if let Some(own) = own_expr {
                    eff = Some(match eff.take() {
                        Some(prev) => Expr::bin(BinOp::And, prev, own).map_err(b_at)?,
                        None => own,
                    });
                }
                let branch_pred = eff.ok_or_else(|| {
                    Refusal::new(
                        "unconditional data partition branch",
                        "each partition branch requires a data predicate",
                    )
                    .at(b.line)
                })?;
                let key = (b.counter, b.array);
                if let Some(existing) = pair_preds.remove(&key) {
                    let combined = Expr::bin(BinOp::Or, existing, branch_pred).map_err(b_at)?;
                    pair_preds.insert(key, combined);
                } else {
                    pair_preds.insert(key, branch_pred);
                }
            }
            Ok(())
        })();

        match shadowed {
            Some(prev) => {
                self.scope.names.insert(var.to_owned(), prev);
            }
            None => {
                self.scope.names.remove(var);
            }
        }
        translate_res?;

        for ((counter, array), pred) in pair_preds {
            self.next_partition_id += 1;
            let partition_id = self.next_partition_id;
            let partition = DataPartition {
                id: partition_id,
                dim: dim.clone(),
                plate: plate.clone(),
                pred: Box::new(pred),
            };
            self.scope
                .names
                .insert(counter.to_owned(), Name::PartitionCounter);
            self.scope.names.insert(
                array.to_owned(),
                Name::PartitionArray {
                    partition,
                    counter: counter.to_owned(),
                },
            );
        }
        Ok(true)
    }
}

// ============================================================================
// Part 2: General Lagged Residual Recurrence (`brms` `ar(p)` / `ma(q)` / `arma(p, q)`)
// ============================================================================

/// Matches `rep_matrix(0, rows, cols)` or `rep_matrix(0.0, rows, cols)`.
pub(super) fn match_zero_rep_matrix(expr: &StanExpr) -> Option<(&StanExpr, &StanExpr)> {
    let StanExpr::Call { name, args } = strip_parens(expr) else {
        return None;
    };
    if name != "rep_matrix" || args.len() != 3 || !is_zero(&args[0]) {
        return None;
    }
    Some((&args[1], &args[2]))
}

/// Evaluates an integer expression as `c_n * n + c_i * i + c_0` over loop vars `(n, i)`.
fn linear_in_two_vars(expr: &StanExpr, n_var: &str, i_var: &str) -> Option<(i64, i64, i64)> {
    match strip_parens(expr) {
        StanExpr::Ident(id) if id == n_var => Some((1, 0, 0)),
        StanExpr::Ident(id) if id == i_var => Some((0, 1, 0)),
        StanExpr::Num(crate::ast::StanNum::Int(c)) => Some((0, 0, *c)),
        StanExpr::Unary {
            op: StanUnOp::Neg,
            expr: inner,
        } => {
            let (cn, ci, c0) = linear_in_two_vars(inner, n_var, i_var)?;
            Some((cn.checked_neg()?, ci.checked_neg()?, c0.checked_neg()?))
        }
        StanExpr::Binary { op, lhs, rhs } => {
            let (ln, li, l0) = linear_in_two_vars(lhs, n_var, i_var)?;
            let (rn, ri, r0) = linear_in_two_vars(rhs, n_var, i_var)?;
            match op {
                StanBinOp::Add => Some((
                    ln.checked_add(rn)?,
                    li.checked_add(ri)?,
                    l0.checked_add(r0)?,
                )),
                StanBinOp::Sub => Some((
                    ln.checked_sub(rn)?,
                    li.checked_sub(ri)?,
                    l0.checked_sub(r0)?,
                )),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `expr` is `var + 1` or `1 + var`.
fn is_var_plus_one(expr: &StanExpr, var: &str) -> bool {
    linear_in_two_vars(expr, var, "") == Some((1, 0, 1))
}

/// Whether `decl` is `matrix[N, L] Err = rep_matrix(0, N, L);` whose only subsequent write
/// in `rest` is inside a `for (n in 1:N) { ... for (i in 1:...) { Err[... ] = ...; } ... }` loop.
pub(super) fn is_lagged_residual_matrix(decl: &StanDecl, rest: &[StanStmt]) -> bool {
    if decl.ty.base != StanBaseType::Matrix
        || !decl.ty.array_dims.is_empty()
        || decl.ty.type_dims.len() != 2
    {
        return false;
    }
    if decl
        .init
        .as_ref()
        .is_none_or(|e| match_zero_rep_matrix(e).is_none())
    {
        return false;
    }
    let name = &decl.name;
    let w = Writes::of(name, rest);
    if w.assigned != 1
        || w.accumulated != 0
        || w.index_accumulated != 0
        || has_unsupported_writes(name, rest)
    {
        return false;
    }
    rest.iter().any(|stmt| {
        let StanStmt::For { start, body, .. } = stmt else {
            return false;
        };
        if !is_one(start) {
            return false;
        }
        body.iter().any(|inner| {
            let StanStmt::For {
                start: istart,
                body: ibody,
                ..
            } = inner
            else {
                return false;
            };
            is_one(istart)
                && ibody.len() == 1
                && matches!(
                    &ibody[0],
                    StanStmt::Assign { target, indices, .. }
                        if target == name && indices.len() == 2
                )
        })
    })
}

/// Collects every slice upper-bound expression `K` from `err_mat[var, 1:K]`, plus whether
/// `err_mat` is read in any non-slice form (full row or scalar column).
fn scan_err_reads<'a>(
    expr: &'a StanExpr,
    err_mat: &str,
    time_var: &str,
    slice_ends: &mut Vec<&'a StanExpr>,
    needs_full_cols: &mut bool,
) {
    match expr {
        StanExpr::Ident(id) if id == err_mat => {
            *needs_full_cols = true;
        }
        StanExpr::Index { base, indices } => {
            if matches!(strip_parens(base), StanExpr::Ident(id) if id == err_mat) {
                match indices.as_slice() {
                    [
                        StanIndex::At(row),
                        StanIndex::Range {
                            start,
                            end: Some(end_e),
                        },
                    ] if matches!(strip_parens(row), StanExpr::Ident(id) if id == time_var)
                        && start.as_ref().is_none_or(is_one) =>
                    {
                        slice_ends.push(end_e);
                    }
                    _ => {
                        *needs_full_cols = true;
                    }
                }
                for idx in indices {
                    match idx {
                        StanIndex::At(e) => {
                            scan_err_reads(e, err_mat, time_var, slice_ends, needs_full_cols);
                        }
                        StanIndex::Range { start, end } => {
                            if let Some(s) = start {
                                scan_err_reads(s, err_mat, time_var, slice_ends, needs_full_cols);
                            }
                            if let Some(e) = end {
                                scan_err_reads(e, err_mat, time_var, slice_ends, needs_full_cols);
                            }
                        }
                        StanIndex::All => {}
                    }
                }
            } else {
                scan_err_reads(base, err_mat, time_var, slice_ends, needs_full_cols);
                for idx in indices {
                    match idx {
                        StanIndex::At(e) => {
                            scan_err_reads(e, err_mat, time_var, slice_ends, needs_full_cols);
                        }
                        StanIndex::Range { start, end } => {
                            if let Some(s) = start {
                                scan_err_reads(s, err_mat, time_var, slice_ends, needs_full_cols);
                            }
                            if let Some(e) = end {
                                scan_err_reads(e, err_mat, time_var, slice_ends, needs_full_cols);
                            }
                        }
                        StanIndex::All => {}
                    }
                }
            }
        }
        StanExpr::Num(_) | StanExpr::Ident(_) => {}
        StanExpr::Unary { expr, .. } | StanExpr::Paren(expr) | StanExpr::Transpose(expr) => {
            scan_err_reads(expr, err_mat, time_var, slice_ends, needs_full_cols);
        }
        StanExpr::Binary { lhs, rhs, .. } => {
            scan_err_reads(lhs, err_mat, time_var, slice_ends, needs_full_cols);
            scan_err_reads(rhs, err_mat, time_var, slice_ends, needs_full_cols);
        }
        StanExpr::Call { args, .. } | StanExpr::Literal { elements: args, .. } => {
            for a in args {
                scan_err_reads(a, err_mat, time_var, slice_ends, needs_full_cols);
            }
        }
        StanExpr::DistCall { value, args, .. } => {
            scan_err_reads(value, err_mat, time_var, slice_ends, needs_full_cols);
            for a in args {
                scan_err_reads(a, err_mat, time_var, slice_ends, needs_full_cols);
            }
        }
        StanExpr::Ternary {
            cond,
            then,
            otherwise,
        } => {
            scan_err_reads(cond, err_mat, time_var, slice_ends, needs_full_cols);
            scan_err_reads(then, err_mat, time_var, slice_ends, needs_full_cols);
            scan_err_reads(otherwise, err_mat, time_var, slice_ends, needs_full_cols);
        }
    }
}

fn stmts_mention_ident(stmts: &[StanStmt], name: &str) -> bool {
    stmts.iter().any(|stmt| match stmt {
        StanStmt::Decl(d) => {
            d.init
                .as_ref()
                .is_some_and(|e| expr_mentions_ident(e, name))
                || d.ty
                    .all_dims()
                    .into_iter()
                    .any(|e| expr_mentions_ident(e, name))
        }
        StanStmt::Assign {
            target,
            indices,
            value,
            ..
        }
        | StanStmt::IndexPlusEq {
            target,
            indices,
            value,
            ..
        } => {
            target == name
                || expr_mentions_ident(value, name)
                || indices.iter().any(|idx| match idx {
                    StanIndex::At(e) => expr_mentions_ident(e, name),
                    StanIndex::Range { start, end } => {
                        start.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
                            || end.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
                    }
                    StanIndex::All => false,
                })
        }
        StanStmt::Sample {
            target,
            args,
            trunc,
            ..
        } => {
            expr_mentions_ident(target, name)
                || args.iter().any(|a| expr_mentions_ident(a, name))
                || trunc.as_ref().is_some_and(|t| {
                    [&t.lower, &t.upper]
                        .into_iter()
                        .flatten()
                        .any(|e| expr_mentions_ident(e, name))
                })
        }
        StanStmt::CheckGrainsize { expr, .. }
        | StanStmt::TargetPlusEq { expr, .. }
        | StanStmt::Return { expr, .. } => expr_mentions_ident(expr, name),
        StanStmt::VarPlusEq {
            name: target, expr, ..
        } => target == name || expr_mentions_ident(expr, name),
        StanStmt::For {
            start, end, body, ..
        } => {
            expr_mentions_ident(start, name)
                || expr_mentions_ident(end, name)
                || stmts_mention_ident(body, name)
        }
        StanStmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            expr_mentions_ident(cond, name)
                || stmts_mention_ident(then_body, name)
                || stmts_mention_ident(else_body, name)
        }
        StanStmt::Unsupported { body, .. } => stmts_mention_ident(body, name),
    })
}

/// Checks whether a scalar expression is provably zero when `carry_name` is all zeros
/// (used only to simplify `select(n == 0, zeros @ ar, Err[n - 1] @ ar)` to `select(n == 0, 0.0, ...)`).
fn is_linear_zero_in_carry(expr: &Expr, carry_name: &str) -> bool {
    let mentions_carry = |e: &Expr| {
        e.any(&|n| {
            matches!(
                n,
                Node::Var {
                    name,
                    kind: VarKind::Carry { .. },
                    ..
                } if name == carry_name
            )
        })
    };
    match &expr.node {
        Node::Bin(BinOp::Add | BinOp::Sub, a, b) => {
            is_linear_zero_in_carry(a, carry_name) && is_linear_zero_in_carry(b, carry_name)
        }
        Node::Neg(a) => is_linear_zero_in_carry(a, carry_name),
        Node::MatMul { lhs, rhs, .. } => {
            let lhs_is_carry_slice = match &lhs.node {
                Node::Var {
                    name,
                    kind: VarKind::Carry { .. },
                    ..
                } => name == carry_name,
                Node::Scan { step, .. } => matches!(
                    &step.node,
                    Node::Index { base, .. }
                        if matches!(
                            &base.node,
                            Node::Var { name, kind: VarKind::Carry { .. }, .. } if name == carry_name
                        )
                ),
                _ => false,
            };
            lhs_is_carry_slice && !mentions_carry(rhs)
        }
        _ => false,
    }
}

fn parse_lagged_mu_updates<'a>(
    stmts: &'a [StanStmt],
    var: &str,
    err_vec_name: &str,
    err_mat_name: &str,
    mu_name: &mut Option<String>,
    loop_line: usize,
) -> Res<Vec<(&'a StanExpr, usize)>> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        let StanStmt::IndexPlusEq {
            target,
            indices,
            value,
            line: uline,
        } = s
        else {
            return refuse(
                "unsupported statement inside lagged residual recurrence",
                "a lagged residual loop may only contain `mu[n] += ...`, `err[n] = ...`, and `for (i in 1:J_lag[n]) Err[n + 1, i] = err[n + 1 - i];`",
            )
            .map_err(|r| r.at(loop_line));
        };
        if !matches!(
            indices.as_slice(),
            [StanIndex::At(idx)] if matches!(strip_parens(idx), StanExpr::Ident(id) if id == var)
        ) {
            return refuse(
                format!("malformed indexed update on {target} inside lagged residual loop"),
                format!("update `{target}[{var}] += ...` at the current loop index `{var}`"),
            )
            .map_err(|r| r.at(*uline));
        }
        if expr_mentions_ident(value, target) || expr_mentions_ident(value, err_vec_name) {
            return refuse(
                format!("unsupported self-reference in `{target}[{var}] += ...`"),
                format!(
                    "lagged updates to `{target}` must reference lagged residuals via `{err_mat_name}[{var}, ...]`"
                ),
            )
            .map_err(|r| r.at(*uline));
        }
        if let Some(prev) = mu_name.as_deref() {
            if prev != target {
                return refuse(
                    "multiple target vectors updated in lagged residual loop",
                    "update a single linear predictor vector `mu[n]` inside the lagged residual loop",
                )
                .map_err(|r| r.at(*uline));
            }
        } else {
            *mu_name = Some(target.clone());
        }
        out.push((value, *uline));
    }
    Ok(out)
}

struct LaggedStepTranslated {
    pre_delta: Option<Expr>,
    err_n: Expr,
    post_delta: Option<Expr>,
}

impl Emitter {
    /// Recognizes and lowers a `brms` lagged residual recurrence loop (`ar(p)` / `ma(q)` / `arma(p, q)`):
    /// ```stan
    /// for (n in 1:N) {
    ///   // optional pre-residual: mu[n] += Err[n, 1:Kma] * ma;
    ///   err[n] = Y[n] - mu[n];
    ///   for (i in 1:J_lag[n]) {
    ///     Err[n + 1, i] = err[n + 1 - i];
    ///   }
    ///   // optional post-residual: mu[n] += Err[n, 1:Kar] * ar;
    /// }
    /// ```
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_lagged_residual_loop(
        &mut self,
        var: &str,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
        rest: &[StanStmt],
    ) -> Res<bool> {
        if !self.loops.is_empty() || body.is_empty() {
            return Ok(false);
        }
        // Locate the inner lag-shift `for` loop targeting a `Name::LaggedErrInit` matrix.
        let mut inner_loop_pos: Option<(usize, &str)> = None;
        for (idx, stmt) in body.iter().enumerate() {
            if let StanStmt::For { body: ibody, .. } = stmt
                && let [StanStmt::Assign { target, .. }] = ibody.as_slice()
                && matches!(
                    self.scope.names.get(target),
                    Some(Name::LaggedErrInit { .. })
                )
            {
                if inner_loop_pos.is_some() {
                    return refuse(
                        "multiple lagged residual update loops",
                        "expected a single inner lag-shift loop updating the residual matrix",
                    )
                    .map_err(|r| r.at(line));
                }
                inner_loop_pos = Some((idx, target.as_str()));
            }
        }
        let Some((lag_pos, err_mat_name)) = inner_loop_pos else {
            return Ok(false);
        };

        let at = |r: Refusal| r.at(line);
        let err_mat_name = err_mat_name.to_owned();
        let Some(Name::LaggedErrInit {
            ty: err_mat_ty,
            decl: err_mat_decl,
            rows_dim,
            cols_dim,
            ..
        }) = self.scope.names.get(&err_mat_name).cloned()
        else {
            return Ok(false);
        };

        let n_dim = self.scope.dims.resolve(end).map_err(at)?;
        if n_dim != rows_dim {
            return refuse(
                format!("mismatched loop dimension for lagged residual matrix {err_mat_name}"),
                format!("loop must run over `1:{rows_dim}` matching `{err_mat_name}` rows"),
            )
            .map_err(at);
        }

        // Validate inner lag-shift loop strictly.
        let StanStmt::For {
            var: inner_var,
            start: inner_start,
            end: j_lag_stan,
            body: inner_body,
            line: inner_line,
        } = &body[lag_pos]
        else {
            unreachable!("matched above");
        };
        if !is_one(inner_start) {
            return refuse(
                "lagged residual inner loop starting != 1",
                "inner lag shift must run `for (i in 1:J_lag[n])`",
            )
            .map_err(|r| r.at(*inner_line));
        }
        if inner_var == var {
            return refuse(
                format!("shadowed loop variable {inner_var}"),
                "use distinct loop variable names for outer and inner lag loops",
            )
            .map_err(|r| r.at(*inner_line));
        }
        let [
            StanStmt::Assign {
                indices: err_mat_indices,
                value: lag_rhs,
                line: lag_assign_line,
                ..
            },
        ] = inner_body.as_slice()
        else {
            return refuse(
                format!("malformed lagged residual update for {err_mat_name}"),
                "inner lag loop must contain only `Err[n + 1, i] = err[n + 1 - i];`",
            )
            .map_err(|r| r.at(*inner_line));
        };
        let [StanIndex::At(row_idx), StanIndex::At(col_idx)] = err_mat_indices.as_slice() else {
            return refuse(
                format!("malformed lagged residual indexing on {err_mat_name}"),
                "expected `Err[n + 1, i] = err[n + 1 - i];`",
            )
            .map_err(|r| r.at(*lag_assign_line));
        };
        if !is_var_plus_one(row_idx, var)
            || !matches!(strip_parens(col_idx), StanExpr::Ident(id) if id == inner_var)
        {
            return refuse(
                format!("malformed lagged residual target `{err_mat_name}[...]`"),
                format!("expected `{err_mat_name}[{var} + 1, {inner_var}] = err[{var} + 1 - {inner_var}];`"),
            )
            .map_err(|r| r.at(*lag_assign_line));
        }
        let StanExpr::Index {
            base: rhs_base,
            indices: rhs_indices,
        } = strip_parens(lag_rhs)
        else {
            return refuse(
                format!("malformed lagged residual shift into {err_mat_name}"),
                format!("expected `{err_mat_name}[{var} + 1, {inner_var}] = err[{var} + 1 - {inner_var}];`"),
            )
            .map_err(|r| r.at(*lag_assign_line));
        };
        let StanExpr::Ident(err_vec_name) = strip_parens(rhs_base) else {
            return refuse(
                format!("malformed lagged residual shift into {err_mat_name}"),
                "the lag shift must copy from the 1D residual vector `err[n + 1 - i]`",
            )
            .map_err(|r| r.at(*lag_assign_line));
        };
        let [StanIndex::At(lag_idx)] = rhs_indices.as_slice() else {
            return refuse(
                format!("malformed lagged residual index on {err_vec_name}"),
                format!("expected `{err_vec_name}[{var} + 1 - {inner_var}]`"),
            )
            .map_err(|r| r.at(*lag_assign_line));
        };
        if linear_in_two_vars(lag_idx, var, inner_var) != Some((1, -1, 1)) {
            return refuse(
                format!("non-causal or malformed lag index on {err_vec_name}"),
                format!(
                    "lag shift must read `{err_vec_name}[{var} + 1 - {inner_var}]` (causal past residuals only)"
                ),
            )
            .map_err(|r| r.at(*lag_assign_line));
        }

        // Verify `err_vec_name` is an uninitialized 1D vector over `n_dim`.
        let Some(Name::Declared {
            ty: err_vec_ty,
            depth: 0,
            decl: err_vec_decl,
        }) = self.scope.names.get(err_vec_name).cloned()
        else {
            return refuse(
                format!("undeclared or reassigned residual vector {err_vec_name}"),
                "declare `vector[N] err;` without an initializer before the lag recurrence loop",
            )
            .map_err(|r| r.at(*lag_assign_line));
        };
        if err_vec_ty.dims() != [n_dim.clone()] {
            return refuse(
                format!("mismatched residual vector dimension for {err_vec_name}"),
                format!("`{err_vec_name}` must have length `{n_dim}`"),
            )
            .map_err(|r| r.at(*lag_assign_line));
        }

        // Parse statements before `lag_pos` as: zero or more `mu[n] += ...;`, followed by `err[n] = ...;`.
        let before = &body[..lag_pos];
        let Some((err_stmt, pre_stmts)) = before.split_last() else {
            return refuse(
                format!("missing residual assignment for {err_vec_name}"),
                format!(
                    "assign `{err_vec_name}[{var}] = ...;` immediately before the lag-shift loop"
                ),
            )
            .map_err(at);
        };
        let StanStmt::Assign {
            target: err_assign_target,
            indices: err_assign_indices,
            value: err_rhs_stan,
            line: err_assign_line,
        } = err_stmt
        else {
            return refuse(
                format!("missing residual assignment for {err_vec_name}"),
                format!(
                    "assign `{err_vec_name}[{var}] = ...;` immediately before the lag-shift loop"
                ),
            )
            .map_err(at);
        };
        if err_assign_target != err_vec_name
            || !matches!(
                err_assign_indices.as_slice(),
                [StanIndex::At(idx)] if matches!(strip_parens(idx), StanExpr::Ident(id) if id == var)
            )
        {
            return refuse(
                format!("malformed residual assignment for {err_vec_name}"),
                format!("assign `{err_vec_name}[{var}] = ...;` at the current loop index `{var}`"),
            )
            .map_err(|r| r.at(*err_assign_line));
        }
        if expr_mentions_ident(err_rhs_stan, err_vec_name) {
            return refuse(
                format!("self-referential residual expression for {err_vec_name}"),
                format!(
                    "`{err_vec_name}[{var}]` cannot read `{err_vec_name}` directly; read lagged residuals via `{err_mat_name}[{var}, ...]`"
                ),
            )
            .map_err(|r| r.at(*err_assign_line));
        }

        // Parse `pre_stmts` and `post_stmts` (all must be `mu[var] += expr;` on one initialized 1D local).
        let post_stmts = &body[lag_pos + 1..];
        let mut mu_name: Option<String> = None;
        let pre_updates = parse_lagged_mu_updates(
            pre_stmts,
            var,
            err_vec_name,
            &err_mat_name,
            &mut mu_name,
            line,
        )?;
        let post_updates = parse_lagged_mu_updates(
            post_stmts,
            var,
            err_vec_name,
            &err_mat_name,
            &mut mu_name,
            line,
        )?;

        let mu_info = if let Some(ref name) = mu_name {
            let Some(Name::Value(prev_val)) = self.scope.names.get(name).cloned() else {
                return refuse(
                    format!("uninitialized predictor {name} in lagged residual loop"),
                    "initialize `mu` before the lagged residual loop",
                )
                .map_err(at);
            };
            let Some(meta) = self.locals_meta.get(name).cloned() else {
                return refuse(
                    format!("immutable predictor {name} in lagged residual loop"),
                    "declare `mu` as a local vector in the same block before updating it",
                )
                .map_err(at);
            };
            if meta.depth != 0 || meta.ty.dims() != [n_dim.clone()] {
                return refuse(
                    format!("mismatched shape for predictor {name}"),
                    format!("`{name}` must be a 1D vector of length `{n_dim}`"),
                )
                .map_err(at);
            }
            Some((name.clone(), prev_val, meta))
        } else {
            None
        };

        // Determine whether `max_lag` (`cols_dim`) can be elided cleanly in favor of a single
        // lag dimension (e.g. `Kar` for pure `ar(p)`, `Kma` for pure `ma(q)`).
        let mut slice_ends = Vec::new();
        let mut needs_full_cols = stmts_mention_ident(rest, &err_mat_name);
        for &(e, _) in pre_updates.iter().chain(&post_updates) {
            scan_err_reads(e, &err_mat_name, var, &mut slice_ends, &mut needs_full_cols);
        }
        scan_err_reads(
            err_rhs_stan,
            &err_mat_name,
            var,
            &mut slice_ends,
            &mut needs_full_cols,
        );
        let mut resolved_slice_dims = BTreeSet::new();
        for end_e in &slice_ends {
            let d = self.scope.dims.resolve(end_e).map_err(at)?;
            resolved_slice_dims.insert(d);
        }
        let carry_dim = if !needs_full_cols && resolved_slice_dims.len() == 1 {
            let single = resolved_slice_dims.iter().next().expect("len == 1").clone();
            if let Some((true, lhs, rhs)) = self.scope.dims.extrema_forms(&cols_dim)
                && let Some(single_form) = self.scope.dims.dim_form(&single)
                && (lhs == single_form || rhs == single_form)
            {
                single
            } else {
                cols_dim.clone()
            }
        } else {
            cols_dim.clone()
        };

        self.check_recurrence_loop_var(var, line)?;
        let n_plate = Plate {
            var: var.to_owned(),
            dim: n_dim.clone(),
        };
        let shadowed_n = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&n_plate)));

        // Translate `J_lag[n]` and verify it is a parameter-free, defined scalar integer.
        let j_lag_res: Res<Expr> = (|| {
            let j = self.scope.expr(j_lag_stan, *inner_line)?;
            if !j.ty.is_scalar() || j.ty.scalar != Scalar::Int || j.depends_on_param() {
                return refuse(
                    "invalid lag count expression in lagged residual loop",
                    "the inner lag bound `J_lag[n]` must be a parameter-free scalar integer expression",
                )
                .map_err(|r| r.at(*inner_line));
            }
            if !j.is_defined(Need::EveryDraw) {
                return refuse(
                    "possibly undefined lag count expression",
                    "the inner lag bound `J_lag[n]` must be defined for every element",
                )
                .map_err(|r| r.at(*inner_line));
            }
            Ok(j)
        })();
        let j_lag_n = match j_lag_res {
            Ok(j) => j,
            Err(e) => {
                self.restore_names(vec![(var.to_owned(), shadowed_n)]);
                return Err(e);
            }
        };

        // Build `max_lag_val` for runtime data validation without forcing `cols_dim` into
        // `self.facts.dims` when `carry_dim != cols_dim`.
        let max_lag_val = match self.scope.dims.extrema_forms(&cols_dim) {
            Some((is_max, lhs, rhs)) if carry_dim != cols_dim => {
                let l = self.linear_form_expr(&lhs)?;
                let r = self.linear_form_expr(&rhs)?;
                let cmp = if is_max { BinOp::Ge } else { BinOp::Le };
                let cond = Expr::bin(cmp, l.clone(), r.clone()).map_err(at)?;
                Expr::map("select", vec![cond, l, r]).map_err(at)?
            }
            _ => Expr::dim_size(cols_dim.clone()),
        };

        // Emit zero-parameter plated runtime guard validating `J_lag[n]`:
        // 0 <= J_lag[n] <= max_lag, J_lag[1] <= 1, J_lag[n] <= J_lag[n-1] + 1, and J_lag[N] == 0.
        let guard_res: Res<()> = (|| {
            let guard_plate_var = self.fresh_ssa_name(var, 0);
            let guard_plate = Plate {
                var: guard_plate_var,
                dim: n_dim.clone(),
            };
            let j_curr = j_lag_n
                .clone()
                .replace_plates(&[(n_plate.clone(), Expr::plate(&guard_plate))])
                .map_err(at)?;
            let prev_idx =
                Expr::bin(BinOp::Sub, Expr::plate(&guard_plate), Expr::int(1)).map_err(at)?;
            let j_prev = j_lag_n
                .clone()
                .replace_plates(&[(n_plate.clone(), prev_idx)])
                .map_err(at)?;
            let ge_zero = Expr::bin(BinOp::Ge, j_curr.clone(), Expr::int(0)).map_err(at)?;
            let le_max = Expr::bin(BinOp::Le, j_curr.clone(), max_lag_val.clone()).map_err(at)?;
            let is_first =
                Expr::bin(BinOp::Eq, Expr::plate(&guard_plate), Expr::int(1)).map_err(at)?;
            let first_ok_int = Expr::map(
                "select",
                vec![
                    Expr::bin(BinOp::Le, j_curr.clone(), Expr::int(1)).map_err(at)?,
                    Expr::int(1),
                    Expr::int(0),
                ],
            )
            .map_err(at)?;
            let step_ok_int = Expr::map(
                "select",
                vec![
                    Expr::bin(
                        BinOp::Le,
                        j_curr.clone(),
                        Expr::bin(BinOp::Add, j_prev, Expr::int(1)).map_err(at)?,
                    )
                    .map_err(at)?,
                    Expr::int(1),
                    Expr::int(0),
                ],
            )
            .map_err(at)?;
            let markov_int =
                Expr::map("select", vec![is_first, first_ok_int, step_ok_int]).map_err(at)?;
            let markov_ok = Expr::bin(BinOp::Eq, markov_int, Expr::int(1)).map_err(at)?;
            let is_last = Expr::bin(
                BinOp::Eq,
                Expr::plate(&guard_plate),
                Expr::dim_size(n_dim.clone()),
            )
            .map_err(at)?;
            let last_zero_int = Expr::map(
                "select",
                vec![
                    Expr::bin(BinOp::Eq, j_curr, Expr::int(0)).map_err(at)?,
                    Expr::int(1),
                    Expr::int(0),
                ],
            )
            .map_err(at)?;
            let last_int =
                Expr::map("select", vec![is_last, last_zero_int, Expr::int(1)]).map_err(at)?;
            let last_ok = Expr::bin(BinOp::Eq, last_int, Expr::int(1)).map_err(at)?;

            let mut valid = Expr::bin(BinOp::And, ge_zero, le_max).map_err(at)?;
            valid = Expr::bin(BinOp::And, valid, markov_ok).map_err(at)?;
            valid = Expr::bin(BinOp::And, valid, last_ok).map_err(at)?;

            let ind =
                Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)]).map_err(at)?;
            let checked = if let Some(active) = self.active_guard().map_err(at)? {
                Expr::map("select", vec![active, ind, Expr::real(1.0)]).map_err(at)?
            } else {
                ind
            };
            let pot = Expr::map1("log", checked);
            self.facts.check(&pot).map_err(at)?;
            let frame = self.new_frame(guard_plate);
            self.leaves
                .push(self.leaf(vec![frame], LeafKind::Potential(pot), *inner_line));

            // Also verify every slice dim `k_dim` fits within `carry_dim` when distinct.
            for k_dim in &resolved_slice_dims {
                if k_dim != &carry_dim {
                    let k_le = Expr::bin(
                        BinOp::Le,
                        Expr::dim_size(k_dim.clone()),
                        Expr::dim_size(carry_dim.clone()),
                    )
                    .map_err(at)?;
                    let k_ind = Expr::map("select", vec![k_le, Expr::real(1.0), Expr::real(0.0)])
                        .map_err(at)?;
                    let k_checked = if let Some(active) = self.active_guard().map_err(at)? {
                        Expr::map("select", vec![active, k_ind, Expr::real(1.0)]).map_err(at)?
                    } else {
                        k_ind
                    };
                    let k_pot = Expr::map1("log", k_checked);
                    self.facts.check(&k_pot).map_err(at)?;
                    self.leaves
                        .push(self.leaf(Vec::new(), LeafKind::Potential(k_pot), line));
                }
            }
            Ok(())
        })();
        if let Err(e) = guard_res {
            self.restore_names(vec![(var.to_owned(), shadowed_n)]);
            return Err(e);
        }

        // Translate step expressions using a 2-pass `carry_param` check (`false` then `true`).
        let carry_name = self.fresh_carry_name(&err_mat_name);
        let carry_ty = Ty::vector(carry_dim.clone());
        let mu_base_n = match &mu_info {
            Some((_, prev_val, _)) => {
                let base = match &prev_val.node {
                    Node::Local { def, .. } => (**def).clone(),
                    _ => prev_val.clone(),
                };
                Some(base.at(0, Expr::plate(&n_plate)).map_err(at)?)
            }
            None => None,
        };

        let translate_step = |this: &mut Self, carry_param: bool| -> Res<LaggedStepTranslated> {
            let carry_expr = Expr::new(
                Node::Var {
                    name: carry_name.clone(),
                    kind: VarKind::Carry { param: carry_param },
                    range: Range::ALL,
                },
                carry_ty.clone(),
            );
            this.scope.lagged_err_carry = Some(LaggedErrCarry {
                var: err_mat_name.clone(),
                time_var: var.to_owned(),
                carry_expr,
                carry_dim: carry_dim.clone(),
            });
            let res: Res<LaggedStepTranslated> = (|| {
                let mut pre_delta: Option<Expr> = None;
                for &(expr, uline) in &pre_updates {
                    let uat = |r: Refusal| r.at(uline);
                    let raw = this.scope.expr(expr, uline)?;
                    let val = assign(&Ty::scalar(Scalar::Real), raw)
                        .map_err(uat)?
                        .lift_comps()
                        .map_err(uat)?;
                    pre_delta = Some(match pre_delta {
                        Some(acc) => Expr::bin(BinOp::Add, acc, val).map_err(uat)?,
                        None => val,
                    });
                }
                let mu_pre_n = match (&mu_base_n, &pre_delta) {
                    (Some(base), Some(delta)) => {
                        Some(Expr::bin(BinOp::Add, base.clone(), delta.clone()).map_err(at)?)
                    }
                    (Some(base), None) => Some(base.clone()),
                    (None, _) => None,
                };
                if let (Some((name, _, _)), Some(mu_pre)) = (&mu_info, mu_pre_n) {
                    this.scope.lagged_step_elem = Some((name.clone(), var.to_owned(), mu_pre));
                }
                let err_raw = this.scope.expr(err_rhs_stan, *err_assign_line);
                this.scope.lagged_step_elem = None;
                let eat = |r: Refusal| r.at(*err_assign_line);
                let err_n = assign(&Ty::scalar(Scalar::Real), err_raw?)
                    .map_err(eat)?
                    .lift_comps()
                    .map_err(eat)?;

                let mut post_delta: Option<Expr> = None;
                for &(expr, uline) in &post_updates {
                    let uat = |r: Refusal| r.at(uline);
                    let raw = this.scope.expr(expr, uline)?;
                    let val = assign(&Ty::scalar(Scalar::Real), raw)
                        .map_err(uat)?
                        .lift_comps()
                        .map_err(uat)?;
                    post_delta = Some(match post_delta {
                        Some(acc) => Expr::bin(BinOp::Add, acc, val).map_err(uat)?,
                        None => val,
                    });
                }
                Ok(LaggedStepTranslated {
                    pre_delta,
                    err_n,
                    post_delta,
                })
            })();
            this.scope.lagged_err_carry = None;
            this.scope.lagged_step_elem = None;
            res
        };

        let translated = translate_step(self, false).and_then(|st| {
            let param_dep = st.err_n.depends_on_param()
                || st.pre_delta.as_ref().is_some_and(Expr::depends_on_param)
                || st.post_delta.as_ref().is_some_and(Expr::depends_on_param);
            if param_dep {
                translate_step(self, true)
            } else {
                Ok(st)
            }
        });
        self.restore_names(vec![(var.to_owned(), shadowed_n)]);
        let LaggedStepTranslated {
            pre_delta,
            err_n,
            post_delta,
        } = translated?;

        if !err_n.is_defined(Need::EveryDraw)
            || pre_delta
                .as_ref()
                .is_some_and(|e| !e.is_defined(Need::EveryDraw))
            || post_delta
                .as_ref()
                .is_some_and(|e| !e.is_defined(Need::EveryDraw))
        {
            return refuse(
                format!("lagged residual recurrence {err_mat_name} that may be undefined"),
                "all residual and lagged update expressions must be defined for every draw",
            )
            .map_err(at);
        }

        // Build `Err_scan`: `scan_all n in N init zeros(carry_dim) with |prev_Err| { scan_all k in carry_dim ... }`.
        let k_var = self.fresh_ssa_name(inner_var, 0);
        let k_plate = Plate {
            var: k_var,
            dim: carry_dim.clone(),
        };
        let k_carry = self.fresh_ssa_name("s_lag", 0);
        let carry_ref = Expr::new(
            Node::Var {
                name: carry_name.clone(),
                kind: VarKind::Carry {
                    param: err_n.depends_on_param(),
                },
                range: Range::ALL,
            },
            carry_ty.clone(),
        );
        let is_k_first = Expr::bin(BinOp::Eq, Expr::plate(&k_plate), Expr::int(1)).map_err(at)?;
        let prev_k = Expr::bin(BinOp::Sub, Expr::plate(&k_plate), Expr::int(1)).map_err(at)?;
        let prev_slot = carry_ref.at(0, prev_k).map_err(at)?;
        let shifted =
            Expr::map("select", vec![is_k_first, err_n.clone(), prev_slot]).map_err(at)?;
        let active_lag = Expr::bin(BinOp::Le, Expr::plate(&k_plate), j_lag_n).map_err(at)?;
        let next_slot =
            Expr::map("select", vec![active_lag, shifted, Expr::real(0.0)]).map_err(at)?;
        let inner_scan = Expr::new(
            Node::Scan {
                plate: k_plate,
                init: Box::new(Expr::real(0.0)),
                carry: k_carry,
                step: Box::new(next_slot),
                select_init: false,
            },
            carry_ty.clone(),
        );
        let zero_carry = Expr::fill(Expr::real(0.0), carry_ty);
        let outer_scan = Expr::new(
            Node::Scan {
                plate: n_plate.clone(),
                init: Box::new(zero_carry.clone()),
                carry: carry_name.clone(),
                step: Box::new(inner_scan),
                select_init: false,
            },
            Ty::matrix(n_dim.clone(), carry_dim.clone()),
        );
        let scan_name = self.fresh_ssa_name(&format!("{err_mat_name}_scan"), 0);
        let scan_var = self
            .top_level_binding(&scan_name, outer_scan, Range::ALL, line)
            .map_err(at)?;

        // Helper: materialize `expr(c_n)` over `n in N`, where `c_0 = zeros(carry_dim)` and
        // `c_n = scan_var[n - 1]` for `n >= 1`.
        let prev_n_idx = Expr::bin(BinOp::Sub, Expr::plate(&n_plate), Expr::int(1)).map_err(at)?;
        let scan_prev = scan_var.clone().at(0, prev_n_idx).map_err(at)?;
        let is_first_step =
            Expr::bin(BinOp::Eq, Expr::plate(&n_plate), Expr::int(1)).map_err(at)?;

        let eval_over_n = |expr: Expr| -> Res<Expr> {
            let at_zero = if is_linear_zero_in_carry(&expr, &carry_name) {
                Expr::real(0.0)
            } else {
                replace_carry_with_expr(expr.clone(), &carry_name, &zero_carry).map_err(at)?
            };
            let at_prev = replace_carry_with_expr(expr, &carry_name, &scan_prev).map_err(at)?;
            Expr::map("select", vec![is_first_step.clone(), at_zero, at_prev]).map_err(at)
        };

        // Update `mu` (via SSA) if pre/post updates modified it.
        if let Some((name, _, meta)) = mu_info
            && let Some(base_n) = mu_base_n
        {
            let combined_delta = match (pre_delta, post_delta) {
                (Some(a), Some(b)) => Some(Expr::bin(BinOp::Add, a, b).map_err(at)?),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            if let Some(delta) = combined_delta {
                let delta_n = eval_over_n(delta)?;
                let mu_n = Expr::bin(BinOp::Add, base_n, delta_n).map_err(at)?;
                let mut fresh = self.new_frame(n_plate.clone());
                let _ = write!(fresh.plate.var, "#{}", fresh.id);
                let renamed = mu_n
                    .replace_plates(&[(n_plate.clone(), Expr::plate(&fresh.plate))])
                    .map_err(at)?;
                let mu_comp = Expr::new(
                    Node::Comp {
                        vars: vec![fresh.plate],
                        body: Box::new(renamed),
                    },
                    meta.ty.clone(),
                );
                let range = self.enforced_range(&meta.decl, &mu_comp)?;
                self.partial.retain(|(n, _)| n != &name);
                let next_ver = meta.version + 1;
                if let Some(m) = self.locals_meta.get_mut(&name) {
                    m.version = next_ver;
                }
                let ssa_name = self.fresh_ssa_name(&name, next_ver);
                self.bind_as(&name, &ssa_name, mu_comp, range, line);
            }
        }

        // Bind `err` (unused bindings are dropped automatically by `drop_unused_bindings`).
        {
            let err_n_final = eval_over_n(err_n)?;
            let mut fresh = self.new_frame(n_plate.clone());
            let _ = write!(fresh.plate.var, "#{}", fresh.id);
            let renamed = err_n_final
                .replace_plates(&[(n_plate.clone(), Expr::plate(&fresh.plate))])
                .map_err(at)?;
            let err_comp = Expr::new(
                Node::Comp {
                    vars: vec![fresh.plate],
                    body: Box::new(renamed),
                },
                err_vec_ty,
            );
            let range = self.enforced_range(&err_vec_decl, &err_comp)?;
            self.bind(err_vec_name, err_comp, range, *err_assign_line);
        }

        // Bind `Err` if full columns match `cols_dim`; otherwise refuse any unexpected later read.
        if carry_dim == cols_dim {
            let mut fresh = self.new_frame(n_plate.clone());
            let _ = write!(fresh.plate.var, "#{}", fresh.id);
            let k_out = Plate {
                var: self.fresh_ssa_name("lag", 0),
                dim: carry_dim,
            };
            let prev_elem = scan_prev.at(0, Expr::plate(&k_out)).map_err(at)?;
            let elem =
                Expr::map("select", vec![is_first_step, Expr::real(0.0), prev_elem]).map_err(at)?;
            let renamed = elem
                .replace_plates(&[(n_plate, Expr::plate(&fresh.plate))])
                .map_err(at)?;
            let err_mat_comp = Expr::new(
                Node::Comp {
                    vars: vec![fresh.plate, k_out],
                    body: Box::new(renamed),
                },
                err_mat_ty,
            );
            let range = self.enforced_range(&err_mat_decl, &err_mat_comp)?;
            self.bind(&err_mat_name, err_mat_comp, range, line);
        } else {
            self.scope.names.insert(
                err_mat_name.clone(),
                Name::Refused(
                    Refusal::new(
                        format!("reading lagged residual matrix {err_mat_name} after loop"),
                        "read the updated linear predictor `mu` after the lagged residual loop",
                    )
                    .at(line),
                ),
            );
        }

        Ok(true)
    }
}
