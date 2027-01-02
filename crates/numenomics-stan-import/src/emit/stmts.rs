use super::syntax::{
    check_index_plus_eq_loop_reads, check_loop_indexed_writes, for_each_decl, is_one, is_two,
    literal_int_index, redeclared,
};
use super::{Block, Emitter, Factor, LeafKind, Res, Role, check_name};
use crate::ast::{StanExpr, StanStmt};
use crate::expr::{BinOp, Expr, Plate};
use crate::refusal::{Refusal, refuse};
use crate::translate::{Name, assign};
use std::collections::{BTreeMap, BTreeSet};

impl Emitter {
    // ---- Statements -------------------------------------------------------

    pub(super) fn statements(&mut self, stmts: &[StanStmt]) -> Res<()> {
        for (index, stmt) in stmts.iter().enumerate() {
            self.statement(stmt, &stmts[index + 1..])?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn statement(&mut self, stmt: &StanStmt, rest: &[StanStmt]) -> Res<()> {
        match stmt {
            StanStmt::Decl(decl) => self.declaration(decl, rest),
            StanStmt::Assign {
                target,
                indices,
                value,
                line,
            } => self.assignment(target, indices, value, *line, rest),
            StanStmt::VarPlusEq { name, expr, line } => {
                match self.scope.names.get(name).cloned() {
                    Some(Name::Accumulator) => {
                        let terms = self.target_terms(expr, *line)?;
                        let accumulator = self.accumulated.entry(name.clone()).or_default();
                        accumulator.terms.extend(terms);
                        accumulator.line = *line;
                        Ok(())
                    }
                    // The declaration already refused it as reassigned.
                    Some(Name::Refused(_)) => Ok(()),
                    Some(Name::Value(prev))
                        if let Some(meta) = self.locals_meta.get(name).cloned()
                            && meta.depth == self.loops.len() =>
                    {
                        let res = self
                            .scope
                            .expr(expr, *line)
                            .and_then(|rhs| Expr::bin(BinOp::Add, prev, rhs).map_err(|r| r.at(*line)))
                            .and_then(|v| assign(&meta.ty, v).map_err(|r| r.at(*line)))
                            .and_then(|v| {
                                let range = self.check_or_defer_constraint(&meta.decl, &v)?;
                                Ok((v, range))
                            });
                        match res {
                            Ok((val, range)) => {
                                self.partial.retain(|(n, _)| n != name);
                                let next_ver = meta.version + 1;
                                if let Some(m) = self.locals_meta.get_mut(name) {
                                    m.version = next_ver;
                                }
                                let ssa_name = self.fresh_ssa_name(name, next_ver);
                                self.bind_as(name, &ssa_name, val, range, *line);
                                Ok(())
                            }
                            Err(err) => self.refuse_name(name, err),
                        }
                    }
                    _ => refuse(
                        format!("{name} +="),
                        "only `target +=`, `lprior +=` density accumulators, and initialized local `+=` updates are supported",
                    )
                    .map_err(|r| r.at(*line)),
                }
            }
            StanStmt::IndexPlusEq {
                target,
                indices,
                value,
                line,
            } => self.index_plus_eq(target, indices, value, *line, rest),
            StanStmt::Sample {
                target,
                dist,
                args,
                trunc,
                line,
            } => {
                self.require_model_block("sampling statement", *line)?;
                let leaves = self.factor(Factor {
                    target,
                    dist,
                    args,
                    line: *line,
                    role: Role::Sample(trunc.as_ref()),
                })?;
                self.leaves.extend(leaves);
                Ok(())
            }
            StanStmt::CheckGrainsize { expr, line } => {
                let at = |r: Refusal| r.at(*line);
                let grain = self.scope.expr(expr, *line)?;
                let valid = Expr::bin(BinOp::Gt, grain, Expr::int(0)).map_err(at)?;
                let indicator = Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)])
                    .map_err(at)?;
                // Guard the input to log, including for eager select backends.
                let checked = if let Some(active) = self.active_guard().map_err(at)? {
                    Expr::map("select", vec![active, indicator, Expr::real(1.0)]).map_err(at)?
                } else {
                    indicator
                };
                let pot = Expr::map1("log", checked);
                self.facts.check(&pot).map_err(at)?;
                let leaf = self.leaf(Vec::new(), LeafKind::Potential(pot), *line);
                self.leaves.push(leaf);
                self.warnings.push(format!("Line {line}: lowered additive reduce_sum over contiguous normal GLM rows to a single observation plate."));
                Ok(())
            }
            StanStmt::TargetPlusEq { expr, line } => {
                self.require_model_block("target +=", *line)?;
                let leaves = self.target_terms(expr, *line)?;
                self.leaves.extend(leaves);
                Ok(())
            }
            StanStmt::For {
                var,
                start,
                end,
                body,
                line,
            } => self.for_loop(var, start, end, body, *line, rest),
            StanStmt::If {
                cond,
                then_body,
                else_body,
                line,
            } => self.if_stmt(cond, then_body, else_body, *line),
            StanStmt::Return { line, .. } => {
                refuse("return", "`return` is only valid inside `functions {}`")
                    .map_err(|r| r.at(*line))
            }
            StanStmt::Unsupported {
                construct,
                hint,
                line,
                ..
            } => refuse(*construct, *hint).map_err(|r| r.at(*line)),
        }
    }

    pub(super) fn active_guard(&self) -> Result<Option<Expr>, Refusal> {
        let mut iter = self.if_guards.iter().cloned();
        let Some(first) = iter.next() else {
            return Ok(None);
        };
        let combined = iter.try_fold(first, |acc, g| Expr::bin(BinOp::And, acc, g))?;
        Ok(Some(combined))
    }

    #[allow(clippy::too_many_lines)]
    fn if_stmt(
        &mut self,
        cond: &StanExpr,
        then_body: &[StanStmt],
        else_body: &[StanStmt],
        line: usize,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        let cond_expr = self.scope.condition(cond, line)?;
        if cond_expr.depends_on_param() || cond_expr.has_plate() {
            return refuse(
                "if",
                "split the data by case (for censoring: `target += d_lccdf(y_cens | ...)` over the censored rows), use `cond ? a : b` for values, or use `select(cond, a, b)` and `| weight(...)` in `.num`",
            )
            .map_err(at);
        }
        self.facts.check(&cond_expr).map_err(at)?;

        // Compile-time constant `if (1)` / `if (0)`: execute only the taken branch.
        if let Some(const_val) = cond_expr.const_bool() {
            let taken = if const_val { then_body } else { else_body };
            let mut branch_locals = BTreeSet::new();
            for stmt in taken {
                if let StanStmt::Decl(d) = stmt {
                    branch_locals.insert(d.name.clone());
                }
            }
            let res = self.statements(taken);
            let branch_tp_res = if res.is_ok() {
                self.enforce_tp_constraints_for(&branch_locals)
            } else {
                Ok(())
            };
            for local in &branch_locals {
                self.scope.names.remove(local);
                self.locals_meta.remove(local);
            }
            let (left, kept) = std::mem::take(&mut self.partial)
                .into_iter()
                .partition(|(name, _)| branch_locals.contains(name));
            self.partial = kept;
            res?;
            branch_tp_res?;
            left.iter().try_for_each(|p| self.check_read(p))?;
            return Ok(());
        }

        let names_before = self.scope.names.clone();
        let meta_before = self.locals_meta.clone();

        let run_branch = |this: &mut Self,
                          guard: Expr,
                          body: &[StanStmt]|
         -> Res<(BTreeMap<String, Expr>, BTreeSet<String>)> {
            let mut branch_locals = BTreeSet::new();
            for stmt in body {
                if let StanStmt::Decl(d) = stmt {
                    branch_locals.insert(d.name.clone());
                }
            }
            this.if_guards.push(guard);
            let res = this.statements(body);
            this.if_guards.pop();
            let mut updates = BTreeMap::new();
            let mut rng_consumed_in_branch = BTreeSet::new();
            if res.is_ok() {
                for (name, before) in &names_before {
                    if branch_locals.contains(name) {
                        continue;
                    }
                    match (before, this.scope.names.get(name)) {
                        (
                            Name::LoopElement {
                                vars: v0,
                                closed: c0,
                                elem: e0,
                                version: ver0,
                                ..
                            },
                            Some(Name::LoopElement {
                                vars: v1,
                                closed: c1,
                                elem: e1,
                                version: ver1,
                                rng_consumed,
                                ..
                            }),
                        ) => {
                            if ver1 != ver0 || e1 != e0 || v1 != v0 || c1 != c0 {
                                return refuse(
                                        format!("conditional indexed assignment to {name}"),
                                        "assign every element unconditionally in the loop, or use `cond ? a : b`",
                                    )
                                    .map_err(at);
                            }
                            if *rng_consumed {
                                rng_consumed_in_branch.insert(name.clone());
                            }
                        }
                        (_, Some(Name::LoopElement { .. }))
                        | (Name::LoopElement { .. }, Some(Name::Value(_))) => {
                            return refuse(
                                    format!("conditional indexed assignment to {name}"),
                                    "assign every element unconditionally in the loop, or use `cond ? a : b`",
                                )
                                .map_err(at);
                        }
                        (_, Some(Name::Value(after_val))) => {
                            let changed = match before {
                                Name::Value(prev_val) => prev_val != after_val,
                                Name::Declared { .. } => true,
                                _ => false,
                            };
                            if changed {
                                updates.insert(name.clone(), after_val.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            let (left, kept) = std::mem::take(&mut this.partial)
                .into_iter()
                .partition(|(name, _)| branch_locals.contains(name));
            this.partial = kept;
            res?;
            left.iter().try_for_each(|p| this.check_read(p))?;
            Ok((updates, rng_consumed_in_branch))
        };

        let (then_updates, then_rng_consumed) = run_branch(self, cond_expr.clone(), then_body)?;
        self.scope.names = names_before.clone();
        self.locals_meta = meta_before.clone();

        let (else_updates, else_rng_consumed) = if else_body.is_empty() {
            (BTreeMap::new(), BTreeSet::new())
        } else {
            let neg_cond = cond_expr.clone().simplify_not();
            let u = run_branch(self, neg_cond, else_body)?;
            self.scope.names = names_before.clone();
            self.locals_meta = meta_before;
            u
        };

        for name in then_rng_consumed.into_iter().chain(else_rng_consumed) {
            if let Some(Name::LoopElement { rng_consumed, .. }) = self.scope.names.get_mut(&name) {
                *rng_consumed = true;
            }
        }

        let updated_names: BTreeSet<String> = then_updates
            .keys()
            .chain(else_updates.keys())
            .cloned()
            .collect();
        for name in updated_names {
            let (then_v, else_v) = match (then_updates.get(&name), else_updates.get(&name)) {
                (Some(t), Some(e)) => (t.clone(), e.clone()),
                (Some(t), None) => match names_before.get(&name) {
                    Some(Name::Value(prev)) => (t.clone(), prev.clone()),
                    _ => {
                        return refuse(
                            format!("conditional initialization of {name}"),
                            "initialize the variable before the `if` or assign it in both `if` and `else` branches",
                        )
                        .map_err(at);
                    }
                },
                (None, Some(e)) => match names_before.get(&name) {
                    Some(Name::Value(prev)) => (prev.clone(), e.clone()),
                    _ => {
                        return refuse(
                            format!("conditional initialization of {name}"),
                            "initialize the variable before the `if` or assign it in both `if` and `else` branches",
                        )
                        .map_err(at);
                    }
                },
                (None, None) => unreachable!(),
            };
            let then_v = then_v.lift_comps().map_err(at)?;
            let else_v = else_v.lift_comps().map_err(at)?;
            let merged =
                Expr::map("select", vec![cond_expr.clone(), then_v, else_v]).map_err(at)?;
            let (ty, decl, next_ver) = if let Some(meta) = self.locals_meta.get(&name).cloned() {
                let v = meta.version + 1;
                if let Some(m) = self.locals_meta.get_mut(&name) {
                    m.version = v;
                }
                (meta.ty, meta.decl, Some(v))
            } else if let Some(Name::Declared { ty, decl, .. }) = names_before.get(&name) {
                (ty.clone(), decl.clone(), None)
            } else {
                continue;
            };
            let merged = assign(&ty, merged).map_err(at)?;
            let range = self.check_or_defer_constraint(&decl, &merged)?;
            if let Some(ver) = next_ver {
                let ssa_name = self.fresh_ssa_name(&name, ver);
                self.bind_as(&name, &ssa_name, merged, range, line);
            } else {
                self.bind(&name, merged, range, line);
            }
        }
        Ok(())
    }

    fn require_model_block(&self, construct: &str, line: usize) -> Res<()> {
        if self.block == Block::Model {
            return Ok(());
        }
        refuse(construct, "it is only valid in the `model` block").map_err(|r| r.at(line))
    }

    fn for_loop(
        &mut self,
        var: &str,
        start: &StanExpr,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
        rest: &[StanStmt],
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        if is_two(start)
            && self.loops.is_empty()
            && self.try_recurrence_loop(var, end, body, line)?
        {
            return Ok(());
        }
        if is_one(start) && self.loops.is_empty() {
            if self.try_outer_plate_recurrence_loop(var, end, body, line)? {
                return Ok(());
            }
            if self.try_recurrence_init_loop(var, end, body, line, rest)? {
                return Ok(());
            }
        }
        if let Some(start_val) = literal_int_index(start).filter(|&v| v >= 1)
            && self.loops.is_empty()
            && self.try_container_build_loop(var, start_val, end, body, line)?
        {
            return Ok(());
        }
        if !is_one(start) {
            return refuse(
                "for loop starting != 1",
                "only `for (i in 1:Dim)` loops over declared dimensions map directly to `.num` plates",
            )
            .map_err(at);
        }
        check_name(var).map_err(at)?;
        if self.globals.contains(var) || self.is_loop_var(var) {
            return Err(redeclared(var, line));
        }
        if self.scope.dims.is_alias(var) || self.leaves.iter().any(|l| l.defines() == Some(var)) {
            return refuse(
                format!("loop variable named like the variable {var}"),
                "`.num` has one scope for both; rename one of them",
            )
            .map_err(at);
        }
        let loop_read_errors = check_loop_indexed_writes(body, var);
        if self.block == Block::GeneratedQuantities {
            for (bad_var, err) in loop_read_errors {
                self.scope.names.insert(bad_var.clone(), Name::Refused(err));
                self.locals_meta.remove(&bad_var);
                self.scope.rng_gq_vars.remove(&bad_var);
                self.scope.rng_local_vars.remove(&bad_var);
                self.scope.rng_local_consumed.remove(&bad_var);
            }
        } else if let Some((_, err)) = loop_read_errors.into_iter().next() {
            return Err(err);
        }
        check_index_plus_eq_loop_reads(body)?;
        let plate = Plate {
            var: var.to_owned(),
            dim: self.scope.dims.resolve(end).map_err(at)?,
        };
        let shadowed = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&plate)));
        let frame = self.new_frame(plate.clone());
        self.loops.push(frame);
        let result = if self.block == Block::GeneratedQuantities {
            for (idx, stmt) in body.iter().enumerate() {
                if let Err(err) = self.statement(stmt, &body[idx + 1..]) {
                    self.taint_written_vars(stmt, &err);
                }
            }
            Ok(())
        } else {
            self.statements(body)
        };
        self.loops.pop();
        let mut locals = BTreeSet::new();
        for_each_decl(body, &mut |d| {
            locals.insert(d.name.clone());
            self.scope.names.remove(&d.name);
            self.locals_meta.remove(&d.name);
            self.scope.rng_local_vars.remove(&d.name);
            self.scope.rng_local_consumed.remove(&d.name);
        });
        let (left, kept) = std::mem::take(&mut self.partial)
            .into_iter()
            .partition(|(name, _)| locals.contains(name));
        self.partial = kept;
        let result = result
            .and_then(|()| {
                let left: Vec<(String, usize)> = left;
                left.iter().try_for_each(|p| self.check_read(p))
            })
            .and_then(|()| self.finalize_loop_elements(&plate));
        match shadowed {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        result
    }
}
