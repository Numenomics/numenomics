use super::syntax::{
    collect_lagged_targets, extract_2d_static_slot_at_var, extract_data_residual,
    has_2d_recurrence_loop_for, is_one, is_two, literal_int_index, match_2d_init_at_plate,
    match_2d_step_at_plate_and_time, matches_2d_elem_at_vars, matches_2d_whole_slice_at_var,
    redeclared, replace_carry_with_expr, strip_parens,
};
use super::{Block, Emitter, Res, check_name};
use crate::ast::{StanBinOp, StanDecl, StanExpr, StanIndex, StanStmt};
use crate::dims::LinearForm;
use crate::expr::{BinOp, Dim, Expr, Node, Plate, Ty, VarKind};
use crate::range::{Need, Range};
use crate::refusal::{Refusal, refuse};
use crate::translate::{Name, RecurrenceCarry, assign};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

impl Emitter {
    fn normalize_dim_form(&self, form: &LinearForm) -> Option<LinearForm> {
        let mut norm = form.clone();
        for _ in 0..=self.inferred_dim_eqs.len() {
            let mut changed = false;
            for (lhs, rhs) in &self.inferred_dim_eqs {
                if norm.mentions(lhs) {
                    norm = norm.substitute(lhs, rhs)?;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Some(norm)
    }

    fn infer_data_dim_constraint(
        &mut self,
        target_dim: &Dim,
        expected_len_form: &LinearForm,
        end: &StanExpr,
        shift: i64,
        line: usize,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        let Some(norm_expected) = self.normalize_dim_form(expected_len_form) else {
            return refuse(
                format!("conflicting data dimension constraint on {target_dim}"),
                "inferred dimension constraints overflowed",
            )
            .map_err(at);
        };
        if let Some(existing) = self.inferred_dim_eqs.get(target_dim) {
            let Some(norm_existing) = self.normalize_dim_form(existing) else {
                return refuse(
                    format!("conflicting data dimension constraint on {target_dim}"),
                    "inferred dimension constraints overflowed",
                )
                .map_err(at);
            };
            if norm_existing == norm_expected {
                return Ok(());
            }
            return refuse(
                format!("conflicting data dimension constraint on {target_dim}"),
                format!(
                    "`{target_dim}` was already constrained to `{}` and cannot also equal `{}`",
                    existing.describe(),
                    expected_len_form.describe(),
                ),
            )
            .map_err(at);
        }
        if norm_expected == LinearForm::variable(target_dim) {
            return Ok(());
        }
        if norm_expected.mentions(target_dim) {
            return refuse(
                format!("conflicting data dimension constraint on {target_dim}"),
                format!(
                    "cannot constrain `{target_dim}` to `{}` given existing dimension constraints",
                    expected_len_form.describe(),
                ),
            )
            .map_err(at);
        }
        if norm_expected.as_constant().is_some_and(|c| c <= 0) {
            return refuse(
                format!("impossible data dimension constraint on {target_dim}"),
                format!(
                    "`.num` dimensions must be positive, so `{target_dim}` cannot equal `{}`",
                    expected_len_form.describe(),
                ),
            )
            .map_err(at);
        }
        let end_expr = self.scope.expr(end, line)?;
        let lhs_expr = if shift == 0 {
            Expr::dim_size(target_dim.clone())
        } else {
            Expr::bin(
                BinOp::Add,
                Expr::dim_size(target_dim.clone()),
                Expr::int(shift),
            )
            .map_err(at)?
        };
        let valid = Expr::bin(BinOp::Eq, lhs_expr, end_expr).map_err(at)?;
        let indicator =
            Expr::map("select", vec![valid, Expr::real(1.0), Expr::real(0.0)]).map_err(at)?;
        let guard = self.constant_potential(Expr::map1("log", indicator), line)?;
        self.leaves.push(guard);
        self.inferred_dim_eqs
            .insert(target_dim.clone(), expected_len_form.clone());
        self.warnings.push(format!(
            "Line {line}: inferred data dimension constraint `{target_dim} == {}`; bind `{target_dim}` accordingly.",
            expected_len_form.describe()
        ));
        Ok(())
    }

    /// Infers a constant data dimension equality `target_dim == expected_const` (`>= 1`),
    /// checking global consistency against `self.inferred_dim_eqs` and emitting a data-only
    /// guard `potential() += log(select(target_dim == expected_const, 1.0, 0.0))`.
    pub(super) fn infer_const_data_dim_constraint(
        &mut self,
        target_dim: &Dim,
        expected_const: i64,
        line: usize,
    ) -> Res<()> {
        let expected_form = LinearForm::constant(expected_const);
        let end_expr = StanExpr::Num(crate::ast::StanNum::Int(expected_const));
        self.infer_data_dim_constraint(target_dim, &expected_form, &end_expr, 0, line)
    }

    /// Lowers a `for (i in c:K)` (`c >= 1`) container-build loop where every
    /// statement writes `[..., i - (c - 1)]` (or `[..., i]` when `c == 1`), such as
    /// `brms`'s `transformed data` centering loops (`for (i in 2:K)` and `for (i in 1:K)`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_container_build_loop(
        &mut self,
        var: &str,
        start_val: i64,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        struct BuildEntry<'a> {
            name: &'a str,
            axis: usize,
            value: &'a StanExpr,
            line: usize,
            ty: Ty,
            decl: Box<StanDecl>,
        }
        if body.is_empty() || start_val < 1 {
            return Ok(false);
        }
        let shift = start_val - 1;
        let Some(end_form) = self.scope.dims.form_of(end) else {
            return Ok(false);
        };
        let Some(expected_len_form) = end_form.add_scaled(&LinearForm::constant(shift), -1) else {
            return Ok(false);
        };
        let matches_loop_index = |expr: &StanExpr| -> bool {
            if shift == 0 {
                matches!(strip_parens(expr), StanExpr::Ident(id) if id == var)
            } else {
                matches!(
                    strip_parens(expr),
                    StanExpr::Binary {
                        op: StanBinOp::Sub,
                        lhs,
                        rhs,
                    } if matches!(strip_parens(lhs), StanExpr::Ident(id) if id == var)
                        && literal_int_index(rhs) == Some(shift)
                )
            }
        };
        let mut entries = Vec::with_capacity(body.len());
        let mut seen = BTreeSet::new();
        let mut common_dim: Option<Dim> = None;
        for stmt in body {
            let StanStmt::Assign {
                target,
                indices,
                value,
                line: sline,
            } = stmt
            else {
                return Ok(false);
            };
            if !seen.insert(target.as_str()) {
                return Ok(false);
            }
            let Some(Name::Declared { ty, depth: 0, decl }) = self.scope.names.get(target).cloned()
            else {
                return Ok(false);
            };
            let dims = ty.dims();
            if dims.len() != indices.len() || dims.is_empty() || dims.len() > 2 {
                return Ok(false);
            }
            let mut matched_axis = None;
            for (ax, idx) in indices.iter().enumerate() {
                match idx {
                    StanIndex::At(e) if matches_loop_index(e) => {
                        if matched_axis.is_some() {
                            return Ok(false);
                        }
                        matched_axis = Some(ax);
                    }
                    StanIndex::All => {}
                    _ => return Ok(false),
                }
            }
            let Some(axis) = matched_axis else {
                return Ok(false);
            };
            let axis_dim = dims[axis].clone();
            if let Some(prev) = &common_dim {
                if *prev != axis_dim {
                    return Ok(false);
                }
            } else {
                common_dim = Some(axis_dim);
            }
            entries.push(BuildEntry {
                name: target.as_str(),
                axis,
                value,
                line: *sline,
                ty,
                decl,
            });
        }
        let Some(target_dim) = common_dim else {
            return Ok(false);
        };
        let Some(target_form) = self.scope.dims.dim_form(&target_dim) else {
            return Ok(false);
        };
        // For unshifted `for (i in 1:K)` loops where target dim already matches `K`
        // and no 2D slice assignment (`StanIndex::All`) is used, let standard `for_loop`
        // handle it so lazy `Node::Comp` element substitution is preserved.
        let has_slice_assign = entries.iter().any(|e| e.ty.rank() == 2);
        if shift == 0
            && target_form == expected_len_form
            && !(self.block == Block::TransformedData && has_slice_assign)
        {
            return Ok(false);
        }
        if target_form == expected_len_form {
            self.check_recurrence_loop_var(var, line)?;
        } else {
            if self.block != Block::TransformedData
                || !self.if_guards.is_empty()
                || !self.scope.dims.is_data_dim(&target_dim)
            {
                return Ok(false);
            }
            if expected_len_form.mentions(&target_dim) {
                return refuse(
                    format!("mismatched loop dimension for {target_dim}"),
                    format!(
                        "loop length `{}` cannot equal `{target_dim}`",
                        expected_len_form.describe(),
                    ),
                )
                .map_err(|r| r.at(line));
            }
            self.check_recurrence_loop_var(var, line)?;
            self.infer_data_dim_constraint(&target_dim, &expected_len_form, end, shift, line)?;
        }

        let mut shifted_var = format!("{var}_0");
        while self.idents.contains(&shifted_var) || self.globals.contains(&shifted_var) {
            shifted_var.push('_');
        }
        self.idents.insert(shifted_var.clone());
        let plate = Plate {
            var: shifted_var,
            dim: target_dim,
        };
        let loop_idx = if shift == 0 && target_form == expected_len_form {
            Expr::plate(&plate)
        } else {
            // Keep `+ 0` when `shift == 0` with an inferred distinct data dim so
            // cross-dim indexing prints `i_0 + 0` (`Dtype::Int`) rather than `i_0`
            // (`Index(target_dim)`).
            Expr::bin(BinOp::Add, Expr::plate(&plate), Expr::int(shift)).map_err(|r| r.at(line))?
        };
        let shadowed = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(loop_idx));

        for entry in entries {
            let at = |r: Refusal| r.at(entry.line);
            let res: Res<(Expr, Range)> = (|| {
                let raw = self.scope.expr(entry.value, entry.line)?;
                let elem_ty = if entry.ty.rank() == 1 || entry.axis == 0 {
                    entry.ty.first_removed()
                } else {
                    Ty::vector(entry.ty.dims()[0].clone())
                };
                let elem_val = assign(&elem_ty, raw).map_err(at)?;
                let mut fresh = self.new_frame(plate.clone());
                let _ = write!(fresh.plate.var, "#{}", fresh.id);
                let renamed = elem_val
                    .replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                    .map_err(at)?;
                let built = if entry.ty.rank() == 2 && entry.axis == 1 {
                    let comp_ty =
                        Ty::matrix(entry.ty.dims()[1].clone(), entry.ty.dims()[0].clone());
                    let comp = Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        comp_ty,
                    );
                    comp.transpose().map_err(at)?
                } else {
                    Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        entry.ty.clone(),
                    )
                };
                let range = self.enforced_range(&entry.decl, &built)?;
                Ok((built, range))
            })();
            match res {
                Ok((val, range)) => self.bind(entry.name, val, range, entry.line),
                Err(err) => {
                    match shadowed {
                        Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                        None => self.scope.names.remove(var),
                    };
                    return self.refuse_name(entry.name, err).map(|()| true);
                }
            }
        }

        match shadowed {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        Ok(true)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn try_recurrence_loop(
        &mut self,
        var: &str,
        end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        struct RecurrenceEntry<'a> {
            name: &'a str,
            value: &'a StanExpr,
            line: usize,
            ty: Ty,
            decl: Box<StanDecl>,
            init: Expr,
        }
        if body.is_empty() {
            return Ok(false);
        }
        let at = |r: Refusal| r.at(line);
        let Ok(dim) = self.scope.dims.resolve(end) else {
            return Ok(false);
        };

        // Try 2D outer-time recurrence (`state[t] = ...`, `for (k in 1:K) state[t, k] = ...`,
        // or static `state[t, 1] = ...; state[t, 2] = ...;`).
        if self.try_2d_time_recurrence_loop(var, &dim, body, line)? {
            return Ok(true);
        }

        // Every statement in the loop must be `target[var] = value` for a distinct
        // `Name::RecurrenceInit` 1D variable declared over `dim`.
        let mut entries: Vec<RecurrenceEntry<'_>> = Vec::new();
        let mut seen_targets = BTreeSet::new();
        for stmt in body {
            let StanStmt::Assign {
                target,
                indices,
                value,
                line: sline,
            } = stmt
            else {
                return Ok(false);
            };
            let [StanIndex::At(idx)] = indices.as_slice() else {
                return Ok(false);
            };
            if !matches!(strip_parens(idx), StanExpr::Ident(id) if id == var) {
                return Ok(false);
            }
            if !seen_targets.insert(target.as_str()) {
                return Ok(false);
            }
            let Some(Name::RecurrenceInit {
                ty,
                decl,
                init,
                time_axis: 0,
            }) = self.scope.names.get(target)
            else {
                return Ok(false);
            };
            if ty.dims() != [dim.clone()] {
                return Ok(false);
            }
            entries.push(RecurrenceEntry {
                name: target.as_str(),
                value,
                line: *sline,
                ty: ty.clone(),
                decl: decl.clone(),
                init: init.clone(),
            });
        }

        // Identify which recurrence targets are read at `[var - 1]` inside the loop body.
        let mut lagged = BTreeSet::new();
        for entry in &entries {
            collect_lagged_targets(entry.value, var, &seen_targets, &mut lagged);
        }
        if lagged.len() != 1 {
            return Ok(false);
        }
        let state_var = lagged.into_iter().next().expect("len == 1").to_owned();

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

        let plate = Plate {
            var: var.to_owned(),
            dim: dim.clone(),
        };
        let mut carry_name = format!("prev_{state_var}");
        while self.idents.contains(&carry_name) || self.globals.contains(&carry_name) {
            carry_name.push('_');
        }
        self.idents.insert(carry_name.clone());

        let state_entry = entries
            .iter()
            .find(|e| e.name == state_var)
            .expect("state_var in entries");
        let (state_line, state_ty, state_decl, state_init) = (
            state_entry.line,
            state_entry.ty.clone(),
            state_entry.decl.clone(),
            state_entry.init.clone(),
        );
        let state_el_ty = state_ty.first_removed();

        let shadowed = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&plate)));

        // Translate step expressions: first with `param = false`, then re-run with `param = true`
        // if any input depends on parameters so `range.rs` proves definedness conservatively.
        let translate_pass = |this: &mut Self, carry_param: bool| -> Res<Expr> {
            let carry_expr = Expr::new(
                Node::Var {
                    name: carry_name.clone(),
                    kind: VarKind::Carry { param: carry_param },
                    range: Range::ALL,
                },
                state_el_ty.clone(),
            );
            this.scope.recurrence_carry = Some(RecurrenceCarry {
                var: state_var.clone(),
                time_var: var.to_owned(),
                time_axis: None,
                required_plate_var: None,
                carry_expr,
            });
            this.scope.recurrence_step_helpers.clear();
            let mut state_step = None;
            for entry in &entries {
                let raw = this.scope.expr(entry.value, entry.line)?;
                let step = assign(&entry.ty.first_removed(), raw).map_err(|r| r.at(entry.line))?;
                if entry.name == state_var {
                    state_step = Some(step);
                } else {
                    this.scope
                        .recurrence_step_helpers
                        .insert(entry.name.to_owned(), (var.to_owned(), step));
                }
            }
            this.scope.recurrence_carry = None;
            this.scope.recurrence_step_helpers.clear();
            Ok(state_step.expect("state_var translated"))
        };

        let step_result = translate_pass(self, false).and_then(|step| {
            if state_init.depends_on_param() || step.depends_on_param() {
                translate_pass(self, true)
            } else {
                Ok(step)
            }
        });
        let state_step = match step_result {
            Ok(s) => s,
            Err(err) => {
                self.scope.recurrence_carry = None;
                self.scope.recurrence_step_helpers.clear();
                match shadowed {
                    Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                    None => self.scope.names.remove(var),
                };
                return self.refuse_name(&state_var, err).map(|()| true);
            }
        };

        // Check definedness and declared constraints on both base case and inductive step.
        let init_range = self.enforced_range(&state_decl, &state_init);
        let step_range = init_range.and_then(|ir| {
            let sr = self.enforced_range(&state_decl, &state_step)?;
            Ok(ir.join(sr))
        });
        let scan_range = match step_range {
            Ok(r) => r,
            Err(err) => {
                match shadowed {
                    Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                    None => self.scope.names.remove(var),
                };
                return self.refuse_name(&state_var, err).map(|()| true);
            }
        };
        if !state_init.is_defined(Need::EveryDraw) || !state_step.is_defined(Need::EveryDraw) {
            match shadowed {
                Some(previous) => self.scope.names.insert(var.to_owned(), previous),
                None => self.scope.names.remove(var),
            };
            return self
                .refuse_name(
                    &state_var,
                    Refusal::new(
                        format!("recurrence {state_var} that may be undefined"),
                        "both the initial value and recurrence step must be defined for every draw",
                    )
                    .at(state_line),
                )
                .map(|()| true);
        }

        let scan_expr = Expr::new(
            Node::Scan {
                plate: plate.clone(),
                init: Box::new(state_init.clone()),
                carry: carry_name.clone(),
                step: Box::new(state_step.clone()),
                select_init: true,
            },
            state_ty.clone(),
        );
        self.bind(&state_var, scan_expr, scan_range, state_line);

        // If `state_var` is an exact additive data residual `y - loc` (parameter-free data `y`),
        // record `(y, loc)` so `state_var ~ normal(m, s)` lowers cleanly to `observe y ~ normal(loc + m, s)`.
        if let Some(Name::Value(bound_state)) = self.scope.names.get(&state_var).cloned()
            && let Some((data_y, rhs_1, rhs_t)) =
                extract_data_residual(&state_init, &state_step, &plate)
        {
            let lag_idx = Expr::bin(BinOp::Sub, Expr::plate(&plate), Expr::int(1))
                .expect("plate - 1 is scalar");
            if let Ok(state_lag) = bound_state.at(0, lag_idx)
                && let Ok(rhs_t_bound) = replace_carry_with_expr(rhs_t, &carry_name, &state_lag)
                && let Ok(is_first) = Expr::bin(BinOp::Eq, Expr::plate(&plate), Expr::int(1))
                && let Ok(loc_body) = Expr::map("select", vec![is_first, rhs_1, rhs_t_bound])
            {
                let mut fresh = self.new_frame(plate.clone());
                let _ = write!(fresh.plate.var, "#{}", fresh.id);
                if let Ok(renamed) =
                    loc_body.replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                {
                    let loc_comp = Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        state_ty.clone(),
                    );
                    self.residuals.insert(state_var.clone(), (data_y, loc_comp));
                }
            }
        }

        // Now bind any auxiliary non-recursive helpers in the loop using the bound `state_var`.
        for RecurrenceEntry {
            name,
            value,
            line: sline,
            ty,
            decl,
            init,
        } in &entries
        {
            if *name == state_var {
                continue;
            }
            let h_res = self
                .scope
                .expr(value, *sline)
                .and_then(|v| assign(&ty.first_removed(), v).map_err(|r| r.at(*sline)))
                .and_then(|step| {
                    let is_first = Expr::bin(BinOp::Eq, Expr::plate(&plate), Expr::int(1))
                        .map_err(|r| r.at(*sline))?;
                    let body_sel = Expr::map("select", vec![is_first, init.clone(), step.clone()])
                        .map_err(|r| r.at(*sline))?;
                    let r1 = self.enforced_range(decl, init)?;
                    let r2 = self.enforced_range(decl, &step)?;
                    let mut fresh = self.new_frame(plate.clone());
                    let _ = write!(fresh.plate.var, "#{}", fresh.id);
                    let renamed = body_sel
                        .replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                        .map_err(|r| r.at(*sline))?;
                    let comp = Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        ty.clone(),
                    );
                    Ok((comp, r1.join(r2)))
                });
            match h_res {
                Ok((comp, range)) => self.bind(name, comp, range, *sline),
                Err(err) => self.refuse_name(name, err)?,
            }
        }

        match shadowed {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        Ok(true)
    }

    pub(super) fn check_recurrence_loop_var(&self, var: &str, line: usize) -> Res<()> {
        let at = |r: Refusal| r.at(line);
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
        Ok(())
    }

    pub(super) fn fresh_carry_name(&mut self, state_var: &str) -> String {
        let mut carry_name = format!("prev_{state_var}");
        while self.idents.contains(&carry_name) || self.globals.contains(&carry_name) {
            carry_name.push('_');
        }
        self.idents.insert(carry_name.clone());
        carry_name
    }

    /// Translates straight-line local `StanStmt::Decl` bindings (with initializers) inside
    /// a recurrence body, returning saved shadowed entries to restore after the pass.
    fn bind_recurrence_locals(&mut self, decls: &[&StanDecl]) -> Res<Vec<(String, Option<Name>)>> {
        let mut saved = Vec::with_capacity(decls.len());
        for decl in decls {
            let Some(init_expr) = &decl.init else {
                self.restore_names(saved);
                return refuse(
                    format!("uninitialized local `{}` in recurrence", decl.name),
                    "initialize local variables in a recurrence step when declaring them",
                )
                .map_err(|r| r.at(decl.line));
            };
            let ty = match self.scope.declared_type(decl) {
                Ok(t) => t,
                Err(e) => {
                    self.restore_names(saved);
                    return Err(e);
                }
            };
            let val = match self
                .scope
                .expr(init_expr, decl.line)
                .and_then(|v| assign(&ty, v).map_err(|r| r.at(decl.line)))
            {
                Ok(v) => v,
                Err(e) => {
                    self.restore_names(saved);
                    return Err(e);
                }
            };
            if let Err(e) = self.enforced_range(decl, &val) {
                self.restore_names(saved);
                return Err(e);
            }
            let prev = self.scope.names.insert(decl.name.clone(), Name::Value(val));
            saved.push((decl.name.clone(), prev));
        }
        Ok(saved)
    }

    pub(super) fn restore_names(&mut self, saved: Vec<(String, Option<Name>)>) {
        for (name, prev) in saved.into_iter().rev() {
            match prev {
                Some(v) => {
                    self.scope.names.insert(name, v);
                }
                None => {
                    self.scope.names.remove(&name);
                }
            }
        }
    }

    /// Finalizes a 2D recurrence into a vector-carry `Node::Scan` over `time_plate`
    /// (with carry dim `other_dim`), wrapping in `Node::Transpose` when `time_axis == 1`.
    #[allow(clippy::too_many_arguments)]
    fn finish_2d_recurrence(
        &mut self,
        state_var: &str,
        state_line: usize,
        state_ty: Ty,
        state_decl: &StanDecl,
        time_axis: usize,
        time_plate: Plate,
        other_dim: Dim,
        carry_name: String,
        init_expr: Expr,
        step_expr: Expr,
    ) -> Res<()> {
        let at = |r: Refusal| r.at(state_line);
        let init_lifted = match init_expr.lift_comps().map_err(at) {
            Ok(v) => v,
            Err(err) => return self.refuse_name(state_var, err),
        };
        let step_lifted = match step_expr.lift_comps().map_err(at) {
            Ok(v) => v,
            Err(err) => return self.refuse_name(state_var, err),
        };
        let init_range = self.enforced_range(state_decl, &init_lifted);
        let step_range = init_range.and_then(|ir| {
            let sr = self.enforced_range(state_decl, &step_lifted)?;
            Ok(ir.join(sr))
        });
        let scan_range = match step_range {
            Ok(r) => r,
            Err(err) => return self.refuse_name(state_var, err),
        };
        if !init_lifted.is_defined(Need::EveryDraw) || !step_lifted.is_defined(Need::EveryDraw) {
            return self.refuse_name(
                state_var,
                Refusal::new(
                    format!("recurrence {state_var} that may be undefined"),
                    "both the initial value and recurrence step must be defined for every draw",
                )
                .at(state_line),
            );
        }
        let scan_ty = Ty::matrix(time_plate.dim.clone(), other_dim);
        let scan_expr = Expr::new(
            Node::Scan {
                plate: time_plate,
                init: Box::new(init_lifted),
                carry: carry_name,
                step: Box::new(step_lifted),
                select_init: true,
            },
            scan_ty,
        );
        let bound_expr = if time_axis == 1 {
            Expr::new(Node::Transpose(Box::new(scan_expr)), state_ty)
        } else {
            Expr::new(scan_expr.node, state_ty)
        };
        self.bind(state_var, bound_expr, scan_range, state_line);
        Ok(())
    }

    /// Lowers a 2D outer-time recurrence `for (t in 2:T) { ... }` whose body updates a single
    /// initialized 2D variable via whole-slice assignment (`state[t] = ...`), an inner channel
    /// loop (`for (k in 1:K) state[t, k] = ...`), or static channel assignments (`state[t, 1] = ...; ...`).
    #[allow(clippy::too_many_lines)]
    fn try_2d_time_recurrence_loop(
        &mut self,
        var: &str,
        time_dim: &Dim,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        enum Body2D<'a> {
            WholeSlice {
                locals: Vec<&'a StanDecl>,
                value: &'a StanExpr,
                assign_line: usize,
            },
            InnerLoop {
                outer_locals: Vec<&'a StanDecl>,
                inner_var: &'a str,
                inner_end: &'a StanExpr,
                inner_line: usize,
                inner_locals: Vec<&'a StanDecl>,
                value: &'a StanExpr,
                assign_line: usize,
            },
            StaticSlots {
                locals: Vec<&'a StanDecl>,
                slots: Vec<(usize, &'a StanExpr, usize)>,
            },
        }

        // Split leading straight-line local declarations from the update statement(s).
        let mut outer_locals = Vec::new();
        let mut idx = 0;
        while idx < body.len() {
            if let StanStmt::Decl(d) = &body[idx] {
                outer_locals.push(d);
                idx += 1;
            } else {
                break;
            }
        }
        let updates = &body[idx..];
        if updates.is_empty() {
            return Ok(false);
        }

        // Identify the single target variable name referenced by the updates.
        let target_name: &str = match updates {
            [StanStmt::Assign { target, .. }] => target.as_str(),
            [StanStmt::For { body: ibody, .. }] => {
                let Some(StanStmt::Assign { target, .. }) =
                    ibody.iter().find(|s| matches!(s, StanStmt::Assign { .. }))
                else {
                    return Ok(false);
                };
                target.as_str()
            }
            _ => {
                let Some(StanStmt::Assign { target, .. }) = updates.first() else {
                    return Ok(false);
                };
                if !updates
                    .iter()
                    .all(|s| matches!(s, StanStmt::Assign { target: t, .. } if t == target))
                {
                    return Ok(false);
                }
                target.as_str()
            }
        };

        // Fail closed cleanly if static channel initialization at `t = 1` was incomplete.
        if let Some(Name::RecurrenceInitPartial { .. }) = self.scope.names.get(target_name) {
            return refuse(
                format!("incomplete recurrence initialization for {target_name}"),
                "initialize every channel at `t = 1` before the recurrence loop",
            )
            .map_err(|r| r.at(line));
        }

        let Some(Name::RecurrenceInit {
            ty: state_ty,
            decl: state_decl,
            init: state_init,
            time_axis,
        }) = self.scope.names.get(target_name).cloned()
        else {
            return Ok(false);
        };
        let dims = state_ty.dims();
        if dims.len() != 2 || dims[time_axis] != *time_dim {
            return Ok(false);
        }
        let other_dim = dims[1 - time_axis].clone();
        let state_var = target_name.to_owned();

        // Parse the body shape.
        let parsed = match updates {
            [
                StanStmt::Assign {
                    target,
                    indices,
                    value,
                    line: aline,
                },
            ] if target == target_name
                && matches_2d_whole_slice_at_var(indices, var, time_axis) =>
            {
                Body2D::WholeSlice {
                    locals: outer_locals,
                    value,
                    assign_line: *aline,
                }
            }
            [
                StanStmt::For {
                    var: ivar,
                    start: istart,
                    end: iend,
                    body: ibody,
                    line: inner_loop_line,
                },
            ] if is_one(istart) => {
                let mut inner_locals = Vec::new();
                let mut j = 0;
                while j < ibody.len() {
                    if let StanStmt::Decl(d) = &ibody[j] {
                        inner_locals.push(d);
                        j += 1;
                    } else {
                        break;
                    }
                }
                let [
                    StanStmt::Assign {
                        target,
                        indices,
                        value,
                        line: aline,
                    },
                ] = &ibody[j..]
                else {
                    return Ok(false);
                };
                if target != target_name || !matches_2d_elem_at_vars(indices, var, ivar, time_axis)
                {
                    return Ok(false);
                }
                Body2D::InnerLoop {
                    outer_locals,
                    inner_var: ivar.as_str(),
                    inner_end: iend,
                    inner_line: *inner_loop_line,
                    inner_locals,
                    value,
                    assign_line: *aline,
                }
            }
            _ => {
                // Static channel assignments: `state[t, 1] = ...; state[t, 2] = ...; ...`
                let Some(static_len) = self.scope.dims.static_size(&other_dim) else {
                    return Ok(false);
                };
                let mut slots = Vec::with_capacity(updates.len());
                let mut seen = vec![false; static_len];
                for stmt in updates {
                    let StanStmt::Assign {
                        target,
                        indices,
                        value,
                        line: aline,
                    } = stmt
                    else {
                        return Ok(false);
                    };
                    if target != target_name {
                        return Ok(false);
                    }
                    let Some(one_based) = extract_2d_static_slot_at_var(indices, var, time_axis)
                    else {
                        return Ok(false);
                    };
                    let Some(slot) = usize::try_from(one_based - 1)
                        .ok()
                        .filter(|&s| s < static_len)
                    else {
                        return refuse(
                            format!("out-of-bounds channel index in recurrence {state_var}"),
                            "channel index exceeds the declared static size",
                        )
                        .map_err(|r| r.at(*aline));
                    };
                    if seen[slot] {
                        return refuse(
                            format!("duplicate channel assignment in recurrence {state_var}"),
                            "assign each static channel at most once per recurrence step",
                        )
                        .map_err(|r| r.at(*aline));
                    }
                    seen[slot] = true;
                    slots.push((slot, value, *aline));
                }
                if !seen.iter().all(|&s| s) {
                    return refuse(
                        format!("incomplete channel recurrence for {state_var}"),
                        "assign every static channel once inside the recurrence loop",
                    )
                    .map_err(|r| r.at(line));
                }
                Body2D::StaticSlots {
                    locals: outer_locals,
                    slots,
                }
            }
        };

        self.check_recurrence_loop_var(var, line)?;
        let time_plate = Plate {
            var: var.to_owned(),
            dim: time_dim.clone(),
        };
        let carry_name = self.fresh_carry_name(&state_var);
        let carry_ty = Ty::vector(other_dim.clone());
        let elem_ty = state_ty.first_removed().first_removed();

        let shadowed_t = self
            .scope
            .names
            .insert(var.to_owned(), Name::Value(Expr::plate(&time_plate)));

        let translate_pass = |this: &mut Self, carry_param: bool| -> Res<(Expr, usize)> {
            let carry_expr = Expr::new(
                Node::Var {
                    name: carry_name.clone(),
                    kind: VarKind::Carry { param: carry_param },
                    range: Range::ALL,
                },
                carry_ty.clone(),
            );
            this.scope.recurrence_carry = Some(RecurrenceCarry {
                var: state_var.clone(),
                time_var: var.to_owned(),
                time_axis: Some(time_axis),
                required_plate_var: None,
                carry_expr,
            });
            let res = match &parsed {
                Body2D::WholeSlice {
                    locals,
                    value,
                    assign_line,
                } => {
                    let saved_locals = this.bind_recurrence_locals(locals)?;
                    let r = this
                        .scope
                        .expr(value, *assign_line)
                        .and_then(|v| assign(&carry_ty, v).map_err(|e| e.at(*assign_line)))
                        .map(|v| (v, *assign_line));
                    this.restore_names(saved_locals);
                    r
                }
                Body2D::InnerLoop {
                    outer_locals,
                    inner_var,
                    inner_end,
                    inner_line,
                    inner_locals,
                    value,
                    assign_line,
                } => {
                    if *inner_var == var {
                        return Err(redeclared(inner_var, *inner_line));
                    }
                    this.check_recurrence_loop_var(inner_var, *inner_line)?;
                    let idim = this
                        .scope
                        .dims
                        .resolve(inner_end)
                        .map_err(|r| r.at(*inner_line))?;
                    if idim != other_dim {
                        return refuse(
                            "loop over a different size",
                            "the inner recurrence loop must run over the variable's channel dimension",
                        )
                        .map_err(|r| r.at(*inner_line));
                    }
                    let inner_plate = Plate {
                        var: (*inner_var).to_owned(),
                        dim: idim,
                    };
                    let saved_outer = this.bind_recurrence_locals(outer_locals)?;
                    let prev_inner = this.scope.names.insert(
                        (*inner_var).to_owned(),
                        Name::Value(Expr::plate(&inner_plate)),
                    );
                    let r = (|| {
                        let saved_inner = this.bind_recurrence_locals(inner_locals)?;
                        let body_res = this
                            .scope
                            .expr(value, *assign_line)
                            .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(*assign_line)));
                        this.restore_names(saved_inner);
                        let body = body_res?;
                        let mut fresh = this.new_frame(inner_plate.clone());
                        let _ = write!(fresh.plate.var, "#{}", fresh.id);
                        let renamed = body
                            .replace_plates(&[(inner_plate.clone(), Expr::plate(&fresh.plate))])
                            .map_err(|e| e.at(*assign_line))?;
                        let comp = Expr::new(
                            Node::Comp {
                                vars: vec![fresh.plate],
                                body: Box::new(renamed),
                            },
                            carry_ty.clone(),
                        );
                        Ok((comp, *assign_line))
                    })();
                    this.restore_names(vec![((*inner_var).to_owned(), prev_inner)]);
                    this.restore_names(saved_outer);
                    r
                }
                Body2D::StaticSlots { locals, slots } => {
                    let saved_locals = this.bind_recurrence_locals(locals)?;
                    let r = (|| {
                        let mut ordered = vec![None; slots.len()];
                        let mut first_line = line;
                        for (i, &(slot, value, aline)) in slots.iter().enumerate() {
                            if i == 0 {
                                first_line = aline;
                            }
                            let raw = this.scope.expr(value, aline)?;
                            let val = assign(&elem_ty, raw).map_err(|e| e.at(aline))?;
                            ordered[slot] = Some(val);
                        }
                        let elems: Vec<Expr> = ordered.into_iter().flatten().collect();
                        Ok((Expr::new(Node::VecLit(elems), carry_ty.clone()), first_line))
                    })();
                    this.restore_names(saved_locals);
                    r
                }
            };
            this.scope.recurrence_carry = None;
            res
        };

        let step_result = translate_pass(self, false).and_then(|(step, aline)| {
            if state_init.depends_on_param() || step.depends_on_param() {
                translate_pass(self, true)
            } else {
                Ok((step, aline))
            }
        });
        match shadowed_t {
            Some(previous) => self.scope.names.insert(var.to_owned(), previous),
            None => self.scope.names.remove(var),
        };
        let (state_step, state_line) = match step_result {
            Ok(pair) => pair,
            Err(err) => return self.refuse_name(&state_var, err).map(|()| true),
        };
        self.finish_2d_recurrence(
            &state_var,
            state_line,
            state_ty,
            &state_decl,
            time_axis,
            time_plate,
            other_dim,
            carry_name,
            state_init,
            state_step,
        )?;
        Ok(true)
    }

    /// Lowers an outer-plate, inner-time 2D recurrence:
    /// `for (c in 1:C) { x[c, 1] = init_c; for (t in 2:T) x[c, t] = step(x[c, t - 1]); }`
    /// (and symmetric `x[1, c]` / `x[t, c]`, or separated init followed by `for (c in 1:C) for (t in 2:T) ...`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_outer_plate_recurrence_loop(
        &mut self,
        plate_var: &str,
        plate_end: &StanExpr,
        body: &[StanStmt],
        line: usize,
    ) -> Res<bool> {
        struct OuterTarget<'a> {
            name: &'a str,
            time_axis: usize,
            time_var: &'a str,
            time_end: &'a StanExpr,
            time_line: usize,
            init_rhs: Option<(&'a StanExpr, usize)>,
            inner_locals: Vec<&'a StanDecl>,
            step_rhs: &'a StanExpr,
            step_line: usize,
        }
        if !body
            .iter()
            .any(|s| matches!(s, StanStmt::For { start, .. } if is_two(start)))
        {
            return Ok(false);
        }
        let Ok(other_dim) = self.scope.dims.resolve(plate_end) else {
            return Ok(false);
        };

        // Partition body into optional leading local decls, optional `t = 1` init assigns,
        // and one or more `for (t in 2:T)` recurrence loops.

        let mut outer_locals: Vec<&StanDecl> = Vec::new();
        let mut inits: BTreeMap<&str, (usize, &StanExpr, usize)> = BTreeMap::new();
        let mut targets: Vec<OuterTarget<'_>> = Vec::new();
        let mut seen_step_targets: BTreeSet<&str> = BTreeSet::new();

        for stmt in body {
            match stmt {
                StanStmt::Decl(d) if targets.is_empty() && inits.is_empty() => {
                    outer_locals.push(d);
                }
                StanStmt::Assign {
                    target,
                    indices,
                    value,
                    line: aline,
                } if targets.is_empty() => {
                    let Some(time_axis) = match_2d_init_at_plate(indices, plate_var) else {
                        return Ok(false);
                    };
                    if inits
                        .insert(target.as_str(), (time_axis, value, *aline))
                        .is_some()
                    {
                        return Ok(false);
                    }
                }
                StanStmt::For {
                    var: tvar,
                    start: tstart,
                    end: tend,
                    body: tbody,
                    line: tline,
                } if is_two(tstart) => {
                    let mut inner_locals = Vec::new();
                    let mut j = 0;
                    while j < tbody.len() {
                        if let StanStmt::Decl(d) = &tbody[j] {
                            inner_locals.push(d);
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let [
                        StanStmt::Assign {
                            target,
                            indices,
                            value,
                            line: sline,
                        },
                    ] = &tbody[j..]
                    else {
                        return Ok(false);
                    };
                    let Some(time_axis) = match_2d_step_at_plate_and_time(indices, plate_var, tvar)
                    else {
                        return Ok(false);
                    };
                    if !seen_step_targets.insert(target.as_str()) {
                        return Ok(false);
                    }
                    let init_rhs = match inits.remove(target.as_str()) {
                        Some((init_axis, init_e, init_l)) if init_axis == time_axis => {
                            Some((init_e, init_l))
                        }
                        Some(_) => return Ok(false),
                        None => None,
                    };
                    targets.push(OuterTarget {
                        name: target.as_str(),
                        time_axis,
                        time_var: tvar.as_str(),
                        time_end: tend,
                        time_line: *tline,
                        init_rhs,
                        inner_locals,
                        step_rhs: value,
                        step_line: *sline,
                    });
                }
                _ => return Ok(false),
            }
        }

        if targets.is_empty() || !inits.is_empty() {
            return Ok(false);
        }

        // Verify every target is a matching 2D `Declared` (if initialized inline) or `RecurrenceInit`.
        for t in &targets {
            match (t.init_rhs.is_some(), self.scope.names.get(t.name)) {
                (true, Some(Name::Declared { ty, depth: 0, .. }))
                    if ty.dims().len() == 2 && ty.dims()[1 - t.time_axis] == other_dim => {}
                (
                    false,
                    Some(Name::RecurrenceInit {
                        ty, time_axis: ta, ..
                    }),
                ) if *ta == t.time_axis
                    && ty.dims().len() == 2
                    && ty.dims()[1 - t.time_axis] == other_dim => {}
                _ => return Ok(false),
            }
        }

        self.check_recurrence_loop_var(plate_var, line)?;
        let outer_plate = Plate {
            var: plate_var.to_owned(),
            dim: other_dim.clone(),
        };
        let carry_ty = Ty::vector(other_dim.clone());

        // Translate all inline `t = 1` initializations BEFORE finishing any `for (t in 2:T)` loop,
        // matching Stan's execution order (so `b[c, 1]` cannot read `a[c, 2]` or `a[C, 1]`).
        let mut prepared = Vec::with_capacity(targets.len());
        let shadowed_c_init = self
            .scope
            .names
            .insert(plate_var.to_owned(), Name::Value(Expr::plate(&outer_plate)));
        for t in targets {
            if t.time_var == plate_var {
                self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                return Err(redeclared(t.time_var, t.time_line));
            }
            if let Err(err) = self.check_recurrence_loop_var(t.time_var, t.time_line) {
                self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                return Err(err);
            }
            let time_dim = match self
                .scope
                .dims
                .resolve(t.time_end)
                .map_err(|r| r.at(t.time_line))
            {
                Ok(d) => d,
                Err(err) => {
                    self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                    return Err(err);
                }
            };
            let (state_ty, state_decl, pre_init) = match self.scope.names.get(t.name).cloned() {
                Some(Name::Declared { ty, decl, .. }) => (ty, decl, None),
                Some(Name::RecurrenceInit { ty, decl, init, .. }) => (ty, decl, Some(init)),
                _ => unreachable!("verified above"),
            };
            if state_ty.dims()[t.time_axis] != time_dim {
                self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                return refuse(
                    "loop over a different size",
                    "the recurrence loop must run over the variable's declared time dimension",
                )
                .map_err(|r| r.at(t.time_line));
            }
            let state_var = t.name.to_owned();
            let elem_ty = state_ty.first_removed().first_removed();
            let init_res: Res<Expr> = match (pre_init, t.init_rhs) {
                (Some(init), None) => Ok(init),
                (None, Some((init_e, init_l))) => {
                    let saved_outer = match self.bind_recurrence_locals(&outer_locals) {
                        Ok(s) => s,
                        Err(err) => {
                            self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                            return Err(err);
                        }
                    };
                    let r = self
                        .scope
                        .expr(init_e, init_l)
                        .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(init_l)))
                        .and_then(|body| {
                            let mut fresh = self.new_frame(outer_plate.clone());
                            let _ = write!(fresh.plate.var, "#{}", fresh.id);
                            let renamed = body
                                .replace_plates(&[(outer_plate.clone(), Expr::plate(&fresh.plate))])
                                .map_err(|e| e.at(init_l))?;
                            Ok(Expr::new(
                                Node::Comp {
                                    vars: vec![fresh.plate],
                                    body: Box::new(renamed),
                                },
                                carry_ty.clone(),
                            ))
                        });
                    self.restore_names(saved_outer);
                    r
                }
                _ => unreachable!("verified above"),
            };
            let state_init = match init_res {
                Ok(v) => v,
                Err(err) => {
                    self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);
                    return self.refuse_name(&state_var, err).map(|()| true);
                }
            };
            prepared.push((t, time_dim, state_ty, state_decl, elem_ty, state_init));
        }
        self.restore_names(vec![(plate_var.to_owned(), shadowed_c_init)]);

        // Now translate each inner `for (t in 2:T)` recurrence in order, recording every
        // finished target in `outer_plate_siblings` so later sibling targets in the same
        // outer `for (c in 1:C)` loop can only read it at the exact same plate index `c`.
        let prev_siblings = std::mem::take(&mut self.scope.outer_plate_siblings);
        for (t, time_dim, state_ty, state_decl, elem_ty, state_init) in prepared {
            let state_var = t.name.to_owned();
            let time_plate = Plate {
                var: t.time_var.to_owned(),
                dim: time_dim,
            };
            let carry_name = self.fresh_carry_name(&state_var);

            let shadowed_c = self
                .scope
                .names
                .insert(plate_var.to_owned(), Name::Value(Expr::plate(&outer_plate)));
            let shadowed_t = self
                .scope
                .names
                .insert(t.time_var.to_owned(), Name::Value(Expr::plate(&time_plate)));

            let translate_pass = |this: &mut Self, carry_param: bool| -> Res<Expr> {
                let carry_expr = Expr::new(
                    Node::Var {
                        name: carry_name.clone(),
                        kind: VarKind::Carry { param: carry_param },
                        range: Range::ALL,
                    },
                    carry_ty.clone(),
                );
                this.scope.recurrence_carry = Some(RecurrenceCarry {
                    var: state_var.clone(),
                    time_var: t.time_var.to_owned(),
                    time_axis: Some(t.time_axis),
                    required_plate_var: Some(plate_var.to_owned()),
                    carry_expr,
                });
                let saved_outer = match this.bind_recurrence_locals(&outer_locals) {
                    Ok(s) => s,
                    Err(e) => {
                        this.scope.recurrence_carry = None;
                        return Err(e);
                    }
                };
                let r = (|| {
                    let saved_inner = this.bind_recurrence_locals(&t.inner_locals)?;
                    let step_res = this
                        .scope
                        .expr(t.step_rhs, t.step_line)
                        .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(t.step_line)));
                    this.restore_names(saved_inner);
                    let body = step_res?;
                    let mut fresh = this.new_frame(outer_plate.clone());
                    let _ = write!(fresh.plate.var, "#{}", fresh.id);
                    let renamed = body
                        .replace_plates(&[(outer_plate.clone(), Expr::plate(&fresh.plate))])
                        .map_err(|e| e.at(t.step_line))?;
                    Ok(Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        carry_ty.clone(),
                    ))
                })();
                this.restore_names(saved_outer);
                this.scope.recurrence_carry = None;
                r
            };

            let step_result = translate_pass(self, false).and_then(|step| {
                if state_init.depends_on_param() || step.depends_on_param() {
                    translate_pass(self, true)
                } else {
                    Ok(step)
                }
            });

            self.restore_names(vec![
                (plate_var.to_owned(), shadowed_c),
                (t.time_var.to_owned(), shadowed_t),
            ]);

            let state_step = match step_result {
                Ok(s) => s,
                Err(err) => {
                    self.scope.outer_plate_siblings = prev_siblings;
                    return self.refuse_name(&state_var, err).map(|()| true);
                }
            };
            if let Err(err) = self.finish_2d_recurrence(
                &state_var,
                t.step_line,
                state_ty,
                &state_decl,
                t.time_axis,
                time_plate,
                other_dim.clone(),
                carry_name,
                state_init,
                state_step,
            ) {
                self.scope.outer_plate_siblings = prev_siblings;
                return Err(err);
            }
            self.scope
                .outer_plate_siblings
                .insert(state_var, (plate_var.to_owned(), t.time_axis));
        }
        self.scope.outer_plate_siblings = prev_siblings;
        Ok(true)
    }

    /// Lowers a standalone `for (c in 1:C) { x[c, 1] = ...; }` (or `x[1, k] = ...`)
    /// initialization loop preceding a 2D recurrence loop in `rest`.
    pub(super) fn try_recurrence_init_loop(
        &mut self,
        plate_var: &str,
        plate_end: &StanExpr,
        body: &[StanStmt],
        line: usize,
        rest: &[StanStmt],
    ) -> Res<bool> {
        if body.is_empty() {
            return Ok(false);
        }
        let Ok(other_dim) = self.scope.dims.resolve(plate_end) else {
            return Ok(false);
        };
        let mut entries = Vec::with_capacity(body.len());
        let mut seen = BTreeSet::new();
        for stmt in body {
            let StanStmt::Assign {
                target,
                indices,
                value,
                line: aline,
            } = stmt
            else {
                return Ok(false);
            };
            let Some(time_axis) = match_2d_init_at_plate(indices, plate_var) else {
                return Ok(false);
            };
            if !seen.insert(target.as_str()) {
                return Ok(false);
            }
            if has_2d_recurrence_loop_for(target, rest) != Some(time_axis) {
                return Ok(false);
            }
            let Some(Name::Declared { ty, depth: 0, decl }) = self.scope.names.get(target).cloned()
            else {
                return Ok(false);
            };
            if ty.dims().len() != 2 || ty.dims()[1 - time_axis] != other_dim {
                return Ok(false);
            }
            entries.push((target.clone(), ty, decl, time_axis, value, *aline));
        }
        self.check_recurrence_loop_var(plate_var, line)?;
        let plate = Plate {
            var: plate_var.to_owned(),
            dim: other_dim.clone(),
        };
        let carry_ty = Ty::vector(other_dim);
        let shadowed = self
            .scope
            .names
            .insert(plate_var.to_owned(), Name::Value(Expr::plate(&plate)));
        for (target, ty, decl, time_axis, value, aline) in entries {
            let elem_ty = ty.first_removed().first_removed();
            let res = self
                .scope
                .expr(value, aline)
                .and_then(|v| assign(&elem_ty, v).map_err(|e| e.at(aline)))
                .and_then(|body| {
                    let mut fresh = self.new_frame(plate.clone());
                    let _ = write!(fresh.plate.var, "#{}", fresh.id);
                    let renamed = body
                        .replace_plates(&[(plate.clone(), Expr::plate(&fresh.plate))])
                        .map_err(|e| e.at(aline))?;
                    Ok(Expr::new(
                        Node::Comp {
                            vars: vec![fresh.plate],
                            body: Box::new(renamed),
                        },
                        carry_ty.clone(),
                    ))
                });
            match res {
                Ok(init) => {
                    self.scope.names.insert(
                        target,
                        Name::RecurrenceInit {
                            ty,
                            decl,
                            init,
                            time_axis,
                        },
                    );
                }
                Err(err) => {
                    self.restore_names(vec![(plate_var.to_owned(), shadowed)]);
                    return self.refuse_name(&target, err).map(|()| true);
                }
            }
        }
        self.restore_names(vec![(plate_var.to_owned(), shadowed)]);
        Ok(true)
    }
}
