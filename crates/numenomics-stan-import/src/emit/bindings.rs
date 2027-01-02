use super::syntax::{
    Writes, all_writes_are_mutable_local, count_ident_reads_before_overwrite, expr_mentions_ident,
    extract_2d_static_init_slot, extract_self_add, has_2d_recurrence_loop_for,
    has_recurrence_loop_for, has_unsupported_writes, is_one, is_recurrence_in_rest, is_softmax,
    is_static_element_build, literal_int_index, match_2d_whole_slice_init, redeclared,
};
use super::{
    Accumulator, Block, Emitter, Frame, Leaf, LeafKind, LocalMeta, Res, check_counted, check_name,
};
use crate::StanImportError;
use crate::ast::{StanBaseType, StanDecl, StanExpr, StanIndex, StanStmt};
use crate::expr::{BinOp, Expr, Node, Plate, Scalar, Ty, VarKind};
use crate::range::{Need, Range};
use crate::refusal::{Refusal, refuse};
use crate::translate::{Name, assign};
use std::collections::BTreeSet;
use std::fmt::Write;

impl Emitter {
    pub(super) fn is_loop_var(&self, name: &str) -> bool {
        self.loops.iter().any(|f| f.plate.var == name)
    }

    pub(super) fn new_frame(&mut self, plate: Plate) -> Frame {
        self.next_frame += 1;
        Frame {
            plate,
            id: self.next_frame,
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn declaration(&mut self, decl: &StanDecl, rest: &[StanStmt]) -> Res<()> {
        let name = &decl.name;
        if self.is_loop_var(name) {
            return Err(redeclared(name, decl.line));
        }
        let writes = Writes::of(name, rest);
        if let Some(init) = &decl.init
            && self.block == Block::TransformedData
            && self.scope.dims.is_alias(name)
            && writes.total() == 0
        {
            check_name(name).map_err(|r| r.at(decl.line))?;
            // The name may already belong to the dimension it sizes.
            match self.scope.expr(init, decl.line) {
                Ok(value) => {
                    self.scope.names.insert(name.clone(), Name::Value(value));
                }
                Err(err) => self.refuse_name(name, err)?,
            }
            return Ok(());
        }
        if decl.ty.base == StanBaseType::Real
            && decl.ty.is_scalar()
            && !decl.ty.is_constrained()
            && writes.assigned == 0
            && writes.index_accumulated == 0
            && (writes.accumulated > 0
                || (self.block == Block::TransformedParameters
                    && self.model_accumulators.contains(name)))
        {
            self.scope.names.insert(name.clone(), Name::Accumulator);
            let terms = match &decl.init {
                Some(init) => self.target_terms(init, decl.line)?,
                None => Vec::new(),
            };
            let accumulator = Accumulator {
                terms,
                counted: 0,
                line: decl.line,
            };
            if let Some(previous) = self.accumulated.insert(name.clone(), accumulator) {
                check_counted(name, &previous)?;
            }
            return Ok(());
        }
        let is_recurrence = writes.assigned >= 2
            && writes.accumulated == 0
            && writes.index_accumulated == 0
            && !has_unsupported_writes(name, rest)
            && decl.init.is_none()
            && self.loops.is_empty()
            && is_recurrence_in_rest(name, rest);
        let static_build_len = if !is_recurrence
            && decl.init.is_none()
            && writes.accumulated == 0
            && writes.assigned >= 2
            && !has_unsupported_writes(name, rest)
        {
            self.scope.declared_type(decl).ok().and_then(|ty| {
                let last_dim = ty.dims().last()?.clone();
                let k = self.scope.dims.static_size(&last_dim)?;
                (writes.assigned == k && is_static_element_build(name, k, rest)).then_some(k)
            })
        } else {
            None
        };
        let rank = decl.ty.array_dims.len() + decl.ty.type_dims.len();
        let is_ssa_reassign = !is_recurrence
            && static_build_len.is_none()
            && writes.total() >= 1
            && !has_unsupported_writes(name, rest)
            && all_writes_are_mutable_local(name, rank, decl.init.is_some(), rest);
        let is_index_accum = decl.init.is_some()
            && writes.assigned == 0
            && writes.accumulated == 0
            && writes.index_accumulated >= 1
            && !has_unsupported_writes(name, rest);
        if writes.total() + usize::from(decl.init.is_some()) > 1
            && !is_recurrence
            && static_build_len.is_none()
            && !is_ssa_reassign
            && !is_index_accum
        {
            // The construct around the writes explains more than their number.
            for stmt in rest {
                if let StanStmt::Unsupported {
                    construct,
                    hint,
                    body,
                    line,
                } = stmt
                    && Writes::of(name, body).total() > 0
                {
                    return self.refuse_name(name, Refusal::new(*construct, *hint).at(*line));
                }
            }
            let refusal = Refusal::new(
                format!("reassignment of {name}"),
                "`.num` bindings are immutable; write the final value as one expression",
            );
            return self.refuse_name(name, refusal.at(decl.line));
        }
        let ty = check_name(name)
            .map_err(|r| r.at(decl.line))
            .and_then(|()| self.scope.declared_type(decl));
        match ty {
            Ok(ty) => {
                let depth = self.loops.len();
                if is_ssa_reassign || is_index_accum {
                    self.locals_meta.insert(
                        name.clone(),
                        LocalMeta {
                            ty: ty.clone(),
                            depth,
                            decl: Box::new(decl.clone()),
                            version: 0,
                        },
                    );
                } else {
                    self.locals_meta.remove(name);
                }
                let entry = if let Some(static_len) = static_build_len {
                    Name::StaticBuild {
                        ty,
                        depth,
                        decl: Box::new(decl.clone()),
                        static_len,
                        loop_vars: None,
                        elems: vec![None; static_len],
                    }
                } else {
                    Name::Declared {
                        ty,
                        depth,
                        decl: Box::new(decl.clone()),
                    }
                };
                self.scope.names.insert(name.clone(), entry);
            }
            Err(err) => return self.refuse_name(name, err),
        }
        match &decl.init {
            Some(init) => self.assignment(name, &[], init, decl.line, rest),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn assignment(
        &mut self,
        target: &str,
        indices: &[StanIndex],
        value: &StanExpr,
        line: usize,
        rest: &[StanStmt],
    ) -> Res<()> {
        if self.loops.is_empty()
            && let [StanIndex::At(idx)] = indices
            && is_one(idx)
            && has_recurrence_loop_for(target, rest)
            && let Some(Name::Declared { ty, depth: 0, decl }) =
                self.scope.names.get(target).cloned()
            && ty.dims().len() == 1
        {
            let res = self
                .scope
                .expr(value, line)
                .and_then(|v| assign(&ty.first_removed(), v).map_err(|r| r.at(line)));
            match res {
                Ok(init) => {
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::RecurrenceInit {
                            ty,
                            decl,
                            init,
                            time_axis: 0,
                        },
                    );
                    return Ok(());
                }
                Err(err) => return self.refuse_name(target, err),
            }
        }
        // 2D recurrence whole-slice initialization at `t = 1`:
        // `state[1] = init_vec;`, `state[1, :] = init_vec;`, or `adstock[:, 1] = init_vec;`.
        if self.loops.is_empty()
            && let Some(time_axis) = match_2d_whole_slice_init(indices)
            && has_2d_recurrence_loop_for(target, rest) == Some(time_axis)
            && let Some(Name::Declared { ty, depth: 0, decl }) =
                self.scope.names.get(target).cloned()
            && ty.dims().len() == 2
        {
            let other_dim = ty.dims()[1 - time_axis].clone();
            let carry_ty = Ty::vector(other_dim);
            let res = self
                .scope
                .expr(value, line)
                .and_then(|v| assign(&carry_ty, v).map_err(|r| r.at(line)));
            match res {
                Ok(init) => {
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::RecurrenceInit {
                            ty,
                            decl,
                            init,
                            time_axis,
                        },
                    );
                    return Ok(());
                }
                Err(err) => return self.refuse_name(target, err),
            }
        }
        // 2D recurrence static-channel initialization at `t = 1`:
        // `state[1, 1] = x0; state[1, 2] = y0; state[1, 3] = z0;` (or `[k, 1]`).
        if self.loops.is_empty() {
            let partial_state = match self.scope.names.get(target).cloned() {
                Some(Name::RecurrenceInitPartial {
                    ty,
                    decl,
                    time_axis,
                    static_len,
                    elems,
                }) => Some((ty, decl, time_axis, static_len, elems)),
                Some(Name::Declared { ty, depth: 0, decl })
                    if ty.dims().len() == 2
                        && let Some(time_axis) = has_2d_recurrence_loop_for(target, rest)
                        && let Some(static_len) =
                            self.scope.dims.static_size(&ty.dims()[1 - time_axis])
                        && extract_2d_static_init_slot(indices, time_axis).is_some() =>
                {
                    Some((ty, decl, time_axis, static_len, vec![None; static_len]))
                }
                _ => None,
            };
            if let Some((ty, decl, time_axis, static_len, mut elems)) = partial_state {
                let at = |r: Refusal| r.at(line);
                let res: Res<Option<Expr>> = (|| {
                    let Some(one_based) = extract_2d_static_init_slot(indices, time_axis) else {
                        return refuse(
                            format!("invalid recurrence initialization of {target}"),
                            "initialize every static channel at `t = 1` with a literal 1-based index",
                        )
                        .map_err(at);
                    };
                    let Some(slot) = usize::try_from(one_based - 1)
                        .ok()
                        .filter(|&s| s < static_len)
                    else {
                        return refuse(
                            "out-of-bounds static index",
                            "channel index exceeds the declared static size",
                        )
                        .map_err(at);
                    };
                    if elems[slot].is_some() {
                        return refuse(
                            format!("reassignment of {target}"),
                            "each static channel must be initialized at most once at `t = 1`",
                        )
                        .map_err(at);
                    }
                    let elem_ty = ty.first_removed().first_removed();
                    let raw = self.scope.expr(value, line)?;
                    let val = assign(&elem_ty, raw).map_err(at)?;
                    elems[slot] = Some(val);
                    if elems.iter().all(Option::is_some) {
                        let other_dim = ty.dims()[1 - time_axis].clone();
                        let all_elems: Vec<Expr> = elems.into_iter().flatten().collect();
                        Ok(Some(Expr::new(
                            Node::VecLit(all_elems),
                            Ty::vector(other_dim),
                        )))
                    } else {
                        self.scope.names.insert(
                            target.to_owned(),
                            Name::RecurrenceInitPartial {
                                ty: ty.clone(),
                                decl: decl.clone(),
                                time_axis,
                                static_len,
                                elems,
                            },
                        );
                        Ok(None)
                    }
                })();
                return match res {
                    Ok(Some(init)) => {
                        self.scope.names.insert(
                            target.to_owned(),
                            Name::RecurrenceInit {
                                ty,
                                decl,
                                init,
                                time_axis,
                            },
                        );
                        Ok(())
                    }
                    Ok(None) => Ok(()),
                    Err(err) => self.refuse_name(target, err),
                };
            }
        }
        if let Some(Name::StaticBuild {
            ty,
            depth,
            decl,
            static_len,
            mut loop_vars,
            mut elems,
        }) = self.scope.names.get(target).cloned()
        {
            let at = |r: Refusal| r.at(line);
            let res: Res<Option<(Expr, Range)>> = (|| {
                let Some((last_idx, lead_indices)) = indices.split_last() else {
                    return refuse(
                        "partial or repeated assignment",
                        "assign every static element once",
                    )
                    .map_err(at);
                };
                let StanIndex::At(lit_expr) = last_idx else {
                    return refuse(
                        "partial or repeated assignment",
                        "assign every static element with a literal 1-based index",
                    )
                    .map_err(at);
                };
                let Some(slot_one_based) = literal_int_index(lit_expr) else {
                    return refuse(
                        "partial or repeated assignment",
                        "assign every static element with a literal 1-based index",
                    )
                    .map_err(at);
                };
                let Some(slot) = usize::try_from(slot_one_based - 1)
                    .ok()
                    .filter(|&s| s < static_len)
                else {
                    return refuse("out-of-bounds static index", "index exceeds static size")
                        .map_err(at);
                };
                if elems[slot].is_some() {
                    return refuse(
                        format!("reassignment of {target}"),
                        "each static element must be assigned at most once",
                    )
                    .map_err(at);
                }
                let mut vars = Vec::with_capacity(lead_indices.len());
                for idx in lead_indices {
                    let plate = match idx {
                        StanIndex::At(e) => match self.scope.expr(e, line)?.node {
                            Node::Plate(p) => Some(p),
                            _ => None,
                        },
                        StanIndex::All | StanIndex::Range { .. } => None,
                    };
                    let Some(p) = plate else {
                        return refuse(
                            "partial or repeated assignment",
                            "leading indices of a static element build must be loop variables",
                        )
                        .map_err(at);
                    };
                    vars.push(p);
                }
                let enclosing: BTreeSet<&Plate> =
                    self.loops[depth..].iter().map(|f| &f.plate).collect();
                if vars.len() != enclosing.len()
                    || vars.iter().collect::<BTreeSet<_>>() != enclosing
                {
                    return refuse(
                        "partial or repeated assignment",
                        "all static element assignments must share the same enclosing loops",
                    )
                    .map_err(at);
                }
                let dims = ty.dims();
                if vars.len() + 1 != dims.len() || vars.iter().zip(&dims).any(|(v, d)| v.dim != *d)
                {
                    return refuse(
                        "loop over a different size",
                        "the loop must run over the size the variable is declared with",
                    )
                    .map_err(at);
                }
                if let Some(prev) = &loop_vars
                    && prev != &vars
                {
                    return refuse(
                        "partial or repeated assignment",
                        "all static element assignments must use the same loop order",
                    )
                    .map_err(at);
                }
                loop_vars = Some(vars.clone());
                let mut elem_ty = ty.clone();
                for _ in 0..=vars.len() {
                    elem_ty = elem_ty.first_removed();
                }
                let val = self.scope.expr(value, line)?;
                let val = assign(&elem_ty, val).map_err(at)?;
                elems[slot] = Some(val);

                if elems.iter().all(Option::is_some) {
                    let all_elems: Vec<Expr> = elems.into_iter().flatten().collect();
                    let mut vec_ty = ty.clone();
                    for _ in &vars {
                        vec_ty = vec_ty.first_removed();
                    }
                    let vec_lit = Expr::new(Node::VecLit(all_elems), vec_ty);
                    let built = if vars.is_empty() {
                        vec_lit
                    } else {
                        let mut unique = Vec::new();
                        let mut renames = Vec::new();
                        for plate in vars {
                            let mut fresh = self.new_frame(plate.clone());
                            let _ = write!(fresh.plate.var, "#{}", fresh.id);
                            renames.push((plate, Expr::plate(&fresh.plate)));
                            unique.push(fresh.plate);
                        }
                        Expr::new(
                            Node::Comp {
                                vars: unique,
                                body: Box::new(vec_lit.replace_plates(&renames).map_err(at)?),
                            },
                            ty.clone(),
                        )
                    };
                    let range = self.enforced_range(&decl, &built)?;
                    Ok(Some((built, range)))
                } else {
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::StaticBuild {
                            ty,
                            depth,
                            decl,
                            static_len,
                            loop_vars,
                            elems,
                        },
                    );
                    Ok(None)
                }
            })();
            return match res {
                Ok(Some((built, range))) => {
                    // Bind at the declaration's loop depth (outside the current build loops if declared outside).
                    let saved_loops = self.loops.split_off(depth);
                    self.bind(target, built, range, line);
                    self.loops.extend(saved_loops);
                    Ok(())
                }
                Ok(None) => Ok(()),
                Err(err) => self.refuse_name(target, err),
            };
        }
        if indices.is_empty()
            && matches!(self.scope.names.get(target), Some(Name::Accumulator))
            && let Some(added) = extract_self_add(target, value)
        {
            let terms = self.target_terms(added, line)?;
            let accumulator = self.accumulated.entry(target.to_owned()).or_default();
            accumulator.terms.extend(terms);
            accumulator.line = line;
            return Ok(());
        }
        // Declarative 1D scatter update: `Yl[Jmi] = Ymi;` (or `Yl[k] = val;`) on an initialized
        // 1D local vector/array -> `Yl_2 = scatter(Yl, Jmi, Ymi)`.
        if let [StanIndex::At(idx_stan)] = indices
            && let Some(Name::Value(prev)) = self.scope.names.get(target).cloned()
            && let Some(meta) = self.locals_meta.get(target).cloned()
            && meta.depth == self.loops.len()
            && meta.ty.rank() == 1
        {
            let at = |r: Refusal| r.at(line);
            let res: Res<(Expr, Range)> = (|| {
                let idx = self.scope.expr(idx_stan, line)?;
                if idx.ty.scalar != Scalar::Int || idx.ty.rank() > 1 || idx.depends_on_param() {
                    return refuse(
                        format!("scatter index on {target}"),
                        "scatter indices must be a parameter-free integer or 1D integer data array",
                    )
                    .map_err(at);
                }
                let raw_val = self.scope.expr(value, line)?;
                if raw_val.ty.dims() != idx.ty.dims() {
                    return refuse(
                        format!("scatter value shape on {target}"),
                        "assigned values must match the length of the index array",
                    )
                    .map_err(at);
                }
                let val = raw_val.promote_scalar(meta.ty.scalar).map_err(at)?;
                let scattered =
                    Expr::new(Node::Call("scatter", vec![prev, idx, val]), meta.ty.clone());
                let range = self.check_or_defer_constraint(&meta.decl, &scattered)?;
                Ok((scattered, range))
            })();
            return match res {
                Ok((scattered, range)) => {
                    self.partial.retain(|(n, _)| n != target);
                    let next_ver = meta.version + 1;
                    if let Some(m) = self.locals_meta.get_mut(target) {
                        m.version = next_ver;
                    }
                    let ssa_name = self.fresh_ssa_name(target, next_ver);
                    self.bind_as(target, &ssa_name, scattered, range, line);
                    Ok(())
                }
                Err(err) => self.refuse_name(target, err),
            };
        }
        if indices.is_empty()
            && matches!(self.scope.names.get(target), Some(Name::Value(_)))
            && let Some(meta) = self.locals_meta.get(target).cloned()
            && meta.depth == self.loops.len()
        {
            let res = self
                .scope
                .expr(value, line)
                .and_then(|v| assign(&meta.ty, v).map_err(|r| r.at(line)))
                .and_then(|v| {
                    let range = self.check_or_defer_constraint(&meta.decl, &v)?;
                    Ok((v, range))
                });
            return match res {
                Ok((val, range)) => {
                    // If the previous version of `target` was partial and never read before
                    // being overwritten, refuse now rather than letting reads of the new
                    // version hide the unread partial definition.
                    if let Some(pos) = self.partial.iter().rposition(|(n, _)| n == target) {
                        let prev = self.partial.remove(pos);
                        self.check_read(&prev)?;
                    }
                    let next_ver = meta.version + 1;
                    if let Some(m) = self.locals_meta.get_mut(target) {
                        m.version = next_ver;
                    }
                    let ssa_name = self.fresh_ssa_name(target, next_ver);
                    self.bind_as(target, &ssa_name, val, range, line);
                    Ok(())
                }
                Err(err) => self.refuse_name(target, err),
            };
        }
        // Single-iteration indexed loop-body SSA assignment (`p[i] = ...; p[i] = inv_logit(p[i]);`,
        // nested 2D `lambdaAB[i, j] = ...;`, or updating a pre-initialized container in a loop).
        if !indices.is_empty() {
            let is_loop_ssa = match self.scope.names.get(target) {
                Some(Name::LoopElement { .. }) => true,
                Some(Name::Declared { depth, .. }) => self.loops.len() > *depth,
                Some(Name::Value(_)) => self
                    .locals_meta
                    .get(target)
                    .is_some_and(|meta| self.loops.len() > meta.depth),
                _ => false,
            };
            if is_loop_ssa {
                return self.assign_loop_element(target, indices, value, line, rest);
            }
        }
        let result = match self.scope.names.get(target).cloned() {
            Some(Name::Declared { ty, depth, decl }) => self
                .assigned_value(&ty, depth, indices, value, line)
                .and_then(|value| {
                    let range = self.check_or_defer_constraint(&decl, &value)?;
                    Ok((value, range))
                }),
            Some(Name::Refused(_)) => return Ok(()),
            Some(_) => refuse(
                format!("reassignment of {target}"),
                "`.num` bindings are immutable; write the final value as one expression",
            )
            .map_err(|r| r.at(line)),
            None => Err(StanImportError::Parse {
                line,
                message: format!("assignment to undeclared `{target}`"),
            }),
        };
        match result {
            Ok((value, range)) => {
                self.bind(target, value, range, line);
                Ok(())
            }
            Err(err) => self.refuse_name(target, err),
        }
    }

    fn resolve_loop_write_vars(
        &mut self,
        ty: &Ty,
        decl_depth: usize,
        indices: &[StanIndex],
        line: usize,
    ) -> Res<(Vec<Plate>, Ty)> {
        let at = |r: Refusal| r.at(line);
        let mut vars = Vec::with_capacity(indices.len());
        for index in indices {
            let plate = match index {
                StanIndex::At(idx) => match self.scope.expr(idx, line)?.node {
                    Node::Plate(p) => Some(p),
                    _ => None,
                },
                StanIndex::All | StanIndex::Range { .. } => None,
            };
            vars.push(plate);
        }
        let vars: Option<Vec<Plate>> = vars.into_iter().collect();
        let enclosing: BTreeSet<&Plate> =
            self.loops[decl_depth..].iter().map(|f| &f.plate).collect();
        let covers_loops = |vars: &Vec<Plate>| {
            !vars.is_empty()
                && vars.len() == enclosing.len()
                && vars.iter().collect::<BTreeSet<_>>() == enclosing
        };
        let Some(vars) = vars.filter(covers_loops) else {
            return refuse(
                "partial or repeated assignment",
                "assign the whole variable once, or every element once in a loop over its full size",
            )
            .map_err(at);
        };
        let dims = ty.dims();
        if vars.len() > dims.len() || vars.iter().zip(&dims).any(|(v, d)| v.dim != *d) {
            return refuse(
                "loop over a different size",
                "the loop must run over the size the variable is declared with",
            )
            .map_err(at);
        }
        let mut elem_ty = ty.clone();
        for _ in &vars {
            elem_ty = elem_ty.first_removed();
        }
        Ok((vars, elem_ty))
    }

    fn maybe_wrap_loop_local(
        &mut self,
        target: &str,
        value: Expr,
        version: usize,
        rest: &[StanStmt],
    ) -> Expr {
        let structural = value.is_covariance() || matches!(value.node, Node::Cholesky(_));
        let atomic = matches!(
            value.node,
            Node::Int(_)
                | Node::Real(_)
                | Node::Var { .. }
                | Node::Plate(_)
                | Node::DimSize(_)
                | Node::Local { .. }
        );
        if self.block == Block::GeneratedQuantities
            || structural
            || atomic
            || !value.is_defined(Need::EveryDraw)
            || count_ident_reads_before_overwrite(target, rest) < 2
        {
            return value;
        }
        let ty = value.ty.clone();
        let local_name = self.fresh_ssa_name(target, version);
        Expr::new(
            Node::Local {
                name: local_name,
                def: Box::new(value),
            },
            ty,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn assign_loop_element(
        &mut self,
        target: &str,
        indices: &[StanIndex],
        value: &StanExpr,
        line: usize,
        rest: &[StanStmt],
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        let res: Res<()> = (|| match self.scope.names.get(target).cloned() {
            Some(Name::LoopElement {
                ty,
                decl_depth,
                vars,
                closed,
                elem: prev_elem,
                decl,
                line: prev_line,
                version,
                ..
            }) => {
                let (write_vars, elem_ty) =
                    self.resolve_loop_write_vars(&ty, decl_depth, indices, line)?;
                let open_vars: Vec<&Plate> = vars
                    .iter()
                    .zip(&closed)
                    .filter_map(|(v, c)| c.is_none().then_some(v))
                    .collect();
                let open_at_prefix = closed.iter().take(write_vars.len()).all(Option::is_none);
                if !open_at_prefix
                    || open_vars.len() != write_vars.len()
                    || open_vars.iter().zip(&write_vars).any(|(a, b)| *a != b)
                {
                    return refuse(
                        format!("mismatched loop index on {target}"),
                        "sequential updates in a loop must target the exact same loop-index key",
                    )
                    .map_err(at);
                }
                let raw = self.scope.expr(value, line)?;
                let new_elem = assign(&elem_ty, raw).map_err(at)?;
                let was_read_now = matches!(
                    self.scope.names.get(target),
                    Some(Name::LoopElement { was_read: true, .. })
                );
                if self.block != Block::GeneratedQuantities
                    && prev_elem.depends_on_param()
                    && !prev_elem.is_defined(Need::EveryDraw)
                    && !was_read_now
                {
                    return refuse(
                            format!("unused variable {target} that may be undefined"),
                            "its definition fails for some draws, and nothing reads it; remove it, or move it to `generated quantities`",
                        )
                        .map_err(|r| r.at(prev_line));
                }
                let next_ver = version + 1;
                let new_elem = self.maybe_wrap_loop_local(target, new_elem, next_ver, rest);
                let closed = vec![None; write_vars.len()];
                self.scope.names.insert(
                    target.to_owned(),
                    Name::LoopElement {
                        ty,
                        decl_depth,
                        vars: write_vars,
                        closed,
                        elem: new_elem,
                        decl,
                        line,
                        version: next_ver,
                        rng_consumed: false,
                        was_read: false,
                    },
                );
                Ok(())
            }
            Some(Name::Declared { ty, depth, decl }) => {
                let (vars, elem_ty) = self.resolve_loop_write_vars(&ty, depth, indices, line)?;
                let raw = self.scope.expr(value, line)?;
                let elem = assign(&elem_ty, raw).map_err(at)?;
                let elem = self.maybe_wrap_loop_local(target, elem, 0, rest);
                let closed = vec![None; vars.len()];
                self.scope.names.insert(
                    target.to_owned(),
                    Name::LoopElement {
                        ty,
                        decl_depth: depth,
                        vars,
                        closed,
                        elem,
                        decl,
                        line,
                        version: 0,
                        rng_consumed: false,
                        was_read: false,
                    },
                );
                Ok(())
            }
            Some(Name::Value(_)) => {
                let Some(meta) = self.locals_meta.get(target).cloned() else {
                    return refuse(
                        format!("reassignment of {target}"),
                        "`.num` bindings are immutable; write the final value as one expression",
                    )
                    .map_err(at);
                };
                let (vars, elem_ty) =
                    self.resolve_loop_write_vars(&meta.ty, meta.depth, indices, line)?;
                let raw = self.scope.expr(value, line)?;
                if let Some(pos) = self.partial.iter().rposition(|(n, _)| n == target) {
                    let prev = self.partial.remove(pos);
                    self.check_read(&prev)?;
                }
                let elem = assign(&elem_ty, raw).map_err(at)?;
                let next_ver = meta.version + 1;
                let elem = self.maybe_wrap_loop_local(target, elem, next_ver, rest);
                let closed = vec![None; vars.len()];
                self.scope.names.insert(
                    target.to_owned(),
                    Name::LoopElement {
                        ty: meta.ty,
                        decl_depth: meta.depth,
                        vars,
                        closed,
                        elem,
                        decl: meta.decl,
                        line,
                        version: next_ver,
                        rng_consumed: false,
                        was_read: false,
                    },
                );
                Ok(())
            }
            _ => unreachable!("assign_loop_element called only for loop SSA states"),
        })();
        match res {
            Ok(()) => Ok(()),
            Err(err) => self.refuse_name(target, err),
        }
    }

    /// Abstracts `closing_plate` out of any active `Name::LoopElement` entries as a `for` loop
    /// exits, finalizing each container into `Name::Value(Node::Comp { ... })` once all of its
    /// loop indices have closed back to its declaration depth.
    #[allow(clippy::too_many_lines)]
    pub(super) fn finalize_loop_elements(&mut self, closing_plate: &Plate) -> Res<()> {
        let targets: Vec<String> = self
            .scope
            .names
            .iter()
            .filter_map(|(name, entry)| match entry {
                Name::LoopElement { vars, closed, .. }
                    if vars
                        .iter()
                        .zip(closed)
                        .any(|(v, c)| *v == *closing_plate && c.is_none()) =>
                {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();

        for name in targets {
            let Some(Name::LoopElement {
                ty,
                decl_depth,
                vars,
                mut closed,
                elem,
                decl,
                line,
                version,
                rng_consumed,
                was_read,
            }) = self.scope.names.remove(&name)
            else {
                continue;
            };
            let at = |r: Refusal| r.at(line);
            let axis = vars
                .iter()
                .zip(&closed)
                .position(|(v, c)| *v == *closing_plate && c.is_none())
                .expect("filtered for open closing_plate");
            let mut fresh = self.new_frame(closing_plate.clone());
            let _ = write!(fresh.plate.var, "#{}", fresh.id);
            let elem = match elem
                .replace_plates(&[(closing_plate.clone(), Expr::plate(&fresh.plate))])
                .map_err(at)
            {
                Ok(e) => e,
                Err(err) => {
                    self.refuse_name(&name, err)?;
                    continue;
                }
            };
            closed[axis] = Some(fresh.plate);
            if closed.iter().all(Option::is_some) {
                let comp_vars: Vec<Plate> = closed.into_iter().flatten().collect();
                let comp = Expr::new(
                    Node::Comp {
                        vars: comp_vars,
                        body: Box::new(elem),
                    },
                    ty,
                );
                if self.block == Block::GeneratedQuantities
                    && comp.has_rng()
                    && rng_consumed
                    && self.gq_names.contains(&name)
                {
                    let err = Refusal::new(
                        format!("reuse of random generated quantity `{name}`"),
                        "each `.num` `emit` draws independently; compute derived summaries of posterior predictive draws after sampling",
                    )
                    .at(line);
                    self.refuse_name(&name, err)?;
                    continue;
                }
                if self.loops.len() == decl_depth
                    && let Err(err) = self.check_or_defer_constraint(&decl, &comp)
                {
                    self.refuse_name(&name, err)?;
                    continue;
                }
                if self.block != Block::GeneratedQuantities
                    && comp.depends_on_param()
                    && !comp.is_defined(Need::EveryDraw)
                {
                    self.scope.reads.remove(&name);
                    self.partial.push((name.clone(), line));
                }
                if self.block == Block::GeneratedQuantities && comp.has_rng() {
                    if self.gq_names.contains(&name) {
                        self.scope.rng_gq_vars.insert(name.clone());
                    } else {
                        self.scope.rng_local_vars.insert(name.clone());
                        if rng_consumed {
                            self.scope.rng_local_consumed.insert(name.clone());
                        } else {
                            self.scope.rng_local_consumed.remove(&name);
                        }
                    }
                }
                if let Some(m) = self.locals_meta.get_mut(&name) {
                    m.version = version;
                }
                self.scope.names.insert(name, Name::Value(comp));
            } else {
                self.scope.names.insert(
                    name,
                    Name::LoopElement {
                        ty,
                        decl_depth,
                        vars,
                        closed,
                        elem,
                        decl,
                        line,
                        version,
                        rng_consumed,
                        was_read,
                    },
                );
            }
        }
        Ok(())
    }

    /// Lowers `lps[k] += expr;` inside a full loop over an initialized or in-loop-assigned
    /// container (e.g. `vector[K] lps = log_w; for (k in 1:K) lps[k] += ...;` or
    /// `p[i] = a; p[i] += b * x[i];`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn index_plus_eq(
        &mut self,
        target: &str,
        indices: &[StanIndex],
        value: &StanExpr,
        line: usize,
        rest: &[StanStmt],
    ) -> Res<()> {
        let at = |r: Refusal| r.at(line);
        if matches!(self.scope.names.get(target), Some(Name::Refused(_))) {
            return Ok(());
        }
        let res: Res<()> = (|| {
            if expr_mentions_ident(value, target) {
                return refuse(
                    format!("self-referential indexed += on {target}"),
                    "the right-hand side of `lps[k] += ...` cannot read `lps`",
                )
                .map_err(at);
            }
            match self.scope.names.get(target).cloned() {
                Some(Name::LoopElement {
                    ty,
                    decl_depth,
                    vars,
                    closed,
                    elem: prev_elem,
                    decl,
                    version,
                    rng_consumed,
                    ..
                }) => {
                    let (write_vars, elem_ty) =
                        self.resolve_loop_write_vars(&ty, decl_depth, indices, line)?;
                    let open_vars: Vec<&Plate> = vars
                        .iter()
                        .zip(&closed)
                        .filter_map(|(v, c)| c.is_none().then_some(v))
                        .collect();
                    let open_at_prefix = closed.iter().take(write_vars.len()).all(Option::is_none);
                    if !open_at_prefix
                        || open_vars.len() != write_vars.len()
                        || open_vars.iter().zip(&write_vars).any(|(a, b)| *a != b)
                    {
                        return refuse(
                            format!("mismatched loop index on {target}"),
                            "sequential updates in a loop must target the exact same loop-index key",
                        )
                        .map_err(at);
                    }
                    if self.block == Block::GeneratedQuantities
                        && prev_elem.has_rng()
                        && rng_consumed
                    {
                        return refuse(
                            format!("reuse of random variable `{target}`"),
                            "a container element holding a `*_rng` draw cannot be substituted more than once in `.num` `emit`, as each substitution would draw independently",
                        )
                        .map_err(at);
                    }
                    if let Some(Name::LoopElement {
                        rng_consumed: rc,
                        was_read,
                        ..
                    }) = self.scope.names.get_mut(target)
                    {
                        *was_read = true;
                        if self.block == Block::GeneratedQuantities && prev_elem.has_rng() {
                            *rc = true;
                        }
                    }
                    self.scope.reads.insert(target.to_owned());
                    let rhs = self.scope.expr(value, line)?;
                    let sum = Expr::bin(BinOp::Add, prev_elem, rhs).map_err(at)?;
                    let new_elem = assign(&elem_ty, sum).map_err(at)?;
                    let next_ver = version + 1;
                    let new_elem = self.maybe_wrap_loop_local(target, new_elem, next_ver, rest);
                    let closed = vec![None; write_vars.len()];
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::LoopElement {
                            ty,
                            decl_depth,
                            vars: write_vars,
                            closed,
                            elem: new_elem,
                            decl,
                            line,
                            version: next_ver,
                            rng_consumed: false,
                            was_read: false,
                        },
                    );
                    Ok(())
                }
                Some(Name::Value(prev)) => {
                    let Some(meta) = self.locals_meta.get(target).cloned() else {
                        return refuse(
                            format!("indexed += on {target}"),
                            "initialize the local container before updating its elements in a loop",
                        )
                        .map_err(at);
                    };
                    if self.loops.len() <= meta.depth {
                        return refuse(
                            format!("partial or unlooped indexed += on {target}"),
                            "update every element once in a `for` loop over the container's full size",
                        )
                        .map_err(at);
                    }
                    let (vars, elem_ty) =
                        self.resolve_loop_write_vars(&meta.ty, meta.depth, indices, line)?;
                    if self.block == Block::GeneratedQuantities
                        && self.scope.rng_gq_vars.contains(target)
                    {
                        return refuse(
                            format!("reuse of random generated quantity `{target}`"),
                            "each `.num` `emit` draws independently; compute derived summaries of posterior predictive draws after sampling",
                        )
                        .map_err(at);
                    }
                    let prev_base = match prev.node {
                        Node::Local { def, .. } => *def,
                        _ => prev,
                    };
                    let prev_elem = prev_base.at_plates(&vars).map_err(at)?;
                    self.scope.reads.insert(target.to_owned());
                    self.partial.retain(|(n, _)| n != target);
                    let rhs = self.scope.expr(value, line)?;
                    let sum = Expr::bin(BinOp::Add, prev_elem, rhs).map_err(at)?;
                    let new_elem = assign(&elem_ty, sum).map_err(at)?;
                    let next_ver = meta.version + 1;
                    let new_elem = self.maybe_wrap_loop_local(target, new_elem, next_ver, rest);
                    let closed = vec![None; vars.len()];
                    self.scope.names.insert(
                        target.to_owned(),
                        Name::LoopElement {
                            ty: meta.ty,
                            decl_depth: meta.depth,
                            vars,
                            closed,
                            elem: new_elem,
                            decl: meta.decl,
                            line,
                            version: next_ver,
                            rng_consumed: false,
                            was_read: false,
                        },
                    );
                    Ok(())
                }
                _ => refuse(
                    format!("indexed += on {target}"),
                    "initialize the container before updating every element once in a full loop",
                )
                .map_err(at),
            }
        })();
        match res {
            Ok(()) => Ok(()),
            Err(err) => self.refuse_name(target, err),
        }
    }

    /// Records a constrained `transformed parameters` assignment for end-of-block validation
    /// (matching Stan, which checks transformed-parameter constraints once at the end of the
    /// `transformed parameters` block rather than on intermediate SSA values). For non-`transformed
    /// parameters` blocks or loop-local constrained declarations, enforces the constraint immediately.
    pub(super) fn check_or_defer_constraint(
        &mut self,
        decl: &StanDecl,
        value: &Expr,
    ) -> Res<Range> {
        if self.block == Block::TransformedParameters {
            if !decl.ty.is_constrained() {
                return Ok(value.range());
            }
            if self.loops.is_empty() && self.if_guards.is_empty() {
                self.tp_final_values
                    .insert(decl.name.clone(), (decl.clone(), value.clone()));
                return Ok(value.range());
            }
            if !self.if_guards.is_empty() {
                // Inside a data-constant `if` branch; the merged value will be recorded after `if`.
                return Ok(value.range());
            }
        }
        self.enforced_range(decl, value)
    }

    /// Validates every constrained `transformed parameter` against its actual settled final value
    /// at the end of the `transformed parameters` block.
    pub(super) fn enforce_transformed_parameter_constraints(&mut self) -> Res<()> {
        let finals = std::mem::take(&mut self.tp_final_values);
        for (name, (decl, raw_val)) in finals {
            let range = self.enforced_range(&decl, &raw_val)?;
            if let Some(Name::Value(Expr {
                node: Node::Var {
                    range: var_range, ..
                },
                ..
            })) = self.scope.names.get_mut(&name)
            {
                *var_range = range;
            }
        }
        Ok(())
    }

    /// Validates any deferred constrained `transformed parameters` entries belonging to
    /// `branch_locals` before those locals leave scope (e.g. at the end of a const-folded `if (1)`).
    pub(super) fn enforce_tp_constraints_for(&mut self, locals: &BTreeSet<String>) -> Res<()> {
        for name in locals {
            if let Some((decl, raw_val)) = self.tp_final_values.remove(name) {
                self.enforced_range(&decl, &raw_val)?;
            }
        }
        Ok(())
    }

    /// Stan rejects a draw whose transformed parameter violates its declared
    /// constraint. `.num` has no such check, so the constraint must hold for
    /// every draw. Returns the range that the value then has.
    pub(super) fn enforced_range(&mut self, decl: &StanDecl, value: &Expr) -> Res<Range> {
        let known = value.range();
        if self.block == Block::GeneratedQuantities || !decl.ty.is_constrained() {
            return Ok(known);
        }
        let mut bounds = Vec::new();
        for bound in [&decl.ty.constraint.lower, &decl.ty.constraint.upper] {
            bounds.push(match bound {
                Some(bound) => Some(self.scope.expr(bound, decl.line)?),
                None => None,
            });
        }
        // Without parameters the check has the same result for every draw.
        if !value.depends_on_param() && !bounds.iter().flatten().any(Expr::depends_on_param) {
            return Ok(known.within(self.declared_range(decl)));
        }
        // NaN violates every constraint, so the range alone proves nothing.
        let defined = value.is_defined(Need::EveryDraw)
            && bounds
                .iter()
                .flatten()
                .all(|b| b.is_defined(Need::EveryDraw));
        let upper = bounds.pop().flatten();
        let lower = bounds.pop().flatten();
        let holds = match decl.ty.base {
            StanBaseType::Simplex => is_softmax(value),
            StanBaseType::Ordered
            | StanBaseType::PositiveOrdered
            | StanBaseType::SumToZeroVector
            | StanBaseType::UnitVector
            | StanBaseType::CholeskyFactorCorr
            | StanBaseType::CovMatrix
            | StanBaseType::CorrMatrix
            | StanBaseType::CholeskyFactorCov => false,
            _ => {
                lower.is_none_or(|lo| known.lo >= lo.range().hi)
                    && upper.is_none_or(|hi| known.hi <= hi.range().lo)
            }
        };
        if defined && holds {
            return Ok(known);
        }
        refuse(
            format!("constraint on transformed parameter {}", decl.name),
            "Stan rejects draws that violate it, and `.num` has no such check; remove the constraint if it always holds, or give the parameters bounds that imply it",
        )
        .map_err(|r| r.at(decl.line))
    }

    fn assigned_value(
        &mut self,
        ty: &Ty,
        depth: usize,
        indices: &[StanIndex],
        value: &StanExpr,
        line: usize,
    ) -> Res<Expr> {
        let at = |r: Refusal| r.at(line);
        let mut vars = Vec::new();
        for index in indices {
            let plate = match index {
                StanIndex::At(idx) => match self.scope.expr(idx, line)?.node {
                    Node::Plate(p) => Some(p),
                    _ => None,
                },
                StanIndex::All | StanIndex::Range { .. } => None,
            };
            vars.push(plate);
        }
        let vars: Option<Vec<Plate>> = vars.into_iter().collect();
        let enclosing: BTreeSet<&Plate> = self.loops[depth..].iter().map(|f| &f.plate).collect();
        let covers_loops = |vars: &Vec<Plate>| {
            vars.len() == enclosing.len() && vars.iter().collect::<BTreeSet<_>>() == enclosing
        };
        let Some(vars) = vars.filter(covers_loops) else {
            return refuse(
                "partial or repeated assignment",
                "assign the whole variable once, or every element once in a loop over its full size",
            )
            .map_err(at);
        };
        let dims = ty.dims();
        if vars.len() > dims.len() || vars.iter().zip(&dims).any(|(v, d)| v.dim != *d) {
            return refuse(
                "loop over a different size",
                "the loop must run over the size the variable is declared with",
            )
            .map_err(at);
        }
        let mut element = ty.clone();
        for _ in &vars {
            element = element.first_removed();
        }
        let body = self.scope.expr(value, line)?;
        let body = assign(&element, body).map_err(at)?;
        if vars.is_empty() {
            return Ok(body);
        }
        // Unique names keep nested containers from capturing each other's index.
        let mut unique = Vec::new();
        let mut renames = Vec::new();
        for plate in vars {
            let mut fresh = self.new_frame(plate.clone());
            let _ = write!(fresh.plate.var, "#{}", fresh.id);
            renames.push((plate, Expr::plate(&fresh.plate)));
            unique.push(fresh.plate);
        }
        let node = Node::Comp {
            vars: unique,
            body: Box::new(body.replace_plates(&renames).map_err(at)?),
        };
        Ok(Expr::new(node, ty.clone()))
    }

    /// Records that `name` has no `.num` form; using it is then an error.
    ///
    /// # Errors
    /// Statements that run for every draw may reject it or, in `_lp` functions,
    /// change `target`, so there an unused definition is an error too.
    pub(super) fn refuse_name(&mut self, name: &str, err: StanImportError) -> Res<()> {
        match self.block {
            Block::TransformedParameters | Block::Model => return Err(err),
            Block::TransformedData => self.omitted.push((name.to_owned(), err.clone())),
            Block::GeneratedQuantities => {}
        }
        self.scope.names.insert(name.to_owned(), Name::Refused(err));
        Ok(())
    }

    /// Makes `name` stand for `value`: as a `.num` binding when it has one,
    /// otherwise by substitution where it is used.
    pub(super) fn bind(&mut self, name: &str, value: Expr, range: Range, line: usize) {
        self.bind_as(name, name, value, range, line);
    }

    pub(super) fn fresh_ssa_name(&mut self, base: &str, mut version: usize) -> String {
        loop {
            let candidate = format!("{base}_{}", version + 1);
            if !self.idents.contains(&candidate)
                && !self.globals.contains(&candidate)
                && !self
                    .leaves
                    .iter()
                    .any(|l| l.defines() == Some(candidate.as_str()))
            {
                self.idents.insert(candidate.clone());
                return candidate;
            }
            version += 1;
        }
    }

    /// Binds Stan variable `stan_name` to `value`, emitting any `.num` binding under `emit_name`.
    pub(super) fn bind_as(
        &mut self,
        stan_name: &str,
        emit_name: &str,
        value: Expr,
        range: Range,
        line: usize,
    ) {
        if self.block != Block::GeneratedQuantities
            && value.depends_on_param()
            && !value.is_defined(Need::EveryDraw)
        {
            // Another loop or an earlier SSA version may have used `stan_name`.
            self.scope.reads.remove(stan_name);
            self.partial.push((stan_name.to_owned(), line));
        }
        let structural = value.is_covariance() || matches!(value.node, Node::Cholesky(_));
        // `.num` evaluates bindings for every draw, needed or not.
        let bound = if structural
            || self.block == Block::GeneratedQuantities
            || !value.is_defined(Need::EveryDraw)
        {
            value
        } else if !self.loops.is_empty() {
            if matches!(value.node, Node::Comp { .. }) {
                value
            } else {
                let ty = value.ty.clone();
                let node = Node::Local {
                    name: emit_name.to_owned(),
                    def: Box::new(value),
                };
                Expr::new(node, ty)
            }
        } else {
            let collides_with_gq = self.block == Block::Model && self.gq_names.contains(emit_name);
            let effective_name = if collides_with_gq
                || (!self.if_guards.is_empty()
                    && self.leaves.iter().any(|l| l.defines() == Some(emit_name)))
            {
                self.fresh_ssa_name(emit_name, 1)
            } else {
                emit_name.to_owned()
            };
            match self.top_level_binding(&effective_name, value.clone(), range, line) {
                Ok(var) => var,
                Err(refusal) => {
                    self.warnings.push(format!(
                        "Line {line}: `{stan_name}` is written out where it is used, not bound: {} ({}).",
                        refusal.construct, refusal.hint
                    ));
                    value
                }
            }
        };
        if self.block == Block::GeneratedQuantities && bound.has_rng() {
            if self.gq_names.contains(stan_name) {
                self.scope.rng_gq_vars.insert(stan_name.to_owned());
            } else {
                self.scope.rng_local_vars.insert(stan_name.to_owned());
                self.scope.rng_local_consumed.remove(stan_name);
            }
        }
        self.scope
            .names
            .insert(stan_name.to_owned(), Name::Value(bound));
    }

    fn top_level_binding(
        &mut self,
        name: &str,
        value: Expr,
        range: Range,
        line: usize,
    ) -> Result<Expr, Refusal> {
        if self.leaves.iter().any(|l| l.defines() == Some(name)) {
            return refuse(
                format!("two variables named {name}"),
                "`.num` has one scope for all bindings; rename one of them",
            );
        }
        let logical = value.ty.clone();
        let mut value = value.lift_comps()?;
        // Named dimensions make a stored transpose unnecessary.
        let transposed = matches!(value.node, Node::Transpose(_));
        if let Node::Transpose(inner) = value.node {
            value = *inner;
        }
        let mut facts = self.facts.clone();
        facts.check(&value)?;
        self.facts = facts;
        let node = Node::Var {
            name: name.to_owned(),
            kind: VarKind::Binding {
                param: value.depends_on_param(),
                defined: value.is_defined(Need::Always),
                symmetric: value.is_symmetric(),
            },
            range,
        };
        let var = Expr::new(node, value.ty.clone());
        let is_local = matches!(self.block, Block::Model | Block::TransformedData);
        self.leaves.push(Leaf {
            line,
            frames: Vec::new(),
            kind: LeafKind::Bind {
                name: name.to_owned(),
                value,
                is_local,
            },
            slice_prior: None,
        });
        if !transposed {
            return Ok(var);
        }
        self.warnings.push(format!(
            "Line {line}: `{name}` is stored transposed, with dimensions [{}].",
            var.ty.dims().join(", ")
        ));
        Ok(Expr::new(Node::Transpose(Box::new(var)), logical))
    }
}
