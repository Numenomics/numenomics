use super::state::expr_contains_user_ode;
use super::tensor::{
    assert_finite_expr, broadcast_dims_nary, broadcast_sym_tensor, collect_expr_slots,
    eval_const_cmp, expr_is_always_finite_cmp_operand, expr_uses_full_dims, filter_sliced_dims,
    index_broadcast, invert_branch_cmp, is_gather_oob_error, map_op_to_branch_cmp, pop_slice_dims,
    push_slice_dims, remaining_axes, remap_expr_slots, row_major_strides, scatter_lane,
    slice_sym_tensor, sym_axis_positions, unflatten_coords, zip_map_shape,
};
use super::{DirectDynamicCmp, LowerCtx, SymTensor};
use numenomics_ir::density_builder::BranchCmp;
use numenomics_ir::graph::Expr;
use numenomics_model::{Atom, DimId, ExprId, ExprKind, MapOp, VarId};
use std::collections::{BTreeMap, BTreeSet};

impl LowerCtx<'_> {
    /// Walks a branch expression DAG in `O(|branch AST|)` time (memoized by `ExprId`, never
    /// expanding deterministic variables already lowered in `self.vars`), collecting only:
    /// - single-element (or narrow slice) static/plate-indexed gathers into `raw_overrides`
    /// - remaining whole-variable references into `scope_vars`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn collect_branch_captures(
        &self,
        expr: ExprId,
        shadowed_dims: &mut BTreeSet<DimId>,
        shadowed_vars: &mut BTreeSet<VarId>,
        visited_exprs: &mut BTreeSet<ExprId>,
        scope_vars: &mut BTreeSet<VarId>,
        raw_overrides: &mut BTreeMap<ExprId, SymTensor>,
        allow_overrides: bool,
    ) {
        if !visited_exprs.insert(expr) {
            return;
        }
        if allow_overrides
            && shadowed_dims.is_empty()
            && let Some(pre) = self.expr_overrides.get(&expr)
        {
            raw_overrides.entry(expr).or_insert_with(|| pre.clone());
            return;
        }
        let Some(node) = self.density.exprs.get(expr) else {
            return;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if !shadowed_vars.contains(vid) {
                    scope_vars.insert(*vid);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                if allow_overrides
                    && shadowed_dims.is_empty()
                    && let Some(gathered) = self.try_eval_static_gather(
                        *source,
                        *dim,
                        *axis,
                        *index,
                        shadowed_dims,
                        shadowed_vars,
                    )
                {
                    raw_overrides.insert(expr, gathered);
                    return;
                }
                self.collect_branch_captures(
                    *source,
                    shadowed_dims,
                    shadowed_vars,
                    visited_exprs,
                    scope_vars,
                    raw_overrides,
                    allow_overrides,
                );
                self.collect_branch_captures(
                    *index,
                    shadowed_dims,
                    shadowed_vars,
                    visited_exprs,
                    scope_vars,
                    raw_overrides,
                    allow_overrides,
                );
            }
            ExprKind::Map { args, .. } => {
                for &a in args {
                    self.collect_branch_captures(
                        a,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
            }
            ExprKind::Call { kernel, args } => {
                for &a in args {
                    self.collect_branch_captures(
                        a,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
                if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                    && let Some(ode) = self.model.user_ode(ode_id)
                {
                    let ins_t = shadowed_vars.insert(ode.time_var);
                    let ins_y = shadowed_vars.insert(ode.state_var);
                    let mut rhs_visited = BTreeSet::new();
                    self.collect_branch_captures(
                        ode.rhs,
                        shadowed_dims,
                        shadowed_vars,
                        &mut rhs_visited,
                        scope_vars,
                        raw_overrides,
                        false,
                    );
                    if ins_t {
                        shadowed_vars.remove(&ode.time_var);
                    }
                    if ins_y {
                        shadowed_vars.remove(&ode.state_var);
                    }
                }
                if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    && let Some(alg) = self.model.user_algebra(alg_id)
                {
                    let ins_y = shadowed_vars.insert(alg.state_var);
                    let mut res_visited = BTreeSet::new();
                    self.collect_branch_captures(
                        alg.residual,
                        shadowed_dims,
                        shadowed_vars,
                        &mut res_visited,
                        scope_vars,
                        raw_overrides,
                        false,
                    );
                    if ins_y {
                        shadowed_vars.remove(&alg.state_var);
                    }
                }
            }
            ExprKind::Reduce { arg, .. } => self.collect_branch_captures(
                *arg,
                shadowed_dims,
                shadowed_vars,
                visited_exprs,
                scope_vars,
                raw_overrides,
                allow_overrides,
            ),
            ExprKind::Contract { inputs, .. } => {
                for &(e, _) in inputs {
                    self.collect_branch_captures(
                        e,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
            }
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                ..
            } => {
                self.collect_branch_captures(
                    *init,
                    shadowed_dims,
                    shadowed_vars,
                    visited_exprs,
                    scope_vars,
                    raw_overrides,
                    allow_overrides,
                );
                let inserted_dim = shadowed_dims.insert(*seq_dim);
                let inserted_var = shadowed_vars.insert(*carry_var);
                // Use a fresh visited set for the shadowed scan body so shared ExprIds
                // captured as outer overrides still have their base arrays added to `scope_vars`.
                let mut body_visited = BTreeSet::new();
                self.collect_branch_captures(
                    *body,
                    shadowed_dims,
                    shadowed_vars,
                    &mut body_visited,
                    scope_vars,
                    raw_overrides,
                    false,
                );
                if inserted_dim {
                    shadowed_dims.remove(seq_dim);
                }
                if inserted_var {
                    shadowed_vars.remove(carry_var);
                }
            }
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                for e in exprs {
                    self.collect_branch_captures(
                        e,
                        shadowed_dims,
                        shadowed_vars,
                        visited_exprs,
                        scope_vars,
                        raw_overrides,
                        allow_overrides,
                    );
                }
            }
        }
    }

    /// Builds branch-isolated child contexts collecting captures across `exprs` and
    /// optionally pre-slicing captured tensors along `lane_slice` when no expression
    /// reduces/gathers/scans over those dims (preserving `O(1)` captures and `CondBranchBatch`
    /// fusion across vectorized lanes).
    #[allow(clippy::too_many_lines)]
    pub(super) fn isolated_branch_ctxs_for(
        &self,
        exprs: &[ExprId],
        lane_slice: &BTreeMap<DimId, Vec<usize>>,
    ) -> (Vec<Expr>, Self, Self) {
        let has_user_ode = exprs
            .iter()
            .any(|&e| expr_contains_user_ode(self.density, e, &self.vars));
        let mut scope_vars = BTreeSet::new();
        let mut raw_overrides = BTreeMap::new();
        if has_user_ode {
            scope_vars.extend(self.vars.keys().copied());
        } else {
            let mut shadowed_dims = BTreeSet::new();
            let mut shadowed_vars = BTreeSet::new();
            let mut visited_exprs = BTreeSet::new();
            for &e in exprs {
                self.collect_branch_captures(
                    e,
                    &mut shadowed_dims,
                    &mut shadowed_vars,
                    &mut visited_exprs,
                    &mut scope_vars,
                    &mut raw_overrides,
                    true,
                );
            }
        }

        let mut combined_slice = self.slice_dims.clone();
        for (&d, coords) in lane_slice {
            combined_slice.entry(d).or_default().extend(coords);
        }
        let can_preslice = !lane_slice.is_empty()
            && !exprs
                .iter()
                .any(|&e| expr_uses_full_dims(self.density, e, lane_slice, &self.expr_overrides));

        let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
        let mut captured: Vec<Expr> = Vec::new();
        let mut sliced_overrides = BTreeMap::new();
        for (eid, t) in raw_overrides {
            let st = if can_preslice {
                slice_sym_tensor(&t, lane_slice)
            } else {
                t
            };
            for e in &st.data {
                collect_expr_slots(e, &mut seen, &mut captured);
            }
            sliced_overrides.insert(eid, st);
        }
        let mut sliced_vars = BTreeMap::new();
        let mut sliced_unit_u = BTreeMap::new();
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                let st = if can_preslice {
                    slice_sym_tensor(t, lane_slice)
                } else {
                    t.clone()
                };
                for e in &st.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
                sliced_vars.insert(vid, st);
            }
            if let Some(ut) = self.unit_u_tensors.get(&vid) {
                let st = if can_preslice {
                    slice_sym_tensor(ut, lane_slice)
                } else {
                    ut.clone()
                };
                for e in &st.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
                sliced_unit_u.insert(vid, st);
            }
        }

        let mut remapped_overrides = BTreeMap::new();
        for (eid, t) in sliced_overrides {
            let data = t.data.iter().map(|e| remap_expr_slots(e, &seen)).collect();
            remapped_overrides.insert(eid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut remapped_vars = BTreeMap::new();
        for (vid, t) in sliced_vars {
            let data = t.data.iter().map(|e| remap_expr_slots(e, &seen)).collect();
            remapped_vars.insert(vid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut remapped_unit_u = BTreeMap::new();
        for (vid, ut) in sliced_unit_u {
            let data = ut.data.iter().map(|e| remap_expr_slots(e, &seen)).collect();
            remapped_unit_u.insert(vid, SymTensor::from_vec(ut.dims, ut.shape, data));
        }

        let child_slice = if can_preslice {
            self.slice_dims.clone()
        } else {
            combined_slice
        };
        let mut child_presliced = self.presliced_dims.clone();
        if can_preslice {
            for (&d, coords) in lane_slice {
                *child_presliced.entry(d).or_insert(0) += coords.len();
            }
        }
        let n_cap = captured.len();
        let then_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(n_cap),
            vars: remapped_vars.clone(),
            expr_overrides: remapped_overrides.clone(),
            plate_indices: self.plate_indices.clone(),
            slice_dims: child_slice.clone(),
            presliced_dims: child_presliced.clone(),
            unit_u_tensors: remapped_unit_u.clone(),
            positive_data_vars: self.positive_data_vars.clone(),
            has_mi_nonfinite_data: self.has_mi_nonfinite_data,
            unconstrained: self.unconstrained,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: false,
            enable_check_elision: false,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        };
        let else_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(n_cap),
            vars: remapped_vars,
            expr_overrides: remapped_overrides,
            plate_indices: self.plate_indices.clone(),
            slice_dims: child_slice,
            presliced_dims: child_presliced,
            unit_u_tensors: remapped_unit_u,
            positive_data_vars: self.positive_data_vars.clone(),
            has_mi_nonfinite_data: self.has_mi_nonfinite_data,
            unconstrained: self.unconstrained,
            unconditional_factor: false,
            asserted_pos_finite: BTreeSet::new(),
            enable_batched_mv_normal: false,
            enable_check_elision: false,
            row_products: BTreeMap::new(),
            thin_qr_cache: BTreeMap::new(),
            always_outside_support: false,
        };
        (captured, then_ctx, else_ctx)
    }

    pub(super) fn infer_sliced_dims_shape(
        &self,
        expr_id: ExprId,
    ) -> Result<(Vec<DimId>, Vec<usize>), String> {
        let raw_dims = numenomics_model::infer_expr_dims(&self.density.exprs, expr_id, &|vid| {
            self.var_static_dims(vid)
        })?;
        let dims = filter_sliced_dims(&raw_dims, &self.slice_dims, &self.presliced_dims);
        let shape = dims
            .iter()
            .map(|d| {
                self.dim_sizes
                    .get(d)
                    .copied()
                    .ok_or_else(|| format!("unbound dim {d:?} in select branch"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((dims, shape))
    }

    pub(super) fn lower_expr_or_oob(
        branch_ctx: &mut Self,
        expr_id: ExprId,
        n_cap: usize,
    ) -> Result<SymTensor, String> {
        match branch_ctx.lower_expr(expr_id) {
            Ok(t) => Ok(t),
            Err(err) if is_gather_oob_error(&err) => {
                let (dims, shape) = branch_ctx.infer_sliced_dims_shape(expr_id)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                branch_ctx.builder = branch_ctx.child_builder(n_cap);
                Ok(SymTensor::from_vec(
                    dims,
                    shape,
                    vec![Expr::c(f64::NAN); total],
                ))
            }
            Err(err) => Err(err),
        }
    }

    /// Recognizes a direct (or negated) comparison `a <op> b` that is dynamic, returning
    /// `(cmp, lhs_id, rhs_id, lhs_tensor, rhs_tensor)` so `select` and `&&`/`||` can branch
    /// directly on `(lhs, rhs)` without allocating an intermediate `{0, 1}` boolean slot.
    pub(super) fn try_direct_dynamic_cmp_with_ids(
        &mut self,
        expr_id: ExprId,
    ) -> Result<Option<DirectDynamicCmp>, String> {
        if self.expr_overrides.contains_key(&expr_id) {
            return Ok(None);
        }
        let Some(node) = self.density.exprs.get(expr_id) else {
            return Ok(None);
        };
        let (cmp, lhs_id, rhs_id) = match &node.kind {
            ExprKind::Map { op, args } if args.len() == 2 => {
                let Some(cmp) = map_op_to_branch_cmp(*op) else {
                    return Ok(None);
                };
                (cmp, args[0], args[1])
            }
            ExprKind::Map {
                op: MapOp::Not,
                args,
            } if args.len() == 1 && !self.expr_overrides.contains_key(&args[0]) => {
                let Some(ExprKind::Map {
                    op: inner_op,
                    args: inner_args,
                }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                else {
                    return Ok(None);
                };
                let Some(inner_cmp) = map_op_to_branch_cmp(*inner_op) else {
                    return Ok(None);
                };
                if inner_args.len() != 2 {
                    return Ok(None);
                }
                (invert_branch_cmp(inner_cmp), inner_args[0], inner_args[1])
            }
            _ => return Ok(None),
        };
        let lhs_raw = self.lower_expr(lhs_id)?;
        let rhs_raw = self.lower_expr(rhs_id)?;
        if lhs_raw.data.iter().all(|e| e.as_const().is_some())
            && rhs_raw.data.iter().all(|e| e.as_const().is_some())
        {
            return Ok(None);
        }
        let lhs_t = self.guard_cmp_tensor_finite(lhs_id, lhs_raw)?;
        let rhs_t = self.guard_cmp_tensor_finite(rhs_id, rhs_raw)?;
        Ok(Some((cmp, lhs_id, rhs_id, lhs_t, rhs_t)))
    }

    pub(super) fn try_direct_dynamic_cmp(
        &mut self,
        expr_id: ExprId,
    ) -> Result<Option<(BranchCmp, SymTensor, SymTensor)>, String> {
        Ok(self
            .try_direct_dynamic_cmp_with_ids(expr_id)?
            .map(|(cmp, _, _, lhs_t, rhs_t)| (cmp, lhs_t, rhs_t)))
    }

    /// Converts non-finite (`±inf`) comparison operands from potentially overflowing/faulting
    /// user expressions (e.g. `log(0.0) = -inf`, `1/0 = +inf`) into `NaN` so user-level
    /// comparisons match `RefInterpreter` instead of treating `-inf > -10` as `false`.
    pub(super) fn guard_cmp_tensor_finite(
        &mut self,
        expr_id: ExprId,
        mut t: SymTensor,
    ) -> Result<SymTensor, String> {
        if expr_is_always_finite_cmp_operand(self.density, expr_id) {
            return Ok(t);
        }
        for e in &mut t.data {
            if let Some(c) = e.as_const() {
                if !c.is_finite() {
                    *e = Expr::c(f64::NAN);
                }
            } else {
                let bound = self.builder.bind(e)?;
                *e = assert_finite_expr(bound.clone()) + bound;
            }
        }
        Ok(t)
    }

    pub(super) fn lower_bool_map(
        &mut self,
        op: MapOp,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        match op {
            MapOp::Not => {
                if args.len() != 1 {
                    return Err("`Not` expects 1 argument".into());
                }
                let inner = self.lower_expr(args[0])?;
                let mut data = Vec::with_capacity(inner.data.len());
                for e in inner.data {
                    if let Some(c) = e.as_const() {
                        data.push(Expr::c(if c.is_nan() {
                            f64::NAN
                        } else if c == 0.0 {
                            1.0
                        } else {
                            0.0
                        }));
                    } else {
                        data.push(self.builder.bind(&(Expr::c(1.0) - e))?);
                    }
                }
                Ok(SymTensor::from_vec(inner.dims, inner.shape, data))
            }
            MapOp::And | MapOp::Or => {
                if args.len() != 2 {
                    return Err(format!("`{op:?}` expects 2 arguments"));
                }
                self.lower_short_circuit_bool(op, args[0], args[1])
            }
            _ => {
                let cmp = map_op_to_branch_cmp(op)
                    .ok_or_else(|| format!("unsupported boolean MapOp {op:?}"))?;
                if args.len() != 2 {
                    return Err(format!("comparison `{op:?}` expects 2 arguments"));
                }
                let lhs_raw = self.lower_expr(args[0])?;
                let rhs_raw = self.lower_expr(args[1])?;
                let lhs = self.guard_cmp_tensor_finite(args[0], lhs_raw)?;
                let rhs = self.guard_cmp_tensor_finite(args[1], rhs_raw)?;
                let (out_dims, out_shape) = zip_map_shape(&lhs, &rhs)?;
                let total: usize = out_shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(out_shape.is_empty()));
                let mut out_data = Vec::with_capacity(total);
                for flat in 0..total {
                    let le = index_broadcast(&lhs, &out_dims, &out_shape, flat)?;
                    let re = index_broadcast(&rhs, &out_dims, &out_shape, flat)?;
                    if let (Some(a), Some(b)) = (le.as_const(), re.as_const()) {
                        let v = if !a.is_finite() || !b.is_finite() {
                            f64::NAN
                        } else if eval_const_cmp(cmp, a, b) {
                            1.0
                        } else {
                            0.0
                        };
                        out_data.push(Expr::c(v));
                    } else {
                        let mut out = self.builder.cond_branch(
                            cmp,
                            le,
                            re,
                            &[],
                            &[Expr::c(1.0)],
                            &[Expr::c(0.0)],
                        )?;
                        out_data.push(
                            out.pop()
                                .ok_or_else(|| "cond_branch returned empty output".to_owned())?,
                        );
                    }
                }
                Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_short_circuit_bool(
        &mut self,
        op: MapOp,
        lhs_id: ExprId,
        rhs_id: ExprId,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let (rhs_dims, rhs_shape) = self.infer_sliced_dims_shape(rhs_id)?;

        // Fast path: fuse direct dynamic comparison `a <op> b` on LHS into 1 `CondBranch`
        // (eliminating the extra comparison branch so depth-D chains emit O(D) branches).
        if let Some((cmp, lhs_a, lhs_b)) = self.try_direct_dynamic_cmp(lhs_id)? {
            let (cond_dims, cond_shape) = zip_map_shape(&lhs_a, &lhs_b)?;
            let (out_dims, out_shape) =
                broadcast_dims_nary(&[(&cond_dims, &cond_shape), (&rhs_dims, &rhs_shape)])?;
            if cond_dims.is_empty() {
                return self.lower_scalar_short_circuit_bool(
                    op,
                    cmp,
                    lhs_a.as_scalar()?.clone(),
                    lhs_b.as_scalar()?.clone(),
                    rhs_id,
                    out_dims,
                    out_shape,
                );
            }
            return self.lower_dynamic_vector_bool_isolated(
                op,
                cmp,
                &lhs_a,
                &lhs_b,
                &cond_dims,
                &cond_shape,
                rhs_id,
                out_dims,
                out_shape,
            );
        }

        let lhs = self.lower_expr(lhs_id)?;
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(&lhs.dims, &lhs.shape), (&rhs_dims, &rhs_shape)])?;
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));

        if lhs.data.iter().all(|e| e.as_const().is_some()) {
            let (mut any_short, mut any_eval, mut any_nan) = (false, false, false);
            for e in &lhs.data {
                let c = e.as_const().unwrap_or(0.0);
                if c.is_nan() {
                    any_nan = true;
                } else if (c != 0.0) == (op == MapOp::Or) {
                    any_short = true;
                } else {
                    any_eval = true;
                }
            }
            if !any_nan && !any_eval {
                // Uniform short-circuit (e.g. `false && (x > 0)`): preserve full combined dims!
                return Ok(SymTensor::from_vec(
                    out_dims,
                    out_shape,
                    vec![Expr::c(short_val); out_total],
                ));
            }
            if !any_nan && !any_short {
                let rhs = self.lower_expr(rhs_id)?;
                return broadcast_sym_tensor(&rhs, &out_dims, &out_shape);
            }
            if !lhs.is_scalar() {
                return self.lower_static_mixed_vector_bool(op, &lhs, rhs_id, out_dims, out_shape);
            }
            if any_nan {
                return Ok(SymTensor::from_vec(
                    out_dims,
                    out_shape,
                    vec![Expr::c(f64::NAN); out_total],
                ));
            }
        }

        if lhs.is_scalar() {
            return self.lower_scalar_short_circuit_bool(
                op,
                BranchCmp::Gt,
                lhs.as_scalar()?.clone(),
                Expr::c(0.5),
                rhs_id,
                out_dims,
                out_shape,
            );
        }

        let half = SymTensor::scalar(Expr::c(0.5));
        self.lower_dynamic_vector_bool_isolated(
            op,
            BranchCmp::Gt,
            &lhs,
            &half,
            &lhs.dims,
            &lhs.shape,
            rhs_id,
            out_dims,
            out_shape,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_scalar_short_circuit_bool(
        &mut self,
        op: MapOp,
        cmp: BranchCmp,
        lhs_e: Expr,
        rhs_cmp_e: Expr,
        rhs_id: ExprId,
        out_dims: Vec<DimId>,
        out_shape: Vec<usize>,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let empty = BTreeMap::new();
        let (captured, mut rhs_ctx, short_ctx) = self.isolated_branch_ctxs_for(&[rhs_id], &empty);
        let n_cap = captured.len();
        let rhs_t = Self::lower_expr_or_oob(&mut rhs_ctx, rhs_id, n_cap)?;
        let rhs_b = broadcast_sym_tensor(&rhs_t, &out_dims, &out_shape)?;
        let rhs_map = rhs_ctx.builder.finish_vector_map(&rhs_b.data)?;
        let short_map = short_ctx
            .builder
            .finish_vector_map(&vec![Expr::c(short_val); out_total])?;
        let (then_map, else_map) = if op == MapOp::And {
            (rhs_map, short_map)
        } else {
            (short_map, rhs_map)
        };
        let out = self
            .builder
            .cond_branch_maps(cmp, lhs_e, rhs_cmp_e, &captured, then_map, else_map)?;
        Ok(SymTensor::from_vec(out_dims, out_shape, out))
    }

    pub(super) fn lower_static_mixed_vector_bool(
        &mut self,
        op: MapOp,
        lhs: &SymTensor,
        rhs_id: ExprId,
        out_dims: Vec<DimId>,
        out_shape: Vec<usize>,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let lhs_pos = sym_axis_positions(&lhs.dims, &out_dims)?;
        let (rem_axes, rem_dims, rem_shape) = remaining_axes(&out_dims, &out_shape, &lhs_pos);
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = vec![Expr::c(short_val); out_total];
        let lhs_strides = row_major_strides(&lhs.shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);
        let rem_total: usize = rem_shape
            .iter()
            .product::<usize>()
            .max(usize::from(rem_shape.is_empty()));

        for (l_flat, le) in lhs.data.iter().enumerate() {
            let c = le.as_const().unwrap_or(0.0);
            let l_coords = unflatten_coords(l_flat, &lhs_strides, &lhs.shape);
            let base_off: usize = lhs_pos
                .iter()
                .zip(&l_coords)
                .map(|(&ax, &coord)| coord * out_strides[ax])
                .sum();
            if c.is_nan() {
                scatter_lane(
                    &mut out_data,
                    base_off,
                    &rem_axes,
                    &rem_strides,
                    &rem_shape,
                    &out_strides,
                    vec![Expr::c(f64::NAN); rem_total],
                );
                continue;
            }
            if (c != 0.0) == (op == MapOp::Or) {
                continue;
            }
            push_slice_dims(&mut self.slice_dims, &lhs.dims, &l_coords);
            let lane_res = self.lower_expr(rhs_id);
            pop_slice_dims(&mut self.slice_dims, &lhs.dims);
            let lane_t = broadcast_sym_tensor(&lane_res?, &rem_dims, &rem_shape)?;
            scatter_lane(
                &mut out_data,
                base_off,
                &rem_axes,
                &rem_strides,
                &rem_shape,
                &out_strides,
                lane_t.data,
            );
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn lower_dynamic_vector_bool_isolated(
        &mut self,
        op: MapOp,
        cmp: BranchCmp,
        lhs_a: &SymTensor,
        lhs_b: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        rhs_id: ExprId,
        out_dims: Vec<DimId>,
        out_shape: Vec<usize>,
    ) -> Result<SymTensor, String> {
        let short_val = if op == MapOp::Or { 1.0 } else { 0.0 };
        let cond_pos = sym_axis_positions(cond_dims, &out_dims)?;
        let (rem_axes, rem_dims, rem_shape) = remaining_axes(&out_dims, &out_shape, &cond_pos);
        let cond_total: usize = cond_shape
            .iter()
            .product::<usize>()
            .max(usize::from(cond_shape.is_empty()));
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let rem_total: usize = rem_shape
            .iter()
            .product::<usize>()
            .max(usize::from(rem_shape.is_empty()));
        let mut out_data = vec![Expr::c(short_val); out_total];
        let cond_strides = row_major_strides(cond_shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);

        let hoisted = self.hoist_safe_lane_invariant_reduces(&[rhs_id], cond_dims)?;
        let loop_res: Result<(), String> = (|| {
            for c_flat in 0..cond_total {
                let c_coords = unflatten_coords(c_flat, &cond_strides, cond_shape);
                let mut lane_slice: BTreeMap<DimId, Vec<usize>> = BTreeMap::new();
                push_slice_dims(&mut lane_slice, cond_dims, &c_coords);
                let (captured, mut rhs_ctx, short_ctx) =
                    self.isolated_branch_ctxs_for(&[rhs_id], &lane_slice);
                let n_cap = captured.len();
                let rhs_t = Self::lower_expr_or_oob(&mut rhs_ctx, rhs_id, n_cap)?;
                let rhs_b = broadcast_sym_tensor(&rhs_t, &rem_dims, &rem_shape)?;
                let rhs_map = rhs_ctx.builder.finish_vector_map(&rhs_b.data)?;
                let short_map = short_ctx
                    .builder
                    .finish_vector_map(&vec![Expr::c(short_val); rem_total])?;
                let (then_map, else_map) = if op == MapOp::And {
                    (rhs_map, short_map)
                } else {
                    (short_map, rhs_map)
                };
                let le = index_broadcast(lhs_a, cond_dims, cond_shape, c_flat)?;
                let re = index_broadcast(lhs_b, cond_dims, cond_shape, c_flat)?;
                let lane_out = self
                    .builder
                    .cond_branch_maps(cmp, le, re, &captured, then_map, else_map)?;
                let base_off: usize = cond_pos
                    .iter()
                    .zip(&c_coords)
                    .map(|(&ax, &coord)| coord * out_strides[ax])
                    .sum();
                scatter_lane(
                    &mut out_data,
                    base_off,
                    &rem_axes,
                    &rem_strides,
                    &rem_shape,
                    &out_strides,
                    lane_out,
                );
            }
            Ok(())
        })();
        self.restore_overrides(hoisted);
        loop_res?;
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }
}
