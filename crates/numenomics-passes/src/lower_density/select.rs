use super::tensor::{
    assert_finite_expr, broadcast_dims_nary, broadcast_shape, broadcast_sym_tensor,
    expr_is_domain_safe, filter_sliced_dims, gather_tensor, index_broadcast, lit_to_f64,
    pop_slice_dims, push_slice_dims, remaining_axes, row_major_strides, scatter_lane,
    slice_sym_tensor, sym_axis_positions, unflatten_coords, zip_map_shape,
};
use super::{LowerCtx, SymTensor, UntakenWitnessTensor};
use numenomics_core::special::lgamma;
use numenomics_ir::density_builder::BranchCmp;
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{Atom, DimId, ExprId, ExprKind, MapOp, ReduceOp};
use std::collections::{BTreeMap, BTreeSet};

impl LowerCtx<'_> {
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_select(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err("select expects 3 arguments".into());
        }
        let (cond_id, then_id, else_id) = (args[0], args[1], args[2]);

        // Direct dynamic comparison fast path: emit ranged lane-masked `SelectBatch` when
        // both branches are proven non-faulting (with input masking), failing closed to
        // `CondBranch` / `CondBranchBatch` otherwise.
        if let Some((cmp, lhs_id, rhs_id, lhs_t, rhs_t)) =
            self.try_direct_dynamic_cmp_with_ids(cond_id)?
        {
            return self.lower_dynamic_select_with_cmp(
                cmp,
                &lhs_t,
                &rhs_t,
                Some((lhs_id, rhs_id)),
                then_id,
                else_id,
            );
        }

        // General path: evaluate boolean condition linearly (`O(D)` branches for nested
        // `&&`/`||`/`!`, preserving full combined dims on static short-circuiting).
        let cond_t = self.lower_expr(cond_id)?;
        if cond_t.data.iter().all(|e| e.as_const().is_some()) {
            return self.lower_static_select(&cond_t, then_id, else_id);
        }
        let half = SymTensor::scalar(Expr::c(0.5));
        self.lower_dynamic_select_with_cmp(BranchCmp::Gt, &cond_t, &half, None, then_id, else_id)
    }

    pub(super) fn lower_dynamic_select_with_cmp(
        &mut self,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cmp_ids: Option<(ExprId, ExprId)>,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        if let Some(masked) =
            self.try_lower_masked_dynamic_select(cmp, lhs_t, rhs_t, cmp_ids, then_id, else_id)?
        {
            return Ok(masked);
        }

        let all_exprs = [then_id, else_id];
        if lhs_t.is_scalar() && rhs_t.is_scalar() {
            let empty = BTreeMap::new();
            let (captured, mut then_ctx, mut else_ctx) =
                self.isolated_branch_ctxs_for(&all_exprs, &empty);
            let n_cap = captured.len();
            let then_t = Self::lower_expr_or_oob(&mut then_ctx, then_id, n_cap)?;
            let else_t = Self::lower_expr_or_oob(&mut else_ctx, else_id, n_cap)?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[
                (&then_t.dims, &then_t.shape),
                (&else_t.dims, &else_t.shape),
            ])?;
            let then_b_t = broadcast_sym_tensor(&then_t, &out_dims, &out_shape)?;
            let else_b_t = broadcast_sym_tensor(&else_t, &out_dims, &out_shape)?;
            let then_map = then_ctx.builder.finish_vector_map(&then_b_t.data)?;
            let else_map = else_ctx.builder.finish_vector_map(&else_b_t.data)?;
            let lhs = lhs_t.as_scalar()?.clone();
            let rhs = rhs_t.as_scalar()?.clone();
            let out = self
                .builder
                .cond_branch_maps(cmp, lhs, rhs, &captured, then_map, else_map)?;
            return Ok(SymTensor::from_vec(out_dims, out_shape, out));
        }

        let (cond_dims, cond_shape) = zip_map_shape(lhs_t, rhs_t)?;
        self.lower_dynamic_vector_select_isolated(
            cmp,
            lhs_t,
            rhs_t,
            &cond_dims,
            &cond_shape,
            then_id,
            else_id,
        )
    }

    /// Attempts to lower dynamic `select(cmp(lhs, rhs), then_id, else_id)` into straight-line
    /// lane-masked [`ArrayMap::SelectBatch`] ops.
    ///
    /// **Safety invariant (mask inputs, not just outputs):**
    /// 1. Every dynamic leaf inside an arm is masked to `0.0` on untaken lanes so neither `NaN`
    ///    nor extreme finite values (`1e200`) in unselected lanes can overflow or poison VJP/HVP.
    /// 2. Every potentially faulting/overflowing op (`Log`, `Log1p`, `Sqrt`, `Inv`, `Div`, `Exp`,
    ///    `Expm1`, `Logit`, `Lgamma`) masks its input(s) to a smooth finite interior point before
    ///    evaluation and before any `AssertPosFinite` witness.
    /// 3. A read-only untaken-lane finite witness verifies that every intermediate value (and
    ///    `2 * x` for `Square`) is strictly finite on untaken lanes before emitting a single node.
    /// 4. Whenever non-faulting cannot be proven structurally, returns `Ok(None)` so the caller
    ///    fails closed to `CondBranch` / `CondBranchBatch`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn try_lower_masked_dynamic_select(
        &mut self,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cmp_ids: Option<(ExprId, ExprId)>,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<Option<SymTensor>, String> {
        if self.has_mi_nonfinite_data {
            return Ok(None);
        }
        let Some((cond_dims, cond_shape)) = zip_map_shape(lhs_t, rhs_t).ok() else {
            return Ok(None);
        };
        // Check structural eligibility and exact untaken-lane finiteness before mutating `builder`.
        let mut witness_memo = BTreeMap::new();
        if !self.verify_masked_select_branch(then_id, cmp_ids, &mut witness_memo)
            || !self.verify_masked_select_branch(else_id, cmp_ids, &mut witness_memo)
        {
            return Ok(None);
        }

        // Fast CSE-preserving unmasked path: when BOTH branches contain strictly total ops
        // (zero domain-faulting ops and zero `AssertPosFinite` witnesses) and only reference
        // finite data, state variables (checked finite at entry), or `lhs_id`/`rhs_id` (already
        // finite-checked by `guard_cmp_tensor_finite`), evaluate directly without redundant
        // leaf-mask `SelectBatch`es so common subexpressions (e.g. `-0.5 * r * r - log_s`) share
        // across both branches while `Program::reverse_impl` guards `0 * Inf`/`0 * NaN`.
        let direct_total = self.branch_is_direct_total_safe(then_id, cmp_ids)
            && self.branch_is_direct_total_safe(else_id, cmp_ids);

        let (then_t, else_t) = if direct_total {
            let mut shared_memo = BTreeMap::new();
            let t = self.lower_direct_total_select_expr(
                then_id,
                lhs_t,
                rhs_t,
                cmp_ids,
                &mut shared_memo,
            )?;
            let e = self.lower_direct_total_select_expr(
                else_id,
                lhs_t,
                rhs_t,
                cmp_ids,
                &mut shared_memo,
            )?;
            (t, e)
        } else {
            let mut then_memo = BTreeMap::new();
            let mut else_memo = BTreeMap::new();
            let t = self.lower_masked_select_expr(
                then_id,
                cmp,
                lhs_t,
                rhs_t,
                &cond_dims,
                &cond_shape,
                cmp_ids,
                true,
                &mut then_memo,
            )?;
            let e = self.lower_masked_select_expr(
                else_id,
                cmp,
                lhs_t,
                rhs_t,
                &cond_dims,
                &cond_shape,
                cmp_ids,
                false,
                &mut else_memo,
            )?;
            (t, e)
        };

        let (out_dims, out_shape) = broadcast_dims_nary(&[
            (&cond_dims, &cond_shape),
            (&then_t.dims, &then_t.shape),
            (&else_t.dims, &else_t.shape),
        ])?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut lhs_vec = Vec::with_capacity(total);
        let mut rhs_vec = Vec::with_capacity(total);
        let mut then_vec = Vec::with_capacity(total);
        let mut else_vec = Vec::with_capacity(total);
        for flat in 0..total {
            lhs_vec.push(index_broadcast(lhs_t, &out_dims, &out_shape, flat)?);
            rhs_vec.push(index_broadcast(rhs_t, &out_dims, &out_shape, flat)?);
            then_vec.push(index_broadcast(&then_t, &out_dims, &out_shape, flat)?);
            else_vec.push(index_broadcast(&else_t, &out_dims, &out_shape, flat)?);
        }
        let out_data = self
            .builder
            .select_batch(cmp, &lhs_vec, &rhs_vec, &then_vec, &else_vec)?;
        Ok(Some(SymTensor::from_vec(out_dims, out_shape, out_data)))
    }

    /// Returns `true` iff `root` uses strictly total, witness-free ops over finite constants,
    /// `lhs_id`/`rhs_id` (already evaluated and finite-guarded for the condition), or validated
    /// `state_vars`/`data_vars` (no computed `det_vars` outside `lhs_id`/`rhs_id`, no `Tanh`
    /// finiteness witness, and no domain-faulting ops).
    pub(super) fn branch_is_direct_total_safe(
        &self,
        root: ExprId,
        cmp_ids: Option<(ExprId, ExprId)>,
    ) -> bool {
        let mut seen = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some((lhs_id, rhs_id)) = cmp_ids
                && (id == lhs_id || id == rhs_id)
            {
                continue;
            }
            if self.expr_overrides.contains_key(&id) {
                return false;
            }
            let Some(node) = self.density.exprs.get(id) else {
                return false;
            };
            match &node.kind {
                ExprKind::Atom { atom, .. } => match atom {
                    Atom::Const(_) | Atom::PlateIndex(_) | Atom::Fill { .. } => {}
                    Atom::Ref(vid) => {
                        let is_state_or_data = self
                            .density
                            .state_vars
                            .iter()
                            .chain(&self.density.data_vars)
                            .any(|v| v.id == *vid);
                        if !is_state_or_data {
                            return false;
                        }
                    }
                },
                ExprKind::Gather { source, .. } => {
                    let Some(ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        ..
                    }) = self.density.exprs.get(*source).map(|n| &n.kind)
                    else {
                        return false;
                    };
                    let is_state_or_data = self
                        .density
                        .state_vars
                        .iter()
                        .chain(&self.density.data_vars)
                        .any(|v| v.id == *vid);
                    if !is_state_or_data {
                        return false;
                    }
                }
                ExprKind::Map { op, args } => {
                    if !matches!(
                        op,
                        MapOp::Neg
                            | MapOp::Abs
                            | MapOp::Sigmoid
                            | MapOp::Softplus
                            | MapOp::Log1pExp
                            | MapOp::Sin
                            | MapOp::Cos
                            | MapOp::Atan
                            | MapOp::TanHalfInv
                            | MapOp::Relu
                            | MapOp::NormalCdf
                            | MapOp::LogAddExp
                            | MapOp::Expand(_)
                            | MapOp::Add
                            | MapOp::Sub
                            | MapOp::Mul
                            | MapOp::Square
                    ) {
                        return false;
                    }
                    stack.extend(args.iter().copied());
                }
                _ => return false,
            }
        }
        true
    }

    /// Lowers a strictly total-safe select arm reusing `lhs_t`/`rhs_t` and sharing CSE across
    /// both arms via `memo`.
    pub(super) fn lower_direct_total_select_expr(
        &mut self,
        id: ExprId,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cmp_ids: Option<(ExprId, ExprId)>,
        memo: &mut BTreeMap<ExprId, SymTensor>,
    ) -> Result<SymTensor, String> {
        if let Some(cached) = memo.get(&id) {
            return Ok(cached.clone());
        }
        if let Some((lhs_id, rhs_id)) = cmp_ids {
            if id == lhs_id {
                memo.insert(id, lhs_t.clone());
                return Ok(lhs_t.clone());
            }
            if id == rhs_id {
                memo.insert(id, rhs_t.clone());
                return Ok(rhs_t.clone());
            }
        }
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?
            .clone();
        let result = match &node.kind {
            ExprKind::Atom { .. } | ExprKind::Gather { .. } => self.lower_expr(id)?,
            ExprKind::Map { op, args } => {
                if let MapOp::Expand(dim) = *op {
                    let src =
                        self.lower_direct_total_select_expr(args[0], lhs_t, rhs_t, cmp_ids, memo)?;
                    if src.dims.contains(&dim)
                        || self.slice_dims.contains_key(&dim)
                        || self.presliced_dims.contains_key(&dim)
                    {
                        src
                    } else {
                        let sz = self.dim_sizes[&dim];
                        let mut dims = src.dims.clone();
                        dims.push(dim);
                        let mut shape = src.shape.clone();
                        shape.push(sz);
                        let mut data = Vec::with_capacity(src.data.len() * sz);
                        for e in &src.data {
                            for _ in 0..sz {
                                data.push(e.clone());
                            }
                        }
                        SymTensor::from_vec(dims, shape, data)
                    }
                } else {
                    let mut evaluated = Vec::with_capacity(args.len());
                    for &a in args {
                        evaluated.push(
                            self.lower_direct_total_select_expr(a, lhs_t, rhs_t, cmp_ids, memo)?,
                        );
                    }
                    let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
                    let total: usize = out_shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(out_shape.is_empty()));
                    let mut out_data = Vec::with_capacity(total);
                    for flat in 0..total {
                        let elems: Vec<Expr> = evaluated
                            .iter()
                            .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                            .collect::<Result<_, _>>()?;
                        let e = match op {
                            MapOp::Neg => -elems[0].clone(),
                            MapOp::Abs => elems[0].clone().abs(),
                            MapOp::Sigmoid => elems[0].clone().sigmoid(),
                            MapOp::Softplus | MapOp::Log1pExp => elems[0].clone().softplus(),
                            MapOp::Sin => elems[0].clone().apply(UnOp::Sin),
                            MapOp::Cos => elems[0].clone().apply(UnOp::Cos),
                            MapOp::Atan => elems[0].clone().apply(UnOp::Atan),
                            MapOp::TanHalfInv => Expr::c(2.0) * elems[0].clone().apply(UnOp::Atan),
                            MapOp::Square => elems[0].clone().square(),
                            MapOp::Relu => elems[0].clone().fmax(Expr::c(0.0)),
                            MapOp::NormalCdf => elems[0].clone().normal_lcdf().exp(),
                            MapOp::Add => elems[0].clone() + elems[1].clone(),
                            MapOp::Sub => elems[0].clone() - elems[1].clone(),
                            MapOp::Mul => elems[0].clone() * elems[1].clone(),
                            MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                            other => {
                                return Err(format!(
                                    "unexpected MapOp::{other:?} in direct total select lowering"
                                ));
                            }
                        };
                        out_data.push(self.builder.bind(&e)?);
                    }
                    SymTensor::from_vec(out_dims, out_shape, out_data)
                }
            }
            _ => return Err("unexpected ExprKind in direct total select lowering".into()),
        };
        memo.insert(id, result.clone());
        Ok(result)
    }

    /// Read-only structural eligibility and exact untaken-lane finite witness for masked select.
    ///
    /// Returns `true` iff every node in `root` is an eligible elementwise op / statically
    /// in-bounds gather / finite atom AND evaluating the expression on untaken lanes (where
    /// every dynamic leaf is `0.0` and every maskable unsafe op receives its safe interior
    /// constant) produces strictly finite intermediates and finite `Square` derivatives on
    /// every element.
    #[allow(clippy::too_many_lines)]
    pub(super) fn verify_masked_select_branch(
        &self,
        root: ExprId,
        cmp_ids: Option<(ExprId, ExprId)>,
        memo: &mut BTreeMap<ExprId, UntakenWitnessTensor>,
    ) -> bool {
        if memo.contains_key(&root) {
            return true;
        }
        if let Some((lhs_id, rhs_id)) = cmp_ids
            && (root == lhs_id || root == rhs_id)
        {
            let Ok((dims, shape)) = self.infer_sliced_dims_shape(root) else {
                return false;
            };
            let total: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            memo.insert(root, (dims, shape, vec![0.0; total]));
            return true;
        }
        if let Some(pre) = self.expr_overrides.get(&root) {
            let sliced = slice_sym_tensor(pre, &self.slice_dims);
            let mut vals = Vec::with_capacity(sliced.data.len());
            for e in &sliced.data {
                if let Some(c) = e.as_const() {
                    if !c.is_finite() {
                        return false;
                    }
                    vals.push(c);
                } else {
                    vals.push(0.0);
                }
            }
            memo.insert(root, (sliced.dims, sliced.shape, vals));
            return true;
        }
        let Some(node) = self.density.exprs.get(root) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => {
                    let v = lit_to_f64(lit);
                    if !v.is_finite() {
                        return false;
                    }
                    memo.insert(root, (Vec::new(), Vec::new(), vec![v]));
                    true
                }
                Atom::PlateIndex(d) => {
                    let Some(&idx) = self.plate_indices.get(d) else {
                        return false;
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let v = idx as f64;
                    memo.insert(root, (Vec::new(), Vec::new(), vec![v]));
                    true
                }
                Atom::Fill { value } => {
                    let v = lit_to_f64(value);
                    if !v.is_finite() {
                        return false;
                    }
                    let out_dims = filter_sliced_dims(dims, &self.slice_dims, &self.presliced_dims);
                    let mut shape = Vec::with_capacity(out_dims.len());
                    for d in &out_dims {
                        let Some(&sz) = self.dim_sizes.get(d) else {
                            return false;
                        };
                        shape.push(sz);
                    }
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    memo.insert(root, (out_dims, shape, vec![v; len]));
                    true
                }
                Atom::Ref(vid) => {
                    let Some(t) = self.vars.get(vid) else {
                        return false;
                    };
                    let sliced = slice_sym_tensor(t, &self.slice_dims);
                    let mut vals = Vec::with_capacity(sliced.data.len());
                    for e in &sliced.data {
                        if let Some(c) = e.as_const() {
                            if !c.is_finite() {
                                return false;
                            }
                            vals.push(c);
                        } else {
                            // Dynamic leaves are masked to 0.0 on untaken lanes.
                            vals.push(0.0);
                        }
                    }
                    memo.insert(root, (sliced.dims, sliced.shape, vals));
                    true
                }
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                if self.expr_overrides.contains_key(source) {
                    return false;
                }
                let Some(ExprKind::Atom {
                    atom: Atom::Ref(vid),
                    ..
                }) = self.density.exprs.get(*source).map(|n| &n.kind)
                else {
                    return false;
                };
                let Some(src) = self.vars.get(vid) else {
                    return false;
                };
                let empty_dims = BTreeSet::new();
                let empty_vars = BTreeSet::new();
                let Some(idx_t) = self.try_eval_static_index(*index, &empty_dims, &empty_vars)
                else {
                    return false;
                };
                let Ok(gathered) = gather_tensor(src, *dim, *axis, &idx_t) else {
                    return false;
                };
                let sliced = slice_sym_tensor(&gathered, &self.slice_dims);
                let mut vals = Vec::with_capacity(sliced.data.len());
                for e in &sliced.data {
                    if let Some(c) = e.as_const() {
                        if !c.is_finite() {
                            return false;
                        }
                        vals.push(c);
                    } else {
                        vals.push(0.0);
                    }
                }
                memo.insert(root, (sliced.dims, sliced.shape, vals));
                true
            }
            ExprKind::Map { op, args } => {
                if let MapOp::Expand(dim) = *op {
                    if args.len() != 1 || !self.verify_masked_select_branch(args[0], cmp_ids, memo)
                    {
                        return false;
                    }
                    let (src_dims, src_shape, src_vals) = memo[&args[0]].clone();
                    if src_dims.contains(&dim)
                        || self.slice_dims.contains_key(&dim)
                        || self.presliced_dims.contains_key(&dim)
                    {
                        memo.insert(root, (src_dims, src_shape, src_vals));
                        return true;
                    }
                    let Some(&sz) = self.dim_sizes.get(&dim) else {
                        return false;
                    };
                    let mut out_dims = src_dims;
                    out_dims.push(dim);
                    let mut out_shape = src_shape;
                    out_shape.push(sz);
                    let mut out_vals = Vec::with_capacity(src_vals.len() * sz);
                    for v in src_vals {
                        for _ in 0..sz {
                            out_vals.push(v);
                        }
                    }
                    memo.insert(root, (out_dims, out_shape, out_vals));
                    return true;
                }
                if !matches!(
                    op,
                    MapOp::Neg
                        | MapOp::Abs
                        | MapOp::Tanh
                        | MapOp::Sigmoid
                        | MapOp::Softplus
                        | MapOp::Log1pExp
                        | MapOp::Sin
                        | MapOp::Cos
                        | MapOp::Atan
                        | MapOp::TanHalfInv
                        | MapOp::Relu
                        | MapOp::NormalCdf
                        | MapOp::LogAddExp
                        | MapOp::Add
                        | MapOp::Sub
                        | MapOp::Mul
                        | MapOp::Square
                        | MapOp::Log
                        | MapOp::Log1p
                        | MapOp::Sqrt
                        | MapOp::Inv
                        | MapOp::Div
                        | MapOp::Exp
                        | MapOp::Expm1
                        | MapOp::Logit
                        | MapOp::Lgamma
                        | MapOp::Erfcx
                        | MapOp::BesselIve
                ) {
                    return false;
                }
                for &a in args {
                    if !self.verify_masked_select_branch(a, cmp_ids, memo) {
                        return false;
                    }
                }
                let shapes: Vec<(&[DimId], &[usize])> = args
                    .iter()
                    .map(|a| {
                        let (d, s, _) = &memo[a];
                        (d.as_slice(), s.as_slice())
                    })
                    .collect();
                let Ok((out_dims, out_shape)) = broadcast_dims_nary(&shapes) else {
                    return false;
                };
                let total: usize = out_shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(out_shape.is_empty()));
                let mut out_vals = Vec::with_capacity(total);
                let out_strides = row_major_strides(&out_shape);
                let arg_strides: Vec<Vec<usize>> =
                    args.iter().map(|a| row_major_strides(&memo[a].1)).collect();
                let arg_axes: Vec<Vec<usize>> = match args
                    .iter()
                    .map(|a| sym_axis_positions(&memo[a].0, &out_dims))
                    .collect::<Result<Vec<_>, _>>()
                {
                    Ok(ax) => ax,
                    Err(_) => return false,
                };
                for flat in 0..total {
                    let coords = unflatten_coords(flat, &out_strides, &out_shape);
                    let mut av = [0.0_f64; 2];
                    for (k, &a_id) in args.iter().enumerate() {
                        let mut a_flat = 0_usize;
                        for (ax_idx, &out_ax) in arg_axes[k].iter().enumerate() {
                            a_flat += coords[out_ax] * arg_strides[k][ax_idx];
                        }
                        av[k] = memo[&a_id].2[a_flat];
                    }
                    // On untaken lanes, maskable unsafe ops receive their safe interior point
                    // (or keep a provably safe finite constant).
                    let val = match op {
                        MapOp::Neg => -av[0],
                        MapOp::Abs => av[0].abs(),
                        MapOp::Tanh => av[0].tanh(),
                        MapOp::Sigmoid => numenomics_core::special::sigmoid(av[0]),
                        MapOp::Softplus | MapOp::Log1pExp => {
                            numenomics_core::special::softplus(av[0])
                        }
                        MapOp::Sin => av[0].sin(),
                        MapOp::Cos => av[0].cos(),
                        MapOp::Atan => av[0].atan(),
                        MapOp::TanHalfInv => 2.0 * av[0].atan(),
                        MapOp::Relu => av[0].max(0.0),
                        MapOp::NormalCdf => numenomics_core::special::normal_lcdf(av[0]).exp(),
                        MapOp::LogAddExp => numenomics_core::special::log_add_exp(av[0], av[1]),
                        MapOp::Add => av[0] + av[1],
                        MapOp::Sub => av[0] - av[1],
                        MapOp::Mul => av[0] * av[1],
                        MapOp::Square => {
                            if !(av[0] + av[0]).is_finite() {
                                return false;
                            }
                            av[0] * av[0]
                        }
                        MapOp::Log => {
                            if av[0] > 0.0 && av[0].is_finite() {
                                av[0].ln()
                            } else {
                                0.0 // masked to 1.0 -> ln(1.0) = 0.0
                            }
                        }
                        MapOp::Log1p => {
                            if av[0] > -1.0 && av[0].is_finite() {
                                av[0].ln_1p()
                            } else {
                                0.0 // masked to 0.0 -> ln1p(0.0) = 0.0
                            }
                        }
                        MapOp::Sqrt => {
                            if av[0] > 0.0 && av[0].is_finite() {
                                av[0].sqrt()
                            } else {
                                1.0 // masked to 1.0 -> sqrt(1.0) = 1.0
                            }
                        }
                        MapOp::Inv => {
                            let r = 1.0 / av[0];
                            if av[0] != 0.0 && av[0].is_finite() && r.is_finite() {
                                r
                            } else {
                                1.0 // masked to 1.0 -> 1.0 / 1.0 = 1.0
                            }
                        }
                        MapOp::Div => {
                            // Numerator masked to 0.0 (if dynamic/unsafe), denominator to 1.0.
                            let safe_b = if av[1].abs() >= 1e-150 && av[1].abs() <= 1e150 {
                                av[1]
                            } else {
                                1.0
                            };
                            av[0] / safe_b
                        }
                        MapOp::Exp => {
                            let e = av[0].exp();
                            if e.is_finite() { e } else { 1.0 }
                        }
                        MapOp::Expm1 => {
                            let e = av[0].exp_m1();
                            if e.is_finite() { e } else { 0.0 }
                        }
                        MapOp::Logit => {
                            if av[0] > 0.0 && av[0] < 1.0 {
                                av[0].ln() - (-av[0]).ln_1p()
                            } else {
                                0.0 // masked to 0.5 -> logit(0.5) = 0.0
                            }
                        }
                        MapOp::Lgamma => {
                            if av[0] > 0.0 && av[0].is_finite() {
                                let lg = lgamma(av[0]);
                                if lg.is_finite() { lg } else { 0.0 }
                            } else {
                                0.0 // masked to 1.0 -> lgamma(1.0) = 0.0
                            }
                        }
                        MapOp::Erfcx => {
                            let e = numenomics_core::special::erfcx(av[0]);
                            if e.is_finite() { e } else { 1.0 }
                        }
                        MapOp::BesselIve => {
                            let e = numenomics_core::special::bessel_ive(av[0], av[1]);
                            if e.is_finite() { e } else { 0.0 }
                        }
                        _ => return false,
                    };
                    if !val.is_finite() {
                        return false;
                    }
                    out_vals.push(val);
                }
                memo.insert(root, (out_dims, out_shape, out_vals));
                true
            }
            ExprKind::Reduce { .. }
            | ExprKind::Contract { .. }
            | ExprKind::LinOp(_)
            | ExprKind::Scan { .. }
            | ExprKind::Call { .. } => false,
        }
    }

    /// Masks `tensor` against `cmp(lhs_t, rhs_t)` so untaken lanes carry `safe_const`,
    /// preserving any element that already satisfies `skip_const(c)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mask_tensor_for_select(
        &mut self,
        tensor: &SymTensor,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        active_on_then: bool,
        safe_const: f64,
        skip_const: impl Fn(f64) -> bool,
    ) -> Result<SymTensor, String> {
        if tensor
            .data
            .iter()
            .all(|e| e.as_const().is_some_and(&skip_const))
        {
            return Ok(tensor.clone());
        }
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(&tensor.dims, &tensor.shape), (cond_dims, cond_shape)])?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut lhs_vec = Vec::with_capacity(total);
        let mut rhs_vec = Vec::with_capacity(total);
        let mut then_vec = Vec::with_capacity(total);
        let mut else_vec = Vec::with_capacity(total);
        let mut mask_positions = Vec::with_capacity(total);
        let mut out_data = Vec::with_capacity(total);
        let safe_e = Expr::c(safe_const);
        for flat in 0..total {
            let elem = index_broadcast(tensor, &out_dims, &out_shape, flat)?;
            if elem.as_const().is_some_and(&skip_const) {
                out_data.push(elem);
            } else {
                mask_positions.push(flat);
                out_data.push(Expr::c(0.0));
                lhs_vec.push(index_broadcast(lhs_t, &out_dims, &out_shape, flat)?);
                rhs_vec.push(index_broadcast(rhs_t, &out_dims, &out_shape, flat)?);
                if active_on_then {
                    then_vec.push(elem);
                    else_vec.push(safe_e.clone());
                } else {
                    then_vec.push(safe_e.clone());
                    else_vec.push(elem);
                }
            }
        }
        if !mask_positions.is_empty() {
            let masked = self
                .builder
                .select_batch(cmp, &lhs_vec, &rhs_vec, &then_vec, &else_vec)?;
            for (pos, e) in mask_positions.into_iter().zip(masked) {
                out_data[pos] = e;
            }
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    /// Lowers a verified select arm expression with branch-boundary leaf masking and
    /// unsafe-operator input masking, memoized by `ExprId` so shared subexpressions
    /// (including `lhs_id`/`rhs_id` from the condition) are computed and masked once.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn lower_masked_select_expr(
        &mut self,
        id: ExprId,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        cmp_ids: Option<(ExprId, ExprId)>,
        active_on_then: bool,
        memo: &mut BTreeMap<ExprId, SymTensor>,
    ) -> Result<SymTensor, String> {
        if let Some(cached) = memo.get(&id) {
            return Ok(cached.clone());
        }
        if let Some((lhs_id, rhs_id)) = cmp_ids {
            if id == lhs_id {
                let masked = self.mask_tensor_for_select(
                    lhs_t,
                    cmp,
                    lhs_t,
                    rhs_t,
                    cond_dims,
                    cond_shape,
                    active_on_then,
                    0.0,
                    f64::is_finite,
                )?;
                memo.insert(id, masked.clone());
                return Ok(masked);
            }
            if id == rhs_id {
                let masked = self.mask_tensor_for_select(
                    rhs_t,
                    cmp,
                    lhs_t,
                    rhs_t,
                    cond_dims,
                    cond_shape,
                    active_on_then,
                    0.0,
                    f64::is_finite,
                )?;
                memo.insert(id, masked.clone());
                return Ok(masked);
            }
        }
        if let Some(pre) = self.expr_overrides.get(&id).cloned() {
            let sliced = slice_sym_tensor(&pre, &self.slice_dims);
            let masked = self.mask_tensor_for_select(
                &sliced,
                cmp,
                lhs_t,
                rhs_t,
                cond_dims,
                cond_shape,
                active_on_then,
                0.0,
                f64::is_finite,
            )?;
            memo.insert(id, masked.clone());
            return Ok(masked);
        }
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?
            .clone();
        let result = match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => SymTensor::scalar(Expr::c(lit_to_f64(lit))),
                Atom::PlateIndex(d) => {
                    let idx = *self
                        .plate_indices
                        .get(d)
                        .ok_or_else(|| format!("unbound plate index {d:?}"))?;
                    #[allow(clippy::cast_precision_loss)]
                    SymTensor::scalar(Expr::c(idx as f64))
                }
                Atom::Fill { value } => {
                    let out_dims = filter_sliced_dims(dims, &self.slice_dims, &self.presliced_dims);
                    let shape: Vec<usize> = out_dims.iter().map(|d| self.dim_sizes[d]).collect();
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = Expr::c(lit_to_f64(value));
                    SymTensor::from_vec(out_dims, shape, vec![c; len])
                }
                Atom::Ref(vid) => {
                    let t = self
                        .vars
                        .get(vid)
                        .ok_or_else(|| format!("unresolved variable reference {vid:?}"))?
                        .clone();
                    let sliced = slice_sym_tensor(&t, &self.slice_dims);
                    self.mask_tensor_for_select(
                        &sliced,
                        cmp,
                        lhs_t,
                        rhs_t,
                        cond_dims,
                        cond_shape,
                        active_on_then,
                        0.0,
                        f64::is_finite,
                    )?
                }
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let gathered = self.lower_gather(*source, *dim, *axis, *index)?;
                let sliced = slice_sym_tensor(&gathered, &self.slice_dims);
                self.mask_tensor_for_select(
                    &sliced,
                    cmp,
                    lhs_t,
                    rhs_t,
                    cond_dims,
                    cond_shape,
                    active_on_then,
                    0.0,
                    f64::is_finite,
                )?
            }
            ExprKind::Map { op, args } => {
                if let MapOp::Expand(dim) = *op {
                    let src = self.lower_masked_select_expr(
                        args[0],
                        cmp,
                        lhs_t,
                        rhs_t,
                        cond_dims,
                        cond_shape,
                        cmp_ids,
                        active_on_then,
                        memo,
                    )?;
                    if src.dims.contains(&dim)
                        || self.slice_dims.contains_key(&dim)
                        || self.presliced_dims.contains_key(&dim)
                    {
                        src
                    } else {
                        let sz = self.dim_sizes[&dim];
                        let mut dims = src.dims.clone();
                        dims.push(dim);
                        let mut shape = src.shape.clone();
                        shape.push(sz);
                        let mut data = Vec::with_capacity(src.data.len() * sz);
                        for e in &src.data {
                            for _ in 0..sz {
                                data.push(e.clone());
                            }
                        }
                        SymTensor::from_vec(dims, shape, data)
                    }
                } else {
                    let mut evaluated = Vec::with_capacity(args.len());
                    for &a in args {
                        evaluated.push(self.lower_masked_select_expr(
                            a,
                            cmp,
                            lhs_t,
                            rhs_t,
                            cond_dims,
                            cond_shape,
                            cmp_ids,
                            active_on_then,
                            memo,
                        )?);
                    }
                    // Mask unsafe op inputs BEFORE applying the op or any domain witnesses.
                    match op {
                        MapOp::Log => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c > 0.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Log1p => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c > -1.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Sqrt => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c > 0.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Inv => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c != 0.0 && c.is_finite() && (1.0 / c).is_finite(),
                            )?;
                        }
                        MapOp::Div => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && c.abs() <= 1e150,
                            )?;
                            evaluated[1] = self.mask_tensor_for_select(
                                &evaluated[1],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c.is_finite() && c.abs() >= 1e-150 && c.abs() <= 1e150,
                            )?;
                        }
                        MapOp::Exp => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && c.exp().is_finite(),
                            )?;
                        }
                        MapOp::Expm1 => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && c.exp_m1().is_finite(),
                            )?;
                        }
                        MapOp::Logit => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.5,
                                |c| c > 0.0 && c < 1.0 && c.is_finite(),
                            )?;
                        }
                        MapOp::Lgamma => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                1.0,
                                |c| c > 0.0 && c.is_finite() && lgamma(c).is_finite(),
                            )?;
                        }
                        MapOp::Erfcx => {
                            evaluated[0] = self.mask_tensor_for_select(
                                &evaluated[0],
                                cmp,
                                lhs_t,
                                rhs_t,
                                cond_dims,
                                cond_shape,
                                active_on_then,
                                0.0,
                                |c| c.is_finite() && numenomics_core::special::erfcx(c).is_finite(),
                            )?;
                        }
                        _ => {}
                    }
                    let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
                    let total: usize = out_shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(out_shape.is_empty()));
                    let mut out_data = Vec::with_capacity(total);
                    for flat in 0..total {
                        let elems: Vec<Expr> = evaluated
                            .iter()
                            .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                            .collect::<Result<_, _>>()?;
                        let e = match op {
                            MapOp::Neg => -elems[0].clone(),
                            MapOp::Exp => elems[0].clone().exp(),
                            MapOp::Log => {
                                let x = elems[0].clone();
                                if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
                                    x.ln()
                                } else {
                                    x.clone().apply(UnOp::AssertPosFinite) + x.ln()
                                }
                            }
                            MapOp::Log1p => {
                                let x = elems[0].clone();
                                if x.as_const().is_some_and(|c| c > -1.0 && c.is_finite()) {
                                    x.apply(UnOp::Ln1p)
                                } else {
                                    (Expr::c(1.0) + x.clone()).apply(UnOp::AssertPosFinite)
                                        + x.apply(UnOp::Ln1p)
                                }
                            }
                            MapOp::Sqrt => elems[0].clone().sqrt(),
                            MapOp::Abs => elems[0].clone().abs(),
                            MapOp::Tanh => {
                                let x = elems[0].clone();
                                let x_fin = if x.as_const().is_some_and(f64::is_finite) {
                                    x
                                } else {
                                    self.builder.bind(&(assert_finite_expr(x.clone()) + x))?
                                };
                                let two_x = Expr::c(2.0) * x_fin;
                                Expr::c(2.0) * two_x.sigmoid() - Expr::c(1.0)
                            }
                            MapOp::Sigmoid => elems[0].clone().sigmoid(),
                            MapOp::Softplus | MapOp::Log1pExp => elems[0].clone().softplus(),
                            MapOp::Logit => {
                                let x = elems[0].clone();
                                if x.as_const()
                                    .is_some_and(|c| c > 0.0 && c < 1.0 && c.is_finite())
                                {
                                    x.clone().ln() - (-x).apply(UnOp::Ln1p)
                                } else {
                                    x.clone().apply(UnOp::AssertPosFinite)
                                        + (Expr::c(1.0) - x.clone()).apply(UnOp::AssertPosFinite)
                                        + x.clone().ln()
                                        - (-x).apply(UnOp::Ln1p)
                                }
                            }
                            MapOp::Sin => elems[0].clone().apply(UnOp::Sin),
                            MapOp::Cos => elems[0].clone().apply(UnOp::Cos),
                            MapOp::Atan => elems[0].clone().apply(UnOp::Atan),
                            MapOp::TanHalfInv => Expr::c(2.0) * elems[0].clone().apply(UnOp::Atan),
                            MapOp::Square => elems[0].clone().square(),
                            MapOp::Inv => {
                                let x = elems[0].clone();
                                if let Some(c) = x.as_const() {
                                    let r = 1.0 / c;
                                    if c != 0.0 && c.is_finite() && r.is_finite() {
                                        Expr::c(r)
                                    } else {
                                        Expr::c(f64::NAN)
                                    }
                                } else {
                                    let q = self.builder.bind(&x.clone().recip())?;
                                    x.abs().apply(UnOp::AssertPosFinite)
                                        + assert_finite_expr(q.clone())
                                        + q
                                }
                            }
                            MapOp::Relu => elems[0].clone().fmax(Expr::c(0.0)),
                            MapOp::Expm1 => elems[0].clone().apply(UnOp::Expm1),
                            MapOp::Lgamma => {
                                let x = elems[0].clone();
                                x.clone().apply(UnOp::AssertPosFinite) + x.apply(UnOp::Lgamma)
                            }
                            MapOp::NormalCdf => elems[0].clone().normal_lcdf().exp(),
                            MapOp::Erfcx => self.erfcx_expr(&elems[0])?,
                            MapOp::BesselIve => Self::bessel_ive_expr(&elems[0], &elems[1])?,
                            MapOp::Add => elems[0].clone() + elems[1].clone(),
                            MapOp::Sub => elems[0].clone() - elems[1].clone(),
                            MapOp::Mul => elems[0].clone() * elems[1].clone(),
                            MapOp::Div => {
                                let a = elems[0].clone();
                                let b = elems[1].clone();
                                if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
                                    let q = ca / cb;
                                    if ca.is_finite()
                                        && cb != 0.0
                                        && cb.is_finite()
                                        && q.is_finite()
                                    {
                                        Expr::c(q)
                                    } else {
                                        Expr::c(f64::NAN)
                                    }
                                } else {
                                    let q = self.builder.bind(&(a / b.clone()))?;
                                    let guard = if b
                                        .as_const()
                                        .is_some_and(|c| c != 0.0 && c.is_finite())
                                    {
                                        assert_finite_expr(q.clone())
                                    } else {
                                        b.abs().apply(UnOp::AssertPosFinite)
                                            + assert_finite_expr(q.clone())
                                    };
                                    guard + q
                                }
                            }
                            MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                            other => {
                                return Err(format!(
                                    "unexpected MapOp::{other:?} in masked select lowering"
                                ));
                            }
                        };
                        out_data.push(self.builder.bind(&e)?);
                    }
                    SymTensor::from_vec(out_dims, out_shape, out_data)
                }
            }
            _ => {
                return Err("unexpected ExprKind in verified masked select lowering".into());
            }
        };
        memo.insert(id, result.clone());
        Ok(result)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_static_select(
        &mut self,
        cond_t: &SymTensor,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        let (mut any_true, mut any_false, mut any_nan) = (false, false, false);
        for e in &cond_t.data {
            let cv = e.as_const().unwrap_or(0.0);
            if cv.is_nan() {
                any_nan = true;
            } else if cv != 0.0 {
                any_true = true;
            } else {
                any_false = true;
            }
        }
        if !any_nan && (!any_false || !any_true) {
            let (taken_id, untaken_id) = if any_true {
                (then_id, else_id)
            } else {
                (else_id, then_id)
            };
            let taken_t = self.lower_expr(taken_id)?;
            let (untaken_dims, untaken_shape) = self.infer_sliced_dims_shape(untaken_id)?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[
                (&cond_t.dims, &cond_t.shape),
                (&taken_t.dims, &taken_t.shape),
                (&untaken_dims, &untaken_shape),
            ])?;
            return broadcast_sym_tensor(&taken_t, &out_dims, &out_shape);
        }
        if any_nan && cond_t.is_scalar() {
            let (td, ts) = self.infer_sliced_dims_shape(then_id)?;
            let (ed, es) = self.infer_sliced_dims_shape(else_id)?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[(&td, &ts), (&ed, &es)])?;
            let total: usize = out_shape
                .iter()
                .product::<usize>()
                .max(usize::from(out_shape.is_empty()));
            return Ok(SymTensor::from_vec(
                out_dims,
                out_shape,
                vec![Expr::c(f64::NAN); total],
            ));
        }
        self.lower_static_mixed_vector_select(cond_t, then_id, else_id)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_static_mixed_vector_select(
        &mut self,
        cond_t: &SymTensor,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        let (td, ts) = self.infer_sliced_dims_shape(then_id)?;
        let (ed, es) = self.infer_sliced_dims_shape(else_id)?;
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(&cond_t.dims, &cond_t.shape), (&td, &ts), (&ed, &es)])?;
        let cond_pos = sym_axis_positions(&cond_t.dims, &out_dims)?;
        let (rem_axes, rem_dims, rem_shape) = remaining_axes(&out_dims, &out_shape, &cond_pos);
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let rem_total: usize = rem_shape
            .iter()
            .product::<usize>()
            .max(usize::from(rem_shape.is_empty()));
        let mut out_data = vec![Expr::c(0.0); out_total];
        let cond_strides = row_major_strides(&cond_t.shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);

        for (c_flat, ce) in cond_t.data.iter().enumerate() {
            let cv = ce.as_const().unwrap_or(0.0);
            let c_coords = unflatten_coords(c_flat, &cond_strides, &cond_t.shape);
            let base_off: usize = cond_pos
                .iter()
                .zip(&c_coords)
                .map(|(&ax, &coord)| coord * out_strides[ax])
                .sum();
            if cv.is_nan() {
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
            let take_then = cv != 0.0;
            push_slice_dims(&mut self.slice_dims, &cond_t.dims, &c_coords);
            let lane_res = self.lower_expr(if take_then { then_id } else { else_id });
            pop_slice_dims(&mut self.slice_dims, &cond_t.dims);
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

    /// Hoists domain-safe `Reduce` (`Sum`/`LogSumExp`) sub-expressions that reduce any axis
    /// in `cond_dims` once into the parent builder and binds them in `self.expr_overrides`,
    /// avoiding quadratic `O(N^2)` re-lowering and full-array captures inside vector `select`.
    pub(super) fn hoist_safe_lane_invariant_reduces(
        &mut self,
        roots: &[ExprId],
        cond_dims: &[DimId],
    ) -> Result<Vec<(ExprId, Option<SymTensor>)>, String> {
        let mut to_hoist = Vec::new();
        let mut seen = BTreeSet::new();
        let mut stack: Vec<ExprId> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) || self.expr_overrides.contains_key(&id) {
                continue;
            }
            let Some(node) = self.density.exprs.get(id) else {
                continue;
            };
            match &node.kind {
                ExprKind::Reduce { op, arg, dims } => {
                    if matches!(op, ReduceOp::Sum | ReduceOp::LogSumExp)
                        && dims.iter().any(|d| cond_dims.contains(d))
                        && expr_is_domain_safe(self.density, id)
                    {
                        to_hoist.push(id);
                    } else if !dims.iter().any(|d| cond_dims.contains(d)) {
                        stack.push(*arg);
                    }
                }
                ExprKind::Map { op, args } => {
                    if matches!(op, MapOp::Select | MapOp::And | MapOp::Or) {
                        if let Some(&first) = args.first() {
                            stack.push(first);
                        }
                    } else {
                        stack.extend(args.iter().copied());
                    }
                }
                ExprKind::Atom { .. }
                | ExprKind::Gather { .. }
                | ExprKind::Contract { .. }
                | ExprKind::LinOp(_)
                | ExprKind::Scan { .. }
                | ExprKind::Call { .. } => {}
            }
        }
        let mut saved = Vec::with_capacity(to_hoist.len());
        for rid in to_hoist {
            let mut t = self.lower_expr(rid)?;
            for e in &mut t.data {
                *e = self.builder.bind(e)?;
            }
            saved.push((rid, self.expr_overrides.insert(rid, t)));
        }
        Ok(saved)
    }

    pub(super) fn restore_overrides(&mut self, saved: Vec<(ExprId, Option<SymTensor>)>) {
        for (eid, prev) in saved.into_iter().rev() {
            if let Some(old) = prev {
                self.expr_overrides.insert(eid, old);
            } else {
                self.expr_overrides.remove(&eid);
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn lower_dynamic_vector_select_isolated(
        &mut self,
        cmp: BranchCmp,
        lhs_t: &SymTensor,
        rhs_t: &SymTensor,
        cond_dims: &[DimId],
        cond_shape: &[usize],
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<SymTensor, String> {
        let (td, ts) = self.infer_sliced_dims_shape(then_id)?;
        let (ed, es) = self.infer_sliced_dims_shape(else_id)?;
        let (out_dims, out_shape) =
            broadcast_dims_nary(&[(cond_dims, cond_shape), (&td, &ts), (&ed, &es)])?;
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
        let mut out_data = vec![Expr::c(0.0); out_total];
        let cond_strides = row_major_strides(cond_shape);
        let out_strides = row_major_strides(&out_shape);
        let rem_strides = row_major_strides(&rem_shape);

        let all_exprs = [then_id, else_id];
        let hoisted = self.hoist_safe_lane_invariant_reduces(&all_exprs, cond_dims)?;
        let loop_res: Result<(), String> = (|| {
            for c_flat in 0..cond_total {
                let c_coords = unflatten_coords(c_flat, &cond_strides, cond_shape);
                let mut lane_slice: BTreeMap<DimId, Vec<usize>> = BTreeMap::new();
                push_slice_dims(&mut lane_slice, cond_dims, &c_coords);
                let (captured, mut then_ctx, mut else_ctx) =
                    self.isolated_branch_ctxs_for(&all_exprs, &lane_slice);
                let n_cap = captured.len();
                let then_t = Self::lower_expr_or_oob(&mut then_ctx, then_id, n_cap)?;
                let else_t = Self::lower_expr_or_oob(&mut else_ctx, else_id, n_cap)?;
                let then_b_t = broadcast_sym_tensor(&then_t, &rem_dims, &rem_shape)?;
                let else_b_t = broadcast_sym_tensor(&else_t, &rem_dims, &rem_shape)?;
                let then_map = then_ctx.builder.finish_vector_map(&then_b_t.data)?;
                let else_map = else_ctx.builder.finish_vector_map(&else_b_t.data)?;
                let lhs_e = index_broadcast(lhs_t, cond_dims, cond_shape, c_flat)?;
                let rhs_e = index_broadcast(rhs_t, cond_dims, cond_shape, c_flat)?;
                let lane_out = self
                    .builder
                    .cond_branch_maps(cmp, lhs_e, rhs_e, &captured, then_map, else_map)?;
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
