use super::tensor::{
    assert_finite_expr, bcast_elem, broadcast_shape, filter_sliced_dims, gather_tensor,
    index_broadcast, lit_to_f64, pop_front_slice_dim, push_front_slice_dim, row_major_strides,
    slice_sym_tensor, squared_dist, sum_exprs,
};
use super::{LowerCtx, MIN_MATMUL_WORK, SymTensor};
use numenomics_ir::density_builder::BranchCmp;
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{
    Atom, DimId, ExprId, ExprKind, GpKernel, LinOp, MapOp, ReduceOp, ScanOutput,
    THIN_QR_Q_AST_KERNEL, VarId,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

impl LowerCtx<'_> {
    pub(super) fn lower_expr(&mut self, id: ExprId) -> Result<SymTensor, String> {
        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor = false;
        let res = self.lower_expr_inner(id);
        self.unconditional_factor = prev_uncond;
        res
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_expr_inner(&mut self, id: ExprId) -> Result<SymTensor, String> {
        if let Some(pre) = self.expr_overrides.get(&id) {
            return Ok(slice_sym_tensor(pre, &self.slice_dims));
        }
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?;
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => Ok(SymTensor::scalar(Expr::c(lit_to_f64(lit)))),
                Atom::PlateIndex(d) => {
                    let idx = *self
                        .plate_indices
                        .get(d)
                        .ok_or_else(|| format!("unbound plate index {d:?}"))?;
                    #[allow(clippy::cast_precision_loss)]
                    Ok(SymTensor::scalar(Expr::c(idx as f64)))
                }
                Atom::Fill { value } => {
                    let out_dims = filter_sliced_dims(dims, &self.slice_dims, &self.presliced_dims);
                    let shape: Vec<usize> = out_dims.iter().map(|d| self.dim_sizes[d]).collect();
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = Expr::c(lit_to_f64(value));
                    Ok(SymTensor::from_vec(out_dims, shape, vec![c; len]))
                }
                Atom::Ref(vid) => {
                    let t = self
                        .vars
                        .get(vid)
                        .ok_or_else(|| format!("unresolved variable reference {vid:?}"))?;
                    Ok(slice_sym_tensor(t, &self.slice_dims))
                }
            },
            ExprKind::Map { op, args } => {
                if matches!(
                    op,
                    MapOp::Not
                        | MapOp::And
                        | MapOp::Or
                        | MapOp::Lt
                        | MapOp::Le
                        | MapOp::Gt
                        | MapOp::Ge
                        | MapOp::Eq
                        | MapOp::Ne
                ) {
                    self.lower_bool_map(*op, args)
                } else {
                    self.lower_map(*op, args)
                }
            }
            ExprKind::Reduce { op, arg, dims } => {
                let saved: Vec<(DimId, Vec<usize>)> = dims
                    .iter()
                    .filter_map(|d| self.slice_dims.remove(d).map(|c| (*d, c)))
                    .collect();
                let res = self.lower_reduce(*op, *arg, dims);
                for (d, c) in saved {
                    self.slice_dims.insert(d, c);
                }
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                if self.slice_dims.is_empty() {
                    self.lower_gather(*source, *dim, *axis, *index)
                } else {
                    let saved = self.slice_dims.remove(dim);
                    let src_res = self.lower_expr(*source);
                    if let Some(c) = saved {
                        self.slice_dims.insert(*dim, c);
                    }
                    let src = src_res?;
                    let idx_t = self.lower_expr(*index)?;
                    let gathered = gather_tensor(&src, *dim, *axis, &idx_t)?;
                    Ok(slice_sym_tensor(&gathered, &self.slice_dims))
                }
            }
            ExprKind::Contract { inputs, output } => {
                if self.slice_dims.is_empty()
                    && self.expr_overrides.is_empty()
                    && output.is_empty()
                    && let Some((dim, values)) = self.row_products.get(&id)
                    && let Some(value) = self
                        .plate_indices
                        .get(dim)
                        .and_then(|i| values.get(*i))
                        .cloned()
                {
                    return Ok(SymTensor::scalar(value));
                }
                let saved = std::mem::take(&mut self.slice_dims);
                let res = self.lower_contract(inputs, output);
                self.slice_dims = saved;
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
            ExprKind::LinOp(lo) => {
                let saved = std::mem::take(&mut self.slice_dims);
                let res = self.lower_linop(lo);
                self.slice_dims = saved;
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => {
                let saved = std::mem::take(&mut self.slice_dims);
                let target_step = if *output == ScanOutput::All {
                    saved.get(seq_dim).and_then(|v| v.first().copied())
                } else {
                    None
                };
                let res = self.lower_scan(*seq_dim, *init, *carry_var, *body, *output, target_step);
                self.slice_dims = saved;
                let (tensor, already_sliced_seq) = res?;
                if already_sliced_seq {
                    let popped = pop_front_slice_dim(&mut self.slice_dims, *seq_dim);
                    let out = slice_sym_tensor(&tensor, &self.slice_dims);
                    if let Some(v) = popped {
                        push_front_slice_dim(&mut self.slice_dims, *seq_dim, v);
                    }
                    Ok(out)
                } else {
                    Ok(slice_sym_tensor(&tensor, &self.slice_dims))
                }
            }
            ExprKind::Call { kernel, args } => {
                let saved = std::mem::take(&mut self.slice_dims);
                let res = self.lower_call(kernel.0.as_str(), args);
                self.slice_dims = saved;
                Ok(slice_sym_tensor(&res?, &self.slice_dims))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_map(&mut self, op: MapOp, args: &[ExprId]) -> Result<SymTensor, String> {
        if op == MapOp::Select {
            return self.lower_select(args);
        }
        if op == MapOp::LogMix {
            return self.lower_log_mix(args);
        }
        if let MapOp::Expand(dim) = op {
            let src = self.lower_expr(args[0])?;
            // `expand(x, dim)` is idempotent (matches `check.rs` and `RefInterpreter`):
            // if `dim` is already present in `src` (or currently sliced/pre-sliced), it is a no-op.
            if src.dims.contains(&dim)
                || self.slice_dims.contains_key(&dim)
                || self.presliced_dims.contains_key(&dim)
            {
                return Ok(src);
            }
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
            return Ok(SymTensor::from_vec(dims, shape, data));
        }

        let mut evaluated = Vec::with_capacity(args.len());
        for &a in args {
            evaluated.push(self.lower_expr(a)?);
        }

        // Broadcast across scalar/matching-shape/order-preserving subsequence tensors.
        let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        // A data-only vector shifted by a scalar is common in centered
        // designs. Reuse its buffer without allocating a broadcast tuple or
        // interning a temporary tape node per observation. Non-finite inputs
        // still go through the ordinary missing-data and domain checks.
        if let [values, shift] = evaluated.as_mut_slice()
            && matches!(op, MapOp::Sub | MapOp::Add | MapOp::Mul)
            && total >= MIN_MATMUL_WORK
            && values.dims == out_dims
            && shift.is_scalar()
            && let Expr::Const(c) = shift.data[0]
            && c.is_finite()
            && values
                .data
                .iter()
                .all(|e| matches!(e, Expr::Const(v) if v.is_finite()))
        {
            for e in &mut values.data {
                if let Expr::Const(v) = e {
                    *v = match op {
                        MapOp::Sub => *v - c,
                        MapOp::Add => *v + c,
                        _ => *v * c,
                    };
                }
            }
            return Ok(SymTensor::from_vec(
                out_dims,
                out_shape,
                std::mem::take(&mut values.data),
            ));
        }
        let mut out_data = Vec::with_capacity(total);

        for flat in 0..total {
            let elems: Vec<Expr> = evaluated
                .iter()
                .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                .collect::<Result<_, _>>()?;
            if self.has_mi_nonfinite_data
                && elems
                    .iter()
                    .any(|x| x.as_const().is_some_and(|c| !c.is_finite()))
            {
                return Err(format!("non-finite operand in `{op:?}` from unmasked data"));
            }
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
                MapOp::CauchitInv => {
                    let x = elems[0].clone();
                    let neg_tail = (-x.clone().recip()).apply(UnOp::Atan)
                        * Expr::c(std::f64::consts::FRAC_1_PI);
                    let main_branch = Expr::c(0.5)
                        + x.clone().apply(UnOp::Atan) * Expr::c(std::f64::consts::FRAC_1_PI);
                    self.cond_or(BranchCmp::Lt, x, Expr::c(-1.0), neg_tail, main_branch)?
                }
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
                        x.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone()) + q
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
                MapOp::LogBesselI0 => self.log_bessel_i0_expr(elems[0].clone())?,
                MapOp::PhiApprox => {
                    let x = elems[0].clone();
                    let arg = Expr::c(0.07056) * x.clone().powi(3) + Expr::c(1.5976) * x;
                    arg.sigmoid()
                }
                MapOp::CloglogInv => -(-elems[0].clone().exp()).apply(UnOp::Expm1),
                MapOp::Add => elems[0].clone() + elems[1].clone(),
                MapOp::Sub => elems[0].clone() - elems[1].clone(),
                MapOp::Mul => elems[0].clone() * elems[1].clone(),
                MapOp::Div => {
                    let a = elems[0].clone();
                    let b = elems[1].clone();
                    if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
                        let q = ca / cb;
                        if ca.is_finite() && cb != 0.0 && cb.is_finite() && q.is_finite() {
                            Expr::c(q)
                        } else {
                            Expr::c(f64::NAN)
                        }
                    } else {
                        let q = self.builder.bind(&(a / b.clone()))?;
                        let guard = if b.as_const().is_some_and(|c| c != 0.0 && c.is_finite()) {
                            assert_finite_expr(q.clone())
                        } else {
                            b.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone())
                        };
                        guard + q
                    }
                }
                MapOp::Pow => {
                    if let (Some(b), Some(p)) = (elems[0].as_const(), elems[1].as_const()) {
                        Expr::c(b.powf(p))
                    } else if let Some(p) = elems[1].as_const() {
                        let p_round = p.round();
                        #[allow(clippy::cast_precision_loss)]
                        let max_int_exp = (i64::MAX / 2) as f64;
                        if p.is_finite()
                            && (p_round - p).abs() == 0.0
                            && p_round.abs() <= max_int_exp
                        {
                            #[allow(clippy::cast_possible_truncation)]
                            let pi = p_round as i64;
                            self.pow_int(elems[0].clone(), pi)?
                        } else if (p - 0.5).abs() == 0.0 {
                            elems[0].clone().sqrt()
                        } else {
                            (elems[1].clone() * elems[0].clone().ln()).exp()
                        }
                    } else {
                        (elems[1].clone() * elems[0].clone().ln()).exp()
                    }
                }
                MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                MapOp::LogDiffExp => elems[0].clone().log_diff_exp(elems[1].clone()),
                MapOp::Hypot => self.builder.hypot(elems[0].clone(), elems[1].clone())?,
                MapOp::BesselIve => Self::bessel_ive_expr(&elems[0], &elems[1])?,
                MapOp::Floor => self.builder.floor(elems[0].clone())?,
                MapOp::Ceil => self.builder.ceil(elems[0].clone())?,
                other => {
                    return Err(format!(
                        "MapOp::{other:?} is not yet supported in CompiledDensity lowering"
                    ));
                }
            };
            let bound = self.builder.bind(&e)?;
            out_data.push(bound);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    pub(super) fn var_static_dims(&self, vid: VarId) -> Option<Vec<DimId>> {
        if let Some(t) = self.vars.get(&vid) {
            return Some(t.dims.clone());
        }
        self.density
            .state_vars
            .iter()
            .chain(&self.density.data_vars)
            .chain(&self.density.deterministic_vars)
            .find(|v| v.id == vid)
            .map(|v| v.ty.dims.clone())
    }

    /// Evaluates a constant/plate-indexed integer index expression without touching `self.builder`.
    pub(super) fn try_eval_static_index(
        &self,
        id: ExprId,
        shadowed_dims: &BTreeSet<DimId>,
        shadowed_vars: &BTreeSet<VarId>,
    ) -> Option<SymTensor> {
        if let Some(pre) = self.expr_overrides.get(&id) {
            return pre
                .data
                .iter()
                .all(|e| e.as_const().is_some())
                .then(|| pre.clone());
        }
        let node = self.density.exprs.get(id)?;
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => Some(SymTensor::scalar(Expr::c(lit_to_f64(lit)))),
                Atom::PlateIndex(d) => {
                    if shadowed_dims.contains(d) {
                        return None;
                    }
                    let idx = *self.plate_indices.get(d)?;
                    #[allow(clippy::cast_precision_loss)]
                    Some(SymTensor::scalar(Expr::c(idx as f64)))
                }
                Atom::Fill { value } => {
                    let shape: Vec<usize> = dims
                        .iter()
                        .map(|d| self.dim_sizes.get(d).copied())
                        .collect::<Option<_>>()?;
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = Expr::c(lit_to_f64(value));
                    Some(SymTensor::from_vec(dims.clone(), shape, vec![c; len]))
                }
                Atom::Ref(vid) => {
                    if shadowed_vars.contains(vid) {
                        return None;
                    }
                    let t = self.vars.get(vid)?;
                    t.data
                        .iter()
                        .all(|e| e.as_const().is_some())
                        .then(|| t.clone())
                }
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let t = self.try_eval_static_gather(
                    *source,
                    *dim,
                    *axis,
                    *index,
                    shadowed_dims,
                    shadowed_vars,
                )?;
                t.data.iter().all(|e| e.as_const().is_some()).then_some(t)
            }
            ExprKind::Map { op, args } => {
                let mut evaled = Vec::with_capacity(args.len());
                for &a in args {
                    evaled.push(self.try_eval_static_index(a, shadowed_dims, shadowed_vars)?);
                }
                let (out_dims, out_shape) = broadcast_shape(&evaled).ok()?;
                let total: usize = out_shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(out_shape.is_empty()));
                let mut out_data = Vec::with_capacity(total);
                for flat in 0..total {
                    let mut vals = Vec::with_capacity(evaled.len());
                    for t in &evaled {
                        let c = index_broadcast(t, &out_dims, &out_shape, flat)
                            .ok()?
                            .as_const()?;
                        vals.push(c);
                    }
                    let v = match op {
                        MapOp::Neg => -vals[0],
                        MapOp::Add => vals[0] + vals[1],
                        MapOp::Sub => vals[0] - vals[1],
                        MapOp::Mul => vals[0] * vals[1],
                        _ => return None,
                    };
                    out_data.push(Expr::c(v));
                }
                Some(SymTensor::from_vec(out_dims, out_shape, out_data))
            }
            _ => None,
        }
    }

    /// Resolves a `Gather` chain rooted at a parent variable (`x[i]`, `u[i, j]`, `alpha[g[i]]`)
    /// directly against `&self.vars` in `O(output_size)` without cloning the parent array.
    pub(super) fn try_eval_static_gather(
        &self,
        source: ExprId,
        dim: DimId,
        axis_occ: usize,
        index: ExprId,
        shadowed_dims: &BTreeSet<DimId>,
        shadowed_vars: &BTreeSet<VarId>,
    ) -> Option<SymTensor> {
        let idx_t = self.try_eval_static_index(index, shadowed_dims, shadowed_vars)?;
        if let Some(pre) = self.expr_overrides.get(&source) {
            return gather_tensor(pre, dim, axis_occ, &idx_t).ok();
        }
        match &self.density.exprs.get(source)?.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if shadowed_vars.contains(vid) {
                    return None;
                }
                let src = self.vars.get(vid)?;
                gather_tensor(src, dim, axis_occ, &idx_t).ok()
            }
            ExprKind::Gather {
                source: inner_src,
                dim: inner_dim,
                axis: inner_axis,
                index: inner_idx,
            } => {
                let src = self.try_eval_static_gather(
                    *inner_src,
                    *inner_dim,
                    *inner_axis,
                    *inner_idx,
                    shadowed_dims,
                    shadowed_vars,
                )?;
                gather_tensor(&src, dim, axis_occ, &idx_t).ok()
            }
            _ => None,
        }
    }
}

impl LowerCtx<'_> {
    pub(super) fn lower_log_mix(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        if args.len() != 3 {
            return Err("log_mix expects 3 arguments (p, lp1, lp2)".into());
        }
        let lp1_t = self.lower_expr(args[1])?;
        let lp2_t = self.lower_expr(args[2])?;
        // Saturation-safe path if `p` is a scalar `unit` IntervalLogit(0, 1) variable.
        let unit_u = if let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
        {
            self.unit_u_tensors
                .get(vid)
                .and_then(|t| (t.data.len() == 1).then(|| t.data[0].clone()))
        } else {
            None
        };
        let (ln_p, ln_1mp) = if let Some(u) = unit_u {
            (
                SymTensor::scalar(self.builder.bind(&-(-u.clone()).softplus())?),
                SymTensor::scalar(self.builder.bind(&-u.softplus())?),
            )
        } else {
            let p_t = self.lower_expr(args[0])?;
            let lp_data: Vec<Expr> = p_t
                .data
                .iter()
                .map(|p| self.builder.bind(&p.clone().ln()))
                .collect::<Result<_, _>>()?;
            let l1mp_data: Vec<Expr> = p_t
                .data
                .iter()
                .map(|p| self.builder.bind(&(-p.clone()).apply(UnOp::Ln1p)))
                .collect::<Result<_, _>>()?;
            (
                SymTensor::from_vec(p_t.dims.clone(), p_t.shape.clone(), lp_data),
                SymTensor::from_vec(p_t.dims, p_t.shape, l1mp_data),
            )
        };
        let tensors = [ln_p, ln_1mp, lp1_t, lp2_t];
        let (out_dims, out_shape) = broadcast_shape(&tensors)?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = Vec::with_capacity(total);
        for flat in 0..total {
            let a = index_broadcast(&tensors[0], &out_dims, &out_shape, flat)?
                + index_broadcast(&tensors[2], &out_dims, &out_shape, flat)?;
            let b = index_broadcast(&tensors[1], &out_dims, &out_shape, flat)?
                + index_broadcast(&tensors[3], &out_dims, &out_shape, flat)?;
            out_data.push(self.builder.bind(&a.log_add_exp(b))?);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    pub(super) fn lower_reduce(
        &mut self,
        op: ReduceOp,
        arg: ExprId,
        reduce_dims: &[DimId],
    ) -> Result<SymTensor, String> {
        let src = self.lower_expr(arg)?;
        if self.has_mi_nonfinite_data
            && src
                .data
                .iter()
                .any(|x| x.as_const().is_some_and(|c| !c.is_finite()))
        {
            return Err(format!(
                "non-finite operand in `{op:?}` reduction from unmasked data"
            ));
        }
        let mut red_remaining: Vec<DimId> = reduce_dims.to_vec();
        let mut kept_axes = Vec::new();
        let mut out_dims = Vec::new();
        let mut out_shape = Vec::new();
        let mut red_count = 1usize;
        for (ax, (&d, &s)) in src.dims.iter().zip(&src.shape).enumerate() {
            if let Some(pos) = red_remaining.iter().position(|&rd| rd == d) {
                red_remaining.remove(pos);
                red_count *= s;
            } else {
                kept_axes.push(ax);
                out_dims.push(d);
                out_shape.push(s);
            }
        }
        if !red_remaining.is_empty() {
            return Err(format!(
                "cannot reduce dims {red_remaining:?} missing from {:?}",
                src.dims
            ));
        }
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut buckets: Vec<Vec<Expr>> = vec![Vec::with_capacity(red_count); out_total];
        let src_strides = row_major_strides(&src.shape);
        let out_strides = row_major_strides(&out_shape);
        for (flat, expr) in src.data.into_iter().enumerate() {
            let mut out_flat = 0usize;
            for (out_ax, &src_ax) in kept_axes.iter().enumerate() {
                let coord = (flat / src_strides[src_ax]) % src.shape[src_ax];
                out_flat += coord * out_strides[out_ax];
            }
            buckets[out_flat].push(expr);
        }
        let mut out_data = Vec::with_capacity(out_total);
        for vals in buckets {
            if vals.is_empty() {
                return Err("cannot reduce empty tensor".into());
            }
            let reduced = match op {
                ReduceOp::Sum => sum_exprs(vals),
                ReduceOp::Mean => {
                    #[allow(clippy::cast_precision_loss)]
                    let n = vals.len() as f64;
                    sum_exprs(vals) * Expr::c(1.0 / n)
                }
                ReduceOp::Prod => vals.into_iter().reduce(|a, b| a * b).expect("non-empty"),
                ReduceOp::LogSumExp => vals
                    .into_iter()
                    .reduce(Expr::log_add_exp)
                    .expect("non-empty"),
                ReduceOp::Max => vals.into_iter().reduce(Expr::fmax).expect("non-empty"),
                ReduceOp::Min => vals.into_iter().reduce(Expr::fmin).expect("non-empty"),
            };
            out_data.push(self.builder.bind(&reduced)?);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    /// Exact `O(log |exp|)` binary exponentiation for any constant integer exponent,
    /// supporting negative bases identically at all integer powers (binding each square
    /// step to avoid DAG blowup).
    pub(super) fn pow_int(&mut self, base: Expr, exp: i64) -> Result<Expr, String> {
        if exp == 0 {
            return Ok(Expr::c(1.0));
        }
        if exp == 1 {
            return Ok(base);
        }
        if exp == -1 {
            return Ok(base.recip());
        }
        let mut n = exp.unsigned_abs();
        let mut cur = self.builder.bind(&base)?;
        let mut acc: Option<Expr> = None;
        while n > 0 {
            if n & 1 == 1 {
                acc = Some(match acc {
                    None => cur.clone(),
                    Some(prev) => self.builder.bind(&(prev * cur.clone()))?,
                });
            }
            n >>= 1;
            if n > 0 {
                cur = self.builder.bind(&cur.square())?;
            }
        }
        let pos = acc.expect("exp != 0");
        if exp < 0 { Ok(pos.recip()) } else { Ok(pos) }
    }

    pub(super) fn lower_gather(
        &mut self,
        source: ExprId,
        dim: DimId,
        axis_occ: usize,
        index: ExprId,
    ) -> Result<SymTensor, String> {
        // Borrow `self.vars[vid]` directly when gathering from a variable ref so plate loops
        // `x[i]` stay `O(1)` instead of cloning the whole `N`-element tensor per iteration.
        if !self.expr_overrides.contains_key(&source)
            && let Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) = self.density.exprs.get(source).map(|n| &n.kind)
        {
            let idx_t = self.lower_expr(index)?;
            let src = self
                .vars
                .get(vid)
                .ok_or_else(|| format!("unresolved variable reference {vid:?}"))?;
            return gather_tensor(src, dim, axis_occ, &idx_t);
        }
        // A scalar gather removes one axis. For a 2D transpose with
        // distinct dimensions the remaining vector is already in order.
        // In particular, centering K columns must not transpose X K times.
        if axis_occ == 0
            && !self.has_mi_nonfinite_data
            && self.expr_overrides.is_empty()
            && let Some(ExprKind::Contract { inputs, output }) =
                self.density.exprs.get(source).map(|e| &e.kind)
            && let [(base, labels)] = inputs.as_slice()
            && labels == &[0, 1]
            && output == &[1, 0]
            && let Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) = self.density.exprs.get(*base).map(|e| &e.kind)
            && self
                .vars
                .get(vid)
                .is_some_and(|t| t.dims.len() == 2 && t.dims[0] != t.dims[1])
            && let Some(idx) = self.try_eval_static_index(index, &BTreeSet::new(), &BTreeSet::new())
            && idx.is_scalar()
        {
            return gather_tensor(&self.vars[vid], dim, axis_occ, &idx);
        }
        // Fast path for row-dot Thin-QR (`Q_ast[i]` inside `plate i in N`): compute and cache
        // `stan_scaled_thin_qr` once per design matrix and slice only the `P` entries of row `i`.
        if !self.expr_overrides.contains_key(&source)
            && axis_occ == 0
            && let Some(ExprKind::Call { kernel, args }) =
                self.density.exprs.get(source).map(|n| &n.kind)
            && kernel.0 == THIN_QR_Q_AST_KERNEL
            && args.len() == 1
        {
            let x_expr = args[0];
            let idx_t = self.lower_expr(index)?;
            if idx_t.dims.is_empty()
                && let Some(raw_idx) = idx_t.data[0].as_const()
            {
                let (dims, shape, report) =
                    self.get_or_compute_thin_qr(x_expr, THIN_QR_Q_AST_KERNEL)?;
                if dims.len() == 2 && dims[0] == dim {
                    let n = shape[0];
                    let p = shape[1];
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    if !raw_idx.is_finite()
                        || raw_idx < 0.0
                        || raw_idx.fract() != 0.0
                        || (raw_idx as usize) >= n
                    {
                        return Err(format!(
                            "gather index {raw_idx} out of bounds for `{THIN_QR_Q_AST_KERNEL}` dim size {n}"
                        ));
                    }
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let row = raw_idx as usize;
                    let row_slice: Vec<Expr> = report.q_ast[row * p..(row + 1) * p]
                        .iter()
                        .copied()
                        .map(Expr::c)
                        .collect();
                    return Ok(SymTensor::from_vec(vec![dims[1]], vec![p], row_slice));
                }
            }
        }
        let src = self.lower_expr(source)?;
        let idx_t = self.lower_expr(index)?;
        gather_tensor(&src, dim, axis_occ, &idx_t)
    }

    /// Reuse one matrix-vector product across a full observation plate.
    /// The design may be stored in either order (brms centers by column).
    pub(super) fn cache_row_product(&mut self, id: ExprId, plate: DimId) -> Result<(), String> {
        let kind = |e| self.density.exprs.get(e).map(|node| &node.kind);
        if let Some(ExprKind::Map {
            op: MapOp::Add | MapOp::Sub | MapOp::Neg,
            args,
        }) = kind(id)
        {
            for &arg in args {
                self.cache_row_product(arg, plate)?;
            }
            return Ok(());
        }
        let Some(ExprKind::Contract { inputs, output }) = kind(id) else {
            return Ok(());
        };
        let [(a, la), (b, lb)] = inputs.as_slice() else {
            return Ok(());
        };
        if !output.is_empty() || la.len() != 1 || la != lb || self.row_products.contains_key(&id) {
            return Ok(());
        }
        let (row, coef) = if matches!(kind(*a), Some(ExprKind::Gather { .. })) {
            (*a, *b)
        } else {
            (*b, *a)
        };
        let Some(ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        }) = kind(row)
        else {
            return Ok(());
        };
        if *dim != plate
            || !matches!(kind(*index), Some(ExprKind::Atom { atom: Atom::PlateIndex(p), .. }) if p==dim)
        {
            return Ok(());
        }
        let Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) = kind(coef)
        else {
            return Ok(());
        };
        let Some(beta) = self.vars.get(vid) else {
            return Ok(());
        };
        let [feature] = beta.dims.as_slice() else {
            return Ok(());
        };
        let feature = *feature;
        let (n, p) = (self.dim_sizes[dim], self.dim_sizes[&feature]);
        if *dim == feature
            || n.saturating_mul(p) < MIN_MATMUL_WORK
            || !self.density.state_vars.iter().any(|v| v.id == *vid)
            || !beta.data.iter().all(|e| matches!(e, Expr::Slot(_)))
        {
            return Ok(());
        }
        let beta_data = beta.data.clone();
        let Some(cols) = self.design_columns(*source, *dim, feature) else {
            return Ok(());
        };
        let values = self.builder.const_mat_mul(n, p, cols, 1, &beta_data)?;
        self.row_products.insert(id, (*dim, values));
        Ok(())
    }

    /// Return a finite, column-major design only for static operands.
    pub(super) fn design_columns(
        &mut self,
        source: ExprId,
        obs: DimId,
        feature: DimId,
    ) -> Option<Vec<f64>> {
        let n = self.dim_sizes[&obs];
        let p = self.dim_sizes[&feature];
        let to_columns = |values: &[f64]| {
            let mut columns = vec![0.0; values.len()];
            for (row, entries) in values.chunks_exact(p).enumerate() {
                for (col, &value) in entries.iter().enumerate() {
                    columns[col * n + row] = value;
                }
            }
            columns
        };
        let kind = self.density.exprs.get(source)?.kind.clone();
        match &kind {
            ExprKind::Call { kernel, args }
                if kernel.0 == THIN_QR_Q_AST_KERNEL && args.len() == 1 =>
            {
                let (dims, _, report) = self
                    .get_or_compute_thin_qr(args[0], THIN_QR_Q_AST_KERNEL)
                    .ok()?;
                (dims == &[obs, feature]).then(|| to_columns(&report.q_ast))
            }
            ExprKind::Atom {
                atom: Atom::Ref(var),
                ..
            } => {
                let design = self.vars.get(var)?;
                let by_column = design.dims == [feature, obs];
                if !by_column && design.dims != [obs, feature] {
                    return None;
                }
                let mut columns = vec![0.0; design.data.len()];
                for (idx, elem) in design.data.iter().enumerate() {
                    let offset = if by_column {
                        idx
                    } else {
                        (idx % p) * n + idx / p
                    };
                    columns[offset] = elem.as_const().filter(|v| v.is_finite())?;
                }
                Some(columns)
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_contract(
        &mut self,
        inputs: &[(ExprId, Vec<u8>)],
        output_labels: &[u8],
    ) -> Result<SymTensor, String> {
        let mut tensors = Vec::with_capacity(inputs.len());
        for &(eid, _) in inputs {
            let t = self.lower_expr(eid)?;
            if self.has_mi_nonfinite_data
                && t.data
                    .iter()
                    .any(|x| x.as_const().is_some_and(|c| !c.is_finite()))
            {
                return Err("non-finite operand in contraction from unmasked data".to_owned());
            }
            tensors.push(t);
        }

        // Fast zero-arithmetic path for 1-operand 2D transpose (`[0, 1] -> [1, 0]`).
        if inputs.len() == 1
            && inputs[0].1.as_slice() == [0, 1]
            && output_labels == [1, 0]
            && tensors[0].dims.len() == 2
        {
            let t = &tensors[0];
            let (nrows, ncols) = (t.shape[0], t.shape[1]);
            let mut out = Vec::with_capacity(nrows * ncols);
            for col in 0..ncols {
                for row in 0..nrows {
                    out.push(t.data[row * ncols + col].clone());
                }
            }
            return Ok(SymTensor::from_vec(
                vec![t.dims[1], t.dims[0]],
                vec![ncols, nrows],
                out,
            ));
        }

        // Fast BLAS/SIMD path for 2-operand matrix-vector (`[0, 1], [1] -> [0]`)
        // and matrix-matrix (`[0, 1], [1, 2] -> [0, 2]`).
        if inputs.len() == 2 {
            let lhs_t = &tensors[0];
            let rhs_t = &tensors[1];
            let la = &inputs[0].1;
            let lb = &inputs[1].1;
            if la.len() == 2
                && lb.len() == 1
                && output_labels.len() == 1
                && la[1] == lb[0]
                && la[0] == output_labels[0]
            {
                let (nrows, ncols) = (lhs_t.shape[0], lhs_t.shape[1]);
                if nrows * ncols >= MIN_MATMUL_WORK
                    && lhs_t.data.iter().all(|e| e.as_const().is_some())
                {
                    let mut x_cm = vec![0.0; nrows * ncols];
                    for row in 0..nrows {
                        for col in 0..ncols {
                            x_cm[row + nrows * col] =
                                lhs_t.data[row * ncols + col].as_const().unwrap();
                        }
                    }
                    let out = self
                        .builder
                        .const_mat_mul(nrows, ncols, x_cm, 1, &rhs_t.data)?;
                    return Ok(SymTensor::from_vec(vec![lhs_t.dims[0]], vec![nrows], out));
                }
            }
            if la.len() == 2
                && lb.len() == 2
                && output_labels.len() == 2
                && la[1] == lb[0]
                && la[0] == output_labels[0]
                && lb[1] == output_labels[1]
            {
                let (nrows, kdim, ncols) = (lhs_t.shape[0], lhs_t.shape[1], rhs_t.shape[1]);
                if nrows * kdim * ncols >= MIN_MATMUL_WORK {
                    let a_const = lhs_t.data.iter().all(|e| e.as_const().is_some());
                    let b_const = rhs_t.data.iter().all(|e| e.as_const().is_some());
                    let mut b_cm = Vec::with_capacity(kdim * ncols);
                    for col in 0..ncols {
                        for row in 0..kdim {
                            b_cm.push(rhs_t.data[row * ncols + col].clone());
                        }
                    }
                    let col_major_out = if a_const && !b_const {
                        let mut x_cm = vec![0.0; nrows * kdim];
                        for row in 0..nrows {
                            for col in 0..kdim {
                                x_cm[row + nrows * col] =
                                    lhs_t.data[row * kdim + col].as_const().unwrap();
                            }
                        }
                        self.builder
                            .const_mat_mul(nrows, kdim, x_cm, ncols, &b_cm)?
                    } else {
                        let mut a_cm = Vec::with_capacity(nrows * kdim);
                        for col in 0..kdim {
                            for row in 0..nrows {
                                a_cm.push(lhs_t.data[row * kdim + col].clone());
                            }
                        }
                        self.builder.mat_mul(
                            nrows,
                            kdim,
                            ncols,
                            [!a_const, !b_const],
                            &a_cm,
                            &b_cm,
                        )?
                    };
                    // Transpose column-major `nrows x ncols` back to row-major `nrows x ncols`.
                    let mut row_major_out = Vec::with_capacity(nrows * ncols);
                    for row in 0..nrows {
                        for col in 0..ncols {
                            row_major_out.push(col_major_out[row + nrows * col].clone());
                        }
                    }
                    return Ok(SymTensor::from_vec(
                        vec![lhs_t.dims[0], rhs_t.dims[1]],
                        vec![nrows, ncols],
                        row_major_out,
                    ));
                }
            }
        }

        // General Einstein contraction fallback.
        let mut label_dim: BTreeMap<u8, (DimId, usize)> = BTreeMap::new();
        for (t, (_, labels)) in tensors.iter().zip(inputs) {
            if t.dims.len() != labels.len() {
                return Err(format!(
                    "Contract rank mismatch: tensor {:?} vs labels {labels:?}",
                    t.dims
                ));
            }
            for ((&d, &s), &lbl) in t.dims.iter().zip(&t.shape).zip(labels) {
                if let Some(&(_, prev_s)) = label_dim.get(&lbl) {
                    if prev_s != s {
                        return Err(format!(
                            "Contract label {lbl} size mismatch {prev_s} vs {s}"
                        ));
                    }
                } else {
                    label_dim.insert(lbl, (d, s));
                }
            }
        }
        let out_dims: Vec<DimId> = output_labels.iter().map(|l| label_dim[l].0).collect();
        let out_shape: Vec<usize> = output_labels.iter().map(|l| label_dim[l].1).collect();
        let out_set: BTreeSet<u8> = output_labels.iter().copied().collect();
        let sum_labels: Vec<u8> = label_dim
            .keys()
            .copied()
            .filter(|l| !out_set.contains(l))
            .collect();
        let sum_shape: Vec<usize> = sum_labels.iter().map(|l| label_dim[l].1).collect();
        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let sum_total: usize = sum_shape
            .iter()
            .product::<usize>()
            .max(usize::from(sum_shape.is_empty()));

        let out_strides = row_major_strides(&out_shape);
        let sum_strides = row_major_strides(&sum_shape);
        let t_strides: Vec<Vec<usize>> = tensors
            .iter()
            .map(|t| row_major_strides(&t.shape))
            .collect();

        let mut coords: BTreeMap<u8, usize> = BTreeMap::new();
        let mut out_data = Vec::with_capacity(out_total);
        for of in 0..out_total {
            for (ax, &lbl) in output_labels.iter().enumerate() {
                coords.insert(lbl, (of / out_strides[ax]) % out_shape[ax]);
            }
            let mut terms = Vec::with_capacity(sum_total);
            for sf in 0..sum_total {
                for (ax, &lbl) in sum_labels.iter().enumerate() {
                    coords.insert(lbl, (sf / sum_strides[ax]) % sum_shape[ax]);
                }
                let mut prod: Option<Expr> = None;
                for ((t, (_, labels)), strides) in tensors.iter().zip(inputs).zip(&t_strides) {
                    let mut idx = 0usize;
                    for (ax, &lbl) in labels.iter().enumerate() {
                        idx += coords[&lbl] * strides[ax];
                    }
                    let val = t.data[idx].clone();
                    prod = Some(match prod {
                        None => val,
                        Some(p) => p * val,
                    });
                }
                if let Some(p) = prod {
                    terms.push(p);
                }
            }
            let acc = self.builder.bind(&sum_exprs(terms))?;
            out_data.push(acc);
        }
        Ok(SymTensor::from_vec(out_dims, out_shape, out_data))
    }

    pub(super) fn lower_linop(&mut self, lo: &LinOp) -> Result<SymTensor, String> {
        match lo {
            LinOp::Diag { dim, diag } => {
                let n = self.dim_sizes[dim];
                let d_t = self.lower_expr(*diag)?;
                let mut mat = vec![Expr::c(0.0); n * n];
                for i in 0..n {
                    mat[i * n + i] = bcast_elem(&d_t, i)?;
                }
                Ok(SymTensor::from_vec(vec![*dim, *dim], vec![n, n], mat))
            }
            LinOp::Dense { matrix, .. } => self.lower_expr(*matrix),
            LinOp::Sum(ops) => {
                let mut iter = ops.iter();
                let first = iter.next().ok_or_else(|| "empty LinOp::Sum".to_owned())?;
                let mut acc = self.lower_linop(first)?;
                for next in iter {
                    let rhs = self.lower_linop(next)?;
                    if acc.shape != rhs.shape {
                        return Err("LinOp::Sum shape mismatch".into());
                    }
                    for (a, b) in acc.data.iter_mut().zip(rhs.data) {
                        *a = self.builder.bind(&(a.clone() + b))?;
                    }
                }
                Ok(acc)
            }
            LinOp::Scale { scalar, op } => {
                let s = self.lower_expr(*scalar)?.as_scalar()?.clone();
                let mut inner = self.lower_linop(op)?;
                for e in &mut inner.data {
                    *e = self.builder.bind(&(s.clone() * e.clone()))?;
                }
                Ok(inner)
            }
            LinOp::Kernel {
                dim,
                kernel,
                inputs,
                params,
            } => self.lower_gp_kernel(*dim, *kernel, *inputs, params),
            LinOp::Kron(a, b) => {
                let ta = self.lower_linop(a)?;
                let tb = self.lower_linop(b)?;
                if ta.shape.len() != 2
                    || ta.shape[0] != ta.shape[1]
                    || tb.shape.len() != 2
                    || tb.shape[0] != tb.shape[1]
                {
                    return Err(format!(
                        "LinOp::Kron requires square 2D operators, got {:?} and {:?}",
                        ta.shape, tb.shape
                    ));
                }
                let n1 = ta.shape[0];
                let n2 = tb.shape[0];
                let n = n1 * n2;
                let mut out = vec![Expr::c(0.0); n * n];
                for i1 in 0..n1 {
                    for i2 in 0..n2 {
                        let row = (i1 * n2 + i2) * n;
                        for j1 in 0..n1 {
                            let a_ij = &ta.data[i1 * n1 + j1];
                            let col_base = j1 * n2;
                            for j2 in 0..n2 {
                                let b_ij = &tb.data[i2 * n2 + j2];
                                out[row + col_base + j2] =
                                    self.builder.bind(&(a_ij.clone() * b_ij.clone()))?;
                            }
                        }
                    }
                }
                let d1 = ta.dims[0];
                let d2 = tb.dims[0];
                Ok(SymTensor::from_vec(vec![d1, d2, d1, d2], vec![n, n], out))
            }
            other => Err(format!(
                "LinOp::{other:?} is not yet supported in CompiledDensity lowering"
            )),
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_gp_kernel(
        &mut self,
        dim: DimId,
        kernel: GpKernel,
        inputs: ExprId,
        params: &[ExprId],
    ) -> Result<SymTensor, String> {
        let n = self.dim_sizes[&dim];
        let x_t = self.lower_expr(inputs)?;
        let feat_dim = if x_t.shape.len() == 1 {
            1
        } else if x_t.shape.len() == 2 {
            x_t.shape[1]
        } else {
            return Err(format!("GP inputs rank {} unsupported", x_t.shape.len()));
        };
        let mut p_exprs = Vec::with_capacity(params.len());
        for &p in params {
            p_exprs.push(self.lower_expr(p)?.as_scalar()?.clone());
        }
        let mut mat = vec![Expr::c(0.0); n * n];
        match kernel {
            GpKernel::Rbf => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let inv_2l2 = self
                    .builder
                    .bind(&(Expr::c(-0.5) / p_exprs[1].clone().square()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let sq = squared_dist(&x_t.data, feat_dim, i, j);
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (sq * inv_2l2.clone()).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::Matern32 => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let sqrt3_inv_l = self
                    .builder
                    .bind(&(Expr::c(3.0_f64.sqrt()) / p_exprs[1].clone()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let s = self.builder.bind(&(r * sqrt3_inv_l.clone()))?;
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (Expr::c(1.0) + s.clone()) * (-s).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::Matern52 => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let sqrt5_inv_l = self
                    .builder
                    .bind(&(Expr::c(5.0_f64.sqrt()) / p_exprs[1].clone()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let s = self.builder.bind(&(r * sqrt5_inv_l.clone()))?;
                        let poly =
                            Expr::c(1.0) + s.clone() + Expr::c(1.0 / 3.0) * s.clone().square();
                        let kij = self.builder.bind(&(a2.clone() * poly * (-s).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::OrnsteinUhlenbeck => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let inv_l = self.builder.bind(&p_exprs[1].clone().recip())?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (-r * inv_l.clone()).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::WhiteNoise => {
                let s2 = self.builder.bind(&p_exprs[0].clone().square())?;
                for i in 0..n {
                    mat[i * n + i] = s2.clone();
                }
            }
            GpKernel::Linear => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                for i in 0..n {
                    for j in 0..=i {
                        let dot = sum_exprs(
                            (0..feat_dim)
                                .map(|f| {
                                    x_t.data[i * feat_dim + f].clone()
                                        * x_t.data[j * feat_dim + f].clone()
                                })
                                .collect(),
                        );
                        let kij = self.builder.bind(&(a2.clone() * dot))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
            GpKernel::Periodic => {
                let a2 = self.builder.bind(&p_exprs[0].clone().square())?;
                let inv_l2 = self
                    .builder
                    .bind(&(Expr::c(-2.0) / p_exprs[1].clone().square()))?;
                let pi_inv_p = self.builder.bind(&(Expr::c(PI) / p_exprs[2].clone()))?;
                for i in 0..n {
                    mat[i * n + i] = a2.clone();
                    for j in 0..i {
                        let r = squared_dist(&x_t.data, feat_dim, i, j).sqrt();
                        let sn = (r * pi_inv_p.clone()).apply(UnOp::Sin);
                        let kij = self
                            .builder
                            .bind(&(a2.clone() * (inv_l2.clone() * sn.square()).exp()))?;
                        mat[i * n + j] = kij.clone();
                        mat[j * n + i] = kij;
                    }
                }
            }
        }
        Ok(SymTensor::from_vec(vec![dim, dim], vec![n, n], mat))
    }

    pub(super) fn lower_scan(
        &mut self,
        seq_dim: DimId,
        init: ExprId,
        carry_var: VarId,
        body: ExprId,
        output: ScanOutput,
        target_step: Option<usize>,
    ) -> Result<(SymTensor, bool), String> {
        let len = self.dim_sizes[&seq_dim];
        let mut carry = self.lower_expr(init)?;
        // Causal prefix optimization: when `ScanOutput::All` is sliced at `seq_dim = k`,
        // axis 0 is always `seq_dim` so step `k` only depends on steps `0..=k` and must not
        // fault on unused later steps `k + 1..len`.
        let causal_stop = target_step.filter(|&t| t < len);
        let run_len = causal_stop.map_or(len, |t| t + 1);
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let prev_carry = self.vars.get(&carry_var).cloned();
        // Temporarily clear outer gather overrides while `seq_dim` / `carry_var` are rebound so
        // a shared `ExprId` (e.g. `x[i]`) cannot leak the outer plate's scalar override into the
        // scan body.
        let saved_overrides = std::mem::take(&mut self.expr_overrides);
        let mut all_steps = if output == ScanOutput::All && causal_stop.is_none() {
            Vec::with_capacity(len * carry.data.len())
        } else {
            Vec::new()
        };
        let mut loop_res: Result<(), String> = Ok(());
        for t in 0..run_len {
            self.plate_indices.insert(seq_dim, t);
            self.vars.insert(carry_var, carry);
            match self.lower_expr(body) {
                Ok(mut next_carry) => {
                    for e in &mut next_carry.data {
                        // A constant handle is its own bound value.
                        if matches!(e, Expr::Const(_)) {
                            continue;
                        }
                        match self.builder.bind(e) {
                            Ok(bound) => *e = bound,
                            Err(err) => {
                                loop_res = Err(err);
                                break;
                            }
                        }
                    }
                    carry = next_carry;
                    if loop_res.is_err() {
                        break;
                    }
                    if output == ScanOutput::All && causal_stop.is_none() {
                        all_steps.extend_from_slice(&carry.data);
                    }
                }
                Err(err) => {
                    carry = SymTensor::scalar(Expr::c(0.0));
                    loop_res = Err(err);
                    break;
                }
            }
        }
        self.expr_overrides = saved_overrides;
        if let Some(old) = prev_carry {
            self.vars.insert(carry_var, old);
        } else {
            self.vars.remove(&carry_var);
        }
        if let Some(old) = prev_plate {
            self.plate_indices.insert(seq_dim, old);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        loop_res?;
        if causal_stop.is_some() {
            Ok((carry, true))
        } else if output == ScanOutput::All {
            let mut dims = vec![seq_dim];
            dims.extend_from_slice(&carry.dims);
            let mut shape = vec![len];
            shape.extend_from_slice(&carry.shape);
            Ok((SymTensor::from_vec(dims, shape, all_steps), false))
        } else {
            Ok((carry, false))
        }
    }
}
