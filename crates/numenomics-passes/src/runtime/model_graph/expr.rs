use super::helpers::{
    assert_finite_expr, broadcast_dims_nary, broadcast_fg_tensor, broadcast_shape,
    collapse_tensor_to_opaque, collect_expr_slots, expr_dag_within_budget, expr_eq_bounded,
    expr_ref_var, fg_bin, fg_un, gather_tensor, index_broadcast, lit_to_f64, log_normal_cdf_expr,
    match_select_minmax, opaque_of, row_major_strides, sum_fg_vals, sum_pure_exprs,
};
use super::{FgLowerCtx, FgTensor, FgVal, expr_references_var, fg_bcast_elem};
use crate::thin_qr::{ThinQrConfig, ThinQrDesignReport, stan_scaled_thin_qr};
use numenomics_core::dense::{matrix_inverse_row_major, qr_thin_row_major};
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{
    Atom, DensityKernel, DimId, ExprId, ExprKind, HELMERT_ZERO_MEAN_PRIOR_KERNEL,
    MATRIX_INVERSE_KERNEL, MapOp, PARTIAL_CENTER_FWD_KERNEL, PARTIAL_CENTER_PRIOR_KERNEL,
    QR_THIN_Q_KERNEL, QR_THIN_R_KERNEL, ReduceOp, SCATTER_KERNEL, ScanOutput,
    THIN_QR_LOG_ABS_DET_INV_KERNEL, THIN_QR_Q_AST_KERNEL, THIN_QR_R_AST_INV_KERNEL,
    VEC_LIKE_KERNEL, VarId,
};
use std::collections::{BTreeMap, BTreeSet};

impl FgLowerCtx<'_> {
    pub(super) fn lower_expr(&mut self, id: ExprId) -> Result<FgTensor, String> {
        let node = self
            .density
            .exprs
            .get(id)
            .ok_or_else(|| format!("missing ExprId {id:?}"))?;
        match &node.kind {
            ExprKind::Atom { atom, dims } => match atom {
                Atom::Const(lit) => Ok(FgTensor::scalar(FgVal::Pure(Expr::c(lit_to_f64(lit))))),
                Atom::PlateIndex(d) => {
                    let idx = *self
                        .plate_indices
                        .get(d)
                        .ok_or_else(|| format!("unbound plate index {d:?}"))?;
                    #[allow(clippy::cast_precision_loss)]
                    Ok(FgTensor::scalar(FgVal::Pure(Expr::c(idx as f64))))
                }
                Atom::Fill { value } => {
                    let shape: Vec<usize> = dims.iter().map(|d| self.dim_sizes[d]).collect();
                    let len: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let c = FgVal::Pure(Expr::c(lit_to_f64(value)));
                    Ok(FgTensor::from_vec(dims.clone(), shape, vec![c; len]))
                }
                Atom::Ref(vid) => self
                    .vars
                    .get(vid)
                    .cloned()
                    .ok_or_else(|| format!("unresolved var {vid:?}")),
            },
            ExprKind::Map { op, args } => self.lower_map(*op, args),
            ExprKind::Reduce { op, arg, dims } => self.lower_reduce(*op, *arg, dims),
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => self.lower_gather(*source, *dim, *axis, *index),
            ExprKind::Contract { inputs, output } => self.lower_contract(inputs, output),
            ExprKind::Scan {
                seq_dim,
                init,
                carry_var,
                body,
                output,
            } => self.lower_scan(*seq_dim, *init, *carry_var, *body, *output),
            ExprKind::Call { kernel, args } => self.lower_call(kernel.0.as_str(), args),
            ExprKind::LinOp(lo) => {
                let mut exprs = Vec::new();
                lo.collect_exprs(&mut exprs);
                let mut deps = BTreeSet::new();
                for e in exprs {
                    self.collect_expr_deps_or_all(e, &mut deps);
                }
                Ok(FgTensor::scalar(FgVal::Opaque(deps)))
            }
        }
    }

    pub(super) fn get_or_compute_thin_qr(
        &mut self,
        x_expr: ExprId,
        kernel: &str,
    ) -> Result<&(Vec<DimId>, Vec<usize>, ThinQrDesignReport), String> {
        if !self.thin_qr_cache.contains_key(&x_expr) {
            let mat = self.lower_expr(x_expr)?;
            if mat.dims.len() != 2 {
                return Err(format!(
                    "`{kernel}` requires a 2D matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|v| {
                    v.as_const()
                        .ok_or_else(|| format!("`{kernel}` requires a Static or Data stage matrix"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let report = stan_scaled_thin_qr(
                &raw,
                mat.shape[0],
                mat.shape[1],
                ThinQrConfig {
                    force: true,
                    ..ThinQrConfig::default()
                },
            )
            .map_err(|reason| format!("`{kernel}`: {reason}"))?;
            self.thin_qr_cache
                .insert(x_expr, (mat.dims, mat.shape, report));
        }
        Ok(&self.thin_qr_cache[&x_expr])
    }

    pub(super) fn lower_gather(
        &mut self,
        source: ExprId,
        dim: DimId,
        axis: usize,
        index: ExprId,
    ) -> Result<FgTensor, String> {
        // Fast path for row-dot Thin-QR (`Q_ast[i]` inside `plate i in N`): compute and cache
        // `stan_scaled_thin_qr` once per design matrix and slice only row `i`.
        if axis == 0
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
                    let row_slice: Vec<FgVal> = report.q_ast[row * p..(row + 1) * p]
                        .iter()
                        .copied()
                        .map(|c| FgVal::Pure(Expr::c(c)))
                        .collect();
                    return Ok(FgTensor::from_vec(vec![dims[1]], vec![p], row_slice));
                }
            }
        }
        let src_ref = expr_ref_var(self.density, source);
        let idx_ref = expr_ref_var(self.density, index);
        match (src_ref, idx_ref) {
            (Some(src_vid), Some(idx_vid)) => {
                let src = self
                    .vars
                    .get(&src_vid)
                    .ok_or_else(|| format!("unresolved var {src_vid:?}"))?;
                let idx_t = self
                    .vars
                    .get(&idx_vid)
                    .ok_or_else(|| format!("unresolved var {idx_vid:?}"))?;
                gather_tensor(src, dim, axis, idx_t)
            }
            (Some(src_vid), None) => {
                if !self.vars.contains_key(&src_vid) {
                    return Err(format!("unresolved var {src_vid:?}"));
                }
                let idx_t = self.lower_expr(index)?;
                let src = self
                    .vars
                    .get(&src_vid)
                    .ok_or_else(|| format!("unresolved var {src_vid:?}"))?;
                gather_tensor(src, dim, axis, &idx_t)
            }
            (None, Some(idx_vid)) => {
                let src = self.lower_expr(source)?;
                let idx_t = self
                    .vars
                    .get(&idx_vid)
                    .ok_or_else(|| format!("unresolved var {idx_vid:?}"))?;
                gather_tensor(&src, dim, axis, idx_t)
            }
            (None, None) => {
                let src = self.lower_expr(source)?;
                let idx_t = self.lower_expr(index)?;
                gather_tensor(&src, dim, axis, &idx_t)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_map(&mut self, op: MapOp, args: &[ExprId]) -> Result<FgTensor, String> {
        if op == MapOp::Select {
            return self.lower_select(args);
        }
        if op == MapOp::LogMix {
            self.has_log_sum_exp = true;
            return self.lower_log_mix(args);
        }
        if op == MapOp::LogAddExp {
            self.has_log_sum_exp = true;
        }
        if let MapOp::Expand(dim) = op {
            let src = self.lower_expr(args[0])?;
            if src.dims.contains(&dim) {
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
            return Ok(FgTensor::from_vec(dims, shape, data));
        }

        let mut evaluated = Vec::with_capacity(args.len());
        for &a in args {
            evaluated.push(self.lower_expr(a)?);
        }
        let (out_dims, out_shape) = broadcast_shape(&evaluated)?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let mut out_data = Vec::with_capacity(total);

        for flat in 0..total {
            let elems: Vec<FgVal> = evaluated
                .iter()
                .map(|t| index_broadcast(t, &out_dims, &out_shape, flat))
                .collect::<Result<_, _>>()?;
            let val = match op {
                MapOp::Neg => fg_un(elems[0].clone(), |x| -x),
                MapOp::Exp => fg_un(elems[0].clone(), Expr::exp),
                MapOp::Log => fg_un(elems[0].clone(), |x| {
                    if let Expr::Un(UnOp::Exp, inner) = &x
                        && matches!(inner.as_ref(), Expr::Un(UnOp::NormalLcdf, _))
                    {
                        log_normal_cdf_expr((**inner).clone(), false)
                    } else if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
                        x.ln()
                    } else {
                        x.clone().apply(UnOp::AssertPosFinite) + x.ln()
                    }
                }),
                MapOp::Log1p => fg_un(elems[0].clone(), |x| {
                    if x.as_const().is_some_and(|c| c > -1.0 && c.is_finite()) {
                        x.apply(UnOp::Ln1p)
                    } else {
                        (Expr::c(1.0) + x.clone()).apply(UnOp::AssertPosFinite)
                            + x.apply(UnOp::Ln1p)
                    }
                }),
                MapOp::Sqrt => fg_un(elems[0].clone(), Expr::sqrt),
                MapOp::Abs => fg_un(elems[0].clone(), Expr::abs),
                MapOp::Tanh => fg_un(elems[0].clone(), |x| {
                    let x_fin = if x.as_const().is_some_and(f64::is_finite) {
                        x
                    } else {
                        assert_finite_expr(x.clone()) + x
                    };
                    Expr::c(2.0) * (Expr::c(2.0) * x_fin).sigmoid() - Expr::c(1.0)
                }),
                MapOp::Sigmoid => fg_un(elems[0].clone(), Expr::sigmoid),
                MapOp::Softplus | MapOp::Log1pExp => fg_un(elems[0].clone(), Expr::softplus),
                MapOp::Logit => fg_un(elems[0].clone(), |x| {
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
                }),
                MapOp::Sin => fg_un(elems[0].clone(), |x| x.apply(UnOp::Sin)),
                MapOp::Cos => fg_un(elems[0].clone(), |x| x.apply(UnOp::Cos)),
                MapOp::Atan => fg_un(elems[0].clone(), |x| x.apply(UnOp::Atan)),
                MapOp::TanHalfInv => {
                    fg_un(elems[0].clone(), |x| Expr::c(2.0) * x.apply(UnOp::Atan))
                }
                MapOp::Square => fg_un(elems[0].clone(), Expr::square),
                MapOp::Inv => fg_un(elems[0].clone(), |x| {
                    if let Some(c) = x.as_const() {
                        let r = 1.0 / c;
                        if c != 0.0 && c.is_finite() && r.is_finite() {
                            Expr::c(r)
                        } else {
                            Expr::c(f64::NAN)
                        }
                    } else {
                        let q = x.clone().recip();
                        x.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone()) + q
                    }
                }),
                MapOp::Relu => fg_un(elems[0].clone(), |x| x.fmax(Expr::c(0.0))),
                MapOp::Expm1 => fg_un(elems[0].clone(), |x| x.apply(UnOp::Expm1)),
                MapOp::Lgamma => fg_un(elems[0].clone(), |x| {
                    x.clone().apply(UnOp::AssertPosFinite) + x.apply(UnOp::Lgamma)
                }),
                MapOp::NormalCdf => fg_un(elems[0].clone(), |x| x.normal_lcdf().exp()),
                MapOp::PhiApprox => fg_un(elems[0].clone(), |x| {
                    (Expr::c(0.07056) * x.clone().powi(3) + Expr::c(1.5976) * x).sigmoid()
                }),
                MapOp::CloglogInv => fg_un(elems[0].clone(), |x| -(-x.exp()).apply(UnOp::Expm1)),
                MapOp::Add => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| a + b),
                MapOp::Sub => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| a - b),
                MapOp::Mul => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| {
                    if expr_eq_bounded(&a, &b, 64) {
                        a.square()
                    } else {
                        a * b
                    }
                }),
                MapOp::Div => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| {
                    if let (Some(ca), Some(cb)) = (a.as_const(), b.as_const()) {
                        let q = ca / cb;
                        if ca.is_finite() && cb != 0.0 && cb.is_finite() && q.is_finite() {
                            Expr::c(q)
                        } else {
                            Expr::c(f64::NAN)
                        }
                    } else {
                        let q = a / b.clone();
                        let guard = if b.as_const().is_some_and(|c| c != 0.0 && c.is_finite()) {
                            assert_finite_expr(q.clone())
                        } else {
                            b.abs().apply(UnOp::AssertPosFinite) + assert_finite_expr(q.clone())
                        };
                        guard + q
                    }
                }),
                MapOp::Pow => fg_bin(elems[0].clone(), elems[1].clone(), |a, b| {
                    if let (Some(av), Some(bv)) = (a.as_const(), b.as_const()) {
                        Expr::c(av.powf(bv))
                    } else if let Some(p) = b.as_const() {
                        let r = p.round();
                        if p.is_finite() && (r - p).abs() == 0.0 && r.abs() <= 16.0 {
                            #[allow(clippy::cast_possible_truncation)]
                            a.powi(r as i32)
                        } else if (p - 0.5).abs() == 0.0 {
                            a.sqrt()
                        } else {
                            (b * a.ln()).exp()
                        }
                    } else {
                        (b * a.ln()).exp()
                    }
                }),
                MapOp::LogAddExp => fg_bin(elems[0].clone(), elems[1].clone(), Expr::log_add_exp),
                MapOp::LogDiffExp => fg_bin(elems[0].clone(), elems[1].clone(), Expr::log_diff_exp),
                MapOp::BesselIve => {
                    if let Some(cv) = elems[0].as_const()
                        && cv.is_finite()
                        && cv.fract() == 0.0
                        && cv.abs() <= 10_000.0
                    {
                        #[allow(clippy::cast_possible_truncation)]
                        let n = cv as i32;
                        fg_un(elems[1].clone(), |x| x.apply(UnOp::BesselIve(n)))
                    } else {
                        opaque_of(&elems)
                    }
                }
                MapOp::Not => {
                    if let Some(c) = elems[0].as_const() {
                        FgVal::Pure(Expr::c(if c == 0.0 { 1.0 } else { 0.0 }))
                    } else {
                        opaque_of(&elems)
                    }
                }
                MapOp::Lt
                | MapOp::Le
                | MapOp::Gt
                | MapOp::Ge
                | MapOp::Eq
                | MapOp::Ne
                | MapOp::And
                | MapOp::Or => {
                    if let (Some(a), Some(b)) = (elems[0].as_const(), elems[1].as_const()) {
                        #[allow(clippy::float_cmp)]
                        let res = match op {
                            MapOp::Lt => a < b,
                            MapOp::Le => a <= b,
                            MapOp::Gt => a > b,
                            MapOp::Ge => a >= b,
                            MapOp::Eq => a == b,
                            MapOp::Ne => a != b,
                            MapOp::And => a != 0.0 && b != 0.0,
                            MapOp::Or => a != 0.0 || b != 0.0,
                            _ => unreachable!(),
                        };
                        FgVal::Pure(Expr::c(if res { 1.0 } else { 0.0 }))
                    } else {
                        opaque_of(&elems)
                    }
                }
                _ => opaque_of(&elems),
            };
            out_data.push(val);
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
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

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_select(&mut self, args: &[ExprId]) -> Result<FgTensor, String> {
        if args.len() != 3 {
            return Err("select expects 3 arguments".into());
        }
        // 1. Static/data condition: evaluate only the taken branch for scalar conditions,
        //    still broadcasting to the full combined branch shape.
        if let Ok(cond_t) = self.lower_expr(args[0])
            && cond_t.data.iter().all(|e| e.as_const().is_some())
        {
            if cond_t.is_scalar() {
                let cv = cond_t.data[0].as_const().unwrap_or(0.0);
                let (taken_id, untaken_id) = if cv == 0.0 {
                    (args[2], args[1])
                } else {
                    (args[1], args[2])
                };
                let taken_t = self.lower_expr(taken_id)?;
                let untaken_dims =
                    numenomics_model::infer_expr_dims(&self.density.exprs, untaken_id, &|vid| {
                        self.var_static_dims(vid)
                    })?;
                let untaken_shape = untaken_dims
                    .iter()
                    .map(|d| {
                        self.dim_sizes
                            .get(d)
                            .copied()
                            .ok_or_else(|| format!("unbound dim {d:?} in select branch"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (out_dims, out_shape) = broadcast_dims_nary(&[
                    (&taken_t.dims, &taken_t.shape),
                    (&untaken_dims, &untaken_shape),
                ])?;
                return broadcast_fg_tensor(&taken_t, &out_dims, &out_shape);
            }
            let then_t = self.lower_expr(args[1])?;
            let else_t = self.lower_expr(args[2])?;
            let (out_dims, out_shape) = broadcast_dims_nary(&[
                (&cond_t.dims, &cond_t.shape),
                (&then_t.dims, &then_t.shape),
                (&else_t.dims, &else_t.shape),
            ])?;
            let total: usize = out_shape
                .iter()
                .product::<usize>()
                .max(usize::from(out_shape.is_empty()));
            let mut out_data = Vec::with_capacity(total);
            for flat in 0..total {
                let cv = index_broadcast(&cond_t, &out_dims, &out_shape, flat)?
                    .as_const()
                    .unwrap_or(0.0);
                let elem = if cv == 0.0 {
                    index_broadcast(&else_t, &out_dims, &out_shape, flat)?
                } else {
                    index_broadcast(&then_t, &out_dims, &out_shape, flat)?
                };
                out_data.push(elem);
            }
            return Ok(FgTensor::from_vec(out_dims, out_shape, out_data));
        }

        // 2. Dynamic comparison: recognize smooth `min` / `max` idioms (including 3-way `lse3`)
        //    so Horseshoe regularized scales and HMM log-sum-exp stay 100% white-box.
        let then_t = self.lower_expr(args[1])?;
        let else_t = self.lower_expr(args[2])?;
        if let Some(ExprKind::Map { op, args: cmp_args }) =
            self.density.exprs.get(args[0]).map(|n| &n.kind)
            && cmp_args.len() == 2
            && then_t.is_scalar()
            && else_t.is_scalar()
            && let (Ok(lhs_t), Ok(rhs_t)) =
                (self.lower_expr(cmp_args[0]), self.lower_expr(cmp_args[1]))
            && lhs_t.is_scalar()
            && rhs_t.is_scalar()
            && let (FgVal::Pure(lhs), FgVal::Pure(rhs), FgVal::Pure(te), FgVal::Pure(ee)) = (
                &lhs_t.data[0],
                &rhs_t.data[0],
                &then_t.data[0],
                &else_t.data[0],
            )
            && let Some(minmax) = match_select_minmax(*op, lhs, rhs, te, ee)
        {
            return Ok(FgTensor::scalar(FgVal::Pure(minmax)));
        }

        // 3. Conservative opaque fallback preserving exact slot dependencies and broadcast layout.
        let mut deps = BTreeSet::new();
        self.collect_expr_deps_or_all(args[0], &mut deps);
        for v in then_t.data.iter().chain(&else_t.data) {
            v.collect_slots(&mut deps);
        }
        let cond_dims = numenomics_model::infer_expr_dims(&self.density.exprs, args[0], &|vid| {
            self.var_static_dims(vid)
        })
        .unwrap_or_default();
        let cond_shape = cond_dims
            .iter()
            .map(|d| self.dim_sizes.get(d).copied().unwrap_or(1))
            .collect::<Vec<_>>();
        let (out_dims, out_shape) = broadcast_dims_nary(&[
            (&cond_dims, &cond_shape),
            (&then_t.dims, &then_t.shape),
            (&else_t.dims, &else_t.shape),
        ])?;
        let n: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        Ok(FgTensor::from_vec(
            out_dims,
            out_shape,
            vec![FgVal::Opaque(deps); n],
        ))
    }

    pub(super) fn lower_log_mix(&mut self, args: &[ExprId]) -> Result<FgTensor, String> {
        if args.len() != 3 {
            return Err("log_mix expects 3 arguments".into());
        }
        let lp1_t = self.lower_expr(args[1])?;
        let lp2_t = self.lower_expr(args[2])?;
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
        let (ln_p, ln_1mp) = if let Some(FgVal::Pure(u)) = unit_u {
            (
                FgTensor::scalar(FgVal::Pure(-(-u.clone()).softplus())),
                FgTensor::scalar(FgVal::Pure(-u.softplus())),
            )
        } else {
            let p_t = self.lower_expr(args[0])?;
            let lp_data: Vec<FgVal> = p_t
                .data
                .iter()
                .map(|p| fg_un(p.clone(), Expr::ln))
                .collect();
            let l1mp_data: Vec<FgVal> = p_t
                .data
                .iter()
                .map(|p| fg_un(p.clone(), |x| (-x).apply(UnOp::Ln1p)))
                .collect();
            (
                FgTensor::from_vec(p_t.dims.clone(), p_t.shape.clone(), lp_data),
                FgTensor::from_vec(p_t.dims, p_t.shape, l1mp_data),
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
            let a = fg_bin(
                index_broadcast(&tensors[0], &out_dims, &out_shape, flat)?,
                index_broadcast(&tensors[2], &out_dims, &out_shape, flat)?,
                |x, y| x + y,
            );
            let b = fg_bin(
                index_broadcast(&tensors[1], &out_dims, &out_shape, flat)?,
                index_broadcast(&tensors[3], &out_dims, &out_shape, flat)?,
                |x, y| x + y,
            );
            out_data.push(fg_bin(a, b, Expr::log_add_exp));
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
    }

    pub(super) fn lower_reduce(
        &mut self,
        op: ReduceOp,
        arg: ExprId,
        reduce_dims: &[DimId],
    ) -> Result<FgTensor, String> {
        if op == ReduceOp::LogSumExp {
            self.has_log_sum_exp = true;
        }
        let src = self.lower_expr(arg)?;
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
        let mut buckets: Vec<Vec<FgVal>> = vec![Vec::with_capacity(red_count); out_total];
        let src_strides = row_major_strides(&src.shape);
        let out_strides = row_major_strides(&out_shape);
        for (flat, val) in src.data.into_iter().enumerate() {
            let mut out_flat = 0usize;
            for (out_ax, &src_ax) in kept_axes.iter().enumerate() {
                let coord = (flat / src_strides[src_ax]) % src.shape[src_ax];
                out_flat += coord * out_strides[out_ax];
            }
            buckets[out_flat].push(val);
        }
        let mut out_data = Vec::with_capacity(out_total);
        for vals in buckets {
            if vals.is_empty() {
                return Err("cannot reduce empty tensor".into());
            }
            let reduced = match op {
                ReduceOp::Sum => sum_fg_vals(vals),
                ReduceOp::Mean => {
                    #[allow(clippy::cast_precision_loss)]
                    let inv_n = 1.0 / vals.len() as f64;
                    fg_un(sum_fg_vals(vals), move |x| x * Expr::c(inv_n))
                }
                ReduceOp::Prod => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, |x, y| x * y))
                    .expect("non-empty"),
                ReduceOp::LogSumExp => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, Expr::log_add_exp))
                    .expect("non-empty"),
                ReduceOp::Max => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, Expr::fmax))
                    .expect("non-empty"),
                ReduceOp::Min => vals
                    .into_iter()
                    .reduce(|a, b| fg_bin(a, b, Expr::fmin))
                    .expect("non-empty"),
            };
            out_data.push(reduced);
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
    }

    pub(super) fn lower_contract(
        &mut self,
        inputs: &[(ExprId, Vec<u8>)],
        output_labels: &[u8],
    ) -> Result<FgTensor, String> {
        let mut tensors = Vec::with_capacity(inputs.len());
        for &(eid, _) in inputs {
            tensors.push(self.lower_expr(eid)?);
        }

        let mut label_dim: BTreeMap<u8, (DimId, usize)> = BTreeMap::new();
        for (t, (_, labels)) in tensors.iter().zip(inputs) {
            if t.dims.len() != labels.len() {
                return Err("Contract rank mismatch".into());
            }
            for ((&d, &s), &lbl) in t.dims.iter().zip(&t.shape).zip(labels) {
                label_dim.entry(lbl).or_insert((d, s));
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
            let mut terms = Vec::new();
            for sf in 0..sum_total {
                for (ax, &lbl) in sum_labels.iter().enumerate() {
                    coords.insert(lbl, (sf / sum_strides[ax]) % sum_shape[ax]);
                }
                let mut prod: Option<FgVal> = None;
                let mut zero = false;
                for ((t, (_, labels)), strides) in tensors.iter().zip(inputs).zip(&t_strides) {
                    let mut idx = 0usize;
                    for (ax, &lbl) in labels.iter().enumerate() {
                        idx += coords[&lbl] * strides[ax];
                    }
                    let val = t.data[idx].clone();
                    if val.as_const() == Some(0.0) {
                        zero = true;
                        break;
                    }
                    prod = Some(match prod {
                        None => val,
                        Some(p) => fg_bin(p, val, |a, b| a * b),
                    });
                }
                if !zero && let Some(p) = prod {
                    terms.push(p);
                }
            }
            out_data.push(if terms.is_empty() {
                FgVal::Pure(Expr::c(0.0))
            } else {
                sum_fg_vals(terms)
            });
        }
        Ok(FgTensor::from_vec(out_dims, out_shape, out_data))
    }

    pub(super) fn lower_scan(
        &mut self,
        seq_dim: DimId,
        init: ExprId,
        carry_var: VarId,
        body: ExprId,
        output: ScanOutput,
    ) -> Result<FgTensor, String> {
        // Pure symbolic unrolling budget for stateful scans: `Expr` shares subtrees via `Arc`,
        // so linear/scalar recurrences (`stochastic_volatility`, `arma11`, `garch11`, etc.) stay
        // compact and hash-cons back to `O(T)` in `CompiledDensity` (`fuse_recurrences_pass`).
        // Scans exceeding the step/element budget or growing past the per-step tree size/depth
        // cap degrade soundly to opaque dependency witnesses.
        const MAX_STATEFUL_SCAN_STEPS: usize = 512;
        const MAX_STATEFUL_SCAN_ELEMS: usize = 512;
        const MAX_SCAN_EXPR_TREE_NODES: usize = 32_768;
        const MAX_SCAN_EXPR_DEPTH: usize = 4_096;

        let len = self.dim_sizes[&seq_dim];
        let mut carry = self.lower_expr(init)?;
        let is_stateful = expr_references_var(self.density, body, carry_var);
        let mut collapse_opaque = is_stateful
            && (len > MAX_STATEFUL_SCAN_STEPS
                || len.saturating_mul(carry.data.len()) > MAX_STATEFUL_SCAN_ELEMS);
        if collapse_opaque {
            carry = collapse_tensor_to_opaque(&carry);
        }
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let prev_carry = self.vars.get(&carry_var).cloned();
        let mut all_steps = if output == ScanOutput::All {
            Vec::with_capacity(len * carry.data.len())
        } else {
            Vec::new()
        };
        for step in 0..len {
            self.plate_indices.insert(seq_dim, step);
            self.vars.insert(carry_var, carry);
            carry = self.lower_expr(body)?;
            if !collapse_opaque && is_stateful {
                let too_large = carry.data.iter().any(|v| match v {
                    FgVal::Pure(e) => {
                        !expr_dag_within_budget(e, MAX_SCAN_EXPR_TREE_NODES, MAX_SCAN_EXPR_DEPTH)
                    }
                    FgVal::Opaque(_) => false,
                });
                if too_large {
                    collapse_opaque = true;
                }
            }
            if collapse_opaque {
                carry = collapse_tensor_to_opaque(&carry);
            }
            if output == ScanOutput::All {
                all_steps.extend(carry.data.iter().cloned());
            }
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(seq_dim, p);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        if let Some(c) = prev_carry {
            self.vars.insert(carry_var, c);
        } else {
            self.vars.remove(&carry_var);
        }
        match output {
            ScanOutput::Final => Ok(carry),
            ScanOutput::All => {
                let mut dims = vec![seq_dim];
                dims.extend(carry.dims);
                let mut shape = vec![len];
                shape.extend(carry.shape);
                Ok(FgTensor::from_vec(dims, shape, all_steps))
            }
        }
    }

    pub(super) fn collect_user_ode_rhs_deps(&mut self, ode_id: u32, deps: &mut BTreeSet<usize>) {
        if let Some(ode) = self
            .density
            .user_ode(ode_id)
            .or_else(|| self.model.user_ode(ode_id))
            .cloned()
        {
            let state_len = self.dim_sizes.get(&ode.state_dim).copied().unwrap_or(0);
            let prev_time = self.vars.insert(
                ode.time_var,
                FgTensor::scalar(FgVal::Opaque(BTreeSet::new())),
            );
            let prev_state = self.vars.insert(
                ode.state_var,
                FgTensor::from_vec(
                    vec![ode.state_dim],
                    vec![state_len],
                    vec![FgVal::Opaque(BTreeSet::new()); state_len],
                ),
            );
            self.collect_expr_deps_or_all(ode.rhs, deps);
            if let Some(prev) = prev_time {
                self.vars.insert(ode.time_var, prev);
            } else {
                self.vars.remove(&ode.time_var);
            }
            if let Some(prev) = prev_state {
                self.vars.insert(ode.state_var, prev);
            } else {
                self.vars.remove(&ode.state_var);
            }
        } else {
            deps.extend(0..self.fg.n_slots());
        }
    }

    pub(super) fn collect_user_algebra_deps(&mut self, alg_id: u32, deps: &mut BTreeSet<usize>) {
        if let Some(alg) = self
            .density
            .user_algebra(alg_id)
            .or_else(|| self.model.user_algebra(alg_id))
            .cloned()
        {
            let state_len = self.dim_sizes.get(&alg.state_dim).copied().unwrap_or(0);
            let prev_state = self.vars.insert(
                alg.state_var,
                FgTensor::from_vec(
                    vec![alg.state_dim],
                    vec![state_len],
                    vec![FgVal::Opaque(BTreeSet::new()); state_len],
                ),
            );
            self.collect_expr_deps_or_all(alg.residual, deps);
            if let Some(prev) = prev_state {
                self.vars.insert(alg.state_var, prev);
            } else {
                self.vars.remove(&alg.state_var);
            }
        } else {
            deps.extend(0..self.fg.n_slots());
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_call(&mut self, kernel: &str, args: &[ExprId]) -> Result<FgTensor, String> {
        if kernel == VEC_LIKE_KERNEL {
            if args.len() < 2 {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` expects template vector and at least 1 element"
                ));
            }
            let tmpl = self.lower_expr(args[0])?;
            if tmpl.dims.len() != 1 {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` template must be 1D, got shape {:?}",
                    tmpl.shape
                ));
            }
            let expected_len = tmpl.shape[0];
            if args.len() - 1 != expected_len {
                return Err(format!(
                    "`{VEC_LIKE_KERNEL}` expected {expected_len} element(s), got {}",
                    args.len() - 1
                ));
            }
            let mut vals = Vec::with_capacity(expected_len);
            for &a in &args[1..] {
                let t = self.lower_expr(a)?;
                vals.push(t.as_scalar()?.clone());
            }
            return Ok(FgTensor::from_vec(tmpl.dims, tmpl.shape, vals));
        }
        if kernel == SCATTER_KERNEL {
            if args.len() != 3 {
                return Err(format!(
                    "`{SCATTER_KERNEL}` expects 3 arguments (base, indices, values), got {}",
                    args.len()
                ));
            }
            let base = self.lower_expr(args[0])?;
            let indices = self.lower_expr(args[1])?;
            let values = self.lower_expr(args[2])?;
            if base.dims.len() != 1 || indices.data.len() != values.data.len() {
                return Err(format!("`{SCATTER_KERNEL}` shape mismatch"));
            }
            let len = base.shape[0];
            let mut out = base.data;
            for (idx_v, val_v) in indices.data.iter().zip(values.data) {
                let raw = idx_v
                    .as_const()
                    .ok_or_else(|| format!("`{SCATTER_KERNEL}` requires static/data indices"))?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 || (raw as usize) >= len {
                    return Err(format!(
                        "`{SCATTER_KERNEL}` index {raw} out of bounds for len {len}"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let idx = raw as usize;
                out[idx] = val_v;
            }
            return Ok(FgTensor::from_vec(base.dims, base.shape, out));
        }
        if kernel == THIN_QR_Q_AST_KERNEL
            || kernel == THIN_QR_R_AST_INV_KERNEL
            || kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL
        {
            if args.len() != 1 {
                return Err(format!(
                    "`{kernel}` expects 1 matrix argument, got {}",
                    args.len()
                ));
            }
            let (dims, shape, report) = self.get_or_compute_thin_qr(args[0], kernel)?;
            if kernel == THIN_QR_Q_AST_KERNEL {
                return Ok(FgTensor::from_vec(
                    dims.clone(),
                    shape.clone(),
                    report
                        .q_ast
                        .iter()
                        .copied()
                        .map(|c| FgVal::Pure(Expr::c(c)))
                        .collect(),
                ));
            }
            if kernel == THIN_QR_LOG_ABS_DET_INV_KERNEL {
                return Ok(FgTensor::scalar(FgVal::Pure(Expr::c(
                    report.log_abs_det_inv,
                ))));
            }
            let k_dim = dims[1];
            let p = shape[1];
            return Ok(FgTensor::from_vec(
                vec![k_dim, k_dim],
                vec![p, p],
                report
                    .r_ast_inv
                    .iter()
                    .copied()
                    .map(|c| FgVal::Pure(Expr::c(c)))
                    .collect(),
            ));
        }
        if kernel == PARTIAL_CENTER_FWD_KERNEL {
            if args.len() < 4 {
                return Err(format!(
                    "`{PARTIAL_CENTER_FWD_KERNEL}` expects >= 4 args, got {}",
                    args.len()
                ));
            }
            let loc_t = self.lower_expr(args[0])?;
            let scale_t = self.lower_expr(args[1])?;
            let z_t = self.lower_expr(args[2])?;
            let mut alphas = Vec::with_capacity(args.len() - 3);
            for &a in &args[3..] {
                let a_val =
                    self.lower_expr(a)?.as_scalar()?.as_const().ok_or_else(|| {
                        format!("`{PARTIAL_CENTER_FWD_KERNEL}` alpha must be const")
                    })?;
                alphas.push(a_val);
            }
            let g_len = z_t.data.len();
            if alphas.len() != 1 && alphas.len() != g_len {
                return Err(format!(
                    "`{PARTIAL_CENTER_FWD_KERNEL}` alpha len {} != 1 or {g_len}",
                    alphas.len()
                ));
            }
            let mut out = Vec::with_capacity(g_len);
            for g in 0..g_len {
                let mu_g = fg_bcast_elem(&loc_t, g)?;
                let s_g = fg_bcast_elem(&scale_t, g)?;
                let z_g = &z_t.data[g];
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                let val =
                    if let (FgVal::Pure(me), FgVal::Pure(se), FgVal::Pure(ze)) = (mu_g, s_g, z_g) {
                        #[allow(clippy::float_cmp)]
                        let scaled_z = if alpha_g == 0.0 {
                            ze.clone()
                        } else if alpha_g == 1.0 {
                            se.clone() * ze.clone()
                        } else {
                            (Expr::c(alpha_g) * se.clone().ln()).exp() * ze.clone()
                        };
                        FgVal::Pure(me.clone() + scaled_z)
                    } else {
                        let mut deps = BTreeSet::new();
                        mu_g.collect_slots(&mut deps);
                        s_g.collect_slots(&mut deps);
                        z_g.collect_slots(&mut deps);
                        FgVal::Opaque(deps)
                    };
                out.push(val);
            }
            return Ok(FgTensor::from_vec(z_t.dims, z_t.shape, out));
        }
        if kernel == HELMERT_ZERO_MEAN_PRIOR_KERNEL {
            if args.len() != 2 && args.len() != 3 {
                return Err(format!(
                    "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` expects 2 or 3 args, got {}",
                    args.len()
                ));
            }
            let u_zs = self.lower_expr(args[0])?;
            let sigma_t = self.lower_expr(args[1])?;
            let sigma_val = sigma_t.as_scalar()?;
            let non_centered_zs = if args.len() == 3 {
                let flag = self
                    .lower_expr(args[2])?
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| {
                        format!("`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` 3rd arg must be const")
                    })?;
                flag != 0.0
            } else {
                false
            };
            let k = u_zs.data.len();
            if k <= 1 {
                let val = match sigma_val {
                    FgVal::Pure(se) => {
                        if let Some(c) = se.as_const() {
                            if !(c > 0.0 && c.is_finite()) {
                                return Err(format!(
                                    "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` requires sigma > 0"
                                ));
                            }
                            FgVal::Pure(Expr::c(0.0))
                        } else {
                            FgVal::Pure(se.clone().apply(UnOp::AssertPosFinite))
                        }
                    }
                    FgVal::Opaque(deps) => FgVal::Opaque(deps.clone()),
                };
                return Ok(FgTensor::scalar(val));
            }
            let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
            #[allow(clippy::cast_precision_loss)]
            let g_f = (k - 1) as f64;
            let mut pure_sq = Vec::with_capacity(k);
            let mut all_pure = true;
            for item in &u_zs.data {
                if let FgVal::Pure(e) = item {
                    pure_sq.push(e.clone().square());
                } else {
                    all_pure = false;
                    break;
                }
            }
            if all_pure && let FgVal::Pure(se) = sigma_val {
                let sum_sq = sum_pure_exprs(pure_sq);
                let expr = if non_centered_zs {
                    let guard = if let Some(c) = se.as_const() {
                        if !(c > 0.0 && c.is_finite()) {
                            return Err(format!(
                                "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` requires sigma > 0"
                            ));
                        }
                        Expr::c(0.0)
                    } else {
                        se.clone().apply(UnOp::AssertPosFinite)
                    };
                    guard + Expr::c(-g_f * half_ln_2pi) - Expr::c(0.5) * sum_sq
                } else {
                    Expr::c(-g_f * half_ln_2pi)
                        - Expr::c(g_f) * se.clone().ln()
                        - Expr::c(0.5) * sum_sq / se.clone().square()
                };
                return Ok(FgTensor::scalar(FgVal::Pure(expr)));
            }
            let mut deps = BTreeSet::new();
            for item in &u_zs.data {
                item.collect_slots(&mut deps);
            }
            sigma_val.collect_slots(&mut deps);
            return Ok(FgTensor::scalar(FgVal::Opaque(deps)));
        }
        if kernel == PARTIAL_CENTER_PRIOR_KERNEL {
            if args.len() < 3 {
                return Err(format!(
                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` expects >= 3 args, got {}",
                    args.len()
                ));
            }
            let z_t = self.lower_expr(args[0])?;
            let scale_t = self.lower_expr(args[1])?;
            let mut alphas = Vec::with_capacity(args.len() - 2);
            for &a in &args[2..] {
                let a_val = self.lower_expr(a)?.as_scalar()?.as_const().ok_or_else(|| {
                    format!("`{PARTIAL_CENTER_PRIOR_KERNEL}` alpha must be const")
                })?;
                alphas.push(a_val);
            }
            let g_len = z_t.data.len();
            if alphas.len() != 1 && alphas.len() != g_len {
                return Err(format!(
                    "`{PARTIAL_CENTER_PRIOR_KERNEL}` alpha len {} != 1 or {g_len}",
                    alphas.len()
                ));
            }
            let mut sum_pure: Option<Expr> = Some(Expr::c(0.0));
            let mut opaque_deps = BTreeSet::new();
            for g in 0..g_len {
                let s_g = fg_bcast_elem(&scale_t, g)?;
                let z_g = &z_t.data[g];
                let alpha_g = if alphas.len() == 1 {
                    alphas[0]
                } else {
                    alphas[g]
                };
                let one_m_a = 1.0 - alpha_g;
                if let (Some(acc), FgVal::Pure(ze), FgVal::Pure(se)) = (sum_pure.as_mut(), z_g, s_g)
                {
                    let z2 = ze.clone().square();
                    #[allow(clippy::float_cmp)]
                    let term = if one_m_a == 0.0 {
                        Expr::c(-numenomics_core::special::HALF_LN_2PI) - Expr::c(0.5) * z2
                    } else if one_m_a == 1.0 {
                        Expr::c(-numenomics_core::special::HALF_LN_2PI)
                            - se.clone().ln()
                            - Expr::c(0.5) * z2 / se.clone().square()
                    } else {
                        let ln_s = se.clone().ln();
                        let inv_var = (Expr::c(-2.0 * one_m_a) * ln_s.clone()).exp();
                        Expr::c(-numenomics_core::special::HALF_LN_2PI)
                            - Expr::c(one_m_a) * ln_s
                            - Expr::c(0.5) * z2 * inv_var
                    };
                    *acc = if g == 0 { term } else { acc.clone() + term };
                } else {
                    if let Some(prev) = sum_pure.take() {
                        collect_expr_slots(&prev, &mut opaque_deps);
                    }
                    z_g.collect_slots(&mut opaque_deps);
                    s_g.collect_slots(&mut opaque_deps);
                }
            }
            return Ok(FgTensor::scalar(
                sum_pure.map_or(FgVal::Opaque(opaque_deps), FgVal::Pure),
            ));
        }
        if kernel == QR_THIN_Q_KERNEL || kernel == QR_THIN_R_KERNEL {
            if args.len() != 1 {
                return Err(format!(
                    "`{kernel}` expects 1 matrix argument, got {}",
                    args.len()
                ));
            }
            let mat = self.lower_expr(args[0])?;
            if mat.dims.len() != 2 {
                return Err(format!(
                    "`{kernel}` requires a 2D matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|v| {
                    v.as_const()
                        .ok_or_else(|| format!("`{kernel}` requires a Static or Data stage matrix"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (q, r) = qr_thin_row_major(mat.shape[0], mat.shape[1], &raw)
                .map_err(|e| format!("`{kernel}`: {e}"))?;
            return if kernel == QR_THIN_Q_KERNEL {
                Ok(FgTensor::from_vec(
                    mat.dims,
                    mat.shape,
                    q.into_iter().map(|c| FgVal::Pure(Expr::c(c))).collect(),
                ))
            } else {
                let k_dim = mat.dims[1];
                let k_len = mat.shape[1];
                Ok(FgTensor::from_vec(
                    vec![k_dim, k_dim],
                    vec![k_len, k_len],
                    r.into_iter().map(|c| FgVal::Pure(Expr::c(c))).collect(),
                ))
            };
        }
        if kernel == MATRIX_INVERSE_KERNEL {
            if args.len() != 1 {
                return Err(format!(
                    "`{MATRIX_INVERSE_KERNEL}` expects 1 square matrix argument, got {}",
                    args.len()
                ));
            }
            let mat = self.lower_expr(args[0])?;
            if mat.dims.len() != 2 || mat.shape[0] != mat.shape[1] {
                return Err(format!(
                    "`{MATRIX_INVERSE_KERNEL}` requires a 2D square matrix, got shape {:?}",
                    mat.shape
                ));
            }
            let raw: Vec<f64> = mat
                .data
                .iter()
                .map(|v| {
                    v.as_const().ok_or_else(|| {
                        format!("`{MATRIX_INVERSE_KERNEL}` requires a Static or Data stage matrix")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let inv = matrix_inverse_row_major(mat.shape[0], &raw)
                .map_err(|e| format!("`{MATRIX_INVERSE_KERNEL}`: {e}"))?;
            return Ok(FgTensor::from_vec(
                mat.dims,
                mat.shape,
                inv.into_iter().map(|c| FgVal::Pure(Expr::c(c))).collect(),
            ));
        }
        if matches!(
            DensityKernel::from_name(kernel),
            Some(DensityKernel::NormalLpdf)
        ) && args.len() == 3
        {
            let x_t = self.lower_expr(args[0])?;
            let mu_t = self.lower_expr(args[1])?;
            let sd_t = self.lower_expr(args[2])?;
            let n = x_t.data.len().max(mu_t.data.len()).max(sd_t.data.len());
            let mut terms = Vec::with_capacity(n);
            for i in 0..n {
                let x = if x_t.data.len() == 1 {
                    &x_t.data[0]
                } else {
                    &x_t.data[i]
                };
                let mu = if mu_t.data.len() == 1 {
                    &mu_t.data[0]
                } else {
                    &mu_t.data[i]
                };
                let sd = if sd_t.data.len() == 1 {
                    &sd_t.data[0]
                } else {
                    &sd_t.data[i]
                };
                let val = match (x, mu, sd) {
                    (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                        let z = (xe.clone() - me.clone()) / se.clone();
                        FgVal::Pure(
                            Expr::c(-numenomics_core::special::HALF_LN_2PI)
                                - se.clone().ln()
                                - Expr::c(0.5) * z.square(),
                        )
                    }
                    _ => opaque_of(&[x.clone(), mu.clone(), sd.clone()]),
                };
                terms.push(val);
            }
            return Ok(FgTensor::scalar(sum_fg_vals(terms)));
        }
        // Any other kernel call (e.g. mv_normal_lpdf, ode_rk45_*, ode_*.user:*): collect exact
        // slot deps, including variables captured inside `UserOdeDef::rhs`.
        let mut deps = BTreeSet::new();
        for &a in args {
            self.collect_expr_deps_or_all(a, &mut deps);
        }
        let user_ode = numenomics_model::parse_user_ode_kernel(kernel);
        if let Some((_, ode_id)) = user_ode {
            self.collect_user_ode_rhs_deps(ode_id, &mut deps);
        }
        let user_alg = numenomics_model::parse_user_algebra_kernel(kernel);
        if let Some(alg_id) = user_alg {
            self.collect_user_algebra_deps(alg_id, &mut deps);
        }
        if (user_ode.is_some() || numenomics_model::is_ode_kernel(kernel))
            && args.len() >= 3
            && let (Ok(y0_t), Ok(ts_t)) = (self.lower_expr(args[0]), self.lower_expr(args[2]))
            && y0_t.dims.len() == 1
            && ts_t.dims.len() == 1
        {
            let n_times = ts_t.data.len();
            let n_states = y0_t.data.len();
            return Ok(FgTensor::from_vec(
                vec![ts_t.dims[0], y0_t.dims[0]],
                vec![n_times, n_states],
                vec![FgVal::Opaque(deps); n_times * n_states],
            ));
        }
        if user_alg.is_some()
            && !args.is_empty()
            && let Ok(guess_t) = self.lower_expr(args[0])
            && guess_t.dims.len() == 1
        {
            let n_states = guess_t.data.len();
            return Ok(FgTensor::from_vec(
                vec![guess_t.dims[0]],
                vec![n_states],
                vec![FgVal::Opaque(deps); n_states],
            ));
        }
        Ok(FgTensor::scalar(FgVal::Opaque(deps)))
    }
}
