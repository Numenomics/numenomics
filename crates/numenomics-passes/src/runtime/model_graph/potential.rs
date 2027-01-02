use super::helpers::{
    assert_finite_expr, broadcast_dims_nary, expr_eq_bounded, expr_ref_var, fg_un, gather_tensor,
    index_broadcast, lit_to_f64, log_normal_cdf_expr, match_select_minmax,
};
use super::{FgLowerCtx, FgTensor, FgVal, fg_bcast_elem};
use numenomics_ir::density_builder::BranchCmp;
use numenomics_ir::graph::{
    CondBranchFactorSpec, Expr, FactorKind as IrFactorKind, LocalTape, UnOp,
};
use numenomics_model::{
    Atom, DensityKernel, ExprId, ExprKind, HELMERT_ZERO_MEAN_PRIOR_KERNEL, MapOp,
    PARTIAL_CENTER_PRIOR_KERNEL, VarId,
};
use std::collections::{BTreeMap, BTreeSet};

impl FgLowerCtx<'_> {
    /// Recursively splits additive `Potential` expressions so every `normal_lpdf(x, mu, sig)`
    /// term (including those inside static `select(is_obs[i] == 1, normal_lpdf(...), 0.0)`)
    /// becomes a native [`IrFactorKind::Normal`] factor and every dynamic `select` potential
    /// (including constant-weighted terms like `y[n] * lp_pos + (1.0 - y[n]) * lp_neg`) becomes
    /// [`IrFactorKind::SelectExpression`] or short-circuiting [`IrFactorKind::CondBranchExpression`].
    pub(super) fn lower_potential_expr(&mut self, expr: ExprId) -> Result<(), String> {
        self.lower_potential_expr_scaled(expr, 1.0)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_potential_expr_scaled(
        &mut self,
        expr: ExprId,
        scale: f64,
    ) -> Result<(), String> {
        let Some(node) = self.density.exprs.get(expr) else {
            return Err(format!("missing ExprId {expr:?}"));
        };
        let is_unit_scale = scale.to_bits() == 1.0_f64.to_bits();
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                self.lower_potential_expr_scaled(args[0], scale)?;
                self.lower_potential_expr_scaled(args[1], scale)?;
                return Ok(());
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                self.lower_potential_expr_scaled(args[0], scale)?;
                self.lower_potential_expr_scaled(args[1], -scale)?;
                return Ok(());
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => {
                self.lower_potential_expr_scaled(args[0], -scale)?;
                return Ok(());
            }
            ExprKind::Map {
                op: MapOp::Mul,
                args,
            } if args.len() == 2 => {
                if let Some(c) = self.try_eval_const_scalar(args[0])
                    && (scale * c).is_finite()
                {
                    return self.lower_potential_expr_scaled(args[1], scale * c);
                }
                if let Some(c) = self.try_eval_const_scalar(args[1])
                    && (scale * c).is_finite()
                {
                    return self.lower_potential_expr_scaled(args[0], scale * c);
                }
            }
            ExprKind::Map {
                op: MapOp::Select,
                args,
            } if args.len() == 3 => {
                if let Ok(cond_t) = self.lower_expr(args[0])
                    && cond_t.is_scalar()
                    && let Some(cv) = cond_t.data[0].as_const()
                {
                    let branch = if cv == 0.0 { args[2] } else { args[1] };
                    return self.lower_potential_expr_scaled(branch, scale);
                }
                if is_unit_scale
                    && self.try_lower_dynamic_select_potential(args[0], args[1], args[2])?
                {
                    return Ok(());
                }
                if self.try_lower_cond_branch_potential(args[0], args[1], args[2], scale)? {
                    return Ok(());
                }
            }
            ExprKind::Call { kernel, args }
                if is_unit_scale && kernel.0 == PARTIAL_CENTER_PRIOR_KERNEL && args.len() >= 3 =>
            {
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
                for g in 0..g_len {
                    let s_g = fg_bcast_elem(&scale_t, g)?;
                    let z_g = &z_t.data[g];
                    let alpha_g = if alphas.len() == 1 {
                        alphas[0]
                    } else {
                        alphas[g]
                    };
                    let one_m_a = 1.0 - alpha_g;
                    if let (FgVal::Pure(ze), FgVal::Pure(se)) = (z_g, s_g) {
                        #[allow(clippy::float_cmp)]
                        let sd = if one_m_a == 0.0 {
                            Expr::c(1.0)
                        } else if one_m_a == 1.0 {
                            se.clone()
                        } else {
                            (Expr::c(one_m_a) * se.clone().ln()).exp()
                        };
                        let label = self.next_label("partial_center_prior");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::Normal,
                                &[ze.clone(), Expr::c(0.0), sd],
                            )
                            .map_err(|e| format!("add partial_center Normal factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        z_g.collect_slots(&mut deps);
                        s_g.collect_slots(&mut deps);
                        self.emit_opaque_deps(PARTIAL_CENTER_PRIOR_KERNEL, &deps)?;
                    }
                }
                return Ok(());
            }
            ExprKind::Call { kernel, args }
                if is_unit_scale
                    && kernel.0 == HELMERT_ZERO_MEAN_PRIOR_KERNEL
                    && (args.len() == 2 || args.len() == 3) =>
            {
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
                if let Some(ExprKind::Atom {
                    atom: Atom::Ref(u_zs_var),
                    dims,
                }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                    && dims.is_empty()
                    && let Some(&(u_base, z_u_len)) =
                        self.zero_sum_unconstrained_slots.get(u_zs_var)
                {
                    if let FgVal::Pure(se) = sigma_val {
                        if non_centered_zs {
                            if let Some(c) = se.as_const() {
                                if !(c > 0.0 && c.is_finite()) {
                                    return Err(format!(
                                        "`{HELMERT_ZERO_MEAN_PRIOR_KERNEL}` requires sigma > 0"
                                    ));
                                }
                            } else {
                                let guard_label = self.next_label("helmert_zero_mean_sigma_pos");
                                self.fg
                                    .add_factor(
                                        guard_label,
                                        IrFactorKind::Expression,
                                        &[se.clone().apply(UnOp::AssertPosFinite)],
                                    )
                                    .map_err(|e| {
                                        format!("add helmert_zero_mean sigma guard: {e}")
                                    })?;
                            }
                            for j in 0..z_u_len {
                                let label = self.next_label("helmert_zero_mean_prior");
                                self.fg
                                    .add_factor(
                                        label,
                                        IrFactorKind::StdNormal,
                                        &[Expr::slot(u_base + j)],
                                    )
                                    .map_err(|e| {
                                        format!("add helmert_zero_mean StdNormal factor: {e}")
                                    })?;
                            }
                            return Ok(());
                        }
                        if z_u_len == 0 {
                            if se.as_const().is_none() {
                                let guard_label = self.next_label("helmert_zero_mean_sigma_pos");
                                self.fg
                                    .add_factor(
                                        guard_label,
                                        IrFactorKind::Expression,
                                        &[se.clone().apply(UnOp::AssertPosFinite)],
                                    )
                                    .map_err(|e| {
                                        format!("add helmert_zero_mean sigma guard: {e}")
                                    })?;
                            }
                            return Ok(());
                        }
                        for j in 0..z_u_len {
                            let label = self.next_label("helmert_zero_mean_prior");
                            self.fg
                                .add_factor(
                                    label,
                                    IrFactorKind::Normal,
                                    &[Expr::slot(u_base + j), Expr::c(0.0), se.clone()],
                                )
                                .map_err(|e| format!("add helmert_zero_mean Normal factor: {e}"))?;
                        }
                        return Ok(());
                    }
                    let mut deps = BTreeSet::new();
                    for j in 0..z_u_len {
                        deps.insert(u_base + j);
                    }
                    sigma_val.collect_slots(&mut deps);
                    self.emit_opaque_deps(HELMERT_ZERO_MEAN_PRIOR_KERNEL, &deps)?;
                    return Ok(());
                }
            }
            ExprKind::Call { kernel, args }
                if is_unit_scale
                    && matches!(
                        DensityKernel::from_name(kernel.0.as_str()),
                        Some(DensityKernel::NormalLpdf)
                    )
                    && args.len() == 3 =>
            {
                let x_t = self.lower_expr(args[0])?;
                let mu_t = self.lower_expr(args[1])?;
                let sd_t = self.lower_expr(args[2])?;
                let n = x_t.data.len().max(mu_t.data.len()).max(sd_t.data.len());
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
                    if let (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) = (x, mu, sd) {
                        let label = self.next_label("normal");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::Normal,
                                &[xe.clone(), me.clone(), se.clone()],
                            )
                            .map_err(|e| format!("add Normal factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        x.collect_slots(&mut deps);
                        mu.collect_slots(&mut deps);
                        sd.collect_slots(&mut deps);
                        self.emit_opaque_deps("normal_lpdf", &deps)?;
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        let t = self.lower_expr(expr)?;
        for v in &t.data {
            if is_unit_scale {
                self.emit_expr_factor("potential", v)?;
            } else {
                // Preserve `FgVal::Opaque` unchanged (never drop opaque factors even at scale 0)
                // and preserve IEEE `0.0 * (non-finite) = NaN` via `assert_finite_expr`.
                let scaled = fg_un(v.clone(), |e| {
                    if scale == 0.0 {
                        assert_finite_expr(e)
                    } else {
                        Expr::c(scale) * e
                    }
                });
                self.emit_expr_factor("potential", &scaled)?;
            }
        }
        Ok(())
    }

    /// Read-only fast evaluator for static/data scalar constant expressions (e.g. `y[n]`,
    /// `1.0 - y[n]`, constant weights) used to split weighted `potential` terms without
    /// eagerly lowering dynamic branches.
    pub(super) fn try_eval_const_scalar(&self, expr: ExprId) -> Option<f64> {
        let node = self.density.exprs.get(expr)?;
        match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(lit) => {
                    let v = lit_to_f64(lit);
                    v.is_finite().then_some(v)
                }
                Atom::PlateIndex(d) =>
                {
                    #[allow(clippy::cast_precision_loss)]
                    self.plate_indices.get(d).map(|&idx| idx as f64)
                }
                Atom::Ref(vid) => {
                    let t = self.vars.get(vid)?;
                    if t.is_scalar() {
                        t.data[0].as_const().filter(|v| v.is_finite())
                    } else {
                        None
                    }
                }
                Atom::Fill { .. } => None,
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let src_vid = expr_ref_var(self.density, *source)?;
                let src = self.vars.get(&src_vid)?;
                let idx_val = self.try_eval_const_scalar(*index)?;
                let idx_t = FgTensor::scalar(FgVal::Pure(Expr::c(idx_val)));
                let gathered = gather_tensor(src, *dim, *axis, &idx_t).ok()?;
                if gathered.is_scalar() {
                    gathered.data[0].as_const().filter(|v| v.is_finite())
                } else {
                    None
                }
            }
            ExprKind::Map { op, args } => match (op, args.as_slice()) {
                (MapOp::Neg, [a]) => Some(-self.try_eval_const_scalar(*a)?),
                (MapOp::Add, [a, b]) => {
                    let v = self.try_eval_const_scalar(*a)? + self.try_eval_const_scalar(*b)?;
                    v.is_finite().then_some(v)
                }
                (MapOp::Sub, [a, b]) => {
                    let v = self.try_eval_const_scalar(*a)? - self.try_eval_const_scalar(*b)?;
                    v.is_finite().then_some(v)
                }
                (MapOp::Mul, [a, b]) => {
                    let v = self.try_eval_const_scalar(*a)? * self.try_eval_const_scalar(*b)?;
                    v.is_finite().then_some(v)
                }
                (MapOp::Div, [a, b]) => {
                    let bv = self.try_eval_const_scalar(*b)?;
                    if bv == 0.0 {
                        return None;
                    }
                    let v = self.try_eval_const_scalar(*a)? / bv;
                    v.is_finite().then_some(v)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Lowers a dynamic `scale * select(cmp(lhs, rhs), then_expr, else_expr)` potential into a
    /// short-circuiting [`IrFactorKind::CondBranchExpression`] when both branches lower cleanly
    /// over captured pure outer expressions, failing closed (`Ok(false)`) to `OpaqueLeaf` on any
    /// unsupported or opaque construct.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_lower_cond_branch_potential(
        &mut self,
        cond_id: ExprId,
        then_id: ExprId,
        else_id: ExprId,
        scale: f64,
    ) -> Result<bool, String> {
        if !scale.is_finite() {
            return Ok(false);
        }
        let Some((cmp, lhs_id, rhs_id)) = self.extract_direct_cmp(cond_id) else {
            return Ok(false);
        };
        let Ok(lhs_t) = self.lower_expr(lhs_id) else {
            return Ok(false);
        };
        let Ok(rhs_t) = self.lower_expr(rhs_id) else {
            return Ok(false);
        };
        if !lhs_t.is_scalar() || !rhs_t.is_scalar() {
            return Ok(false);
        }
        let (FgVal::Pure(lhs_e), FgVal::Pure(rhs_e)) = (&lhs_t.data[0], &rhs_t.data[0]) else {
            return Ok(false);
        };
        if lhs_e.as_const().is_some() && rhs_e.as_const().is_some() {
            return Ok(false);
        }

        let mut captures: Vec<Expr> = Vec::new();
        let mut expr_caps: BTreeMap<ExprId, usize> = BTreeMap::new();
        let mut var_caps: BTreeMap<VarId, usize> = BTreeMap::new();
        if lhs_e.as_const().is_none() {
            let slot = captures.len();
            captures.push(lhs_e.clone());
            expr_caps.insert(lhs_id, slot);
        }
        if rhs_e.as_const().is_none() && !expr_caps.contains_key(&rhs_id) {
            let slot = captures.len();
            captures.push(rhs_e.clone());
            expr_caps.insert(rhs_id, slot);
        }

        // Track any statically proven finite lower bound `Slot(s) >= lb` on the active arm so
        // `log(normal_cdf(Slot(s)))` with `lb >= -37.0` (`normal_cdf(-37) ≈ 5.7e-300 > 0`) lowers
        // directly to `NormalLcdf(Slot(s))` without redundant `exp` + `AssertPosFinite`.
        let then_known_lb: Option<(usize, f64)> = match cmp {
            BranchCmp::Ge | BranchCmp::Gt => expr_caps
                .get(&lhs_id)
                .copied()
                .zip(rhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Le | BranchCmp::Lt => expr_caps
                .get(&rhs_id)
                .copied()
                .zip(lhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Eq | BranchCmp::Ne => None,
        };
        let else_known_lb: Option<(usize, f64)> = match cmp {
            BranchCmp::Lt | BranchCmp::Le => expr_caps
                .get(&lhs_id)
                .copied()
                .zip(rhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Gt | BranchCmp::Ge => expr_caps
                .get(&rhs_id)
                .copied()
                .zip(lhs_e.as_const().filter(|c| c.is_finite())),
            BranchCmp::Eq | BranchCmp::Ne => None,
        };

        let mut then_memo = BTreeMap::new();
        let Some(mut then_expr) = self.lower_cond_branch_arm(
            then_id,
            then_known_lb,
            &mut captures,
            &mut expr_caps,
            &mut var_caps,
            &mut then_memo,
        ) else {
            return Ok(false);
        };
        let mut else_memo = BTreeMap::new();
        let Some(mut else_expr) = self.lower_cond_branch_arm(
            else_id,
            else_known_lb,
            &mut captures,
            &mut expr_caps,
            &mut var_caps,
            &mut else_memo,
        ) else {
            return Ok(false);
        };

        // When `scale == 0.0` and an arm is provably bounded & finite on every finite input
        // satisfying its guard (`NormalLcdf(Slot(s))` with `Slot(s) >= -37.0` lies in
        // `[-690, 0]`), `0.0 * arm == 0.0` is an exact IEEE-754 identity, while the opposite arm
        // stays intact to preserve overflow/domain rejection on extreme inputs.
        if scale == 0.0 {
            if let Some((ks, lb)) = then_known_lb
                && lb >= -37.0
                && matches!(&then_expr, Expr::Un(UnOp::NormalLcdf, inner) if **inner == Expr::Slot(ks))
            {
                then_expr = Expr::c(0.0);
            }
            if let Some((ks, lb)) = else_known_lb
                && lb >= -37.0
                && matches!(&else_expr, Expr::Un(UnOp::NormalLcdf, inner) if **inner == Expr::Slot(ks))
            {
                else_expr = Expr::c(0.0);
            }
        }

        let mut then_tape = LocalTape::new();
        let then_root = then_tape.push_expr(&then_expr);
        let mut else_tape = LocalTape::new();
        let else_root = else_tape.push_expr(&else_expr);

        let guard_cmp_val = |e: Expr| -> Expr {
            if let Some(c) = e.as_const() {
                if c.is_finite() { e } else { Expr::c(f64::NAN) }
            } else {
                assert_finite_expr(e.clone()) + e
            }
        };

        let mut factor_args = Vec::with_capacity(2 + captures.len());
        factor_args.push(guard_cmp_val(lhs_e.clone()));
        factor_args.push(guard_cmp_val(rhs_e.clone()));
        factor_args.extend(captures.iter().cloned());

        let spec = CondBranchFactorSpec {
            cmp,
            scale,
            n_captured: captures.len(),
            then_tape,
            then_root,
            else_tape,
            else_root,
        };
        let label = self.next_label("cond_branch_potential");
        self.fg
            .add_factor(
                label,
                IrFactorKind::CondBranchExpression(Box::new(spec)),
                &factor_args,
            )
            .map_err(|e| format!("add CondBranchExpression factor: {e}"))?;
        Ok(true)
    }

    /// Lowers one arm of a short-circuiting [`IrFactorKind::CondBranchExpression`] into a scalar
    /// [`Expr`] over capture slots `0..captures.len()`, capturing outer pure values on demand so
    /// plated branch bodies share identical templates across all lanes.
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_cond_branch_arm(
        &mut self,
        id: ExprId,
        known_lb: Option<(usize, f64)>,
        captures: &mut Vec<Expr>,
        expr_caps: &mut BTreeMap<ExprId, usize>,
        var_caps: &mut BTreeMap<VarId, usize>,
        memo: &mut BTreeMap<ExprId, Expr>,
    ) -> Option<Expr> {
        if let Some(cached) = memo.get(&id) {
            return Some(cached.clone());
        }
        if let Some(&cap_slot) = expr_caps.get(&id) {
            let e = Expr::slot(cap_slot);
            memo.insert(id, e.clone());
            return Some(e);
        }
        let node = self.density.exprs.get(id)?.clone();
        let out = match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(lit) => Expr::c(lit_to_f64(lit)),
                Atom::PlateIndex(d) =>
                {
                    #[allow(clippy::cast_precision_loss)]
                    Expr::c(*self.plate_indices.get(d)? as f64)
                }
                Atom::Ref(vid) => {
                    let t = self.vars.get(vid)?;
                    if !t.is_scalar() {
                        return None;
                    }
                    let FgVal::Pure(e) = &t.data[0] else {
                        return None;
                    };
                    if e.as_const().is_some() {
                        e.clone()
                    } else if let Some(&slot) = var_caps.get(vid) {
                        Expr::slot(slot)
                    } else {
                        let slot = captures.len();
                        captures.push(e.clone());
                        var_caps.insert(*vid, slot);
                        Expr::slot(slot)
                    }
                }
                Atom::Fill { .. } => return None,
            },
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let gathered = self.lower_gather(*source, *dim, *axis, *index).ok()?;
                if !gathered.is_scalar() {
                    return None;
                }
                let FgVal::Pure(e) = &gathered.data[0] else {
                    return None;
                };
                // Always capture gathered values (including per-row data constants) so all plate
                // iterations emit an identical branch template and fuse into one `CondBranchBatch`.
                let slot = captures.len();
                captures.push(e.clone());
                expr_caps.insert(id, slot);
                Expr::slot(slot)
            }
            ExprKind::Map { op, args } => {
                if *op == MapOp::Log
                    && args.len() == 1
                    && let Some(ExprKind::Map {
                        op: MapOp::NormalCdf,
                        args: inner_args,
                    }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                    && inner_args.len() == 1
                {
                    let x = self.lower_cond_branch_arm(
                        inner_args[0],
                        known_lb,
                        captures,
                        expr_caps,
                        var_caps,
                        memo,
                    )?;
                    let proven_normal =
                        known_lb.is_some_and(|(ks, lb)| lb >= -37.0 && x == Expr::Slot(ks));
                    let e = log_normal_cdf_expr(x.normal_lcdf(), proven_normal);
                    memo.insert(id, e.clone());
                    return Some(e);
                }
                if *op == MapOp::Select && args.len() == 3 {
                    if let Ok(cond_t) = self.lower_expr(args[0])
                        && cond_t.is_scalar()
                        && let Some(cv) = cond_t.data[0].as_const()
                    {
                        let chosen = if cv == 0.0 { args[2] } else { args[1] };
                        let e = self.lower_cond_branch_arm(
                            chosen, known_lb, captures, expr_caps, var_caps, memo,
                        )?;
                        memo.insert(id, e.clone());
                        return Some(e);
                    }
                    if let Some(ExprKind::Map {
                        op: cmp_op,
                        args: cmp_args,
                    }) = self.density.exprs.get(args[0]).map(|n| &n.kind)
                        && cmp_args.len() == 2
                    {
                        let lhs = self.lower_cond_branch_arm(
                            cmp_args[0],
                            known_lb,
                            captures,
                            expr_caps,
                            var_caps,
                            memo,
                        )?;
                        let rhs = self.lower_cond_branch_arm(
                            cmp_args[1],
                            known_lb,
                            captures,
                            expr_caps,
                            var_caps,
                            memo,
                        )?;
                        let te = self.lower_cond_branch_arm(
                            args[1], known_lb, captures, expr_caps, var_caps, memo,
                        )?;
                        let ee = self.lower_cond_branch_arm(
                            args[2], known_lb, captures, expr_caps, var_caps, memo,
                        )?;
                        let minmax = match_select_minmax(*cmp_op, &lhs, &rhs, &te, &ee)?;
                        memo.insert(id, minmax.clone());
                        return Some(minmax);
                    }
                    return None;
                }
                if *op == MapOp::LogAddExp {
                    self.has_log_sum_exp = true;
                }
                let mut elems = Vec::with_capacity(args.len());
                for &a in args {
                    elems.push(
                        self.lower_cond_branch_arm(
                            a, known_lb, captures, expr_caps, var_caps, memo,
                        )?,
                    );
                }
                match op {
                    MapOp::Neg => -elems[0].clone(),
                    MapOp::Exp => elems[0].clone().exp(),
                    MapOp::Log => {
                        let x = elems[0].clone();
                        if let Expr::Un(UnOp::Exp, inner) = &x
                            && matches!(inner.as_ref(), Expr::Un(UnOp::NormalLcdf, _))
                        {
                            log_normal_cdf_expr((**inner).clone(), false)
                        } else if x.as_const().is_some_and(|c| c > 0.0 && c.is_finite()) {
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
                            assert_finite_expr(x.clone()) + x
                        };
                        Expr::c(2.0) * (Expr::c(2.0) * x_fin).sigmoid() - Expr::c(1.0)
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
                            let q = x.clone().recip();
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
                    MapOp::PhiApprox => {
                        let x = elems[0].clone();
                        (Expr::c(0.07056) * x.clone().powi(3) + Expr::c(1.5976) * x).sigmoid()
                    }
                    MapOp::CloglogInv => -(-elems[0].clone().exp()).apply(UnOp::Expm1),
                    MapOp::Add => elems[0].clone() + elems[1].clone(),
                    MapOp::Sub => elems[0].clone() - elems[1].clone(),
                    MapOp::Mul => {
                        let (a, b) = (elems[0].clone(), elems[1].clone());
                        if expr_eq_bounded(&a, &b, 64) {
                            a.square()
                        } else {
                            a * b
                        }
                    }
                    MapOp::Div => {
                        let (a, b) = (elems[0].clone(), elems[1].clone());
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
                    }
                    MapOp::Pow => {
                        let (a, b) = (elems[0].clone(), elems[1].clone());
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
                    }
                    MapOp::LogAddExp => elems[0].clone().log_add_exp(elems[1].clone()),
                    MapOp::LogDiffExp => elems[0].clone().log_diff_exp(elems[1].clone()),
                    MapOp::BesselIve => {
                        let cv = elems[0].as_const()?;
                        if !cv.is_finite() || cv.fract() != 0.0 || cv.abs() > 10_000.0 {
                            return None;
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let n = cv as i32;
                        elems[1].clone().apply(UnOp::BesselIve(n))
                    }
                    _ => return None,
                }
            }
            ExprKind::Reduce { .. }
            | ExprKind::Contract { .. }
            | ExprKind::Scan { .. }
            | ExprKind::Call { .. }
            | ExprKind::LinOp(_) => return None,
        };
        memo.insert(id, out.clone());
        Some(out)
    }

    /// Lowers a dynamic `select(cmp(lhs, rhs), then_expr, else_expr)` potential into
    /// [`IrFactorKind::SelectExpression`] when both branches are structurally non-faulting
    /// total expressions (failing closed to `Ok(false)` -> `Opaque` whenever non-faulting
    /// cannot be proven).
    pub(super) fn try_lower_dynamic_select_potential(
        &mut self,
        cond_id: ExprId,
        then_id: ExprId,
        else_id: ExprId,
    ) -> Result<bool, String> {
        let Some((cmp, lhs_id, rhs_id)) = self.extract_direct_cmp(cond_id) else {
            return Ok(false);
        };
        if !self.fg_expr_is_total_safe(then_id, lhs_id, rhs_id)
            || !self.fg_expr_is_total_safe(else_id, lhs_id, rhs_id)
        {
            return Ok(false);
        }
        let Ok(lhs_t) = self.lower_expr(lhs_id) else {
            return Ok(false);
        };
        let Ok(rhs_t) = self.lower_expr(rhs_id) else {
            return Ok(false);
        };
        if lhs_t.data.iter().all(|e| e.as_const().is_some())
            && rhs_t.data.iter().all(|e| e.as_const().is_some())
        {
            return Ok(false);
        }
        let Ok(then_t) = self.lower_expr(then_id) else {
            return Ok(false);
        };
        let Ok(else_t) = self.lower_expr(else_id) else {
            return Ok(false);
        };
        if !lhs_t
            .data
            .iter()
            .chain(&rhs_t.data)
            .chain(&then_t.data)
            .chain(&else_t.data)
            .all(|v| matches!(v, FgVal::Pure(_)))
        {
            return Ok(false);
        }
        let (out_dims, out_shape) = broadcast_dims_nary(&[
            (&lhs_t.dims, &lhs_t.shape),
            (&rhs_t.dims, &rhs_t.shape),
            (&then_t.dims, &then_t.shape),
            (&else_t.dims, &else_t.shape),
        ])?;
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let guard_cmp_val = |e: Expr| -> Expr {
            if let Some(c) = e.as_const() {
                if c.is_finite() { e } else { Expr::c(f64::NAN) }
            } else {
                assert_finite_expr(e.clone()) + e
            }
        };
        for flat in 0..total {
            let (FgVal::Pure(le), FgVal::Pure(re), FgVal::Pure(te), FgVal::Pure(ee)) = (
                index_broadcast(&lhs_t, &out_dims, &out_shape, flat)?,
                index_broadcast(&rhs_t, &out_dims, &out_shape, flat)?,
                index_broadcast(&then_t, &out_dims, &out_shape, flat)?,
                index_broadcast(&else_t, &out_dims, &out_shape, flat)?,
            ) else {
                unreachable!("verified pure above");
            };
            let label = self.next_label("select_potential");
            self.fg
                .add_factor(
                    label,
                    IrFactorKind::SelectExpression { cmp },
                    &[guard_cmp_val(le), guard_cmp_val(re), te, ee],
                )
                .map_err(|e| format!("add SelectExpression factor: {e}"))?;
        }
        Ok(true)
    }

    pub(super) fn extract_direct_cmp(
        &self,
        expr_id: ExprId,
    ) -> Option<(BranchCmp, ExprId, ExprId)> {
        let map_cmp = |op: MapOp| -> Option<BranchCmp> {
            match op {
                MapOp::Lt => Some(BranchCmp::Lt),
                MapOp::Le => Some(BranchCmp::Le),
                MapOp::Gt => Some(BranchCmp::Gt),
                MapOp::Ge => Some(BranchCmp::Ge),
                MapOp::Eq => Some(BranchCmp::Eq),
                MapOp::Ne => Some(BranchCmp::Ne),
                _ => None,
            }
        };
        let invert = |c: BranchCmp| -> BranchCmp {
            match c {
                BranchCmp::Lt => BranchCmp::Ge,
                BranchCmp::Le => BranchCmp::Gt,
                BranchCmp::Gt => BranchCmp::Le,
                BranchCmp::Ge => BranchCmp::Lt,
                BranchCmp::Eq => BranchCmp::Ne,
                BranchCmp::Ne => BranchCmp::Eq,
            }
        };
        let node = self.density.exprs.get(expr_id)?;
        match &node.kind {
            ExprKind::Map { op, args } if args.len() == 2 => {
                Some((map_cmp(*op)?, args[0], args[1]))
            }
            ExprKind::Map {
                op: MapOp::Not,
                args,
            } if args.len() == 1 => {
                let ExprKind::Map {
                    op: inner_op,
                    args: inner_args,
                } = &self.density.exprs.get(args[0])?.kind
                else {
                    return None;
                };
                if inner_args.len() != 2 {
                    return None;
                }
                Some((invert(map_cmp(*inner_op)?), inner_args[0], inner_args[1]))
            }
            _ => None,
        }
    }

    /// Returns `true` iff `root` only uses strictly non-faulting total operations (plus
    /// already-evaluated comparison operands `lhs_id`/`rhs_id`), finite atoms, and
    /// statically indexed gathers so eager evaluation in `FactorKind::SelectExpression`
    /// cannot domain-fault or inject `NaN`.
    pub(super) fn fg_expr_is_total_safe(
        &self,
        root: ExprId,
        lhs_id: ExprId,
        rhs_id: ExprId,
    ) -> bool {
        let mut seen = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) || id == lhs_id || id == rhs_id {
                continue;
            }
            let Some(node) = self.density.exprs.get(id) else {
                return false;
            };
            match &node.kind {
                ExprKind::Atom { atom, .. } => match atom {
                    Atom::Const(lit) | Atom::Fill { value: lit } => {
                        if !lit_to_f64(lit).is_finite() {
                            return false;
                        }
                    }
                    Atom::PlateIndex(d) => {
                        if !self.plate_indices.contains_key(d) {
                            return false;
                        }
                    }
                    Atom::Ref(vid) => {
                        let Some(t) = self.vars.get(vid) else {
                            return false;
                        };
                        if !t.data.iter().all(|v| match v {
                            FgVal::Pure(e) => e.as_const().is_none_or(f64::is_finite),
                            FgVal::Opaque(_) => false,
                        }) {
                            return false;
                        }
                    }
                },
                ExprKind::Gather { source, index, .. } => {
                    let Some(ExprKind::Atom {
                        atom: Atom::Ref(vid),
                        ..
                    }) = self.density.exprs.get(*source).map(|n| &n.kind)
                    else {
                        return false;
                    };
                    if !self.vars.contains_key(vid) {
                        return false;
                    }
                    // Allow plate-index or constant-data gathers only.
                    let Some(idx_node) = self.density.exprs.get(*index) else {
                        return false;
                    };
                    match &idx_node.kind {
                        ExprKind::Atom {
                            atom: Atom::PlateIndex(d),
                            ..
                        } if self.plate_indices.contains_key(d) => {}
                        ExprKind::Atom {
                            atom: Atom::Const(_),
                            ..
                        } => {}
                        _ => return false,
                    }
                }
                ExprKind::Map { op, args } => {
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
                ExprKind::Reduce { .. }
                | ExprKind::Contract { .. }
                | ExprKind::LinOp(_)
                | ExprKind::Scan { .. }
                | ExprKind::Call { .. } => return false,
            }
        }
        true
    }
}
