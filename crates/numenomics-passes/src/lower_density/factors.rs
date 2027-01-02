use super::dists::scalar_dist_expr;
use super::tensor::{
    assert_finite_expr, broadcast_shape, capture_expr_slots, eval_const_cmp,
    expr_contains_nan_const, expr_contains_nonfinite_const, gather_tensor, index_broadcast,
    row_major_strides, sum_exprs,
};
use super::{LowerCtx, SupportWitness, SymTensor, WitnessAccum};
use numenomics_core::special::{HALF_LN_2PI, LN_PI, lgamma};
use numenomics_ir::density_builder::{BranchCmp, packed_lower_idx};
use numenomics_ir::graph::{Expr, FactorKind as IrFactorKind, UnOp};
use numenomics_model::{
    Atom, DimId, DistFamily, DistModifier, ExprId, ExprKind, Factor, FactorKind,
    expr_uses_plate_index,
};

impl LowerCtx<'_> {
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_factor(&mut self, f: &Factor) -> Result<(), String> {
        let mut plate_lens = Vec::with_capacity(f.plates.len());
        for &p in &f.plates {
            plate_lens.push(self.dim_sizes[&p]);
        }
        if plate_lens.contains(&0) {
            return Ok(());
        }
        let total: usize = if plate_lens.is_empty() {
            1
        } else {
            plate_lens.iter().product()
        };

        if let [plate] = f.plates.as_slice()
            && let FactorKind::Dist {
                family: DistFamily::Normal,
                args,
                ..
            } = &f.kind
            && args.len() == 2
            && !self.has_mi_nonfinite_data
            && (f.modifier.is_none()
                || matches!(f.modifier, Some(DistModifier::Mi{is_missing}) if !expr_uses_plate_index(&self.density.exprs, is_missing) && !self.eval_static_missing_indicator(is_missing)?))
        {
            self.cache_row_product(args[0], *plate)?;
        }
        // Fast batched path for plated `MvNormalChol` / `MvNormal` sharing a plate-invariant
        // Cholesky factor `L` or covariance `Sigma`: hoists Cholesky, positive-diagonal check,
        // and `log_det(L)` once outside the plate and solves all `total` columns in a single
        // `ArrayMap::SolveLowerMulti { n, rhs: total }`.
        if self.enable_batched_mv_normal
            && total >= 2
            && f.modifier.is_none()
            && let FactorKind::Dist {
                family: fam @ (DistFamily::MvNormalChol | DistFamily::MvNormal),
                value,
                args,
                ..
            } = &f.kind
            && args.len() == 2
            && !expr_uses_plate_index(&self.density.exprs, args[1])
        {
            return self.lower_batched_mv_normal_factor(
                *fam,
                *value,
                args[0],
                args[1],
                &f.plates,
                &plate_lens,
                total,
            );
        }

        let strides = row_major_strides(&plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = f
            .plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor =
            f.modifier.is_none() && matches!(f.kind, FactorKind::Dist { .. });
        let loop_res = (|| -> Result<(), String> {
            for flat in 0..total {
                for (ax, &p) in f.plates.iter().enumerate() {
                    let idx = (flat / strides[ax]) % plate_lens[ax];
                    self.plate_indices.insert(p, idx);
                }
                match &f.kind {
                    FactorKind::Dist {
                        family,
                        value,
                        args,
                        ..
                    } => self.lower_dist_factor(*family, *value, args, f.modifier.as_ref())?,
                    FactorKind::Potential { expr, role, .. } => {
                        if f.modifier.is_some() {
                            return Err(format!(
                                "unexpected modifier on Potential factor {:?}",
                                f.id
                            ));
                        }
                        let is_observed_mi = matches!(
                            role,
                            numenomics_model::PotentialRole::Observed {
                                is_missing: Some(_),
                                ..
                            }
                        );
                        if let numenomics_model::PotentialRole::Observed {
                            is_missing: Some(is_missing),
                            ..
                        } = role
                            && self.eval_static_missing_indicator(*is_missing)?
                        {
                            continue;
                        }
                        let t = self.lower_expr(*expr)?;
                        if self.has_mi_nonfinite_data
                            && (t.data.iter().any(expr_contains_nan_const)
                                || (is_observed_mi
                                    && !t
                                        .data
                                        .iter()
                                        .all(|e| e.as_const() == Some(f64::NEG_INFINITY))
                                    && t.data.iter().any(expr_contains_nonfinite_const)))
                        {
                            return Err(
                                "non-finite constant in observed potential factor".to_owned()
                            );
                        }
                        let lp = sum_exprs(t.data);
                        if lp
                            .as_const()
                            .is_some_and(|v| v.is_infinite() && v.is_sign_negative())
                        {
                            self.always_outside_support = true;
                            continue;
                        }
                        self.builder.add_log_density(&lp)?;
                    }
                    FactorKind::LogQuad { .. } => {
                        return Err(format!(
                            "unsupported surviving LogQuad factor {:?} in CompiledDensity lowering",
                            f.id
                        ));
                    }
                    FactorKind::Table { .. } => {
                        return Err(format!(
                            "unsupported surviving Table factor {:?} in CompiledDensity lowering",
                            f.id
                        ));
                    }
                }
            }
            Ok(())
        })();
        self.row_products.clear();
        self.unconditional_factor = prev_uncond;
        for (p, prev) in saved {
            if let Some(v) = prev {
                self.plate_indices.insert(p, v);
            } else {
                self.plate_indices.remove(&p);
            }
        }
        loop_res
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn lower_batched_mv_normal_factor(
        &mut self,
        family: DistFamily,
        value_expr: ExprId,
        mu_expr: ExprId,
        mat_expr: ExprId,
        plates: &[DimId],
        plate_lens: &[usize],
        total: usize,
    ) -> Result<(), String> {
        let is_chol = matches!(family, DistFamily::MvNormalChol);
        let mat_t = self.lower_expr(mat_expr)?;
        if mat_t.data.iter().any(|e| {
            if self.has_mi_nonfinite_data {
                expr_contains_nonfinite_const(e)
            } else {
                e.as_const().is_some_and(|c| !c.is_finite())
            }
        }) {
            return Err("non-finite constant argument in distribution factor".to_owned());
        }

        let strides = row_major_strides(plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

        let mut n_opt: Option<usize> = None;
        let mut diff_col_major: Vec<Expr> = Vec::new();
        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor = false;
        let collect_res = (|| -> Result<(), String> {
            for flat in 0..total {
                for (ax, &p) in plates.iter().enumerate() {
                    let idx = (flat / strides[ax]) % plate_lens[ax];
                    self.plate_indices.insert(p, idx);
                }
                let val_t = self.lower_expr(value_expr)?;
                if val_t.data.iter().any(|e| {
                    if self.has_mi_nonfinite_data {
                        expr_contains_nonfinite_const(e)
                    } else {
                        e.as_const().is_some_and(|c| !c.is_finite())
                    }
                }) {
                    return Err("non-finite observed value in distribution factor".to_owned());
                }
                let mu_t = self.lower_expr(mu_expr)?;
                if mu_t.data.iter().any(|e| {
                    if self.has_mi_nonfinite_data {
                        expr_contains_nonfinite_const(e)
                    } else {
                        e.as_const().is_some_and(|c| !c.is_finite())
                    }
                }) {
                    return Err("non-finite constant argument in distribution factor".to_owned());
                }
                let n = val_t.data.len();
                if let Some(prev_n) = n_opt {
                    if prev_n != n {
                        return Err(format!(
                            "batched mv_normal dim mismatch across plate: {prev_n} vs {n}"
                        ));
                    }
                } else {
                    if n == 0 || mat_t.data.len() != n * n {
                        return Err(format!(
                            "mv_normal shape mismatch: x={n}, mat={}",
                            mat_t.data.len()
                        ));
                    }
                    n_opt = Some(n);
                    diff_col_major.reserve(total * n);
                }
                if mu_t.data.len() != n && mu_t.data.len() != 1 {
                    return Err(format!(
                        "mv_normal mean len {} incompatible with dim {n}",
                        mu_t.data.len()
                    ));
                }
                for i in 0..n {
                    let mu_i = if mu_t.data.len() == 1 {
                        &mu_t.data[0]
                    } else {
                        &mu_t.data[i]
                    };
                    diff_col_major.push(val_t.data[i].clone() - mu_i.clone());
                }
            }
            Ok(())
        })();
        self.unconditional_factor = prev_uncond;
        for (p, prev) in saved {
            if let Some(v) = prev {
                self.plate_indices.insert(p, v);
            } else {
                self.plate_indices.remove(&p);
            }
        }
        collect_res?;

        let n = n_opt.expect("total >= 2 guarantees n_opt is populated");
        let Some((l_packed, all_const)) = self.prepare_mv_normal_chol(n, &mat_t.data, is_chol)?
        else {
            self.always_outside_support = true;
            return Ok(());
        };

        // Hoist positive-diagonal check ONCE across all `total` plate observations.
        let prev_uncond = self.unconditional_factor;
        self.unconditional_factor = true;
        let mut witnesses = WitnessAccum::default();
        for i in 0..n {
            let diag = &l_packed[packed_lower_idx(i, i)];
            witnesses.push(self.witness_pos_finite(diag)?);
        }
        self.unconditional_factor = prev_uncond;
        if witnesses.outside {
            self.always_outside_support = true;
            return Ok(());
        }

        // Single batched triangular solve `L Z = [y_0 - mu_0, ..., y_{N-1} - mu_{N-1}]`.
        let z = self
            .builder
            .solve_lower_multi(n, total, &l_packed, &diff_col_major)?;
        let quad = sum_exprs(z.into_iter().map(Expr::square).collect());
        let log_det = self.builder.bind(&sum_exprs(
            (0..n)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        ))?;
        #[allow(clippy::cast_precision_loss)]
        let total_f = total as f64;
        #[allow(clippy::cast_precision_loss)]
        let raw_lp = Expr::c(-0.5) * quad
            - Expr::c(total_f) * log_det
            - Expr::c(total_f * (n as f64) * HALF_LN_2PI);
        let mut lp = witnesses.apply(raw_lp);
        if !all_const {
            lp = self.guard_mv_normal_matrix(n, &mat_t.data, is_chol, lp)?;
        }
        self.emit_modified_scalar_lp(lp, None)
    }

    /// Evaluates a static `| mi(...)` missingness indicator, rejecting dynamic or non-finite
    /// values (such as `NaN` from `0.0 / 0.0`) before converting to `bool`.
    pub(super) fn eval_static_missing_indicator(
        &mut self,
        is_missing: ExprId,
    ) -> Result<bool, String> {
        let m = self.lower_expr(is_missing)?;
        let mv = m
            .as_scalar()?
            .as_const()
            .ok_or_else(|| "dynamic `mi(...)` indicator is unsupported".to_owned())?;
        if !mv.is_finite() {
            return Err(format!("non-finite `mi(...)` indicator value: {mv}"));
        }
        Ok(mv != 0.0)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_dist_factor(
        &mut self,
        family: DistFamily,
        value_expr: ExprId,
        arg_exprs: &[ExprId],
        modifier: Option<&DistModifier>,
    ) -> Result<(), String> {
        // Handle `| mi(is_missing)` before evaluating `value_expr`.
        if let Some(is_missing) = modifier.and_then(DistModifier::missing_indicator)
            && self.eval_static_missing_indicator(is_missing)?
        {
            return Ok(());
        }

        let val_t = self.lower_expr(value_expr)?;
        if val_t.data.iter().any(|e| {
            if self.has_mi_nonfinite_data {
                expr_contains_nonfinite_const(e)
            } else {
                e.as_const().is_some_and(|c| !c.is_finite())
            }
        }) {
            return Err("non-finite observed value in distribution factor".to_owned());
        }
        let mut args_t = Vec::with_capacity(arg_exprs.len());
        for &a in arg_exprs {
            let t = self.lower_expr(a)?;
            if t.data.iter().any(|e| {
                if self.has_mi_nonfinite_data {
                    expr_contains_nonfinite_const(e)
                } else {
                    e.as_const().is_some_and(|c| !c.is_finite())
                }
            }) {
                return Err("non-finite constant argument in distribution factor".to_owned());
            }
            args_t.push(t);
        }

        // Fast direct `FactorKind` emission for unmodified scalar Normal / BernoulliLogit
        // so `CompiledDensity` unlocks QR Gaussian reduction & `ConstMatMul` GLM fusion!
        if modifier.is_none() {
            match family {
                DistFamily::Normal => {
                    let all = [val_t, args_t.remove(0), args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let fast_normal = crate::logquad::is_provably_positive_expr(
                        self.density,
                        arg_exprs[1],
                        &self.positive_data_vars,
                        self.unconstrained,
                    );
                    for flat in 0..total {
                        let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                        let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                        if fast_normal {
                            if self.builder.is_known_nonneg(&sig)? {
                                self.builder
                                    .add_factor(&IrFactorKind::Normal, &[x, mu, sig])?;
                            } else {
                                // `sig` is provably positive (e.g. dynamic `select(z > 0, 1, 2)`
                                // or dependent `interval(0, 1 - a)`) but outside `numenomics-ir`'s
                                // static interval analysis: emit branchless Normal + `AssertPosFinite`.
                                let raw = scalar_dist_expr(
                                    DistFamily::Normal,
                                    x,
                                    &[mu, sig.clone()],
                                    None,
                                )?;
                                let lp = raw + sig.apply(UnOp::AssertPosFinite);
                                self.builder.add_log_density(&lp)?;
                            }
                        } else {
                            let raw = scalar_dist_expr(
                                DistFamily::Normal,
                                x.clone(),
                                &[mu.clone(), sig.clone()],
                                None,
                            )?;
                            let guarded = self.apply_family_support_guards(
                                DistFamily::Normal,
                                &x,
                                &[mu, sig],
                                false,
                                raw,
                            )?;
                            self.emit_modified_scalar_lp(guarded, None)?;
                        }
                    }
                    return Ok(());
                }
                DistFamily::LogNormal => {
                    let all = [val_t, args_t.remove(0), args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    let fast_x = crate::logquad::is_provably_positive_expr(
                        self.density,
                        value_expr,
                        &self.positive_data_vars,
                        self.unconstrained,
                    );
                    let fast_sig = crate::logquad::is_provably_positive_expr(
                        self.density,
                        arg_exprs[1],
                        &self.positive_data_vars,
                        self.unconstrained,
                    );
                    for flat in 0..total {
                        let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                        let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                        let x_pos = x.as_const().map_or(fast_x, |v| v > 0.0 && v.is_finite());
                        let sig_pos = sig
                            .as_const()
                            .map_or(fast_sig, |v| v > 0.0 && v.is_finite());
                        if x_pos
                            && sig_pos
                            && self.builder.is_known_nonneg(&x)?
                            && self.builder.is_known_nonneg(&sig)?
                        {
                            self.builder
                                .add_factor(&IrFactorKind::LogNormal, &[x, mu, sig])?;
                        } else {
                            let raw = scalar_dist_expr(
                                DistFamily::LogNormal,
                                x.clone(),
                                &[mu.clone(), sig.clone()],
                                None,
                            )?;
                            let guarded = self.apply_family_support_guards(
                                DistFamily::LogNormal,
                                &x,
                                &[mu, sig],
                                false,
                                raw,
                            )?;
                            self.emit_modified_scalar_lp(guarded, None)?;
                        }
                    }
                    return Ok(());
                }
                DistFamily::BernoulliLogit => {
                    let all = [val_t, args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    for flat in 0..total {
                        let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let eta = index_broadcast(&all[1], &dims, &shape, flat)?;
                        if let Some(yv) = y.as_const() {
                            let yi = if (yv - 1.0).abs() == 0.0 {
                                true
                            } else if yv == 0.0 {
                                false
                            } else {
                                return Err(format!(
                                    "bernoulli_logit outcome {yv} outside {{0, 1}}"
                                ));
                            };
                            self.builder
                                .add_factor(&IrFactorKind::BernoulliLogit { y: yi }, &[eta])?;
                        } else {
                            let lp = y * eta.clone() - eta.softplus();
                            self.builder.add_log_density(&lp)?;
                        }
                    }
                    return Ok(());
                }
                DistFamily::BinomialLogit => {
                    let all = [val_t, args_t.remove(0), args_t.remove(0)];
                    let (dims, shape) = broadcast_shape(&all)?;
                    let total: usize = shape
                        .iter()
                        .product::<usize>()
                        .max(usize::from(shape.is_empty()));
                    for flat in 0..total {
                        let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                        let n = index_broadcast(&all[1], &dims, &shape, flat)?;
                        let eta = index_broadcast(&all[2], &dims, &shape, flat)?;
                        if let (Some(yv), Some(nv)) = (y.as_const(), n.as_const())
                            && yv.is_finite()
                            && nv.is_finite()
                            && yv >= 0.0
                            && nv >= yv
                            && yv.fract() == 0.0
                            && nv.fract() == 0.0
                            && nv <= 9_007_199_254_740_992.0
                        {
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let (yi, ni) = (yv as u64, nv as u64);
                            self.builder.add_factor(
                                &IrFactorKind::BinomialLogit { y: yi, n: ni },
                                &[eta],
                            )?;
                        } else {
                            let raw = scalar_dist_expr(
                                DistFamily::BinomialLogit,
                                y.clone(),
                                &[n.clone(), eta.clone()],
                                None,
                            )?;
                            let guarded = self.apply_family_support_guards(
                                DistFamily::BinomialLogit,
                                &y,
                                &[n, eta],
                                false,
                                raw,
                            )?;
                            self.emit_modified_scalar_lp(guarded, None)?;
                        }
                    }
                    return Ok(());
                }
                _ => {}
            }
        }

        // Multivariate families
        match family {
            DistFamily::MvNormal | DistFamily::MvNormalChol => {
                let is_chol = matches!(family, DistFamily::MvNormalChol);
                let mu = &args_t[0];
                let mat = &args_t[1];
                let n = val_t.data.len();
                let Some((l_packed, all_const)) =
                    self.prepare_mv_normal_chol(n, &mat.data, is_chol)?
                else {
                    return self.emit_modified_scalar_lp(Expr::c(f64::NEG_INFINITY), modifier);
                };
                let mut lp = self.mv_normal_chol_expr(n, &val_t.data, &mu.data, &l_packed)?;
                if !all_const {
                    lp = self.guard_mv_normal_matrix(n, &mat.data, is_chol, lp)?;
                }
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::MvNormalPrec => {
                let mu = &args_t[0];
                let prec = &args_t[1];
                let n = val_t.data.len();
                let mut lower_p = Vec::with_capacity(packed_lower_idx(n, 0));
                for i in 0..n {
                    for j in 0..=i {
                        lower_p.push(prec.data[i * n + j].clone());
                    }
                }
                let r_packed = self.builder.cholesky_op(n, &lower_p)?;
                let diff: Vec<Expr> = (0..n)
                    .map(|i| val_t.data[i].clone() - mu.data[i].clone())
                    .collect();
                // quad = diff^T P diff, log|P| = 2 sum ln R_ii
                let mut quad_terms = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        quad_terms
                            .push(diff[i].clone() * prec.data[i * n + j].clone() * diff[j].clone());
                    }
                }
                let log_det_r = sum_exprs(
                    (0..n)
                        .map(|i| r_packed[packed_lower_idx(i, i)].clone().ln())
                        .collect(),
                );
                #[allow(clippy::cast_precision_loss)]
                let lp = Expr::c(-(n as f64) * HALF_LN_2PI) + log_det_r
                    - Expr::c(0.5) * sum_exprs(quad_terms);
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::MvStudentT | DistFamily::MvStudentTChol => {
                let nu = args_t[0].as_scalar()?.clone();
                let mu = &args_t[1];
                let mat = &args_t[2];
                let lp = self.lower_mv_student_t_expr(
                    &val_t.data,
                    nu,
                    &mu.data,
                    &mat.data,
                    family == DistFamily::MvStudentTChol,
                )?;
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::Dirichlet => {
                let alpha = &args_t[0];
                let k = alpha.data.len();
                if k == 0 || !val_t.data.len().is_multiple_of(k) {
                    return Err(format!(
                        "dirichlet value len {} is not a multiple of alpha len {k}",
                        val_t.data.len()
                    ));
                }
                let rows = val_t.data.len() / k;
                let mut witnesses = WitnessAccum::default();
                for a in &alpha.data {
                    witnesses.push(self.witness_pos_finite(a)?);
                }
                for r in 0..rows {
                    let row_slice = &val_t.data[r * k..(r + 1) * k];
                    let row_sum = sum_exprs(row_slice.to_vec());
                    witnesses.push(self.witness_outside_cmp(
                        BranchCmp::Gt,
                        &(row_sum - Expr::c(1.0)).abs(),
                        &Expr::c(1e-6),
                    )?);
                    for x in row_slice {
                        witnesses.push(self.witness_pos_finite(x)?);
                    }
                }
                if witnesses.outside {
                    return self.emit_modified_scalar_lp(Expr::c(f64::NEG_INFINITY), modifier);
                }
                let sum_alpha = self.builder.bind(&sum_exprs(alpha.data.clone()))?;
                let lg_sum = self.builder.bind(&sum_alpha.apply(UnOp::Lgamma))?;
                let mut lg_a = Vec::with_capacity(k);
                for a in &alpha.data {
                    lg_a.push(self.builder.bind(&a.clone().apply(UnOp::Lgamma))?);
                }
                let mut terms = Vec::with_capacity(rows * (k + 1));
                for r in 0..rows {
                    terms.push(lg_sum.clone());
                    for j in 0..k {
                        let x = val_t.data[r * k + j].clone();
                        terms.push(
                            (alpha.data[j].clone() - Expr::c(1.0)) * x.ln() - lg_a[j].clone(),
                        );
                    }
                }
                let lp = witnesses.apply(sum_exprs(terms));
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::LkjCorrChol => {
                let eta = args_t[0].as_scalar()?.clone();
                let n = val_t.data.len().isqrt();
                if n == 0 || n * n != val_t.data.len() {
                    return Err(format!(
                        "lkj_corr_chol expects square k*k matrix, got len {}",
                        val_t.data.len()
                    ));
                }
                let mut witnesses = WitnessAccum::default();
                witnesses.push(self.witness_pos_finite(&eta)?);
                // Match `numenomics-ref::math::lkj_corr_chol_logp` support checks on every row
                // (including row 0): positive diagonal, zero upper triangle, and unit row norms.
                for row in 0..n {
                    let diag = &val_t.data[row * n + row];
                    witnesses.push(self.witness_pos_finite(diag)?);
                    for col in (row + 1)..n {
                        let upper = &val_t.data[row * n + col];
                        witnesses.push(self.witness_outside_cmp(
                            BranchCmp::Gt,
                            &upper.clone().abs(),
                            &Expr::c(1e-6),
                        )?);
                    }
                    let row_norm_sq = sum_exprs(
                        (0..=row)
                            .map(|col| val_t.data[row * n + col].clone().square())
                            .collect(),
                    );
                    witnesses.push(self.witness_outside_cmp(
                        BranchCmp::Gt,
                        &(row_norm_sq - Expr::c(1.0)).abs(),
                        &Expr::c(1e-6),
                    )?);
                }
                if witnesses.outside {
                    return self.emit_modified_scalar_lp(Expr::c(f64::NEG_INFINITY), modifier);
                }
                let mut terms = Vec::new();
                #[allow(clippy::cast_precision_loss)]
                let half_km1_plus_eta = Expr::c(0.5 * ((n - 1) as f64)) + eta.clone();
                let lg_denom = self.builder.bind(&half_km1_plus_eta.apply(UnOp::Lgamma))?;
                for row in 1..n {
                    let diag = val_t.data[row * n + row].clone();
                    #[allow(clippy::cast_precision_loss)]
                    let row_f = row as f64;
                    #[allow(clippy::cast_precision_loss)]
                    let k_minus_row = (n - 1 - row) as f64;
                    let log_norm = Expr::c(0.5 * row_f * LN_PI)
                        + (Expr::c(0.5 * k_minus_row) + eta.clone()).apply(UnOp::Lgamma)
                        - lg_denom.clone();
                    let exponent = Expr::c(k_minus_row - 2.0) + Expr::c(2.0) * eta.clone();
                    terms.push(exponent * diag.ln() - log_norm);
                }
                let lp = witnesses.apply(sum_exprs(terms));
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedLogistic => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t.as_scalar()?.as_const().ok_or_else(|| {
                    "ordered_logistic outcome must be constant integer".to_owned()
                })?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "ordered_logistic outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                let lp = if k == 0 {
                    -(eta - cuts[0].clone()).softplus()
                } else if k == n_cuts {
                    -(-(eta - cuts[n_cuts - 1].clone())).softplus()
                } else if k < n_cuts {
                    // log(sigmoid(c_k - eta) - sigmoid(c_{k-1} - eta))
                    // = log_diff_exp(-softplus(eta - c_k), -softplus(eta - c_{k-1}))
                    let hi = -(eta.clone() - cuts[k].clone()).softplus();
                    let lo = -(eta - cuts[k - 1].clone()).softplus();
                    hi.log_diff_exp(lo)
                } else {
                    return Err(format!("ordered_logistic outcome {k} > n_cuts {n_cuts}"));
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedProbit => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| "ordered_probit outcome must be constant integer".to_owned())?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "ordered_probit outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                let lp = if k == 0 {
                    (cuts[0].clone() - eta).normal_lcdf()
                } else if k == n_cuts {
                    (eta - cuts[n_cuts - 1].clone()).normal_lcdf()
                } else if k < n_cuts {
                    let hi = (cuts[k].clone() - eta.clone()).normal_lcdf();
                    let lo = (cuts[k - 1].clone() - eta).normal_lcdf();
                    hi.log_diff_exp(lo)
                } else {
                    return Err(format!("ordered_probit outcome {k} > n_cuts {n_cuts}"));
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::Categorical => {
                let probs = &args_t[0].data;
                let k_val = val_t
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| "categorical outcome must be constant integer".to_owned())?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "categorical outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                if k >= probs.len() {
                    return Err(format!(
                        "categorical outcome {k} out of range {}",
                        probs.len()
                    ));
                }
                let mut witnesses = WitnessAccum::default();
                let sum_p = sum_exprs(probs.clone());
                witnesses.push(self.witness_outside_cmp(
                    BranchCmp::Gt,
                    &(sum_p - Expr::c(1.0)).abs(),
                    &Expr::c(1e-6),
                )?);
                for p in probs {
                    witnesses.push(self.witness_pos_finite(p)?);
                }
                let lp = witnesses.apply(probs[k].clone().ln());
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::CategoricalLogit => {
                let logits = &args_t[0].data;
                let k_val = val_t.as_scalar()?.as_const().ok_or_else(|| {
                    "categorical_logit outcome must be constant integer".to_owned()
                })?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "categorical_logit outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                if k >= logits.len() {
                    return Err(format!(
                        "categorical_logit outcome {k} out of range {}",
                        logits.len()
                    ));
                }
                let lse = logits
                    .iter()
                    .cloned()
                    .reduce(Expr::log_add_exp)
                    .ok_or_else(|| "empty logits".to_owned())?;
                let lp = logits[k].clone() - lse;
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::Multinomial => {
                let probs = &args_t[0].data;
                let counts = &val_t.data;
                if counts.len() != probs.len() || counts.is_empty() {
                    return Err(format!(
                        "multinomial count len {} != probs len {}",
                        counts.len(),
                        probs.len()
                    ));
                }
                let mut total_n = 0.0_f64;
                let mut terms = Vec::with_capacity(counts.len() + 1);
                let mut outside = false;
                for (c_expr, p_expr) in counts.iter().zip(probs) {
                    let yv = c_expr
                        .as_const()
                        .ok_or_else(|| "multinomial counts must be constant integers".to_owned())?;
                    if !yv.is_finite() || (yv - yv.round()).abs() > 1e-9 {
                        return Err(format!("multinomial count {yv} must be an integer"));
                    }
                    if yv < 0.0 {
                        outside = true;
                        break;
                    }
                    total_n += yv;
                    let c_lg = Expr::c(-lgamma(yv + 1.0));
                    if yv > 0.0 {
                        terms.push(Expr::c(yv) * p_expr.clone().ln() + c_lg);
                    } else {
                        terms.push(c_lg);
                    }
                }
                let lp = if outside {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    terms.push(Expr::c(lgamma(total_n + 1.0)));
                    let mut witnesses = WitnessAccum::default();
                    let sum_p = sum_exprs(probs.clone());
                    witnesses.push(self.witness_outside_cmp(
                        BranchCmp::Gt,
                        &(sum_p - Expr::c(1.0)).abs(),
                        &Expr::c(1e-6),
                    )?);
                    for p in probs {
                        witnesses.push(self.witness_pos_finite(p)?);
                    }
                    witnesses.apply(sum_exprs(terms))
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::MultinomialLogit => {
                let logits = &args_t[0].data;
                let counts = &val_t.data;
                if counts.len() != logits.len() || counts.is_empty() {
                    return Err(format!(
                        "multinomial_logit count len {} != logits len {}",
                        counts.len(),
                        logits.len()
                    ));
                }
                let lse = logits
                    .iter()
                    .cloned()
                    .reduce(Expr::log_add_exp)
                    .ok_or_else(|| "empty logits".to_owned())?;
                let mut total_n = 0.0_f64;
                let mut terms = Vec::with_capacity(counts.len() + 1);
                let mut outside = false;
                for (c_expr, l_expr) in counts.iter().zip(logits) {
                    let yv = c_expr.as_const().ok_or_else(|| {
                        "multinomial_logit counts must be constant integers".to_owned()
                    })?;
                    if !yv.is_finite() || (yv - yv.round()).abs() > 1e-9 {
                        return Err(format!("multinomial_logit count {yv} must be an integer"));
                    }
                    if yv < 0.0 {
                        outside = true;
                        break;
                    }
                    total_n += yv;
                    let c_lg = Expr::c(-lgamma(yv + 1.0));
                    if yv > 0.0 {
                        terms.push(Expr::c(yv) * (l_expr.clone() - lse.clone()) + c_lg);
                    } else {
                        terms.push(c_lg);
                    }
                }
                let lp = if outside {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    terms.push(Expr::c(lgamma(total_n + 1.0)));
                    sum_exprs(terms)
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::DirichletMultinomial => {
                let alpha = &args_t[0].data;
                let counts = &val_t.data;
                if counts.len() != alpha.len() || counts.is_empty() {
                    return Err(format!(
                        "dirichlet_multinomial count len {} != alpha len {}",
                        counts.len(),
                        alpha.len()
                    ));
                }
                let mut total_n = 0.0_f64;
                let mut terms = Vec::with_capacity(counts.len() + 2);
                let mut outside = false;
                for (c_expr, a_expr) in counts.iter().zip(alpha) {
                    let yv = c_expr.as_const().ok_or_else(|| {
                        "dirichlet_multinomial counts must be constant integers".to_owned()
                    })?;
                    if !yv.is_finite() || (yv - yv.round()).abs() > 1e-9 {
                        return Err(format!(
                            "dirichlet_multinomial count {yv} must be an integer"
                        ));
                    }
                    if yv < 0.0 {
                        outside = true;
                        break;
                    }
                    total_n += yv;
                    terms.push(
                        (Expr::c(yv) + a_expr.clone()).apply(UnOp::Lgamma)
                            - Expr::c(lgamma(yv + 1.0))
                            - a_expr.clone().apply(UnOp::Lgamma),
                    );
                }
                let lp = if outside {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    let sum_a = sum_exprs(alpha.clone());
                    terms.push(
                        Expr::c(lgamma(total_n + 1.0)) + sum_a.clone().apply(UnOp::Lgamma)
                            - (Expr::c(total_n) + sum_a).apply(UnOp::Lgamma),
                    );
                    let mut witnesses = WitnessAccum::default();
                    for a in alpha {
                        witnesses.push(self.witness_pos_finite(a)?);
                    }
                    witnesses.apply(sum_exprs(terms))
                };
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedSratio | DistFamily::OrderedCratio => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t.as_scalar()?.as_const().ok_or_else(|| {
                    format!("{} outcome must be constant integer", family.as_str())
                })?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "{} outcome {k_val} must be non-negative integer",
                        family.as_str()
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                if k > n_cuts {
                    return Err(format!("{} outcome {k} > n_cuts {n_cuts}", family.as_str()));
                }
                let mut terms = Vec::with_capacity(k + 1);
                for cj in cuts.iter().take(k) {
                    terms.push(-(cj.clone() - eta.clone()).softplus());
                }
                if k < n_cuts {
                    terms.push(-(eta - cuts[k].clone()).softplus());
                }
                let lp = sum_exprs(terms);
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            DistFamily::OrderedAcat => {
                let eta = args_t[0].as_scalar()?.clone();
                let cuts = &args_t[1].data;
                let k_val = val_t
                    .as_scalar()?
                    .as_const()
                    .ok_or_else(|| "ordered_acat outcome must be constant integer".to_owned())?;
                if k_val < 0.0 || (k_val - k_val.round()).abs() > 1e-9 {
                    return Err(format!(
                        "ordered_acat outcome {k_val} must be non-negative integer"
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = k_val.round() as usize;
                let n_cuts = cuts.len();
                if k > n_cuts {
                    return Err(format!("ordered_acat outcome {k} > n_cuts {n_cuts}"));
                }
                let mut unnorm = Vec::with_capacity(n_cuts + 1);
                unnorm.push(Expr::c(0.0));
                let mut acc = Expr::c(0.0);
                for cj in cuts {
                    acc = acc + (eta.clone() - cj.clone());
                    unnorm.push(acc.clone());
                }
                let lse = unnorm
                    .iter()
                    .cloned()
                    .reduce(Expr::log_add_exp)
                    .ok_or_else(|| "empty ordered_acat categories".to_owned())?;
                let lp = unnorm[k].clone() - lse;
                return self.emit_modified_scalar_lp(lp, modifier);
            }
            _ => {}
        }

        // Check if `value_expr` refers directly (or via plate/axis gather) to a `unit`
        // IntervalLogit(0, 1) variable for saturation-safe `Beta` / `Kumaraswamy` priors.
        let unit_u_tensor = if matches!(
            family,
            DistFamily::Beta | DistFamily::BetaProportion | DistFamily::Kumaraswamy
        ) {
            self.resolve_unit_u_tensor(value_expr)
        } else {
            None
        };

        // Elementwise scalar distributions with full broadcasting + exact support & truncation guards.
        let mut all = Vec::with_capacity(1 + args_t.len());
        all.push(val_t);
        all.extend(args_t);
        let (dims, shape) = broadcast_shape(&all)?;
        let total: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };

        for flat in 0..total {
            let x = index_broadcast(&all[0], &dims, &shape, flat)?;
            let mut a = Vec::with_capacity(all.len() - 1);
            for t in &all[1..] {
                a.push(index_broadcast(t, &dims, &shape, flat)?);
            }
            let unit_u = match &unit_u_tensor {
                Some(ut) => Some(index_broadcast(ut, &dims, &shape, flat)?),
                None => None,
            };
            let base_lp = if let Some(bounds) = modifier.and_then(DistModifier::cens_bounds) {
                self.scalar_cens_logp(family, &a, bounds)?
            } else if let Some(bounds) = modifier.and_then(DistModifier::trunc_bounds) {
                let raw = self.lower_scalar_dist_expr(family, x.clone(), &a, unit_u.clone())?;
                let norm = self.scalar_trunc_log_norm(family, &a, bounds)?;
                if norm.as_const().is_some_and(|v| !v.is_finite()) {
                    Expr::c(f64::NEG_INFINITY)
                } else {
                    let diff = if modifier.and_then(DistModifier::weight_expr).is_some() {
                        let norm_b = self.builder.bind(&norm)?;
                        self.cond_or(
                            BranchCmp::Le,
                            norm_b.clone(),
                            Expr::c(-f64::MAX),
                            Expr::c(f64::NEG_INFINITY),
                            raw - norm_b,
                        )?
                    } else {
                        raw - norm
                    };
                    let mut guarded =
                        self.apply_family_support_guards(family, &x, &a, unit_u.is_some(), diff)?;
                    let mut bound_witnesses = WitnessAccum::default();
                    if let Some(lo_e) = bounds.lo {
                        let lo = self.lower_expr(lo_e)?.as_scalar()?.clone();
                        bound_witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &x, &lo)?);
                    }
                    if let Some(hi_e) = bounds.hi {
                        let hi = self.lower_expr(hi_e)?.as_scalar()?.clone();
                        bound_witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, &x, &hi)?);
                    }
                    guarded = bound_witnesses.apply(guarded);
                    guarded
                }
            } else {
                let raw = self.lower_scalar_dist_expr(family, x.clone(), &a, unit_u.clone())?;
                self.apply_family_support_guards(family, &x, &a, unit_u.is_some(), raw)?
            };
            self.emit_modified_scalar_lp(base_lp, modifier)?;
        }
        Ok(())
    }

    pub(super) fn resolve_unit_u_tensor(&mut self, expr_id: ExprId) -> Option<SymTensor> {
        let kind = self.density.exprs.get(expr_id)?.kind.clone();
        match kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => self.unit_u_tensors.get(&vid).cloned(),
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let src_u = self.resolve_unit_u_tensor(source)?;
                let idx_t = self.lower_expr(index).ok()?;
                gather_tensor(&src_u, dim, axis, &idx_t).ok()
            }
            _ => None,
        }
    }

    /// Evaluates `valid` ONLY when `!(lhs <cmp> rhs)`; returns `fallback` when `lhs <cmp> rhs`.
    pub(super) fn cond_or(
        &mut self,
        cmp: BranchCmp,
        lhs: Expr,
        rhs: Expr,
        when_true: Expr,
        when_false: Expr,
    ) -> Result<Expr, String> {
        if let (Some(a), Some(b)) = (lhs.as_const(), rhs.as_const()) {
            #[allow(clippy::float_cmp)]
            let cond = match cmp {
                BranchCmp::Lt => a < b,
                BranchCmp::Le => a <= b,
                BranchCmp::Gt => a > b,
                BranchCmp::Ge => a >= b,
                BranchCmp::Eq => a == b,
                BranchCmp::Ne => a != b,
            };
            return Ok(if cond { when_true } else { when_false });
        }
        let t_arr = [when_true];
        let f_arr = [when_false];
        let (captured, remapped) = capture_expr_slots(&[&t_arr, &f_arr]);
        let out = self
            .builder
            .cond_branch(cmp, lhs, rhs, &captured, &remapped[0], &remapped[1])?;
        Ok(out.into_iter().next().unwrap())
    }

    /// Evaluates `valid` ONLY when `!(lhs <cmp> rhs)`; returns `-inf` (`OutsideSupport`)
    /// without executing `valid` when `lhs <cmp> rhs` holds.
    pub(super) fn guard_outside_neg_inf(
        &mut self,
        cmp: BranchCmp,
        lhs: Expr,
        rhs: Expr,
        valid: Expr,
    ) -> Result<Expr, String> {
        self.cond_or(cmp, lhs, rhs, Expr::c(f64::NEG_INFINITY), valid)
    }

    /// Branchless witness enforcing `x > 0.0 && x.is_finite()`.
    ///
    /// Constant (`Stage::Data` / `Static`) inputs are verified once at bind/lower time with
    /// zero runtime ops; dynamic inputs emit `UnOp::AssertPosFinite` (hash-consed / CSE'd
    /// when shared across a plate and SIMD-batched when varying, never creating a `CondBranch`).
    /// On violation, `AssertPosFinite` produces an internal `NaN` without short-circuiting
    /// straight-line ops; `CompiledDensity` rejects non-finite objectives before reverse AD/HVP.
    pub(super) fn witness_pos_finite(&mut self, x: &Expr) -> Result<SupportWitness, String> {
        if let Some(c) = x.as_const() {
            return Ok(if c > 0.0 && c.is_finite() {
                SupportWitness::Valid
            } else {
                SupportWitness::OutsideSupport
            });
        }
        if self.enable_check_elision {
            let bound_x = self.builder.bind(x)?;
            if let Expr::Slot(sid) = bound_x {
                if self.asserted_pos_finite.contains(&sid) {
                    return Ok(SupportWitness::Valid);
                }
                if self.unconditional_factor {
                    let w = self.builder.bind(&bound_x.apply(UnOp::AssertPosFinite))?;
                    self.builder.add_log_density(&w)?;
                    self.asserted_pos_finite.insert(sid);
                    return Ok(SupportWitness::Valid);
                }
            }
            let w = self.builder.bind(&bound_x.apply(UnOp::AssertPosFinite))?;
            return Ok(SupportWitness::Runtime(w));
        }
        let w = self.builder.bind(&x.clone().apply(UnOp::AssertPosFinite))?;
        Ok(SupportWitness::Runtime(w))
    }

    /// Branchless open unit-interval witness enforcing `0.0 < x < 1.0` (both finite).
    ///
    /// Because `x > 0.0` is enforced alongside `1.0 - x > 0.0`, `1.0 - x` cannot overflow to
    /// `+inf` on any valid input, keeping `Beta`/`Bernoulli`/`Binomial`/`AsymLaplace`/`Wiener`
    /// completely branchless.
    pub(super) fn push_unit_open_witnesses(
        &mut self,
        x: &Expr,
        witnesses: &mut WitnessAccum,
    ) -> Result<(), String> {
        witnesses.push(self.witness_pos_finite(x)?);
        let one_minus_x = Expr::c(1.0) - x.clone();
        witnesses.push(self.witness_pos_finite(&one_minus_x)?);
        Ok(())
    }

    /// Witness enforcing `lhs > rhs` with both operands finite, without false overflow rejection
    /// when `lhs - rhs = +inf` (e.g. finite dynamic bounds `lhs = 1e308, rhs = -1e308`).
    ///
    /// Specializes comparisons against `0.0` to branchless `UnOp::AssertPosFinite`, and lowers
    /// general dynamic pairs to a flat 0-capture standalone comparison (`Le -> -inf`, else `0.0`)
    /// paired with branchless `assert_finite_expr` checks on any dynamic operand so `(+inf,
    /// finite)`, `(finite, -inf)`, `(+inf, -inf)`, and `NaN` all fail closed identically to
    /// `RefInterpreter`.
    pub(super) fn witness_gt(&mut self, lhs: &Expr, rhs: &Expr) -> Result<SupportWitness, String> {
        if let (Some(a), Some(b)) = (lhs.as_const(), rhs.as_const()) {
            return Ok(if a.is_finite() && b.is_finite() && a > b {
                SupportWitness::Valid
            } else {
                SupportWitness::OutsideSupport
            });
        }
        if lhs.as_const().is_some_and(|a| !a.is_finite())
            || rhs.as_const().is_some_and(|b| !b.is_finite())
        {
            return Ok(SupportWitness::OutsideSupport);
        }
        if rhs.as_const() == Some(0.0) {
            return self.witness_pos_finite(lhs);
        }
        if lhs.as_const() == Some(0.0) {
            return self.witness_pos_finite(&(-rhs.clone()));
        }
        let lb = self.builder.bind(lhs)?;
        let rb = self.builder.bind(rhs)?;
        let out = self.builder.cond_branch(
            BranchCmp::Le,
            lb.clone(),
            rb.clone(),
            &[],
            &[Expr::c(f64::NEG_INFINITY)],
            &[Expr::c(0.0)],
        )?;
        let mut witness = out.into_iter().next().unwrap();
        if lb.as_const().is_none() {
            let fin_l = self.builder.bind(&assert_finite_expr(lb))?;
            witness = witness + fin_l;
        }
        if rb.as_const().is_none() {
            let fin_r = self.builder.bind(&assert_finite_expr(rb))?;
            witness = witness + fin_r;
        }
        Ok(SupportWitness::Runtime(witness))
    }

    /// Support witness rejecting points where `lhs <cmp> rhs` holds (or either operand is
    /// non-finite), without wrapping the factor body inside a `CondBranch`.
    ///
    /// - Constant (`Stage::Data` / `Static`) comparisons are checked once at bind/lower time.
    /// - Strict zero-bound guards (`x <= 0` / `x >= 0` against `0.0`) lower to branchless
    ///   `UnOp::AssertPosFinite`.
    /// - Other dynamic comparisons emit a 0-capture standalone `CondBranch` (`-inf` vs `0.0`)
    ///   whose bound operands allow automatic CSE across invariant plates and single-batch
    ///   `CondBranchBatch` fusion across varying plates.
    pub(super) fn witness_outside_cmp(
        &mut self,
        cmp: BranchCmp,
        lhs: &Expr,
        rhs: &Expr,
    ) -> Result<SupportWitness, String> {
        if let (Some(a), Some(b)) = (lhs.as_const(), rhs.as_const()) {
            let outside = !a.is_finite() || !b.is_finite() || eval_const_cmp(cmp, a, b);
            return Ok(if outside {
                SupportWitness::OutsideSupport
            } else {
                SupportWitness::Valid
            });
        }
        match cmp {
            BranchCmp::Le => self.witness_gt(lhs, rhs),
            BranchCmp::Ge => self.witness_gt(rhs, lhs),
            BranchCmp::Lt | BranchCmp::Gt | BranchCmp::Eq | BranchCmp::Ne => {
                let lb = self.builder.bind(lhs)?;
                let rb = self.builder.bind(rhs)?;
                let out = self.builder.cond_branch(
                    cmp,
                    lb,
                    rb,
                    &[],
                    &[Expr::c(f64::NEG_INFINITY)],
                    &[Expr::c(0.0)],
                )?;
                Ok(SupportWitness::Runtime(out.into_iter().next().unwrap()))
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn collect_family_param_witnesses(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        witnesses: &mut WitnessAccum,
    ) -> Result<(), String> {
        match family {
            DistFamily::Normal
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::LogNormal
            | DistFamily::NegBinomial2Log
            | DistFamily::SkewNormal
            | DistFamily::ShiftedLogNormal
            | DistFamily::GenExtremeValue
            | DistFamily::Logistic
            | DistFamily::Gumbel => {
                witnesses.push(self.witness_pos_finite(&args[1])?);
            }
            DistFamily::BetaProportion
            | DistFamily::ZeroInflatedPoisson
            | DistFamily::HurdlePoisson => {
                self.push_unit_open_witnesses(&args[0], witnesses)?;
                witnesses.push(self.witness_pos_finite(&args[1])?);
            }
            DistFamily::ZeroInflatedNegBinomial | DistFamily::HurdleNegBinomial => {
                self.push_unit_open_witnesses(&args[0], witnesses)?;
                witnesses.push(self.witness_pos_finite(&args[1])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::ExGaussian => {
                witnesses.push(self.witness_pos_finite(&args[1])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::AsymLaplace => {
                witnesses.push(self.witness_pos_finite(&args[1])?);
                self.push_unit_open_witnesses(&args[2], witnesses)?;
            }
            DistFamily::VonMises => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[1], &Expr::c(0.0))?);
            }
            DistFamily::BetaBinomialLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::Wiener => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
                witnesses.push(self.witness_pos_finite(&args[1])?);
                self.push_unit_open_witnesses(&args[2], witnesses)?;
            }
            DistFamily::HalfNormal
            | DistFamily::HalfCauchy
            | DistFamily::Exponential
            | DistFamily::Poisson => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
            }
            DistFamily::Bernoulli => {
                self.push_unit_open_witnesses(&args[0], witnesses)?;
            }
            DistFamily::Binomial => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
                self.push_unit_open_witnesses(&args[1], witnesses)?;
            }
            DistFamily::BinomialLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
            }
            DistFamily::BetaBinomial => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[0], &Expr::c(0.0))?);
                witnesses.push(self.witness_pos_finite(&args[1])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::StudentT => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
                witnesses.push(self.witness_pos_finite(&args[2])?);
            }
            DistFamily::HalfStudentT
            | DistFamily::Beta
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::Weibull
            | DistFamily::ScaledInvChiSquare
            | DistFamily::NegBinomial2
            | DistFamily::BetaPrime
            | DistFamily::Kumaraswamy
            | DistFamily::Frechet
            | DistFamily::Gompertz
            | DistFamily::InvGaussian
            | DistFamily::Pareto => {
                witnesses.push(self.witness_pos_finite(&args[0])?);
                witnesses.push(self.witness_pos_finite(&args[1])?);
            }
            DistFamily::Uniform => {
                witnesses.push(self.witness_gt(&args[1], &args[0])?);
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn apply_family_param_guards(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        lp: Expr,
    ) -> Result<Expr, String> {
        let mut witnesses = WitnessAccum::default();
        self.collect_family_param_witnesses(family, args, &mut witnesses)?;
        Ok(witnesses.apply(lp))
    }

    pub(super) fn apply_family_support_guards(
        &mut self,
        family: DistFamily,
        x: &Expr,
        args: &[Expr],
        has_unit_u: bool,
        lp: Expr,
    ) -> Result<Expr, String> {
        let mut witnesses = WitnessAccum::default();
        self.collect_family_param_witnesses(family, args, &mut witnesses)?;

        // Guard value `x` against family support so out-of-support observations or
        // wider-support parameters always evaluate to `-inf` (`OutsideSupport`).
        match family {
            DistFamily::HalfNormal
            | DistFamily::HalfCauchy
            | DistFamily::HalfStudentT
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::ScaledInvChiSquare
            | DistFamily::BetaPrime
            | DistFamily::Frechet
            | DistFamily::Gompertz
            | DistFamily::InvGaussian => {
                witnesses.push(self.witness_pos_finite(x)?);
            }
            DistFamily::Beta | DistFamily::BetaProportion | DistFamily::Kumaraswamy
                if !has_unit_u =>
            {
                self.push_unit_open_witnesses(x, &mut witnesses)?;
            }
            DistFamily::Uniform => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &args[0])?);
                witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &args[1])?);
            }
            DistFamily::ShiftedLogNormal => {
                witnesses.push(self.witness_gt(x, &args[2])?);
            }
            DistFamily::Wiener => {
                witnesses.push(self.witness_gt(x, &args[1])?);
            }
            DistFamily::Pareto => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &args[0])?);
            }
            DistFamily::Bernoulli | DistFamily::BernoulliLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
                witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &Expr::c(1.0))?);
            }
            DistFamily::Binomial
            | DistFamily::BinomialLogit
            | DistFamily::BetaBinomial
            | DistFamily::BetaBinomialLogit => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
                witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &args[0])?);
            }
            DistFamily::Poisson
            | DistFamily::PoissonLog
            | DistFamily::NegBinomial2
            | DistFamily::NegBinomial2Log => {
                witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
            }
            DistFamily::ZeroInflatedPoisson
            | DistFamily::ZeroInflatedNegBinomial
            | DistFamily::HurdlePoisson
            | DistFamily::HurdleNegBinomial => {
                if let Some(yv) = x.as_const() {
                    if !(yv.is_finite() && yv >= 0.0 && yv.fract() == 0.0) {
                        witnesses.push(SupportWitness::OutsideSupport);
                    }
                } else {
                    witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, x, &Expr::c(0.0))?);
                    let fl = self.builder.floor(x.clone())?;
                    witnesses.push(self.witness_outside_cmp(BranchCmp::Gt, x, &fl)?);
                }
            }
            _ => {}
        }
        Ok(witnesses.apply(lp))
    }
}
