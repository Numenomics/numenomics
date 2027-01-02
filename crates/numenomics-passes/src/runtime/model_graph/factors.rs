use super::helpers::{
    broadcast_shape, decompose_affine_expr, expr_uses_any_plate, fg_bin, fg_un, index_broadcast,
    positive_support_half_norm_expr, positive_support_witness_expr, residual_terms_equal,
    row_major_strides, sum_pure_exprs,
};
use super::{FgLowerCtx, FgVal, modifier_exprs};
use crate::lower_density::lower_post_constrained;
use numenomics_ir::graph::{
    CompiledOpaqueSpec, CompiledSubDensity, Expr, FactorKind as IrFactorKind, LinearGaussianSpec,
    NoiseKind, OffsetKind, UnOp,
};
use numenomics_model::{DimId, DistFamily, DistModifier, ExprId, Factor, FactorId, FactorKind};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;
use std::sync::Arc;

impl FgLowerCtx<'_> {
    pub(super) fn lower_factor(&mut self, f: &Factor) -> Result<(), String> {
        let mut plate_lens = Vec::with_capacity(f.plates.len());
        for &p in &f.plates {
            plate_lens.push(self.dim_sizes[&p]);
        }
        if plate_lens.contains(&0) {
            return Ok(());
        }
        // Recognize plated or vectorized constant-design Gaussian regressions
        // (`observe Y[i] ~ normal(mu[i], sigma)` with shared `sigma` and affine `mu[i]`)
        // and emit a single hoistable `FactorKind::LinearGaussian` instead of `N` scalar
        // `Normal` factors.
        if f.modifier.is_none()
            && let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            && args.len() == 2
        {
            if self.try_lower_linear_gaussian_factor(
                *value,
                args[0],
                args[1],
                &f.plates,
                &plate_lens,
            )? {
                return Ok(());
            }
            if self.try_lower_plated_varying_scale_normal_factor(
                *value,
                args[0],
                args[1],
                &f.plates,
                &plate_lens,
            )? {
                return Ok(());
            }
        }
        let total: usize = if plate_lens.is_empty() {
            1
        } else {
            plate_lens.iter().product()
        };
        let strides = row_major_strides(&plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = f
            .plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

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
                } => self.lower_dist_factor(f.id, *family, *value, args, f.modifier.as_ref())?,
                FactorKind::Potential { expr, .. } => {
                    self.lower_potential_expr(*expr)?;
                }
                FactorKind::LogQuad { .. } | FactorKind::Table { .. } => {
                    return Err("unsupported surviving LogQuad/Table factor".into());
                }
            }
        }

        for (p, prev) in saved {
            if let Some(v) = prev {
                self.plate_indices.insert(p, v);
            } else {
                self.plate_indices.remove(&p);
            }
        }
        Ok(())
    }

    /// Coalesces a plated varying-scale `Normal(y_const, mu_const, sig[t])` factor whose
    /// per-step scale `sig[t]` is a deep shared DAG (e.g. `scan_all` stochastic volatility
    /// `observe y[t] ~ normal(0, exp(0.5 * h[t]))`) into one `FactorKind::Expression` so the
    /// shared recurrence DAG is serialized once (`O(T)` tape nodes) instead of once per step
    /// (`O(T^2)` tape nodes).
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_lower_plated_varying_scale_normal_factor(
        &mut self,
        value_expr: ExprId,
        mu_expr: ExprId,
        sig_expr: ExprId,
        plates: &[DimId],
        plate_lens: &[usize],
    ) -> Result<bool, String> {
        let total_outer: usize = plate_lens.iter().product();
        if plates.is_empty()
            || total_outer < 16
            || !expr_uses_any_plate(self.density, sig_expr, plates)
        {
            return Ok(false);
        }
        let strides = row_major_strides(plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();
        let restore_plates = |ctx: &mut Self, saved: Vec<(DimId, Option<usize>)>| {
            for (p, prev) in saved {
                if let Some(v) = prev {
                    ctx.plate_indices.insert(p, v);
                } else {
                    ctx.plate_indices.remove(&p);
                }
            }
        };

        // Probe the last plate iteration first: only coalesce when `sig` is actually a deep
        // shared DAG (depth > 16) and `value` / `mu` are finite constants.
        for (ax, &p) in plates.iter().enumerate() {
            self.plate_indices.insert(p, plate_lens[ax] - 1);
        }
        let probe_deep = match (
            self.lower_expr(value_expr),
            self.lower_expr(mu_expr),
            self.lower_expr(sig_expr),
        ) {
            (Ok(vt), Ok(mt), Ok(st))
                if vt.is_scalar()
                    && mt.is_scalar()
                    && st.is_scalar()
                    && vt.data[0].as_const().is_some_and(f64::is_finite)
                    && mt.data[0].as_const().is_some_and(f64::is_finite) =>
            {
                matches!(&st.data[0], FgVal::Pure(se) if {
                    let (sz, deep) = se.bounded_size_and_depth(128, 16);
                    sz > 64 || deep
                })
            }
            _ => false,
        };
        if !probe_deep {
            restore_plates(self, saved);
            return Ok(false);
        }

        let mut terms: Vec<Expr> = Vec::with_capacity(total_outer);
        for flat in 0..total_outer {
            for (ax, &p) in plates.iter().enumerate() {
                let idx = (flat / strides[ax]) % plate_lens[ax];
                self.plate_indices.insert(p, idx);
            }
            let (Ok(vt), Ok(mt), Ok(st)) = (
                self.lower_expr(value_expr),
                self.lower_expr(mu_expr),
                self.lower_expr(sig_expr),
            ) else {
                restore_plates(self, saved);
                return Ok(false);
            };
            if !vt.is_scalar() || !mt.is_scalar() || !st.is_scalar() {
                restore_plates(self, saved);
                return Ok(false);
            }
            let (Some(xv), Some(mv), FgVal::Pure(sig)) = (
                vt.data[0].as_const().filter(|v| v.is_finite()),
                mt.data[0].as_const().filter(|v| v.is_finite()),
                &st.data[0],
            ) else {
                restore_plates(self, saved);
                return Ok(false);
            };
            let diff = xv - mv;
            if !diff.is_finite() {
                restore_plates(self, saved);
                return Ok(false);
            }
            // Compute standardized residual `z = (y - mu) / sigma` BEFORE squaring so extreme
            // matched scales (`y = sigma = 1e-200` or `1e200`) neither underflow nor overflow
            // `diff^2`. Emit `(-0.5 * z) * z` rather than `UnOp::Square` so structural extraction
            // passes (`extract_funnel_edges`, `extract_woodbury_blocks`) skip this constant-outcome
            // varying-scale term in `O(1)` without re-simplifying deep scan DAGs.
            let quad = if diff == 0.0 {
                Expr::c(0.0)
            } else {
                let z = Expr::c(diff) / sig.clone();
                (Expr::c(-0.5) * z.clone()) * z
            };
            let log_sig = if let Expr::Un(UnOp::Exp, inner) = sig {
                (**inner).clone()
            } else {
                sig.clone().ln()
            };
            let term = Expr::c(-numenomics_core::special::HALF_LN_2PI) - log_sig
                + quad
                + sig.clone().apply(UnOp::AssertPosFinite);
            terms.push(term);
        }
        restore_plates(self, saved);

        let sum = sum_pure_exprs(terms);
        let label = self.next_label("normal_scan_expr");
        self.fg
            .add_factor(label, IrFactorKind::Expression, std::slice::from_ref(&sum))
            .map_err(|e| format!("add coalesced Normal scan expression factor: {e}"))?;
        Ok(true)
    }

    /// Recognizes a plated or vectorized `Normal(y | mu, sigma)` factor whose observations
    /// `y` are finite constants, whose `sigma` is a single shared pure expression, and whose
    /// mean `mu` is affine in unconstrained continuous slots (plus an optional row-invariant
    /// scalar offset), emitting one hoistable [`IrFactorKind::LinearGaussian`] factor.
    ///
    /// Returns `Ok(true)` if emitted, `Ok(false)` to fall back losslessly to scalar `Normal`s.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_lower_linear_gaussian_factor(
        &mut self,
        value_expr: ExprId,
        mu_expr: ExprId,
        sig_expr: ExprId,
        plates: &[DimId],
        plate_lens: &[usize],
    ) -> Result<bool, String> {
        const MAX_LINEAR_GAUSSIAN_DESIGN_ELEMS: usize = 8_000_000;

        if !plates.is_empty() && expr_uses_any_plate(self.density, sig_expr, plates) {
            return Ok(false);
        }
        let sig_t = self.lower_expr(sig_expr)?;
        if !sig_t.is_scalar() {
            return Ok(false);
        }
        let FgVal::Pure(sig_e) = sig_t.data[0].clone() else {
            return Ok(false);
        };

        let total_outer: usize = if plate_lens.is_empty() {
            1
        } else {
            plate_lens.iter().product()
        };
        let strides = row_major_strides(plate_lens);
        let saved: Vec<(DimId, Option<usize>)> = plates
            .iter()
            .map(|&p| (p, self.plate_indices.get(&p).copied()))
            .collect();

        let restore_plates = |ctx: &mut Self, saved: Vec<(DimId, Option<usize>)>| {
            for (p, prev) in saved {
                if let Some(v) = prev {
                    ctx.plate_indices.insert(p, v);
                } else {
                    ctx.plate_indices.remove(&p);
                }
            }
        };

        let mut ys: Vec<f64> = Vec::with_capacity(total_outer);
        let mut row_terms: Vec<Vec<(usize, f64)>> = Vec::with_capacity(total_outer);
        let mut all_slots: BTreeSet<usize> = BTreeSet::new();
        let mut expected_residual: Option<Vec<(f64, Expr)>> = None;
        let mut scratch_slots: Vec<(usize, f64)> = Vec::new();
        let mut scratch_residual: Vec<(f64, Expr)> = Vec::new();

        for flat in 0..total_outer {
            for (ax, &p) in plates.iter().enumerate() {
                let idx = (flat / strides[ax]) % plate_lens[ax];
                self.plate_indices.insert(p, idx);
            }
            let val_t = self.lower_expr(value_expr)?;
            if val_t
                .data
                .iter()
                .any(|v| !v.as_const().is_some_and(f64::is_finite))
            {
                restore_plates(self, saved);
                return Ok(false);
            }
            let mu_t = self.lower_expr(mu_expr)?;
            let pair = [val_t, mu_t];
            let (dims, shape) = broadcast_shape(&pair)?;
            let total_inner: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            if total_outer == 1 && total_inner < 2 {
                restore_plates(self, saved);
                return Ok(false);
            }
            for inner_flat in 0..total_inner {
                let y_val = index_broadcast(&pair[0], &dims, &shape, inner_flat)?;
                let Some(yv) = y_val.as_const().filter(|v| v.is_finite()) else {
                    restore_plates(self, saved);
                    return Ok(false);
                };
                let mu_val = index_broadcast(&pair[1], &dims, &shape, inner_flat)?;
                let FgVal::Pure(mu_e) = mu_val else {
                    restore_plates(self, saved);
                    return Ok(false);
                };
                let mut const_acc = 0.0_f64;
                scratch_slots.clear();
                scratch_residual.clear();
                if !decompose_affine_expr(
                    &mu_e,
                    1.0,
                    &mut const_acc,
                    &mut scratch_slots,
                    &mut scratch_residual,
                    512,
                ) || !const_acc.is_finite()
                {
                    restore_plates(self, saved);
                    return Ok(false);
                }
                let adj_y = yv - const_acc;
                if !adj_y.is_finite() {
                    restore_plates(self, saved);
                    return Ok(false);
                }
                // Coalesce duplicate slots in this row.
                scratch_slots.sort_unstable_by_key(|&(s, _)| s);
                let mut coalesced: Vec<(usize, f64)> = Vec::with_capacity(scratch_slots.len());
                for &(s, c) in &scratch_slots {
                    if let Some(last) = coalesced.last_mut()
                        && last.0 == s
                    {
                        last.1 += c;
                    } else {
                        coalesced.push((s, c));
                    }
                }
                coalesced.retain(|&(_, c)| c != 0.0);
                if coalesced.iter().any(|&(_, c)| !c.is_finite()) {
                    restore_plates(self, saved);
                    return Ok(false);
                }
                match &expected_residual {
                    None => expected_residual = Some(scratch_residual.clone()),
                    Some(exp_res) => {
                        if !residual_terms_equal(exp_res, &scratch_residual) {
                            restore_plates(self, saved);
                            return Ok(false);
                        }
                    }
                }
                for &(s, _) in &coalesced {
                    all_slots.insert(s);
                }
                ys.push(adj_y);
                row_terms.push(coalesced);
            }
        }
        restore_plates(self, saved);

        let n = ys.len();
        if n < 2 || all_slots.is_empty() {
            return Ok(false);
        }

        // Promote any non-Gaussian scalar intercept slot (coefficient == 1.0 in every row,
        // e.g. `Intercept ~ student_t(...)` in `pdb_diamonds`) into `OffsetKind::Scalar`
        // provided at least one regression column remains, so both Stage-0/Schur and
        // Woodbury blocks see only the Gaussian regression design columns.
        let mut unit_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for terms in &row_terms {
            for &(s, c) in terms {
                if c.to_bits() == 1.0_f64.to_bits() {
                    *unit_counts.entry(s).or_insert(0) += 1;
                }
            }
        }
        let mut offset_slots: Vec<usize> = all_slots
            .iter()
            .copied()
            .filter(|s| {
                self.non_normal_slots.contains(s) && unit_counts.get(s).copied().unwrap_or(0) == n
            })
            .collect();
        if offset_slots.len() >= all_slots.len() {
            offset_slots.clear();
        }
        let offset_slot_set: BTreeSet<usize> = offset_slots.iter().copied().collect();
        let col_slots: Vec<usize> = all_slots
            .into_iter()
            .filter(|s| !offset_slot_set.contains(s))
            .collect();
        let p = col_slots.len();
        if p == 0 {
            return Ok(false);
        }
        let Some(design_elems) = n.checked_mul(p) else {
            return Ok(false);
        };
        if design_elems > MAX_LINEAR_GAUSSIAN_DESIGN_ELEMS {
            return Ok(false);
        }

        let slot_to_col: BTreeMap<usize, usize> =
            col_slots.iter().enumerate().map(|(j, &s)| (s, j)).collect();
        // Sparsity guard: avoid densifying sparse crossed-effects or group-indexed indicator
        // designs (e.g. `200 x 100` with 2 nonzeros/row) into dense `LinearGaussian` matrices,
        // which would obscure diagonal/block-arrowhead Schur structure and slow compilation.
        let mut nnz = 0usize;
        let mut max_row_nnz = 0usize;
        for terms in &row_terms {
            let row_nnz = terms
                .iter()
                .filter(|&&(s, _)| slot_to_col.contains_key(&s))
                .count();
            nnz += row_nnz;
            max_row_nnz = max_row_nnz.max(row_nnz);
        }
        if (p >= 2 && max_row_nnz <= 1) || nnz.saturating_mul(4) < design_elems {
            return Ok(false);
        }

        let mut design = vec![0.0_f64; design_elems];
        for (r, terms) in row_terms.iter().enumerate() {
            let row = &mut design[r * p..(r + 1) * p];
            for &(s, c) in terms {
                if let Some(&j) = slot_to_col.get(&s) {
                    row[j] += c;
                }
            }
        }

        let mut offset_expr_terms: Vec<Expr> = Vec::new();
        for s in offset_slots {
            offset_expr_terms.push(Expr::slot(s));
        }
        if let Some(res) = expected_residual {
            for (scale, e) in res {
                if scale.to_bits() == 1.0_f64.to_bits() {
                    offset_expr_terms.push(e);
                } else if scale.to_bits() == (-1.0_f64).to_bits() {
                    offset_expr_terms.push(-e);
                } else if scale != 0.0 {
                    offset_expr_terms.push(Expr::c(scale) * e);
                }
            }
        }

        let mut args: Vec<Expr> = col_slots.into_iter().map(Expr::slot).collect();
        let offset = if offset_expr_terms.is_empty() {
            OffsetKind::None
        } else {
            args.push(sum_pure_exprs(offset_expr_terms));
            OffsetKind::Scalar
        };
        args.push(sig_e);

        let spec = LinearGaussianSpec {
            y: ys,
            design,
            n,
            p,
            offset,
            noise: NoiseKind::SharedSigma,
            hoisted: None,
        };
        let label = self.next_label("linear_gaussian");
        self.fg
            .add_factor(label, IrFactorKind::LinearGaussian(Box::new(spec)), &args)
            .map_err(|e| format!("add LinearGaussian factor: {e}"))?;
        Ok(true)
    }
}

impl FgLowerCtx<'_> {
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_dist_factor(
        &mut self,
        factor_id: FactorId,
        family: DistFamily,
        value_expr: ExprId,
        arg_exprs: &[ExprId],
        modifier: Option<&DistModifier>,
    ) -> Result<(), String> {
        if let Some(is_missing) = modifier.and_then(DistModifier::missing_indicator) {
            let m = self.lower_expr(is_missing)?;
            if m.is_scalar()
                && let Some(mv) = m.data[0].as_const()
                && mv != 0.0
            {
                return Ok(());
            }
        }
        let val_t = self.lower_expr(value_expr)?;
        let mut args_t = Vec::with_capacity(arg_exprs.len());
        for &a in arg_exprs {
            args_t.push(self.lower_expr(a)?);
        }

        if modifier.is_some() {
            let mut deps = BTreeSet::new();
            for v in &val_t.data {
                v.collect_slots(&mut deps);
            }
            for t in &args_t {
                for v in &t.data {
                    v.collect_slots(&mut deps);
                }
            }
            if let Some(m) = modifier {
                for e in modifier_exprs(m) {
                    self.collect_expr_deps_or_all(e, &mut deps);
                }
            }
            return self.emit_opaque_deps(family.as_str(), &deps);
        }

        match family {
            DistFamily::Normal if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let label = self.next_label("normal");
                            self.fg
                                .add_factor(label, IrFactorKind::Normal, &[xe, me, se])
                                .map_err(|e| format!("add Normal factor: {e}"))?;
                        }
                        (x, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("normal", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::BernoulliLogit if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let eta = index_broadcast(&all[1], &dims, &shape, flat)?;
                    if let (Some(yv), FgVal::Pure(ee)) = (y.as_const(), &eta) {
                        let yi = (yv - 1.0).abs() == 0.0;
                        let label = self.next_label("bern_logit");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::BernoulliLogit { y: yi },
                                std::slice::from_ref(ee),
                            )
                            .map_err(|e| format!("add BernoulliLogit factor: {e}"))?;
                    } else {
                        let lp = fg_bin(
                            fg_bin(y, eta.clone(), |a, b| a * b),
                            fg_un(eta, Expr::softplus),
                            |a, b| a - b,
                        );
                        self.emit_expr_factor("bern_logit", &lp)?;
                    }
                }
                Ok(())
            }
            DistFamily::HalfNormal if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let lp = fg_bin(x, sig, |xe, se| {
                        let z = xe / se.clone();
                        Expr::c(LN_2 - numenomics_core::special::HALF_LN_2PI)
                            - se.ln()
                            - Expr::c(0.5) * z.square()
                    });
                    self.emit_expr_factor("half_normal", &lp)?;
                }
                Ok(())
            }
            DistFamily::Exponential if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let rate = index_broadcast(&all[1], &dims, &shape, flat)?;
                    match (x, rate) {
                        (FgVal::Pure(xe), FgVal::Pure(re)) => {
                            let label = self.next_label("exp");
                            self.fg
                                .add_factor(label, IrFactorKind::Exponential, &[xe, re])
                                .map_err(|e| format!("add Exponential factor: {e}"))?;
                        }
                        (x, rate) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            rate.collect_slots(&mut deps);
                            self.emit_opaque_deps("exponential", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::Cauchy if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let label = self.next_label("cauchy");
                            self.fg
                                .add_factor(label, IrFactorKind::Cauchy, &[xe, me, se])
                                .map_err(|e| format!("add Cauchy factor: {e}"))?;
                        }
                        (x, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("cauchy", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::StudentT if args_t.len() == 3 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let nu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[2], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[3], &dims, &shape, flat)?;
                    match (x, nu, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(ne), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let label = self.next_label("student_t");
                            self.fg
                                .add_factor(label, IrFactorKind::StudentT, &[xe, ne, me, se])
                                .map_err(|e| format!("add StudentT factor: {e}"))?;
                        }
                        (x, nu, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            nu.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("student_t", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::HalfStudentT if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let nu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, nu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(ne), FgVal::Pure(se)) => {
                            let guard = positive_support_half_norm_expr(&xe);
                            let label = self.next_label("half_student_t");
                            self.fg
                                .add_factor(
                                    label,
                                    IrFactorKind::StudentT,
                                    &[xe, ne, Expr::c(0.0), se],
                                )
                                .map_err(|e| format!("add HalfStudentT factor: {e}"))?;
                            self.emit_expr_factor("half_student_t_norm", &FgVal::Pure(guard))?;
                        }
                        (x, nu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            nu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("half_student_t", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::HalfCauchy if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[1], &dims, &shape, flat)?;
                    match (x, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(se)) => {
                            let guard = positive_support_half_norm_expr(&xe);
                            let label = self.next_label("half_cauchy");
                            self.fg
                                .add_factor(label, IrFactorKind::Cauchy, &[xe, Expr::c(0.0), se])
                                .map_err(|e| format!("add HalfCauchy factor: {e}"))?;
                            self.emit_expr_factor("half_cauchy_norm", &FgVal::Pure(guard))?;
                        }
                        (x, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("half_cauchy", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::Gamma if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let alpha = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let beta = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, alpha, beta) {
                        (FgVal::Pure(xe), FgVal::Pure(ae), FgVal::Pure(be)) => {
                            let witness = positive_support_witness_expr(&[&xe, &ae, &be]);
                            let label = self.next_label("gamma");
                            self.fg
                                .add_factor(label, IrFactorKind::Gamma, &[xe, ae, be])
                                .map_err(|e| format!("add Gamma factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("gamma_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, alpha, beta) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            alpha.collect_slots(&mut deps);
                            beta.collect_slots(&mut deps);
                            self.emit_opaque_deps("gamma", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::InvGamma if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let alpha = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let beta = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, alpha, beta) {
                        (FgVal::Pure(xe), FgVal::Pure(ae), FgVal::Pure(be)) => {
                            let witness = positive_support_witness_expr(&[&xe, &ae, &be]);
                            let label = self.next_label("inv_gamma");
                            self.fg
                                .add_factor(label, IrFactorKind::InvGamma, &[xe, ae, be])
                                .map_err(|e| format!("add InvGamma factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("inv_gamma_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, alpha, beta) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            alpha.collect_slots(&mut deps);
                            beta.collect_slots(&mut deps);
                            self.emit_opaque_deps("inv_gamma", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::Beta if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let a = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let b = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, a, b) {
                        (FgVal::Pure(xe), FgVal::Pure(ae), FgVal::Pure(be)) => {
                            let one_minus_x = Expr::c(1.0) - xe.clone();
                            let witness =
                                positive_support_witness_expr(&[&xe, &one_minus_x, &ae, &be]);
                            let label = self.next_label("beta");
                            self.fg
                                .add_factor(label, IrFactorKind::Beta, &[xe, ae, be])
                                .map_err(|e| format!("add Beta factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("beta_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, a, b) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            a.collect_slots(&mut deps);
                            b.collect_slots(&mut deps);
                            self.emit_opaque_deps("beta", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::LogNormal if args_t.len() == 2 => {
                let all = [val_t, args_t.remove(0), args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let x = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let mu = index_broadcast(&all[1], &dims, &shape, flat)?;
                    let sig = index_broadcast(&all[2], &dims, &shape, flat)?;
                    match (x, mu, sig) {
                        (FgVal::Pure(xe), FgVal::Pure(me), FgVal::Pure(se)) => {
                            let witness = positive_support_witness_expr(&[&xe, &se]);
                            let label = self.next_label("log_normal");
                            self.fg
                                .add_factor(label, IrFactorKind::LogNormal, &[xe, me, se])
                                .map_err(|e| format!("add LogNormal factor: {e}"))?;
                            if let Some(w) = witness {
                                self.emit_expr_factor("log_normal_support", &FgVal::Pure(w))?;
                            }
                        }
                        (x, mu, sig) => {
                            let mut deps = BTreeSet::new();
                            x.collect_slots(&mut deps);
                            mu.collect_slots(&mut deps);
                            sig.collect_slots(&mut deps);
                            self.emit_opaque_deps("log_normal", &deps)?;
                        }
                    }
                }
                Ok(())
            }
            DistFamily::PoissonLog if args_t.len() == 1 => {
                let all = [val_t, args_t.remove(0)];
                let (dims, shape) = broadcast_shape(&all)?;
                let total: usize = shape
                    .iter()
                    .product::<usize>()
                    .max(usize::from(shape.is_empty()));
                for flat in 0..total {
                    let y = index_broadcast(&all[0], &dims, &shape, flat)?;
                    let eta = index_broadcast(&all[1], &dims, &shape, flat)?;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    if let (Some(yv), FgVal::Pure(ee)) = (y.as_const(), &eta)
                        && yv.is_finite()
                        && yv >= 0.0
                        && yv.fract() == 0.0
                    {
                        let label = self.next_label("poisson_log");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::PoissonLog { k: yv as u64 },
                                std::slice::from_ref(ee),
                            )
                            .map_err(|e| format!("add PoissonLog factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        y.collect_slots(&mut deps);
                        eta.collect_slots(&mut deps);
                        self.emit_opaque_deps("poisson_log", &deps)?;
                    }
                }
                Ok(())
            }
            DistFamily::BinomialLogit if args_t.len() == 2 => {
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
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    if let (Some(yv), Some(nv), FgVal::Pure(ee)) =
                        (y.as_const(), n.as_const(), &eta)
                        && yv.is_finite()
                        && nv.is_finite()
                        && yv >= 0.0
                        && nv >= 0.0
                        && yv <= nv
                        && yv.fract() == 0.0
                        && nv.fract() == 0.0
                    {
                        let label = self.next_label("binomial_logit");
                        self.fg
                            .add_factor(
                                label,
                                IrFactorKind::BinomialLogit {
                                    y: yv as u64,
                                    n: nv as u64,
                                },
                                std::slice::from_ref(ee),
                            )
                            .map_err(|e| format!("add BinomialLogit factor: {e}"))?;
                    } else {
                        let mut deps = BTreeSet::new();
                        y.collect_slots(&mut deps);
                        n.collect_slots(&mut deps);
                        eta.collect_slots(&mut deps);
                        self.emit_opaque_deps("binomial_logit", &deps)?;
                    }
                }
                Ok(())
            }
            DistFamily::MvNormal | DistFamily::MvNormalChol => {
                let mut deps = BTreeSet::new();
                for v in &val_t.data {
                    v.collect_slots(&mut deps);
                }
                for t in &args_t {
                    for v in &t.data {
                        v.collect_slots(&mut deps);
                    }
                }
                if deps.is_empty() {
                    return self.emit_opaque_deps(family.as_str(), &deps);
                }
                let arg_to_slot: Vec<usize> = deps.iter().copied().collect();
                let args: Vec<Expr> = arg_to_slot.iter().map(|&s| Expr::slot(s)).collect();
                let all_ids: BTreeSet<FactorId> =
                    self.density.factors.iter().map(|f| f.id).collect();
                let mut all_except = all_ids.clone();
                all_except.remove(&factor_id);
                let compiled_sub = if let (Some(plan), Some(data)) = (self.plan, self.data) {
                    match (
                        lower_post_constrained(plan, data, &all_except),
                        lower_post_constrained(plan, data, &all_ids),
                    ) {
                        (Ok(with_f), Ok(jac_only))
                            if with_f.compiled.dim() == self.expected_dim
                                && jac_only.compiled.dim() == self.expected_dim =>
                        {
                            CompiledSubDensity::try_new(
                                Arc::new(with_f.compiled),
                                Some(Arc::new(jac_only.compiled)),
                                arg_to_slot,
                                self.expected_dim,
                            )
                            .ok()
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(sub) = compiled_sub {
                    let label = self.next_label("compiled_opaque");
                    self.fg
                        .add_factor(
                            label,
                            IrFactorKind::CompiledOpaque(CompiledOpaqueSpec::new(
                                family.as_str(),
                                sub,
                            )),
                            &args,
                        )
                        .map_err(|e| {
                            format!("compiled opaque factor `{}`: {e}", family.as_str())
                        })?;
                } else {
                    self.emit_opaque_deps(family.as_str(), &deps)?;
                }
                Ok(())
            }
            _ => {
                let mut deps = BTreeSet::new();
                for v in &val_t.data {
                    v.collect_slots(&mut deps);
                }
                for t in &args_t {
                    for v in &t.data {
                        v.collect_slots(&mut deps);
                    }
                }
                self.emit_opaque_deps(family.as_str(), &deps)
            }
        }
    }
}
