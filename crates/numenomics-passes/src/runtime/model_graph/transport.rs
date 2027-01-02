use super::helpers::{
    eval_slot_free_const, expr_eq_remapped_slot, expr_ref_var, factor_transitively_refs_any,
    split_const_and_residual, strip_assert_guards,
};
use super::{FgLowerCtx, FgTensor, FgVal};
use numenomics_ir::graph::{
    BinOp, Expr, FactorGraph, FactorKind as IrFactorKind, LocalTape, TNode, UnOp,
};
use numenomics_ir::schema::VarType;
use numenomics_ir::sparse_gaussian::{fit_sv_laplace_obs_quadratic, is_graph_connected};
use numenomics_ir::{
    Bym2GuardedTransportSpec, Bym2LikelihoodSpec, CompiledDensity, CompiledScalarExpr,
    SvLatentParam, SvTridiagTransportSpec, TapeScratch,
};
use numenomics_model::{
    BijectorKind, DimId, DistFamily, ExprId, ExprKind, FactorKind, ScanOutput, Support, VarId,
};
use std::collections::{BTreeMap, BTreeSet};

impl FgLowerCtx<'_> {
    /// Detect stationary AR(1) stochastic volatility latent structure (`h_std ~ N(0, 1)`,
    /// `h[0] = mu + h_std[0] * sigma / sqrt(1 - phi^2)`,
    /// `h[t] = mu + phi * (h[t-1] - mu) + h_std[t] * sigma`,
    /// `y[t] ~ normal(0, exp(0.5 * h[t]))`) and extract a certified [`SvTridiagTransportSpec`]
    /// with Stage-0 Laplace observation quadratic `(D, b)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn detect_sv_tridiag_transport(
        &mut self,
        bijector_map: &BTreeMap<VarId, &BijectorKind>,
        expected_dim: usize,
    ) -> Option<SvTridiagTransportSpec> {
        // 1. Find a 1D deterministic `scan_all` variable `h` over a sequence dimension `T >= 4`.
        for dv in &self.density.deterministic_vars {
            let Some(init_id) = dv.init else {
                continue;
            };
            if dv.ty.dims.len() != 1 {
                continue;
            }
            let seq_dim = dv.ty.dims[0];
            let t_len = *self.dim_sizes.get(&seq_dim)?;
            if t_len < 4 {
                continue;
            }
            let Some(node) = self.density.exprs.get(init_id) else {
                continue;
            };
            let ExprKind::Scan {
                seq_dim: scan_dim,
                init: scan_init,
                carry_var,
                body,
                output: ScanOutput::All,
            } = node.kind
            else {
                continue;
            };
            if scan_dim != seq_dim {
                continue;
            }

            // 2. Match observation factor `observe y[t] ~ normal(0, exp(0.5 * h[t]))` (plated
            //    or vectorized over `seq_dim`) and extract the finite constant vector `y[0..T]`.
            let Some(y_obs) = self.match_sv_normal_obs_factor(dv.id, seq_dim, t_len, expected_dim)
            else {
                continue;
            };

            // 3. Find a 1D unconstrained `Real[seq_dim]` state variable `h_std` with `Identity`
            //    bijector, `Normal(0, 1)` prior, and stationary AR(1) recurrence in `(scan_init, body)`.
            for sv in &self.density.state_vars {
                if !matches!(sv.ty.support, Support::Real)
                    || sv.ty.dims.len() != 1
                    || sv.ty.dims[0] != seq_dim
                {
                    continue;
                }
                if let Some(bij) = bijector_map.get(&sv.id)
                    && !matches!(bij, BijectorKind::Identity)
                {
                    continue;
                }
                let Some(latent_tensor) = self.vars.get(&sv.id) else {
                    continue;
                };
                if latent_tensor.data.len() != t_len {
                    continue;
                }
                let mut latent_coords = Vec::with_capacity(t_len);
                let mut all_slots = true;
                for v in &latent_tensor.data {
                    if let FgVal::Pure(Expr::Slot(s)) = v {
                        latent_coords.push(*s);
                    } else {
                        all_slots = false;
                        break;
                    }
                }
                if !all_slots || latent_coords.len() != t_len {
                    continue;
                }
                if !self.has_std_normal_prior_on(sv.id, seq_dim, &latent_coords) {
                    continue;
                }

                // 4. Algebraically extract `(mu, phi, sigma)` via `LocalTape::affine`, prove
                //    `|phi(theta)| < 1` structurally, and verify recurrence time-invariance across
                //    all steps `t in 0..T` plus stationarity `s0 = sigma / sqrt(1 - phi^2)` and
                //    `c = (1 - phi) * mu` at diverse hyperparameter probes.
                let Some((mu_expr, phi_expr, sigma_expr)) = self.extract_sv_ar1_params(
                    seq_dim,
                    scan_init,
                    carry_var,
                    body,
                    &latent_coords,
                    expected_dim,
                ) else {
                    continue;
                };

                let Some((obs_prec, obs_linear)) = fit_sv_laplace_obs_quadratic(&y_obs) else {
                    continue;
                };
                return Some(SvTridiagTransportSpec {
                    n_steps: t_len,
                    latent_coords,
                    mu_expr,
                    phi_expr,
                    sigma_expr,
                    obs_prec,
                    obs_linear,
                    parameterization: SvLatentParam::NonCenteredInnovations,
                    requires_affine_peel: false,
                });
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn match_sv_normal_obs_factor(
        &mut self,
        h_var: VarId,
        seq_dim: DimId,
        t_len: usize,
        expected_dim: usize,
    ) -> Option<Vec<f64>> {
        let prev_h = self.vars.get(&h_var).cloned();
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let probe_slots: Vec<FgVal> = (0..t_len)
            .map(|t| FgVal::Pure(Expr::slot(expected_dim + t)))
            .collect();
        self.vars.insert(
            h_var,
            FgTensor::from_vec(vec![seq_dim], vec![t_len], probe_slots),
        );

        let is_exp_half_h = |expr: &Expr, slot: usize| -> bool {
            let mut deps = Vec::new();
            expr.collect_slots(&mut deps);
            deps.sort_unstable();
            deps.dedup();
            if deps != [slot] {
                return false;
            }
            for &h_val in &[-1.8_f64, -0.3, 0.0, 1.4] {
                let got = expr.eval_f64(&|s| if s == slot { h_val } else { 0.0 });
                let want = (0.5 * h_val).exp();
                if !got.is_finite() || (got - want).abs() > 1e-12 * want.max(1.0) {
                    return false;
                }
            }
            true
        };

        let mut matched_y: Option<Vec<f64>> = None;
        for f in &self.density.factors {
            if f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            if f.plates.as_slice() == [seq_dim] {
                // Plated: `plate t in T { observe y[t] ~ normal(0, exp(0.5 * h[t])) }`.
                // Verify `loc == 0`, `sd == exp(0.5 * h[t])`, and finite constant `y[t]`
                // across ALL `t in 0..t_len` so late-onset covariates/multipliers fail closed.
                let mut ok = true;
                let mut y_vec = Vec::with_capacity(t_len);
                for t in 0..t_len {
                    self.plate_indices.insert(seq_dim, t);
                    let (Ok(val_t), Ok(loc_t), Ok(sd_t)) = (
                        self.lower_expr(*value),
                        self.lower_expr(args[0]),
                        self.lower_expr(args[1]),
                    ) else {
                        ok = false;
                        break;
                    };
                    if val_t.data.len() != 1
                        || loc_t.data.len() != 1
                        || sd_t.data.len() != 1
                        || loc_t.data[0].as_const() != Some(0.0)
                    {
                        ok = false;
                        break;
                    }
                    let FgVal::Pure(ref sd_e) = sd_t.data[0] else {
                        ok = false;
                        break;
                    };
                    if !is_exp_half_h(sd_e, expected_dim + t) {
                        ok = false;
                        break;
                    }
                    let Some(yt) = val_t.data[0].as_const() else {
                        ok = false;
                        break;
                    };
                    if !yt.is_finite() {
                        ok = false;
                        break;
                    }
                    y_vec.push(yt);
                }
                if ok && y_vec.len() == t_len && y_vec.iter().any(|&v| v != 0.0) {
                    matched_y = Some(y_vec);
                    break;
                }
            } else if f.plates.is_empty() {
                // Vectorized: `observe y ~ normal(0, exp(0.5 * h))`.
                self.plate_indices.remove(&seq_dim);
                let (Ok(val_t), Ok(loc_t), Ok(sd_t)) = (
                    self.lower_expr(*value),
                    self.lower_expr(args[0]),
                    self.lower_expr(args[1]),
                ) else {
                    continue;
                };
                if val_t.data.len() != t_len || sd_t.data.len() != t_len {
                    continue;
                }
                let loc_zero = loc_t.data.iter().all(|v| v.as_const() == Some(0.0))
                    && (loc_t.data.len() == 1 || loc_t.data.len() == t_len);
                if !loc_zero {
                    continue;
                }
                let sd_ok = (0..t_len).all(|t| {
                    matches!(&sd_t.data[t], FgVal::Pure(e) if is_exp_half_h(e, expected_dim + t))
                });
                if !sd_ok {
                    continue;
                }
                let mut y_vec = Vec::with_capacity(t_len);
                let mut ok = true;
                for v in &val_t.data {
                    if let Some(yt) = v.as_const()
                        && yt.is_finite()
                    {
                        y_vec.push(yt);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && y_vec.len() == t_len && y_vec.iter().any(|&v| v != 0.0) {
                    matched_y = Some(y_vec);
                    break;
                }
            }
        }

        if let Some(h) = prev_h {
            self.vars.insert(h_var, h);
        } else {
            self.vars.remove(&h_var);
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(seq_dim, p);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        matched_y
    }

    pub(super) fn has_std_normal_prior_on(
        &mut self,
        var_id: VarId,
        seq_dim: DimId,
        latent_coords: &[usize],
    ) -> bool {
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let mut found = false;
        for f in &self.density.factors {
            if f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            if f.plates.is_empty() && expr_ref_var(self.density, *value) == Some(var_id) {
                self.plate_indices.remove(&seq_dim);
                if let (Ok(loc_t), Ok(sd_t)) = (self.lower_expr(args[0]), self.lower_expr(args[1]))
                    && loc_t.data.iter().all(|v| v.as_const() == Some(0.0))
                    && sd_t.data.iter().all(|v| v.as_const() == Some(1.0))
                {
                    found = true;
                    break;
                }
            } else if f.plates.as_slice() == [seq_dim] {
                let mut all_ok = true;
                for (t, &slot) in latent_coords.iter().enumerate() {
                    self.plate_indices.insert(seq_dim, t);
                    let val_ok = self.lower_expr(*value).is_ok_and(|vt| {
                        matches!(vt.data.as_slice(), [FgVal::Pure(Expr::Slot(s))] if *s == slot)
                    });
                    if !val_ok
                        || !matches!(
                            (self.lower_expr(args[0]), self.lower_expr(args[1])),
                            (Ok(loc_t), Ok(sd_t))
                                if loc_t.data.len() == 1
                                    && sd_t.data.len() == 1
                                    && loc_t.data[0].as_const() == Some(0.0)
                                    && sd_t.data[0].as_const() == Some(1.0)
                        )
                    {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    found = true;
                    break;
                }
            }
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(seq_dim, p);
        } else {
            self.plate_indices.remove(&seq_dim);
        }
        found
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn extract_sv_ar1_params(
        &mut self,
        seq_dim: DimId,
        scan_init: ExprId,
        carry_var: VarId,
        body: ExprId,
        latent_coords: &[usize],
        expected_dim: usize,
    ) -> Option<(CompiledScalarExpr, CompiledScalarExpr, CompiledScalarExpr)> {
        let prev_plate = self.plate_indices.get(&seq_dim).copied();
        let prev_carry = self.vars.get(&carry_var).cloned();
        let prev_slot = expected_dim;

        // Lower `scan_init` at `t = 0` and `body` across ALL `t in 0..t_len` inside a closure so
        // `plate_indices` and `vars[carry_var]` are ALWAYS restored on every exit path.
        let lowered = (|| -> Option<(Expr, Expr, Vec<Expr>)> {
            self.plate_indices.insert(seq_dim, 0);
            let h0_t = self.lower_expr(scan_init).ok()?;
            let FgVal::Pure(h0_expr) = h0_t.as_scalar().ok()?.clone() else {
                return None;
            };

            self.vars.insert(
                carry_var,
                FgTensor::scalar(FgVal::Pure(Expr::slot(prev_slot))),
            );
            self.plate_indices.insert(seq_dim, 0);
            let b0_t = self.lower_expr(body).ok()?;
            let FgVal::Pure(b0_expr) = b0_t.as_scalar().ok()?.clone() else {
                return None;
            };

            let mut step_bodies = Vec::with_capacity(latent_coords.len().saturating_sub(1));
            for t in 1..latent_coords.len() {
                self.plate_indices.insert(seq_dim, t);
                let step_t = self.lower_expr(body).ok()?;
                let FgVal::Pure(step_expr) = step_t.as_scalar().ok()?.clone() else {
                    return None;
                };
                step_bodies.push(step_expr);
            }
            Some((h0_expr, b0_expr, step_bodies))
        })();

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
        let (h0_expr, b0_expr, step_bodies) = lowered?;
        if step_bodies.is_empty() {
            return None;
        }

        let latent_set: BTreeSet<usize> = latent_coords.iter().copied().collect();
        let has_forbidden = |e: &Expr| -> bool {
            let mut slots = Vec::new();
            e.collect_slots(&mut slots);
            slots
                .iter()
                .any(|&s| s == prev_slot || s >= expected_dim || latent_set.contains(&s))
        };

        // Decompose `h0_expr = mu0 + s0 * h_std[0]` (stripping `AssertPosFinite` domain guards
        // emitted by `lower_expr`'s `Div` lowering so `LocalTape::affine` sees the exact linear
        // dependence on `h_std[0]`).
        let h0_clean = strip_assert_guards(&h0_expr);
        let b1_clean = strip_assert_guards(&step_bodies[0]);

        let mut t0 = LocalTape::new();
        let r0 = t0.push_expr(&h0_clean);
        let a0 = t0.affine(r0, &|s| (s == latent_coords[0]).then_some(0))?;
        let mu0_e = t0.to_expr(a0.offset);
        let s0_node = a0.terms.iter().find(|&&(k, _)| k == 0)?.1;
        let s0_e = t0.to_expr(s0_node);
        if has_forbidden(&mu0_e) || has_forbidden(&s0_e) {
            return None;
        }

        // Decompose `b1_expr = c1 + phi1 * prev + sig1 * h_std[1]`.
        let mut t1 = LocalTape::new();
        let r1 = t1.push_expr(&b1_clean);
        let a1 = t1.affine(r1, &|s| {
            if s == prev_slot {
                Some(0)
            } else if s == latent_coords[1] {
                Some(1)
            } else {
                None
            }
        })?;
        let c1_e = t1.to_expr(a1.offset);
        let phi1_e = t1.to_expr(a1.terms.iter().find(|&&(k, _)| k == 0)?.1);
        let sig1_e = t1.to_expr(a1.terms.iter().find(|&&(k, _)| k == 1)?.1);
        if has_forbidden(&c1_e) || has_forbidden(&phi1_e) || has_forbidden(&sig1_e) {
            return None;
        }

        let mu_c = CompiledScalarExpr::from_expr(&mu0_e);
        let s0_c = CompiledScalarExpr::from_expr(&s0_e);
        let c1_c = CompiledScalarExpr::from_expr(&c1_e);
        let phi_step1 = CompiledScalarExpr::from_expr(&phi1_e);
        let sig_step1 = CompiledScalarExpr::from_expr(&sig1_e);

        // Require a structural range proof that `|phi(theta)| < 1` for ALL `theta in R^d` so the
        // transport never silently truncates unconstrained persistence parameters.
        if !phi_step1.is_proved_abs_lt_one() {
            return None;
        }

        // Verify recurrence time-invariance across ALL `t in 2..t_len`: fast structural equality
        // under slot remap `h_std[1] -> h_std[t]`, falling back to affine decomposition + probe
        // comparison if constant-folding differed at a step.
        let mut extra_steps = Vec::new();
        for t in 2..latent_coords.len() {
            let step_clean = strip_assert_guards(&step_bodies[t - 1]);
            let mut budget = 4096usize;
            if expr_eq_remapped_slot(
                &b1_clean,
                &step_clean,
                latent_coords[1],
                latent_coords[t],
                &mut budget,
            ) {
                continue;
            }
            let mut step_tape = LocalTape::new();
            let step_root = step_tape.push_expr(&step_clean);
            let step_aff = step_tape.affine(step_root, &|s| {
                if s == prev_slot {
                    Some(0)
                } else if s == latent_coords[t] {
                    Some(1)
                } else {
                    None
                }
            })?;
            let step_c_expr = step_tape.to_expr(step_aff.offset);
            let step_phi_expr = step_tape.to_expr(step_aff.terms.iter().find(|&&(k, _)| k == 0)?.1);
            let step_sig_expr = step_tape.to_expr(step_aff.terms.iter().find(|&&(k, _)| k == 1)?.1);
            if has_forbidden(&step_c_expr)
                || has_forbidden(&step_phi_expr)
                || has_forbidden(&step_sig_expr)
            {
                return None;
            }
            extra_steps.push((
                CompiledScalarExpr::from_expr(&step_c_expr),
                CompiledScalarExpr::from_expr(&step_phi_expr),
                CompiledScalarExpr::from_expr(&step_sig_expr),
            ));
        }

        // Verify stationarity + `b0 == h0` + time-invariance at diverse hyperparameter probes
        // (including negative shifts so sign-unconstrained `sigma(theta)` is validated on both
        // sides of zero).
        let mut scratch = TapeScratch::default();
        let mut any_nonzero_sig = false;
        let probe_shifts = [0.0_f64, 0.35, -0.7, -1.35, 1.15];
        for (p_idx, &shift) in probe_shifts.iter().enumerate() {
            let mut u = vec![0.0_f64; expected_dim];
            for (i, ui) in u.iter_mut().enumerate() {
                if latent_set.contains(&i) {
                    *ui = 0.23 * (f64::from(u32::try_from(i % 3).unwrap_or(0)) - 1.0);
                } else {
                    *ui = shift
                        + 0.17 * (f64::from(u32::try_from((i + p_idx) % 5).unwrap_or(0)) - 2.0);
                }
            }
            let mu = mu_c.eval_val(&u, &mut scratch);
            let s0 = s0_c.eval_val(&u, &mut scratch);
            let c1 = c1_c.eval_val(&u, &mut scratch);
            let phi = phi_step1.eval_val(&u, &mut scratch);
            let sig = sig_step1.eval_val(&u, &mut scratch);

            if !mu.is_finite()
                || !s0.is_finite()
                || !c1.is_finite()
                || !phi.is_finite()
                || phi.abs() >= 1.0
                || !sig.is_finite()
            {
                return None;
            }
            if sig != 0.0 {
                any_nonzero_sig = true;
            }
            let expected_init_sd = sig / ((1.0 - phi) * (1.0 + phi)).sqrt();
            let expected_intercept = (1.0 - phi) * mu;
            if (s0 - expected_init_sd).abs() > 1e-10 * (1.0 + expected_init_sd.abs())
                || (c1 - expected_intercept).abs() > 1e-10 * (1.0 + expected_intercept.abs())
            {
                return None;
            }
            for (ct_c, phit_c, sigt_c) in &extra_steps {
                let ct = ct_c.eval_val(&u, &mut scratch);
                let phit = phit_c.eval_val(&u, &mut scratch);
                let sigt = sigt_c.eval_val(&u, &mut scratch);
                if (c1 - ct).abs() > 1e-12 * (1.0 + c1.abs())
                    || (phi - phit).abs() > 1e-12 * (1.0 + phi.abs())
                    || (sig - sigt).abs() > 1e-12 * (1.0 + sig.abs())
                {
                    return None;
                }
            }
            // Verify `b0_expr` equals `h0_expr` at `t = 0` (regardless of `prev_slot`).
            let h0_v = h0_expr.eval_f64(&|s| if s < expected_dim { u[s] } else { 3.7 });
            let b0_v = b0_expr.eval_f64(&|s| if s < expected_dim { u[s] } else { 3.7 });
            if !h0_v.is_finite()
                || !b0_v.is_finite()
                || (h0_v - b0_v).abs() > 1e-10 * (1.0 + h0_v.abs())
            {
                return None;
            }
        }

        any_nonzero_sig.then_some((mu_c, phi_step1, sig_step1))
    }

    /// Purely structural IR detector for Lean-backed `guarded` semi-BYM2 spatial transport
    /// (`Cascade.Transforms.GuardedRoot`, `GuardedTransport`, `PriorWarps`).
    ///
    /// Scope: **offset-only** BYM2 spatial models with direct scalar coordinates `(beta0,
    /// log sigma, logit rho)` (models with per-node covariates or coupled global expressions
    /// decline cleanly). Matches (with zero model-name, dim-count, or dataset-constant dispatch):
    /// 1. Two distinct 1D unconstrained `Real[R]` fields (`phi`, `theta`) with `N >= 4` and
    ///    `Identity` bijectors.
    /// 2. Connected ICAR / graph-Laplacian pairwise edge factor on `phi` (`weight > 0`).
    /// 3. Positive soft sum-to-zero constraint on `phi` (`kappa > 0`).
    /// 4. IID `Normal(0, 1)` prior on `theta`.
    /// 5. Scalar hyperparameters `beta0` (direct `Real` intercept), `sigma` (direct `Exp`
    ///    positive scale), and `rho` (independent direct `Sigmoid` unit-interval mixing weight),
    ///    with `PoissonLog` or constant-precision `Gaussian` likelihood whose linear predictor is
    ///    `offset[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i])`
    ///    for every region `i in 0..N` (`c > 0`, constant `offset[i]`).
    /// 6. Strict exclusivity: no other factor in the model references `phi` or `theta`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn detect_bym2_guarded_transport(
        &mut self,
        bijector_map: &BTreeMap<VarId, &BijectorKind>,
        expected_dim: usize,
    ) -> Option<Bym2GuardedTransportSpec> {
        // Collect all 1D unconstrained `Real[dim]` state variables with `Identity` bijector and
        // length `N >= 4`.
        let mut field_candidates: Vec<(VarId, DimId, Vec<usize>)> = Vec::new();
        for sv in &self.density.state_vars {
            if !matches!(sv.ty.support, Support::Real) || sv.ty.dims.len() != 1 {
                continue;
            }
            if let Some(bij) = bijector_map.get(&sv.id)
                && !matches!(bij, BijectorKind::Identity)
            {
                continue;
            }
            let reg_dim = sv.ty.dims[0];
            let Some(&n_nodes) = self.dim_sizes.get(&reg_dim) else {
                continue;
            };
            if n_nodes < 4 || expected_dim <= 2 * n_nodes {
                continue;
            }
            let Some(tensor) = self.vars.get(&sv.id) else {
                continue;
            };
            if tensor.data.len() != n_nodes {
                continue;
            }
            let mut coords = Vec::with_capacity(n_nodes);
            let mut ok = true;
            for v in &tensor.data {
                if let FgVal::Pure(Expr::Slot(s)) = v {
                    coords.push(*s);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && coords.len() == n_nodes {
                field_candidates.push((sv.id, reg_dim, coords));
            }
        }
        if field_candidates.len() < 2 {
            return None;
        }

        // Collect all scalar state variables with pure lowered expressions (candidates for
        // `sigma > 0` and `rho in (0, 1)`).
        let mut scalar_vars: Vec<(VarId, CompiledScalarExpr)> = Vec::new();
        for sv in &self.density.state_vars {
            if !sv.ty.dims.is_empty() {
                continue;
            }
            let Some(t) = self.vars.get(&sv.id) else {
                continue;
            };
            if let [FgVal::Pure(expr)] = t.data.as_slice() {
                let clean = strip_assert_guards(expr);
                scalar_vars.push((sv.id, CompiledScalarExpr::from_expr(&clean)));
            }
        }

        for (phi_var, reg_dim, phi_coords) in &field_candidates {
            let n_nodes = phi_coords.len();
            let phi_slot_to_node: BTreeMap<usize, usize> = phi_coords
                .iter()
                .enumerate()
                .map(|(node, &slot)| (slot, node))
                .collect();

            // 1. Match connected ICAR pairwise edge factor on `phi`.
            let Some((icar_fidx, edges)) = self.match_bym2_icar_factor(n_nodes, &phi_slot_to_node)
            else {
                continue;
            };

            // 2. Match positive soft sum-to-zero constraint on `phi`.
            let Some((soft_sum_fidx, soft_sum_prec)) =
                self.match_bym2_soft_sum_factor(icar_fidx, n_nodes, &phi_slot_to_node)
            else {
                continue;
            };

            // 3. Pair with an IID `Normal(0, 1)` field `theta` on the same dimension.
            for (theta_var, t_dim, theta_coords) in &field_candidates {
                if theta_var == phi_var || t_dim != reg_dim {
                    continue;
                }
                let Some(theta_prior_fidx) =
                    self.find_std_normal_prior_factor(*theta_var, *reg_dim, theta_coords)
                else {
                    continue;
                };

                // 4. Match PoissonLog or constant-precision Gaussian likelihood and algebraically
                //    extract `(beta0, sigma, rho, scaling_factor, likelihood)`.
                let Some((lik_fidx, beta0_expr, sigma_expr, rho_expr, scaling_factor, likelihood)) =
                    self.match_bym2_likelihood_factor(
                        *reg_dim,
                        phi_coords,
                        theta_coords,
                        &[icar_fidx, soft_sum_fidx, theta_prior_fidx],
                        &scalar_vars,
                        expected_dim,
                    )
                else {
                    continue;
                };

                // 5. Exclusivity check: no other factor may transitively reference `phi` or `theta`.
                let allowed = [icar_fidx, soft_sum_fidx, theta_prior_fidx, lik_fidx];
                let exclusive = self.density.factors.iter().enumerate().all(|(idx, f)| {
                    allowed.contains(&idx)
                        || !factor_transitively_refs_any(self.density, f, &[*phi_var, *theta_var])
                });
                if !exclusive {
                    continue;
                }

                let beta0_coord = beta0_expr.single_identity_slot();
                let sigma_log_coord = sigma_expr.single_exp_slot();
                let rho_logit_coord = rho_expr
                    .single_sigmoid_slot()
                    .filter(|r| !beta0_expr.deps.contains(r) && !sigma_expr.deps.contains(r));
                if beta0_coord.is_none() || sigma_log_coord.is_none() || rho_logit_coord.is_none() {
                    continue;
                }

                return Some(Bym2GuardedTransportSpec {
                    n_nodes,
                    phi_coords: phi_coords.clone(),
                    theta_coords: theta_coords.clone(),
                    edges,
                    soft_sum_prec,
                    scaling_factor,
                    beta0_expr,
                    beta0_coord,
                    sigma_expr,
                    sigma_log_coord,
                    rho_expr,
                    rho_logit_coord,
                    likelihood,
                    requires_affine_peel: false,
                });
            }
        }
        None
    }

    pub(super) fn find_std_normal_prior_factor(
        &mut self,
        var_id: VarId,
        reg_dim: DimId,
        latent_coords: &[usize],
    ) -> Option<usize> {
        let prev_plate = self.plate_indices.get(&reg_dim).copied();
        let mut found = None;
        for (fidx, f) in self.density.factors.iter().enumerate() {
            if f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            if f.plates.is_empty() && expr_ref_var(self.density, *value) == Some(var_id) {
                self.plate_indices.remove(&reg_dim);
                if let (Ok(loc_t), Ok(sd_t)) = (self.lower_expr(args[0]), self.lower_expr(args[1]))
                    && loc_t.data.iter().all(|v| v.as_const() == Some(0.0))
                    && sd_t.data.iter().all(|v| v.as_const() == Some(1.0))
                {
                    found = Some(fidx);
                    break;
                }
            } else if f.plates.as_slice() == [reg_dim] {
                let mut all_ok = true;
                for (t, &slot) in latent_coords.iter().enumerate() {
                    self.plate_indices.insert(reg_dim, t);
                    let val_ok = self.lower_expr(*value).is_ok_and(|vt| {
                        matches!(vt.data.as_slice(), [FgVal::Pure(Expr::Slot(s))] if *s == slot)
                    });
                    if !val_ok
                        || !matches!(
                            (self.lower_expr(args[0]), self.lower_expr(args[1])),
                            (Ok(loc_t), Ok(sd_t))
                                if loc_t.data.len() == 1
                                    && sd_t.data.len() == 1
                                    && loc_t.data[0].as_const() == Some(0.0)
                                    && sd_t.data[0].as_const() == Some(1.0)
                        )
                    {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    found = Some(fidx);
                    break;
                }
            }
        }
        if let Some(p) = prev_plate {
            self.plate_indices.insert(reg_dim, p);
        } else {
            self.plate_indices.remove(&reg_dim);
        }
        found
    }

    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    pub(super) fn match_bym2_icar_factor(
        &mut self,
        n_nodes: usize,
        phi_slot_to_node: &BTreeMap<usize, usize>,
    ) -> Option<(usize, Vec<(usize, usize, f64)>)> {
        for (fidx, f) in self.density.factors.iter().enumerate() {
            if f.modifier.is_some() {
                continue;
            }
            let mut edge_weights: BTreeMap<(usize, usize), f64> = BTreeMap::new();
            let matched = match &f.kind {
                FactorKind::Potential { expr: log_p, .. } => {
                    if f.plates.is_empty() {
                        match self.lower_expr(*log_p) {
                            Ok(t) if t.data.len() == 1 => match &t.data[0] {
                                FgVal::Pure(e) => extract_icar_potential_edges(
                                    e,
                                    phi_slot_to_node,
                                    &mut edge_weights,
                                ),
                                FgVal::Opaque(_) => false,
                            },
                            _ => false,
                        }
                    } else if f.plates.len() == 1 {
                        let edge_dim = f.plates[0];
                        let Some(&n_edges) = self.dim_sizes.get(&edge_dim) else {
                            continue;
                        };
                        if n_edges == 0 {
                            continue;
                        }
                        let prev = self.plate_indices.get(&edge_dim).copied();
                        let mut ok = true;
                        for e_idx in 0..n_edges {
                            self.plate_indices.insert(edge_dim, e_idx);
                            match self.lower_expr(*log_p) {
                                Ok(t) if t.data.len() == 1 => match &t.data[0] {
                                    FgVal::Pure(e) => {
                                        if !extract_icar_potential_edges(
                                            e,
                                            phi_slot_to_node,
                                            &mut edge_weights,
                                        ) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    FgVal::Opaque(_) => {
                                        ok = false;
                                        break;
                                    }
                                },
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if let Some(p) = prev {
                            self.plate_indices.insert(edge_dim, p);
                        } else {
                            self.plate_indices.remove(&edge_dim);
                        }
                        ok
                    } else {
                        false
                    }
                }
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    ..
                } if args.len() == 2 => {
                    if f.plates.is_empty() {
                        match (
                            self.lower_expr(*value),
                            self.lower_expr(args[0]),
                            self.lower_expr(args[1]),
                        ) {
                            (Ok(vt), Ok(lt), Ok(st))
                                if !vt.data.is_empty()
                                    && lt.data.iter().all(|v| v.as_const() == Some(0.0))
                                    && (st.data.len() == 1 || st.data.len() == vt.data.len()) =>
                            {
                                let mut ok = true;
                                for (k, val) in vt.data.iter().enumerate() {
                                    let sd_val = if st.data.len() == 1 {
                                        &st.data[0]
                                    } else {
                                        &st.data[k]
                                    };
                                    let Some(sd) =
                                        sd_val.as_const().filter(|s| s.is_finite() && *s > 0.0)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let FgVal::Pure(expr) = val else {
                                        ok = false;
                                        break;
                                    };
                                    let Some((u_node, v_node, coeff)) =
                                        match_phi_pair_diff(expr, phi_slot_to_node)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let weight = (coeff / sd) * (coeff / sd);
                                    if !weight.is_finite() || weight <= 0.0 {
                                        ok = false;
                                        break;
                                    }
                                    *edge_weights.entry((u_node, v_node)).or_insert(0.0) += weight;
                                }
                                ok
                            }
                            _ => false,
                        }
                    } else if f.plates.len() == 1 {
                        let edge_dim = f.plates[0];
                        let Some(&n_edges) = self.dim_sizes.get(&edge_dim) else {
                            continue;
                        };
                        if n_edges == 0 {
                            continue;
                        }
                        let prev = self.plate_indices.get(&edge_dim).copied();
                        let mut ok = true;
                        for e_idx in 0..n_edges {
                            self.plate_indices.insert(edge_dim, e_idx);
                            match (
                                self.lower_expr(*value),
                                self.lower_expr(args[0]),
                                self.lower_expr(args[1]),
                            ) {
                                (Ok(vt), Ok(lt), Ok(st))
                                    if vt.data.len() == 1
                                        && lt.data.len() == 1
                                        && st.data.len() == 1
                                        && lt.data[0].as_const() == Some(0.0) =>
                                {
                                    let Some(sd) =
                                        st.data[0].as_const().filter(|s| s.is_finite() && *s > 0.0)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let FgVal::Pure(expr) = &vt.data[0] else {
                                        ok = false;
                                        break;
                                    };
                                    let Some((u_node, v_node, coeff)) =
                                        match_phi_pair_diff(expr, phi_slot_to_node)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    let weight = (coeff / sd) * (coeff / sd);
                                    if !weight.is_finite() || weight <= 0.0 {
                                        ok = false;
                                        break;
                                    }
                                    *edge_weights.entry((u_node, v_node)).or_insert(0.0) += weight;
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if let Some(p) = prev {
                            self.plate_indices.insert(edge_dim, p);
                        } else {
                            self.plate_indices.remove(&edge_dim);
                        }
                        ok
                    } else {
                        false
                    }
                }
                _ => false,
            };

            if matched && edge_weights.len() + 1 >= n_nodes {
                let edges: Vec<(usize, usize, f64)> = edge_weights
                    .into_iter()
                    .map(|((u, v), w)| (u, v, w))
                    .collect();
                if is_graph_connected(n_nodes, &edges) {
                    return Some((fidx, edges));
                }
            }
        }
        None
    }

    pub(super) fn match_bym2_soft_sum_factor(
        &mut self,
        icar_fidx: usize,
        n_nodes: usize,
        phi_slot_to_node: &BTreeMap<usize, usize>,
    ) -> Option<(usize, f64)> {
        for (fidx, f) in self.density.factors.iter().enumerate() {
            if fidx == icar_fidx || f.modifier.is_some() || !f.plates.is_empty() {
                continue;
            }
            match &f.kind {
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value,
                    args,
                    ..
                } if args.len() == 2 => {
                    let (Ok(vt), Ok(lt), Ok(st)) = (
                        self.lower_expr(*value),
                        self.lower_expr(args[0]),
                        self.lower_expr(args[1]),
                    ) else {
                        continue;
                    };
                    if vt.data.len() != 1 || lt.data.len() != 1 || st.data.len() != 1 {
                        continue;
                    }
                    let Some(sd) = st.data[0].as_const().filter(|s| s.is_finite() && *s > 0.0)
                    else {
                        continue;
                    };
                    let sum_expr = if lt.data[0].as_const() == Some(0.0) {
                        &vt.data[0]
                    } else if vt.data[0].as_const() == Some(0.0) {
                        &lt.data[0]
                    } else {
                        continue;
                    };
                    let FgVal::Pure(e) = sum_expr else {
                        continue;
                    };
                    if let Some(c_sum) = match_uniform_phi_sum(e, n_nodes, phi_slot_to_node) {
                        let kappa = (c_sum / sd) * (c_sum / sd);
                        if kappa.is_finite() && kappa > 0.0 {
                            return Some((fidx, kappa));
                        }
                    }
                }
                FactorKind::Potential { expr: log_p, .. } => {
                    let Ok(t) = self.lower_expr(*log_p) else {
                        continue;
                    };
                    if let [FgVal::Pure(e)] = t.data.as_slice()
                        && let Some(kappa) = match_soft_sum_potential(e, n_nodes, phi_slot_to_node)
                    {
                        return Some((fidx, kappa));
                    }
                }
                _ => {}
            }
        }
        None
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn match_bym2_likelihood_factor(
        &mut self,
        reg_dim: DimId,
        phi_coords: &[usize],
        theta_coords: &[usize],
        excluded_fidx: &[usize],
        scalar_vars: &[(VarId, CompiledScalarExpr)],
        expected_dim: usize,
    ) -> Option<(
        usize,
        CompiledScalarExpr,
        CompiledScalarExpr,
        CompiledScalarExpr,
        f64,
        Bym2LikelihoodSpec,
    )> {
        let n_nodes = phi_coords.len();
        let latent_set: BTreeSet<usize> = phi_coords
            .iter()
            .chain(theta_coords.iter())
            .copied()
            .collect();
        let prev_plate = self.plate_indices.get(&reg_dim).copied();

        for (fidx, f) in self.density.factors.iter().enumerate() {
            if excluded_fidx.contains(&fidx) || f.modifier.is_some() {
                continue;
            }
            let FactorKind::Dist {
                family,
                value,
                args,
                ..
            } = &f.kind
            else {
                continue;
            };
            let is_poisson_log = *family == DistFamily::PoissonLog && args.len() == 1;
            let is_gaussian = *family == DistFamily::Normal && args.len() == 2;
            if !is_poisson_log && !is_gaussian {
                continue;
            }

            // Extract constant `y[0..N]`, optional constant `obs_prec[0..N]`, and `eta[0..N]`.
            #[allow(clippy::type_complexity)]
            let extracted: Option<(Vec<f64>, Option<Vec<f64>>, Vec<Expr>)> = if f.plates.is_empty()
            {
                self.plate_indices.remove(&reg_dim);
                let (Ok(yt), Ok(et)) = (self.lower_expr(*value), self.lower_expr(args[0])) else {
                    continue;
                };
                if yt.data.len() != n_nodes || et.data.len() != n_nodes {
                    None
                } else {
                    let y_vec: Option<Vec<f64>> = yt
                        .data
                        .iter()
                        .map(|v| v.as_const().filter(|x| x.is_finite()))
                        .collect();
                    let eta_vec: Option<Vec<Expr>> = et
                        .data
                        .into_iter()
                        .map(|v| match v {
                            FgVal::Pure(e) => Some(e),
                            FgVal::Opaque(_) => None,
                        })
                        .collect();
                    let prec_vec = if is_gaussian {
                        let Ok(st) = self.lower_expr(args[1]) else {
                            continue;
                        };
                        if st.data.len() != 1 && st.data.len() != n_nodes {
                            None
                        } else {
                            let mut pv = Vec::with_capacity(n_nodes);
                            let mut ok = true;
                            for i in 0..n_nodes {
                                let sv = if st.data.len() == 1 {
                                    &st.data[0]
                                } else {
                                    &st.data[i]
                                };
                                if let Some(sd) =
                                    sv.as_const().filter(|s| s.is_finite() && *s > 0.0)
                                {
                                    let p = (sd * sd).recip();
                                    if p.is_finite() && p > 0.0 {
                                        pv.push(p);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            ok.then_some(Some(pv))
                        }
                    } else {
                        Some(None)
                    };
                    match (y_vec, prec_vec, eta_vec) {
                        (Some(y), Some(p), Some(e)) => Some((y, p, e)),
                        _ => None,
                    }
                }
            } else if f.plates.as_slice() == [reg_dim] {
                let mut y_vec = Vec::with_capacity(n_nodes);
                let mut eta_vec = Vec::with_capacity(n_nodes);
                let mut prec_vec = is_gaussian.then(|| Vec::with_capacity(n_nodes));
                let mut ok = true;
                for i in 0..n_nodes {
                    self.plate_indices.insert(reg_dim, i);
                    let (Ok(yt), Ok(et)) = (self.lower_expr(*value), self.lower_expr(args[0]))
                    else {
                        ok = false;
                        break;
                    };
                    if yt.data.len() != 1 || et.data.len() != 1 {
                        ok = false;
                        break;
                    }
                    let Some(yi) = yt.data[0].as_const().filter(|x| x.is_finite()) else {
                        ok = false;
                        break;
                    };
                    let FgVal::Pure(ei) = et.data[0].clone() else {
                        ok = false;
                        break;
                    };
                    y_vec.push(yi);
                    eta_vec.push(ei);
                    if let Some(pv) = &mut prec_vec {
                        let Ok(st) = self.lower_expr(args[1]) else {
                            ok = false;
                            break;
                        };
                        if st.data.len() != 1 {
                            ok = false;
                            break;
                        }
                        let Some(sd) = st.data[0].as_const().filter(|s| s.is_finite() && *s > 0.0)
                        else {
                            ok = false;
                            break;
                        };
                        let p = (sd * sd).recip();
                        if !p.is_finite() || p <= 0.0 {
                            ok = false;
                            break;
                        }
                        pv.push(p);
                    }
                }
                ok.then_some((y_vec, prec_vec, eta_vec))
            } else {
                None
            };

            let Some((y_vec, obs_prec_opt, eta_vec)) = extracted else {
                continue;
            };
            if is_poisson_log
                && (y_vec.iter().any(|&v| v < 0.0) || y_vec.iter().sum::<f64>() <= 0.0)
            {
                continue;
            }

            // Decompose EVERY `eta[i] = base[i] + a[i] * theta[i] + b[i] * phi[i]`.
            let has_latent = |e: &Expr| -> bool {
                let mut slots = Vec::new();
                e.collect_slots(&mut slots);
                slots
                    .iter()
                    .any(|s| *s >= expected_dim || latent_set.contains(s))
            };

            let mut base_exprs = Vec::with_capacity(n_nodes);
            let mut a0_expr: Option<Expr> = None;
            let mut b0_expr: Option<Expr> = None;
            let mut extra_ab: Vec<(CompiledScalarExpr, CompiledScalarExpr)> = Vec::new();
            let mut all_affine_ok = true;
            for i in 0..n_nodes {
                let clean = strip_assert_guards(&eta_vec[i]);
                let mut tape = LocalTape::new();
                let root = tape.push_expr(&clean);
                let ti = theta_coords[i];
                let pi = phi_coords[i];
                let Some(aff) = tape.affine(root, &|s| {
                    if s == ti {
                        Some(0)
                    } else if s == pi {
                        Some(1)
                    } else {
                        None
                    }
                }) else {
                    all_affine_ok = false;
                    break;
                };
                let (Some(&(_, a_node)), Some(&(_, b_node))) = (
                    aff.terms.iter().find(|&&(k, _)| k == 0),
                    aff.terms.iter().find(|&&(k, _)| k == 1),
                ) else {
                    all_affine_ok = false;
                    break;
                };
                let base_i = tape.to_expr(aff.offset);
                let a_i = tape.to_expr(a_node);
                let b_i = tape.to_expr(b_node);
                if has_latent(&base_i) || has_latent(&a_i) || has_latent(&b_i) {
                    all_affine_ok = false;
                    break;
                }
                match (&a0_expr, &b0_expr) {
                    (None, None) => {
                        a0_expr = Some(a_i);
                        b0_expr = Some(b_i);
                    }
                    (Some(a0), Some(b0)) => {
                        let mut b1 = 4096usize;
                        let mut b2 = 4096usize;
                        let same_a =
                            expr_eq_remapped_slot(a0, &a_i, usize::MAX, usize::MAX, &mut b1);
                        let same_b =
                            expr_eq_remapped_slot(b0, &b_i, usize::MAX, usize::MAX, &mut b2);
                        if !same_a || !same_b {
                            extra_ab.push((
                                CompiledScalarExpr::from_expr(&a_i),
                                CompiledScalarExpr::from_expr(&b_i),
                            ));
                        }
                    }
                    _ => unreachable!(),
                }
                base_exprs.push(base_i);
            }
            if !all_affine_ok {
                continue;
            }
            let (Some(a0_e), Some(b0_e)) = (a0_expr, b0_expr) else {
                continue;
            };
            let a0_c = CompiledScalarExpr::from_expr(&a0_e);
            let b0_c = CompiledScalarExpr::from_expr(&b0_e);

            // Split `base[i] = offset[i] + beta0(g)` and verify constant offsets across all `i`.
            let (first_offset, beta0_e) = split_const_and_residual(&base_exprs[0]);
            if !first_offset.is_finite() {
                continue;
            }
            let beta0_c = CompiledScalarExpr::from_expr(&beta0_e);
            let mut offsets = Vec::with_capacity(n_nodes);
            offsets.push(first_offset);
            let mut extra_bases: Vec<(usize, CompiledScalarExpr)> = Vec::new();
            let mut bases_ok = true;
            for (i, base_expr) in base_exprs.iter().enumerate().take(n_nodes).skip(1) {
                let (off_i, rem_i) = split_const_and_residual(base_expr);
                if !off_i.is_finite() {
                    bases_ok = false;
                    break;
                }
                let mut budget = 4096usize;
                if expr_eq_remapped_slot(&beta0_e, &rem_i, usize::MAX, usize::MAX, &mut budget) {
                    offsets.push(off_i);
                } else {
                    offsets.push(0.0);
                    extra_bases.push((i, CompiledScalarExpr::from_expr(base_expr)));
                }
            }
            if !bases_ok {
                continue;
            }

            // Match `(a0_c, b0_c)` against a pair of scalar state vars `(sigma > 0, rho in (0, 1))`.
            let mut scratch = TapeScratch::default();
            let mut matched_pair: Option<(CompiledScalarExpr, CompiledScalarExpr, f64)> = None;
            'pair_search: for (s_vid, s_expr) in scalar_vars {
                if !s_expr.is_proved_strictly_positive()
                    || s_expr.deps.iter().any(|d| latent_set.contains(d))
                {
                    continue;
                }
                for (r_vid, r_expr) in scalar_vars {
                    if r_vid == s_vid
                        || !r_expr.is_proved_unit_interval()
                        || r_expr.deps.iter().any(|d| latent_set.contains(d))
                    {
                        continue;
                    }
                    let mut allowed_deps: BTreeSet<usize> = BTreeSet::new();
                    allowed_deps.extend(s_expr.deps.iter().copied());
                    allowed_deps.extend(r_expr.deps.iter().copied());
                    if !a0_c.deps.iter().all(|d| allowed_deps.contains(d))
                        || !b0_c.deps.iter().all(|d| allowed_deps.contains(d))
                    {
                        continue;
                    }

                    // Probe across 12 diverse global states spanning extreme `sigma` and `rho`.
                    let mut scaling_factor: Option<f64> = None;
                    let mut pair_ok = true;
                    let s_shifts = [
                        -2.5_f64, -1.2, -0.4, 0.0, 0.5, 1.3, 2.2, -0.8, 0.9, -1.9, 1.7, 0.25,
                    ];
                    let r_shifts = [
                        -3.2_f64, -1.7, -0.5, 0.0, 0.6, 1.8, 3.1, 2.4, -2.6, 0.9, -0.9, 1.1,
                    ];
                    let mut u = vec![0.0_f64; expected_dim];
                    for p_idx in 0..s_shifts.len() {
                        for (coord, ui) in u.iter_mut().enumerate() {
                            if latent_set.contains(&coord) {
                                *ui = 0.0;
                            } else if s_expr.deps.contains(&coord) {
                                *ui = s_shifts[p_idx];
                            } else if r_expr.deps.contains(&coord) {
                                *ui = r_shifts[p_idx];
                            } else {
                                let rem = u32::try_from((coord + p_idx) % 7).unwrap_or(0);
                                *ui = 0.37 * f64::from(rem) - 1.1;
                            }
                        }
                        let sig = s_expr.eval_val(&u, &mut scratch);
                        let rho = r_expr.eval_val(&u, &mut scratch);
                        let a_val = a0_c.eval_val(&u, &mut scratch);
                        let b_val = b0_c.eval_val(&u, &mut scratch);
                        if !(sig.is_finite()
                            && sig > 0.0
                            && rho.is_finite()
                            && rho > 0.0
                            && rho < 1.0
                            && a_val.is_finite()
                            && b_val.is_finite()
                            && b_val > 0.0)
                        {
                            pair_ok = false;
                            break;
                        }
                        let c_est = (sig * sig * rho) / (b_val * b_val);
                        if !c_est.is_finite() || c_est <= 0.0 {
                            pair_ok = false;
                            break;
                        }
                        let c = *scaling_factor.get_or_insert(c_est);
                        let want_a = sig * (1.0 - rho).sqrt();
                        let want_b = sig * (rho / c).sqrt();
                        if (a_val - want_a).abs() > 1e-11 * (1.0 + want_a.abs())
                            || (b_val - want_b).abs() > 1e-11 * (1.0 + want_b.abs())
                        {
                            pair_ok = false;
                            break;
                        }
                        for (ac, bc) in &extra_ab {
                            let ai = ac.eval_val(&u, &mut scratch);
                            let bi = bc.eval_val(&u, &mut scratch);
                            if (ai - a_val).abs() > 1e-11 * (1.0 + a_val.abs())
                                || (bi - b_val).abs() > 1e-11 * (1.0 + b_val.abs())
                            {
                                pair_ok = false;
                                break;
                            }
                        }
                        if !pair_ok {
                            break;
                        }
                        if !extra_bases.is_empty() {
                            let base0_val = beta0_c.eval_val(&u, &mut scratch);
                            for &(idx_i, ref base_ic) in &extra_bases {
                                let node_val = base_ic.eval_val(&u, &mut scratch);
                                let diff = node_val - base0_val;
                                if !diff.is_finite() {
                                    pair_ok = false;
                                    break;
                                }
                                if p_idx == 0 {
                                    offsets[idx_i] = diff;
                                } else if (diff - offsets[idx_i]).abs()
                                    > 1e-11 * (1.0 + offsets[idx_i].abs())
                                {
                                    pair_ok = false;
                                    break;
                                }
                            }
                            if !pair_ok {
                                break;
                            }
                        }
                    }
                    if pair_ok && let Some(c) = scaling_factor {
                        matched_pair = Some((s_expr.clone(), r_expr.clone(), c));
                        break 'pair_search;
                    }
                }
            }

            if let Some((sigma_expr, rho_expr, scaling_factor)) = matched_pair {
                if let Some(p) = prev_plate {
                    self.plate_indices.insert(reg_dim, p);
                } else {
                    self.plate_indices.remove(&reg_dim);
                }
                let likelihood = if let Some(obs_prec) = obs_prec_opt {
                    Bym2LikelihoodSpec::Gaussian {
                        y: y_vec,
                        offset: offsets,
                        obs_prec,
                    }
                } else {
                    Bym2LikelihoodSpec::PoissonLog {
                        y: y_vec,
                        offset: offsets,
                    }
                };
                return Some((
                    fidx,
                    beta0_c,
                    sigma_expr,
                    rho_expr,
                    scaling_factor,
                    likelihood,
                ));
            }
        }

        if let Some(p) = prev_plate {
            self.plate_indices.insert(reg_dim, p);
        } else {
            self.plate_indices.remove(&reg_dim);
        }
        None
    }
}

/// Strip assert guards and remap every slot of `expr` into `0..d_phi` via `phi_pos`, returning
/// `None` if `expr` references any coordinate outside `phi_pos`.
pub(super) fn remap_pure_phi_expr(expr: &Expr, phi_pos: &BTreeMap<usize, usize>) -> Option<Expr> {
    let clean = strip_assert_guards(expr);
    let mut slots = Vec::new();
    clean.collect_slots(&mut slots);
    if !slots.iter().all(|s| phi_pos.contains_key(s)) {
        return None;
    }
    Some(clean.map_slots(&|s| phi_pos[&s]))
}

/// Verify all elements of `vals` are identical pure `φ`-only expressions and return the
/// remapped `0..d_phi` expression.
pub(super) fn extract_shared_phi_scalar(
    vals: &[FgVal],
    phi_pos: &BTreeMap<usize, usize>,
) -> Option<Expr> {
    let FgVal::Pure(first_e) = vals.first()? else {
        return None;
    };
    let first = remap_pure_phi_expr(first_e, phi_pos)?;
    for v in &vals[1..] {
        let FgVal::Pure(e) = v else {
            return None;
        };
        if remap_pure_phi_expr(e, phi_pos)? != first {
            return None;
        }
    }
    Some(first)
}

/// Match `expr == const_offset + optional_phi_shift(φ) + 1.0 * Slot(f_slot)` with zero
/// dependence on any other latent slot in `latent_set`.
pub(super) fn extract_unit_f_linear_predictor(
    expr: &Expr,
    f_slot: usize,
    latent_set: &BTreeSet<usize>,
    phi_pos: &BTreeMap<usize, usize>,
) -> Option<(f64, Option<Expr>)> {
    let clean = strip_assert_guards(expr);
    let mut const_offset = 0.0_f64;
    let mut f_coeff = 0.0_f64;
    let mut phi_terms: Vec<Expr> = Vec::new();
    let mut stack: Vec<(bool, &Expr)> = vec![(false, &clean)];
    while let Some((neg, cur)) = stack.pop() {
        match cur {
            Expr::Const(c) => {
                const_offset += if neg { -*c } else { *c };
            }
            Expr::Un(UnOp::AssertPosFinite, _) => {}
            Expr::Un(UnOp::Neg, a) => stack.push((!neg, a)),
            Expr::Bin(BinOp::Add, a, b) => {
                stack.push((neg, b));
                stack.push((neg, a));
            }
            Expr::Bin(BinOp::Sub, a, b) => {
                stack.push((!neg, b));
                stack.push((neg, a));
            }
            Expr::Slot(s) if *s == f_slot => {
                f_coeff += if neg { -1.0 } else { 1.0 };
            }
            other => {
                if let Some(c) = eval_slot_free_const(other) {
                    const_offset += if neg { -c } else { c };
                } else {
                    let mut slots = Vec::new();
                    other.collect_slots(&mut slots);
                    if slots.iter().any(|s| latent_set.contains(s)) {
                        return None;
                    }
                    let remapped = remap_pure_phi_expr(other, phi_pos)?;
                    phi_terms.push(if neg { -remapped } else { remapped });
                }
            }
        }
    }
    if (f_coeff - 1.0).abs() > 1e-12 || !const_offset.is_finite() {
        return None;
    }
    let shift = if phi_terms.is_empty() {
        None
    } else {
        let mut it = phi_terms.into_iter();
        let first = it.next()?;
        Some(it.fold(first, |acc, e| acc + e))
    };
    Some((const_offset, shift))
}

/// Reconstruct an [`Expr`] from a [`LocalTape`] node id, remapping slots via `phi_pos`.
pub(super) fn tape_node_to_phi_expr(
    tape: &LocalTape,
    root: u32,
    phi_pos: &BTreeMap<usize, usize>,
) -> Option<Expr> {
    pub(super) fn rec(
        tape: &LocalTape,
        idx: usize,
        phi_pos: &BTreeMap<usize, usize>,
        built: &mut [Option<Expr>],
    ) -> Option<Expr> {
        if let Some(e) = &built[idx] {
            return Some(e.clone());
        }
        let expr = match tape.nodes[idx] {
            TNode::Const(c) => Expr::Const(c),
            TNode::Slot(s) => Expr::Slot(*phi_pos.get(&s)?),
            TNode::Hole => return None,
            TNode::Un(op, a) => Expr::Un(
                op,
                std::sync::Arc::new(rec(tape, a as usize, phi_pos, built)?),
            ),
            TNode::Bin(op, a, b) => Expr::Bin(
                op,
                std::sync::Arc::new(rec(tape, a as usize, phi_pos, built)?),
                std::sync::Arc::new(rec(tape, b as usize, phi_pos, built)?),
            ),
        };
        built[idx] = Some(expr.clone());
        Some(expr)
    }
    let mut built: Vec<Option<Expr>> = vec![None; tape.nodes.len()];
    rec(tape, root as usize, phi_pos, &mut built)
}

/// Build the `φ`-only prior `FactorGraph` over `0..d_phi` from `fg`, verifying compilation.
pub(super) fn build_phi_prior_graph(
    fg: &FactorGraph,
    latent_set: &BTreeSet<usize>,
    phi_pos: &BTreeMap<usize, usize>,
) -> Option<FactorGraph> {
    let d_phi = phi_pos.len();
    let mut out = FactorGraph::new();
    out.add_block("phi", VarType::Continuous, &[d_phi], false)
        .ok()?;
    for f in fg.factors() {
        if f.scope.iter().any(|c| latent_set.contains(c)) {
            continue;
        }
        if matches!(
            f.kind,
            IrFactorKind::OpaqueLeaf(_) | IrFactorKind::CompiledOpaque(_)
        ) {
            return None;
        }
        let mut mapped_args = Vec::with_capacity(f.args.len());
        for &arg in &f.args {
            mapped_args.push(tape_node_to_phi_expr(&f.tape, arg, phi_pos)?);
        }
        out.add_factor(f.label.clone(), f.kind.clone(), &mapped_args)
            .ok()?;
    }
    CompiledDensity::compile(&out).ok()?;
    Some(out)
}

/// Iteratively decompose a linear combination of unconstrained slots (ignoring zero-valued
/// `AssertPosFinite` guards). Returns `None` if any non-linear or opaque operation is found.
pub(super) fn decompose_linear_slots_iter(root: &Expr) -> Option<(f64, BTreeMap<usize, f64>)> {
    let mut const_acc = 0.0_f64;
    let mut coeffs: BTreeMap<usize, f64> = BTreeMap::new();
    let mut stack: Vec<(f64, &Expr)> = vec![(1.0, root)];
    let mut steps = 0usize;
    while let Some((scale, expr)) = stack.pop() {
        steps += 1;
        if steps > 200_000 || !scale.is_finite() {
            return None;
        }
        if scale == 0.0 {
            continue;
        }
        match expr {
            Expr::Const(c) => {
                if !c.is_finite() {
                    return None;
                }
                const_acc += scale * c;
            }
            Expr::Slot(s) => {
                *coeffs.entry(*s).or_insert(0.0) += scale;
            }
            Expr::Un(UnOp::AssertPosFinite, _) => {}
            Expr::Un(UnOp::Neg, a) => stack.push((-scale, a)),
            Expr::Bin(BinOp::Add, a, b) => {
                stack.push((scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Sub, a, b) => {
                stack.push((-scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Mul, a, b) => {
                if let Some(c) = eval_slot_free_const(a) {
                    stack.push((scale * c, b));
                } else {
                    let c = eval_slot_free_const(b)?;
                    stack.push((scale * c, a));
                }
            }
            Expr::Bin(BinOp::Div, a, b) => {
                let c = eval_slot_free_const(b)?;
                if !c.is_finite() || c == 0.0 {
                    return None;
                }
                stack.push((scale / c, a));
            }
            _ => return None,
        }
    }
    coeffs.retain(|_, v| *v != 0.0);
    if !const_acc.is_finite() || coeffs.values().any(|v| !v.is_finite()) {
        return None;
    }
    Some((const_acc, coeffs))
}

/// Match `c * (phi[u] - phi[v])` with `u < v` and nonzero `c`. Returns `(u, v, c)`.
pub(super) fn match_phi_pair_diff(
    expr: &Expr,
    phi_slot_to_node: &BTreeMap<usize, usize>,
) -> Option<(usize, usize, f64)> {
    let (const_acc, coeffs) = decompose_linear_slots_iter(expr)?;
    if const_acc.abs() > 1e-12 || coeffs.len() != 2 {
        return None;
    }
    let mut it = coeffs.into_iter();
    let (s1, c1) = it.next()?;
    let (s2, c2) = it.next()?;
    let &n1 = phi_slot_to_node.get(&s1)?;
    let &n2 = phi_slot_to_node.get(&s2)?;
    if n1 == n2 || c1 == 0.0 || (c1 + c2).abs() > 1e-11 * c1.abs() {
        return None;
    }
    if n1 < n2 {
        Some((n1, n2, c1))
    } else {
        Some((n2, n1, c2))
    }
}

/// Iteratively extract pairwise ICAR edge terms `-0.5 * w * (phi[u] - phi[v])^2` from a
/// potential expression `expr`, failing closed on any non-Laplacian term.
pub(super) fn extract_icar_potential_edges(
    root: &Expr,
    phi_slot_to_node: &BTreeMap<usize, usize>,
    edges: &mut BTreeMap<(usize, usize), f64>,
) -> bool {
    let mut stack: Vec<(f64, &Expr)> = vec![(1.0, root)];
    let mut steps = 0usize;
    let mut found_any = false;
    while let Some((scale, expr)) = stack.pop() {
        steps += 1;
        if steps > 400_000 || !scale.is_finite() {
            return false;
        }
        if scale == 0.0 {
            continue;
        }
        match expr {
            Expr::Un(UnOp::AssertPosFinite, _) => {}
            Expr::Un(UnOp::Neg, a) => stack.push((-scale, a)),
            Expr::Bin(BinOp::Add, a, b) => {
                stack.push((scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Sub, a, b) => {
                stack.push((-scale, b));
                stack.push((scale, a));
            }
            Expr::Bin(BinOp::Mul, a, b) => {
                if let Some(c) = eval_slot_free_const(a) {
                    stack.push((scale * c, b));
                } else if let Some(c) = eval_slot_free_const(b) {
                    stack.push((scale * c, a));
                } else if let (Some((u1, v1, c1)), Some((u2, v2, c2))) = (
                    match_phi_pair_diff(a, phi_slot_to_node),
                    match_phi_pair_diff(b, phi_slot_to_node),
                ) {
                    if u1 != u2 || v1 != v2 {
                        return false;
                    }
                    let w = -2.0 * scale * c1 * c2;
                    if !w.is_finite() || w <= 0.0 {
                        return false;
                    }
                    *edges.entry((u1, v1)).or_insert(0.0) += w;
                    found_any = true;
                } else {
                    return false;
                }
            }
            Expr::Bin(BinOp::Div, a, b) => {
                let Some(c) = eval_slot_free_const(b).filter(|x| x.is_finite() && *x != 0.0) else {
                    return false;
                };
                stack.push((scale / c, a));
            }
            Expr::Un(UnOp::Square | UnOp::PowI(2), inner) => {
                let Some((u, v, c)) = match_phi_pair_diff(inner, phi_slot_to_node) else {
                    return false;
                };
                let w = -2.0 * scale * c * c;
                if !w.is_finite() || w <= 0.0 {
                    return false;
                }
                *edges.entry((u, v)).or_insert(0.0) += w;
                found_any = true;
            }
            _ => return false,
        }
    }
    found_any
}

/// Match `c_sum * sum_{i=0}^{N-1} phi[i]` with uniform nonzero `c_sum` across all `N` nodes.
pub(super) fn match_uniform_phi_sum(
    expr: &Expr,
    n_nodes: usize,
    phi_slot_to_node: &BTreeMap<usize, usize>,
) -> Option<f64> {
    let (const_acc, coeffs) = decompose_linear_slots_iter(expr)?;
    if const_acc.abs() > 1e-12 || coeffs.len() != n_nodes {
        return None;
    }
    let mut ref_c: Option<f64> = None;
    for (slot, c) in coeffs {
        if !phi_slot_to_node.contains_key(&slot) || c == 0.0 {
            return None;
        }
        match ref_c {
            None => ref_c = Some(c),
            Some(rc) if (c - rc).abs() <= 1e-11 * rc.abs() => {}
            _ => return None,
        }
    }
    ref_c
}

/// Match `const - 0.5 * kappa * (sum phi)^2` potential factor, returning `Some(kappa > 0)`.
pub(super) fn match_soft_sum_potential(
    root: &Expr,
    n_nodes: usize,
    phi_slot_to_node: &BTreeMap<usize, usize>,
) -> Option<f64> {
    let (_const_part, rem) = split_const_and_residual(root);
    let mut scale = 1.0_f64;
    let mut cur = &rem;
    loop {
        match cur {
            Expr::Un(UnOp::Neg, a) => {
                scale = -scale;
                cur = a;
            }
            Expr::Bin(BinOp::Mul, a, b) => {
                if let Some(c) = eval_slot_free_const(a) {
                    scale *= c;
                    cur = b;
                } else if let Some(c) = eval_slot_free_const(b) {
                    scale *= c;
                    cur = a;
                } else {
                    let c1 = match_uniform_phi_sum(a, n_nodes, phi_slot_to_node)?;
                    let c2 = match_uniform_phi_sum(b, n_nodes, phi_slot_to_node)?;
                    let kappa = -2.0 * scale * c1 * c2;
                    return (kappa.is_finite() && kappa > 0.0).then_some(kappa);
                }
            }
            Expr::Bin(BinOp::Div, a, b) => {
                let c = eval_slot_free_const(b)?;
                if !c.is_finite() || c == 0.0 {
                    return None;
                }
                scale /= c;
                cur = a;
            }
            Expr::Un(UnOp::Square | UnOp::PowI(2), inner) => {
                let c = match_uniform_phi_sum(inner, n_nodes, phi_slot_to_node)?;
                let kappa = -2.0 * scale * c * c;
                return (kappa.is_finite() && kappa > 0.0).then_some(kappa);
            }
            _ => return None,
        }
    }
}
