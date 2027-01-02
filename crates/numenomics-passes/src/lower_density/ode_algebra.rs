use super::tensor::{collect_expr_slots, remap_expr_slots};
use super::{LowerCtx, SymTensor};
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{
    ALGEBRA_SOLVER_DEFAULT_F_TOL, ALGEBRA_SOLVER_DEFAULT_MAX_STEPS, ALGEBRA_SOLVER_DEFAULT_REL_TOL,
    DimId, ExprId, ODE_BDF_DEFAULT_ATOL, ODE_BDF_DEFAULT_MAX_STEPS, ODE_BDF_DEFAULT_RTOL,
    ODE_BDF_TWO_POOL, ODE_RK45_DEFAULT_ATOL, ODE_RK45_DEFAULT_MAX_STEPS, ODE_RK45_DEFAULT_RTOL,
    ODE_RK45_LOTKA_VOLTERRA, ODE_RK45_ONE_COMP_MM, ODE_RK45_SIR,
};
use std::collections::{BTreeMap, BTreeSet};

impl LowerCtx<'_> {
    pub(super) fn parse_ode_time_grid_and_tolerances(
        &mut self,
        kernel: &str,
        init_time_t: &SymTensor,
        grid_times_t: &SymTensor,
        tol_args: Option<&[ExprId]>,
    ) -> Result<(f64, Vec<f64>, f64, f64, usize), String> {
        let t0 = init_time_t
            .as_scalar()?
            .as_const()
            .ok_or_else(|| "ODE t0 must be constant".to_owned())?;
        if !t0.is_finite() {
            return Err(format!("{kernel} t0 must be finite, got {t0}"));
        }
        let mut ts = Vec::with_capacity(grid_times_t.data.len());
        let mut prev_t = t0;
        for (i, e) in grid_times_t.data.iter().enumerate() {
            let t = e
                .as_const()
                .ok_or_else(|| "ODE time grid ts must be constant".to_owned())?;
            let valid_order = if i == 0 { t > prev_t } else { t >= prev_t };
            if !(t.is_finite() && valid_order) {
                return Err(format!(
                    "{kernel} ts[{i}]={t} must be finite and {} {prev_t}",
                    if i == 0 {
                        "strictly greater than"
                    } else {
                        "greater than or equal to"
                    }
                ));
            }
            prev_t = t;
            ts.push(t);
        }
        if ts.is_empty() {
            return Err(format!("{kernel} time grid ts must be non-empty"));
        }
        let (rtol, atol, max_steps) = if let Some(tols) = tol_args {
            let rtol = self
                .lower_expr(tols[0])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} rtol must be constant"))?;
            let atol = self
                .lower_expr(tols[1])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} atol must be constant"))?;
            let max_steps_f = self
                .lower_expr(tols[2])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} max_steps must be constant"))?;
            if !rtol.is_finite() || rtol <= 0.0 {
                return Err(format!("{kernel} rtol must be finite and > 0, got {rtol}"));
            }
            if !atol.is_finite() || atol <= 0.0 {
                return Err(format!("{kernel} atol must be finite and > 0, got {atol}"));
            }
            let max_safe = f64::from(u32::MAX);
            if !max_steps_f.is_finite()
                || max_steps_f < 1.0
                || max_steps_f.fract() != 0.0
                || max_steps_f > max_safe
            {
                return Err(format!(
                    "{kernel} max_steps must be a positive integer >= 1, got {max_steps_f}"
                ));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let max_steps = max_steps_f as usize;
            (rtol, atol, max_steps)
        } else if kernel.starts_with("ode_bdf") {
            (
                ODE_BDF_DEFAULT_RTOL,
                ODE_BDF_DEFAULT_ATOL,
                ODE_BDF_DEFAULT_MAX_STEPS,
            )
        } else {
            // Explicit canonical default contract shared with `numenomics-ref`.
            (
                ODE_RK45_DEFAULT_RTOL,
                ODE_RK45_DEFAULT_ATOL,
                ODE_RK45_DEFAULT_MAX_STEPS,
            )
        };
        Ok((t0, ts, rtol, atol, max_steps))
    }

    pub(super) fn parse_algebra_tolerances(
        &mut self,
        kernel: &str,
        tol_args: Option<&[ExprId]>,
    ) -> Result<(f64, f64, usize), String> {
        if let Some(tols) = tol_args {
            let rel_tol = self
                .lower_expr(tols[0])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} rel_tol must be constant"))?;
            let f_tol = self
                .lower_expr(tols[1])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} f_tol must be constant"))?;
            let max_steps_f = self
                .lower_expr(tols[2])?
                .as_scalar()?
                .as_const()
                .ok_or_else(|| format!("{kernel} max_steps must be constant"))?;
            if !rel_tol.is_finite() || rel_tol <= 0.0 {
                return Err(format!(
                    "{kernel} rel_tol must be finite and > 0, got {rel_tol}"
                ));
            }
            if !f_tol.is_finite() || f_tol <= 0.0 {
                return Err(format!(
                    "{kernel} f_tol must be finite and > 0, got {f_tol}"
                ));
            }
            let max_safe = f64::from(u32::MAX);
            if !max_steps_f.is_finite()
                || max_steps_f < 1.0
                || max_steps_f.fract() != 0.0
                || max_steps_f > max_safe
            {
                return Err(format!(
                    "{kernel} max_steps must be a positive integer >= 1, got {max_steps_f}"
                ));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Ok((rel_tol, f_tol, max_steps_f as usize))
        } else {
            Ok((
                ALGEBRA_SOLVER_DEFAULT_REL_TOL,
                ALGEBRA_SOLVER_DEFAULT_F_TOL,
                ALGEBRA_SOLVER_DEFAULT_MAX_STEPS,
            ))
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_ode_user(
        &mut self,
        kernel: &str,
        stiff: bool,
        ode_id: u32,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        if args.len() != 3 && args.len() != 6 {
            return Err(format!(
                "user ODE kernel `{kernel}` expects 3 or 6 args (y0, t0, ts[, rtol, atol, max_steps]), got {}",
                args.len()
            ));
        }
        let y0_t = self.lower_expr(args[0])?;
        let init_time_t = self.lower_expr(args[1])?;
        let grid_times_t = self.lower_expr(args[2])?;
        if y0_t.dims.len() != 1 || grid_times_t.dims.len() != 1 {
            return Err(format!(
                "user ODE kernel `{kernel}` expects 1D y0 and ts tensors, got {:?} and {:?}",
                y0_t.shape, grid_times_t.shape
            ));
        }
        let n_states = y0_t.data.len();
        if n_states == 0 {
            return Err(format!(
                "user ODE kernel `{kernel}` state vector y0 must be non-empty"
            ));
        }
        let ode_def = self
            .model
            .user_ode(ode_id)
            .cloned()
            .ok_or_else(|| format!("missing UserOdeDef id {ode_id} for `{kernel}`"))?;
        if ode_def.stiff != stiff {
            return Err(format!(
                "user ODE kernel `{kernel}` stiffness mismatch against UserOdeDef {ode_id}"
            ));
        }
        let state_dim = y0_t.dims[0];
        let time_dim = grid_times_t.dims[0];
        if state_dim != ode_def.state_dim {
            return Err(format!(
                "user ODE kernel `{kernel}` y0 dim {:?} does not match RHS state dim {:?}",
                state_dim, ode_def.state_dim
            ));
        }
        let tol_args = (args.len() == 6).then(|| &args[3..6]);
        let (t0, ts, rtol, atol, max_steps) =
            self.parse_ode_time_grid_and_tolerances(kernel, &init_time_t, &grid_times_t, tol_args)?;
        let n_times = ts.len();

        // Collect external variables and static-gather overrides referenced by `ode_def.rhs`
        // while shadowing the ODE-local time and state bindings.
        let mut shadowed_dims = BTreeSet::new();
        let mut shadowed_vars = BTreeSet::from([ode_def.time_var, ode_def.state_var]);
        let mut visited_exprs = BTreeSet::new();
        let mut scope_vars = BTreeSet::new();
        let mut raw_overrides = BTreeMap::new();
        self.collect_branch_captures(
            ode_def.rhs,
            &mut shadowed_dims,
            &mut shadowed_vars,
            &mut visited_exprs,
            &mut scope_vars,
            &mut raw_overrides,
            true,
        );

        let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
        let mut captured: Vec<Expr> = Vec::new();
        for t in raw_overrides.values() {
            for e in &t.data {
                collect_expr_slots(e, &mut seen, &mut captured);
            }
        }
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                for e in &t.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
            }
        }
        let slot_map: BTreeMap<usize, usize> = seen
            .into_iter()
            .map(|(outer_s, idx)| (outer_s, 1 + n_states + idx))
            .collect();

        let mut rhs_overrides = BTreeMap::new();
        for (eid, t) in raw_overrides {
            let data = t
                .data
                .iter()
                .map(|e| remap_expr_slots(e, &slot_map))
                .collect();
            rhs_overrides.insert(eid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut rhs_vars = BTreeMap::new();
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                let data = t
                    .data
                    .iter()
                    .map(|e| remap_expr_slots(e, &slot_map))
                    .collect();
                rhs_vars.insert(
                    vid,
                    SymTensor::from_vec(t.dims.clone(), t.shape.clone(), data),
                );
            }
        }
        // Bind ODE-local slots: slot 0 = `t`, slots 1..=n_states = `y`.
        rhs_vars.insert(ode_def.time_var, SymTensor::scalar(Expr::slot(0)));
        rhs_vars.insert(
            ode_def.state_var,
            SymTensor::from_vec(
                vec![ode_def.state_dim],
                vec![n_states],
                (1..=n_states).map(Expr::slot).collect(),
            ),
        );

        let n_params = captured.len();
        let mut rhs_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(1 + n_states + n_params),
            vars: rhs_vars,
            expr_overrides: rhs_overrides,
            plate_indices: self.plate_indices.clone(),
            slice_dims: BTreeMap::new(),
            presliced_dims: self.presliced_dims.clone(),
            unit_u_tensors: BTreeMap::new(),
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
        let rhs_t = rhs_ctx.lower_expr(ode_def.rhs)?;
        if rhs_t.dims != [ode_def.state_dim] || rhs_t.data.len() != n_states {
            return Err(format!(
                "user ODE RHS `{kernel}` expected dims [{:?}] (len {n_states}), got {:?} (len {})",
                ode_def.state_dim,
                rhs_t.dims,
                rhs_t.data.len()
            ));
        }
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            captured.iter().any(|e| e.as_const().is_none()),
        ];
        let out = if stiff {
            let compiled_rhs =
                rhs_ctx
                    .builder
                    .finish_ode_rhs_bdf(n_states, n_params, active, &rhs_t.data)?;
            self.builder.bdf_compiled(
                t0,
                ts,
                rtol,
                atol,
                max_steps,
                &y0_t.data,
                &captured,
                compiled_rhs,
            )?
        } else {
            let compiled_rhs =
                rhs_ctx
                    .builder
                    .finish_ode_rhs(n_states, n_params, active, &rhs_t.data)?;
            self.builder.rk45_compiled(
                t0,
                ts,
                rtol,
                atol,
                max_steps,
                &y0_t.data,
                &captured,
                compiled_rhs,
            )?
        };
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, n_states],
            out,
        ))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_algebra_solver_user(
        &mut self,
        kernel: &str,
        alg_id: u32,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        if args.len() != 1 && args.len() != 4 {
            return Err(format!(
                "algebra solver kernel `{kernel}` expects 1 or 4 args (y_guess[, rel_tol, f_tol, max_steps]), got {}",
                args.len()
            ));
        }
        let guess_t = self.lower_expr(args[0])?;
        if guess_t.dims.len() != 1 {
            return Err(format!(
                "algebra solver kernel `{kernel}` expects 1D y_guess tensor, got {:?}",
                guess_t.shape
            ));
        }
        let n_unknowns = guess_t.data.len();
        if n_unknowns == 0 {
            return Err(format!(
                "algebra solver kernel `{kernel}` initial guess y_guess must be non-empty"
            ));
        }
        let alg_def = self
            .model
            .user_algebra(alg_id)
            .cloned()
            .ok_or_else(|| format!("missing UserAlgebraDef id {alg_id} for `{kernel}`"))?;
        let state_dim = guess_t.dims[0];
        if state_dim != alg_def.state_dim {
            return Err(format!(
                "algebra solver kernel `{kernel}` y_guess dim {:?} does not match residual dim {:?}",
                state_dim, alg_def.state_dim
            ));
        }
        let tol_args = (args.len() == 4).then(|| &args[1..4]);
        let (rel_tol, f_tol, max_steps) = self.parse_algebra_tolerances(kernel, tol_args)?;

        let mut shadowed_dims = BTreeSet::new();
        let mut shadowed_vars = BTreeSet::from([alg_def.state_var]);
        let mut visited_exprs = BTreeSet::new();
        let mut scope_vars = BTreeSet::new();
        let mut raw_overrides = BTreeMap::new();
        self.collect_branch_captures(
            alg_def.residual,
            &mut shadowed_dims,
            &mut shadowed_vars,
            &mut visited_exprs,
            &mut scope_vars,
            &mut raw_overrides,
            true,
        );

        let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
        let mut captured: Vec<Expr> = Vec::new();
        for t in raw_overrides.values() {
            for e in &t.data {
                collect_expr_slots(e, &mut seen, &mut captured);
            }
        }
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                for e in &t.data {
                    collect_expr_slots(e, &mut seen, &mut captured);
                }
            }
        }
        let slot_map: BTreeMap<usize, usize> = seen
            .into_iter()
            .map(|(outer_s, idx)| (outer_s, n_unknowns + idx))
            .collect();

        let mut res_overrides = BTreeMap::new();
        for (eid, t) in raw_overrides {
            let data = t
                .data
                .iter()
                .map(|e| remap_expr_slots(e, &slot_map))
                .collect();
            res_overrides.insert(eid, SymTensor::from_vec(t.dims, t.shape, data));
        }
        let mut res_vars = BTreeMap::new();
        for &vid in &scope_vars {
            if let Some(t) = self.vars.get(&vid) {
                let data = t
                    .data
                    .iter()
                    .map(|e| remap_expr_slots(e, &slot_map))
                    .collect();
                res_vars.insert(
                    vid,
                    SymTensor::from_vec(t.dims.clone(), t.shape.clone(), data),
                );
            }
        }
        // Bind algebra-local slots: slots 0..n_unknowns = `y`.
        res_vars.insert(
            alg_def.state_var,
            SymTensor::from_vec(
                vec![alg_def.state_dim],
                vec![n_unknowns],
                (0..n_unknowns).map(Expr::slot).collect(),
            ),
        );

        let n_params = captured.len();
        let mut res_ctx = Self {
            density: self.density,
            model: self.model,
            dim_sizes: self.dim_sizes,
            builder: self.child_builder(n_unknowns + n_params),
            vars: res_vars,
            expr_overrides: res_overrides,
            plate_indices: self.plate_indices.clone(),
            slice_dims: BTreeMap::new(),
            presliced_dims: self.presliced_dims.clone(),
            unit_u_tensors: BTreeMap::new(),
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
        let res_t = res_ctx.lower_expr(alg_def.residual)?;
        if res_t.dims != [alg_def.state_dim] || res_t.data.len() != n_unknowns {
            return Err(format!(
                "algebra solver residual `{kernel}` expected dims [{:?}] (len {n_unknowns}), got {:?} (len {})",
                alg_def.state_dim,
                res_t.dims,
                res_t.data.len()
            ));
        }
        let active_params = captured.iter().any(|e| e.as_const().is_none());
        let compiled_sys = res_ctx.builder.finish_algebra_system(
            n_unknowns,
            n_params,
            active_params,
            &res_t.data,
        )?;
        let out = self.builder.algebra_solver_compiled(
            rel_tol,
            f_tol,
            max_steps,
            &guess_t.data,
            &captured,
            compiled_sys,
        )?;
        Ok(SymTensor::from_vec(vec![state_dim], vec![n_unknowns], out))
    }

    /// Parses `(y0, t0, ts, theta[, rtol, atol, max_steps])` shared by built-in explicit RK45
    /// ODE kernels (`ode_rk45_lotka_volterra`, `ode_rk45_sir`, `ode_rk45_one_comp_mm`).
    #[allow(clippy::type_complexity)]
    pub(super) fn parse_builtin_rk45_args(
        &mut self,
        kernel: &str,
        args: &[ExprId],
    ) -> Result<
        (
            SymTensor,
            SymTensor,
            DimId,
            DimId,
            f64,
            Vec<f64>,
            f64,
            f64,
            usize,
        ),
        String,
    > {
        if args.len() != 4 && args.len() != 7 {
            return Err(format!(
                "{kernel} expects 4 or 7 args (y0, t0, ts, theta[, rtol, atol, max_steps]), got {}",
                args.len()
            ));
        }
        let y0_t = self.lower_expr(args[0])?;
        let init_time_t = self.lower_expr(args[1])?;
        let grid_times_t = self.lower_expr(args[2])?;
        let params_t = self.lower_expr(args[3])?;
        if y0_t.dims.len() != 1 || grid_times_t.dims.len() != 1 || params_t.dims.len() != 1 {
            return Err(format!(
                "{kernel} expects 1D y0, ts, and theta tensors, got {:?}, {:?}, {:?}",
                y0_t.shape, grid_times_t.shape, params_t.shape
            ));
        }
        let tol_args = (args.len() == 7).then(|| &args[4..7]);
        let (t0, ts, rtol, atol, max_steps) =
            self.parse_ode_time_grid_and_tolerances(kernel, &init_time_t, &grid_times_t, tol_args)?;
        let time_dim = grid_times_t.dims[0];
        let state_dim = y0_t.dims[0];
        Ok((
            y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps,
        ))
    }

    /// Lowers `ode_rk45_lotka_volterra(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// When the 4-argument form omits `(rtol, atol, max_steps)`, uses the explicit canonical
    /// contract [`ODE_RK45_DEFAULT_RTOL`], [`ODE_RK45_DEFAULT_ATOL`], and
    /// [`ODE_RK45_DEFAULT_MAX_STEPS`] shared with `numenomics-ref`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_ode_rk45_lotka_volterra(
        &mut self,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_RK45_LOTKA_VOLTERRA, args)?;
        if y0_t.data.len() != 2 || params_t.data.len() != 4 {
            return Err(format!(
                "{ODE_RK45_LOTKA_VOLTERRA} expects y0 len 2 and theta len 4"
            ));
        }
        let n_times = ts.len();
        // Slots: 0 = t, 1 = u, 2 = v, 3 = alpha, 4 = beta, 5 = gamma, 6 = delta.
        let u = Expr::slot(1);
        let v = Expr::slot(2);
        let alpha = Expr::slot(3);
        let beta = Expr::slot(4);
        let gamma = Expr::slot(5);
        let delta = Expr::slot(6);
        let du = (alpha.clone() - beta.clone() * v.clone()) * u.clone();
        let dv = (-gamma.clone() + delta.clone() * u.clone()) * v.clone();
        // Jacobian wrt [u(0), v(1), alpha(2), beta(3), gamma(4), delta(5)]:
        let jac = vec![
            (0, 0, alpha - beta.clone() * v.clone()),
            (0, 1, -beta * u.clone()),
            (0, 2, u.clone()),
            (0, 3, -(u.clone() * v.clone())),
            (1, 0, delta.clone() * v.clone()),
            (1, 1, -gamma + delta * u.clone()),
            (1, 4, -v.clone()),
            (1, 5, u * v),
        ];
        let out = self.builder.rk45(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            &[du, dv],
            &jac,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, 2],
            out,
        ))
    }

    /// Lowers `ode_rk45_sir(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// - `y0 = [S, I, R]` (len 3), `theta = [beta, gamma, N]` (len 3).
    /// - Enforces `N > 0` via branchless [`UnOp::AssertPosFinite`] so `N <= 0` produces
    ///   non-finite `k1` and clean `OutsideSupport` with zeroed gradient.
    pub(super) fn lower_ode_rk45_sir(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_RK45_SIR, args)?;
        if y0_t.data.len() != 3 || params_t.data.len() != 3 {
            return Err(format!(
                "{ODE_RK45_SIR} expects y0 len 3 and theta len 3, got ({}, {})",
                y0_t.data.len(),
                params_t.data.len()
            ));
        }
        let n_times = ts.len();
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            params_t.data.iter().any(|e| e.as_const().is_none()),
        ];
        // Slots: 0 = t, 1 = S, 2 = I, 3 = R, 4 = beta, 5 = gamma, 6 = N.
        let rhs_builder = self.child_builder(1 + 3 + 3);
        let s = Expr::slot(1);
        let i = Expr::slot(2);
        let beta = Expr::slot(4);
        let gamma = Expr::slot(5);
        let pop = Expr::slot(6);
        let pop_guard = pop.clone().apply(UnOp::AssertPosFinite);
        let infection = beta * s * i.clone() / pop;
        let recovery = gamma * i;
        let ds = pop_guard.clone() - infection.clone();
        let di = pop_guard.clone() + infection - recovery.clone();
        let dr = pop_guard + recovery;
        let compiled_rhs = rhs_builder.finish_ode_rhs(3, 3, active, &[ds, di, dr])?;
        let out = self.builder.rk45_compiled(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            compiled_rhs,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, 3],
            out,
        ))
    }

    /// Lowers `ode_rk45_one_comp_mm(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// Supports both variants matching `numenomics-ref`:
    /// - 2-state autonomous: `y0 = [D, C]` (len 2), `theta = [k_a, K_m, V_m]` (len 3):
    ///   `dD/dt = -k_a * D`, `dC/dt = k_a * D - V_m * C / (K_m + C)`.
    /// - 1-state non-autonomous: `y0 = [C]` (len 1), `theta = [k_a, K_m, V_m, D0]` (len 4):
    ///   `dC/dt = k_a * D0 * exp(-k_a * (t - t0)) - V_m * C / (K_m + C)`.
    ///
    /// Enforces `K_m + C > 0` via branchless [`UnOp::AssertPosFinite`] so violations at `t0`
    /// return `OutsideSupport` (zeroed gradient) and intermediate-stage overshoots trigger
    /// RK45 step-size reduction.
    pub(super) fn lower_ode_rk45_one_comp_mm(
        &mut self,
        args: &[ExprId],
    ) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_RK45_ONE_COMP_MM, args)?;
        let n_states = y0_t.data.len();
        let n_params = params_t.data.len();
        let n_times = ts.len();
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            params_t.data.iter().any(|e| e.as_const().is_none()),
        ];
        let rhs_builder = self.child_builder(1 + n_states + n_params);
        let compiled_rhs = match (n_states, n_params) {
            (2, 3) => {
                // Slots: 0 = t, 1 = D, 2 = C, 3 = k_a, 4 = K_m, 5 = V_m.
                let depot = Expr::slot(1);
                let conc = Expr::slot(2);
                let k_a = Expr::slot(3);
                let k_m = Expr::slot(4);
                let v_m = Expr::slot(5);
                let denom = k_m + conc.clone();
                let denom_guard = denom.clone().apply(UnOp::AssertPosFinite);
                let dd = denom_guard.clone() - k_a.clone() * depot.clone();
                let dc = denom_guard + k_a * depot - v_m * conc / denom;
                rhs_builder.finish_ode_rhs(2, 3, active, &[dd, dc])?
            }
            (1, 4) => {
                // Slots: 0 = t, 1 = C, 2 = k_a, 3 = K_m, 4 = V_m, 5 = D0.
                let t = Expr::slot(0);
                let conc = Expr::slot(1);
                let k_a = Expr::slot(2);
                let k_m = Expr::slot(3);
                let v_m = Expr::slot(4);
                let d0 = Expr::slot(5);
                let denom = k_m + conc.clone();
                let denom_guard = denom.clone().apply(UnOp::AssertPosFinite);
                let absorption = k_a.clone() * d0 * (-(k_a * (t - Expr::c(t0)))).exp();
                let dc = denom_guard + absorption - v_m * conc / denom;
                rhs_builder.finish_ode_rhs(1, 4, active, &[dc])?
            }
            (ny, nt) => {
                return Err(format!(
                    "{ODE_RK45_ONE_COMP_MM} expects (y0 len 2, theta len 3) or (y0 len 1, theta len 4), got ({ny}, {nt})"
                ));
            }
        };
        let out = self.builder.rk45_compiled(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            compiled_rhs,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, n_states],
            out,
        ))
    }

    /// Lowers stiff `ode_bdf_two_pool(y0, t0, ts, theta[, rtol, atol, max_steps])`.
    ///
    /// - `y0 = [C1, C2]` (len 2), `theta = [k1, k2, alpha21[, alpha12]]` (len 3 or 4).
    /// - `dC1/dt = -k1 * C1 + alpha12 * k2 * C2`, `dC2/dt = alpha21 * k1 * C1 - k2 * C2`.
    pub(super) fn lower_ode_bdf_two_pool(&mut self, args: &[ExprId]) -> Result<SymTensor, String> {
        let (y0_t, params_t, time_dim, state_dim, t0, ts, rtol, atol, max_steps) =
            self.parse_builtin_rk45_args(ODE_BDF_TWO_POOL, args)?;
        let n_states = y0_t.data.len();
        let n_params = params_t.data.len();
        if n_states != 2 || (n_params != 3 && n_params != 4) {
            return Err(format!(
                "{ODE_BDF_TWO_POOL} expects y0 len 2 and theta len 3 or 4, got ({n_states}, {n_params})"
            ));
        }
        let n_times = ts.len();
        let active = [
            y0_t.data.iter().any(|e| e.as_const().is_none()),
            params_t.data.iter().any(|e| e.as_const().is_none()),
        ];
        let rhs_builder = self.child_builder(1 + 2 + n_params);
        let c1 = Expr::slot(1);
        let c2 = Expr::slot(2);
        let k1 = Expr::slot(3);
        let k2 = Expr::slot(4);
        let alpha21 = Expr::slot(5);
        let dc1 = if n_params == 4 {
            let alpha12 = Expr::slot(6);
            -(k1.clone() * c1.clone()) + alpha12 * k2.clone() * c2.clone()
        } else {
            -(k1.clone() * c1.clone())
        };
        let dc2 = alpha21 * k1 * c1 - k2 * c2;
        let compiled_rhs = rhs_builder.finish_ode_rhs_bdf(2, n_params, active, &[dc1, dc2])?;
        let out = self.builder.bdf_compiled(
            t0,
            ts,
            rtol,
            atol,
            max_steps,
            &y0_t.data,
            &params_t.data,
            compiled_rhs,
        )?;
        Ok(SymTensor::from_vec(
            vec![time_dim, state_dim],
            vec![n_times, 2],
            out,
        ))
    }
}
