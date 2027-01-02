use super::LowerCtx;
use super::tensor::sum_exprs;
use numenomics_core::special::{HALF_LN_2PI, LN_PI, lgamma};
use numenomics_ir::density_builder::BranchCmp;
use numenomics_ir::graph::{Expr, UnOp};
use std::f64::consts::PI;

impl LowerCtx<'_> {
    /// Overflow-safe, cancellation-free `ln(1 + num / den)` for `num > 0, den > 0` with exact AD.
    pub(super) fn lower_log1p_ratio(&mut self, num: Expr, den: Expr) -> Result<Expr, String> {
        let gt_branch =
            num.clone().ln() - den.clone().ln() + (den.clone() / num.clone()).apply(UnOp::Ln1p);
        let le_branch = (num.clone() / den.clone()).apply(UnOp::Ln1p);
        self.cond_or(BranchCmp::Gt, num, den, gt_branch, le_branch)
    }

    /// Overflow- and cancellation-free `ln(mu * phi / (mu + phi))` for `mu > 0, phi > 0`.
    pub(super) fn lower_log_harmonic_sum(&mut self, mu: Expr, phi: Expr) -> Result<Expr, String> {
        let gt_branch = phi.clone().ln() - (phi.clone() / mu.clone()).apply(UnOp::Ln1p);
        let le_branch = mu.clone().ln() - (mu.clone() / phi.clone()).apply(UnOp::Ln1p);
        self.cond_or(BranchCmp::Gt, mu, phi, gt_branch, le_branch)
    }

    /// Overflow- and underflow-safe `log P(Y = 0) = -phi * ln(1 + mu / phi)` for `NegBinomial2`.
    pub(super) fn lower_nb2_log_p0(&mut self, mu: Expr, phi: Expr) -> Result<Expr, String> {
        let general = self.lower_log1p_ratio(mu.clone(), phi.clone())?;
        let threshold = self.builder.bind(&(Expr::c(1e-16) * phi.clone()))?;
        self.cond_or(BranchCmp::Le, mu.clone(), threshold, -mu, -phi * general)
    }

    /// Asymptotic rising-factorial residual `lgamma(x + phi) - lgamma(phi) - x * ln(phi)`
    /// for `phi > 1e5 * max(x, 1)` (3-term expansion, `< 1e-15` error, zero `phi^2` overflow).
    pub(super) fn nb2_rising_factorial_asym(x: &Expr, phi: &Expr) -> Expr {
        let a = (x.clone() - Expr::c(1.0)) / phi.clone();
        let t1 = Expr::c(0.5) * x.clone() * a.clone();
        let x_over_phi = x.clone() / phi.clone();
        let c2 = (Expr::c(2.0) * x_over_phi.clone() - Expr::c(1.0) / phi.clone()) / Expr::c(6.0);
        let c3 = x_over_phi * (a / Expr::c(6.0));
        t1 * (Expr::c(1.0) - c2 + c3)
    }

    /// Overflow- and cancellation-free `NegBinomial2` log-PMF given precomputed `log_p0`.
    pub(super) fn lower_nb2_log_pmf_with_log_p0(
        &mut self,
        x: Expr,
        mu: Expr,
        phi: Expr,
        log_p0: Expr,
    ) -> Result<Expr, String> {
        if let Some(xv) = x.as_const()
            && xv == 0.0
        {
            return Ok(log_p0);
        }
        let neg_lgamma_xp1 = if let Some(xv) = x.as_const() {
            Expr::c(-lgamma(xv + 1.0))
        } else {
            -(x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
        };
        let log_harm = self.lower_log_harmonic_sum(mu.clone(), phi.clone())?;
        let log1p_phi_over_mu = self.lower_log1p_ratio(phi.clone(), mu)?;
        let rising_asym = if x.as_const().is_some_and(|xv| xv <= 1.0) {
            Expr::c(0.0)
        } else {
            Self::nb2_rising_factorial_asym(&x, &phi)
        };
        let large_phi_lp =
            rising_asym + neg_lgamma_xp1.clone() + x.clone() * log_harm + log_p0.clone();
        let small_phi_lp = ((x.clone() + phi.clone()).apply(UnOp::Lgamma)
            - phi.clone().apply(UnOp::Lgamma))
            + neg_lgamma_xp1
            - x.clone() * log1p_phi_over_mu
            + log_p0;
        let threshold = if let Some(xv) = x.as_const() {
            Expr::c(1e5 * xv.max(1.0))
        } else {
            Expr::c(1e5) * x.fmax(Expr::c(1.0))
        };
        self.cond_or(BranchCmp::Gt, phi, threshold, large_phi_lp, small_phi_lp)
    }

    /// Overflow- and cancellation-free `NegBinomial2Log` log-PMF in log-mean parameterization
    /// (`mu = exp(eta)`), avoiding `log_phi - log_add_exp(eta, log_phi)` and
    /// `lgamma(x + phi) - lgamma(phi)` cancellation while preserving exact reverse-mode AD.
    pub(super) fn lower_nb2_log_pmf_log_mu(
        &mut self,
        x: Expr,
        eta: Expr,
        phi: Expr,
    ) -> Result<Expr, String> {
        let log_phi = self.builder.bind(&phi.clone().ln())?;
        let diff = self.builder.bind(&(eta.clone() - log_phi.clone()))?;
        let log_p0 = self.cond_or(
            BranchCmp::Le,
            diff.clone(),
            Expr::c(-37.0),
            -eta.clone().exp(),
            -phi.clone() * diff.clone().softplus(),
        )?;
        if let Some(xv) = x.as_const()
            && xv == 0.0
        {
            return Ok(log_p0);
        }
        let neg_lgamma_xp1 = if let Some(xv) = x.as_const() {
            Expr::c(-lgamma(xv + 1.0))
        } else {
            -(x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
        };
        let log_harm = self.cond_or(
            BranchCmp::Gt,
            eta.clone(),
            log_phi.clone(),
            log_phi - (-diff.clone()).softplus(),
            eta - diff.clone().softplus(),
        )?;
        let neg_diff_sp = self.builder.bind(&(-diff).softplus())?;
        let threshold = if let Some(xv) = x.as_const() {
            Expr::c(1e5 * xv.max(1.0))
        } else {
            Expr::c(1e5) * x.clone().fmax(Expr::c(1.0))
        };
        if let (Some(pv), Some(tv)) = (phi.as_const(), threshold.as_const()) {
            let core = if pv > tv {
                let rising_asym = if x.as_const().is_some_and(|xv| xv <= 1.0) {
                    Expr::c(0.0)
                } else {
                    Self::nb2_rising_factorial_asym(&x, &phi)
                };
                rising_asym + x * log_harm
            } else {
                ((x.clone() + phi.clone()).apply(UnOp::Lgamma) - phi.apply(UnOp::Lgamma))
                    - x * neg_diff_sp
            };
            return Ok(core + neg_lgamma_xp1 + log_p0);
        }
        // Capture `x` as a column input rather than baking per-observation constants into the
        // branch bytecode so every positive count across a plate fuses into a single batched
        // `CondBranch` (`scalar_count == 0`, O(1) batches regardless of distinct `y[i]` values).
        let captured = [phi.clone(), x, log_harm, neg_diff_sp];
        let s_phi = Expr::slot(0);
        let s_x = Expr::slot(1);
        let s_log_harm = Expr::slot(2);
        let s_neg_diff_sp = Expr::slot(3);
        let large_phi_core =
            Self::nb2_rising_factorial_asym(&s_x, &s_phi) + s_x.clone() * s_log_harm;
        let small_phi_core = ((s_x.clone() + s_phi.clone()).apply(UnOp::Lgamma)
            - s_phi.apply(UnOp::Lgamma))
            - s_x * s_neg_diff_sp;
        let core = self
            .builder
            .cond_branch(
                BranchCmp::Gt,
                phi,
                threshold,
                &captured,
                &[large_phi_core],
                &[small_phi_core],
            )?
            .into_iter()
            .next()
            .unwrap();
        Ok(core + neg_lgamma_xp1 + log_p0)
    }

    /// Navarro-Fuss (2009) small-time / large-time series for `ln f_0(t_star | w)`
    /// (`t_star > 0`, `w in (0, 1)`), exact to `< 1e-15` with full reverse-mode AD.
    pub(super) fn wiener_f0_log_expr(&mut self, t_star: Expr, w: Expr) -> Result<Expr, String> {
        let t_small = self.cond_or(
            BranchCmp::Ge,
            t_star.clone(),
            Expr::c(0.2),
            Expr::c(0.1),
            t_star.clone(),
        )?;
        let t_large = self.cond_or(
            BranchCmp::Lt,
            t_star.clone(),
            Expr::c(0.2),
            Expr::c(0.5),
            t_star.clone(),
        )?;

        let two_t = Expr::c(2.0) * t_small.clone();
        let w2 = w.clone().square();
        let one_minus_w = Expr::c(1.0) - w.clone();

        // Small-time branch (`t_star < 0.2`): 5 paired terms reach `< 1e-30` uniformly.
        let mut small_lo_acc = w.clone();
        for k in 1_u32..=5 {
            let offset = 2.0 * f64::from(k);
            let shifted_neg = Expr::c(offset) - w.clone();
            let log_ratio = (w2.clone() - shifted_neg.square()) / two_t.clone();
            let eps = Expr::c(2.0 * offset) * w.clone() / t_small.clone();
            let pair = (Expr::c(offset) + w.clone()) * (-eps).apply(UnOp::Expm1)
                + Expr::c(2.0) * w.clone();
            small_lo_acc = small_lo_acc + log_ratio.exp() * pair;
        }
        let delta0 = Expr::c(2.0) * one_minus_w.clone() / t_small.clone();
        let mut small_hi_acc = w.clone() * (-(-delta0.clone()).apply(UnOp::Expm1))
            - Expr::c(2.0) * one_minus_w.clone() * (-delta0).exp();
        for k in 1_u32..=5 {
            let kf = f64::from(k);
            let upper = w.clone() + Expr::c(2.0 * kf);
            let log_ratio = (w2.clone() - upper.clone().square()) / two_t.clone();
            let dk = Expr::c(2.0 * (2.0 * kf + 1.0)) * one_minus_w.clone() / t_small.clone();
            let pair = upper * (-(-dk.clone()).apply(UnOp::Expm1))
                - Expr::c(2.0) * one_minus_w.clone() * (-dk).exp();
            small_hi_acc = small_hi_acc + log_ratio.exp() * pair;
        }
        let small_acc = self.cond_or(
            BranchCmp::Le,
            w.clone(),
            Expr::c(0.5),
            small_lo_acc,
            small_hi_acc,
        )?;
        let small_lp =
            Expr::c(-HALF_LN_2PI) - Expr::c(1.5) * t_small.ln() - w2 / two_t + small_acc.ln();

        // Large-time branch (`t_star >= 0.2`): 9 Fourier terms reach `< 1e-26` uniformly.
        let half_pi2 = 0.5 * PI * PI;
        let base_large = Expr::c(half_pi2) * t_large.clone();
        let mut large_lo_terms = Vec::with_capacity(9);
        let mut large_hi_terms = Vec::with_capacity(9);
        for k in 1_u32..=9 {
            let kf = f64::from(k);
            let decay = (Expr::c(-half_pi2 * (kf * kf - 1.0)) * t_large.clone()).exp();
            large_lo_terms.push(
                Expr::c(kf) * (Expr::c(kf * PI) * w.clone()).apply(UnOp::Sin) * decay.clone(),
            );
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            large_hi_terms.push(
                Expr::c(sign * kf)
                    * (Expr::c(kf * PI) * one_minus_w.clone()).apply(UnOp::Sin)
                    * decay,
            );
        }
        let large_acc = self.cond_or(
            BranchCmp::Le,
            w,
            Expr::c(0.5),
            sum_exprs(large_lo_terms),
            sum_exprs(large_hi_terms),
        )?;
        let large_lp = Expr::c(LN_PI) - base_large + large_acc.ln();

        self.cond_or(BranchCmp::Lt, t_star, Expr::c(0.2), small_lp, large_lp)
    }

    /// Lean-backed right-censored two-boundary Wiener first-passage log-survival
    /// `wiener_lccdf(y, alpha, tau, beta, delta) = ln P(T > y)` with full reverse-mode AD
    /// (Lean `NumenomicsPPL.WienerSurvival`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn wiener_lccdf_expr(
        &mut self,
        y: Expr,
        alpha: Expr,
        tau: Expr,
        beta: Expr,
        delta: Expr,
    ) -> Result<Expr, String> {
        let domain_witness = alpha.clone().apply(UnOp::AssertPosFinite)
            + beta.clone().apply(UnOp::AssertPosFinite)
            + (Expr::c(1.0) - beta.clone()).apply(UnOp::AssertPosFinite);
        let safe_alpha = self.cond_or(
            BranchCmp::Le,
            alpha.clone(),
            Expr::c(0.0),
            Expr::c(1.0),
            alpha,
        )?;
        let beta_pos = self.cond_or(
            BranchCmp::Le,
            beta.clone(),
            Expr::c(0.0),
            Expr::c(0.5),
            beta,
        )?;
        let safe_beta = self.cond_or(
            BranchCmp::Ge,
            beta_pos.clone(),
            Expr::c(1.0),
            Expr::c(0.5),
            beta_pos,
        )?;
        let raw_elapsed = y - tau.clone();
        let safe_elapsed = self.cond_or(
            BranchCmp::Le,
            raw_elapsed.clone(),
            Expr::c(0.0),
            Expr::c(1.0),
            raw_elapsed.clone(),
        )?;
        let u = safe_elapsed / safe_alpha.clone().square();
        let mu = delta * safe_alpha;
        let surv_pos = self.wiener_log_survival_expr(u, safe_beta, mu)?;
        let surv = self.cond_or(
            BranchCmp::Le,
            raw_elapsed,
            Expr::c(0.0),
            Expr::c(0.0),
            surv_pos,
        )?;
        let with_tau_guard =
            self.cond_or(BranchCmp::Lt, tau, Expr::c(0.0), Expr::c(f64::NAN), surv)?;
        Ok(with_tau_guard + domain_witness)
    }

    /// Small-time `erfcx` drift-tilt factored series (`u < 0.25`) and overflow-free large-time
    /// shifted spectral series (`u >= 0.25`) for `ln S(u; w, mu)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn wiener_log_survival_expr(
        &mut self,
        u: Expr,
        w: Expr,
        mu: Expr,
    ) -> Result<Expr, String> {
        let u_small = self.cond_or(
            BranchCmp::Ge,
            u.clone(),
            Expr::c(0.25),
            Expr::c(0.1),
            u.clone(),
        )?;
        let u_large = self.cond_or(
            BranchCmp::Lt,
            u.clone(),
            Expr::c(0.25),
            Expr::c(0.5),
            u.clone(),
        )?;

        let one_minus_w = Expr::c(1.0) - w.clone();
        let mu2 = mu.clone().square();
        let m_shift = (-(mu.clone() * w.clone())).fmax(mu.clone() * one_minus_w.clone());

        // --- Small-time branch (u < 0.25): k in -4..=4 reaches < 1e-30 uniformly ---
        let two_u = Expr::c(2.0) * u_small.clone();
        let inv_u = u_small.clone().recip();
        let inv_sqrt_2u = two_u.sqrt().recip();
        let mu_u = mu.clone() * u_small;

        // Exact cancellation-free boundary exponents:
        //   e_up0 = -(1 - w - mu*u)^2 / (2u) <= 0
        //   e_lo0 = -(w + mu*u)^2 / (2u) <= 0
        //   e_lo0 - e_up0 = (0.5 - w - mu*u) / u  (<= -0.5/u when mu*u >= 1 - w)
        //   e_up0 - e_lo0 = (mu*u + w - 0.5) / u  (<= -0.5/u when mu*u <= -w)
        // Computing boundary and shifted image exponents directly from factored squared
        // residuals avoids catastrophic cancellation of `mu*(1-w) - 0.5*mu^2*u - d^2/(2u)`
        // at tiny `u` and huge `|mu|`.
        let a_up0 = (one_minus_w.clone() - mu_u.clone()) * inv_sqrt_2u.clone();
        let a_lo0 = (w.clone() + mu_u.clone()) * inv_sqrt_2u.clone();
        let e_up0 = -a_up0.square();
        let e_lo0 = -a_lo0.square();
        let e_lo_minus_up = (Expr::c(0.5) - w.clone() - mu_u.clone()) * inv_u.clone();
        let e_up_minus_lo = (mu_u.clone() + w.clone() - Expr::c(0.5)) * inv_u.clone();

        let c_shift_pos = self.cond_or(
            BranchCmp::Ge,
            mu_u.clone(),
            one_minus_w.clone(),
            e_up0.clone(),
            Expr::c(0.0),
        )?;
        let c_shift = self.cond_or(
            BranchCmp::Le,
            mu_u.clone(),
            -w.clone(),
            e_lo0.clone(),
            c_shift_pos,
        )?;
        let e_up_shift_pos = self.cond_or(
            BranchCmp::Ge,
            mu_u.clone(),
            one_minus_w.clone(),
            Expr::c(0.0),
            e_up0,
        )?;
        let e_up_shift = self.cond_or(
            BranchCmp::Le,
            mu_u.clone(),
            -w.clone(),
            e_up_minus_lo,
            e_up_shift_pos,
        )?;
        let e_lo_shift_pos = self.cond_or(
            BranchCmp::Ge,
            mu_u.clone(),
            one_minus_w.clone(),
            e_lo_minus_up,
            e_lo0,
        )?;
        let e_lo_shift = self.cond_or(
            BranchCmp::Le,
            mu_u.clone(),
            -w.clone(),
            Expr::c(0.0),
            e_lo_shift_pos,
        )?;

        let mut small_terms = Vec::with_capacity(9);
        for k in -4_i32..=4 {
            let kf = f64::from(k);
            let two_k = 2.0 * kf;
            let d_dir_up = one_minus_w.clone() - Expr::c(two_k);
            let d_dir_lo = -w.clone() - Expr::c(two_k);
            let pref_dir = Expr::c(two_k) * mu.clone();
            // E1_dir(k) - e_up0 = -(d_dir_up^2 - (1-w)^2) / (2u) = -2k(k - (1-w)) / u <= 0
            // E0_dir(k) - e_lo0 = -(d_dir_lo^2 - w^2) / (2u)     = -2k(k + w) / u <= 0
            let delta_e1_dir = if k == 0 {
                Expr::c(0.0)
            } else {
                Expr::c(two_k) * (Expr::c(kf) - one_minus_w.clone()) * inv_u.clone()
            };
            let delta_e0_dir = if k == 0 {
                Expr::c(0.0)
            } else {
                Expr::c(two_k) * (Expr::c(kf) + w.clone()) * inv_u.clone()
            };
            let dir = self.wiener_erfcx_pair_expr(
                d_dir_up,
                d_dir_lo,
                pref_dir,
                delta_e1_dir,
                delta_e0_dir,
                &mu_u,
                &inv_sqrt_2u,
                &e_up_shift,
                &e_lo_shift,
                &c_shift,
            )?;

            let d_img_up = w.clone() + Expr::c(1.0 - two_k);
            let d_img_lo = w.clone() - Expr::c(two_k);
            let pref_img = Expr::c(2.0) * (Expr::c(kf) - w.clone()) * mu.clone();
            // E1_img(k) - e_up0 = -(d_img_up^2 - (1-w)^2) / (2u) = -2(k - 1)(k - w) / u <= 0
            // E0_img(k) - e_lo0 = -(d_img_lo^2 - w^2) / (2u)     = -2k(k - w) / u <= 0
            let delta_e1_img = if k == 1 {
                Expr::c(0.0)
            } else {
                Expr::c(2.0 * (kf - 1.0)) * (Expr::c(kf) - w.clone()) * inv_u.clone()
            };
            let delta_e0_img = if k == 0 {
                Expr::c(0.0)
            } else {
                Expr::c(two_k) * (Expr::c(kf) - w.clone()) * inv_u.clone()
            };
            let img = self.wiener_erfcx_pair_expr(
                d_img_up,
                d_img_lo,
                pref_img,
                delta_e1_img,
                delta_e0_img,
                &mu_u,
                &inv_sqrt_2u,
                &e_up_shift,
                &e_lo_shift,
                &c_shift,
            )?;

            small_terms.push(dir - img);
        }
        let small_lp = c_shift + sum_exprs(small_terms).ln();

        // --- Large-time branch (u >= 0.25): 9 shifted spectral modes reach < 1e-42 ---
        let half_pi2 = 0.5 * PI * PI;
        let exp_lo = (-(mu.clone() * w.clone()) - m_shift.clone()).exp();
        let exp_hi = (mu * one_minus_w.clone() - m_shift.clone()).exp();
        let bracket_odd = exp_lo.clone() + exp_hi.clone();
        let bracket_even = exp_lo - exp_hi;

        let mut large_lo_terms = Vec::with_capacity(9);
        let mut large_hi_terms = Vec::with_capacity(9);
        for k in 1_u32..=9 {
            let kf = f64::from(k);
            let k_pi = kf * PI;
            let decay = (Expr::c(-half_pi2 * (kf * kf - 1.0)) * u_large.clone()).exp();
            let denom = mu2.clone() + Expr::c(k_pi * k_pi);
            let bracket = if k % 2 == 1 {
                bracket_odd.clone()
            } else {
                bracket_even.clone()
            };
            let coeff = (Expr::c(2.0 * k_pi) * bracket * decay) / denom;
            large_lo_terms.push(coeff.clone() * (Expr::c(k_pi) * w.clone()).apply(UnOp::Sin));
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            large_hi_terms.push(
                Expr::c(sign) * coeff * (Expr::c(k_pi) * one_minus_w.clone()).apply(UnOp::Sin),
            );
        }
        let large_acc = self.cond_or(
            BranchCmp::Le,
            w,
            Expr::c(0.5),
            sum_exprs(large_lo_terms),
            sum_exprs(large_hi_terms),
        )?;
        let large_lp = m_shift - Expr::c(0.5) * (mu2 + Expr::c(PI * PI)) * u_large + large_acc.ln();

        self.cond_or(BranchCmp::Lt, u, Expr::c(0.25), small_lp, large_lp)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn wiener_erfcx_pair_expr(
        &mut self,
        d1: Expr,
        d0: Expr,
        pref: Expr,
        delta_e1: Expr,
        delta_e0: Expr,
        mu_u: &Expr,
        inv_sqrt_2u: &Expr,
        e_up_shift: &Expr,
        e_lo_shift: &Expr,
        c_shift: &Expr,
    ) -> Result<Expr, String> {
        let a1 = (d1 - mu_u.clone()) * inv_sqrt_2u.clone();
        let a0 = (d0 - mu_u.clone()) * inv_sqrt_2u.clone();
        let e1 = e_up_shift.clone() - delta_e1;
        let e0 = e_lo_shift.clone() - delta_e0;

        // Match the outer `BranchCmp::Le` (`a1 <= 0.0 -> both_neg`) so `abs_a1 = -a1`
        // preserves the derivative sign at the exact boundary `a1 == 0.0`.
        let abs_a1 = self.cond_or(
            BranchCmp::Le,
            a1.clone(),
            Expr::c(0.0),
            -a1.clone(),
            a1.clone(),
        )?;
        let abs_a0 = self.cond_or(
            BranchCmp::Lt,
            a0.clone(),
            Expr::c(0.0),
            -a0.clone(),
            a0.clone(),
        )?;

        let ln_erfcx_a1 = self.log_erfcx_nonneg_expr(&abs_a1)?;
        let ln_erfcx_a0 = self.log_erfcx_nonneg_expr(&abs_a0)?;

        let t1 = Expr::c(0.5) * (e1 + ln_erfcx_a1).exp();
        let t0 = Expr::c(0.5) * (e0 + ln_erfcx_a0).exp();

        let both_neg = t1.clone() - t0.clone();
        let both_pos = t0.clone() - t1.clone();
        let unit = (pref - c_shift.clone()).exp();
        let straddle = unit - t1 - t0;

        let a1_pos_branch = self.cond_or(BranchCmp::Ge, a0, Expr::c(0.0), both_pos, straddle)?;
        self.cond_or(BranchCmp::Le, a1, Expr::c(0.0), both_neg, a1_pos_branch)
    }

    /// Minimax rational approximation for `ln(erfcx(u))` on `u >= 0` (max error `< 1e-15`).
    pub(super) fn log_erfcx_nonneg_expr(&mut self, u: &Expr) -> Result<Expr, String> {
        const ERFCX_A_P: [f64; 9] = [
            1.0,
            1.644_894_167_916_815_6,
            1.357_243_524_582_673_5,
            6.905_315_841_111_569e-1,
            2.305_832_607_952_547e-1,
            5.022_352_302_755_958_6e-2,
            6.613_662_711_074_36e-3,
            4.091_407_375_353_481e-4,
            2.220_413_458_147_403e-11,
        ];
        const ERFCX_A_Q: [f64; 9] = [
            1.0,
            2.773_273_335_012_319_8,
            3.486_547_380_473_169_7,
            2.603_658_456_353_852,
            1.268_152_411_559_876_8,
            4.145_512_235_991_845e-1,
            8.938_219_950_729_796e-2,
            1.172_236_469_297_103_9e-2,
            7.251_850_400_003_839e-4,
        ];
        const ERFCX_B_P: [f64; 6] = [
            5.641_895_835_477_563e-1,
            1.233_570_565_336_460_2e1,
            8.597_049_790_628_853e1,
            2.210_575_617_120_144_3e2,
            1.780_687_045_242_591_2e2,
            2.023_146_812_434_916_7e1,
        ];
        const ERFCX_B_Q: [f64; 6] = [
            1.0,
            2.236_446_898_894_303e1,
            1.628_109_745_727_461_5e2,
            4.583_214_620_679_570_4e2,
            4.580_419_416_299_085e2,
            1.091_740_840_856_488_7e2,
        ];

        let horner = |coeffs: &[f64], x: &Expr| -> Expr {
            let mut acc = Expr::c(*coeffs.last().unwrap_or(&0.0));
            for &c in coeffs[..coeffs.len() - 1].iter().rev() {
                acc = acc * x.clone() + Expr::c(c);
            }
            acc
        };

        let u = self.builder.bind(u)?;
        let small_lp = (horner(&ERFCX_A_P, &u) / horner(&ERFCX_A_Q, &u)).ln();
        let s = (Expr::c(1.0) / u.clone()).square();
        let large_lp = (horner(&ERFCX_B_P, &s) / horner(&ERFCX_B_Q, &s)).ln() - u.clone().ln();
        self.cond_or(BranchCmp::Lt, u, Expr::c(4.0), small_lp, large_lp)
    }

    /// Evaluates `bessel_ive(v, x) = exp(-|x|) * I_v(x)` for a statically constant integer order `v`.
    pub(super) fn bessel_ive_expr(v: &Expr, x: &Expr) -> Result<Expr, String> {
        let Some(cv) = v.as_const() else {
            return Err(
                "MapOp::BesselIve requires a statically constant integer order `v`".to_owned(),
            );
        };
        if !cv.is_finite() || cv.fract() != 0.0 || cv.abs() > 10_000.0 {
            return Err(format!(
                "MapOp::BesselIve requires a finite integer order `v` in [-10000, 10000], got {cv}"
            ));
        }
        #[allow(clippy::cast_possible_truncation)]
        let n = cv as i32;
        if let Some(cx) = x.as_const() {
            return Ok(Expr::c(numenomics_core::special::bessel_ive_int(n, cx)));
        }
        Ok(x.clone().apply(UnOp::BesselIve(n)))
    }

    /// Evaluates full-domain `erfcx(x) = exp(x^2) * erfc(x)` with exact AD (`< 1e-15`).
    pub(super) fn erfcx_expr(&mut self, x: &Expr) -> Result<Expr, String> {
        let x = self.builder.bind(x)?;
        // Guard branch inputs with `cond_or` (not `fmax`, whose tie subgradient 0.5 at x=0
        // would halve first/second derivatives at the origin).
        let u_pos = self.cond_or(
            BranchCmp::Ge,
            x.clone(),
            Expr::c(0.0),
            x.clone(),
            Expr::c(0.0),
        )?;
        let pos_val = self.log_erfcx_nonneg_expr(&u_pos)?.exp();
        let u_neg = self.cond_or(
            BranchCmp::Lt,
            x.clone(),
            Expr::c(0.0),
            -x.clone(),
            Expr::c(0.0),
        )?;
        let neg_erfcx_abs = self.log_erfcx_nonneg_expr(&u_neg)?.exp();
        let neg_val = Expr::c(2.0) * x.clone().square().exp() - neg_erfcx_abs;
        self.cond_or(BranchCmp::Ge, x, Expr::c(0.0), pos_val, neg_val)
    }

    /// Evaluates `ln I_0(kappa)` for `kappa >= 0` with full AD accuracy (`< 1e-14`).
    pub(super) fn log_bessel_i0_expr(&mut self, kappa: Expr) -> Result<Expr, String> {
        // I_0 is an even function: I_0(-x) = I_0(x). Bind |x| so both positive and
        // negative arguments use the exact small/asymptotic branches and signed AD.
        let ax = self.builder.bind(&kappa.clone().apply(UnOp::Abs))?;
        let horner = |coeffs: &[f64], x: &Expr| -> Expr {
            let mut acc = Expr::c(*coeffs.last().unwrap_or(&0.0));
            for &c in coeffs[..coeffs.len() - 1].iter().rev() {
                acc = acc * x.clone() + Expr::c(c);
            }
            acc
        };

        // Small-argument power series on [0, 20]: I_0(x) = sum_{k=0}^{44} (x^2 / 4)^k / (k!)^2.
        // Use `kappa.square()` directly (not `ax.square()`) so C^infinity 1st/2nd derivatives
        // at kappa = 0 are preserved instead of being zeroed by `abs'(0) = 0`.
        let mut small_coeffs = [0.0_f64; 45];
        small_coeffs[0] = 1.0;
        for k in 1_usize..small_coeffs.len() {
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            small_coeffs[k] = small_coeffs[k - 1] / (kf * kf);
        }
        let half_sq = Expr::c(0.25) * kappa.square();
        let small_lp = horner(&small_coeffs, &half_sq).ln();

        // Large-argument asymptotic expansion on (20, +inf):
        // ln I_0(x) = |x| - 0.5 ln(2*pi*|x|) + ln(sum_{k=0}^{16} a_k / |x|^k).
        let mut large_coeffs = [0.0_f64; 17];
        large_coeffs[0] = 1.0;
        for k in 1_usize..large_coeffs.len() {
            #[allow(clippy::cast_precision_loss)]
            let kf = k as f64;
            let odd = 2.0 * kf - 1.0;
            large_coeffs[k] = large_coeffs[k - 1] * (odd * odd) / (8.0 * kf);
        }
        let inv = Expr::c(1.0) / ax.clone();
        let large_lp = ax.clone() - Expr::c(HALF_LN_2PI) - Expr::c(0.5) * ax.clone().ln()
            + horner(&large_coeffs, &inv).ln();

        self.cond_or(BranchCmp::Le, ax, Expr::c(20.0), small_lp, large_lp)
    }
}
