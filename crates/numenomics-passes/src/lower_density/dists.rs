use super::tensor::{expr_contains_nonfinite_const, sum_exprs};
use super::{LowerCtx, WitnessAccum};
use numenomics_core::special::{HALF_LN_2PI, LN_PI, lgamma};
use numenomics_ir::density_builder::{BranchCmp, packed_lower_idx};
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{Bounds, DistFamily, DistModifier, ExprId};
use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

impl LowerCtx<'_> {
    /// Branchless overflow-free `ln(1 + z^2)` via fused [`UnOp::Log1pSq`]
    /// (pudding `cauchy_log1p_large_z_recip`).
    pub(super) fn lower_log1p_sq(z: Expr) -> Expr {
        z.apply(UnOp::Log1pSq)
    }

    /// Branchless overflow-free `ln(1 + z^2 / nu)` for `nu > 0` via fused [`BinOp::Log1pSqDiv`].
    pub(super) fn lower_log1p_sq_div(z: Expr, nu: Expr) -> Expr {
        z.log1p_sq_div(nu)
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_scalar_dist_expr(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
        unit_u: Option<Expr>,
    ) -> Result<Expr, String> {
        match family {
            DistFamily::Cauchy => {
                let z = (x - args[0].clone()) / args[1].clone();
                let tail = Self::lower_log1p_sq(z);
                Ok(Expr::c(-LN_PI) - args[1].clone().ln() - tail)
            }
            DistFamily::HalfCauchy => {
                let z = x / args[0].clone();
                let tail = Self::lower_log1p_sq(z);
                Ok(Expr::c(LN_2 - LN_PI) - args[0].clone().ln() - tail)
            }
            DistFamily::StudentT => {
                let (nu, mu, s) = (args[0].clone(), args[1].clone(), args[2].clone());
                let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
                let half_nu = Expr::c(0.5) * nu.clone();
                let z = (x - mu) / s.clone();
                let tail = Self::lower_log1p_sq_div(z, nu.clone());
                Ok(half_p1.clone().apply(UnOp::Lgamma)
                    - half_nu.apply(UnOp::Lgamma)
                    - Expr::c(0.5 * LN_PI)
                    - Expr::c(0.5) * nu.ln()
                    - s.ln()
                    - half_p1 * tail)
            }
            DistFamily::HalfStudentT => {
                let (nu, s) = (args[0].clone(), args[1].clone());
                let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
                let half_nu = Expr::c(0.5) * nu.clone();
                let z = x / s.clone();
                let tail = Self::lower_log1p_sq_div(z, nu.clone());
                Ok(
                    Expr::c(LN_2 - 0.5 * LN_PI) + half_p1.clone().apply(UnOp::Lgamma)
                        - half_nu.apply(UnOp::Lgamma)
                        - Expr::c(0.5) * nu.ln()
                        - s.ln()
                        - half_p1 * tail,
                )
            }
            DistFamily::ExGaussian => {
                let (mu, sigma, beta) = (args[0].clone(), args[1].clone(), args[2].clone());
                let safe_sigma = self.cond_or(
                    BranchCmp::Le,
                    sigma.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    sigma,
                )?;
                let safe_beta = self.cond_or(
                    BranchCmp::Le,
                    beta.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    beta,
                )?;
                let z = self.builder.bind(&((x - mu) / safe_sigma.clone()))?;
                let k = self.builder.bind(&(safe_sigma / safe_beta.clone()))?;
                let u = self
                    .builder
                    .bind(&((k.clone() - z.clone()) * Expr::c(FRAC_1_SQRT_2)))?;
                let u_nonneg = self.cond_or(
                    BranchCmp::Lt,
                    u.clone(),
                    Expr::c(0.0),
                    Expr::c(0.0),
                    u.clone(),
                )?;
                let ln_erfcx = self.log_erfcx_nonneg_expr(&u_nonneg)?;
                let pos_lp = -(Expr::c(2.0) * safe_beta.clone()).ln()
                    - Expr::c(0.5) * z.clone().square()
                    + ln_erfcx;
                let neg_lp = -safe_beta.ln() + Expr::c(0.5) * k.clone().square()
                    - k.clone() * z.clone()
                    + (z - k).normal_lcdf();
                self.cond_or(BranchCmp::Ge, u, Expr::c(0.0), pos_lp, neg_lp)
            }
            DistFamily::GenExtremeValue => {
                let (mu, sigma, xi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let safe_sigma = self.cond_or(
                    BranchCmp::Le,
                    sigma.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    sigma,
                )?;
                let z = self.builder.bind(&((x - mu) / safe_sigma.clone()))?;
                let ez = (-z.clone()).exp();
                let z2 = z.clone().square();
                let gumbel_lp = -safe_sigma.clone().ln() - z.clone() - ez.clone()
                    + xi.clone() * (Expr::c(0.5) * z2.clone() - z.clone() - Expr::c(0.5) * z2 * ez);
                let xi_abs = self.builder.bind(&xi.clone().abs())?;
                let xi_nz = self.cond_or(
                    BranchCmp::Lt,
                    xi_abs.clone(),
                    Expr::c(1e-8),
                    Expr::c(1.0),
                    xi,
                )?;
                let scaled_z = xi_nz.clone() * z;
                let t = Expr::c(1.0) + scaled_z.clone();
                let lt = scaled_z.apply(UnOp::Ln1p);
                let gen_body = -safe_sigma.ln()
                    - (Expr::c(1.0) + Expr::c(1.0) / xi_nz.clone()) * lt.clone()
                    - (-lt / xi_nz).exp();
                let gen_lp =
                    self.guard_outside_neg_inf(BranchCmp::Le, t, Expr::c(0.0), gen_body)?;
                self.cond_or(BranchCmp::Lt, xi_abs, Expr::c(1e-8), gumbel_lp, gen_lp)
            }
            DistFamily::VonMises => {
                let (mu, kappa) = (args[0].clone(), args[1].clone());
                let kappa_nonneg = self.cond_or(
                    BranchCmp::Lt,
                    kappa.clone(),
                    Expr::c(0.0),
                    Expr::c(0.0),
                    kappa.clone(),
                )?;
                let log_i0 = self.log_bessel_i0_expr(kappa_nonneg)?;
                Ok(Expr::c(-2.0 * HALF_LN_2PI) - log_i0 + kappa * (x - mu).apply(UnOp::Cos))
            }
            DistFamily::Wiener => {
                let (alpha, tau, beta, delta) = (
                    args[0].clone(),
                    args[1].clone(),
                    args[2].clone(),
                    args[3].clone(),
                );
                let safe_alpha = self.cond_or(
                    BranchCmp::Le,
                    alpha.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    alpha,
                )?;
                let raw_elapsed = x - tau;
                let safe_elapsed = self.cond_or(
                    BranchCmp::Le,
                    raw_elapsed.clone(),
                    Expr::c(0.0),
                    Expr::c(1.0),
                    raw_elapsed,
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
                let t_star = self
                    .builder
                    .bind(&(safe_elapsed.clone() / safe_alpha.clone().square()))?;
                let w = self.builder.bind(&(Expr::c(1.0) - safe_beta))?;
                let log_f0 = self.wiener_f0_log_expr(t_star, w.clone())?;
                Ok(log_f0 + delta.clone() * safe_alpha.clone() * w
                    - Expr::c(0.5) * delta.square() * safe_elapsed
                    - Expr::c(2.0) * safe_alpha.ln())
            }
            DistFamily::Beta => {
                let (a, b) = (args[0].clone(), args[1].clone());
                let (ln_x, ln_1mx) = if let Some(u) = unit_u {
                    (-(-u.clone()).softplus(), -u.softplus())
                } else {
                    (x.clone().ln(), (-x).apply(UnOp::Ln1p))
                };
                // Exact graph-node identity simplification for Beta-proportion regression
                // `beta(kappa * p, kappa * (1 - p))`: hoists `lgamma(kappa)` outside observation
                // plates ONLY when both `p` terms are the exact same hash-consed DAG node.
                // Both `a` and `b` still pass through `AssertPosFinite` and `-lgamma(a) - lgamma(b)`.
                let a_plus_b = self
                    .builder
                    .complement_mul_sum(&a, &b)?
                    .unwrap_or_else(|| a.clone() + b.clone());
                Ok(a_plus_b.apply(UnOp::Lgamma)
                    - a.clone().apply(UnOp::Lgamma)
                    - b.clone().apply(UnOp::Lgamma)
                    + (a - Expr::c(1.0)) * ln_x
                    + (b - Expr::c(1.0)) * ln_1mx)
            }
            DistFamily::BetaProportion => {
                let (mu, kappa) = (args[0].clone(), args[1].clone());
                let (ln_x, ln_1mx) = if let Some(u) = unit_u {
                    (-(-u.clone()).softplus(), -u.softplus())
                } else {
                    (x.clone().ln(), (-x).apply(UnOp::Ln1p))
                };
                let alpha = self.builder.bind(&(mu.clone() * kappa.clone()))?;
                let beta = self.builder.bind(&((Expr::c(1.0) - mu) * kappa.clone()))?;
                Ok(kappa.apply(UnOp::Lgamma)
                    - alpha.clone().apply(UnOp::Lgamma)
                    - beta.clone().apply(UnOp::Lgamma)
                    + (alpha - Expr::c(1.0)) * ln_x
                    + (beta - Expr::c(1.0)) * ln_1mx)
            }
            DistFamily::Pareto => {
                let (m, alpha) = (args[0].clone(), args[1].clone());
                let log_ratio = self.pareto_log_ratio_expr(&x, &m)?;
                Ok(alpha.clone().ln() - m.ln() - (alpha + Expr::c(1.0)) * log_ratio)
            }
            DistFamily::Gumbel => {
                let (mu, beta) = (args[0].clone(), args[1].clone());
                let z = self.builder.bind(&((x - mu) / beta.clone()))?;
                let body = -(z.clone() + (-z.clone()).exp()) - beta.ln();
                self.cond_or(
                    BranchCmp::Ge,
                    z,
                    Expr::c(-f64::MAX.ln()),
                    body,
                    Expr::c(f64::NEG_INFINITY),
                )
            }
            DistFamily::ZeroInflatedPoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let log_1m_theta = self.builder.bind(&(-theta.clone()).apply(UnOp::Ln1p))?;
                let zero_lp = theta
                    .ln()
                    .log_add_exp(log_1m_theta.clone() - lambda.clone());
                let pos_lp = log_1m_theta + x.clone() * lambda.clone().ln()
                    - lambda
                    - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            DistFamily::NegBinomial2 => {
                if let Some(yv) = x.as_const()
                    && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
                {
                    return Err(format!(
                        "neg_binomial_2 observation must be a non-negative integer, got {yv}"
                    ));
                }
                let (mu, phi) = (args[0].clone(), args[1].clone());
                let log_p0 = self.lower_nb2_log_p0(mu.clone(), phi.clone())?;
                self.lower_nb2_log_pmf_with_log_p0(x, mu, phi, log_p0)
            }
            DistFamily::NegBinomial2Log => {
                if let Some(yv) = x.as_const()
                    && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
                {
                    return Err(format!(
                        "neg_binomial_2_log observation must be a non-negative integer, got {yv}"
                    ));
                }
                let (eta, phi) = (args[0].clone(), args[1].clone());
                self.lower_nb2_log_pmf_log_mu(x, eta, phi)
            }
            DistFamily::ZeroInflatedNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let log_1m_theta = self.builder.bind(&(-theta.clone()).apply(UnOp::Ln1p))?;
                let log_p0 = self.lower_nb2_log_p0(mu.clone(), phi.clone())?;
                let zero_lp = theta
                    .ln()
                    .log_add_exp(log_1m_theta.clone() + log_p0.clone());
                if x.as_const().is_some_and(|xv| xv <= 0.0) {
                    return Ok(zero_lp);
                }
                let nb2_lp = self.lower_nb2_log_pmf_with_log_p0(x.clone(), mu, phi, log_p0)?;
                let pos_lp = log_1m_theta + nb2_lp;
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            DistFamily::HurdlePoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let zero_lp = theta.clone().ln();
                let log_1m_p0 = Expr::c(0.0).log_diff_exp(-lambda.clone());
                let pos_lp = (-theta).apply(UnOp::Ln1p) + x.clone() * lambda.clone().ln()
                    - lambda
                    - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                    - log_1m_p0;
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            DistFamily::HurdleNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let zero_lp = theta.clone().ln();
                if x.as_const().is_some_and(|xv| xv <= 0.0) {
                    return Ok(zero_lp);
                }
                let log_p0 = self.lower_nb2_log_p0(mu.clone(), phi.clone())?;
                let log_1m_p0 = Expr::c(0.0).log_diff_exp(log_p0.clone());
                let nb2_lp = self.lower_nb2_log_pmf_with_log_p0(x.clone(), mu, phi, log_p0)?;
                let pos_lp = (-theta).apply(UnOp::Ln1p) + (nb2_lp - log_1m_p0);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), zero_lp, pos_lp)
            }
            _ => scalar_dist_expr(family, x, args, unit_u),
        }
    }
}

impl LowerCtx<'_> {
    pub(super) fn emit_modified_scalar_lp(
        &mut self,
        lp: Expr,
        modifier: Option<&DistModifier>,
    ) -> Result<(), String> {
        let final_lp = if let Some(w_expr) = modifier.and_then(DistModifier::weight_expr) {
            let w = self.lower_expr(w_expr)?.as_scalar()?.clone();
            if self.has_mi_nonfinite_data && expr_contains_nonfinite_const(&w) {
                return Err("non-finite weight in distribution modifier".to_owned());
            }
            if let Some(wv) = w.as_const() {
                if !wv.is_finite() || wv < 0.0 {
                    Expr::c(f64::NEG_INFINITY)
                } else if wv > 0.0 {
                    // Finite `w > 0` preserves `-inf` and `NaN` (`AssertPosFinite`) identically.
                    w * lp
                } else {
                    // Constant `w == 0`: preserve support/parameter guards inside `lp`.
                    let lp = self.builder.bind(&lp)?;
                    let ninf = Expr::c(f64::NEG_INFINITY);
                    self.guard_outside_neg_inf(BranchCmp::Le, lp.clone(), ninf, w * lp)?
                }
            } else {
                let lp = self.builder.bind(&lp)?;
                let ninf = Expr::c(f64::NEG_INFINITY);
                // Guard `-inf` ahead of `w * lp` so dynamic `w == 0` cannot fold
                // away support/parameter guards inside `lp` (use `Le`, not `Eq`, since
                // `-inf - -inf` is NaN).
                let weighted =
                    self.guard_outside_neg_inf(BranchCmp::Le, lp.clone(), ninf, w.clone() * lp)?;
                self.guard_outside_neg_inf(BranchCmp::Lt, w, Expr::c(0.0), weighted)?
            }
        } else {
            lp
        };
        if final_lp.as_const().is_some_and(|v| !v.is_finite()) {
            self.always_outside_support = true;
            return Ok(());
        }
        let bound = self.builder.bind(&final_lp)?;
        self.builder.add_log_density(&bound)
    }

    pub(super) fn mv_normal_chol_expr(
        &mut self,
        n: usize,
        y: &[Expr],
        mu: &[Expr],
        l_packed: &[Expr],
    ) -> Result<Expr, String> {
        if mu.len() != n && mu.len() != 1 {
            return Err(format!(
                "mv_normal mean len {} incompatible with dim {n}",
                mu.len()
            ));
        }
        let mut witnesses = WitnessAccum::default();
        for i in 0..n {
            witnesses.push(self.witness_pos_finite(&l_packed[packed_lower_idx(i, i)])?);
        }
        if witnesses.outside {
            return Ok(Expr::c(f64::NEG_INFINITY));
        }
        let diff: Vec<Expr> = (0..n)
            .map(|i| {
                let mu_i = if mu.len() == 1 { &mu[0] } else { &mu[i] };
                y[i].clone() - mu_i.clone()
            })
            .collect();
        let z = self.builder.solve_lower(n, l_packed, &diff)?;
        let quad = sum_exprs(z.into_iter().map(Expr::square).collect());
        let log_det = sum_exprs(
            (0..n)
                .map(|i| l_packed[packed_lower_idx(i, i)].clone().ln())
                .collect(),
        );
        #[allow(clippy::cast_precision_loss)]
        let lp =
            witnesses.apply(Expr::c(-0.5) * quad - log_det - Expr::c((n as f64) * HALF_LN_2PI));
        self.builder.bind(&lp)
    }

    /// Tail-stable `log F_Cauchy(z)` via reciprocal symmetry `atan(u) + atan(1/u) = pi / 2`:
    /// - `|z| <= 1`: `log(0.5 + atan(z) / pi)` (no cancellation, `F(z) in [1/4, 3/4]`)
    /// - `z < -1`: `log(atan(-1 / z)) - log(pi)` (vanishing tail, no underflow or cancellation)
    /// - `z > 1`: `log1p(-atan(1 / z) / pi)` (near-1 tail, no cancellation)
    ///
    /// Guarded with `cond_or` so each branch only executes in its own domain (no untaken
    /// `1/0` or `log(0)` evaluation or AD adjoint contamination).
    pub(super) fn cauchy_lcdf_expr(&mut self, z: &Expr) -> Result<Expr, String> {
        let z = self.builder.bind(z)?;
        let inv_pi = Expr::c(1.0 / PI);
        let mid = (Expr::c(0.5) + z.clone().apply(UnOp::Atan) * inv_pi.clone()).ln();
        let neg_tail = (-z.clone()).apply(UnOp::Recip).apply(UnOp::Atan).ln() - Expr::c(PI.ln());
        let pos_tail =
            (-(z.clone().apply(UnOp::Recip).apply(UnOp::Atan) * inv_pi)).apply(UnOp::Ln1p);
        let mid_only = self.cond_or(
            BranchCmp::Gt,
            z.clone().abs(),
            Expr::c(1.0),
            Expr::c(0.0),
            mid,
        )?;
        let neg_or_mid =
            self.cond_or(BranchCmp::Lt, z.clone(), Expr::c(-1.0), neg_tail, mid_only)?;
        self.cond_or(BranchCmp::Gt, z, Expr::c(1.0), pos_tail, neg_or_mid)
    }

    /// Tail-stable `log F_Laplace(z)` and `log S_Laplace(z)` with `cond_or` branch isolation
    /// so `exp(+|z|)` never overflows on untaken branches.
    pub(super) fn laplace_lcdf_expr(&mut self, z: &Expr) -> Result<Expr, String> {
        let z = self.builder.bind(z)?;
        let neg_half = Expr::c(-LN_2) + z.clone();
        let pos_half = (Expr::c(-0.5) * (-z.clone()).exp()).apply(UnOp::Ln1p);
        self.cond_or(BranchCmp::Le, z, Expr::c(0.0), neg_half, pos_half)
    }

    /// Natural support classification for support-aware CDF/CCDF clamping.
    pub(super) fn family_cdf_support(family: DistFamily, args: &[Expr]) -> Option<CdfSupport> {
        match family {
            DistFamily::Normal
            | DistFamily::StudentT
            | DistFamily::Cauchy
            | DistFamily::Laplace
            | DistFamily::Logistic
            | DistFamily::Gumbel => Some(CdfSupport::Unbounded),
            DistFamily::HalfNormal
            | DistFamily::HalfCauchy
            | DistFamily::HalfStudentT
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::Frechet
            | DistFamily::Gompertz => Some(CdfSupport::LowerBounded(Expr::c(0.0))),
            DistFamily::Pareto => Some(CdfSupport::LowerBounded(args[0].clone())),
            DistFamily::ShiftedLogNormal => Some(CdfSupport::LowerBounded(args[2].clone())),
            DistFamily::Beta | DistFamily::BetaProportion => {
                Some(CdfSupport::Bounded(Expr::c(0.0), Expr::c(1.0)))
            }
            DistFamily::Uniform => Some(CdfSupport::Bounded(args[0].clone(), args[1].clone())),
            DistFamily::Poisson
            | DistFamily::NegBinomial2
            | DistFamily::ZeroInflatedPoisson
            | DistFamily::ZeroInflatedNegBinomial
            | DistFamily::HurdlePoisson
            | DistFamily::HurdleNegBinomial => Some(CdfSupport::DiscreteNonNeg),
            DistFamily::Binomial => Some(CdfSupport::DiscreteBounded(args[0].clone())),
            _ => None,
        }
    }

    /// Raw `log F(x)` assuming `x` is strictly inside the family's open natural support
    /// (or for discrete families, `x` is integer `k >= 0` and for `Binomial`, `k < n`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn scalar_dist_lcdf_raw(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        match family {
            DistFamily::Normal => Ok(((x - args[0].clone()) / args[1].clone()).normal_lcdf()),
            DistFamily::HalfNormal => {
                let z = self.builder.bind(&(x / args[0].clone()))?;
                let small = (z.clone() * Expr::c(FRAC_1_SQRT_2)).apply(UnOp::Erf).ln();
                let large = Expr::c(0.0).log_diff_exp(Expr::c(LN_2) + (-z.clone()).normal_lcdf());
                self.cond_or(BranchCmp::Lt, z, Expr::c(1.0), small, large)
            }
            DistFamily::StudentT => {
                self.builder
                    .student_t_lccdf(-x, args[0].clone(), -args[1].clone(), args[2].clone())
            }
            DistFamily::HalfStudentT => {
                self.builder
                    .half_student_t_lcdf(x, args[0].clone(), args[1].clone())
            }
            DistFamily::Cauchy => {
                let z = (x - args[0].clone()) / args[1].clone();
                self.cauchy_lcdf_expr(&z)
            }
            DistFamily::HalfCauchy => {
                let z = self.builder.bind(&(x / args[0].clone()))?;
                let two_over_pi = Expr::c(2.0 / PI);
                let small = (z.clone().apply(UnOp::Atan) * two_over_pi.clone()).ln();
                let large = (-(z.clone().apply(UnOp::Recip).apply(UnOp::Atan) * two_over_pi))
                    .apply(UnOp::Ln1p);
                self.cond_or(BranchCmp::Le, z, Expr::c(1.0), small, large)
            }
            DistFamily::Laplace => {
                let z = (x - args[0].clone()) / args[1].clone();
                self.laplace_lcdf_expr(&z)
            }
            DistFamily::Uniform => {
                Ok(((x - args[0].clone()) / (args[1].clone() - args[0].clone())).ln())
            }
            DistFamily::Exponential => {
                let neg_rx = -(args[0].clone() * x);
                Ok(Expr::c(0.0).log_diff_exp(neg_rx))
            }
            DistFamily::Gamma => self
                .builder
                .log_gamma_p(args[0].clone(), args[1].clone() * x),
            DistFamily::InvGamma => self
                .builder
                .log_gamma_q(args[0].clone(), args[1].clone() / x),
            DistFamily::Beta => self
                .builder
                .log_inc_beta(args[0].clone(), args[1].clone(), x),
            DistFamily::BetaProportion => {
                let alpha = args[0].clone() * args[1].clone();
                let beta = (Expr::c(1.0) - args[0].clone()) * args[1].clone();
                self.builder.log_inc_beta(alpha, beta, x)
            }
            DistFamily::Logistic => {
                let z = (x - args[0].clone()) / args[1].clone();
                Ok(-(-z).softplus())
            }
            DistFamily::Gumbel => {
                let z = self
                    .builder
                    .bind(&((x - args[0].clone()) / args[1].clone()))?;
                self.cond_or(
                    BranchCmp::Ge,
                    z.clone(),
                    Expr::c(-f64::MAX.ln()),
                    -(-z).exp(),
                    Expr::c(f64::NEG_INFINITY),
                )
            }
            DistFamily::ZeroInflatedPoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let p_lcdf = self.builder.log_gamma_q(x + Expr::c(1.0), lambda)?;
                Ok(theta
                    .clone()
                    .ln()
                    .log_add_exp((-theta).apply(UnOp::Ln1p) + p_lcdf))
            }
            DistFamily::ZeroInflatedNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let p_lcdf =
                    self.builder
                        .log_inc_beta_ratio(phi.clone(), x + Expr::c(1.0), phi, mu)?;
                Ok(theta
                    .clone()
                    .ln()
                    .log_add_exp((-theta).apply(UnOp::Ln1p) + p_lcdf))
            }
            DistFamily::HurdlePoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let p_lccdf = self
                    .builder
                    .log_gamma_p(x.clone() + Expr::c(1.0), lambda.clone())?;
                let lccdf = (-theta.clone()).apply(UnOp::Ln1p) + p_lccdf
                    - Expr::c(0.0).log_diff_exp(-lambda);
                let pos_lcdf = Expr::c(0.0).log_diff_exp(lccdf);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), theta.ln(), pos_lcdf)
            }
            DistFamily::HurdleNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let p_lccdf = self.builder.log_inc_beta_ratio(
                    x.clone() + Expr::c(1.0),
                    phi.clone(),
                    mu.clone(),
                    phi.clone(),
                )?;
                let log_p0 = self.lower_nb2_log_p0(mu, phi)?;
                let lccdf = (-theta.clone()).apply(UnOp::Ln1p) + p_lccdf
                    - Expr::c(0.0).log_diff_exp(log_p0);
                let pos_lcdf = Expr::c(0.0).log_diff_exp(lccdf);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), theta.ln(), pos_lcdf)
            }
            DistFamily::LogNormal => {
                Ok(((x.ln() - args[0].clone()) / args[1].clone()).normal_lcdf())
            }
            DistFamily::ShiftedLogNormal => Ok((((x - args[2].clone()).ln() - args[0].clone())
                / args[1].clone())
            .normal_lcdf()),
            DistFamily::Weibull => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                let neg_h = -((alpha * (x / sigma).ln()).exp());
                Ok(Expr::c(0.0).log_diff_exp(neg_h))
            }
            DistFamily::Frechet => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                Ok(-((-alpha * (x / sigma).ln()).exp()))
            }
            DistFamily::Gompertz => {
                let (eta, b) = (args[0].clone(), args[1].clone());
                let neg_u = -(eta * (b * x).apply(UnOp::Expm1));
                Ok(Expr::c(0.0).log_diff_exp(neg_u))
            }
            DistFamily::Pareto => {
                let (m, alpha) = (args[0].clone(), args[1].clone());
                let log_ratio = self.pareto_log_ratio_expr(&x, &m)?;
                Ok(Expr::c(0.0).log_diff_exp(-(alpha * log_ratio)))
            }
            DistFamily::Poisson => self.builder.log_gamma_q(x + Expr::c(1.0), args[0].clone()),
            DistFamily::Binomial => self.builder.log_inc_beta_comp(
                x.clone() + Expr::c(1.0),
                args[0].clone() - x,
                args[1].clone(),
            ),
            DistFamily::NegBinomial2 => self.builder.log_inc_beta_ratio(
                args[1].clone(),
                x + Expr::c(1.0),
                args[1].clone(),
                args[0].clone(),
            ),
            other => Err(format!(
                "lcdf for `{}` is not yet supported in CompiledDensity lowering",
                other.as_str()
            )),
        }
    }

    /// Raw `log(1 - F(x))` assuming `x` is strictly inside the family's open natural support
    /// (or for discrete families, `x` is integer `k >= 0` and for `Binomial`, `k < n`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn scalar_dist_lccdf_raw(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        match family {
            DistFamily::Normal => Ok(((x - args[0].clone()) / args[1].clone()).normal_lccdf()),
            DistFamily::HalfNormal => Ok(Expr::c(LN_2) + (-(x / args[0].clone())).normal_lcdf()),
            DistFamily::StudentT => {
                self.builder
                    .student_t_lccdf(x, args[0].clone(), args[1].clone(), args[2].clone())
            }
            DistFamily::HalfStudentT => {
                let lccdf = self.builder.student_t_lccdf(
                    x,
                    args[0].clone(),
                    Expr::c(0.0),
                    args[1].clone(),
                )?;
                Ok(Expr::c(LN_2) + lccdf)
            }
            DistFamily::Cauchy => {
                let neg_z = (args[0].clone() - x) / args[1].clone();
                self.cauchy_lcdf_expr(&neg_z)
            }
            DistFamily::HalfCauchy => {
                let neg_z = -(x / args[0].clone());
                let c = self.cauchy_lcdf_expr(&neg_z)?;
                Ok(Expr::c(LN_2) + c)
            }
            DistFamily::Laplace => {
                let neg_z = (args[0].clone() - x) / args[1].clone();
                self.laplace_lcdf_expr(&neg_z)
            }
            DistFamily::Uniform => {
                Ok(((args[1].clone() - x) / (args[1].clone() - args[0].clone())).ln())
            }
            DistFamily::Exponential => Ok(-(args[0].clone() * x)),
            DistFamily::Gamma => self
                .builder
                .log_gamma_q(args[0].clone(), args[1].clone() * x),
            DistFamily::InvGamma => self
                .builder
                .log_gamma_p(args[0].clone(), args[1].clone() / x),
            DistFamily::Beta => self
                .builder
                .log_inc_beta_comp(args[0].clone(), args[1].clone(), x),
            DistFamily::BetaProportion => {
                let alpha = args[0].clone() * args[1].clone();
                let beta = (Expr::c(1.0) - args[0].clone()) * args[1].clone();
                self.builder.log_inc_beta_comp(alpha, beta, x)
            }
            DistFamily::Logistic => {
                let z = (x - args[0].clone()) / args[1].clone();
                Ok(-z.softplus())
            }
            DistFamily::Gumbel => {
                let z = self
                    .builder
                    .bind(&((x - args[0].clone()) / args[1].clone()))?;
                let mid = Expr::c(0.0).log_diff_exp(-(-z.clone()).exp());
                let mid_or_hi =
                    self.cond_or(BranchCmp::Ge, z.clone(), Expr::c(37.0), -z.clone(), mid)?;
                self.cond_or(
                    BranchCmp::Lt,
                    z,
                    Expr::c(-f64::MAX.ln()),
                    Expr::c(0.0),
                    mid_or_hi,
                )
            }
            DistFamily::ZeroInflatedPoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let p_lccdf = self.builder.log_gamma_p(x + Expr::c(1.0), lambda)?;
                Ok((-theta).apply(UnOp::Ln1p) + p_lccdf)
            }
            DistFamily::ZeroInflatedNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let p_lccdf =
                    self.builder
                        .log_inc_beta_ratio(x + Expr::c(1.0), phi.clone(), mu, phi)?;
                Ok((-theta).apply(UnOp::Ln1p) + p_lccdf)
            }
            DistFamily::HurdlePoisson => {
                let (theta, lambda) = (args[0].clone(), args[1].clone());
                let log_1m_theta = self.builder.bind(&(-theta).apply(UnOp::Ln1p))?;
                let p_lccdf = self
                    .builder
                    .log_gamma_p(x.clone() + Expr::c(1.0), lambda.clone())?;
                let pos_lccdf = log_1m_theta.clone() + p_lccdf - Expr::c(0.0).log_diff_exp(-lambda);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), log_1m_theta, pos_lccdf)
            }
            DistFamily::HurdleNegBinomial => {
                let (theta, mu, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
                let log_1m_theta = self.builder.bind(&(-theta).apply(UnOp::Ln1p))?;
                let p_lccdf = self.builder.log_inc_beta_ratio(
                    x.clone() + Expr::c(1.0),
                    phi.clone(),
                    mu.clone(),
                    phi.clone(),
                )?;
                let log_p0 = self.lower_nb2_log_p0(mu, phi)?;
                let pos_lccdf = log_1m_theta.clone() + p_lccdf - Expr::c(0.0).log_diff_exp(log_p0);
                self.cond_or(BranchCmp::Le, x, Expr::c(0.0), log_1m_theta, pos_lccdf)
            }
            DistFamily::LogNormal => {
                Ok(((x.ln() - args[0].clone()) / args[1].clone()).normal_lccdf())
            }
            DistFamily::ShiftedLogNormal => Ok((((x - args[2].clone()).ln() - args[0].clone())
                / args[1].clone())
            .normal_lccdf()),
            DistFamily::Weibull => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                Ok(-((alpha * (x / sigma).ln()).exp()))
            }
            DistFamily::Frechet => {
                let (alpha, sigma) = (args[0].clone(), args[1].clone());
                let neg_u = -((-alpha * (x / sigma).ln()).exp());
                Ok(Expr::c(0.0).log_diff_exp(neg_u))
            }
            DistFamily::Gompertz => {
                let (eta, b) = (args[0].clone(), args[1].clone());
                Ok(-(eta * (b * x).apply(UnOp::Expm1)))
            }
            DistFamily::Pareto => {
                let (m, alpha) = (args[0].clone(), args[1].clone());
                let log_ratio = self.pareto_log_ratio_expr(&x, &m)?;
                Ok(-(alpha * log_ratio))
            }
            DistFamily::Poisson => self.builder.log_gamma_p(x + Expr::c(1.0), args[0].clone()),
            DistFamily::Binomial => self.builder.log_inc_beta(
                x.clone() + Expr::c(1.0),
                args[0].clone() - x,
                args[1].clone(),
            ),
            DistFamily::NegBinomial2 => self.builder.log_inc_beta_ratio(
                x + Expr::c(1.0),
                args[1].clone(),
                args[0].clone(),
                args[1].clone(),
            ),
            other => Err(format!(
                "lccdf for `{}` is not yet supported in CompiledDensity lowering",
                other.as_str()
            )),
        }
    }

    /// Evaluates support-clamped `log F(x)` without ever executing `raw_lcdf` outside support.
    #[allow(clippy::too_many_lines)]
    pub(super) fn scalar_lcdf_clamped(
        &mut self,
        family: DistFamily,
        x: &Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        let Some(support) = Self::family_cdf_support(family, args) else {
            return Err(format!(
                "lcdf for `{}` is not yet supported in CompiledDensity lowering",
                family.as_str()
            ));
        };
        let xb = self.builder.bind(x)?;
        match support {
            CdfSupport::Unbounded => self.scalar_dist_lcdf_raw(family, xb, args),
            CdfSupport::LowerBounded(lo) => {
                let lo = self.builder.bind(&lo)?;
                let x_safe = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    lo.clone() + Expr::c(1.0),
                )?;
                let raw = self.scalar_dist_lcdf_raw(family, x_safe, args)?;
                self.cond_or(BranchCmp::Le, xb, lo, Expr::c(f64::NEG_INFINITY), raw)
            }
            CdfSupport::Bounded(lo, hi) => {
                let lo = self.builder.bind(&lo)?;
                let hi = self.builder.bind(&hi)?;
                let hi_safe = self.cond_or(
                    BranchCmp::Gt,
                    hi.clone(),
                    lo.clone(),
                    hi.clone(),
                    lo.clone() + Expr::c(2.0),
                )?;
                let mid = self
                    .builder
                    .bind(&(Expr::c(0.5) * (lo.clone() + hi_safe.clone())))?;
                let x_above = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    mid.clone(),
                )?;
                let x_safe = self.cond_or(
                    BranchCmp::Lt,
                    x_above.clone(),
                    hi_safe.clone(),
                    x_above,
                    mid,
                )?;
                let raw_args = if family == DistFamily::Uniform {
                    vec![lo.clone(), hi_safe]
                } else {
                    args.to_vec()
                };
                let raw = self.scalar_dist_lcdf_raw(family, x_safe, &raw_args)?;
                let hi_clamped = self.cond_or(BranchCmp::Ge, xb.clone(), hi, Expr::c(0.0), raw)?;
                self.cond_or(
                    BranchCmp::Le,
                    xb,
                    lo,
                    Expr::c(f64::NEG_INFINITY),
                    hi_clamped,
                )
            }
            CdfSupport::DiscreteNonNeg => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let k_safe = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lcdf_raw(family, k_safe, args)?;
                self.cond_or(
                    BranchCmp::Lt,
                    k,
                    Expr::c(0.0),
                    Expr::c(f64::NEG_INFINITY),
                    raw,
                )
            }
            CdfSupport::DiscreteBounded(n) => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let n = self.builder.bind(&n)?;
                let n_safe = self.cond_or(
                    BranchCmp::Gt,
                    n.clone(),
                    Expr::c(0.0),
                    n.clone(),
                    Expr::c(1.0),
                )?;
                let k_ge0 = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let k_safe = self.cond_or(
                    BranchCmp::Lt,
                    k_ge0.clone(),
                    n_safe.clone(),
                    k_ge0,
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lcdf_raw(family, k_safe, &[n_safe, args[1].clone()])?;
                let hi_clamped = self.cond_or(BranchCmp::Ge, k.clone(), n, Expr::c(0.0), raw)?;
                self.cond_or(
                    BranchCmp::Lt,
                    k,
                    Expr::c(0.0),
                    Expr::c(f64::NEG_INFINITY),
                    hi_clamped,
                )
            }
        }
    }

    /// Evaluates support-clamped `log(1 - F(x))` without ever executing `raw_lccdf` outside support.
    #[allow(clippy::too_many_lines)]
    pub(super) fn scalar_lccdf_clamped(
        &mut self,
        family: DistFamily,
        x: Expr,
        args: &[Expr],
    ) -> Result<Expr, String> {
        if family == DistFamily::Wiener {
            return self.wiener_lccdf_expr(
                x,
                args[0].clone(),
                args[1].clone(),
                args[2].clone(),
                args[3].clone(),
            );
        }
        let Some(support) = Self::family_cdf_support(family, args) else {
            return Err(format!(
                "lccdf for `{}` is not yet supported in CompiledDensity lowering",
                family.as_str()
            ));
        };
        let xb = self.builder.bind(&x)?;
        match support {
            CdfSupport::Unbounded => self.scalar_dist_lccdf_raw(family, xb, args),
            CdfSupport::LowerBounded(lo) => {
                let lo = self.builder.bind(&lo)?;
                let x_safe = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    lo.clone() + Expr::c(1.0),
                )?;
                let raw = self.scalar_dist_lccdf_raw(family, x_safe, args)?;
                self.cond_or(BranchCmp::Le, xb, lo, Expr::c(0.0), raw)
            }
            CdfSupport::Bounded(lo, hi) => {
                let lo = self.builder.bind(&lo)?;
                let hi = self.builder.bind(&hi)?;
                let hi_safe = self.cond_or(
                    BranchCmp::Gt,
                    hi.clone(),
                    lo.clone(),
                    hi.clone(),
                    lo.clone() + Expr::c(2.0),
                )?;
                let mid = self
                    .builder
                    .bind(&(Expr::c(0.5) * (lo.clone() + hi_safe.clone())))?;
                let x_above = self.cond_or(
                    BranchCmp::Gt,
                    xb.clone(),
                    lo.clone(),
                    xb.clone(),
                    mid.clone(),
                )?;
                let x_safe = self.cond_or(
                    BranchCmp::Lt,
                    x_above.clone(),
                    hi_safe.clone(),
                    x_above,
                    mid,
                )?;
                let raw_args = if family == DistFamily::Uniform {
                    vec![lo.clone(), hi_safe]
                } else {
                    args.to_vec()
                };
                let raw = self.scalar_dist_lccdf_raw(family, x_safe, &raw_args)?;
                let hi_clamped = self.cond_or(
                    BranchCmp::Ge,
                    xb.clone(),
                    hi,
                    Expr::c(f64::NEG_INFINITY),
                    raw,
                )?;
                self.cond_or(BranchCmp::Le, xb, lo, Expr::c(0.0), hi_clamped)
            }
            CdfSupport::DiscreteNonNeg => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let k_safe = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lccdf_raw(family, k_safe, args)?;
                self.cond_or(BranchCmp::Lt, k, Expr::c(0.0), Expr::c(0.0), raw)
            }
            CdfSupport::DiscreteBounded(n) => {
                let k = self.builder.floor(xb)?;
                let k = self.builder.bind(&k)?;
                let n = self.builder.bind(&n)?;
                let n_safe = self.cond_or(
                    BranchCmp::Gt,
                    n.clone(),
                    Expr::c(0.0),
                    n.clone(),
                    Expr::c(1.0),
                )?;
                let k_ge0 = self.cond_or(
                    BranchCmp::Ge,
                    k.clone(),
                    Expr::c(0.0),
                    k.clone(),
                    Expr::c(0.0),
                )?;
                let k_safe = self.cond_or(
                    BranchCmp::Lt,
                    k_ge0.clone(),
                    n_safe.clone(),
                    k_ge0,
                    Expr::c(0.0),
                )?;
                let raw = self.scalar_dist_lccdf_raw(family, k_safe, &[n_safe, args[1].clone()])?;
                let hi_clamped =
                    self.cond_or(BranchCmp::Ge, k.clone(), n, Expr::c(f64::NEG_INFINITY), raw)?;
                self.cond_or(BranchCmp::Lt, k, Expr::c(0.0), Expr::c(0.0), hi_clamped)
            }
        }
    }

    /// Tail-switched `log(F(hi_safe) - F(lo_safe))`: uses `log_diff_exp(lccdf(lo), lccdf(hi))`
    /// in the upper half (`lcdf(lo) > -ln 2`) and `log_diff_exp(lcdf(hi), lcdf(lo))` in the
    /// lower half so neither deep lower nor deep upper tails suffer cancellation or underflow.
    pub(super) fn scalar_interior_interval_log_prob(
        &mut self,
        family: DistFamily,
        lo_safe: Expr,
        hi_safe: Expr,
        args: &[Expr],
    ) -> Result<(Expr, Expr, Expr), String> {
        let l_lo = self.scalar_dist_lcdf_raw(family, lo_safe.clone(), args)?;
        let l_lo = self.builder.bind(&l_lo)?;
        let l_hi = self.scalar_dist_lcdf_raw(family, hi_safe.clone(), args)?;
        let l_hi = self.builder.bind(&l_hi)?;
        let u_lo = self.scalar_dist_lccdf_raw(family, lo_safe, args)?;
        let u_lo = self.builder.bind(&u_lo)?;
        let u_hi = self.scalar_dist_lccdf_raw(family, hi_safe, args)?;
        let u_hi = self.builder.bind(&u_hi)?;
        let upper_diff = u_lo.clone().log_diff_exp(u_hi);
        let lower_diff = l_hi.clone().log_diff_exp(l_lo.clone());
        let both = self.cond_or(BranchCmp::Gt, l_lo, Expr::c(-LN_2), upper_diff, lower_diff)?;
        Ok((both, l_hi, u_lo))
    }

    /// Evaluates support-clamped, tail-switched `log(F(hi) - F(lo))` (for one- or two-sided bounds).
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub(super) fn scalar_interval_log_prob_expr(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        lo: Option<Expr>,
        hi: Option<Expr>,
    ) -> Result<Expr, String> {
        let raw = match (lo, hi) {
            (Some(lo), None) => self.scalar_lccdf_clamped(family, lo, args)?,
            (None, Some(hi)) => self.scalar_lcdf_clamped(family, &hi, args)?,
            (Some(lo), Some(hi)) => {
                let Some(support) = Self::family_cdf_support(family, args) else {
                    return Err(format!(
                        "interval CDF for `{}` is not yet supported in CompiledDensity lowering",
                        family.as_str()
                    ));
                };
                let lo_b = self.builder.bind(&lo)?;
                let hi_b = self.builder.bind(&hi)?;
                let interval_lp = match support {
                    CdfSupport::Unbounded => {
                        let (both, _, _) = self.scalar_interior_interval_log_prob(
                            family,
                            lo_b.clone(),
                            hi_b.clone(),
                            args,
                        )?;
                        both
                    }
                    CdfSupport::LowerBounded(a_min) => {
                        let a_min = self.builder.bind(&a_min)?;
                        let lo_safe = self.cond_or(
                            BranchCmp::Gt,
                            lo_b.clone(),
                            a_min.clone(),
                            lo_b.clone(),
                            a_min.clone() + Expr::c(1.0),
                        )?;
                        let hi_safe = self.cond_or(
                            BranchCmp::Gt,
                            hi_b.clone(),
                            a_min.clone(),
                            hi_b.clone(),
                            a_min.clone() + Expr::c(2.0),
                        )?;
                        let (both, l_hi, _) =
                            self.scalar_interior_interval_log_prob(family, lo_safe, hi_safe, args)?;
                        let when_hi_above =
                            self.cond_or(BranchCmp::Le, lo_b.clone(), a_min.clone(), l_hi, both)?;
                        self.cond_or(
                            BranchCmp::Le,
                            hi_b.clone(),
                            a_min,
                            Expr::c(f64::NEG_INFINITY),
                            when_hi_above,
                        )?
                    }
                    CdfSupport::Bounded(a_min, a_max) => {
                        let a_min = self.builder.bind(&a_min)?;
                        let a_max = self.builder.bind(&a_max)?;
                        let a_max_safe = self.cond_or(
                            BranchCmp::Gt,
                            a_max.clone(),
                            a_min.clone(),
                            a_max.clone(),
                            a_min.clone() + Expr::c(2.0),
                        )?;
                        let mid = self
                            .builder
                            .bind(&(Expr::c(0.5) * (a_min.clone() + a_max_safe.clone())))?;
                        let lo_gt = self.cond_or(
                            BranchCmp::Gt,
                            lo_b.clone(),
                            a_min.clone(),
                            lo_b.clone(),
                            mid.clone(),
                        )?;
                        let lo_safe = self.cond_or(
                            BranchCmp::Lt,
                            lo_gt.clone(),
                            a_max_safe.clone(),
                            lo_gt,
                            mid.clone(),
                        )?;
                        let hi_gt = self.cond_or(
                            BranchCmp::Gt,
                            hi_b.clone(),
                            a_min.clone(),
                            hi_b.clone(),
                            mid.clone(),
                        )?;
                        let hi_safe = self.cond_or(
                            BranchCmp::Lt,
                            hi_gt.clone(),
                            a_max_safe.clone(),
                            hi_gt,
                            mid,
                        )?;
                        let raw_args = if family == DistFamily::Uniform {
                            vec![a_min.clone(), a_max_safe]
                        } else {
                            args.to_vec()
                        };
                        let (both, l_hi, u_lo) = self.scalar_interior_interval_log_prob(
                            family, lo_safe, hi_safe, &raw_args,
                        )?;
                        let when_lo_below = self.cond_or(
                            BranchCmp::Ge,
                            hi_b.clone(),
                            a_max.clone(),
                            Expr::c(0.0),
                            l_hi,
                        )?;
                        let when_lo_in =
                            self.cond_or(BranchCmp::Ge, hi_b.clone(), a_max.clone(), u_lo, both)?;
                        let when_valid = self.cond_or(
                            BranchCmp::Le,
                            lo_b.clone(),
                            a_min.clone(),
                            when_lo_below,
                            when_lo_in,
                        )?;
                        let not_empty_hi = self.cond_or(
                            BranchCmp::Le,
                            hi_b.clone(),
                            a_min,
                            Expr::c(f64::NEG_INFINITY),
                            when_valid,
                        )?;
                        self.cond_or(
                            BranchCmp::Ge,
                            lo_b.clone(),
                            a_max,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_hi,
                        )?
                    }
                    CdfSupport::DiscreteNonNeg => {
                        let ka = self.builder.floor(lo_b.clone())?;
                        let ka = self.builder.bind(&ka)?;
                        let kb = self.builder.floor(hi_b.clone())?;
                        let kb = self.builder.bind(&kb)?;
                        let ka_safe = self.cond_or(
                            BranchCmp::Ge,
                            ka.clone(),
                            Expr::c(0.0),
                            ka.clone(),
                            Expr::c(0.0),
                        )?;
                        let kb_safe = self.cond_or(
                            BranchCmp::Ge,
                            kb.clone(),
                            Expr::c(0.0),
                            kb.clone(),
                            Expr::c(0.0),
                        )?;
                        let (both, l_hi, _) =
                            self.scalar_interior_interval_log_prob(family, ka_safe, kb_safe, args)?;
                        let when_kb_ge0 =
                            self.cond_or(BranchCmp::Lt, ka.clone(), Expr::c(0.0), l_hi, both)?;
                        let not_empty_kb = self.cond_or(
                            BranchCmp::Lt,
                            kb.clone(),
                            Expr::c(0.0),
                            Expr::c(f64::NEG_INFINITY),
                            when_kb_ge0,
                        )?;
                        self.cond_or(
                            BranchCmp::Le,
                            kb,
                            ka,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_kb,
                        )?
                    }
                    CdfSupport::DiscreteBounded(n) => {
                        let ka = self.builder.floor(lo_b.clone())?;
                        let ka = self.builder.bind(&ka)?;
                        let kb = self.builder.floor(hi_b.clone())?;
                        let kb = self.builder.bind(&kb)?;
                        let n = self.builder.bind(&n)?;
                        let n_safe = self.cond_or(
                            BranchCmp::Gt,
                            n.clone(),
                            Expr::c(0.0),
                            n.clone(),
                            Expr::c(1.0),
                        )?;
                        let ka_ge0 = self.cond_or(
                            BranchCmp::Ge,
                            ka.clone(),
                            Expr::c(0.0),
                            ka.clone(),
                            Expr::c(0.0),
                        )?;
                        let ka_safe = self.cond_or(
                            BranchCmp::Lt,
                            ka_ge0.clone(),
                            n_safe.clone(),
                            ka_ge0,
                            Expr::c(0.0),
                        )?;
                        let kb_ge0 = self.cond_or(
                            BranchCmp::Ge,
                            kb.clone(),
                            Expr::c(0.0),
                            kb.clone(),
                            Expr::c(0.0),
                        )?;
                        let kb_safe = self.cond_or(
                            BranchCmp::Lt,
                            kb_ge0.clone(),
                            n_safe.clone(),
                            kb_ge0,
                            Expr::c(0.0),
                        )?;
                        let safe_args = [n_safe, args[1].clone()];
                        let (both, l_hi, u_lo) = self.scalar_interior_interval_log_prob(
                            family, ka_safe, kb_safe, &safe_args,
                        )?;
                        let when_ka_neg =
                            self.cond_or(BranchCmp::Ge, kb.clone(), n.clone(), Expr::c(0.0), l_hi)?;
                        let when_ka_in =
                            self.cond_or(BranchCmp::Ge, kb.clone(), n.clone(), u_lo, both)?;
                        let when_valid = self.cond_or(
                            BranchCmp::Lt,
                            ka.clone(),
                            Expr::c(0.0),
                            when_ka_neg,
                            when_ka_in,
                        )?;
                        let not_empty_kb = self.cond_or(
                            BranchCmp::Lt,
                            kb.clone(),
                            Expr::c(0.0),
                            Expr::c(f64::NEG_INFINITY),
                            when_valid,
                        )?;
                        let not_empty_ka = self.cond_or(
                            BranchCmp::Ge,
                            ka.clone(),
                            n,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_kb,
                        )?;
                        self.cond_or(
                            BranchCmp::Le,
                            kb,
                            ka,
                            Expr::c(f64::NEG_INFINITY),
                            not_empty_ka,
                        )?
                    }
                };
                // Enforce `hi > lo` AND finiteness of both endpoints via `witness_gt(hi, lo)`
                // (branchless `AssertPosFinite`, rejecting `(+inf, finite)`, `(finite, -inf)`,
                // `(+inf, -inf)`, and `hi <= lo` without adding a `CondBranch`).
                let mut w = WitnessAccum::default();
                w.push(self.witness_gt(&hi_b, &lo_b)?);
                w.apply(interval_lp)
            }
            (None, None) => return Err("empty censoring bounds".into()),
        };
        if family == DistFamily::Wiener {
            let mut witnesses = WitnessAccum::default();
            witnesses.push(self.witness_pos_finite(&args[0])?);
            // Survival convention allows `tau == 0.0` (only `tau < 0.0` is outside support).
            witnesses.push(self.witness_outside_cmp(BranchCmp::Lt, &args[1], &Expr::c(0.0))?);
            self.push_unit_open_witnesses(&args[2], &mut witnesses)?;
            return Ok(witnesses.apply(raw));
        }
        self.apply_family_param_guards(family, args, raw)
    }

    pub(super) fn lower_bound_scalar(&mut self, eid: ExprId) -> Result<Expr, String> {
        let e = self.lower_expr(eid)?.as_scalar()?.clone();
        if self.has_mi_nonfinite_data && expr_contains_nonfinite_const(&e) {
            return Err("non-finite censoring/truncation bound in modifier".to_owned());
        }
        Ok(e)
    }

    pub(super) fn scalar_cens_logp(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        bounds: &Bounds,
    ) -> Result<Expr, String> {
        let lo = match bounds.lo {
            Some(eid) => Some(self.lower_bound_scalar(eid)?),
            None => None,
        };
        let hi = match bounds.hi {
            Some(eid) => Some(self.lower_bound_scalar(eid)?),
            None => None,
        };
        self.scalar_interval_log_prob_expr(family, args, lo, hi)
    }

    pub(super) fn scalar_trunc_log_norm(
        &mut self,
        family: DistFamily,
        args: &[Expr],
        bounds: &Bounds,
    ) -> Result<Expr, String> {
        if family == DistFamily::Wiener {
            return Err(
                "truncation (`| trunc(...)`) is not supported for defective upper-boundary `wiener`; use right-censoring `| cens(lo, _)` or `wiener_lccdf(...)`".into(),
            );
        }
        let lo = match bounds.lo {
            Some(eid) => {
                let raw = self.lower_bound_scalar(eid)?;
                if family.is_discrete() {
                    Some(self.builder.ceil(raw)? - Expr::c(1.0))
                } else {
                    Some(raw)
                }
            }
            None => None,
        };
        let hi = match bounds.hi {
            Some(eid) => {
                let raw = self.lower_bound_scalar(eid)?;
                if family.is_discrete() {
                    Some(self.builder.floor(raw)?)
                } else {
                    Some(raw)
                }
            }
            None => None,
        };
        self.scalar_interval_log_prob_expr(family, args, lo, hi)
    }
}

/// Natural support geometry of a scalar distribution for CDF/CCDF boundary clamping.
pub(super) enum CdfSupport {
    Unbounded,
    LowerBounded(Expr),
    Bounded(Expr, Expr),
    DiscreteNonNeg,
    DiscreteBounded(Expr),
}

#[allow(clippy::too_many_lines)]
pub(super) fn scalar_dist_expr(
    family: DistFamily,
    x: Expr,
    args: &[Expr],
    unit_u: Option<Expr>,
) -> Result<Expr, String> {
    match family {
        DistFamily::Normal => {
            let z = (x - args[0].clone()) / args[1].clone();
            Ok(Expr::c(-HALF_LN_2PI) - args[1].clone().ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::HalfNormal => {
            let z = x / args[0].clone();
            Ok(Expr::c(LN_2 - HALF_LN_2PI) - args[0].clone().ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::Cauchy => {
            let z = (x - args[0].clone()) / args[1].clone();
            Ok(Expr::c(-LN_PI) - args[1].clone().ln() - z.square().apply(UnOp::Ln1p))
        }
        DistFamily::HalfCauchy => {
            let z = x / args[0].clone();
            Ok(Expr::c(LN_2 - LN_PI) - args[0].clone().ln() - z.square().apply(UnOp::Ln1p))
        }
        DistFamily::Exponential => Ok(args[0].clone().ln() - args[0].clone() * x),
        DistFamily::StudentT => {
            let (nu, mu, s) = (args[0].clone(), args[1].clone(), args[2].clone());
            let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
            let half_nu = Expr::c(0.5) * nu.clone();
            let z = (x - mu) / s.clone();
            Ok(half_p1.clone().apply(UnOp::Lgamma)
                - half_nu.apply(UnOp::Lgamma)
                - Expr::c(0.5 * LN_PI)
                - Expr::c(0.5) * nu.clone().ln()
                - s.ln()
                - half_p1 * (z.square() / nu).apply(UnOp::Ln1p))
        }
        DistFamily::HalfStudentT => {
            let (nu, s) = (args[0].clone(), args[1].clone());
            let half_p1 = Expr::c(0.5) * (nu.clone() + Expr::c(1.0));
            let half_nu = Expr::c(0.5) * nu.clone();
            let z = x / s.clone();
            Ok(
                Expr::c(LN_2 - 0.5 * LN_PI) + half_p1.clone().apply(UnOp::Lgamma)
                    - half_nu.apply(UnOp::Lgamma)
                    - Expr::c(0.5) * nu.clone().ln()
                    - s.ln()
                    - half_p1 * (z.square() / nu).apply(UnOp::Ln1p),
            )
        }
        DistFamily::Beta => {
            let (a, b) = (args[0].clone(), args[1].clone());
            let (ln_x, ln_1mx) = if let Some(u) = unit_u {
                (-(-u.clone()).softplus(), -u.softplus())
            } else {
                (x.clone().ln(), (-x).apply(UnOp::Ln1p))
            };
            Ok((a.clone() + b.clone()).apply(UnOp::Lgamma)
                - a.clone().apply(UnOp::Lgamma)
                - b.clone().apply(UnOp::Lgamma)
                + (a - Expr::c(1.0)) * ln_x
                + (b - Expr::c(1.0)) * ln_1mx)
        }
        DistFamily::Kumaraswamy => {
            let (a, b) = (args[0].clone(), args[1].clone());
            let ln_x = if let Some(u) = unit_u {
                -(-u).softplus()
            } else {
                x.ln()
            };
            let ln_1mxa = Expr::c(0.0).log_diff_exp(a.clone() * ln_x.clone());
            Ok(a.clone().ln()
                + b.clone().ln()
                + (a - Expr::c(1.0)) * ln_x
                + (b - Expr::c(1.0)) * ln_1mxa)
        }
        DistFamily::Gamma => {
            let (a, b) = (args[0].clone(), args[1].clone());
            Ok(a.clone() * b.clone().ln() - a.clone().apply(UnOp::Lgamma)
                + (a - Expr::c(1.0)) * x.clone().ln()
                - b * x)
        }
        DistFamily::InvGamma => {
            let (a, b) = (args[0].clone(), args[1].clone());
            Ok(a.clone() * b.clone().ln()
                - a.clone().apply(UnOp::Lgamma)
                - (a + Expr::c(1.0)) * x.clone().ln()
                - b / x)
        }
        DistFamily::LogNormal => {
            let lx = x.ln();
            let z = (lx.clone() - args[0].clone()) / args[1].clone();
            Ok(-lx - Expr::c(HALF_LN_2PI) - args[1].clone().ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::Uniform => Ok(-(args[1].clone() - args[0].clone()).ln()),
        DistFamily::Bernoulli => {
            #[allow(clippy::float_cmp)]
            if let Some(yv) = x.as_const()
                && yv != 0.0
                && yv != 1.0
            {
                return Err(format!("bernoulli observation must be 0 or 1, got {yv}"));
            }
            let p = args[0].clone();
            Ok(x.clone() * p.clone().ln() + (Expr::c(1.0) - x) * (-p).apply(UnOp::Ln1p))
        }
        DistFamily::BernoulliLogit => {
            #[allow(clippy::float_cmp)]
            if let Some(yv) = x.as_const()
                && yv != 0.0
                && yv != 1.0
            {
                return Err(format!(
                    "bernoulli_logit observation must be 0 or 1, got {yv}"
                ));
            }
            let eta = args[0].clone();
            Ok(x * eta.clone() - eta.softplus())
        }
        DistFamily::Binomial => {
            if let Some(yv) = x.as_const() {
                if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                    return Err(format!(
                        "binomial observation must be a non-negative integer, got {yv}"
                    ));
                }
                if let Some(nv) = args[0].as_const()
                    && yv > nv
                {
                    return Err(format!("binomial observation {yv} exceeds trials {nv}"));
                }
            }
            let (n, p) = (args[0].clone(), args[1].clone());
            let lc = (n.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (n.clone() - x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
            Ok(lc + x.clone() * p.clone().ln() + (n - x) * (-p).apply(UnOp::Ln1p))
        }
        DistFamily::BinomialLogit => {
            if let Some(yv) = x.as_const() {
                if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                    return Err(format!(
                        "binomial_logit observation must be a non-negative integer, got {yv}"
                    ));
                }
                if let Some(nv) = args[0].as_const()
                    && yv > nv
                {
                    return Err(format!(
                        "binomial_logit observation {yv} exceeds trials {nv}"
                    ));
                }
            }
            let (n, eta) = (args[0].clone(), args[1].clone());
            let lc = (n.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (n.clone() - x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
            Ok(lc + x * eta.clone() - n * eta.softplus())
        }
        DistFamily::Poisson => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "poisson observation must be a non-negative integer, got {yv}"
                ));
            }
            let lam = args[0].clone();
            Ok(x.clone() * lam.clone().ln() - lam - (x + Expr::c(1.0)).apply(UnOp::Lgamma))
        }
        DistFamily::PoissonLog => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "poisson_log observation must be a non-negative integer, got {yv}"
                ));
            }
            let eta = args[0].clone();
            Ok(x.clone() * eta.clone() - eta.exp() - (x + Expr::c(1.0)).apply(UnOp::Lgamma))
        }
        DistFamily::NegBinomial2Log => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "neg_binomial_2_log observation must be a non-negative integer, got {yv}"
                ));
            }
            let (eta, phi) = (args[0].clone(), args[1].clone());
            let log_phi = phi.clone().ln();
            let log_mu_plus_phi = eta.clone().log_add_exp(log_phi.clone());
            let c = if let Some(yv) = x.as_const() {
                Expr::c(-lgamma(yv + 1.0))
            } else {
                -(x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
            };
            Ok(
                (x.clone() + phi.clone()).apply(UnOp::Lgamma) - phi.clone().apply(UnOp::Lgamma)
                    + c
                    + x * (eta - log_mu_plus_phi.clone())
                    + phi * (log_phi - log_mu_plus_phi),
            )
        }
        DistFamily::NegBinomial2 => {
            if let Some(yv) = x.as_const()
                && (!yv.is_finite() || yv < 0.0 || yv.fract() != 0.0)
            {
                return Err(format!(
                    "neg_binomial_2 observation must be a non-negative integer, got {yv}"
                ));
            }
            let (mu, phi) = (args[0].clone(), args[1].clone());
            scalar_dist_expr(DistFamily::NegBinomial2Log, x, &[mu.ln(), phi], None)
        }
        DistFamily::Weibull => {
            let (alpha, sigma) = (args[0].clone(), args[1].clone());
            let ratio = x / sigma.clone();
            let log_ratio = ratio.ln();
            Ok(
                alpha.clone().ln() - sigma.ln()
                    + (alpha.clone() - Expr::c(1.0)) * log_ratio.clone()
                    - (alpha * log_ratio).exp(),
            )
        }
        DistFamily::Laplace => {
            let (mu, b) = (args[0].clone(), args[1].clone());
            Ok(Expr::c(-LN_2) - b.clone().ln() - (x - mu).abs() / b)
        }
        DistFamily::ScaledInvChiSquare => {
            let (nu, s) = (args[0].clone(), args[1].clone());
            let half_nu = Expr::c(0.5) * nu.clone();
            let beta = half_nu.clone() * s.square();
            scalar_dist_expr(DistFamily::InvGamma, x, &[half_nu, beta], None)
        }
        DistFamily::SkewNormal => {
            let (xi, omega, alpha) = (args[0].clone(), args[1].clone(), args[2].clone());
            let z = (x - xi) / omega.clone();
            Ok(
                Expr::c(LN_2 - HALF_LN_2PI) - omega.ln() - Expr::c(0.5) * z.clone().square()
                    + (alpha * z).normal_lcdf(),
            )
        }
        DistFamily::BetaBinomial => {
            let (n, a, b) = (args[0].clone(), args[1].clone(), args[2].clone());
            let lc = (n.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma)
                - (n.clone() - x.clone() + Expr::c(1.0)).apply(UnOp::Lgamma);
            Ok(lc
                + (x.clone() + a.clone()).apply(UnOp::Lgamma)
                + (n.clone() - x + b.clone()).apply(UnOp::Lgamma)
                - (n + a.clone() + b.clone()).apply(UnOp::Lgamma)
                + (a.clone() + b.clone()).apply(UnOp::Lgamma)
                - a.apply(UnOp::Lgamma)
                - b.apply(UnOp::Lgamma))
        }
        DistFamily::BetaBinomialLogit => {
            let (n, eta, phi) = (args[0].clone(), args[1].clone(), args[2].clone());
            let alpha = (-(-eta.clone()).softplus()).exp() * phi.clone();
            let beta = (-eta.softplus()).exp() * phi;
            scalar_dist_expr(DistFamily::BetaBinomial, x, &[n, alpha, beta], None)
        }
        DistFamily::BetaPrime => {
            let (alpha, beta) = (args[0].clone(), args[1].clone());
            Ok((alpha.clone() - Expr::c(1.0)) * x.clone().ln()
                - (alpha.clone() + beta.clone()) * x.apply(UnOp::Ln1p)
                + (alpha.clone() + beta.clone()).apply(UnOp::Lgamma)
                - alpha.apply(UnOp::Lgamma)
                - beta.apply(UnOp::Lgamma))
        }
        DistFamily::Frechet => {
            let (alpha, sigma) = (args[0].clone(), args[1].clone());
            let lr = (x / sigma.clone()).ln();
            Ok(alpha.clone().ln()
                - sigma.ln()
                - (alpha.clone() + Expr::c(1.0)) * lr.clone()
                - (-alpha * lr).exp())
        }
        DistFamily::Gompertz => {
            let (eta, b) = (args[0].clone(), args[1].clone());
            let bx = b.clone() * x;
            Ok(b.ln() + eta.clone().ln() + bx.clone() - eta * bx.apply(UnOp::Expm1))
        }
        DistFamily::InvGaussian => {
            let (mu, lambda) = (args[0].clone(), args[1].clone());
            let diff = x.clone() - mu.clone();
            Ok(Expr::c(-HALF_LN_2PI) + Expr::c(0.5) * lambda.clone().ln()
                - Expr::c(1.5) * x.clone().ln()
                - lambda * diff.square() / (Expr::c(2.0) * mu.square() * x))
        }
        DistFamily::ShiftedLogNormal => {
            let (mu, sigma, ndt) = (args[0].clone(), args[1].clone(), args[2].clone());
            let ld = (x - ndt).ln();
            let z = (ld.clone() - mu) / sigma.clone();
            Ok(-ld - Expr::c(HALF_LN_2PI) - sigma.ln() - Expr::c(0.5) * z.square())
        }
        DistFamily::AsymLaplace => {
            let (mu, sigma, p) = (args[0].clone(), args[1].clone(), args[2].clone());
            let u = x - mu;
            // rho_p(u) = u * (p - 1) for u < 0, u * p for u >= 0 == u * (p - 0.5) + 0.5 * |u|.
            let rho = u.clone() * (p.clone() - Expr::c(0.5)) + Expr::c(0.5) * u.abs();
            Ok(p.clone().ln() + (-p).apply(UnOp::Ln1p) - sigma.clone().ln() - rho / sigma)
        }
        DistFamily::Pareto => {
            let (m, alpha) = (args[0].clone(), args[1].clone());
            Ok(alpha.clone().ln() + alpha.clone() * m.ln() - (alpha + Expr::c(1.0)) * x.ln())
        }
        DistFamily::Logistic => {
            let (mu, s) = (args[0].clone(), args[1].clone());
            let az = ((x - mu) / s.clone()).abs();
            Ok(-s.ln() - az.clone() - Expr::c(2.0) * (-az).softplus())
        }
        other => Err(format!(
            "DistFamily `{}` is not yet supported in CompiledDensity lowering",
            other.as_str()
        )),
    }
}
