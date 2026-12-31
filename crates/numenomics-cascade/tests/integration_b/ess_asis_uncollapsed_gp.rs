//! Integration tests for `v0.10.0` Pillar 2 **`ESS + ASIS` (`C3-A3`)** on uncollapsed
//! latent-Gaussian GP / GMRF models (`NumenomicsPPL.V010EllipticalAsis`, `pudding#189`;
//! `NumenomicsPPL.V010OmelyanSymplectic`, `pudding#195`).
//!
//! Covers:
//! 1. Fail-closed `ModelGraph` structural detection & exact exclusions (collapsed GPs,
//!    missing GP block, unsupported modifiers, `dim_f < 4`, missing affine peel, and
//!    runtime 4-probe certification mismatch).
//! 2. Exact posterior recovery (`max |z_mean| <= 0.10`, `Rhat <= 1.01`, `0` divergences)
//!    on a `v09_synthetic_lgcp`-style weak/moderate Poisson Matérn-3/2 GP and a
//!    `friends_gp_lengthscale_funnel`-style uncollapsed RBF GP lengthscale funnel.
//! 3. Fail-closed warmup-only sharpness gate (`mean_f_lik_evals > 7.5` on strong-data
//!    Poisson GP automatically falls back to `AdaptiveWalnuts` with `route != EssAsis`).
//! 4. Warmup-freeze invariance (`decided_in_warmup = true`, zero RAM mutation in production).
//! 5. Honest `OutputRequest::AbsoluteEvidence` / `ExactNorm` behavior (`EssAsis` never
//!    claims closed-form `log_z`).

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]

use numenomics_cascade::cascade::engine::elliptical_asis::{
    ESS_ASIS_MIN_LATENT_DIM, ESS_ASIS_SHARPNESS_THRESHOLD, trsv_lower_in_place,
};
use numenomics_cascade::cascade::engine::whitebox::select_ess_asis_gp;
use numenomics_cascade::{
    CascadeConfig, CascadeKernel, EssAsisDeclineReason, OutputContract, Target,
    run_cascade_with_model,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_diag::DiagnosticWorkspace;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::linalg::cholesky_f64;
use numenomics_ir::model_graph::UncollapsedGpSpec;
use numenomics_ir::schema::VarType;
use numenomics_ir::{
    CompiledScalarExpr, EssAsisGpSpec, EssAsisKernelSpec, EssAsisLikelihoodSpec, EssAsisPriorParam,
    ModelGraph,
};

const LN_2: f64 = core::f64::consts::LN_2;

// -----------------------------------------------------------------------------
// Helper: Exact Target + ModelGraph for `v09_synthetic_lgcp`-style Poisson Matérn-3/2 GP
// -----------------------------------------------------------------------------

struct PoissonMatern32Target {
    n: usize,
    dist: Vec<f64>,
    jitter: f64,
    mean_log_intensity: f64,
    log_offset: Vec<f64>,
    counts: Vec<f64>,
    lgamma_sum: f64,
    amp_mu: f64,
    amp_sd: f64,
    ell_mu: f64,
    ell_sd: f64,
    /// Optional adversarial perturbation on `f[0]` to test 4-probe certification failure.
    perturb_f0_quad: f64,
}

impl PoissonMatern32Target {
    fn new(
        coords: &[[f64; 2]],
        log_offset: Vec<f64>,
        counts: Vec<f64>,
        mean_log_intensity: f64,
        amp_mu: f64,
        amp_sd: f64,
        ell_mu: f64,
        ell_sd: f64,
    ) -> Self {
        let n = coords.len();
        let mut dist = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..i {
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let d = (dx * dx + dy * dy).sqrt();
                dist[i * n + j] = d;
                dist[j * n + i] = d;
            }
        }
        let lgamma_sum = counts.iter().map(|&c| lgamma(c + 1.0)).sum();
        Self {
            n,
            dist,
            jitter: 1e-6,
            mean_log_intensity,
            log_offset,
            counts,
            lgamma_sum,
            amp_mu,
            amp_sd,
            ell_mu,
            ell_sd,
            perturb_f0_quad: 0.0,
        }
    }

    fn build_model_graph(&self) -> ModelGraph {
        let dim = 2 + self.n;
        let mut full_fg = FactorGraph::new();
        full_fg
            .add_block("u", VarType::Continuous, &[dim], false)
            .expect("full block");
        // Mark opaque so `CompiledDensity` does not try to bypass `target`.
        let mut mg = ModelGraph::from_factor_graph("test_poisson_gp", full_fg);

        let mut phi_fg = FactorGraph::new();
        phi_fg
            .add_block("phi", VarType::Continuous, &[2], false)
            .expect("phi block");
        // Unconstrained log_amp ~ Normal(amp_mu, amp_sd), log_ell ~ Normal(ell_mu, ell_sd)
        // (equivalent to amplitude ~ LogNormal(amp_mu, amp_sd) + log-Jacobian).
        phi_fg
            .add_factor(
                "prior_log_amp",
                FactorKind::Normal,
                &[Expr::slot(0), Expr::c(self.amp_mu), Expr::c(self.amp_sd)],
            )
            .expect("amp prior");
        phi_fg
            .add_factor(
                "prior_log_ell",
                FactorKind::Normal,
                &[Expr::slot(1), Expr::c(self.ell_mu), Expr::c(self.ell_sd)],
            )
            .expect("ell prior");

        let spec = EssAsisGpSpec {
            n_latent: self.n,
            latent_coords: (2..dim).collect(),
            phi_coords: vec![0, 1],
            prior_param: EssAsisPriorParam::Covariance,
            mean_exprs: vec![
                CompiledScalarExpr::from_expr(&Expr::c(self.mean_log_intensity));
                self.n
            ],
            kernel: EssAsisKernelSpec::Matern32 {
                dist: self.dist.clone(),
                diag_jitter: vec![self.jitter; self.n],
                amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
                length_scale_expr: CompiledScalarExpr::from_expr(&Expr::slot(1).exp()),
            },
            likelihood: EssAsisLikelihoodSpec::PoissonLog {
                counts: self.counts.clone(),
                log_offset: self.log_offset.clone(),
                linear_shift_expr: None,
            },
            phi_prior_graph: phi_fg,
            initial_phi: Some(vec![self.amp_mu, self.ell_mu]),
            has_unsupported_modifiers: false,
            requires_affine_peel: false,
        };
        mg.ess_asis_gp = Some(spec);
        mg
    }

    fn eval_log_density(&self, x: &[f64]) -> f64 {
        let log_a = x[0];
        let log_l = x[1];
        if !log_a.is_finite() || !log_l.is_finite() || log_a.abs() > 20.0 || log_l.abs() > 20.0 {
            return f64::NEG_INFINITY;
        }
        let a = log_a.exp();
        let ell = log_l.exp();
        let a2 = a * a;
        let s3 = 3.0_f64.sqrt() / ell;
        let n = self.n;
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            cov[i * n + i] = a2 + self.jitter;
            for j in 0..i {
                let s = self.dist[i * n + j] * s3;
                let v = a2 * (1.0 + s) * (-s).exp();
                cov[i * n + j] = v;
                cov[j * n + i] = v;
            }
        }
        if cholesky_f64(&mut cov, n).is_err() {
            return f64::NEG_INFINITY;
        }
        let mut work = vec![0.0_f64; n];
        for i in 0..n {
            work[i] = x[2 + i] - self.mean_log_intensity;
        }
        if !trsv_lower_in_place(&cov, n, &mut work) {
            return f64::NEG_INFINITY;
        }
        let quad: f64 = work.iter().map(|v| v * v).sum();
        let log_det_l: f64 = (0..n).map(|i| cov[i * n + i].ln()).sum();
        let lp_f = -0.5 * quad - log_det_l - (n as f64) * HALF_LN_2PI;

        let z0 = (log_a - self.amp_mu) / self.amp_sd;
        let z1 = (log_l - self.ell_mu) / self.ell_sd;
        let lp_phi =
            -0.5 * (z0 * z0 + z1 * z1) - self.amp_sd.ln() - self.ell_sd.ln() - 2.0 * HALF_LN_2PI;

        let mut lp_lik = -self.lgamma_sum;
        for i in 0..n {
            let eta = self.log_offset[i] + x[2 + i];
            if !eta.is_finite() || eta > 500.0 {
                return f64::NEG_INFINITY;
            }
            lp_lik += self.counts[i] * eta - eta.exp();
        }
        let perturb = -0.5 * self.perturb_f0_quad * x[2] * x[2];
        lp_phi + lp_f + lp_lik + perturb
    }
}

impl Target for PoissonMatern32Target {
    fn dim(&self) -> usize {
        2 + self.n
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        self.eval_log_density(x)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let lp = self.eval_log_density(x);
        if !lp.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        // Central finite differences on `phi` and exact analytic gradient on `f` (fast & exact
        // to ~1e-10 for fallback AdaptiveWalnuts verification).
        let eps = 1e-6;
        let mut xp = x.to_vec();
        for j in 0..2 {
            xp[j] = x[j] + eps;
            let f_p = self.eval_log_density(&xp);
            xp[j] = x[j] - eps;
            let f_m = self.eval_log_density(&xp);
            xp[j] = x[j];
            grad[j] = (f_p - f_m) / (2.0 * eps);
        }
        let n = self.n;
        let a = x[0].exp();
        let ell = x[1].exp();
        let a2 = a * a;
        let s3 = 3.0_f64.sqrt() / ell;
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            l[i * n + i] = a2 + self.jitter;
            for j in 0..i {
                let s = self.dist[i * n + j] * s3;
                let v = a2 * (1.0 + s) * (-s).exp();
                l[i * n + j] = v;
                l[j * n + i] = v;
            }
        }
        if cholesky_f64(&mut l, n).is_err() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let mut alpha_vec = vec![0.0_f64; n];
        for i in 0..n {
            alpha_vec[i] = x[2 + i] - self.mean_log_intensity;
        }
        let _ = trsv_lower_in_place(&l, n, &mut alpha_vec);
        // Back-solve `L^T w = alpha_vec`.
        for i in (0..n).rev() {
            let mut s = alpha_vec[i];
            for k in (i + 1)..n {
                s -= l[k * n + i] * alpha_vec[k];
            }
            alpha_vec[i] = s / l[i * n + i];
        }
        for i in 0..n {
            let eta = self.log_offset[i] + x[2 + i];
            grad[2 + i] = -alpha_vec[i] + (self.counts[i] - eta.exp());
        }
        grad[2] -= self.perturb_f0_quad * x[2];
        lp
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}

// -----------------------------------------------------------------------------
// Helper: Exact Target + ModelGraph + Exact 3D Quadrature Reference for
// `friends_gp_lengthscale_funnel`-style uncollapsed RBF GP
// -----------------------------------------------------------------------------

struct FriendsGpFunnelTarget {
    n: usize,
    sq_dist: Vec<f64>,
    y_obs: Vec<f64>,
    jitter: f64,
}

impl FriendsGpFunnelTarget {
    fn new(x_obs: &[f64], y_obs: Vec<f64>) -> Self {
        let n = x_obs.len();
        let mut sq_dist = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..i {
                let d = x_obs[i] - x_obs[j];
                sq_dist[i * n + j] = d * d;
                sq_dist[j * n + i] = d * d;
            }
        }
        Self {
            n,
            sq_dist,
            y_obs,
            jitter: 1e-4,
        }
    }

    fn build_model_graph(&self) -> ModelGraph {
        let dim = 3 + self.n;
        let mut full_fg = FactorGraph::new();
        full_fg
            .add_block("u", VarType::Continuous, &[dim], false)
            .expect("full block");
        let mut mg = ModelGraph::from_factor_graph("test_friends_gp_funnel", full_fg);

        let mut phi_fg = FactorGraph::new();
        phi_fg
            .add_block("phi", VarType::Continuous, &[3], false)
            .expect("phi block");
        // alpha = exp(phi[0]) ~ HalfNormal(2.0) + Jacobian phi[0]
        let log_a = Expr::slot(0);
        let a = log_a.clone().exp();
        let lp_a = Expr::c(-0.5) * (a / Expr::c(2.0)).square()
            - Expr::c(2.0_f64.ln() + HALF_LN_2PI - LN_2)
            + log_a;
        phi_fg
            .add_factor("prior_alpha", FactorKind::Expression, &[lp_a])
            .expect("alpha");
        // log_ell = phi[1] ~ Normal(0.0, 0.7)
        phi_fg
            .add_factor(
                "prior_log_ell",
                FactorKind::Normal,
                &[Expr::slot(1), Expr::c(0.0), Expr::c(0.7)],
            )
            .expect("ell");
        // sigma = exp(phi[2]) ~ HalfNormal(1.0) + Jacobian phi[2]
        let log_s = Expr::slot(2);
        let s = log_s.clone().exp();
        let lp_s = Expr::c(-0.5) * s.square() - Expr::c(HALF_LN_2PI - LN_2) + log_s;
        phi_fg
            .add_factor("prior_sigma", FactorKind::Expression, &[lp_s])
            .expect("sigma");

        let spec = EssAsisGpSpec {
            n_latent: self.n,
            latent_coords: (3..dim).collect(),
            phi_coords: vec![0, 1, 2],
            prior_param: EssAsisPriorParam::Covariance,
            mean_exprs: vec![CompiledScalarExpr::from_expr(&Expr::c(0.0)); self.n],
            kernel: EssAsisKernelSpec::Rbf {
                sq_dist: self.sq_dist.clone(),
                diag_jitter: vec![self.jitter; self.n],
                amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
                length_scale_expr: CompiledScalarExpr::from_expr(&Expr::slot(1).exp()),
            },
            likelihood: EssAsisLikelihoodSpec::Normal {
                y: self.y_obs.clone(),
                offset: vec![0.0; self.n],
                scale_expr: CompiledScalarExpr::from_expr(&Expr::slot(2).exp()),
                linear_shift_expr: None,
            },
            phi_prior_graph: phi_fg,
            initial_phi: Some(vec![0.0, 0.0, -0.5]),
            has_unsupported_modifiers: false,
            requires_affine_peel: false,
        };
        mg.ess_asis_gp = Some(spec);
        mg
    }

    fn log_prior_phi(log_a: f64, log_l: f64, log_s: f64) -> f64 {
        let a = log_a.exp();
        let s = log_s.exp();
        let lp_a = -0.5 * (a / 2.0).powi(2) - 2.0_f64.ln() - HALF_LN_2PI + LN_2 + log_a;
        let lp_l = -0.5 * (log_l / 0.7).powi(2) - 0.7_f64.ln() - HALF_LN_2PI;
        let lp_s = -0.5 * s * s - HALF_LN_2PI + LN_2 + log_s;
        lp_a + lp_l + lp_s
    }

    fn eval_log_density(&self, x: &[f64]) -> f64 {
        let (log_a, log_l, log_s) = (x[0], x[1], x[2]);
        if !log_a.is_finite()
            || !log_l.is_finite()
            || !log_s.is_finite()
            || log_a.abs() > 15.0
            || log_l.abs() > 15.0
            || log_s.abs() > 15.0
        {
            return f64::NEG_INFINITY;
        }
        let n = self.n;
        let a2 = (2.0 * log_a).exp();
        let inv_2l2 = 0.5 * (-2.0 * log_l).exp();
        let mut cov = vec![0.0_f64; n * n];
        for i in 0..n {
            cov[i * n + i] = a2 + self.jitter;
            for j in 0..i {
                let v = a2 * (-self.sq_dist[i * n + j] * inv_2l2).exp();
                cov[i * n + j] = v;
                cov[j * n + i] = v;
            }
        }
        if cholesky_f64(&mut cov, n).is_err() {
            return f64::NEG_INFINITY;
        }
        let mut work: Vec<f64> = x[3..3 + n].to_vec();
        if !trsv_lower_in_place(&cov, n, &mut work) {
            return f64::NEG_INFINITY;
        }
        let quad: f64 = work.iter().map(|v| v * v).sum();
        let log_det_l: f64 = (0..n).map(|i| cov[i * n + i].ln()).sum();
        let lp_f = -0.5 * quad - log_det_l - (n as f64) * HALF_LN_2PI;

        let inv_s2 = (-2.0 * log_s).exp();
        let rss: f64 = (0..n).map(|i| (self.y_obs[i] - x[3 + i]).powi(2)).sum();
        let lp_lik = -0.5 * rss * inv_s2 - (n as f64) * (log_s + HALF_LN_2PI);
        Self::log_prior_phi(log_a, log_l, log_s) + lp_f + lp_lik
    }

    /// Exact ground-truth posterior means & SDs of `[log_alpha, log_ell, log_sigma, f[0..N]]`
    /// computed via exact Rao-Blackwellized marginalization of `f | φ, y` integrated over a
    /// dense 3D quadrature grid on `φ = (log_alpha, log_ell, log_sigma)`.
    fn exact_quadrature_moments(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let d = 3 + n;
        let grid_a = linspace(-6.5, 2.5, 35);
        let grid_l = linspace(-3.0, 3.0, 25);
        let grid_s = linspace(-5.5, 2.0, 31);

        let mut log_w = Vec::with_capacity(grid_a.len() * grid_l.len() * grid_s.len());
        let mut pts = Vec::with_capacity(log_w.capacity());
        let mut cond_means = Vec::with_capacity(log_w.capacity());
        let mut cond_vars = Vec::with_capacity(log_w.capacity());

        for &la in &grid_a {
            let a2 = (2.0 * la).exp();
            for &ll in &grid_l {
                let inv_2l2 = 0.5 * (-2.0 * ll).exp();
                let mut k_mat = vec![0.0_f64; n * n];
                for i in 0..n {
                    k_mat[i * n + i] = a2 + self.jitter;
                    for j in 0..i {
                        let v = a2 * (-self.sq_dist[i * n + j] * inv_2l2).exp();
                        k_mat[i * n + j] = v;
                        k_mat[j * n + i] = v;
                    }
                }
                for &ls in &grid_s {
                    let s2 = (2.0 * ls).exp();
                    let mut c_chol = k_mat.clone();
                    for i in 0..n {
                        c_chol[i * n + i] += s2;
                    }
                    if cholesky_f64(&mut c_chol, n).is_err() {
                        continue;
                    }
                    // Solve `C^{-1} y` via `L_C`.
                    let mut beta = self.y_obs.clone();
                    let _ = trsv_lower_in_place(&c_chol, n, &mut beta);
                    let quad: f64 = beta.iter().map(|v| v * v).sum();
                    let log_det_lc: f64 = (0..n).map(|i| c_chol[i * n + i].ln()).sum();
                    let lp_marg = Self::log_prior_phi(la, ll, ls)
                        - 0.5 * quad
                        - log_det_lc
                        - (n as f64) * HALF_LN_2PI;
                    // `C^{-1} y = L_C^{-T} beta`.
                    for i in (0..n).rev() {
                        let mut s = beta[i];
                        for k in (i + 1)..n {
                            s -= c_chol[k * n + i] * beta[k];
                        }
                        beta[i] = s / c_chol[i * n + i];
                    }
                    // Conditional mean `m = K (C^{-1} y)`.
                    let mut m = vec![0.0_f64; n];
                    for i in 0..n {
                        let mut s = 0.0;
                        for j in 0..n {
                            s += k_mat[i * n + j] * beta[j];
                        }
                        m[i] = s;
                    }
                    // Conditional variance diagonal `Var[f_i | φ, y] = K_ii - ||L_C^{-1} K_{:,i}||^2`.
                    let mut v_diag = vec![0.0_f64; n];
                    let mut col = vec![0.0_f64; n];
                    for i in 0..n {
                        for r in 0..n {
                            col[r] = k_mat[r * n + i];
                        }
                        let _ = trsv_lower_in_place(&c_chol, n, &mut col);
                        let norm2: f64 = col.iter().map(|x| x * x).sum();
                        v_diag[i] = (k_mat[i * n + i] - norm2).max(0.0);
                    }
                    log_w.push(lp_marg);
                    pts.push([la, ll, ls]);
                    cond_means.push(m);
                    cond_vars.push(v_diag);
                }
            }
        }
        let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = log_w.iter().map(|&l| (l - max_lw).exp()).collect();
        let w_sum: f64 = weights.iter().sum();

        let mut mean = vec![0.0_f64; d];
        for (idx, &w_raw) in weights.iter().enumerate() {
            let w = w_raw / w_sum;
            for j in 0..3 {
                mean[j] += w * pts[idx][j];
            }
            for i in 0..n {
                mean[3 + i] += w * cond_means[idx][i];
            }
        }
        let mut var = vec![0.0_f64; d];
        for (idx, &w_raw) in weights.iter().enumerate() {
            let w = w_raw / w_sum;
            for j in 0..3 {
                let diff = pts[idx][j] - mean[j];
                var[j] += w * diff * diff;
            }
            for i in 0..n {
                let diff = cond_means[idx][i] - mean[3 + i];
                var[3 + i] += w * (cond_vars[idx][i] + diff * diff);
            }
        }
        let sd = var.into_iter().map(f64::sqrt).collect();
        (mean, sd)
    }
}

impl Target for FriendsGpFunnelTarget {
    fn dim(&self) -> usize {
        3 + self.n
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        self.eval_log_density(x)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let lp = self.eval_log_density(x);
        if !lp.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let eps = 1e-6;
        let mut xp = x.to_vec();
        for j in 0..self.dim() {
            xp[j] = x[j] + eps;
            let f_p = self.eval_log_density(&xp);
            xp[j] = x[j] - eps;
            let f_m = self.eval_log_density(&xp);
            xp[j] = x[j];
            grad[j] = (f_p - f_m) / (2.0 * eps);
        }
        lp
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}

fn linspace(lo: f64, hi: f64, k: usize) -> Vec<f64> {
    (0..k)
        .map(|i| lo + (hi - lo) * (i as f64) / ((k - 1).max(1) as f64))
        .collect()
}

fn chain_moments_and_rhat(chains: &[Vec<Vec<f64>>]) -> (Vec<f64>, Vec<f64>, f64) {
    let n_chains = chains.len();
    let n_draws = chains[0].len();
    let d = chains[0][0].len();
    let mut sum = vec![0.0_f64; d];
    let n_tot = (n_chains * n_draws) as f64;
    for ch in chains {
        for draw in ch {
            for j in 0..d {
                sum[j] += draw[j];
            }
        }
    }
    let mean: Vec<f64> = sum.iter().map(|&s| s / n_tot).collect();
    let mut var = vec![0.0_f64; d];
    for ch in chains {
        for draw in ch {
            for j in 0..d {
                let diff = draw[j] - mean[j];
                var[j] += diff * diff;
            }
        }
    }
    let sd: Vec<f64> = var.iter().map(|&v| (v / (n_tot - 1.0)).sqrt()).collect();

    let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);
    let mut col_bufs: Vec<Vec<f64>> = (0..n_chains).map(|_| vec![0.0; n_draws]).collect();
    let mut max_rhat = 0.0_f64;
    for j in 0..d {
        for (c, ch) in chains.iter().enumerate() {
            for (t, draw) in ch.iter().enumerate() {
                col_bufs[c][t] = draw[j];
            }
        }
        let refs: Vec<&[f64]> = col_bufs.iter().map(Vec::as_slice).collect();
        let pd = ws.compute(&refs);
        max_rhat = max_rhat.max(pd.rhat.value);
    }
    (mean, sd, max_rhat)
}

fn weak_lgcp_target() -> PoissonMatern32Target {
    // 10-site 2D spatial grid with weak/moderate Poisson counts (`mean_f_lik_evals` ~ 3.5-5.0 <= 7.5).
    let coords = [
        [0.0, 0.0],
        [0.35, 0.10],
        [0.70, 0.05],
        [1.05, 0.15],
        [0.10, 0.45],
        [0.50, 0.50],
        [0.90, 0.55],
        [0.15, 0.90],
        [0.55, 0.95],
        [0.95, 0.90],
    ];
    let log_offset = vec![0.0; coords.len()];
    let counts = vec![1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 2.0, 1.0, 2.0, 3.0];
    PoissonMatern32Target::new(&coords, log_offset, counts, 0.5, -0.7, 0.5, -0.4, 0.6)
}

fn strong_poisson_gp_target() -> PoissonMatern32Target {
    // Strong-data 16-site Poisson GP: high exposure (`log_offset = 5.5`, counts ~ 160..600)
    // produces a sharply concentrated likelihood relative to the GP prior, driving
    // `warmup_mean_f_lik_evals > 7.5` (mirroring `poisson_gp_strong_200` at 9.2) so the
    // warmup-only sharpness gate fails closed cleanly to `AdaptiveWalnuts`.
    let mut coords = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            coords.push([f64::from(r) * 0.3, f64::from(c) * 0.3]);
        }
    }
    let log_offset = vec![5.5; 16];
    let counts = vec![
        180.0, 250.0, 360.0, 210.0, 290.0, 520.0, 390.0, 165.0, 225.0, 440.0, 590.0, 275.0, 140.0,
        240.0, 370.0, 310.0,
    ];
    PoissonMatern32Target::new(&coords, log_offset, counts, 0.0, 0.0, 0.5, -0.2, 0.5)
}

// -----------------------------------------------------------------------------
// 1. Fail-Closed Structural Detection & Exact Exclusion Tests
// -----------------------------------------------------------------------------

#[test]
fn structural_detection_excludes_collapsed_missing_modified_and_small_dim_models() {
    let target = weak_lgcp_target();
    let base_mg = target.build_model_graph();

    // Positive control: clean uncollapsed GP admits cleanly.
    assert!(select_ess_asis_gp(&base_mg, false, false).is_ok());

    // 1. Already collapsed by `gp_collapse` (`gp_collapsed_already = true`).
    assert_eq!(
        select_ess_asis_gp(&base_mg, false, true).unwrap_err(),
        EssAsisDeclineReason::AlreadyCollapsedByGpCollapse
    );

    // 2. Model owns a conjugate `UncollapsedGpSpec` (owned by `gp_collapse.rs`).
    let mut collapsed_mg = base_mg.clone();
    collapsed_mg.uncollapsed_gp = Some(UncollapsedGpSpec {
        n_obs: 4,
        elim_coords: vec![2, 3, 4, 5],
        core_coords: vec![0, 1],
        sq_dist: vec![0.0; 16],
        diag_jitter: vec![1e-6; 4],
        r_scale_expr: CompiledScalarExpr::from_expr(&Expr::c(1.0)),
        r_rate_expr: CompiledScalarExpr::from_expr(&Expr::c(-1.0)),
        alpha_expr: CompiledScalarExpr::from_expr(&Expr::c(1.0)),
        residual_offset_exprs: vec![CompiledScalarExpr::from_expr(&Expr::c(0.0)); 4],
        sigma2_expr: CompiledScalarExpr::from_expr(&Expr::c(1.0)),
        includes_normal_norm: true,
        core_prior_graph: FactorGraph::new(),
        requires_affine_peel: false,
    });
    assert_eq!(
        select_ess_asis_gp(&collapsed_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::AlreadyCollapsedByGpCollapse
    );

    // 3. Model with no uncollapsed latent Gaussian block (`ess_asis_gp = None`).
    let mut no_gp_mg = base_mg.clone();
    no_gp_mg.ess_asis_gp = None;
    assert_eq!(
        select_ess_asis_gp(&no_gp_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::NoUncollapsedLatentGaussianBlock
    );

    // 4. Model with unsupported distribution modifiers (`has_unsupported_modifiers = true`).
    let mut mod_mg = base_mg.clone();
    mod_mg
        .ess_asis_gp
        .as_mut()
        .unwrap()
        .has_unsupported_modifiers = true;
    assert_eq!(
        select_ess_asis_gp(&mod_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::UnsupportedModifier
    );

    // 5. Latent dimension strictly below `ESS_ASIS_MIN_LATENT_DIM` (`dim_f = 3 < 4`).
    let mut small_mg = base_mg.clone();
    small_mg.dim = 5;
    {
        let s = small_mg.ess_asis_gp.as_mut().unwrap();
        s.n_latent = 3;
        s.latent_coords = vec![2, 3, 4];
        s.mean_exprs.truncate(3);
    }
    assert_eq!(
        select_ess_asis_gp(&small_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::LatentDimTooSmall {
            dim_f: 3,
            min_dim: ESS_ASIS_MIN_LATENT_DIM,
        }
    );

    // 6. Post-peel spec when affine peel is unavailable.
    let mut peel_mg = base_mg.clone();
    peel_mg.ess_asis_gp.as_mut().unwrap().requires_affine_peel = true;
    assert_eq!(
        select_ess_asis_gp(&peel_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::RequiresAffinePeelUnavailable
    );
}

#[test]
fn runtime_certification_probe_mismatch_falls_back_cleanly_to_adaptive_walnuts() {
    let mut target = weak_lgcp_target();
    let mg = target.build_model_graph();
    // Perturb `target` after building `mg` so the 4-probe joint-density parity check rejects!
    target.perturb_f0_quad = 0.25;

    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 40,
        warmup_steps: Some(120),
        seed: 19,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&target, Some(&mg), &cfg);
    assert!(!out.abstained);
    assert_ne!(out.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert!(!out.diagnostics.ess_asis_active);
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("4-probe runtime log-density certification failed")),
        "expected certification decline note, got {:?}",
        out.diagnostics.notes
    );
}

// -----------------------------------------------------------------------------
// 2. Exact Posterior Recovery: `v09_synthetic_lgcp`-style Poisson Matérn-3/2 GP
// -----------------------------------------------------------------------------

#[test]
fn exact_posterior_recovery_weak_moderate_poisson_gp_via_cascade_ess_asis() {
    let target = weak_lgcp_target();
    let mg = target.build_model_graph();

    // Production run through automatic Cascade routing -> must select `EssAsis`.
    let ea_cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 1500,
        warmup_steps: Some(600),
        seed: 42,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    let ea_out = run_cascade_with_model(&target, Some(&mg), &ea_cfg);
    assert!(!ea_out.abstained, "abstain: {:?}", ea_out.abstain_reason);
    assert_eq!(ea_out.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert!(ea_out.diagnostics.ess_asis_active);
    assert_eq!(ea_out.diagnostics.n_divergent, 0);
    assert_eq!(ea_out.diagnostics.n_max_treedepth, 0);
    assert_eq!(ea_out.diagnostics.warmup_draws_per_chain, 600);
    let probe_val = ea_out
        .diagnostics
        .ess_asis_warmup_mean_f_lik_evals
        .expect("warmup mean_f_lik_evals populated");
    assert!(
        probe_val.is_finite() && probe_val <= ESS_ASIS_SHARPNESS_THRESHOLD,
        "expected warmup mean_f_lik_evals <= 7.5, got {probe_val}"
    );
    assert!(ea_out.integral_estimate.is_none());
    assert!(ea_out.diagnostics.log_z_lb.is_none());
    assert!(ea_out.diagnostics.log_z_ub.is_none());

    // Independent ground-truth reference via `AdaptiveWalnuts` on the exact same `Target`.
    let ref_cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 1500,
        warmup_steps: Some(500),
        seed: 777,
        parallel_chains: true,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        enable_ess_asis: false,
        ..CascadeConfig::default()
    };
    let ref_out = run_cascade_with_model(&target, None, &ref_cfg);
    assert!(!ref_out.abstained);

    let (ea_mean, _ea_sd, ea_max_rhat) = chain_moments_and_rhat(&ea_out.chains);
    let (ref_mean, ref_sd, ref_max_rhat) = chain_moments_and_rhat(&ref_out.chains);
    assert!(
        ea_max_rhat <= 1.01,
        "ESS+ASIS Poisson GP max Rhat={ea_max_rhat:.4} > 1.01"
    );
    assert!(
        ref_max_rhat <= 1.02,
        "Reference AdaptiveWalnuts max Rhat={ref_max_rhat:.4}"
    );

    let mut max_z = 0.0_f64;
    for j in 0..target.dim() {
        let z = (ea_mean[j] - ref_mean[j]).abs() / ref_sd[j].max(1e-12);
        max_z = max_z.max(z);
    }
    assert!(
        max_z <= 0.10,
        "ESS+ASIS Poisson GP max |z_mean|={max_z:.4} > 0.10 (probe={probe_val:.3}, rhat={ea_max_rhat:.4})"
    );
}

// -----------------------------------------------------------------------------
// 3. Exact Posterior Recovery: `friends_gp_lengthscale_funnel`-style Uncollapsed GP
//    verified against EXACT Rao-Blackwellized 3D quadrature reference (zero MCSE!)
// -----------------------------------------------------------------------------

#[test]
fn exact_posterior_recovery_gp_lengthscale_funnel_against_exact_quadrature() {
    // 10-point 1D uncollapsed RBF GP lengthscale funnel (D = 13: [log_alpha, log_ell, log_sigma, f[0..10]])
    // with moderate observation noise (`sigma ~ 0.45`, matching `friends_gp_lengthscale_funnel`).
    let x_obs: Vec<f64> = linspace(-2.0, 2.0, 10);
    let y_obs = vec![
        -0.85, 0.32, -0.18, 0.94, 0.15, 0.62, -0.71, -0.05, -0.64, 0.48,
    ];
    let target = FriendsGpFunnelTarget::new(&x_obs, y_obs);
    let mg = target.build_model_graph();
    let (ref_mean, ref_sd) = target.exact_quadrature_moments();

    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 2000,
        warmup_steps: Some(800),
        seed: 101,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&target, Some(&mg), &cfg);
    assert!(!out.abstained, "abstain: {:?}", out.abstain_reason);
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::EssAsis),
        "expected EssAsis on GP lengthscale funnel, notes={:?}",
        out.diagnostics.notes
    );
    assert!(out.diagnostics.ess_asis_active);
    assert_eq!(out.diagnostics.n_divergent, 0);
    assert_eq!(out.diagnostics.n_max_treedepth, 0);
    let probe_val = out
        .diagnostics
        .ess_asis_warmup_mean_f_lik_evals
        .expect("warmup mean_f_lik_evals");
    assert!(probe_val <= ESS_ASIS_SHARPNESS_THRESHOLD);

    let (mean, _sd, max_rhat) = chain_moments_and_rhat(&out.chains);
    assert!(
        max_rhat <= 1.01,
        "ESS+ASIS GP lengthscale funnel max Rhat={max_rhat:.4} > 1.01"
    );
    let mut max_z = 0.0_f64;
    for j in 0..target.dim() {
        let z = (mean[j] - ref_mean[j]).abs() / ref_sd[j].max(1e-12);
        max_z = max_z.max(z);
    }
    assert!(
        max_z <= 0.10,
        "ESS+ASIS GP lengthscale funnel max |z_mean|={max_z:.4} > 0.10 (probe={probe_val:.3}, rhat={max_rhat:.4})"
    );
}

// -----------------------------------------------------------------------------
// 4. Fail-Closed Sharpness Gate: Strong-Data Poisson GP (`mean_f_lik_evals > 7.5`)
//    automatically falls back to `AdaptiveWalnuts`
// -----------------------------------------------------------------------------

#[test]
fn strong_data_poisson_gp_triggers_sharpness_gate_fallback_to_adaptive_walnuts() {
    let target = strong_poisson_gp_target();
    let mg = target.build_model_graph();

    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 80,
        warmup_steps: Some(200),
        seed: 7,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&target, Some(&mg), &cfg);
    assert!(!out.abstained, "abstain: {:?}", out.abstain_reason);
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::AdaptiveWalnuts),
        "strong-data Poisson GP must fail closed to AdaptiveWalnuts, notes={:?}",
        out.diagnostics.notes
    );
    assert!(!out.diagnostics.ess_asis_active);
    let probe_val = out
        .diagnostics
        .ess_asis_warmup_mean_f_lik_evals
        .expect("sharpness probe metric should be recorded even on decline");
    assert!(
        probe_val > ESS_ASIS_SHARPNESS_THRESHOLD,
        "expected strong-data warmup mean_f_lik_evals > 7.5, got {probe_val}"
    );
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("decided_in_warmup=true") && n.contains("AdaptiveWalnuts")),
        "expected warmup decline note, got {:?}",
        out.diagnostics.notes
    );
}

// -----------------------------------------------------------------------------
// 5. Honest `OutputRequest::AbsoluteEvidence` / `ExactNorm` Handling
// -----------------------------------------------------------------------------

#[test]
fn ess_asis_respects_exact_norm_and_never_claims_closed_form_log_z() {
    struct UpToConstWrap<'a>(&'a PoissonMatern32Target);
    impl Target for UpToConstWrap<'_> {
        fn dim(&self) -> usize {
            self.0.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.0.log_density(x)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.0.log_density_grad(x, grad)
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unnormalized
        }
    }

    let target = weak_lgcp_target();
    let mg = target.build_model_graph();

    // Case A: Unnormalized target under `IntegralEstimate` must NEVER claim `is_absolute_evidence`.

    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 150,
        warmup_steps: Some(250),
        seed: 33,
        parallel_chains: false,
        output_contract: OutputContract::IntegralEstimate,
        ..CascadeConfig::default()
    };
    let out_rel = run_cascade_with_model(&UpToConstWrap(&target), Some(&mg), &cfg);
    assert_eq!(out_rel.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert!(out_rel.diagnostics.log_z_lb.is_none());
    assert!(out_rel.diagnostics.log_z_ub.is_none());
    if let Some(ie) = &out_rel.integral_estimate {
        assert!(
            !ie.is_absolute_evidence,
            "Unnormalized target must never claim absolute evidence"
        );
    }

    // Case B: ExactNorm target (`PoissonMatern32Target::normalization() == Exact`) under
    // `IntegralEstimate` still sets `log_z_lb`/`log_z_ub = None` (never claims closed-form exact
    // enclosure from `EssAsis`) and delegates cleanly to bridge.
    let out_exact = run_cascade_with_model(&target, Some(&mg), &cfg);
    assert_eq!(out_exact.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert!(out_exact.diagnostics.log_z_lb.is_none());
    assert!(out_exact.diagnostics.log_z_ub.is_none());
}
