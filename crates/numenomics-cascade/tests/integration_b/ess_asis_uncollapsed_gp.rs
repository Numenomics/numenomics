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
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use numenomics_cascade::cascade::engine::elliptical_asis::{
    ESS_ASIS_CERT_PROBE_EVALS, ESS_ASIS_MIN_LATENT_DIM, ESS_ASIS_SHARPNESS_THRESHOLD,
    EssAsisConfig, EssAsisSpecModel, trsv_lower_in_place,
};
use numenomics_cascade::cascade::engine::whitebox::select_ess_asis_gp;
use numenomics_cascade::{
    CascadeConfig, CascadeKernel, EssAsisDeclineReason, OutputContract, Target,
    run_cascade_with_model,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_diag::DiagnosticWorkspace;
use numenomics_ir::graph::{
    CompiledOpaqueSpec, CompiledSubDensity, Expr, FactorGraph, FactorKind, LinearGaussianSpec,
    NoiseKind, OffsetKind, OpaqueDensity, OpaqueLeafSpec,
};
use numenomics_ir::linalg::cholesky_f64;
use numenomics_ir::model_graph::UncollapsedGpSpec;
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::{
    AffinePeel, CompiledScalarExpr, EssAsisGpSpec, EssAsisKernelSpec, EssAsisLikelihoodSpec,
    EssAsisPriorParam, EssAsisProvenance, ModelGraph, NativeDensityBuilder,
};

const LN_2: f64 = core::f64::consts::LN_2;

// -----------------------------------------------------------------------------
// Helper: Exact Target + ModelGraph for `v09_synthetic_lgcp`-style Poisson Matérn-3/2 GP
// -----------------------------------------------------------------------------

/// Build a pure immutable `numenomics-ir` [`CompiledSubDensity`] evaluating the Matérn-3/2 GP
/// prior `log N(f | mean_val, K(exp(log_a), exp(log_l)))` over `u = [log_a, log_l, f_0..f_{n-1}]`.
fn compile_matern32_gp_prior(
    n: usize,
    dist: &[f64],
    jitter: f64,
    mean_val: f64,
) -> CompiledSubDensity {
    let dim = 2 + n;
    let mut b = NativeDensityBuilder::over_reals(dim);
    let a2 = b
        .bind(&(Expr::c(2.0) * Expr::slot(0)).exp())
        .expect("bind a2");
    let s3 = b
        .bind(&(Expr::c(3.0_f64.sqrt()) * (-Expr::slot(1)).exp()))
        .expect("bind s3");
    let mut packed_k = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in 0..=i {
            let entry = if i == j {
                a2.clone() + Expr::c(jitter)
            } else {
                let s = b
                    .bind(&(Expr::c(dist[i * n + j]) * s3.clone()))
                    .expect("bind s");
                a2.clone() * (Expr::c(1.0) + s.clone()) * (-s).exp()
            };
            packed_k.push(entry);
        }
    }
    let packed_l = b.cholesky_op(n, &packed_k).expect("cholesky_op");
    let rhs: Vec<Expr> = (0..n)
        .map(|i| Expr::slot(2 + i) - Expr::c(mean_val))
        .collect();
    let solved = b.solve_lower(n, &packed_l, &rhs).expect("solve_lower");
    let mut quad = Expr::c(0.0);
    let mut log_det_l = Expr::c(0.0);
    for i in 0..n {
        quad = quad + solved[i].clone() * solved[i].clone();
        log_det_l = log_det_l + packed_l[i * (i + 1) / 2 + i].clone().ln();
    }
    let lp = Expr::c(-0.5) * quad - log_det_l - Expr::c((n as f64) * HALF_LN_2PI);
    b.add_log_density(&lp).expect("add gp prior lp");
    let compiled = Arc::new(b.finish().expect("finish matern32 prior"));
    CompiledSubDensity::try_new(compiled, None, (0..dim).collect(), dim)
        .expect("CompiledSubDensity")
}

/// Build a pure immutable `numenomics-ir` [`CompiledSubDensity`] evaluating the RBF GP prior
/// `log N(f | 0, K(exp(log_a), exp(log_l)))` over `[log_a, log_l, f_0..f_{n-1}]` mapped into
/// `full_dim = 3 + n` at slots `[0, 1, 3..3+n]`.
fn compile_rbf_gp_prior(n: usize, sq_dist: &[f64], jitter: f64) -> CompiledSubDensity {
    let full_dim = 3 + n;
    let mut b = NativeDensityBuilder::over_reals(full_dim);
    let a2 = b
        .bind(&(Expr::c(2.0) * Expr::slot(0)).exp())
        .expect("bind a2");
    let inv_2l2 = b
        .bind(&(Expr::c(0.5) * (Expr::c(-2.0) * Expr::slot(1)).exp()))
        .expect("bind inv_2l2");
    let mut packed_k = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in 0..=i {
            let entry = if i == j {
                a2.clone() + Expr::c(jitter)
            } else {
                a2.clone() * (Expr::c(-sq_dist[i * n + j]) * inv_2l2.clone()).exp()
            };
            packed_k.push(entry);
        }
    }
    let packed_l = b.cholesky_op(n, &packed_k).expect("cholesky_op");
    let rhs: Vec<Expr> = (0..n).map(|i| Expr::slot(3 + i)).collect();
    let solved = b.solve_lower(n, &packed_l, &rhs).expect("solve_lower");
    let mut quad = Expr::c(0.0);
    let mut log_det_l = Expr::c(0.0);
    for i in 0..n {
        quad = quad + solved[i].clone() * solved[i].clone();
        log_det_l = log_det_l + packed_l[i * (i + 1) / 2 + i].clone().ln();
    }
    let lp = Expr::c(-0.5) * quad - log_det_l - Expr::c((n as f64) * HALF_LN_2PI);
    b.add_log_density(&lp).expect("add rbf prior lp");
    let compiled = Arc::new(b.finish().expect("finish rbf prior"));
    let arg_to_slot: Vec<usize> = [0, 1].into_iter().chain(3..full_dim).collect();
    CompiledSubDensity::try_new(compiled, None, arg_to_slot, full_dim).expect("CompiledSubDensity")
}

/// External `OpaqueDensity` used ONLY in Astra R4 negative tests to verify that arbitrary
/// user-supplied `dyn OpaqueDensity` callbacks (including those with `AtomicBool` interior
/// mutability) are unconditionally rejected by `verify_and_attach_ess_asis_gp`.
#[derive(Debug)]
struct AdversarialInteriorMutOpaque {
    n: usize,
    dist: Vec<f64>,
    jitter: f64,
    mean_val: f64,
    poison: Arc<AtomicBool>,
}

impl OpaqueDensity for AdversarialInteriorMutOpaque {
    fn log_density(&self, x: &[f64]) -> f64 {
        let log_a = x[0];
        let log_l = x[1];
        if !log_a.is_finite() || !log_l.is_finite() || log_a.abs() > 20.0 || log_l.abs() > 20.0 {
            return f64::NEG_INFINITY;
        }
        let a2 = (2.0 * log_a).exp();
        let s3 = 3.0_f64.sqrt() * (-log_l).exp();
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
            work[i] = x[2 + i] - self.mean_val;
        }
        if !trsv_lower_in_place(&cov, n, &mut work) {
            return f64::NEG_INFINITY;
        }
        let quad: f64 = work.iter().map(|v| v * v).sum();
        let log_det_l: f64 = (0..n).map(|i| cov[i * n + i].ln()).sum();
        let base = -0.5 * quad - log_det_l - (n as f64) * HALF_LN_2PI;
        if self.poison.load(Ordering::Relaxed) {
            base - 500.0 * x[2] * x[2]
        } else {
            base
        }
    }
}

#[derive(Debug)]
struct ExternalPoissonLogOpaque {
    y: f64,
    neg_lgamma_yp1: f64,
}

impl OpaqueDensity for ExternalPoissonLogOpaque {
    fn log_density(&self, x: &[f64]) -> f64 {
        let eta = x[0];
        if !eta.is_finite() || eta > 500.0 {
            return f64::NEG_INFINITY;
        }
        let lp = self.y * eta - eta.exp() + self.neg_lgamma_yp1;
        if lp.is_finite() {
            lp
        } else {
            f64::NEG_INFINITY
        }
    }
}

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
        full_fg
            .add_factor(
                "prior_log_amp",
                FactorKind::Normal,
                &[Expr::slot(0), Expr::c(self.amp_mu), Expr::c(self.amp_sd)],
            )
            .expect("full amp prior");
        full_fg
            .add_factor(
                "prior_log_ell",
                FactorKind::Normal,
                &[Expr::slot(1), Expr::c(self.ell_mu), Expr::c(self.ell_sd)],
            )
            .expect("full ell prior");
        let mv_args: Vec<Expr> = (0..dim).map(Expr::slot).collect();
        let mv_sub =
            compile_matern32_gp_prior(self.n, &self.dist, self.jitter, self.mean_log_intensity);
        full_fg
            .add_factor(
                "gp_prior",
                FactorKind::CompiledOpaque(CompiledOpaqueSpec::new("mv_normal", mv_sub)),
                &mv_args,
            )
            .expect("gp prior");
        for i in 0..self.n {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let k = self.counts[i] as u64;
            full_fg
                .add_factor(
                    format!("lik_{i}"),
                    FactorKind::PoissonLog { k },
                    &[Expr::c(self.log_offset[i]) + Expr::slot(2 + i)],
                )
                .expect("poisson lik");
        }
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

        let spec = EssAsisGpSpec::new_unverified(
            self.n,
            (2..dim).collect(),
            vec![0, 1],
            EssAsisPriorParam::Covariance,
            vec![CompiledScalarExpr::from_expr(&Expr::c(self.mean_log_intensity)); self.n],
            EssAsisKernelSpec::Matern32 {
                dist: self.dist.clone(),
                diag_jitter: vec![self.jitter; self.n],
                amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
                length_scale_expr: CompiledScalarExpr::from_expr(&Expr::slot(1).exp()),
            },
            EssAsisLikelihoodSpec::PoissonLog {
                counts: self.counts.clone(),
                log_offset: self.log_offset.clone(),
                linear_shift_expr: None,
            },
            phi_fg,
            Some(vec![self.amp_mu, self.ell_mu]),
            false,
            false,
        );
        mg.verify_and_attach_ess_asis_gp(spec)
            .expect("structurally verified Poisson GP spec");
        mg
    }

    fn build_unverified_model_graph(&self) -> ModelGraph {
        let mut mg = self.build_model_graph();
        let spec = mg.ess_asis_gp().expect("spec").clone();
        mg.attach_unverified_ess_asis_gp(spec);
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
        let log_a = Expr::slot(0);
        let a = log_a.clone().exp();
        let lp_a = Expr::c(-0.5) * (a / Expr::c(2.0)).square()
            - Expr::c(2.0_f64.ln() + HALF_LN_2PI - LN_2)
            + log_a;
        let log_s = Expr::slot(2);
        let s = log_s.clone().exp();
        let lp_s = Expr::c(-0.5) * s.square() - Expr::c(HALF_LN_2PI - LN_2) + log_s;

        let mut full_fg = FactorGraph::new();
        full_fg
            .add_block("u", VarType::Continuous, &[dim], false)
            .expect("full block");
        full_fg
            .add_factor(
                "prior_alpha",
                FactorKind::Expression,
                std::slice::from_ref(&lp_a),
            )
            .expect("full alpha");
        full_fg
            .add_factor(
                "prior_log_ell",
                FactorKind::Normal,
                &[Expr::slot(1), Expr::c(0.0), Expr::c(0.7)],
            )
            .expect("full ell");
        full_fg
            .add_factor(
                "prior_sigma",
                FactorKind::Expression,
                std::slice::from_ref(&lp_s),
            )
            .expect("full sigma");
        let mv_args: Vec<Expr> = [0, 1].into_iter().chain(3..dim).map(Expr::slot).collect();
        let mv_sub = compile_rbf_gp_prior(self.n, &self.sq_dist, self.jitter);
        full_fg
            .add_factor(
                "gp_prior",
                FactorKind::CompiledOpaque(CompiledOpaqueSpec::new("mv_normal", mv_sub)),
                &mv_args,
            )
            .expect("full gp prior");
        for (i, &y_i) in self.y_obs.iter().enumerate().take(self.n) {
            full_fg
                .add_factor(
                    format!("lik_{i}"),
                    FactorKind::Normal,
                    &[Expr::c(y_i), Expr::slot(3 + i), Expr::slot(2).exp()],
                )
                .expect("full normal lik");
        }
        let mut mg = ModelGraph::from_factor_graph("test_friends_gp_funnel", full_fg);

        let mut phi_fg = FactorGraph::new();
        phi_fg
            .add_block("phi", VarType::Continuous, &[3], false)
            .expect("phi block");
        phi_fg
            .add_factor("prior_alpha", FactorKind::Expression, &[lp_a])
            .expect("alpha");
        phi_fg
            .add_factor(
                "prior_log_ell",
                FactorKind::Normal,
                &[Expr::slot(1), Expr::c(0.0), Expr::c(0.7)],
            )
            .expect("ell");
        phi_fg
            .add_factor("prior_sigma", FactorKind::Expression, &[lp_s])
            .expect("sigma");

        let spec = EssAsisGpSpec::new_unverified(
            self.n,
            (3..dim).collect(),
            vec![0, 1, 2],
            EssAsisPriorParam::Covariance,
            vec![CompiledScalarExpr::from_expr(&Expr::c(0.0)); self.n],
            EssAsisKernelSpec::Rbf {
                sq_dist: self.sq_dist.clone(),
                diag_jitter: vec![self.jitter; self.n],
                amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
                length_scale_expr: CompiledScalarExpr::from_expr(&Expr::slot(1).exp()),
            },
            EssAsisLikelihoodSpec::Normal {
                y: self.y_obs.clone(),
                offset: vec![0.0; self.n],
                scale_expr: CompiledScalarExpr::from_expr(&Expr::slot(2).exp()),
                linear_shift_expr: None,
            },
            phi_fg,
            Some(vec![0.0, 0.0, -0.5]),
            false,
            false,
        );
        mg.verify_and_attach_ess_asis_gp(spec)
            .expect("structurally verified RBF GP funnel spec");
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
    no_gp_mg.clear_ess_asis_gp();
    assert_eq!(
        select_ess_asis_gp(&no_gp_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::NoUncollapsedLatentGaussianBlock
    );

    // 4. Model with unsupported distribution modifiers (`has_unsupported_modifiers = true`)
    //    is rejected by structural verification.
    let base_spec = base_mg.ess_asis_gp().expect("base spec");
    let mut mod_mg = base_mg.clone();
    mod_mg.clear_ess_asis_gp();
    let mod_spec = EssAsisGpSpec::new_unverified(
        base_spec.n_latent(),
        base_spec.latent_coords().to_vec(),
        base_spec.phi_coords().to_vec(),
        base_spec.prior_param(),
        base_spec.mean_exprs().to_vec(),
        base_spec.kernel().clone(),
        base_spec.likelihood().clone(),
        base_spec.phi_prior_graph().clone(),
        base_spec.initial_phi().map(<[f64]>::to_vec),
        true,
        false,
    );
    assert!(mod_mg.verify_and_attach_ess_asis_gp(mod_spec).is_err());
    assert!(mod_mg.ess_asis_gp().is_none());

    // 5. Latent dimension strictly below `ESS_ASIS_MIN_LATENT_DIM` (`dim_f = 3 < 4`).
    let small_coords = [[0.0, 0.0], [0.4, 0.1], [0.8, 0.2]];
    let small_target = PoissonMatern32Target::new(
        &small_coords,
        vec![0.0; 3],
        vec![1.0, 2.0, 1.0],
        0.5,
        -0.7,
        0.5,
        -0.4,
        0.6,
    );
    let small_mg = small_target.build_model_graph();
    assert_eq!(
        select_ess_asis_gp(&small_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::LatentDimTooSmall {
            dim_f: 3,
            min_dim: ESS_ASIS_MIN_LATENT_DIM,
        }
    );

    // 6. Peeled ModelGraph (`requires_affine_peel` or `affine_peel.is_some()`) is strictly
    //    rejected by `verify_and_attach_ess_asis_gp` and invalidates `has_verified_ess_asis_gp()`.
    let mut peel_mg = base_mg.clone();
    peel_mg.clear_ess_asis_gp();
    peel_mg.requires_affine_peel = true;
    let peel_spec = EssAsisGpSpec::new_unverified(
        base_spec.n_latent(),
        base_spec.latent_coords().to_vec(),
        base_spec.phi_coords().to_vec(),
        base_spec.prior_param(),
        base_spec.mean_exprs().to_vec(),
        base_spec.kernel().clone(),
        base_spec.likelihood().clone(),
        base_spec.phi_prior_graph().clone(),
        base_spec.initial_phi().map(<[f64]>::to_vec),
        false,
        true,
    );
    assert!(
        peel_mg.verify_and_attach_ess_asis_gp(peel_spec).is_err(),
        "peeled ModelGraph must be rejected by verify_and_attach_ess_asis_gp"
    );
    let mut affine_mutated_mg = base_mg.clone();
    let d = affine_mutated_mg.dim;
    let mut eye = vec![0.0_f64; d * d];
    for i in 0..d {
        eye[i * d + i] = 1.0;
    }
    affine_mutated_mg.affine_peel = AffinePeel::new(eye, vec![0.0; d], d, "u");
    assert!(
        !affine_mutated_mg.has_verified_ess_asis_gp(),
        "attaching affine_peel after verification must invalidate ESS+ASIS provenance"
    );
    assert_eq!(
        select_ess_asis_gp(&affine_mutated_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::UnverifiedProvenance
    );

    // 7. Empty FactorGraph and FactorGraph with extra latent potential MUST be rejected by
    //    `verify_and_attach_ess_asis_gp`, and mutating `mg.graph` post-verification MUST
    //    invalidate `has_verified_ess_asis_gp()`.
    let mut blank_fg = FactorGraph::new();
    blank_fg
        .add_block("u", VarType::Continuous, &[base_mg.dim], false)
        .expect("block");
    let mut empty_mg = ModelGraph::from_factor_graph("empty", blank_fg);
    assert!(
        empty_mg
            .verify_and_attach_ess_asis_gp(base_spec.clone())
            .is_err(),
        "empty FactorGraph must never mint CompilerVerified provenance"
    );

    let mut extra_pot_mg = base_mg.clone();
    extra_pot_mg.clear_ess_asis_gp();
    extra_pot_mg
        .graph
        .add_factor(
            "tail_potential",
            FactorKind::Expression,
            &[Expr::c(-100.0) * Expr::slot(2).square()],
        )
        .expect("extra latent potential");
    assert!(
        extra_pot_mg
            .verify_and_attach_ess_asis_gp(base_spec.clone())
            .is_err(),
        "extra latent potential in FactorGraph must reject ESS+ASIS structural verification"
    );

    let mut tampered_mg = base_mg.clone();
    assert!(tampered_mg.has_verified_ess_asis_gp());
    tampered_mg
        .graph
        .add_factor(
            "post_verify_mutation",
            FactorKind::Expression,
            &[Expr::c(-1.0) * Expr::slot(2).square()],
        )
        .expect("mutate graph");
    assert!(!tampered_mg.has_verified_ess_asis_gp());
    assert_eq!(
        select_ess_asis_gp(&tampered_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::UnverifiedProvenance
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
        out.diagnostics.notes.iter().any(|n| {
            n.contains("decided_in_warmup=true")
                && n.contains("falling back to standard Cascade routing")
        }),
        "expected accurate warmup decline note, got {:?}",
        out.diagnostics.notes
    );
    assert!(
        !out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("falling back to AdaptiveWalnuts")),
        "notes must never hardcode AdaptiveWalnuts before routing: {:?}",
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

// -----------------------------------------------------------------------------
// 6. Astra R1 Regression Tests (P1 #1, P1 #2, P2 #3, P2 #4, P2 #5)
// -----------------------------------------------------------------------------

#[test]
fn uncertified_spec_never_replaces_oracle_with_extra_tail_potential() {
    /// Oracle identical to `PoissonMatern32Target` on `|f[0]| <= 0.5` (including all 4 local
    /// probe points), plus an extra tail potential `-100 * max(0, |f[0]| - 0.5)^2`.
    struct TailPotentialTarget {
        base: PoissonMatern32Target,
    }

    impl Target for TailPotentialTarget {
        fn dim(&self) -> usize {
            self.base.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let excess = (x[2].abs() - 0.5).max(0.0);
            self.base.log_density(x) - 100.0 * excess * excess
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let lp = self.base.log_density_grad(x, grad);
            let excess = (x[2].abs() - 0.5).max(0.0);
            if excess > 0.0 {
                grad[2] -= 200.0 * excess * x[2].signum();
            }
            lp - 100.0 * excess * excess
        }
    }

    let base = weak_lgcp_target();
    let tail_target = TailPotentialTarget { base };
    let unverified_mg = tail_target.base.build_unverified_model_graph();
    let spec = unverified_mg.ess_asis_gp().expect("spec");
    assert_eq!(spec.provenance(), EssAsisProvenance::Unverified);
    assert!(unverified_mg.global_transport_only_clone().is_none());
    assert!(
        unverified_mg
            .compiler_verified_ess_asis_only_clone()
            .is_none()
    );

    // Direct selector and adapter must BOTH reject unverified provenance cleanly.
    assert_eq!(
        select_ess_asis_gp(&unverified_mg, false, false).unwrap_err(),
        EssAsisDeclineReason::UnverifiedProvenance
    );
    assert!(EssAsisSpecModel::from_model_spec(&tail_target, tail_target.dim(), spec).is_none());

    // Deserializing a compiler-verified spec must ALSO reset provenance to Unverified.
    let verified_mg = tail_target.base.build_model_graph();
    let json = serde_json::to_string(&verified_mg).expect("serialize ModelGraph");
    let deserialized_mg: ModelGraph = serde_json::from_str(&json).expect("deserialize ModelGraph");
    assert_eq!(
        deserialized_mg.ess_asis_gp().expect("spec").provenance(),
        EssAsisProvenance::Unverified
    );
    assert!(
        deserialized_mg
            .compiler_verified_ess_asis_only_clone()
            .is_none()
    );

    // Cascade must refuse density replacement under BOTH `require_certified_lift = true` and `false`
    // for an unverified spec.
    for require_certified_lift in [true, false] {
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            warmup_steps: Some(100),
            seed: 17,
            parallel_chains: false,
            require_certified_lift,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&tail_target, Some(&unverified_mg), &cfg);
        assert_ne!(
            out.diagnostics.kernel,
            Some(CascadeKernel::EssAsis),
            "unverified spec must never replace oracle (require_certified_lift={require_certified_lift})"
        );
        assert!(!out.diagnostics.ess_asis_active);
    }

    // Even if a genuinely verified `ModelGraph` from `base` is mis-paired against
    // `tail_target` (whose extra `-100 * max(0, |f[0]| - 0.5)^2` potential is zero on all 4
    // local probe points), the post-sampling oracle audit catches extreme-tail draws and
    // refuses to release draws from the wrong posterior!
    let mispaired_out = run_cascade_with_model(
        &tail_target,
        Some(&verified_mg),
        &CascadeConfig {
            n_chains: 2,
            draws_per_chain: 80,
            warmup_steps: Some(120),
            seed: 17,
            parallel_chains: false,
            require_certified_lift: true,
            ..CascadeConfig::default()
        },
    );
    assert!(
        mispaired_out.abstained || mispaired_out.diagnostics.kernel != Some(CascadeKernel::EssAsis),
        "mis-paired verified ModelGraph + tail-potential oracle must NEVER release unverified ESS+ASIS draws: {:?}",
        mispaired_out.diagnostics.notes
    );
    if mispaired_out.diagnostics.kernel == Some(CascadeKernel::EssAsis) {
        assert!(mispaired_out.abstained);
        assert_eq!(mispaired_out.chains.len(), 0);
        assert!(
            mispaired_out
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("post-sampling oracle audit failed")),
            "expected post-sampling oracle audit note, got {:?}",
            mispaired_out.diagnostics.notes
        );
    }
}

#[test]
fn huge_constant_offset_1e12_does_not_widen_certification_tolerance() {
    struct ShiftedOracle<'a> {
        inner: &'a PoissonMatern32Target,
        offset: f64,
    }

    impl Target for ShiftedOracle<'_> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.inner.log_density(x) + self.offset
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.inner.log_density_grad(x, grad) + self.offset
        }
    }

    let mut wrong_target = weak_lgcp_target();
    let mg = wrong_target.build_model_graph();
    let spec = mg.ess_asis_gp().expect("spec");
    // Perturb `wrong_target` by ~0.03 nats across probes and add a huge +1e12 constant offset.
    // Previously `CERT_REL_TOL * 1e12 = 1000` nats falsely accepted this wrong density!
    wrong_target.perturb_f0_quad = 0.25;
    let shifted_wrong = ShiftedOracle {
        inner: &wrong_target,
        offset: 1e12,
    };

    let ea_wrong =
        EssAsisSpecModel::from_model_spec(&shifted_wrong, shifted_wrong.dim(), spec).expect("spec");
    let (ok_wrong, evals_wrong) = ea_wrong.certify_against_inner();
    assert!(
        !ok_wrong,
        "offset +1e12 must NOT widen tolerance to accept a wrong density (evals={evals_wrong})"
    );
    assert!((2..=ESS_ASIS_CERT_PROBE_EVALS).contains(&evals_wrong));

    // End-to-end Cascade also declines ESS+ASIS on the shifted wrong oracle.
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        warmup_steps: Some(100),
        seed: 23,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&shifted_wrong, Some(&mg), &cfg);
    assert_ne!(out.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert!(!out.diagnostics.ess_asis_active);

    // Positive control: exact unperturbed target with a moderate constant offset still certifies.
    let exact_target = weak_lgcp_target();
    let shifted_exact = ShiftedOracle {
        inner: &exact_target,
        offset: 1e4,
    };
    let ea_exact =
        EssAsisSpecModel::from_model_spec(&shifted_exact, shifted_exact.dim(), spec).expect("spec");
    let (ok_exact, evals_exact) = ea_exact.certify_against_inner();
    assert!(ok_exact, "exact density with moderate offset must certify");
    assert_eq!(evals_exact, ESS_ASIS_CERT_PROBE_EVALS);
}

#[test]
fn cascade_ess_asis_respects_small_finite_eval_budgets_serial_and_parallel() {
    struct AtomicCountedTarget<'a, T: Target> {
        inner: &'a T,
        evals: AtomicU64,
    }

    impl<T: Target> Target for AtomicCountedTarget<'_, T> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.evals.fetch_add(1, Ordering::AcqRel);
            self.inner.log_density(x)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.evals.fetch_add(1, Ordering::AcqRel);
            self.inner.log_density_grad(x, grad)
        }
    }

    let base = weak_lgcp_target();
    let mg = base.build_model_graph();

    for parallel in [false, true] {
        for max_evals in [68_usize, 120, 250] {
            let counted = AtomicCountedTarget {
                inner: &base,
                evals: AtomicU64::new(0),
            };
            let cfg = CascadeConfig {
                max_evals,
                n_chains: 2,
                draws_per_chain: 40,
                warmup_steps: Some(100),
                seed: 31,
                parallel_chains: parallel,
                ..CascadeConfig::default()
            };
            let out = run_cascade_with_model(&counted, Some(&mg), &cfg);
            let actual_target_evals = counted.evals.load(Ordering::Acquire);
            assert!(
                out.diagnostics.total_evals <= max_evals as u64,
                "parallel={parallel} max_evals={max_evals}: diag total_evals={} exceeded cap",
                out.diagnostics.total_evals
            );
            assert!(
                actual_target_evals <= max_evals as u64,
                "parallel={parallel} max_evals={max_evals}: actual target evals={actual_target_evals} exceeded cap"
            );
        }

        // Also test a mid-size budget that passes upfront affordability, enters ESS+ASIS
        // warmup, and must stop cleanly at or below `max_evals`.
        let counted_mid = AtomicCountedTarget {
            inner: &base,
            evals: AtomicU64::new(0),
        };
        let mid_cap = 400_usize;
        let mid_cfg = CascadeConfig {
            max_evals: mid_cap,
            n_chains: 1,
            draws_per_chain: 20,
            warmup_steps: Some(100),
            seed: 37,
            parallel_chains: parallel,
            ..CascadeConfig::default()
        };
        let out_mid = run_cascade_with_model(&counted_mid, Some(&mg), &mid_cfg);
        assert!(
            out_mid.diagnostics.total_evals <= mid_cap as u64,
            "parallel={parallel} mid_cap={mid_cap}: diag total_evals={} exceeded cap",
            out_mid.diagnostics.total_evals
        );
    }
}

#[test]
fn weak_lgcp_tight_budgets_fallback_and_affordable_budget_uses_ess_asis() {
    let target = weak_lgcp_target();
    let mg = target.build_model_graph();

    // Small/moderate finite budgets (5k, 10k, 20k) on 2x1000 weak LGCP cannot complete full
    // ESS+ASIS warmup+production under `EssAsisConfig::default()` (`n_f_steps = 16`) — the
    // upfront affordability gate must decline ESS+ASIS cleanly so standard Cascade routing
    // produces draws instead of abstaining with 0 draws.
    for max_evals in [5_000_usize, 10_000, 20_000] {
        let out = run_cascade_with_model(
            &target,
            Some(&mg),
            &CascadeConfig {
                max_evals,
                n_chains: 2,
                draws_per_chain: 1000,
                seed: 42,
                parallel_chains: true,
                ..CascadeConfig::default()
            },
        );
        assert!(
            !out.abstained && !out.chains.is_empty() && out.chains.iter().all(|c| !c.is_empty()),
            "max_evals={max_evals}: expected Cascade fallback to produce draws, abstained={} reason={:?} notes={:?}",
            out.abstained,
            out.abstain_reason,
            out.diagnostics.notes
        );
        assert_ne!(
            out.diagnostics.kernel,
            Some(CascadeKernel::EssAsis),
            "max_evals={max_evals}: should decline ESS+ASIS upfront"
        );
        assert!(
            out.diagnostics.total_evals <= max_evals as u64,
            "max_evals={max_evals}: total_evals={} exceeded cap",
            out.diagnostics.total_evals
        );
    }

    // At an affordable budget covering full warmup + 2x1000 draws + post-audit for the default
    // `EssAsisConfig`, ESS+ASIS succeeds cleanly without falling back.
    let ea_defaults = EssAsisConfig::default();
    let affordable_budget = 2
        * (600 + 1000)
        * (ea_defaults.n_f_steps * 5
            + ea_defaults.n_phi_centered_steps
            + ea_defaults.n_phi_noncentered_steps * 2)
        + 10_000;
    let out_affordable = run_cascade_with_model(
        &target,
        Some(&mg),
        &CascadeConfig {
            max_evals: affordable_budget,
            n_chains: 2,
            draws_per_chain: 1000,
            seed: 42,
            parallel_chains: true,
            ..CascadeConfig::default()
        },
    );
    assert!(
        !out_affordable.abstained,
        "affordable budget ({affordable_budget}) should succeed cleanly with ESS+ASIS: reason={:?} notes={:?}",
        out_affordable.abstain_reason, out_affordable.diagnostics.notes
    );
    assert_eq!(
        out_affordable.diagnostics.kernel,
        Some(CascadeKernel::EssAsis)
    );
    assert_eq!(out_affordable.chains.len(), 2);
    assert_eq!(out_affordable.chains[0].len(), 1000);
    assert_eq!(out_affordable.chains[1].len(), 1000);
    assert!(
        out_affordable.diagnostics.total_evals <= affordable_budget as u64,
        "affordable budget ({affordable_budget}) exceeded: total_evals={}",
        out_affordable.diagnostics.total_evals
    );
}

#[test]
fn weak_lgcp_40k_tight_budget_falls_back_cleanly_to_standard_cascade() {
    let target = weak_lgcp_target();
    let mg = target.build_model_graph();

    // Under `EssAsisConfig::default()` (`n_f_steps = 16`), 40,000 forward evaluations cannot
    // afford 2x(600+1000) ESS+ASIS sweeps, so the upfront affordability gate must decline
    // ESS+ASIS cleanly and fall back to standard Cascade routing while respecting `max_evals`.
    let out_40k = run_cascade_with_model(
        &target,
        Some(&mg),
        &CascadeConfig {
            max_evals: 40_000,
            n_chains: 2,
            draws_per_chain: 1000,
            seed: 42,
            parallel_chains: true,
            ..CascadeConfig::default()
        },
    );
    assert!(
        !out_40k.abstained
            && !out_40k.chains.is_empty()
            && out_40k.chains.iter().all(|c| !c.is_empty()),
        "40k tight budget should fall back cleanly to standard Cascade with draws: abstained={} reason={:?} notes={:?}",
        out_40k.abstained,
        out_40k.abstain_reason,
        out_40k.diagnostics.notes
    );
    assert_ne!(
        out_40k.diagnostics.kernel,
        Some(CascadeKernel::EssAsis),
        "40k tight budget must decline ESS+ASIS upfront under n_f_steps={}",
        EssAsisConfig::default().n_f_steps
    );
    assert!(
        out_40k.diagnostics.total_evals <= 40_000,
        "40k budget exceeded: total_evals={}",
        out_40k.diagnostics.total_evals
    );
}

#[test]
fn cascade_ess_asis_production_budget_exhaustion_abstains_without_rerouting() {
    // Moderate-sharpness 10-site Poisson GP (`mean_f_lik_evals` ~ 5.5 <= 7.5): passes warmup
    // sharpness gate cleanly, while actual evals/sweep (~11.5) slightly exceed the upfront
    // expected estimate (10/sweep), allowing a tight budget just above the upfront gate to
    // pass warmup and exhaust mid-production.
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
    let log_offset = vec![2.5; coords.len()];
    let counts = vec![12.0, 18.0, 10.0, 24.0, 15.0, 30.0, 18.0, 11.0, 19.0, 22.0];
    let target = PoissonMatern32Target::new(&coords, log_offset, counts, 0.0, -0.3, 0.5, -0.3, 0.5);
    let mg = target.build_model_graph();

    let baseline = run_cascade_with_model(
        &target,
        Some(&mg),
        &CascadeConfig {
            n_chains: 1,
            draws_per_chain: 200,
            warmup_steps: Some(100),
            seed: 55,
            parallel_chains: false,
            ..CascadeConfig::default()
        },
    );
    assert_eq!(
        baseline.diagnostics.kernel,
        Some(CascadeKernel::EssAsis),
        "baseline notes={:?}",
        baseline.diagnostics.notes
    );
    // Upfront expected_required for 1 chain, 100 warmup + 200 draws (d = 12, dep_lik_phi = false):
    // 8 (probe) + 32 (audit = 2*12 + 8) + 1 * (2 + 300 * expected_per_sweep).
    // Choose a cap strictly between `expected_required` and `baseline.diagnostics.total_evals`
    // so ESS+ASIS passes upfront affordability + warmup and exhausts mid-production!
    let ea_defaults = EssAsisConfig::default();
    let expected_per_sweep = (ea_defaults.n_sub_sweeps.max(1) as u64)
        * ((ea_defaults.n_f_steps.max(1) as u64) * 4
            + (ea_defaults.n_phi_centered_steps as u64)
            + (ea_defaults.n_phi_noncentered_steps as u64) * 2);
    let expected_required = 8 + 32 + 2 + 300 * expected_per_sweep;
    let cap_u64 = (expected_required + 20).max(baseline.diagnostics.warmup_evals + 50);
    assert!(
        baseline.diagnostics.total_evals > cap_u64,
        "expected baseline total_evals ({}) > cap ({cap_u64}) to exercise mid-production exhaustion",
        baseline.diagnostics.total_evals
    );
    let cap = usize::try_from(cap_u64).expect("cap fits usize");
    let out = run_cascade_with_model(
        &target,
        Some(&mg),
        &CascadeConfig {
            max_evals: cap,
            n_chains: 1,
            draws_per_chain: 200,
            warmup_steps: Some(100),
            seed: 55,
            parallel_chains: false,
            ..CascadeConfig::default()
        },
    );
    assert!(
        out.abstained,
        "production failure must abstain cleanly rather than silently re-routing"
    );
    assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert!(out.diagnostics.ess_asis_active);
    assert!(
        out.diagnostics.total_evals <= cap as u64,
        "total_evals={} exceeded cap={cap}",
        out.diagnostics.total_evals
    );
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("aborted in production") && n.contains("refusing to re-route")),
        "expected production abort note, got {:?}",
        out.diagnostics.notes
    );
    assert!(
        !out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("declined in warmup")),
        "production failure must NEVER emit a false 'declined in warmup' diagnostic: {:?}",
        out.diagnostics.notes
    );
}

#[test]
fn out_of_bounds_scalar_expr_slot_rejected_cleanly_without_panic() {
    struct SimpleTarget(usize);
    impl Target for SimpleTarget {
        fn dim(&self) -> usize {
            self.0
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            for (g, &v) in grad.iter_mut().zip(x.iter()) {
                *g = -v;
            }
            self.log_density(x)
        }
    }

    let n = 4_usize;
    let dim = 1 + n;
    let mut full_fg = FactorGraph::new();
    full_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("full block");
    full_fg
        .add_factor(
            "prior_phi0",
            FactorKind::Normal,
            &[Expr::slot(0), Expr::c(0.0), Expr::c(1.0)],
        )
        .expect("full phi prior");
    let mv_args: Vec<Expr> = (0..dim).map(Expr::slot).collect();
    full_fg
        .add_factor(
            "gp_prior",
            FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "mv_normal".to_owned(),
                handle: None,
            }),
            &mv_args,
        )
        .expect("gp prior");
    for i in 0..n {
        full_fg
            .add_factor(
                format!("lik_{i}"),
                FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                    name: "poisson_log".to_owned(),
                    handle: None,
                }),
                &[Expr::slot(1 + i)],
            )
            .expect("poisson lik");
    }
    let mut mg = ModelGraph::from_factor_graph("test_oob_slot", full_fg);

    let mut phi_fg = FactorGraph::new();
    phi_fg
        .add_block("phi", VarType::Continuous, &[1], false)
        .expect("phi block");
    phi_fg
        .add_factor(
            "prior_phi0",
            FactorKind::Normal,
            &[Expr::slot(0), Expr::c(0.0), Expr::c(1.0)],
        )
        .expect("phi prior");

    let mut mean_exprs = vec![CompiledScalarExpr::from_expr(&Expr::c(0.0)); n];
    // Out-of-bounds slot index 1 when `d_phi == 1`!
    mean_exprs[0] = CompiledScalarExpr::from_expr(&Expr::slot(1));

    let bad_mean_spec = EssAsisGpSpec::new_unverified(
        n,
        (1..dim).collect(),
        vec![0],
        EssAsisPriorParam::Covariance,
        mean_exprs,
        EssAsisKernelSpec::Rbf {
            sq_dist: vec![0.0; n * n],
            diag_jitter: vec![1e-4; n],
            amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
            length_scale_expr: CompiledScalarExpr::from_expr(&Expr::c(1.0)),
        },
        EssAsisLikelihoodSpec::PoissonLog {
            counts: vec![1.0; n],
            log_offset: vec![0.0; n],
            linear_shift_expr: None,
        },
        phi_fg.clone(),
        None,
        false,
        false,
    );
    assert!(!bad_mean_spec.validate_expr_tapes());
    // Structural verification MUST reject out-of-bounds expression slot cleanly without panic.
    assert!(
        mg.verify_and_attach_ess_asis_gp(bad_mean_spec.clone())
            .is_err()
    );
    // Even if attached unverified, selector & adapter reject cleanly without panicking.
    mg.attach_unverified_ess_asis_gp(bad_mean_spec.clone());
    assert!(select_ess_asis_gp(&mg, false, false).is_err());

    let target = SimpleTarget(dim);
    assert!(EssAsisSpecModel::from_model_spec(&target, dim, &bad_mean_spec).is_none());

    // Also verify invalid kernel expr and corrupted out-of-bounds root.
    let bad_kernel_spec = EssAsisGpSpec::new_unverified(
        n,
        (1..dim).collect(),
        vec![0],
        EssAsisPriorParam::Covariance,
        vec![CompiledScalarExpr::from_expr(&Expr::c(0.0)); n],
        EssAsisKernelSpec::Rbf {
            sq_dist: vec![0.0; n * n],
            diag_jitter: vec![1e-4; n],
            amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(1).exp()),
            length_scale_expr: CompiledScalarExpr::from_expr(&Expr::c(1.0)),
        },
        EssAsisLikelihoodSpec::PoissonLog {
            counts: vec![1.0; n],
            log_offset: vec![0.0; n],
            linear_shift_expr: None,
        },
        phi_fg.clone(),
        None,
        false,
        false,
    );
    assert!(!bad_kernel_spec.validate_expr_tapes());
    assert!(mg.verify_and_attach_ess_asis_gp(bad_kernel_spec).is_err());

    let mut bad_root_expr = CompiledScalarExpr::from_expr(&Expr::c(0.0));
    bad_root_expr.root = 99;
    let mut bad_root_means = vec![CompiledScalarExpr::from_expr(&Expr::c(0.0)); n];
    bad_root_means[0] = bad_root_expr;
    let bad_root_spec = EssAsisGpSpec::new_unverified(
        n,
        (1..dim).collect(),
        vec![0],
        EssAsisPriorParam::Covariance,
        bad_root_means,
        EssAsisKernelSpec::Rbf {
            sq_dist: vec![0.0; n * n],
            diag_jitter: vec![1e-4; n],
            amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
            length_scale_expr: CompiledScalarExpr::from_expr(&Expr::c(1.0)),
        },
        EssAsisLikelihoodSpec::PoissonLog {
            counts: vec![1.0; n],
            log_offset: vec![0.0; n],
            linear_shift_expr: None,
        },
        phi_fg,
        None,
        false,
        false,
    );
    assert!(!bad_root_spec.validate_expr_tapes());
    assert!(mg.verify_and_attach_ess_asis_gp(bad_root_spec).is_err());

    // End-to-end Cascade must cleanly exclude the invalid spec without panicking.
    let out = run_cascade_with_model(
        &target,
        Some(&mg),
        &CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            warmup_steps: Some(100),
            seed: 13,
            parallel_chains: false,
            ..CascadeConfig::default()
        },
    );
    assert!(!out.abstained);
    assert_ne!(out.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert!(!out.diagnostics.ess_asis_active);
}

// -----------------------------------------------------------------------------
// 7. Astra R3 Regression Tests (Semantic Verification, Fingerprint Coverage,
//    Multi-Scale Certification, and Per-Coordinate Extrema Post-Audit)
// -----------------------------------------------------------------------------

#[test]
fn verify_and_attach_rejects_mismatched_spec_and_fingerprint_detects_all_mutations() {
    let target = weak_lgcp_target();
    let base_mg = target.build_model_graph();
    let valid_spec = base_mg.ess_asis_gp().expect("verified spec").clone();

    // 1. Mismatched kernel (RBF instead of Matérn-3/2) on real `ModelGraph` MUST be rejected!
    let mut wrong_kernel_mg = base_mg.clone();
    wrong_kernel_mg.clear_ess_asis_gp();
    let wrong_kernel_spec = EssAsisGpSpec::new_unverified(
        valid_spec.n_latent(),
        valid_spec.latent_coords().to_vec(),
        valid_spec.phi_coords().to_vec(),
        valid_spec.prior_param(),
        valid_spec.mean_exprs().to_vec(),
        EssAsisKernelSpec::Rbf {
            sq_dist: target.dist.iter().map(|d| d * d).collect(),
            diag_jitter: vec![target.jitter; target.n],
            amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
            length_scale_expr: CompiledScalarExpr::from_expr(&Expr::slot(1).exp()),
        },
        valid_spec.likelihood().clone(),
        valid_spec.phi_prior_graph().clone(),
        valid_spec.initial_phi().map(<[f64]>::to_vec),
        false,
        false,
    );
    assert!(
        wrong_kernel_mg
            .verify_and_attach_ess_asis_gp(wrong_kernel_spec)
            .is_err(),
        "wrong kernel (RBF vs Matern32) must be rejected by semantic verification"
    );

    // 2. Mismatched lengthscale expression (`2 * exp(phi[1])`) MUST be rejected!
    let mut wrong_ell_mg = base_mg.clone();
    wrong_ell_mg.clear_ess_asis_gp();
    let wrong_ell_spec = EssAsisGpSpec::new_unverified(
        valid_spec.n_latent(),
        valid_spec.latent_coords().to_vec(),
        valid_spec.phi_coords().to_vec(),
        valid_spec.prior_param(),
        valid_spec.mean_exprs().to_vec(),
        EssAsisKernelSpec::Matern32 {
            dist: target.dist.clone(),
            diag_jitter: vec![target.jitter; target.n],
            amplitude_expr: CompiledScalarExpr::from_expr(&Expr::slot(0).exp()),
            length_scale_expr: CompiledScalarExpr::from_expr(&(Expr::c(2.0) * Expr::slot(1).exp())),
        },
        valid_spec.likelihood().clone(),
        valid_spec.phi_prior_graph().clone(),
        valid_spec.initial_phi().map(<[f64]>::to_vec),
        false,
        false,
    );
    assert!(
        wrong_ell_mg
            .verify_and_attach_ess_asis_gp(wrong_ell_spec)
            .is_err(),
        "wrong lengthscale expression must be rejected by semantic verification"
    );

    // 3. Mismatched observation counts (`counts[0] += 5.0`) MUST be rejected!
    let mut wrong_counts = target.counts.clone();
    wrong_counts[0] += 5.0;
    let mut wrong_obs_mg = base_mg.clone();
    wrong_obs_mg.clear_ess_asis_gp();
    let wrong_obs_spec = EssAsisGpSpec::new_unverified(
        valid_spec.n_latent(),
        valid_spec.latent_coords().to_vec(),
        valid_spec.phi_coords().to_vec(),
        valid_spec.prior_param(),
        valid_spec.mean_exprs().to_vec(),
        valid_spec.kernel().clone(),
        EssAsisLikelihoodSpec::PoissonLog {
            counts: wrong_counts,
            log_offset: target.log_offset.clone(),
            linear_shift_expr: None,
        },
        valid_spec.phi_prior_graph().clone(),
        valid_spec.initial_phi().map(<[f64]>::to_vec),
        false,
        false,
    );
    assert!(
        wrong_obs_mg
            .verify_and_attach_ess_asis_gp(wrong_obs_spec)
            .is_err(),
        "wrong observation counts must be rejected by semantic verification"
    );

    // 4. `OpaqueLeaf` with `handle: None` MUST be rejected!
    let dim = target.dim();
    let mut no_handle_fg = FactorGraph::new();
    no_handle_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    no_handle_fg
        .add_factor(
            "prior_log_amp",
            FactorKind::Normal,
            &[
                Expr::slot(0),
                Expr::c(target.amp_mu),
                Expr::c(target.amp_sd),
            ],
        )
        .expect("amp");
    no_handle_fg
        .add_factor(
            "prior_log_ell",
            FactorKind::Normal,
            &[
                Expr::slot(1),
                Expr::c(target.ell_mu),
                Expr::c(target.ell_sd),
            ],
        )
        .expect("ell");
    let mv_args: Vec<Expr> = (0..dim).map(Expr::slot).collect();
    no_handle_fg
        .add_factor(
            "gp_prior",
            FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "mv_normal".to_owned(),
                handle: None,
            }),
            &mv_args,
        )
        .expect("gp");
    for i in 0..target.n {
        no_handle_fg
            .add_factor(
                format!("lik_{i}"),
                FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                    name: "poisson_log".to_owned(),
                    handle: None,
                }),
                &[Expr::slot(2 + i)],
            )
            .expect("lik");
    }
    let mut missing_handle_graph = ModelGraph::from_factor_graph("no_handle", no_handle_fg);
    assert!(
        missing_handle_graph
            .verify_and_attach_ess_asis_gp(valid_spec.clone())
            .is_err(),
        "OpaqueLeaf without evaluator handle must be rejected"
    );

    // 5. Fingerprint detects `VarBlock.ty` mutation (`Constrained(LowerBound)` vs `Continuous`).
    let mut constrained_fg = FactorGraph::new();
    constrained_fg
        .add_block(
            "u",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[dim],
            false,
        )
        .expect("constrained block");
    for f in base_mg.graph.factors() {
        constrained_fg
            .add_compiled_factor(f.clone())
            .expect("copy factor");
    }
    let mut ty_mutated_mg = base_mg.clone();
    ty_mutated_mg.graph = constrained_fg;
    assert_ne!(
        base_mg.structural_fingerprint(),
        ty_mutated_mg.structural_fingerprint(),
        "VarBlock.ty change must alter structural_fingerprint"
    );
    assert!(!ty_mutated_mg.has_verified_ess_asis_gp());

    // 6. Content-only fingerprint detects ANY mutation to immutable `CompiledOpaque` content
    //    (e.g. changing jitter inside `CompiledDensity`) OR `PoissonLog { k }`, while identical
    //    freshly-compiled immutable graphs produce the EXACT same fingerprint (zero pointer hash!).
    let fresh_mg = target.build_model_graph();
    assert_eq!(
        base_mg.structural_fingerprint(),
        fresh_mg.structural_fingerprint(),
        "content-only structural_fingerprint must be deterministic across distinct allocations"
    );

    let mut mutated_sub_fg = FactorGraph::new();
    mutated_sub_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    for f in base_mg.graph.factors() {
        let mut nf = f.clone();
        if let FactorKind::CompiledOpaque(op) = &mut nf.kind
            && op.name == "mv_normal"
        {
            let altered = compile_matern32_gp_prior(
                target.n,
                &target.dist,
                target.jitter * 10.0,
                target.mean_log_intensity,
            );
            *op = CompiledOpaqueSpec::new("mv_normal", altered);
        }
        mutated_sub_fg.add_compiled_factor(nf).expect("add factor");
    }
    let mut sub_mutated_model = base_mg.clone();
    sub_mutated_model.graph = mutated_sub_fg;
    assert_ne!(
        base_mg.structural_fingerprint(),
        sub_mutated_model.structural_fingerprint(),
        "mutating CompiledOpaque CompiledDensity constants must alter structural_fingerprint"
    );
    assert!(!sub_mutated_model.has_verified_ess_asis_gp());

    let mut mutated_count_fg = FactorGraph::new();
    mutated_count_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    for (idx, f) in base_mg.graph.factors().iter().enumerate() {
        let mut nf = f.clone();
        if let FactorKind::PoissonLog { k } = &mut nf.kind
            && idx == 3
        {
            *k += 1;
        }
        mutated_count_fg
            .add_compiled_factor(nf)
            .expect("add factor");
    }
    let mut count_mutated_model = base_mg.clone();
    count_mutated_model.graph = mutated_count_fg;
    assert_ne!(
        base_mg.structural_fingerprint(),
        count_mutated_model.structural_fingerprint(),
        "mutating PoissonLog count must alter structural_fingerprint"
    );
    assert!(!count_mutated_model.has_verified_ess_asis_gp());
}

#[test]
fn verify_and_attach_strictly_rejects_external_opaque_density_callbacks() {
    // Astra R4 regression test: ANY external `Arc<dyn OpaqueDensity>` (`FactorKind::OpaqueLeaf`)
    // MUST be unconditionally rejected by `verify_and_attach_ess_asis_gp` and
    // `has_verified_ess_asis_gp` — even when it has the exact `"mv_normal"`/`"poisson_log"`
    // names and passes every numerical probe, or carries `AtomicBool` interior mutability!
    let target = weak_lgcp_target();
    let base_mg = target.build_model_graph();
    let valid_spec = base_mg.ess_asis_gp().expect("verified spec").clone();
    let dim = target.dim();

    // Case A: External `Arc<dyn OpaqueDensity>` GP prior with `AtomicBool` interior mutability
    // (initially unpoisoned so it matches `valid_spec` identically on all probes!).
    let poison = Arc::new(AtomicBool::new(false));
    let mut ext_prior_fg = FactorGraph::new();
    ext_prior_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    for f in base_mg.graph.factors() {
        let mut nf = f.clone();
        if matches!(nf.kind, FactorKind::CompiledOpaque(_)) {
            let handle: Arc<dyn OpaqueDensity> = Arc::new(AdversarialInteriorMutOpaque {
                n: target.n,
                dist: target.dist.clone(),
                jitter: target.jitter,
                mean_val: target.mean_log_intensity,
                poison: Arc::clone(&poison),
            });
            nf.kind = FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "mv_normal".to_owned(),
                handle: Some(handle),
            });
        }
        ext_prior_fg.add_compiled_factor(nf).expect("add factor");
    }
    let mut ext_prior_model = ModelGraph::from_factor_graph("ext_prior_opaque", ext_prior_fg);
    let err = ext_prior_model
        .verify_and_attach_ess_asis_gp(valid_spec.clone())
        .expect_err("external Arc<dyn OpaqueDensity> GP prior must be strictly rejected");
    assert!(
        err.contains("OpaqueLeaf"),
        "expected OpaqueLeaf rejection message, got: {err}"
    );
    assert!(!ext_prior_model.has_verified_ess_asis_gp());
    // Even toggling the interior mutability flag cannot affect any verified graph.
    poison.store(true, Ordering::Relaxed);
    assert!(!ext_prior_model.has_verified_ess_asis_gp());

    // Case B: Pure immutable `CompiledOpaque` GP prior, but one likelihood site replaced with
    // an external `Arc<dyn OpaqueDensity>` `"poisson_log"` callback matching the exact value!
    let mut ext_lik_fg = FactorGraph::new();
    ext_lik_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    let mut replaced_lik = false;
    for f in base_mg.graph.factors() {
        let mut nf = f.clone();
        if !replaced_lik && let FactorKind::PoissonLog { k } = nf.kind {
            let y = k as f64;
            let handle: Arc<dyn OpaqueDensity> = Arc::new(ExternalPoissonLogOpaque {
                y,
                neg_lgamma_yp1: -lgamma(y + 1.0),
            });
            nf.kind = FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "poisson_log".to_owned(),
                handle: Some(handle),
            });
            replaced_lik = true;
        }
        ext_lik_fg.add_compiled_factor(nf).expect("add factor");
    }
    assert!(replaced_lik);
    let mut ext_lik_model = ModelGraph::from_factor_graph("ext_lik_opaque", ext_lik_fg);
    let err_lik = ext_lik_model
        .verify_and_attach_ess_asis_gp(valid_spec.clone())
        .expect_err("external Arc<dyn OpaqueDensity> likelihood must be strictly rejected");
    assert!(
        err_lik.contains("OpaqueLeaf"),
        "expected OpaqueLeaf rejection message, got: {err_lik}"
    );
    assert!(!ext_lik_model.has_verified_ess_asis_gp());

    // Case C: Real `serde_json::from_str` deserialized `CompiledOpaque` (`eval == None`) MUST be
    // rejected too (both direct JSON deserialization and round-trip serialization).
    let mut deser_fg = FactorGraph::new();
    deser_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    for f in base_mg.graph.factors() {
        let mut nf = f.clone();
        if let FactorKind::CompiledOpaque(ref orig_spec) = nf.kind {
            let json = serde_json::to_string(orig_spec).expect("serialize CompiledOpaqueSpec");
            let roundtrip: CompiledOpaqueSpec =
                serde_json::from_str(&json).expect("deserialize roundtrip CompiledOpaqueSpec");
            assert!(roundtrip.eval().is_none());
            let from_literal: CompiledOpaqueSpec = serde_json::from_str(r#"{"name":"mv_normal"}"#)
                .expect("deserialize literal CompiledOpaqueSpec");
            assert!(from_literal.eval().is_none());
            assert_eq!(roundtrip.name, from_literal.name);
            nf.kind = FactorKind::CompiledOpaque(from_literal);
        }
        deser_fg.add_compiled_factor(nf).expect("add factor");
    }
    let mut deser_model = ModelGraph::from_factor_graph("deser_compiled_opaque", deser_fg);
    assert!(
        deser_model
            .verify_and_attach_ess_asis_gp(valid_spec)
            .is_err(),
        "serde_json-deserialized CompiledOpaque without immutable evaluator must be rejected"
    );
    assert!(!deser_model.has_verified_ess_asis_gp());
}

#[test]
fn verify_and_attach_rejects_expression_bern_logit_and_linear_gaussian_factors() {
    // Astra R5 regression test:
    // 1. `FactorKind::Expression` labeled `"bern_logit_fake"` MUST be rejected for
    //    `EssAsisLikelihoodSpec::BernoulliLogit` (only exact `FactorKind::BernoulliLogit` is valid).
    // 2. `FactorKind::LinearGaussian` MUST be rejected for `EssAsisLikelihoodSpec::Normal`
    //    (only exact `FactorKind::Normal` is valid).
    let base_target = weak_lgcp_target();
    let n = base_target.n;
    let dim = 2 + n;
    let base_mg = base_target.build_model_graph();
    let base_spec = base_mg.ess_asis_gp().expect("verified base spec");

    // 1. BernoulliLogit graph with a `FactorKind::Expression` factor labeled `"bern_logit_fake"`.
    let y_bin: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let mut bern_fg = FactorGraph::new();
    bern_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    for f in base_mg.graph.factors() {
        if !matches!(f.kind, FactorKind::PoissonLog { .. }) {
            bern_fg.add_compiled_factor(f.clone()).expect("copy factor");
        }
    }
    for (i, &yi) in y_bin.iter().enumerate() {
        let eta = Expr::slot(2 + i);
        if i == 0 {
            // Exact BernoulliLogit expression disguised as `FactorKind::Expression` with a
            // `"bern_logit_fake"` label — MUST be rejected!
            let expr = Expr::c(yi) * eta.clone() - eta.softplus();
            bern_fg
                .add_factor("bern_logit_fake", FactorKind::Expression, &[expr])
                .expect("add fake bern_logit expression");
        } else {
            bern_fg
                .add_factor(
                    format!("bern_lik_{i}"),
                    FactorKind::BernoulliLogit { y: yi > 0.5 },
                    &[eta],
                )
                .expect("add BernoulliLogit");
        }
    }
    let bern_spec = EssAsisGpSpec::new_unverified(
        n,
        (2..dim).collect(),
        vec![0, 1],
        EssAsisPriorParam::Covariance,
        base_spec.mean_exprs().to_vec(),
        base_spec.kernel().clone(),
        EssAsisLikelihoodSpec::BernoulliLogit {
            y: y_bin,
            offset: vec![0.0; n],
            linear_shift_expr: None,
        },
        base_spec.phi_prior_graph().clone(),
        base_spec.initial_phi().map(<[f64]>::to_vec),
        false,
        false,
    );
    let mut bern_model = ModelGraph::from_factor_graph("fake_bern_expr", bern_fg);
    assert!(
        bern_model.verify_and_attach_ess_asis_gp(bern_spec).is_err(),
        "FactorKind::Expression labeled `bern_logit_fake` must be rejected by verify_and_attach_ess_asis_gp"
    );
    assert!(!bern_model.has_verified_ess_asis_gp());

    // 2. Normal GP graph where observation likelihoods are represented as
    //    `FactorKind::LinearGaussian` instead of `FactorKind::Normal` — MUST be rejected!
    let y_norm: Vec<f64> = (0..n).map(|i| 0.2 * (i as f64) - 0.5).collect();
    let mut lg_fg = FactorGraph::new();
    lg_fg
        .add_block("u", VarType::Continuous, &[dim], false)
        .expect("block");
    for f in base_mg.graph.factors() {
        if !matches!(f.kind, FactorKind::PoissonLog { .. }) {
            lg_fg.add_compiled_factor(f.clone()).expect("copy factor");
        }
    }
    let mut design = vec![0.0_f64; n * n];
    for i in 0..n {
        design[i * n + i] = 1.0;
    }
    let lg_spec = LinearGaussianSpec {
        n,
        p: n,
        design,
        y: y_norm.clone(),
        offset: OffsetKind::None,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    let mut lg_args: Vec<Expr> = (0..n).map(|i| Expr::slot(2 + i)).collect();
    lg_args.push(Expr::c(0.5));
    lg_fg
        .add_factor(
            "lin_gauss_lik",
            FactorKind::LinearGaussian(Box::new(lg_spec)),
            &lg_args,
        )
        .expect("add LinearGaussian");
    let norm_spec = EssAsisGpSpec::new_unverified(
        n,
        (2..dim).collect(),
        vec![0, 1],
        EssAsisPriorParam::Covariance,
        base_spec.mean_exprs().to_vec(),
        base_spec.kernel().clone(),
        EssAsisLikelihoodSpec::Normal {
            y: y_norm,
            offset: vec![0.0; n],
            scale_expr: CompiledScalarExpr::from_expr(&Expr::c(0.5)),
            linear_shift_expr: None,
        },
        base_spec.phi_prior_graph().clone(),
        base_spec.initial_phi().map(<[f64]>::to_vec),
        false,
        false,
    );
    let mut lg_model = ModelGraph::from_factor_graph("linear_gaussian_lik", lg_fg);
    assert!(
        lg_model.verify_and_attach_ess_asis_gp(norm_spec).is_err(),
        "FactorKind::LinearGaussian must be rejected by verify_and_attach_ess_asis_gp"
    );
    assert!(!lg_model.has_verified_ess_asis_gp());
}

#[test]
fn post_sampling_audit_catches_non_dominant_coordinate_tail_extremum() {
    /// Oracle identical to `PoissonMatern32Target` on `|f[0]| <= 0.5`, plus a coordinate-0
    /// tail penalty `-100 * max(0, |f[0]| - 0.5)^2`.
    struct Coord0TailTarget {
        base: PoissonMatern32Target,
    }

    impl Target for Coord0TailTarget {
        fn dim(&self) -> usize {
            self.base.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let excess = (x[2].abs() - 0.5).max(0.0);
            self.base.log_density(x) - 100.0 * excess * excess
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let lp = self.base.log_density_grad(x, grad);
            let excess = (x[2].abs() - 0.5).max(0.0);
            if excess > 0.0 {
                grad[2] -= 200.0 * excess * x[2].signum();
            }
            lp - 100.0 * excess * excess
        }
    }

    let base = weak_lgcp_target();
    let mg = base.build_model_graph();
    let spec = mg.ess_asis_gp().expect("verified spec");
    let tail_target = Coord0TailTarget { base };

    // 1. Multi-scale `certify_against_inner` itself immediately catches `-100 * max(0, |f[0]| - 0.5)^2`!
    let ea_tail = EssAsisSpecModel::from_model_spec(&tail_target, tail_target.dim(), spec)
        .expect("verified spec adapter");
    let (cert_ok, _cert_evals) = ea_tail.certify_against_inner();
    assert!(
        !cert_ok,
        "multi-scale certify_against_inner must catch coordinate-0 tail potential outside |f[0]| <= 0.5"
    );

    // 2. Get a valid anchor inside `|f[0]| <= 0.5` from the matching base target, then test
    //    `audit_chains_against_inner` directly on a synthetic chain of length 40 where:
    //    - Draw `k1 = 5` has `f[1] = 5.0` (dominates global `||f||_inf`), while `|f[0]| = 0.1 <= 0.5`.
    //    - Draw `k2 = 17` (deliberately NOT among the 8 spread indices `0, 5, 11, 16, 22, 27, 33, 39`)
    //      has `f[0] = 0.9 > 0.5` (triggering `-16.0` nats on `Coord0TailTarget`), while `|f[1]| = 0.2`.
    //    - All other draws stay inside `|f[i]| <= 0.3`.
    let ea_base = EssAsisSpecModel::from_model_spec(&tail_target.base, tail_target.dim(), spec)
        .expect("base adapter");
    let (base_ok, _, base_anchor) = ea_base.certify_against_inner_with_anchor();
    assert!(base_ok);
    let anchor = base_anchor.expect("anchor");

    let dim = tail_target.dim();
    let mut chain = Vec::with_capacity(40);
    for t in 0..40_usize {
        let mut draw = vec![0.0_f64; dim];
        draw[0] = -0.7 + 0.05 * ((t as f64) * 0.3).sin();
        draw[1] = -0.4 + 0.05 * ((t as f64) * 0.5).cos();
        for i in 0..tail_target.base.n {
            draw[2 + i] = 0.25 * (((t + i) as f64) * 0.7).sin();
        }
        chain.push(draw);
    }
    // `k1 = 5`: huge `f[1] = 5.0` (global `||f||_inf` winner), `f[0] = 0.1` (inside safe box).
    chain[5][2] = 0.1;
    chain[5][3] = 5.0;
    // `k2 = 17`: `f[0] = 0.9` (triggers tail penalty on coord 0 only!), `f[1] = 0.2` (non-dominant).
    chain[17][2] = 0.9;
    chain[17][3] = 0.2;

    // Positive control on matching base target passes audit cleanly.
    let (base_audit_ok, _) =
        ea_base.audit_chains_against_inner(std::slice::from_ref(&chain), anchor);
    assert!(base_audit_ok, "matching base target must pass post-audit");

    // On `Coord0TailTarget`, per-coordinate `argmax` guarantees draw `k2 = 17` is audited and caught!
    let (tail_audit_ok, tail_audit_evals) =
        ea_tail.audit_chains_against_inner(std::slice::from_ref(&chain), anchor);
    assert!(
        !tail_audit_ok,
        "per-coordinate extrema post-audit must catch non-dominant coordinate-0 excursion at draw 17 (evals={tail_audit_evals})"
    );
}

/// Regression test for `#373` latent GP undermixing (`v09_synthetic_lgcp`):
/// verifies `EssAsisConfig::default().n_f_steps >= 8` and strong latent GP mixing
/// (`max_rhat < 1.05`, `0` divergences) across all latent cells and hyperparameters on a
/// 5x5 synthetic Poisson-log Matérn-3/2 LGCP model.
#[test]
fn default_ess_asis_achieves_strong_latent_gp_mixing_on_synthetic_lgcp() {
    assert!(
        EssAsisConfig::default().n_f_steps >= 8,
        "EssAsisConfig::default().n_f_steps must be >= 8 for latent GP mixing"
    );
    let mut coords = Vec::with_capacity(25);
    for r in 0..5 {
        for c in 0..5 {
            coords.push([f64::from(r), f64::from(c)]);
        }
    }
    let log_offset = vec![0.0; 25];
    let counts: Vec<f64> = vec![
        5.0, 3.0, 4.0, 6.0, 2.0, 4.0, 7.0, 5.0, 3.0, 5.0, 6.0, 8.0, 4.0, 5.0, 3.0, 3.0, 6.0, 7.0,
        4.0, 6.0, 5.0, 4.0, 3.0, 6.0, 4.0,
    ];
    let mean_log_intensity = counts.iter().map(|&c| c.ln()).sum::<f64>() / counts.len() as f64;
    let target = PoissonMatern32Target::new(
        &coords,
        log_offset,
        counts,
        mean_log_intensity,
        -1.0,
        0.5,
        -1.0,
        1.0,
    );
    let mg = target.build_model_graph();
    let out = run_cascade_with_model(
        &target,
        Some(&mg),
        &CascadeConfig {
            n_chains: 4,
            warmup_steps: Some(400),
            draws_per_chain: 600,
            seed: 0,
            parallel_chains: true,
            ..CascadeConfig::default()
        },
    );
    assert!(
        !out.abstained,
        "synthetic LGCP abstained: {:?} notes={:?}",
        out.abstain_reason, out.diagnostics.notes
    );
    assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::EssAsis));
    assert_eq!(out.diagnostics.n_divergent, 0);
    let (_mean, _sd, max_rhat) = chain_moments_and_rhat(&out.chains);
    assert!(
        max_rhat < 1.05,
        "synthetic LGCP latent GP undermixed: max_rhat={max_rhat:.4} >= 1.05"
    );
}
