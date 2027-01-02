//! Unit tests for `crate::nuts`, organized into focused suites for core warmup/runner/orbit
//! behavior, metric algebra & fitting, WALNUTS / Omelyan integrators, and pooled multi-chain warmup.

#![allow(unused_imports)]

mod metric_tests;
mod pooled_tests;
mod walnuts_tests;

use faer::{Mat, Par, Side};
use numenomics_core::oracle::{
    DensityEvaluator, DensityOracle, EvalOutcome, GradEvaluator, OracleError,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, NutsExecutionToken};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_core::special::log_add_exp;
use numenomics_core::stats;
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;

use super::integrator::{
    NutsWorkspace, OrbitId, OrbitMeta, OrbitPool, WalnutsStepOutcome, leapfrog_step_in_place,
    log_continue, omelyan_mn2_step_in_place, walnuts_leapfrog_step,
};
use super::metric::{LOW_RANK_EIG_MAX, LR_TILE};
use super::metric_fit::{all_finite_mat, spd_fisher_geom_mean, symmetric_jacobi_eigen};
use super::pooled::median_finite;
use super::tree::{
    OrbitSpan, build_tree, check_merged_no_u_turn, no_u_turn_rho, nuts_transition,
    nuts_transition_with_walnuts_da,
};
use super::warmup::build_warmup_schedule;
use super::*;

/// Equicorrelated `d`-dimensional Gaussian `N(0, (1 - rho) I + rho 1 1^T)` with exact
/// `O(d)` density/gradient evaluation and gradient-evaluation counter.
pub(super) struct EquicorrelatedGaussian {
    pub(super) dim: usize,
    pub(super) rho: f64,
    pub(super) eval_count: usize,
}

impl EquicorrelatedGaussian {
    pub(super) fn new(dim: usize, rho: f64) -> Self {
        Self {
            dim,
            rho,
            eval_count: 0,
        }
    }
}

impl DensityEvaluator for EquicorrelatedGaussian {
    fn dim(&self) -> usize {
        self.dim
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let d_f = self.dim as f64;
        let a = 1.0 / (1.0 - self.rho);
        let b = self.rho / ((1.0 - self.rho) * (1.0 + (d_f - 1.0) * self.rho));
        let sum: f64 = theta.iter().sum();
        let sum_sq: f64 = theta.iter().map(|&x| x * x).sum();
        Ok(EvalOutcome::Finite(-0.5 * (a * sum_sq - b * sum * sum)))
    }
}

impl GradEvaluator for EquicorrelatedGaussian {
    #[allow(clippy::cast_precision_loss)]
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_count += 1;
        let d_f = self.dim as f64;
        let a = 1.0 / (1.0 - self.rho);
        let b = self.rho / ((1.0 - self.rho) * (1.0 + (d_f - 1.0) * self.rho));
        let sum: f64 = theta.iter().sum();
        let mut sum_sq = 0.0;
        for (i, &x) in theta.iter().enumerate() {
            sum_sq += x * x;
            grad_out[i] = -(a * x - b * sum);
        }
        let lp = -0.5 * (a * sum_sq - b * sum * sum);
        Ok(EvalOutcome::Finite(lp))
    }
}

/// Anisotropic diagonal Gaussian for testing smooth `RefreshKeep` adaptation.
pub(super) struct DiagGaussian {
    pub(super) prec: Vec<f64>,
}

impl DensityEvaluator for DiagGaussian {
    fn dim(&self) -> usize {
        self.prec.len()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let lp: f64 = theta
            .iter()
            .zip(self.prec.iter())
            .map(|(&x, &p)| -0.5 * p * x * x)
            .sum();
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for DiagGaussian {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0;
        for (i, (&x, &p)) in theta.iter().zip(self.prec.iter()).enumerate() {
            lp -= 0.5 * p * x * x;
            grad_out[i] = -p * x;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

/// Start a one-dimensional workspace at `(theta, p, grad)`.
pub(super) fn set_start(ws: &mut NutsWorkspace, point: [f64; 3], lp: f64, h: f64, log_path: f64) {
    let [theta, p, grad] = point;
    ws.start_from(|st_theta, st_p, st_grad, _| {
        st_theta[0] = theta;
        st_p[0] = p;
        st_grad[0] = grad;
        (lp, h, log_path)
    });
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn smooth_refresh_keep_adapts_cleanly_across_long_windows() {
    let dim = 16;
    let prec: Vec<f64> = (0..dim)
        .map(|i| if i % 2 == 0 { 0.25 } else { 16.0 })
        .collect();
    let mut eval = DiagGaussian { prec: prec.clone() };
    let cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::FisherGeometricMean,
        ..NutsConfig::default()
    };

    // n_warmup = 350 exercises RefreshKeep inside the 200-draw slow window.
    let out = run_nuts_chain_core(&mut eval, dim, 0, 350, 200, 2026_0604, &cfg, &[])
        .expect("smooth FisherGeometricMean NUTS must succeed");
    assert_eq!(out.n_divergent, 0);
    assert!(out.final_step_size.is_finite() && out.final_step_size > 0.05);

    // Verify adapted diagonal inverse mass closely tracks 1 / prec.
    for (j, (&p, &inv_m)) in prec.iter().zip(out.inv_mass_diag.iter()).enumerate() {
        let true_var = 1.0 / p;
        let ratio = inv_m / true_var;
        assert!(
            (0.4..=2.5).contains(&ratio),
            "coord {j}: inv_mass={inv_m} vs true_var={true_var} (ratio={ratio})",
        );
    }
}

/// Standard `d`-dimensional multivariate Cauchy (`nu = 1`, infinite variance):
/// `log p(theta) = -((d + 1) / 2) * log(1 + ||theta||_2^2)`.
pub(super) struct MultivariateCauchy {
    pub(super) dim: usize,
}

impl DensityEvaluator for MultivariateCauchy {
    fn dim(&self) -> usize {
        self.dim
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let r2: f64 = theta.iter().map(|&x| x * x).sum();
        let lp = -0.5 * ((self.dim + 1) as f64) * r2.ln_1p();
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for MultivariateCauchy {
    #[allow(clippy::cast_precision_loss)]
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let r2: f64 = theta.iter().map(|&x| x * x).sum();
        let coeff = ((self.dim + 1) as f64) / (1.0 + r2);
        for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
            *g = -coeff * x;
        }
        let lp = -0.5 * ((self.dim + 1) as f64) * r2.ln_1p();
        Ok(EvalOutcome::Finite(lp))
    }
}

#[test]
fn mad_huber_warmup_robustness_on_10d_multivariate_cauchy() {
    let dim = 10;
    let mut rng = Substream::new(2026_0702, PhaseDomain::Pilot, 0, 0);
    let mut eval = MultivariateCauchy { dim };

    // 1. Direct stress test on PairedMetricAdapter & LowRankDiagMetric::fit_from_history
    //    with exact iid 10D multivariate Cauchy samples plus extreme synthetic tail spikes.
    let mut adapter = PairedMetricAdapter::new(dim);
    for t in 0..128 {
        let u = rng.normal_f64().abs().max(1e-6); // |N(0,1)| -> Z / |N(0,1)| is exact Cauchy
        let mut q: Vec<f64> = (0..dim).map(|_| rng.normal_f64() / u).collect();
        if t == 17 {
            q[0] = 1.0e6; // Extreme Cauchy excursion
        }
        if t == 53 {
            q[3] = -5.0e5;
        }
        let mut g = vec![0.0; dim];
        eval.log_density_grad(&q, &mut g).unwrap();
        if t == 41 {
            g[5] = 1.0e7; // Extreme horseshoe/funnel gradient spike
        }
        adapter.push(&q, &g, false);
    }

    let mut inv_mass = vec![1.0; dim];
    adapter.write_fisher_inv_mass(&mut inv_mass);
    let min_im = inv_mass.iter().copied().fold(f64::INFINITY, f64::min);
    let max_im = inv_mass.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        inv_mass
            .iter()
            .all(|&v| v.is_finite() && v > 0.05 && v < 100.0),
        "Cauchy inv_mass must stay finite, bounded, and well below 1e3 clamp: {inv_mass:?}"
    );
    assert!(
        max_im / min_im < 20.0,
        "Cauchy inv_mass must stay well-conditioned (ratio = {}): {inv_mass:?}",
        max_im / min_im
    );

    let fitted =
        LowRankDiagMetric::fit_from_history(adapter.pos_hist(), adapter.grad_hist(), &inv_mass);
    assert!(
        fitted
            .inv_mass_diag
            .iter()
            .all(|&v| v.is_finite() && v < 100.0),
        "fitted Cauchy inv_mass_diag exploded: {:?}",
        fitted.inv_mass_diag
    );

    // 2. End-to-end LowRankFisher NUTS warmup on 10D multivariate Cauchy.
    let cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::LowRankFisher,
        ..NutsConfig::default()
    };
    let out = run_nuts_chain_core(&mut eval, dim, 0, 300, 100, 2026_0703, &cfg, &[])
        .expect("LowRankFisher NUTS on 10D Cauchy must succeed");
    let min_end = out
        .inv_mass_diag
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_end = out.inv_mass_diag.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        out.inv_mass_diag
            .iter()
            .all(|&v| v.is_finite() && v > 0.05 && v < 250.0),
        "end-to-end 10D Cauchy inv_mass must not slam into 1e3 clamp: {:?}",
        out.inv_mass_diag
    );
    assert!(
        max_end / min_end < 25.0,
        "end-to-end 10D Cauchy inv_mass poorly conditioned (ratio = {}): {:?}",
        max_end / min_end,
        out.inv_mass_diag
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn pretrained_metric_nuts_retunes_and_samples_accurately() {
    let dim = 12;
    let rho = 0.90;
    let mut eval = EquicorrelatedGaussian::new(dim, rho);
    // Exact covariance of equicorrelated Gaussian: (1 - rho) I + rho 1 1^T
    // = (1 - rho) (I + (d * rho / (1 - rho)) u u^T) with u = 1 / sqrt(d).
    let base_var = 1.0 - rho;
    let lam_spike = 1.0 + (dim as f64) * rho / base_var; // clamped to LOW_RANK_EIG_MAX=20.0
    let ones_unit = vec![1.0 / (dim as f64).sqrt(); dim];
    let pretrained =
        LowRankDiagMetric::from_parts(&vec![base_var; dim], vec![ones_unit], &[lam_spike - 1.0]);
    let initial_theta = vec![0.25; dim];
    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        ..NutsConfig::default()
    };

    let mut warmup_steps = 0_usize;
    let mut draw_steps = 0_usize;
    let out = run_nuts_chain_with_pretrained_metric(
        &mut eval,
        &initial_theta,
        pretrained,
        0.5,
        35,
        400,
        &cfg,
        2026_0704,
        0,
        |is_draw, _div| {
            if is_draw {
                draw_steps += 1;
            } else {
                warmup_steps += 1;
            }
        },
    )
    .expect("pretrained NUTS chain must succeed");

    assert_eq!(warmup_steps, 35);
    assert_eq!(draw_steps, 400);
    assert_eq!(out.draws.len(), 400 * dim);
    assert_eq!(out.energies.len(), 400);
    assert_eq!(out.n_divergent, 0);
    assert!(out.final_step_size.is_finite() && out.final_step_size > 0.05);

    let mean0: f64 = (0..400).map(|t| out.draws[t * dim]).sum::<f64>() / 400.0;
    assert!(mean0.abs() < 0.35, "coord 0 mean too far from 0: {mean0}");
}

#[test]
fn early_warmup_schedule_and_depth_cap_invariants() {
    for &n_warmup in &[100_usize, 200, 250, 300, 350, 500, 1000] {
        let (slow_start, slow_end, early_depth_end, actions) =
            build_warmup_schedule(n_warmup, true);
        assert_eq!(actions.len(), n_warmup);
        assert!(
            (10..=25).contains(&slow_start),
            "n_warmup={n_warmup}: slow_start={slow_start} must be in 10..=25"
        );
        assert_eq!(
            early_depth_end,
            (slow_start + 25).min(slow_end),
            "n_warmup={n_warmup}: early_depth_end mismatch"
        );
        let term_fast = n_warmup - slow_end;
        assert!(
            (20..=50).contains(&term_fast),
            "n_warmup={n_warmup}: term_fast={term_fast} must be in 20..=50"
        );
        // First diagonal update must occur at slow_start + 15 (<= 40).
        let first_update = actions
            .iter()
            .position(|&a| a != SlowWindowAction::None)
            .expect("must have at least one update");
        assert!(
            first_update < slow_start + 16,
            "n_warmup={n_warmup}: first update at step {first_update} too late (slow_start={slow_start})"
        );
        // Final slow window (between last reset before slow_end and slow_end) must be >= 38% of n_warmup.
        let prev_reset = (slow_start..slow_end - 1)
            .rev()
            .find(|&i| {
                matches!(
                    actions[i],
                    SlowWindowAction::DiagInstallAndReset | SlowWindowAction::InstallAndReset
                )
            })
            .map_or(slow_start, |i| i + 1);
        let final_win_len = slow_end - prev_reset;
        assert!(
            final_win_len * 100 >= n_warmup * 38,
            "n_warmup={n_warmup}: final slow window {final_win_len} is < 38% of n_warmup"
        );
        assert_eq!(actions[slow_end - 1], SlowWindowAction::InstallAndReset);
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn early_warmup_depth_cap_accelerates_ill_conditioned_diagonal_target() {
    /// Counting wrapper around an ill-conditioned diagonal Gaussian (`cond = 1e6`).
    struct CountingDiagGaussian {
        prec: Vec<f64>,
        eval_count: usize,
    }
    impl DensityEvaluator for CountingDiagGaussian {
        fn dim(&self) -> usize {
            self.prec.len()
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let lp: f64 = theta
                .iter()
                .zip(&self.prec)
                .map(|(&x, &p)| -0.5 * p * x * x)
                .sum();
            Ok(EvalOutcome::Finite(lp))
        }
    }
    impl GradEvaluator for CountingDiagGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            self.eval_count += 1;
            let mut lp = 0.0;
            for (i, (&x, &p)) in theta.iter().zip(&self.prec).enumerate() {
                lp -= 0.5 * p * x * x;
                grad_out[i] = -p * x;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    // 128-D diagonal Gaussian spanning 4 orders of magnitude in variance (1e-2 .. 1e2).
    let dim = 128_usize;
    let prec: Vec<f64> = (0..dim)
        .map(|j| {
            let frac = (j as f64) / ((dim - 1) as f64);
            10.0_f64.powf(-2.0 + 4.0 * frac)
        })
        .collect();
    let cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::LowRankFisher,
        ..NutsConfig::default()
    };
    let mut eval = CountingDiagGaussian {
        prec: prec.clone(),
        eval_count: 0,
    };
    let out = run_nuts_chain_core(&mut eval, dim, 0, 300, 200, 2026_0804, &cfg, &[])
        .expect("ill-conditioned 128D LowRankFisher NUTS must succeed");
    assert_eq!(out.n_divergent, 0);
    // Without early depth cap & early diagonal Fisher, 70+ un-preconditioned draws at
    // cond = 1e4 burn > 30,000+ gradient evals; with early depth cap + early diagonal
    // Fisher, total evals (300 warmup + 200 draws) stay well below 15,000.
    assert!(
        eval.eval_count < 15_000,
        "expected < 15,000 total gradient evals on 128D ill-conditioned diagonal target, got {}",
        eval.eval_count
    );
    // Verify adapted diagonal scales accurately track 1 / prec across 4 orders of magnitude.
    let mut max_log_err = 0.0_f64;
    for (&p, &im) in prec.iter().zip(&out.inv_mass_diag) {
        let log_err = (im * p).ln().abs();
        if log_err > max_log_err {
            max_log_err = log_err;
        }
    }
    assert!(
        max_log_err < 1.2,
        "diagonal inverse mass log-error too large: {max_log_err:.3}"
    );
}

/// 1D standard normal `U(q) = q² / 2` truncated to `q > -2.0` (`OutsideSupport` for `q <= -2.0`).
pub(super) struct TruncatedStandardNormal {
    pub(super) eval_count: usize,
}

impl DensityEvaluator for TruncatedStandardNormal {
    fn dim(&self) -> usize {
        1
    }
    fn log_density(&mut self, x: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if x[0] <= -2.0 {
            Ok(EvalOutcome::OutsideSupport)
        } else {
            Ok(EvalOutcome::Finite(-0.5 * x[0] * x[0]))
        }
    }
}

impl GradEvaluator for TruncatedStandardNormal {
    fn log_density_grad(
        &mut self,
        x: &[f64],
        g: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_count += 1;
        if x[0] <= -2.0 {
            Ok(EvalOutcome::OutsideSupport)
        } else {
            g[0] = -x[0];
            Ok(EvalOutcome::Finite(-0.5 * x[0] * x[0]))
        }
    }
}

#[test]
fn validate_nuts_config_rejects_invalid_initial_step_size() {
    assert!(validate_nuts_config(&NutsConfig::default()).is_ok());
    let valid_cfg = NutsConfig {
        initial_step_size: Some(0.25),
        ..NutsConfig::default()
    };
    assert!(validate_nuts_config(&valid_cfg).is_ok());

    for bad_eps in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cfg = NutsConfig {
            initial_step_size: Some(bad_eps),
            ..NutsConfig::default()
        };
        let err = validate_nuts_config(&cfg).expect_err("invalid initial_step_size must fail");
        assert!(
            matches!(err, OracleError::DomainError { ref message } if message.contains("initial_step_size")),
            "unexpected error for initial_step_size={bad_eps}: {err:?}"
        );

        let mut eval = DiagGaussian { prec: vec![1.0] };
        let pooled_err = init_pooled_chain(&mut eval, 1, 0, 42, &cfg, &[&[0.0]]).unwrap_err();
        assert!(matches!(pooled_err, OracleError::DomainError { .. }));

        let hook_err = run_nuts_chain_with_progress_and_hook(
            &mut eval,
            1,
            0,
            0,
            1,
            42,
            &cfg,
            &[&[0.0]],
            |_, _, _, _, _, _| Ok(()),
            |_, _| {},
        )
        .unwrap_err();
        assert!(matches!(hook_err, OracleError::DomainError { .. }));

        let pretrained_err = run_nuts_chain_with_pretrained_metric(
            &mut eval,
            &[0.0],
            LowRankDiagMetric::diagonal(&[1.0]),
            0.5,
            0,
            1,
            &cfg,
            42,
            0,
            |_, _| {},
        )
        .unwrap_err();
        assert!(matches!(pretrained_err, OracleError::DomainError { .. }));
    }
}

pub(super) struct CountingDiagGaussian {
    pub(super) prec: Vec<f64>,
    pub(super) evals: usize,
}
impl DensityEvaluator for CountingDiagGaussian {
    fn dim(&self) -> usize {
        self.prec.len()
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let lp: f64 = theta
            .iter()
            .zip(self.prec.iter())
            .map(|(&x, &p)| -0.5 * p * x * x)
            .sum();
        Ok(EvalOutcome::Finite(lp))
    }
}
impl GradEvaluator for CountingDiagGaussian {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.evals += 1;
        let mut lp = 0.0;
        for ((&p, &x), g) in self.prec.iter().zip(theta).zip(grad_out) {
            let gi = -p * x;
            *g = gi;
            lp += 0.5 * gi * x;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

#[test]
fn faer_global_parallelism_is_seq() {
    assert_eq!(
        faer::get_global_parallelism(),
        Par::Seq,
        "faer/rayon must never be unified into workspace features"
    );
}

#[test]
fn nuts_chain_tracks_real_max_treedepth_hits() {
    let target = numenomics_core::golden::StandardNormal::new(2);
    let plan = InferencePlan::nuts(1, 30, 40, 12345);
    let prepared = plan
        .prepare(&target, &ExecutionDevice::cpu())
        .expect("prepare");
    let token = prepared.try_nuts_token().expect("token");
    let mut eval = target.acquire_evaluator().expect("evaluator");

    let shallow_cfg = NutsConfig {
        max_tree_depth: 1,
        ..NutsConfig::default()
    };
    let shallow = run_nuts_chain(token, &mut eval, 2, 0, 30, 40, 12345, &shallow_cfg)
        .expect("shallow nuts chain");
    assert!(
        shallow.n_max_treedepth > 0 && shallow.n_max_treedepth <= 40,
        "expected max_tree_depth=1 to record treedepth hits in 1..=40, got {}",
        shallow.n_max_treedepth
    );

    let normal = run_nuts_chain(
        token,
        &mut eval,
        2,
        0,
        30,
        40,
        12345,
        &NutsConfig::default(),
    )
    .expect("default nuts chain");
    assert_eq!(
        normal.n_max_treedepth, 0,
        "expected StandardNormal(2) with max_tree_depth=10 to have 0 treedepth hits"
    );
}

#[test]
fn orbit_meta_u32_refcount_preserves_size_and_handles_high_depth() {
    assert_eq!(
        core::mem::size_of::<OrbitMeta>(),
        32,
        "u32 refcount must fit in OrbitMeta's existing 32-byte layout"
    );
    let mut pool = OrbitPool::new(4, false, 4);
    let origin = OrbitId(0);
    // Verify u32 refcount handles > u16::MAX retains without wrap-around.
    let high_refs = u32::from(u16::MAX) + 1024;
    for _ in 0..high_refs {
        pool.retain(origin);
    }
    assert_eq!(pool.meta[origin.0 as usize].refcount, 1 + high_refs);
    for _ in 0..high_refs {
        pool.release(origin);
    }
    assert_eq!(pool.meta[origin.0 as usize].refcount, 1);
}

#[test]
fn orbit_pool_recycles_slots_and_diag_uturn_matches_dense_vel() {
    let dim = 17_usize;
    let max_depth = 6_usize;
    let mut pool = OrbitPool::new(dim, false, max_depth);
    let origin = OrbitId(0);
    // Repeatedly allocate and release slots; slab capacity must stay bounded.
    for _ in 0..200 {
        let a = pool.alloc();
        let b = pool.alloc();
        let mut slot = origin;
        pool.retain(origin);
        pool.assign(&mut slot, a);
        pool.move_into(&mut slot, b);
        pool.release(slot);
        pool.release(a);
    }
    assert!(
        pool.meta.len() <= 8,
        "expected recycled slab slots, got {} total slots",
        pool.meta.len()
    );
    assert_eq!(pool.meta[origin.0 as usize].refcount, 1);

    // Verify diagonal vel-free `check_merged_no_u_turn` agrees with explicit `vel = D * p`
    // `dot2_sum` across 64 random configurations.
    let mut rng = Substream::new(777, PhaseDomain::Production, 0, 0);
    let diag: Vec<f64> = (0_u32..17).map(|i| 0.3 + 0.17 * f64::from(i)).collect();
    let m_diag = LowRankDiagMetric::diagonal(&diag);
    // Non-diagonal metric with identity dense factor has identical `M^{-1} = D`.
    let mut eye = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        eye[i * dim + i] = 1.0;
    }
    let m_dense = LowRankDiagMetric::from_dense_cholesky(&diag, &eye);
    assert!(m_diag.is_diagonal());
    assert!(!m_dense.is_diagonal());

    let mut pool_d = OrbitPool::new(dim, false, 4);
    let mut pool_v = OrbitPool::new(dim, true, 4);
    let ids_d = [
        pool_d.alloc(),
        pool_d.alloc(),
        pool_d.alloc(),
        pool_d.alloc(),
    ];
    let ids_v = [
        pool_v.alloc(),
        pool_v.alloc(),
        pool_v.alloc(),
        pool_v.alloc(),
    ];
    let mut p_sum_l = vec![0.0; dim];
    let mut p_sum_r = vec![0.0; dim];

    for _ in 0..64 {
        rng.fill_normal_f64(&mut p_sum_l);
        rng.fill_normal_f64(&mut p_sum_r);
        for k in 0..4 {
            let mut p_buf = vec![0.0; dim];
            rng.fill_normal_f64(&mut p_buf);
            {
                let (_, p, _, _) = pool_d.slot_mut(ids_d[k]);
                p.copy_from_slice(&p_buf);
            }
            {
                let (_, p, _, vel) = pool_v.slot_mut(ids_v[k]);
                p.copy_from_slice(&p_buf);
                let vel = vel.expect("vel slot");
                for i in 0..dim {
                    vel[i] = diag[i] * p_buf[i];
                }
            }
        }
        let left_d = OrbitSpan {
            minus: ids_d[0],
            plus: ids_d[1],
            p_sum: &p_sum_l,
        };
        let right_d = OrbitSpan {
            minus: ids_d[2],
            plus: ids_d[3],
            p_sum: &p_sum_r,
        };
        let left_v = OrbitSpan {
            minus: ids_v[0],
            plus: ids_v[1],
            p_sum: &p_sum_l,
        };
        let right_v = OrbitSpan {
            minus: ids_v[2],
            plus: ids_v[3],
            p_sum: &p_sum_r,
        };
        for &cross in &[false, true] {
            assert_eq!(
                check_merged_no_u_turn(&pool_d, &m_diag, left_d, right_d, cross),
                check_merged_no_u_turn(&pool_v, &m_dense, left_v, right_v, cross),
                "diag vs dense vel U-turn mismatch (cross={cross})"
            );
        }
    }
}

#[test]
fn nuts_transition_grows_first_stack_when_max_tree_depth_increases() {
    let mut eval = EquicorrelatedGaussian::new(2, 0.0);
    let metric = LowRankDiagMetric::diagonal(&[1.0, 1.0]);
    let mut ws = NutsWorkspace::new(2, 2);
    assert_eq!(ws.first_stack.len(), 2);

    let mut theta = vec![0.25, -0.5];
    let mut grad = vec![0.0; 2];
    let EvalOutcome::Finite(mut lp) = eval.log_density_grad(&theta, &mut grad).expect("eval")
    else {
        panic!("expected finite lp");
    };
    let cfg = NutsConfig {
        max_tree_depth: 6,
        ..NutsConfig::default()
    };
    let mut rng = Substream::new(99, PhaseDomain::Production, 0, 0);
    let (accept, divergent, energy) = nuts_transition_with_walnuts_da(
        &mut eval, &mut theta, &mut lp, &mut grad, &metric, 0.15, &cfg, false, &mut rng, &mut ws,
    )
    .expect("growing first_stack must succeed without panicking");
    assert!(ws.first_stack.len() >= 6);
    assert!(accept.is_finite() && energy.is_finite() && !divergent);
}
