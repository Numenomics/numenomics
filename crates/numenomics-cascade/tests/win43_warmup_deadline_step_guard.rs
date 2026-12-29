//! Regression tests for guarding warmup step-size refresh against deadline and budget exhaustion
//! (`StepSizeRefreshGuard.lean`).

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use std::time::{Duration, Instant};

use numenomics_algo::nuts::{
    LowRankDiagMetric, NutsConfig, PooledChainState, adjust_step_size_after_metric_update,
    adjust_step_size_after_metric_update_until, init_pooled_chain, run_pooled_warmup_window,
};
use numenomics_cascade::cascade::engine::adaptive_walnuts::run_adaptive_walnuts;
use numenomics_cascade::cascade::engine::{
    CascadeConfig, CascadeDiagnostics, CascadeKernel, run_cascade,
};
use numenomics_cascade::cascade::plan::{BudgetedTarget, EvalBudget, Stopwatch};
use numenomics_cascade::target::Target;
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;

/// Correlated anisotropic AR(1) Gaussian `x ~ N(0, Σ)` with scales log-spaced in `[min_sd, max_sd]`.
struct AnisoAr1 {
    scales: Vec<f64>,
    rho: f64,
    sleep_us: u64,
}

impl AnisoAr1 {
    fn new(dim: usize, min_sd: f64, max_sd: f64, rho: f64, sleep_us: u64) -> Self {
        let scales = (0..dim)
            .map(|j| {
                let t = if dim <= 1 {
                    0.0
                } else {
                    j as f64 / (dim - 1) as f64
                };
                (min_sd.ln() * (1.0 - t) + max_sd.ln() * t).exp()
            })
            .collect();
        Self {
            scales,
            rho,
            sleep_us,
        }
    }
}

impl Target for AnisoAr1 {
    fn dim(&self) -> usize {
        self.scales.len()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.scales.len()];
        self.log_density_grad(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.sleep_us > 0 {
            // Busy-wait rather than `thread::sleep`: on Windows the default 64 Hz timer tick
            // rounds `sleep(50 µs)` up to ~15.6 ms (312x longer), and macOS VMs coalesce short
            // sleeps by 5-20x, starving the wall-clock sampling budget.
            let target_dur = Duration::from_micros(self.sleep_us);
            let start = Instant::now();
            while start.elapsed() < target_dur {
                std::hint::spin_loop();
            }
        }
        let inv = 1.0 / (1.0 - self.rho * self.rho);
        grad.fill(0.0);
        let z0 = x[0] / self.scales[0];
        let mut lp = -0.5 * z0 * z0;
        grad[0] -= z0 / self.scales[0];
        for j in 1..self.scales.len() {
            let diff = x[j] / self.scales[j] - self.rho * (x[j - 1] / self.scales[j - 1]);
            lp -= 0.5 * diff * diff * inv;
            grad[j] -= diff * inv / self.scales[j];
            grad[j - 1] += diff * self.rho * inv / self.scales[j - 1];
        }
        lp
    }
}

struct GuardEval<'a>(&'a BudgetedTarget<'a>);

impl DensityEvaluator for GuardEval<'_> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self.0.log_density(theta);
        Ok(if lp.is_finite() {
            EvalOutcome::Finite(lp)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

impl GradEvaluator for GuardEval<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self.0.log_density_grad(theta, grad);
        Ok(if lp.is_finite() && grad.iter().all(|g| g.is_finite()) {
            EvalOutcome::Finite(lp)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

fn warmed_state(
    target: &dyn Target,
    metric: &LowRankDiagMetric,
    cfg: &NutsConfig,
) -> PooledChainState {
    let uncapped = EvalBudget::new(u64::MAX);
    let guard = BudgetedTarget::new(target, &uncapped, u64::MAX, u64::MAX, None);
    let mut eval = GuardEval(&guard);
    let q0 = vec![0.1; target.dim()];
    let mut st =
        init_pooled_chain(&mut eval, target.dim(), 0, 777, cfg, &[q0.as_slice()]).expect("init");
    run_pooled_warmup_window(
        &mut st,
        &mut eval,
        metric,
        0,
        25,
        0,
        25,
        25,
        888,
        cfg,
        |_, _| {},
    )
    .expect("warm");
    st
}

#[test]
fn pre_and_mid_search_exhaustion_roll_back_to_shift_scale() {
    let target = AnisoAr1::new(6, 0.2, 2.0, 0.6, 0);
    let cfg = NutsConfig::default();
    let metric = LowRankDiagMetric::diagonal(&[1.0; 6]);
    let scale = 1.75;

    let mut expected = warmed_state(&target, &metric, &cfg);
    expected.shift_step_size_scale(scale);
    assert!(expected.final_step_size() > 1e-2);

    // Unguarded refresh on an exhausted budget collapses to the 1e-5 clamp floor.
    let mut st_unguarded = warmed_state(&target, &metric, &cfg);
    let b0 = EvalBudget::new(0);
    let g0 = BudgetedTarget::new(&target, &b0, 0, u64::MAX, None);
    adjust_step_size_after_metric_update(
        &mut st_unguarded,
        &mut GuardEval(&g0),
        &metric,
        scale,
        true,
        999,
        1,
        &cfg,
    )
    .expect("ok");
    assert!(g0.exhausted() && (st_unguarded.final_step_size() - 1e-5).abs() < 1e-12);

    // Pre-exhausted and mid-search-exhausted (cap = 1) guarded refreshes match `shift_step_size_scale`.
    for (cap, pre_stop) in [(0_u64, true), (1_u64, false)] {
        let mut st = warmed_state(&target, &metric, &cfg);
        let b = EvalBudget::new(cap);
        let g = BudgetedTarget::new(&target, &b, cap, u64::MAX, None);
        adjust_step_size_after_metric_update_until(
            &mut st,
            &mut GuardEval(&g),
            &metric,
            scale,
            true,
            999,
            1,
            &cfg,
            || pre_stop || g.exhausted(),
        )
        .expect("ok");
        if !pre_stop {
            assert!(g.exhausted(), "must trip exhaustion mid-search");
        }
        assert_eq!(st.eps.to_bits(), expected.eps.to_bits());
        assert_eq!(
            st.final_step_size().to_bits(),
            expected.final_step_size().to_bits()
        );
    }
}

#[test]
fn tight_eval_and_deadline_budgets_preserve_step_size_and_mixing() {
    // 1. Tight `max_evals` exhausting warmup right around a Stage 0/1/2 barrier.
    let target = AnisoAr1::new(20, 0.02, 2.0, 0.7, 0);
    let max_evals = 24_000;
    let budget = EvalBudget::new(max_evals as u64);
    let cfg = CascadeConfig {
        max_evals,
        n_chains: 4,
        draws_per_chain: 200,
        warmup_frac: 0.12,
        seed: 43,
        parallel_chains: false,
        enable_funnel: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..CascadeConfig::default()
    };
    let out = run_adaptive_walnuts(
        &target,
        &cfg,
        &[],
        &budget,
        Stopwatch::start(),
        None,
        None,
        2_880_u64,
        CascadeDiagnostics::default(),
    );
    assert!(out.abstain_reason.is_none(), "{:?}", out.abstain_reason);
    assert!(
        out.diagnostics.step_size > 1e-3,
        "step_size={}",
        out.diagnostics.step_size
    );
    let mut max_rhat = 0.0_f64;
    let mut min_ess = f64::INFINITY;
    for j in 0..20 {
        let per_chain: Vec<Vec<f64>> = out
            .chains
            .iter()
            .map(|c| c.iter().map(|r| r[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
        max_rhat = max_rhat.max(rank_split_rhat(&refs).value);
        min_ess = min_ess.min(bulk_tail_ess(&refs).ess_bulk);
    }
    assert!(
        min_ess > 40.0 && max_rhat < 1.08,
        "min_ess={min_ess:.1}, max_rhat={max_rhat:.3}"
    );

    // 2. Tight `warm_deadline` expiring during Stage 0/1 warmup.
    let slow = AnisoAr1::new(10, 0.03, 2.0, 0.6, 50);
    let clock = Stopwatch::start();
    let dl = clock.deadline(Some(1.50));
    let wdl = clock.deadline(Some(0.08));
    let tcfg = CascadeConfig {
        max_seconds: Some(1.50),
        n_chains: 2,
        draws_per_chain: 60,
        warmup_frac: 0.15,
        seed: 1043,
        enable_funnel: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..CascadeConfig::default()
    };
    let tout = run_adaptive_walnuts(
        &slow,
        &tcfg,
        &[],
        &EvalBudget::new(u64::MAX),
        clock,
        dl,
        wdl,
        u64::MAX,
        CascadeDiagnostics::default(),
    );
    assert!(tout.abstain_reason.is_none(), "{:?}", tout.abstain_reason);
    assert!(tout.diagnostics.step_size > 1e-3 && tout.diagnostics.draws_per_chain >= 10);

    // 3. Mid-search exhaustion during `init_pooled_chain` avoids the `1e-5` floor.
    let icfg = CascadeConfig {
        max_evals: 4_000,
        n_chains: 1,
        draws_per_chain: 60,
        seed: 2043,
        parallel_chains: false,
        enable_funnel: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..CascadeConfig::default()
    };
    let iout = run_adaptive_walnuts(
        &AnisoAr1::new(6, 0.5, 1.5, 0.3, 0),
        &icfg,
        &[],
        &EvalBudget::new(4_000),
        Stopwatch::start(),
        None,
        None,
        2,
        CascadeDiagnostics::default(),
    );
    assert!(
        iout.abstain_reason.is_none()
            && iout.diagnostics.step_size > 1e-2
            && iout.diagnostics.draws_per_chain >= 20
    );
}

#[test]
fn unexhausted_extreme_curvature_and_bit_identical_unconstrained_runs() {
    let cfg = NutsConfig::default();
    let uncapped = EvalBudget::new(u64::MAX);

    // Extreme curvature (sigma = 1e-4) with budget available still shrinks step size naturally.
    let sharp = AnisoAr1::new(4, 1e-4, 1e-4, 0.0, 0);
    let g_sharp = BudgetedTarget::new(&sharp, &uncapped, u64::MAX, u64::MAX, None);
    let mut e_sharp = GuardEval(&g_sharp);
    let mut st = init_pooled_chain(&mut e_sharp, 4, 0, 555, &cfg, &[&[0.0; 4]]).expect("init");
    st.soft_recenter_step_size(1.0);
    let id4 = LowRankDiagMetric::diagonal(&[1.0; 4]);
    adjust_step_size_after_metric_update_until(
        &mut st,
        &mut e_sharp,
        &id4,
        1.0,
        true,
        556,
        1,
        &cfg,
        || g_sharp.exhausted(),
    )
    .expect("ok");
    assert!(!g_sharp.exhausted() && st.final_step_size() < 5e-3);

    // Unconstrained guarded refresh is bit-identical to unguarded across smooth & structural paths.
    let target = AnisoAr1::new(8, 0.1, 3.0, 0.5, 0);
    let id8 = LowRankDiagMetric::diagonal(&[1.0; 8]);
    let scaled = LowRankDiagMetric::diagonal(&[0.04, 0.09, 0.25, 0.5, 1.0, 2.0, 4.0, 9.0]);
    for (r, sc) in [(1.2, false), (4.5, true), (0.15, true)] {
        let mut a = warmed_state(&target, &id8, &cfg);
        let mut b = warmed_state(&target, &id8, &cfg);
        let ga = BudgetedTarget::new(&target, &uncapped, u64::MAX, u64::MAX, None);
        let gb = BudgetedTarget::new(&target, &uncapped, u64::MAX, u64::MAX, None);
        adjust_step_size_after_metric_update(
            &mut a,
            &mut GuardEval(&ga),
            &scaled,
            r,
            sc,
            987,
            2,
            &cfg,
        )
        .expect("a");
        adjust_step_size_after_metric_update_until(
            &mut b,
            &mut GuardEval(&gb),
            &scaled,
            r,
            sc,
            987,
            2,
            &cfg,
            || gb.exhausted(),
        )
        .expect("b");
        assert_eq!(a.eps.to_bits(), b.eps.to_bits());
        assert_eq!(a.final_step_size().to_bits(), b.final_step_size().to_bits());
    }

    // Serial vs parallel unconstrained `run_cascade` draws remain bit-identical.
    let mut seq_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 80,
        seed: 4300,
        parallel_chains: false,
        enable_funnel: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..CascadeConfig::default()
    };
    let seq = run_cascade(&target, &seq_cfg);
    seq_cfg.parallel_chains = true;
    let par = run_cascade(&target, &seq_cfg);
    assert!(!seq.abstained && !par.abstained && seq.chains == par.chains);
}
