//! Unit tests for synchronized multi-chain pooled warmup, outlier rescue, and metric pooling.

#![allow(unused_imports)]

use super::{
    CountingDiagGaussian, DiagGaussian, EquicorrelatedGaussian, MultivariateCauchy,
    TruncatedStandardNormal, set_start,
};
use faer::{Mat, Par, Side};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensitySemantics, DerivativeSource, EvalOutcome,
    ExecutionAffinity, GradEvaluator, OracleDescriptor, OracleError,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, NutsExecutionToken};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_core::special::log_add_exp;
use numenomics_core::stats;
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;

use super::super::integrator::{
    NutsWorkspace, OrbitId, OrbitMeta, OrbitPool, WalnutsStepOutcome, leapfrog_step_in_place,
    log_continue, omelyan_mn2_step_in_place, walnuts_leapfrog_step,
};
use super::super::metric::{LOW_RANK_EIG_MAX, LR_TILE};
use super::super::metric_fit::{all_finite_mat, spd_fisher_geom_mean, symmetric_jacobi_eigen};
use super::super::pooled::median_finite;
use super::super::tree::{
    OrbitSpan, build_tree, check_merged_no_u_turn, no_u_turn_rho, nuts_transition,
    nuts_transition_with_walnuts_da,
};
use super::super::warmup::build_warmup_schedule;
use super::super::*;

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn pooled_warmup_metric_pooling_and_outlier_chain_rescue() {
    struct TrappedPocketGaussian {
        prec: Vec<f64>,
    }
    impl DensityEvaluator for TrappedPocketGaussian {
        fn dim(&self) -> usize {
            self.prec.len()
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let lp1: f64 = theta
                .iter()
                .zip(&self.prec)
                .map(|(&x, &p)| -0.5 * p * x * x)
                .sum();
            let lp2: f64 = -60.0
                + theta
                    .iter()
                    .map(|&x| {
                        let d = x - 40.0;
                        -0.5 * 1e8 * d * d
                    })
                    .sum::<f64>();
            Ok(EvalOutcome::Finite(log_add_exp(lp1, lp2)))
        }
    }
    impl GradEvaluator for TrappedPocketGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let lp1: f64 = theta
                .iter()
                .zip(&self.prec)
                .map(|(&x, &p)| -0.5 * p * x * x)
                .sum();
            let lp2: f64 = -60.0
                + theta
                    .iter()
                    .map(|&x| {
                        let d = x - 40.0;
                        -0.5 * 1e8 * d * d
                    })
                    .sum::<f64>();
            let lp = log_add_exp(lp1, lp2);
            let w1 = (lp1 - lp).exp();
            let w2 = (lp2 - lp).exp();
            for (i, (&x, &p)) in theta.iter().zip(&self.prec).enumerate() {
                grad_out[i] = w1 * (-p * x) + w2 * (-1e8 * (x - 40.0));
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }
    struct EqualMassBroadNarrow20D;
    impl DensityEvaluator for EqualMassBroadNarrow20D {
        fn dim(&self) -> usize {
            20
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let d_f = 20.0_f64;
            let lp_narrow: f64 = theta.iter().map(|&x| -0.5 * x * x).sum();
            let lp_broad: f64 = -d_f * 4.0_f64.ln()
                + theta
                    .iter()
                    .map(|&x| {
                        let dx = x - 50.0;
                        -0.5 * (dx * dx) / 16.0
                    })
                    .sum::<f64>();
            Ok(EvalOutcome::Finite(log_add_exp(lp_narrow, lp_broad)))
        }
    }
    impl GradEvaluator for EqualMassBroadNarrow20D {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let d_f = 20.0_f64;
            let lp_narrow: f64 = theta.iter().map(|&x| -0.5 * x * x).sum();
            let lp_broad: f64 = -d_f * 4.0_f64.ln()
                + theta
                    .iter()
                    .map(|&x| {
                        let dx = x - 50.0;
                        -0.5 * (dx * dx) / 16.0
                    })
                    .sum::<f64>();
            let lp = log_add_exp(lp_narrow, lp_broad);
            let w_n = (lp_narrow - lp).exp();
            let w_b = (lp_broad - lp).exp();
            for (i, &x) in theta.iter().enumerate() {
                grad_out[i] = w_n * (-x) + w_b * (-(x - 50.0) / 16.0);
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    // 1. Verify build_pooled_warmup_windows invariants across warmup lengths.
    for &n_warmup in &[0_usize, 20, 50, 100, 250, 300, 500] {
        let windows = build_pooled_warmup_windows(n_warmup, true);
        if n_warmup == 0 {
            assert_eq!(windows, Vec::new());
            continue;
        }
        assert_eq!(windows.first().unwrap().0, 0);
        assert_eq!(windows.last().unwrap().1, n_warmup);
        for pair in windows.windows(2) {
            assert_eq!(
                pair[0].1, pair[1].0,
                "windows must contiguously partition 0..n_warmup"
            );
        }
        // Terminal window must have frozen metric (Action::None) and allow_rescue == false.
        let last = windows.last().unwrap();
        assert_eq!(last.2, SlowWindowAction::None);
        assert!(!last.3);
        if n_warmup >= 100 {
            assert!(
                windows.iter().any(|w| w.3),
                "n_warmup={n_warmup} must have at least one early/mid rescue barrier"
            );
        }
    }

    // 2. Synchronized 4-chain pooled warmup + outlier-chain rescue + frozen production.
    // Anisotropic Gaussian at origin plus a tiny trapped low-density pocket at `theta = 40.0`
    // (log-weight `-60.0`) so chain 3 initialized at `40.0` stays trapped until barrier rescue.
    let dim = 8_usize;
    let prec: Vec<f64> = (0..dim)
        .map(|j| if j % 2 == 0 { 0.25 } else { 9.0 })
        .collect();
    let n_chains = 4_usize;
    let n_warmup = 200_usize;
    let n_draws = 250_usize;
    let seed = 2026_0906_u64;
    let cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::LowRankFisher,
        ..NutsConfig::default()
    };

    let run_pooled = || -> (Vec<NutsChainOutput>, LowRankDiagMetric, Vec<usize>) {
        let mut evals: Vec<TrappedPocketGaussian> = (0..n_chains)
            .map(|_| TrappedPocketGaussian { prec: prec.clone() })
            .collect();
        let healthy_init = vec![0.1; dim];
        let trapped_init = vec![40.0; dim];

        let mut states: Vec<PooledChainState> = (0..n_chains)
            .map(|c| {
                let init_slice: &[f64] = if c == 3 { &trapped_init } else { &healthy_init };
                init_pooled_chain(
                    &mut evals[c],
                    dim,
                    u32::try_from(c).unwrap(),
                    seed,
                    &cfg,
                    &[init_slice],
                )
                .expect("init_pooled_chain")
            })
            .collect();

        let mut metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
        let (slow_start, slow_end, early_depth_end) =
            pooled_warmup_bounds(n_warmup, cfg.adapt_mass_matrix);
        let windows = build_pooled_warmup_windows(n_warmup, cfg.adapt_mass_matrix);
        let mut rescued_chains = Vec::new();

        for (barrier_idx, &(start_step, end_step, action, allow_rescue)) in
            windows.iter().enumerate()
        {
            for c in 0..n_chains {
                run_pooled_warmup_window(
                    &mut states[c],
                    &mut evals[c],
                    &metric,
                    start_step,
                    end_step,
                    slow_start,
                    slow_end,
                    early_depth_end,
                    seed,
                    &cfg,
                    |_is_draw, _div| {},
                )
                .expect("run_pooled_warmup_window");
            }

            if allow_rescue {
                let plan = rescue_plan_for_barrier(&states, &metric, seed, barrier_idx as u64);
                let geo_eps = healthy_geometric_mean_eps(&states, &plan);
                let snapshots: Vec<(Vec<f64>, f64, Vec<f64>)> = states
                    .iter()
                    .map(|s| (s.theta.clone(), s.lp, s.grad.clone()))
                    .collect();
                for c in 0..n_chains {
                    if let Some((donor_idx, ref proposed_theta)) = plan[c] {
                        rescued_chains.push(c);
                        let (ref d_th, d_lp, ref d_g) = snapshots[donor_idx];
                        apply_chain_rescue(
                            &mut states[c],
                            d_th,
                            d_lp,
                            d_g,
                            proposed_theta,
                            geo_eps,
                            &mut evals[c],
                        )
                        .expect("apply_chain_rescue");
                        assert_eq!(states[c].adapter_sample_count(), 0);
                    }
                }
            }

            let (scale_ratio, structure_changed) =
                pool_metric_across_chains(&mut states, &mut metric, action, &cfg);
            if action != SlowWindowAction::None {
                for c in 0..n_chains {
                    adjust_step_size_after_metric_update(
                        &mut states[c],
                        &mut evals[c],
                        &metric,
                        scale_ratio,
                        structure_changed,
                        seed,
                        barrier_idx as u64,
                        &cfg,
                    )
                    .expect("adjust_step_size_after_metric_update");
                }
            }
        }

        let outputs: Vec<NutsChainOutput> = (0..n_chains)
            .map(|c| {
                run_pooled_production(
                    &mut states[c],
                    &mut evals[c],
                    &metric,
                    n_draws,
                    seed,
                    &cfg,
                    |_step, _eval, _th, _lp, _g, _rng| Ok(()),
                    |_is_draw, _div| {},
                )
                .expect("run_pooled_production")
            })
            .collect();

        (outputs, metric, rescued_chains)
    };

    let (out1, metric1, rescued1) = run_pooled();
    let (out2, metric2, rescued2) = run_pooled();

    // 100% bit-identical deterministic replay across repeated runs.
    assert_eq!(out1, out2);
    assert_eq!(metric1, metric2);
    assert_eq!(rescued1, rescued2);
    assert_eq!(
        rescued1,
        vec![3],
        "expected ONLY trapped outlier chain 3 to be rescued, got {rescued1:?}"
    );

    // Pooled metric accurately recovers diagonal inverse mass 1 / prec.
    for (j, (&p, &im)) in prec.iter().zip(metric1.inv_mass_diag()).enumerate() {
        let ratio = im * p;
        assert!(
            (0.4..=2.5).contains(&ratio),
            "pooled inv_mass[{j}]={im} vs true 1/prec={} (ratio={ratio})",
            1.0 / p
        );
    }

    // All 4 chains (including rescued chain 3!) have zero production divergences and accurate moments.
    for (c, ch) in out1.iter().enumerate() {
        assert_eq!(ch.n_divergent, 0, "chain {c} had divergences");
        let mean0: f64 = (0..n_draws).map(|t| ch.draws[t * dim]).sum::<f64>() / (n_draws as f64);
        assert!(
            mean0.abs() < 0.7,
            "chain {c} coord 0 mean {mean0} too far from 0 (rescue failed?)"
        );
    }

    // 3. Broad vs narrow equal-mass 20D bimodal Gaussian (sigma = 4.0 vs sigma = 1.0):
    //    The broad mode has lower log-density by 20 * ln(4) ~= 27.73 nats (> lp_gap_thresh=25),
    //    yet actively moving chains exploring the broad mode must NOT be erroneously rescued.
    let bm_dim = 20_usize;
    let bm_metric = LowRankDiagMetric::diagonal(&vec![1.0; bm_dim]);
    let narrow_init = vec![0.1; bm_dim];
    let broad_init = vec![50.0; bm_dim];
    let mut bm_evals: Vec<EqualMassBroadNarrow20D> =
        (0..4).map(|_| EqualMassBroadNarrow20D).collect();
    let mut bm_states: Vec<PooledChainState> = (0..4)
        .map(|c| {
            let init_slice: &[f64] = if c < 2 { &narrow_init } else { &broad_init };
            init_pooled_chain(
                &mut bm_evals[c],
                bm_dim,
                u32::try_from(c).unwrap(),
                2026_0907,
                &cfg,
                &[init_slice],
            )
            .expect("init bimodal chain")
        })
        .collect();
    for c in 0..4 {
        run_pooled_warmup_window(
            &mut bm_states[c],
            &mut bm_evals[c],
            &bm_metric,
            0,
            30,
            15,
            120,
            30,
            2026_0907,
            &cfg,
            |_is_draw, _div| {},
        )
        .expect("bimodal warmup window");
    }
    // Confirm the broad-mode chains really do have > 25 nat lower median lp AND active motion.
    let med_narrow = median_finite(&bm_states[0].window_lps).expect("narrow med");
    let med_broad = median_finite(&bm_states[2].window_lps).expect("broad med");
    assert!(
        med_narrow - med_broad > 25.0,
        "expected > 25 nat lp gap between narrow ({med_narrow}) and broad ({med_broad}) modes"
    );
    assert!(bm_states[2].window_moves >= 15);
    assert!(bm_states[3].window_moves >= 15);
    let bm_plan = rescue_plan_for_barrier(&bm_states, &bm_metric, 2026_0907, 1);
    assert!(
        bm_plan.iter().all(Option::is_none),
        "actively moving chains in broad 20D mode must NOT be rescued, got {bm_plan:?}"
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn pooled_v06_helpers_budget_rollback_and_thinning() {
    let dim = 4_usize;
    let prec = vec![0.5, 1.0, 2.0, 4.0];
    let mut eval = DiagGaussian { prec };
    let cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::FisherGeometricMean,
        ..NutsConfig::default()
    };
    let mut state = init_pooled_chain(&mut eval, dim, 0, 2026_0910, &cfg, &[]).expect("init");
    let metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);

    // Warmup window stopping mid-step 3 discards the aborted step cleanly.
    let mut calls = 0_usize;
    let mut non_div = 0_usize;
    let completed = run_pooled_warmup_window_until(
        &mut state,
        &mut eval,
        &metric,
        0,
        10,
        0,
        10,
        0,
        2026_0910,
        &cfg,
        |_is_draw, div| {
            if !div {
                non_div += 1;
            }
        },
        || {
            calls += 1;
            calls >= 6
        },
    )
    .expect("warmup_until");
    assert_eq!(completed, 2);
    assert_eq!(state.adapter_sample_count(), non_div);
    assert!(chain_local_fisher_scales(&state, dim).is_none());

    // Complete the remaining steps so adapter has >= 4 samples.
    let more = run_pooled_warmup_window_until(
        &mut state,
        &mut eval,
        &metric,
        2,
        15,
        0,
        15,
        0,
        2026_0910,
        &cfg,
        |_is_draw, _div| {},
        || false,
    )
    .expect("warmup finish");
    assert_eq!(more, 13);
    assert!(state.adapter_distinct_count() >= 4);
    let local_scales = chain_local_fisher_scales(&state, dim).expect("local scales");
    assert_eq!(local_scales.len(), dim);
    let pooled_d = pooled_fisher_diag(std::slice::from_ref(&state), dim);
    assert_eq!(pooled_d.len(), dim);
    assert!(pooled_d.iter().all(|v| v.is_finite() && *v > 0.0));

    // Thinned production run: 4 draws at thin=3 => 12 transitions, 4 retained draws.
    let mut prod_steps = 0_usize;
    let out = run_pooled_production_until(
        &mut state,
        &mut eval,
        &metric,
        4,
        3,
        2026_0910,
        &cfg,
        |_s, _e, _q, _lp, _g, _r| Ok(()),
        |_is_draw, _div| prod_steps += 1,
        || false,
    )
    .expect("prod_until");
    assert_eq!(prod_steps, 12);
    assert_eq!(out.draws.len(), 4 * dim);
    assert_eq!(out.energies.len(), 4);

    // Production run stopping mid-step discards the aborted transition cleanly.
    let mut pcalls = 0_usize;
    let mut psteps = 0_usize;
    let out_stop = run_pooled_production_until(
        &mut state,
        &mut eval,
        &metric,
        5,
        1,
        2026_0911,
        &cfg,
        |_s, _e, _q, _lp, _g, _r| Ok(()),
        |_is_draw, _div| psteps += 1,
        || {
            pcalls += 1;
            pcalls >= 4
        },
    )
    .expect("prod_until stop");
    assert_eq!(psteps, 1);
    assert_eq!(out_stop.draws.len(), dim);
    assert_eq!(out_stop.energies.len(), 1);
    assert_eq!(state.theta, out_stop.draws);

    // State reparam & DA reset helpers.
    let new_theta = vec![0.1; dim];
    let mut new_grad = vec![0.0; dim];
    let EvalOutcome::Finite(new_lp) = eval.log_density_grad(&new_theta, &mut new_grad).unwrap()
    else {
        panic!("expected finite lp");
    };
    state.set_state_after_reparam(new_theta.clone(), new_lp, new_grad);
    assert_eq!(state.theta, new_theta);
    assert_eq!(state.adapter_sample_count(), 0);
    assert_eq!(state.adapter_distinct_count(), 0);
    state.reset_dual_averaging_for_target_accept(0.25, 0.9);
    assert!((state.eps - 0.25).abs() < 1e-12);
    state.late_warmup_divergences = 5;
    state.clear_late_divergences();
    assert_eq!(state.late_warmup_divergences, 0);
}

#[test]
fn pooled_fisher_diag_with_incumbent_retains_when_few_samples() {
    let dim = 3_usize;
    let mut eval = DiagGaussian {
        prec: vec![1.0, 2.0, 4.0],
    };
    let cfg = NutsConfig::default();
    let state = init_pooled_chain(&mut eval, dim, 0, 2026_1223, &cfg, &[]).expect("init");
    let incumbent = [2.5_f64, 0.25, 9.0];
    let got =
        pooled_fisher_diag_with_incumbent(std::slice::from_ref(&state), dim, Some(&incumbent));
    assert_eq!(got, incumbent);
}

#[test]
fn clamp_pooled_step_sizes_uses_da_final_step_size_and_warmup_stats_exact() {
    let dim = 3_usize;
    let mut eval = DiagGaussian {
        prec: vec![1.0, 1.0, 1.0],
    };
    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        ..NutsConfig::default()
    };
    let mut s0 = init_pooled_chain(&mut eval, dim, 0, 2026_1224, &cfg, &[]).expect("init 0");
    let mut s1 = init_pooled_chain(&mut eval, dim, 1, 2026_1224, &cfg, &[]).expect("init 1");

    // Run Stage 3 (start=10 >= slow_end=10) so WALNUTS micro-stepping + exact stats run.
    let metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
    let stats = run_pooled_warmup_window_stats_until(
        &mut s0,
        &mut eval,
        &metric,
        0,
        20,
        0,
        10,
        0,
        2026_1224,
        &cfg,
        |_, _| {},
        || false,
    )
    .expect("stats");
    assert_eq!(stats.completed, 20);
    // late_warmup_start = midpoint(0, 10) = 5 -> steps 5..20 => 15 eligible transitions.
    assert_eq!(stats.eligible_transitions, 15);
    assert_eq!(stats.divergences, s0.late_warmup_divergences);

    // Give s0 a converged log_eps_bar around 0.5 with a noisy dip in instantaneous s0.eps = 0.01.
    s0.da.soft_recenter(0.5);
    s0.da.m = 100;
    s0.eps = 0.01;
    s1.da.soft_recenter(0.5);
    s1.da.m = 100;
    s1.eps = 0.5;
    let mut pair = [s0, s1];
    clamp_pooled_step_sizes_after_refresh(&mut pair);
    // Because da.m > 0, clamp inspects da.final_step_size() (= 0.5), NOT noisy eps (= 0.01).
    assert!((pair[0].da.final_step_size() - 0.5).abs() < 1e-12);
}

#[test]
#[allow(clippy::too_many_lines)]
fn pooled_chain_tracks_effective_integrator_across_walnuts_and_non_walnuts_warmup() {
    let dim = 4;
    let metric = LowRankDiagMetric::diagonal(&[1.0; 4]);

    // Case 1: Public pooled API runs WALNUTS warmup (Stage 3: `slow_end = 0, early_depth_end = 0`)
    // with `integrator = OmelyanMn2` + `enable_walnuts_microstep = true`. Warmup actually
    // executes Leapfrog micro-steps and dual-averages `eps` against Leapfrog, so production
    // MUST keep `eps` identical to `Leapfrog` (NOT halve it to 0.5x!).
    let cfg_mn2_walnuts = NutsConfig {
        integrator: SymplecticIntegrator::OmelyanMn2,
        enable_walnuts_microstep: true,
        walnuts_always_in_production: true,
        walnuts_max_halvings: 4,
        initial_step_size: Some(0.5),
        ..NutsConfig::default()
    };
    let cfg_lf_walnuts = NutsConfig {
        integrator: SymplecticIntegrator::Leapfrog,
        ..cfg_mn2_walnuts.clone()
    };

    let mut eval_mn2_w = EquicorrelatedGaussian::new(dim, 0.0);
    let mut st_mn2_w =
        init_pooled_chain_with_metric(&mut eval_mn2_w, dim, 0, 77, &cfg_mn2_walnuts, &[], &metric)
            .expect("init mn2 walnuts");
    run_pooled_warmup_window(
        &mut st_mn2_w,
        &mut eval_mn2_w,
        &metric,
        0,
        40,
        0,
        0,
        0,
        77,
        &cfg_mn2_walnuts,
        |_, _| {},
    )
    .expect("walnuts warmup mn2");
    assert_eq!(
        st_mn2_w.effective_integrator(),
        SymplecticIntegrator::Leapfrog,
        "WALNUTS warmup executes Leapfrog micro-steps and must record effective_integrator = Leapfrog"
    );
    let out_mn2_w = run_pooled_production(
        &mut st_mn2_w,
        &mut eval_mn2_w,
        &metric,
        20,
        77,
        &cfg_mn2_walnuts,
        |_, _, _, _, _, _| Ok(()),
        |_, _| {},
    )
    .expect("prod mn2 walnuts");

    let mut eval_lf_w = EquicorrelatedGaussian::new(dim, 0.0);
    let mut st_lf_w =
        init_pooled_chain_with_metric(&mut eval_lf_w, dim, 0, 77, &cfg_lf_walnuts, &[], &metric)
            .expect("init lf walnuts");
    run_pooled_warmup_window(
        &mut st_lf_w,
        &mut eval_lf_w,
        &metric,
        0,
        40,
        0,
        0,
        0,
        77,
        &cfg_lf_walnuts,
        |_, _| {},
    )
    .expect("walnuts warmup lf");
    let out_lf_w = run_pooled_production(
        &mut st_lf_w,
        &mut eval_lf_w,
        &metric,
        20,
        77,
        &cfg_lf_walnuts,
        |_, _, _, _, _, _| Ok(()),
        |_, _| {},
    )
    .expect("prod lf walnuts");

    assert!(
        (out_mn2_w.final_step_size - out_lf_w.final_step_size).abs() < 1e-12,
        "OmelyanMn2 + WALNUTS warmup -> WALNUTS production must NOT halve Leapfrog-tuned eps (mn2_w={}, lf_w={})",
        out_mn2_w.final_step_size,
        out_lf_w.final_step_size
    );

    // Case 2: Public pooled API runs non-WALNUTS `OmelyanMn2` warmup (`slow_end = 40`, so
    // `stage3_walnuts` is false throughout 0..40), then hands off to WALNUTS production.
    // Warmup genuinely tuned `eps` under `OmelyanMn2`, so production MUST rescale by 0.5x!
    let mut eval_mn2_plain = EquicorrelatedGaussian::new(dim, 0.0);
    let mut st_mn2_plain = init_pooled_chain_with_metric(
        &mut eval_mn2_plain,
        dim,
        0,
        88,
        &cfg_mn2_walnuts,
        &[],
        &metric,
    )
    .expect("init mn2 plain");
    run_pooled_warmup_window(
        &mut st_mn2_plain,
        &mut eval_mn2_plain,
        &metric,
        0,
        40,
        0,
        40,
        0,
        88,
        &cfg_mn2_walnuts,
        |_, _| {},
    )
    .expect("non-walnuts warmup mn2");
    assert_eq!(
        st_mn2_plain.effective_integrator(),
        SymplecticIntegrator::OmelyanMn2,
        "non-WALNUTS OmelyanMn2 warmup must record effective_integrator = OmelyanMn2"
    );
    let tuned_mn2_eps = st_mn2_plain.final_step_size();
    let out_mn2_to_walnuts = run_pooled_production(
        &mut st_mn2_plain,
        &mut eval_mn2_plain,
        &metric,
        20,
        88,
        &cfg_mn2_walnuts,
        |_, _, _, _, _, _| Ok(()),
        |_, _| {},
    )
    .expect("prod mn2 -> walnuts");
    let ratio = out_mn2_to_walnuts.final_step_size / tuned_mn2_eps;
    assert!(
        (ratio - 0.5).abs() < 1e-12,
        "non-WALNUTS OmelyanMn2 warmup -> WALNUTS production must rescale eps by 0.5x, got ratio={ratio} (tuned={}, prod={})",
        tuned_mn2_eps,
        out_mn2_to_walnuts.final_step_size
    );
}
