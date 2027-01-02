//! Unit tests for WALNUTS micro-stepping, reversibility guards, and Omelyan MN2 integration.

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
fn walnuts_production_config_gating() {
    let base = NutsConfig {
        enable_walnuts_microstep: true,
        ..NutsConfig::default()
    };
    // Auto-gating (default): divergence-free warmup disables WALNUTS in production.
    assert!(!base.production_config(100, 0).enable_walnuts_microstep);
    assert!(base.production_config(100, 3).enable_walnuts_microstep);
    assert!(base.production_config(0, 0).enable_walnuts_microstep);
    // Opt-in: WALNUTS stays on regardless of warmup divergences.
    let always = NutsConfig {
        walnuts_always_in_production: true,
        ..base.clone()
    };
    assert!(always.production_config(100, 0).enable_walnuts_microstep);
    // Never turns WALNUTS on when the user disabled it.
    let off = NutsConfig {
        walnuts_always_in_production: true,
        ..NutsConfig::default()
    };
    assert!(!off.production_config(0, 5).enable_walnuts_microstep);
}

#[test]
fn walnuts_stays_active_in_production_after_zero_divergence_warmup() {
    // Well-conditioned Gaussian: warmup (always plain leapfrog) sees zero divergences.
    // A tiny `walnuts_delta_h` forces dyadic micro-stepping on every step whenever WALNUTS
    // is active, so gradient counts reveal whether it ran in production.
    let run = |cfg: &NutsConfig| {
        let mut target = EquicorrelatedGaussian::new(4, 0.3);
        let out = run_nuts_chain_core(&mut target, 4, 0, 200, 100, 2026_1212, cfg, &[])
            .expect("nuts chain");
        (out, target.eval_count)
    };
    let plain = NutsConfig::default();
    let gated = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_delta_h: 1e-9,
        walnuts_max_halvings: 3,
        ..NutsConfig::default()
    };
    let always = NutsConfig {
        walnuts_always_in_production: true,
        ..gated.clone()
    };
    let (out_plain, evals_plain) = run(&plain);
    let (out_gated, evals_gated) = run(&gated);
    let (out_always, evals_always) = run(&always);

    // Default gating: zero late-warmup divergences -> production is plain NUTS bit-for-bit.
    assert_eq!(evals_gated, evals_plain);
    assert_eq!(out_gated.draws, out_plain.draws);
    // Opt-in: WALNUTS micro-stepping runs in production (>= 2x the plain gradient work).
    assert!(
        evals_always > 2 * evals_plain,
        "WALNUTS inactive in production: {evals_always} vs {evals_plain} gradient evals"
    );
    assert_ne!(out_always.draws, out_plain.draws);
    assert!(out_always.draws.iter().all(|x| x.is_finite()));
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn walnuts_signed_step_involution_and_fallback() {
    // Verify exact involution for BOTH h > 0 and h < 0, including k = 0, 1 <= k < k_max,
    // and k = k_max fallback (err_k > delta_h_tol).
    let mut eval = DiagGaussian {
        prec: vec![1.0, 4.0, 0.25],
    };
    let inv_mass = vec![1.0; 3];
    let mut rng = Substream::new(2026_0801, PhaseDomain::Pilot, 0, 0);

    for &(delta_h, k_max) in &[(0.5, 4_u8), (1e-5, 2_u8)] {
        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            walnuts_delta_h: delta_h,
            walnuts_max_halvings: k_max,
            ..NutsConfig::default()
        };
        let mut saw_fallback_or_micro = false;
        for _ in 0..80 {
            let q: Vec<f64> = (0..3).map(|_| rng.normal_f64() * 2.0).collect();
            let p: Vec<f64> = (0..3).map(|_| rng.normal_f64() * 2.0).collect();
            let sign = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
            let h = sign * (0.4 + 0.8 * rng.uniform_f64());

            if let WalnutsProbeOutcome::Accepted {
                theta: q1,
                p: p1,
                halvings: k_fwd,
                ..
            } = walnuts_step_probe(&mut eval, &q, &p, &inv_mass, h, &cfg).expect("fwd")
            {
                if k_fwd >= 1 {
                    saw_fallback_or_micro = true;
                }
                // Verify Psi_{-h}(Psi_h(z)) == z (same momentum orientation, negated h).
                match walnuts_step_probe(&mut eval, &q1, &p1, &inv_mass, -h, &cfg)
                    .expect("rev_neg_h")
                {
                    WalnutsProbeOutcome::Accepted {
                        theta: q2,
                        p: p2,
                        halvings: k_rev,
                        ..
                    } => {
                        assert_eq!(k_rev, k_fwd);
                        for i in 0..3 {
                            assert!((q2[i] - q[i]).abs() < 1e-10);
                            assert!((p2[i] - p[i]).abs() < 1e-10);
                        }
                    }
                    other => panic!(
                        "Psi_{{-h}}(Psi_h(z)) must accept when Psi_h(z) accepted, got {other:?}"
                    ),
                }
                // Verify (R o Psi_h o R)(Psi_h(z)) == z (negated momentum, same h).
                let p1_neg: Vec<f64> = p1.iter().map(|&v| -v).collect();
                match walnuts_step_probe(&mut eval, &q1, &p1_neg, &inv_mass, h, &cfg)
                    .expect("rev_flip_p")
                {
                    WalnutsProbeOutcome::Accepted {
                        theta: q2,
                        p: p2,
                        halvings: k_rev,
                        ..
                    } => {
                        assert_eq!(k_rev, k_fwd);
                        for i in 0..3 {
                            assert!((q2[i] - q[i]).abs() < 1e-10);
                            assert!((p2[i] + p[i]).abs() < 1e-10);
                        }
                    }
                    other => panic!(
                        "Psi_h(R(Psi_h(z))) must accept when Psi_h(z) accepted, got {other:?}"
                    ),
                }
            }
        }
        assert!(saw_fallback_or_micro);
    }
}

#[test]
fn symmetric_divergence_guard_rejects_both_signs() {
    // 1D standard Gaussian with eps = 1.5 at (q0 = 10, p0 = 0):
    // Forward step drops Hamiltonian energy by -27.6855 < -5.0, and the reversed step
    // raises Hamiltonian energy by +27.6855 > +5.0. Both directions MUST be flagged
    // divergent symmetrically!
    let mut g1d = DiagGaussian { prec: vec![1.0] };
    let metric = LowRankDiagMetric::diagonal(&[1.0]);
    let cfg_sym = NutsConfig {
        max_tree_depth: 1,
        max_delta_h: 5.0,
        enable_walnuts_microstep: false,
        ..NutsConfig::default()
    };
    let mut p_half = [0.0];
    let mut vel = [0.0];
    let mut q1 = [0.0];
    let mut g1 = [0.0];
    let mut p1 = [0.0];
    let lp0 = -50.0_f64;
    let h0 = 50.0_f64;
    let lp1 = leapfrog_step_in_place(
        &mut g1d,
        &[10.0],
        &[0.0],
        &[-10.0],
        &metric,
        1.5,
        &mut p_half,
        &mut vel,
        &mut q1,
        &mut g1,
        &mut p1,
    )
    .unwrap()
    .unwrap();
    let h1 = -lp1 + metric.kinetic_energy(&p1);
    assert!(
        h1 - h0 < -5.0,
        "expected negative energy jump < -5.0, got {}",
        h1 - h0
    );

    let mut ws = NutsWorkspace::new(1, 1);
    let mut rng_bt = Substream::new(2026_0802, PhaseDomain::Production, 0, 0);

    // Direction 1: negative delta_h < -max_delta_h must be rejected as divergent.
    set_start(&mut ws, [10.0, 0.0, -10.0], lp0, h0, 0.0);
    build_tree(
        &mut g1d,
        &metric,
        1.0,
        0,
        1.5,
        h0,
        &cfg_sym,
        false,
        &mut rng_bt,
        &mut ws,
    )
    .unwrap();
    assert!(
        ws.cur_sub.divergent && !ws.cur_sub.valid,
        "symmetric divergence guard must reject negative delta_h = {}",
        h1 - h0
    );

    // Direction 2: reversed positive delta_h > +max_delta_h must also be rejected as divergent.
    set_start(&mut ws, [q1[0], p1[0], g1[0]], lp1, h1, 0.0);
    build_tree(
        &mut g1d,
        &metric,
        -1.0,
        0,
        1.5,
        h1,
        &cfg_sym,
        false,
        &mut rng_bt,
        &mut ws,
    )
    .unwrap();
    assert!(
        ws.cur_sub.divergent && !ws.cur_sub.valid,
        "symmetric divergence guard must reject positive delta_h = {}",
        h0 - h1
    );
}

#[test]
fn walnuts_level_zero_cost_and_zero_reverse_mass() {
    let mut eval = EquicorrelatedGaussian::new(1, 0.0);
    let metric = LowRankDiagMetric::diagonal(&[1.0]);
    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_max_halvings: 1,
        walnuts_delta_h: 1e-4,
        ..NutsConfig::default()
    };
    let mut ws = NutsWorkspace::new(1, 1);
    let mut rng = Substream::new(42, PhaseDomain::Production, 0, 0);
    set_start(&mut ws, [0.0; 3], 0.0, 0.0, -2.0);
    build_tree(
        &mut eval, &metric, 1.0, 0, 0.1, 0.0, &cfg, false, &mut rng, &mut ws,
    )
    .unwrap();
    assert_eq!(eval.eval_count, 1);
    assert_eq!(ws.cur_sub.log_sum_weight.to_bits(), (-2.0_f64).to_bits());

    // At h=2 the coarse step has error 7.5. Two half steps give (-2,0),
    // whose reverse coarse step has exactly zero energy error.
    set_start(&mut ws, [1.0, -1.5, -1.0], -0.5, 1.625, -2.0);
    build_tree(
        &mut eval, &metric, 1.0, 0, 2.0, 1.625, &cfg, false, &mut rng, &mut ws,
    )
    .unwrap();
    assert_eq!(eval.eval_count, 1 + 1 + 2 + 1);
    assert_eq!(
        ws.cur_sub.log_sum_weight.to_bits(),
        f64::NEG_INFINITY.to_bits()
    );
    assert!(ws.cur_sub.valid && !ws.cur_sub.divergent);
    assert_eq!(ws.n_walnuts_reversibility_rejects, 0);
}

#[test]
fn walnuts_refined_leaf_inherits_path_and_corrects_both_directions() {
    let metric = LowRankDiagMetric::diagonal(&[1.0]);
    let mut eval = DiagGaussian { prec: vec![1.0] };
    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_max_halvings: 1,
        walnuts_delta_h: 0.25,
        ..NutsConfig::default()
    };
    // At h=2, (1,-1) advances to (-1.5,-0.25) via two half steps.
    // The rejected forward and reverse coarse trials have errors 4 and 7/8.
    let continuation = |e: f64| 1.0 - 1.0 / (1.0 + (e / cfg.walnuts_delta_h).powi(6));
    let ratio = (continuation(0.875) / continuation(4.0)).ln();
    for dir in [-1.0, 1.0] {
        let mut rng = Substream::new(1710, PhaseDomain::Production, 0, 0);
        let mut ws = NutsWorkspace::new(1, 1);
        set_start(&mut ws, [1.0, -dir, -1.0], -0.5, 1.0, -0.75);
        build_tree(
            &mut eval, &metric, dir, 0, 2.0, 1.0, &cfg, false, &mut rng, &mut ws,
        )
        .unwrap();
        let sub = &ws.cur_sub;
        assert!(sub.valid && !sub.divergent);
        let minus_lp = ws.pool.meta(sub.minus).log_path;
        let plus_lp = ws.pool.meta(sub.plus).log_path;
        assert!((minus_lp - (-0.75 + ratio)).abs() < 1e-12);
        assert_eq!(minus_lp.to_bits(), plus_lp.to_bits());
        assert!((sub.log_sum_weight - (-0.15625 - 0.75 + ratio)).abs() < 1e-12);
    }
}

#[test]
fn walnuts_asymmetric_nonfinite_skipping_cancels_forward_and_reverse() {
    // Regression test for #326: when the coarse k=0 trial lands OutsideSupport in one
    // direction (q = -3 <= -2, treated as infinite energy error: c(inf) = 1, ln c = 0)
    // while the reverse coarse trial is finite (q = +2, error = 7/8), the skipping rule
    // produces exact forward/reverse cancellation in log_path and log_sum_weight.
    let metric = LowRankDiagMetric::diagonal(&[1.0]);
    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_randomized: true,
        walnuts_max_halvings: 1,
        walnuts_delta_h: 0.25,
        ..NutsConfig::default()
    };
    let eps = 2.0;
    let expected_fwd_log_path = -0.000_543_843_114_669_f64;
    let expected_fwd_log_w = -0.156_793_843_114_669_f64;
    assert!((log_continue(0.875, 0.25) - expected_fwd_log_path).abs() < 1e-12);

    // Call 1 (forward, dir = +1): k=0 hits q = -3 (OutsideSupport), skips to k=1 landing
    // at (-1.5, -0.25), reverse j=0 is finite at q = +2 with error 0.875.
    let mut eval = TruncatedStandardNormal { eval_count: 0 };
    let mut ws = NutsWorkspace::new(1, 1);
    let mut rng_fwd = Substream::new(1710, PhaseDomain::Production, 0, 0);
    set_start(&mut ws, [1.0, -1.0, -1.0], -0.5, 1.0, 0.0);
    build_tree(
        &mut eval,
        &metric,
        1.0,
        0,
        eps,
        1.0,
        &cfg,
        false,
        &mut rng_fwd,
        &mut ws,
    )
    .unwrap();
    let fwd_log_path = ws.pool.meta(ws.cur_sub.minus).log_path;
    let fwd_log_w = ws.cur_sub.log_sum_weight;
    assert!(ws.cur_sub.valid && !ws.cur_sub.divergent);
    assert_eq!(ws.n_walnuts_reversibility_rejects, 0);
    assert_eq!(eval.eval_count, 4);
    assert!((ws.pool.theta(ws.cur_sub.plus)[0] - (-1.5)).abs() < 1e-12);
    assert!((ws.pool.p(ws.cur_sub.plus)[0] - (-0.25)).abs() < 1e-12);
    assert!((ws.pool.grad(ws.cur_sub.plus)[0] - 1.5).abs() < 1e-12);
    assert!((ws.pool.meta(ws.cur_sub.plus).lp - (-1.125)).abs() < 1e-12);
    assert!((ws.pool.meta(ws.cur_sub.plus).h - 1.15625).abs() < 1e-12);
    assert_eq!(
        fwd_log_path.to_bits(),
        ws.pool.meta(ws.cur_sub.plus).log_path.to_bits()
    );
    assert!((fwd_log_path - expected_fwd_log_path).abs() < 1e-12);
    assert!((fwd_log_w - expected_fwd_log_w).abs() < 1e-12);

    // Call 2 (reverse, dir = -1): k=0 is finite at q = +2 with error 0.875 (accept prob
    // 64/117713 ~= 0.0005437). Seed 1710's first uniform >= 0.000544 rejects k=0 and
    // refines to k=1 returning to (1.0, -1.0), whose reverse j=0 hits OutsideSupport.
    let mut rng_probe = Substream::new(1710, PhaseDomain::Production, 0, 0);
    let first_u = rng_probe.uniform_f64_half_open();
    assert!(first_u >= 0.000_544);
    let mut eval = TruncatedStandardNormal { eval_count: 0 };
    let mut ws = NutsWorkspace::new(1, 1);
    let mut rng_rev = Substream::new(1710, PhaseDomain::Production, 0, 0);
    set_start(&mut ws, [-1.5, -0.25, 1.5], -1.125, 1.15625, 0.0);
    build_tree(
        &mut eval,
        &metric,
        -1.0,
        0,
        eps,
        1.15625,
        &cfg,
        false,
        &mut rng_rev,
        &mut ws,
    )
    .unwrap();
    let rev_log_path = ws.pool.meta(ws.cur_sub.minus).log_path;
    let rev_log_w = ws.cur_sub.log_sum_weight;
    assert!(ws.cur_sub.valid && !ws.cur_sub.divergent);
    assert_eq!(ws.n_walnuts_reversibility_rejects, 0);
    assert_eq!(eval.eval_count, 4);
    assert!((ws.pool.theta(ws.cur_sub.minus)[0] - 1.0).abs() < 1e-12);
    assert!((ws.pool.p(ws.cur_sub.minus)[0] - (-1.0)).abs() < 1e-12);
    assert!((ws.pool.grad(ws.cur_sub.minus)[0] - (-1.0)).abs() < 1e-12);
    assert!((ws.pool.meta(ws.cur_sub.minus).lp - (-0.5)).abs() < 1e-12);
    assert!((ws.pool.meta(ws.cur_sub.minus).h - 1.0).abs() < 1e-12);
    assert_eq!(
        rev_log_path.to_bits(),
        ws.pool.meta(ws.cur_sub.plus).log_path.to_bits()
    );
    assert!((rev_log_path - (-expected_fwd_log_path)).abs() < 1e-12);
    assert!((fwd_log_path + rev_log_path).abs() < 1e-12);
    assert!((fwd_log_w + rev_log_w).abs() < 1e-12);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn randomized_walnuts_quartic_moments_at_large_step() {
    // For exp(-x^4/4), E[x²] = 2 Γ(3/4)/Γ(1/4) and E[x⁴] = 1.
    struct Quartic;
    impl DensityEvaluator for Quartic {
        fn dim(&self) -> usize {
            1
        }
        fn log_density(&mut self, x: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            Ok(EvalOutcome::Finite(-0.25 * x[0].powi(4)))
        }
    }
    impl GradEvaluator for Quartic {
        fn log_density_grad(
            &mut self,
            x: &[f64],
            g: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            g[0] = -x[0].powi(3);
            self.log_density(x)
        }
    }

    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_delta_h: 0.2,
        walnuts_max_halvings: 6,
        max_tree_depth: 5,
        ..NutsConfig::default()
    };
    let metric = LowRankDiagMetric::diagonal(&[1.0]);
    let eps = 1.15;
    let mut flags = 0_usize;
    let out = run_nuts_chain_with_pretrained_metric(
        &mut Quartic,
        &[0.0],
        metric,
        eps,
        0,
        100_000,
        &cfg,
        1710,
        0,
        |prod, div| flags += usize::from(prod && div),
    )
    .unwrap();
    assert_eq!(flags, 0);
    assert_eq!(out.n_divergent, 0);
    assert_eq!(out.n_walnuts_reversibility_rejects, 0);
    let xs = &out.draws[1000..];
    let moment = |p| xs.iter().map(|x| x.powi(p)).sum::<f64>() / xs.len() as f64;
    assert!(moment(1).abs() < 0.025);
    assert!((moment(2) - 0.675_978_24).abs() < 0.025);
    assert!((moment(4) - 1.0).abs() < 0.06);

    // Replay independent single steps from these draws to verify that this
    // test actually exercises the reverse probabilities at refined levels.
    let mut rng = Substream::new(1710, PhaseDomain::Pilot, 0, 0);
    let metric = LowRankDiagMetric::diagonal(&[1.0]);
    let mut ws = NutsWorkspace::new(1, 1);
    let mut refined = 0;
    for &x in &xs[..1000] {
        let p = rng.normal_f64();
        set_start(
            &mut ws,
            [x, p, -x.powi(3)],
            -0.25 * x.powi(4),
            f64::NAN,
            0.0,
        );
        let step = walnuts_leapfrog_step(&mut Quartic, &metric, eps, &cfg, Some(&mut rng), &mut ws)
            .unwrap();
        if matches!(step, WalnutsStepOutcome::Accepted { halvings: 1.., .. }) {
            refined += 1;
        }
    }
    assert!(refined > 200, "only {refined} refined steps");
}

#[test]
fn walnuts_reversibility_rejection_stops_subtree_without_divergence() {
    // Exact counterexample: 1D N(0, 1), q = 5.0, p = -1.0, eps = 3.75, walnuts_delta_h = 4.0.
    // Forward selects k = 2, backward accepts j = 0 -> ReversibilityRejected.
    let mut eval = DiagGaussian { prec: vec![1.0] };
    let metric = LowRankDiagMetric::diagonal(&[1.0]);
    let cfg = NutsConfig {
        max_tree_depth: 1,
        enable_walnuts_microstep: true,
        walnuts_randomized: false,
        walnuts_delta_h: 4.0,
        walnuts_max_halvings: 4,
        ..NutsConfig::default()
    };
    let probe = walnuts_step_probe(&mut eval, &[5.0], &[-1.0], &[1.0], 3.75, &cfg)
        .expect("walnuts_step_probe");
    assert_eq!(probe, WalnutsProbeOutcome::ReversibilityRejected);

    let mut ws = NutsWorkspace::new(1, 1);
    set_start(&mut ws, [5.0, -1.0, -5.0], -12.5, 13.0, 0.0);
    let mut rng = Substream::new(2026_0901, PhaseDomain::Production, 0, 0);
    build_tree(
        &mut eval, &metric, 1.0, 0, 3.75, 13.0, &cfg, false, &mut rng, &mut ws,
    )
    .unwrap();
    assert!(
        !ws.cur_sub.valid,
        "ReversibilityRejected must mark valid=false"
    );
    assert!(!ws.cur_sub.divergent);
    assert_eq!(ws.n_walnuts_reversibility_rejects, 1);

    let oracle = numenomics_core::golden::StandardNormal::new(1);
    let desc = numenomics_core::oracle::LocalOracle::descriptor(&oracle);
    let plan = InferencePlan::nuts(2, 10, 4, 7);
    let mk_chain = |rejects| NutsChainOutput {
        draws: vec![0.0, 0.2, -0.1, 0.3],
        energies: vec![0.5, 0.6, 0.4, 0.7],
        n_divergent: 0,
        n_max_treedepth: 0,
        n_walnuts_reversibility_rejects: rejects,
        final_step_size: 0.5,
        inv_mass_diag: vec![1.0],
    };
    let assembled = assemble_nuts_result(
        &desc,
        &ExecutionDevice::cpu(),
        &plan,
        &[mk_chain(2), mk_chain(3)],
    )
    .unwrap();
    assert!(
        assembled
            .provenance()
            .notes
            .iter()
            .any(|n| n == "n_walnuts_reversibility_rejects=5")
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn omelyan_mn2_exact_time_reversibility_and_gaussian_moments() {
    // 1. Exact time-reversibility (< 1e-12) across diagonal, low-rank, and BdLr metrics:
    //    step(+eps) -> flip momentum -> step(+eps) -> flip momentum == (q0, p0),
    //    and step(+eps) -> step(-eps) == (q0, p0).
    let dim = 6;
    let mut eval = EquicorrelatedGaussian::new(dim, 0.85);
    let mut rng = Substream::new(2026_0902, PhaseDomain::Pilot, 0, 0);

    let diag = vec![0.4, 1.2, 2.5, 0.7, 1.8, 0.9];
    let u0 = vec![1.0 / (dim as f64).sqrt(); dim];
    let blk = SpdBlock::from_lower_cholesky(
        vec![0, 2, 4],
        &[1.1, 0.0, 0.0, 0.45, 0.85, 0.0, -0.3, 0.25, 0.95],
    )
    .expect("valid 3x3 block");
    let metrics = [
        LowRankDiagMetric::diagonal(&diag),
        LowRankDiagMetric::from_parts(&diag, vec![u0.clone()], &[6.0]),
        LowRankDiagMetric::from_parts_with_blocks(&diag, vec![blk], vec![u0], &[4.0]),
    ];

    let mut p_half = vec![0.0; dim];
    let mut vel = vec![0.0; dim];
    let mut q1 = vec![0.0; dim];
    let mut g1 = vec![0.0; dim];
    let mut p1 = vec![0.0; dim];
    let mut q2 = vec![0.0; dim];
    let mut g2 = vec![0.0; dim];
    let mut p2 = vec![0.0; dim];

    for metric in &metrics {
        let q0: Vec<f64> = (0..dim).map(|_| rng.normal_f64() * 1.5).collect();
        let p0: Vec<f64> = (0..dim).map(|_| rng.normal_f64() * 1.2).collect();
        let mut g0 = vec![0.0; dim];
        let EvalOutcome::Finite(lp0) = eval.log_density_grad(&q0, &mut g0).unwrap() else {
            panic!("finite lp0");
        };
        let eps = 0.35;

        // Forward step(+eps)
        let lp1 = omelyan_mn2_step_in_place(
            &mut eval,
            &q0,
            &p0,
            &g0,
            metric,
            eps,
            &mut p_half,
            &mut vel,
            &mut q1,
            &mut g1,
            &mut p1,
        )
        .unwrap()
        .expect("finite fwd MN2 step");

        // Reversibility A: flip momentum, step(+eps), flip momentum back
        let p1_neg: Vec<f64> = p1.iter().map(|&v| -v).collect();
        let _ = omelyan_mn2_step_in_place(
            &mut eval,
            &q1,
            &p1_neg,
            &g1,
            metric,
            eps,
            &mut p_half,
            &mut vel,
            &mut q2,
            &mut g2,
            &mut p2,
        )
        .unwrap()
        .expect("finite flip MN2 step");
        for i in 0..dim {
            assert!(
                (q2[i] - q0[i]).abs() < 1e-12,
                "MN2 flip-reversibility q err at {i}: {}",
                (q2[i] - q0[i]).abs()
            );
            assert!(
                (-p2[i] - p0[i]).abs() < 1e-12,
                "MN2 flip-reversibility p err at {i}: {}",
                (-p2[i] - p0[i]).abs()
            );
        }

        // Reversibility B: step(-eps)
        let _ = omelyan_mn2_step_in_place(
            &mut eval,
            &q1,
            &p1,
            &g1,
            metric,
            -eps,
            &mut p_half,
            &mut vel,
            &mut q2,
            &mut g2,
            &mut p2,
        )
        .unwrap()
        .expect("finite neg-h MN2 step");
        for i in 0..dim {
            assert!((q2[i] - q0[i]).abs() < 1e-12);
            assert!((p2[i] - p0[i]).abs() < 1e-12);
        }

        // Verify MN2 has much smaller Hamiltonian energy error than 1-stage Leapfrog at same eps.
        let h0 = -lp0 + metric.kinetic_energy(&p0);
        let h1_mn2 = -lp1 + metric.kinetic_energy(&p1);
        let lp1_lf = leapfrog_step_in_place(
            &mut eval,
            &q0,
            &p0,
            &g0,
            metric,
            eps,
            &mut p_half,
            &mut vel,
            &mut q2,
            &mut g2,
            &mut p2,
        )
        .unwrap()
        .expect("finite lf step");
        let h1_lf = -lp1_lf + metric.kinetic_energy(&p2);
        assert!(
            (h1_mn2 - h0).abs() < (h1_lf - h0).abs() * 0.5,
            "MN2 |dH|={} should be well below Leapfrog |dH|={}",
            (h1_mn2 - h0).abs(),
            (h1_lf - h0).abs()
        );
    }

    // 2. Exact correlated-Gaussian posterior moments with NUTS + SymplecticIntegrator::OmelyanMn2.
    let corr_dim = 4;
    let rho = 0.80_f64;
    let cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::FisherGeometricMean,
        integrator: SymplecticIntegrator::OmelyanMn2,
        ..NutsConfig::default()
    };
    let n_chains = 4_u32;
    let n_draws = 500_usize;
    let mut all_draws: Vec<Vec<f64>> = Vec::with_capacity(n_chains as usize * n_draws);
    for c in 0..n_chains {
        let mut g_eval = EquicorrelatedGaussian::new(corr_dim, rho);
        let out = run_nuts_chain_core(&mut g_eval, corr_dim, c, 250, n_draws, 2026_0903, &cfg, &[])
            .expect("OmelyanMn2 NUTS must succeed");
        assert_eq!(out.n_divergent, 0);
        for t in 0..n_draws {
            all_draws.push(out.draws[t * corr_dim..(t + 1) * corr_dim].to_vec());
        }
    }
    let n_tot = all_draws.len() as f64;
    let mut means = vec![0.0; corr_dim];
    for row in &all_draws {
        for j in 0..corr_dim {
            means[j] += row[j];
        }
    }
    for m in &mut means {
        *m /= n_tot;
        assert!(
            m.abs() < 0.15,
            "OmelyanMn2 posterior mean {m} too far from 0"
        );
    }
    // Check diagonal variances (~1.0) and off-diagonal covariances (~rho = 0.80).
    for i in 0..corr_dim {
        for j in i..corr_dim {
            let cov_ij: f64 = all_draws
                .iter()
                .map(|row| (row[i] - means[i]) * (row[j] - means[j]))
                .sum::<f64>()
                / (n_tot - 1.0);
            let expected = if i == j { 1.0 } else { rho };
            assert!(
                (cov_ij - expected).abs() < 0.18,
                "OmelyanMn2 cov[{i},{j}] = {cov_ij:.3}, expected {expected:.3}"
            );
        }
    }
}

#[test]
fn stage3_walnuts_executes_subdivision_when_slow_end_is_stage3_start() {
    // Stiff target where a single leapfrog step at eps = 0.5 exceeds walnuts_delta_h = 0.05.
    let dim = 2_usize;
    let mut eval = DiagGaussian {
        prec: vec![1.0, 200.0],
    };
    let cfg = NutsConfig {
        enable_walnuts_microstep: true,
        walnuts_always_in_production: true,
        walnuts_randomized: false,
        walnuts_max_halvings: 3,
        walnuts_delta_h: 0.05,
        max_tree_depth: 4,
        ..NutsConfig::default()
    };
    let metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
    let mut state = init_pooled_chain(&mut eval, dim, 0, 2026_1225, &cfg, &[]).expect("init");
    state.eps = 0.5;
    state.da.soft_recenter(0.5);
    state.ws.subdivided = false;

    // Match adaptive_walnuts.rs Stage-3 call: slow_start = slow_end = stage3_start = 100.
    let win_stats = run_pooled_warmup_window_stats_until(
        &mut state,
        &mut eval,
        &metric,
        100,
        110,
        100,
        100,
        100,
        2026_1225,
        &cfg,
        |_, _| {},
        || false,
    )
    .expect("stage3 stats");
    assert_eq!(win_stats.completed, 10);
    assert_eq!(win_stats.eligible_transitions, 10);
    assert!(
        state.ws.subdivided,
        "Stage 3 with slow_start=slow_end=stage3_start must execute WALNUTS microsteps"
    );
}

#[test]
fn shared_walnuts_predicates_boundary_and_mutation_sensitivity() {
    // Exact boundary equality: reverse trial at `rev_err == tol` MUST reject (`<=`),
    // whereas `rev_err > tol` MUST accept. Mutating `<=` -> `<` flips this boundary
    // and breaks the Lean<->Rust differential corpus.
    assert!(walnuts_reverse_trial_rejects(5_u64, 5_u64));
    assert!(!walnuts_reverse_trial_rejects(6_u64, 5_u64));
    assert!(walnuts_reverse_trial_rejects(0.5_f64, 0.5_f64));
    assert!(!walnuts_reverse_trial_rejects(0.5 + 1e-12, 0.5_f64));
    assert_eq!(
        walnuts_deterministic_step(1, 4, 3_u64, 5_u64, &[Some(5_u64)]),
        WalnutsDeterministicVerdict::ReversibilityRejected
    );
    assert_eq!(
        walnuts_deterministic_step(1, 4, 3_u64, 5_u64, &[Some(6_u64)]),
        WalnutsDeterministicVerdict::Accepted
    );
    // Verify mutation contrast: a `<` mutant disagrees on the exact `rev_err == tol` witness.
    let strict_lt_mutant = |rev_err: u64, tol: u64| rev_err < tol;
    assert_ne!(
        walnuts_reverse_trial_rejects(5_u64, 5_u64),
        strict_lt_mutant(5_u64, 5_u64),
        "boundary witness (rev_err == tol) must distinguish `<=` from `<`"
    );

    // Exact boundary equality: forward error `fwd_err == tol` MUST NOT subdivide (`>`),
    // whereas `fwd_err > tol` with `k < k_max` MUST continue finer.
    assert!(!walnuts_should_continue_finer(0, 4, 5_u64, 5_u64));
    assert!(walnuts_should_continue_finer(0, 4, 6_u64, 5_u64));
    assert!(!walnuts_should_continue_finer(4, 4, 99_u64, 5_u64));
    assert_eq!(
        walnuts_deterministic_step(0, 4, 5_u64, 5_u64, &[]),
        WalnutsDeterministicVerdict::Accepted
    );
    assert_eq!(
        walnuts_deterministic_step(0, 4, 6_u64, 5_u64, &[]),
        WalnutsDeterministicVerdict::ContinueFiner
    );
    let ge_mutant = |k: usize, k_max: usize, fwd_err: u64, tol: u64| k < k_max && fwd_err >= tol;
    assert_ne!(
        walnuts_should_continue_finer(0, 4, 5_u64, 5_u64),
        ge_mutant(0, 4, 5_u64, 5_u64),
        "boundary witness (fwd_err == tol) must distinguish `>` from `>=`"
    );

    // Exact boundary equality: energy guard `|h_end - h_start| == max_dh` MUST pass (`<=`)
    // on both f64 hot path and integer-scaled diff path, and reject `max_dh - 1` & non-finite.
    assert!(walnuts_energy_guard_f64(-10.0, 10.0, 20.0));
    assert!(walnuts_energy_guard_f64(10.0, -10.0, 20.0));
    assert!(!walnuts_energy_guard_f64(-10.0, 10.0, 19.0));
    assert!(!walnuts_energy_guard_f64(0.0, f64::NAN, 10.0));
    assert!(!walnuts_energy_guard_f64(0.0, f64::INFINITY, 10.0));
    assert!(walnuts_energy_guard_int(-10, 10, 20));
    assert!(walnuts_energy_guard_int(10, -10, 20));
    assert!(!walnuts_energy_guard_int(-10, 10, 19));
    assert!(walnuts_energy_guard_int(i64::MIN, i64::MAX, u64::MAX));
    assert_ne!(
        walnuts_energy_guard_int(-10, 10, 20),
        strict_lt_mutant(10_i64.abs_diff(-10_i64), 20_u64),
        "boundary witness (|h_end - h_start| == max_dh) must distinguish `<=` from `<`"
    );

    // OmelyanMn2 production gate parity.
    assert!(check_omelyan_mn2_production_gate(
        true, true, true, 1, true, true
    ));
    assert!(!check_omelyan_mn2_production_gate(
        false, true, true, 1, true, true
    ));
    assert!(!check_omelyan_mn2_production_gate(
        true, true, true, 0, true, true
    ));
}

#[test]
fn omelyan_mn2_with_walnuts_reverts_to_leapfrog_and_rescales_step_size() {
    let base_mn2_walnuts = NutsConfig {
        integrator: SymplecticIntegrator::OmelyanMn2,
        enable_walnuts_microstep: true,
        walnuts_always_in_production: true,
        walnuts_max_halvings: 4,
        ..NutsConfig::default()
    };
    let prod_active = base_mn2_walnuts.production_config(100, 0);
    assert!(prod_active.enable_walnuts_microstep);
    assert_eq!(prod_active.integrator, SymplecticIntegrator::Leapfrog);

    // When WALNUTS auto-disables after clean warmup, OmelyanMn2 stays intact.
    let clean_mn2 = NutsConfig {
        walnuts_always_in_production: false,
        ..base_mn2_walnuts.clone()
    };
    let prod_clean = clean_mn2.production_config(100, 0);
    assert!(!prod_clean.enable_walnuts_microstep);
    assert_eq!(prod_clean.integrator, SymplecticIntegrator::OmelyanMn2);

    // When `walnuts_max_halvings == 0`, the micro-stepper takes the fast path and keeps MN2.
    let zero_halvings = NutsConfig {
        walnuts_max_halvings: 0,
        ..base_mn2_walnuts.clone()
    };
    assert_eq!(
        zero_halvings.production_config(100, 0).integrator,
        SymplecticIntegrator::OmelyanMn2
    );

    // Warmup runs identical OmelyanMn2 trajectory (WALNUTS disabled in warmup); when
    // production enables WALNUTS, `final_step_size` MUST be rescaled by exactly 0.5x.
    let mut eval_a = EquicorrelatedGaussian::new(4, 0.0);
    let mut eval_b = EquicorrelatedGaussian::new(4, 0.0);
    let cfg_mn2_only = NutsConfig {
        integrator: SymplecticIntegrator::OmelyanMn2,
        enable_walnuts_microstep: false,
        ..NutsConfig::default()
    };
    let out_mn2 = run_nuts_chain_core(&mut eval_a, 4, 0, 80, 40, 123, &cfg_mn2_only, &[])
        .expect("OmelyanMn2 without WALNUTS must succeed");
    let out_walnuts = run_nuts_chain_core(&mut eval_b, 4, 0, 80, 40, 123, &base_mn2_walnuts, &[])
        .expect("OmelyanMn2 with WALNUTS must revert cleanly to Leapfrog");
    let ratio = out_walnuts.final_step_size / out_mn2.final_step_size;
    assert!(
        (ratio - 0.5).abs() < 1e-12,
        "expected exact 0.5x step-size rescale on OmelyanMn2 -> WALNUTS Leapfrog handoff, got ratio={ratio} (mn2={}, walnuts={})",
        out_mn2.final_step_size,
        out_walnuts.final_step_size
    );
    assert!(out_walnuts.draws.iter().all(|v| v.is_finite()));
}
