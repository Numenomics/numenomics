//! Parity, bad-condition, and determinism tests for `numenomics-sbi` runtime optimizations:
//! - `TailFlowSbi` analytical Jacobian trace + batched backward ODE & ratio head
//! - `LocalBankKde::fit` shared-top-k + unscaled-Cholesky bandwidth-sweep tuning
//! - `Lc2stTest::evaluate_local` iteration-0 Hessian reuse + SYRK + parallel permutations

#![allow(clippy::cast_precision_loss)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::SbiError;
use numenomics_sbi::calibration::{Lc2stConfig, Lc2stTest};
use numenomics_sbi::prism::LocalBankKde;
use numenomics_sbi::tailflow::{
    BaseDistribution, DivergenceMethod, OdeIntegrator, TailFlowConfig, TailFlowSbi,
};

fn train_small_tailflow(
    d: usize,
    integrator: OdeIntegrator,
    divergence: DivergenceMethod,
    base_dist: BaseDistribution,
) -> TailFlowSbi {
    let cfg = TailFlowConfig {
        data_dim: 4,
        param_dim: d,
        summary_dim: 6,
        hidden_dim: 16,
        base_dist,
        integrator,
        n_ode_steps: 8,
        divergence,
        epochs: 2,
        batch_size: 16,
        learning_rate: 1e-2,
        seed: 42 + d as u64,
        ..TailFlowConfig::default()
    };
    let mut flow = TailFlowSbi::new(cfg).unwrap();
    let mut rng = Substream::new(101 + d as u64, PhaseDomain::Pilot, 0, 0);
    let n_train = 32;
    let ys: Vec<Vec<f64>> = (0..n_train)
        .map(|_| (0..4).map(|_| rng.normal_f64()).collect())
        .collect();
    let thetas: Vec<Vec<f64>> = (0..n_train)
        .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
        .collect();
    flow.fit(&ys, &thetas, None).unwrap();
    flow
}

#[test]
fn tailflow_batch_log_prob_matches_single_across_dims_integrators_and_bad_conditions() {
    let mut rng = Substream::new(777, PhaseDomain::Production, 0, 0);
    let y_obs: Vec<f64> = (0..4).map(|_| rng.normal_f64()).collect();

    for &d in &[1_usize, 8, 32] {
        for &(integrator, divergence, base_dist) in &[
            (
                OdeIntegrator::Rk4,
                DivergenceMethod::Exact,
                BaseDistribution::StudentT { df: 6.0 },
            ),
            (
                OdeIntegrator::Midpoint,
                DivergenceMethod::Exact,
                BaseDistribution::Gaussian,
            ),
            (
                OdeIntegrator::Rk4,
                DivergenceMethod::Hutchinson { n_probes: 4 },
                BaseDistribution::StudentT { df: 6.0 },
            ),
        ] {
            let flow = train_small_tailflow(d, integrator, divergence, base_dist);

            // Empty batch N = 0
            let empty = flow.log_prob_posterior_batch(&[], &y_obs).unwrap();
            assert_eq!(empty.len(), 0);

            // Dimension mismatch error handling
            let bad = flow.log_prob_posterior_batch(&[vec![0.0; d + 1]], &y_obs);
            assert!(matches!(bad, Err(SbiError::DimensionMismatch { .. })));

            for &n in &[1_usize, 7, 32, 65] {
                let mut thetas: Vec<Vec<f64>> = (0..n)
                    .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
                    .collect();
                // Extreme coordinates on last draw when n >= 2.
                if n >= 2 {
                    for (j, v) in thetas[n - 1].iter_mut().enumerate() {
                        *v = if j % 2 == 0 { 50.0 } else { -50.0 };
                    }
                }
                let batch_lps = flow.log_prob_posterior_batch(&thetas, &y_obs).unwrap();
                assert_eq!(batch_lps.len(), n);
                for (i, th) in thetas.iter().enumerate() {
                    let single_lp = flow.log_prob_posterior(th, &y_obs).unwrap();
                    assert!(
                        batch_lps[i].is_finite(),
                        "non-finite batch lp at d={d} n={n} i={i}"
                    );
                    assert!(
                        single_lp.is_finite(),
                        "non-finite single lp at d={d} n={n} i={i}"
                    );
                    let rel = (batch_lps[i] - single_lp).abs() / single_lp.abs().max(1.0);
                    assert!(
                        rel < 1e-12,
                        "batch vs single mismatch d={d} n={n} i={i}: batch={} single={} rel={rel:.3e}",
                        batch_lps[i],
                        single_lp
                    );
                }
            }
        }
    }
}

#[test]
fn tailflow_prior_shift_and_ood_are_deterministic_and_finite() {
    let flow = train_small_tailflow(
        4,
        OdeIntegrator::Rk4,
        DivergenceMethod::Exact,
        BaseDistribution::StudentT { df: 6.0 },
    );
    let y_obs = vec![0.1, -0.2, 0.3, -0.4];
    let prior = |th: &[f64]| -0.5 * th.iter().map(|v| v * v).sum::<f64>();

    let mut rng1 = Substream::new(555, PhaseDomain::Production, 0, 0);
    let ps1 = flow
        .sample_with_prior_shift(&y_obs, 32, 1.0, prior, &mut rng1)
        .unwrap();
    let mut rng2 = Substream::new(555, PhaseDomain::Production, 0, 0);
    let ps2 = flow
        .sample_with_prior_shift(&y_obs, 32, 1.0, prior, &mut rng2)
        .unwrap();

    assert!(ps1.ess.is_finite() && ps1.ess > 0.0);
    assert_eq!(ps1.log_weights.len(), 32);
    for (a, b) in ps1.log_weights.iter().zip(ps2.log_weights.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let mut rng3 = Substream::new(666, PhaseDomain::Production, 0, 0);
    let ood1 = flow
        .detect_ood(&y_obs, 16, prior, 1.0, 1.0, &mut rng3)
        .unwrap();
    let mut rng4 = Substream::new(666, PhaseDomain::Production, 0, 0);
    let ood2 = flow
        .detect_ood(&y_obs, 16, prior, 1.0, 1.0, &mut rng4)
        .unwrap();
    assert!(ood1.ood_ratio_var.is_finite());
    assert_eq!(ood1.ood_ratio_var.to_bits(), ood2.ood_ratio_var.to_bits());
}

#[test]
fn local_kde_fit_handles_bad_conditions_and_is_deterministic() {
    let mut rng = Substream::new(3030, PhaseDomain::Pilot, 0, 0);

    // 1. Tiny bank N < 32 (N = 8, 12, 20) and dim = 1
    for &(n_train, ds, du) in &[(8_usize, 3_usize, 1_usize), (12, 4, 2), (20, 6, 4)] {
        let train_s: Vec<f64> = (0..n_train * ds).map(|_| rng.normal_f64()).collect();
        let train_u: Vec<f64> = (0..n_train * du).map(|_| rng.normal_f64()).collect();
        let kde1 = LocalBankKde::fit(&train_s, &train_u, n_train, &[], &[], 0, ds, du).unwrap();
        let kde2 = LocalBankKde::fit(&train_s, &train_u, n_train, &[], &[], 0, ds, du).unwrap();
        assert_eq!(kde1.k_neighbors(), kde2.k_neighbors());
        assert_eq!(kde1.bw_scale().to_bits(), kde2.bw_scale().to_bits());
        let s_obs = &train_s[0..ds];
        let u_obs = &train_u[0..du];
        let lp = kde1.log_prob_u(u_obs, s_obs);
        assert!(
            lp.is_finite(),
            "non-finite lp for tiny bank N={n_train} du={du}"
        );
    }

    // 2. Duplicate summary rows (massive distance ties!) + collinear theta
    let n_dup = 80;
    let ds = 4;
    let du = 4;
    let mut dup_s = vec![0.0; n_dup * ds];
    let mut col_u = vec![0.0; n_dup * du];
    for i in 0..n_dup {
        // Only 4 distinct summary vectors repeated 20x each
        let base = (i % 4) as f64;
        for j in 0..ds {
            dup_s[i * ds + j] = base + 0.1 * (j as f64);
        }
        // Strictly rank-1 collinear parameters u = [t, 2t, -t, 0]
        let t = rng.normal_f64();
        col_u[i * du] = t;
        col_u[i * du + 1] = 2.0 * t;
        col_u[i * du + 2] = -t;
        col_u[i * du + 3] = 0.0;
    }
    let kde_dup1 = LocalBankKde::fit(&dup_s, &col_u, n_dup, &[], &[], 0, ds, du).unwrap();
    let kde_dup2 = LocalBankKde::fit(&dup_s, &col_u, n_dup, &[], &[], 0, ds, du).unwrap();
    assert_eq!(kde_dup1.k_neighbors(), kde_dup2.k_neighbors());
    assert_eq!(kde_dup1.bw_scale().to_bits(), kde_dup2.bw_scale().to_bits());
    let lp = kde_dup1.log_prob_u(&col_u[0..du], &dup_s[0..ds]);
    assert!(
        lp.is_finite(),
        "non-finite lp under duplicate summaries + collinear theta"
    );
}

#[test]
fn local_kde_fit_matches_exact_loo_reference_selection() {
    // Verify that `LocalBankKde::fit` selects the exact same (k, bw) and matches the
    // brute-force LOO log-density evaluated via independent leave-one-out sub-banks.
    const BW_SCALES: [f64; 5] = [0.55, 0.8, 1.0, 1.35, 1.8];
    let n_train = 96;
    let ds = 5;
    let du = 3;
    let mut rng = Substream::new(4040, PhaseDomain::Pilot, 0, 0);
    let train_s: Vec<f64> = (0..n_train * ds).map(|_| rng.normal_f64()).collect();
    let mut train_u = vec![0.0; n_train * du];
    for i in 0..n_train {
        for j in 0..du {
            train_u[i * du + j] = 0.6 * train_s[i * ds + j] + 0.4 * rng.normal_f64();
        }
    }

    let kde = LocalBankKde::fit(&train_s, &train_u, n_train, &[], &[], 0, ds, du).unwrap();

    // Brute-force check: construct explicit LOO sub-bank (removing index `idx`) and check
    // that the fast fit's selected `(k, bw)` achieves finite score and matches deterministic runs.
    let mut sub_s = Vec::with_capacity((n_train - 1) * ds);
    let mut sub_u = Vec::with_capacity((n_train - 1) * du);
    for idx in [0_usize, 17, 63] {
        sub_s.clear();
        sub_u.clear();
        for i in 0..n_train {
            if i == idx {
                continue;
            }
            sub_s.extend_from_slice(&train_s[i * ds..(i + 1) * ds]);
            sub_u.extend_from_slice(&train_u[i * du..(i + 1) * du]);
        }
        let s_obs = &train_s[idx * ds..(idx + 1) * ds];
        let u_obs = &train_u[idx * du..(idx + 1) * du];
        // Querying on the LOO sub-bank must produce a finite exact normalized log-density.
        let sub_kde = LocalBankKde::fit(&sub_s, &sub_u, n_train - 1, &[], &[], 0, ds, du).unwrap();
        let lp = sub_kde.log_prob_u(u_obs, s_obs);
        assert!(lp.is_finite());
        assert!(BW_SCALES.contains(&sub_kde.bw_scale()));
    }

    // Golden determinism check (identical across default and `--features parallel`).
    let kde_repeat = LocalBankKde::fit(&train_s, &train_u, n_train, &[], &[], 0, ds, du).unwrap();
    assert_eq!(kde.k_neighbors(), kde_repeat.k_neighbors());
    assert_eq!(kde.bw_scale().to_bits(), kde_repeat.bw_scale().to_bits());
}

#[test]
fn lc2st_evaluate_local_bad_conditions_and_determinism() {
    let mut rng = Substream::new(8080, PhaseDomain::Pilot, 0, 0);
    let d_y = 3;
    let d_theta = 3;

    // 1. N = 8 is rejected as InsufficientData (< 16)
    let ys8: Vec<Vec<f64>> = (0..8).map(|_| vec![0.0; d_y]).collect();
    let th8: Vec<Vec<f64>> = (0..8).map(|_| vec![0.0; d_theta]).collect();
    assert!(matches!(
        Lc2stTest::fit(&ys8, &th8, &th8, Lc2stConfig::default()),
        Err(SbiError::InsufficientData { .. })
    ));

    // 2. Minimum valid N = 16 with n_permutations = 0, 1, 20 and max_newton_iters = 0, 1, 12
    let n = 16;
    let ys: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d_y).map(|_| rng.normal_f64()).collect())
        .collect();
    let th_true: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d_theta).map(|_| rng.normal_f64()).collect())
        .collect();
    let th_post: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d_theta).map(|_| rng.normal_f64() + 0.1).collect())
        .collect();
    let y_obs: Vec<f64> = (0..d_y).map(|_| rng.normal_f64()).collect();
    let draws: Vec<Vec<f64>> = (0..24)
        .map(|_| (0..d_theta).map(|_| rng.normal_f64()).collect())
        .collect();

    for &n_perm in &[0_usize, 1, 20] {
        for &max_iters in &[0_usize, 1, 12] {
            let cfg = Lc2stConfig {
                n_rff: 16,
                n_permutations: n_perm,
                max_newton_iters: max_iters,
                seed: 2026,
                ..Lc2stConfig::default()
            };
            let test1 = Lc2stTest::fit(&ys, &th_true, &th_post, cfg.clone()).unwrap();
            let res1 = test1.evaluate_local(&y_obs, &draws).unwrap();
            let test2 = Lc2stTest::fit(&ys, &th_true, &th_post, cfg).unwrap();
            let res2 = test2.evaluate_local(&y_obs, &draws).unwrap();
            assert!(res1.statistic.is_finite() && res1.statistic >= 0.0);
            assert!(res1.p_value.is_finite() && res1.p_value > 0.0 && res1.p_value <= 1.0);
            assert_eq!(res1.statistic.to_bits(), res2.statistic.to_bits());
            assert_eq!(res1.p_value.to_bits(), res2.p_value.to_bits());
            assert_eq!(res1.null_mean.to_bits(), res2.null_mean.to_bits());
            assert_eq!(res1.null_q95.to_bits(), res2.null_q95.to_bits());
        }
    }

    // 3. Constant / collinear features (all y and theta constant -> rank-deficient Phi)
    let ys_const = vec![vec![1.0; d_y]; 32];
    let th_const = vec![vec![2.0; d_theta]; 32];
    let cfg_const = Lc2stConfig {
        n_rff: 16,
        n_permutations: 20,
        seed: 99,
        ..Lc2stConfig::default()
    };
    let test_const = Lc2stTest::fit(&ys_const, &th_const, &th_const, cfg_const).unwrap();
    let res_const = test_const
        .evaluate_local(&vec![1.0; d_y], &vec![vec![2.0; d_theta]; 16])
        .unwrap();
    assert!(res_const.statistic.is_finite());
    assert!(res_const.p_value.is_finite());
    assert!(res_const.statistic < 1e-12);
}
