#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::time::Instant;

#[cfg(feature = "cascade-pde")]
use faer::Mat;
#[cfg(feature = "cascade-pde")]
use numenomics_algo::cascade_pde::{CascadePdeSolver, CascadePdeSpec, PdeKind, PdeParams, expm};
use numenomics_algo::cascade_pdmp::{
    SparseLogisticSubsampleOracle, StickyZigZagConfig, run_sticky_zigzag,
};
use numenomics_core::rng::{PhaseDomain, Substream};

#[cfg(feature = "cascade-pde")]
fn make_fp_spec(d: usize) -> CascadePdeSpec {
    let mut a = vec![0.0; d * d];
    let mut sigma = vec![0.0; d * d];
    let mut mu = vec![0.0; d];
    for i in 0..d {
        a[i * d + i] = 1.2 + 0.01 * (i as f64);
        if i + 1 < d {
            a[i * d + (i + 1)] = 0.25;
            a[(i + 1) * d + i] = -0.15;
        }
        sigma[i * d + i] = 0.8;
        if i + 1 < d {
            sigma[i * d + (i + 1)] = 0.1;
            sigma[(i + 1) * d + i] = 0.1;
        }
        mu[i] = 0.1 * ((i % 5) as f64 - 2.0);
    }
    CascadePdeSpec {
        kind: PdeKind::FokkerPlanck,
        dim: d,
        domain_lo: vec![-2.0; d],
        domain_hi: vec![2.0; d],
        t_horizon: 1.0,
        boundary_time: 0.0,
        params: PdeParams {
            a,
            sigma,
            mu,
            ..Default::default()
        },
        seed: 42,
        n_qmc: 256,
    }
}

type LogisticProblem = (usize, Vec<Vec<(usize, f64)>>, Vec<f64>, Vec<f64>);

fn build_logistic_highd_problem() -> LogisticProblem {
    let d = 965_usize;
    let n_obs = 48_250_usize;
    let n_cont = 15_usize;
    let n_cat = d - n_cont;

    let mut beta_true = vec![0.0_f64; d];
    for &(col, val) in &[(0, 1.5), (1, -1.6), (2, 1.4), (3, -1.3), (4, 1.7)] {
        beta_true[col] = val;
    }
    for &(col, val) in &[
        (n_cont, 2.4),
        (n_cont + 1, -2.5),
        (n_cont + 2, 2.3),
        (n_cont + 3, -2.4),
        (n_cont + 4, 2.6),
    ] {
        beta_true[col] = val;
    }

    let mut rng = Substream::new(2026_4301, PhaseDomain::Pilot, 0, 0);
    let mut rows = Vec::with_capacity(n_obs);
    let mut labels = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let mut row = Vec::with_capacity(n_cont + 1);
        let mut eta = 0.0_f64;
        for c in 0..n_cont {
            let x_ic = rng.normal_f64() * 0.5;
            row.push((c, x_ic));
            eta += x_ic * beta_true[c];
        }
        let cat_col = n_cont + (i % n_cat);
        row.push((cat_col, 1.0));
        eta += beta_true[cat_col];
        let p = 1.0 / (1.0 + (-eta).exp());
        let y = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
        rows.push(row);
        labels.push(y);
    }
    (d, rows, labels, beta_true)
}

#[test]
#[ignore = "Release benchmark harness (run explicitly with --release -- --ignored --nocapture)"]
fn bench_win16_all() {
    #[cfg(feature = "cascade-pde")]
    {
        println!("\n=== 1. cascade_pde expm & FokkerPlanck (10 timestamps) ===");
        for &n in &[64_usize, 128] {
            let a = Mat::from_fn(n, n, |i, j| {
                if i == j {
                    -0.8
                } else if i + 1 == j {
                    0.2
                } else if j + 1 == i {
                    -0.15
                } else {
                    0.01 / ((i as f64 - j as f64).abs() + 1.0)
                }
            });
            let iters = if n == 64 { 5 } else { 2 };
            let t0 = Instant::now();
            let mut tr = 0.0;
            for _ in 0..iters {
                let e = expm(&a);
                tr = (0..n).map(|i| e[(i, i)]).sum::<f64>();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
            println!("expm({n:>3}x{n:>3}): {ms:>9.3} ms (trace={tr:.12})");
        }

        for &d in &[32_usize, 64] {
            let spec = make_fp_spec(d);
            let t0 = Instant::now();
            let mut solver = CascadePdeSolver::fit(spec, |x: &[f64]| {
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            })
            .unwrap();
            let ts: Vec<f64> = (1..=10).map(|k| 0.1 * f64::from(k)).collect();
            let xs = vec![0.1_f64; ts.len() * d];
            let vals = solver.evaluate_batch(&xs, &ts);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "CascadePdeSolver FokkerPlanck d={d:>2} (10 ts): {ms:>9.3} ms (v0={:.10}, v9={:.10})",
                vals[0], vals[9]
            );
        }
    }

    println!("\n=== 3. SparseLogisticSubsampleOracle d=965, N=48250 (fit_map_reference) ===");
    let (d, rows, labels, beta_true) = build_logistic_highd_problem();
    let t0 = Instant::now();
    let mut oracle = SparseLogisticSubsampleOracle::new(d, &rows, &labels, 2.0, 0.01);
    oracle.fit_map_reference(15);
    let t_setup = t0.elapsed().as_secs_f64() * 1e3;
    let cfg = StickyZigZagConfig {
        total_time: 80.0,
        burnin_time: 20.0,
        max_events: 100_000_000,
        seed: 2026_4399,
        chain_id: 0,
        n_snapshots: 0,
        init_x: None,
        init_sign: None,
    };
    let t1 = Instant::now();
    let res = run_sticky_zigzag(&oracle, &cfg);
    let t_run = t1.elapsed().as_secs_f64() * 1e3;
    let mut tp = 0_usize;
    let mut fp = 0_usize;
    let mut fn_cnt = 0_usize;
    for j in 0..d {
        match (beta_true[j] != 0.0, res.inclusion_probs[j] > 0.5) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (true, false) => fn_cnt += 1,
            (false, false) => {}
        }
    }
    let f1 = (2 * tp) as f64 / (2 * tp + fp + fn_cnt).max(1) as f64;
    println!(
        "logistic(fit_map_reference): setup={t_setup:.1} ms, run={t_run:.1} ms, total={:.1} ms, events={}, refl={}, thin_rej={}, viol={}, F1={f1:.4}",
        t_setup + t_run,
        res.n_events,
        res.n_reflections,
        res.n_thin_rejects,
        res.n_bound_violations
    );
}

const RELEASE: bool = !cfg!(debug_assertions);

#[cfg(feature = "cascade-pde")]
#[test]
fn cascade_pde_stiff_nonsymmetric_and_ill_conditioned() {
    // 1. expm inverse and semigroup identities on stiff non-symmetric matrices across d = 1, 2, 16, 32.
    let dims: &[usize] = if RELEASE {
        &[1, 2, 16, 32]
    } else {
        &[1, 2, 16]
    };
    for &d in dims {
        let a = Mat::from_fn(d, d, |i, j| {
            if i == j {
                -(0.05 + 8.0 * (i as f64) / (d.max(2) as f64))
            } else if i + 1 == j {
                2.5
            } else if j + 1 == i {
                -2.5
            } else {
                0.05 * ((i as f64 - j as f64).sin()) / (d as f64)
            }
        });
        let neg_a = Mat::from_fn(d, d, |i, j| -a[(i, j)]);
        let half_a = Mat::from_fn(d, d, |i, j| 0.5 * a[(i, j)]);
        let ea = expm(&a);
        let ena = expm(&neg_a);
        let eha = expm(&half_a);

        // Verify expm(0.5 A)^2 == expm(A) to < 1e-11 relative.
        let mut max_err_semi = 0.0_f64;
        let mut max_norm = 1.0_f64;
        for i in 0..d {
            for j in 0..d {
                let mut prod = 0.0;
                for k in 0..d {
                    prod += eha[(i, k)] * eha[(k, j)];
                }
                max_err_semi = max_err_semi.max((prod - ea[(i, j)]).abs());
                max_norm = max_norm.max(ea[(i, j)].abs());
            }
        }
        assert!(
            max_err_semi <= 1e-11 * max_norm,
            "d={d}: expm semigroup error {max_err_semi:e} (norm {max_norm:e})"
        );

        // Verify expm(A) * expm(-A) == I (scaled by condition number of expm).
        let mut max_inv_err = 0.0_f64;
        let mut norm_ena = 1.0_f64;
        for i in 0..d {
            for j in 0..d {
                norm_ena = norm_ena.max(ena[(i, j)].abs());
                let mut prod = 0.0;
                for k in 0..d {
                    prod += ea[(i, k)] * ena[(k, j)];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                max_inv_err = max_inv_err.max((prod - want).abs());
            }
        }
        assert!(
            max_inv_err <= 1e-10 * norm_ena,
            "d={d}: expm(A)*expm(-A) - I error {max_inv_err:e} (norm_ena={norm_ena:e})"
        );
    }

    // 2. Fokker-Planck with stiff non-symmetric A and ill-conditioned Sigma (cond = 1e5).
    for &d in &[1_usize, 2, 16] {
        let mut a = vec![0.0; d * d];
        let mut sigma = vec![0.0; d * d];
        let mu = vec![0.0; d];
        for i in 0..d {
            a[i * d + i] = 0.1 + 5.0 * (i as f64) / (d.max(2) as f64);
            if i + 1 < d {
                a[i * d + (i + 1)] = 1.5;
                a[(i + 1) * d + i] = -1.5;
            }
            sigma[i * d + i] = 10.0_f64.powf(-5.0 * (i as f64) / (d.max(2) as f64));
        }
        let spec = CascadePdeSpec {
            kind: PdeKind::FokkerPlanck,
            dim: d,
            domain_lo: vec![-2.0; d],
            domain_hi: vec![2.0; d],
            t_horizon: 0.5,
            boundary_time: 0.0,
            params: PdeParams {
                a: a.clone(),
                sigma: sigma.clone(),
                mu: mu.clone(),
                ..Default::default()
            },
            seed: 7,
            n_qmc: 128,
        };
        let mut solver = CascadePdeSolver::fit(spec, |x: &[f64]| {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        })
        .expect("fit stiff FP");
        // Verify t = 0 reproduces initial log-density to < 1e-11 and t = 0.5 is finite.
        let x0: Vec<f64> = (0..d).map(|i| 0.1 * ((i as f64) - 0.5)).collect();
        let want0 = -0.5 * x0.iter().map(|v| v * v).sum::<f64>();
        let got0 = solver.evaluate(&x0, 0.0);
        assert!(
            (got0 - want0).abs() < 1e-11,
            "d={d} t=0 mismatch: got {got0} vs {want0}"
        );
        let got_t = solver.evaluate(&x0, 0.5);
        assert!(got_t.is_finite(), "d={d} t=0.5 non-finite: {got_t}");
    }

    // 3. Black-Scholes fit_linear_parabolic (QmcControlVariate) at d = 16 matches closed form.
    let d_bs = 16_usize;
    let mut cov = vec![0.0; d_bs * d_bs];
    for i in 0..d_bs {
        cov[i * d_bs + i] = 0.25;
        if i + 1 < d_bs {
            cov[i * d_bs + (i + 1)] = 0.04;
            cov[(i + 1) * d_bs + i] = 0.04;
        }
    }
    let drift: Vec<f64> = (0..d_bs).map(|i| 0.05 - 0.005 * (i as f64)).collect();
    let r_rate = 0.03;
    let spec_bs = CascadePdeSpec {
        kind: PdeKind::BlackScholes,
        dim: d_bs,
        domain_lo: vec![-1.5; d_bs],
        domain_hi: vec![1.5; d_bs],
        t_horizon: 1.0,
        boundary_time: 1.0,
        params: PdeParams {
            r: r_rate,
            drift: drift.clone(),
            cov: cov.clone(),
            ..Default::default()
        },
        seed: 19,
        n_qmc: if RELEASE { 512 } else { 128 },
    };
    let (a0, b1) = (0.3, 0.4);
    let mut bs_solver = CascadePdeSolver::fit(spec_bs, move |x: &[f64]| {
        (a0 * x[0]).exp() * (b1 * x[1]).cos()
    })
    .expect("fit BS d=16");
    let x_eval = vec![0.2; d_bs];
    let t_eval = 0.4;
    let tau = 1.0 - t_eval;
    let got_bs = bs_solver.evaluate(&x_eval, t_eval);
    let m0 = x_eval[0] + tau * drift[0];
    let m1 = x_eval[1] + tau * drift[1];
    let s00 = tau * cov[0];
    let s01 = tau * cov[1];
    let s11 = tau * cov[d_bs + 1];
    let want_bs = (-r_rate * tau).exp()
        * (a0 * m0 + 0.5 * a0 * a0 * s00 - 0.5 * b1 * b1 * s11).exp()
        * (b1 * m1 + a0 * b1 * s01).cos();
    assert!(
        (got_bs - want_bs).abs() < 3e-3 * want_bs.abs().max(0.1),
        "BS d=16 got {got_bs} vs want {want_bs}"
    );
}

#[test]
fn sparse_logistic_hessian_cv_bad_conditions_and_far_from_xref() {
    let mut rng = Substream::new(2026_1601, PhaseDomain::Pilot, 0, 0);

    // 1. Far-from-x_ref stress test (||x - x_ref|| = 15..50) + multi-sparse-per-row + extreme features.
    let d = 18_usize;
    let n_dense = 4_usize;
    let n_sparse = d - n_dense;
    let n_obs = 180_usize;
    let mut rows = Vec::with_capacity(n_obs);
    let mut labels = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let mut row = Vec::new();
        for c in 0..n_dense {
            // Mix extreme feature magnitudes up to ~15.
            let scale = if i % 19 == 0 { 6.0 } else { 0.8 };
            row.push((c, rng.normal_f64() * scale));
        }
        // Multiple sparse columns per row (2 or 3 sparse entries per row!)
        let s1 = n_dense + (i % n_sparse);
        let s2 = n_dense + ((i * 7 + 3) % n_sparse);
        row.push((s1, if i % 2 == 0 { 2.5 } else { -2.5 }));
        if s2 != s1 {
            row.push((s2, 1.5));
        }
        if i % 5 == 0 {
            let s3 = n_dense + ((i * 11 + 5) % n_sparse);
            if s3 != s1 && s3 != s2 {
                row.push((s3, -3.0));
            }
        }
        let y = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
        rows.push(row);
        labels.push(y);
    }

    for &precond in &[true, false] {
        let oracle = SparseLogisticSubsampleOracle::new(d, &rows, &labels, 2.0, 0.05)
            .with_subsample_threshold(40)
            .with_preconditioning(precond);

        // Shift init_x far from x_ref = 0 with ||x - x_ref|| = 15 and 50.
        for &radius in &[15.0_f64, 50.0_f64] {
            let coord_val = radius / (d as f64).sqrt();
            let init_x: Vec<f64> = (0..d)
                .map(|j| if j % 2 == 0 { coord_val } else { -coord_val })
                .collect();
            let cfg = StickyZigZagConfig {
                total_time: if RELEASE { 15.0 } else { 3.0 },
                burnin_time: 0.5,
                max_events: 500_000,
                seed: 7001,
                chain_id: 0,
                n_snapshots: 0,
                init_x: Some(init_x),
                init_sign: None,
            };
            let res = run_sticky_zigzag(&oracle, &cfg);
            assert_eq!(
                res.n_bound_violations, 0,
                "precond={precond}, radius={radius}: expected 0 bound violations, got {} (events={})",
                res.n_bound_violations, res.n_events
            );
            assert!(res.posterior_mean.iter().all(|v| v.is_finite()));
        }
    }

    // 2. Posterior accuracy & 0 bound violations on mixed dense + sparse categorical problem
    //    under BOTH `fit_map_reference` (sparse x_ref) and dense unpenalized `x_ref`.
    let d2 = 36_usize;
    let n_cont2 = 4_usize;
    let n_cat2 = d2 - n_cont2;
    let n_obs2 = if RELEASE { 1600 } else { 640 };
    let mut beta_true = vec![0.0_f64; d2];
    beta_true[0] = 1.8;
    beta_true[1] = -1.7;
    beta_true[n_cont2] = 2.4;
    beta_true[n_cont2 + 1] = -2.3;

    let mut rows2 = Vec::with_capacity(n_obs2);
    let mut labels2 = Vec::with_capacity(n_obs2);
    for i in 0..n_obs2 {
        let mut row = Vec::with_capacity(n_cont2 + 1);
        let mut eta = 0.0;
        for c in 0..n_cont2 {
            let x_ic = rng.normal_f64() * 0.7;
            row.push((c, x_ic));
            eta += x_ic * beta_true[c];
        }
        let cat = n_cont2 + (i % n_cat2);
        row.push((cat, 1.0));
        eta += beta_true[cat];
        let p = 1.0 / (1.0 + (-eta).exp());
        rows2.push(row);
        labels2.push(if rng.uniform_f64() < p { 1.0 } else { 0.0 });
    }

    let mut oracle_map = SparseLogisticSubsampleOracle::new(d2, &rows2, &labels2, 2.0, 0.02);
    oracle_map.fit_map_reference(15);
    let dense_xref: Vec<f64> = (0..d2)
        .map(|j| {
            if beta_true[j] == 0.0 {
                0.15
            } else {
                beta_true[j] * 0.8
            }
        })
        .collect();
    let oracle_dense_ref = SparseLogisticSubsampleOracle::new(d2, &rows2, &labels2, 2.0, 0.02)
        .with_reference_point(dense_xref);

    let cfg2 = StickyZigZagConfig {
        total_time: if RELEASE { 120.0 } else { 60.0 },
        burnin_time: if RELEASE { 30.0 } else { 15.0 },
        max_events: 2_000_000,
        seed: 8888,
        chain_id: 0,
        n_snapshots: 0,
        init_x: None,
        init_sign: None,
    };
    let res_map = run_sticky_zigzag(&oracle_map, &cfg2);
    let res_dense = run_sticky_zigzag(&oracle_dense_ref, &cfg2);

    assert_eq!(res_map.n_bound_violations, 0);
    assert_eq!(res_dense.n_bound_violations, 0);

    for (label, res) in [("fit_map_ref", &res_map), ("dense_ref", &res_dense)] {
        assert!(
            res.inclusion_probs[0] > 0.90 && res.posterior_mean[0] > 0.8,
            "{label} col 0: p={:.3} mean={:.3}",
            res.inclusion_probs[0],
            res.posterior_mean[0]
        );
        assert!(
            res.inclusion_probs[1] > 0.90 && res.posterior_mean[1] < -0.8,
            "{label} col 1: p={:.3} mean={:.3}",
            res.inclusion_probs[1],
            res.posterior_mean[1]
        );
        assert!(
            res.inclusion_probs[n_cont2] > 0.70 && res.posterior_mean[n_cont2] > 0.8,
            "{label} sparse signal +: p={:.3} mean={:.3}",
            res.inclusion_probs[n_cont2],
            res.posterior_mean[n_cont2]
        );
        assert!(
            res.inclusion_probs[n_cont2 + 1] > 0.70 && res.posterior_mean[n_cont2 + 1] < -0.8,
            "{label} sparse signal -: p={:.3} mean={:.3}",
            res.inclusion_probs[n_cont2 + 1],
            res.posterior_mean[n_cont2 + 1]
        );
    }

    // Both x_ref choices must target the exact same posterior (mean agreement on dense coords
    // and low average null inclusion across sparse null coords).
    for j in 0..n_cont2 {
        assert!(
            (res_map.posterior_mean[j] - res_dense.posterior_mean[j]).abs() < 0.35,
            "dense posterior mean mismatch at col {j}: map={:.3} vs dense={:.3}",
            res_map.posterior_mean[j],
            res_dense.posterior_mean[j]
        );
    }
    for (label, res) in [("fit_map_ref", &res_map), ("dense_ref", &res_dense)] {
        let null_inc: f64 = (0..d2)
            .filter(|&j| beta_true[j] == 0.0)
            .map(|j| res.inclusion_probs[j])
            .sum::<f64>()
            / ((d2 - 4) as f64);
        assert!(
            null_inc < 0.25,
            "{label} average null inclusion prob {null_inc:.3} should stay low"
        );
    }
}
