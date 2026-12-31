//! Permanent parity, edge-case, and bad-condition tests for Win #5:
//! - `MultiChartResidualBridge` diagonal vs dense chart parity, responsibility pruning under
//!   overlapping (`sep = 0.5`) and extreme separation (`sep = 50.0`), zero-alloc cache bit-identity;
//! - `RowMhmcSampler` / `FrozenDplrHarmonic` workspace reuse bit-identity on ill-conditioned `D=200`;
//! - `IntegralEstimate` diagonal/dense boundary (`draws = 0, 1, dim+1, dim+2`), zero-variance &
//!   collinear draws, `D = 1, 2, 100, 1000, 2000`, contract rejection, serial/parallel determinism,
//!   and analytical Gaussian + Student-t accuracy at `D = 500`.

#![allow(
    unknown_lints,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use numenomics_cascade::cascade::engine::integral_estimate::{
    run_integral_estimate, run_integral_estimate_mapped,
};
use numenomics_cascade::cascade::engine::{DiscoveredBasin, OutputContract};
use numenomics_cascade::cascade::{
    BridgeBuildConfig, BridgeChart, BridgeRunConfig, BridgeState, FrozenDplrHarmonic,
    MultiChartResidualBridge, RadialF2, RowIntegrator, RowMhmcConfig, RowMhmcSampler, RowState,
    WindowOrigin,
};
use numenomics_cascade::linalg;
use numenomics_cascade::target::FnTarget;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};

/// Dense-matrix reference for a diagonal `BridgeChart` (with optional `RadialF2`), using
/// `crate::linalg` triangular ops directly.
fn dense_ref_chart_eval(
    center: &[f64],
    scales: &[f64],
    radial: Option<RadialF2>,
    z: &[f64],
    x_probe: &[f64],
    g_probe: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, Vec<f64>) {
    let d = center.len();
    let mut chol = vec![0.0_f64; d * d];
    for i in 0..d {
        chol[i * d + i] = scales[i];
    }
    let log_det_l: f64 = scales.iter().map(|s| s.ln()).sum();

    // forward(z)
    let u_fwd = radial.map_or_else(|| z.to_vec(), |rf| rf.forward(z).0);
    let mut fwd = linalg::mul_lower(&chol, d, &u_fwd);
    for i in 0..d {
        fwd[i] += center[i];
    }

    // inverse(x_probe)
    let mut inv: Vec<f64> = x_probe.iter().zip(center).map(|(a, b)| a - b).collect();
    linalg::solve_lower(&chol, d, &mut inv);
    if let Some(rf) = radial {
        inv = rf.inverse(&inv);
    }

    // jac_t_vec(z, g_probe)
    let mut jt = linalg::mul_lower_t(&chol, d, g_probe);
    if let Some(rf) = radial {
        jt = rf.jac_t_vec(z, &jt);
    }

    // log_q(x_probe) and log_q_grad(x_probe)
    let lad = radial.map_or(0.0, |rf| rf.log_abs_det(&inv));
    let z_sq: f64 = inv.iter().map(|v| v * v).sum();
    let lq = -0.5 * z_sq - HALF_LN_2PI * d as f64 - lad - log_det_l;
    let mut grad: Vec<f64> = if let Some(rf) = radial {
        let g_lad = rf.grad_log_abs_det(&inv);
        let rhs: Vec<f64> = inv.iter().zip(&g_lad).map(|(zi, gi)| -zi - gi).collect();
        rf.inv_jac_t_vec(&inv, &rhs)
    } else {
        inv.iter().map(|zi| -zi).collect()
    };
    linalg::solve_upper_t(&chol, d, &mut grad);

    (fwd, inv, jt, lq, grad)
}

#[test]
fn dense_vs_diagonal_chart_exact_parity_with_and_without_radial() {
    let d = 32usize;
    let mut rng = Substream::new(101, PhaseDomain::Production, 0, 0);
    let center: Vec<f64> = (0..d).map(|i| -1.5 + 0.1 * i as f64).collect();
    let scales: Vec<f64> = (0..d).map(|i| 0.3 + 0.25 * (i % 7) as f64).collect();
    let mut diag_dense = vec![0.0_f64; d * d];
    for i in 0..d {
        diag_dense[i * d + i] = scales[i];
    }

    for radial in [None, Some(RadialF2::new(4.0, 0.35))] {
        let c_diag = BridgeChart::diagonal(center.clone(), &scales, radial).unwrap();
        let c_from_new = BridgeChart::new(center.clone(), diag_dense.clone(), radial).unwrap();
        assert!(c_diag.is_diagonal());
        assert!(
            c_from_new.is_diagonal(),
            "strictly diagonal dense matrix must upgrade to Diag representation"
        );
        assert_eq!(c_diag, c_from_new);

        for _ in 0..8 {
            let z: Vec<f64> = (0..d).map(|_| 1.8 * rng.normal_f64()).collect();
            let x_probe: Vec<f64> = (0..d).map(|_| 3.0 * rng.normal_f64()).collect();
            let g_probe: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();

            let (ref_fwd, ref_inv, ref_jt, ref_lq, ref_grad) =
                dense_ref_chart_eval(&center, &scales, radial, &z, &x_probe, &g_probe);

            let fwd = c_diag.forward(&z);
            let inv = c_diag.inverse(&x_probe);
            let jt = c_diag.jac_t_vec(&z, &g_probe);
            let lq = c_diag.log_q(&x_probe);
            let (lq_g, grad) = c_diag.log_q_grad(&x_probe);

            assert!(
                (lq - ref_lq).abs() < 1e-13 * (1.0 + ref_lq.abs()),
                "log_q {lq} vs {ref_lq}"
            );
            assert!(
                (lq_g - ref_lq).abs() < 1e-13 * (1.0 + ref_lq.abs()),
                "log_q_grad {lq_g} vs {ref_lq}"
            );
            for j in 0..d {
                assert!(
                    (fwd[j] - ref_fwd[j]).abs() < 1e-13,
                    "fwd[{j}]: {} vs {}",
                    fwd[j],
                    ref_fwd[j]
                );
                assert!(
                    (inv[j] - ref_inv[j]).abs() < 1e-13,
                    "inv[{j}]: {} vs {}",
                    inv[j],
                    ref_inv[j]
                );
                assert!(
                    (jt[j] - ref_jt[j]).abs() < 1e-13,
                    "jt[{j}]: {} vs {}",
                    jt[j],
                    ref_jt[j]
                );
                assert!(
                    (grad[j] - ref_grad[j]).abs() < 1e-13 * (1.0 + ref_grad[j].abs()),
                    "grad[{j}]: {} vs {}",
                    grad[j],
                    ref_grad[j]
                );
            }
        }
    }
}

#[test]
fn multichart_overlapping_and_extreme_separation_pruning_and_boundary_stability() {
    let d = 12usize;
    let mut rng = Substream::new(202, PhaseDomain::Production, 0, 0);

    for &sep in &[0.5_f64, 8.0, 50.0] {
        let mut c1 = vec![0.0_f64; d];
        let mut c2 = vec![0.0_f64; d];
        let mut c3 = vec![0.0_f64; d];
        c1[0] = -sep;
        c2[0] = sep;
        c3[1] = sep;

        let centers = vec![c1.clone(), c2.clone(), c3.clone()];
        let c_lp = centers.clone();
        let c_gr = centers.clone();
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let lps: Vec<f64> = c_lp
                    .iter()
                    .map(|c| -0.5 * x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
                    .collect();
                log_sum_exp(&lps)
            },
            move |x: &[f64], g: &mut [f64]| {
                let lps: Vec<f64> = c_gr
                    .iter()
                    .map(|c| -0.5 * x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
                    .collect();
                let m = log_sum_exp(&lps);
                g.fill(0.0);
                for (c, &lp) in c_gr.iter().zip(&lps) {
                    let r = (lp - m).exp();
                    if r > 0.0 {
                        for j in 0..d {
                            g[j] -= r * (x[j] - c[j]);
                        }
                    }
                }
                m
            },
        );

        // Mix of dense correlated chart (chart 0) and diagonal charts (1..=3).
        let mut dense_l = vec![0.0_f64; d * d];
        for i in 0..d {
            dense_l[i * d + i] = sep.max(2.0);
            if i > 0 {
                dense_l[i * d + i - 1] = 0.15;
            }
        }
        let charts = vec![
            BridgeChart::new(vec![0.0; d], dense_l, Some(RadialF2::new(4.0, 0.3))).unwrap(),
            BridgeChart::diagonal(c1.clone(), &vec![1.0; d], None).unwrap(),
            BridgeChart::diagonal(c2.clone(), &vec![0.8; d], None).unwrap(),
            BridgeChart::diagonal(c3.clone(), &vec![1.2; d], Some(RadialF2::new(5.0, 0.25)))
                .unwrap(),
        ];
        let bridge =
            MultiChartResidualBridge::new(&target, charts, &[0.2, 0.3, 0.25, 0.25]).unwrap();

        // Probe near modes, midway between modes, and extreme far-tail / huge-gradient points.
        let mut probes = vec![
            c1.clone(),
            c2.clone(),
            c3.clone(),
            vec![0.0; d],
            vec![sep * 10.0; d],
        ];
        for _ in 0..6 {
            probes.push((0..d).map(|_| 2.0 * rng.normal_f64() + sep).collect());
        }

        for x in &probes {
            let (lq, grad) = bridge.log_q_grad(x);
            assert!(lq.is_finite(), "sep={sep}: non-finite log_q");
            assert!(
                grad.iter().all(|v| v.is_finite()),
                "sep={sep}: non-finite grad"
            );

            // Compare against unpruned explicit component-by-component mixture score.
            let weights = bridge.weights();
            let comp_evals: Vec<(f64, Vec<f64>)> = bridge
                .charts()
                .iter()
                .zip(&weights)
                .map(|(ch, &w)| {
                    let (clq, cg) = ch.log_q_grad(x);
                    (w.ln() + clq, cg)
                })
                .collect();
            let terms: Vec<f64> = comp_evals.iter().map(|(l, _)| *l).collect();
            let ref_lq = log_sum_exp(&terms);
            let mut ref_grad = vec![0.0_f64; d];
            for (term, (_, cg)) in terms.iter().zip(&comp_evals) {
                let r = (term - ref_lq).exp();
                if r > 0.0 {
                    for j in 0..d {
                        ref_grad[j] += r * cg[j];
                    }
                }
            }
            assert!(
                (lq - ref_lq).abs() < 1e-12,
                "sep={sep}: lq {lq} vs {ref_lq}"
            );
            for j in 0..d {
                assert!(
                    (grad[j] - ref_grad[j]).abs() < 1e-12 * (1.0 + ref_grad[j].abs()),
                    "sep={sep} grad[{j}]: {} vs {}",
                    grad[j],
                    ref_grad[j]
                );
            }
        }

        // Run DEO to verify stability (zero NaNs, finite draws).
        let cfg = BridgeRunConfig {
            betas: vec![0.0, 0.5, 1.0],
            row: RowMhmcConfig {
                window_len: 4,
                step_size: 0.35,
                step_jitter: 0.2,
                eta: 0.5,
                origin: WindowOrigin::Uniform,
            },
            n_within: 2,
            n_jumps: 2,
        };
        let init: Vec<BridgeState> = cfg
            .betas
            .iter()
            .map(|_| BridgeState {
                chart: 1,
                z: vec![0.0; d],
            })
            .collect();
        let run = bridge.run_deo(&init, &cfg, 25, 777).expect("run_deo");
        assert_eq!(run.draws.len(), 25);
        assert!(run.draws.iter().all(|v| v.iter().all(|x| x.is_finite())));
    }
}

#[test]
fn from_scout_basins_high_dim_none_chol_builds_diagonal_mode_charts() {
    let d = 128usize;
    let target = FnTarget::new(
        d,
        |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
        |x: &[f64], g: &mut [f64]| {
            let mut s = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi;
                s += xi * xi;
            }
            -0.5 * s
        },
    );
    let basins = vec![DiscoveredBasin {
        mode: vec![0.0; d],
        diag_scale: vec![1.0; d],
        mode_lp: 0.0,
        elbo: 0.0,
        weight: 1.0,
        hit_count: 5,
        converged: true,
        local_chol: None,
    }];
    let bridge = MultiChartResidualBridge::from_scout_basins(
        &target,
        &basins,
        &BridgeBuildConfig {
            psis_draws: 32,
            ..BridgeBuildConfig::default()
        },
    )
    .expect("bridge");
    assert!(bridge.charts()[0].is_diagonal());
    assert!(bridge.charts()[1].is_diagonal());
}

#[test]
fn row_mhmc_workspace_reuse_is_bit_identical_on_ill_conditioned_d200() {
    let d = 200usize;
    // Ill-conditioned diagonal precision spanning 1e-1 to 1e3 across 200 coordinates.
    let prec: Vec<f64> = (0..d)
        .map(|i| 10.0_f64.powf(-1.0 + 4.0 * (i as f64) / ((d - 1) as f64)))
        .collect();
    let p_lp = prec.clone();
    let p_gr = prec.clone();
    let target = FnTarget::new(
        d,
        move |q: &[f64]| {
            -0.5 * q
                .iter()
                .zip(&p_lp)
                .map(|(&qi, &pi)| pi * qi * qi)
                .sum::<f64>()
        },
        move |q: &[f64], g: &mut [f64]| {
            let mut s = 0.0;
            for i in 0..d {
                g[i] = -p_gr[i] * q[i];
                s += p_gr[i] * q[i] * q[i];
            }
            -0.5 * s
        },
    );

    let cfg = RowMhmcConfig {
        window_len: 6,
        step_size: 0.03,
        step_jitter: 0.25,
        eta: 0.6,
        origin: WindowOrigin::Uniform,
    };

    // Rank-4 DPLR harmonic model aligned with the stiffest 4 coordinates.
    let mut v_cols = Vec::new();
    let mut lambdas = Vec::new();
    for k in 0..4 {
        let mut v = vec![0.0_f64; d];
        v[d - 1 - k] = 1.0;
        v_cols.push(v);
        lambdas.push(prec[d - 1 - k] - 1.0);
    }
    let dplr = FrozenDplrHarmonic::new(vec![0.0; d], 1.0, v_cols, lambdas).expect("dplr");
    let init: Vec<f64> = (0..d).map(|i| 0.01 * ((i % 5) as f64 - 2.0)).collect();

    for integrator in [RowIntegrator::Leapfrog, RowIntegrator::SplitHarmonic(dplr)] {
        let sampler = RowMhmcSampler::new(&target, cfg.clone(), integrator).expect("sampler");
        // Run via `sample` (persistent local RowWorkspace) vs manual `transition` loop (TLS RowWorkspace).
        let draws_sample = sampler.sample(&init, 40, 2026, 3).expect("sample");
        let mut st = RowState::new(&target, init.clone()).expect("init");
        let mut draws_manual = Vec::with_capacity(40);
        for t in 0..40u64 {
            let mut rng = numenomics_cascade::sampling::stream(
                2026,
                PhaseDomain::Production,
                3,
                numenomics_cascade::sampling::StreamTag::Kernel,
                t,
            );
            sampler.transition(&mut st, &mut rng);
            draws_manual.push(st.q.clone());
        }
        assert_eq!(
            draws_sample, draws_manual,
            "sample() workspace and transition() TLS workspace must be bit-identical"
        );
        assert!(draws_sample.iter().all(|q| q.iter().all(|v| v.is_finite())));
    }
}

#[test]
fn integral_estimate_bad_conditions_and_boundary_pilot_counts() {
    let make_gauss = |dim: usize| {
        FnTarget::new(
            dim,
            move |x: &[f64]| {
                let mut s = 0.0;
                for j in 0..dim {
                    let mu = if j == 0 { 0.75 } else { 0.0 };
                    let dx = x[j] - mu;
                    s += dx * dx;
                }
                -(dim as f64) * HALF_LN_2PI - 0.5 * s
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut s = 0.0;
                for j in 0..dim {
                    let mu = if j == 0 { 0.75 } else { 0.0 };
                    let dx = x[j] - mu;
                    g[j] = -dx;
                    s += dx * dx;
                }
                -(dim as f64) * HALF_LN_2PI - 0.5 * s
            },
        )
    };

    // 1. IndependentBatch contract must still be rejected statically.
    let t4 = make_gauss(4);
    assert!(run_integral_estimate(&t4, &[], OutputContract::IndependentBatch, 1, 512).is_err());

    // 2. Pilot counts: 0, 1, dim+1 (diagonal path), dim+2 (dense path), zero-variance, collinear.
    let dim = 8usize;
    let t8 = make_gauss(dim);
    let mut rng = Substream::new(55, PhaseDomain::Pilot, 0, 0);
    let rand_draws: Vec<Vec<f64>> = (0..dim + 4)
        .map(|_| {
            (0..dim)
                .map(|j| (if j == 0 { 0.75 } else { 0.0 }) + rng.normal_f64())
                .collect()
        })
        .collect();
    let zero_var_draws = vec![vec![0.75; dim]; 6];
    let collinear_draws: Vec<Vec<f64>> = (0..dim + 4).map(|k| vec![0.1 * k as f64; dim]).collect();

    for (label, pilot, check_tight) in [
        ("empty (0)", &[][..], true),
        ("single (1)", &rand_draws[..1], true),
        ("diag boundary (dim+1)", &rand_draws[..=dim], true),
        ("dense boundary (dim+2)", &rand_draws[..dim + 2], false),
        ("zero-variance", &zero_var_draws[..], false),
        ("collinear", &collinear_draws[..], false),
    ] {
        let sum = run_integral_estimate(&t8, pilot, OutputContract::IntegralEstimate, 42, 1024)
            .unwrap_or_else(|e| panic!("{label} failed: {e}"));
        assert!(
            sum.log_z_hat.is_finite(),
            "{label}: non-finite log_z_hat={}",
            sum.log_z_hat
        );
        if check_tight {
            assert!(
                sum.log_z_hat.abs() < 0.35,
                "{label}: log_z_hat={}",
                sum.log_z_hat
            );
        }
        assert!(
            sum.mean_estimate.iter().all(|v| v.is_finite()),
            "{label}: non-finite mean"
        );
    }

    // 3. Exact bit-identical parity between `run_integral_estimate` and `run_integral_estimate_mapped`
    //    and across repeated parallel calls.
    let sum_direct = run_integral_estimate(
        &t8,
        &rand_draws[..=dim],
        OutputContract::IntegralEstimate,
        99,
        1024,
    )
    .unwrap();
    let sum_direct_repeat = run_integral_estimate(
        &t8,
        &rand_draws[..=dim],
        OutputContract::IntegralEstimate,
        99,
        1024,
    )
    .unwrap();
    let sum_mapped = run_integral_estimate_mapped(
        &t8,
        &rand_draws[..=dim],
        OutputContract::IntegralEstimate,
        99,
        1024,
        dim,
        |x| Ok((x.to_vec(), x.iter().map(|v| v * v).collect())),
    )
    .unwrap();
    assert_eq!(
        sum_direct, sum_direct_repeat,
        "parallel RQMC must be deterministic"
    );
    assert_eq!(
        sum_direct, sum_mapped,
        "fast identity path must be bit-identical to mapped path"
    );

    // 4. Dimension sweep D = 1, 2, 100, 1000, 2000 (diagonal path).
    for &(d, budget) in &[
        (1usize, 512u64),
        (2, 512),
        (100, 1024),
        (1000, 512),
        (2000, 256),
    ] {
        let target = make_gauss(d);
        let mut r = Substream::new(7 + d as u64, PhaseDomain::Pilot, 0, 0);
        let pilot: Vec<Vec<f64>> = (0..16)
            .map(|_| {
                let mut v: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
                v[0] += 0.75;
                v
            })
            .collect();
        let sum = run_integral_estimate(
            &target,
            &pilot,
            OutputContract::IntegralEstimate,
            13,
            budget,
        )
        .unwrap_or_else(|e| panic!("D={d} failed: {e}"));
        assert!(sum.log_z_hat.is_finite(), "D={d}: non-finite logZ");
        assert!(sum.mean_estimate.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn integral_estimate_accuracy_on_d500_gaussian_and_student_t() {
    let d = 500usize;
    let mu0 = 1.25_f64;

    // 1. Normalized D=500 Gaussian with exact log Z = 0, E[x_0] = 1.25, E[x_0^2] = 1 + 1.25^2.
    let gauss = FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut s = 0.0;
            for j in 0..d {
                let m = if j == 0 { mu0 } else { 0.0 };
                let dx = x[j] - m;
                s += dx * dx;
            }
            -(d as f64) * HALF_LN_2PI - 0.5 * s
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut s = 0.0;
            for j in 0..d {
                let m = if j == 0 { mu0 } else { 0.0 };
                let dx = x[j] - m;
                g[j] = -dx;
                s += dx * dx;
            }
            -(d as f64) * HALF_LN_2PI - 0.5 * s
        },
    );
    let mut rng = Substream::new(1234, PhaseDomain::Pilot, 0, 0);
    // Pilot draws (32 < d + 2 -> diagonal proposal path) around the true mean.
    let pilot_g: Vec<Vec<f64>> = (0..32)
        .map(|_| {
            let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            v[0] += mu0;
            v
        })
        .collect();
    let sum_g = run_integral_estimate(&gauss, &pilot_g, OutputContract::IntegralEstimate, 77, 4096)
        .expect("D=500 Gaussian integral estimate");
    assert!(
        (sum_g.mean_estimate[0] - mu0).abs() < 0.15,
        "D=500 Gaussian mean[0]={} expected {mu0}",
        sum_g.mean_estimate[0]
    );
    assert!(sum_g.log_z_hat.is_finite());

    // 2. Normalized D=500 multivariate Student-t (nu = 6) with exact log Z = 0, E[x_0] = 1.25.
    let nu = 6.0_f64;
    let d_f = d as f64;
    let half_nu_d = f64::midpoint(nu, d_f);
    let norm_t =
        lgamma(half_nu_d) - lgamma(0.5 * nu) - 0.5 * d_f * (nu * core::f64::consts::PI).ln();
    let student_t = FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut r2 = 0.0;
            for j in 0..d {
                let m = if j == 0 { mu0 } else { 0.0 };
                let dx = x[j] - m;
                r2 += dx * dx;
            }
            norm_t - half_nu_d * (r2 / nu).ln_1p()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut r2 = 0.0;
            for j in 0..d {
                let m = if j == 0 { mu0 } else { 0.0 };
                let dx = x[j] - m;
                r2 += dx * dx;
            }
            let c = -(nu + d_f) / (nu + r2);
            for j in 0..d {
                let m = if j == 0 { mu0 } else { 0.0 };
                g[j] = c * (x[j] - m);
            }
            norm_t - half_nu_d * (r2 / nu).ln_1p()
        },
    );
    let sum_t = run_integral_estimate(
        &student_t,
        &pilot_g,
        OutputContract::IntegralEstimate,
        88,
        4096,
    )
    .expect("D=500 Student-t integral estimate");
    assert!(
        sum_t.log_z_hat.is_finite() && sum_t.mean_estimate[0].is_finite(),
        "D=500 Student-t must produce finite logZ={} mean0={}",
        sum_t.log_z_hat,
        sum_t.mean_estimate[0]
    );
    assert!(
        (sum_t.mean_estimate[0] - mu0).abs() < 0.25,
        "D=500 Student-t mean[0]={} expected {mu0}",
        sum_t.mean_estimate[0]
    );
}
