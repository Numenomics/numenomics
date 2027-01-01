//! Suite 3 — `FrozenDplrHarmonic` exactness and reversibility, the antithetic window kernel,
//! and `ROW-MHMC` stationarity on a 2D Neal funnel (uniform origin passes; the fixed-origin
//! `j = 0` rule is caught).

#![allow(
    unknown_lints,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_for_each,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use numenomics_cascade::cascade::{
    AntitheticWindowKernel, FrozenDplrHarmonic, RowIntegrator, RowMhmcConfig, RowMhmcSampler,
    RowState, WindowOrigin,
};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::normal_cdf;

fn rng(seed: u64) -> Substream {
    Substream::new(seed, PhaseDomain::Production, 0, 0)
}

/// A `d = 6`, `k = 2` DPLR model with a nonzero center.
fn model() -> FrozenDplrHarmonic {
    let d = 6;
    let mut v1 = vec![1.0, 2.0, -1.0, 0.5, 0.0, 1.0];
    let n1 = v1.iter().map(|x| x * x).sum::<f64>().sqrt();
    v1.iter_mut().for_each(|x| *x /= n1);
    let mut v2 = vec![0.0, 1.0, 1.0, -2.0, 1.0, 0.3];
    let p: f64 = v2.iter().zip(&v1).map(|(a, b)| a * b).sum();
    for i in 0..d {
        v2[i] -= p * v1[i];
    }
    let n2 = v2.iter().map(|x| x * x).sum::<f64>().sqrt();
    v2.iter_mut().for_each(|x| *x /= n2);
    FrozenDplrHarmonic::new(
        vec![1.5, -2.0, 0.7, 3.0, -0.4, 1.1],
        0.8,
        vec![v1, v2],
        vec![6.2, -0.5],
    )
    .expect("valid model")
}

#[test]
fn split_harmonic_is_exact_on_nonzero_mean_gaussian() {
    let m = model();
    let d = m.dim();
    let mc = m.clone();
    let mg = m.clone();
    let target = FnTarget::new(
        d,
        move |z: &[f64]| -mc.quadratic_potential(z) + 4.2,
        move |z: &[f64], g: &mut [f64]| {
            let dz: Vec<f64> = z.iter().zip(mg.center()).map(|(a, b)| a - b).collect();
            let az = mg.apply_a(&dz);
            for i in 0..z.len() {
                g[i] = -az[i];
            }
            -mg.quadratic_potential(z) + 4.2
        },
    );
    let mut r = rng(3);
    for h in [1e-3, 0.37, 1.9, 7.5, 123.4] {
        for _ in 0..5 {
            let mut z: Vec<f64> = m.center().iter().map(|c| c + r.normal_f64()).collect();
            let mut p: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
            let mut g = vec![0.0; d];
            let lp0 = target.log_density_grad(&z, &mut g);
            let h0 = -lp0 + 0.5 * p.iter().map(|v| v * v).sum::<f64>();
            let mut lp = lp0;
            for _ in 0..10 {
                lp = m.split_harmonic_step(&target, &mut z, &mut p, &mut g, h);
            }
            let h1 = -lp + 0.5 * p.iter().map(|v| v * v).sum::<f64>();
            assert!(
                (h1 - h0).abs() < 1e-13,
                "|dH| = {} at h = {h}",
                (h1 - h0).abs()
            );
        }
    }
}

#[test]
fn split_harmonic_step_is_reversible() {
    let m = model();
    let d = m.dim();
    // Non-Gaussian target: the residual force is live.
    let target = FnTarget::new(
        d,
        |z: &[f64]| {
            -0.5 * z.iter().map(|v| v * v).sum::<f64>()
                - 0.05 * z.iter().map(|v| v.powi(4)).sum::<f64>()
        },
        |z: &[f64], g: &mut [f64]| {
            for i in 0..z.len() {
                g[i] = -z[i] - 0.2 * z[i].powi(3);
            }
            -0.5 * z.iter().map(|v| v * v).sum::<f64>()
                - 0.05 * z.iter().map(|v| v.powi(4)).sum::<f64>()
        },
    );
    let mut r = rng(8);
    for h in [0.05, 0.4, 1.3] {
        let z0: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
        let p0: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
        let (mut z, mut p) = (z0.clone(), p0.clone());
        let mut g = vec![0.0; d];
        target.log_density_grad(&z, &mut g);
        m.split_harmonic_step(&target, &mut z, &mut p, &mut g, h);
        p.iter_mut().for_each(|v| *v = -*v);
        m.split_harmonic_step(&target, &mut z, &mut p, &mut g, h);
        p.iter_mut().for_each(|v| *v = -*v);
        for i in 0..d {
            assert!(
                (z[i] - z0[i]).abs() < 1e-13,
                "z[{i}] reversibility at h = {h}"
            );
            assert!(
                (p[i] - p0[i]).abs() < 1e-13,
                "p[{i}] reversibility at h = {h}"
            );
        }
    }
}

#[test]
fn antithetic_kernel_is_stochastic_reversible_and_nonnegative() {
    let mut r = rng(21);
    let kernel = AntitheticWindowKernel::new(0.9).expect("eta");
    for _ in 0..20 {
        let l = 7;
        let positions: Vec<Vec<f64>> = (0..l)
            .map(|_| (0..3).map(|_| 2.0 * r.normal_f64()).collect())
            .collect();
        let energies: Vec<f64> = (0..l).map(|_| 3.0 * r.normal_f64()).collect();
        let w = AntitheticWindowKernel::boltzmann_weights(&energies);
        let u = AntitheticWindowKernel::features(&positions, &w);
        let mut mean = [0.0; 3];
        for (uj, wj) in u.iter().zip(&w) {
            assert!(uj.iter().map(|x| x * x).sum::<f64>() <= 1.0 + 1e-12);
            for k in 0..3 {
                mean[k] += wj * uj[k];
            }
        }
        assert!(mean.iter().all(|m| m.abs() < 1e-12));
        let rows: Vec<Vec<f64>> = (0..l).map(|i| kernel.row(&w, &u, i)).collect();
        for i in 0..l {
            assert!((rows[i].iter().sum::<f64>() - 1.0).abs() < 1e-12);
            for j in 0..l {
                assert!(rows[i][j] >= 0.0);
                assert!((w[i] * rows[i][j] - w[j] * rows[j][i]).abs() < 1e-14);
            }
        }
    }
    assert!(AntitheticWindowKernel::new(1.0).is_err());
}

/// 2D Neal funnel: `v ~ N(0, 3^2)`, `x | v ~ N(0, e^v)`.
fn funnel() -> impl Target {
    FnTarget::new(
        2,
        |q: &[f64]| -q[0] * q[0] / 18.0 - 0.5 * q[0] - 0.5 * q[1] * q[1] * (-q[0]).exp(),
        |q: &[f64], g: &mut [f64]| {
            let e = (-q[0]).exp();
            g[0] = -q[0] / 9.0 - 0.5 + 0.5 * q[1] * q[1] * e;
            g[1] = -q[1] * e;
            -q[0] * q[0] / 18.0 - 0.5 * q[0] - 0.5 * q[1] * q[1] * e
        },
    )
}

/// One-sample Kolmogorov–Smirnov p-value against a continuous CDF.
fn ks_pvalue(mut xs: Vec<f64>, cdf: impl Fn(f64) -> f64) -> f64 {
    xs.sort_by(f64::total_cmp);
    let n = xs.len() as f64;
    let mut dmax = 0.0_f64;
    for (i, &x) in xs.iter().enumerate() {
        let f = cdf(x);
        dmax = dmax.max((i as f64 + 1.0) / n - f).max(f - i as f64 / n);
    }
    let t = (n.sqrt() + 0.12 + 0.11 / n.sqrt()) * dmax;
    let mut p = 0.0;
    for k in 1..=100 {
        let k = f64::from(k);
        p += 2.0 * (-1.0_f64).powf(k - 1.0) * (-2.0 * k * k * t * t).exp();
    }
    p.clamp(0.0, 1.0)
}

/// Start `n` chains at exact funnel draws, run `t` transitions, KS-test the final `v`.
fn funnel_stationarity_pvalue(origin: WindowOrigin) -> f64 {
    let target = funnel();
    let cfg = RowMhmcConfig {
        window_len: 8,
        step_size: 0.5,
        step_jitter: 0.0,
        eta: 0.5,
        origin,
    };
    let sampler = RowMhmcSampler::new(&target, cfg, RowIntegrator::Leapfrog).expect("sampler");
    let (n, t) = (4000_usize, 20_usize);
    let mut finals = Vec::with_capacity(n);
    for c in 0..n {
        let mut r = Substream::new(77, PhaseDomain::Production, c as u32, 0);
        let v = 3.0 * r.normal_f64();
        let x = (0.5 * v).exp() * r.normal_f64();
        let mut st = RowState::new(&target, vec![v, x]).expect("finite");
        for _ in 0..t {
            sampler.transition(&mut st, &mut r);
        }
        finals.push(st.q[0]);
    }
    ks_pvalue(finals, |v| normal_cdf(v / 3.0))
}

#[test]
fn row_mhmc_funnel_ks_stationarity_detects_fixed_origin() {
    let p_uniform = funnel_stationarity_pvalue(WindowOrigin::Uniform);
    let p_fixed = funnel_stationarity_pvalue(WindowOrigin::FixedZero);
    assert!(
        p_uniform > 1e-3,
        "uniform-origin ROW-MHMC KS p = {p_uniform}"
    );
    assert!(
        p_fixed < 1e-6,
        "fixed-origin (j = 0) bug KS p = {p_fixed} was not detected"
    );
}

#[test]
fn row_mhmc_with_split_harmonic_on_gaussian_moves() {
    let m = model();
    let d = m.dim();
    let (mc, mg) = (m.clone(), m.clone());
    let target = FnTarget::new(
        d,
        move |z: &[f64]| -mc.quadratic_potential(z),
        move |z: &[f64], g: &mut [f64]| {
            let dz: Vec<f64> = z.iter().zip(mg.center()).map(|(a, b)| a - b).collect();
            let az = mg.apply_a(&dz);
            for i in 0..z.len() {
                g[i] = -az[i];
            }
            -mg.quadratic_potential(z)
        },
    );
    let sampler = RowMhmcSampler::new(
        &target,
        RowMhmcConfig {
            window_len: 4,
            step_size: 0.9,
            step_jitter: 0.2,
            eta: 0.6,
            origin: WindowOrigin::Uniform,
        },
        RowIntegrator::SplitHarmonic(m.clone()),
    )
    .expect("sampler");
    let draws = sampler.sample(m.center(), 4000, 5, 0).expect("draws");
    // Exact integrator: every window state has the same energy, so the chain never sticks and
    // the sample mean matches the center.
    for i in 0..d {
        let mean: f64 = draws.iter().map(|x| x[i]).sum::<f64>() / draws.len() as f64;
        assert!((mean - m.center()[i]).abs() < 0.15, "mean[{i}] = {mean}");
    }
}

/// Exact CDF of `chi^2_d(x)` for even `d = 2k`: `1 - exp(-x/2) * sum_{m=0}^{k-1} (x/2)^m / m!`.
fn chi2_even_cdf(d: usize, x: f64) -> f64 {
    assert!(d > 0 && d % 2 == 0);
    if x <= 0.0 {
        return 0.0;
    }
    let half = 0.5 * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for m in 1..(d / 2) {
        term *= half / (m as f64);
        sum += term;
    }
    (1.0 - (-half).exp() * sum).clamp(0.0, 1.0)
}

/// Concentric narrow-central-mode + broad-background Gaussian mixture:
/// `0.5 * N(0, sd1^2 I_d) + 0.5 * N(0, sd2^2 I_d)`.
fn broad_background_mixture(d: usize, sd1: f64, sd2: f64) -> impl Target {
    let c1 = (0.5_f64).ln() - 0.5 * (d as f64) * (2.0 * std::f64::consts::PI * sd1 * sd1).ln();
    let c2 = (0.5_f64).ln() - 0.5 * (d as f64) * (2.0 * std::f64::consts::PI * sd2 * sd2).ln();
    let inv_v1 = (sd1 * sd1).recip();
    let inv_v2 = (sd2 * sd2).recip();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let l1 = c1 - 0.5 * inv_v1 * r2;
            let l2 = c2 - 0.5 * inv_v2 * r2;
            let m = l1.max(l2);
            m + ((l1 - m).exp() + (l2 - m).exp()).ln()
        },
        move |x: &[f64], g: &mut [f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let l1 = c1 - 0.5 * inv_v1 * r2;
            let l2 = c2 - 0.5 * inv_v2 * r2;
            let m = l1.max(l2);
            let e1 = (l1 - m).exp();
            let e2 = (l2 - m).exp();
            let s = e1 + e2;
            let w1 = e1 / s;
            let w2 = e2 / s;
            let coeff = -(w1 * inv_v1 + w2 * inv_v2);
            for (gj, &xj) in g.iter_mut().zip(x) {
                *gj = coeff * xj;
            }
            m + s.ln()
        },
    )
}

#[test]
#[allow(clippy::too_many_lines)]
fn row_mhmc_broad_background_central_mode_exact_reference_d4_d6_d8() {
    use numenomics_cascade::cascade::engine::{CascadeConfig, CascadeKernel, run_cascade};

    // 1. Exact pi-invariance check of `RowMhmcSampler` (SplitHarmonic with the random-origin
    //    antithetic radial-scaling window) initialized at exact draws from
    //    `0.5 N(0, 0.2^2 I_d) + 0.5 N(0, 2.0^2 I_d)` for `d = 4, 6, 8`.
    let (sd1, sd2) = (0.2_f64, 2.0_f64);
    for d in [4_usize, 6, 8] {
        let target = broad_background_mixture(d, sd1, sd2);
        let r_cut = 3.0 * sd1 * (d as f64).sqrt();
        let true_frac_in = 0.5 * chi2_even_cdf(d, (r_cut / sd1).powi(2))
            + 0.5 * chi2_even_cdf(d, (r_cut / sd2).powi(2));
        let true_e_r2 = 0.5 * (d as f64) * (sd1 * sd1 + sd2 * sd2);

        let harm = FrozenDplrHarmonic::isotropic(vec![0.0; d], 1.0 / (sd2 * sd2)).expect("harm");
        let sampler = RowMhmcSampler::new(
            &target,
            RowMhmcConfig {
                window_len: 4,
                step_size: 1.0,
                step_jitter: 0.3,
                eta: 0.5,
                origin: WindowOrigin::Uniform,
            },
            RowIntegrator::SplitHarmonic(harm),
        )
        .expect("sampler");

        let n_rep = 1200_usize;
        let mut in_k = 0_usize;
        let mut sum_r2 = 0.0_f64;
        for rep in 0..n_rep {
            let mut rng = Substream::new(2026_0397, PhaseDomain::Production, rep as u32, 0);
            let sd = if rng.uniform_f64() < 0.5 { sd1 } else { sd2 };
            let q0: Vec<f64> = (0..d).map(|_| sd * rng.normal_f64()).collect();
            let mut st = RowState::new(&target, q0).expect("finite");
            for t in 0..8_u64 {
                let mut tr_rng =
                    Substream::new(2026_0397, PhaseDomain::Production, rep as u32, t + 1);
                sampler.transition(&mut st, &mut tr_rng);
            }
            let r2: f64 = st.q.iter().map(|v| v * v).sum();
            sum_r2 += r2;
            if r2.sqrt() < r_cut {
                in_k += 1;
            }
        }
        let emp_frac_in = (in_k as f64) / (n_rep as f64);
        let emp_e_r2 = sum_r2 / (n_rep as f64);
        assert!(
            (emp_frac_in - true_frac_in).abs() < 0.05,
            "d={d} RowMhmcSampler invariance drift: emp_frac_in={emp_frac_in:.4} vs true={true_frac_in:.4}"
        );
        assert!(
            (emp_e_r2 / true_e_r2 - 1.0).abs() < 0.12,
            "d={d} RowMhmcSampler invariance drift: emp_e_r2={emp_e_r2:.3} vs true={true_e_r2:.3}"
        );

        // 2. End-to-end `run_cascade` with `force_kernel: Some(RowMhmc)`: must NOT trap chains
        //    inside the narrow central mode (`frac_in == 1.0` regression on pre-fix main) and must
        //    recover exact central-mode mass, radial second moment, and zero marginal mean.
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 800,
            seed: 42,
            parallel_chains: false,
            force_kernel: Some(CascadeKernel::RowMhmc),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "d={d} RowMhmc abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::RowMhmc));
        assert!(
            !out.diagnostics.constant_hessian,
            "d={d} broad-background mixture must not certify constant_hessian"
        );
        let draws: Vec<&Vec<f64>> = out.chains.iter().flat_map(|c| c.iter()).collect();
        let n = draws.len() as f64;
        let mean0 = draws.iter().map(|q| q[0]).sum::<f64>() / n;
        let e_r2 = draws
            .iter()
            .map(|q| q.iter().map(|v| v * v).sum::<f64>())
            .sum::<f64>()
            / n;
        let frac_in = draws
            .iter()
            .filter(|q| q.iter().map(|v| v * v).sum::<f64>().sqrt() < r_cut)
            .count() as f64
            / n;
        let chain_ins: Vec<f64> = out
            .chains
            .iter()
            .map(|ch| {
                ch.iter()
                    .filter(|q| q.iter().map(|v| v * v).sum::<f64>().sqrt() < r_cut)
                    .count() as f64
                    / (ch.len() as f64)
            })
            .collect();
        println!(
            "RowMhmc d={d}: frac_in={frac_in:.4} (exact={true_frac_in:.4}) | E[r^2]={e_r2:.3} (exact={true_e_r2:.3}) | mean0={mean0:+.4} | evals={} | chain_in={chain_ins:.3?}",
            out.diagnostics.total_evals
        );
        for (c, &ch_in) in chain_ins.iter().enumerate() {
            assert!(
                (0.25..=0.75).contains(&ch_in),
                "d={d} RowMhmc chain {c} trapped: frac_in={ch_in:.4} (expected near {true_frac_in:.4})"
            );
        }
        assert!(
            mean0.abs() < 0.25,
            "d={d} RowMhmc mean0={mean0:.4} far from 0"
        );
        assert!(
            (frac_in - true_frac_in).abs() < 0.08,
            "d={d} RowMhmc central-mode bias: frac_in={frac_in:.4} vs exact={true_frac_in:.4}"
        );
        assert!(
            (e_r2 / true_e_r2 - 1.0).abs() < 0.15,
            "d={d} RowMhmc radial variance bias: E[r^2]={e_r2:.3} vs exact={true_e_r2:.3}"
        );
    }
}

#[test]
fn row_mhmc_nonzero_center_paired_difference_invariance() {
    // P2 #1: verify strict pi-invariance of `RowMhmcSampler` (`SplitHarmonic` with radial-scaling
    // window) on a non-zero-centered concentric scale mixture (`m.center() != 0`) via paired
    // before/after differences with tight Monte Carlo tolerances.
    let (sd1, sd2) = (0.2_f64, 2.0_f64);
    for d in [4_usize, 6, 8] {
        let center: Vec<f64> = (0..d)
            .map(|j| if j % 2 == 0 { 3.5 } else { -2.25 } + 0.3 * (j as f64))
            .collect();
        let c1 = (0.5_f64).ln() - 0.5 * (d as f64) * (2.0 * std::f64::consts::PI * sd1 * sd1).ln();
        let c2 = (0.5_f64).ln() - 0.5 * (d as f64) * (2.0 * std::f64::consts::PI * sd2 * sd2).ln();
        let inv_v1 = (sd1 * sd1).recip();
        let inv_v2 = (sd2 * sd2).recip();
        let c_lp = center.clone();
        let c_gr = center.clone();
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let r2: f64 = x.iter().zip(&c_lp).map(|(a, b)| (a - b).powi(2)).sum();
                let l1 = c1 - 0.5 * inv_v1 * r2;
                let l2 = c2 - 0.5 * inv_v2 * r2;
                let m = l1.max(l2);
                m + ((l1 - m).exp() + (l2 - m).exp()).ln()
            },
            move |x: &[f64], g: &mut [f64]| {
                let r2: f64 = x.iter().zip(&c_gr).map(|(a, b)| (a - b).powi(2)).sum();
                let l1 = c1 - 0.5 * inv_v1 * r2;
                let l2 = c2 - 0.5 * inv_v2 * r2;
                let m = l1.max(l2);
                let e1 = (l1 - m).exp();
                let e2 = (l2 - m).exp();
                let s = e1 + e2;
                let coeff = -((e1 / s) * inv_v1 + (e2 / s) * inv_v2);
                for ((gj, &xj), &cj) in g.iter_mut().zip(x).zip(&c_gr) {
                    *gj = coeff * (xj - cj);
                }
                m + s.ln()
            },
        );
        let r_cut = 3.0 * sd1 * (d as f64).sqrt();
        let true_e_r2 = 0.5 * (d as f64) * (sd1 * sd1 + sd2 * sd2);
        let harm = FrozenDplrHarmonic::isotropic(center.clone(), 1.0 / (sd2 * sd2)).expect("harm");
        let sampler = RowMhmcSampler::new(
            &target,
            RowMhmcConfig {
                window_len: 4,
                step_size: 1.0,
                step_jitter: 0.3,
                eta: 0.5,
                origin: WindowOrigin::Uniform,
            },
            RowIntegrator::SplitHarmonic(harm),
        )
        .expect("sampler");

        let n_rep = 8_000_usize;
        let mut sums = [0.0_f64; 3];
        let mut sqs = [0.0_f64; 3];
        for rep in 0..n_rep {
            let mut rng = Substream::new(2026_0399, PhaseDomain::Production, rep as u32, 0);
            let sd = if rng.uniform_f64() < 0.5 { sd1 } else { sd2 };
            let q0: Vec<f64> = center
                .iter()
                .map(|&cj| cj + sd * rng.normal_f64())
                .collect();
            let r2_0: f64 = q0.iter().zip(&center).map(|(a, b)| (a - b).powi(2)).sum();
            let in_0 = if r2_0.sqrt() < r_cut { 1.0 } else { 0.0 };
            let coord0_init = q0[0];
            let mut st = RowState::new(&target, q0).expect("finite");
            for t in 0..5_u64 {
                let mut tr_rng =
                    Substream::new(2026_0399, PhaseDomain::Production, rep as u32, t + 1);
                sampler.transition(&mut st, &mut tr_rng);
            }
            let r2_1: f64 = st.q.iter().zip(&center).map(|(a, b)| (a - b).powi(2)).sum();
            let in_1 = if r2_1.sqrt() < r_cut { 1.0 } else { 0.0 };
            let deltas = [r2_1 - r2_0, in_1 - in_0, st.q[0] - coord0_init];
            for k in 0..3 {
                sums[k] += deltas[k];
                sqs[k] += deltas[k] * deltas[k];
            }
        }
        let n_f = n_rep as f64;
        let mean_se = |k: usize| {
            let mean = sums[k] / n_f;
            let se = ((sqs[k] / n_f - mean * mean).max(0.0) / n_f).sqrt();
            (mean, se)
        };
        let (mean_r2, se_r2) = mean_se(0);
        let (mean_in, se_in) = mean_se(1);
        let (mean_coord0, se_coord0) = mean_se(2);
        assert!(
            mean_in.abs() < 0.020 && mean_in.abs() < 3.5 * se_in.max(1e-9),
            "d={d} nonzero-center paired frac_in drift: {mean_in:+.4} (se={se_in:.4})"
        );
        assert!(
            mean_r2.abs() < 0.045 * true_e_r2 && mean_r2.abs() < 3.5 * se_r2.max(1e-9),
            "d={d} nonzero-center paired E[r^2] drift: {mean_r2:+.4} (se={se_r2:.4}, true E[r^2]={true_e_r2:.2})"
        );
        assert!(
            mean_coord0.abs() < 0.060 && mean_coord0.abs() < 3.5 * se_coord0.max(1e-9),
            "d={d} nonzero-center paired E[x_0] drift: {mean_coord0:+.4} (se={se_coord0:.4})"
        );
    }
}

#[test]
fn row_mhmc_capped_budget_delivers_full_requested_draws() {
    use numenomics_cascade::cascade::engine::{CascadeConfig, CascadeKernel, run_cascade};

    // P1 #3: capped `RowMhmc` runs on non-Gaussian scale mixtures must account for the radial
    // window's expected evaluation cost + headroom so `max_evals = 20k, 40k, 80k, 160k` all
    // deliver the full `1000/1000` requested draws per chain cleanly without exhausting mid-run.
    let target = broad_background_mixture(6, 0.2, 2.0);
    for max_evals in [20_000_usize, 40_000, 80_000, 160_000] {
        let cfg = CascadeConfig {
            max_evals,
            n_chains: 4,
            draws_per_chain: 1000,
            seed: 42,
            parallel_chains: false,
            force_kernel: Some(CascadeKernel::RowMhmc),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "max_evals={max_evals} RowMhmc abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::RowMhmc));
        assert!(
            out.diagnostics.total_evals <= max_evals as u64,
            "max_evals={max_evals} exceeded budget: total_evals={}",
            out.diagnostics.total_evals
        );
        let min_draws = out.chains.iter().map(Vec::len).min().unwrap_or(0);
        println!(
            "RowMhmc capped max_evals={max_evals}: min_draws={min_draws}/1000 | thin={} | total_evals={}",
            out.diagnostics.thin, out.diagnostics.total_evals
        );
        for (c, ch) in out.chains.iter().enumerate() {
            assert_eq!(
                ch.len(),
                1000,
                "max_evals={max_evals} chain {c} delivered only {}/1000 draws (thin={}, total_evals={})",
                ch.len(),
                out.diagnostics.thin,
                out.diagnostics.total_evals
            );
        }
    }
}
