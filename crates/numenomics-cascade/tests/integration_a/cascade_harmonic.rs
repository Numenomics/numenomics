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
