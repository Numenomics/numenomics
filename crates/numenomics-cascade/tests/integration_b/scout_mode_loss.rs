//! Regression tests for silent mode-loss and false constant-Hessian certification in
//! Cascade v0.6 black-box scouting (`scout.rs`).
//!
//! Covers:
//! 1. Separated unequal-scale two-Gaussian mixtures (`weights = [0.7, 0.3]`, half-distance
//!    `4 * sqrt(d)`, scale ratios `1.3` and `1.6`) in 10D and 20D across multiple seeds:
//!    0 seeds route to single-basin `RowMhmc`, and both modes are discovered.
//! 2. 64D skewed anisotropic target (anisotropic Gaussian + 1D cubic/skewed residual):
//!    `constant_hessian == false` across all seeds (0 false `RowMhmc` routes).
//! 3. Exact 10D and 100D Gaussians (isotropic and ill-conditioned):
//!    `constant_hessian == true` still passes cleanly with no regression.

#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use numenomics_cascade::cascade::engine::scout::{ScoutConfig, run_parallel_scout};
use numenomics_cascade::cascade::engine::{CascadeConfig, CascadeKernel, run_cascade};
use numenomics_cascade::target::{FnTarget, Target};

/// Separated unequal-scale two-Gaussian mixture in `d` dimensions:
///   `0.7 * N(mu_1, s1^2 I_d) + 0.3 * N(mu_2, s2^2 I_d)`
/// with `mu_1 = (-half_dist_per_coord, ..., -half_dist_per_coord)` (or along `e_1`),
/// so `||mu_1|| = ||mu_2|| = 4 * sqrt(d)` and `||mu_2 - mu_1|| = 8 * sqrt(d)`.
fn unequal_scale_two_gaussian(
    d: usize,
    w1: f64,
    w2: f64,
    s1: f64,
    s2: f64,
    diagonal_axis: bool,
) -> impl Target {
    let mut mu1 = vec![0.0_f64; d];
    let mut mu2 = vec![0.0_f64; d];
    if diagonal_axis {
        // Each coordinate is ±4.0 => ||mu|| = 4 * sqrt(d).
        for j in 0..d {
            mu1[j] = -4.0;
            mu2[j] = 4.0;
        }
    } else {
        // Single-axis separation with half-distance 4 * sqrt(d).
        let h = 4.0 * (d as f64).sqrt();
        mu1[0] = -h;
        mu2[0] = h;
    }

    let log_w1 = w1.ln() - (d as f64) * s1.ln();
    let log_w2 = w2.ln() - (d as f64) * s2.ln();
    let inv_v1 = 1.0 / (s1 * s1);
    let inv_v2 = 1.0 / (s2 * s2);

    let mu1_v = mu1.clone();
    let mu2_v = mu2.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let q1: f64 = x
                .iter()
                .zip(&mu1_v)
                .map(|(xi, mi)| (xi - mi) * (xi - mi))
                .sum();
            let q2: f64 = x
                .iter()
                .zip(&mu2_v)
                .map(|(xi, mi)| (xi - mi) * (xi - mi))
                .sum();
            let a = log_w1 - 0.5 * q1 * inv_v1;
            let b = log_w2 - 0.5 * q2 * inv_v2;
            let top = a.max(b);
            top + ((a - top).exp() + (b - top).exp()).ln()
        },
        move |x: &[f64], g: &mut [f64]| {
            let q1: f64 = x
                .iter()
                .zip(&mu1)
                .map(|(xi, mi)| (xi - mi) * (xi - mi))
                .sum();
            let q2: f64 = x
                .iter()
                .zip(&mu2)
                .map(|(xi, mi)| (xi - mi) * (xi - mi))
                .sum();
            let a = log_w1 - 0.5 * q1 * inv_v1;
            let b = log_w2 - 0.5 * q2 * inv_v2;
            let top = a.max(b);
            let ea = (a - top).exp();
            let eb = (b - top).exp();
            let sum = ea + eb;
            let r1 = ea / sum;
            let r2 = eb / sum;
            for j in 0..d {
                g[j] = r1 * (mu1[j] - x[j]) * inv_v1 + r2 * (mu2[j] - x[j]) * inv_v2;
            }
            top + sum.ln()
        },
    )
}

/// 64D anisotropic Gaussian with a mild 1D skewed residual (soft-bounded cubic/sinh-like
/// skewness on the widest coordinate `x[0]` so unwhitened probes would drown it out).
fn skewed_anisotropic_64d(skew_strength: f64) -> impl Target {
    let d = 64_usize;
    let scales: Vec<f64> = (0..d)
        .map(|j| {
            // Log-spaced from sd=10.0 down to sd=0.05 (2.3 decades of anisotropy).
            let t = (j as f64) / ((d - 1) as f64);
            (10.0_f64.ln() * (1.0 - t) + 0.05_f64.ln() * t).exp()
        })
        .collect();
    let scales_v = scales.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let z = x[j] / scales_v[j];
                lp -= 0.5 * z * z;
            }
            // Smooth, globally well-behaved skewed residual on coordinate 0:
            //   skew_strength * z^3 / (1 + 0.05 * z^2)
            // Looks like `skew_strength * z^3` near the bulk while remaining concave overall.
            let z0 = x[0] / scales_v[0];
            lp += skew_strength * z0 * z0 * z0 / (1.0 + 0.05 * z0 * z0);
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let s = scales[j];
                let z = x[j] / s;
                lp -= 0.5 * z * z;
                g[j] = -z / s;
            }
            let s0 = scales[0];
            let z0 = x[0] / s0;
            let denom = 1.0 + 0.05 * z0 * z0;
            lp += skew_strength * z0 * z0 * z0 / denom;
            let d_dz =
                skew_strength * (3.0 * z0 * z0 * denom - 0.1 * z0 * z0 * z0 * z0) / (denom * denom);
            g[0] += d_dz / s0;
            lp
        },
    )
}

fn ill_conditioned_gaussian(d: usize) -> impl Target {
    let scales: Vec<f64> = (0..d)
        .map(|j| {
            let t = if d > 1 {
                (j as f64) / ((d - 1) as f64)
            } else {
                0.0
            };
            (0.05_f64.ln() + (5.0_f64.ln() - 0.05_f64.ln()) * t).exp()
        })
        .collect();
    let scales_v = scales.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            x.iter()
                .zip(&scales_v)
                .map(|(xi, si)| -0.5 * (xi / si) * (xi / si))
                .sum()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let iv = 1.0 / (scales[j] * scales[j]);
                lp -= 0.5 * x[j] * x[j] * iv;
                g[j] = -x[j] * iv;
            }
            lp
        },
    )
}

#[test]
fn unequal_scale_two_gaussian_10d_and_20d_zero_row_mhmc_mode_loss() {
    let seeds: [u64; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    for d in [10_usize, 20] {
        for scale_ratio in [1.3_f64, 1.6] {
            let target = unequal_scale_two_gaussian(d, 0.7, 0.3, 1.0, scale_ratio, true);
            for &seed in &seeds {
                let cfg = ScoutConfig::for_dim(d, 0, seed, false);
                let report = run_parallel_scout(&target, cfg);
                eprintln!(
                    "d={d} ratio={scale_ratio} seed={seed}: basins={} multimodal={} const_hess={} evals={}",
                    report.basins.len(),
                    report.multimodal,
                    report.constant_hessian,
                    report.evals_used
                );
                assert!(
                    !report.constant_hessian,
                    "d={d} ratio={scale_ratio} seed={seed}: false constant_hessian=true on separated mixture"
                );
                assert!(
                    report.basins.len() >= 2 && report.multimodal,
                    "d={d} ratio={scale_ratio} seed={seed}: missed second mode (basins={}, multimodal={})",
                    report.basins.len(),
                    report.multimodal
                );
            }
        }
    }

    // End-to-end routing check via `run_cascade` on 20D ratio=1.6: 0 seeds route to RowMhmc.
    let target20 = unequal_scale_two_gaussian(20, 0.7, 0.3, 1.0, 1.6, true);
    for &seed in &[11_u64, 12, 13, 14] {
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target20, &cfg);
        assert_ne!(
            out.diagnostics.kernel,
            Some(CascadeKernel::RowMhmc),
            "20D unequal-scale mixture seed={seed} silently routed to RowMhmc!"
        );
        assert!(
            out.diagnostics.n_basins >= 2,
            "20D unequal-scale mixture seed={seed} discovered only {} basin(s)",
            out.diagnostics.n_basins
        );
    }
}

#[test]
fn skewed_anisotropic_64d_never_certifies_constant_hessian() {
    let target = skewed_anisotropic_64d(0.03);
    for seed in 1_u64..=12 {
        let cfg = ScoutConfig::for_dim(64, 0, seed, false);
        let report = run_parallel_scout(&target, cfg);
        assert!(
            !report.constant_hessian,
            "64D skewed anisotropic target falsely certified constant_hessian=true on seed={seed}"
        );
    }
}

#[test]
fn exact_10d_and_100d_gaussians_still_certify_constant_hessian() {
    for d in [10_usize, 100] {
        let target = ill_conditioned_gaussian(d);
        for seed in 1_u64..=4 {
            let cfg = ScoutConfig::for_dim(d, 0, seed, false);
            let report = run_parallel_scout(&target, cfg);
            assert!(
                report.constant_hessian,
                "exact {d}D ill-conditioned Gaussian failed constant_hessian on seed={seed}"
            );
            assert!(
                !report.multimodal,
                "exact {d}D Gaussian falsely flagged multimodal on seed={seed}"
            );
            assert_eq!(report.basins.len(), 1);
        }
    }
}

/// 2D 3-component Gaussian mixture with a narrow primary mode at `(-6, 0)` and a narrow+wide
/// composite secondary basin at `(6, 0)`:
///   `0.60 * N((-6, 0), diag(1, 1)) + 0.08 * N((6, 0), diag(1, 1)) + 0.32 * N((6, 0), diag(1, 100^2))`
/// The true `|y| > 10` tail mass is `0.32 * P(|N(0, 100^2)| > 10) ≈ 29.45%`.
fn wide_secondary_basin_2d() -> impl Target {
    let comps: [(f64, [f64; 2], [f64; 2]); 3] = [
        (0.60, [-6.0, 0.0], [1.0, 1.0]),
        (0.08, [6.0, 0.0], [1.0, 1.0]),
        (0.32, [6.0, 0.0], [1.0, 100.0]),
    ];
    let log_norm: [f64; 3] = comps.map(|(w, _, s)| w.ln() - s[0].ln() - s[1].ln());
    FnTarget::new(
        2,
        move |x: &[f64]| {
            let mut lps = [0.0_f64; 3];
            for k in 0..3 {
                let dx = (x[0] - comps[k].1[0]) / comps[k].2[0];
                let dy = (x[1] - comps[k].1[1]) / comps[k].2[1];
                lps[k] = log_norm[k] - f64::midpoint(dx * dx, dy * dy);
            }
            let top = lps[0].max(lps[1]).max(lps[2]);
            top + ((lps[0] - top).exp() + (lps[1] - top).exp() + (lps[2] - top).exp()).ln()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lps = [0.0_f64; 3];
            for k in 0..3 {
                let dx = (x[0] - comps[k].1[0]) / comps[k].2[0];
                let dy = (x[1] - comps[k].1[1]) / comps[k].2[1];
                lps[k] = log_norm[k] - f64::midpoint(dx * dx, dy * dy);
            }
            let top = lps[0].max(lps[1]).max(lps[2]);
            let mut ws = [0.0_f64; 3];
            let mut sum = 0.0_f64;
            for k in 0..3 {
                ws[k] = (lps[k] - top).exp();
                sum += ws[k];
            }
            g[0] = 0.0;
            g[1] = 0.0;
            for k in 0..3 {
                let r = ws[k] / sum;
                let vx = comps[k].2[0] * comps[k].2[0];
                let vy = comps[k].2[1] * comps[k].2[1];
                g[0] += r * (comps[k].1[0] - x[0]) / vx;
                g[1] += r * (comps[k].1[1] - x[1]) / vy;
            }
            top + sum.ln()
        },
    )
}

#[test]
fn wide_secondary_basin_2d_rejects_light_tail_imh_and_preserves_y_tail() {
    let target = wide_secondary_basin_2d();
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 250,
        seed: 9,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained, "run abstained: {:?}", out.abstain_reason);
    assert_ne!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "wide secondary basin 2D mixture must reject light-tail FrozenStudentImh"
    );
    let mut total = 0_usize;
    let mut far_y = 0_usize;
    for chain in &out.chains {
        for draw in chain {
            total += 1;
            if draw[1].abs() > 10.0 {
                far_y += 1;
            }
        }
    }
    let far_frac = (far_y as f64) / (total.max(1) as f64);
    assert!(
        far_frac >= 0.10,
        "lost |y| > 10 tail mass on wide secondary basin 2D mixture: {far_y}/{total} ({far_frac:.3})"
    );
}

#[test]
fn asymmetric_96_4_20d_mixture_never_certifies_constant_hessian_and_keeps_minority_mode() {
    let target = unequal_scale_two_gaussian(20, 0.96, 0.04, 1.0, 1.0, true);
    for seed in 1_u64..=4 {
        let scfg = ScoutConfig::for_dim(20, 0, seed, false);
        let report = run_parallel_scout(&target, scfg);
        assert!(
            !report.constant_hessian,
            "20D 96/4 mixture seed={seed} falsely certified constant_hessian=true"
        );
        assert!(
            report.basins.len() >= 2 && report.multimodal,
            "20D 96/4 mixture seed={seed} failed to detect multimodality (basins={}, multimodal={})",
            report.basins.len(),
            report.multimodal
        );

        let rcfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &rcfg);
        assert!(
            !out.abstained,
            "20D 96/4 mixture seed={seed} abstained: {:?}",
            out.abstain_reason
        );
        assert_ne!(
            out.diagnostics.kernel,
            Some(CascadeKernel::RowMhmc),
            "20D 96/4 mixture seed={seed} routed to single-basin RowMhmc"
        );
        let mut total = 0_usize;
        let mut minority = 0_usize;
        for chain in &out.chains {
            for draw in chain {
                total += 1;
                if draw.iter().sum::<f64>() > 0.0 {
                    minority += 1;
                }
            }
        }
        assert!(
            minority >= 5,
            "20D 96/4 mixture seed={seed} lost minority mode draws: {minority}/{total}"
        );
    }
}

#[test]
fn broad_background_concentric_mixture_d4_d6_d8_never_certifies_constant_hessian() {
    // Regression for #397: concentric narrow-central-mode + broad-background Gaussian scale
    // mixtures (`0.5 N(0, 0.2^2 I_d) + 0.5 N(0, sd2^2 I_d)`) have crossover radius
    // `sqrt(2 d ln(sd2 / 0.2))` exceeding `6.0` local SDs at `d = 6..8` when `sd2 = 5.0`.
    // Phase-0 `probe_constant_hessian` must reject `constant_hessian` across `d = 4, 6, 8` and
    // never silently auto-route into single-scale `RowMhmc`.
    for d in [4_usize, 6, 8] {
        for sd2 in [2.0_f64, 5.0] {
            let sd1 = 0.2_f64;
            let c1 =
                (0.5_f64).ln() - 0.5 * (d as f64) * (2.0 * std::f64::consts::PI * sd1 * sd1).ln();
            let c2 =
                (0.5_f64).ln() - 0.5 * (d as f64) * (2.0 * std::f64::consts::PI * sd2 * sd2).ln();
            let inv_v1 = (sd1 * sd1).recip();
            let inv_v2 = (sd2 * sd2).recip();
            let target = FnTarget::new(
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
                    let coeff = -((e1 / s) * inv_v1 + (e2 / s) * inv_v2);
                    for (gj, &xj) in g.iter_mut().zip(x) {
                        *gj = coeff * xj;
                    }
                    m + s.ln()
                },
            );
            for seed in 1_u64..=4 {
                let scfg = ScoutConfig::for_dim(d, 0, seed, false);
                let report = run_parallel_scout(&target, scfg);
                assert!(
                    !report.constant_hessian,
                    "d={d} sd2={sd2} seed={seed}: broad-background mixture falsely certified constant_hessian=true"
                );
            }
            let out = run_cascade(
                &target,
                &CascadeConfig {
                    n_chains: 2,
                    draws_per_chain: 20,
                    seed: 42,
                    parallel_chains: false,
                    ..CascadeConfig::default()
                },
            );
            assert_ne!(
                out.diagnostics.kernel,
                Some(CascadeKernel::RowMhmc),
                "d={d} sd2={sd2}: broad-background mixture must not auto-route to RowMhmc"
            );
        }
    }
}
