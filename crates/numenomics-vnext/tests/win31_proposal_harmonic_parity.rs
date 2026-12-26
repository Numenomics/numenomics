//! Win #31 parity, adversarial, and benchmark suite for diagonal `tce::proposal`
//! and `cascade::harmonic_window`.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use core::hint::black_box;
use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_vnext::Target;
use numenomics_vnext::cascade::harmonic_window::{
    FrozenDplrHarmonic, RowIntegrator, RowMhmcConfig, RowMhmcSampler, RowState, WindowOrigin,
};
use numenomics_vnext::linalg;
use numenomics_vnext::num::{HALF_LN_2PI, lgamma};
use numenomics_vnext::tce::proposal::{
    GaussianProposal, MixtureProposal, Proposal, StudentTProposal,
};

struct HarmonicGaussTarget {
    center: Vec<f64>,
    a: f64,
    v_cols: Vec<Vec<f64>>,
    lambda: Vec<f64>,
}

impl Target for HarmonicGaussTarget {
    fn dim(&self) -> usize {
        self.center.len()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let d = self.center.len();
        let mut lp = 0.0;
        for i in 0..d {
            let dz = x[i] - self.center[i];
            lp -= 0.5 * self.a * dz * dz;
        }
        for (v, &lam) in self.v_cols.iter().zip(&self.lambda) {
            let mut dot = 0.0;
            for i in 0..d {
                dot += v[i] * (x[i] - self.center[i]);
            }
            lp -= 0.5 * lam * dot * dot;
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.center.len();
        let mut lp = 0.0;
        for i in 0..d {
            let dz = x[i] - self.center[i];
            lp -= 0.5 * self.a * dz * dz;
            grad[i] = -self.a * dz;
        }
        for (v, &lam) in self.v_cols.iter().zip(&self.lambda) {
            let mut dot = 0.0;
            for i in 0..d {
                dot += v[i] * (x[i] - self.center[i]);
            }
            lp -= 0.5 * lam * dot * dot;
            for i in 0..d {
                grad[i] -= lam * dot * v[i];
            }
        }
        lp
    }
}

fn make_diag_gaussian(d: usize) -> GaussianProposal {
    #[allow(clippy::cast_precision_loss)]
    let mean: Vec<f64> = (0..d).map(|i| 0.05 * (i as f64) - 1.0).collect();
    let mut chol = vec![0.0; d * d];
    for i in 0..d {
        #[allow(clippy::cast_precision_loss)]
        {
            chol[i * d + i] = 0.5 + 0.1 * ((i % 11) as f64);
        }
    }
    GaussianProposal::from_chol(mean, chol)
}

fn dense_gauss_ref(mean: &[f64], chol: &[f64], x: &[f64]) -> (f64, Vec<f64>) {
    let d = mean.len();
    let log_det_half: f64 = (0..d).map(|i| chol[i * d + i].ln()).sum();
    let mut z: Vec<f64> = x.iter().zip(mean).map(|(a, b)| a - b).collect();
    linalg::solve_lower(chol, d, &mut z);
    let q: f64 = z.iter().map(|v| v * v).sum();
    let mut g = z;
    linalg::solve_upper_t(chol, d, &mut g);
    for v in &mut g {
        *v = -*v;
    }
    #[allow(clippy::cast_precision_loss)]
    let lp = -0.5 * q - log_det_half - (d as f64) * HALF_LN_2PI;
    (lp, g)
}

fn dense_student_t_ref(mean: &[f64], chol: &[f64], nu: f64, x: &[f64]) -> (f64, Vec<f64>) {
    let d = mean.len();
    let log_det_half: f64 = (0..d).map(|i| chol[i * d + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let df = d as f64;
    let log_norm = lgamma(f64::midpoint(nu, df))
        - lgamma(nu / 2.0)
        - 0.5 * df * (nu * core::f64::consts::PI).ln()
        - log_det_half;
    let mut z: Vec<f64> = x.iter().zip(mean).map(|(a, b)| a - b).collect();
    linalg::solve_lower(chol, d, &mut z);
    let q: f64 = z.iter().map(|v| v * v).sum();
    let scale = (nu + df) / (nu + q);
    let mut g = z;
    linalg::solve_upper_t(chol, d, &mut g);
    for v in &mut g {
        *v *= -scale;
    }
    let lp = log_norm - f64::midpoint(nu, df) * (q / nu).ln_1p();
    (lp, g)
}

fn assert_close(got: f64, want: f64, tol: f64, ctx: &str) {
    let scale = want.abs().max(1.0);
    let err = (got - want).abs() / scale;
    assert!(
        err <= tol,
        "{ctx}: got={got:.16e}, want={want:.16e}, rel_err={err:.3e} > {tol:.3e}"
    );
}

fn make_orthonormal_cols(d: usize, k: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        for _ in 0..2 {
            for prev in &cols {
                let dot: f64 = prev.iter().zip(&v).map(|(a, b)| a * b).sum();
                for (vi, pi) in v.iter_mut().zip(prev) {
                    *vi -= dot * pi;
                }
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for vi in &mut v {
            *vi /= norm;
        }
        cols.push(v);
    }
    cols
}

/// Scalar reference for `FrozenDplrHarmonic::harmonic_flow` matching the pre-optimization loop.
fn reference_harmonic_flow(
    center: &[f64],
    a: f64,
    v_cols: &[Vec<f64>],
    lambda: &[f64],
    z: &mut [f64],
    p: &mut [f64],
    h: f64,
) {
    let d = z.len();
    let omega0 = a.sqrt();
    let omega: Vec<f64> = lambda.iter().map(|l| (a + l).sqrt()).collect();
    let mut dz: Vec<f64> = z.iter().zip(center).map(|(x, c)| x - c).collect();
    let mut alpha = Vec::with_capacity(v_cols.len());
    let mut pi = Vec::with_capacity(v_cols.len());
    for v in v_cols {
        let al: f64 = v.iter().zip(&dz).map(|(x, y)| x * y).sum();
        let pm: f64 = v.iter().zip(p.iter()).map(|(x, y)| x * y).sum();
        for i in 0..d {
            dz[i] -= al * v[i];
            p[i] -= pm * v[i];
        }
        alpha.push(al);
        pi.push(pm);
    }
    let (s0, c0) = (omega0 * h).sin_cos();
    for i in 0..d {
        let (q, m) = (dz[i], p[i]);
        dz[i] = c0 * q + s0 / omega0 * m;
        p[i] = -omega0 * s0 * q + c0 * m;
    }
    for ((v, w), (al, pm)) in v_cols.iter().zip(&omega).zip(alpha.iter().zip(&pi)) {
        let (s, c) = (w * h).sin_cos();
        let al2 = c * al + s / w * pm;
        let pm2 = -w * s * al + c * pm;
        for i in 0..d {
            dz[i] += al2 * v[i];
            p[i] += pm2 * v[i];
        }
    }
    for i in 0..d {
        z[i] = center[i] + dz[i];
    }
}

/// Diagonal fast path vs dense triangular reference across `d in {1, 2, 17, 64}`,
/// extreme scales (`1e-6`, `1e6`, mixed), `nu in {1.0, 3.0, 30.0}`, and `DefensiveMix`.
#[test]
fn diagonal_proposal_matches_dense_reference_across_scales_and_nu() {
    let scale_profiles: &[(&str, f64, f64)] = &[
        ("unit", 1.0, 1.0),
        ("tiny_1e-6", 1e-6, 1e-6),
        ("huge_1e6", 1e6, 1e6),
        ("mixed_1e-6_to_1e6", 1e-6, 1e6),
    ];
    for &d in &[1_usize, 2, 17, 64] {
        let mut rng = Substream::new(2000 + d as u64, PhaseDomain::Pilot, 0, 0);
        for &(label, s_lo, s_hi) in scale_profiles {
            let mean: Vec<f64> = (0..d).map(|_| rng.normal_f64() * 0.5).collect();
            let mut chol = vec![0.0; d * d];
            for i in 0..d {
                let s = if d == 1 {
                    s_lo
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    let t = (i as f64) / ((d - 1) as f64);
                    s_lo * (s_hi / s_lo).powf(t)
                };
                chol[i * d + i] = s;
            }
            let g = GaussianProposal::from_chol(mean.clone(), chol.clone());
            assert!(g.is_diagonal(), "d={d} {label}: must detect diagonal chol");

            // Perturb x proportionally to each coordinate scale so z = O(1).
            let x: Vec<f64> = (0..d)
                .map(|i| mean[i] + chol[i * d + i] * rng.normal_f64())
                .collect();

            // Gaussian log_prob & log_prob_grad
            let (ref_lp, ref_g) = dense_gauss_ref(&mean, &chol, &x);
            let mut grad = vec![0.0; d];
            let got_lp = g.log_prob(&x);
            let got_lpg = g.log_prob_grad(&x, &mut grad);
            assert_close(got_lp, ref_lp, 1e-14, &format!("gauss lp d={d} {label}"));
            assert_close(got_lpg, ref_lp, 1e-14, &format!("gauss lpg d={d} {label}"));
            for i in 0..d {
                assert_close(
                    grad[i],
                    ref_g[i],
                    1e-14,
                    &format!("gauss grad[{i}] d={d} {label}"),
                );
            }

            // whiten / unwhiten round-trip
            let z = g.whiten(&x);
            let x_rt = g.unwhiten(&z);
            for i in 0..d {
                assert_close(
                    x_rt[i],
                    x[i],
                    1e-13,
                    &format!("unwhiten[{i}] d={d} {label}"),
                );
            }

            // Student-t across nu in {1.0, 3.0, 30.0}
            for &nu in &[1.0_f64, 3.0, 30.0] {
                let st = StudentTProposal::new(g.clone(), nu);
                let (ref_tlp, ref_tg) = dense_student_t_ref(&mean, &chol, nu, &x);
                let got_tlp = st.log_prob(&x);
                let got_tlpg = st.log_prob_grad(&x, &mut grad);
                assert_close(
                    got_tlp,
                    ref_tlp,
                    1e-14,
                    &format!("student_t lp d={d} {label} nu={nu}"),
                );
                assert_close(
                    got_tlpg,
                    ref_tlp,
                    1e-14,
                    &format!("student_t lpg d={d} {label} nu={nu}"),
                );
                for i in 0..d {
                    assert_close(
                        grad[i],
                        ref_tg[i],
                        1e-14,
                        &format!("student_t grad[{i}] d={d} {label} nu={nu}"),
                    );
                }
            }

            // DefensiveMix (before and after set_weights)
            let mut mix = MixtureProposal::defensive(g.clone(), 0.15).unwrap();
            for &(w0, w1) in &[(0.85_f64, 0.15_f64), (0.3, 0.7)] {
                if (w0 - 0.85).abs() > 1e-12 {
                    mix.set_weights(&[w0, w1]).unwrap();
                }
                let (t_lp, t_g) = dense_student_t_ref(&mean, &chol, 3.0, &x);
                let j0 = ref_lp + w0.ln();
                let j1 = t_lp + w1.ln();
                let m = j0.max(j1);
                let e0 = (j0 - m).exp();
                let e1 = (j1 - m).exp();
                let sum = e0 + e1;
                let ref_mix_lp = m + sum.ln();
                let ref_mix_g: Vec<f64> = (0..d)
                    .map(|i| (e0 * ref_g[i] + e1 * t_g[i]) / sum)
                    .collect();

                let got_mlp = mix.log_prob(&x);
                let got_mlpg = mix.log_prob_grad(&x, &mut grad);
                assert_close(
                    got_mlp,
                    ref_mix_lp,
                    1e-14,
                    &format!("defensive_mix lp d={d} {label} w0={w0}"),
                );
                assert_close(
                    got_mlpg,
                    ref_mix_lp,
                    1e-14,
                    &format!("defensive_mix lpg d={d} {label} w0={w0}"),
                );
                for i in 0..d {
                    assert_close(
                        grad[i],
                        ref_mix_g[i],
                        1e-14,
                        &format!("defensive_mix grad[{i}] d={d} {label} w0={w0}"),
                    );
                }
            }
        }
    }
}

/// Non-diagonal lower Cholesky must set `is_diagonal() == false` and follow the dense path
/// identically for `GaussianProposal`, `StudentTProposal`, and `MixtureProposal::defensive`.
#[test]
fn non_diagonal_chol_disables_fast_path_and_matches_dense_reference() {
    for &d in &[2_usize, 5, 17] {
        let mut rng = Substream::new(3000 + d as u64, PhaseDomain::Pilot, 0, 0);
        let mean: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let mut chol = vec![0.0; d * d];
        for i in 0..d {
            chol[i * d + i] = 0.8 + 0.1 * (i as f64);
            for j in 0..i {
                chol[i * d + j] = 0.15 * rng.normal_f64();
            }
        }
        // Guarantee strictly non-zero off-diagonal even if RNG happened to hit 0.
        chol[d] = 0.25;

        let g = GaussianProposal::from_chol(mean.clone(), chol.clone());
        assert!(
            !g.is_diagonal(),
            "d={d}: non-diagonal chol must not take diag path"
        );

        let x: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let mut grad = vec![0.0; d];
        let (ref_lp, ref_g) = dense_gauss_ref(&mean, &chol, &x);
        let got_lp = g.log_prob_grad(&x, &mut grad);
        assert_close(got_lp, ref_lp, 1e-14, &format!("dense gauss lp d={d}"));
        for i in 0..d {
            assert_close(
                grad[i],
                ref_g[i],
                1e-14,
                &format!("dense gauss grad[{i}] d={d}"),
            );
        }

        let st = StudentTProposal::new(g.clone(), 3.0);
        let (ref_tlp, ref_tg) = dense_student_t_ref(&mean, &chol, 3.0, &x);
        let got_tlp = st.log_prob_grad(&x, &mut grad);
        assert_close(
            got_tlp,
            ref_tlp,
            1e-14,
            &format!("dense student_t lp d={d}"),
        );
        for i in 0..d {
            assert_close(
                grad[i],
                ref_tg[i],
                1e-14,
                &format!("dense student_t grad[{i}] d={d}"),
            );
        }

        let mix = MixtureProposal::defensive(g, 0.2).unwrap();
        let m_lp = mix.log_prob(&x);
        let m_lpg = mix.log_prob_grad(&x, &mut grad);
        assert_close(
            m_lp,
            m_lpg,
            1e-14,
            &format!("dense defensive_mix lp vs lpg d={d}"),
        );
        assert!(grad.iter().all(|v| v.is_finite()));
    }
}

/// Parity, extreme-frequency stability, and symplectic reversibility of `harmonic_window`
/// across `d in {1, 4, 32}`, `k in {0, 1, 8}`, and tiny/large `omega`.
#[test]
fn harmonic_window_parity_extreme_omega_and_reversibility() {
    let cases: &[(usize, usize, f64, f64)] = &[
        (1, 0, 1.0, 0.25),
        (1, 1, 1e-6, 0.5),
        (4, 0, 1e6, 1e-3),
        (4, 1, 2.0, 0.3),
        (32, 0, 1.5, 0.2),
        (32, 1, 1e-5, 0.4),
        (32, 8, 1.2, 0.25),
        (32, 8, 1e4, 1e-2),
    ];

    for &(d, k, a, h) in cases {
        let mut rng = Substream::new(
            4000 + (d as u64) * 17 + (k as u64),
            PhaseDomain::Pilot,
            0,
            0,
        );
        let center: Vec<f64> = (0..d).map(|_| rng.normal_f64() * 0.2).collect();
        let v_cols = make_orthonormal_cols(d, k, 5000 + (d as u64) * 13 + (k as u64));
        #[allow(clippy::cast_precision_loss)]
        let lambda: Vec<f64> = (0..k).map(|m| a * (0.25 + 0.5 * (m as f64))).collect();
        let model = FrozenDplrHarmonic::new(center.clone(), a, v_cols.clone(), lambda.clone())
            .expect("valid DPLR harmonic model");

        let z0: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let p0: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();

        // 1. Parity against scalar reference harmonic_flow
        let (mut z_got, mut p_got) = (z0.clone(), p0.clone());
        let (mut z_ref, mut p_ref) = (z0.clone(), p0.clone());
        model.harmonic_flow(&mut z_got, &mut p_got, h);
        reference_harmonic_flow(&center, a, &v_cols, &lambda, &mut z_ref, &mut p_ref, h);
        for i in 0..d {
            assert_close(
                z_got[i],
                z_ref[i],
                1e-13,
                &format!("harmonic_flow z[{i}] d={d} k={k} a={a}"),
            );
            assert_close(
                p_got[i],
                p_ref[i],
                1e-13,
                &format!("harmonic_flow p[{i}] d={d} k={k} a={a}"),
            );
        }

        // 2. Exact energy conservation + symplectic time-reversibility
        let e_before = model.harmonic_energy(&z0, &p0);
        let e_after = model.harmonic_energy(&z_got, &p_got);
        assert_close(
            e_after,
            e_before,
            1e-12,
            &format!("harmonic_energy d={d} k={k} a={a}"),
        );
        for pi in &mut p_got {
            *pi = -*pi;
        }
        model.harmonic_flow(&mut z_got, &mut p_got, h);
        for pi in &mut p_got {
            *pi = -*pi;
        }
        for i in 0..d {
            assert_close(
                z_got[i],
                z0[i],
                1e-11,
                &format!("reversibility z[{i}] d={d} k={k} a={a}"),
            );
            assert_close(
                p_got[i],
                p0[i],
                1e-11,
                &format!("reversibility p[{i}] d={d} k={k} a={a}"),
            );
        }

        // 3. RowMhmcSampler transition vs transition_with_scratch exact bit-identity
        let target = HarmonicGaussTarget {
            center,
            a,
            v_cols,
            lambda,
        };
        let cfg = RowMhmcConfig {
            window_len: 6,
            step_size: h,
            step_jitter: 0.1,
            eta: 0.5,
            origin: WindowOrigin::Uniform,
        };
        let sampler =
            RowMhmcSampler::new(&target, cfg, RowIntegrator::SplitHarmonic(model)).unwrap();
        let mut st_a = RowState::new(&target, z0.clone()).unwrap();
        let mut st_b = st_a.clone();
        let mut scratch = sampler.new_scratch();
        for step in 0..4_u64 {
            let mut rng_a = Substream::new(888, PhaseDomain::Production, 0, step);
            let mut rng_b = Substream::new(888, PhaseDomain::Production, 0, step);
            let tr_a = sampler.transition(&mut st_a, &mut rng_a);
            let tr_b = sampler.transition_with_scratch(&mut st_b, &mut rng_b, &mut scratch);
            assert_eq!(tr_a, tr_b);
            assert_eq!(st_a.lp.to_bits(), st_b.lp.to_bits());
            for i in 0..d {
                assert_eq!(st_a.q[i].to_bits(), st_b.q[i].to_bits());
                assert_eq!(st_a.grad[i].to_bits(), st_b.grad[i].to_bits());
            }
        }
    }
}

#[test]
#[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_win31_proposal_harmonic() {
    const CALLS: usize = 50_000;

    // 1. tce/proposal.rs: 50,000 calls to diagonal GaussianProposal, StudentTProposal, DefensiveMix
    for &d in &[64_usize, 128, 256] {
        let g = make_diag_gaussian(d);
        let t = StudentTProposal::new(g.clone(), 3.0);
        let mix = MixtureProposal::defensive(g.clone(), 0.1).unwrap();
        let mut rng = Substream::new(100 + d as u64, PhaseDomain::Pilot, 0, 0);
        let x: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let mut grad = vec![0.0; d];

        for _ in 0..500 {
            black_box(g.log_prob_grad(black_box(&x), black_box(&mut grad)));
            black_box(t.log_prob_grad(black_box(&x), black_box(&mut grad)));
            black_box(mix.log_prob_grad(black_box(&x), black_box(&mut grad)));
        }

        let t0 = Instant::now();
        let mut s = 0.0;
        for _ in 0..CALLS {
            s += g.log_prob_grad(black_box(&x), black_box(&mut grad));
        }
        let g_ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box((s, grad[0]));

        let t1 = Instant::now();
        let mut s = 0.0;
        for _ in 0..CALLS {
            s += t.log_prob_grad(black_box(&x), black_box(&mut grad));
        }
        let t_ms = t1.elapsed().as_secs_f64() * 1e3;
        black_box((s, grad[0]));

        let t2 = Instant::now();
        let mut s = 0.0;
        for _ in 0..CALLS {
            s += mix.log_prob_grad(black_box(&x), black_box(&mut grad));
        }
        let m_ms = t2.elapsed().as_secs_f64() * 1e3;
        black_box((s, grad[0]));

        println!(
            "proposal_diag (d={d}, calls={CALLS}): gauss={g_ms:.3} ms, student_t={t_ms:.3} ms, defensive_mix={m_ms:.3} ms"
        );
    }

    // 2. cascade/harmonic_window.rs: (d=64, k=16, L=16) and (d=256, k=32, L=16)
    for &(d, k, l, steps) in &[
        (64_usize, 16_usize, 16_usize, 200_usize),
        (256, 32, 16, 100),
    ] {
        let center = vec![0.1; d];
        let a = 1.5;
        let v_cols = make_orthonormal_cols(d, k, 500 + d as u64);
        #[allow(clippy::cast_precision_loss)]
        let lambda: Vec<f64> = (0..k).map(|i| 0.5 + 0.3 * (i as f64)).collect();
        let target = HarmonicGaussTarget {
            center: center.clone(),
            a,
            v_cols: v_cols.clone(),
            lambda: lambda.clone(),
        };
        let model = FrozenDplrHarmonic::new(center, a, v_cols, lambda).unwrap();
        let cfg = RowMhmcConfig {
            window_len: l,
            step_size: 0.2,
            step_jitter: 0.1,
            eta: 0.5,
            origin: WindowOrigin::Uniform,
        };
        let sampler =
            RowMhmcSampler::new(&target, cfg, RowIntegrator::SplitHarmonic(model)).unwrap();
        let init = vec![0.2; d];

        black_box(sampler.sample(&init, 10, 42, 0).unwrap());

        let iters = 3_u32;
        let t0 = Instant::now();
        let mut checksum = 0.0;
        for it in 0..iters {
            let draws = sampler.sample(&init, steps, 42, u64::from(it)).unwrap();
            checksum += draws[steps - 1][0];
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
        println!(
            "harmonic_window (d={d},k={k},L={l},steps={steps}): {ms:.3} ms (chk={checksum:.4})"
        );
    }
}
