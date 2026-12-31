//! Suite 1 — rotation-equivariant discovery of the conditional-independence driver subspace
//! (`discover_conditional_subspace`, M1b).
//!
//! * rotated 20D `two_scales` (one centered and one non-centered eight-schools group):
//!   `r = 4`, `||P_hat - P||_F < 0.15`;
//! * rotated 7D binomial-logit and Poisson-log GLMMs: `r = 1`;
//! * 20D / 100D anisotropic Gaussians: declined at Stage 0 (`r = 0`) within 32 gradients;
//! * equivariance: `||P_hat(R) - R^T P_hat(I) R||_F < 1e-9`.

#![allow(
    unknown_lints,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_midpoint,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::type_complexity
)]

use numenomics_cascade::cascade::{
    DiscoveryConfig, discover_conditional_subspace, discover_conditional_subspace_with_cancel,
};
use numenomics_cascade::target::FnTarget;
use numenomics_core::rng::{PhaseDomain, Substream};

const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
const SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
const SECOND: [f64; 8] = [-12.0, 24.0, 16.0, -7.0, 11.0, -18.0, 2.0, 31.0];

/// Random orthogonal `d x d` (row-major) by twice-orthogonalized Gram–Schmidt.
fn random_orthogonal(d: usize, seed: u64) -> Vec<f64> {
    let mut r = Substream::new(seed, PhaseDomain::Production, 0, 0);
    let mut cols: Vec<Vec<f64>> = Vec::new();
    while cols.len() < d {
        let mut v: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
        for _ in 0..2 {
            for c in &cols {
                let p: f64 = v.iter().zip(c).map(|(a, b)| a * b).sum();
                for i in 0..d {
                    v[i] -= p * c[i];
                }
            }
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        cols.push(v.iter().map(|x| x / n).collect());
    }
    let mut m = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            m[i * d + j] = cols[j][i];
        }
    }
    m
}

fn identity(d: usize) -> Vec<f64> {
    let mut m = vec![0.0; d * d];
    for i in 0..d {
        m[i * d + i] = 1.0;
    }
    m
}

/// `R z`.
fn mul(r: &[f64], d: usize, z: &[f64]) -> Vec<f64> {
    (0..d)
        .map(|i| (0..d).map(|j| r[i * d + j] * z[j]).sum())
        .collect()
}

/// `R^T x`.
fn mul_t(r: &[f64], d: usize, x: &[f64]) -> Vec<f64> {
    (0..d)
        .map(|j| (0..d).map(|i| r[i * d + j] * x[i]).sum())
        .collect()
}

/// `R^T P R`.
fn conj(r: &[f64], d: usize, p: &[f64]) -> Vec<f64> {
    let mut pr = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            pr[i * d + j] = (0..d).map(|k| p[i * d + k] * r[k * d + j]).sum();
        }
    }
    let mut out = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            out[i * d + j] = (0..d).map(|k| r[k * d + i] * pr[k * d + j]).sum();
        }
    }
    out
}

fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn coordinate_projector(d: usize, idx: &[usize]) -> Vec<f64> {
    let mut p = vec![0.0; d * d];
    for &i in idx {
        p[i * d + i] = 1.0;
    }
    p
}

/// Pull a log density back through `x = R z`: `log p(z) = log pi(R z)`, `grad = R^T grad pi`.
fn rotated(
    d: usize,
    r: Vec<f64>,
    f: fn(&[f64], &mut [f64]) -> f64,
) -> FnTarget<impl Fn(&[f64]) -> f64 + Send + Sync, impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync>
{
    let r2 = r.clone();
    FnTarget::new(
        d,
        move |z: &[f64]| {
            let mut g = vec![0.0; d];
            f(&mul(&r, d, z), &mut g)
        },
        move |z: &[f64], gz: &mut [f64]| {
            let mut g = vec![0.0; d];
            let lp = f(&mul(&r2, d, z), &mut g);
            gz.copy_from_slice(&mul_t(&r2, d, &g));
            lp
        },
    )
}

/// Two eight-schools groups: `[mu1, s1, theta1 (centered)] ++ [mu2, s2, theta_raw2]`.
fn two_scales(x: &[f64], g: &mut [f64]) -> f64 {
    g.fill(0.0);
    let mut lp = 0.0;
    for (grp, y) in [Y, SECOND].iter().enumerate() {
        let k = 10 * grp;
        let (mu, s) = (x[k], x[k + 1]);
        let tau = s.exp();
        lp += -mu * mu / 200.0;
        g[k] += -mu / 100.0;
        lp += -tau * tau / 50.0 + s;
        g[k + 1] += -2.0 * tau * tau / 50.0 + 1.0;
        for i in 0..8 {
            let th = x[k + 2 + i];
            let w = 1.0 / (SIGMA[i] * SIGMA[i]);
            if grp == 0 {
                let r = th - mu;
                lp += -0.5 * r * r / (tau * tau) - s;
                g[k + 2 + i] += -r / (tau * tau);
                g[k] += r / (tau * tau);
                g[k + 1] += r * r / (tau * tau) - 1.0;
                let e = y[i] - th;
                lp += -0.5 * e * e * w;
                g[k + 2 + i] += e * w;
            } else {
                lp += -0.5 * th * th;
                g[k + 2 + i] += -th;
                let e = y[i] - (mu + tau * th);
                lp += -0.5 * e * e * w;
                g[k] += e * w;
                g[k + 1] += e * w * tau * th;
                g[k + 2 + i] += e * w * tau;
            }
        }
    }
    lp
}

fn two_scales_x0() -> Vec<f64> {
    let mut x0 = vec![0.0; 20];
    x0[0] = 8.0;
    x0[1] = 2.0;
    x0[10] = 6.0;
    x0[11] = 2.3;
    for i in 0..8 {
        x0[2 + i] = (Y[i] + 8.0) / 2.0;
        x0[12 + i] = (SECOND[i] - 6.0) / 12.0;
    }
    x0
}

/// `s ~ N(-0.3, 0.65)`, `theta_i | s ~ N(0, e^s)` and a per-group likelihood.
fn glmm(x: &[f64], g: &mut [f64], lik: fn(usize, f64) -> (f64, f64)) -> f64 {
    let s = x[0];
    let z = (s + 0.3) / 0.65;
    let mut lp = -0.5 * z * z;
    g[0] = -z / 0.65;
    let e2 = (-2.0 * s).exp();
    for i in 0..6 {
        let th = x[1 + i];
        lp += -0.5 * th * th * e2 - s;
        g[0] += th * th * e2 - 1.0;
        let (l, dl) = lik(i, th);
        lp += l;
        g[1 + i] = -th * e2 + dl;
    }
    lp
}

const BINOM_Y: [f64; 6] = [0.0, 2.0, 4.0, 8.0, 11.0, 12.0];
const POIS_Y: [f64; 6] = [0.0, 1.0, 2.0, 5.0, 11.0, 30.0];

fn binomial_logit(x: &[f64], g: &mut [f64]) -> f64 {
    glmm(x, g, |i, th| {
        let softplus = th.max(0.0) + (-th.abs()).exp().ln_1p();
        let p = 1.0 / (1.0 + (-th).exp());
        (BINOM_Y[i] * th - 12.0 * softplus, BINOM_Y[i] - 12.0 * p)
    })
}

fn poisson_log(x: &[f64], g: &mut [f64]) -> f64 {
    glmm(x, g, |i, th| {
        let eta = th + 4.0_f64.ln();
        (POIS_Y[i] * eta - eta.exp(), POIS_Y[i] - eta.exp())
    })
}

fn glmm_x0(counts: bool) -> Vec<f64> {
    let mut x0 = vec![-0.3; 7];
    for i in 0..6 {
        x0[1 + i] = if counts {
            ((POIS_Y[i] + 0.5) / 4.0).ln()
        } else {
            let p = (BINOM_Y[i] + 0.5) / 13.0;
            (p / (1.0 - p)).ln()
        };
    }
    x0
}

/// Discover in the frame `x = R z` and return `(rank, P_hat, err vs truth, certified)`.
fn discover_rotated(
    d: usize,
    r: &[f64],
    f: fn(&[f64], &mut [f64]) -> f64,
    x0: &[f64],
    truth: &[usize],
) -> (usize, Vec<f64>, f64, bool) {
    let target = rotated(d, r.to_vec(), f);
    let z0 = mul_t(r, d, x0);
    // Exercise the rank-four search explicitly beyond the planner's default cap.
    let cfg = DiscoveryConfig {
        max_rank: Some(d / 2),
        ..DiscoveryConfig::default()
    };
    let rep = discover_conditional_subspace(&target, &z0, &cfg).expect("discovery");
    assert!(rep.commuting_residual <= cfg.exact_tol, "{rep:?}");
    let p_true = conj(r, d, &coordinate_projector(d, truth));
    let err = frob_diff(&rep.driver_projector, &p_true);
    eprintln!(
        "rank {} err {err:.3e} residual {:.3e} heldout {:.3e} certified {} grads {}",
        rep.rank, rep.commuting_residual, rep.heldout_residual, rep.certified, rep.grad_evals
    );
    // The discovered map is a bijection of the rotated space: ambient -> latent -> ambient.
    let (back, lad) = rep.map.forward_latent(&rep.map.inverse_latent(&z0));
    let scale = 1.0 + z0.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(lad.is_finite());
    assert!(
        frob_diff(&back, &z0) < 1e-10 * scale,
        "round trip {}",
        frob_diff(&back, &z0)
    );
    (rep.rank, rep.driver_projector, err, rep.certified)
}

#[test]
fn two_scales_rotated_recovers_rank_four_and_is_equivariant() {
    let d = 20;
    let truth = [0, 1, 10, 11];
    let x0 = two_scales_x0();
    let eye = identity(d);
    let (r0, p0, e0, _) = discover_rotated(d, &eye, two_scales, &x0, &truth);
    assert_eq!(r0, 4);
    assert!(e0 < 0.15, "unrotated projector error {e0}");
    let rm = random_orthogonal(d, 7);
    let (r1, p1, e1, _) = discover_rotated(d, &rm, two_scales, &x0, &truth);
    assert_eq!(r1, 4);
    assert!(e1 < 0.15, "rotated projector error {e1}");
    let eq = frob_diff(&p1, &conj(&rm, d, &p0));
    eprintln!("two_scales equivariance {eq:.3e}");
    assert!(eq < 1e-9, "equivariance defect {eq}");
}

#[test]
fn two_rotated_funnels_certify_both_drivers() {
    fn funnels(x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for (z, grad) in x.chunks_exact(10).zip(g.chunks_exact_mut(10)) {
            let v = z[0];
            let precision = (-v).exp();
            let q = precision * z[1..].iter().map(|y| y * y).sum::<f64>();
            lp -= 0.5 * (v * v / 9.0 + 9.0 * v + q);
            grad[0] = -v / 9.0 + 0.5 * (q - 9.0);
            for j in 1..10 {
                grad[j] = -precision * z[j];
            }
        }
        lp
    }

    let x0: Vec<f64> = (0..20).map(|j| (j as f64 + 0.2).sin()).collect();
    let rotation = random_orthogonal(20, 7);
    let (rank, _, err, certified) = discover_rotated(20, &rotation, funnels, &x0, &[0, 10]);
    assert_eq!(rank, 2);
    assert!(
        certified && err < 1e-6,
        "certified={certified}, projector error={err}"
    );
}

#[test]
fn glmm_rotated_recover_rank_one_and_are_equivariant() {
    let d = 7;
    let rm = random_orthogonal(d, 11);
    for (counts, f) in [
        (false, binomial_logit as fn(&[f64], &mut [f64]) -> f64),
        (true, poisson_log),
    ] {
        let x0 = glmm_x0(counts);
        let (r0, p0, e0, c0) = discover_rotated(d, &identity(d), f, &x0, &[0]);
        let (r1, p1, e1, c1) = discover_rotated(d, &rm, f, &x0, &[0]);
        assert_eq!((r0, r1), (1, 1), "counts = {counts}");
        assert!(
            e0 < 0.15 && e1 < 0.15,
            "counts = {counts}: errors {e0} {e1}"
        );
        // Independent conditional GLMM coordinates commute, but the likelihood
        // changes their scores away from the standard Gaussian law.
        assert!(
            !c0 && !c1,
            "counts = {counts}: non-Gaussian fibers certified"
        );
        let eq = frob_diff(&p1, &conj(&rm, d, &p0));
        eprintln!("glmm counts={counts} equivariance {eq:.3e}");
        assert!(eq < 1e-9, "counts = {counts}: equivariance defect {eq}");
    }
}

/// `pi = N(mu, (R diag(lambda) R^T)^{-1})` with `lambda` log-spaced over four decades.
fn aniso_gaussian(
    d: usize,
    seed: u64,
) -> (
    FnTarget<
        impl Fn(&[f64]) -> f64 + Send + Sync,
        impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
    >,
    Vec<f64>,
) {
    let rm = random_orthogonal(d, seed);
    let lam: Vec<f64> = (0..d)
        .map(|i| 10f64.powf(4.0 * i as f64 / (d - 1) as f64))
        .collect();
    let mut prec = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            prec[i * d + j] = (0..d).map(|k| rm[i * d + k] * lam[k] * rm[j * d + k]).sum();
        }
    }
    let mut s = Substream::new(seed + 1, PhaseDomain::Production, 0, 0);
    let mu: Vec<f64> = (0..d).map(|_| s.normal_f64()).collect();
    let x0: Vec<f64> = mu.iter().map(|m| m + 0.1 * s.normal_f64()).collect();
    let (p2, mu2) = (prec.clone(), mu.clone());
    let target = FnTarget::new(
        d,
        move |x: &[f64]| {
            let e: Vec<f64> = x.iter().zip(&mu).map(|(a, b)| a - b).collect();
            -0.5 * dot_mat(&prec, d, &e)
        },
        move |x: &[f64], g: &mut [f64]| {
            let e: Vec<f64> = x.iter().zip(&mu2).map(|(a, b)| a - b).collect();
            for i in 0..d {
                g[i] = -(0..d).map(|j| p2[i * d + j] * e[j]).sum::<f64>();
            }
            0.5 * e.iter().zip(g.iter()).map(|(a, b)| a * b).sum::<f64>()
        },
    );
    (target, x0)
}

fn dot_mat(p: &[f64], d: usize, e: &[f64]) -> f64 {
    (0..d)
        .map(|i| e[i] * (0..d).map(|j| p[i * d + j] * e[j]).sum::<f64>())
        .sum()
}

#[test]
fn anisotropic_gaussians_decline_at_stage_zero() {
    for (d, seed) in [(20, 3), (100, 5)] {
        let (target, x0) = aniso_gaussian(d, seed);
        let rep = discover_conditional_subspace(&target, &x0, &DiscoveryConfig::default())
            .expect("discovery");
        eprintln!(
            "aniso d={d}: variation {:.3e} grads {}",
            rep.stage0_relative_variation, rep.stage0_grad_evals
        );
        assert!(rep.declined_at_stage0, "d = {d}");
        assert_eq!(rep.rank, 0);
        assert!(rep.stage0_grad_evals <= 32);
        assert_eq!(rep.grad_evals, rep.stage0_grad_evals);
        assert!(rep.map.is_identity());
    }
}

#[test]
fn incompatible_first_anchor_stops_discovery() {
    // Each pair contributes a rank-two commutator between the anisotropic
    // quadratic and the change in curvature along (1, 1).
    fn paired_quartic(x: &[f64], g: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for (pair, grad) in x.chunks_exact(2).zip(g.chunks_exact_mut(2)) {
            let (a, b) = (pair[0], pair[1]);
            let s = a + b;
            lp -= 0.5 * a * a + b * b + 0.25 * s.powi(4);
            grad[0] = -a - s.powi(3);
            grad[1] = -2.0 * b - s.powi(3);
        }
        lp
    }

    let d = 20;
    let target = FnTarget::new(d, |x| paired_quartic(x, &mut vec![0.0; d]), paired_quartic);
    let rep = discover_conditional_subspace(&target, &vec![0.25; d], &DiscoveryConfig::default())
        .expect("discovery");
    assert!(!rep.declined_at_stage0 && !rep.certified);
    assert!(rep.map.is_identity());
    assert_eq!(rep.rank, 0);
    // One center gradient and two Richardson Hessians (center and first anchor).
    assert_eq!(rep.grad_evals, rep.stage0_grad_evals + 1 + 8 * d);
}

#[test]
fn discover_conditional_subspace_with_cancel_stops_cleanly() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    let d = 10;
    let q = random_orthogonal(d, 77);
    let q_val = q.clone();
    let funnel_lp_grad_z = |z: &[f64], g: &mut [f64]| -> f64 {
        let v = z[0];
        let inv_var = (-v).exp();
        let mut s2 = 0.0;
        for i in 1..z.len() {
            s2 += z[i] * z[i];
            g[i] = -z[i] * inv_var;
        }
        g[0] = -v / 9.0 - 0.5 * (z.len() - 1) as f64 + 0.5 * s2 * inv_var;
        -0.5 * v * v / 9.0 - 0.5 * (z.len() - 1) as f64 * v - 0.5 * s2 * inv_var
    };
    let target = FnTarget::new(
        d,
        move |theta: &[f64]| {
            let z = mul_t(&q_val, d, theta);
            let mut g = vec![0.0; d];
            funnel_lp_grad_z(&z, &mut g)
        },
        move |theta: &[f64], grad: &mut [f64]| {
            let z = mul_t(&q, d, theta);
            let mut gz = vec![0.0; d];
            let lp = funnel_lp_grad_z(&z, &mut gz);
            let gt = mul(&q, d, &gz);
            grad.copy_from_slice(&gt);
            lp
        },
    );
    let cfg = DiscoveryConfig::default();

    // Immediate cancellation before Stage 0.
    let rep_imm = discover_conditional_subspace_with_cancel(&target, &[0.0; 10], &cfg, || true)
        .expect("immediate cancel must return Ok");
    assert_eq!(rep_imm.rank, 0);
    assert!(!rep_imm.certified);
    assert!(rep_imm.map.is_identity());
    assert_eq!(rep_imm.grad_evals, 0);

    // Mid-run cancellation after a few cancel polls.
    let polls = AtomicUsize::new(0);
    let rep_mid = discover_conditional_subspace_with_cancel(&target, &[0.0; 10], &cfg, || {
        polls.fetch_add(1, Ordering::Relaxed) >= 3
    })
    .expect("mid-run cancel must return Ok");
    assert_eq!(rep_mid.rank, 0);
    assert!(!rep_mid.certified);
    assert!(rep_mid.map.is_identity());
    assert!(
        rep_mid.grad_evals < 400,
        "expected early stop before full anchor sweep, got {} grads",
        rep_mid.grad_evals
    );
}
