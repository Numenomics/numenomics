//! Suite 2 — `MultiDriverCgtt` and `RadialF2` bijections: round trips, finite-difference
//! Jacobian log-determinants and pulled-back gradients, origin safety, and `C^2` continuity.

#![allow(
    unknown_lints,
    clippy::assert_is_empty,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::float_cmp
)]

use numenomics_cascade::cascade::{CgttChild, CgttTarget, MultiDriverCgtt, RadialF2};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_core::rng::{PhaseDomain, Substream};

fn rng(seed: u64) -> Substream {
    Substream::new(seed, PhaseDomain::Production, 0, 0)
}

/// Random orthogonal `d x d` (row-major) by Gram–Schmidt on Gaussian columns.
fn random_orthogonal(d: usize, seed: u64) -> Vec<f64> {
    let mut r = rng(seed);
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

/// `ln |det A|` by partial-pivot LU.
fn log_abs_det(mut a: Vec<f64>, n: usize) -> f64 {
    let mut acc = 0.0;
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap();
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
        }
        let piv = a[k * n + k];
        acc += piv.abs().ln();
        for i in k + 1..n {
            let f = a[i * n + k] / piv;
            for j in k..n {
                a[i * n + j] -= f * a[k * n + j];
            }
        }
    }
    acc
}

/// Central-difference Jacobian of `f: R^n -> R^n` (row-major, `J[i][j] = d f_i / d x_j`).
fn fd_jacobian(f: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], h: f64) -> Vec<f64> {
    let n = x.len();
    let mut j = vec![0.0; n * n];
    for c in 0..n {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[c] += h;
        xm[c] -= h;
        let (fp, fm) = (f(&xp), f(&xm));
        for r in 0..n {
            j[r * n + c] = (fp[r] - fm[r]) / (2.0 * h);
        }
    }
    j
}

fn fd_grad(f: &dyn Fn(&[f64]) -> f64, x: &[f64], h: f64) -> Vec<f64> {
    (0..x.len())
        .map(|c| {
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[c] += h;
            xm[c] -= h;
            (f(&xp) - f(&xm)) / (2.0 * h)
        })
        .collect()
}

/// A `d = 7`, `r = 2` CGTT with a random orthogonal frame and random two-branch children.
fn random_cgtt(seed: u64) -> MultiDriverCgtt {
    let (d, r) = (7, 2);
    let m = d - r;
    let w = random_orthogonal(d, seed);
    let mut w_a = vec![0.0; d * r];
    let mut w_b = vec![0.0; d * m];
    for i in 0..d {
        for k in 0..r {
            w_a[i * r + k] = w[i * d + k];
        }
        for j in 0..m {
            w_b[i * m + j] = w[i * d + r + j];
        }
    }
    let q = random_orthogonal(m, seed + 1);
    let mut g = rng(seed + 2);
    let children = (0..m)
        .map(|_| CgttChild {
            alpha: g.normal_f64(),
            beta: (0..r).map(|_| 1.5 * g.normal_f64()).collect(),
            gamma: g.normal_f64() - 1.0,
            delta: (0..r).map(|_| g.normal_f64()).collect(),
            c: 2.0 * g.normal_f64(),
            m0: g.normal_f64(),
        })
        .collect();
    MultiDriverCgtt::new(d, r, w_a, w_b, q, children).expect("valid CGTT")
}

#[test]
fn cgtt_identity_is_exact() {
    let map = MultiDriverCgtt::identity(5);
    let eps = [0.3, -1.2, 4.0, 1e-300, -7.5];
    let (z, lad) = map.forward(&[], &eps);
    assert_eq!(z, eps.to_vec());
    assert_eq!(lad, 0.0);
    let (a, e) = map.inverse(&z);
    assert!(a.is_empty());
    assert_eq!(e, eps.to_vec());
    assert_eq!(
        map.pullback_grad(&[], &eps, &[1.0, 2.0, 3.0, 4.0, 5.0]),
        vec![1.0, 2.0, 3.0, 4.0, 5.0]
    );
    assert_eq!(map.rank(), 0);
}

#[test]
fn cgtt_round_trip_jacobian_and_vjp() {
    let map = random_cgtt(11);
    let d = map.dim();
    let mut g = rng(99);
    // Base target: a correlated non-Gaussian log density.
    let base = FnTarget::new(
        d,
        |z: &[f64]| {
            -0.5 * z.iter().map(|v| v * v).sum::<f64>()
                - 0.1 * z.iter().map(|v| v.powi(4)).sum::<f64>()
                + 0.3 * z[0] * z[1]
        },
        |z: &[f64], gr: &mut [f64]| {
            for i in 0..z.len() {
                gr[i] = -z[i] - 0.4 * z[i].powi(3);
            }
            gr[0] += 0.3 * z[1];
            gr[1] += 0.3 * z[0];
            -0.5 * z.iter().map(|v| v * v).sum::<f64>()
                - 0.1 * z.iter().map(|v| v.powi(4)).sum::<f64>()
                + 0.3 * z[0] * z[1]
        },
    );
    let pulled = CgttTarget::new(&base, &map).expect("dims");
    for _ in 0..20 {
        let x: Vec<f64> = (0..d).map(|_| 0.8 * g.normal_f64()).collect();
        let (z, lad) = map.forward_latent(&x);
        // Round trip.
        let back = map.inverse_latent(&z);
        for i in 0..d {
            assert!(
                (back[i] - x[i]).abs() < 1e-12,
                "round trip {} vs {}",
                back[i],
                x[i]
            );
        }
        let z2 = map.forward_latent(&map.inverse_latent(&z)).0;
        for i in 0..d {
            assert!((z2[i] - z[i]).abs() < 1e-12);
        }
        // Jacobian log-determinant against finite differences.
        let jac = fd_jacobian(&|v: &[f64]| map.forward_latent(v).0, &x, 1e-5);
        let fd_lad = log_abs_det(jac, d);
        assert!((fd_lad - lad).abs() < 1e-7, "log|det| fd {fd_lad} vs {lad}");
        // Pulled-back gradient against finite differences.
        let mut grad = vec![0.0; d];
        pulled.log_density_grad(&x, &mut grad);
        let fd = fd_grad(&|v: &[f64]| pulled.log_density(v), &x, 1e-5);
        for i in 0..d {
            assert!(
                (fd[i] - grad[i]).abs() < 1e-7,
                "vjp[{i}] fd {} vs {}",
                fd[i],
                grad[i]
            );
        }
    }
}

#[test]
fn cgtt_clamped_scores_have_consistent_zero_derivative() {
    let (d, r) = (3, 1);
    let w_a = vec![1.0, 0.0, 0.0];
    let w_b = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let q = vec![1.0, 0.0, 0.0, 1.0];
    let children = vec![
        // u saturates at -80 for a > 0.8: its derivative must vanish there.
        CgttChild {
            alpha: 0.0,
            beta: vec![-100.0],
            gamma: 1.0,
            delta: vec![-0.5],
            c: 1.0,
            m0: -1.0,
        },
        CgttChild::constant(1, 0.7, 0.2),
    ];
    let map = MultiDriverCgtt::new(d, r, w_a, w_b, q, children).expect("map");
    let base = FnTarget::new(
        d,
        |z: &[f64]| -0.5 * z.iter().map(|v| v * v).sum::<f64>(),
        |z: &[f64], g: &mut [f64]| {
            for i in 0..z.len() {
                g[i] = -z[i];
            }
            -0.5 * z.iter().map(|v| v * v).sum::<f64>()
        },
    );
    let pulled = CgttTarget::new(&base, &map).expect("dims");
    for a in [0.3, 0.9, 2.5, 5.0] {
        let x = [a, 0.4, -0.7];
        let mut grad = [0.0; 3];
        pulled.log_density_grad(&x, &mut grad);
        let fd = fd_grad(&|v: &[f64]| pulled.log_density(v), &x, 1e-6);
        for i in 0..3 {
            assert!(
                (fd[i] - grad[i]).abs() < 1e-7,
                "a = {a}: grad[{i}] {} vs fd {}",
                grad[i],
                fd[i]
            );
        }
        let back = map.inverse_latent(&map.forward_latent(&x).0);
        for i in 0..3 {
            assert!((back[i] - x[i]).abs() < 1e-12);
        }
    }
}

#[test]
fn radial_f2_round_trip_jacobian_vjp_and_origin() {
    let d = 4;
    let rf = RadialF2::new(1.5, 0.8);
    let mut g = rng(5);
    let base = FnTarget::new(
        d,
        |z: &[f64]| -(1.0 + z.iter().map(|v| v * v).sum::<f64>()).ln() * 2.5,
        |z: &[f64], gr: &mut [f64]| {
            let s = 1.0 + z.iter().map(|v| v * v).sum::<f64>();
            for i in 0..z.len() {
                gr[i] = -5.0 * z[i] / s;
            }
            -s.ln() * 2.5
        },
    );
    let pulled = |y: &[f64]| {
        let (z, lad) = rf.forward(y);
        base.log_density(&z) + lad
    };
    for scale in [0.3, 1.0, 2.0, 4.0, 8.0] {
        for _ in 0..6 {
            let y: Vec<f64> = (0..d).map(|_| scale * g.normal_f64()).collect();
            let (z, lad) = rf.forward(&y);
            let back = rf.inverse(&z);
            let ynorm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
            for i in 0..d {
                assert!(
                    (back[i] - y[i]).abs() < 1e-12 * ynorm.max(1.0),
                    "radial round trip {} vs {} (|y| = {ynorm})",
                    back[i],
                    y[i]
                );
            }
            let h = 1e-6 * ynorm.max(1.0);
            let jac = fd_jacobian(&|v: &[f64]| rf.forward(v).0, &y, h);
            let fd_lad = log_abs_det(jac, d);
            assert!(
                (fd_lad - lad).abs() < 1e-7,
                "radial log|det| fd {fd_lad} vs {lad} at |y| = {ynorm}"
            );
            let mut gz = vec![0.0; d];
            base.log_density_grad(&z, &mut gz);
            let grad = rf.pullback_grad(&y, &gz);
            let fd = fd_grad(&pulled, &y, h);
            for i in 0..d {
                let tol = 1e-7 * (1.0 + fd[i].abs());
                assert!(
                    (fd[i] - grad[i]).abs() < tol,
                    "radial vjp[{i}] fd {} vs {}",
                    fd[i],
                    grad[i]
                );
            }
        }
    }
    // Zero NaN at (and near) the origin: identity branch, no 0/0.
    for y in [vec![0.0; d], vec![1e-300, 0.0, 0.0, 0.0]] {
        let (z, lad) = rf.forward(&y);
        assert!(z.iter().all(|v| v.is_finite()) && lad == 0.0);
        let gr = rf.pullback_grad(&y, &[1.0, -2.0, 0.5, 3.0]);
        assert_eq!(gr, vec![1.0, -2.0, 0.5, 3.0]);
        assert!(rf.inverse(&z).iter().all(|v| v.is_finite()));
        assert!(rf.grad_log_abs_det(&y).iter().all(|v| *v == 0.0));
    }
    // Degenerate parameters are the exact identity.
    for degenerate in [
        RadialF2::new(1.0, 0.0),
        RadialF2::new(f64::INFINITY, 1.0),
        RadialF2::new(1.0, -2.0),
    ] {
        let y = [3.0, -4.0, 0.5, 9.0];
        assert_eq!(degenerate.forward(&y), (y.to_vec(), 0.0));
        assert_eq!(degenerate.inverse(&y), y.to_vec());
    }
}

#[test]
fn radial_f2_is_c2_across_the_threshold() {
    let (rr, b) = (2.0, 1.3);
    let rf = RadialF2::new(rr, b);
    let p = rf.profile(rr);
    assert_eq!((p.f, p.df, p.d2f), (rr, 1.0, 0.0));
    let f = |r: f64| rf.profile(r).f;
    let h = 1e-4;
    let second = |r: f64| (f(r + h) - 2.0 * f(r) + f(r - h)) / (h * h);
    // Numerical f'' just inside, at, and just outside R: all ~ 0 and continuous.
    let (inside, at, outside) = (second(rr - 3.0 * h), second(rr), second(rr + 3.0 * h));
    assert!(inside.abs() < 1e-4, "f''(R-) = {inside}");
    assert!(at.abs() < 1e-3, "f''(R) = {at}");
    assert!(outside.abs() < 1e-3, "f''(R+) = {outside}");
    // And it tracks the analytic f'' = expm1(b (r - R)) further out.
    for r in [2.1, 2.5, 3.0, 4.0] {
        let analytic = rf.profile(r).d2f;
        assert!(
            (second(r) - analytic).abs() < 1e-5 * (1.0 + analytic),
            "f''({r})"
        );
        let df_fd = (f(r + 1e-6) - f(r - 1e-6)) / 2e-6;
        assert!((df_fd - rf.profile(r).df).abs() < 1e-6 * rf.profile(r).df);
        assert!(rf.profile(r).df >= 1.0);
    }
    // The series branch and the closed form agree where they meet (t = 1e-3).
    let t = 1e-3;
    let (r_lo, r_hi) = (rr + (t * (1.0 - 1e-9)) / b, rr + (t * (1.0 + 1e-9)) / b);
    let (below, above) = (rf.profile(r_lo), rf.profile(r_hi));
    // G / b^2 ~ 1e-10 here: the two branches agree to ~1e-9 relative.
    assert!(((below.f - r_lo) - (above.f - r_hi)).abs() < 1e-18);
    // df - 1 ~ t^2 / (2 b) ~ 4e-7 changes by ~1e-15 across the gap; rounding on df is 1e-16.
    assert!(
        (below.df - above.df).abs() < 1e-14,
        "{} vs {}",
        below.df,
        above.df
    );
    // Far tail inverse stays accurate.
    let far = [80.0, 0.0, 0.0, 0.0];
    let z = rf.forward(&far).0;
    let back = rf.inverse(&z);
    assert!((back[0] - 80.0).abs() < 1e-12 * 80.0);
}
