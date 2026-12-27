//! Shared helpers for the integration tests.
#![allow(
    dead_code,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::must_use_candidate
)]

use numenomics_core::rng::{PhaseDomain, Substream};

pub fn rng(seed: u64) -> Substream {
    Substream::new(seed, PhaseDomain::Production, 0, 0)
}

pub fn fixture(name: &str) -> String {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// `|a - b| <= tol * max(1, |b|)`.
pub fn assert_rel(a: f64, b: f64, tol: f64, what: &str) {
    let err = (a - b).abs();
    assert!(
        err <= tol * b.abs().max(1.0),
        "{what}: {a} vs {b} (err {err:.3e}, tol {tol:.1e})"
    );
}

/// Dense SPD Cholesky (lower, row-major), returns `ln det`.
pub fn chol(a: &mut [f64], n: usize) -> f64 {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        assert!(d > 0.0, "not SPD");
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
        for k in j + 1..n {
            a[j * n + k] = 0.0;
        }
    }
    (0..n).map(|i| a[i * n + i].ln()).sum::<f64>() * 2.0
}

/// `ln N(y | 0, S)` for a dense covariance `S` (row-major).
pub fn mvn_logpdf_zero_mean(y: &[f64], s: &[f64]) -> f64 {
    let n = y.len();
    let mut l = s.to_vec();
    let ld = chol(&mut l, n);
    let mut z = y.to_vec();
    for i in 0..n {
        for k in 0..i {
            z[i] -= l[i * n + k] * z[k];
        }
        z[i] /= l[i * n + i];
    }
    let q: f64 = z.iter().map(|v| v * v).sum();
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    -0.5 * q - 0.5 * ld - 0.5 * nf * (2.0 * std::f64::consts::PI).ln()
}

/// Solve `A x = b` for SPD `A` (row-major), returning `x` and `A^{-1}`.
pub fn spd_inverse(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = a.to_vec();
    chol(&mut l, n);
    let mut inv = vec![0.0; n * n];
    for c in 0..n {
        let mut z = vec![0.0; n];
        z[c] = 1.0;
        for i in 0..n {
            for k in 0..i {
                z[i] -= l[i * n + k] * z[k];
            }
            z[i] /= l[i * n + i];
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                z[i] -= l[k * n + i] * z[k];
            }
            z[i] /= l[i * n + i];
        }
        for i in 0..n {
            inv[i * n + c] = z[i];
        }
    }
    inv
}

pub fn ln_normal(x: f64, mu: f64, s: f64) -> f64 {
    let z = (x - mu) / s;
    -0.5 * z * z - s.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
}

/// Standard normal CDF.
pub fn phi_cdf(x: f64) -> f64 {
    0.5 * numenomics_core::special::erfc(-x / std::f64::consts::SQRT_2)
}

/// Central finite-difference gradient check.
pub fn check_gradient(f: &dyn Fn(&[f64]) -> f64, grad: &[f64], x: &[f64], tol: f64) {
    for i in 0..x.len() {
        let h = 1e-6 * x[i].abs().max(1.0);
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += h;
        xm[i] -= h;
        let fd = (f(&xp) - f(&xm)) / (2.0 * h);
        assert!(
            (fd - grad[i]).abs() <= tol * fd.abs().max(1.0),
            "coord {i}: grad {} vs fd {fd}",
            grad[i]
        );
    }
}
