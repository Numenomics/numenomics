//! Shared integration test helpers for `numenomics-cascade` shard A.

use numenomics_core::rng::{PhaseDomain, Substream};

pub fn rng(seed: u64) -> Substream {
    Substream::new(seed, PhaseDomain::Production, 0, 0)
}

/// Random orthogonal `d x d` (row-major) by twice-orthogonalized Gram-Schmidt on Gaussian columns.
pub fn random_orthogonal(d: usize, seed: u64) -> Vec<f64> {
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

/// One-sample Kolmogorov-Smirnov p-value against a continuous CDF.
#[allow(clippy::cast_precision_loss)]
pub fn ks_pvalue(mut xs: Vec<f64>, cdf: impl Fn(f64) -> f64) -> f64 {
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
