//! Shared deterministic RNG, special functions, and exact log-density/gradient building blocks.

use std::f64::consts::PI;

/// Deterministic SplitMix64 PRNG for synthetic dataset generation and reference draws.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal via Box-Muller.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Numerically stable `log(exp(a) + exp(b))`.
#[inline]
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Numerically stable `log(sum_i exp(xs[i]))` and softmax weights.
pub fn log_sum_exp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let s: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + s.ln()
}

/// Logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `log(1 + exp(x))` without overflow.
#[inline]
pub fn softplus(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Unnormalized normal log-density `-0.5 * ((x - mu) / sigma)^2 - ln(sigma)` and derivative wrt `x`.
#[inline]
pub fn normal_lpdf_grad(x: f64, mu: f64, sigma: f64) -> (f64, f64) {
    let inv_s = 1.0 / sigma;
    let z = (x - mu) * inv_s;
    let lp = -0.5 * z * z - sigma.ln() - 0.5 * (2.0 * PI).ln();
    let gx = -z * inv_s;
    (lp, gx)
}

/// Student-t log-density `StudentT(nu, mu, sigma)` and derivative wrt `x`.
#[inline]
pub fn student_t_lpdf_grad(x: f64, nu: f64, mu: f64, sigma: f64) -> (f64, f64) {
    let z = (x - mu) / sigma;
    let q = 1.0 + (z * z) / nu;
    let c = ln_gamma(0.5 * (nu + 1.0)) - ln_gamma(0.5 * nu) - 0.5 * (nu * PI).ln() - sigma.ln();
    let lp = c - 0.5 * (nu + 1.0) * q.ln();
    let gx = -(nu + 1.0) * z / (nu * sigma * q);
    (lp, gx)
}

/// Half-Cauchy(0, scale) on `x = exp(log_x)` with log-Jacobian `log_x`.
/// Returns `(log_pi(log_x), d/d(log_x) log_pi)`.
#[inline]
pub fn log_half_cauchy_lpdf_grad(log_x: f64, scale: f64) -> (f64, f64) {
    let x = log_x.exp();
    let r = x / scale;
    let denom = 1.0 + r * r;
    let lp = (2.0 / (PI * scale)).ln() - denom.ln() + log_x;
    let g = 1.0 - (2.0 * r * r) / denom;
    (lp, g)
}

/// Half-Normal(0, scale) on `x = exp(log_x)` with log-Jacobian `log_x`.
#[inline]
pub fn log_half_normal_lpdf_grad(log_x: f64, scale: f64) -> (f64, f64) {
    let x = log_x.exp();
    let r = x / scale;
    let lp = (2.0 / PI).sqrt().ln() - scale.ln() - 0.5 * r * r + log_x;
    let g = 1.0 - r * r;
    (lp, g)
}

/// Lanczos approximation to `ln(Gamma(z))` for `z > 0`.
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let s = (PI * z).sin();
        return PI.ln() - s.abs().ln() - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Log-density of `Normal(mu, sigma^2)` with respect to `mu` and `log_sigma` (both unconstrained).
/// Returns `(lp, d_lp/d_x, d_lp/d_mu, d_lp/d_log_sigma)`.
#[inline]
pub fn normal_obs_grad(x: f64, mu: f64, log_sigma: f64) -> (f64, f64, f64, f64) {
    let sigma = log_sigma.exp();
    let inv_s = 1.0 / sigma;
    let z = (x - mu) * inv_s;
    let lp = -0.5 * z * z - log_sigma - 0.5 * (2.0 * PI).ln();
    let gx = -z * inv_s;
    let gmu = z * inv_s;
    let gls = z * z - 1.0;
    (lp, gx, gmu, gls)
}

/// Inverse-logit `sigma(z)` and its log-Jacobian `log(sigma(z) * (1 - sigma(z)))`, plus derivative of log-Jacobian wrt `z`.
/// For `theta = lo + (hi - lo) * sigmoid(z)`.
#[inline]
pub fn logistic_transform_grad(z: f64, lo: f64, hi: f64) -> (f64, f64, f64, f64) {
    let s = sigmoid(z);
    let ds_dz = s * (1.0 - s);
    let val = lo + (hi - lo) * s;
    let dval_dz = (hi - lo) * ds_dz;
    let log_jac = (hi - lo).ln() + (-softplus(-z)) + (-softplus(z));
    let dlogjac_dz = 1.0 - 2.0 * s;
    (val, dval_dz, log_jac, dlogjac_dz)
}

/// Cholesky `L` (lower triangular, row-major `d x d`) of an SPD matrix `A`.
pub fn cholesky(a: &[f64], d: usize) -> Vec<f64> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = a[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                l[i * d + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    l
}

/// Solve `L y = b` (forward substitution) and `L^T x = y` (back substitution) for `A x = b` where `A = L L^T`.
pub fn cholesky_solve(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0; d];
    for i in 0..d {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * d + j] * y[j];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0.0; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for j in (i + 1)..d {
            s -= l[j * d + i] * x[j];
        }
        x[i] = s / l[i * d + i];
    }
    x
}

/// Build a deterministic orthogonal `d x d` matrix via Householder/Gram-Schmidt on seeded normal entries.
pub fn seeded_orthogonal(seed: u64, d: usize) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    let mut q = vec![0.0; d * d];
    for col in 0..d {
        for row in 0..d {
            q[row * d + col] = rng.next_normal();
        }
        for prev in 0..col {
            let mut dot = 0.0;
            for row in 0..d {
                dot += q[row * d + col] * q[row * d + prev];
            }
            for row in 0..d {
                q[row * d + col] -= dot * q[row * d + prev];
            }
        }
        let norm: f64 = (0..d)
            .map(|row| q[row * d + col].powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        for row in 0..d {
            q[row * d + col] /= norm;
        }
    }
    q
}
