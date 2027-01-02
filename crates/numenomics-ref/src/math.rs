//! Self-contained textbook math & distribution log-density routines for `numenomics-ref`.
//!
//! Zero kernels shared with `numenomics-ir`, `numenomics-kernels`, `numenomics-core`, or `faer`.

use numenomics_model::{DistFamily, FaultKind, Outcome, SourceSpan};
use std::f64::consts::{LN_2, PI};

/// Numerically stable `log(exp(a) + exp(b))`.
#[must_use]
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + (-(a - b).abs()).exp().ln_1p()
}

/// Numerically stable `log(sum_i exp(xs[i]))`.
#[must_use]
pub fn log_sum_exp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let (mut max_idx, mut m) = (0, xs[0]);
    for (i, &x) in xs.iter().enumerate().skip(1) {
        if x > m || x.is_nan() {
            max_idx = i;
            m = x;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut s_rest = 0.0;
    for (i, &x) in xs.iter().enumerate() {
        if i != max_idx {
            s_rest += (x - m).exp();
        }
    }
    m + s_rest.ln_1p()
}

/// Numerically stable `log(1 + exp(x))`.
#[must_use]
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Logistic sigmoid `1 / (1 + exp(-x))`.
#[must_use]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Natural log of the Gamma function `ln Γ(z)` for `z > 0` via Lanczos approximation (`g = 7, n = 9`).
#[must_use]
#[allow(clippy::excessive_precision)]
pub fn lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if (z - 1.0).abs() == 0.0 || (z - 2.0).abs() == 0.0 {
        return 0.0;
    }
    if z < 0.5 {
        // Reflection formula: Γ(z)Γ(1-z) = π / sin(πz)
        let sin_val = (PI * z).sin();
        return PI.ln() - sin_val.abs().ln() - lgamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        #[allow(clippy::cast_precision_loss)]
        let denom = zm1 + (i as f64);
        x += c / denom;
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Overflow- and cancellation-safe `ln(1 + num / den)` for `num > 0, den > 0`.
fn log1p_ratio(num: f64, den: f64) -> f64 {
    if num > den {
        num.ln() - den.ln() + (den / num).ln_1p()
    } else {
        (num / den).ln_1p()
    }
}

/// Overflow- and cancellation-safe `ln(mu * phi / (mu + phi))` for `mu > 0, phi > 0`.
fn log_harmonic_sum(mu: f64, phi: f64) -> f64 {
    if mu > phi {
        phi.ln() - (phi / mu).ln_1p()
    } else {
        mu.ln() - (mu / phi).ln_1p()
    }
}

/// Overflow- and underflow-safe `-log P(Y = 0) = phi * ln(1 + mu / phi)` for `NegBinomial2`.
fn nb2_neg_log_p0(mu: f64, phi: f64) -> f64 {
    if mu <= 1e-16 * phi {
        mu
    } else {
        phi * log1p_ratio(mu, phi)
    }
}

/// Exact rising-factorial residual `lgamma(x + phi) - lgamma(phi) - x * ln(phi)` for integer
/// `x >= 0` in the large-`phi` regime (`phi > 1e5 * x.max(1.0)`).
fn nb2_rising_factorial_residual(x: f64, phi: f64) -> f64 {
    if x <= 1.0 {
        return 0.0;
    }
    if x <= 64.0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = x as u32;
        let mut acc = 0.0_f64;
        for j in 1..n {
            acc += (f64::from(j) / phi).ln_1p();
        }
        return acc;
    }
    let a = (x - 1.0) / phi;
    let t1 = 0.5 * x * a;
    let x_over_phi = x / phi;
    let c2 = (2.0 * x_over_phi - 1.0 / phi) / 6.0;
    let c3 = x_over_phi * (a / 6.0);
    t1 * (1.0 - c2 + c3)
}

/// Overflow- and cancellation-safe `NegBinomial2` log-PMF for integer `x >= 0`, `mu > 0`, `phi > 0`.
fn nb2_log_pmf(x: f64, mu: f64, phi: f64, log_p0: f64) -> f64 {
    if x == 0.0 {
        return log_p0;
    }
    if phi > 1e5 * x.max(1.0) {
        nb2_rising_factorial_residual(x, phi) - lgamma(x + 1.0)
            + x * log_harmonic_sum(mu, phi)
            + log_p0
    } else {
        (lgamma(x + phi) - lgamma(phi)) - lgamma(x + 1.0) - x * log1p_ratio(phi, mu) + log_p0
    }
}

/// Tolerance shared across `numenomics-ref`, `numenomics-lower`, and `numenomics-passes`
/// bijectors for structured matrix supports (`Spd`, `CholCorr`).
pub const MATRIX_SUPPORT_TOL: f64 = 1e-6;

/// Validates that `mat` (`k x k` row-major) is symmetric positive definite within
/// [`MATRIX_SUPPORT_TOL`] (relative to `1 + max(|a|, |b|)`), symmetrizing accepted nearly-symmetric
/// entries via `f64::midpoint` before Cholesky factorization (matching `VarBijector::Spd`).
#[must_use]
pub fn is_valid_spd_matrix(k: usize, mat: &[f64]) -> bool {
    if k == 0 || mat.len() != k * k || mat.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut sym = vec![0.0_f64; k * k];
    for i in 0..k {
        sym[i * k + i] = mat[i * k + i];
        for j in (i + 1)..k {
            let a = mat[i * k + j];
            let b = mat[j * k + i];
            let scale = 1.0 + a.abs().max(b.abs());
            if (a - b).abs() > MATRIX_SUPPORT_TOL * scale {
                return false;
            }
            let mid = f64::midpoint(a, b);
            sym[i * k + j] = mid;
            sym[j * k + i] = mid;
        }
    }
    cholesky_lower(k, &sym).is_some()
}

/// Validates that `mat` (`k x k` row-major) is a Cholesky correlation factor: finite, strictly
/// positive diagonal, upper-triangle entries `<= MATRIX_SUPPORT_TOL`, and each row's L2 norm
/// within [`MATRIX_SUPPORT_TOL`] of `1.0` (matching `VarBijector::CholCorr`).
#[must_use]
pub fn is_valid_chol_corr_matrix(k: usize, mat: &[f64]) -> bool {
    if k == 0 || mat.len() != k * k {
        return false;
    }
    for (i, row) in mat.chunks_exact(k).enumerate() {
        if row.iter().any(|v| !v.is_finite())
            || row[i] <= 0.0
            || row[i + 1..].iter().any(|&v| v.abs() > MATRIX_SUPPORT_TOL)
        {
            return false;
        }
        let norm = row[..=i].iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
        if !norm.is_finite() || (norm - 1.0).abs() > MATRIX_SUPPORT_TOL {
            return false;
        }
    }
    true
}

/// Textbook lower-triangular Cholesky factorization `A = L L^T` for an `n × n` row-major matrix.
///
/// Returns `None` if `A` is not symmetric positive definite or contains non-finite values.
#[must_use]
pub fn cholesky_lower(n: usize, a: &[f64]) -> Option<Vec<f64>> {
    if a.len() != n * n {
        return None;
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            if !sum.is_finite() {
                return None;
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Forward substitution solving `L y = b` for lower-triangular `n × n` matrix `L`.
#[must_use]
pub fn solve_lower(n: usize, l: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    if l.len() != n * n || b.len() != n {
        return None;
    }
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let diag = l[i * n + i];
        if diag.abs() <= 0.0 || !diag.is_finite() {
            return None;
        }
        let mut sum = b[i];
        for j in 0..i {
            sum -= l[i * n + j] * y[j];
        }
        y[i] = sum / diag;
    }
    Some(y)
}

/// Overflow-free `ln(1 + z^2)` for Cauchy log-densities (pudding `cauchy_log1p_large_z_recip`).
#[inline]
fn log1p_sq(z: f64) -> f64 {
    let az = z.abs();
    if az > 1e50 {
        let inv = 1.0 / az;
        2.0 * az.ln() + (inv * inv).ln_1p()
    } else {
        (az * az).ln_1p()
    }
}

/// Overflow-free `ln(1 + z^2 / nu)` for `nu > 0` (pudding `studentT_log1p_large_z_sqrt`).
#[inline]
fn log1p_sq_div(z: f64, nu: f64) -> f64 {
    let az = z.abs();
    let s = nu.sqrt();
    if az > 1e50 * s {
        let t = s / az;
        2.0 * az.ln() - nu.ln() + (t * t).ln_1p()
    } else {
        let r = az / s;
        (r * r).ln_1p()
    }
}

/// Evaluates the exact normalized textbook log-density of a scalar distribution.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn scalar_dist_logp(family: DistFamily, x: f64, args: &[f64], site: SourceSpan) -> Outcome {
    if !x.is_finite() || args.iter().any(|a| !a.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: format!("non-finite input to `{}`", family.as_str()),
        };
    }

    let val = match family {
        DistFamily::Normal => {
            let (mu, sigma) = (args[0], args[1]);
            if sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - mu) / sigma;
            -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
        }
        DistFamily::HalfNormal => {
            let sigma = args[0];
            if x <= 0.0 || sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = x / sigma;
            LN_2 - 0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
        }
        DistFamily::StudentT => {
            let (nu, mu, sigma) = (args[0], args[1], args[2]);
            if nu <= 0.0 || sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - mu) / sigma;
            let half_nu_p1 = f64::midpoint(nu, 1.0);
            lgamma(half_nu_p1)
                - lgamma(0.5 * nu)
                - 0.5 * (nu * PI).ln()
                - sigma.ln()
                - half_nu_p1 * log1p_sq_div(z, nu)
        }
        DistFamily::HalfStudentT => {
            let (nu, sigma) = (args[0], args[1]);
            if x <= 0.0 || nu <= 0.0 || sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = x / sigma;
            let half_nu_p1 = f64::midpoint(nu, 1.0);
            LN_2 + lgamma(half_nu_p1)
                - lgamma(0.5 * nu)
                - 0.5 * (nu * PI).ln()
                - sigma.ln()
                - half_nu_p1 * log1p_sq_div(z, nu)
        }
        DistFamily::Cauchy => {
            let (loc, scale) = (args[0], args[1]);
            if scale <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - loc) / scale;
            -PI.ln() - scale.ln() - log1p_sq(z)
        }
        DistFamily::HalfCauchy => {
            let scale = args[0];
            if x <= 0.0 || scale <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = x / scale;
            LN_2 - PI.ln() - scale.ln() - log1p_sq(z)
        }
        DistFamily::Exponential => {
            let rate = args[0];
            if x <= 0.0 || rate <= 0.0 {
                return Outcome::OutsideSupport;
            }
            rate.ln() - rate * x
        }
        DistFamily::Gamma => {
            let (alpha, beta) = (args[0], args[1]);
            if x <= 0.0 || alpha <= 0.0 || beta <= 0.0 {
                return Outcome::OutsideSupport;
            }
            alpha * beta.ln() - lgamma(alpha) + (alpha - 1.0) * x.ln() - beta * x
        }
        DistFamily::InvGamma => {
            let (alpha, beta) = (args[0], args[1]);
            if x <= 0.0 || alpha <= 0.0 || beta <= 0.0 {
                return Outcome::OutsideSupport;
            }
            alpha * beta.ln() - lgamma(alpha) - (alpha + 1.0) * x.ln() - beta / x
        }
        DistFamily::Beta => {
            let (alpha, beta) = (args[0], args[1]);
            if x <= 0.0 || x >= 1.0 || alpha <= 0.0 || beta <= 0.0 {
                return Outcome::OutsideSupport;
            }
            lgamma(alpha + beta) - lgamma(alpha) - lgamma(beta)
                + (alpha - 1.0) * x.ln()
                + (beta - 1.0) * (-x).ln_1p()
        }
        DistFamily::Uniform => {
            let (lo, hi) = (args[0], args[1]);
            if hi <= lo || x < lo || x > hi {
                return Outcome::OutsideSupport;
            }
            -(hi - lo).ln()
        }
        DistFamily::LogNormal => {
            let (mu, sigma) = (args[0], args[1]);
            if x <= 0.0 || sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let lx = x.ln();
            let z = (lx - mu) / sigma;
            -lx - 0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
        }
        DistFamily::Bernoulli => {
            let p = args[0];
            if p <= 0.0 || p >= 1.0 {
                return Outcome::OutsideSupport;
            }
            if (x - 1.0).abs() < 1e-12 {
                p.ln()
            } else if x.abs() < 1e-12 {
                (-p).ln_1p()
            } else {
                return Outcome::OutsideSupport;
            }
        }
        DistFamily::BernoulliLogit => {
            let eta = args[0];
            if (x - 1.0).abs() < 1e-12 {
                -softplus(-eta)
            } else if x.abs() < 1e-12 {
                -softplus(eta)
            } else {
                return Outcome::OutsideSupport;
            }
        }
        DistFamily::Binomial => {
            let (n, p) = (args[0], args[1]);
            if p <= 0.0 || p >= 1.0 || n < 0.0 || x < 0.0 || x > n {
                return Outcome::OutsideSupport;
            }
            lgamma(n + 1.0) - lgamma(x + 1.0) - lgamma(n - x + 1.0)
                + x * p.ln()
                + (n - x) * (-p).ln_1p()
        }
        DistFamily::BinomialLogit => {
            let (n, eta) = (args[0], args[1]);
            if n < 0.0 || x < 0.0 || x > n {
                return Outcome::OutsideSupport;
            }
            lgamma(n + 1.0) - lgamma(x + 1.0) - lgamma(n - x + 1.0)
                + x * (-softplus(-eta))
                + (n - x) * (-softplus(eta))
        }
        DistFamily::Poisson => {
            let lam = args[0];
            if lam <= 0.0 || x < 0.0 {
                return Outcome::OutsideSupport;
            }
            x * lam.ln() - lam - lgamma(x + 1.0)
        }
        DistFamily::PoissonLog => {
            let eta = args[0];
            if x < 0.0 {
                return Outcome::OutsideSupport;
            }
            x * eta - eta.exp() - lgamma(x + 1.0)
        }
        DistFamily::Weibull
        | DistFamily::ScaledInvChiSquare
        | DistFamily::NegBinomial2
        | DistFamily::NegBinomial2Log
        | DistFamily::BetaBinomial
        | DistFamily::BetaBinomialLogit
        | DistFamily::BetaPrime
        | DistFamily::Laplace
        | DistFamily::Kumaraswamy
        | DistFamily::Frechet
        | DistFamily::Gompertz
        | DistFamily::SkewNormal
        | DistFamily::ShiftedLogNormal
        | DistFamily::ExGaussian
        | DistFamily::AsymLaplace
        | DistFamily::InvGaussian
        | DistFamily::GenExtremeValue
        | DistFamily::VonMises
        | DistFamily::Wiener
        | DistFamily::Pareto
        | DistFamily::BetaProportion
        | DistFamily::Logistic
        | DistFamily::Gumbel
        | DistFamily::ZeroInflatedPoisson
        | DistFamily::ZeroInflatedNegBinomial
        | DistFamily::HurdlePoisson
        | DistFamily::HurdleNegBinomial => return scalar_dist_ext_logp(family, x, args, site),
        _ => {
            return Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("`{}` is a multivariate distribution", family.as_str()),
            };
        }
    };

    check_finite_logp(val, family.as_str(), site)
}

fn check_finite_logp(val: f64, label: &str, site: SourceSpan) -> Outcome {
    if val.is_finite() {
        Outcome::Finite(val)
    } else {
        Outcome::Fault {
            site,
            kind: if val.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: format!("non-finite log-density in `{label}`"),
        }
    }
}

fn is_integer_valued(x: f64) -> bool {
    x.is_finite() && x.fract() == 0.0
}

/// Cancellation-free `ln(x / m)` for `x >= m > 0`: uses `ln1p((x - m) / m)` when
/// `x < 2 * m` to avoid catastrophic cancellation near the lower bound `m`, and
/// `ln(x) - ln(m)` otherwise to avoid overflow when `x >> m`.
#[inline]
fn pareto_log_ratio(x: f64, m: f64) -> f64 {
    if x < 2.0 * m {
        ((x - m) / m).ln_1p()
    } else {
        x.ln() - m.ln()
    }
}

/// Cancellation-free multivariate Student-t log normalizing constant
/// `ln Gamma((nu + d)/2) - ln Gamma(nu/2) - (d/2) * ln(nu * pi)` for `nu > 0, d >= 1`.
///
/// Decomposes into `-0.5 * d * ln(2 * pi) + R(nu, d)` where
/// `R(nu, d) = ln Gamma((nu + d)/2) - ln Gamma(nu/2) - (d/2) * ln(nu / 2)`:
/// - Even `d = 2m`: exact telescoping sum `sum_{k=1}^{m-1} ln1p(2k / nu)` (zero for `d = 2`).
/// - Odd `d = 2m + 1`: `R(nu, 1) + sum_{k=0}^{m-1} ln1p((2k + 1) / nu)`, where `R(nu, 1)`
///   uses direct `lgamma` for `nu < 100` and the 4-term Stirling asymptotic series in
///   `t = 2 / nu` (`-t/8 + t^3/192 - t^5/640 + 17*t^7/14336`, error `< 3e-14` at `nu = 100`,
///   `< 1e-16` for `nu >= 200`) for `nu >= 100`.
#[inline]
fn mv_student_t_log_norm_const(nu: f64, d: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let d_f = d as f64;
    let base = -0.5 * d_f * (2.0 * PI).ln();
    let m = d / 2;
    let ratio = if d.is_multiple_of(2) {
        let mut s = 0.0_f64;
        for k in 1..m {
            #[allow(clippy::cast_precision_loss)]
            let num = (2 * k) as f64;
            s += (num / nu).ln_1p();
        }
        s
    } else {
        let r1 = if nu >= 100.0 {
            let t = 2.0 / nu;
            let t2 = t * t;
            t * (-0.125 + t2 * (1.0 / 192.0 + t2 * (-1.0 / 640.0 + t2 * (17.0 / 14336.0))))
        } else {
            let half_nu = 0.5 * nu;
            lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * half_nu.ln()
        };
        let mut s = r1;
        for k in 0..m {
            #[allow(clippy::cast_precision_loss)]
            let num = (2 * k + 1) as f64;
            s += (num / nu).ln_1p();
        }
        s
    };
    base + ratio
}

/// Overflow-free `ln(1 + ||z||_2^2 / nu)` for `nu > 0` by scaling `z` by `max_i |z_i|`.
#[inline]
fn mv_student_t_log1p_quad_div(z: &[f64], nu: f64) -> f64 {
    let max_abs = z.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return 0.0;
    }
    if max_abs <= 1e100 && nu >= 1e-100 {
        let quad: f64 = z.iter().map(|&v| v * v).sum();
        return (quad / nu).ln_1p();
    }
    let scaled_sq: f64 = z
        .iter()
        .map(|&v| {
            let s = v / max_abs;
            s * s
        })
        .sum();
    let sqrt_nu = nu.sqrt();
    let t = sqrt_nu / max_abs;
    if t > 1e-50 {
        (scaled_sq / (t * t)).ln_1p()
    } else {
        2.0 * max_abs.ln() + scaled_sq.ln() - nu.ln() + (t * t / scaled_sq).ln_1p()
    }
}

/// Extended scalar distributions added in Gate 5a.
#[allow(clippy::too_many_lines)]
fn scalar_dist_ext_logp(family: DistFamily, x: f64, args: &[f64], site: SourceSpan) -> Outcome {
    let val = match family {
        DistFamily::Weibull => {
            let (alpha, sigma) = (args[0], args[1]);
            if x <= 0.0 || alpha <= 0.0 || sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let r = x / sigma;
            alpha.ln() - sigma.ln() + (alpha - 1.0) * r.ln() - r.powf(alpha)
        }
        DistFamily::ScaledInvChiSquare => {
            let (nu, s) = (args[0], args[1]);
            if x <= 0.0 || nu <= 0.0 || s <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let half_nu = 0.5 * nu;
            half_nu * half_nu.ln() - lgamma(half_nu) + nu * s.ln()
                - (half_nu + 1.0) * x.ln()
                - 0.5 * nu * s * s / x
        }
        DistFamily::NegBinomial2 => {
            let (mu, phi) = (args[0], args[1]);
            if x < 0.0 || !is_integer_valued(x) || mu < 0.0 || phi <= 0.0 {
                return Outcome::OutsideSupport;
            }
            if mu.to_bits() == 0.0_f64.to_bits() || mu.to_bits() == (-0.0_f64).to_bits() {
                return if x.abs() < 1e-12 {
                    Outcome::Finite(0.0)
                } else {
                    Outcome::OutsideSupport
                };
            }
            let log_p0 = -nb2_neg_log_p0(mu, phi);
            nb2_log_pmf(x, mu, phi, log_p0)
        }
        DistFamily::NegBinomial2Log => {
            let (eta, phi) = (args[0], args[1]);
            if x < 0.0 || !is_integer_valued(x) || phi <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let log_phi = phi.ln();
            let diff = eta - log_phi;
            let log_p0 = if diff <= -37.0 {
                -eta.exp()
            } else {
                -phi * softplus(diff)
            };
            if x == 0.0 {
                log_p0
            } else if phi > 1e5 * x.max(1.0) {
                let log_harm = if eta > log_phi {
                    log_phi - softplus(log_phi - eta)
                } else {
                    eta - softplus(diff)
                };
                nb2_rising_factorial_residual(x, phi) - lgamma(x + 1.0) + x * log_harm + log_p0
            } else {
                let denom = log_sum_exp(&[eta, log_phi]);
                (lgamma(x + phi) - lgamma(phi)) - lgamma(x + 1.0) + x * (eta - denom) + log_p0
            }
        }
        DistFamily::BetaBinomial => {
            let (n, alpha, beta) = (args[0], args[1], args[2]);
            if n < 0.0
                || !is_integer_valued(n)
                || x < 0.0
                || x > n
                || !is_integer_valued(x)
                || alpha <= 0.0
                || beta <= 0.0
            {
                return Outcome::OutsideSupport;
            }
            lgamma(n + 1.0) - lgamma(x + 1.0) - lgamma(n - x + 1.0)
                + lgamma(x + alpha)
                + lgamma(n - x + beta)
                - lgamma(n + alpha + beta)
                + lgamma(alpha + beta)
                - lgamma(alpha)
                - lgamma(beta)
        }
        DistFamily::BetaBinomialLogit => {
            let (n, eta, phi) = (args[0], args[1], args[2]);
            if phi <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let alpha = (-softplus(-eta)).exp() * phi;
            let beta = (-softplus(eta)).exp() * phi;
            return scalar_dist_ext_logp(DistFamily::BetaBinomial, x, &[n, alpha, beta], site);
        }
        DistFamily::BetaPrime => {
            let (alpha, beta) = (args[0], args[1]);
            if x <= 0.0 || alpha <= 0.0 || beta <= 0.0 {
                return Outcome::OutsideSupport;
            }
            (alpha - 1.0) * x.ln() - (alpha + beta) * x.ln_1p() + lgamma(alpha + beta)
                - lgamma(alpha)
                - lgamma(beta)
        }
        DistFamily::Laplace => {
            let (mu, b) = (args[0], args[1]);
            if b <= 0.0 {
                return Outcome::OutsideSupport;
            }
            -(2.0 * b).ln() - (x - mu).abs() / b
        }
        DistFamily::Kumaraswamy => {
            let (a, b) = (args[0], args[1]);
            if x <= 0.0 || x >= 1.0 || a <= 0.0 || b <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let lx = x.ln();
            a.ln() + b.ln() + (a - 1.0) * lx + (b - 1.0) * log_diff_exp(0.0, a * lx)
        }
        DistFamily::Frechet => {
            let (alpha, sigma) = (args[0], args[1]);
            if x <= 0.0 || alpha <= 0.0 || sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let r = x / sigma;
            alpha.ln() - sigma.ln() - (alpha + 1.0) * r.ln() - r.powf(-alpha)
        }
        DistFamily::Gompertz => {
            let (eta, b) = (args[0], args[1]);
            if x <= 0.0 || eta <= 0.0 || b <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let bx = b * x;
            b.ln() + eta.ln() + bx - eta * bx.exp_m1()
        }
        DistFamily::SkewNormal => {
            let (xi, omega, alpha) = (args[0], args[1], args[2]);
            if omega <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - xi) / omega;
            LN_2 - 0.5 * (2.0 * PI).ln() - omega.ln() - 0.5 * z * z + std_normal_lcdf(alpha * z)
        }
        DistFamily::ShiftedLogNormal => {
            let (mu, sigma, ndt) = (args[0], args[1], args[2]);
            if x <= ndt || sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let d = x - ndt;
            let ld = d.ln();
            let z = (ld - mu) / sigma;
            -ld - 0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
        }
        DistFamily::Pareto => {
            let (m, alpha) = (args[0], args[1]);
            if x < m || m <= 0.0 || alpha <= 0.0 {
                return Outcome::OutsideSupport;
            }
            alpha.ln() - m.ln() - (alpha + 1.0) * pareto_log_ratio(x, m)
        }
        DistFamily::BetaProportion => {
            let (mu, kappa) = (args[0], args[1]);
            if x <= 0.0 || x >= 1.0 || mu <= 0.0 || mu >= 1.0 || kappa <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let alpha = mu * kappa;
            let beta = (1.0 - mu) * kappa;
            lgamma(kappa) - lgamma(alpha) - lgamma(beta)
                + (alpha - 1.0) * x.ln()
                + (beta - 1.0) * (-x).ln_1p()
        }
        DistFamily::Logistic => {
            let (mu, s) = (args[0], args[1]);
            if s <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let az = ((x - mu) / s).abs();
            -s.ln() - az - 2.0 * softplus(-az)
        }
        DistFamily::Gumbel => {
            let (mu, beta) = (args[0], args[1]);
            if beta <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - mu) / beta;
            let exp_neg_z = (-z).exp();
            if !exp_neg_z.is_finite() {
                return Outcome::OutsideSupport;
            }
            -(z + exp_neg_z) - beta.ln()
        }
        DistFamily::ZeroInflatedPoisson => {
            let (theta, lambda) = (args[0], args[1]);
            if x < 0.0 || !is_integer_valued(x) || theta <= 0.0 || theta >= 1.0 || lambda <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let log_1m_theta = (-theta).ln_1p();
            if x == 0.0 {
                log_add_exp(theta.ln(), log_1m_theta - lambda)
            } else {
                log_1m_theta + x * lambda.ln() - lambda - lgamma(x + 1.0)
            }
        }
        DistFamily::ZeroInflatedNegBinomial => {
            let (theta, mu, phi) = (args[0], args[1], args[2]);
            if x < 0.0
                || !is_integer_valued(x)
                || theta <= 0.0
                || theta >= 1.0
                || mu <= 0.0
                || phi <= 0.0
            {
                return Outcome::OutsideSupport;
            }
            let log_1m_theta = (-theta).ln_1p();
            let log_p0 = -nb2_neg_log_p0(mu, phi);
            if x == 0.0 {
                log_add_exp(theta.ln(), log_1m_theta + log_p0)
            } else {
                log_1m_theta + nb2_log_pmf(x, mu, phi, log_p0)
            }
        }
        DistFamily::HurdlePoisson => {
            let (theta, lambda) = (args[0], args[1]);
            if x < 0.0 || !is_integer_valued(x) || theta <= 0.0 || theta >= 1.0 || lambda <= 0.0 {
                return Outcome::OutsideSupport;
            }
            if x == 0.0 {
                theta.ln()
            } else {
                let log_1m_p0 = log1mexp_neg(lambda);
                (-theta).ln_1p() + x * lambda.ln() - lambda - lgamma(x + 1.0) - log_1m_p0
            }
        }
        DistFamily::HurdleNegBinomial => {
            let (theta, mu, phi) = (args[0], args[1], args[2]);
            if x < 0.0
                || !is_integer_valued(x)
                || theta <= 0.0
                || theta >= 1.0
                || mu <= 0.0
                || phi <= 0.0
            {
                return Outcome::OutsideSupport;
            }
            if x == 0.0 {
                theta.ln()
            } else {
                let neg_log_p0 = nb2_neg_log_p0(mu, phi);
                let log_1m_p0 = log1mexp_neg(neg_log_p0);
                (-theta).ln_1p() + (nb2_log_pmf(x, mu, phi, -neg_log_p0) - log_1m_p0)
            }
        }
        DistFamily::ExGaussian => {
            let (mu, sigma, beta) = (args[0], args[1], args[2]);
            if sigma <= 0.0 || beta <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - mu) / sigma;
            let k = sigma / beta;
            let u = (k - z) * std::f64::consts::FRAC_1_SQRT_2;
            if u >= 0.0 {
                -(2.0 * beta).ln() - 0.5 * z * z + erfcx_fn(u).ln()
            } else {
                -beta.ln() + 0.5 * k * k - k * z + std_normal_lcdf(z - k)
            }
        }
        DistFamily::AsymLaplace => {
            let (mu, sigma, p) = (args[0], args[1], args[2]);
            if sigma <= 0.0 || p <= 0.0 || p >= 1.0 {
                return Outcome::OutsideSupport;
            }
            let u = x - mu;
            let rho = if u < 0.0 { u * (p - 1.0) } else { u * p };
            p.ln() + (-p).ln_1p() - sigma.ln() - rho / sigma
        }
        DistFamily::InvGaussian => {
            let (mu, lambda) = (args[0], args[1]);
            if x <= 0.0 || mu <= 0.0 || lambda <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let diff = x - mu;
            0.5 * (lambda.ln() - (2.0 * PI).ln() - 3.0 * x.ln())
                - lambda * diff * diff / (2.0 * mu * mu * x)
        }
        DistFamily::GenExtremeValue => {
            let (mu, sigma, xi) = (args[0], args[1], args[2]);
            if sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - mu) / sigma;
            if xi.abs() < 1e-8 {
                -sigma.ln() - z - (-z).exp()
            } else {
                let t = 1.0 + xi * z;
                if t <= 0.0 {
                    return Outcome::OutsideSupport;
                }
                let lt = t.ln();
                -sigma.ln() - (1.0 + 1.0 / xi) * lt - (-lt / xi).exp()
            }
        }
        DistFamily::VonMises => {
            let (mu, kappa) = (args[0], args[1]);
            if kappa < 0.0 {
                return Outcome::OutsideSupport;
            }
            -(2.0 * PI).ln() - log_bessel_i0(kappa) + kappa * (x - mu).cos()
        }
        DistFamily::Wiener => {
            return wiener_logp(x, args[0], args[1], args[2], args[3], site);
        }
        _ => {
            return Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("unexpected extended scalar dist `{}`", family.as_str()),
            };
        }
    };

    check_finite_logp(val, family.as_str(), site)
}

/// Evaluates the exact normalized upper-boundary Wiener first-passage time log-density
/// `wiener(y; alpha, tau, beta, delta)` (matching Stan's `wiener_lpdf`) using the
/// Navarro & Fuss (2009) small-time / large-time series switching with cancellation-free
/// `expm1` pairing and exact `sin(k * pi * (1 - w))` reflection for `w > 0.5`.
///
/// For the lower-boundary first-passage time density, evaluate
/// `wiener_logp(y, alpha, tau, 1.0 - beta, -delta, site)`.
#[must_use]
pub fn wiener_logp(
    y: f64,
    alpha: f64,
    tau: f64,
    beta: f64,
    delta: f64,
    site: SourceSpan,
) -> Outcome {
    if !y.is_finite()
        || !alpha.is_finite()
        || !tau.is_finite()
        || !beta.is_finite()
        || !delta.is_finite()
    {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to `wiener`".into(),
        };
    }
    if alpha <= 0.0 || tau <= 0.0 || beta <= 0.0 || beta >= 1.0 || y <= tau {
        return Outcome::OutsideSupport;
    }

    let elapsed = y - tau;
    let t_star = elapsed / (alpha * alpha);
    let w = 1.0 - beta; // Upper boundary parameterization (Stan convention).

    let Some(log_f0) = wiener_f0_log(t_star, w) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "failed to evaluate Wiener series".into(),
        };
    };

    let logp = log_f0 + delta * alpha * w - 0.5 * delta * delta * elapsed - 2.0 * alpha.ln();
    check_finite_logp(logp, "wiener", site)
}

/// Evaluates `ln f_0(t_star | w)` where `f_0` is the zero-drift unit-boundary
/// first-passage density at the lower boundary starting from `w in (0, 1)`.
fn wiener_f0_log(t_star: f64, w: f64) -> Option<f64> {
    if t_star < 0.2 {
        wiener_f0_small_log(t_star, w)
    } else {
        wiener_f0_large_log(t_star, w)
    }
}

fn wiener_f0_small_log(t_star: f64, w: f64) -> Option<f64> {
    let pref = -0.5 * (2.0 * PI).ln() - 1.5 * t_star.ln();
    let base = w * w / (2.0 * t_star);
    let total = if w <= 0.5 {
        let mut acc = w;
        for k in 1..=300 {
            let offset = 2.0 * f64::from(k);
            let shifted_neg = offset - w;
            let log_ratio = (w * w - shifted_neg * shifted_neg) / (2.0 * t_star);
            if log_ratio < -50.0 {
                break;
            }
            let eps = 2.0 * offset * w / t_star;
            let pair = (offset + w) * (-eps).exp_m1() + 2.0 * w;
            acc += log_ratio.exp() * pair;
        }
        acc
    } else {
        let one_minus_w = 1.0 - w;
        let delta0 = 2.0 * one_minus_w / t_star;
        let mut acc = w * (-(-delta0).exp_m1()) - 2.0 * one_minus_w * (-delta0).exp();
        for k in 1..=300 {
            let kf = f64::from(k);
            let upper = w + 2.0 * kf;
            let log_ratio = (w * w - upper * upper) / (2.0 * t_star);
            if log_ratio < -50.0 {
                break;
            }
            let dk = 2.0 * one_minus_w * (2.0 * kf + 1.0) / t_star;
            let pair = upper * (-(-dk).exp_m1()) - 2.0 * one_minus_w * (-dk).exp();
            acc += log_ratio.exp() * pair;
        }
        acc
    };

    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let val = pref - base + total.ln();
    val.is_finite().then_some(val)
}

fn wiener_f0_large_log(t_star: f64, w: f64) -> Option<f64> {
    let base = 0.5 * PI * PI * t_star;
    let one_minus_w = 1.0 - w;
    let mut peak_log = 0.0_f64;
    let mut total = 0.0_f64;
    for k in 1..=500 {
        let kf = f64::from(k);
        let exponent = -0.5 * (kf * kf - 1.0) * PI * PI * t_star;
        let log_env = kf.ln() + exponent;
        if log_env > peak_log {
            peak_log = log_env;
        } else if log_env - peak_log < -45.0 {
            break;
        }
        let sin_term = if w <= 0.5 {
            (kf * PI * w).sin()
        } else {
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            sign * (kf * PI * one_minus_w).sin()
        };
        total += kf * sin_term * exponent.exp();
    }
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let val = PI.ln() - base + total.ln();
    val.is_finite().then_some(val)
}

/// Evaluates the exact right-censored two-boundary Wiener first-passage log-survival
/// `wiener_lccdf(y, alpha, tau, beta, delta) = ln P(T > y)` (Lean `NumenomicsPPL.WienerSurvival`).
///
/// # Domain convention
/// - Requires `alpha > 0`, `tau >= 0`, `0 < beta < 1`, and finite inputs.
/// - When `y <= tau`, no boundary crossing can occur before `tau`, so `P(T > y) = 1`
///   and `ln S(y) = 0.0`.
#[must_use]
pub fn wiener_lccdf_logp(
    y: f64,
    alpha: f64,
    tau: f64,
    beta: f64,
    delta: f64,
    site: SourceSpan,
) -> Outcome {
    if !y.is_finite()
        || !alpha.is_finite()
        || !tau.is_finite()
        || !beta.is_finite()
        || !delta.is_finite()
    {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to `wiener_lccdf`".into(),
        };
    }
    if alpha <= 0.0 || tau < 0.0 || beta <= 0.0 || beta >= 1.0 {
        return Outcome::OutsideSupport;
    }
    let elapsed = y - tau;
    if elapsed <= 0.0 {
        return Outcome::Finite(0.0);
    }
    let u = elapsed / (alpha * alpha);
    let mu = delta * alpha;
    let Some(val) = wiener_log_survival_ref(u, beta, mu) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "failed to evaluate Wiener survival series".into(),
        };
    };
    check_finite_logp(val, "wiener_lccdf", site)
}

fn wiener_log_survival_ref(u: f64, w: f64, mu: f64) -> Option<f64> {
    if u < 0.25 {
        wiener_log_survival_small_ref(u, w, mu)
    } else {
        wiener_log_survival_large_ref(u, w, mu)
    }
}

fn wiener_log_survival_small_ref(u: f64, w: f64, mu: f64) -> Option<f64> {
    let mut max_k: i32 = 5;
    while max_k < 500 {
        let d = f64::from(2 * max_k - 2);
        if -(d * d) / (2.0 * u) < -52.0 {
            break;
        }
        max_k += 1;
    }
    let one_minus_w = 1.0 - w;
    let mu_u = mu * u;
    let inv_u = 1.0 / u;
    let inv_sqrt_2u = 1.0 / (2.0 * u).sqrt();

    let straddles_k0 = -w < mu_u && mu_u < one_minus_w;
    let a_up0 = (one_minus_w - mu_u) * inv_sqrt_2u;
    let a_lo0 = (w + mu_u) * inv_sqrt_2u;
    let e_up0 = -(a_up0 * a_up0);
    let e_lo0 = -(a_lo0 * a_lo0);

    let (c_shift, e_up_shift, e_lo_shift) = if straddles_k0 {
        (0.0, e_up0, e_lo0)
    } else if mu_u >= one_minus_w {
        (e_up0, 0.0, (0.5 - w - mu_u) * inv_u)
    } else {
        (e_lo0, (mu_u + w - 0.5) * inv_u, 0.0)
    };

    let eval_pair =
        |d1: f64, d0: f64, pref: f64, delta_e1: f64, delta_e0: f64, skip_unit: bool| -> f64 {
            let a1 = (d1 - mu_u) * inv_sqrt_2u;
            let a0 = (d0 - mu_u) * inv_sqrt_2u;
            let e1 = e_up_shift - delta_e1;
            let e0 = e_lo_shift - delta_e0;
            if a1 <= 0.0 {
                0.5 * e1.exp() * erfcx_fn(-a1) - 0.5 * e0.exp() * erfcx_fn(-a0)
            } else if a0 >= 0.0 {
                0.5 * e0.exp() * erfcx_fn(a0) - 0.5 * e1.exp() * erfcx_fn(a1)
            } else {
                let t = 0.5 * e1.exp() * erfcx_fn(a1) + 0.5 * e0.exp() * erfcx_fn(-a0);
                if skip_unit {
                    -t
                } else {
                    (pref - c_shift).exp() - t
                }
            }
        };

    let mut acc = 0.0_f64;
    for k in -max_k..=max_k {
        let kf = f64::from(k);
        let two_k = 2.0 * kf;
        let delta_e1_dir = if k == 0 {
            0.0
        } else {
            two_k * (kf - one_minus_w) * inv_u
        };
        let delta_e0_dir = if k == 0 {
            0.0
        } else {
            two_k * (kf + w) * inv_u
        };
        let dir = eval_pair(
            one_minus_w - two_k,
            -w - two_k,
            two_k * mu,
            delta_e1_dir,
            delta_e0_dir,
            straddles_k0 && k == 0,
        );
        let delta_e1_img = if k == 1 {
            0.0
        } else {
            2.0 * (kf - 1.0) * (kf - w) * inv_u
        };
        let delta_e0_img = if k == 0 {
            0.0
        } else {
            two_k * (kf - w) * inv_u
        };
        let img = eval_pair(
            1.0 + w - two_k,
            w - two_k,
            2.0 * (kf - w) * mu,
            delta_e1_img,
            delta_e0_img,
            false,
        );
        acc += dir - img;
    }

    let val = if straddles_k0 {
        if !acc.is_finite() || acc <= -1.0 {
            return None;
        }
        acc.ln_1p()
    } else {
        if !acc.is_finite() || acc <= 0.0 {
            return None;
        }
        c_shift + acc.ln()
    };
    val.is_finite().then_some(val)
}

fn wiener_log_survival_large_ref(u: f64, w: f64, mu: f64) -> Option<f64> {
    let m_shift = (-mu * w).max(mu * (1.0 - w));
    let exp_lo = (-mu * w - m_shift).exp();
    let exp_hi = (mu * (1.0 - w) - m_shift).exp();
    let bracket_odd = exp_lo + exp_hi;
    let bracket_even = exp_lo - exp_hi;
    let mu2 = mu * mu;
    let reflect = w > 0.5;
    let w_arg = if reflect { 1.0 - w } else { w };

    let mut acc = 0.0_f64;
    for k in 1_u32..=1000 {
        let kf = f64::from(k);
        let k_pi = kf * PI;
        let decay = (-0.5 * (kf * kf - 1.0) * PI * PI * u).exp();
        let mut sin_term = (k_pi * w_arg).sin();
        if reflect && k % 2 == 0 {
            sin_term = -sin_term;
        }
        let weight = (2.0 * k_pi * sin_term) / (mu2 + k_pi * k_pi);
        let bracket = if k % 2 == 1 {
            bracket_odd
        } else {
            bracket_even
        };
        acc += weight * bracket * decay;

        let next_k = kf + 1.0;
        let next_bound =
            (4.0 / (next_k * PI)) * (-0.5 * (next_k * next_k - 1.0) * PI * PI * u).exp();
        if k >= 3 && next_bound < f64::EPSILON * acc.abs().max(f64::MIN_POSITIVE) {
            break;
        }
    }
    if !acc.is_finite() || acc <= 0.0 {
        return None;
    }
    let val = m_shift - f64::midpoint(mu2, PI * PI) * u + acc.ln();
    val.is_finite().then_some(val)
}

/// Evaluates `dirichlet(alpha)` log-density at simplex vector `x`.
#[must_use]
pub fn dirichlet_logp(x: &[f64], alpha: &[f64], site: SourceSpan) -> Outcome {
    if x.len() != alpha.len() || x.is_empty() {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "dirichlet value and concentration lengths differ".into(),
        };
    }
    let mut sum_x = 0.0;
    let mut sum_alpha = 0.0;
    let mut logp = 0.0;
    for (&xi, &ai) in x.iter().zip(alpha) {
        if !xi.is_finite() || !ai.is_finite() {
            return Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: "non-finite input to dirichlet".into(),
            };
        }
        if xi <= 0.0 || ai <= 0.0 {
            return Outcome::OutsideSupport;
        }
        sum_x += xi;
        sum_alpha += ai;
        logp += (ai - 1.0) * xi.ln() - lgamma(ai);
    }
    if (sum_x - 1.0).abs() > 1e-6 {
        return Outcome::OutsideSupport;
    }
    logp += lgamma(sum_alpha);
    if logp.is_finite() {
        Outcome::Finite(logp)
    } else {
        Outcome::Fault {
            site,
            kind: FaultKind::Infinity,
            message: "non-finite dirichlet log-density".into(),
        }
    }
}

const MATRIX_STRUCTURE_TOL: f64 = 1e-8;

pub(crate) fn check_symmetric_covariance(
    n: usize,
    cov: &[f64],
    label: &str,
    site: SourceSpan,
) -> Result<(), Outcome> {
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: format!("non-finite entry in {label} covariance matrix"),
        });
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let upper = cov[i * n + j];
            let lower = cov[j * n + i];
            let scale = 1.0 + upper.abs().max(lower.abs());
            if (upper - lower).abs() > MATRIX_STRUCTURE_TOL * scale {
                return Err(Outcome::OutsideSupport);
            }
        }
    }
    Ok(())
}

pub(crate) fn check_lower_triangular_chol(
    n: usize,
    chol: &[f64],
    label: &str,
    site: SourceSpan,
) -> Result<(), Outcome> {
    if chol.iter().any(|v| !v.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: format!("non-finite entry in {label} Cholesky factor"),
        });
    }
    for i in 0..n {
        if chol[i * n + i] <= 0.0 {
            return Err(Outcome::OutsideSupport);
        }
        for j in (i + 1)..n {
            let upper = chol[i * n + j];
            let diag_scale = chol[i * n + i].abs().max(chol[j * n + j].abs());
            if upper.abs() > MATRIX_STRUCTURE_TOL * (1.0 + diag_scale) {
                return Err(Outcome::OutsideSupport);
            }
        }
    }
    Ok(())
}

/// Evaluates `mv_normal(mu, cov)` log-density directly via textbook Cholesky.
#[must_use]
pub fn mv_normal_logp(x: &[f64], mu: &[f64], cov: &[f64], site: SourceSpan) -> Outcome {
    let n = x.len();
    if n == 0 || mu.len() != n || cov.len() != n * n {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_normal dimension mismatch".into(),
        };
    }
    if x.iter().any(|v| !v.is_finite()) || mu.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to mv_normal".into(),
        };
    }
    if let Err(outcome) = check_symmetric_covariance(n, cov, "mv_normal", site) {
        return outcome;
    }
    let Some(l) = cholesky_lower(n, cov) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_normal covariance matrix is not positive definite".into(),
        };
    };
    let diff: Vec<f64> = x.iter().zip(mu).map(|(&xi, &mi)| xi - mi).collect();
    let Some(y) = solve_lower(n, &l, &diff) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_normal Cholesky solve failed".into(),
        };
    };
    let quad: f64 = y.iter().map(|v| v * v).sum();
    let log_det_half: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let logp = -0.5 * (n as f64) * (2.0 * PI).ln() - log_det_half - 0.5 * quad;
    if logp.is_finite() {
        Outcome::Finite(logp)
    } else {
        Outcome::Fault {
            site,
            kind: FaultKind::Infinity,
            message: "non-finite mv_normal log-density".into(),
        }
    }
}

/// Evaluates `mv_normal_chol(mu, L)` log-density directly.
#[must_use]
pub fn mv_normal_chol_logp(x: &[f64], mu: &[f64], l: &[f64], site: SourceSpan) -> Outcome {
    let n = x.len();
    if n == 0 || mu.len() != n || l.len() != n * n {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_normal_chol dimension mismatch".into(),
        };
    }
    if x.iter().any(|v| !v.is_finite()) || mu.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to mv_normal_chol".into(),
        };
    }
    if let Err(outcome) = check_lower_triangular_chol(n, l, "mv_normal_chol", site) {
        return outcome;
    }
    let diff: Vec<f64> = x.iter().zip(mu).map(|(&xi, &mi)| xi - mi).collect();
    let Some(y) = solve_lower(n, l, &diff) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_normal_chol solve failed".into(),
        };
    };
    let quad: f64 = y.iter().map(|v| v * v).sum();
    let log_det_half: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let logp = -0.5 * (n as f64) * (2.0 * PI).ln() - log_det_half - 0.5 * quad;
    if logp.is_finite() {
        Outcome::Finite(logp)
    } else {
        Outcome::Fault {
            site,
            kind: FaultKind::Infinity,
            message: "non-finite mv_normal_chol log-density".into(),
        }
    }
}

/// Evaluates `mv_normal_prec(mu, P)` log-density directly via textbook Cholesky on `P`.
#[must_use]
pub fn mv_normal_prec_logp(x: &[f64], mu: &[f64], prec: &[f64], site: SourceSpan) -> Outcome {
    let n = x.len();
    if mu.len() != n || prec.len() != n * n {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_normal_prec dimension mismatch".into(),
        };
    }
    let Some(l) = cholesky_lower(n, prec) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_normal_prec precision matrix is not positive definite".into(),
        };
    };
    let diff: Vec<f64> = x.iter().zip(mu).map(|(&xi, &mi)| xi - mi).collect();
    let mut quad = 0.0;
    for i in 0..n {
        let mut row_dot = 0.0;
        for j in 0..n {
            row_dot += prec[i * n + j] * diff[j];
        }
        quad += diff[i] * row_dot;
    }
    let log_det_half: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let logp = -0.5 * (n as f64) * (2.0 * PI).ln() + log_det_half - 0.5 * quad;
    check_finite_logp(logp, "mv_normal_prec", site)
}

/// Evaluates `mv_student_t(nu, mu, cov)` log-density directly via textbook Cholesky.
#[must_use]
pub fn mv_student_t_logp(x: &[f64], nu: f64, mu: &[f64], cov: &[f64], site: SourceSpan) -> Outcome {
    let n = x.len();
    if n == 0 || mu.len() != n || cov.len() != n * n {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_student_t dimension mismatch".into(),
        };
    }
    if !nu.is_finite() || x.iter().any(|v| !v.is_finite()) || mu.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to mv_student_t".into(),
        };
    }
    if let Err(outcome) = check_symmetric_covariance(n, cov, "mv_student_t", site) {
        return outcome;
    }
    if nu <= 0.0 {
        return Outcome::OutsideSupport;
    }
    let Some(l) = cholesky_lower(n, cov) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_student_t covariance matrix is not positive definite".into(),
        };
    };
    let diff: Vec<f64> = x.iter().zip(mu).map(|(&xi, &mi)| xi - mi).collect();
    let Some(z) = solve_lower(n, &l, &diff) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_student_t Cholesky solve failed".into(),
        };
    };
    let log_det_half: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let d_f = n as f64;
    let half_nu_p_d = f64::midpoint(nu, d_f);
    let logp = mv_student_t_log_norm_const(nu, n)
        - log_det_half
        - half_nu_p_d * mv_student_t_log1p_quad_div(&z, nu);
    check_finite_logp(logp, "mv_student_t", site)
}

/// Evaluates `mv_student_t_chol(nu, mu, L)` log-density directly from lower Cholesky factor `L`
/// (`mvStudentT_chol_logPdf_eq`: `log_det = 2 * sum ln L_ii`, strict `nu > 0` & `L_ii > 0`).
#[must_use]
pub fn mv_student_t_chol_logp(
    x: &[f64],
    nu: f64,
    mu: &[f64],
    l: &[f64],
    site: SourceSpan,
) -> Outcome {
    let n = x.len();
    if n == 0 || mu.len() != n || l.len() != n * n {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_student_t_chol dimension mismatch".into(),
        };
    }
    if !nu.is_finite() || x.iter().any(|v| !v.is_finite()) || mu.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to mv_student_t_chol".into(),
        };
    }
    if nu <= 0.0 {
        return Outcome::OutsideSupport;
    }
    if let Err(outcome) = check_lower_triangular_chol(n, l, "mv_student_t_chol", site) {
        return outcome;
    }
    let diff: Vec<f64> = x.iter().zip(mu).map(|(&xi, &mi)| xi - mi).collect();
    let Some(z) = solve_lower(n, l, &diff) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_student_t_chol solve failed".into(),
        };
    };
    let log_det_half: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let d_f = n as f64;
    let half_nu_p_d = f64::midpoint(nu, d_f);
    let logp = mv_student_t_log_norm_const(nu, n)
        - log_det_half
        - half_nu_p_d * mv_student_t_log1p_quad_div(&z, nu);
    check_finite_logp(logp, "mv_student_t_chol", site)
}

/// Textbook cyclic Jacobi eigendecomposition of a symmetric `n x n` row-major matrix `a`.
///
/// Returns `(eigenvalues, eigenvectors_row_major)` where eigenvalues are sorted ascending
/// and column `j` of `eigenvectors_row_major` (`v[i * n + j]`) is the unit eigenvector for
/// `eigenvalues[j]`. Normalizes by `scale = max |A_ij|` before Jacobi sweeps so tiny or huge
/// matrices converge accurately, and applies the canonical column-sign convention shared with
/// `ArrayMap::Eigen` (smallest row `i` within `1e-12` relative tolerance of `max_r |v[r, j]|`
/// is made non-negative; note repeated eigenvalues span a rotationally non-unique subspace).
#[must_use]
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
pub fn symmetric_eigen_jacobi(n: usize, a: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    if n == 0 || a.len() != n * n || a.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut mat = vec![0.0_f64; n * n];
    for i in 0..n {
        mat[i * n + i] = a[i * n + i];
        for j in 0..i {
            let avg = f64::midpoint(a[i * n + j], a[j * n + i]);
            mat[i * n + j] = avg;
            mat[j * n + i] = avg;
        }
    }
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale = mat.iter().fold(0.0_f64, |acc, &val| acc.max(val.abs()));
    if scale == 0.0 {
        return Some((vec![0.0_f64; n], v));
    }
    for entry in &mut mat {
        *entry /= scale;
    }
    let max_sweeps = 100usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(mat[p * n + q].abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat[p * n + q];
                if apq.abs() <= 1e-16 * (mat[p * n + p].abs() + mat[q * n + q].abs()).max(1e-15) {
                    continue;
                }
                let app = mat[p * n + p];
                let aqq = mat[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                mat[p * n + p] = app - t * apq;
                mat[q * n + q] = aqq + t * apq;
                mat[p * n + q] = 0.0;
                mat[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = mat[r * n + p];
                        let arq = mat[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        mat[r * n + p] = nrp;
                        mat[p * n + r] = nrp;
                        mat[r * n + q] = nrq;
                        mat[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut vals: Vec<f64> = (0..n).map(|i| mat[i * n + i] * scale).collect();
    // Selection sort eigenvalues ascending, permuting eigenvector columns.
    for i in 0..n {
        let mut best = i;
        for j in (i + 1)..n {
            if vals[j] < vals[best] {
                best = j;
            }
        }
        if best != i {
            vals.swap(i, best);
            for r in 0..n {
                v.swap(r * n + i, r * n + best);
            }
        }
    }
    // Canonical deterministic column-sign convention (matching `ArrayMap::Eigen`).
    for j in 0..n {
        let max_abs = (0..n).fold(0.0_f64, |acc, r| acc.max(v[r * n + j].abs()));
        if max_abs > 0.0 {
            let thresh = max_abs * (1.0 - 1e-12);
            if let Some(pivot_row) = (0..n).find(|&r| v[r * n + j].abs() >= thresh)
                && v[pivot_row * n + j] < 0.0
            {
                for r in 0..n {
                    v[r * n + j] = -v[r * n + j];
                }
            }
        }
    }
    if vals.iter().any(|x| !x.is_finite()) || v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some((vals, v))
}

/// Evaluates K-component multivariate Normal mixture log-density
/// `log sum_c exp(log_w[c] + mv_normal_lpdf(x | mu[c], cov))` directly via textbook Cholesky.
#[must_use]
pub fn mv_normal_mix_logp(
    x: &[f64],
    log_w: &[f64],
    mu: &[f64],
    cov: &[f64],
    site: SourceSpan,
) -> Outcome {
    let dim = x.len();
    let n_comp = log_w.len();
    if dim == 0 || n_comp == 0 || mu.len() != n_comp * dim || cov.len() != dim * dim {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_normal_mix dimension mismatch".into(),
        };
    }
    if x.iter().any(|v| !v.is_finite())
        || log_w
            .iter()
            .any(|v| v.is_nan() || (v.is_infinite() && v.is_sign_positive()))
        || mu.iter().any(|v| !v.is_finite())
    {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to mv_normal_mix".into(),
        };
    }
    if let Err(outcome) = check_symmetric_covariance(dim, cov, "mv_normal_mix", site) {
        return outcome;
    }
    let Some(chol) = cholesky_lower(dim, cov) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_normal_mix covariance matrix is not positive definite".into(),
        };
    };
    let log_det_half: f64 = (0..dim).map(|i| chol[i * dim + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let const_part = -0.5 * (dim as f64) * (2.0 * PI).ln() - log_det_half;
    let mut lps = Vec::with_capacity(n_comp);
    for (comp, &lw) in log_w.iter().enumerate() {
        let mu_c = &mu[comp * dim..(comp + 1) * dim];
        let diff: Vec<f64> = x.iter().zip(mu_c).map(|(&xi, &mi)| xi - mi).collect();
        let Some(whitened) = solve_lower(dim, &chol, &diff) else {
            return Outcome::Fault {
                site,
                kind: FaultKind::NonPositiveDefinite,
                message: "mv_normal_mix Cholesky solve failed".into(),
            };
        };
        let quad: f64 = whitened.iter().map(|v| v * v).sum();
        lps.push(lw + const_part - 0.5 * quad);
    }
    let res = log_sum_exp(&lps);
    if res.is_infinite() && res.is_sign_negative() {
        Outcome::OutsideSupport
    } else {
        check_finite_logp(res, "mv_normal_mix", site)
    }
}

/// Evaluates K-component multivariate Student-t mixture log-density
/// `log sum_c exp(log_w[c] + mv_student_t_lpdf(x | nu, mu[c], cov))` directly via textbook Cholesky.
#[must_use]
pub fn mv_student_t_mix_logp(
    x: &[f64],
    log_w: &[f64],
    nu: f64,
    mu: &[f64],
    cov: &[f64],
    site: SourceSpan,
) -> Outcome {
    let dim = x.len();
    let n_comp = log_w.len();
    if dim == 0 || n_comp == 0 || mu.len() != n_comp * dim || cov.len() != dim * dim {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_student_t_mix dimension mismatch".into(),
        };
    }
    if !nu.is_finite()
        || x.iter().any(|v| !v.is_finite())
        || log_w
            .iter()
            .any(|v| v.is_nan() || (v.is_infinite() && v.is_sign_positive()))
        || mu.iter().any(|v| !v.is_finite())
    {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to mv_student_t_mix".into(),
        };
    }
    if let Err(outcome) = check_symmetric_covariance(dim, cov, "mv_student_t_mix", site) {
        return outcome;
    }
    if nu <= 0.0 {
        return Outcome::OutsideSupport;
    }
    let Some(chol) = cholesky_lower(dim, cov) else {
        return Outcome::Fault {
            site,
            kind: FaultKind::NonPositiveDefinite,
            message: "mv_student_t_mix covariance matrix is not positive definite".into(),
        };
    };
    let log_det_half: f64 = (0..dim).map(|i| chol[i * dim + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let d_f = dim as f64;
    let half_nu_p_d = f64::midpoint(nu, d_f);
    let const_part = mv_student_t_log_norm_const(nu, dim) - log_det_half;
    let mut lps = Vec::with_capacity(n_comp);
    for (comp, &lw) in log_w.iter().enumerate() {
        let mu_c = &mu[comp * dim..(comp + 1) * dim];
        let diff: Vec<f64> = x.iter().zip(mu_c).map(|(&xi, &mi)| xi - mi).collect();
        let Some(whitened) = solve_lower(dim, &chol, &diff) else {
            return Outcome::Fault {
                site,
                kind: FaultKind::NonPositiveDefinite,
                message: "mv_student_t_mix Cholesky solve failed".into(),
            };
        };
        lps.push(lw + const_part - half_nu_p_d * mv_student_t_log1p_quad_div(&whitened, nu));
    }
    let res = log_sum_exp(&lps);
    if res.is_infinite() && res.is_sign_negative() {
        Outcome::OutsideSupport
    } else {
        check_finite_logp(res, "mv_student_t_mix", site)
    }
}

/// Evaluates normalized `lkj_corr_chol(eta)` log-density on a `k × k` lower-triangular
/// Cholesky factor `l` of a correlation matrix (`l_{ii} > 0`, unit row norms).
#[must_use]
pub fn lkj_corr_chol_logp(k: usize, l: &[f64], eta: f64, site: SourceSpan) -> Outcome {
    if k == 0 || l.len() != k * k {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "lkj_corr_chol matrix dimension mismatch".into(),
        };
    }
    if !eta.is_finite() || l.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to lkj_corr_chol".into(),
        };
    }
    if eta <= 0.0 || !is_valid_chol_corr_matrix(k, l) {
        return Outcome::OutsideSupport;
    }
    let mut logp = 0.0_f64;
    let mut log_norm = 0.0_f64;
    #[allow(clippy::cast_precision_loss)]
    let half_km1_plus_eta = 0.5 * ((k - 1) as f64) + eta;
    for i in 1..k {
        #[allow(clippy::cast_precision_loss)]
        let m = i as f64;
        #[allow(clippy::cast_precision_loss)]
        let k_minus_row = (k - 1 - i) as f64;
        log_norm += 0.5 * m * PI.ln() + lgamma(0.5 * k_minus_row + eta) - lgamma(half_km1_plus_eta);
        logp += (k_minus_row + 2.0 * eta - 2.0) * l[i * k + i].ln();
    }
    check_finite_logp(logp - log_norm, "lkj_corr_chol", site)
}

/// Evaluates `multinomial(probs)` log-pmf at count vector `counts`.
#[must_use]
pub fn multinomial_logp(counts: &[i64], probs: &[f64], site: SourceSpan) -> Outcome {
    if counts.len() != probs.len() || counts.is_empty() {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "multinomial count and probability lengths differ".into(),
        };
    }
    let mut sum_p = 0.0;
    let mut total_n = 0_i64;
    let mut logp = 0.0;
    for (&yi, &pi) in counts.iter().zip(probs) {
        if !pi.is_finite() {
            return Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: "non-finite probability in multinomial".into(),
            };
        }
        if yi < 0 || pi <= 0.0 {
            return Outcome::OutsideSupport;
        }
        sum_p += pi;
        total_n += yi;
        #[allow(clippy::cast_precision_loss)]
        let yf = yi as f64;
        logp -= lgamma(yf + 1.0);
        if yi > 0 {
            logp += yf * pi.ln();
        }
    }
    if (sum_p - 1.0).abs() > 1e-6 {
        return Outcome::OutsideSupport;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        logp += lgamma((total_n as f64) + 1.0);
    }
    check_finite_logp(logp, "multinomial", site)
}

/// Evaluates `multinomial_logit(logits)` log-pmf at count vector `counts`.
#[must_use]
pub fn multinomial_logit_logp(counts: &[i64], logits: &[f64], site: SourceSpan) -> Outcome {
    if counts.len() != logits.len() || counts.is_empty() {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "multinomial_logit count and logit lengths differ".into(),
        };
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite logit in multinomial_logit".into(),
        };
    }
    let lse = log_sum_exp(logits);
    let mut total_n = 0_i64;
    let mut logp = 0.0;
    for (&yi, &li) in counts.iter().zip(logits) {
        if yi < 0 {
            return Outcome::OutsideSupport;
        }
        total_n += yi;
        #[allow(clippy::cast_precision_loss)]
        let yf = yi as f64;
        logp += yf * (li - lse) - lgamma(yf + 1.0);
    }
    #[allow(clippy::cast_precision_loss)]
    {
        logp += lgamma((total_n as f64) + 1.0);
    }
    check_finite_logp(logp, "multinomial_logit", site)
}

/// Evaluates `dirichlet_multinomial(alpha)` log-pmf at count vector `counts`.
#[must_use]
pub fn dirichlet_multinomial_logp(counts: &[i64], alpha: &[f64], site: SourceSpan) -> Outcome {
    if counts.len() != alpha.len() || counts.is_empty() {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "dirichlet_multinomial count and concentration lengths differ".into(),
        };
    }
    let mut total_n = 0.0;
    let mut total_a = 0.0;
    let mut logp = 0.0;
    for (&yi, &ai) in counts.iter().zip(alpha) {
        if !ai.is_finite() {
            return Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: "non-finite concentration in dirichlet_multinomial".into(),
            };
        }
        if yi < 0 || ai <= 0.0 {
            return Outcome::OutsideSupport;
        }
        #[allow(clippy::cast_precision_loss)]
        let yf = yi as f64;
        total_n += yf;
        total_a += ai;
        logp += lgamma(yf + ai) - lgamma(yf + 1.0) - lgamma(ai);
    }
    logp += lgamma(total_n + 1.0) + lgamma(total_a) - lgamma(total_n + total_a);
    check_finite_logp(logp, "dirichlet_multinomial", site)
}

fn check_ordered_cutpoints(c: &[f64], site: SourceSpan) -> Result<(), Outcome> {
    if c.is_empty() {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "ordered cutpoint vector must be non-empty".into(),
        });
    }
    if c.iter().any(|v| !v.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite ordered cutpoint".into(),
        });
    }
    for w in c.windows(2) {
        if w[1] <= w[0] {
            return Err(Outcome::OutsideSupport);
        }
    }
    Ok(())
}

/// Evaluates 0-based `ordered_logistic(eta, c)` log-pmf (`y in 0..=c.len()`).
#[must_use]
pub fn ordered_logistic_logp(y: i64, eta: f64, c: &[f64], site: SourceSpan) -> Outcome {
    if !eta.is_finite() {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite eta in ordered_logistic".into(),
        };
    }
    if let Err(o) = check_ordered_cutpoints(c, site) {
        return o;
    }
    let k = c.len();
    #[allow(clippy::cast_possible_wrap)]
    if y < 0 || y > k as i64 {
        return Outcome::OutsideSupport;
    }
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let yi = y as usize;
    let logp = if yi == 0 {
        -softplus(eta - c[0])
    } else if yi == k {
        -softplus(c[k - 1] - eta)
    } else {
        let z_hi = c[yi] - eta;
        let z_lo = c[yi - 1] - eta;
        if z_lo > 0.0 {
            log_diff_exp(-softplus(z_lo), -softplus(z_hi))
        } else {
            log_diff_exp(-softplus(-z_hi), -softplus(-z_lo))
        }
    };
    check_finite_logp(logp, "ordered_logistic", site)
}

/// Evaluates 0-based `ordered_probit(eta, c)` log-pmf (`y in 0..=c.len()`).
#[must_use]
pub fn ordered_probit_logp(y: i64, eta: f64, c: &[f64], site: SourceSpan) -> Outcome {
    if !eta.is_finite() {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite eta in ordered_probit".into(),
        };
    }
    if let Err(o) = check_ordered_cutpoints(c, site) {
        return o;
    }
    let k = c.len();
    #[allow(clippy::cast_possible_wrap)]
    if y < 0 || y > k as i64 {
        return Outcome::OutsideSupport;
    }
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let yi = y as usize;
    let logp = if yi == 0 {
        std_normal_lcdf(c[0] - eta)
    } else if yi == k {
        std_normal_lcdf(eta - c[k - 1])
    } else {
        let z_hi = c[yi] - eta;
        let z_lo = c[yi - 1] - eta;
        if z_lo > 0.0 {
            log_diff_exp(std_normal_lcdf(-z_lo), std_normal_lcdf(-z_hi))
        } else {
            log_diff_exp(std_normal_lcdf(z_hi), std_normal_lcdf(z_lo))
        }
    };
    check_finite_logp(logp, "ordered_probit", site)
}

fn ordered_ratio_logp(y: i64, eta: f64, c: &[f64], label: &str, site: SourceSpan) -> Outcome {
    if !eta.is_finite() || c.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: format!("non-finite input to {label}"),
        };
    }
    let k = c.len();
    #[allow(clippy::cast_possible_wrap)]
    if k == 0 || y < 0 || y > k as i64 {
        return Outcome::OutsideSupport;
    }
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let yi = y as usize;
    let mut logp = 0.0;
    for &cj in c.iter().take(yi) {
        logp -= softplus(cj - eta);
    }
    if yi < k {
        logp -= softplus(eta - c[yi]);
    }
    check_finite_logp(logp, label, site)
}

/// Evaluates 0-based stopping-ratio `ordered_sratio(eta, c)` log-pmf (`y in 0..=c.len()`).
#[must_use]
pub fn ordered_sratio_logp(y: i64, eta: f64, c: &[f64], site: SourceSpan) -> Outcome {
    ordered_ratio_logp(y, eta, c, "ordered_sratio", site)
}

/// Evaluates 0-based continuation-ratio `ordered_cratio(eta, c)` log-pmf (`y in 0..=c.len()`).
#[must_use]
pub fn ordered_cratio_logp(y: i64, eta: f64, c: &[f64], site: SourceSpan) -> Outcome {
    ordered_ratio_logp(y, eta, c, "ordered_cratio", site)
}

/// Evaluates 0-based adjacent-category `ordered_acat(eta, c)` log-pmf (`y in 0..=c.len()`).
#[must_use]
pub fn ordered_acat_logp(y: i64, eta: f64, c: &[f64], site: SourceSpan) -> Outcome {
    if !eta.is_finite() || c.iter().any(|v| !v.is_finite()) {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite input to ordered_acat".into(),
        };
    }
    let k = c.len();
    #[allow(clippy::cast_possible_wrap)]
    if k == 0 || y < 0 || y > k as i64 {
        return Outcome::OutsideSupport;
    }
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let yi = y as usize;
    let mut unnorm = Vec::with_capacity(k + 1);
    unnorm.push(0.0);
    let mut acc = 0.0;
    for &cj in c {
        acc += eta - cj;
        unnorm.push(acc);
    }
    let lse = log_sum_exp(&unnorm);
    check_finite_logp(unnorm[yi] - lse, "ordered_acat", site)
}

/// Full-domain scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`.
#[must_use]
pub fn erfcx_fn(x: f64) -> f64 {
    if x > 2.0 {
        erfcx_cf(x)
    } else {
        (x * x).exp() * erfc_approx(x)
    }
}

/// Exponentially scaled modified Bessel function of the first kind `ive(v, x) = exp(-|x|) * I_v(x)`
/// for finite integer order `v` (`|v| <= 10_000`).
///
/// Uses a completely independent `O(1)` 64-point trapezoidal quadrature along Debye's
/// steepest-descent contour (`Im(x cos z - i nu z) = 0`), sharing no Taylor, Miller,
/// Hankel, or Olver code with `numenomics-core`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn bessel_ive(v: f64, x: f64) -> f64 {
    const N_PTS: u32 = 64;

    if !v.is_finite() || v.fract() != 0.0 || v.abs() > 10_000.0 || x.is_nan() {
        return f64::NAN;
    }
    #[allow(clippy::cast_possible_truncation)]
    let order = v as i32;
    let nu = order.unsigned_abs();
    let ax = x.abs();
    let val = if ax == 0.0 {
        if nu == 0 { 1.0 } else { 0.0 }
    } else if !ax.is_finite() {
        0.0
    } else if nu == 0 {
        if ax > 1e14 {
            let u_max = 10.0_f64;
            let du = u_max / f64::from(N_PTS);
            let inv_12x = (12.0 * ax).recip();
            let mut sum = 0.5_f64;
            for idx in 1..N_PTS {
                let u_val = f64::from(idx) * du;
                let u2 = u_val * u_val;
                sum += (-0.5 * u2 * (1.0 - u2 * inv_12x)).exp();
            }
            (sum * du) / (PI * ax.sqrt())
        } else {
            let a_max = if ax <= 20.0 {
                PI
            } else {
                PI.min(2.0 * (20.0 / ax).sqrt().min(1.0).asin())
            };
            let step = a_max / f64::from(N_PTS);
            let mut sum = 0.5_f64;
            for idx in 1..N_PTS {
                let sa = (0.5 * f64::from(idx) * step).sin();
                sum += (-2.0 * ax * sa * sa).exp();
            }
            let sa_end = (0.5 * a_max).sin();
            sum += 0.5 * (-2.0 * ax * sa_end * sa_end).exp();
            sum * step / PI
        }
    } else {
        let nf = f64::from(nu);
        let ratio_z = ax / nf;
        let (h0, sqrt_r) = if ratio_z <= 1.0 {
            let r_z = 1.0_f64.hypot(ratio_z);
            let h0 = nf * ((r_z + ratio_z).recip() + (ratio_z / (1.0 + r_z)).ln());
            (h0, nf.sqrt() * r_z.sqrt())
        } else {
            let u_inv = ratio_z.recip();
            let r_u = 1.0_f64.hypot(u_inv);
            let h0 = nf * (u_inv / (r_u + 1.0) - u_inv.asinh());
            (h0, ax.sqrt() * r_u.sqrt())
        };
        if h0 < -745.0 {
            0.0
        } else if sqrt_r > 1e7 {
            let t_max = 10.0_f64;
            let dt = t_max / f64::from(N_PTS);
            let saddle_p = if sqrt_r < 1e150 {
                nf / (sqrt_r * sqrt_r)
            } else {
                0.0
            };
            let c4 = (1.0 - 3.0 * saddle_p * saddle_p) / 24.0;
            let inv_sqrt_r = sqrt_r.recip();
            let inv_r = inv_sqrt_r * inv_sqrt_r;
            let mut sum = 0.5_f64;
            for idx in 1..N_PTS {
                let theta = f64::from(idx) * dt;
                let t2 = theta * theta;
                sum += (-0.5 * t2 + c4 * t2 * t2 * inv_r).exp();
            }
            h0.exp() * (sum * dt) / (PI * sqrt_r)
        } else {
            let rad_sq = sqrt_r * sqrt_r;
            let pi_lim = PI * (1.0 - 1e-12);
            let a_max = if rad_sq <= 20.0 {
                pi_lim
            } else {
                pi_lim.min(10.0 / sqrt_r)
            };
            let h_step = a_max / f64::from(N_PTS);
            let sb0 = nf / ax;
            let cb0 = 1.0_f64.hypot(sb0);
            let q0 = 1.0_f64.hypot(ratio_z);
            let mut sum = 0.5_f64;
            for idx in 1..N_PTS {
                let angle = f64::from(idx) * h_step;
                let sa = angle.sin();
                let ratio = angle / sa;
                let dh = if sb0 >= 1.0 {
                    let s_inv = ratio_z / ratio;
                    let qs = 1.0_f64.hypot(s_inv);
                    let acot_m1 = if angle < 1e-3 {
                        let a2 = angle * angle;
                        -a2 * (1.0 / 3.0 + a2 * (1.0 / 45.0 + a2 * (2.0 / 945.0)))
                    } else {
                        (angle * angle.cos() - sa) / sa
                    };
                    let dq = (s_inv - ratio_z) * (s_inv + ratio_z) / (qs + q0);
                    let term1 = acot_m1 * qs + dq;
                    let db = ratio.ln() + (dq / (1.0 + q0)).ln_1p();
                    nf * (term1 - db)
                } else {
                    let sb = sb0 * ratio;
                    let cb = 1.0_f64.hypot(sb);
                    let a_m_sin = if angle < 1e-3 {
                        let a2 = angle * angle;
                        angle * a2 * (1.0 / 6.0 - a2 * (1.0 / 120.0 - a2 / 5040.0))
                    } else {
                        angle - sa
                    };
                    let dsb = sb0 * (a_m_sin / sa);
                    let dcb = dsb * (sb + sb0) / (cb + cb0);
                    let db = (dsb * cb0 - dcb * sb0).asinh();
                    let s_half = (0.5 * angle).sin();
                    ax * (-2.0 * s_half * s_half * cb + dcb) - nf * db
                };
                if dh > -745.0 {
                    sum += dh.exp();
                }
            }
            h0.exp() * (sum * h_step / PI)
        }
    };
    if x < 0.0 && (nu & 1) == 1 { -val } else { val }
}

/// Natural log of the modified Bessel function of the first kind `ln I₀(x)`.
///
/// Uses the positive-term Taylor series for `|x| <= 20` (zero cancellation) and
/// Hankel's asymptotic series for `|x| > 20` (overflow-free for arbitrarily large `|x|`).
#[must_use]
pub fn log_bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 20.0 {
        let half_sq = 0.25 * ax * ax;
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        for k in 1..=200 {
            let kf = f64::from(k);
            term *= half_sq / (kf * kf);
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        sum.ln()
    } else {
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        let mut prev = f64::INFINITY;
        for k in 1..=200 {
            let kf = f64::from(k);
            let odd = 2.0 * kf - 1.0;
            term *= (odd * odd) / (8.0 * kf * ax);
            if term > prev {
                break;
            }
            sum += term;
            prev = term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        ax - 0.5 * (2.0 * PI * ax).ln() + sum.ln()
    }
}

/// Bowling et al. (2009) logistic approximation to the standard normal CDF `Φ(x)`.
#[must_use]
pub fn phi_approx(x: f64) -> f64 {
    sigmoid(0.07056 * x * x * x + 1.5976 * x)
}

/// Tail-stable inverse Cauchy link `0.5 + atan(x) / π`.
#[must_use]
pub fn cauchit_inv(x: f64) -> f64 {
    if x < -1.0 {
        (-1.0 / x).atan() / PI
    } else {
        0.5 + x.atan() / PI
    }
}

/// Overflow-safe inverse complementary log-log link `1 - exp(-exp(x))`.
#[must_use]
pub fn cloglog_inv(x: f64) -> f64 {
    if x > 709.0 { 1.0 } else { -(-x.exp()).exp_m1() }
}

/// Inverse tangent-half circular link `2 * atan(x)`.
#[must_use]
pub fn tan_half_inv(x: f64) -> f64 {
    2.0 * x.atan()
}

/// Numerically stable `log(p * exp(lp1) + (1 - p) * exp(lp2))`, returning `OutsideSupport`
/// if `p < 0.0` or `p > 1.0`.
///
/// # Errors
/// Returns [`Outcome::OutsideSupport`] if `p` is outside `[0, 1]` or [`Outcome::Fault`] on non-finite values.
pub fn log_mix(p: f64, lp1: f64, lp2: f64, site: SourceSpan) -> Result<f64, Outcome> {
    log_mix_with_opts(p, lp1, lp2, site, false)
}

/// Evaluates `log(p * exp(lp1) + (1 - p) * exp(lp2))`, optionally permitting exact
/// `-inf` propagation from `-inf` inputs during `emit` evaluation.
///
/// # Errors
/// Returns [`Outcome::OutsideSupport`] if `p` is outside `[0, 1]`, or [`Outcome::Fault`]
/// on `NaN` or unexpected infinity.
#[allow(clippy::float_cmp)]
pub(crate) fn log_mix_with_opts(
    p: f64,
    lp1: f64,
    lp2: f64,
    site: SourceSpan,
    allow_log_zero: bool,
) -> Result<f64, Outcome> {
    if !p.is_finite() || lp1.is_nan() || lp2.is_nan() {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "non-finite argument to log_mix".into(),
        });
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(Outcome::OutsideSupport);
    }
    let res = if p == 0.0 {
        lp2
    } else if p == 1.0 {
        lp1
    } else {
        log_sum_exp(&[p.ln() + lp1, (-p).ln_1p() + lp2])
    };
    if res.is_finite()
        || (allow_log_zero
            && res == f64::NEG_INFINITY
            && (lp1 == f64::NEG_INFINITY || lp2 == f64::NEG_INFINITY))
    {
        Ok(res)
    } else {
        Err(Outcome::Fault {
            site,
            kind: if res.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: "non-finite result in log_mix".into(),
        })
    }
}

// ============================================================================
// Pure-Rust CDF, CCDF, erfc, log_diff_exp, truncation, and censoring routines
// ============================================================================

/// Numerically stable `log(exp(a) - exp(b))` for `a >= b` (Mächler 2012 `log1mexp`).
#[must_use]
#[allow(clippy::float_cmp)]
pub fn log_diff_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY && b == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a < b {
        return f64::NAN;
    }
    if a == b {
        return f64::NEG_INFINITY;
    }
    let diff = b - a; // strictly negative
    if diff > -LN_2 {
        a + (-diff.exp_m1()).ln()
    } else {
        a + (-diff.exp()).ln_1p()
    }
}

/// Positive-term Maclaurin series for `erf(x)` (all terms share the sign of `x`, zero cancellation).
/// Accurate to full `f64` precision for `|x| <= 2.5`.
fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let two_x2 = 2.0 * x2;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for n in 1..=200 {
        let denom = f64::from(2 * n + 1);
        term *= two_x2 / denom;
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
    }
    (2.0 / PI.sqrt()) * x * (-x2).exp() * sum
}

/// Scaled complementary error function `erfcx(u) = exp(u^2) * erfc(u)` for `u > 0`
/// via Laplace's continued fraction and modified Lentz's algorithm.
#[must_use]
pub fn erfcx_cf(u: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut frac = u;
    let mut num = frac;
    let mut den = 0.0_f64;
    for n in 1..=250 {
        let coeff = 0.5 * f64::from(n);
        den = u + coeff * den;
        if den.abs() < TINY {
            den = TINY;
        }
        num = u + coeff / num;
        if num.abs() < TINY {
            num = TINY;
        }
        den = 1.0 / den;
        let delta = num * den;
        frac *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    1.0 / (PI.sqrt() * frac)
}

/// Complementary error function `erfc(x)` accurate to `< 1e-13` across `ℝ`.
#[must_use]
pub fn erfc_approx(x: f64) -> f64 {
    if x < 0.0 {
        2.0 - erfc_approx(-x)
    } else if x <= 2.0 {
        1.0 - erf_series(x)
    } else {
        (-x * x).exp() * erfcx_cf(x)
    }
}

/// Error function `erf(x)` accurate to `< 1e-13` across `ℝ`.
#[must_use]
pub fn erf_approx(x: f64) -> f64 {
    let ax = x.abs();
    let mag = if ax <= 2.0 {
        erf_series(ax)
    } else {
        1.0 - (-ax * ax).exp() * erfcx_cf(ax)
    };
    mag.copysign(x)
}

/// Log standard normal CDF `ln Φ(z)` accurate to `< 1e-13` with zero underflow in far left tails.
#[must_use]
pub fn std_normal_lcdf(z: f64) -> f64 {
    let u = -z * std::f64::consts::FRAC_1_SQRT_2;
    if z > 0.0 {
        // Right half: Φ(z) = 1 - ½ erfc(z / √2)
        (-0.5 * erfc_approx(-u)).ln_1p()
    } else if u <= 2.0 {
        // Moderate left half: erfc(u) >= 0.0046, no underflow
        (0.5 * erfc_approx(u)).ln()
    } else {
        // Far left tail: ln(½ exp(-u²) erfcx(u)) = -ln 2 - u² + ln(erfcx(u))
        -LN_2 - u * u + erfcx_cf(u).ln()
    }
}

/// Log normal CDF `ln F(x; μ, σ)` for `σ > 0`.
#[must_use]
pub fn normal_lcdf(x: f64, mu: f64, sigma: f64) -> f64 {
    std_normal_lcdf((x - mu) / sigma)
}

/// Log normal complementary CDF `ln (1 - F(x; μ, σ))` for `σ > 0`.
#[must_use]
pub fn normal_lccdf(x: f64, mu: f64, sigma: f64) -> f64 {
    std_normal_lcdf(-(x - mu) / sigma)
}

/// Log exponential CDF `ln (1 - exp(-rate * x))` for `rate > 0`.
#[must_use]
pub fn exponential_lcdf(x: f64, rate: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let rx = rate * x;
    if rx > LN_2 {
        (-(-rx).exp()).ln_1p()
    } else {
        (-(-rx).exp_m1()).ln()
    }
}

/// Log exponential complementary CDF `-rate * x` for `rate > 0`.
#[must_use]
pub fn exponential_lccdf(x: f64, rate: f64) -> f64 {
    if x <= 0.0 { 0.0 } else { -rate * x }
}

fn cauchy_lcdf_lccdf(x: f64, loc: f64, scale: f64) -> Result<(f64, f64), Outcome> {
    if scale <= 0.0 {
        return Err(Outcome::OutsideSupport);
    }
    let z = (x - loc) / scale;
    let lower_log = if z < -1.0 {
        (-1.0 / z).atan().ln() - PI.ln()
    } else if z > 1.0 {
        (-(1.0 / z).atan() / PI).ln_1p()
    } else {
        (0.5 + z.atan() / PI).ln()
    };
    let upper_log = if z > 1.0 {
        (1.0 / z).atan().ln() - PI.ln()
    } else if z < -1.0 {
        (-(-1.0 / z).atan() / PI).ln_1p()
    } else {
        (0.5 - z.atan() / PI).ln()
    };
    Ok((lower_log, upper_log))
}

/// Numerically stable `log(1 - exp(-u))` for `u > 0` (Mächler 2012).
fn log1mexp_neg(u: f64) -> f64 {
    if u <= 0.0 {
        f64::NEG_INFINITY
    } else if u > LN_2 {
        (-(-u).exp()).ln_1p()
    } else {
        (-(-u).exp_m1()).ln()
    }
}

/// Self-contained textbook log-space regularized incomplete gamma `(ln P(a, x), ln Q(a, x))`
/// for `a > 0, x >= 0` (series for `x < a + 1`, Lentz CF for `x >= a + 1`).
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn log_gamma_pq_ref(a: f64, x: f64) -> (f64, f64) {
    const MAX_ITERS: u32 = 200_000;
    const TINY: f64 = 1e-300;
    if !(a > 0.0 && a.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (f64::NEG_INFINITY, 0.0);
    }
    if x.is_infinite() {
        return (0.0, f64::NEG_INFINITY);
    }
    if x < a + 1.0 {
        let ln_k = a * x.ln() - x - lgamma(a + 1.0);
        let mut denom = a;
        let mut term = 1.0;
        let mut sum = 1.0;
        for _ in 0..MAX_ITERS {
            denom += 1.0;
            term *= x / denom;
            sum += term;
            if term <= sum * (0.25 * f64::EPSILON) {
                break;
            }
        }
        let ln_p = (ln_k + sum.ln()).min(0.0);
        (ln_p, log1mexp_neg(-ln_p))
    } else {
        let ln_k = a * x.ln() - x - lgamma(a);
        let mut b = x + 1.0 - a;
        let mut inv_c = 0.0;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..MAX_ITERS {
            let fi = f64::from(i);
            let num = -fi * (fi - a);
            b += 2.0;
            let wd = num * d + b;
            d = 1.0 / if wd.abs() < TINY { TINY } else { wd };
            let wc = b + num * inv_c;
            let wc_safe = if wc.abs() < TINY { TINY } else { wc };
            inv_c = 1.0 / wc_safe;
            let step = d * wc_safe;
            h *= step;
            if (step - 1.0).abs() <= f64::EPSILON {
                break;
            }
        }
        let ln_q = (ln_k + h.ln()).min(0.0);
        (log1mexp_neg(-ln_q), ln_q)
    }
}

/// Textbook Lentz continued fraction for the incomplete beta function (DLMF 8.17.22).
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn beta_cf_ref(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITERS: u32 = 200_000;
    const TINY: f64 = 1e-300;
    let nonzero = |v: f64| if v.abs() < TINY { TINY } else { v };
    let mut c = 1.0;
    let mut d = 1.0 / nonzero(1.0 - (a + b) * x / (a + 1.0));
    let mut h = d;
    for m in 1..MAX_ITERS {
        let fm = f64::from(m);
        let k = a + 2.0 * fm;
        let mut step = 1.0;
        for num in [
            fm * (b - fm) * x / ((k - 1.0) * k),
            -(a + fm) * (a + b + fm) * x / (k * (k + 1.0)),
        ] {
            d = 1.0 / nonzero(1.0 + num * d);
            c = nonzero(1.0 + num / c);
            step = d * c;
            h *= step;
        }
        if (step - 1.0).abs() <= 2.0 * f64::EPSILON {
            break;
        }
    }
    h
}

/// Stirling correction `ln Gamma(x) - [(x - 1/2) ln x - x + ln(2 pi) / 2]` for `x >= 10`.
fn stirling_tail_ref(x: f64) -> f64 {
    let r = 1.0 / x;
    let r2 = r * r;
    r * (1.0 / 12.0
        + r2 * (-1.0 / 360.0
            + r2 * (1.0 / 1260.0
                + r2 * (-1.0 / 1680.0
                    + r2 * (1.0 / 1188.0 + r2 * (-691.0 / 360_360.0 + r2 * (1.0 / 156.0)))))))
}

/// Cancellation-free `-ln(a * B(a, b)) = ln Gamma(a + b) - ln Gamma(a + 1) - ln Gamma(b)`
/// for `a, b > 0` (avoids catastrophic `lgamma(a + b) - lgamma(a)` cancellation when `a` or `b` is huge).
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn neg_ln_a_beta_ref(a: f64, b: f64) -> f64 {
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    if a < 10.0 && b < 10.0 {
        lgamma(a + b) - lgamma(a + 1.0) - lgamma(b)
    } else if a < 10.0 {
        let u = a / b;
        let ln1p_u = u.ln_1p();
        let b_u_minus_ln1p = if u < 1e-4 {
            a * u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u / 6.0))))
        } else {
            a - b * ln1p_u
        };
        -(lgamma(a + 1.0) + b_u_minus_ln1p + 0.5 * ln1p_u - a * (a + b).ln() + stirling_tail_ref(b)
            - stirling_tail_ref(a + b))
    } else if b < 10.0 {
        let u = b / a;
        let ln1p_u = u.ln_1p();
        let a_u_minus_ln1p = if u < 1e-4 {
            b * u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u / 6.0))))
        } else {
            b - a * ln1p_u
        };
        -(lgamma(b) + a_u_minus_ln1p + 0.5 * ln1p_u - b * (a + b).ln() + stirling_tail_ref(a)
            - stirling_tail_ref(a + b))
            - a.ln()
    } else {
        let (p, q) = if a <= b { (a, b) } else { (b, a) };
        let u = p / q;
        let ln_q_over_pq = -u.ln_1p();
        let ln_p_over_pq = (p / (p + q)).ln();
        let ln_b = (p - 0.5) * ln_p_over_pq
            + (q - 0.5) * ln_q_over_pq
            + (half_ln_2pi - 0.5 * (p + q).ln())
            + stirling_tail_ref(p)
            + stirling_tail_ref(q)
            - stirling_tail_ref(p + q);
        -ln_b - a.ln()
    }
}

/// Self-contained log-space regularized incomplete beta `(ln I_x(a, b), ln(1 - I_x(a, b)))`
/// given cancellation-free `(x, y = 1 - x, log_x, log_y)` with `a, b > 0`.
fn log_inc_beta_xy_ref(a: f64, b: f64, x: f64, y: f64, log_x: f64, log_y: f64) -> (f64, f64) {
    if x < (a + 1.0) / (a + b + 2.0) {
        let neg_ln_ab = neg_ln_a_beta_ref(a, b);
        let ln_i = (neg_ln_ab + a * log_x + b * log_y + beta_cf_ref(a, b, x).ln()).min(0.0);
        (ln_i, log1mexp_neg(-ln_i))
    } else {
        let neg_ln_ba = neg_ln_a_beta_ref(b, a);
        let ln_c = (neg_ln_ba + a * log_x + b * log_y + beta_cf_ref(b, a, y).ln()).min(0.0);
        (log1mexp_neg(-ln_c), ln_c)
    }
}

/// Cancellation-free `(ln I_{u/(u+v)}(a, b), ln I_{v/(u+v)}(b, a))` for `a, b, u, v > 0`.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn log_inc_beta_ratio_ref(a: f64, b: f64, u: f64, v: f64) -> (f64, f64) {
    let (x, y, log_x, log_y) = if u <= v {
        let r = u / v;
        let ln1p_r = r.ln_1p();
        let inv = 1.0 / (1.0 + r);
        (r * inv, inv, u.ln() - v.ln() - ln1p_r, -ln1p_r)
    } else {
        let r = v / u;
        let ln1p_r = r.ln_1p();
        let inv = 1.0 / (1.0 + r);
        (inv, r * inv, -ln1p_r, v.ln() - u.ln() - ln1p_r)
    };
    log_inc_beta_xy_ref(a, b, x, y, log_x, log_y)
}

/// Self-contained log-space `(lcdf, lccdf)` for `student_t(nu, mu, sigma)` (`nu > 0, sigma > 0`).
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn student_t_lcdf_lccdf_ref(x: f64, nu: f64, mu: f64, sigma: f64) -> (f64, f64) {
    let t = (x - mu) / sigma;
    if t == 0.0 {
        return (-LN_2, -LN_2);
    }
    let abs_t = t.abs();
    // Large-`nu`, small-`t^2 / nu` Hill (1970) asymptotic so huge `nu` avoids Lanczos cancellation.
    if nu >= 1e5 && abs_t < 1e150 {
        let u = (abs_t / nu.sqrt()).powi(2);
        if u <= 1e-4 {
            let a = nu - 0.5;
            let z = if u < 1e-200 { t * t } else { a * u.ln_1p() };
            let mag = if nu < 1e30 {
                let b = 48.0 * a * a;
                let corr = ((((-0.4 * z - 3.3) * z - 24.0) * z - 85.5) / (0.8 * z * z + 100.0 + b)
                    + z
                    + 3.0)
                    / b;
                (1.0 + corr) * z.sqrt()
            } else {
                z.sqrt()
            };
            let s = if t > 0.0 { mag } else { -mag };
            return (std_normal_lcdf(s), std_normal_lcdf(-s));
        }
    }
    let ln_s = abs_t.ln() - 0.5 * nu.ln();
    let (px, py, log_x, log_y) = if ln_s > 20.0 {
        let inv_s2 = if ln_s > 170.0 {
            0.0
        } else {
            (-2.0 * ln_s).exp()
        };
        let ln1p_inv = inv_s2.ln_1p();
        (
            inv_s2 / (1.0 + inv_s2),
            1.0 / (1.0 + inv_s2),
            -2.0 * ln_s - ln1p_inv,
            -ln1p_inv,
        )
    } else if ln_s < -20.0 {
        let u = (2.0 * ln_s).exp();
        let ln1p_u = u.ln_1p();
        (1.0 / (1.0 + u), u / (1.0 + u), -ln1p_u, 2.0 * ln_s - ln1p_u)
    } else {
        let u = (abs_t / nu.sqrt()).powi(2);
        let ln1p_u = u.ln_1p();
        (1.0 / (1.0 + u), u / (1.0 + u), -ln1p_u, u.ln() - ln1p_u)
    };
    let (ln_ibeta, _) = log_inc_beta_xy_ref(0.5 * nu, 0.5, px, py, log_x, log_y);
    let tail = -LN_2 + ln_ibeta;
    let body = (-0.5 * ln_ibeta.exp().min(1.0)).ln_1p();
    if t > 0.0 { (body, tail) } else { (tail, body) }
}

/// Self-contained log-space `(lcdf, lccdf)` for `half_student_t(nu, sigma)` (`nu > 0, sigma > 0`).
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn half_student_t_lcdf_lccdf_ref(x: f64, nu: f64, sigma: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (f64::NEG_INFINITY, 0.0);
    }
    let z = x / sigma;
    if nu >= 1e5 && z < 1e150 {
        let u = (z / nu.sqrt()).powi(2);
        if u <= 1e-4 {
            let a = nu - 0.5;
            let zv = if u < 1e-200 { z * z } else { a * u.ln_1p() };
            let mag = if nu < 1e30 {
                let b = 48.0 * a * a;
                let corr = ((((-0.4 * zv - 3.3) * zv - 24.0) * zv - 85.5)
                    / (0.8 * zv * zv + 100.0 + b)
                    + zv
                    + 3.0)
                    / b;
                (1.0 + corr) * zv.sqrt()
            } else {
                zv.sqrt()
            };
            let lccdf = (LN_2 + std_normal_lcdf(-mag)).min(0.0);
            let lcdf = if mag < 0.5 {
                erf_approx(mag * std::f64::consts::FRAC_1_SQRT_2).ln()
            } else {
                log1mexp_neg(-lccdf)
            };
            return (lcdf, lccdf);
        }
    }
    let ln_s = z.ln() - 0.5 * nu.ln();
    let (px, py, log_x, log_y) = if ln_s > 20.0 {
        let inv_s2 = if ln_s > 170.0 {
            0.0
        } else {
            (-2.0 * ln_s).exp()
        };
        let ln1p_inv = inv_s2.ln_1p();
        (
            inv_s2 / (1.0 + inv_s2),
            1.0 / (1.0 + inv_s2),
            -2.0 * ln_s - ln1p_inv,
            -ln1p_inv,
        )
    } else if ln_s < -20.0 {
        let u = (2.0 * ln_s).exp();
        let ln1p_u = u.ln_1p();
        (1.0 / (1.0 + u), u / (1.0 + u), -ln1p_u, 2.0 * ln_s - ln1p_u)
    } else {
        let u = (z / nu.sqrt()).powi(2);
        let ln1p_u = u.ln_1p();
        (1.0 / (1.0 + u), u / (1.0 + u), -ln1p_u, u.ln() - ln1p_u)
    };
    log_inc_beta_xy_ref(0.5, 0.5 * nu, py, px, log_y, log_x)
}

/// Evaluates `(lcdf, lccdf)` for supported scalar distribution families.
#[allow(clippy::too_many_lines)]
fn scalar_dist_lcdf_lccdf(
    family: DistFamily,
    x: f64,
    args: &[f64],
    site: SourceSpan,
) -> Result<(f64, f64), Outcome> {
    if !x.is_finite() || args.iter().any(|a| !a.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: format!("non-finite input to `{}` CDF/CCDF", family.as_str()),
        });
    }
    match family {
        DistFamily::Normal if args[1] > 0.0 => Ok((
            normal_lcdf(x, args[0], args[1]),
            normal_lccdf(x, args[0], args[1]),
        )),
        DistFamily::StudentT if args[0] > 0.0 && args[2] > 0.0 => {
            Ok(student_t_lcdf_lccdf_ref(x, args[0], args[1], args[2]))
        }
        DistFamily::HalfStudentT if args[0] > 0.0 && args[1] > 0.0 => {
            Ok(half_student_t_lcdf_lccdf_ref(x, args[0], args[1]))
        }
        DistFamily::Gamma if args[0] > 0.0 && args[1] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                Ok(log_gamma_pq_ref(args[0], args[1] * x))
            }
        }
        DistFamily::InvGamma if args[0] > 0.0 && args[1] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let (ln_p, ln_q) = log_gamma_pq_ref(args[0], args[1] / x);
                Ok((ln_q, ln_p))
            }
        }
        DistFamily::Beta if args[0] > 0.0 && args[1] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else if x >= 1.0 {
                Ok((0.0, f64::NEG_INFINITY))
            } else {
                Ok(log_inc_beta_xy_ref(
                    args[0],
                    args[1],
                    x,
                    1.0 - x,
                    x.ln(),
                    (-x).ln_1p(),
                ))
            }
        }
        DistFamily::Poisson if args[0] > 0.0 => {
            let k = x.floor();
            if k < 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let (ln_p, ln_q) = log_gamma_pq_ref(k + 1.0, args[0]);
                Ok((ln_q, ln_p))
            }
        }
        DistFamily::Binomial if args[0] >= 0.0 && args[1] > 0.0 && args[1] < 1.0 => {
            let (n, p) = (args[0], args[1]);
            let k = x.floor();
            if k < 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else if k >= n {
                Ok((0.0, f64::NEG_INFINITY))
            } else {
                let (ln_i, ln_c) =
                    log_inc_beta_xy_ref(k + 1.0, n - k, p, 1.0 - p, p.ln(), (-p).ln_1p());
                Ok((ln_c, ln_i))
            }
        }
        DistFamily::NegBinomial2 if args[0] > 0.0 && args[1] > 0.0 => {
            let (mu, phi) = (args[0], args[1]);
            let k = x.floor();
            if k < 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                Ok(log_inc_beta_ratio_ref(phi, k + 1.0, phi, mu))
            }
        }
        DistFamily::HalfNormal if args[0] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let z = x / args[0];
                Ok((
                    erf_approx(z * std::f64::consts::FRAC_1_SQRT_2).ln(),
                    LN_2 + std_normal_lcdf(-z),
                ))
            }
        }
        DistFamily::Exponential if args[0] > 0.0 => {
            Ok((exponential_lcdf(x, args[0]), exponential_lccdf(x, args[0])))
        }
        DistFamily::LogNormal if args[1] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let lx = x.ln();
                Ok((
                    normal_lcdf(lx, args[0], args[1]),
                    normal_lccdf(lx, args[0], args[1]),
                ))
            }
        }
        DistFamily::Uniform if args[1] > args[0] => {
            let (lo, hi) = (args[0], args[1]);
            if x <= lo {
                Ok((f64::NEG_INFINITY, 0.0))
            } else if x >= hi {
                Ok((0.0, f64::NEG_INFINITY))
            } else {
                let w = hi - lo;
                Ok((((x - lo) / w).ln(), ((hi - x) / w).ln()))
            }
        }
        DistFamily::Cauchy => cauchy_lcdf_lccdf(x, args[0], args[1]),
        DistFamily::HalfCauchy if args[0] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let z = x / args[0];
                Ok((
                    (2.0 * z.atan() / PI).ln(),
                    (2.0 * (1.0 / z).atan() / PI).ln(),
                ))
            }
        }
        DistFamily::Weibull if args[0] > 0.0 && args[1] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let z = (x / args[1]).powf(args[0]);
                Ok((log1mexp_neg(z), -z))
            }
        }
        DistFamily::Laplace if args[1] > 0.0 => {
            let z = (x - args[0]) / args[1];
            if z <= 0.0 {
                Ok((-LN_2 + z, (-0.5 * z.exp()).ln_1p()))
            } else {
                Ok(((-0.5 * (-z).exp()).ln_1p(), -LN_2 - z))
            }
        }
        DistFamily::Frechet if args[0] > 0.0 && args[1] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let u = (x / args[1]).powf(-args[0]);
                Ok((-u, log1mexp_neg(u)))
            }
        }
        DistFamily::Gompertz if args[0] > 0.0 && args[1] > 0.0 => {
            if x <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let u = args[0] * (args[1] * x).exp_m1();
                Ok((log1mexp_neg(u), -u))
            }
        }
        DistFamily::ShiftedLogNormal if args[1] > 0.0 => {
            let d = x - args[2];
            if d <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let ld = d.ln();
                Ok((
                    normal_lcdf(ld, args[0], args[1]),
                    normal_lccdf(ld, args[0], args[1]),
                ))
            }
        }
        DistFamily::Pareto if args[0] > 0.0 && args[1] > 0.0 => {
            if x <= args[0] {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let lccdf = -args[1] * pareto_log_ratio(x, args[0]);
                Ok((log1mexp_neg(-lccdf), lccdf))
            }
        }
        DistFamily::BetaProportion if args[0] > 0.0 && args[0] < 1.0 && args[1] > 0.0 => {
            let alpha = args[0] * args[1];
            let beta = (1.0 - args[0]) * args[1];
            scalar_dist_lcdf_lccdf(DistFamily::Beta, x, &[alpha, beta], site)
        }
        DistFamily::Logistic if args[1] > 0.0 => {
            let z = (x - args[0]) / args[1];
            Ok((-softplus(-z), -softplus(z)))
        }
        DistFamily::Gumbel if args[1] > 0.0 => {
            let z = (x - args[0]) / args[1];
            let u = (-z).exp();
            if !u.is_finite() {
                Ok((f64::NEG_INFINITY, 0.0))
            } else if z >= 37.0 {
                Ok((-u, -z))
            } else {
                Ok((-u, log1mexp_neg(u)))
            }
        }
        DistFamily::ZeroInflatedPoisson if args[0] > 0.0 && args[0] < 1.0 && args[1] > 0.0 => {
            if x < 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let (base_lo, base_hi) =
                    scalar_dist_lcdf_lccdf(DistFamily::Poisson, x, &[args[1]], site)?;
                let log_1m_theta = (-args[0]).ln_1p();
                let lo = log_add_exp(args[0].ln(), log_1m_theta + base_lo);
                let hi = log_1m_theta + base_hi;
                Ok((lo, hi))
            }
        }
        DistFamily::ZeroInflatedNegBinomial
            if args[0] > 0.0 && args[0] < 1.0 && args[1] > 0.0 && args[2] > 0.0 =>
        {
            if x < 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let (base_lo, base_hi) =
                    scalar_dist_lcdf_lccdf(DistFamily::NegBinomial2, x, &[args[1], args[2]], site)?;
                let log_1m_theta = (-args[0]).ln_1p();
                let lo = log_add_exp(args[0].ln(), log_1m_theta + base_lo);
                let hi = log_1m_theta + base_hi;
                Ok((lo, hi))
            }
        }
        DistFamily::HurdlePoisson if args[0] > 0.0 && args[0] < 1.0 && args[1] > 0.0 => {
            if x < 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let k = x.floor();
                if k == 0.0 {
                    Ok((args[0].ln(), (-args[0]).ln_1p()))
                } else {
                    let (_, p_lccdf) =
                        scalar_dist_lcdf_lccdf(DistFamily::Poisson, k, &[args[1]], site)?;
                    let lccdf = (-args[0]).ln_1p() + p_lccdf - log1mexp_neg(args[1]);
                    Ok((log1mexp_neg(-lccdf), lccdf))
                }
            }
        }
        DistFamily::HurdleNegBinomial
            if args[0] > 0.0 && args[0] < 1.0 && args[1] > 0.0 && args[2] > 0.0 =>
        {
            if x < 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let k = x.floor();
                if k == 0.0 {
                    Ok((args[0].ln(), (-args[0]).ln_1p()))
                } else {
                    let (_, p_lccdf) = scalar_dist_lcdf_lccdf(
                        DistFamily::NegBinomial2,
                        k,
                        &[args[1], args[2]],
                        site,
                    )?;
                    let neg_log_p0 = nb2_neg_log_p0(args[1], args[2]);
                    let lccdf = (-args[0]).ln_1p() + p_lccdf - log1mexp_neg(neg_log_p0);
                    Ok((log1mexp_neg(-lccdf), lccdf))
                }
            }
        }
        DistFamily::GenExtremeValue if args[1] > 0.0 => {
            let z = (x - args[0]) / args[1];
            let xi = args[2];
            if xi.abs() < 1e-8 {
                let u = (-z).exp();
                Ok((-u, log1mexp_neg(u)))
            } else {
                let t = 1.0 + xi * z;
                if t <= 0.0 {
                    if xi > 0.0 {
                        Ok((f64::NEG_INFINITY, 0.0))
                    } else {
                        Ok((0.0, f64::NEG_INFINITY))
                    }
                } else {
                    let u = (-t.ln() / xi).exp();
                    Ok((-u, log1mexp_neg(u)))
                }
            }
        }
        DistFamily::Wiener if args[0] > 0.0 && args[1] >= 0.0 && args[2] > 0.0 && args[2] < 1.0 => {
            let elapsed = x - args[1];
            if elapsed <= 0.0 {
                Ok((f64::NEG_INFINITY, 0.0))
            } else {
                let u = elapsed / (args[0] * args[0]);
                let mu = args[3] * args[0];
                let Some(lccdf) = wiener_log_survival_ref(u, args[2], mu) else {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::NaN,
                        message: "failed to evaluate Wiener survival series".into(),
                    });
                };
                Ok((log1mexp_neg(-lccdf), lccdf))
            }
        }
        DistFamily::Normal
        | DistFamily::StudentT
        | DistFamily::HalfStudentT
        | DistFamily::HalfNormal
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::Beta
        | DistFamily::LogNormal
        | DistFamily::Uniform
        | DistFamily::HalfCauchy
        | DistFamily::Weibull
        | DistFamily::Laplace
        | DistFamily::Frechet
        | DistFamily::Gompertz
        | DistFamily::ShiftedLogNormal
        | DistFamily::GenExtremeValue
        | DistFamily::Wiener
        | DistFamily::Pareto
        | DistFamily::BetaProportion
        | DistFamily::Logistic
        | DistFamily::Gumbel
        | DistFamily::ZeroInflatedPoisson
        | DistFamily::ZeroInflatedNegBinomial
        | DistFamily::HurdlePoisson
        | DistFamily::HurdleNegBinomial
        | DistFamily::Poisson
        | DistFamily::Binomial
        | DistFamily::NegBinomial2 => Err(Outcome::OutsideSupport),
        other => Err(Outcome::Fault {
            site,
            kind: FaultKind::UnsupportedOperation,
            message: format!(
                "truncation/censoring CDF not implemented for `{}` in reference interpreter",
                other.as_str()
            ),
        }),
    }
}

/// Evaluates `log(F(hi) - F(lo))` stably in log space, handling one-sided bounds.
///
/// # Errors
/// Returns [`Outcome::OutsideSupport`] for an empty or impossible interval, and a fault for
/// non-finite inputs or a family without a CDF.
pub fn scalar_interval_log_prob(
    family: DistFamily,
    args: &[f64],
    lo: Option<f64>,
    hi: Option<f64>,
    site: SourceSpan,
) -> Result<f64, Outcome> {
    if let (Some(a), Some(b)) = (lo, hi) {
        if !a.is_finite() || !b.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: format!("non-finite bound in `{}`", family.as_str()),
            });
        }
        if b <= a {
            return Err(Outcome::OutsideSupport);
        }
        let (lower_a, upper_a) = scalar_dist_lcdf_lccdf(family, a, args, site)?;
        let (lower_b, upper_b) = scalar_dist_lcdf_lccdf(family, b, args, site)?;
        let logp = if lower_a > -LN_2 && lower_b > -LN_2 {
            log_diff_exp(upper_a, upper_b)
        } else {
            log_diff_exp(lower_b, lower_a)
        };
        if logp == f64::NEG_INFINITY {
            return Err(Outcome::OutsideSupport);
        }
        if logp.is_finite() {
            Ok(logp)
        } else {
            Err(Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: format!("non-finite interval probability in `{}`", family.as_str()),
            })
        }
    } else if let Some(a) = lo {
        let (_, lccdf_a) = scalar_dist_lcdf_lccdf(family, a, args, site)?;
        if lccdf_a == f64::NEG_INFINITY {
            Err(Outcome::OutsideSupport)
        } else {
            Ok(lccdf_a)
        }
    } else if let Some(b) = hi {
        let (lcdf_b, _) = scalar_dist_lcdf_lccdf(family, b, args, site)?;
        if lcdf_b == f64::NEG_INFINITY {
            Err(Outcome::OutsideSupport)
        } else {
            Ok(lcdf_b)
        }
    } else {
        Ok(0.0)
    }
}

/// Evaluates a truncated scalar distribution: `log p(x) - log(F(hi) - F(lo))`.
#[must_use]
pub fn scalar_dist_trunc_logp(
    family: DistFamily,
    x: f64,
    args: &[f64],
    lo: Option<f64>,
    hi: Option<f64>,
    site: SourceSpan,
) -> Outcome {
    if family == DistFamily::Wiener {
        return Outcome::Fault {
            site,
            kind: FaultKind::UnsupportedOperation,
            message: "truncation (`| trunc(...)`) is not supported for defective upper-boundary `wiener`; use right-censoring `| cens(lo, _)` or `wiener_lccdf(...)`".into(),
        };
    }
    if !x.is_finite() {
        return Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: format!("non-finite value in truncated `{}`", family.as_str()),
        };
    }
    if let Some(a) = lo {
        if !a.is_finite() {
            return Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: format!("non-finite lower truncation bound in `{}`", family.as_str()),
            };
        }
        if x < a {
            return Outcome::OutsideSupport;
        }
    }
    if let Some(b) = hi {
        if !b.is_finite() {
            return Outcome::Fault {
                site,
                kind: FaultKind::NaN,
                message: format!("non-finite upper truncation bound in `{}`", family.as_str()),
            };
        }
        if x > b {
            return Outcome::OutsideSupport;
        }
    }
    // For discrete distributions truncated to the closed integer interval `[lo, hi]`,
    // `P(lo <= Y <= hi) = F(floor(hi)) - F(ceil(lo) - 1)` so the truncated PMF sums to 1.
    let (norm_lo, norm_hi) = if family.is_discrete() {
        (lo.map(|a| a.ceil() - 1.0), hi.map(f64::floor))
    } else {
        (lo, hi)
    };
    let log_norm = match scalar_interval_log_prob(family, args, norm_lo, norm_hi, site) {
        Ok(v) => v,
        Err(o) => return o,
    };
    let lp = match scalar_dist_logp(family, x, args, site) {
        Outcome::Finite(v) => v,
        other => return other,
    };
    let res = lp - log_norm;
    if res.is_finite() {
        Outcome::Finite(res)
    } else {
        Outcome::Fault {
            site,
            kind: if res.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: format!("non-finite truncated log-density in `{}`", family.as_str()),
        }
    }
}

/// Evaluates a censored scalar distribution (`lccdf(lo)`, `lcdf(hi)`, or `log(F(hi) - F(lo))`).
#[must_use]
pub fn scalar_dist_cens_logp(
    family: DistFamily,
    args: &[f64],
    lo: Option<f64>,
    hi: Option<f64>,
    site: SourceSpan,
) -> Outcome {
    match scalar_interval_log_prob(family, args, lo, hi, site) {
        Ok(v) if v.is_finite() => Outcome::Finite(v),
        Ok(_) => Outcome::Fault {
            site,
            kind: FaultKind::Infinity,
            message: format!("non-finite censored log-density in `{}`", family.as_str()),
        },
        Err(o) => o,
    }
}

/// Independent thin QR decomposition (twice-reorthogonalized Modified Gram-Schmidt)
/// for a row-major `nrows x ncols` matrix (`nrows >= ncols >= 1`) with canonical
/// non-negative `R` diagonal.
///
/// # Errors
/// Returns an [`Outcome::Fault`] if the matrix shape is invalid (`nrows < ncols` or
/// `ncols == 0`), the slice length does not match `nrows * ncols`, or any entry is
/// non-finite.
pub fn qr_thin_ref(
    nrows: usize,
    ncols: usize,
    a: &[f64],
    site: SourceSpan,
) -> Result<(Vec<f64>, Vec<f64>), Outcome> {
    if ncols == 0 || nrows < ncols || a.len() != nrows * ncols {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: format!("qr_thin requires nrows >= ncols >= 1, got ({nrows}, {ncols})"),
        });
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "qr_thin input contains non-finite values".into(),
        });
    }
    let vec_two_norm = |v: &[f64]| -> f64 {
        let max_abs = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if max_abs == 0.0 {
            0.0
        } else {
            max_abs
                * v.iter()
                    .map(|x| {
                        let s = x / max_abs;
                        s * s
                    })
                    .sum::<f64>()
                    .sqrt()
        }
    };
    let mut q = vec![0.0; nrows * ncols];
    let mut r = vec![0.0; ncols * ncols];
    let mut col = vec![0.0; nrows];
    for j in 0..ncols {
        for i in 0..nrows {
            col[i] = a[i * ncols + j];
        }
        let col_norm = vec_two_norm(&col);
        if col_norm == 0.0 || !col_norm.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: "qr_thin requires a full-column-rank matrix".into(),
            });
        }
        // Two passes of Modified Gram-Schmidt for full double-precision orthogonality.
        for _ in 0..2 {
            for k in 0..j {
                let mut dot = 0.0;
                for i in 0..nrows {
                    dot += q[i * ncols + k] * col[i];
                }
                r[k * ncols + j] += dot;
                for i in 0..nrows {
                    col[i] -= dot * q[i * ncols + k];
                }
            }
        }
        let norm = vec_two_norm(&col);
        if !norm.is_finite() || norm <= 1e-13 * col_norm {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: "qr_thin requires a full-column-rank matrix".into(),
            });
        }
        r[j * ncols + j] = norm;
        let inv_norm = 1.0 / norm;
        for i in 0..nrows {
            q[i * ncols + j] = col[i] * inv_norm;
        }
    }
    if !q.iter().all(|x| x.is_finite()) || !r.iter().all(|x| x.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DomainError,
            message: "qr_thin produced non-finite values".into(),
        });
    }
    Ok((q, r))
}

/// Independent dense square matrix inverse `A^{-1}` via partial-pivoting LU decomposition.
///
/// # Errors
/// Returns an [`Outcome::Fault`] if `n == 0`, `a.len() != n * n`, any entry is non-finite,
/// or the matrix is singular.
pub fn matrix_inverse_ref(n: usize, a: &[f64], site: SourceSpan) -> Result<Vec<f64>, Outcome> {
    if n == 0 || a.len() != n * n {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: format!("inverse requires square n x n matrix with n >= 1, got n={n}"),
        });
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::NaN,
            message: "inverse input contains non-finite values".into(),
        });
    }
    // Doolittle LU with partial pivoting: P * A = L * U.
    let mut lu = a.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut p = k;
        let mut best = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let cand = lu[i * n + k].abs();
            if cand > best {
                best = cand;
                p = i;
            }
        }
        let pivot = lu[p * n + k];
        if pivot == 0.0 || !pivot.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: "singular matrix in `inverse`".into(),
            });
        }
        if p != k {
            perm.swap(k, p);
            for j in 0..n {
                lu.swap(k * n + j, p * n + j);
            }
        }
        for i in (k + 1)..n {
            lu[i * n + k] /= lu[k * n + k];
            let lik = lu[i * n + k];
            for j in (k + 1)..n {
                lu[i * n + j] -= lik * lu[k * n + j];
            }
        }
    }
    // Solve A * x_col = e_col for each column.
    let mut inv = vec![0.0; n * n];
    let mut y = vec![0.0; n];
    for col in 0..n {
        for i in 0..n {
            let mut sum = if perm[i] == col { 1.0 } else { 0.0 };
            for j in 0..i {
                sum -= lu[i * n + j] * y[j];
            }
            y[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= lu[i * n + j] * inv[j * n + col];
            }
            let uii = lu[i * n + i];
            if uii == 0.0 || !uii.is_finite() {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DomainError,
                    message: "singular matrix in `inverse`".into(),
                });
            }
            inv[i * n + col] = sum / uii;
        }
    }
    if !inv.iter().all(|x| x.is_finite()) {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DomainError,
            message: "singular or non-finite result in `inverse`".into(),
        });
    }
    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wiener_lccdf_logp_binary64_cancellation_regressions() {
        let site = SourceSpan::SYNTHETIC;
        // Astra R2 non-straddling 1-ULP case (u = 1.8e-22, w = 0.5, mu = 6.944444444444444e21)
        // plus Astra R1 boundary/straddle cases.
        for (u, mu, expect_near_neg_ln2) in [
            (1.8e-22_f64, 6.944_444_444_444_444e21_f64, false),
            (7e-23_f64, 7.142_857_142_857_143e21_f64, true),
            (3e-23_f64, 1.666_666_666_666_666_4e22_f64, true),
        ] {
            let Outcome::Finite(val) = wiener_lccdf_logp(u, 1.0, 0.0, 0.5, mu, site) else {
                panic!("expected Finite wiener_lccdf_logp at u={u:e}, mu={mu:e}");
            };
            assert!(val.is_finite() && val <= 0.0);
            if expect_near_neg_ln2 {
                assert!(
                    (val - (-std::f64::consts::LN_2)).abs() < 1e-4,
                    "expected ~ -ln(2) at u={u:e}, mu={mu:e}, got {val}"
                );
            } else {
                let expected_dominant = -((0.5 - mu * u) / (2.0 * u).sqrt()).powi(2);
                assert!(
                    (val - expected_dominant).abs() < 1e6,
                    "expected ~ {expected_dominant:e} at u={u:e}, mu={mu:e}, got {val:e}"
                );
            }
        }
    }

    #[test]
    fn qr_thin_ref_column_relative_rank_and_diag_scaled() {
        let site = SourceSpan::SYNTHETIC;
        // Full-rank differently-scaled orthogonal columns succeed with Q == I, R == diag(1, 1e-14).
        let (q, r) = qr_thin_ref(2, 2, &[1.0, 0.0, 0.0, 1e-14], site)
            .expect("diag(1, 1e-14) is full column rank");
        assert_eq!(q, vec![1.0, 0.0, 0.0, 1.0]);
        assert_eq!(r, vec![1.0, 0.0, 0.0, 1e-14]);

        // Rank-deficient matrices are rejected identically to `numenomics-core::dense`.
        for rank_def in [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 2.0, 4.0],
        ] {
            assert!(
                qr_thin_ref(2, 2, &rank_def, site).is_err(),
                "expected rank-deficient rejection for {rank_def:?}"
            );
        }
    }

    #[test]
    fn neg_binomial_family_overflow_safe_extreme_phi_over_mu() {
        let site = SourceSpan::SYNTHETIC;
        let mu = 1e-200_f64;
        let phi = 1e200_f64;
        let theta = 0.3_f64;

        // At `x = 1, phi = 1e200, mu = 1e-200`, Poisson limit is exact:
        //   NB2:       ln(mu) = -460.51701859880916
        //   ZINB:      ln(1 - theta) + ln(mu) = -460.8736935427479
        //   Hurdle NB: ln(1 - theta) = -0.35667494393873245
        let Outcome::Finite(nb_lp) =
            scalar_dist_logp(DistFamily::NegBinomial2, 1.0, &[mu, phi], site)
        else {
            panic!("NegBinomial2(1 | 1e-200, 1e200) must be finite");
        };
        let Outcome::Finite(nb_log_lp) =
            scalar_dist_logp(DistFamily::NegBinomial2Log, 1.0, &[mu.ln(), phi], site)
        else {
            panic!("NegBinomial2Log(1 | ln(1e-200), 1e200) must be finite");
        };
        let Outcome::Finite(zinb_lp) = scalar_dist_logp(
            DistFamily::ZeroInflatedNegBinomial,
            1.0,
            &[theta, mu, phi],
            site,
        ) else {
            panic!("ZeroInflatedNegBinomial(1 | 0.3, 1e-200, 1e200) must be finite");
        };
        let Outcome::Finite(hnb_lp) =
            scalar_dist_logp(DistFamily::HurdleNegBinomial, 1.0, &[theta, mu, phi], site)
        else {
            panic!("HurdleNegBinomial(1 | 0.3, 1e-200, 1e200) must be finite");
        };

        let expected_nb = mu.ln();
        let expected_zinb = (-theta).ln_1p() + mu.ln();
        let expected_hurdle = (-theta).ln_1p();
        assert!(
            (nb_lp - expected_nb).abs() < 1e-12,
            "nb_lp={nb_lp} vs {expected_nb}"
        );
        assert!(
            (nb_log_lp - expected_nb).abs() < 1e-12,
            "nb_log_lp={nb_log_lp} vs {expected_nb}"
        );
        assert!(
            (zinb_lp - expected_zinb).abs() < 1e-12,
            "zinb_lp={zinb_lp} vs {expected_zinb}"
        );
        assert!(
            (hnb_lp - expected_hurdle).abs() < 1e-12,
            "hnb_lp={hnb_lp} vs {expected_hurdle}"
        );

        // Zero-count Poisson limit at `x = 0, mu = 1.0, phi = 1e20` must equal exact `-1.0`.
        let Outcome::Finite(nb_zero) =
            scalar_dist_logp(DistFamily::NegBinomial2, 0.0, &[1.0, 1e20], site)
        else {
            panic!("NegBinomial2(0 | 1.0, 1e20) must be finite");
        };
        assert!((nb_zero - (-1.0)).abs() < 1e-14, "nb_zero={nb_zero}");
        let Outcome::Finite(nb_log_zero) =
            scalar_dist_logp(DistFamily::NegBinomial2Log, 0.0, &[0.0, 1e20], site)
        else {
            panic!("NegBinomial2Log(0 | 0.0, 1e20) must be finite");
        };
        assert!(
            (nb_log_zero - (-1.0)).abs() < 1e-14,
            "nb_log_zero={nb_log_zero}"
        );

        // Larger `x = 100` in large-`phi` asymptotic branch (`phi = 1e12 > 1e5 * 100`):
        // verify 3-term asymptotic agrees with exact sum_{j=1}^{99} ln1p(j / phi) to < 1e-14.
        let phi_med = 1e12_f64;
        let exact_rf: f64 = (1_u32..100).map(|j| (f64::from(j) / phi_med).ln_1p()).sum();
        let asym_rf = nb2_rising_factorial_residual(100.0, phi_med);
        assert!(
            (asym_rf - exact_rf).abs() < 1e-14,
            "asym_rf={asym_rf:e} vs exact_rf={exact_rf:e}"
        );

        // Also guard `mu + phi` overflow in `NegBinomial2` (`f64::MAX + 1e305` overflows `f64::MAX`)
        // and equal-huge cancellation at `1e300`.
        let Outcome::Finite(nb_big) =
            scalar_dist_logp(DistFamily::NegBinomial2, 0.0, &[1e300, 1e300], site)
        else {
            panic!("NegBinomial2(0 | 1e300, 1e300) must be finite");
        };
        let expected_big = -1e300 * std::f64::consts::LN_2;
        assert!(
            (nb_big - expected_big).abs() / expected_big.abs() < 1e-14,
            "nb_big={nb_big:e} vs {expected_big:e}"
        );
        let Outcome::Finite(nb_sum_ovf) =
            scalar_dist_logp(DistFamily::NegBinomial2, 0.0, &[f64::MAX, 1e305], site)
        else {
            panic!("NegBinomial2(0 | f64::MAX, 1e305) must not overflow mu + phi");
        };
        assert!(nb_sum_ovf.is_finite(), "nb_sum_ovf={nb_sum_ovf:e}");
    }

    #[test]
    fn shared_spd_and_chol_corr_validators_match_bijector_boundary_tolerances() {
        // CholCorr row length `1.00000075` has `|norm - 1| = 7.5e-7 <= 1e-6` (accepted),
        // whereas `1.000002` has `|norm - 1| = 2e-6 > 1e-6` (rejected).
        let s_ok = 1.000_000_75_f64;
        assert!(is_valid_chol_corr_matrix(
            2,
            &[1.0, 0.0, 0.6 * s_ok, 0.8 * s_ok]
        ));
        let s_bad = 1.000_002_f64;
        assert!(!is_valid_chol_corr_matrix(
            2,
            &[1.0, 0.0, 0.6 * s_bad, 0.8 * s_bad]
        ));

        // SPD: nearly-symmetric matrix whose lower triangle alone is non-PD (`1.0000004^2 > 1`)
        // yet whose symmetrized midpoint (`0.99999995`) IS positive definite must be accepted
        // (matching `spd_inverse`), while gross asymmetry is rejected.
        let near_sym = [1.0, 0.999_999_5, 1.000_000_4, 1.0];
        assert!(is_valid_spd_matrix(2, &near_sym));
        assert!(!is_valid_spd_matrix(2, &[1.0, 99.0, 0.0, 1.0]));
        // Large-scale SPD within relative `1e-6 * (1 + max(|a|, |b|))` tolerance is accepted.
        assert!(is_valid_spd_matrix(2, &[2e8, 1e8 + 5.0, 1e8, 2e8]));
    }
}
