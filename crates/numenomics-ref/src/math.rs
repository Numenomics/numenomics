//! Self-contained textbook math & distribution log-density routines for `numenomics-ref`.
//!
//! Zero kernels shared with `numenomics-ir`, `numenomics-kernels`, `numenomics-core`, or `faer`.

use numenomics_model::{DistFamily, FaultKind, Outcome, SourceSpan};
use std::f64::consts::{LN_2, PI};

/// Numerically stable `log(sum_i exp(xs[i]))`.
#[must_use]
pub fn log_sum_exp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let s: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + s.ln()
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
                - half_nu_p1 * (z * z / nu).ln_1p()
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
                - half_nu_p1 * (z * z / nu).ln_1p()
        }
        DistFamily::Cauchy => {
            let (loc, scale) = (args[0], args[1]);
            if scale <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = (x - loc) / scale;
            -PI.ln() - scale.ln() - (z * z).ln_1p()
        }
        DistFamily::HalfCauchy => {
            let scale = args[0];
            if x <= 0.0 || scale <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let z = x / scale;
            LN_2 - PI.ln() - scale.ln() - (z * z).ln_1p()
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
        _ => {
            return Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("`{}` is a multivariate distribution", family.as_str()),
            };
        }
    };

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
            message: format!("non-finite log-density in `{}`", family.as_str()),
        }
    }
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

/// Evaluates `mv_normal(mu, cov)` log-density directly via textbook Cholesky.
#[must_use]
pub fn mv_normal_logp(x: &[f64], mu: &[f64], cov: &[f64], site: SourceSpan) -> Outcome {
    let n = x.len();
    if mu.len() != n || cov.len() != n * n {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_normal dimension mismatch".into(),
        };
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
    if mu.len() != n || l.len() != n * n {
        return Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: "mv_normal_chol dimension mismatch".into(),
        };
    }
    for i in 0..n {
        if l[i * n + i] <= 0.0 || !l[i * n + i].is_finite() {
            return Outcome::Fault {
                site,
                kind: FaultKind::NonPositiveDefinite,
                message: "mv_normal_chol diagonal must be strictly positive".into(),
            };
        }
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
    if logp.is_finite() {
        Outcome::Finite(logp)
    } else {
        Outcome::Fault {
            site,
            kind: FaultKind::Infinity,
            message: "non-finite mv_normal_prec log-density".into(),
        }
    }
}
