//! Halton radical-inverse sequence and exact `chi^2_nu / nu` inverse CDF helpers used by
//! [`crate::cascade`].

use numenomics_core::special::{gamma_p, gamma_q, lgamma, normal_quantile};

/// Base-`base` radical-inverse (Halton) coordinate in `[0, 1)` for 1-based index `idx`.
pub(crate) fn halton_value(mut idx: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base as f64;
    while idx > 0 {
        f /= b;
        r += f * (idx % base) as f64;
        idx /= base;
    }
    r
}

/// Exact inverse CDF of `chi^2_nu / nu` at `p in (0, 1)`.
///
/// Uses closed forms for `nu = 1` (squared normal) and `nu = 2` (exponential), and
/// safeguarded Newton-Raphson + bisection on `gamma_p(nu/2, nu*x/2) = p` otherwise,
/// preserving exact marginal `t_nu` distribution under Cranley-Patterson RQMC shifts.
pub fn chi2_over_nu_quantile(p: f64, nu: f64) -> f64 {
    let p = p.clamp(f64::EPSILON, 1.0 - f64::EPSILON);
    if (nu - 2.0).abs() <= f64::EPSILON {
        let q = if p <= 0.5 {
            -(-p).ln_1p()
        } else {
            -(1.0 - p).ln()
        };
        return q.max(f64::MIN_POSITIVE);
    }
    let a = 0.5 * nu;
    let gln = lgamma(a);
    let upper = p > 0.5;
    let target = if upper { 1.0 - p } else { p };

    let mut y = if !upper && p < 1e-2 {
        // Exact small-x asymptotic inversion of P(a, y) ≈ y^a / (a * Gamma(a)).
        let log_y = (p.ln() + a.ln() + gln) / a;
        if log_y > -700.0 {
            log_y.exp().max(f64::MIN_POSITIVE)
        } else {
            f64::MIN_POSITIVE
        }
    } else {
        let z = normal_quantile(p);
        let wh = 1.0 - 1.0 / (9.0 * a) + z / (9.0 * a).sqrt();
        (a * wh.max(0.05).powi(3)).max(f64::MIN_POSITIVE)
    };

    // Signed monotone residual: negative when y is too small, positive when y is too large.
    let residual = |yv: f64| -> f64 {
        if upper {
            target - gamma_q(a, yv)
        } else {
            gamma_p(a, yv) - target
        }
    };

    let mut lo = y;
    while residual(lo) > 0.0 && lo > f64::MIN_POSITIVE * 16.0 {
        lo *= 0.5;
    }
    let mut hi = y.max(lo * 2.0);
    while residual(hi) < 0.0 && hi < 1e100 {
        hi *= 2.0;
    }
    y = y.clamp(lo, hi);

    let tol_prob = 1e-13 * target;
    for _ in 0..128 {
        let f = residual(y);
        if f.abs() <= tol_prob || (hi - lo) <= 4.0 * f64::EPSILON * y.max(f64::MIN_POSITIVE) {
            break;
        }
        if f < 0.0 {
            lo = y;
        } else {
            hi = y;
        }
        let log_pdf = (a - 1.0) * y.ln() - y - gln;
        let step = if log_pdf > -700.0 {
            f / log_pdf.exp()
        } else {
            f64::NAN
        };
        let cand = y - step;
        y = if cand > lo && cand < hi && cand.is_finite() {
            cand
        } else if lo > 0.0 && hi > 4.0 * lo {
            (lo * hi).sqrt()
        } else {
            f64::midpoint(lo, hi)
        };
    }
    (2.0 * y / nu).max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_over_nu_quantile_inverts_gamma_p() {
        for nu in [1.0, 1.000_001, 1.5, 1.8, 2.0, 3.0] {
            for p in [
                1e-12,
                1e-9,
                1e-6,
                0.01,
                0.1,
                0.5,
                0.9,
                0.99,
                1.0 - 1e-6,
                1.0 - 1e-12,
                1.0 - f64::EPSILON,
            ] {
                let x = chi2_over_nu_quantile(p, nu);
                if p <= 0.5 {
                    let cdf = gamma_p(0.5 * nu, 0.5 * nu * x);
                    let rel = (cdf - p).abs() / p;
                    assert!(
                        rel < 1e-10,
                        "nu={nu}, p={p:e}: x={x:e}, cdf={cdf:e}, rel={rel:e}"
                    );
                } else {
                    let q = 1.0 - p;
                    let sf = gamma_q(0.5 * nu, 0.5 * nu * x);
                    let rel = (sf - q).abs() / q;
                    assert!(
                        rel < 1e-9,
                        "nu={nu}, p={p}: x={x:e}, sf={sf:e}, q={q:e}, rel={rel:e}"
                    );
                }
            }
        }
    }
}
