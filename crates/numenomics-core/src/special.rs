//! Scalar `f64` special functions. This module holds the only plain implementation of each.
//!
//! Each function states its definition, its values at the edges, and an accuracy bound that
//! `tests/special_contracts.rs` checks against 60-digit reference values.
//!
//! Rules that hold for the whole module:
//!
//! - NaN in, NaN out, whatever the other arguments are.
//! - The value at `+-inf` is the limit, where there is one.
//! - Log-space sums treat `-inf` as the logarithm of zero.
//!
//! `eps` is `f64::EPSILON`, `2^-52`. A bound is relative unless it says "absolute". The slice
//! kernels in [`vmath`](crate::vmath) compute some of the same functions for whole arrays.

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use core::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

use crate::vmath::{
    digamma_one, erf_one, erfc_one, erfcx_nonneg as erfcx_nonneg_impl, exp_one, ln_1p_unit,
    normal_lcdf_one, split_square,
};

/// `ln(2 pi) / 2`, correctly rounded.
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;
/// `ln(pi)`, correctly rounded.
pub const LN_PI: f64 = 1.144_729_885_849_400_2;

/// NaN-propagating maximum (`CMP-03` / IEEE 754-2019 `maximum`).
///
/// Unlike [`f64::max`], never silently swallows a `NaN` operand: returns `NaN` whenever either
/// `a` or `b` is `NaN`. Breaks `+0.0` vs `-0.0` ties toward `+0.0`.
#[inline]
#[must_use]
#[allow(clippy::float_cmp)]
pub fn fmax_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b || (a == b && a.is_sign_positive()) {
        a
    } else {
        b
    }
}

/// NaN-propagating minimum (`CMP-03` / IEEE 754-2019 `minimum`).
///
/// Unlike [`f64::min`], never silently swallows a `NaN` operand: returns `NaN` whenever either
/// `a` or `b` is `NaN`. Breaks `+0.0` vs `-0.0` ties toward `-0.0`.
#[inline]
#[must_use]
#[allow(clippy::float_cmp)]
pub fn fmin_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

/// Below this the vector `exp` nears the point where it flushes to zero.
const LOGISTIC_TAIL: f64 = -700.0;

// ---------------------------------------------------------------------------
// Logistic functions
// ---------------------------------------------------------------------------

/// `(ln(1 + e^x), 1 / (1 + e^-x))`: [`softplus`] and its derivative [`sigmoid`] from one `exp`.
///
/// Uses `ln(1 + e^x) = max(x, 0) + ln(1 + e^-|x|)` (pudding `stable_softplus`) and
/// `sigmoid(x) = e^x / (1 + e^x)` for `x <= 0` (pudding `sigmoid_eq_logistic`), so nothing
/// overflows or cancels. Both results have an error below `4 eps` on the whole line, subnormal
/// results excepted. Limits: `(0, 0)` at `-inf` and `(inf, 1)` at `+inf`.
#[inline]
#[must_use]
pub fn softplus_and_sigmoid(x: f64) -> (f64, f64) {
    if x < LOGISTIC_TAIL {
        // Both equal `e^x` up to a relative error of `e^x`.
        let e = x.exp();
        return (e, e);
    }
    let e = exp_one::<false>(-x.abs());
    let tail = ln_1p_unit::<false>(e);
    let inv = 1.0 / (1.0 + e);
    if x > 0.0 {
        (x + tail, inv)
    } else {
        (tail, e * inv)
    }
}

/// `ln(1 + e^x)`. See [`softplus_and_sigmoid`] for the contract.
#[inline]
#[must_use]
pub fn softplus(x: f64) -> f64 {
    softplus_and_sigmoid(x).0
}

/// Logistic function `1 / (1 + e^-x)`. See [`softplus_and_sigmoid`] for the contract.
#[inline]
#[must_use]
pub fn sigmoid(x: f64) -> f64 {
    if x < LOGISTIC_TAIL {
        return x.exp();
    }
    let e = exp_one::<false>(-x.abs());
    let inv = 1.0 / (1.0 + e);
    if x > 0.0 { inv } else { e * inv }
}

/// `ln sigmoid(x) = -ln(1 + e^-x)`, as accurate as [`softplus`].
#[inline]
#[must_use]
pub fn log_sigmoid(x: f64) -> f64 {
    -softplus(-x)
}

/// `ln(ln(1 + e^x))` (`ln softplus(x)`), finite across the full real line.
///
/// Uses the asymptotic split `ln(softplus(x)) = x + ln(ln(1 + e^x) / e^x)` (pudding
/// `log_softplus_asymp_split`): for `x < -37` the correction is `< 5e-17` (`< 0.01 eps`
/// relative to `|x|`), so `x` itself is exact down to `-inf` without subnormal underflow;
/// for `x > 37`, `ln(x)` is exact up to `+inf`. Error is below `4 eps max(1, |ln softplus(x)|)`.
#[inline]
#[must_use]
pub fn log_softplus(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < -37.0 {
        x
    } else if x > 37.0 {
        x.ln()
    } else {
        softplus(x).ln()
    }
}

/// Tail-stable inverse Cauchy link `1/2 + atan(x) / pi`.
///
/// For `x < -1` uses the exact identity `1/2 + atan(x) / pi = atan(-1 / x) / pi` (pudding
/// `cauchitInv_neg_tail`), avoiding catastrophic cancellation in the lower tail. Error is below
/// `4 eps` across the whole line. Limits: `0` at `-inf` and `1` at `+inf`.
#[inline]
#[must_use]
pub fn cauchit_inv(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < -1.0 {
        (-1.0 / x).atan() / PI
    } else {
        0.5 + x.atan() / PI
    }
}

/// Overflow-free `ln(1 + z^2)` for Cauchy log-densities.
///
/// For `|z| > 1e50` uses `2 ln|z| + ln(1 + (1/|z|)^2)` (pudding `cauchy_log1p_large_z_recip`),
/// avoiding `z^2` overflow for `|z| > 1.34e154`. Error is below `4 eps` for every finite `z`.
#[inline]
#[must_use]
pub fn log1p_sq(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    let az = z.abs();
    if az > 1e50 {
        let inv = 1.0 / az;
        2.0 * az.ln() + (inv * inv).ln_1p()
    } else {
        (az * az).ln_1p()
    }
}

/// Overflow-free `ln(1 + z^2 / nu)` for `nu > 0` (Student-t log-densities).
///
/// Scales by `s = sqrt(nu)` (pudding `studentT_log1p_sqrt_ratio`) and switches to
/// `2 ln|z| - ln nu + ln(1 + (s / |z|)^2)` for `|z| > 1e50 * s` (pudding
/// `studentT_log1p_large_z_sqrt`), preventing intermediate overflow for all finite `z` and
/// finite `nu > 0`. NaN for `nu <= 0` or NaN inputs.
#[inline]
#[must_use]
pub fn log1p_sq_div(z: f64, nu: f64) -> f64 {
    if z.is_nan() || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if nu == f64::INFINITY {
        return if z.is_infinite() { f64::NAN } else { 0.0 };
    }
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

// ---------------------------------------------------------------------------
// Sums and differences in log space
// ---------------------------------------------------------------------------

/// `ln(e^a + e^b)`.
///
/// Uses `max(a, b) + ln(1 + e^-|a - b|)` (pudding `logAddExp_eq_log`). The absolute error is
/// below `4 eps max(1, |a|, |b|)`. Where one argument is zero and the other negative, the result is
/// as accurate as [`softplus`], relative to its size.
///
/// Symmetric in its arguments. `-inf` is neutral, `+inf` absorbs everything but NaN, and the
/// result is NaN if either argument is, even if the other one is infinite.
#[inline]
#[must_use]
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    // `hi - lo` is NaN if an argument is, and for two equal infinities.
    if hi.is_infinite() && !lo.is_nan() {
        return hi;
    }
    hi + softplus(lo - hi)
}

/// `ln(sum_i e^x_i)`.
///
/// Takes out one maximal term, `m + ln(1 + sum_{i != argmax} e^(x_i - m))` (pudding
/// `logSumExp_shift`), which keeps every exponential in `[0, 1]`. For `n` entries with maximum `m`
/// the absolute error is below `(n + 4) eps + eps |m|`. The other terms are not added to 1, so a
/// sum that they only just move away from `m = 0` keeps its relative accuracy.
///
/// The empty sum is `-inf`, entries of `-inf` add nothing, and `+inf` absorbs everything but
/// NaN. The result is NaN if any entry is.
#[must_use]
pub fn log_sum_exp(xs: &[f64]) -> f64 {
    let (mut at, mut max) = (0, f64::NEG_INFINITY);
    for (i, &x) in xs.iter().enumerate() {
        if x.is_nan() {
            return f64::NAN;
        }
        if x > max {
            (at, max) = (i, x);
        }
    }
    if !max.is_finite() {
        return max;
    }
    let others = xs[..at].iter().chain(&xs[at + 1..]);
    max + others.map(|&x| (x - max).exp()).sum::<f64>().ln_1p()
}

/// `ln(e^a - e^b)` for `b <= a`.
///
/// Uses `a + ln(1 - e^(b - a))` (pudding `log_diff_exp_identity`), through `expm1` for close
/// arguments and `ln_1p` for distant ones. The absolute error is below `4 eps max(1, |a|)` plus
/// what the rounding of `b - a` causes: at most `eps |b - a| / (e^(a - b) - 1)`.
///
/// `-inf` for `a == b`, which includes two equal infinities, and NaN for `b > a`, where the
/// difference is negative.
#[must_use]
#[allow(clippy::float_cmp)] // `a == b` is the boundary of the domain.
pub fn log_diff_exp(a: f64, b: f64) -> f64 {
    if b < a {
        if a == f64::INFINITY {
            return a;
        }
        let d = b - a;
        if d > -LN_2 {
            a + (-d.exp_m1()).ln()
        } else {
            a + (-d.exp()).ln_1p()
        }
    } else if a == b {
        f64::NEG_INFINITY
    } else {
        f64::NAN
    }
}

// ---------------------------------------------------------------------------
// Error function and the normal distribution
// ---------------------------------------------------------------------------

/// Error function `2 / sqrt(pi) int_0^x e^(-t^2) dt`.
///
/// Odd, with an error below `8 eps` on the whole line. `+-1` at `+-inf`.
#[inline]
#[must_use]
pub fn erf(x: f64) -> f64 {
    erf_one::<false>(x)
}

/// Complementary error function `1 - erf(x)`, without cancellation for large `x`.
///
/// Error below `16 eps` down to the smallest normal result, near `x = 26.5`. The result is
/// subnormal up to `x = 27.2` and zero beyond. `2` at `-inf`.
#[inline]
#[must_use]
pub fn erfc(x: f64) -> f64 {
    erfc_one::<false>(x)
}

/// Scaled complementary error function `exp(x^2) * erfc(x)` for `x >= 0`.
///
/// Error below `16 eps` across `[0, +inf)`, returning `1` at `0` and `0` at `+inf`.
#[inline]
#[must_use]
pub fn erfcx_nonneg(x: f64) -> f64 {
    crate::vmath::erfcx_nonneg::<false>(x)
}

/// Full-domain scaled complementary error function `exp(x^2) * erfc(x)`.
#[inline]
#[must_use]
pub fn erfcx(x: f64) -> f64 {
    if x >= 0.0 {
        crate::vmath::erfcx_nonneg::<false>(x)
    } else if x.is_nan() {
        f64::NAN
    } else {
        (x * x).exp() * erfc_one::<false>(x)
    }
}

/// Standard normal distribution function `Phi(x) = erfc(-x / sqrt(2)) / 2`.
///
/// Error below `16 eps` down to the smallest normal result, near `x = -37.5`. A rounded
/// `x / sqrt(2)` would cost `x^2 eps` there, so the exponent is formed from `x` itself.
#[must_use]
pub fn normal_cdf(x: f64) -> f64 {
    if x >= 0.0 {
        // `Phi(x) = 1 - Phi(-x)` (pudding `normal_cdf_symmetry`).
        return 1.0 - normal_cdf_nonpos(-x);
    }
    normal_cdf_nonpos(x)
}

fn normal_cdf_nonpos(x: f64) -> f64 {
    if x < -40.0 {
        return 0.0;
    }
    // e^(-x^2 / 2) erfcx(-x / sqrt(2)) / 2, with half of the exponential applied last so that a
    // subnormal result is rounded once.
    let (hi, lo) = split_square(-x);
    let half = exp_one::<false>(-0.25 * hi);
    let scaled = 0.5 * erfcx_nonneg_impl::<false>(-x * FRAC_1_SQRT_2) * exp_one::<false>(-0.5 * lo);
    (half * scaled) * half
}

/// `ln Phi(x)`, finite for every finite `x` with `x^2` in range, where `Phi` itself underflows.
///
/// Error below `16 eps` down to the smallest normal result, near `x = 37.5`. `-inf` at `-inf` and
/// `0` at `+inf`.
#[inline]
#[must_use]
pub fn normal_lcdf(x: f64) -> f64 {
    if x > 1.0 {
        // `ln(1 - Phi(-x))`. The result is about `-Phi(-x)`, and the vector kernel, which rounds
        // `x / sqrt(2)`, would lose `x^2 eps` of it.
        return (-normal_cdf_nonpos(-x)).ln_1p();
    }
    normal_lcdf_one::<false>(x)
}

/// `ln(1 - Phi(x))`, which is [`normal_lcdf`] at `-x` (pudding `normal_lccdf_symmetry`).
#[inline]
#[must_use]
pub fn normal_lccdf(x: f64) -> f64 {
    normal_lcdf(-x)
}

/// Standard normal quantile: the `x` with `Phi(x) = p`.
///
/// Acklam's rational approximation (error `1.2e-9`) followed by one Halley step, which cubes the
/// error. The step solves for `erf` in the centre and for `ln Phi` in the tail, so the error is
/// below `8 eps` for every `p` in `(0, 1)`, subnormal `p` and `p` next to `1/2` included.
/// `normal_quantile(1 - p) == -normal_quantile(p)` whenever `1 - p` is exact.
///
/// Outside `(0, 1)` this is the generalized inverse `inf { x : Phi(x) >= p }`: `-inf` for
/// `p <= 0` and `+inf` for `p >= 1`. A probability that rounding pushed over an end is thus
/// harmless. NaN stays NaN.
#[must_use]
pub fn normal_quantile(p: f64) -> f64 {
    const TAIL: f64 = 0.024_25;
    if p.is_nan() {
        return f64::NAN;
    }
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p < TAIL {
        normal_quantile_tail(p)
    } else if p > 1.0 - TAIL {
        // `1 - p` is exact for `p >= 1/2`.
        -normal_quantile_tail(1.0 - p)
    } else {
        normal_quantile_centre(p - 0.5)
    }
}

/// The `x` with `Phi(x) = 1/2 + q`, for `|q| < 0.476`.
fn normal_quantile_centre(q: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 6] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
        1.0,
    ];
    let r = q * q;
    let x = q * horner(&A, r) / horner(&B, r);
    // Halley step for `erf(x / sqrt(2)) / 2 = q`, which has no cancellation near `q = 0`.
    let residual = 0.5 * erf(x * FRAC_1_SQRT_2) - q;
    let u = residual * (0.5 * x * x + HALF_LN_2PI).exp();
    x - u / (1.0 + 0.5 * x * u)
}

/// The `x` with `Phi(x) = p`, for `0 < p < 0.025`.
fn normal_quantile_tail(p: f64) -> f64 {
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 5] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
        1.0,
    ];
    let ln_p = p.ln();
    let r = (-2.0 * ln_p).sqrt();
    let x = horner(&C, r) / horner(&D, r);
    // Halley step for `ln Phi(x) = ln p`. With the hazard `h = phi / Phi`, the derivatives of
    // `ln Phi` are `h` and `-h (x + h)`. Unlike `Phi(x) - p`, this cannot underflow.
    let lcdf = normal_lcdf(x);
    let residual = lcdf - ln_p;
    let h = (-0.5 * x * x - HALF_LN_2PI - lcdf).exp();
    x - residual / (h + 0.5 * residual * (x + h))
}

/// Polynomial with the coefficient of the highest power first.
#[inline]
fn horner(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().fold(0.0, |acc, &c| acc * x + c)
}

// ---------------------------------------------------------------------------
// Gamma function and its derivatives
// ---------------------------------------------------------------------------

/// Stirling correction `ln Gamma(x) - [(x - 1/2) ln x - x + ln(2 pi) / 2]` for `x >= 10`.
fn stirling_tail(x: f64) -> f64 {
    let r = 1.0 / x;
    let r2 = r * r;
    r * (1.0 / 12.0
        + r2 * (-1.0 / 360.0
            + r2 * (1.0 / 1260.0
                + r2 * (-1.0 / 1680.0
                    + r2 * (1.0 / 1188.0 + r2 * (-691.0 / 360_360.0 + r2 * (1.0 / 156.0)))))))
}

/// `ln |Gamma(x)|`.
///
/// The recurrence `Gamma(x + 1) = x Gamma(x)` moves the argument to `x >= 10`, where Stirling's
/// series is accurate to rounding. Reflection serves `x < 1/2`. The absolute error is below
/// `32 eps max(1, |ln |Gamma(x)||)` for `x > 0`. It is absolute near the zeros at `1` and `2`,
/// so a small result has few correct digits. For `x < 0` the bound also needs a distance from
/// the poles and grows with `|x| ln |x|`.
///
/// `+inf` at the poles `0, -1, -2, ...` and at `+-inf`, as in C.
#[must_use]
pub fn lgamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() || (x <= 0.0 && x.fract() == 0.0) {
        return f64::INFINITY;
    }
    if (x - 1.0).abs() == 0.0 || (x - 2.0).abs() == 0.0 {
        return 0.0;
    }
    if x.abs() < 1e-17 {
        // `Gamma(x) = 1 / x - gamma + O(x)`.
        return -x.abs().ln();
    }
    if x < 0.5 {
        // Gamma(x) Gamma(1 - x) = pi / sin(pi x). The reduction to |r| <= 1/2 is exact.
        let r = x - x.round();
        return LN_PI - (PI * r).sin().abs().ln() - lgamma(1.0 - x);
    }
    let mut z = x;
    let mut product = 1.0;
    while z < 10.0 {
        product *= z;
        z += 1.0;
    }
    // (z - 1/2) ln z - z = (z - 1/2) (ln z - 1) - 1/2 overflows only if the result does.
    let shift = if product > 1.0 { product.ln() } else { 0.0 };
    (z - 0.5) * (z.ln() - 1.0) + (HALF_LN_2PI - 0.5) + stirling_tail(z) - shift
}

/// `n!` for small `n`.
fn factorial(n: u32) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * f64::from(k))
}

/// Polygamma function `psi^(n)(x)`, the derivative of order `n + 1` of `ln Gamma`, for `x > 0`
/// and `n <= 6`.
///
/// The recurrence moves the argument to `x >= 16 + n`, where the asymptotic series is accurate
/// to rounding. The error is below `64 eps`, except that it is absolute for `n = 0` near the
/// zero of the digamma function at `1.4616`.
///
/// NaN for `x <= 0` and for `n > 6`. At `+inf`: `+inf` for `n = 0`, else `0`.
#[must_use]
pub fn polygamma(n: u32, x: f64) -> f64 {
    // Bernoulli numbers B_2k, k = 1..=8.
    const B2K: [f64; 8] = [
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
        7.0 / 6.0,
        -3617.0 / 510.0,
    ];
    if n == 0 {
        return digamma_one::<false>(x);
    }
    if x.is_nan() || x <= 0.0 || n > 6 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    let mut z = x;
    let mut acc = 0.0;
    let nf = factorial(n);
    let sign_n = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
    let shift_to = 16.0 + f64::from(n);
    while z < shift_to {
        // psi^(n)(z) = psi^(n)(z + 1) - (-1)^n n! / z^(n + 1)
        acc -= sign_n * nf / z.powi((n + 1).cast_signed());
        z += 1.0;
    }
    // (-1)^(n+1) [ (n-1)!/z^n + n!/(2 z^(n+1)) + sum_k B_2k (2k+n-1)! / ((2k)! z^(2k+n)) ]
    let ni = n.cast_signed();
    let mut s = factorial(n - 1) / z.powi(ni) + nf / (2.0 * z.powi(ni + 1));
    for (k, b) in (1_u32..).zip(&B2K) {
        let num = factorial(2 * k + n - 1);
        let den = factorial(2 * k) * z.powi((2 * k + n).cast_signed());
        s += b * num / den;
    }
    let asym = -sign_n * s;
    asym + acc
}

/// Digamma function `psi(x) = d/dx ln Gamma(x)` for `x > 0`: [`polygamma`] of order 0.
#[must_use]
pub fn digamma(x: f64) -> f64 {
    polygamma(0, x)
}

// ---------------------------------------------------------------------------
// Incomplete gamma and beta functions
// ---------------------------------------------------------------------------

/// Cap on the terms of a series or continued fraction. Near the mean they need about
/// `10 sqrt(a)` terms.
const MAX_TERMS: u32 = 200_000;

/// `ln z - psi(z)` for `z >= 10`, strictly positive and cancellation-free.
#[inline]
fn digamma_tail(z: f64) -> f64 {
    let r = 1.0 / z;
    let r2 = r * r;
    0.5 * r
        + r2 * (1.0 / 12.0
            + r2 * (-1.0 / 120.0
                + r2 * (1.0 / 252.0
                    + r2 * (-1.0 / 240.0
                        + r2 * (1.0 / 132.0
                            + r2 * (-691.0 / 32_760.0
                                + r2 * (1.0 / 12.0 - 3617.0 / 8160.0 * r2)))))))
}

/// Cancellation-free `ln x - psi(a)` for `a > 0, x > 0`.
#[inline]
fn ln_x_minus_digamma(a: f64, x: f64) -> f64 {
    if a < 10.0 {
        return x.ln() - digamma(a);
    }
    let mu = (x - a) / a;
    let ln_ratio = if mu.abs() < 0.5 {
        mu.ln_1p()
    } else {
        (x / a).ln()
    };
    ln_ratio + digamma_tail(a)
}

/// Cancellation-free `ln x - psi(a + 1)` for `a > 0, x > 0` (avoids `1/a` cancellation for tiny `a`).
#[inline]
fn ln_x_minus_digamma_plus1(a: f64, x: f64) -> f64 {
    if a < 10.0 {
        return x.ln() - digamma(a + 1.0);
    }
    ln_x_minus_digamma(a, x) - 1.0 / a
}

/// Cancellation-free `psi(a + b) - psi(a)` for `a > 0, b > 0`.
#[inline]
fn digamma_sum_minus(a: f64, b: f64) -> f64 {
    if a < 10.0 {
        return digamma(a + b) - digamma(a);
    }
    let r = b / a;
    let ln_ratio = if r < 0.5 {
        r.ln_1p()
    } else {
        ((a + b) / a).ln()
    };
    ln_ratio + digamma_tail(a) - digamma_tail(a + b)
}

/// Cancellation-free `psi(a + b) - psi(a + 1)` for `a > 0, b > 0` (avoids `1/a` cancellation for tiny `a`).
#[inline]
fn digamma_sum_minus_plus1(a: f64, b: f64) -> f64 {
    if a < 10.0 {
        return digamma(a + b) - digamma(a + 1.0);
    }
    digamma_sum_minus(a, b) - 1.0 / a
}

/// Cancellation-free `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)` for `a, b > 0`.
#[must_use]
pub fn ln_beta(a: f64, b: f64) -> f64 {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) {
        return f64::NAN;
    }
    let (p, q) = if a <= b { (a, b) } else { (b, a) };
    if p >= 10.0 {
        let u = p / q;
        let ln_q_over_pq = -u.ln_1p();
        let ln_p_over_pq = (p / (p + q)).ln();
        (p - 0.5) * ln_p_over_pq
            + (q - 0.5) * ln_q_over_pq
            + (HALF_LN_2PI - 0.5 * (p + q).ln())
            + stirling_tail(p)
            + stirling_tail(q)
            - stirling_tail(p + q)
    } else if q >= 10.0 {
        let u = p / q;
        let ln1p_u = u.ln_1p();
        let q_u_minus_ln1p = if u < 1e-4 {
            p * u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u / 6.0))))
        } else {
            p - q * ln1p_u
        };
        lgamma(p) + q_u_minus_ln1p + 0.5 * ln1p_u - p * (p + q).ln() + stirling_tail(q)
            - stirling_tail(p + q)
    } else {
        lgamma(p) + lgamma(q) - lgamma(p + q)
    }
}

/// Cancellation-free `-ln(a * B(a, b)) = ln Gamma(a + b) - ln Gamma(a + 1) - ln Gamma(b)`.
#[inline]
fn neg_ln_a_beta(a: f64, b: f64) -> f64 {
    if a < 10.0 && b < 10.0 {
        lgamma(a + b) - lgamma(a + 1.0) - lgamma(b)
    } else if a < 10.0 {
        // `b >= 10`: avoid `lgamma(a)` + `a.ln()` cancellation when `a` is tiny by replacing
        // `lgamma(a) + a.ln()` with `lgamma(a + 1)`.
        let u = a / b;
        let ln1p_u = u.ln_1p();
        let b_u_minus_ln1p = if u < 1e-4 {
            a * u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * (0.2 - u / 6.0))))
        } else {
            a - b * ln1p_u
        };
        -(lgamma(a + 1.0) + b_u_minus_ln1p + 0.5 * ln1p_u - a * (a + b).ln() + stirling_tail(b)
            - stirling_tail(a + b))
    } else {
        -ln_beta(a, b) - a.ln()
    }
}

/// Log complement `ln(1 - exp(ln_u))` for `ln_u <= 0`, avoiding cancellation in both regimes.
#[inline]
fn ln1mexp(ln_u: f64) -> f64 {
    if ln_u >= 0.0 {
        f64::NEG_INFINITY
    } else if ln_u > -LN_2 {
        (-ln_u.exp_m1()).ln()
    } else {
        (-ln_u.exp()).ln_1p()
    }
}

/// Derivative multiplier `d ln(1 - exp(ln_u)) / d ln_u = -exp(ln_u) / (1 - exp(ln_u))`
/// for `ln_u < 0`. Returns `0.0` at `-inf` and at `>= 0` (boundary clamp).
#[inline]
fn d_ln1mexp(ln_u: f64) -> f64 {
    if ln_u.is_nan() || ln_u >= 0.0 || ln_u == f64::NEG_INFINITY {
        0.0
    } else {
        let e = ln_u.exp();
        if e == 0.0 { 0.0 } else { e / ln_u.exp_m1() }
    }
}

/// The tail of the gamma distribution that its expansion yields directly, as a logarithm.
enum GammaTail {
    Lower(f64),
    Upper(f64),
}

/// Tail of the gamma distribution together with exact partials `(d/da, d/dx)` of the log-tail.
enum GammaTailGrad {
    Lower {
        ln_p: f64,
        d_ln_p_da: f64,
        d_ln_p_dx: f64,
    },
    Upper {
        ln_q: f64,
        d_ln_q_da: f64,
        d_ln_q_dx: f64,
    },
}

/// `ln(x^a e^-x / Gamma(a))` for `a, x > 0`.
fn ln_gamma_kernel(a: f64, x: f64) -> f64 {
    if a < 10.0 {
        return a * x.ln() - x - lgamma(a);
    }
    // With Stirling's formula the terms of size `a ln a` cancel exactly, not in rounding.
    let mu = (x - a) / a;
    let deviance = if mu.abs() < 0.5 {
        a * (mu - mu.ln_1p())
    } else {
        (x - a) - a * (x / a).ln()
    };
    0.5 * a.ln() - HALF_LN_2PI - stirling_tail(a) - deviance
}

/// `ln(x^a e^-x / Gamma(a + 1))` for `a, x > 0` (cancellation-free as `a -> 0+`).
#[inline]
fn ln_gamma_kernel_div_a(a: f64, x: f64) -> f64 {
    if a < 10.0 {
        a * x.ln() - x - lgamma(a + 1.0)
    } else {
        ln_gamma_kernel(a, x) - a.ln()
    }
}

/// Series for the lower tail if `x < a + 1`, else Lentz's continued fraction for the upper one.
/// Needs `a > 0` and `0 < x < inf`.
fn gamma_tail(a: f64, x: f64) -> GammaTail {
    if x < a + 1.0 {
        let ln_k_div_a = ln_gamma_kernel_div_a(a, x);
        let mut denominator = a;
        let mut term = 1.0;
        let mut sum = 1.0;
        for _ in 0..MAX_TERMS {
            denominator += 1.0;
            term *= x / denominator;
            sum += term;
            if term < sum * (0.25 * f64::EPSILON) {
                break;
            }
        }
        return GammaTail::Lower(fmin_nan(ln_k_div_a + sum.ln(), 0.0));
    }
    let ln_kernel = ln_gamma_kernel(a, x);
    let mut b = x + 1.0 - a;
    let mut inv_c = 0.0;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..MAX_TERMS {
        let i = f64::from(i);
        let numerator = -i * (i - a);
        b += 2.0;
        d = 1.0 / lentz_nonzero(numerator * d + b);
        let wc = lentz_nonzero(b + numerator * inv_c);
        inv_c = 1.0 / wc;
        let step = d * wc;
        h *= step;
        if (step - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    GammaTail::Upper(fmin_nan(ln_kernel + h.ln(), 0.0))
}

/// Series (`x < a + 1`) or Lentz continued fraction (`x >= a + 1`) with exact dual-number
/// differentiation in `a` and exact analytical log-derivative in `x`.
fn gamma_tail_with_grad(a: f64, x: f64) -> GammaTailGrad {
    if x < a + 1.0 {
        let ln_k_div_a = ln_gamma_kernel_div_a(a, x);
        let d_ln_k_da = ln_x_minus_digamma_plus1(a, x);
        let mut denom = a;
        let mut term = 1.0;
        let mut dterm = 0.0;
        let mut sum = 1.0;
        let mut dsum = 0.0;
        for _ in 0..MAX_TERMS {
            denom += 1.0;
            let ratio = x / denom;
            let next_term = term * ratio;
            let next_dterm = dterm * ratio - next_term / denom;
            term = next_term;
            dterm = next_dterm;
            sum += term;
            dsum += dterm;
            if term <= sum * (0.25 * f64::EPSILON)
                && dterm.abs() <= (dsum.abs() + 1e-300) * (0.25 * f64::EPSILON)
            {
                break;
            }
        }
        let ln_p = fmin_nan(ln_k_div_a + sum.ln(), 0.0);
        let d_ln_p_da = d_ln_k_da + dsum / sum;
        let d_ln_p_dx = a / (x * sum);
        return GammaTailGrad::Lower {
            ln_p,
            d_ln_p_da,
            d_ln_p_dx,
        };
    }
    let ln_kernel = ln_gamma_kernel(a, x);
    let d_ln_k_da = ln_x_minus_digamma(a, x);
    let mut b = x + 1.0 - a;
    let mut inv_c = 0.0;
    let mut d_inv_c = 0.0;
    let mut d = 1.0 / b;
    let mut dd = d * d;
    let mut h = d;
    let mut d_ln_h = d;
    for i in 1..MAX_TERMS {
        let fi = f64::from(i);
        let ni = -fi * (fi - a);
        b += 2.0;
        let mut wd = ni * d + b;
        let mut dwd = fi * d + ni * dd - 1.0;
        if wd.abs() < 1e-300 {
            wd = 1e-300;
            dwd = 0.0;
        }
        d = 1.0 / wd;
        dd = -dwd * d * d;
        let mut wc = b + ni * inv_c;
        let mut dwc = -1.0 + fi * inv_c + ni * d_inv_c;
        if wc.abs() < 1e-300 {
            wc = 1e-300;
            dwc = 0.0;
        }
        inv_c = 1.0 / wc;
        d_inv_c = -dwc * inv_c * inv_c;
        let step = d * wc;
        let d_ln_step = dwc * inv_c - dwd * d;
        h *= step;
        d_ln_h += d_ln_step;
        if (step - 1.0).abs() <= f64::EPSILON
            && d_ln_step.abs() <= f64::EPSILON * (1.0 + d_ln_h.abs())
        {
            break;
        }
    }
    let ln_q = fmin_nan(ln_kernel + h.ln(), 0.0);
    let d_ln_q_da = d_ln_k_da + d_ln_h;
    let d_ln_q_dx = -1.0 / (x * h);
    GammaTailGrad::Upper {
        ln_q,
        d_ln_q_da,
        d_ln_q_dx,
    }
}

/// Replaces a vanishing Lentz denominator by a tiny one.
#[inline]
fn lentz_nonzero(x: f64) -> f64 {
    if x.abs() < 1e-300 { 1e-300 } else { x }
}

/// Regularized lower incomplete gamma function `P(a, x) = int_0^x t^(a-1) e^-t dt / Gamma(a)`:
/// the distribution function of a `Gamma(a, 1)` variable.
///
/// For `a <= 1e6` the error is below `1e-13` where `P >= 1/2`, and below `1e-13 (1 + |ln P|)`
/// in the lower tail.
///
/// `0` for `x <= 0`, `1` for `x = inf`. NaN unless `a` is positive and finite.
#[must_use]
pub fn gamma_p(a: f64, x: f64) -> f64 {
    match ln_gamma_tails(a, x) {
        Some(GammaTail::Lower(ln_p)) => ln_p.exp(),
        Some(GammaTail::Upper(ln_q)) => -ln_q.exp_m1(),
        None => f64::NAN,
    }
}

/// Regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`: the survival function of
/// a `Gamma(a, 1)` variable. The mirror image of [`gamma_p`], with the same bounds.
#[must_use]
pub fn gamma_q(a: f64, x: f64) -> f64 {
    match ln_gamma_tails(a, x) {
        Some(GammaTail::Lower(ln_p)) => -ln_p.exp_m1(),
        Some(GammaTail::Upper(ln_q)) => ln_q.exp(),
        None => f64::NAN,
    }
}

/// `ln P(a, x)`, finite where [`gamma_p`] underflows. `-inf` for `x <= 0`, `0` for `x = inf`.
#[must_use]
pub fn log_gamma_p(a: f64, x: f64) -> f64 {
    match ln_gamma_tails(a, x) {
        Some(GammaTail::Lower(ln_p)) => ln_p,
        Some(GammaTail::Upper(ln_q)) => ln1mexp(ln_q),
        None => f64::NAN,
    }
}

/// `ln Q(a, x)`, finite where [`gamma_q`] underflows. `0` for `x <= 0`, `-inf` for `x = inf`.
#[must_use]
pub fn log_gamma_q(a: f64, x: f64) -> f64 {
    match ln_gamma_tails(a, x) {
        Some(GammaTail::Lower(ln_p)) => ln1mexp(ln_p),
        Some(GammaTail::Upper(ln_q)) => ln_q,
        None => f64::NAN,
    }
}

/// `ln Q(a, x)`, finite where [`gamma_q`] underflows. The absolute error is below
/// `1e-13 (1 + |ln Q|)`.
#[must_use]
pub fn ln_gamma_q(a: f64, x: f64) -> f64 {
    log_gamma_q(a, x)
}

/// `(ln P(a, x), d/da ln P(a, x), d/dx ln P(a, x))` with exact log-space derivatives.
#[must_use]
pub fn log_gamma_p_and_grad(a: f64, x: f64) -> (f64, f64, f64) {
    if !(a > 0.0 && a.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (f64::NEG_INFINITY, 0.0, 0.0);
    }
    if x == f64::INFINITY {
        return (0.0, 0.0, 0.0);
    }
    match gamma_tail_with_grad(a, x) {
        GammaTailGrad::Lower {
            ln_p,
            d_ln_p_da,
            d_ln_p_dx,
        } => (ln_p, d_ln_p_da, d_ln_p_dx),
        GammaTailGrad::Upper {
            ln_q,
            d_ln_q_da,
            d_ln_q_dx,
        } => {
            let ln_p = ln1mexp(ln_q);
            let s = d_ln1mexp(ln_q);
            (ln_p, s * d_ln_q_da, s * d_ln_q_dx)
        }
    }
}

/// `(ln Q(a, x), d/da ln Q(a, x), d/dx ln Q(a, x))` with exact log-space derivatives.
#[must_use]
pub fn log_gamma_q_and_grad(a: f64, x: f64) -> (f64, f64, f64) {
    if !(a > 0.0 && a.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    if x == f64::INFINITY {
        return (f64::NEG_INFINITY, 0.0, 0.0);
    }
    match gamma_tail_with_grad(a, x) {
        GammaTailGrad::Lower {
            ln_p,
            d_ln_p_da,
            d_ln_p_dx,
        } => {
            let ln_q = ln1mexp(ln_p);
            let s = d_ln1mexp(ln_p);
            (ln_q, s * d_ln_p_da, s * d_ln_p_dx)
        }
        GammaTailGrad::Upper {
            ln_q,
            d_ln_q_da,
            d_ln_q_dx,
        } => (ln_q, d_ln_q_da, d_ln_q_dx),
    }
}

/// `(P(a, x), d/da P(a, x), d/dx P(a, x))` with exact derivatives.
#[must_use]
pub fn gamma_p_and_grad(a: f64, x: f64) -> (f64, f64, f64) {
    if !(a > 0.0 && a.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    if x == f64::INFINITY {
        return (1.0, 0.0, 0.0);
    }
    match gamma_tail_with_grad(a, x) {
        GammaTailGrad::Lower {
            ln_p,
            d_ln_p_da,
            d_ln_p_dx,
        } => {
            let p = ln_p.exp();
            (p, p * d_ln_p_da, p * d_ln_p_dx)
        }
        GammaTailGrad::Upper {
            ln_q,
            d_ln_q_da,
            d_ln_q_dx,
        } => {
            let q = ln_q.exp();
            let p = -ln_q.exp_m1();
            (p, -q * d_ln_q_da, -q * d_ln_q_dx)
        }
    }
}

/// `(Q(a, x), d/da Q(a, x), d/dx Q(a, x))` with exact derivatives.
#[must_use]
pub fn gamma_q_and_grad(a: f64, x: f64) -> (f64, f64, f64) {
    let (p, dp_da, dp_dx) = gamma_p_and_grad(a, x);
    if p.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    // Re-use `gamma_q` for cancellation-free value when `p` is near `1`.
    let q = gamma_q(a, x);
    (q, -dp_da, -dp_dx)
}

/// [`gamma_tail`] on the whole domain; `None` where the result is NaN.
fn ln_gamma_tails(a: f64, x: f64) -> Option<GammaTail> {
    if !(a > 0.0 && a.is_finite()) || x.is_nan() {
        None
    } else if x <= 0.0 {
        Some(GammaTail::Lower(f64::NEG_INFINITY))
    } else if x == f64::INFINITY {
        Some(GammaTail::Upper(f64::NEG_INFINITY))
    } else {
        Some(gamma_tail(a, x))
    }
}

/// Regularized incomplete beta function `I_x(a, b)`: the distribution function of a
/// `Beta(a, b)` variable at `x`.
///
/// Takes `x` and its complement `y = 1 - x`, because only the caller can form both without
/// cancellation; a Student tail has `x = 1 / (1 + u)` and `y = u / (1 + u)`. Then
/// `beta_inc(a, b, x, y) + beta_inc(b, a, y, x) = 1` and both sides are accurate.
///
/// Lentz's continued fraction (DLMF 8.17.22). For `a, b <= 1e4` the error is below `1e-10`
/// where the result is at most `1/2`, and that is an absolute bound elsewhere.
///
/// `0` for `x <= 0`, `1` for `y <= 0`. NaN unless `a` and `b` are positive and finite.
#[must_use]
pub fn beta_inc(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) || x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if y <= 0.0 {
        return 1.0;
    }
    let log_x = x.ln();
    let log_y = y.ln();
    if x < (a + 1.0) / (a + b + 2.0) {
        let ln_i = neg_ln_a_beta(a, b) + a * log_x + b * log_y + beta_fraction(a, b, x).ln();
        fmin_nan(ln_i.exp(), 1.0)
    } else {
        let ln_c = neg_ln_a_beta(b, a) + a * log_x + b * log_y + beta_fraction(b, a, y).ln();
        fmax_nan(-ln_c.exp_m1(), 0.0)
    }
}

/// Regularized incomplete beta function `I_x(a, b)` for `a > 0, b > 0, x in [0, 1]`.
///
/// `0` for `x <= 0`, `1` for `x >= 1`. NaN unless `a` and `b` are positive and finite and `x` is not NaN.
#[must_use]
pub fn inc_beta(a: f64, b: f64, x: f64) -> f64 {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let y = 1.0 - x;
    let log_x = x.ln();
    let log_y = (-x).ln_1p();
    match log_inc_beta_tail(a, b, x, y, log_x, log_y) {
        BetaTail::Direct(ln_i) => ln_i.exp(),
        BetaTail::Comp(ln_c) => -ln_c.exp_m1(),
    }
}

/// Log regularized incomplete beta `ln I_x(a, b)`, finite in deep lower tails where `I_x` underflows.
///
/// `-inf` for `x <= 0`, `0` for `x >= 1`. NaN unless `a, b > 0` are finite and `x` is not NaN.
#[must_use]
pub fn log_inc_beta(a: f64, b: f64, x: f64) -> f64 {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 1.0 {
        return 0.0;
    }
    let y = 1.0 - x;
    let log_x = x.ln();
    let log_y = (-x).ln_1p();
    match log_inc_beta_tail(a, b, x, y, log_x, log_y) {
        BetaTail::Direct(ln_i) => ln_i,
        BetaTail::Comp(ln_c) => ln1mexp(ln_c),
    }
}

/// Complementary log regularized incomplete beta `ln(1 - I_x(a, b)) = ln I_{1-x}(b, a)`,
/// finite in deep upper tails where `1 - I_x` underflows.
///
/// `0` for `x <= 0`, `-inf` for `x >= 1`. NaN unless `a, b > 0` are finite and `x` is not NaN.
#[must_use]
pub fn log_inc_beta_comp(a: f64, b: f64, x: f64) -> f64 {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return f64::NEG_INFINITY;
    }
    let y = 1.0 - x;
    let log_x = x.ln();
    let log_y = (-x).ln_1p();
    match log_inc_beta_tail(a, b, x, y, log_x, log_y) {
        BetaTail::Direct(ln_i) => ln1mexp(ln_i),
        BetaTail::Comp(ln_c) => ln_c,
    }
}

/// Cancellation-free `ln I_{u / (u + v)}(a, b)` for `a, b, u, v > 0`.
#[must_use]
pub fn log_inc_beta_ratio(a: f64, b: f64, u: f64, v: f64) -> f64 {
    if !(a > 0.0
        && a.is_finite()
        && b > 0.0
        && b.is_finite()
        && u > 0.0
        && u.is_finite()
        && v > 0.0
        && v.is_finite())
    {
        return f64::NAN;
    }
    let (x, y, log_x, log_y) = ratio_xy_logs(u, v);
    match log_inc_beta_tail(a, b, x, y, log_x, log_y) {
        BetaTail::Direct(ln_i) => ln_i,
        BetaTail::Comp(ln_c) => ln1mexp(ln_c),
    }
}

/// Computes `(x, y, ln x, ln y)` for `x = u / (u + v), y = v / (u + v)` without overflow or cancellation.
#[inline]
fn ratio_xy_logs(u: f64, v: f64) -> (f64, f64, f64, f64) {
    if u <= v {
        let r = u / v;
        let ln1p_r = r.ln_1p();
        let inv = 1.0 / (1.0 + r);
        (r * inv, inv, u.ln() - v.ln() - ln1p_r, -ln1p_r)
    } else {
        let r = v / u;
        let ln1p_r = r.ln_1p();
        let inv = 1.0 / (1.0 + r);
        (inv, r * inv, -ln1p_r, v.ln() - u.ln() - ln1p_r)
    }
}

enum BetaTail {
    Direct(f64),
    Comp(f64),
}

fn log_inc_beta_tail(a: f64, b: f64, x: f64, y: f64, log_x: f64, log_y: f64) -> BetaTail {
    if x < (a + 1.0) / (a + b + 2.0) {
        let h = beta_fraction(a, b, x);
        let ln_i = fmin_nan(neg_ln_a_beta(a, b) + a * log_x + b * log_y + h.ln(), 0.0);
        BetaTail::Direct(ln_i)
    } else {
        let h = beta_fraction(b, a, y);
        let ln_c = fmin_nan(neg_ln_a_beta(b, a) + a * log_x + b * log_y + h.ln(), 0.0);
        BetaTail::Comp(ln_c)
    }
}

enum BetaTailGrad {
    Direct {
        ln_i: f64,
        d_ln_i_da: f64,
        d_ln_i_db: f64,
        inv_h: f64,
    },
    Comp {
        ln_c: f64,
        d_ln_c_da: f64,
        d_ln_c_db: f64,
        inv_h: f64,
    },
}

/// Evaluates the direct or complementary log incomplete beta tail together with exact
/// `(d/da, d/db)` derivatives via dual-number Lentz CF and `inv_h = 1 / H` for cancellation-free
/// `x` / ratio / Student-t derivatives.
fn log_inc_beta_tail_with_grad(
    a: f64,
    b: f64,
    x: f64,
    y: f64,
    log_x: f64,
    log_y: f64,
) -> BetaTailGrad {
    if x < (a + 1.0) / (a + b + 2.0) {
        let (h, d_ln_h_da, d_ln_h_db) = beta_fraction_and_grad(a, b, x);
        let ln_i = fmin_nan(neg_ln_a_beta(a, b) + a * log_x + b * log_y + h.ln(), 0.0);
        let d_ln_i_da = digamma_sum_minus_plus1(a, b) + log_x + d_ln_h_da;
        let d_ln_i_db = digamma_sum_minus(b, a) + log_y + d_ln_h_db;
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_da,
            d_ln_i_db,
            inv_h: 1.0 / h,
        }
    } else {
        let (h, d_ln_h_db, d_ln_h_da) = beta_fraction_and_grad(b, a, y);
        let ln_c = fmin_nan(neg_ln_a_beta(b, a) + a * log_x + b * log_y + h.ln(), 0.0);
        let d_ln_c_db = digamma_sum_minus_plus1(b, a) + log_y + d_ln_h_db;
        let d_ln_c_da = digamma_sum_minus(a, b) + log_x + d_ln_h_da;
        BetaTailGrad::Comp {
            ln_c,
            d_ln_c_da,
            d_ln_c_db,
            inv_h: 1.0 / h,
        }
    }
}

/// `(ln I_x(a, b), d/da, d/db, d/dx)` with exact log-space derivatives.
#[must_use]
pub fn log_inc_beta_and_grad(a: f64, b: f64, x: f64) -> (f64, f64, f64, f64) {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (f64::NEG_INFINITY, 0.0, 0.0, 0.0);
    }
    if x >= 1.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let y = 1.0 - x;
    let xy = x * y;
    let log_x = x.ln();
    let log_y = (-x).ln_1p();
    match log_inc_beta_tail_with_grad(a, b, x, y, log_x, log_y) {
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_da,
            d_ln_i_db,
            inv_h,
        } => (ln_i, d_ln_i_da, d_ln_i_db, a * inv_h / xy),
        BetaTailGrad::Comp {
            ln_c,
            d_ln_c_da,
            d_ln_c_db,
            inv_h,
        } => {
            let ln_i = ln1mexp(ln_c);
            let s = d_ln1mexp(ln_c);
            let d_ln_c_dx = -b * inv_h / xy;
            (ln_i, s * d_ln_c_da, s * d_ln_c_db, s * d_ln_c_dx)
        }
    }
}

/// `(ln(1 - I_x(a, b)), d/da, d/db, d/dx)` with exact log-space derivatives.
#[must_use]
pub fn log_inc_beta_comp_and_grad(a: f64, b: f64, x: f64) -> (f64, f64, f64, f64) {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    if x >= 1.0 {
        return (f64::NEG_INFINITY, 0.0, 0.0, 0.0);
    }
    let y = 1.0 - x;
    let xy = x * y;
    let log_x = x.ln();
    let log_y = (-x).ln_1p();
    match log_inc_beta_tail_with_grad(a, b, x, y, log_x, log_y) {
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_da,
            d_ln_i_db,
            inv_h,
        } => {
            let ln_c = ln1mexp(ln_i);
            let s = d_ln1mexp(ln_i);
            let d_ln_i_dx = a * inv_h / xy;
            (ln_c, s * d_ln_i_da, s * d_ln_i_db, s * d_ln_i_dx)
        }
        BetaTailGrad::Comp {
            ln_c,
            d_ln_c_da,
            d_ln_c_db,
            inv_h,
        } => (ln_c, d_ln_c_da, d_ln_c_db, -b * inv_h / xy),
    }
}

/// `(I_x(a, b), d/da, d/db, d/dx)` with exact derivatives.
#[must_use]
pub fn inc_beta_and_grad(a: f64, b: f64, x: f64) -> (f64, f64, f64, f64) {
    if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    if x >= 1.0 {
        return (1.0, 0.0, 0.0, 0.0);
    }
    let y = 1.0 - x;
    let xy = x * y;
    let log_x = x.ln();
    let log_y = (-x).ln_1p();
    match log_inc_beta_tail_with_grad(a, b, x, y, log_x, log_y) {
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_da,
            d_ln_i_db,
            inv_h,
        } => {
            let p = ln_i.exp();
            (p, p * d_ln_i_da, p * d_ln_i_db, p * (a * inv_h / xy))
        }
        BetaTailGrad::Comp {
            ln_c,
            d_ln_c_da,
            d_ln_c_db,
            inv_h,
        } => {
            let q = ln_c.exp();
            let p = -ln_c.exp_m1();
            (p, -q * d_ln_c_da, -q * d_ln_c_db, q * (b * inv_h / xy))
        }
    }
}

/// Cancellation-free `(ln I_{u/(u+v)}(a, b), d/da, d/db, d/du, d/dv)` for `a, b, u, v > 0`.
#[must_use]
pub fn log_inc_beta_ratio_and_grad(a: f64, b: f64, u: f64, v: f64) -> (f64, f64, f64, f64, f64) {
    if !(a > 0.0
        && a.is_finite()
        && b > 0.0
        && b.is_finite()
        && u > 0.0
        && u.is_finite()
        && v > 0.0
        && v.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let (x, y, log_x, log_y) = ratio_xy_logs(u, v);
    match log_inc_beta_tail_with_grad(a, b, x, y, log_x, log_y) {
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_da,
            d_ln_i_db,
            inv_h,
        } => {
            // `dx/du = x*y/u`, `dx/dv = -x*y/v`, cancelling `1/(x*y)` identically!
            let d_du = a * inv_h / u;
            let d_dv = -a * inv_h / v;
            (ln_i, d_ln_i_da, d_ln_i_db, d_du, d_dv)
        }
        BetaTailGrad::Comp {
            ln_c,
            d_ln_c_da,
            d_ln_c_db,
            inv_h,
        } => {
            let ln_i = ln1mexp(ln_c);
            let s = d_ln1mexp(ln_c);
            let d_ln_c_du = -b * inv_h / u;
            let d_ln_c_dv = b * inv_h / v;
            (
                ln_i,
                s * d_ln_c_da,
                s * d_ln_c_db,
                s * d_ln_c_du,
                s * d_ln_c_dv,
            )
        }
    }
}

/// Hill (1970) Algorithm 395 normal-equivalent magnitude `mag >= 0` and exact partials
/// `(mag, d_mag / d_|t|, d_mag / d_nu)` for `nu >= 1e5` and `u = t^2 / nu <= 1e-4`.
#[inline]
fn student_t_hill_mag_and_grad(abs_t: f64, nu: f64) -> (f64, f64, f64) {
    let a = nu - 0.5;
    let u = (abs_t / nu.sqrt()).powi(2);
    let z = if u < 1e-200 {
        abs_t * abs_t
    } else {
        a * u.ln_1p()
    };
    let du_dt = 2.0 * abs_t / nu;
    let dz_dt = a * du_dt / (1.0 + u);
    // Cancellation-free `dz/dnu = ln(1 + u) - (1 - 1/(2*nu)) * u / (1 + u)`
    //   = [ln(1 + u) - u / (1 + u)] + u / (2 * nu * (1 + u)).
    let ln1p_minus_ratio = if u < 1e-4 {
        u * u * (0.5 - u * (2.0 / 3.0 - u * (0.75 - u * (0.8 - (5.0 / 6.0) * u))))
    } else {
        u.ln_1p() - u / (1.0 + u)
    };
    let dz_dnu = ln1p_minus_ratio + u / (2.0 * nu * (1.0 + u));
    let sqrt_z = z.sqrt();
    if nu < 1e30 {
        let b = 48.0 * a * a;
        let db_dnu = 96.0 * a;
        let num = ((-0.4 * z - 3.3) * z - 24.0) * z - 85.5;
        let dnum_dz = (-1.2 * z - 6.6) * z - 24.0;
        let den = 0.8 * z * z + 100.0 + b;
        let dden_dz = 1.6 * z;
        let q = num / den;
        let dq_dz = (dnum_dz * den - num * dden_dz) / (den * den);
        let dq_dnu = -num * db_dnu / (den * den);
        let inner = q + z + 3.0;
        let corr = inner / b;
        let dcorr_dz = (dq_dz + 1.0) / b;
        let dcorr_dnu_direct = (dq_dnu * b - inner * db_dnu) / (b * b);
        let mag = (1.0 + corr) * sqrt_z;
        let dmag_dz = if sqrt_z > 0.0 {
            dcorr_dz * sqrt_z + (1.0 + corr) / (2.0 * sqrt_z)
        } else {
            0.0
        };
        let dmag_dt = if abs_t == 0.0 {
            (1.0 + corr) * (a / nu).sqrt()
        } else {
            dmag_dz * dz_dt
        };
        let dmag_dnu = dcorr_dnu_direct * sqrt_z + dmag_dz * dz_dnu;
        (mag, dmag_dt, dmag_dnu)
    } else {
        let mag = sqrt_z;
        let dmag_dt = if sqrt_z > 0.0 {
            dz_dt / (2.0 * sqrt_z)
        } else {
            (a / nu).sqrt()
        };
        let dmag_dnu = if sqrt_z > 0.0 {
            dz_dnu / (2.0 * sqrt_z)
        } else {
            0.0
        };
        (mag, dmag_dt, dmag_dnu)
    }
}

/// Cancellation-free `ln Gamma(a + 0.5) - ln Gamma(a)` for `a > 0`.
#[inline]
fn ln_gamma_plus_half_ratio(a: f64) -> f64 {
    if a >= 1e4 {
        let inv_a = 1.0 / a;
        let inv_a2 = inv_a * inv_a;
        0.5 * a.ln() - 0.125 * inv_a + (1.0 / 192.0) * inv_a * inv_a2
            - (1.0 / 640.0) * inv_a * inv_a2 * inv_a2
    } else {
        lgamma(a + 0.5) - lgamma(a)
    }
}

/// Overflow-free `(px, py, log_x, log_y)` for `px = nu / (nu + t^2)` and `py = t^2 / (nu + t^2)`.
#[inline]
fn student_t_beta_xy(abs_t: f64, nu: f64) -> (f64, f64, f64, f64) {
    let ln_s = abs_t.ln() - 0.5 * nu.ln();
    if ln_s > 20.0 {
        let inv_s2 = if ln_s > 170.0 {
            0.0
        } else {
            (-2.0 * ln_s).exp()
        };
        let ln1p_inv = inv_s2.ln_1p();
        let log_x = -2.0 * ln_s - ln1p_inv;
        let log_y = -ln1p_inv;
        (inv_s2 / (1.0 + inv_s2), 1.0 / (1.0 + inv_s2), log_x, log_y)
    } else if ln_s < -20.0 {
        let u = (2.0 * ln_s).exp();
        let ln1p_u = u.ln_1p();
        let log_x = -ln1p_u;
        let log_y = 2.0 * ln_s - ln1p_u;
        (1.0 / (1.0 + u), u / (1.0 + u), log_x, log_y)
    } else {
        let u = (abs_t / nu.sqrt()).powi(2);
        let ln1p_u = u.ln_1p();
        (1.0 / (1.0 + u), u / (1.0 + u), -ln1p_u, u.ln() - ln1p_u)
    }
}

/// Log density of standard Student-t `ln f_T(t; nu)`.
#[inline]
fn std_student_t_lpdf(t: f64, nu: f64) -> f64 {
    let a = 0.5 * nu;
    ln_gamma_plus_half_ratio(a) - 0.5 * (nu * PI).ln() - (a + 0.5) * log1p_sq_div(t, nu)
}

/// Log complementary CDF `log P(X > x)` for `X ~ student_t(nu, mu, sigma)`.
///
/// Exact `-ln(2)` at `x == mu`, cancellation-free `log1p(-0.5 * I_x(nu/2, 1/2))` for `x < mu`,
/// and log-space continued fraction for `x > mu` so extreme upper tails do not underflow.
/// Returns `NaN` for invalid `nu <= 0`, `sigma <= 0`, or non-finite inputs.
#[must_use]
pub fn student_t_lccdf(x: f64, nu: f64, mu: f64, sigma: f64) -> f64 {
    if !(x.is_finite()
        && nu > 0.0
        && nu.is_finite()
        && mu.is_finite()
        && sigma > 0.0
        && sigma.is_finite())
    {
        return f64::NAN;
    }
    let t = (x - mu) / sigma;
    if !t.is_finite() {
        return f64::NAN;
    }
    if t == 0.0 {
        return -LN_2;
    }
    let abs_t = t.abs();
    // Large-`nu`, small-`t^2 / nu` Hill (1970) Algorithm 395 transformation (exact to ~1e-15
    // across `nu >= 1e5` and `t^2 / nu <= 1e-4`, where Lentz's incomplete-beta CF loses digits
    // to `1 - x = t^2 / (nu + t^2)` cancellation). Outside `t^2 / nu <= 1e-4`, the exact
    // log-space incomplete-beta path with Stirling's `lgamma` ratio is full precision (~1e-15)
    // and meets Hill smoothly to `< 1e-13` at the boundary.
    if nu >= 1e5 && abs_t < 1e150 {
        let u = (abs_t / nu.sqrt()).powi(2);
        if u <= 1e-4 {
            let (mag, _, _) = student_t_hill_mag_and_grad(abs_t, nu);
            return normal_lccdf(if t > 0.0 { mag } else { -mag });
        }
    }
    let a = 0.5 * nu;
    let b = 0.5;
    let (px, py, log_x, log_y) = student_t_beta_xy(abs_t, nu);
    let ln_beta_inv = ln_gamma_plus_half_ratio(a) - 0.5 * LN_PI;
    if t > 0.0 {
        let ln_ibeta = if px < (a + 1.0) / (a + b + 2.0) {
            fmin_nan(
                ln_beta_inv + a * log_x + b * log_y + (beta_fraction(a, b, px) / a).ln(),
                0.0,
            )
        } else {
            let ln_comp = fmin_nan(
                ln_beta_inv + a * log_x + b * log_y + (beta_fraction(b, a, py) / b).ln(),
                0.0,
            );
            ln1mexp(ln_comp)
        };
        -LN_2 + ln_ibeta
    } else {
        let ibeta = if px < (a + 1.0) / (a + b + 2.0) {
            let ln_kernel = ln_beta_inv + a * log_x + b * log_y;
            (ln_kernel + (beta_fraction(a, b, px) / a).ln())
                .exp()
                .min(1.0)
        } else {
            let ln_comp = ln_beta_inv + a * log_x + b * log_y + (beta_fraction(b, a, py) / b).ln();
            (-ln_comp.exp_m1()).max(0.0)
        };
        (-0.5 * ibeta).ln_1p()
    }
}

/// Log CDF `log P(X <= x)` for `X ~ student_t(nu, mu, sigma)`, by symmetry `student_t_lccdf(2*mu - x, ...)`.
#[must_use]
pub fn student_t_lcdf(x: f64, nu: f64, mu: f64, sigma: f64) -> f64 {
    student_t_lccdf(-x, nu, -mu, sigma)
}

/// `(lccdf, d/dx, d/dnu, d/dmu, d/dsigma)` for `X ~ student_t(nu, mu, sigma)` with exact
/// log-space derivatives across all finite parameters and extreme tails.
#[must_use]
pub fn student_t_lccdf_and_grad(x: f64, nu: f64, mu: f64, sigma: f64) -> (f64, f64, f64, f64, f64) {
    if !(x.is_finite()
        && nu > 0.0
        && nu.is_finite()
        && mu.is_finite()
        && sigma > 0.0
        && sigma.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let t = (x - mu) / sigma;
    if !t.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if t == 0.0 {
        let d_t = -(std_student_t_lpdf(0.0, nu) + LN_2).exp();
        let d_x = d_t / sigma;
        return (-LN_2, d_x, 0.0, -d_x, 0.0);
    }
    let abs_t = t.abs();
    if nu >= 1e5 && abs_t < 1e150 {
        let u = (abs_t / nu.sqrt()).powi(2);
        if u <= 1e-4 {
            let (mag, dmag_dt_abs, dmag_dnu) = student_t_hill_mag_and_grad(abs_t, nu);
            let s_mag = if t > 0.0 { mag } else { -mag };
            let lccdf = normal_lccdf(s_mag);
            let d_lccdf_dsmag = -(-0.5 * s_mag * s_mag - HALF_LN_2PI - lccdf).exp();
            let d_t = d_lccdf_dsmag * dmag_dt_abs;
            let d_nu = d_lccdf_dsmag * if t > 0.0 { dmag_dnu } else { -dmag_dnu };
            let d_x = d_t / sigma;
            return (lccdf, d_x, d_nu, -d_x, -t * d_x);
        }
    }
    let a = 0.5 * nu;
    let b = 0.5;
    let (px, py, log_x, log_y) = student_t_beta_xy(abs_t, nu);
    let (ln_ibeta, d_ln_ibeta_dnu) = match log_inc_beta_tail_with_grad(a, b, px, py, log_x, log_y) {
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_da,
            inv_h,
            ..
        } => {
            // `d px / d nu = px * py / nu`, cancelling `a / (px * py) = nu / (2 px py)` to `0.5 / H`.
            (ln_i, 0.5 * d_ln_i_da + 0.5 * inv_h)
        }
        BetaTailGrad::Comp {
            ln_c,
            d_ln_c_da,
            inv_h,
            ..
        } => {
            let ln_i = ln1mexp(ln_c);
            let s = d_ln1mexp(ln_c);
            // `d ln_c / d px = -b / (px * py * H)`, times `px * py / nu` gives `-0.5 / (nu * H)`.
            let d_ln_c_dnu = 0.5 * d_ln_c_da - 0.5 * inv_h / nu;
            (ln_i, s * d_ln_c_dnu)
        }
    };
    let (lccdf, d_nu) = if t > 0.0 {
        (-LN_2 + ln_ibeta, d_ln_ibeta_dnu)
    } else {
        let ibeta = ln_ibeta.exp().min(1.0);
        let lccdf = (-0.5 * ibeta).ln_1p();
        let d_nu = -(0.5 * ibeta / (1.0 - 0.5 * ibeta)) * d_ln_ibeta_dnu;
        (lccdf, d_nu)
    };
    let d_t = -(std_student_t_lpdf(t, nu) - lccdf).exp();
    let d_x = d_t / sigma;
    (lccdf, d_x, d_nu, -d_x, -t * d_x)
}

/// Log CDF `ln P(|T| <= x)` for `X ~ half_student_t(nu, sigma)` (`nu > 0, sigma > 0`).
///
/// Returns `-inf` for `x <= 0`, finite cancellation-free log-probability for `x > 0`,
/// and `NaN` for invalid parameters or NaN inputs.
#[must_use]
pub fn half_student_t_lcdf(x: f64, nu: f64, sigma: f64) -> f64 {
    if !(nu > 0.0 && nu.is_finite() && sigma > 0.0 && sigma.is_finite()) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    let z = x / sigma;
    if !z.is_finite() {
        return 0.0;
    }
    if nu >= 1e5 && z < 1e150 {
        let u = (z / nu.sqrt()).powi(2);
        if u <= 1e-4 {
            let (mag, _, _) = student_t_hill_mag_and_grad(z, nu);
            return if mag < 0.5 {
                erf(mag * FRAC_1_SQRT_2).ln()
            } else {
                ln1mexp(LN_2 + normal_lccdf(mag))
            };
        }
    }
    let (px, py, log_x, log_y) = student_t_beta_xy(z, nu);
    match log_inc_beta_tail(0.5, 0.5 * nu, py, px, log_y, log_x) {
        BetaTail::Direct(ln_i) => ln_i,
        BetaTail::Comp(ln_c) => ln1mexp(ln_c),
    }
}

/// `(lcdf, d/dx, d/dnu, d/dsigma)` for `X ~ half_student_t(nu, sigma)` with exact log-space
/// derivatives across all finite parameters and extreme tails.
#[must_use]
pub fn half_student_t_lcdf_and_grad(x: f64, nu: f64, sigma: f64) -> (f64, f64, f64, f64) {
    if !(nu > 0.0 && nu.is_finite() && sigma > 0.0 && sigma.is_finite()) || x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (f64::NEG_INFINITY, 0.0, 0.0, 0.0);
    }
    if x == f64::INFINITY {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let z = x / sigma;
    if !z.is_finite() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    if nu >= 1e5 && z < 1e150 {
        let u = (z / nu.sqrt()).powi(2);
        if u <= 1e-4 {
            let (mag, dmag_dz, dmag_dnu) = student_t_hill_mag_and_grad(z, nu);
            let lcdf = if mag < 0.5 {
                erf(mag * FRAC_1_SQRT_2).ln()
            } else {
                ln1mexp(LN_2 + normal_lccdf(mag))
            };
            let d_lcdf_dmag = (LN_2 - HALF_LN_2PI - 0.5 * mag * mag - lcdf).exp();
            let d_z = d_lcdf_dmag * dmag_dz;
            let d_nu = d_lcdf_dmag * dmag_dnu;
            let d_x = d_z / sigma;
            return (lcdf, d_x, d_nu, -z * d_x);
        }
    }
    let (px, py, log_x, log_y) = student_t_beta_xy(z, nu);
    let (lcdf, d_nu) = match log_inc_beta_tail_with_grad(0.5, 0.5 * nu, py, px, log_y, log_x) {
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_db,
            inv_h,
            ..
        } => {
            // `d py / d nu = -px * py / nu`, times `0.5 / (px * py * H)` = `-0.5 / (nu * H)`.
            (ln_i, 0.5 * d_ln_i_db - 0.5 * inv_h / nu)
        }
        BetaTailGrad::Comp {
            ln_c,
            d_ln_c_db,
            inv_h,
            ..
        } => {
            let ln_i = ln1mexp(ln_c);
            let s = d_ln1mexp(ln_c);
            // `d ln_c / d py = -(0.5 * nu) / (px * py * H)`, times `-px * py / nu` = `+0.5 / H`.
            let d_ln_c_dnu = 0.5 * d_ln_c_db + 0.5 * inv_h;
            (ln_i, s * d_ln_c_dnu)
        }
    };
    let d_z = (LN_2 + std_student_t_lpdf(z, nu) - lcdf).exp();
    let d_x = d_z / sigma;
    (lcdf, d_x, d_nu, -z * d_x)
}

/// Continued fraction of the incomplete beta function, by Lentz's recurrence.
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let mut c = 1.0;
    let mut d = 1.0 / lentz_nonzero(1.0 - (a + b) * x / (a + 1.0));
    let mut h = d;
    for m in 1..MAX_TERMS {
        let m = f64::from(m);
        let k = a + 2.0 * m;
        let mut step = 1.0;
        for numerator in [
            m * (b - m) * x / ((k - 1.0) * k),
            -(a + m) * (a + b + m) * x / (k * (k + 1.0)),
        ] {
            d = 1.0 / lentz_nonzero(1.0 + numerator * d);
            c = lentz_nonzero(1.0 + numerator / c);
            step = d * c;
            h *= step;
        }
        if (step - 1.0).abs() <= 2.0 * f64::EPSILON {
            break;
        }
    }
    h
}

/// Lentz continued fraction `H(a, b, x)` together with exact log-derivatives
/// `(H, d ln H / da, d ln H / db)` by forward-mode dual differentiation.
fn beta_fraction_and_grad(a: f64, b: f64, x: f64) -> (f64, f64, f64) {
    let ap1 = a + 1.0;
    let mut w0 = 1.0 - (a + b) * x / ap1;
    let mut w0_a = (b - 1.0) * x / (ap1 * ap1);
    let mut w0_b = -x / ap1;
    if w0.abs() < 1e-300 {
        w0 = 1e-300;
        w0_a = 0.0;
        w0_b = 0.0;
    }
    let mut d = 1.0 / w0;
    let mut d_a = -w0_a * d * d;
    let mut d_b = -w0_b * d * d;
    let mut inv_c = 1.0;
    let mut inv_c_a = 0.0;
    let mut inv_c_b = 0.0;
    let mut h = d;
    let mut d_ln_h_a = -w0_a * d;
    let mut d_ln_h_b = -w0_b * d;

    for m in 1..MAX_TERMS {
        let m = f64::from(m);
        let k = a + 2.0 * m;
        let km1 = k - 1.0;
        let kp1 = k + 1.0;

        // Even step: `num = m * (b - m) * x / ((k - 1) * k)`
        let denom_e = km1 * k;
        let num_e = m * (b - m) * x / denom_e;
        let num_e_a = -num_e * (2.0 * k - 1.0) / denom_e;
        let num_e_b = m * x / denom_e;

        // Odd step: `num = -(a + m) * (a + b + m) * x / (k * (k + 1))`
        let denom_o = k * kp1;
        let num_o = -(a + m) * (a + b + m) * x / denom_o;
        let num_o_a = -(2.0 * a + b + 2.0 * m) * x / denom_o - num_o * (2.0 * k + 1.0) / denom_o;
        let num_o_b = -(a + m) * x / denom_o;

        let mut step = 1.0;
        let mut last_da = 0.0;
        let mut last_db = 0.0;
        for (num, num_a, num_b) in [(num_e, num_e_a, num_e_b), (num_o, num_o_a, num_o_b)] {
            let mut wd = 1.0 + num * d;
            let mut wd_a = num_a * d + num * d_a;
            let mut wd_b = num_b * d + num * d_b;
            if wd.abs() < 1e-300 {
                wd = 1e-300;
                wd_a = 0.0;
                wd_b = 0.0;
            }
            d = 1.0 / wd;
            d_a = -wd_a * d * d;
            d_b = -wd_b * d * d;

            let mut wc = 1.0 + num * inv_c;
            let mut wc_a = num_a * inv_c + num * inv_c_a;
            let mut wc_b = num_b * inv_c + num * inv_c_b;
            if wc.abs() < 1e-300 {
                wc = 1e-300;
                wc_a = 0.0;
                wc_b = 0.0;
            }
            inv_c = 1.0 / wc;
            inv_c_a = -wc_a * inv_c * inv_c;
            inv_c_b = -wc_b * inv_c * inv_c;

            step = d * wc;
            last_da = wc_a * inv_c - wd_a * d;
            last_db = wc_b * inv_c - wd_b * d;
            h *= step;
            d_ln_h_a += last_da;
            d_ln_h_b += last_db;
        }
        if (step - 1.0).abs() <= 2.0 * f64::EPSILON
            && last_da.abs() <= 2.0 * f64::EPSILON * (1.0 + d_ln_h_a.abs())
            && last_db.abs() <= 2.0 * f64::EPSILON * (1.0 + d_ln_h_b.abs())
        {
            break;
        }
    }
    (h, d_ln_h_a, d_ln_h_b)
}

#[cfg(test)]
mod student_t_lccdf_tests {
    use super::*;

    #[test]
    fn student_t_lccdf_matches_closed_forms() {
        // Zero-centered at x == mu is exact -ln(2) for any nu, sigma.
        for (nu, sigma) in [(1.0, 1.0), (3.0, 2.5), (7.5, 0.4), (100.0, 10.0)] {
            assert_eq!(
                student_t_lccdf(0.0, nu, 0.0, sigma),
                -std::f64::consts::LN_2
            );
            assert_eq!(
                student_t_lccdf(1.5, nu, 1.5, sigma),
                -std::f64::consts::LN_2
            );
        }
        // nu == 1 (Cauchy): P(X > x) = 0.5 - atan((x - mu)/sigma) / pi = atan2(sigma, x - mu) / pi.
        for &(x, mu, sigma) in &[
            (0.0_f64, 1.2_f64, 2.5_f64),
            (0.0, -1.2, 2.5),
            (0.0, -20.0, 1.0),
            (0.0, 5.0, 0.3),
        ] {
            let expected = (sigma.atan2(x - mu) / std::f64::consts::PI).ln();
            let got = student_t_lccdf(x, 1.0, mu, sigma);
            assert!(
                (got - expected).abs() < 1e-13,
                "nu=1 x={x} mu={mu} sigma={sigma}: got {got}, expected {expected}"
            );
        }
        // nu == 2: P(T > t) = 0.5 * (1 - t / sqrt(2 + t^2)).
        for &(x, mu, sigma) in &[
            (0.0_f64, 1.0_f64, 2.0_f64),
            (0.0, -1.5, 0.7),
            (0.0, -10.0, 1.0),
        ] {
            let t = (x - mu) / sigma;
            let expected = if t > 0.0 {
                // 0.5 * (1 - t / sqrt(2 + t^2)) = 1 / (sqrt(2 + t^2) * (sqrt(2 + t^2) + t))
                let s = (2.0 + t * t).sqrt();
                (1.0 / (s * (s + t))).ln()
            } else {
                (0.5 * (1.0 - t / (2.0 + t * t).sqrt())).ln()
            };
            let got = student_t_lccdf(x, 2.0, mu, sigma);
            assert!(
                (got - expected).abs() < 1e-13,
                "nu=2 x={x} mu={mu} sigma={sigma}: got {got}, expected {expected}"
            );
        }
        // nu == 3: P(T > t) = 0.5 - (atan(t/sqrt(3)) + (t/sqrt(3)) / (1 + t^2/3)) / pi.
        for &(x, mu, sigma) in &[
            (0.0_f64, 1.0_f64, 2.5_f64),
            (0.0, -1.0, 2.5),
            (0.0, 3.0, 0.5),
        ] {
            let t = (x - mu) / sigma;
            let r = t / 3.0_f64.sqrt();
            let cdf = 0.5 + (r.atan() + r / (1.0 + r * r)) / std::f64::consts::PI;
            let expected = (1.0 - cdf).ln();
            let got = student_t_lccdf(x, 3.0, mu, sigma);
            assert!(
                (got - expected).abs() < 1e-13,
                "nu=3 x={x} mu={mu} sigma={sigma}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn student_t_lccdf_extreme_tails_and_asymptotic_continuity() {
        // Extreme upper tail (nu=1, t=1e200): exact Cauchy log(1 / (pi * 1e200)) ≈ -461.661748.
        let extreme_hi = student_t_lccdf(1e200, 1.0, 0.0, 1.0);
        let expected_hi = -200.0 * 10.0_f64.ln() - std::f64::consts::PI.ln();
        assert!(extreme_hi.is_finite(), "expected finite, got {extreme_hi}");
        assert!(
            (extreme_hi - expected_hi).abs() < 1e-11,
            "extreme upper tail: got {extreme_hi}, expected {expected_hi}"
        );
        // Extreme lower tail (nu=1, t=-1e200): finite and ~ -1 / (pi * 1e200) (within f64 of 0).
        let extreme_lo = student_t_lccdf(-1e200, 1.0, 0.0, 1.0);
        assert!(extreme_lo.is_finite(), "expected finite, got {extreme_lo}");
        assert!(
            extreme_lo <= 0.0 && extreme_lo > -1e-199,
            "extreme lower tail out of bounds: {extreme_lo}"
        );
        // Huge nu (nu=1e12, t=±5.0): matches normal_lccdf(±5.0) without lgamma cancellation.
        for t in [5.0_f64, -5.0_f64] {
            let got = student_t_lccdf(t, 1e12, 0.0, 1.0);
            let norm = normal_lccdf(t);
            assert!(got.is_finite(), "huge nu t={t}: got {got}");
            assert!(
                (got - norm).abs() < 1e-8 * (1.0 + norm.abs()),
                "huge nu t={t}: got {got}, normal_lccdf={norm}"
            );
        }
        // Huge nu with large t (nu=1e12, t=1e6): finite via Stirling ratio.
        let huge_nu_large_t = student_t_lccdf(1e6, 1e12, 0.0, 1.0);
        assert!(
            huge_nu_large_t.is_finite() && huge_nu_large_t < 0.0,
            "huge nu large t: got {huge_nu_large_t}"
        );
        // Astra R2 P1: (nu = 1e8, t = 9999.0) has t^2 / nu ≈ 1 so normal asymptotic is invalid;
        // exact log-space incomplete-beta gives ≈ -34.652369e6 (NOT -39.2e6 from Cornish-Fisher).
        let mid_ratio = student_t_lccdf(9999.0, 1e8, 0.0, 1.0);
        let expected_exact = -34_652_368.810_660_92;
        assert!(mid_ratio.is_finite(), "nu=1e8, t=9999: got {mid_ratio}");
        assert!(
            (mid_ratio - expected_exact).abs() < 1e-5 * expected_exact.abs(),
            "nu=1e8, t=9999: got {mid_ratio}, expected {expected_exact}"
        );
        // Continuity across the `t^2 / nu = 1e-4` handover boundary between Hill (1970) and
        // exact log-space incomplete beta at nu = 1e5, 1e8, 1e12 (both positive and negative t).
        for nu in [1e5_f64, 1e8_f64, 1e12_f64] {
            let t_cut = 1e-2 * nu.sqrt();
            let eps = 1e-7 * t_cut;
            let below = student_t_lccdf(t_cut - eps, nu, 0.0, 1.0);
            let above = student_t_lccdf(t_cut + eps, nu, 0.0, 1.0);
            let mid_below = student_t_lccdf(t_cut - 2.0 * eps, nu, 0.0, 1.0);
            // Linear extrapolation from `t_cut - 2*eps` and `t_cut - eps` to `t_cut + eps`
            // (a step of `2*eps` beyond `t_cut - eps`).
            let extrapolated = 3.0 * below - 2.0 * mid_below;
            assert!(
                (above - extrapolated).abs() < 1e-10 * (1.0 + above.abs()),
                "cutoff discontinuity at nu={nu:e}, t_cut={t_cut}: below={below:.15}, above={above:.15}, extrap={extrapolated:.15}"
            );
            let neg_below = student_t_lccdf(-(t_cut - eps), nu, 0.0, 1.0);
            let neg_above = student_t_lccdf(-(t_cut + eps), nu, 0.0, 1.0);
            let neg_mid = student_t_lccdf(-(t_cut - 2.0 * eps), nu, 0.0, 1.0);
            let neg_extrap = 3.0 * neg_below - 2.0 * neg_mid;
            assert!(
                (neg_above - neg_extrap).abs() < 1e-10 * (1.0 + neg_above.abs()),
                "negative cutoff discontinuity at nu={nu:e}, t_cut={t_cut}: below={neg_below:.15}, above={neg_above:.15}, extrap={neg_extrap:.15}"
            );
        }
        // Astra R3 P1: extreme huge-`nu` / large-`t` pairs where `z^3` or `b = 48*a^2` would
        // overflow `f64::MAX` must stay finite, properly ordered, non-reversed, and match
        // `normal_lccdf` to relative precision `~1e-10`.
        for (nu, t_mag) in [(1e120_f64, 1e55_f64), (1e200_f64, 1e95_f64)] {
            let pos = student_t_lccdf(t_mag, nu, 0.0, 1.0);
            let neg = student_t_lccdf(-t_mag, nu, 0.0, 1.0);
            let norm_pos = normal_lccdf(t_mag);
            let norm_neg = normal_lccdf(-t_mag);
            assert!(
                pos.is_finite() && pos < -1e100,
                "positive huge-nu tail invalid for nu={nu:e}, t={t_mag:e}: got {pos:e}"
            );
            assert!(
                neg.is_finite() && neg <= 0.0 && neg > -1e-100,
                "negative huge-nu tail invalid for nu={nu:e}, t=-{t_mag:e}: got {neg:e}"
            );
            assert!(
                pos < neg,
                "tail ordering reversed for nu={nu:e}, t={t_mag:e}"
            );
            assert!(
                (pos - norm_pos).abs() <= 1e-10 * norm_pos.abs(),
                "positive tail mismatch for nu={nu:e}, t={t_mag:e}: got {pos:e}, normal={norm_pos:e}"
            );
            assert!(
                (neg - norm_neg).abs() <= 1e-10 * (1.0 + norm_neg.abs()),
                "negative tail mismatch for nu={nu:e}, t=-{t_mag:e}: got {neg:e}, normal={norm_neg:e}"
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn incomplete_gamma_value_grad_fd_and_switchover_continuity() {
        // 4th-order central finite difference (step scaled by min(|x|, sqrt(|x|)) so both tiny
        // `x` like `1e-20` and large shapes with std ~ sqrt(a) keep error below 1e-11).
        let fd = |f: &dyn Fn(f64) -> f64, x: f64| {
            let h = 1e-3 * x.abs().min(x.abs().sqrt());
            (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h)
        };
        let cases: &[(f64, f64)] = &[
            (0.05, 0.01),
            (0.05, 0.5),
            (0.05, 3.0),
            (0.5, 0.2),
            (0.5, 1.49),
            (0.5, 1.51),
            (0.5, 12.0),
            (1.0, 0.3),
            (1.0, 2.0),
            (1.0, 40.0),
            (3.7, 0.4),
            (3.7, 4.69),
            (3.7, 4.71),
            (3.7, 25.0),
            (15.2, 2.0),
            (15.2, 16.19),
            (15.2, 16.21),
            (15.2, 80.0),
            (120.0, 80.0),
            (120.0, 120.99),
            (120.0, 121.01),
            (120.0, 200.0),
            (5000.0, 4700.0),
            (5000.0, 5000.9),
            (5000.0, 5001.1),
            (5000.0, 5300.0),
        ];
        for &(a, x) in cases {
            let (lp, dlp_da, dlp_dx) = log_gamma_p_and_grad(a, x);
            let (lq, dlq_da, dlq_dx) = log_gamma_q_and_grad(a, x);
            let (p, dp_da, dp_dx) = gamma_p_and_grad(a, x);
            let (q, dq_da, dq_dx) = gamma_q_and_grad(a, x);

            assert!((lp - log_gamma_p(a, x)).abs() <= 1e-13 * (1.0 + lp.abs()));
            assert!((lq - log_gamma_q(a, x)).abs() <= 1e-13 * (1.0 + lq.abs()));
            assert!((p - gamma_p(a, x)).abs() <= 1e-13);
            assert!((q - gamma_q(a, x)).abs() <= 1e-13);
            assert!((p + q - 1.0).abs() <= 1e-12);

            let fd_lp_da = fd(&|aa| log_gamma_p(aa, x), a);
            let fd_lp_dx = fd(&|xx| log_gamma_p(a, xx), x);
            let fd_lq_da = fd(&|aa| log_gamma_q(aa, x), a);
            let fd_lq_dx = fd(&|xx| log_gamma_q(a, xx), x);
            let fd_p_da = fd(&|aa| gamma_p(aa, x), a);
            let fd_p_dx = fd(&|xx| gamma_p(a, xx), x);

            let tol = |g: f64| 1e-10 * (1.0 + g.abs());
            assert!(
                (dlp_da - fd_lp_da).abs() <= tol(fd_lp_da),
                "log_gamma_p d/da ({a}, {x}): got {dlp_da:.12e} vs fd {fd_lp_da:.12e}"
            );
            assert!(
                (dlp_dx - fd_lp_dx).abs() <= tol(fd_lp_dx),
                "log_gamma_p d/dx ({a}, {x}): got {dlp_dx:.12e} vs fd {fd_lp_dx:.12e}"
            );
            assert!(
                (dlq_da - fd_lq_da).abs() <= tol(fd_lq_da),
                "log_gamma_q d/da ({a}, {x}): got {dlq_da:.12e} vs fd {fd_lq_da:.12e}"
            );
            assert!(
                (dlq_dx - fd_lq_dx).abs() <= tol(fd_lq_dx),
                "log_gamma_q d/dx ({a}, {x}): got {dlq_dx:.12e} vs fd {fd_lq_dx:.12e}"
            );
            assert!(
                (dp_da - fd_p_da).abs() <= tol(fd_p_da),
                "gamma_p d/da ({a}, {x}): got {dp_da:.12e} vs fd {fd_p_da:.12e}"
            );
            assert!(
                (dp_dx - fd_p_dx).abs() <= tol(fd_p_dx),
                "gamma_p d/dx ({a}, {x}): got {dp_dx:.12e} vs fd {fd_p_dx:.12e}"
            );
            assert!((dq_da + dp_da).abs() <= 1e-14 * (1.0 + dp_da.abs()));
            assert!((dq_dx + dp_dx).abs() <= 1e-14 * (1.0 + dp_dx.abs()));
        }

        // Deep tails where linear gamma_p / gamma_q underflow to 0.0: log-space value & grad stay exact!
        let (lp_deep, dlp_da, dlp_dx) = log_gamma_p_and_grad(50.0, 1e-20);
        assert!(lp_deep.is_finite() && lp_deep < -2000.0);
        let fd_da = fd(&|aa| log_gamma_p(aa, 1e-20), 50.0);
        let fd_dx = fd(&|xx| log_gamma_p(50.0, xx), 1e-20);
        assert!((dlp_da - fd_da).abs() <= 1e-10 * (1.0 + fd_da.abs()));
        assert!((dlp_dx - fd_dx).abs() <= 1e-10 * (1.0 + fd_dx.abs()));

        let (lq_deep, dlq_da, dlq_dx) = log_gamma_q_and_grad(3.5, 1000.0);
        assert!(lq_deep.is_finite() && lq_deep < -900.0);
        let fd_q_da = fd(&|aa| log_gamma_q(aa, 1000.0), 3.5);
        let fd_q_dx = fd(&|xx| log_gamma_q(3.5, xx), 1000.0);
        assert!((dlq_da - fd_q_da).abs() <= 1e-10 * (1.0 + fd_q_da.abs()));
        assert!((dlq_dx - fd_q_dx).abs() <= 1e-10 * (1.0 + fd_q_dx.abs()));

        // Continuity across x = a + 1 switchover (value AND gradient).
        for a in [0.5_f64, 5.0, 50.0, 1000.0] {
            let x0 = a + 1.0;
            let eps = 1e-9 * x0;
            let (lp_l, da_l, dx_l) = log_gamma_p_and_grad(a, x0 - eps);
            let (lp_r, da_r, dx_r) = log_gamma_p_and_grad(a, x0 + eps);
            assert!((lp_l - lp_r).abs() < 1e-7);
            assert!((da_l - da_r).abs() < 1e-7 * (1.0 + da_l.abs()));
            assert!((dx_l - dx_r).abs() < 1e-7 * (1.0 + dx_l.abs()));
        }

        // Boundary & NaN contracts.
        assert_eq!(log_gamma_p(2.0, 0.0), f64::NEG_INFINITY);
        assert_eq!(log_gamma_q(2.0, 0.0), 0.0);
        assert_eq!(log_gamma_p(2.0, -5.0), f64::NEG_INFINITY);
        assert_eq!(log_gamma_q(2.0, -5.0), 0.0);
        assert_eq!(log_gamma_p(2.0, f64::INFINITY), 0.0);
        assert_eq!(log_gamma_q(2.0, f64::INFINITY), f64::NEG_INFINITY);
        assert!(log_gamma_p(0.0, 1.0).is_nan());
        assert!(log_gamma_q(-1.0, 1.0).is_nan());
        assert!(log_gamma_p_and_grad(f64::NAN, 1.0).0.is_nan());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn incomplete_beta_value_grad_fd_and_switchover_continuity() {
        let fd = |f: &dyn Fn(f64) -> f64, x: f64| {
            let h = 1e-3 * x.abs().min(x.abs().sqrt());
            (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h)
        };
        let cases: &[(f64, f64, f64)] = &[
            (0.05, 0.05, 0.3),
            (0.05, 5.0, 0.005),
            (5.0, 0.05, 0.995),
            (0.5, 0.5, 0.2),
            (0.5, 0.5, 0.8),
            (1.0, 1.0, 0.37),
            (2.5, 4.3, 0.1),
            (2.5, 4.3, 0.39),
            (2.5, 4.3, 0.41),
            (2.5, 4.3, 0.92),
            (15.0, 8.0, 0.2),
            (15.0, 8.0, 0.64),
            (15.0, 8.0, 0.65),
            (15.0, 8.0, 0.95),
            (200.0, 50.0, 0.7),
            (200.0, 50.0, 0.85),
            (0.5, 500.0, 0.001),
            (500.0, 0.5, 0.999),
        ];
        for &(a, b, x) in cases {
            let (li, dli_da, dli_db, dli_dx) = log_inc_beta_and_grad(a, b, x);
            let (lc, dlc_da, dlc_db, dlc_dx) = log_inc_beta_comp_and_grad(a, b, x);
            let (iv, di_da, di_db, di_dx) = inc_beta_and_grad(a, b, x);

            assert!((li - log_inc_beta(a, b, x)).abs() <= 1e-13 * (1.0 + li.abs()));
            assert!((lc - log_inc_beta_comp(a, b, x)).abs() <= 1e-13 * (1.0 + lc.abs()));
            assert!((iv - inc_beta(a, b, x)).abs() <= 1e-13);
            // Symmetry identity: log_inc_beta_comp(a, b, x) == log_inc_beta(b, a, 1 - x).
            assert!(
                (lc - log_inc_beta(b, a, 1.0 - x)).abs() <= 1e-12 * (1.0 + lc.abs()),
                "symmetry ({a}, {b}, {x}): {lc} vs {}",
                log_inc_beta(b, a, 1.0 - x)
            );

            let fd_li_da = fd(&|aa| log_inc_beta(aa, b, x), a);
            let fd_li_db = fd(&|bb| log_inc_beta(a, bb, x), b);
            // Keep 2*h safely inside (0, 1) while avoiding rounding cancellation in `x ± h`.
            let fd_x_step = (1e-3 * x.min(1.0 - x) / (a + b).sqrt().max(1.0))
                .max(1e-6 * x.abs())
                .min(0.1 * x.min(1.0 - x));
            let fd_unit = |f: &dyn Fn(f64) -> f64, xv: f64| {
                let h = fd_x_step;
                (8.0 * (f(xv + h) - f(xv - h)) - (f(xv + 2.0 * h) - f(xv - 2.0 * h))) / (12.0 * h)
            };
            let fd_li_dx = fd_unit(&|xx| log_inc_beta(a, b, xx), x);
            let fd_lc_da = fd(&|aa| log_inc_beta_comp(aa, b, x), a);
            let fd_lc_db = fd(&|bb| log_inc_beta_comp(a, bb, x), b);
            let fd_lc_dx = fd_unit(&|xx| log_inc_beta_comp(a, b, xx), x);
            let fd_i_da = fd(&|aa| inc_beta(aa, b, x), a);
            let fd_i_db = fd(&|bb| inc_beta(a, bb, x), b);
            let fd_i_dx = fd_unit(&|xx| inc_beta(a, b, xx), x);

            let tol = |g: f64| 1e-10 * (1.0 + g.abs());
            assert!(
                (dli_da - fd_li_da).abs() <= tol(fd_li_da),
                "log_inc_beta d/da ({a}, {b}, {x}): got {dli_da:.12e} vs fd {fd_li_da:.12e}"
            );
            assert!(
                (dli_db - fd_li_db).abs() <= tol(fd_li_db),
                "log_inc_beta d/db ({a}, {b}, {x}): got {dli_db:.12e} vs fd {fd_li_db:.12e}"
            );
            assert!(
                (dli_dx - fd_li_dx).abs() <= tol(fd_li_dx),
                "log_inc_beta d/dx ({a}, {b}, {x}): got {dli_dx:.12e} vs fd {fd_li_dx:.12e}"
            );
            assert!(
                (dlc_da - fd_lc_da).abs() <= tol(fd_lc_da),
                "log_inc_beta_comp d/da ({a}, {b}, {x}): got {dlc_da:.12e} vs fd {fd_lc_da:.12e}"
            );
            assert!(
                (dlc_db - fd_lc_db).abs() <= tol(fd_lc_db),
                "log_inc_beta_comp d/db ({a}, {b}, {x}): got {dlc_db:.12e} vs fd {fd_lc_db:.12e}"
            );
            assert!(
                (dlc_dx - fd_lc_dx).abs() <= tol(fd_lc_dx),
                "log_inc_beta_comp d/dx ({a}, {b}, {x}): got {dlc_dx:.12e} vs fd {fd_lc_dx:.12e}"
            );
            assert!(
                (di_da - fd_i_da).abs() <= tol(fd_i_da),
                "inc_beta d/da ({a}, {b}, {x}): got {di_da:.12e} vs fd {fd_i_da:.12e}"
            );
            assert!(
                (di_db - fd_i_db).abs() <= tol(fd_i_db),
                "inc_beta d/db ({a}, {b}, {x}): got {di_db:.12e} vs fd {fd_i_db:.12e}"
            );
            assert!(
                (di_dx - fd_i_dx).abs() <= tol(fd_i_dx),
                "inc_beta d/dx ({a}, {b}, {x}): got {di_dx:.12e} vs fd {fd_i_dx:.12e}"
            );
        }

        // Deep tails & ratio cancellation-free extreme regimes.
        let (lr, da, db, du, dv) = log_inc_beta_ratio_and_grad(4.0, 12.0, 1e-80, 1.0);
        assert!(lr.is_finite() && lr < -700.0);
        let fd_da = fd(&|aa| log_inc_beta_ratio(aa, 12.0, 1e-80, 1.0), 4.0);
        let fd_db = fd(&|bb| log_inc_beta_ratio(4.0, bb, 1e-80, 1.0), 12.0);
        let fd_du = fd(&|uu| log_inc_beta_ratio(4.0, 12.0, uu, 1.0), 1e-80);
        let fd_dv = fd(&|vv| log_inc_beta_ratio(4.0, 12.0, 1e-80, vv), 1.0);
        assert!((da - fd_da).abs() <= 1e-10 * (1.0 + fd_da.abs()));
        assert!((db - fd_db).abs() <= 1e-10 * (1.0 + fd_db.abs()));
        assert!((du - fd_du).abs() <= 1e-10 * (1.0 + fd_du.abs()));
        assert!((dv - fd_dv).abs() <= 1e-10 * (1.0 + fd_dv.abs()));

        // Continuity across x = (a + 1) / (a + b + 2) switchover (value AND gradient).
        for (a, b) in [(2.5_f64, 4.3_f64), (30.0, 70.0), (500.0, 500.0)] {
            let x0 = (a + 1.0) / (a + b + 2.0);
            let eps = 1e-9;
            let (li_l, da_l, db_l, dx_l) = log_inc_beta_and_grad(a, b, x0 - eps);
            let (li_r, da_r, db_r, dx_r) = log_inc_beta_and_grad(a, b, x0 + eps);
            assert!((li_l - li_r).abs() < 1e-6);
            assert!((da_l - da_r).abs() < 1e-6 * (1.0 + da_l.abs()));
            assert!((db_l - db_r).abs() < 1e-6 * (1.0 + db_l.abs()));
            assert!((dx_l - dx_r).abs() < 1e-6 * (1.0 + dx_l.abs()));
        }

        // Boundary & NaN contracts.
        assert_eq!(inc_beta(2.0, 3.0, 0.0), 0.0);
        assert_eq!(inc_beta(2.0, 3.0, 1.0), 1.0);
        assert_eq!(log_inc_beta(2.0, 3.0, 0.0), f64::NEG_INFINITY);
        assert_eq!(log_inc_beta(2.0, 3.0, 1.0), 0.0);
        assert_eq!(log_inc_beta_comp(2.0, 3.0, 0.0), 0.0);
        assert_eq!(log_inc_beta_comp(2.0, 3.0, 1.0), f64::NEG_INFINITY);
        assert!(log_inc_beta(0.0, 1.0, 0.5).is_nan());
        assert!(log_inc_beta(1.0, -1.0, 0.5).is_nan());
        assert!(log_inc_beta(1.0, 1.0, f64::NAN).is_nan());
    }

    #[test]
    fn student_t_and_half_student_t_grad_fd_and_hill_continuity() {
        let fd = |f: &dyn Fn(f64) -> f64, x: f64| {
            let h = 1e-3 * x.abs().max(1.0);
            (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h)
        };
        let fd_pos = |f: &dyn Fn(f64) -> f64, x: f64| {
            let h = 1e-3 * x.abs();
            (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h)
        };
        for &(x, nu, mu, sigma) in &[
            (0.0, 3.5, 0.0, 1.2),
            (1.7, 0.8, -0.5, 2.1),
            (-2.3, 3.5, 0.4, 1.3),
            (50.0, 2.5, 0.0, 1.0),
            (-50.0, 2.5, 0.0, 1.0),
            (2.5, 1e6, 0.3, 1.4),
            (-2.5, 1e6, 0.3, 1.4),
            (500.0, 1e6, 0.0, 1.0),
        ] {
            let (v, dx, dnu, dmu, ds) = student_t_lccdf_and_grad(x, nu, mu, sigma);
            assert!((v - student_t_lccdf(x, nu, mu, sigma)).abs() <= 1e-13 * (1.0 + v.abs()));
            let fd_x = fd(&|xx| student_t_lccdf(xx, nu, mu, sigma), x);
            let fd_nu = fd_pos(&|nn| student_t_lccdf(x, nn, mu, sigma), nu);
            let fd_mu = fd(&|mm| student_t_lccdf(x, nu, mm, sigma), mu);
            let fd_s = fd_pos(&|ss| student_t_lccdf(x, nu, mu, ss), sigma);
            let tol = |g: f64| 1e-10 * (1.0 + g.abs());
            assert!(
                (dx - fd_x).abs() <= tol(fd_x),
                "student_t d/dx ({x},{nu},{mu},{sigma}): {dx:.12e} vs {fd_x:.12e}"
            );
            assert!(
                (dnu - fd_nu).abs() <= tol(fd_nu),
                "student_t d/dnu ({x},{nu},{mu},{sigma}): {dnu:.12e} vs {fd_nu:.12e}"
            );
            assert!(
                (dmu - fd_mu).abs() <= tol(fd_mu),
                "student_t d/dmu ({x},{nu},{mu},{sigma}): {dmu:.12e} vs {fd_mu:.12e}"
            );
            assert!(
                (ds - fd_s).abs() <= tol(fd_s),
                "student_t d/ds ({x},{nu},{mu},{sigma}): {ds:.12e} vs {fd_s:.12e}"
            );
        }

        // Half-Student-t lcdf gradients across small/moderate/large x and Hill regime.
        for &(x, nu, sigma) in &[
            (1e-6, 3.0, 1.5),
            (0.4, 1.2, 0.8),
            (3.5, 4.5, 1.2),
            (100.0, 2.5, 1.0),
            (0.3, 1e6, 1.5),
            (2.5, 1e6, 1.5),
            (500.0, 1e6, 1.0),
        ] {
            let (v, dx, dnu, ds) = half_student_t_lcdf_and_grad(x, nu, sigma);
            assert!((v - half_student_t_lcdf(x, nu, sigma)).abs() <= 1e-13 * (1.0 + v.abs()));
            let fd_x = fd_pos(&|xx| half_student_t_lcdf(xx, nu, sigma), x);
            let fd_nu = fd_pos(&|nn| half_student_t_lcdf(x, nn, sigma), nu);
            let fd_s = fd_pos(&|ss| half_student_t_lcdf(x, nu, ss), sigma);
            let tol = |g: f64| 1e-10 * (1.0 + g.abs());
            assert!(
                (dx - fd_x).abs() <= tol(fd_x),
                "half_student_t d/dx ({x},{nu},{sigma}): {dx:.12e} vs {fd_x:.12e}"
            );
            assert!(
                (dnu - fd_nu).abs() <= tol(fd_nu),
                "half_student_t d/dnu ({x},{nu},{sigma}): {dnu:.12e} vs {fd_nu:.12e}"
            );
            assert!(
                (ds - fd_s).abs() <= tol(fd_s),
                "half_student_t d/ds ({x},{nu},{sigma}): {ds:.12e} vs {fd_s:.12e}"
            );
        }
    }
}
