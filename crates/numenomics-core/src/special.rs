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

#![allow(clippy::many_single_char_names)]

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

/// The tail of the gamma distribution that its expansion yields directly, as a logarithm.
enum GammaTail {
    Lower(f64),
    Upper(f64),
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

/// Series for the lower tail if `x < a + 1`, else Lentz's continued fraction for the upper one.
/// Needs `a > 0` and `0 < x < inf`.
fn gamma_tail(a: f64, x: f64) -> GammaTail {
    let ln_kernel = ln_gamma_kernel(a, x);
    if x < a + 1.0 {
        let mut denominator = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..MAX_TERMS {
            denominator += 1.0;
            term *= x / denominator;
            sum += term;
            if term < sum * (0.25 * f64::EPSILON) {
                break;
            }
        }
        return GammaTail::Lower(fmin_nan(ln_kernel + sum.ln(), 0.0));
    }
    let mut b = x + 1.0 - a;
    let mut c = f64::INFINITY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..MAX_TERMS {
        let i = f64::from(i);
        let numerator = -i * (i - a);
        b += 2.0;
        d = 1.0 / lentz_nonzero(numerator * d + b);
        c = lentz_nonzero(b + numerator / c);
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    GammaTail::Upper(fmin_nan(ln_kernel + h.ln(), 0.0))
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

/// `ln Q(a, x)`, finite where [`gamma_q`] underflows. The absolute error is below
/// `1e-13 (1 + |ln Q|)`.
#[must_use]
pub fn ln_gamma_q(a: f64, x: f64) -> f64 {
    match ln_gamma_tails(a, x) {
        Some(GammaTail::Lower(ln_p)) => (-ln_p.exp()).ln_1p(),
        Some(GammaTail::Upper(ln_q)) => ln_q,
        None => f64::NAN,
    }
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
    let ln_kernel = lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * y.ln();
    if x < (a + 1.0) / (a + b + 2.0) {
        fmin_nan(ln_kernel.exp() * beta_fraction(a, b, x) / a, 1.0)
    } else {
        fmax_nan(1.0 - ln_kernel.exp() * beta_fraction(b, a, y) / b, 0.0)
    }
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
        return -std::f64::consts::LN_2;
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
            let a = nu - 0.5;
            let z = if u < 1e-200 { t * t } else { a * u.ln_1p() };
            // For `nu >= 1e30` and `u <= 1e-4`, Hill's correction `|corr| <= u / (48 * nu) <= 2.1e-36`,
            // which is 20 orders of magnitude below f64 ULP (`1.0 + corr == 1.0`). Skipping it above
            // `1e30` is exact to 0 ULPs while preventing `z^3` / `b = 48 * a^2` overflow for huge `nu`.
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
            return normal_lccdf(if t > 0.0 { mag } else { -mag });
        }
    }
    let a = 0.5 * nu;
    let b = 0.5;
    // Compute `px = nu / (nu + t^2)` and log-space `log_x`, `log_complement` without squaring
    // `t` or `1/t` into overflow or underflow (handles extreme tails like `t = ±1e200` cleanly).
    let ln_s = abs_t.ln() - 0.5 * nu.ln();
    let (px, py, log_x, log_complement) = if ln_s > 20.0 {
        let inv_s2 = if ln_s > 170.0 {
            0.0
        } else {
            (-2.0 * ln_s).exp()
        };
        let ln1p_inv = inv_s2.ln_1p();
        let log_x = -2.0 * ln_s - ln1p_inv;
        let log_complement = -ln1p_inv;
        (
            inv_s2 / (1.0 + inv_s2),
            1.0 / (1.0 + inv_s2),
            log_x,
            log_complement,
        )
    } else if ln_s < -20.0 {
        let u = (2.0 * ln_s).exp();
        let ln1p_u = u.ln_1p();
        let log_x = -ln1p_u;
        let log_complement = 2.0 * ln_s - ln1p_u;
        (1.0 / (1.0 + u), u / (1.0 + u), log_x, log_complement)
    } else {
        let u = (t / nu.sqrt()).powi(2);
        let ln1p_u = u.ln_1p();
        (1.0 / (1.0 + u), u / (1.0 + u), -ln1p_u, u.ln() - ln1p_u)
    };
    // Exact Stirling ratio for `lgamma(a + 0.5) - lgamma(a)` at large `a` to avoid cancellation.
    let ln_gamma_ratio = if a >= 1e4 {
        let inv_a = 1.0 / a;
        let inv_a2 = inv_a * inv_a;
        0.5 * a.ln() - 0.125 * inv_a + (1.0 / 192.0) * inv_a * inv_a2
            - (1.0 / 640.0) * inv_a * inv_a2 * inv_a2
    } else {
        lgamma(a + b) - lgamma(a)
    };
    let ln_beta_inv = ln_gamma_ratio - 0.5 * std::f64::consts::PI.ln();
    if t > 0.0 {
        let ln_ibeta = if px < (a + 1.0) / (a + b + 2.0) {
            let ln_kernel = ln_beta_inv + a * log_x + b * log_complement;
            ln_kernel + (beta_fraction(a, b, px) / a).ln()
        } else {
            let ln_comp =
                ln_beta_inv + a * log_x + b * log_complement + (beta_fraction(b, a, py) / b).ln();
            (-ln_comp.exp()).ln_1p()
        };
        -std::f64::consts::LN_2 + ln_ibeta
    } else {
        let ibeta = if px < (a + 1.0) / (a + b + 2.0) {
            let ln_kernel = ln_beta_inv + a * log_x + b * log_complement;
            (ln_kernel + (beta_fraction(a, b, px) / a).ln()).exp()
        } else {
            let ln_comp =
                ln_beta_inv + a * log_x + b * log_complement + (beta_fraction(b, a, py) / b).ln();
            (1.0 - ln_comp.exp()).max(0.0)
        };
        (-0.5 * ibeta).ln_1p()
    }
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
}
