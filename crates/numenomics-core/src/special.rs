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

/// Debye polynomials `U_k(p) = p^k * P_k(p^2)` for Olver's uniform asymptotic expansion
/// (DLMF 10.41.3 / 10.41.10), stored in descending powers of `p^2` for Horner evaluation.
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
const OLVER_U: [&[f64]; 10] = [
    &[-0.20833333333333334, 0.125],
    &[0.3342013888888889, -0.4010416666666667, 0.0703125],
    &[
        -1.0258125964506173,
        1.8464626736111112,
        -0.8912109375,
        0.0732421875,
    ],
    &[
        4.669584423426247,
        -11.207002616222994,
        8.78912353515625,
        -2.3640869140625,
        0.112152099609375,
    ],
    &[
        -28.212072558200244,
        84.63621767460073,
        -91.81824154324002,
        42.53499874538846,
        -7.368794359479632,
        0.22710800170898438,
    ],
    &[
        212.57013003921713,
        -765.2524681411817,
        1059.9904525279999,
        -699.5796273761325,
        218.1905117442116,
        -26.491430486951554,
        0.5725014209747314,
    ],
    &[
        -1919.457662318407,
        8061.722181737309,
        -13586.550006434138,
        11655.393336864534,
        -5305.646978613403,
        1200.9029132163525,
        -108.09091978839466,
        1.7277275025844574,
    ],
    &[
        20204.29133096615,
        -96980.59838863752,
        192547.00123253153,
        -203400.17728041555,
        122200.46498301746,
        -41192.65496889755,
        7109.514302489364,
        -493.915304773088,
        6.074042001273483,
    ],
    &[
        -242919.18790055133,
        1311763.6146629772,
        -2998015.9185381066,
        3763271.297656404,
        -2813563.226586534,
        1268365.2733216248,
        -331645.1724845636,
        45218.76898136273,
        -2499.8304818112097,
        24.380529699556064,
    ],
    &[
        3284469.853072038,
        -19706819.118432228,
        50952602.49266464,
        -74105148.21153265,
        66344512.27472903,
        -37567176.66076335,
        13288767.166421818,
        -2785618.1280864547,
        308186.4046126624,
        -13886.08975371704,
        110.01714026924674,
    ],
];

/// Difference polynomials `D_k(p) = V_k(p) - U_k(p) = p^k * Q_k(p^2)` for Olver's uniform
/// derivative expansion (DLMF 10.41.4), stored in descending powers of `p^2`.
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
const OLVER_D: [&[f64]; 10] = [
    &[0.5, -0.5],
    &[-0.7291666666666666, 0.9166666666666666, -0.1875],
    &[
        2.1723090277777777,
        -3.9769965277777777,
        1.98046875,
        -0.17578125,
    ],
    &[
        -9.745219666280864,
        23.593689718364196,
        -18.750130208333335,
        5.1580078125,
        -0.25634765625,
    ],
    &[
        58.36980529282809,
        -176.04333276316953,
        192.38107751916957,
        -90.07411499023438,
        15.871249389648437,
        -0.5046844482421875,
    ],
    &[
        -437.2871246521038,
        1579.8760632592137,
        -2198.49871635437,
        1459.9922658284506,
        -459.34844577728757,
        56.51505170549665,
        -1.249094009399414,
    ],
    &[
        3932.547405725517,
        -16559.213130055014,
        27996.527285985496,
        -24114.606903857653,
        11035.745715515879,
        -2516.17753245331,
        228.89841837542397,
        -3.7212592363357544,
    ],
    &[
        -41268.33973984575,
        198471.92228372328,
        -394968.20765647496,
        418423.2218339977,
        -252284.83093268122,
        85436.61771326899,
        -14837.247239977802,
        1039.8216942591328,
        -12.95795626938343,
    ],
    &[
        495005.13760867063,
        -2677068.601353015,
        6129276.98901124,
        -7710116.804954584,
        5779210.9519074755,
        -2613601.1692688027,
        686162.4258301315,
        -94055.03948123447,
        5237.740057128249,
        -51.629357010824606,
    ],
    &[
        -6680277.667265162,
        40130249.84117108,
        -103903346.25955142,
        151363706.9852582,
        -135774815.8180501,
        77060875.20156585,
        -27336892.45663917,
        5750953.554759133,
        -639201.4317892257,
        28979.665572974693,
        -231.6150321457826,
    ],
];

#[inline]
fn horner_desc(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs {
        acc = acc.mul_add(x, c);
    }
    acc
}

/// Olver's uniform asymptotic expansion (DLMF 10.41.3) for `ive(nu, x)` (`nu >= 30`, `x > 0`),
/// strictly `O(1)` across all `x > 0` including `x = 1e308`.
fn olver_bessel_ive_pos(nu: u32, x: f64) -> f64 {
    let nf = f64::from(nu);
    let z = x / nf;
    let (p, eta_m_z, pref) = if z <= 1.0 {
        let r = 1.0_f64.hypot(z);
        let p = r.recip();
        let eta_m_z = (r + z).recip() + (z / (1.0 + r)).ln();
        let pref = ((2.0 * PI * nf).sqrt() * r.sqrt()).recip();
        (p, eta_m_z, pref)
    } else {
        let u = z.recip();
        let ru = 1.0_f64.hypot(u);
        let p = u / ru;
        let eta_m_z = u / (ru + 1.0) - u.asinh();
        let pref = (2.0 * PI).sqrt().recip() / (x.sqrt() * ru.sqrt());
        (p, eta_m_z, pref)
    };
    let ex = nf * eta_m_z;
    if ex < -745.0 {
        return 0.0;
    }
    let p2 = p * p;
    let step = p / nf;
    let mut scale_k = 1.0_f64;
    let mut sum = 1.0_f64;
    for coeffs in OLVER_U {
        scale_k *= step;
        let term = horner_desc(coeffs, p2) * scale_k;
        sum += term;
        if term.abs() <= sum.abs() * 1e-16 {
            break;
        }
    }
    pref * ex.exp() * sum
}

/// Olver's uniform asymptotic expansion (DLMF 10.41.3-4) + exact modified Bessel ODE for
/// `(ive(nu, x), ive'(nu, x), ive''(nu, x))` (`nu >= 30`, `0 < x <= max(80, 2.5*nu^2)`).
fn olver_bessel_ive_derivs_pos(nu: u32, x: f64) -> (f64, f64, f64) {
    let nf = f64::from(nu);
    let z = x / nf;
    let (p, eta_m_z, pref, r_over_z_m1) = if z <= 1.0 {
        let r = 1.0_f64.hypot(z);
        let p = r.recip();
        let eta_m_z = (r + z).recip() + (z / (1.0 + r)).ln();
        let pref = ((2.0 * PI * nf).sqrt() * r.sqrt()).recip();
        let r_over_z_m1 = (z * (r + z)).recip();
        (p, eta_m_z, pref, r_over_z_m1)
    } else {
        let u = z.recip();
        let ru = 1.0_f64.hypot(u);
        let p = u / ru;
        let eta_m_z = u / (ru + 1.0) - u.asinh();
        let pref = (2.0 * PI).sqrt().recip() / (x.sqrt() * ru.sqrt());
        let r_over_z_m1 = (u * u) / (ru + 1.0);
        (p, eta_m_z, pref, r_over_z_m1)
    };
    let ex = nf * eta_m_z;
    if ex < -745.0 {
        return (0.0, 0.0, 0.0);
    }
    let p2 = p * p;
    let step = p / nf;
    let mut scale_k = 1.0_f64;
    let mut su = 1.0_f64;
    let mut sfp = r_over_z_m1;
    for (u_coeffs, d_coeffs) in OLVER_U.iter().zip(OLVER_D.iter()) {
        scale_k *= step;
        let uk = horner_desc(u_coeffs, p2);
        let dk = horner_desc(d_coeffs, p2);
        let vk = uk + dk;
        let tu = uk * scale_k;
        let tfp = (r_over_z_m1 * vk + dk) * scale_k;
        su += tu;
        sfp += tfp;
        if tu.abs() <= su.abs() * 1e-16 && tfp.abs() <= sfp.abs() * 1e-16 {
            break;
        }
    }
    let scale = pref * ex.exp();
    let f0 = scale * su;
    let fp = scale * sfp;
    let inv_x = x.recip();
    let ratio = nf * inv_x;
    let fpp = -(2.0 + inv_x) * fp + (ratio * ratio - inv_x) * f0;
    (f0, fp, fpp)
}

/// Exponentially scaled modified Bessel function of the first kind `ive(n, x) = exp(-|x|) * I_n(x)`
/// for non-negative integer order `nu` and `x >= 0`.
///
/// Strictly `O(1)` across all `(nu, x)`:
/// - `x > max(80, 2.5 * nu^2)`: Hankel asymptotic series (`<= 60` terms, overflow-free up to `1e308`).
/// - `x <= 20`: log-peak-anchored positive Taylor series.
/// - `nu >= 30`: Olver's uniform asymptotic expansion (DLMF 10.41.3).
/// - `nu < 30`, `20 < x <= max(80, 2.5 * nu^2) <= 2102.5`: bounded Miller backward recurrence.
fn bessel_ive_pos(nu: u32, x: f64) -> f64 {
    if !x.is_finite() {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    }
    let half_x = 0.5 * x;
    if half_x == 0.0 {
        return if nu == 0 { 1.0 } else { 0.0 };
    }
    let nf = f64::from(nu);
    if x > 80.0_f64.max(2.5 * nf * nf) {
        let inv_8x = (8.0 * x).recip();
        let four_n2 = 4.0 * nf * nf;
        let mut term = 1.0_f64;
        let mut total = 1.0_f64;
        let mut prev = f64::INFINITY;
        for k in 1_u32..=60 {
            let kf = f64::from(k);
            let odd = 2.0 * kf - 1.0;
            term *= -(four_n2 - odd * odd) * inv_8x / kf;
            let at = term.abs();
            if at > prev {
                break;
            }
            total += term;
            prev = at;
            if at <= total.abs() * 1e-16 {
                break;
            }
        }
        return total / ((2.0 * PI).sqrt() * x.sqrt());
    }
    if x <= 20.0 {
        let log_half_x = half_x.ln();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k_peak = (0.5 * ((nf * nf + x * x).sqrt() - nf)).max(0.0) as u32;
        let kpf = f64::from(k_peak);
        let log_peak =
            -x + (nf + 2.0 * kpf) * log_half_x - lgamma(kpf + 1.0) - lgamma(nf + kpf + 1.0);
        if log_peak < -745.0 {
            return 0.0;
        }
        let half_sq = half_x * half_x;
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        let mut k = k_peak;
        for _ in 0..500 {
            k += 1;
            let kf = f64::from(k);
            term *= half_sq / (kf * (nf + kf));
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        term = 1.0;
        k = k_peak;
        while k > 0 {
            let kf = f64::from(k);
            term *= (kf * (nf + kf)) / half_sq;
            k -= 1;
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        return log_peak.exp() * sum;
    }
    if nu >= 30 {
        return olver_bessel_ive_pos(nu, x);
    }
    // Bounded Miller backward recurrence (`nu < 30`, `x <= 2102.5`, `m_start <= 2555`).
    let base = nf.max(x.ceil());
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let m_start = (base + (80.0 * base).sqrt().ceil()) as u32 + 40;
    let inv_x2 = 2.0 / x;
    let mut y_next = 0.0_f64;
    let mut y_curr = 1.0_f64;
    let mut y_n = 0.0_f64;
    let mut norm_sum = 0.0_f64;
    for k in (1..=m_start).rev() {
        if k == nu {
            y_n = y_curr;
        }
        norm_sum += 2.0 * y_curr;
        let y_prev = f64::from(k) * inv_x2 * y_curr + y_next;
        y_next = y_curr;
        y_curr = y_prev;
        if y_curr > 1e100 {
            const SCALE: f64 = 1e-100;
            y_curr *= SCALE;
            y_next *= SCALE;
            y_n *= SCALE;
            norm_sum *= SCALE;
        }
    }
    if nu == 0 {
        y_n = y_curr;
    }
    norm_sum += y_curr;
    y_n / norm_sum
}

/// Computes `(ive(nu, x), ive'(nu, x), ive''(nu, x))` for `nu >= 0` and `x >= 0`.
///
/// At the `x = 0` cusp of `exp(-|x|) * I_nu(x)`, returns the symmetric midpoint subgradient
/// matching `UnOp::Abs` (`d|x|/dx = 0` at `x = 0`):
/// - `nu = 0`: `(1, 0, 1.5)` (left/right `f'` are `+1/-1`, midpoint `0`; both `f''` limits equal `1.5`)
/// - `nu = 1`: `(0, 0.5, 0)` (smooth `f' = 0.5`; left/right `f''` are `+1/-1`, midpoint `0`)
/// - `nu = 2`: `(0, 0, 0.25)` (smooth `C^2`)
/// - `nu >= 3`: `(0, 0, 0)` (smooth `C^2`)
#[allow(clippy::too_many_lines)]
fn bessel_ive_derivs_pos(nu: u32, x: f64) -> (f64, f64, f64) {
    if x == 0.0 {
        let f0 = if nu == 0 { 1.0 } else { 0.0 };
        let fp = if nu == 1 { 0.5 } else { 0.0 };
        let fpp = match nu {
            0 => 1.5,
            2 => 0.25,
            _ => 0.0,
        };
        return (f0, fp, fpp);
    }
    if !x.is_finite() {
        return if x > 0.0 {
            (0.0, 0.0, 0.0)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };
    }
    let nf = f64::from(nu);
    let np2 = f64::from(nu + 2);
    if x > 80.0_f64.max(2.5 * np2 * np2) {
        let inv_8x = (8.0 * x).recip();
        let inv_x = x.recip();
        let four_n2 = 4.0 * nf * nf;
        let mut c = 1.0_f64;
        let mut s0 = 1.0_f64;
        let mut s1 = 0.5_f64;
        let mut s2 = 0.75_f64;
        let mut prev = f64::INFINITY;
        for k in 1_u32..=60 {
            let kf = f64::from(k);
            let odd = 2.0 * kf - 1.0;
            c *= -(four_n2 - odd * odd) * inv_8x / kf;
            let ac = c.abs();
            if ac > prev {
                break;
            }
            let kp = kf + 0.5;
            s0 += c;
            s1 += kp * c;
            s2 += kp * (kp + 1.0) * c;
            prev = ac;
            if ac <= 1e-16 {
                break;
            }
        }
        let pref = (2.0 * PI).sqrt().recip() / x.sqrt();
        return (pref * s0, -pref * inv_x * s1, pref * inv_x * inv_x * s2);
    }
    if x > 20.0 && nu >= 30 {
        return olver_bessel_ive_derivs_pos(nu, x);
    }
    let (fm2, fm1, f0, fp1, fp2) = if x <= 20.0 {
        (
            bessel_ive_pos(nu.abs_diff(2), x),
            bessel_ive_pos(nu.abs_diff(1), x),
            bessel_ive_pos(nu, x),
            bessel_ive_pos(nu + 1, x),
            bessel_ive_pos(nu + 2, x),
        )
    } else {
        // Bounded single-pass Miller recurrence (`nu < 30`, `x <= 2.5*31^2 = 2402.5`).
        let max_ord = nu + 2;
        let base = f64::from(max_ord).max(x.ceil());
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let m_start = (base + (80.0 * base).sqrt().ceil()) as u32 + 40;
        let inv_x2 = 2.0 / x;
        let nm2 = nu.abs_diff(2);
        let nm1 = nu.abs_diff(1);
        let np1 = nu + 1;
        let np2_u = nu + 2;
        let mut y_next = 0.0_f64;
        let mut y_curr = 1.0_f64;
        let mut vals = [0.0_f64; 5];
        let mut norm_sum = 0.0_f64;
        for k in (1..=m_start).rev() {
            if k == nm2 {
                vals[0] = y_curr;
            }
            if k == nm1 {
                vals[1] = y_curr;
            }
            if k == nu {
                vals[2] = y_curr;
            }
            if k == np1 {
                vals[3] = y_curr;
            }
            if k == np2_u {
                vals[4] = y_curr;
            }
            norm_sum += 2.0 * y_curr;
            let y_prev = f64::from(k) * inv_x2 * y_curr + y_next;
            y_next = y_curr;
            y_curr = y_prev;
            if y_curr > 1e100 {
                const SCALE: f64 = 1e-100;
                y_curr *= SCALE;
                y_next *= SCALE;
                for v in &mut vals {
                    *v *= SCALE;
                }
                norm_sum *= SCALE;
            }
        }
        if nm2 == 0 {
            vals[0] = y_curr;
        }
        if nm1 == 0 {
            vals[1] = y_curr;
        }
        if nu == 0 {
            vals[2] = y_curr;
        }
        norm_sum += y_curr;
        let inv_norm = norm_sum.recip();
        (
            vals[0] * inv_norm,
            vals[1] * inv_norm,
            vals[2] * inv_norm,
            vals[3] * inv_norm,
            vals[4] * inv_norm,
        )
    };
    let fp = f64::midpoint(fm1, fp1) - f0;
    let fpp = 0.25 * fm2 - fm1 + 1.5 * f0 - fp1 + 0.25 * fp2;
    (f0, fp, fpp)
}

/// Exponentially scaled modified Bessel function of the first kind `ive(n, x) = exp(-|x|) * I_n(x)`
/// for integer order `n`.
#[inline]
#[must_use]
pub fn bessel_ive_int(n: i32, x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let nu = n.unsigned_abs();
    let v = bessel_ive_pos(nu, x.abs());
    if x < 0.0 && (nu & 1) == 1 { -v } else { v }
}

/// Returns `(ive(n, x), ive'(n, x), ive''(n, x))` for integer order `n`.
#[inline]
#[must_use]
pub fn bessel_ive_int_derivs(n: i32, x: f64) -> (f64, f64, f64) {
    if x.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let nu = n.unsigned_abs();
    if x >= 0.0 {
        bessel_ive_derivs_pos(nu, x)
    } else {
        let (f0, fp, fpp) = bessel_ive_derivs_pos(nu, -x);
        let s = if (nu & 1) == 1 { -1.0 } else { 1.0 };
        (s * f0, -s * fp, s * fpp)
    }
}

/// Exponentially scaled modified Bessel function `ive(v, x) = exp(-|x|) * I_v(x)` for integer `v`.
/// Returns `NaN` when `v` is not a finite integer in `[-10_000, 10_000]`.
#[inline]
#[must_use]
pub fn bessel_ive(v: f64, x: f64) -> f64 {
    if !v.is_finite() || v.fract() != 0.0 || v.abs() > 10_000.0 {
        return f64::NAN;
    }
    #[allow(clippy::cast_possible_truncation)]
    let n = v as i32;
    bessel_ive_int(n, x)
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

/// Exact Temme (1979) uniform asymptotic polynomial tables `c_k(eta)` (highest degree first
/// for Horner evaluation), derived via exact rational recurrence from `mu * dmu/deta = eta*(1+mu)`.
/// Accurate to `< 1e-15` across `a >= 200` and `0.7 <= x / a <= 1.4` (`|eta| <= 0.46`).
#[allow(clippy::excessive_precision)]
const TEMME_C0: [f64; 21] = [
    3.371_763_262_400_985_14e-13,
    1.100_439_203_195_613_48e-13,
    -5.027_669_280_114_175_51e-12,
    2.436_194_802_066_741_50e-11,
    -5.830_772_132_550_425_61e-11,
    -2.551_419_399_494_624_82e-11,
    9.147_699_582_236_790_21e-10,
    -4.382_036_018_453_352_94e-9,
    1.026_180_978_424_030_86e-8,
    6.707_853_543_401_498_41e-9,
    -1.766_595_273_682_607_82e-7,
    8.296_711_340_953_086_52e-7,
    -1.854_062_210_715_159_97e-6,
    -2.185_448_510_679_991_98e-6,
    3.919_263_178_522_437_67e-5,
    -1.787_551_440_329_217_98e-4,
    3.527_336_860_670_194_24e-4,
    1.157_407_407_407_407_34e-3,
    -1.481_481_481_481_481_54e-2,
    8.333_333_333_333_332_87e-2,
    -3.333_333_333_333_333_15e-1,
];
#[allow(clippy::excessive_precision)]
const TEMME_C1: [f64; 19] = [
    7.162_498_964_811_485_57e-12,
    6.067_215_101_604_758_23e-14,
    -8.563_907_026_492_980_13e-11,
    4.162_792_991_842_582_80e-10,
    -1.009_154_371_060_041_26e-9,
    -1.754_324_171_974_764_67e-11,
    1.195_162_859_977_814_77e-8,
    -5.752_545_603_517_704_71e-8,
    1.378_633_446_915_720_92e-7,
    4.647_127_802_807_434_02e-9,
    -1.612_090_089_456_344_65e-6,
    7.649_160_916_081_109_82e-6,
    -1.809_855_033_448_997_67e-5,
    -4.018_775_720_164_608_97e-7,
    2.057_613_168_724_279_79e-4,
    -9.902_263_374_485_596_30e-4,
    2.645_502_645_502_645_36e-3,
    -3.472_222_222_222_222_03e-3,
    -1.851_851_851_851_851_92e-3,
];
#[allow(clippy::excessive_precision)]
const TEMME_C2: [f64; 17] = [
    1.287_225_240_008_931_80e-10,
    9.428_356_159_014_677_95e-13,
    -1.367_048_839_661_711_41e-9,
    6.228_974_084_922_021_84e-9,
    -1.409_252_991_086_752_03e-8,
    -2.047_709_842_199_086_61e-10,
    1.428_061_420_606_424_25e-7,
    -6.298_992_138_380_054_82e-7,
    1.372_195_730_906_293_42e-6,
    3.423_578_734_096_137_81e-8,
    -1.276_063_518_861_872_84e-5,
    5.292_344_882_912_012_50e-5,
    -1.073_665_322_636_515_99e-4,
    2.009_387_860_082_304_70e-6,
    7.716_049_382_716_048_95e-4,
    -2.681_327_160_493_827_27e-3,
    4.133_597_883_597_883_37e-3,
];
#[allow(clippy::excessive_precision)]
const TEMME_C3: [f64; 15] = [
    2.062_013_181_548_879_67e-9,
    2.392_862_043_980_811_80e-12,
    -1.911_116_848_597_365_45e-8,
    8.099_464_905_388_082_68e-8,
    -1.695_840_409_193_027_82e-7,
    -2.786_108_029_152_814_34e-11,
    1.423_090_073_243_588_33e-6,
    -5.674_952_826_991_596_55e-6,
    1.108_265_411_534_730_25e-5,
    -2.396_505_113_867_296_80e-7,
    -7.561_801_671_883_976_62e-5,
    2.677_206_320_628_388_54e-4,
    -4.691_894_943_952_557_02e-4,
    2.294_720_936_213_991_68e-4,
    6.494_341_563_786_007_73e-4,
];
#[allow(clippy::excessive_precision)]
const TEMME_C4: [f64; 13] = [
    2.886_582_974_270_878_31e-8,
    2.956_794_137_544_049_24e-11,
    -2.292_934_834_000_804_94e-7,
    8.907_507_532_205_309_41e-7,
    -1.695_414_953_655_830_54e-6,
    2.507_497_226_237_532_94e-10,
    1.137_572_697_067_841_87e-5,
    -3.968_365_047_179_434_71e-5,
    6.641_498_215_465_121_89e-5,
    -1.463_845_257_884_341_81e-6,
    -2.990_724_803_031_901_77e-4,
    7.840_392_217_200_666_15e-4,
    -8.618_882_909_167_117_26e-4,
];
#[allow(clippy::excessive_precision)]
const TEMME_C5: [f64; 10] = [
    -3.252_473_551_298_453_77e-10,
    -2.291_481_176_508_095_16e-6,
    8.018_470_256_334_202_00e-6,
    -1.359_404_818_976_869_26e-5,
    1.419_062_920_643_967_13e-7,
    6.797_780_477_937_208_00e-5,
    -1.993_257_051_618_884_69e-4,
    2.772_753_244_959_391_83e-4,
    -6.972_813_758_365_857_11e-5,
    -3.367_985_533_663_581_31e-4,
];
#[allow(clippy::excessive_precision)]
const TEMME_C6: [f64; 8] = [
    -3.079_613_450_603_304_74e-9,
    -1.832_911_658_284_337_52e-5,
    5.611_682_753_106_249_70e-5,
    -8.153_969_367_561_969_15e-5,
    7.902_353_232_660_328_15e-7,
    2.708_782_096_718_045_00e-4,
    -5.921_664_373_536_939_32e-4,
    5.313_079_364_639_922_49e-4,
];
#[allow(clippy::excessive_precision)]
const TEMME_C7: [f64; 5] = [
    -1.097_658_224_468_473_11e-4,
    2.812_695_154_763_236_88e-4,
    -3.349_316_108_114_223_38e-4,
    5.171_790_908_260_591_87e-5,
    3.443_676_068_923_776_52e-4,
];
const TEMME_TABLES: [&[f64]; 8] = [
    &TEMME_C0, &TEMME_C1, &TEMME_C2, &TEMME_C3, &TEMME_C4, &TEMME_C5, &TEMME_C6, &TEMME_C7,
];

/// Evaluates polynomial and its first derivative via Horner's method (highest degree first).
#[inline]
fn horner_val_deriv(coeffs: &[f64], x: f64) -> (f64, f64) {
    let mut v = 0.0;
    let mut dv = 0.0;
    for &c in coeffs {
        dv = dv * x + v;
        v = v * x + c;
    }
    (v, dv)
}

/// Cancellation-free `(eta, sigma, ln1p_mu, ln1p_over_mu, deta_da)` for Temme's expansion.
#[inline]
fn temme_eta_vars(a: f64, x: f64) -> (f64, f64, f64, f64, f64) {
    let mu = (x - a) / a;
    let ln1p_mu = mu.ln_1p();
    if mu.abs() < 0.05 {
        // `2 * (mu - ln(1 + mu)) / mu^2 = 1 - 2/3 mu + 1/2 mu^2 - ...` (12 terms, < 1e-17 error).
        let r2 = 1.0
            + mu * (-2.0 / 3.0
                + mu * (0.5
                    + mu * (-0.4
                        + mu * (1.0 / 3.0
                            + mu * (-2.0 / 7.0
                                + mu * (0.25
                                    + mu * (-2.0 / 9.0
                                        + mu * (0.2
                                            + mu * (-2.0 / 11.0
                                                + mu * (1.0 / 6.0 - (2.0 / 13.0) * mu))))))))));
        let r = r2.sqrt();
        let eta = mu * r;
        let sigma = 0.5 * eta * eta;
        let ln1p_over_mu = if mu.abs() > 1e-8 {
            ln1p_mu / mu
        } else {
            1.0 + mu * (-0.5 + mu * (1.0 / 3.0 - 0.25 * mu))
        };
        let deta_da = -1.0 / (a * r);
        (eta, sigma, ln1p_mu, ln1p_over_mu, deta_da)
    } else {
        let sigma = mu - ln1p_mu;
        let eta = (2.0 * sigma).sqrt().copysign(mu);
        let ln1p_over_mu = ln1p_mu / mu;
        let deta_da = -mu / (a * eta);
        (eta, sigma, ln1p_mu, ln1p_over_mu, deta_da)
    }
}

/// Temme's uniform asymptotic expansion (DLMF 8.12) for `a >= 200` and `0.7 * a <= x <= 1.4 * a`.
fn gamma_temme_tail(a: f64, x: f64) -> GammaTail {
    let (eta, sigma, _, _, _) = temme_eta_vars(a, x);
    let inv_a = 1.0 / a;
    let mut s_val = 0.0;
    let mut pow_a = 1.0;
    for table in TEMME_TABLES {
        s_val += horner(table, eta) * pow_a;
        pow_a *= inv_a;
    }
    let w = eta.abs() * (0.5 * a).sqrt();
    let inv_sqrt_2pia = (2.0 * PI * a).sqrt().recip();
    if x >= a {
        let m_q = 0.5 * erfcx_nonneg(w) + inv_sqrt_2pia * s_val;
        GammaTail::Upper(fmin_nan(-a * sigma + m_q.ln(), 0.0))
    } else {
        let m_p = 0.5 * erfcx_nonneg(w) - inv_sqrt_2pia * s_val;
        GammaTail::Lower(fmin_nan(-a * sigma + m_p.ln(), 0.0))
    }
}

/// Temme's uniform asymptotic expansion with exact analytical `(d/da, d/dx)` log-tail derivatives.
fn gamma_temme_tail_with_grad(a: f64, x: f64) -> GammaTailGrad {
    let (eta, sigma, ln1p_mu, ln1p_over_mu, deta_da) = temme_eta_vars(a, x);
    let inv_a = 1.0 / a;
    let mut s_val = 0.0;
    let mut s_ge1 = 0.0;
    let mut ds_deta = 0.0;
    let mut ds_da_explicit = 0.0;
    let mut pow_a = 1.0;
    for (k, table) in TEMME_TABLES.iter().enumerate() {
        let (ck, dck) = horner_val_deriv(table, eta);
        let term = ck * pow_a;
        s_val += term;
        if k >= 1 {
            s_ge1 += term;
            ds_da_explicit -= f64::from(u32::try_from(k).unwrap_or(0)) * term * inv_a;
        }
        ds_deta += dck * pow_a;
        pow_a *= inv_a;
    }
    let ds_da = ds_da_explicit + ds_deta * deta_da;
    let w = eta.abs() * (0.5 * a).sqrt();
    let inv_sqrt_2pia = (2.0 * PI * a).sqrt().recip();
    let kernel_pref = (0.5 * a.ln() - HALF_LN_2PI - stirling_tail(a)).exp();
    // Exact cancellation-free bracket for `dQ/da = exp(-z^2) / sqrt(2*pi*a) * bracket`
    // (after analytical cancellation of `± ln(1 + mu) / eta`).
    let bracket = ln1p_over_mu + ln1p_mu * s_ge1 + ds_da - 0.5 * inv_a * s_val;
    if x >= a {
        let m_q = 0.5 * erfcx_nonneg(w) + inv_sqrt_2pia * s_val;
        let ln_q = fmin_nan(-a * sigma + m_q.ln(), 0.0);
        let d_ln_q_da = (inv_sqrt_2pia * bracket) / m_q;
        let d_ln_q_dx = -(kernel_pref / m_q) / x;
        GammaTailGrad::Upper {
            ln_q,
            d_ln_q_da,
            d_ln_q_dx,
        }
    } else {
        let m_p = 0.5 * erfcx_nonneg(w) - inv_sqrt_2pia * s_val;
        let ln_p = fmin_nan(-a * sigma + m_p.ln(), 0.0);
        let d_ln_p_da = -(inv_sqrt_2pia * bracket) / m_p;
        let d_ln_p_dx = (kernel_pref / m_p) / x;
        GammaTailGrad::Lower {
            ln_p,
            d_ln_p_da,
            d_ln_p_dx,
        }
    }
}

/// Cancellation-free `(ln Gamma(1 + a) / a, d/da (ln Gamma(1 + a) / a))` for `0 < a < 1`.
#[inline]
fn lgamma1p_div_a_and_deriv(a: f64) -> (f64, f64) {
    // Maclaurin coefficients `(-1)^k * zeta(k) / k` for `k = 1..=7`:
    //   ln Gamma(1 + a) / a = -gamma + (zeta(2)/2) a - (zeta(3)/3) a^2 + ...
    #[allow(clippy::approx_constant)]
    const C0: f64 = -0.577_215_664_901_532_9; // -Euler-Mascheroni gamma
    const C1: f64 = 0.822_467_033_424_113_2; // pi^2 / 12
    const C2: f64 = -0.400_685_634_386_531_4; // -zeta(3) / 3
    const C3: f64 = 0.270_580_808_427_784_55; // pi^4 / 360
    const C4: f64 = -0.207_385_551_028_673_98; // -zeta(5) / 5
    const C5: f64 = 0.169_557_176_997_408_2; // pi^6 / 5670
    const C6: f64 = -0.144_049_896_768_846_1; // -zeta(7) / 7
    if a < 1e-3 {
        let coeffs = [C6, C5, C4, C3, C2, C1, C0];
        horner_val_deriv(&coeffs, a)
    } else {
        let lg = lgamma(1.0 + a);
        let val = lg / a;
        let deriv = (digamma(1.0 + a) * a - lg) / (a * a);
        (val, deriv)
    }
}

/// Cancellation-free `((1 - exp(t)) / a, d/da ((1 - exp(t)) / a))` where `t = a * u(a)` with
/// `u'(a) = du_da`, used for tiny-`a` small-`x` `Q(a, x) / a` and `0.5`-split incomplete beta.
#[inline]
fn neg_expm1_div_a_and_deriv(a: f64, u: f64, du_da: f64) -> (f64, f64) {
    let t = a * u;
    let dt_da = u + a * du_da;
    if t.abs() < 1e-4 {
        // `-expm1(t) / t = 1 + t/2 + t^2/6 + t^3/24 + t^4/120 + t^5/720`
        let coeffs = [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0];
        let (f, df_dt) = horner_val_deriv(&coeffs, t);
        let val = -u * f;
        let deriv = -du_da * f - u * df_dt * dt_da;
        (val, deriv)
    } else {
        let em1 = t.exp_m1();
        let val = -em1 / a;
        let deriv = (-t.exp() * dt_da * a + em1) / (a * a);
        (val, deriv)
    }
}

/// Exact small-`x` (`0 < x < 0.25`) upper gamma `Q(a, x)` for tiny `a` where `P(a, x)` is near `1`.
/// Computes `Q(a, x) / a` cancellation-free via `1 - x^a / Gamma(a + 1)` + alternating series
/// (reduces directly to `E_1(x)` as `a -> 0+`).
fn gamma_q_small_x_tiny_a(a: f64, x: f64) -> GammaTail {
    let (lg_div_a, _) = lgamma1p_div_a_and_deriv(a);
    let u = x.ln() - lg_div_a;
    let (t0_div_a, _) = neg_expm1_div_a_and_deriv(a, u, 0.0);
    // `-x^a / Gamma(a + 1) * sum_{n>=1} (-x)^n / (n! * (a + n))`
    let pref = (a * u).exp();
    let mut term = 1.0;
    let mut sum = 0.0;
    for n in 1..=200_u32 {
        let fn_ = f64::from(n);
        term *= -x / fn_;
        let contrib = term / (a + fn_);
        sum += contrib;
        if contrib.abs() <= sum.abs() * (0.25 * f64::EPSILON) {
            break;
        }
    }
    let q_div_a = t0_div_a - pref * sum;
    if q_div_a > 0.0 && q_div_a.is_finite() {
        GammaTail::Upper(fmin_nan(a.ln() + q_div_a.ln(), 0.0))
    } else {
        GammaTail::Upper(f64::NAN)
    }
}

/// Exact small-`x` (`0 < x < 0.25`) upper gamma `Q(a, x)` with exact dual-number `(d/da, d/dx)`
/// for tiny `a` where `P(a, x)` is near `1`.
fn gamma_q_small_x_tiny_a_with_grad(a: f64, x: f64) -> GammaTailGrad {
    let (lg_div_a, dlg_div_a) = lgamma1p_div_a_and_deriv(a);
    let u = x.ln() - lg_div_a;
    let du_da = -dlg_div_a;
    let (t0_div_a, dt0_div_a) = neg_expm1_div_a_and_deriv(a, u, du_da);
    let t = a * u;
    let dt_da = u + a * du_da;
    let pref = t.exp();
    let dpref_da = pref * dt_da;

    let mut term = 1.0;
    let mut sum = 0.0;
    let mut dsum_da = 0.0;
    for n in 1..=200_u32 {
        let fn_ = f64::from(n);
        term *= -x / fn_;
        let inv_apn = 1.0 / (a + fn_);
        let contrib = term * inv_apn;
        let dcontrib = -contrib * inv_apn;
        sum += contrib;
        dsum_da += dcontrib;
        if contrib.abs() <= sum.abs() * (0.25 * f64::EPSILON)
            && dcontrib.abs() <= (dsum_da.abs() + 1e-300) * (0.25 * f64::EPSILON)
        {
            break;
        }
    }
    let q_div_a = t0_div_a - pref * sum;
    let dq_div_a = dt0_div_a - (dpref_da * sum + pref * dsum_da);
    if !(q_div_a > 0.0 && q_div_a.is_finite()) {
        return GammaTailGrad::Upper {
            ln_q: f64::NAN,
            d_ln_q_da: f64::NAN,
            d_ln_q_dx: f64::NAN,
        };
    }
    let ln_q_div_a = q_div_a.ln();
    let ln_q = fmin_nan(a.ln() + ln_q_div_a, 0.0);
    let d_ln_q_da = 1.0 / a + dq_div_a / q_div_a;
    // `d/dx ln Q = -x^(a-1) e^-x / (Gamma(a) * Q) = -exp(ln_kernel_div_a - ln(Q/a)) / x`.
    let d_ln_q_dx = -(ln_gamma_kernel_div_a(a, x) - ln_q_div_a).exp() / x;
    GammaTailGrad::Upper {
        ln_q,
        d_ln_q_da,
        d_ln_q_dx,
    }
}

/// Lentz continued fraction for upper incomplete gamma `ln Q(a, x)` (`x > 0, a > 0`).
fn gamma_cf_upper(a: f64, x: f64) -> GammaTail {
    let ln_kernel = ln_gamma_kernel(a, x);
    let mut b = x + 1.0 - a;
    let mut inv_c = 0.0;
    let mut d = 1.0 / lentz_nonzero(b);
    let mut h = d;
    let mut converged = false;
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
            converged = true;
            break;
        }
    }
    if !converged {
        return GammaTail::Upper(f64::NAN);
    }
    GammaTail::Upper(fmin_nan(ln_kernel + h.ln(), 0.0))
}

/// Lentz continued fraction for upper incomplete gamma `ln Q(a, x)` with exact dual-number
/// `(d/da, d/dx)` derivatives.
fn gamma_cf_upper_with_grad(a: f64, x: f64) -> GammaTailGrad {
    let ln_kernel = ln_gamma_kernel(a, x);
    let d_ln_k_da = ln_x_minus_digamma(a, x);
    let mut b = x + 1.0 - a;
    let mut inv_c = 0.0;
    let mut d_inv_c = 0.0;
    let mut d = 1.0 / lentz_nonzero(b);
    let mut dd = d * d;
    let mut h = d;
    let mut d_ln_h = d;
    let mut converged = false;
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
            converged = true;
            break;
        }
    }
    if !converged {
        return GammaTailGrad::Upper {
            ln_q: f64::NAN,
            d_ln_q_da: f64::NAN,
            d_ln_q_dx: f64::NAN,
        };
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

/// Temme uniform asymptotic (`a >= 200, 0.7a <= x <= 1.4a`), series (`x < a + 1`), or Lentz CF
/// (`x >= a + 1`), switching to direct upper tail when `ln_p > -0.1` (tiny `a`) to prevent
/// `ln1mexp(0.0) = -inf` cancellation. Never returns an unconverged partial sum.
fn gamma_tail(a: f64, x: f64) -> GammaTail {
    if a >= 200.0 && x >= 0.7 * a && x <= 1.4 * a {
        return gamma_temme_tail(a, x);
    }
    if x < a + 1.0 {
        let ln_k_div_a = ln_gamma_kernel_div_a(a, x);
        let mut denominator = a;
        let mut term = 1.0;
        let mut sum = 1.0;
        let mut converged = false;
        for _ in 0..MAX_TERMS {
            denominator += 1.0;
            term *= x / denominator;
            sum += term;
            if term < sum * (0.25 * f64::EPSILON) {
                converged = true;
                break;
            }
        }
        if !converged {
            return GammaTail::Lower(f64::NAN);
        }
        let ln_p = fmin_nan(ln_k_div_a + sum.ln(), 0.0);
        if ln_p > -0.1 {
            // Tiny-`a` regime where `P(a, x) > 0.905`: evaluate small tail `Q(a, x)` directly
            // without `ln1mexp` cancellation.
            return if x >= 0.25 {
                gamma_cf_upper(a, x)
            } else {
                gamma_q_small_x_tiny_a(a, x)
            };
        }
        return GammaTail::Lower(ln_p);
    }
    gamma_cf_upper(a, x)
}

/// Temme (`a >= 200, 0.7a <= x <= 1.4a`), series (`x < a + 1`), or Lentz CF (`x >= a + 1`)
/// with exact log-space `(d/da, d/dx)` derivatives and tiny-`a` upper-tail switching.
fn gamma_tail_with_grad(a: f64, x: f64) -> GammaTailGrad {
    if a >= 200.0 && x >= 0.7 * a && x <= 1.4 * a {
        return gamma_temme_tail_with_grad(a, x);
    }
    if x < a + 1.0 {
        let ln_k_div_a = ln_gamma_kernel_div_a(a, x);
        let d_ln_k_da = ln_x_minus_digamma_plus1(a, x);
        let mut denom = a;
        let mut term = 1.0;
        let mut dterm = 0.0;
        let mut sum = 1.0;
        let mut dsum = 0.0;
        let mut converged = false;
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
                converged = true;
                break;
            }
        }
        if !converged {
            return GammaTailGrad::Lower {
                ln_p: f64::NAN,
                d_ln_p_da: f64::NAN,
                d_ln_p_dx: f64::NAN,
            };
        }
        let ln_p = fmin_nan(ln_k_div_a + sum.ln(), 0.0);
        if ln_p > -0.1 {
            return if x >= 0.25 {
                gamma_cf_upper_with_grad(a, x)
            } else {
                gamma_q_small_x_tiny_a_with_grad(a, x)
            };
        }
        let d_ln_p_da = d_ln_k_da + dsum / sum;
        let d_ln_p_dx = a / (x * sum);
        return GammaTailGrad::Lower {
            ln_p,
            d_ln_p_da,
            d_ln_p_dx,
        };
    }
    gamma_cf_upper_with_grad(a, x)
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

/// Exact complement-aware equivalent of `x < (a + 1) / (a + b + 2)`:
/// `(b + 1) * x < (a + 1) * y`, scaled by `max(a, b) + 1` to avoid both `a + b` cancellation
/// (when `a >> b` and `x ≈ 1`) and overflow near `f64::MAX`.
#[inline]
fn beta_lower_branch(a: f64, b: f64, x: f64, y: f64) -> bool {
    let scale = a.max(b) + 1.0;
    ((b + 1.0) / scale) * x < ((a + 1.0) / scale) * y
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
    let (log_x, log_y) = if x <= y {
        (x.ln(), (-x).ln_1p())
    } else {
        ((-y).ln_1p(), y.ln())
    };
    if beta_lower_branch(a, b, x, y) {
        let ln_i = neg_ln_a_beta(a, b) + a * log_x + b * log_y + beta_fraction(a, b, x, y).ln();
        fmin_nan(ln_i.exp(), 1.0)
    } else {
        let ln_c = neg_ln_a_beta(b, a) + a * log_x + b * log_y + beta_fraction(b, a, y, x).ln();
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

/// Exact `O((a^4 + (a^2 + 1) t0^2) / b^2)` Gamma-limit asymptotic for `ln I_{1-x}(b, a)` via the
/// exact change of variables `u = 1 - exp(-t / b)` (`t0 = -b * ln(1 - x)`):
///   `I_{1-x}(b, a) = Q(a, t0) * (1 + r) + O((a^4 + (a^2 + 1) t0^2) / b^2)`,
/// where `r = ((1 - a) / (2 b)) * h0` and `h0 = t0^a e^{-t0} / (Gamma(a) Q(a, t0)) = -t0 * d/dt0 ln Q(a, t0)`.
/// Valid for arbitrary `a > 0` and `t0` whenever `b >= 1e8`, `a^2 <= 1e-7 * b`, and `(a + 1) * x <= 1e-7`.
fn log_inc_beta_comp_large_b_gamma(a: f64, b: f64, x: f64) -> f64 {
    let neg_ln_1mx = -(-x).ln_1p();
    let t0 = b * neg_ln_1mx;
    if !(t0 > 0.0 && t0.is_finite()) {
        return f64::NAN;
    }
    let (ln_q, _d_ln_q_da, d_ln_q_dt0) = log_gamma_q_and_grad(a, t0);
    if !ln_q.is_finite() {
        return ln_q;
    }
    let h0 = (-t0 * d_ln_q_dt0).max(0.0);
    let r = ((1.0 - a) / (2.0 * b)) * h0;
    let corr = if r.is_finite() && r > -0.5 {
        r.ln_1p()
    } else {
        0.0
    };
    fmin_nan(ln_q + corr, 0.0)
}

/// Exact `O((a^4 + (a^2 + 1) t0^2) / b^2)` Gamma-limit asymptotic `(ln I_{1-x}(b, a), d/da, d/db, inv_h)`
/// via `t0 = -b * ln(1 - x)`, computing `inv_h = -x * d/dt0 ln c` directly to avoid large-`z` cancellation.
fn log_inc_beta_comp_large_b_gamma_with_grad(a: f64, b: f64, x: f64) -> (f64, f64, f64, f64) {
    let neg_ln_1mx = -(-x).ln_1p();
    let t0 = b * neg_ln_1mx;
    if !(t0 > 0.0 && t0.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let (ln_q, d_ln_q_da, d_ln_q_dt0) = log_gamma_q_and_grad(a, t0);
    if !ln_q.is_finite() {
        return (ln_q, f64::NAN, f64::NAN, f64::NAN);
    }
    let h0 = (-t0 * d_ln_q_dt0).max(0.0);
    let r = ((1.0 - a) / (2.0 * b)) * h0;
    let mut ln_c = ln_q;
    let mut d_ln_c_da = d_ln_q_da;
    let mut d_ln_c_dt0 = d_ln_q_dt0;
    let mut dr_db_explicit = 0.0;
    if r.is_finite() && r > -0.5 {
        ln_c = fmin_nan(ln_q + r.ln_1p(), 0.0);
        let inv_1pr = 1.0 / (1.0 + r);
        let dr_da = ((-h0) + (1.0 - a) * h0 * (t0.ln() - digamma(a) - d_ln_q_da)) / (2.0 * b);
        let dr_dt0 = if t0 > 1e6 * (a + 1.0) {
            // Asymptotically `a - t0 + h0 = 1 + O(1/t0)` and `h0 / t0 = 1 + O(1/t0)`.
            (1.0 - a) / (2.0 * b)
        } else {
            ((1.0 - a) * h0 * (a - t0 + h0)) / (2.0 * b * t0)
        };
        if dr_da.is_finite() {
            d_ln_c_da += dr_da * inv_1pr;
        }
        if dr_dt0.is_finite() {
            d_ln_c_dt0 += dr_dt0 * inv_1pr;
        }
        dr_db_explicit = (-r / b) * inv_1pr;
    }
    let d_ln_c_db = d_ln_c_dt0 * neg_ln_1mx + dr_db_explicit;
    // Exact zero-cancellation `inv_h` satisfying `-b * inv_h / (x * y) = d/dx ln c = (b / y) * d_ln_c_dt0`.
    let inv_h = -x * d_ln_c_dt0;
    (fmin_nan(ln_c, 0.0), d_ln_c_da, d_ln_c_db, inv_h)
}

/// Exact cancellation-free `ln I_y(b, a)` when `x < s = min((a+1)/(a+b+2), 0.5)` and
/// `I_x(a, b) > 0.905` (tiny `a`), splitting at `s`:
/// `I_y(b, a) = I_{1-s}(b, a) + int_x^s u^{a-1}(1-u)^{b-1} du / B(a, b)`.
/// Because `1 - s >= (b + 1) / (a + b + 2)`, `beta_fraction(b, a, 1 - s)` converges rapidly, and
/// because `b * s <= 1`, the binomial series for `(1 - u)^{b - 1}` on `[x, s]` has no cancellation.
fn log_inc_beta_comp_split(a: f64, b: f64, x: f64, log_x: f64, s: f64) -> f64 {
    let ln_s = s.ln();
    let ln_1ms = (-s).ln_1p();
    let neg_ln_ab = neg_ln_a_beta(a, b);
    // `I_{1-s}(b, a) / a = exp(neg_ln_ab - ln(b) + a ln(s) + b ln(1 - s)) * H(b, a, 1 - s)`.
    let h_s = beta_fraction(b, a, 1.0 - s, s);
    let ln_i_s_div_a = neg_ln_ab - b.ln() + a * ln_s + b * ln_1ms + h_s.ln();
    let i_s_div_a = ln_i_s_div_a.exp();
    // `int_x^s u^{a-1} (1 - u)^{b-1} du`:
    //   n = 0 term: `(s^a - x^a) / a = s^a * (-expm1(a * (log_x - ln_s))) / a`
    let s_a = (a * ln_s).exp();
    let x_a = (a * log_x).exp();
    let (g0, _) = neg_expm1_div_a_and_deriv(a, log_x - ln_s, 0.0);
    let mut integral = s_a * g0;
    //   n >= 1 terms: `w_n * (s^(a+n) - x^(a+n)) / (a + n)`, `w_n = prod_{j=1}^n (j - b) / j`.
    //   Combine `w_n` with `s^n` / `x^n` at each step (`t_s = w_n * s^(a+n)`, `t_x = w_n * x^(a+n)`)
    //   because `b * s <= 1` keeps `((n - b) * s) / n` bounded even when `b = 1e30, s = 1e-30`
    //   (preventing `w_n` overflow × `pow_s` underflow -> `inf * 0 = NaN`).
    let mut t_s = s_a;
    let mut t_x = x_a;
    let mut converged = false;
    for n in 1..=500_u32 {
        let fn_ = f64::from(n);
        t_s *= ((fn_ - b) * s) / fn_;
        t_x *= ((fn_ - b) * x) / fn_;
        let term = (t_s - t_x) / (a + fn_);
        integral += term;
        if term.abs() <= integral.abs() * (0.25 * f64::EPSILON) {
            converged = true;
            break;
        }
    }
    if !converged {
        return f64::NAN;
    }
    let iy_div_a = i_s_div_a + neg_ln_ab.exp() * integral;
    if iy_div_a > 0.0 && iy_div_a.is_finite() {
        fmin_nan(a.ln() + iy_div_a.ln(), 0.0)
    } else {
        f64::NAN
    }
}

/// Exact cancellation-free `(ln I_y(b, a), d/da, d/db, inv_h)` when `x < s = min((a+1)/(a+b+2), 0.5)`
/// and `I_x(a, b) > 0.905`. By Leibniz's rule, `d/ds [I_{1-s}(b,a) + int_x^s ... / B(a,b)] == 0`,
/// so `s` is held fixed when differentiating with respect to `(a, b)`.
fn log_inc_beta_comp_split_with_grad(
    a: f64,
    b: f64,
    x: f64,
    log_x: f64,
    log_y: f64,
    s: f64,
) -> (f64, f64, f64, f64) {
    let ln_s = s.ln();
    let ln_1ms = (-s).ln_1p();
    let neg_ln_ab = neg_ln_a_beta(a, b);
    let d_neg_ln_ab_da = digamma_sum_minus_plus1(a, b);
    let d_neg_ln_ab_db = digamma_sum_minus(b, a);

    // Part 1: `p1 = I_{1-s}(b, a) / a` with exact `(da, db)` via `beta_fraction_and_grad(b, a, 1-s)`.
    let (h_s, dh_db, dh_da) = beta_fraction_and_grad(b, a, 1.0 - s, s);
    let ln_p1 = neg_ln_ab - b.ln() + a * ln_s + b * ln_1ms + h_s.ln();
    let p1 = ln_p1.exp();
    let dp1_da = p1 * (d_neg_ln_ab_da + ln_s + dh_da);
    let dp1_db = p1 * (d_neg_ln_ab_db - 1.0 / b + ln_1ms + dh_db);

    // Part 2: `p2 = exp(neg_ln_ab) * integral(a, b, x)`.
    let s_a = (a * ln_s).exp();
    let x_a = (a * log_x).exp();
    let (g0, dg0_da) = neg_expm1_div_a_and_deriv(a, log_x - ln_s, 0.0);
    let mut integral = s_a * g0;
    let mut dint_da = s_a * (ln_s * g0 + dg0_da);
    let mut dint_db = 0.0;

    // Combine `w_n` with `s^n` and `x^n` (`t_s = w_n * s^(a+n)`, `t_x = w_n * x^(a+n)`)
    // and propagate `dt_s_db = dw_n_db * s^(a+n)`, `dt_x_db = dw_n_db * x^(a+n)` so factors
    // `((n - b) * s) / n` remain O(1) even for extreme `b = 1e30, s = 1e-30`.
    let mut t_s = s_a;
    let mut t_x = x_a;
    let mut dt_s_db = 0.0;
    let mut dt_x_db = 0.0;
    let mut converged = false;
    for n in 1..=500_u32 {
        let fn_ = f64::from(n);
        let fs = ((fn_ - b) * s) / fn_;
        let fx = ((fn_ - b) * x) / fn_;
        let dfs_db = -s / fn_;
        let dfx_db = -x / fn_;
        dt_s_db = dt_s_db * fs + t_s * dfs_db;
        dt_x_db = dt_x_db * fx + t_x * dfx_db;
        t_s *= fs;
        t_x *= fx;
        let inv_apn = 1.0 / (a + fn_);
        let term = (t_s - t_x) * inv_apn;
        let dterm_da = ((t_s * ln_s - t_x * log_x) - term) * inv_apn;
        let dterm_db = (dt_s_db - dt_x_db) * inv_apn;
        integral += term;
        dint_da += dterm_da;
        dint_db += dterm_db;
        if term.abs() <= integral.abs() * (0.25 * f64::EPSILON)
            && dterm_da.abs() <= (dint_da.abs() + 1e-300) * (0.25 * f64::EPSILON)
            && dterm_db.abs() <= (dint_db.abs() + 1e-300) * (0.25 * f64::EPSILON)
        {
            converged = true;
            break;
        }
    }
    if !converged {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let scale = neg_ln_ab.exp();
    let p2 = scale * integral;
    let dp2_da = scale * (d_neg_ln_ab_da * integral + dint_da);
    let dp2_db = scale * (d_neg_ln_ab_db * integral + dint_db);

    let iy_div_a = p1 + p2;
    if !(iy_div_a > 0.0 && iy_div_a.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let ln_iy_div_a = iy_div_a.ln();
    let ln_c = fmin_nan(a.ln() + ln_iy_div_a, 0.0);
    let d_ln_c_da = 1.0 / a + (dp1_da + dp2_da) / iy_div_a;
    let d_ln_c_db = (dp1_db + dp2_db) / iy_div_a;
    // Exact `inv_h` matching `-b * inv_h / (x * y) = d/dx ln I_y(b, a)`:
    //   `inv_h = (1 / b) * exp(neg_ln_ab + a * log_x + b * log_y - ln(I_y / a))`.
    let inv_h = (neg_ln_ab + a * log_x + b * log_y - ln_iy_div_a).exp() / b;
    (ln_c, d_ln_c_da, d_ln_c_db, inv_h)
}

/// Predicate for the exact `O((a^4 + (a^2 + 1) t0^2) / b^2)` Gamma-limit regime where `1 - x`
/// loses precision in `beta_fraction(b, a, 1 - x)` (covers arbitrary `a > 0`, both `x < s` and
/// `x >= s`, and arbitrarily large `t0 = -b * ln(1 - x)`).
#[inline]
fn use_large_b_gamma_beta_limit(a: f64, b: f64, x: f64) -> bool {
    b >= 1e8
        && a > 0.0
        && a * a <= 1e-7 * b
        && x > 0.0
        && (a + 1.0) * x <= 1e-7
        && (b * x).is_finite()
}

fn log_inc_beta_tail(a: f64, b: f64, x: f64, y: f64, log_x: f64, log_y: f64) -> BetaTail {
    // Dispatch the exact `u = 1 - exp(-t/b)` Gamma-limit asymptotic BEFORE the `x < s` branch so
    // large-`b` small-`x` points (both below and above `s`, including `a > 1` and huge `b*x`)
    // never lose `x` in `y = 1 - x` inside `beta_fraction(b, a, y)`.
    if use_large_b_gamma_beta_limit(a, b, x) {
        let ln_c = log_inc_beta_comp_large_b_gamma(a, b, x);
        if ln_c < -0.05 || !ln_c.is_finite() {
            return BetaTail::Comp(ln_c);
        }
    }
    if use_large_b_gamma_beta_limit(b, a, y) {
        let ln_i = log_inc_beta_comp_large_b_gamma(b, a, y);
        if ln_i < -0.05 || !ln_i.is_finite() {
            return BetaTail::Direct(ln_i);
        }
    }
    if beta_lower_branch(a, b, x, y) {
        let h = beta_fraction(a, b, x, y);
        let ln_i = fmin_nan(neg_ln_a_beta(a, b) + a * log_x + b * log_y + h.ln(), 0.0);
        if ln_i > -0.1 {
            // Tiny-`a` regime where `I_x(a, b) > 0.905`: evaluate the small tail `I_y(b, a)`
            // directly to avoid `ln1mexp(0.0) = -inf` cancellation.
            let s = ((a + 1.0) / (a + b + 2.0)).min(0.5);
            let ln_c = if x >= s {
                fmin_nan(
                    neg_ln_a_beta(b, a) + a * log_x + b * log_y + beta_fraction(b, a, y, x).ln(),
                    0.0,
                )
            } else {
                log_inc_beta_comp_split(a, b, x, log_x, s)
            };
            return BetaTail::Comp(ln_c);
        }
        BetaTail::Direct(ln_i)
    } else {
        let h = beta_fraction(b, a, y, x);
        let ln_c = fmin_nan(neg_ln_a_beta(b, a) + a * log_x + b * log_y + h.ln(), 0.0);
        if ln_c > -0.1 {
            let s = ((b + 1.0) / (a + b + 2.0)).min(0.5);
            let ln_i = if y >= s {
                fmin_nan(
                    neg_ln_a_beta(a, b) + a * log_x + b * log_y + beta_fraction(a, b, x, y).ln(),
                    0.0,
                )
            } else {
                log_inc_beta_comp_split(b, a, y, log_y, s)
            };
            return BetaTail::Direct(ln_i);
        }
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
/// `x` / ratio / Student-t derivatives. Switches to direct small-tail evaluation when the
/// primary log-probability exceeds `-0.1` (tiny shape) to avoid `ln1mexp(0.0)` cancellation.
fn log_inc_beta_tail_with_grad(
    a: f64,
    b: f64,
    x: f64,
    y: f64,
    log_x: f64,
    log_y: f64,
) -> BetaTailGrad {
    if use_large_b_gamma_beta_limit(a, b, x) {
        let (ln_c, d_ln_c_da, d_ln_c_db, inv_h) =
            log_inc_beta_comp_large_b_gamma_with_grad(a, b, x);
        if ln_c < -0.05 || !ln_c.is_finite() {
            return BetaTailGrad::Comp {
                ln_c,
                d_ln_c_da,
                d_ln_c_db,
                inv_h,
            };
        }
    }
    if use_large_b_gamma_beta_limit(b, a, y) {
        let (ln_i, d_ln_i_db, d_ln_i_da, inv_h) =
            log_inc_beta_comp_large_b_gamma_with_grad(b, a, y);
        if ln_i < -0.05 || !ln_i.is_finite() {
            return BetaTailGrad::Direct {
                ln_i,
                d_ln_i_da,
                d_ln_i_db,
                inv_h,
            };
        }
    }
    if beta_lower_branch(a, b, x, y) {
        let (h, d_ln_h_da, d_ln_h_db) = beta_fraction_and_grad(a, b, x, y);
        let ln_i = fmin_nan(neg_ln_a_beta(a, b) + a * log_x + b * log_y + h.ln(), 0.0);
        if ln_i > -0.1 {
            let s = ((a + 1.0) / (a + b + 2.0)).min(0.5);
            if x >= s {
                let (hc, d_ln_hc_db, d_ln_hc_da) = beta_fraction_and_grad(b, a, y, x);
                let ln_c = fmin_nan(neg_ln_a_beta(b, a) + a * log_x + b * log_y + hc.ln(), 0.0);
                let d_ln_c_db = digamma_sum_minus_plus1(b, a) + log_y + d_ln_hc_db;
                let d_ln_c_da = digamma_sum_minus(a, b) + log_x + d_ln_hc_da;
                return BetaTailGrad::Comp {
                    ln_c,
                    d_ln_c_da,
                    d_ln_c_db,
                    inv_h: 1.0 / hc,
                };
            }
            let (ln_c, d_ln_c_da, d_ln_c_db, inv_h) =
                log_inc_beta_comp_split_with_grad(a, b, x, log_x, log_y, s);
            return BetaTailGrad::Comp {
                ln_c,
                d_ln_c_da,
                d_ln_c_db,
                inv_h,
            };
        }
        let d_ln_i_da = digamma_sum_minus_plus1(a, b) + log_x + d_ln_h_da;
        let d_ln_i_db = digamma_sum_minus(b, a) + log_y + d_ln_h_db;
        BetaTailGrad::Direct {
            ln_i,
            d_ln_i_da,
            d_ln_i_db,
            inv_h: 1.0 / h,
        }
    } else {
        let (h, d_ln_h_db, d_ln_h_da) = beta_fraction_and_grad(b, a, y, x);
        let ln_c = fmin_nan(neg_ln_a_beta(b, a) + a * log_x + b * log_y + h.ln(), 0.0);
        if ln_c > -0.1 {
            let s = ((b + 1.0) / (a + b + 2.0)).min(0.5);
            if y >= s {
                let (hd, d_ln_hd_da, d_ln_hd_db) = beta_fraction_and_grad(a, b, x, y);
                let ln_i = fmin_nan(neg_ln_a_beta(a, b) + a * log_x + b * log_y + hd.ln(), 0.0);
                let d_ln_i_da = digamma_sum_minus_plus1(a, b) + log_x + d_ln_hd_da;
                let d_ln_i_db = digamma_sum_minus(b, a) + log_y + d_ln_hd_db;
                return BetaTailGrad::Direct {
                    ln_i,
                    d_ln_i_da,
                    d_ln_i_db,
                    inv_h: 1.0 / hd,
                };
            }
            let (ln_i, d_ln_i_db, d_ln_i_da, inv_h) =
                log_inc_beta_comp_split_with_grad(b, a, y, log_y, log_x, s);
            return BetaTailGrad::Direct {
                ln_i,
                d_ln_i_da,
                d_ln_i_db,
                inv_h,
            };
        }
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
        let ln_ibeta = if beta_lower_branch(a, b, px, py) {
            fmin_nan(
                ln_beta_inv + a * log_x + b * log_y + (beta_fraction(a, b, px, py) / a).ln(),
                0.0,
            )
        } else {
            let ln_comp = fmin_nan(
                ln_beta_inv + a * log_x + b * log_y + (beta_fraction(b, a, py, px) / b).ln(),
                0.0,
            );
            ln1mexp(ln_comp)
        };
        -LN_2 + ln_ibeta
    } else {
        let ibeta = if beta_lower_branch(a, b, px, py) {
            let ln_kernel = ln_beta_inv + a * log_x + b * log_y;
            (ln_kernel + (beta_fraction(a, b, px, py) / a).ln())
                .exp()
                .min(1.0)
        } else {
            let ln_comp =
                ln_beta_inv + a * log_x + b * log_y + (beta_fraction(b, a, py, px) / b).ln();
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
            // Exact cancellation-free inverse Mills ratio `-phi(w) / Phi(-w)`:
            // for `w >= 0`, `Phi(-w) = 0.5 * exp(-w^2/2) * erfcx(w / sqrt(2))` cancels `exp(-w^2/2)`
            // identically so extreme tails (`w = 1e10`) stay exact (`~ -w`) instead of collapsing to `-1`.
            let d_lccdf_dsmag = if s_mag >= 0.0 {
                -(2.0 / PI).sqrt() / erfcx_nonneg(s_mag * FRAC_1_SQRT_2)
            } else {
                -(-0.5 * s_mag * s_mag - HALF_LN_2PI - lccdf).exp()
            };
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

/// Exact even contraction of the incomplete beta continued fraction (DLMF 8.17.22 → 8.17.23 /
/// DiDonato–Morris TOMS 708 `BFRAC` form), taking both `x` and its exact complement `y = 1 - x`
/// so `lambda = a * y - b * x` and `1 + d_{2n+1}` never suffer `1 - x` cancellation when `x ≈ 1`.
/// Returns `NaN` if the iteration cap is exhausted before convergence.
fn beta_fraction(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let lam = a * y - b * x;
    let b0 = (1.0 + lam) / (a + 1.0);
    let mut f = lentz_nonzero(b0);
    let mut c = f;
    let mut d = 0.0;
    let mut converged = false;
    for m in 1..MAX_TERMS {
        let fn_ = f64::from(m);
        let k = a + 2.0 * fn_;
        let inv_k = 1.0 / k;
        let inv_kp1 = 1.0 / (k + 1.0);
        // Overflow-safe ratio form of `a_m = -d_{2m-1} * d_{2m}` (valid up to `1e300`):
        // distribute `x` onto each `b`-sized factor rather than squaring `x` so `b^2 * x^2`
        // never forms `inf * 0 = NaN` for `b >= 1e155`.
        let am = if m == 1 {
            let ap1 = a + 1.0;
            (((a + b) / ap1) * x) * (((b - 1.0) / (a + 2.0)) * x) / ap1
        } else {
            let km1 = k - 1.0;
            ((a + fn_ - 1.0) / (k - 2.0))
                * (((a + b + fn_ - 1.0) / km1) * x)
                * (fn_ / km1)
                * ((b - fn_) * inv_k * x)
        };
        // Cancellation-free `1 + d_{2m+1}` using exact `y = 1 - x` and `lam = a * y - b * x`.
        let one_plus_d2mp1 = ((a * inv_k) * (2.0 * fn_ + 1.0)
            + (fn_ * inv_k) * (3.0 * fn_ + 2.0)
            + fn_ * ((a + fn_) * inv_k) * y
            + ((a + fn_) * inv_k) * lam)
            * inv_kp1;
        let d2m = ((fn_ * inv_k) * ((b - fn_) / (k - 1.0))) * x;
        let bm = one_plus_d2mp1 + d2m;

        d = 1.0 / lentz_nonzero(bm + am * d);
        c = lentz_nonzero(bm + am / c);
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= 2.0 * f64::EPSILON {
            converged = true;
            break;
        }
    }
    if converged { 1.0 / f } else { f64::NAN }
}

/// Minimal 2-parameter forward-mode dual number `(v, dv/da, dv/db)` for exact differentiation
/// of the even-contracted incomplete beta continued fraction.
#[derive(Clone, Copy)]
struct BetaDual {
    v: f64,
    da: f64,
    db: f64,
}

impl BetaDual {
    #[inline]
    const fn c(v: f64) -> Self {
        Self {
            v,
            da: 0.0,
            db: 0.0,
        }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            da: self.da + o.da,
            db: self.db + o.db,
        }
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            da: self.da - o.da,
            db: self.db - o.db,
        }
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            da: self.da * o.v + self.v * o.da,
            db: self.db * o.v + self.v * o.db,
        }
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            da: self.da * s,
            db: self.db * s,
        }
    }
    #[inline]
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.v;
        let q = self.v * inv;
        Self {
            v: q,
            da: (self.da - q * o.da) * inv,
            db: (self.db - q * o.db) * inv,
        }
    }
    #[inline]
    fn recip(self) -> Self {
        let inv = 1.0 / self.v;
        let neg_inv2 = -inv * inv;
        Self {
            v: inv,
            da: self.da * neg_inv2,
            db: self.db * neg_inv2,
        }
    }
    #[inline]
    fn lentz_nonzero(self) -> Self {
        if self.v.abs() < 1e-300 {
            Self::c(1e-300)
        } else {
            self
        }
    }
}

/// Exact even-contracted continued fraction `H(a, b, x, y)` together with exact log-derivatives
/// `(H, d ln H / da, d ln H / db)` by forward-mode dual differentiation, using exact `y = 1 - x`
/// and `lambda = a * y - b * x` so neither value nor gradients suffer `1 - x` cancellation.
/// Returns `(NaN, NaN, NaN)` if the iteration cap is exhausted before convergence.
fn beta_fraction_and_grad(a: f64, b: f64, x: f64, y: f64) -> (f64, f64, f64) {
    let ad = BetaDual {
        v: a,
        da: 1.0,
        db: 0.0,
    };
    let bd = BetaDual {
        v: b,
        da: 0.0,
        db: 1.0,
    };
    let lam = ad.scale(y).sub(bd.scale(x));
    let ap1 = ad.add(BetaDual::c(1.0));
    let b0 = BetaDual::c(1.0).add(lam).div(ap1).lentz_nonzero();
    let mut f = b0.v;
    let mut d_ln_f_a = b0.da / b0.v;
    let mut d_ln_f_b = b0.db / b0.v;
    let mut c = b0;
    let mut d = BetaDual::c(0.0);
    let apb = ad.add(bd);
    let mut converged = false;

    for m in 1..MAX_TERMS {
        let fn_ = f64::from(m);
        let fd = BetaDual::c(fn_);
        let k = ad.add(BetaDual::c(2.0 * fn_));
        let inv_k = k.recip();
        let inv_kp1 = k.add(BetaDual::c(1.0)).recip();
        let b_minus_m = bd.sub(fd);
        // Distribute `x` onto each `b`-sized factor so `b >= 1e155` never forms `inf * 0 = NaN`.
        let am = if m == 1 {
            apb.div(ap1)
                .scale(x)
                .mul(b_minus_m.div(ad.add(BetaDual::c(2.0))).scale(x))
                .div(ap1)
        } else {
            let km1 = k.sub(BetaDual::c(1.0));
            ad.add(BetaDual::c(fn_ - 1.0))
                .div(k.sub(BetaDual::c(2.0)))
                .mul(apb.add(BetaDual::c(fn_ - 1.0)).div(km1).scale(x))
                .mul(fd.div(km1))
                .mul(b_minus_m.mul(inv_k).scale(x))
        };
        let a_plus_m_over_k = ad.add(fd).mul(inv_k);
        let one_plus_d2mp1 = ad
            .mul(inv_k)
            .scale(2.0 * fn_ + 1.0)
            .add(inv_k.scale(fn_ * (3.0 * fn_ + 2.0)))
            .add(a_plus_m_over_k.scale(fn_ * y))
            .add(a_plus_m_over_k.mul(lam))
            .mul(inv_kp1);
        let d2m = inv_k
            .scale(fn_)
            .mul(b_minus_m.div(k.sub(BetaDual::c(1.0))))
            .scale(x);
        let bm = one_plus_d2mp1.add(d2m);

        d = bm.add(am.mul(d)).lentz_nonzero().recip();
        c = bm.add(am.div(c)).lentz_nonzero();
        let delta = c.v * d.v;
        let last_da = c.da / c.v + d.da / d.v;
        let last_db = c.db / c.v + d.db / d.v;
        f *= delta;
        d_ln_f_a += last_da;
        d_ln_f_b += last_db;

        if (delta - 1.0).abs() <= 2.0 * f64::EPSILON
            && last_da.abs() <= 2.0 * f64::EPSILON * (1.0 + d_ln_f_a.abs())
            && last_db.abs() <= 2.0 * f64::EPSILON * (1.0 + d_ln_f_b.abs())
        {
            converged = true;
            break;
        }
    }
    if converged {
        (1.0 / f, -d_ln_f_a, -d_ln_f_b)
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    }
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn large_a_gamma_temme_accuracy_grad_and_boundary_continuity() {
        // Exact Temme asymptotic at a = x = 1e12:
        // P(a, a) = 1/2 + 1 / (3 * sqrt(2 * pi * a)) + O(a^{-3/2}) = 0.5000001329807602.
        let a_huge = 1e12_f64;
        let expected_p = 0.5 + 1.0 / (3.0 * (2.0 * PI * a_huge).sqrt());
        let expected_q = 0.5 - 1.0 / (3.0 * (2.0 * PI * a_huge).sqrt());
        let (p_h, dp_da, dp_dx) = gamma_p_and_grad(a_huge, a_huge);
        let (q_h, dq_da, dq_dx) = gamma_q_and_grad(a_huge, a_huge);
        assert!(
            (p_h - expected_p).abs() < 1e-12,
            "P(1e12, 1e12): got {p_h:.16}, expected {expected_p:.16}"
        );
        assert!(
            (q_h - expected_q).abs() < 1e-12,
            "Q(1e12, 1e12): got {q_h:.16}, expected {expected_q:.16}"
        );
        assert!((p_h + q_h - 1.0).abs() < 1e-15);
        // Exact analytical derivatives at a = x = 1e12:
        // dP/dx = +1 / sqrt(2 * pi * a), dP/da = -1 / sqrt(2 * pi * a) + O(1 / a).
        let inv_sqrt_2pia = 1.0 / (2.0 * PI * a_huge).sqrt();
        assert!(
            (dp_dx - inv_sqrt_2pia).abs() < 1e-10 * inv_sqrt_2pia,
            "dP/dx(1e12, 1e12): got {dp_dx:.12e} vs {inv_sqrt_2pia:.12e}"
        );
        assert!(
            (dp_da + inv_sqrt_2pia).abs() < 1e-5 * inv_sqrt_2pia,
            "dP/da(1e12, 1e12): got {dp_da:.12e} vs -{inv_sqrt_2pia:.12e}"
        );
        assert!((dq_da + dp_da).abs() < 1e-15);
        assert!((dq_dx + dp_dx).abs() < 1e-15);

        // 4th-order central finite-difference check at (1e12, 1e12) with step 3e3 (3e-3 * std).
        let fd_std = |f: &dyn Fn(f64) -> f64, center: f64, h: f64| {
            (8.0 * (f(center + h) - f(center - h)) - (f(center + 2.0 * h) - f(center - 2.0 * h)))
                / (12.0 * h)
        };
        let h_huge = 3e3_f64;
        let fd_p_da = fd_std(&|aa| gamma_p(aa, a_huge), a_huge, h_huge);
        let fd_p_dx = fd_std(&|xx| gamma_p(a_huge, xx), a_huge, h_huge);
        assert!(
            (dp_da - fd_p_da).abs() < 1e-10 * fd_p_da.abs(),
            "dP/da FD at 1e12: got {dp_da:.12e} vs fd {fd_p_da:.12e}"
        );
        assert!(
            (dp_dx - fd_p_dx).abs() < 1e-10 * fd_p_dx.abs(),
            "dP/dx FD at 1e12: got {dp_dx:.12e} vs fd {fd_p_dx:.12e}"
        );

        // (a = 1e6, x = 1e6 ± 1e3) and deep-tail Temme (a = 1e6, x = 0.85e6 and 1.15e6).
        for &(a, x) in &[
            (1e6_f64, 1e6 - 1e3),
            (1e6, 1e6),
            (1e6, 1e6 + 1e3),
            (1e6, 0.85e6),
            (1e6, 1.15e6),
            (1e12, 1e12 - 2e6),
            (1e12, 1e12 + 2e6),
        ] {
            let h = 1e-2 * a.sqrt();
            let (lp, dlp_da, dlp_dx) = log_gamma_p_and_grad(a, x);
            let (lq, dlq_da, dlq_dx) = log_gamma_q_and_grad(a, x);
            assert!(lp.is_finite() && lq.is_finite());
            assert!((lp - log_gamma_p(a, x)).abs() <= 1e-13 * (1.0 + lp.abs()));
            assert!((lq - log_gamma_q(a, x)).abs() <= 1e-13 * (1.0 + lq.abs()));
            let fd_lp_da = fd_std(&|aa| log_gamma_p(aa, x), a, h);
            let fd_lp_dx = fd_std(&|xx| log_gamma_p(a, xx), x, h);
            let fd_lq_da = fd_std(&|aa| log_gamma_q(aa, x), a, h);
            let fd_lq_dx = fd_std(&|xx| log_gamma_q(a, xx), x, h);
            assert!(
                (dlp_da - fd_lp_da).abs() <= 1e-8 * (1.0 + fd_lp_da.abs()),
                "Temme log_gamma_p d/da ({a:e},{x:e}): {dlp_da:.12e} vs {fd_lp_da:.12e}"
            );
            assert!(
                (dlp_dx - fd_lp_dx).abs() <= 1e-8 * (1.0 + fd_lp_dx.abs()),
                "Temme log_gamma_p d/dx ({a:e},{x:e}): {dlp_dx:.12e} vs {fd_lp_dx:.12e}"
            );
            assert!(
                (dlq_da - fd_lq_da).abs() <= 1e-8 * (1.0 + fd_lq_da.abs()),
                "Temme log_gamma_q d/da ({a:e},{x:e}): {dlq_da:.12e} vs {fd_lq_da:.12e}"
            );
            assert!(
                (dlq_dx - fd_lq_dx).abs() <= 1e-8 * (1.0 + fd_lq_dx.abs()),
                "Temme log_gamma_q d/dx ({a:e},{x:e}): {dlq_dx:.12e} vs {fd_lq_dx:.12e}"
            );
        }

        // Transition continuity across Temme <-> series/CF boundaries:
        // (1) a = 200 at x in {150, 200, 250}, (2) x = 0.7 * a and x = 1.4 * a at a = 300.
        for x in [150.0_f64, 200.0, 250.0] {
            let eps = 1e-8;
            let (lp_lo, da_lo, dx_lo) = log_gamma_p_and_grad(200.0 - eps, x);
            let (lp_hi, da_hi, dx_hi) = log_gamma_p_and_grad(200.0 + eps, x);
            assert!(
                (lp_lo - lp_hi).abs() < 1e-7 * (1.0 + lp_lo.abs()),
                "a=200 boundary lp jump at x={x}: {lp_lo} vs {lp_hi}"
            );
            assert!(
                (da_lo - da_hi).abs() < 1e-7 * (1.0 + da_lo.abs()),
                "a=200 boundary da jump at x={x}: {da_lo} vs {da_hi}"
            );
            assert!(
                (dx_lo - dx_hi).abs() < 1e-7 * (1.0 + dx_lo.abs()),
                "a=200 boundary dx jump at x={x}: {dx_lo} vs {dx_hi}"
            );
        }
        for (a, x0) in [(300.0_f64, 0.7 * 300.0), (300.0, 1.4 * 300.0)] {
            let eps = 1e-8 * x0;
            let (lp_l, da_l, dx_l) = log_gamma_p_and_grad(a, x0 - eps);
            let (lp_r, da_r, dx_r) = log_gamma_p_and_grad(a, x0 + eps);
            let (lq_l, qda_l, qdx_l) = log_gamma_q_and_grad(a, x0 - eps);
            let (lq_r, qda_r, qdx_r) = log_gamma_q_and_grad(a, x0 + eps);
            assert!((lp_l - lp_r).abs() < 1e-6 * (1.0 + lp_l.abs()));
            assert!((da_l - da_r).abs() < 1e-6 * (1.0 + da_l.abs()));
            assert!((dx_l - dx_r).abs() < 1e-6 * (1.0 + dx_l.abs()));
            assert!((lq_l - lq_r).abs() < 1e-6 * (1.0 + lq_l.abs()));
            assert!((qda_l - qda_r).abs() < 1e-6 * (1.0 + qda_l.abs()));
            assert!((qdx_l - qdx_r).abs() < 1e-6 * (1.0 + qdx_l.abs()));
        }
    }

    #[test]
    fn tiny_shape_beta_and_gamma_complement_no_cancellation() {
        // Beta: I_x(a, 1) = x^a, so 1 - I_x(a, 1) = 1 - x^a = -expm1(a * ln(x)).
        // For a = 1e-20, b = 1.0, x = 0.1:
        //   ln(1 - 0.1^{1e-20}) = ln(a * ln(10)) = ln(ln(10)) - 20 * ln(10) ≈ -45.21766941463296
        //   d/da ln(1 - x^a) = 1/a + 0.5 * ln(x) + O(a) ≈ 1e20
        //   d/dx ln(1 - x^a) = 1 / (x * ln(x)) ≈ -4.342944819032518
        for &(a, x) in &[(1e-20_f64, 0.1_f64), (1e-20, 1e-10), (1e-20, 0.9)] {
            let expected_lc = a.ln() + (-x.ln()).ln();
            let expected_da = 1.0 / a + 0.5 * x.ln();
            let expected_dx = 1.0 / (x * x.ln());
            let lc_val = log_inc_beta_comp(a, 1.0, x);
            let (lc, da, db, dx) = log_inc_beta_comp_and_grad(a, 1.0, x);
            assert!(
                lc.is_finite() && lc_val.is_finite(),
                "tiny beta comp non-finite at a={a:e}, x={x:e}: {lc}, {lc_val}"
            );
            assert!(
                (lc - expected_lc).abs() < 1e-12 * expected_lc.abs(),
                "log_inc_beta_comp({a:e}, 1, {x:e}): got {lc:.15}, expected {expected_lc:.15}"
            );
            assert!(
                (lc_val - expected_lc).abs() < 1e-12 * expected_lc.abs(),
                "log_inc_beta_comp value({a:e}, 1, {x:e}): got {lc_val:.15}, expected {expected_lc:.15}"
            );
            assert!(
                (da - expected_da).abs() < 1e-12 * expected_da.abs(),
                "d/da({a:e}, 1, {x:e}): got {da:.12e}, expected {expected_da:.12e}"
            );
            assert!(
                (dx - expected_dx).abs() < 1e-12 * expected_dx.abs(),
                "d/dx({a:e}, 1, {x:e}): got {dx:.12e}, expected {expected_dx:.12e}"
            );
            // FD check on `b` around 1.0 (h = 1e-4) since `b = 1` has closed form only at `b = 1`.
            let hb = 1e-4;
            let fd_db = (log_inc_beta_comp(a, 1.0 + hb, x) - log_inc_beta_comp(a, 1.0 - hb, x))
                / (2.0 * hb);
            assert!(
                (db - fd_db).abs() < 1e-8 * (1.0 + fd_db.abs()),
                "d/db({a:e}, 1, {x:e}): got {db:.12e}, fd {fd_db:.12e}"
            );
        }

        // Tiny shape with large `b` (e.g. a = 1e-20, b = 500.0, x = 1e-5): finite, exact FD grads.
        let (lc_lb, da_lb, db_lb, dx_lb) = log_inc_beta_comp_and_grad(1e-20, 500.0, 1e-5);
        assert!(lc_lb.is_finite() && lc_lb < -40.0);
        let fd_lb_da = (log_inc_beta_comp(1e-20 * 1.001, 500.0, 1e-5)
            - log_inc_beta_comp(1e-20 * 0.999, 500.0, 1e-5))
            / (2e-23);
        let fd_lb_db = (log_inc_beta_comp(1e-20, 500.01, 1e-5)
            - log_inc_beta_comp(1e-20, 499.99, 1e-5))
            / 0.02;
        let fd_lb_dx = (log_inc_beta_comp(1e-20, 500.0, 1e-5 * 1.0001)
            - log_inc_beta_comp(1e-20, 500.0, 1e-5 * 0.9999))
            / (2e-9);
        assert!((da_lb - fd_lb_da).abs() < 1e-5 * fd_lb_da.abs());
        assert!((db_lb - fd_lb_db).abs() < 1e-5 * (1.0 + fd_lb_db.abs()));
        assert!((dx_lb - fd_lb_dx).abs() < 1e-5 * fd_lb_dx.abs());

        // Symmetric tiny-`b` case: `log_inc_beta(1.0, 1e-20, 0.9) == log_inc_beta_comp(1e-20, 1.0, 0.1)`.
        let (li_sym, dli_da, dli_db, dli_dx) = log_inc_beta_and_grad(1.0, 1e-20, 0.9);
        let (lc_ref, dlc_da, dlc_db, dlc_dx) = log_inc_beta_comp_and_grad(1e-20, 1.0, 0.1);
        assert!((li_sym - lc_ref).abs() < 1e-12 * lc_ref.abs());
        assert!((dli_da - dlc_db).abs() < 1e-10 * (1.0 + dlc_db.abs()));
        assert!((dli_db - dlc_da).abs() < 1e-10 * dlc_da.abs());
        assert!((dli_dx + dlc_dx).abs() < 1e-10 * dlc_dx.abs());

        // Gamma: as `a -> 0+`, `Q(a, x) = a * E_1(x) * (1 + O(a))`.
        // At x = 0.5: E_1(0.5) = 0.5597735947761608, so ln Q(1e-20, 0.5) ≈ -46.63192466084208.
        let e1_half = 0.559_773_594_776_160_8_f64;
        let expected_lq_half = (1e-20_f64).ln() + e1_half.ln();
        let lq_half_val = log_gamma_q(1e-20, 0.5);
        let (lq_half, dlq_da, dlq_dx) = log_gamma_q_and_grad(1e-20, 0.5);
        assert!(lq_half.is_finite() && lq_half_val.is_finite());
        assert!(
            (lq_half - expected_lq_half).abs() < 1e-12 * expected_lq_half.abs(),
            "log_gamma_q(1e-20, 0.5): got {lq_half:.15}, expected {expected_lq_half:.15}"
        );
        assert!(
            (lq_half_val - expected_lq_half).abs() < 1e-12 * expected_lq_half.abs(),
            "log_gamma_q value(1e-20, 0.5): got {lq_half_val:.15}, expected {expected_lq_half:.15}"
        );
        // Exact asymptotic derivatives: `d/da ln Q ≈ 1 / a = 1e20`, `d/dx ln Q ≈ -e^{-x} / (x * E_1(x))`.
        let expected_dq_dx = -(-0.5_f64).exp() / (0.5 * e1_half);
        assert!(
            (dlq_da - 1e20).abs() < 1e-10 * 1e20,
            "log_gamma_q d/da(1e-20, 0.5): got {dlq_da:.12e}"
        );
        assert!(
            (dlq_dx - expected_dq_dx).abs() < 1e-12 * expected_dq_dx.abs(),
            "log_gamma_q d/dx(1e-20, 0.5): got {dlq_dx:.12e}, expected {expected_dq_dx:.12e}"
        );

        // Small-`x` tiny-`a` Gamma (`x = 1e-10 < 0.25`, exercises `E_1`-factored series):
        // E_1(1e-10) ≈ -gamma - ln(1e-10) + 1e-10 = 22.448635265178926.
        #[allow(clippy::approx_constant)]
        let euler_gamma = 0.577_215_664_901_532_9;
        let e1_tiny = -euler_gamma - (1e-10_f64).ln() + 1e-10;
        let expected_lq_tiny = (1e-20_f64).ln() + e1_tiny.ln();
        let (lq_tiny, dlq_t_da, dlq_t_dx) = log_gamma_q_and_grad(1e-20, 1e-10);
        assert!(lq_tiny.is_finite());
        assert!(
            (lq_tiny - expected_lq_tiny).abs() < 1e-12 * expected_lq_tiny.abs(),
            "log_gamma_q(1e-20, 1e-10): got {lq_tiny:.15}, expected {expected_lq_tiny:.15}"
        );
        assert!((dlq_t_da - 1e20).abs() < 1e-10 * 1e20);
        let expected_dt_dx = -(-1e-10_f64).exp() / (1e-10 * e1_tiny);
        assert!((dlq_t_dx - expected_dt_dx).abs() < 1e-12 * expected_dt_dx.abs());
    }

    #[test]
    fn student_t_hill_extreme_tail_inverse_mills_ratio() {
        // At nu = 1e30, t = 1e10: T ≈ N(0, 1), so d/dx ln P(T > x) = -phi(x) / Phi(-x) ≈ -x = -1e10.
        // Previously exp(log_pdf - log_sf) collapsed toward -1 due to `-0.5*x^2 - lccdf` cancellation.
        let (lccdf, dx, dnu, dmu, dsigma) = student_t_lccdf_and_grad(1e10, 1e30, 0.0, 1.0);
        assert!(lccdf.is_finite() && lccdf < -1e19);
        assert!(
            (dx + 1e10).abs() < 1e-10 * 1e10,
            "student_t_lccdf d/dx(1e10, 1e30): got {dx:.12e}, expected ≈ -1e10"
        );
        assert!((dmu - 1e10).abs() < 1e-10 * 1e10);
        assert!((dsigma - 1e20).abs() < 1e-10 * 1e20);
        // Larger `nu` lightens tails so `P(T > t)` decreases: `d/dnu ln P(T > t) ≈ -t^4 / (4 * nu^2)`.
        let expected_dnu = -1e40 / (4.0 * 1e60);
        assert!(
            dnu.is_finite() && (dnu - expected_dnu).abs() < 1e-8 * expected_dnu.abs(),
            "student_t_lccdf d/dnu(1e10, 1e30): got {dnu:.12e}, expected ≈ {expected_dnu:.12e}"
        );
    }

    #[test]
    fn astra_r2_p1_beta_comp_split_huge_b_no_overflow() {
        // Astra R2 P1: `a = 1e-20, b = 1e30, x = 1e-31` (`b * x = 0.1`):
        // previously `w_n` (~ (-b)^n / n!) overflowed while `s^n` underflowed, giving `inf * 0 = NaN`.
        // In the `b -> inf, b*x = z = 0.1` limit, `1 - I_x(a, b) -> Q(a, z) ~ a * E_1(z)`.
        let a = 1e-20_f64;
        let b = 1e30_f64;
        let x = 1e-31_f64;
        let e1_01 = 1.822_923_958_419_390_6_f64;
        let expected_lc = a.ln() + e1_01.ln(); // ≈ -45.451260077386
        let lc_val = log_inc_beta_comp(a, b, x);
        let (lc, da, db, dx) = log_inc_beta_comp_and_grad(a, b, x);
        assert!(
            lc_val.is_finite() && (lc_val - expected_lc).abs() < 1e-10,
            "log_inc_beta_comp(1e-20, 1e30, 1e-31) = {lc_val:.15}, expected ≈ {expected_lc:.15}"
        );
        assert!(
            lc.is_finite() && (lc - lc_val).abs() < 1e-12,
            "log_inc_beta_comp_and_grad value {lc:.15} != value-only {lc_val:.15}"
        );
        let expected_da = 1.0 / a;
        let expected_db = -(-0.1_f64).exp() / (b * e1_01);
        let expected_dx = -(-0.1_f64).exp() / (x * e1_01);
        assert!(
            da.is_finite() && (da - expected_da).abs() < 1e-10 * expected_da,
            "da = {da:.12e}, expected ≈ {expected_da:.12e}"
        );
        assert!(
            db.is_finite() && (db - expected_db).abs() < 1e-10 * expected_db.abs(),
            "db = {db:.12e}, expected ≈ {expected_db:.12e}"
        );
        assert!(
            dx.is_finite() && (dx - expected_dx).abs() < 1e-10 * expected_dx.abs(),
            "dx = {dx:.12e}, expected ≈ {expected_dx:.12e}"
        );

        // Astra R3 P1: above the split point `s = (a + 1) / (a + b + 2) ≈ 1e-30`
        // (`a = 1e-20, b = 1e30, x = 1.5e-30`, `z = b * x = 1.5`, `y = 1.0 - x == 1.0` in f64):
        // E_1(1.5) = 0.10001958240270224 => ln(1e-20 * E_1(1.5)) ≈ -48.35409114798.
        let x2 = 1.5e-30_f64;
        let e1_15 = 0.100_019_582_402_702_24_f64;
        let expected_lc2 = a.ln() + e1_15.ln();
        let lc2_val = log_inc_beta_comp(a, b, x2);
        let (lc2, da2, db2, dx2) = log_inc_beta_comp_and_grad(a, b, x2);
        assert!(
            lc2_val.is_finite() && (lc2_val - expected_lc2).abs() < 1e-10,
            "log_inc_beta_comp(1e-20, 1e30, 1.5e-30) = {lc2_val:.15}, expected ≈ {expected_lc2:.15}"
        );
        assert!(
            lc2.is_finite() && (lc2 - lc2_val).abs() < 1e-12,
            "log_inc_beta_comp_and_grad above s: {lc2:.15} != {lc2_val:.15}"
        );
        let expected_db2 = -(-1.5_f64).exp() / (b * e1_15);
        let expected_dx2 = -(-1.5_f64).exp() / (x2 * e1_15);
        assert!(
            da2.is_finite() && (da2 - expected_da).abs() < 1e-10 * expected_da,
            "da2 = {da2:.12e}, expected ≈ {expected_da:.12e}"
        );
        assert!(
            db2.is_finite() && (db2 - expected_db2).abs() < 1e-10 * expected_db2.abs(),
            "db2 = {db2:.12e}, expected ≈ {expected_db2:.12e}"
        );
        assert!(
            dx2.is_finite() && (dx2 - expected_dx2).abs() < 1e-10 * expected_dx2.abs(),
            "dx2 = {dx2:.12e}, expected ≈ {expected_dx2:.12e}"
        );

        // Opus R4 P1 & P2 regressions: ordinary `a > 1`, huge `b * x`, and zero-cancellation `inv_h`.
        // 1. (a=2, b=1e20, x=5e-20): z = 5, Q(2, 5) = 6 * e^-5 => ln_c = ln(6) - 5, d/dx / b = -5/6.
        let expected_2_5 = 6.0_f64.ln() - 5.0;
        for &(b_big, x_big) in &[(1e20_f64, 5e-20_f64), (1e30_f64, 5e-30_f64)] {
            let v = log_inc_beta_comp(2.0, b_big, x_big);
            let (vg, da_g, db_g, dx_g) = log_inc_beta_comp_and_grad(2.0, b_big, x_big);
            assert!(
                v.is_finite() && (v - expected_2_5).abs() < 1e-12,
                "(2, {b_big:e}, {x_big:e}) got {v:.15}, expected {expected_2_5:.15}"
            );
            assert!((vg - v).abs() < 1e-12);
            assert!(da_g.is_finite() && db_g.is_finite());
            assert!(
                ((dx_g / b_big) + 5.0 / 6.0).abs() < 1e-12,
                "(2, {b_big:e}, {x_big:e}) dx/b = {}, expected -5/6",
                dx_g / b_big
            );
        }
        // 2. (a=1.01, b=1e30, x=3e-30): finite value & grads matching log_gamma_q(1.01, 3.0).
        let (lq_101, _, d_lq_101) = log_gamma_q_and_grad(1.01, 3.0);
        let (lc_101, da_101, db_101, dx_101) = log_inc_beta_comp_and_grad(1.01, 1e30, 3e-30);
        assert!(lc_101.is_finite() && (lc_101 - lq_101).abs() < 1e-12);
        assert!(da_101.is_finite() && db_101.is_finite());
        assert!(((dx_101 / 1e30) - d_lq_101).abs() < 1e-12);

        // 3. Huge `b * x`: (0.5, 1e30, 1.1e-18) => z = 1.1e12, and (0.5, 1e100, 1e-40) => z = 1e60.
        let lc_huge = log_inc_beta_comp(0.5, 1e30, 1.1e-18);
        assert!(
            lc_huge.is_finite() && (lc_huge + 1.1e12).abs() < 1e-8 * 1.1e12,
            "(0.5, 1e30, 1.1e-18) got {lc_huge:e}"
        );
        assert_eq!(inc_beta(0.5, 1e30, 1.1e-18), 1.0);
        let lc_giant = log_inc_beta_comp(0.5, 1e100, 1e-40);
        assert!(
            lc_giant.is_finite() && (lc_giant + 1e60).abs() < 1e-8 * 1e60,
            "(0.5, 1e100, 1e-40) got {lc_giant:e}"
        );
        assert_eq!(inc_beta(0.5, 1e100, 1e-40), 1.0);

        // 4. Opus R4 P2 zero-cancellation `inv_h` at large z: (1, 1e30, 1e-20) and (1, 1e40, 1e-23).
        for &(b_z, x_z) in &[(1e30_f64, 1e-20_f64), (1e40_f64, 1e-23_f64)] {
            let (lc_z, _, _, dx_z) = log_inc_beta_comp_and_grad(1.0, b_z, x_z);
            assert!(lc_z.is_finite() && (lc_z + b_z * x_z).abs() < 1e-12 * b_z * x_z);
            assert!(
                ((dx_z / b_z) + 1.0).abs() < 1e-12,
                "(1, {b_z:e}, {x_z:e}) dx/b = {}, expected -1.0",
                dx_z / b_z
            );
        }
    }

    #[test]
    fn opus_r5_p1_beta_fraction_even_contraction_large_a_b() {
        // Opus R5 P1: exact complement-aware even-contraction BFRAC outside the Gamma gate
        // (`a^2 / b > 1e-7`) for both direct `(a, b, x)` and mirrored `log_inc_beta_ratio(b, a, 1-x, x)`.
        let r5_cases = [
            (1e3_f64, 1e13_f64, 1.1e-10_f64, -6.850_125_f64),
            (1e5_f64, 1e16_f64, 1.005e-11_f64, -2.862_894_f64),
            (1e6_f64, 1e18_f64, 1.001e-12_f64, -1.841_022_f64),
            (1e7_f64, 1e20_f64, 1.0003e-13_f64, -1.763_824_f64),
            (1e8_f64, 1e22_f64, 1.0001e-14_f64, -1.841_022_f64),
        ];
        for &(ra, rb, rx, expected_ln_c) in &r5_cases {
            let v = log_inc_beta_comp(ra, rb, rx);
            let (vg, da_g, db_g, dx_g) = log_inc_beta_comp_and_grad(ra, rb, rx);
            assert!(
                v.is_finite() && (v - expected_ln_c).abs() < 1e-4,
                "R5 ({ra:e}, {rb:e}, {rx:e}): got {v:.9}, expected {expected_ln_c:.6}"
            );
            assert!((vg - v).abs() < 1e-12);
            assert!(
                da_g.is_finite() && db_g.is_finite() && dx_g.is_finite() && dx_g < 0.0,
                "R5 grads ({ra:e}, {rb:e}, {rx:e}): da={da_g:e}, db={db_g:e}, dx={dx_g:e}"
            );
            // Finite-difference check on `d/dx` to confirm zero `eps/x` derivative drift
            // (`h = 1e-6 * rx` keeps `h * |d/dx| ~ 1e-2` so both curvature and prefactor rounding stay < 1e-5).
            let h = rx * 1e-6;
            let fd_dx =
                (log_inc_beta_comp(ra, rb, rx + h) - log_inc_beta_comp(ra, rb, rx - h)) / (2.0 * h);
            assert!(
                (dx_g - fd_dx).abs() < 1e-4 * fd_dx.abs(),
                "R5 d/dx FD ({ra:e}, {rb:e}, {rx:e}): analytic={dx_g:e}, fd={fd_dx:e}"
            );
            // Mirrored `(b, a, 1-x)` through `log_inc_beta_ratio(b, a, 1-x, x)` = `ln I_{1-x}(b, a)`.
            let rm_v = log_inc_beta_ratio(rb, ra, 1.0 - rx, rx);
            let (rm_vg, rm_db, rm_da, rm_du, rm_dv) =
                log_inc_beta_ratio_and_grad(rb, ra, 1.0 - rx, rx);
            assert!(
                rm_v.is_finite() && (rm_v - v).abs() < 1e-7,
                "R5 mirrored ratio ({ra:e}, {rb:e}, {rx:e}): got {rm_v:.9}, expected {v:.9}"
            );
            assert!((rm_vg - rm_v).abs() < 1e-12);
            assert!(
                rm_db.is_finite() && rm_da.is_finite() && rm_du.is_finite() && rm_dv.is_finite()
            );
            assert!(
                (rm_da - da_g).abs() < 1e-6 * da_g.abs().max(1.0),
                "R5 mirrored da mismatch: {rm_da:e} vs {da_g:e}"
            );
        }
    }

    #[test]
    fn opus_r6_p1_beta_fraction_no_overflow_at_extreme_b() {
        // Opus R6 P1: for `b >= 1e155` and `x = 1e-2 / b`, `b^2 * x^2` must not form `inf * 0 = NaN`
        // in `beta_fraction` / `beta_fraction_and_grad`. As `b -> inf` with `z = b * x = 1e-2`,
        // `I_x(a, b) -> P(a, z)` and `ln(1 - I_x(a, b)) -> ln Q(a, z)` to `O(1 / b)`.
        let z = 1e-2_f64;
        for &a in &[0.5_f64, 1.0, 2.0] {
            let (expected_lp, expected_dlp_da, expected_dlp_dz) = log_gamma_p_and_grad(a, z);
            let (expected_lq, expected_dlq_da, expected_dlq_dz) = log_gamma_q_and_grad(a, z);
            let expected_p = expected_lp.exp();
            for &b in &[1e155_f64, 1e200, 1e300] {
                let x = z / b;
                let y = 1.0 - x;
                let lp = log_inc_beta(a, b, x);
                let lq = log_inc_beta_comp(a, b, x);
                let (lqg, da, db, dx) = log_inc_beta_comp_and_grad(a, b, x);
                let (lpg, p_da, p_db, p_dx) = log_inc_beta_and_grad(a, b, x);
                let bi = beta_inc(a, b, x, y);
                let rm = log_inc_beta_ratio(b, a, y, x);
                let (rmg, rm_db, rm_da, rm_du, rm_dv) = log_inc_beta_ratio_and_grad(b, a, y, x);

                assert!(
                    lp.is_finite() && (lp - expected_lp).abs() < 1e-12,
                    "log_inc_beta({a}, {b:e}, {x:e}) = {lp:.15}, expected {expected_lp:.15}"
                );
                assert!(
                    lq.is_finite() && (lq - expected_lq).abs() < 1e-12,
                    "log_inc_beta_comp({a}, {b:e}, {x:e}) = {lq:.15}, expected {expected_lq:.15}"
                );
                assert!(
                    bi.is_finite() && (bi - expected_p).abs() < 1e-12,
                    "beta_inc({a}, {b:e}, {x:e}) = {bi:.15}, expected {expected_p:.15}"
                );
                assert!((lqg - lq).abs() < 1e-13 && (lpg - lp).abs() < 1e-13);
                assert!(
                    da.is_finite()
                        && db.is_finite()
                        && dx.is_finite()
                        && (da - expected_dlq_da).abs() < 1e-11 * expected_dlq_da.abs().max(1.0)
                        && ((dx / b) - expected_dlq_dz).abs()
                            < 1e-11 * expected_dlq_dz.abs().max(1.0),
                    "comp grad ({a}, {b:e}, {x:e}): da={da:e} (exp {expected_dlq_da:e}), dx/b={:e} (exp {expected_dlq_dz:e})",
                    dx / b
                );
                assert!(
                    p_da.is_finite()
                        && p_db.is_finite()
                        && p_dx.is_finite()
                        && (p_da - expected_dlp_da).abs() < 1e-11 * expected_dlp_da.abs().max(1.0)
                        && ((p_dx / b) - expected_dlp_dz).abs()
                            < 1e-11 * expected_dlp_dz.abs().max(1.0),
                    "direct grad ({a}, {b:e}, {x:e}): da={p_da:e}, dx/b={:e}",
                    p_dx / b
                );
                assert!(
                    rm.is_finite() && (rm - expected_lq).abs() < 1e-12 && (rmg - rm).abs() < 1e-13,
                    "mirrored ratio ({a}, {b:e}, {x:e}): rm={rm:.15}, expected {expected_lq:.15}"
                );
                assert!(
                    rm_db.is_finite()
                        && rm_da.is_finite()
                        && rm_du.is_finite()
                        && rm_dv.is_finite()
                        && (rm_da - expected_dlq_da).abs() < 1e-11 * expected_dlq_da.abs().max(1.0),
                    "mirrored ratio grad ({a}, {b:e}, {x:e}): rm_da={rm_da:e}, rm_db={rm_db:e}"
                );
            }
        }
    }

    #[test]
    fn bessel_ive_o1_olver_hankel_1e308_and_cusp_regression() {
        // P1: strictly O(1) evaluation at huge (nu, x) where Miller would iterate ~1e8 times.
        let t0 = std::time::Instant::now();
        let (v1, d1, dd1) = bessel_ive_int_derivs(10_000, 1e8);
        let (v2, d2, dd2) = bessel_ive_int_derivs(1_000, 2.5e6);
        let v1_s = bessel_ive_int(10_000, 1e8);
        let v2_s = bessel_ive_int(1_000, 2.5e6);
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_millis() < 50,
            "large-(nu, x) bessel_ive must be O(1), took {elapsed:?}"
        );
        assert!(v1.is_finite() && v1 > 0.0 && d1.is_finite() && dd1.is_finite());
        assert!(v2.is_finite() && v2 > 0.0 && d2.is_finite() && dd2.is_finite());
        assert!((v1 - v1_s).abs() <= 1e-13 * v1.abs(), "{v1} vs {v1_s}");
        assert!((v2 - v2_s).abs() <= 1e-13 * v2.abs(), "{v2} vs {v2_s}");
        // At (10000, 1e8): exp(-x) I_nu(x) ~ exp(-nu^2/(2x)) / sqrt(2*pi*x) = exp(-0.5) / sqrt(2e8*pi) ~ 2.419707e-5.
        let expected_v1 = (-0.5_f64).exp() / ((2.0 * PI).sqrt() * 1e4);
        assert!(
            (v1 - expected_v1).abs() < 1e-4 * expected_v1,
            "v1={v1:e} vs approx {expected_v1:e}"
        );

        // P2(b): Hankel prefactor must not overflow `(2*PI*x).sqrt()` at x = 1e308.
        let (vh, dh, ddh) = bessel_ive_int_derivs(0, 1e308);
        let vh_s = bessel_ive_int(0, 1e308);
        let expected_vh = (2.0 * PI).sqrt().recip() / 1e308_f64.sqrt();
        assert!(
            vh > 0.0 && vh.is_finite() && (vh - expected_vh).abs() <= 1e-14 * expected_vh,
            "x=1e308 got {vh:e}, expected {expected_vh:e}"
        );
        assert!((vh_s - vh).abs() <= 1e-15 * vh);
        assert!(dh.is_finite() && ddh.is_finite());

        // P2(a): x = 0 cusp midpoint subgradient matching `UnOp::Abs`.
        assert_eq!(bessel_ive_int_derivs(0, 0.0), (1.0, 0.0, 1.5));
        assert_eq!(bessel_ive_int_derivs(1, 0.0), (0.0, 0.5, 0.0));
        assert_eq!(bessel_ive_int_derivs(-1, 0.0), (0.0, 0.5, 0.0));
        assert_eq!(bessel_ive_int_derivs(2, 0.0), (0.0, 0.0, 0.25));
        assert_eq!(bessel_ive_int_derivs(3, 0.0), (0.0, 0.0, 0.0));

        // R2 P2 #1: smallest subnormal `±f64::from_bits(1)` (`±5e-324`) where `0.5 * x == 0.0`
        // must never produce `0.0 * -inf = NaN`.
        let tiny = f64::from_bits(1);
        assert_eq!(bessel_ive_int(0, tiny), 1.0);
        assert_eq!(bessel_ive_int(0, -tiny), 1.0);
        assert_eq!(bessel_ive_int(1, tiny), 0.0);
        assert_eq!(bessel_ive_int(1, -tiny), 0.0);
        assert_eq!(bessel_ive_int(2, tiny), 0.0);
        assert_eq!(bessel_ive_int_derivs(0, tiny), (1.0, -1.0, 1.5));
        assert_eq!(bessel_ive_int_derivs(0, -tiny), (1.0, 1.0, 1.5));
        assert_eq!(bessel_ive_int_derivs(1, tiny), (0.0, 0.5, -1.0));
        assert_eq!(bessel_ive_int_derivs(1, -tiny), (0.0, 0.5, 1.0));
        assert_eq!(bessel_ive_int_derivs(2, tiny), (0.0, 0.0, 0.25));
        assert_eq!(bessel_ive_int_derivs(2, -tiny), (0.0, 0.0, 0.25));
        assert_eq!(bessel_ive_int_derivs(3, tiny), (0.0, 0.0, 0.0));

        // Continuity & finite-difference derivatives across Taylor, Miller, Olver, and Hankel regimes.
        for &n in &[0_i32, 1, 2, 10, 29, 30, 50, 100, 1000, -1, -30] {
            for &x in &[
                -100.0_f64, -20.5, -0.7, 0.7, 19.9, 20.1, 85.0, 500.0, 2500.0,
            ] {
                let f = bessel_ive_int(n, x);
                let (f0, fp, fpp) = bessel_ive_int_derivs(n, x);
                assert!(
                    (f - f0).abs() <= 1e-12 * f0.abs().max(1e-300),
                    "n={n}, x={x}: {f:e} vs {f0:e}"
                );
                if f0.abs() > 1e-100 {
                    let h = 1e-5 * x.abs().max(1.0);
                    let f_p = bessel_ive_int(n, x + h);
                    let f_m = bessel_ive_int(n, x - h);
                    let fd1 = (f_p - f_m) / (2.0 * h);
                    let fd2 = (f_p - 2.0 * f0 + f_m) / (h * h);
                    assert!(
                        (fp - fd1).abs() <= 1e-5 * fp.abs().max(f0.abs()),
                        "n={n}, x={x}: fp={fp:e} vs fd1={fd1:e}"
                    );
                    assert!(
                        (fpp - fd2).abs() <= 1e-3 * fpp.abs().max(fp.abs()).max(f0.abs()),
                        "n={n}, x={x}: fpp={fpp:e} vs fd2={fd2:e}"
                    );
                }
            }
        }
    }
}
