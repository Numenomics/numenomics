//! Batched transcendental kernels (`exp`, `ln`, softplus, `log_add_exp`) for density evaluation.
//!
//! Each kernel is one branch-free scalar routine applied across a slice, so the compiler
//! vectorizes it. On `x86_64` with AVX2 + FMA the slice loop is compiled a second time for those
//! features and selected at runtime; every other target runs the portable build.
//!
//! Accuracy is a few ulp (the reductions and polynomials are those of FreeBSD `msun`). The one
//! deliberate deviation from `f64::exp` is that results below the smallest normal number flush to
//! zero.

// The helpers must inline into each `#[target_feature]` build, or they are not vectorized for it.
#![allow(clippy::inline_always, clippy::many_single_char_names)]

use crate::special::{HALF_LN_2PI, fmax_nan};

/// `2^52 * 1.5`: adding it rounds a small `f64` to the nearest integer, held in the low bits.
const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0;
const LN2_HI: f64 = 6.931_471_803_691_238e-1;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
/// Above this `exp` overflows.
const EXP_MAX: f64 = 709.782_712_893_384;
/// Below this `exp` is flushed to zero.
const EXP_MIN: f64 = -708.0;

/// `a * b + c`, fused only where the fused instruction exists (the software fallback is slow).
#[inline(always)]
pub(crate) fn madd<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// Taylor coefficients `1 / (k + 2)!` for `exp(r) - 1 = r + r^2 * P(r)` on `|r| <= ln(2)/2`.
const EXP_C0: f64 = 0.5;
const EXP_C1: f64 = 1.666_666_666_666_666_6e-1;
const EXP_C2: f64 = 4.166_666_666_666_666_4e-2;
const EXP_C3: f64 = 8.333_333_333_333_333e-3;
const EXP_C4: f64 = 1.388_888_888_888_889e-3;
const EXP_C5: f64 = 1.984_126_984_126_984e-4;
const EXP_C6: f64 = 2.480_158_730_158_73e-5;
const EXP_C7: f64 = 2.755_731_922_398_589_3e-6;
const EXP_C8: f64 = 2.755_731_922_398_589e-7;
const EXP_C9: f64 = 2.505_210_838_544_172e-8;
const EXP_C10: f64 = 2.087_675_698_786_81e-9;
const EXP_C11: f64 = 1.605_904_383_682_161_3e-10;

/// Division-free `exp(x)` using a degree-13 Estrin Taylor polynomial on `|r| <= ln(2)/2`
/// (`|r|^14 / 14! < 4.2e-18`, < 1 ULP accuracy).
#[inline(always)]
pub(crate) fn exp_one<const FMA: bool>(x: f64) -> f64 {
    let shifted = madd::<FMA>(x, core::f64::consts::LOG2_E, ROUND_MAGIC);
    let k = shifted - ROUND_MAGIC;
    let hi = madd::<FMA>(-k, LN2_HI, x);
    let lo = k * LN2_LO;
    let r = hi - lo;
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p01 = madd::<FMA>(r, EXP_C1, EXP_C0);
    let p23 = madd::<FMA>(r, EXP_C3, EXP_C2);
    let p45 = madd::<FMA>(r, EXP_C5, EXP_C4);
    let p67 = madd::<FMA>(r, EXP_C7, EXP_C6);
    let p89 = madd::<FMA>(r, EXP_C9, EXP_C8);
    let pab = madd::<FMA>(r, EXP_C11, EXP_C10);
    let p03 = madd::<FMA>(r2, p23, p01);
    let p47 = madd::<FMA>(r2, p67, p45);
    let p8b = madd::<FMA>(r2, pab, p89);
    let p07 = madd::<FMA>(r4, p47, p03);
    let p = madd::<FMA>(r8, p8b, p07);
    let q = madd::<FMA>(r2, p, -lo);
    let y = 1.0 + (hi + q);
    // Scale by `2^(k - 1) * 2`, so `k = 1024` does not overflow the exponent field.
    let half_scale = f64::from_bits(shifted.to_bits().wrapping_add(1022) << 52);
    let scaled = y * half_scale * 2.0;
    let capped = if x > EXP_MAX { f64::INFINITY } else { scaled };
    if x < EXP_MIN { 0.0 } else { capped }
}

/// `ln(1 + e)` for `e` in `[0, 1]`.
#[inline(always)]
pub(crate) fn ln_1p_unit<const FMA: bool>(e: f64) -> f64 {
    // Reduce `1 + e` to `2^k (1 + f)` with `1 + f` in `[sqrt(1/2), sqrt(2)]`; `f` is exact.
    let upper = e > core::f64::consts::SQRT_2 - 1.0;
    let f = if upper { 0.5 * (e - 1.0) } else { e };
    let k = if upper { 1.0 } else { 0.0 };
    ln_reduced::<FMA>(k, f)
}

/// `ln(1 - t)` for `t` in `[0, 0.5]`, exact down to subnormals without cancellation.
#[inline(always)]
fn ln_1m_half<const FMA: bool>(t: f64) -> f64 {
    let lower = t > (1.0 - core::f64::consts::FRAC_1_SQRT_2);
    let f = if lower { 1.0 - 2.0 * t } else { -t };
    let k = if lower { -1.0 } else { 0.0 };
    ln_reduced::<FMA>(k, f)
}

/// Minimax degree-8/8 rational for `erfcx(z) = exp(z^2) * erfc(z)` on `z in [0, 4]`
/// (all positive coefficients, zero cancellation, max relative error `< 8e-16`).
const ERFCX_A_P: [f64; 9] = [
    1.0,
    1.644_894_167_916_815_6,
    1.357_243_524_582_673_5,
    6.905_315_841_111_569e-1,
    2.305_832_607_952_547e-1,
    5.022_352_302_755_958_6e-2,
    6.613_662_711_074_36e-3,
    4.091_407_375_353_481e-4,
    2.220_413_458_147_403e-11,
];
const ERFCX_A_Q: [f64; 9] = [
    1.0,
    2.773_273_335_012_319_8,
    3.486_547_380_473_169_7,
    2.603_658_456_353_852,
    1.268_152_411_559_876_8,
    4.145_512_235_991_845e-1,
    8.938_219_950_729_796e-2,
    1.172_236_469_297_103_9e-2,
    7.251_850_400_003_839e-4,
];

/// Minimax degree-5/5 rational for `z * erfcx(z)` in `s = 1 / z^2` on `z in [4, +inf)`
/// (all positive coefficients, max relative error `< 3e-16`).
const ERFCX_B_P: [f64; 6] = [
    5.641_895_835_477_563e-1,
    1.233_570_565_336_460_2e1,
    8.597_049_790_628_853e1,
    2.210_575_617_120_144_3e2,
    1.780_687_045_242_591_2e2,
    2.023_146_812_434_916_7e1,
];
const ERFCX_B_Q: [f64; 6] = [
    1.0,
    2.236_446_898_894_303e1,
    1.628_109_745_727_461_5e2,
    4.583_214_620_679_570_4e2,
    4.580_419_416_299_085e2,
    1.091_740_840_856_488_7e2,
];

/// Minimax degree-7 polynomial for `erf(x) / x` in `u = x^2` on `|x| <= 0.5`
/// (max relative error `< 9e-16`).
#[allow(clippy::approx_constant, clippy::excessive_precision)]
const ERF_SMALL_P: [f64; 8] = [
    1.128_379_167_095_511_9,
    -3.761_263_890_314_82e-1,
    1.128_379_166_796_547_2e-1,
    -2.686_616_968_658_499_6e-2,
    5.223_962_513_571_6e-3,
    -8.547_030_530_247_074e-4,
    1.199_346_130_185_030_9e-4,
    -1.337_269_158_222_213_9e-5,
];

/// Scaled complementary error function `erfcx(z) = exp(z^2) * erfc(z)` for `z >= 0`.
#[inline(always)]
pub(crate) fn erfcx_nonneg<const FMA: bool>(z: f64) -> f64 {
    if z < 4.0 {
        let z2 = z * z;
        let z4 = z2 * z2;
        let z8 = z4 * z4;
        let p01 = madd::<FMA>(z, ERFCX_A_P[1], ERFCX_A_P[0]);
        let p23 = madd::<FMA>(z, ERFCX_A_P[3], ERFCX_A_P[2]);
        let p45 = madd::<FMA>(z, ERFCX_A_P[5], ERFCX_A_P[4]);
        let p67 = madd::<FMA>(z, ERFCX_A_P[7], ERFCX_A_P[6]);
        let p03 = madd::<FMA>(z2, p23, p01);
        let p47 = madd::<FMA>(z2, p67, p45);
        let p = madd::<FMA>(z8, ERFCX_A_P[8], madd::<FMA>(z4, p47, p03));

        let q01 = madd::<FMA>(z, ERFCX_A_Q[1], ERFCX_A_Q[0]);
        let q23 = madd::<FMA>(z, ERFCX_A_Q[3], ERFCX_A_Q[2]);
        let q45 = madd::<FMA>(z, ERFCX_A_Q[5], ERFCX_A_Q[4]);
        let q67 = madd::<FMA>(z, ERFCX_A_Q[7], ERFCX_A_Q[6]);
        let q03 = madd::<FMA>(z2, q23, q01);
        let q47 = madd::<FMA>(z2, q67, q45);
        let q = madd::<FMA>(z8, ERFCX_A_Q[8], madd::<FMA>(z4, q47, q03));
        p / q
    } else {
        let inv_z = 1.0 / z;
        let s = inv_z * inv_z;
        let s2 = s * s;
        let s4 = s2 * s2;
        let p01 = madd::<FMA>(s, ERFCX_B_P[1], ERFCX_B_P[0]);
        let p23 = madd::<FMA>(s, ERFCX_B_P[3], ERFCX_B_P[2]);
        let p45 = madd::<FMA>(s, ERFCX_B_P[5], ERFCX_B_P[4]);
        let p = madd::<FMA>(s4, p45, madd::<FMA>(s2, p23, p01));

        let q01 = madd::<FMA>(s, ERFCX_B_Q[1], ERFCX_B_Q[0]);
        let q23 = madd::<FMA>(s, ERFCX_B_Q[3], ERFCX_B_Q[2]);
        let q45 = madd::<FMA>(s, ERFCX_B_Q[5], ERFCX_B_Q[4]);
        let q = madd::<FMA>(s4, q45, madd::<FMA>(s2, q23, q01));
        inv_z * (p / q)
    }
}

/// `z^2 = hi + lo` with exact `hi` and `lo` of relative error `EPSILON`, for `z` of moderate size:
/// `hi` is the square of the leading 26 bits.
#[inline(always)]
pub(crate) fn split_square(z: f64) -> (f64, f64) {
    let z_hi = f64::from_bits(z.to_bits() & !0x07FF_FFFF);
    (z_hi * z_hi, (z - z_hi) * (z + z_hi))
}

/// `erfc(z) = exp(-z^2) * erfcx(z)` for `z >= 0`, accurate down into the subnormal tail
/// (`26.6 < z < 27.3`) using exact squared-argument splitting and half-exponential factoring.
#[inline(always)]
fn erfc_nonneg<const FMA: bool>(z: f64) -> f64 {
    if z > 28.0 {
        return 0.0;
    }
    let e = erfcx_nonneg::<FMA>(z);
    let (half_exp, corr) = if FMA {
        let z2_hi = z * z;
        let z2_lo = z.mul_add(z, -z2_hi);
        (exp_one::<true>(-0.5 * z2_hi), 1.0 - z2_lo)
    } else {
        let (hi, lo) = split_square(z);
        (exp_one::<false>(-0.5 * hi), exp_one::<false>(-lo))
    };
    (half_exp * e * corr) * half_exp
}

/// Complementary error function `erfc(x)` accurate to `< 1e-14` relative error across `(-inf, +inf)`.
#[inline(always)]
pub(crate) fn erfc_one<const FMA: bool>(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let r = erfc_nonneg::<FMA>(x.abs());
    if x < 0.0 { 2.0 - r } else { r }
}

/// Error function `erf(x)` accurate to `< 1e-14` relative error across `(-inf, +inf)`.
#[inline(always)]
pub(crate) fn erf_one<const FMA: bool>(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    let mag = if ax < 0.5 {
        let u = ax * ax;
        let u2 = u * u;
        let u4 = u2 * u2;
        let p01 = madd::<FMA>(u, ERF_SMALL_P[1], ERF_SMALL_P[0]);
        let p23 = madd::<FMA>(u, ERF_SMALL_P[3], ERF_SMALL_P[2]);
        let p45 = madd::<FMA>(u, ERF_SMALL_P[5], ERF_SMALL_P[4]);
        let p67 = madd::<FMA>(u, ERF_SMALL_P[7], ERF_SMALL_P[6]);
        let p03 = madd::<FMA>(u2, p23, p01);
        let p47 = madd::<FMA>(u2, p67, p45);
        ax * madd::<FMA>(u4, p47, p03)
    } else {
        1.0 - erfc_nonneg::<FMA>(ax)
    };
    mag.copysign(x)
}

/// Log standard normal CDF `ln Phi(x)` accurate to `< 1e-14` relative error across the full domain,
/// including deep negative tails (`x <= -40`, `x = -1e100`) where `erfc` underflows.
#[inline(always)]
pub(crate) fn normal_lcdf_one<const FMA: bool>(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let z = x.abs() * core::f64::consts::FRAC_1_SQRT_2;
    if x >= 0.0 {
        ln_1m_half::<FMA>(0.5 * erfc_nonneg::<FMA>(z))
    } else {
        let e = erfcx_nonneg::<FMA>(z);
        madd::<FMA>(-0.5 * x, x, -core::f64::consts::LN_2 + ln_one::<FMA>(e))
    }
}

#[inline(always)]
fn erfc_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = erfc_one::<FMA>(x[i]);
    }
}

#[inline(always)]
fn erf_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = erf_one::<FMA>(x[i]);
    }
}

#[inline(always)]
fn normal_lcdf_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = normal_lcdf_one::<FMA>(x[i]);
    }
}

#[inline(always)]
fn normal_lccdf_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = normal_lcdf_one::<FMA>(-x[i]);
    }
}

/// `d/dx ln Phi(x) = phi(x) / Phi(x)` given `vi = ln Phi(x)`.
#[inline(always)]
fn add_normal_lcdf_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len()).min(out.len());
    let (dst, g, x, out) = (&mut dst[..n], &g[..n], &x[..n], &out[..n]);
    for i in 0..n {
        let gi = g[i];
        if gi != 0.0 {
            let xi = x[i];
            let r = if xi < -1e4 {
                -xi - 1.0 / xi
            } else {
                let arg = madd::<FMA>(-0.5 * xi, xi, -HALF_LN_2PI - out[i]);
                exp_one::<FMA>(arg)
            };
            dst[i] = madd::<FMA>(gi, r, dst[i]);
        }
    }
}

/// `d/dx ln(1 - Phi(x)) = -phi(x) / (1 - Phi(x))` given `vi = ln(1 - Phi(x))`.
#[inline(always)]
fn add_normal_lccdf_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len()).min(out.len());
    let (dst, g, x, out) = (&mut dst[..n], &g[..n], &x[..n], &out[..n]);
    for i in 0..n {
        let gi = g[i];
        if gi != 0.0 {
            let xi = x[i];
            let r = if xi > 1e4 {
                xi + 1.0 / xi
            } else {
                let arg = madd::<FMA>(-0.5 * xi, xi, -HALF_LN_2PI - out[i]);
                exp_one::<FMA>(arg)
            };
            dst[i] = madd::<FMA>(-gi, r, dst[i]);
        }
    }
}

#[inline(always)]
fn add_erf_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    let (dst, g, x) = (&mut dst[..n], &g[..n], &x[..n]);
    for i in 0..n {
        let gi = g[i];
        if gi != 0.0 {
            let xi = x[i];
            let deriv = core::f64::consts::FRAC_2_SQRT_PI * exp_one::<FMA>(-(xi * xi));
            dst[i] = madd::<FMA>(gi, deriv, dst[i]);
        }
    }
}

/// Stirling correction `ln Gamma(z) - [(z - 1/2) ln z - z + ln(2 pi) / 2]` for `z >= 10`.
#[inline(always)]
fn stirling_tail_one<const FMA: bool>(z: f64) -> f64 {
    let r = 1.0 / z;
    let r2 = r * r;
    let mut p = madd::<FMA>(r2, 1.0 / 156.0, -691.0 / 360_360.0);
    p = madd::<FMA>(r2, p, 1.0 / 1188.0);
    p = madd::<FMA>(r2, p, -1.0 / 1680.0);
    p = madd::<FMA>(r2, p, 1.0 / 1260.0);
    p = madd::<FMA>(r2, p, -1.0 / 360.0);
    p = madd::<FMA>(r2, p, 1.0 / 12.0);
    r * p
}

#[cold]
#[inline(never)]
fn lgamma_cold_fallback(x: f64) -> f64 {
    crate::special::lgamma(x)
}

/// Fast `ln |Gamma(x)|` using `ln_one::<FMA>` and FMA Stirling series for `x >= 0.5`.
#[inline(always)]
fn lgamma_one<const FMA: bool>(x: f64) -> f64 {
    if !(0.5..f64::INFINITY).contains(&x) {
        return lgamma_cold_fallback(x);
    }
    if (x - 1.0).abs() == 0.0 || (x - 2.0).abs() == 0.0 {
        return 0.0;
    }
    let mut z = x;
    let mut product = 1.0;
    while z < 10.0 {
        product *= z;
        z += 1.0;
    }
    let shift = if (product - 1.0).abs() == 0.0 {
        0.0
    } else {
        ln_one::<FMA>(product)
    };
    madd::<FMA>(z - 0.5, ln_one::<FMA>(z) - 1.0, HALF_LN_2PI - 0.5) + stirling_tail_one::<FMA>(z)
        - shift
}

/// Fast `digamma(x) = d/dx ln Gamma(x)` for `x > 0` using `ln_one::<FMA>` and a single
/// division + FMA Horner series in `1 / z^2` (`B_{2k} / (2k)` for `k = 1..=8`).
#[inline(always)]
pub(crate) fn digamma_one<const FMA: bool>(x: f64) -> f64 {
    // Coefficients `B_{2k} / (2k)` for `k = 1..=8`.
    const C1: f64 = 1.0 / 12.0;
    const C2: f64 = -1.0 / 120.0;
    const C3: f64 = 1.0 / 252.0;
    const C4: f64 = -1.0 / 240.0;
    const C5: f64 = 1.0 / 132.0;
    const C6: f64 = -691.0 / 32_760.0;
    const C7: f64 = 1.0 / 12.0;
    const C8: f64 = -3617.0 / 8160.0;

    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let mut z = x;
    let mut acc = 0.0;
    while z < 16.0 {
        acc -= 1.0 / z;
        z += 1.0;
    }
    let inv_z = 1.0 / z;
    let r2 = inv_z * inv_z;
    let mut p = madd::<FMA>(r2, C8, C7);
    p = madd::<FMA>(r2, p, C6);
    p = madd::<FMA>(r2, p, C5);
    p = madd::<FMA>(r2, p, C4);
    p = madd::<FMA>(r2, p, C3);
    p = madd::<FMA>(r2, p, C2);
    p = madd::<FMA>(r2, p, C1);
    let asym = madd::<FMA>(-r2, p, madd::<FMA>(-0.5, inv_z, ln_one::<FMA>(z)));
    asym + acc
}

#[inline(always)]
fn lgamma_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = lgamma_one::<FMA>(x[i]);
    }
}

#[inline(always)]
fn add_lgamma_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    let (dst, g, x) = (&mut dst[..n], &g[..n], &x[..n]);
    for i in 0..n {
        let gi = g[i];
        if gi != 0.0 {
            dst[i] = madd::<FMA>(gi, digamma_one::<FMA>(x[i]), dst[i]);
        }
    }
}

#[inline(always)]
fn add_abs_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    let (dst, g, x) = (&mut dst[..n], &g[..n], &x[..n]);
    for i in 0..n {
        let xi = x[i];
        let sign = if xi > 0.0 {
            1.0
        } else if xi < 0.0 {
            -1.0
        } else if xi == 0.0 {
            0.0
        } else {
            f64::NAN
        };
        dst[i] = madd::<FMA>(g[i], sign, dst[i]);
    }
}

#[inline(always)]
fn hypot_one<const FMA: bool>(a: f64, b: f64) -> f64 {
    let m = fmax_nan(a.abs(), b.abs());
    if m == 0.0 || (1e-150..=1e150).contains(&m) {
        madd::<FMA>(a, a, b * b).sqrt()
    } else {
        a.hypot(b)
    }
}

#[inline(always)]
fn hypot_loop<const FMA: bool>(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len().min(a.len()).min(b.len());
    let (a, b, out) = (&a[..n], &b[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = hypot_one::<FMA>(a[i], b[i]);
    }
}

#[inline(always)]
fn hypot_grad_loop<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &[f64],
    g: &[f64],
    ga: &mut [f64],
    gb: &mut [f64],
) {
    let n = a
        .len()
        .min(b.len())
        .min(out.len())
        .min(g.len())
        .min(ga.len())
        .min(gb.len());
    let (a, b, out, g, ga, gb) = (
        &a[..n],
        &b[..n],
        &out[..n],
        &g[..n],
        &mut ga[..n],
        &mut gb[..n],
    );
    for i in 0..n {
        let gi = g[i];
        if gi == 0.0 {
            continue;
        }
        let ai = a[i];
        let bi = b[i];
        let oi = out[i];
        if oi > 1e-150 && oi < 1e150 {
            let s = gi / oi;
            ga[i] = madd::<FMA>(s, ai, ga[i]);
            gb[i] = madd::<FMA>(s, bi, gb[i]);
        } else {
            let m = fmax_nan(ai.abs(), bi.abs());
            if m == 0.0 {
                continue;
            }
            if m.is_finite() {
                let (sa, sb) = (ai / m, bi / m);
                let sh = sa.hypot(sb);
                ga[i] = madd::<FMA>(gi, sa / sh, ga[i]);
                gb[i] = madd::<FMA>(gi, sb / sh, gb[i]);
            } else {
                ga[i] += f64::NAN;
                gb[i] += f64::NAN;
            }
        }
    }
}

/// `ln(2^k (1 + f))` for an integer `k` and `1 + f` in `[sqrt(1/2), sqrt(2)]`.
#[inline(always)]
fn ln_reduced<const FMA: bool>(k: f64, f: f64) -> f64 {
    let s = f / (2.0 + f);
    let z = s * s;
    let mut p = madd::<FMA>(z, 1.479_819_860_511_658_6e-1, 1.531_383_769_920_937_3e-1);
    p = madd::<FMA>(z, p, 1.818_357_216_161_805e-1);
    p = madd::<FMA>(z, p, 2.222_219_843_214_978_4e-1);
    p = madd::<FMA>(z, p, 2.857_142_874_366_239e-1);
    p = madd::<FMA>(z, p, 3.999_999_999_940_942e-1);
    p = madd::<FMA>(z, p, 6.666_666_666_666_735e-1);
    let half_sq = 0.5 * f * f;
    k * LN2_HI - ((half_sq - (s * (half_sq + z * p) + k * LN2_LO)) - f)
}

#[inline(always)]
pub(crate) fn ln_one<const FMA: bool>(x: f64) -> f64 {
    const TWO_54: f64 = 18_014_398_509_481_984.0;
    let subnormal = x < f64::MIN_POSITIVE;
    let y = if subnormal { x * TWO_54 } else { x };
    // Split `y = 2^k m` with `m` in `[sqrt(1/2), sqrt(2)]`; the bits of `sqrt(1/2)` are
    // subtracted first, so the exponent field changes exactly at that boundary.
    let offset = y.to_bits().wrapping_sub(0x3fe6_a09e_667f_3bcd);
    // `k` is biased by 1024 to stay positive, then moved into the mantissa of `2^52`.
    let biased = (offset.wrapping_add(1024 << 52)) >> 52;
    let k = f64::from_bits(biased | 0x4330_0000_0000_0000) - (4_503_599_627_370_496.0 + 1024.0);
    let m = f64::from_bits(y.to_bits().wrapping_sub(offset & (0xfff << 52)));
    let k = if subnormal { k - 54.0 } else { k };
    let v = ln_reduced::<FMA>(k, m - 1.0);
    let v = if x == f64::INFINITY { x } else { v };
    let v = if x == 0.0 { f64::NEG_INFINITY } else { v };
    // Also catches NaN.
    if x >= 0.0 { v } else { f64::NAN }
}

#[inline(always)]
fn ln_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = ln_one::<FMA>(x[i]);
    }
}

#[inline(always)]
pub(crate) fn exp_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = exp_one::<FMA>(x[i]);
    }
}

/// Saturation threshold where `tanh(x)` rounds to `1.0` in `f64` (`e^{-40} < 2^{-57}`).
const TANH_SAT: f64 = 20.0;

/// Single-path branch-free `tanh(x)` via `expm1(-2|x|)`:
///
/// With `y = -2 * min(|x|, 20) = k ln 2 + r` (`|r| <= ln(2)/2`), `s = 2^k`, and
/// `f = exp(r) - 1 = r + r^2 * P(r)` (degree-13 Taylor polynomial evaluated by Estrin's scheme),
/// `tanh(|x|) = ((1 - s) - s * f) / ((1 + s) + s * f)` uses a single division and has zero
/// cancellation as `x -> 0` (exact down to subnormals), saturates to `±1.0` for `|x| >= 20`
/// (including `±inf`), and propagates `NaN`.
#[inline(always)]
fn tanh_one<const FMA: bool>(x: f64) -> f64 {
    const C0: f64 = 0.5;
    const C1: f64 = 1.666_666_666_666_666_6e-1;
    const C2: f64 = 4.166_666_666_666_666_4e-2;
    const C3: f64 = 8.333_333_333_333_333e-3;
    const C4: f64 = 1.388_888_888_888_889e-3;
    const C5: f64 = 1.984_126_984_126_984e-4;
    const C6: f64 = 2.480_158_730_158_73e-5;
    const C7: f64 = 2.755_731_922_398_589_3e-6;
    const C8: f64 = 2.755_731_922_398_589e-7;
    const C9: f64 = 2.505_210_838_544_172e-8;
    const C10: f64 = 2.087_675_698_786_81e-9;
    const C11: f64 = 1.605_904_383_682_161_3e-10;

    let a = x.abs();
    let a = if a > TANH_SAT { TANH_SAT } else { a };
    let y = -2.0 * a;
    let shifted = madd::<FMA>(y, core::f64::consts::LOG2_E, ROUND_MAGIC);
    let k = shifted - ROUND_MAGIC;
    let hi = madd::<FMA>(-k, LN2_HI, y);
    let lo = k * LN2_LO;
    let r = hi - lo;
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p01 = madd::<FMA>(r, C1, C0);
    let p23 = madd::<FMA>(r, C3, C2);
    let p45 = madd::<FMA>(r, C5, C4);
    let p67 = madd::<FMA>(r, C7, C6);
    let p89 = madd::<FMA>(r, C9, C8);
    let pab = madd::<FMA>(r, C11, C10);
    let p03 = madd::<FMA>(r2, p23, p01);
    let p47 = madd::<FMA>(r2, p67, p45);
    let p8b = madd::<FMA>(r2, pab, p89);
    let p07 = madd::<FMA>(r4, p47, p03);
    let p = madd::<FMA>(r8, p8b, p07);
    let f = madd::<FMA>(r2, p, r);
    // `k in [-58, 0]`, so `k + 1023 in [965, 1023]` is always a normal power of two.
    let s = f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52);
    let sf = s * f;
    let num = (1.0 - s) - sf;
    let den = (1.0 + s) + sf;
    (num / den).copysign(x)
}

#[inline(always)]
fn tanh_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = tanh_one::<FMA>(x[i]);
    }
}

#[inline(always)]
fn add_tanh_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    let n = dst.len().min(g.len()).min(out.len());
    let (dst, g, out) = (&mut dst[..n], &g[..n], &out[..n]);
    for i in 0..n {
        let ti = out[i];
        let deriv = madd::<FMA>(-ti, ti, 1.0);
        dst[i] = madd::<FMA>(g[i], deriv, dst[i]);
    }
}

#[inline(always)]
fn add_square_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    let (dst, g, x) = (&mut dst[..n], &g[..n], &x[..n]);
    for i in 0..n {
        let xi = x[i];
        dst[i] = madd::<FMA>(g[i], xi + xi, dst[i]);
    }
}

#[inline(always)]
fn add_ln_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    let (dst, g, x) = (&mut dst[..n], &g[..n], &x[..n]);
    for i in 0..n {
        let gi = g[i];
        let term = if gi == 0.0 { 0.0 } else { gi / x[i] };
        dst[i] += term;
    }
}

#[inline(always)]
fn add_log1p_sq_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    let (dst, g, x) = (&mut dst[..n], &g[..n], &x[..n]);
    if x.iter().all(|&xi| xi.abs() <= 1e150) && !g.contains(&0.0) {
        for i in 0..n {
            let xi = x[i];
            let denom = madd::<FMA>(xi, xi, 1.0);
            let deriv = (2.0 * xi) / denom;
            dst[i] = madd::<FMA>(g[i], deriv, dst[i]);
        }
        return;
    }
    for i in 0..n {
        let gi = g[i];
        if gi != 0.0 {
            let xi = x[i];
            let ax = xi.abs();
            let deriv = if ax <= 1e150 {
                (2.0 * xi) / madd::<FMA>(xi, xi, 1.0)
            } else if xi.is_infinite() {
                0.0
            } else {
                2.0 / xi
            };
            dst[i] = madd::<FMA>(gi, deriv, dst[i]);
        }
    }
}

#[inline(always)]
fn log1p_sq_div_derivs_one(a: f64, b: f64) -> (f64, f64) {
    if a.is_nan() || b.is_nan() || b <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if b == f64::INFINITY {
        return if a.is_finite() {
            (0.0, 0.0)
        } else {
            (f64::NAN, f64::NAN)
        };
    }
    let s = b.sqrt();
    if a.abs() > s {
        let r = s / a;
        let q = 1.0 + r * r;
        ((2.0 / q) / a, (-1.0 / q) / b)
    } else {
        let t = a / s;
        let p = 1.0 + t * t;
        let w = a / b;
        ((2.0 * w) / p, -(w / p) * w)
    }
}

/// Inline reverse-AD accumulation for `out = ln(1 + a^2 / b)` (`b > 0`), overflow-free across the
/// entire IEEE-754 range and auto-vectorized on the normal scalar-`b` fast path.
#[allow(clippy::too_many_lines)]
#[inline(always)]
pub fn add_log1p_sq_div_grad_inlined<const FMA: bool>(
    mut dst_a: Option<&mut [f64]>,
    mut dst_b: Option<&mut [f64]>,
    mut dst_b_scalar: Option<&mut f64>,
    g: &[f64],
    a: Operand<'_>,
    b: Operand<'_>,
) {
    let n = g.len();
    if let (Operand::Slice(zs), Operand::Same(nu)) = (a, b)
        && (1e-140..=1e140).contains(&nu)
        && !g.contains(&0.0)
    {
        let inv_nu = nu.recip();
        if zs[..n].iter().all(|&zi| {
            let az = zi.abs();
            az == 0.0 || (1e-140..=1e140).contains(&az)
        }) {
            match (
                dst_a.as_deref_mut(),
                dst_b.as_deref_mut(),
                dst_b_scalar.as_deref_mut(),
            ) {
                (Some(da), Some(db), None) => {
                    for i in 0..n {
                        let zi = zs[i];
                        let z2 = zi * zi;
                        let inv_d = (nu + z2).recip();
                        let gi = g[i];
                        let dz = (2.0 * zi) * inv_d;
                        let dnu = -((z2 * inv_d) * inv_nu);
                        da[i] = madd::<FMA>(gi, dz, da[i]);
                        db[i] = madd::<FMA>(gi, dnu, db[i]);
                    }
                }
                (Some(da), None, Some(db_s)) => {
                    let mut b_acc = 0.0_f64;
                    for i in 0..n {
                        let zi = zs[i];
                        let z2 = zi * zi;
                        let inv_d = (nu + z2).recip();
                        let gi = g[i];
                        let dz = (2.0 * zi) * inv_d;
                        let dnu = -((z2 * inv_d) * inv_nu);
                        da[i] = madd::<FMA>(gi, dz, da[i]);
                        b_acc = madd::<FMA>(gi, dnu, b_acc);
                    }
                    *db_s += b_acc;
                }
                (Some(da), None, None) => {
                    for i in 0..n {
                        let zi = zs[i];
                        let z2 = zi * zi;
                        let inv_d = (nu + z2).recip();
                        let dz = (2.0 * zi) * inv_d;
                        da[i] = madd::<FMA>(g[i], dz, da[i]);
                    }
                }
                (None, Some(db), None) => {
                    for i in 0..n {
                        let zi = zs[i];
                        let z2 = zi * zi;
                        let inv_d = (nu + z2).recip();
                        let dnu = -((z2 * inv_d) * inv_nu);
                        db[i] = madd::<FMA>(g[i], dnu, db[i]);
                    }
                }
                (None, None, Some(db_s)) => {
                    let mut b_acc = 0.0_f64;
                    for i in 0..n {
                        let zi = zs[i];
                        let z2 = zi * zi;
                        let inv_d = (nu + z2).recip();
                        let dnu = -((z2 * inv_d) * inv_nu);
                        b_acc = madd::<FMA>(g[i], dnu, b_acc);
                    }
                    *db_s += b_acc;
                }
                _ => {}
            }
            return;
        }
    }

    let mut b_acc = 0.0_f64;
    for i in 0..n {
        let gi = g[i];
        if gi != 0.0 {
            let ai = match a {
                Operand::Slice(s) => s[i],
                Operand::Same(v) => v,
            };
            let bi = match b {
                Operand::Slice(s) => s[i],
                Operand::Same(v) => v,
            };
            let (dz, dnu) = log1p_sq_div_derivs_one(ai, bi);
            if let Some(da) = dst_a.as_deref_mut() {
                da[i] = madd::<FMA>(gi, dz, da[i]);
            }
            if let Some(db) = dst_b.as_deref_mut() {
                db[i] = madd::<FMA>(gi, dnu, db[i]);
            }
            if dst_b_scalar.is_some() {
                b_acc = madd::<FMA>(gi, dnu, b_acc);
            }
        }
    }
    if let Some(db_s) = dst_b_scalar {
        *db_s += b_acc;
    }
}

#[inline(always)]
fn add_recip_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    let n = dst.len().min(g.len()).min(out.len());
    let (dst, g, out) = (&mut dst[..n], &g[..n], &out[..n]);
    for i in 0..n {
        let gi = g[i];
        let vi = out[i];
        let sq = vi * vi;
        let term = if gi == 0.0 { 0.0 } else { -(gi * sq) };
        dst[i] += term;
    }
}

#[inline(always)]
fn add_sqrt_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    let n = dst.len().min(g.len()).min(out.len());
    let (dst, g, out) = (&mut dst[..n], &g[..n], &out[..n]);
    for i in 0..n {
        let gi = g[i];
        let vi = out[i];
        let term = if gi == 0.0 || (vi == 0.0 && !gi.is_nan()) {
            0.0
        } else {
            (0.5 * gi) / vi
        };
        dst[i] += term;
    }
}

#[inline(always)]
fn sigmoid_loop<const FMA: bool>(x: &[f64], out: &mut [f64], deriv: &mut [f64]) {
    let n = x.len().min(out.len()).min(deriv.len());
    let (x, out, deriv) = (&x[..n], &mut out[..n], &mut deriv[..n]);
    for i in 0..n {
        let xi = x[i];
        let e = exp_one::<FMA>(-xi.abs());
        let inv = 1.0 / (1.0 + e);
        let e_inv = e * inv;
        out[i] = if xi > 0.0 { inv } else { e_inv };
        deriv[i] = e_inv * inv;
    }
}

/// Two short passes per block: as one loop body, the dependency chain of `exp` followed by the
/// logarithm is too long for the CPU to overlap consecutive elements, which costs a third.
#[inline(always)]
fn softplus_loop<const FMA: bool>(x: &[f64], out: &mut [f64], sigmoid: &mut [f64]) {
    const BLOCK: usize = 256;
    let n = x.len().min(out.len()).min(sigmoid.len());
    let mut off = 0_usize;
    while off < n {
        let len = (n - off).min(BLOCK);
        let xb = &x[off..off + len];
        let ob = &mut out[off..off + len];
        let sb = &mut sigmoid[off..off + len];
        for i in 0..len {
            sb[i] = exp_one::<FMA>(-xb[i].abs());
        }
        for i in 0..len {
            let xi = xb[i];
            let e = sb[i];
            let tail = ln_1p_unit::<FMA>(e);
            let inv = 1.0 / (1.0 + e);
            ob[i] = if xi > 0.0 { xi + tail } else { tail };
            sb[i] = if xi > 0.0 { inv } else { e * inv };
        }
        off += len;
    }
}

#[inline(always)]
fn log_add_exp_loop<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    da: &mut [f64],
    db: &mut [f64],
) {
    let n = a
        .len()
        .min(b.len())
        .min(out.len())
        .min(da.len())
        .min(db.len());
    let (a, b, out, da, db) = (&a[..n], &b[..n], &mut out[..n], &mut da[..n], &mut db[..n]);
    for i in 0..n {
        let ai = a[i];
        let bi = b[i];
        let a_wins = ai > bi;
        let hi = if a_wins { ai } else { bi };
        let lo = if a_wins { bi } else { ai };
        let gap = exp_one::<FMA>(lo - hi);
        // Covers `lo = hi = -inf`, where `lo - hi` is NaN; preserve NaN when `hi` is NaN.
        let e = if lo == f64::NEG_INFINITY && !hi.is_nan() {
            0.0
        } else {
            gap
        };
        let inv = 1.0 / (1.0 + e);
        let sum = hi + ln_1p_unit::<FMA>(e);
        // Covers `lo = hi = +inf`, where `lo - hi` is NaN while `log_add_exp(+inf, +inf) = +inf`
        // (and its partials `da, db` remain NaN, matching scalar IR).
        out[i] = if hi == f64::INFINITY && lo == f64::INFINITY {
            f64::INFINITY
        } else {
            sum
        };
        da[i] = if a_wins { inv } else { e * inv };
        db[i] = if a_wins { e * inv } else { inv };
    }
}

/// Define `$name` as the portable loop plus a runtime-selected AVX2 + FMA build of the same loop.
macro_rules! dispatch {
    ($(#[$doc:meta])* $name:ident, $imp:ident, ($first:ident: $fty:ty $(, $arg:ident: $ty:ty)*)) => {
        $(#[$doc])*
        ///
        /// # Panics
        /// Panics if the slices differ in length.
        pub fn $name($first: $fty $(, $arg: $ty)*) {
            $(assert_eq!($first.len(), $arg.len());)*
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                fn wide($first: $fty $(, $arg: $ty)*) {
                    $imp::<true>($first $(, $arg)*);
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    // SAFETY: AVX2 and FMA were just detected on this CPU.
                    unsafe { wide($first $(, $arg)*) };
                    return;
                }
            }
            $imp::<false>($first $(, $arg)*);
        }
    };
}

/// `out[i] = exp(x[i])` using a division-free Estrin polynomial (2×4 unrolled AVX2+FMA on `x86_64`).
///
/// # Panics
/// Panics if the slices differ in length.
pub fn exp(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; `x` and `out` have equal length.
        unsafe { exp_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(x: &[f64], out: &mut [f64]) {
            exp_loop::<true>(x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(x, out) };
            return;
        }
    }
    exp_loop::<false>(x, out);
}

/// 2×4 unrolled division-free AVX2+FMA `exp` (degree-13 Estrin polynomial, zero `vdivpd`).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn exp_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_blendv_pd,
        _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd, _mm256_fmsub_pd,
        _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_slli_epi64, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let round_magic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let bias_1022 = _mm256_set1_epi64x(1022);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let zero = _mm256_setzero_pd();
    let exp_max = _mm256_set1_pd(EXP_MAX);
    let exp_min = _mm256_set1_pd(EXP_MIN);
    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let c0 = _mm256_set1_pd(EXP_C0);
    let c1 = _mm256_set1_pd(EXP_C1);
    let c2 = _mm256_set1_pd(EXP_C2);
    let c3 = _mm256_set1_pd(EXP_C3);
    let c4 = _mm256_set1_pd(EXP_C4);
    let c5 = _mm256_set1_pd(EXP_C5);
    let c6 = _mm256_set1_pd(EXP_C6);
    let c7 = _mm256_set1_pd(EXP_C7);
    let c8 = _mm256_set1_pd(EXP_C8);
    let c9 = _mm256_set1_pd(EXP_C9);
    let c10 = _mm256_set1_pd(EXP_C10);
    let c11 = _mm256_set1_pd(EXP_C11);

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds.
        unsafe {
            let x0 = _mm256_loadu_pd(x.add(i));
            let x1 = _mm256_loadu_pd(x.add(i + 4));

            let sh0 = _mm256_fmadd_pd(x0, log2_e, round_magic);
            let sh1 = _mm256_fmadd_pd(x1, log2_e, round_magic);
            let k0 = _mm256_sub_pd(sh0, round_magic);
            let k1 = _mm256_sub_pd(sh1, round_magic);
            let hi0 = _mm256_fnmadd_pd(k0, ln2_hi, x0);
            let hi1 = _mm256_fnmadd_pd(k1, ln2_hi, x1);
            let lo0 = _mm256_mul_pd(k0, ln2_lo);
            let lo1 = _mm256_mul_pd(k1, ln2_lo);
            let r0 = _mm256_sub_pd(hi0, lo0);
            let r1 = _mm256_sub_pd(hi1, lo1);

            let r2_0 = _mm256_mul_pd(r0, r0);
            let r2_1 = _mm256_mul_pd(r1, r1);
            let r4_0 = _mm256_mul_pd(r2_0, r2_0);
            let r4_1 = _mm256_mul_pd(r2_1, r2_1);
            let r8_0 = _mm256_mul_pd(r4_0, r4_0);
            let r8_1 = _mm256_mul_pd(r4_1, r4_1);

            let p01_0 = _mm256_fmadd_pd(r0, c1, c0);
            let p01_1 = _mm256_fmadd_pd(r1, c1, c0);
            let p23_0 = _mm256_fmadd_pd(r0, c3, c2);
            let p23_1 = _mm256_fmadd_pd(r1, c3, c2);
            let p45_0 = _mm256_fmadd_pd(r0, c5, c4);
            let p45_1 = _mm256_fmadd_pd(r1, c5, c4);
            let p67_0 = _mm256_fmadd_pd(r0, c7, c6);
            let p67_1 = _mm256_fmadd_pd(r1, c7, c6);
            let p89_0 = _mm256_fmadd_pd(r0, c9, c8);
            let p89_1 = _mm256_fmadd_pd(r1, c9, c8);
            let pab_0 = _mm256_fmadd_pd(r0, c11, c10);
            let pab_1 = _mm256_fmadd_pd(r1, c11, c10);

            let p03_0 = _mm256_fmadd_pd(r2_0, p23_0, p01_0);
            let p03_1 = _mm256_fmadd_pd(r2_1, p23_1, p01_1);
            let p47_0 = _mm256_fmadd_pd(r2_0, p67_0, p45_0);
            let p47_1 = _mm256_fmadd_pd(r2_1, p67_1, p45_1);
            let p8b_0 = _mm256_fmadd_pd(r2_0, pab_0, p89_0);
            let p8b_1 = _mm256_fmadd_pd(r2_1, pab_1, p89_1);

            let p07_0 = _mm256_fmadd_pd(r4_0, p47_0, p03_0);
            let p07_1 = _mm256_fmadd_pd(r4_1, p47_1, p03_1);
            let p0 = _mm256_fmadd_pd(r8_0, p8b_0, p07_0);
            let p1 = _mm256_fmadd_pd(r8_1, p8b_1, p07_1);
            let y0 = _mm256_add_pd(one, _mm256_add_pd(hi0, _mm256_fmsub_pd(r2_0, p0, lo0)));
            let y1 = _mm256_add_pd(one, _mm256_add_pd(hi1, _mm256_fmsub_pd(r2_1, p1, lo1)));

            let hs0 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                _mm256_castpd_si256(sh0),
                bias_1022,
            )));
            let hs1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                _mm256_castpd_si256(sh1),
                bias_1022,
            )));
            let sc0 = _mm256_mul_pd(_mm256_mul_pd(y0, hs0), two);
            let sc1 = _mm256_mul_pd(_mm256_mul_pd(y1, hs1), two);
            let cap0 = _mm256_blendv_pd(sc0, pos_inf, _mm256_cmp_pd::<_CMP_GT_OQ>(x0, exp_max));
            let cap1 = _mm256_blendv_pd(sc1, pos_inf, _mm256_cmp_pd::<_CMP_GT_OQ>(x1, exp_max));
            let res0 = _mm256_blendv_pd(cap0, zero, _mm256_cmp_pd::<_CMP_LT_OQ>(x0, exp_min));
            let res1 = _mm256_blendv_pd(cap1, zero, _mm256_cmp_pd::<_CMP_LT_OQ>(x1, exp_min));
            _mm256_storeu_pd(out.add(i), res0);
            _mm256_storeu_pd(out.add(i + 4), res1);
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = exp_one::<true>(*x.add(i));
        }
        i += 1;
    }
}

/// `out[i] = tanh(x[i])`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn tanh(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; `x` and `out` have equal length.
        unsafe { tanh_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(x: &[f64], out: &mut [f64]) {
            tanh_loop::<true>(x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(x, out) };
            return;
        }
    }
    tanh_loop::<false>(x, out);
}

dispatch!(
    /// `dst[i] += g[i] * (1 - out[i]^2)`, the reverse-mode VJP of [`tanh`].
    add_tanh_grad, add_tanh_grad_loop, (dst: &mut [f64], g: &[f64], out: &[f64])
);
dispatch!(
    /// `dst[i] += g[i] * (2 * x[i])`, the reverse-mode VJP of `x^2`.
    add_square_grad, add_square_grad_loop, (dst: &mut [f64], g: &[f64], x: &[f64])
);
dispatch!(
    /// `dst[i] += g[i] / x[i]` (zero when `g[i] == 0`), the reverse-mode VJP of [`ln`].
    add_ln_grad, add_ln_grad_loop, (dst: &mut [f64], g: &[f64], x: &[f64])
);
dispatch!(
    /// `dst[i] -= g[i] * out[i]^2` (zero when `g[i] == 0`), the reverse-mode VJP of `1 / x`.
    add_recip_grad, add_recip_grad_loop, (dst: &mut [f64], g: &[f64], out: &[f64])
);
dispatch!(
    /// `dst[i] += 0.5 * g[i] / out[i]` (zero when `g[i] == 0 || out[i] == 0`), the reverse-mode
    /// VJP of `sqrt(x)`.
    add_sqrt_grad, add_sqrt_grad_loop, (dst: &mut [f64], g: &[f64], out: &[f64])
);
/// 4-wide AVX2+FMA full-range `exp(x)` (caps `x > EXP_MAX` to `+inf`, flushes `x < EXP_MIN`
/// to `0.0`, and propagates `NaN`).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_4_avx2(x: core::arch::x86_64::__m256d) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::{
        _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_blendv_pd,
        _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd, _mm256_fmsub_pd,
        _mm256_fnmadd_pd, _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_slli_epi64, _mm256_sub_pd,
    };

    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let rmagic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let zero = _mm256_setzero_pd();
    let exp_max = _mm256_set1_pd(EXP_MAX);
    let exp_min = _mm256_set1_pd(EXP_MIN);
    let pos_inf = _mm256_set1_pd(f64::INFINITY);

    let sh = _mm256_fmadd_pd(x, log2_e, rmagic);
    let k = _mm256_sub_pd(sh, rmagic);
    let hi = _mm256_fnmadd_pd(k, ln2_hi, x);
    let lo = _mm256_mul_pd(k, ln2_lo);
    let r = _mm256_sub_pd(hi, lo);
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let r8 = _mm256_mul_pd(r4, r4);
    let p01 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C1), _mm256_set1_pd(EXP_C0));
    let p23 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C3), _mm256_set1_pd(EXP_C2));
    let p45 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C5), _mm256_set1_pd(EXP_C4));
    let p67 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C7), _mm256_set1_pd(EXP_C6));
    let p89 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C9), _mm256_set1_pd(EXP_C8));
    let pab = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C11), _mm256_set1_pd(EXP_C10));
    let p03 = _mm256_fmadd_pd(r2, p23, p01);
    let p47 = _mm256_fmadd_pd(r2, p67, p45);
    let p8b = _mm256_fmadd_pd(r2, pab, p89);
    let p07 = _mm256_fmadd_pd(r4, p47, p03);
    let p = _mm256_fmadd_pd(r8, p8b, p07);
    let v = _mm256_add_pd(one, _mm256_add_pd(hi, _mm256_fmsub_pd(r2, p, lo)));
    let hs = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
        _mm256_castpd_si256(sh),
        _mm256_set1_epi64x(1022),
    )));
    let scaled = _mm256_mul_pd(_mm256_mul_pd(v, hs), two);
    let capped = _mm256_blendv_pd(scaled, pos_inf, _mm256_cmp_pd::<_CMP_GT_OQ>(x, exp_max));
    _mm256_blendv_pd(capped, zero, _mm256_cmp_pd::<_CMP_LT_OQ>(x, exp_min))
}

/// 4-wide AVX2+FMA `exp(y)` for non-positive lanes (`y <= 0.0`, flushing `y < EXP_MIN` to `0.0`
/// and propagating `NaN`).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_nonpos_4_avx2(y: core::arch::x86_64::__m256d) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::{
        _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_blendv_pd, _mm256_castpd_si256,
        _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd, _mm256_fmsub_pd, _mm256_fnmadd_pd,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd, _mm256_slli_epi64,
        _mm256_sub_pd,
    };

    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let rmagic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let zero = _mm256_setzero_pd();
    let exp_min = _mm256_set1_pd(EXP_MIN);

    let sh = _mm256_fmadd_pd(y, log2_e, rmagic);
    let k = _mm256_sub_pd(sh, rmagic);
    let hi = _mm256_fnmadd_pd(k, ln2_hi, y);
    let lo = _mm256_mul_pd(k, ln2_lo);
    let r = _mm256_sub_pd(hi, lo);
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let r8 = _mm256_mul_pd(r4, r4);
    let p01 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C1), _mm256_set1_pd(EXP_C0));
    let p23 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C3), _mm256_set1_pd(EXP_C2));
    let p45 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C5), _mm256_set1_pd(EXP_C4));
    let p67 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C7), _mm256_set1_pd(EXP_C6));
    let p89 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C9), _mm256_set1_pd(EXP_C8));
    let pab = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C11), _mm256_set1_pd(EXP_C10));
    let p03 = _mm256_fmadd_pd(r2, p23, p01);
    let p47 = _mm256_fmadd_pd(r2, p67, p45);
    let p8b = _mm256_fmadd_pd(r2, pab, p89);
    let p07 = _mm256_fmadd_pd(r4, p47, p03);
    let p = _mm256_fmadd_pd(r8, p8b, p07);
    let v = _mm256_add_pd(one, _mm256_add_pd(hi, _mm256_fmsub_pd(r2, p, lo)));
    let hs = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
        _mm256_castpd_si256(sh),
        _mm256_set1_epi64x(1022),
    )));
    let scaled = _mm256_mul_pd(_mm256_mul_pd(v, hs), two);
    _mm256_blendv_pd(scaled, zero, _mm256_cmp_pd::<_CMP_LT_OQ>(y, exp_min))
}

/// 4-wide AVX2+FMA `ln(1 + e)` for `e in [0, 1]` (propagates `NaN`).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn ln_1p_unit_4_avx2(e: core::arch::x86_64::__m256d) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::{
        _CMP_GT_OQ, _mm256_add_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_fmadd_pd,
        _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_sub_pd,
    };

    let thresh = _mm256_set1_pd(core::f64::consts::SQRT_2 - 1.0);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let half = _mm256_set1_pd(0.5);
    let zero = _mm256_setzero_pd();
    let upper = _mm256_cmp_pd::<_CMP_GT_OQ>(e, thresh);
    let f = _mm256_blendv_pd(e, _mm256_mul_pd(half, _mm256_sub_pd(e, one)), upper);
    let k = _mm256_blendv_pd(zero, one, upper);
    let s = _mm256_div_pd(f, _mm256_add_pd(two, f));
    let z = _mm256_mul_pd(s, s);
    let mut p = _mm256_fmadd_pd(
        z,
        _mm256_set1_pd(1.479_819_860_511_658_6e-1),
        _mm256_set1_pd(1.531_383_769_920_937_3e-1),
    );
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(1.818_357_216_161_805e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(2.222_219_843_214_978_4e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(2.857_142_874_366_239e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(3.999_999_999_940_942e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(6.666_666_666_666_735e-1));
    let hsq = _mm256_mul_pd(_mm256_mul_pd(half, f), f);
    let r = _mm256_add_pd(
        _mm256_mul_pd(s, _mm256_add_pd(hsq, _mm256_mul_pd(z, p))),
        _mm256_mul_pd(k, _mm256_set1_pd(LN2_LO)),
    );
    _mm256_sub_pd(
        _mm256_mul_pd(k, _mm256_set1_pd(LN2_HI)),
        _mm256_sub_pd(_mm256_sub_pd(hsq, r), f),
    )
}

dispatch!(
    /// `out[i] = 1 / (1 + exp(-x[i]))` and its cancellation-free derivative
    /// `deriv[i] = exp(-|x[i]|) / (1 + exp(-|x[i]|))^2`.
    sigmoid, sigmoid_loop, (x: &[f64], out: &mut [f64], deriv: &mut [f64])
);

dispatch!(
    /// `out[i] = erfc(x[i])`.
    erfc, erfc_loop, (x: &[f64], out: &mut [f64])
);

/// `out[i] = erf(x[i])` (2×4 unrolled AVX2+FMA fast path for `|x| < 4` on `x86_64`).
///
/// # Panics
/// Panics if the slices differ in length.
pub fn erf(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { erf_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(x: &[f64], out: &mut [f64]) {
            erf_loop::<true>(x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(x, out) };
            return;
        }
    }
    erf_loop::<false>(x, out);
}

/// 2×4 unrolled AVX2+FMA `erf` with branch-masked small-`|x|` (`< 0.5`) and `erfcx` (`[0.5, 4)`)
/// fast paths, falling back elementwise to [`erf_one`] outside `|x| < 4` or for `NaN`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn erf_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_LT_OQ, _mm256_and_pd, _mm256_blendv_pd, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_div_pd, _mm256_fmadd_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_or_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64.cast_signed()));
    let sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let four = _mm256_set1_pd(4.0);
    let half = _mm256_set1_pd(0.5);
    let neg_half = _mm256_set1_pd(-0.5);
    let one = _mm256_set1_pd(1.0);
    let zero = _mm256_setzero_pd();

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds and AVX2+FMA is active.
        unsafe {
            let x0 = _mm256_loadu_pd(x.add(i));
            let x1 = _mm256_loadu_pd(x.add(i + 4));
            let z0 = _mm256_and_pd(x0, abs_mask);
            let z1 = _mm256_and_pd(x1, abs_mask);
            let ok = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_LT_OQ>(z0, four),
                _mm256_cmp_pd::<_CMP_LT_OQ>(z1, four),
            );
            if _mm256_movemask_pd(ok) == 0b1111 {
                let sm0 = _mm256_cmp_pd::<_CMP_LT_OQ>(z0, half);
                let sm1 = _mm256_cmp_pd::<_CMP_LT_OQ>(z1, half);
                let m0 = _mm256_movemask_pd(sm0);
                let m1 = _mm256_movemask_pd(sm1);
                let z2_0 = _mm256_mul_pd(z0, z0);
                let z2_1 = _mm256_mul_pd(z1, z1);
                let z4_0 = _mm256_mul_pd(z2_0, z2_0);
                let z4_1 = _mm256_mul_pd(z2_1, z2_1);

                let (s_res0, s_res1) = if (m0 | m1) != 0 {
                    let p01_0 = _mm256_fmadd_pd(
                        z2_0,
                        _mm256_set1_pd(ERF_SMALL_P[1]),
                        _mm256_set1_pd(ERF_SMALL_P[0]),
                    );
                    let p01_1 = _mm256_fmadd_pd(
                        z2_1,
                        _mm256_set1_pd(ERF_SMALL_P[1]),
                        _mm256_set1_pd(ERF_SMALL_P[0]),
                    );
                    let p23_0 = _mm256_fmadd_pd(
                        z2_0,
                        _mm256_set1_pd(ERF_SMALL_P[3]),
                        _mm256_set1_pd(ERF_SMALL_P[2]),
                    );
                    let p23_1 = _mm256_fmadd_pd(
                        z2_1,
                        _mm256_set1_pd(ERF_SMALL_P[3]),
                        _mm256_set1_pd(ERF_SMALL_P[2]),
                    );
                    let p45_0 = _mm256_fmadd_pd(
                        z2_0,
                        _mm256_set1_pd(ERF_SMALL_P[5]),
                        _mm256_set1_pd(ERF_SMALL_P[4]),
                    );
                    let p45_1 = _mm256_fmadd_pd(
                        z2_1,
                        _mm256_set1_pd(ERF_SMALL_P[5]),
                        _mm256_set1_pd(ERF_SMALL_P[4]),
                    );
                    let p67_0 = _mm256_fmadd_pd(
                        z2_0,
                        _mm256_set1_pd(ERF_SMALL_P[7]),
                        _mm256_set1_pd(ERF_SMALL_P[6]),
                    );
                    let p67_1 = _mm256_fmadd_pd(
                        z2_1,
                        _mm256_set1_pd(ERF_SMALL_P[7]),
                        _mm256_set1_pd(ERF_SMALL_P[6]),
                    );
                    let p03_0 = _mm256_fmadd_pd(z4_0, p23_0, p01_0);
                    let p03_1 = _mm256_fmadd_pd(z4_1, p23_1, p01_1);
                    let p47_0 = _mm256_fmadd_pd(z4_0, p67_0, p45_0);
                    let p47_1 = _mm256_fmadd_pd(z4_1, p67_1, p45_1);
                    let z8_0 = _mm256_mul_pd(z4_0, z4_0);
                    let z8_1 = _mm256_mul_pd(z4_1, z4_1);
                    (
                        _mm256_mul_pd(z0, _mm256_fmadd_pd(z8_0, p47_0, p03_0)),
                        _mm256_mul_pd(z1, _mm256_fmadd_pd(z8_1, p47_1, p03_1)),
                    )
                } else {
                    (zero, zero)
                };

                let (l_res0, l_res1) = if (m0 & m1) == 0b1111 {
                    (zero, zero)
                } else {
                    let z8_0 = _mm256_mul_pd(z4_0, z4_0);
                    let z8_1 = _mm256_mul_pd(z4_1, z4_1);
                    let p0 = _mm256_fmadd_pd(
                        z8_0,
                        _mm256_set1_pd(ERFCX_A_P[8]),
                        _mm256_fmadd_pd(
                            z4_0,
                            _mm256_fmadd_pd(
                                z2_0,
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_P[7]),
                                    _mm256_set1_pd(ERFCX_A_P[6]),
                                ),
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_P[5]),
                                    _mm256_set1_pd(ERFCX_A_P[4]),
                                ),
                            ),
                            _mm256_fmadd_pd(
                                z2_0,
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_P[3]),
                                    _mm256_set1_pd(ERFCX_A_P[2]),
                                ),
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_P[1]),
                                    _mm256_set1_pd(ERFCX_A_P[0]),
                                ),
                            ),
                        ),
                    );
                    let p1 = _mm256_fmadd_pd(
                        z8_1,
                        _mm256_set1_pd(ERFCX_A_P[8]),
                        _mm256_fmadd_pd(
                            z4_1,
                            _mm256_fmadd_pd(
                                z2_1,
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_P[7]),
                                    _mm256_set1_pd(ERFCX_A_P[6]),
                                ),
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_P[5]),
                                    _mm256_set1_pd(ERFCX_A_P[4]),
                                ),
                            ),
                            _mm256_fmadd_pd(
                                z2_1,
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_P[3]),
                                    _mm256_set1_pd(ERFCX_A_P[2]),
                                ),
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_P[1]),
                                    _mm256_set1_pd(ERFCX_A_P[0]),
                                ),
                            ),
                        ),
                    );
                    let q0 = _mm256_fmadd_pd(
                        z8_0,
                        _mm256_set1_pd(ERFCX_A_Q[8]),
                        _mm256_fmadd_pd(
                            z4_0,
                            _mm256_fmadd_pd(
                                z2_0,
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_Q[7]),
                                    _mm256_set1_pd(ERFCX_A_Q[6]),
                                ),
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_Q[5]),
                                    _mm256_set1_pd(ERFCX_A_Q[4]),
                                ),
                            ),
                            _mm256_fmadd_pd(
                                z2_0,
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_Q[3]),
                                    _mm256_set1_pd(ERFCX_A_Q[2]),
                                ),
                                _mm256_fmadd_pd(
                                    z0,
                                    _mm256_set1_pd(ERFCX_A_Q[1]),
                                    _mm256_set1_pd(ERFCX_A_Q[0]),
                                ),
                            ),
                        ),
                    );
                    let q1 = _mm256_fmadd_pd(
                        z8_1,
                        _mm256_set1_pd(ERFCX_A_Q[8]),
                        _mm256_fmadd_pd(
                            z4_1,
                            _mm256_fmadd_pd(
                                z2_1,
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_Q[7]),
                                    _mm256_set1_pd(ERFCX_A_Q[6]),
                                ),
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_Q[5]),
                                    _mm256_set1_pd(ERFCX_A_Q[4]),
                                ),
                            ),
                            _mm256_fmadd_pd(
                                z2_1,
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_Q[3]),
                                    _mm256_set1_pd(ERFCX_A_Q[2]),
                                ),
                                _mm256_fmadd_pd(
                                    z1,
                                    _mm256_set1_pd(ERFCX_A_Q[1]),
                                    _mm256_set1_pd(ERFCX_A_Q[0]),
                                ),
                            ),
                        ),
                    );
                    let e0 = _mm256_div_pd(p0, q0);
                    let e1 = _mm256_div_pd(p1, q1);
                    let z2_lo0 = _mm256_fmsub_pd(z0, z0, z2_0);
                    let z2_lo1 = _mm256_fmsub_pd(z1, z1, z2_1);
                    let h0 = exp_nonpos_4_avx2(_mm256_mul_pd(neg_half, z2_0));
                    let h1 = exp_nonpos_4_avx2(_mm256_mul_pd(neg_half, z2_1));
                    let r0 = _mm256_mul_pd(
                        _mm256_mul_pd(_mm256_mul_pd(h0, e0), _mm256_sub_pd(one, z2_lo0)),
                        h0,
                    );
                    let r1 = _mm256_mul_pd(
                        _mm256_mul_pd(_mm256_mul_pd(h1, e1), _mm256_sub_pd(one, z2_lo1)),
                        h1,
                    );
                    (_mm256_sub_pd(one, r0), _mm256_sub_pd(one, r1))
                };

                let mag0 = _mm256_blendv_pd(l_res0, s_res0, sm0);
                let mag1 = _mm256_blendv_pd(l_res1, s_res1, sm1);
                _mm256_storeu_pd(out.add(i), _mm256_or_pd(mag0, _mm256_and_pd(x0, sign_mask)));
                _mm256_storeu_pd(
                    out.add(i + 4),
                    _mm256_or_pd(mag1, _mm256_and_pd(x1, sign_mask)),
                );
            } else {
                for k in 0..8 {
                    *out.add(i + k) = erf_one::<true>(*x.add(i + k));
                }
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = erf_one::<true>(*x.add(i));
        }
        i += 1;
    }
}

/// `out[i] = ln Phi(x[i])`, accurate to `< 1e-13` relative error across the full domain.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn normal_lcdf(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if x.len() >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime check confirmed AVX2 + FMA; `x` and `out` have equal length.
        unsafe { normal_lcdf_avx2::<false>(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(x: &[f64], out: &mut [f64]) {
            normal_lcdf_loop::<true>(x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(x, out) };
            return;
        }
    }
    normal_lcdf_loop::<false>(x, out);
}

/// `out[i] = ln(1 - Phi(x[i])) = ln Phi(-x[i])`, accurate to `< 1e-13` relative error.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn normal_lccdf(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if x.len() >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime check confirmed AVX2 + FMA; `x` and `out` have equal length.
        unsafe { normal_lcdf_avx2::<true>(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(x: &[f64], out: &mut [f64]) {
            normal_lccdf_loop::<true>(x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(x, out) };
            return;
        }
    }
    normal_lccdf_loop::<false>(x, out);
}
/// `dst[i] += g[i] * phi(x[i]) / Phi(x[i])`, given `out[i] = ln Phi(x[i])`.
pub fn add_normal_lcdf_grad(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        let n = dst.len().min(g.len()).min(x.len()).min(out.len());
        if n >= 8
            && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
                || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
        {
            // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; `n` bounds all 4 pointers.
            unsafe {
                add_normal_lcdf_grad_avx2(
                    dst.as_mut_ptr(),
                    g.as_ptr(),
                    x.as_ptr(),
                    out.as_ptr(),
                    n,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
            add_normal_lcdf_grad_loop::<true>(dst, g, x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(dst, g, x, out) };
            return;
        }
    }
    add_normal_lcdf_grad_loop::<false>(dst, g, x, out);
}

/// 2×4 unrolled AVX2+FMA `dst[i] += g[i] * phi(x[i]) / Phi(x[i])`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn add_normal_lcdf_grad_avx2(
    dst: *mut f64,
    g: *const f64,
    x: *const f64,
    out: *const f64,
    n: usize,
) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_LT_OQ, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };

    let zero = _mm256_setzero_pd();
    let neg_half = _mm256_set1_pd(-0.5);
    let neg_half_ln_2pi = _mm256_set1_pd(-HALF_LN_2PI);
    let neg_1e4 = _mm256_set1_pd(-1e4);

    let mut i = 0_usize;
    while i.checked_add(8).is_some_and(|end| end <= n) {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds and AVX2+FMA is active.
        unsafe {
            let g0 = _mm256_loadu_pd(g.add(i));
            let g1 = _mm256_loadu_pd(g.add(i + 4));
            let z0 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g0, zero);
            let z1 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g1, zero);
            let zm = _mm256_movemask_pd(z0) | (_mm256_movemask_pd(z1) << 4);
            if zm != 0xff {
                let x0 = _mm256_loadu_pd(x.add(i));
                let x1 = _mm256_loadu_pd(x.add(i + 4));
                let t0 = _mm256_andnot_pd(z0, _mm256_cmp_pd::<_CMP_LT_OQ>(x0, neg_1e4));
                let t1 = _mm256_andnot_pd(z1, _mm256_cmp_pd::<_CMP_LT_OQ>(x1, neg_1e4));
                if (_mm256_movemask_pd(t0) | _mm256_movemask_pd(t1)) == 0 {
                    let o0 = _mm256_loadu_pd(out.add(i));
                    let o1 = _mm256_loadu_pd(out.add(i + 4));
                    let arg0 = _mm256_fmadd_pd(
                        _mm256_mul_pd(neg_half, x0),
                        x0,
                        _mm256_sub_pd(neg_half_ln_2pi, o0),
                    );
                    let arg1 = _mm256_fmadd_pd(
                        _mm256_mul_pd(neg_half, x1),
                        x1,
                        _mm256_sub_pd(neg_half_ln_2pi, o1),
                    );
                    let r0 = exp_4_avx2(arg0);
                    let r1 = exp_4_avx2(arg1);
                    let d0 = _mm256_loadu_pd(dst.add(i));
                    let d1 = _mm256_loadu_pd(dst.add(i + 4));
                    let u0 = _mm256_fmadd_pd(g0, r0, d0);
                    let u1 = _mm256_fmadd_pd(g1, r1, d1);
                    if zm == 0 {
                        _mm256_storeu_pd(dst.add(i), u0);
                        _mm256_storeu_pd(dst.add(i + 4), u1);
                    } else {
                        _mm256_storeu_pd(dst.add(i), _mm256_blendv_pd(u0, d0, z0));
                        _mm256_storeu_pd(dst.add(i + 4), _mm256_blendv_pd(u1, d1, z1));
                    }
                } else {
                    add_normal_lcdf_grad_loop::<true>(
                        core::slice::from_raw_parts_mut(dst.add(i), 8),
                        core::slice::from_raw_parts(g.add(i), 8),
                        core::slice::from_raw_parts(x.add(i), 8),
                        core::slice::from_raw_parts(out.add(i), 8),
                    );
                }
            }
        }
        i += 8;
    }
    if i < n {
        let rem = n - i;
        // SAFETY: `i + rem == n`, so tail slices are in bounds.
        unsafe {
            add_normal_lcdf_grad_loop::<true>(
                core::slice::from_raw_parts_mut(dst.add(i), rem),
                core::slice::from_raw_parts(g.add(i), rem),
                core::slice::from_raw_parts(x.add(i), rem),
                core::slice::from_raw_parts(out.add(i), rem),
            );
        }
    }
}

/// `dst[i] -= g[i] * phi(x[i]) / (1 - Phi(x[i]))`, given `out[i] = ln(1 - Phi(x[i]))`.
pub fn add_normal_lccdf_grad(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        let n = dst.len().min(g.len()).min(x.len()).min(out.len());
        if n >= 8
            && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
                || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
        {
            // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; `n` bounds all 4 pointers.
            unsafe {
                add_normal_lccdf_grad_avx2(
                    dst.as_mut_ptr(),
                    g.as_ptr(),
                    x.as_ptr(),
                    out.as_ptr(),
                    n,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
            add_normal_lccdf_grad_loop::<true>(dst, g, x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(dst, g, x, out) };
            return;
        }
    }
    add_normal_lccdf_grad_loop::<false>(dst, g, x, out);
}

/// 2×4 unrolled AVX2+FMA `dst[i] -= g[i] * phi(x[i]) / (1 - Phi(x[i]))`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn add_normal_lccdf_grad_avx2(
    dst: *mut f64,
    g: *const f64,
    x: *const f64,
    out: *const f64,
    n: usize,
) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GT_OQ, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let zero = _mm256_setzero_pd();
    let neg_half = _mm256_set1_pd(-0.5);
    let neg_half_ln_2pi = _mm256_set1_pd(-HALF_LN_2PI);
    let pos_1e4 = _mm256_set1_pd(1e4);

    let mut i = 0_usize;
    while i.checked_add(8).is_some_and(|end| end <= n) {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds and AVX2+FMA is active.
        unsafe {
            let g0 = _mm256_loadu_pd(g.add(i));
            let g1 = _mm256_loadu_pd(g.add(i + 4));
            let z0 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g0, zero);
            let z1 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g1, zero);
            let zm = _mm256_movemask_pd(z0) | (_mm256_movemask_pd(z1) << 4);
            if zm != 0xff {
                let x0 = _mm256_loadu_pd(x.add(i));
                let x1 = _mm256_loadu_pd(x.add(i + 4));
                let t0 = _mm256_andnot_pd(z0, _mm256_cmp_pd::<_CMP_GT_OQ>(x0, pos_1e4));
                let t1 = _mm256_andnot_pd(z1, _mm256_cmp_pd::<_CMP_GT_OQ>(x1, pos_1e4));
                if (_mm256_movemask_pd(t0) | _mm256_movemask_pd(t1)) == 0 {
                    let o0 = _mm256_loadu_pd(out.add(i));
                    let o1 = _mm256_loadu_pd(out.add(i + 4));
                    let arg0 = _mm256_fmadd_pd(
                        _mm256_mul_pd(neg_half, x0),
                        x0,
                        _mm256_sub_pd(neg_half_ln_2pi, o0),
                    );
                    let arg1 = _mm256_fmadd_pd(
                        _mm256_mul_pd(neg_half, x1),
                        x1,
                        _mm256_sub_pd(neg_half_ln_2pi, o1),
                    );
                    let r0 = exp_4_avx2(arg0);
                    let r1 = exp_4_avx2(arg1);
                    let d0 = _mm256_loadu_pd(dst.add(i));
                    let d1 = _mm256_loadu_pd(dst.add(i + 4));
                    let u0 = _mm256_fnmadd_pd(g0, r0, d0);
                    let u1 = _mm256_fnmadd_pd(g1, r1, d1);
                    if zm == 0 {
                        _mm256_storeu_pd(dst.add(i), u0);
                        _mm256_storeu_pd(dst.add(i + 4), u1);
                    } else {
                        _mm256_storeu_pd(dst.add(i), _mm256_blendv_pd(u0, d0, z0));
                        _mm256_storeu_pd(dst.add(i + 4), _mm256_blendv_pd(u1, d1, z1));
                    }
                } else {
                    add_normal_lccdf_grad_loop::<true>(
                        core::slice::from_raw_parts_mut(dst.add(i), 8),
                        core::slice::from_raw_parts(g.add(i), 8),
                        core::slice::from_raw_parts(x.add(i), 8),
                        core::slice::from_raw_parts(out.add(i), 8),
                    );
                }
            }
        }
        i += 8;
    }
    if i < n {
        let rem = n - i;
        // SAFETY: `i + rem == n`, so tail slices are in bounds.
        unsafe {
            add_normal_lccdf_grad_loop::<true>(
                core::slice::from_raw_parts_mut(dst.add(i), rem),
                core::slice::from_raw_parts(g.add(i), rem),
                core::slice::from_raw_parts(x.add(i), rem),
                core::slice::from_raw_parts(out.add(i), rem),
            );
        }
    }
}
/// `dst[i] += g[i] * (2 / sqrt(pi)) * exp(-x[i]^2)` (preserving `g[i] == 0 => +0` even for NaN `x`).
///
/// # Panics
/// Panics if the slices differ in length.
pub fn add_erf_grad(dst: &mut [f64], g: &[f64], x: &[f64]) {
    assert_eq!(dst.len(), g.len());
    assert_eq!(dst.len(), x.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if dst.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { add_erf_grad_avx2(dst.as_mut_ptr(), g.as_ptr(), x.as_ptr(), dst.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(dst: &mut [f64], g: &[f64], x: &[f64]) {
            add_erf_grad_loop::<true>(dst, g, x);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(dst, g, x) };
            return;
        }
    }
    add_erf_grad_loop::<false>(dst, g, x);
}

/// 2×4 unrolled AVX2+FMA `dst[i] += g[i] * (2 / sqrt(pi)) * exp(-x[i]^2)`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn add_erf_grad_avx2(dst: *mut f64, g: *const f64, x: *const f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _mm256_blendv_pd, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd, _mm256_xor_pd,
    };

    let zero = _mm256_setzero_pd();
    let sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let scale = _mm256_set1_pd(core::f64::consts::FRAC_2_SQRT_PI);

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds and AVX2+FMA is active.
        unsafe {
            let g0 = _mm256_loadu_pd(g.add(i));
            let g1 = _mm256_loadu_pd(g.add(i + 4));
            let z0 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g0, zero);
            let z1 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g1, zero);
            let zm = _mm256_movemask_pd(z0) | (_mm256_movemask_pd(z1) << 4);
            if zm != 0xff {
                let x0 = _mm256_blendv_pd(_mm256_loadu_pd(x.add(i)), zero, z0);
                let x1 = _mm256_blendv_pd(_mm256_loadu_pd(x.add(i + 4)), zero, z1);
                let e0 = exp_nonpos_4_avx2(_mm256_xor_pd(_mm256_mul_pd(x0, x0), sign_mask));
                let e1 = exp_nonpos_4_avx2(_mm256_xor_pd(_mm256_mul_pd(x1, x1), sign_mask));
                let d0 = _mm256_loadu_pd(dst.add(i));
                let d1 = _mm256_loadu_pd(dst.add(i + 4));
                let u0 = _mm256_fmadd_pd(g0, _mm256_mul_pd(scale, e0), d0);
                let u1 = _mm256_fmadd_pd(g1, _mm256_mul_pd(scale, e1), d1);
                if zm == 0 {
                    _mm256_storeu_pd(dst.add(i), u0);
                    _mm256_storeu_pd(dst.add(i + 4), u1);
                } else {
                    _mm256_storeu_pd(dst.add(i), _mm256_blendv_pd(u0, d0, z0));
                    _mm256_storeu_pd(dst.add(i + 4), _mm256_blendv_pd(u1, d1, z1));
                }
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let gi = *g.add(i);
            if gi != 0.0 {
                let xi = *x.add(i);
                let deriv = core::f64::consts::FRAC_2_SQRT_PI * exp_one::<true>(-(xi * xi));
                *dst.add(i) = madd::<true>(gi, deriv, *dst.add(i));
            }
        }
        i += 1;
    }
}
dispatch!(
    /// `dst[i] += g[i] * sign(x[i])` (with `sign(0) = 0`).
    add_abs_grad, add_abs_grad_loop, (dst: &mut [f64], g: &[f64], x: &[f64])
);

/// `out[i] = hypot(a[i], b[i])`, overflow/underflow-safe with an AVX2+FMA fast path for
/// normal-range inputs.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn hypot(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if a.len() >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime check confirmed AVX2 + FMA; slices have equal length.
        unsafe { hypot_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(a: &[f64], b: &[f64], out: &mut [f64]) {
            hypot_loop::<true>(a, b, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(a, b, out) };
            return;
        }
    }
    hypot_loop::<false>(a, b, out);
}

/// Reverse-mode VJP of [`hypot`]: `ga[i] += g[i] * a[i] / out[i]`, `gb[i] += g[i] * b[i] / out[i]`
/// with overflow/underflow-safe scaling for extreme values and a 2×4 AVX2+FMA fast path on `x86_64`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn hypot_grad(a: &[f64], b: &[f64], out: &[f64], g: &[f64], ga: &mut [f64], gb: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    assert_eq!(a.len(), g.len());
    assert_eq!(a.len(), ga.len());
    assert_eq!(a.len(), gb.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if a.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe {
            hypot_grad_avx2(
                a.as_ptr(),
                b.as_ptr(),
                out.as_ptr(),
                g.as_ptr(),
                ga.as_mut_ptr(),
                gb.as_mut_ptr(),
                a.len(),
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(a: &[f64], b: &[f64], out: &[f64], g: &[f64], ga: &mut [f64], gb: &mut [f64]) {
            hypot_grad_loop::<true>(a, b, out, g, ga, gb);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(a, b, out, g, ga, gb) };
            return;
        }
    }
    hypot_grad_loop::<false>(a, b, out, g, ga, gb);
}

/// 2×4 unrolled AVX2+FMA `hypot_grad` with normal-range fast path and exact `g == 0` masking.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
unsafe fn hypot_grad_avx2(
    a: *const f64,
    b: *const f64,
    out: *const f64,
    g: *const f64,
    ga: *mut f64,
    gb: *mut f64,
    n: usize,
) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _mm256_and_pd, _mm256_blendv_pd, _mm256_cmp_pd,
        _mm256_div_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd,
    };

    let zero = _mm256_setzero_pd();
    let lo = _mm256_set1_pd(1e-150);
    let hi = _mm256_set1_pd(1e150);
    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so all loads/stores at `i..i+8` are in bounds.
        unsafe {
            let o0 = _mm256_loadu_pd(out.add(i));
            let o1 = _mm256_loadu_pd(out.add(i + 4));
            let ok0 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(o0, lo),
                _mm256_cmp_pd::<_CMP_LT_OQ>(o0, hi),
            );
            let ok1 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(o1, lo),
                _mm256_cmp_pd::<_CMP_LT_OQ>(o1, hi),
            );
            if _mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) == 0b1111 {
                let g0 = _mm256_loadu_pd(g.add(i));
                let g1 = _mm256_loadu_pd(g.add(i + 4));
                let z0 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g0, zero);
                let z1 = _mm256_cmp_pd::<_CMP_EQ_OQ>(g1, zero);
                let zm = _mm256_movemask_pd(z0) | (_mm256_movemask_pd(z1) << 4);
                if zm != 0xff {
                    let s0 = _mm256_div_pd(g0, o0);
                    let s1 = _mm256_div_pd(g1, o1);
                    let a0 = _mm256_loadu_pd(a.add(i));
                    let a1 = _mm256_loadu_pd(a.add(i + 4));
                    let b0 = _mm256_loadu_pd(b.add(i));
                    let b1 = _mm256_loadu_pd(b.add(i + 4));
                    let ga0 = _mm256_loadu_pd(ga.add(i));
                    let ga1 = _mm256_loadu_pd(ga.add(i + 4));
                    let gb0 = _mm256_loadu_pd(gb.add(i));
                    let gb1 = _mm256_loadu_pd(gb.add(i + 4));
                    let na0 = _mm256_fmadd_pd(s0, a0, ga0);
                    let na1 = _mm256_fmadd_pd(s1, a1, ga1);
                    let nb0 = _mm256_fmadd_pd(s0, b0, gb0);
                    let nb1 = _mm256_fmadd_pd(s1, b1, gb1);
                    if zm == 0 {
                        _mm256_storeu_pd(ga.add(i), na0);
                        _mm256_storeu_pd(ga.add(i + 4), na1);
                        _mm256_storeu_pd(gb.add(i), nb0);
                        _mm256_storeu_pd(gb.add(i + 4), nb1);
                    } else {
                        _mm256_storeu_pd(ga.add(i), _mm256_blendv_pd(na0, ga0, z0));
                        _mm256_storeu_pd(ga.add(i + 4), _mm256_blendv_pd(na1, ga1, z1));
                        _mm256_storeu_pd(gb.add(i), _mm256_blendv_pd(nb0, gb0, z0));
                        _mm256_storeu_pd(gb.add(i + 4), _mm256_blendv_pd(nb1, gb1, z1));
                    }
                }
            } else {
                hypot_grad_loop::<true>(
                    core::slice::from_raw_parts(a.add(i), 8),
                    core::slice::from_raw_parts(b.add(i), 8),
                    core::slice::from_raw_parts(out.add(i), 8),
                    core::slice::from_raw_parts(g.add(i), 8),
                    core::slice::from_raw_parts_mut(ga.add(i), 8),
                    core::slice::from_raw_parts_mut(gb.add(i), 8),
                );
            }
        }
        i += 8;
    }
    if i < n {
        let rem = n - i;
        // SAFETY: `i + rem == n`, so all tail slices are in bounds and non-overlapping.
        unsafe {
            hypot_grad_loop::<true>(
                core::slice::from_raw_parts(a.add(i), rem),
                core::slice::from_raw_parts(b.add(i), rem),
                core::slice::from_raw_parts(out.add(i), rem),
                core::slice::from_raw_parts(g.add(i), rem),
                core::slice::from_raw_parts_mut(ga.add(i), rem),
                core::slice::from_raw_parts_mut(gb.add(i), rem),
            );
        }
    }
}

/// 2×4 unrolled AVX2+FMA `hypot` with a normal-range fast path.
///
/// Whenever all 8 lanes have `max(|a|, |b|) == 0` or `in [1e-150, 1e150]`, computes
/// `sqrt(fma(a, a, b * b))` directly in two 4-wide registers. Any block containing extreme
/// magnitudes, infinities, or NaNs falls back elementwise to [`hypot_one`].
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hypot_avx2(a: *const f64, b: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LE_OQ, _CMP_UNORD_Q, _mm256_and_pd, _mm256_blendv_pd,
        _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_max_pd,
        _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_pd, _mm256_set1_epi64x, _mm256_set1_pd,
        _mm256_sqrt_pd, _mm256_storeu_pd,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64.cast_signed()));
    let zero = _mm256_set1_pd(0.0);
    let lo = _mm256_set1_pd(1e-150);
    let hi = _mm256_set1_pd(1e150);

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds.
        unsafe {
            let a0 = _mm256_loadu_pd(a.add(i));
            let a1 = _mm256_loadu_pd(a.add(i + 4));
            let b0 = _mm256_loadu_pd(b.add(i));
            let b1 = _mm256_loadu_pd(b.add(i + 4));
            let aa0 = _mm256_and_pd(a0, abs_mask);
            let aa1 = _mm256_and_pd(a1, abs_mask);
            let ab0 = _mm256_and_pd(b0, abs_mask);
            let ab1 = _mm256_and_pd(b1, abs_mask);
            // NaN-propagating max so a NaN in `a` never takes the fast path asymmetrically.
            let m0 = _mm256_blendv_pd(
                _mm256_max_pd(aa0, ab0),
                aa0,
                _mm256_cmp_pd::<_CMP_UNORD_Q>(aa0, aa0),
            );
            let m1 = _mm256_blendv_pd(
                _mm256_max_pd(aa1, ab1),
                aa1,
                _mm256_cmp_pd::<_CMP_UNORD_Q>(aa1, aa1),
            );
            let ok0 = _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_EQ_OQ>(m0, zero),
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(m0, lo),
                    _mm256_cmp_pd::<_CMP_LE_OQ>(m0, hi),
                ),
            );
            let ok1 = _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_EQ_OQ>(m1, zero),
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(m1, lo),
                    _mm256_cmp_pd::<_CMP_LE_OQ>(m1, hi),
                ),
            );
            if _mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) == 0b1111 {
                let s0 = _mm256_sqrt_pd(_mm256_fmadd_pd(a0, a0, _mm256_mul_pd(b0, b0)));
                let s1 = _mm256_sqrt_pd(_mm256_fmadd_pd(a1, a1, _mm256_mul_pd(b1, b1)));
                _mm256_storeu_pd(out.add(i), s0);
                _mm256_storeu_pd(out.add(i + 4), s1);
            } else {
                for k in 0..8 {
                    *out.add(i + k) = hypot_one::<true>(*a.add(i + k), *b.add(i + k));
                }
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = hypot_one::<true>(*a.add(i), *b.add(i));
        }
        i += 1;
    }
}

/// 2×4 unrolled AVX2+FMA `normal_lcdf` with a branch-free fast path for `|x| < 5.656` (`z < 4`).
///
/// Interleaves two 4-wide Estrin rational `erfcx` evaluations and finishes each lane via
/// `ln_1m_half(0.5 * exp(-z^2) * erfcx(z))` (for `x >= 0`) or `-ln(2) + ln(erfcx(z)) - 0.5*x^2`
/// (for `x < 0`), skipping the unused side whenever all 8 lanes share a sign. Any block with a
/// lane outside `|x| < 5.656` or non-finite falls back elementwise to [`normal_lcdf_one`].
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn normal_lcdf_avx2<const NEG: bool>(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        __m256d, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd,
        _mm256_and_pd, _mm256_and_si256, _mm256_blendv_pd, _mm256_castpd_si256,
        _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_fmsub_pd,
        _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_si256,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_slli_epi64, _mm256_srli_epi64, _mm256_storeu_pd,
        _mm256_sub_epi64, _mm256_sub_pd, _mm256_xor_pd,
    };

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn exp_neg_half_vec(y: __m256d) -> __m256d {
        // Exact degree-13 Estrin Taylor polynomial matching `exp_one::<true>` bit-for-bit on
        // `y in [-8.0, 0.0]` (never overflows/underflows, zero `vdivpd`).
        let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
        let rmagic = _mm256_set1_pd(ROUND_MAGIC);
        let ln2_hi = _mm256_set1_pd(LN2_HI);
        let ln2_lo = _mm256_set1_pd(LN2_LO);
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let sh = _mm256_fmadd_pd(y, log2_e, rmagic);
        let k = _mm256_sub_pd(sh, rmagic);
        let hi = _mm256_fnmadd_pd(k, ln2_hi, y);
        let lo = _mm256_mul_pd(k, ln2_lo);
        let r = _mm256_sub_pd(hi, lo);
        let r2 = _mm256_mul_pd(r, r);
        let r4 = _mm256_mul_pd(r2, r2);
        let r8 = _mm256_mul_pd(r4, r4);
        let p01 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C1), _mm256_set1_pd(EXP_C0));
        let p23 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C3), _mm256_set1_pd(EXP_C2));
        let p45 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C5), _mm256_set1_pd(EXP_C4));
        let p67 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C7), _mm256_set1_pd(EXP_C6));
        let p89 = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C9), _mm256_set1_pd(EXP_C8));
        let pab = _mm256_fmadd_pd(r, _mm256_set1_pd(EXP_C11), _mm256_set1_pd(EXP_C10));
        let p03 = _mm256_fmadd_pd(r2, p23, p01);
        let p47 = _mm256_fmadd_pd(r2, p67, p45);
        let p8b = _mm256_fmadd_pd(r2, pab, p89);
        let p07 = _mm256_fmadd_pd(r4, p47, p03);
        let p = _mm256_fmadd_pd(r8, p8b, p07);
        let q = _mm256_fmsub_pd(r2, p, lo);
        let v = _mm256_add_pd(one, _mm256_add_pd(hi, q));
        let half_scale = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
            _mm256_castpd_si256(sh),
            _mm256_set1_epi64x(1022),
        )));
        _mm256_mul_pd(_mm256_mul_pd(v, half_scale), two)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn ln_reduced_vec(k: __m256d, f: __m256d) -> __m256d {
        let two = _mm256_set1_pd(2.0);
        let half = _mm256_set1_pd(0.5);
        let ln2_hi = _mm256_set1_pd(LN2_HI);
        let ln2_lo = _mm256_set1_pd(LN2_LO);
        let s = _mm256_div_pd(f, _mm256_add_pd(two, f));
        let z = _mm256_mul_pd(s, s);
        let mut p = _mm256_fmadd_pd(
            z,
            _mm256_set1_pd(1.479_819_860_511_658_6e-1),
            _mm256_set1_pd(1.531_383_769_920_937_3e-1),
        );
        p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(1.818_357_216_161_805e-1));
        p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(2.222_219_843_214_978_4e-1));
        p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(2.857_142_874_366_239e-1));
        p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(3.999_999_999_940_942e-1));
        p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(6.666_666_666_666_735e-1));
        let hsq = _mm256_mul_pd(_mm256_mul_pd(half, f), f);
        let r = _mm256_add_pd(
            _mm256_mul_pd(s, _mm256_add_pd(hsq, _mm256_mul_pd(z, p))),
            _mm256_mul_pd(k, ln2_lo),
        );
        _mm256_sub_pd(
            _mm256_mul_pd(k, ln2_hi),
            _mm256_sub_pd(_mm256_sub_pd(hsq, r), f),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn ln_normal_pos_vec(y: __m256d) -> __m256d {
        let sqrt_half_bits = _mm256_set1_epi64x(0x3fe6_a09e_667f_3bcd_u64.cast_signed());
        let bias_1024 = _mm256_set1_epi64x((1024_u64 << 52).cast_signed());
        let exp_magic_i = _mm256_set1_epi64x(0x4330_0000_0000_0000_u64.cast_signed());
        let exp_magic_f = _mm256_set1_pd(4_503_599_627_370_496.0 + 1024.0);
        let exp_mask = _mm256_set1_epi64x((0xfff_u64 << 52).cast_signed());
        let one = _mm256_set1_pd(1.0);
        let yi = _mm256_castpd_si256(y);
        let off = _mm256_sub_epi64(yi, sqrt_half_bits);
        let biased = _mm256_srli_epi64::<52>(_mm256_add_epi64(off, bias_1024));
        let k = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_or_si256(biased, exp_magic_i)),
            exp_magic_f,
        );
        let m = _mm256_castsi256_pd(_mm256_sub_epi64(yi, _mm256_and_si256(off, exp_mask)));
        // SAFETY: caller verified AVX2 + FMA via `normal_lcdf_avx2`.
        unsafe { ln_reduced_vec(k, _mm256_sub_pd(m, one)) }
    }

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64.cast_signed()));
    let sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let inv_sqrt2 = _mm256_set1_pd(core::f64::consts::FRAC_1_SQRT_2);
    let four = _mm256_set1_pd(4.0);
    let zero = _mm256_set1_pd(0.0);
    let one = _mm256_set1_pd(1.0);
    let neg_one = _mm256_set1_pd(-1.0);
    let half = _mm256_set1_pd(0.5);
    let neg_half = _mm256_set1_pd(-0.5);
    let neg_two = _mm256_set1_pd(-2.0);
    let neg_ln2 = _mm256_set1_pd(-core::f64::consts::LN_2);
    let t_thresh = _mm256_set1_pd(1.0 - core::f64::consts::FRAC_1_SQRT_2);

    let pa0 = _mm256_set1_pd(ERFCX_A_P[0]);
    let pa1 = _mm256_set1_pd(ERFCX_A_P[1]);
    let pa2 = _mm256_set1_pd(ERFCX_A_P[2]);
    let pa3 = _mm256_set1_pd(ERFCX_A_P[3]);
    let pa4 = _mm256_set1_pd(ERFCX_A_P[4]);
    let pa5 = _mm256_set1_pd(ERFCX_A_P[5]);
    let pa6 = _mm256_set1_pd(ERFCX_A_P[6]);
    let pa7 = _mm256_set1_pd(ERFCX_A_P[7]);
    let pa8 = _mm256_set1_pd(ERFCX_A_P[8]);

    let qa0 = _mm256_set1_pd(ERFCX_A_Q[0]);
    let qa1 = _mm256_set1_pd(ERFCX_A_Q[1]);
    let qa2 = _mm256_set1_pd(ERFCX_A_Q[2]);
    let qa3 = _mm256_set1_pd(ERFCX_A_Q[3]);
    let qa4 = _mm256_set1_pd(ERFCX_A_Q[4]);
    let qa5 = _mm256_set1_pd(ERFCX_A_Q[5]);
    let qa6 = _mm256_set1_pd(ERFCX_A_Q[6]);
    let qa7 = _mm256_set1_pd(ERFCX_A_Q[7]);
    let qa8 = _mm256_set1_pd(ERFCX_A_Q[8]);

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds.
        unsafe {
            let mut x0 = _mm256_loadu_pd(x.add(i));
            let mut x1 = _mm256_loadu_pd(x.add(i + 4));
            if NEG {
                x0 = _mm256_xor_pd(x0, sign_mask);
                x1 = _mm256_xor_pd(x1, sign_mask);
            }
            let z0 = _mm256_mul_pd(_mm256_and_pd(x0, abs_mask), inv_sqrt2);
            let z1 = _mm256_mul_pd(_mm256_and_pd(x1, abs_mask), inv_sqrt2);
            let ok0 = _mm256_cmp_pd::<_CMP_LT_OQ>(z0, four);
            let ok1 = _mm256_cmp_pd::<_CMP_LT_OQ>(z1, four);
            if _mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) == 0b1111 {
                // Evaluate erfcx(z) on `[0, 4)` for both 4-wide vectors.
                let z2_0 = _mm256_mul_pd(z0, z0);
                let z2_1 = _mm256_mul_pd(z1, z1);
                let z4_0 = _mm256_mul_pd(z2_0, z2_0);
                let z4_1 = _mm256_mul_pd(z2_1, z2_1);
                let z8_0 = _mm256_mul_pd(z4_0, z4_0);
                let z8_1 = _mm256_mul_pd(z4_1, z4_1);

                let p01_0 = _mm256_fmadd_pd(z0, pa1, pa0);
                let p01_1 = _mm256_fmadd_pd(z1, pa1, pa0);
                let p23_0 = _mm256_fmadd_pd(z0, pa3, pa2);
                let p23_1 = _mm256_fmadd_pd(z1, pa3, pa2);
                let p45_0 = _mm256_fmadd_pd(z0, pa5, pa4);
                let p45_1 = _mm256_fmadd_pd(z1, pa5, pa4);
                let p67_0 = _mm256_fmadd_pd(z0, pa7, pa6);
                let p67_1 = _mm256_fmadd_pd(z1, pa7, pa6);
                let p0 = _mm256_fmadd_pd(
                    z8_0,
                    pa8,
                    _mm256_fmadd_pd(
                        z4_0,
                        _mm256_fmadd_pd(z2_0, p67_0, p45_0),
                        _mm256_fmadd_pd(z2_0, p23_0, p01_0),
                    ),
                );
                let p1 = _mm256_fmadd_pd(
                    z8_1,
                    pa8,
                    _mm256_fmadd_pd(
                        z4_1,
                        _mm256_fmadd_pd(z2_1, p67_1, p45_1),
                        _mm256_fmadd_pd(z2_1, p23_1, p01_1),
                    ),
                );

                let q01_0 = _mm256_fmadd_pd(z0, qa1, qa0);
                let q01_1 = _mm256_fmadd_pd(z1, qa1, qa0);
                let q23_0 = _mm256_fmadd_pd(z0, qa3, qa2);
                let q23_1 = _mm256_fmadd_pd(z1, qa3, qa2);
                let q45_0 = _mm256_fmadd_pd(z0, qa5, qa4);
                let q45_1 = _mm256_fmadd_pd(z1, qa5, qa4);
                let q67_0 = _mm256_fmadd_pd(z0, qa7, qa6);
                let q67_1 = _mm256_fmadd_pd(z1, qa7, qa6);
                let q0 = _mm256_fmadd_pd(
                    z8_0,
                    qa8,
                    _mm256_fmadd_pd(
                        z4_0,
                        _mm256_fmadd_pd(z2_0, q67_0, q45_0),
                        _mm256_fmadd_pd(z2_0, q23_0, q01_0),
                    ),
                );
                let q1 = _mm256_fmadd_pd(
                    z8_1,
                    qa8,
                    _mm256_fmadd_pd(
                        z4_1,
                        _mm256_fmadd_pd(z2_1, q67_1, q45_1),
                        _mm256_fmadd_pd(z2_1, q23_1, q01_1),
                    ),
                );

                let e0 = _mm256_div_pd(p0, q0);
                let e1 = _mm256_div_pd(p1, q1);

                let ge0 = _mm256_cmp_pd::<_CMP_GE_OQ>(x0, zero);
                let ge1 = _mm256_cmp_pd::<_CMP_GE_OQ>(x1, zero);
                let m0 = _mm256_movemask_pd(ge0);
                let m1 = _mm256_movemask_pd(ge1);
                let any_pos = (m0 | m1) != 0;
                let any_neg = (m0 & m1) != 0b1111;

                let (pos0, pos1) = if any_pos {
                    let z2_lo0 = _mm256_fmsub_pd(z0, z0, z2_0);
                    let z2_lo1 = _mm256_fmsub_pd(z1, z1, z2_1);
                    let h0 = exp_neg_half_vec(_mm256_mul_pd(neg_half, z2_0));
                    let h1 = exp_neg_half_vec(_mm256_mul_pd(neg_half, z2_1));
                    let c0 = _mm256_sub_pd(one, z2_lo0);
                    let c1 = _mm256_sub_pd(one, z2_lo1);
                    let t0 = _mm256_mul_pd(
                        half,
                        _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(h0, e0), c0), h0),
                    );
                    let t1 = _mm256_mul_pd(
                        half,
                        _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(h1, e1), c1), h1),
                    );
                    let low0 = _mm256_cmp_pd::<_CMP_GT_OQ>(t0, t_thresh);
                    let low1 = _mm256_cmp_pd::<_CMP_GT_OQ>(t1, t_thresh);
                    let f0 = _mm256_blendv_pd(
                        _mm256_sub_pd(zero, t0),
                        _mm256_fmadd_pd(neg_two, t0, one),
                        low0,
                    );
                    let f1 = _mm256_blendv_pd(
                        _mm256_sub_pd(zero, t1),
                        _mm256_fmadd_pd(neg_two, t1, one),
                        low1,
                    );
                    let k0 = _mm256_blendv_pd(zero, neg_one, low0);
                    let k1 = _mm256_blendv_pd(zero, neg_one, low1);
                    (ln_reduced_vec(k0, f0), ln_reduced_vec(k1, f1))
                } else {
                    (zero, zero)
                };

                let (neg0, neg1) = if any_neg {
                    let l0 = _mm256_add_pd(neg_ln2, ln_normal_pos_vec(e0));
                    let l1 = _mm256_add_pd(neg_ln2, ln_normal_pos_vec(e1));
                    (
                        _mm256_fmadd_pd(_mm256_mul_pd(neg_half, x0), x0, l0),
                        _mm256_fmadd_pd(_mm256_mul_pd(neg_half, x1), x1, l1),
                    )
                } else {
                    (zero, zero)
                };

                let res0 = if m0 == 0b1111 {
                    pos0
                } else if m0 == 0 {
                    neg0
                } else {
                    _mm256_blendv_pd(neg0, pos0, ge0)
                };
                let res1 = if m1 == 0b1111 {
                    pos1
                } else if m1 == 0 {
                    neg1
                } else {
                    _mm256_blendv_pd(neg1, pos1, ge1)
                };
                _mm256_storeu_pd(out.add(i), res0);
                _mm256_storeu_pd(out.add(i + 4), res1);
            } else {
                for k in 0..8 {
                    let xi = *x.add(i + k);
                    *out.add(i + k) = normal_lcdf_one::<true>(if NEG { -xi } else { xi });
                }
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let xi = *x.add(i);
            *out.add(i) = normal_lcdf_one::<true>(if NEG { -xi } else { xi });
        }
        i += 1;
    }
}

/// `out[i] = ln(x[i])`; NaN for negative `x[i]`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn ln(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; `x` and `out` have equal length.
        unsafe { ln_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(x: &[f64], out: &mut [f64]) {
            ln_loop::<true>(x, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(x, out) };
            return;
        }
    }
    ln_loop::<false>(x, out);
}

/// 2×4 unrolled AVX2+FMA `ln` with a branch-free normal-positive fast path.
///
/// Whenever all 8 lanes in a block are finite positive normal `f64` values (`MIN_POSITIVE <= x < +inf`),
/// skips subnormal scaling and special-value blends and interleaves two 4-wide FreeBSD `msun`
/// reduction+polynomial chains to hide `vdivpd` latency. Any block containing `0`, subnormals,
/// negative numbers, `±inf`, or `NaN` falls back elementwise to [`ln_one`].
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines)]
unsafe fn ln_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_GE_OQ, _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_and_pd, _mm256_and_si256,
        _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_si256, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_srli_epi64, _mm256_storeu_pd, _mm256_sub_epi64, _mm256_sub_pd,
    };

    let min_pos = _mm256_set1_pd(f64::MIN_POSITIVE);
    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let sqrt_half_bits = _mm256_set1_epi64x(0x3fe6_a09e_667f_3bcd_u64.cast_signed());
    let bias_1024 = _mm256_set1_epi64x((1024_u64 << 52).cast_signed());
    let exp_magic_i = _mm256_set1_epi64x(0x4330_0000_0000_0000_u64.cast_signed());
    let exp_magic_f = _mm256_set1_pd(4_503_599_627_370_496.0 + 1024.0);
    let exp_mask = _mm256_set1_epi64x((0xfff_u64 << 52).cast_signed());
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let half = _mm256_set1_pd(0.5);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let c6 = _mm256_set1_pd(1.479_819_860_511_658_6e-1);
    let c5 = _mm256_set1_pd(1.531_383_769_920_937_3e-1);
    let c4 = _mm256_set1_pd(1.818_357_216_161_805e-1);
    let c3 = _mm256_set1_pd(2.222_219_843_214_978_4e-1);
    let c2 = _mm256_set1_pd(2.857_142_874_366_239e-1);
    let c1 = _mm256_set1_pd(3.999_999_999_940_942e-1);
    let c0 = _mm256_set1_pd(6.666_666_666_666_735e-1);

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds.
        unsafe {
            let x0 = _mm256_loadu_pd(x.add(i));
            let x1 = _mm256_loadu_pd(x.add(i + 4));
            let ok0 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(x0, min_pos),
                _mm256_cmp_pd::<_CMP_LT_OQ>(x0, pos_inf),
            );
            let ok1 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(x1, min_pos),
                _mm256_cmp_pd::<_CMP_LT_OQ>(x1, pos_inf),
            );
            if _mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) == 0b1111 {
                let xi0 = _mm256_castpd_si256(x0);
                let xi1 = _mm256_castpd_si256(x1);
                let off0 = _mm256_sub_epi64(xi0, sqrt_half_bits);
                let off1 = _mm256_sub_epi64(xi1, sqrt_half_bits);
                let biased0 = _mm256_srli_epi64::<52>(_mm256_add_epi64(off0, bias_1024));
                let biased1 = _mm256_srli_epi64::<52>(_mm256_add_epi64(off1, bias_1024));
                let k0 = _mm256_sub_pd(
                    _mm256_castsi256_pd(_mm256_or_si256(biased0, exp_magic_i)),
                    exp_magic_f,
                );
                let k1 = _mm256_sub_pd(
                    _mm256_castsi256_pd(_mm256_or_si256(biased1, exp_magic_i)),
                    exp_magic_f,
                );
                let m0 =
                    _mm256_castsi256_pd(_mm256_sub_epi64(xi0, _mm256_and_si256(off0, exp_mask)));
                let m1 =
                    _mm256_castsi256_pd(_mm256_sub_epi64(xi1, _mm256_and_si256(off1, exp_mask)));
                let f0 = _mm256_sub_pd(m0, one);
                let f1 = _mm256_sub_pd(m1, one);
                let s0 = _mm256_div_pd(f0, _mm256_add_pd(two, f0));
                let s1 = _mm256_div_pd(f1, _mm256_add_pd(two, f1));
                let z0 = _mm256_mul_pd(s0, s0);
                let z1 = _mm256_mul_pd(s1, s1);

                let mut p0 = _mm256_fmadd_pd(z0, c6, c5);
                let mut p1 = _mm256_fmadd_pd(z1, c6, c5);
                p0 = _mm256_fmadd_pd(z0, p0, c4);
                p1 = _mm256_fmadd_pd(z1, p1, c4);
                p0 = _mm256_fmadd_pd(z0, p0, c3);
                p1 = _mm256_fmadd_pd(z1, p1, c3);
                p0 = _mm256_fmadd_pd(z0, p0, c2);
                p1 = _mm256_fmadd_pd(z1, p1, c2);
                p0 = _mm256_fmadd_pd(z0, p0, c1);
                p1 = _mm256_fmadd_pd(z1, p1, c1);
                p0 = _mm256_fmadd_pd(z0, p0, c0);
                p1 = _mm256_fmadd_pd(z1, p1, c0);

                let hsq0 = _mm256_mul_pd(_mm256_mul_pd(half, f0), f0);
                let hsq1 = _mm256_mul_pd(_mm256_mul_pd(half, f1), f1);
                let r0 = _mm256_add_pd(
                    _mm256_mul_pd(s0, _mm256_add_pd(hsq0, _mm256_mul_pd(z0, p0))),
                    _mm256_mul_pd(k0, ln2_lo),
                );
                let r1 = _mm256_add_pd(
                    _mm256_mul_pd(s1, _mm256_add_pd(hsq1, _mm256_mul_pd(z1, p1))),
                    _mm256_mul_pd(k1, ln2_lo),
                );
                let res0 = _mm256_sub_pd(
                    _mm256_mul_pd(k0, ln2_hi),
                    _mm256_sub_pd(_mm256_sub_pd(hsq0, r0), f0),
                );
                let res1 = _mm256_sub_pd(
                    _mm256_mul_pd(k1, ln2_hi),
                    _mm256_sub_pd(_mm256_sub_pd(hsq1, r1), f1),
                );
                _mm256_storeu_pd(out.add(i), res0);
                _mm256_storeu_pd(out.add(i + 4), res1);
            } else {
                for k in 0..8 {
                    *out.add(i + k) = ln_one::<true>(*x.add(i + k));
                }
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = ln_one::<true>(*x.add(i));
        }
        i += 1;
    }
}

/// 4-wide AVX2+FMA `ln` helper for strictly normal positive finite lanes (`MIN_POSITIVE <= x < +inf`).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn ln_4_avx2(x: core::arch::x86_64::__m256d) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_add_pd, _mm256_and_si256, _mm256_castpd_si256,
        _mm256_castsi256_pd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_or_si256,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_srli_epi64, _mm256_sub_epi64, _mm256_sub_pd,
    };
    let sqrt_half_bits = _mm256_set1_epi64x(0x3fe6_a09e_667f_3bcd_u64.cast_signed());
    let bias_1024 = _mm256_set1_epi64x((1024_u64 << 52).cast_signed());
    let exp_magic_i = _mm256_set1_epi64x(0x4330_0000_0000_0000_u64.cast_signed());
    let exp_magic_f = _mm256_set1_pd(4_503_599_627_370_496.0 + 1024.0);
    let exp_mask = _mm256_set1_epi64x((0xfff_u64 << 52).cast_signed());
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let half = _mm256_set1_pd(0.5);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);

    let xi = _mm256_castpd_si256(x);
    let off = _mm256_sub_epi64(xi, sqrt_half_bits);
    let biased = _mm256_srli_epi64::<52>(_mm256_add_epi64(off, bias_1024));
    let k = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(biased, exp_magic_i)),
        exp_magic_f,
    );
    let m = _mm256_castsi256_pd(_mm256_sub_epi64(xi, _mm256_and_si256(off, exp_mask)));
    let f = _mm256_sub_pd(m, one);
    let s = _mm256_div_pd(f, _mm256_add_pd(two, f));
    let z = _mm256_mul_pd(s, s);
    let mut p = _mm256_fmadd_pd(
        z,
        _mm256_set1_pd(1.479_819_860_511_658_6e-1),
        _mm256_set1_pd(1.531_383_769_920_937_3e-1),
    );
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(1.818_357_216_161_805e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(2.222_219_843_214_978_4e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(2.857_142_874_366_239e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(3.999_999_999_940_942e-1));
    p = _mm256_fmadd_pd(z, p, _mm256_set1_pd(6.666_666_666_666_735e-1));
    let hsq = _mm256_mul_pd(_mm256_mul_pd(half, f), f);
    let r = _mm256_add_pd(
        _mm256_mul_pd(s, _mm256_add_pd(hsq, _mm256_mul_pd(z, p))),
        _mm256_mul_pd(k, ln2_lo),
    );
    _mm256_sub_pd(
        _mm256_mul_pd(k, ln2_hi),
        _mm256_sub_pd(_mm256_sub_pd(hsq, r), f),
    )
}

/// 4-wide AVX2+FMA `digamma` helper for finite lanes in `[1e-10, 1e150)`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn digamma_4_avx2(xv: core::arch::x86_64::__m256d) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::{
        _CMP_LT_OQ, _mm256_add_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_fmadd_pd,
        _mm256_fnmadd_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_sub_pd,
    };
    let half = _mm256_set1_pd(0.5);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let three = _mm256_set1_pd(3.0);
    let four = _mm256_set1_pd(4.0);
    let six = _mm256_set1_pd(6.0);
    let eight = _mm256_set1_pd(8.0);
    let ten = _mm256_set1_pd(10.0);
    let b7 = _mm256_set1_pd(-3617.0 / 8160.0);
    let b6 = _mm256_set1_pd(1.0 / 12.0);
    let b5 = _mm256_set1_pd(-691.0 / 32760.0);
    let b4 = _mm256_set1_pd(1.0 / 132.0);
    let b3 = _mm256_set1_pd(-1.0 / 240.0);
    let b2 = _mm256_set1_pd(1.0 / 252.0);
    let b1 = _mm256_set1_pd(-1.0 / 120.0);
    let b0 = _mm256_set1_pd(1.0 / 12.0);

    let mut z = xv;
    let mut acc = _mm256_setzero_pd();
    if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(z, ten)) != 0 {
        // Per-lane masked 4-4-2-2 rational shifts into [10, 12): at most 4 `vdivpd`
        // total even on heterogeneous lanes (down from 10 serial `vdivpd`s).
        for _ in 0..2 {
            let m4 = _mm256_cmp_pd::<_CMP_LT_OQ>(z, six);
            if _mm256_movemask_pd(m4) != 0 {
                let zt = _mm256_blendv_pd(one, z, m4);
                let z1 = _mm256_add_pd(zt, one);
                let z2 = _mm256_add_pd(zt, two);
                let z3 = _mm256_add_pd(zt, three);
                let p01 = _mm256_mul_pd(zt, z1);
                let p23 = _mm256_mul_pd(z2, z3);
                let num = _mm256_fmadd_pd(
                    _mm256_add_pd(zt, z1),
                    p23,
                    _mm256_mul_pd(_mm256_add_pd(z2, z3), p01),
                );
                let den = _mm256_mul_pd(p01, p23);
                acc = _mm256_blendv_pd(acc, _mm256_sub_pd(acc, _mm256_div_pd(num, den)), m4);
                z = _mm256_blendv_pd(z, _mm256_add_pd(z, four), m4);
            }
        }
        let m2a = _mm256_cmp_pd::<_CMP_LT_OQ>(z, eight);
        if _mm256_movemask_pd(m2a) != 0 {
            let zt = _mm256_blendv_pd(one, z, m2a);
            let z1 = _mm256_add_pd(zt, one);
            let step = _mm256_div_pd(_mm256_add_pd(zt, z1), _mm256_mul_pd(zt, z1));
            acc = _mm256_blendv_pd(acc, _mm256_sub_pd(acc, step), m2a);
            z = _mm256_blendv_pd(z, _mm256_add_pd(z, two), m2a);
        }
        let m2b = _mm256_cmp_pd::<_CMP_LT_OQ>(z, ten);
        if _mm256_movemask_pd(m2b) != 0 {
            let zt = _mm256_blendv_pd(one, z, m2b);
            let z1 = _mm256_add_pd(zt, one);
            let step = _mm256_div_pd(_mm256_add_pd(zt, z1), _mm256_mul_pd(zt, z1));
            acc = _mm256_blendv_pd(acc, _mm256_sub_pd(acc, step), m2b);
            z = _mm256_blendv_pd(z, _mm256_add_pd(z, two), m2b);
        }
    }
    let inv_z = _mm256_div_pd(one, z);
    let inv_z2 = _mm256_mul_pd(inv_z, inv_z);
    let mut tail = _mm256_fmadd_pd(inv_z2, b7, b6);
    tail = _mm256_fmadd_pd(inv_z2, tail, b5);
    tail = _mm256_fmadd_pd(inv_z2, tail, b4);
    tail = _mm256_fmadd_pd(inv_z2, tail, b3);
    tail = _mm256_fmadd_pd(inv_z2, tail, b2);
    tail = _mm256_fmadd_pd(inv_z2, tail, b1);
    tail = _mm256_fmadd_pd(inv_z2, tail, b0);
    // SAFETY: Caller guarantees `avx2,fma` and `z >= 10.0`.
    let ln_z = unsafe { ln_4_avx2(z) };
    _mm256_fnmadd_pd(
        inv_z2,
        tail,
        _mm256_fnmadd_pd(half, inv_z, _mm256_add_pd(acc, ln_z)),
    )
}

/// `out[i] = ln(1 + x[i])`; NaN for `x[i] < -1`.
///
/// Uses 4-wide AVX2+FMA Knuth `TwoSum(1, x)` + inline `msun` `ln` on `x86_64` for
/// `x in [-0.5, 1e150)` (`< 2 eps`, preserving `-0.0` and subnormal `x`), falling back
/// elementwise to `f64::ln_1p` on other targets and outside range.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn ln1p(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 4
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { ln1p_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    ln1p_inlined(x, out);
}

/// Inline portable `out[i] = ln(1 + x[i])`.
#[inline(always)]
pub fn ln1p_inlined(x: &[f64], out: &mut [f64]) {
    let n = x.len().min(out.len());
    for i in 0..n {
        out[i] = x[i].ln_1p();
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn ln1p_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LT_OQ, _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd,
        _mm256_cmp_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_set1_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let one = _mm256_set1_pd(1.0);
    let neg_half = _mm256_set1_pd(-0.5);
    let hi_lim = _mm256_set1_pd(1e150);
    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let xv = _mm256_loadu_pd(x.add(i));
            let ok = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(xv, neg_half),
                _mm256_cmp_pd::<_CMP_LT_OQ>(xv, hi_lim),
            );
            if _mm256_movemask_pd(ok) == 0b1111 {
                // Exact Knuth `TwoSum(1.0, x)`: `u + e == 1.0 + x` with zero rounding error.
                let u = _mm256_add_pd(one, xv);
                let v = _mm256_sub_pd(u, one);
                let e = _mm256_add_pd(
                    _mm256_sub_pd(one, _mm256_sub_pd(u, v)),
                    _mm256_sub_pd(xv, v),
                );
                let res = _mm256_add_pd(ln_4_avx2(u), _mm256_div_pd(e, u));
                let is_tiny = _mm256_cmp_pd::<_CMP_EQ_OQ>(u, one);
                _mm256_storeu_pd(out.add(i), _mm256_blendv_pd(res, xv, is_tiny));
            } else {
                for k in 0..4 {
                    *out.add(i + k) = (*x.add(i + k)).ln_1p();
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = (*x.add(i)).ln_1p();
        }
        i += 1;
    }
}

/// `out[i] = ln(1 + x[i]^2)`, overflow-free across the entire `f64` range.
///
/// Uses 4-wide AVX2+FMA `z2 = z*z` + Knuth `TwoSum(1, z2)` + inline `msun` `ln` on `x86_64`
/// for `|x| < 1e150` (`< 2 eps`), falling back elementwise to [`crate::special::log1p_sq`]
/// on other targets and for `|x| >= 1e150`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn log1p_sq(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 4
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { log1p_sq_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    log1p_sq_inlined(x, out);
}

/// Inline portable `out[i] = ln(1 + x[i]^2)`.
#[inline(always)]
pub fn log1p_sq_inlined(x: &[f64], out: &mut [f64]) {
    let n = x.len().min(out.len());
    for i in 0..n {
        out[i] = crate::special::log1p_sq(x[i]);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn log1p_sq_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_LT_OQ, _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd,
        _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64.cast_signed()));
    let one = _mm256_set1_pd(1.0);
    let hi_lim = _mm256_set1_pd(1e150);
    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let xv = _mm256_loadu_pd(x.add(i));
            let ax = _mm256_and_pd(xv, abs_mask);
            let ok = _mm256_cmp_pd::<_CMP_LT_OQ>(ax, hi_lim);
            if _mm256_movemask_pd(ok) == 0b1111 {
                let z2 = _mm256_mul_pd(xv, xv);
                let u = _mm256_add_pd(one, z2);
                let v = _mm256_sub_pd(u, one);
                let e = _mm256_add_pd(
                    _mm256_sub_pd(one, _mm256_sub_pd(u, v)),
                    _mm256_sub_pd(z2, v),
                );
                let res = _mm256_add_pd(ln_4_avx2(u), _mm256_div_pd(e, u));
                let is_tiny = _mm256_cmp_pd::<_CMP_EQ_OQ>(u, one);
                _mm256_storeu_pd(out.add(i), _mm256_blendv_pd(res, z2, is_tiny));
            } else {
                for k in 0..4 {
                    *out.add(i + k) = crate::special::log1p_sq(*x.add(i + k));
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = crate::special::log1p_sq(*x.add(i));
        }
        i += 1;
    }
}

/// Inline portable `out[i] = ln(1 + a[i]^2 / b[i])` for `b > 0`, overflow-free across the entire
/// IEEE-754 range.
#[inline(always)]
pub fn log1p_sq_div_inlined(a: Operand<'_>, b: Operand<'_>, out: &mut [f64]) {
    let n = out.len();
    for (i, dst) in out.iter_mut().enumerate().take(n) {
        let ai = match a {
            Operand::Slice(s) => s[i],
            Operand::Same(v) => v,
        };
        let bi = match b {
            Operand::Slice(s) => s[i],
            Operand::Same(v) => v,
        };
        *dst = crate::special::log1p_sq_div(ai, bi);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn log1p_sq_div_avx2_scalar_nu(z: *const f64, nu: f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_LT_OQ, _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd,
        _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let s = nu.sqrt();
    let inv_s = s.recip();
    if !(nu > 0.0 && nu.is_finite() && inv_s > 0.0 && inv_s.is_finite()) {
        for i in 0..n {
            // SAFETY: `i < n`.
            unsafe {
                *out.add(i) = crate::special::log1p_sq_div(*z.add(i), nu);
            }
        }
        return;
    }
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64.cast_signed()));
    let one = _mm256_set1_pd(1.0);
    let vinv_s = _mm256_set1_pd(inv_s);
    let hi_lim = _mm256_set1_pd(1e150);
    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let zv = _mm256_loadu_pd(z.add(i));
            let wv = _mm256_mul_pd(zv, vinv_s);
            let aw = _mm256_and_pd(wv, abs_mask);
            let ok = _mm256_cmp_pd::<_CMP_LT_OQ>(aw, hi_lim);
            if _mm256_movemask_pd(ok) == 0b1111 {
                let w2 = _mm256_mul_pd(wv, wv);
                let u = _mm256_add_pd(one, w2);
                let v = _mm256_sub_pd(u, one);
                let e = _mm256_add_pd(
                    _mm256_sub_pd(one, _mm256_sub_pd(u, v)),
                    _mm256_sub_pd(w2, v),
                );
                let res = _mm256_add_pd(ln_4_avx2(u), _mm256_div_pd(e, u));
                let is_tiny = _mm256_cmp_pd::<_CMP_EQ_OQ>(u, one);
                _mm256_storeu_pd(out.add(i), _mm256_blendv_pd(res, w2, is_tiny));
            } else {
                for k in 0..4 {
                    *out.add(i + k) = crate::special::log1p_sq_div(*z.add(i + k), nu);
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = crate::special::log1p_sq_div(*z.add(i), nu);
        }
        i += 1;
    }
}

/// `out[i] = ln(1 + a[i]^2 / b[i])` for `b > 0`, overflow-free across the entire IEEE-754 range.
pub fn log1p_sq_div(a: Operand<'_>, b: Operand<'_>, out: &mut [f64]) {
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if let (Operand::Slice(zs), Operand::Same(nu)) = (a, b)
        && out.len() >= 4
        && zs.len() >= out.len()
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; `zs.len() >= out.len()`.
        unsafe { log1p_sq_div_avx2_scalar_nu(zs.as_ptr(), nu, out.as_mut_ptr(), out.len()) };
        return;
    }
    log1p_sq_div_inlined(a, b, out);
}

/// `out[i] = ln |Gamma(x[i])|`.
///
/// Uses 4-wide AVX2+FMA per-lane masked 4-4-2-2-1 recurrence + Stirling tail on `x86_64` for
/// `x in [1e-10, 1e150)` (excluding exact zeros `1.0`, `2.0`), falling back elementwise to
/// [`lgamma_one`] / [`crate::special::lgamma`] on other targets and outside range.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn lgamma(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 4
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { lgamma_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    lgamma_loop::<false>(x, out);
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines)]
unsafe fn lgamma_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LT_OQ, _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd,
        _mm256_cmp_pd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_or_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let lo_lim = _mm256_set1_pd(1e-10);
    let half = _mm256_set1_pd(0.5);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let three = _mm256_set1_pd(3.0);
    let four = _mm256_set1_pd(4.0);
    let six = _mm256_set1_pd(6.0);
    let eight = _mm256_set1_pd(8.0);
    let nine = _mm256_set1_pd(9.0);
    let ten = _mm256_set1_pd(10.0);
    let hi_lim = _mm256_set1_pd(1e150);
    let c_const = _mm256_set1_pd(crate::special::HALF_LN_2PI - 0.5);
    let s6 = _mm256_set1_pd(1.0 / 156.0);
    let s5 = _mm256_set1_pd(-691.0 / 360_360.0);
    let s4 = _mm256_set1_pd(1.0 / 1188.0);
    let s3 = _mm256_set1_pd(-1.0 / 1680.0);
    let s2 = _mm256_set1_pd(1.0 / 1260.0);
    let s1 = _mm256_set1_pd(-1.0 / 360.0);
    let s0 = _mm256_set1_pd(1.0 / 12.0);

    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let xv = _mm256_loadu_pd(x.add(i));
            let in_range = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(xv, lo_lim),
                _mm256_cmp_pd::<_CMP_LT_OQ>(xv, hi_lim),
            );
            let is_zero_root = _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_EQ_OQ>(xv, one),
                _mm256_cmp_pd::<_CMP_EQ_OQ>(xv, two),
            );
            if _mm256_movemask_pd(in_range) == 0b1111 && _mm256_movemask_pd(is_zero_root) == 0 {
                let mut z = xv;
                let mut prod = one;
                let any_lt_10 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(z, ten)) != 0;
                if any_lt_10 {
                    // Unrolled per-lane masked 4-4-2-2-1 shift into [10, 12): max 4 steps even for
                    // heterogeneous lanes (e.g. Beta(kappa*mu, kappa*(1-mu))), zero loop hazard.
                    for _ in 0..2 {
                        let m4 = _mm256_cmp_pd::<_CMP_LT_OQ>(z, six);
                        if _mm256_movemask_pd(m4) != 0 {
                            let zt = _mm256_blendv_pd(one, z, m4);
                            let p01 = _mm256_mul_pd(zt, _mm256_add_pd(zt, one));
                            let p23 =
                                _mm256_mul_pd(_mm256_add_pd(zt, two), _mm256_add_pd(zt, three));
                            let p4 = _mm256_mul_pd(p01, p23);
                            prod = _mm256_blendv_pd(prod, _mm256_mul_pd(prod, p4), m4);
                            z = _mm256_blendv_pd(z, _mm256_add_pd(z, four), m4);
                        }
                    }
                    let m2a = _mm256_cmp_pd::<_CMP_LT_OQ>(z, eight);
                    if _mm256_movemask_pd(m2a) != 0 {
                        let zt = _mm256_blendv_pd(one, z, m2a);
                        let p2 = _mm256_mul_pd(zt, _mm256_add_pd(zt, one));
                        prod = _mm256_blendv_pd(prod, _mm256_mul_pd(prod, p2), m2a);
                        z = _mm256_blendv_pd(z, _mm256_add_pd(z, two), m2a);
                    }
                    let m2b = _mm256_cmp_pd::<_CMP_LT_OQ>(z, nine);
                    if _mm256_movemask_pd(m2b) != 0 {
                        let zt = _mm256_blendv_pd(one, z, m2b);
                        let p2 = _mm256_mul_pd(zt, _mm256_add_pd(zt, one));
                        prod = _mm256_blendv_pd(prod, _mm256_mul_pd(prod, p2), m2b);
                        z = _mm256_blendv_pd(z, _mm256_add_pd(z, two), m2b);
                    }
                    let m1 = _mm256_cmp_pd::<_CMP_LT_OQ>(z, ten);
                    if _mm256_movemask_pd(m1) != 0 {
                        prod = _mm256_blendv_pd(prod, _mm256_mul_pd(prod, z), m1);
                        z = _mm256_blendv_pd(z, _mm256_add_pd(z, one), m1);
                    }
                }
                let ln_z = ln_4_avx2(z);
                let ln_prod = if any_lt_10 {
                    ln_4_avx2(prod)
                } else {
                    core::arch::x86_64::_mm256_setzero_pd()
                };
                let r = _mm256_div_pd(one, z);
                let r2 = _mm256_mul_pd(r, r);
                let mut st = _mm256_fmadd_pd(r2, s6, s5);
                st = _mm256_fmadd_pd(r2, st, s4);
                st = _mm256_fmadd_pd(r2, st, s3);
                st = _mm256_fmadd_pd(r2, st, s2);
                st = _mm256_fmadd_pd(r2, st, s1);
                st = _mm256_fmadd_pd(r2, st, s0);
                let tail = _mm256_add_pd(c_const, _mm256_sub_pd(_mm256_mul_pd(r, st), ln_prod));
                let res = _mm256_fmadd_pd(_mm256_sub_pd(z, half), _mm256_sub_pd(ln_z, one), tail);
                _mm256_storeu_pd(out.add(i), res);
            } else {
                for k in 0..4 {
                    *out.add(i + k) = lgamma_one::<true>(*x.add(i + k));
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = lgamma_one::<true>(*x.add(i));
        }
        i += 1;
    }
}

/// `out[i] = psi(x[i]) = d/dx ln Gamma(x[i])` for `x > 0`.
///
/// Uses 4-wide AVX2+FMA combined rational recurrence + 8-term Horner Bernoulli tail on `x86_64`,
/// and a portable auto-vectorizing 4-lane recurrence + Bernoulli fast path on other targets
/// for `x in [1e-10, 1e150)`, falling back elementwise to [`digamma_one`].
/// Max absolute error `<= 6e-15`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn digamma(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 4
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { digamma_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    digamma_portable::<{ cfg!(target_arch = "aarch64") }>(x, out);
}

#[inline]
fn digamma_portable<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<4>();
    for (xb, ob) in x_chunks.iter().zip(o_chunks.iter_mut()) {
        if xb.iter().all(|&v| (1e-10..1e150).contains(&v)) {
            let mut z = *xb;
            let mut acc = [0.0_f64; 4];
            if z[0] < 10.0 || z[1] < 10.0 || z[2] < 10.0 || z[3] < 10.0 {
                // Per-lane masked 4-4-2-2 rational shifts into [10, 12): at most 4 divisions
                // total even when lanes have heterogeneous magnitudes.
                for _ in 0..2 {
                    if z[0] < 6.0 || z[1] < 6.0 || z[2] < 6.0 || z[3] < 6.0 {
                        for k in 0..4 {
                            let need = z[k] < 6.0;
                            let zk = if need { z[k] } else { 1.0 };
                            let z1 = zk + 1.0;
                            let z2 = zk + 2.0;
                            let z3 = zk + 3.0;
                            let p01 = zk * z1;
                            let p23 = z2 * z3;
                            let num = madd::<FMA>(zk + z1, p23, (z2 + z3) * p01);
                            let step = num / (p01 * p23);
                            acc[k] = if need { acc[k] - step } else { acc[k] };
                            z[k] = if need { z[k] + 4.0 } else { z[k] };
                        }
                    }
                }
                if z[0] < 8.0 || z[1] < 8.0 || z[2] < 8.0 || z[3] < 8.0 {
                    for k in 0..4 {
                        let need = z[k] < 8.0;
                        let zk = if need { z[k] } else { 1.0 };
                        let z1 = zk + 1.0;
                        let step = (zk + z1) / (zk * z1);
                        acc[k] = if need { acc[k] - step } else { acc[k] };
                        z[k] = if need { z[k] + 2.0 } else { z[k] };
                    }
                }
                if z[0] < 10.0 || z[1] < 10.0 || z[2] < 10.0 || z[3] < 10.0 {
                    for k in 0..4 {
                        let need = z[k] < 10.0;
                        let zk = if need { z[k] } else { 1.0 };
                        let z1 = zk + 1.0;
                        let step = (zk + z1) / (zk * z1);
                        acc[k] = if need { acc[k] - step } else { acc[k] };
                        z[k] = if need { z[k] + 2.0 } else { z[k] };
                    }
                }
            }
            for k in 0..4 {
                let zk = z[k];
                let inv_z = 1.0 / zk;
                let inv_z2 = inv_z * inv_z;
                let mut asym = madd::<FMA>(inv_z2, -3617.0 / 8160.0, 1.0 / 12.0);
                asym = madd::<FMA>(inv_z2, asym, -691.0 / 32760.0);
                asym = madd::<FMA>(inv_z2, asym, 1.0 / 132.0);
                asym = madd::<FMA>(inv_z2, asym, -1.0 / 240.0);
                asym = madd::<FMA>(inv_z2, asym, 1.0 / 252.0);
                asym = madd::<FMA>(inv_z2, asym, -1.0 / 120.0);
                asym = madd::<FMA>(inv_z2, asym, 1.0 / 12.0);
                ob[k] = acc[k] + ln_one::<FMA>(zk) - 0.5 * inv_z - inv_z2 * asym;
            }
        } else {
            for k in 0..4 {
                ob[k] = digamma_one::<FMA>(xb[k]);
            }
        }
    }
    for (o, &v) in o_rem.iter_mut().zip(x_rem) {
        *o = digamma_one::<FMA>(v);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn digamma_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_GE_OQ, _CMP_LT_OQ, _mm256_and_pd, _mm256_cmp_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_set1_pd, _mm256_storeu_pd,
    };
    let lo_lim = _mm256_set1_pd(1e-10);
    let hi_lim = _mm256_set1_pd(1e150);

    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let xv = _mm256_loadu_pd(x.add(i));
            let ok = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(xv, lo_lim),
                _mm256_cmp_pd::<_CMP_LT_OQ>(xv, hi_lim),
            );
            if _mm256_movemask_pd(ok) == 0b1111 {
                _mm256_storeu_pd(out.add(i), digamma_4_avx2(xv));
            } else {
                for k in 0..4 {
                    *out.add(i + k) = digamma_one::<true>(*x.add(i + k));
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = digamma_one::<true>(*x.add(i));
        }
        i += 1;
    }
}

/// Fused 4-wide AVX2+FMA `dst[i] += g[i] * digamma(x[i])` in YMM registers (zero temp buffer,
/// preserving exact `g[i] == 0.0 => +0.0` even for invalid/NaN `x[i]`).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn add_lgamma_grad_avx2(dst: *mut f64, g: *const f64, x: *const f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LT_OQ, _mm256_and_pd, _mm256_blendv_pd, _mm256_cmp_pd,
        _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd,
    };
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let lo_lim = _mm256_set1_pd(1e-10);
    let hi_lim = _mm256_set1_pd(1e150);

    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let gv = _mm256_loadu_pd(g.add(i));
            let g_zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(gv, zero);
            let zmask = _mm256_movemask_pd(g_zero);
            if zmask == 0b1111 {
                i += 4;
                continue;
            }
            let xv = _mm256_loadu_pd(x.add(i));
            let x_safe = _mm256_blendv_pd(xv, one, g_zero);
            let ok = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(x_safe, lo_lim),
                _mm256_cmp_pd::<_CMP_LT_OQ>(x_safe, hi_lim),
            );
            if _mm256_movemask_pd(ok) == 0b1111 {
                let psi = digamma_4_avx2(x_safe);
                let dv = _mm256_loadu_pd(dst.add(i));
                let updated = _mm256_fmadd_pd(gv, psi, dv);
                let out_v = if zmask == 0 {
                    updated
                } else {
                    _mm256_blendv_pd(updated, dv, g_zero)
                };
                _mm256_storeu_pd(dst.add(i), out_v);
            } else {
                for k in 0..4 {
                    let gi = *g.add(i + k);
                    if gi != 0.0 {
                        *dst.add(i + k) =
                            madd::<true>(gi, digamma_one::<true>(*x.add(i + k)), *dst.add(i + k));
                    }
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let gi = *g.add(i);
            if gi != 0.0 {
                *dst.add(i) = madd::<true>(gi, digamma_one::<true>(*x.add(i)), *dst.add(i));
            }
        }
        i += 1;
    }
}

/// 2×4 unrolled branch-free AVX2+FMA `tanh` using the single-path `expm1(-2|x|)` identity.
///
/// Evaluates `f = exp(r) - 1 = r + r^2 * P(r)` with a 4-level Estrin polynomial (zero division
/// inside the exponential) and finishes with a single `vdivpd`:
/// `tanh(|x|) = ((1 - s) - s * f) / ((1 + s) + s * f)` for every `x` (including `|x| < 0.25`,
/// subnormals, `±inf`, and `NaN`) with zero scalar fallback.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn tanh_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_GT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd,
        _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_fmadd_pd,
        _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_or_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_slli_epi64, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64.cast_signed()));
    let sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let sat = _mm256_set1_pd(TANH_SAT);
    let neg_two = _mm256_set1_pd(-2.0);
    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let round_magic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let bias_1023 = _mm256_set1_epi64x(1023);
    let one = _mm256_set1_pd(1.0);
    let c0 = _mm256_set1_pd(0.5);
    let c1 = _mm256_set1_pd(1.666_666_666_666_666_6e-1);
    let c2 = _mm256_set1_pd(4.166_666_666_666_666_4e-2);
    let c3 = _mm256_set1_pd(8.333_333_333_333_333e-3);
    let c4 = _mm256_set1_pd(1.388_888_888_888_889e-3);
    let c5 = _mm256_set1_pd(1.984_126_984_126_984e-4);
    let c6 = _mm256_set1_pd(2.480_158_730_158_73e-5);
    let c7 = _mm256_set1_pd(2.755_731_922_398_589_3e-6);
    let c8 = _mm256_set1_pd(2.755_731_922_398_589e-7);
    let c9 = _mm256_set1_pd(2.505_210_838_544_172e-8);
    let c10 = _mm256_set1_pd(2.087_675_698_786_81e-9);
    let c11 = _mm256_set1_pd(1.605_904_383_682_161_3e-10);

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds.
        unsafe {
            let x0 = _mm256_loadu_pd(x.add(i));
            let x1 = _mm256_loadu_pd(x.add(i + 4));
            let a0 = _mm256_and_pd(x0, abs_mask);
            let a1 = _mm256_and_pd(x1, abs_mask);
            let a0 = _mm256_blendv_pd(a0, sat, _mm256_cmp_pd::<_CMP_GT_OQ>(a0, sat));
            let a1 = _mm256_blendv_pd(a1, sat, _mm256_cmp_pd::<_CMP_GT_OQ>(a1, sat));

            let y0 = _mm256_mul_pd(neg_two, a0);
            let y1 = _mm256_mul_pd(neg_two, a1);
            let sh0 = _mm256_fmadd_pd(y0, log2_e, round_magic);
            let sh1 = _mm256_fmadd_pd(y1, log2_e, round_magic);
            let k0 = _mm256_sub_pd(sh0, round_magic);
            let k1 = _mm256_sub_pd(sh1, round_magic);
            let hi0 = _mm256_fnmadd_pd(k0, ln2_hi, y0);
            let hi1 = _mm256_fnmadd_pd(k1, ln2_hi, y1);
            let lo0 = _mm256_mul_pd(k0, ln2_lo);
            let lo1 = _mm256_mul_pd(k1, ln2_lo);
            let r0 = _mm256_sub_pd(hi0, lo0);
            let r1 = _mm256_sub_pd(hi1, lo1);

            let r2_0 = _mm256_mul_pd(r0, r0);
            let r2_1 = _mm256_mul_pd(r1, r1);
            let r4_0 = _mm256_mul_pd(r2_0, r2_0);
            let r4_1 = _mm256_mul_pd(r2_1, r2_1);
            let r8_0 = _mm256_mul_pd(r4_0, r4_0);
            let r8_1 = _mm256_mul_pd(r4_1, r4_1);

            let p01_0 = _mm256_fmadd_pd(r0, c1, c0);
            let p01_1 = _mm256_fmadd_pd(r1, c1, c0);
            let p23_0 = _mm256_fmadd_pd(r0, c3, c2);
            let p23_1 = _mm256_fmadd_pd(r1, c3, c2);
            let p45_0 = _mm256_fmadd_pd(r0, c5, c4);
            let p45_1 = _mm256_fmadd_pd(r1, c5, c4);
            let p67_0 = _mm256_fmadd_pd(r0, c7, c6);
            let p67_1 = _mm256_fmadd_pd(r1, c7, c6);
            let p89_0 = _mm256_fmadd_pd(r0, c9, c8);
            let p89_1 = _mm256_fmadd_pd(r1, c9, c8);
            let pab_0 = _mm256_fmadd_pd(r0, c11, c10);
            let pab_1 = _mm256_fmadd_pd(r1, c11, c10);

            let p03_0 = _mm256_fmadd_pd(r2_0, p23_0, p01_0);
            let p03_1 = _mm256_fmadd_pd(r2_1, p23_1, p01_1);
            let p47_0 = _mm256_fmadd_pd(r2_0, p67_0, p45_0);
            let p47_1 = _mm256_fmadd_pd(r2_1, p67_1, p45_1);
            let p8b_0 = _mm256_fmadd_pd(r2_0, pab_0, p89_0);
            let p8b_1 = _mm256_fmadd_pd(r2_1, pab_1, p89_1);

            let p07_0 = _mm256_fmadd_pd(r4_0, p47_0, p03_0);
            let p07_1 = _mm256_fmadd_pd(r4_1, p47_1, p03_1);
            let p0 = _mm256_fmadd_pd(r8_0, p8b_0, p07_0);
            let p1 = _mm256_fmadd_pd(r8_1, p8b_1, p07_1);
            let f0 = _mm256_fmadd_pd(r2_0, p0, r0);
            let f1 = _mm256_fmadd_pd(r2_1, p1, r1);

            let s0 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                _mm256_castpd_si256(sh0),
                bias_1023,
            )));
            let s1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                _mm256_castpd_si256(sh1),
                bias_1023,
            )));
            let sf0 = _mm256_mul_pd(s0, f0);
            let sf1 = _mm256_mul_pd(s1, f1);
            let num0 = _mm256_sub_pd(_mm256_sub_pd(one, s0), sf0);
            let num1 = _mm256_sub_pd(_mm256_sub_pd(one, s1), sf1);
            let den0 = _mm256_add_pd(_mm256_add_pd(one, s0), sf0);
            let den1 = _mm256_add_pd(_mm256_add_pd(one, s1), sf1);

            let mag0 = _mm256_div_pd(num0, den0);
            let mag1 = _mm256_div_pd(num1, den1);
            let res0 = _mm256_or_pd(mag0, _mm256_and_pd(x0, sign_mask));
            let res1 = _mm256_or_pd(mag1, _mm256_and_pd(x1, sign_mask));
            _mm256_storeu_pd(out.add(i), res0);
            _mm256_storeu_pd(out.add(i + 4), res1);
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = tanh_one::<true>(*x.add(i));
        }
        i += 1;
    }
}
#[inline(always)]
fn exp_neg_abs_and_ln1p_loop<const FMA: bool>(x: &[f64], ex_out: &mut [f64], tail_out: &mut [f64]) {
    const BLOCK: usize = 256;
    for ((ex, tail), xb) in ex_out
        .chunks_mut(BLOCK)
        .zip(tail_out.chunks_mut(BLOCK))
        .zip(x.chunks(BLOCK))
    {
        for (e, &xi) in ex.iter_mut().zip(xb) {
            *e = exp_one::<FMA>(-xi.abs());
        }
        for (t, &e) in tail.iter_mut().zip(ex.iter()) {
            *t = ln_1p_unit::<FMA>(e);
        }
    }
}

dispatch!(
    /// `ex_out[i] = exp(-|x[i]|)` and `tail_out[i] = ln(1 + ex_out[i])` without cancellation.
    exp_neg_abs_and_ln1p, exp_neg_abs_and_ln1p_loop,
    (x: &[f64], ex_out: &mut [f64], tail_out: &mut [f64])
);

/// Exact scalar fallback for one row `r` of a column-major `rows x cols` matrix `x`.
fn log_sum_exp_col_row_fallback(
    rows: usize,
    cols: usize,
    r: usize,
    x: &[f64],
    out: &mut [f64],
    softmax: &mut [f64],
) {
    let mut m = x[r];
    for j in 1..cols {
        let v = x[j * rows + r];
        if v.is_nan() || v > m {
            m = v;
        }
    }
    if m.is_finite() {
        let mut sum = 0.0_f64;
        for j in 0..cols {
            let e = exp_one::<false>(x[j * rows + r] - m);
            softmax[j * rows + r] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for j in 0..cols {
            softmax[j * rows + r] *= inv;
        }
        out[r] = m + sum.ln();
    } else if m == f64::NEG_INFINITY {
        for j in 0..cols {
            softmax[j * rows + r] = 0.0;
        }
        out[r] = f64::NEG_INFINITY;
    } else {
        for j in 0..cols {
            softmax[j * rows + r] = f64::NAN;
        }
        out[r] = m;
    }
}

/// Column-major row-wise `log_sum_exp` and normalized softmax weights.
///
/// `x` and `softmax` are column-major `rows x cols` (`entry(r, j)` at `j * rows + r`), and
/// `out` has length `rows`. Processes blocks of up to 64 rows so `maxes` and `sums` stay
/// L1-resident and every vector operation across rows runs unit-stride with zero index
/// gathers/scatters.
///
/// # Panics
/// Panics if `x.len() != rows * cols`, `out.len() != rows`, or
/// (`cols >= 2 && softmax.len() != rows * cols`).
pub fn log_sum_exp_cols(rows: usize, cols: usize, x: &[f64], out: &mut [f64], softmax: &mut [f64]) {
    let total = rows
        .checked_mul(cols)
        .expect("log_sum_exp_cols: rows * cols overflowed usize");
    assert_eq!(x.len(), total);
    assert_eq!(out.len(), rows);
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(f64::NEG_INFINITY);
        return;
    }
    if cols == 1 {
        out.copy_from_slice(x);
        return;
    }
    assert_eq!(softmax.len(), total);

    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if cfg!(all(target_feature = "avx2", target_feature = "fma"))
        || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slice lengths were asserted above.
        unsafe { log_sum_exp_cols_avx2(rows, cols, x, out, softmax) };
        return;
    }

    log_sum_exp_cols_scalar(rows, cols, x, out, softmax);
}

fn log_sum_exp_cols_scalar(
    rows: usize,
    cols: usize,
    x: &[f64],
    out: &mut [f64],
    softmax: &mut [f64],
) {
    const BLOCK: usize = 64;
    let mut maxes = [0.0_f64; BLOCK];
    let mut sums = [0.0_f64; BLOCK];
    let mut shifted = [0.0_f64; BLOCK];
    let mut ln_sums = [0.0_f64; BLOCK];

    let mut r0 = 0_usize;
    while r0 < rows {
        let nr = (rows - r0).min(BLOCK);
        maxes[..nr].copy_from_slice(&x[r0..r0 + nr]);
        for j in 1..cols {
            let col = &x[j * rows + r0..j * rows + r0 + nr];
            for r in 0..nr {
                let v = col[r];
                if v.is_nan() || v > maxes[r] {
                    maxes[r] = v;
                }
            }
        }
        let mut all_finite = true;
        for &m in &maxes[..nr] {
            all_finite &= m.is_finite();
        }
        if all_finite {
            sums[..nr].fill(0.0);
            for j in 0..cols {
                let col = &x[j * rows + r0..j * rows + r0 + nr];
                let w_col = &mut softmax[j * rows + r0..j * rows + r0 + nr];
                for r in 0..nr {
                    shifted[r] = col[r] - maxes[r];
                }
                exp_loop::<false>(&shifted[..nr], w_col);
                for r in 0..nr {
                    sums[r] += w_col[r];
                }
            }
            let mut sums_ok = true;
            for &s in &sums[..nr] {
                sums_ok &= s.is_finite() && s > 0.0;
            }
            if sums_ok {
                ln_loop::<false>(&sums[..nr], &mut ln_sums[..nr]);
                for r in 0..nr {
                    out[r0 + r] = maxes[r] + ln_sums[r];
                    sums[r] = 1.0 / sums[r];
                }
                for j in 0..cols {
                    let w_col = &mut softmax[j * rows + r0..j * rows + r0 + nr];
                    for r in 0..nr {
                        w_col[r] *= sums[r];
                    }
                }
                r0 += nr;
                continue;
            }
        }
        for r in 0..nr {
            log_sum_exp_col_row_fallback(rows, cols, r0 + r, x, out, softmax);
        }
        r0 += nr;
    }
}

/// Column-major AVX2+FMA `log_sum_exp` + softmax with fused `x - max -> exp -> sum` pass.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn log_sum_exp_cols_avx2(
    rows: usize,
    cols: usize,
    x: &[f64],
    out: &mut [f64],
    softmax: &mut [f64],
) {
    use core::arch::x86_64::{
        _CMP_GT_OQ, _CMP_LT_OQ, _CMP_UNORD_Q, _mm256_add_epi64, _mm256_add_pd, _mm256_and_pd,
        _mm256_blendv_pd, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_div_pd,
        _mm256_fmadd_pd, _mm256_fmsub_pd, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_max_pd,
        _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_slli_epi64, _mm256_storeu_pd, _mm256_sub_pd,
    };

    const BLOCK: usize = 64;
    let mut maxes = [0.0_f64; BLOCK];
    let mut sums = [0.0_f64; BLOCK];
    let mut ln_sums = [0.0_f64; BLOCK];

    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let round_magic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let bias_1022 = _mm256_set1_epi64x(1022);
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let zero = _mm256_setzero_pd();
    let exp_min = _mm256_set1_pd(EXP_MIN);
    let neg_inf = _mm256_set1_pd(f64::NEG_INFINITY);
    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let c0 = _mm256_set1_pd(EXP_C0);
    let c1 = _mm256_set1_pd(EXP_C1);
    let c2 = _mm256_set1_pd(EXP_C2);
    let c3 = _mm256_set1_pd(EXP_C3);
    let c4 = _mm256_set1_pd(EXP_C4);
    let c5 = _mm256_set1_pd(EXP_C5);
    let c6 = _mm256_set1_pd(EXP_C6);
    let c7 = _mm256_set1_pd(EXP_C7);
    let c8 = _mm256_set1_pd(EXP_C8);
    let c9 = _mm256_set1_pd(EXP_C9);
    let c10 = _mm256_set1_pd(EXP_C10);
    let c11 = _mm256_set1_pd(EXP_C11);

    let x_ptr = x.as_ptr();

    let mut r0 = 0_usize;
    while r0 < rows {
        let nr = (rows - r0).min(BLOCK);
        // 1. Row max across columns (unit-stride across rows, 8 rows per iteration).
        maxes[..nr].copy_from_slice(&x[r0..r0 + nr]);
        {
            let m_ptr = maxes.as_mut_ptr();
            for j in 1..cols {
                // SAFETY: `j * rows + r0 + nr <= rows * cols` and `nr <= BLOCK`.
                unsafe {
                    let col = x_ptr.add(j * rows + r0);
                    let mut i = 0_usize;
                    while i + 8 <= nr {
                        let m0 = _mm256_loadu_pd(m_ptr.add(i));
                        let m1 = _mm256_loadu_pd(m_ptr.add(i + 4));
                        let v0 = _mm256_loadu_pd(col.add(i));
                        let v1 = _mm256_loadu_pd(col.add(i + 4));
                        // NaN-propagating max (`_mm256_max_pd(m, v)` drops NaN in `m`).
                        let max0 = _mm256_blendv_pd(
                            _mm256_max_pd(m0, v0),
                            m0,
                            _mm256_cmp_pd::<_CMP_UNORD_Q>(m0, m0),
                        );
                        let max1 = _mm256_blendv_pd(
                            _mm256_max_pd(m1, v1),
                            m1,
                            _mm256_cmp_pd::<_CMP_UNORD_Q>(m1, m1),
                        );
                        _mm256_storeu_pd(m_ptr.add(i), max0);
                        _mm256_storeu_pd(m_ptr.add(i + 4), max1);
                        i += 8;
                    }
                    while i + 4 <= nr {
                        let m0 = _mm256_loadu_pd(m_ptr.add(i));
                        let v0 = _mm256_loadu_pd(col.add(i));
                        let max0 = _mm256_blendv_pd(
                            _mm256_max_pd(m0, v0),
                            m0,
                            _mm256_cmp_pd::<_CMP_UNORD_Q>(m0, m0),
                        );
                        _mm256_storeu_pd(m_ptr.add(i), max0);
                        i += 4;
                    }
                    while i < nr {
                        let v = *col.add(i);
                        let m = *m_ptr.add(i);
                        if v.is_nan() || v > m {
                            *m_ptr.add(i) = v;
                        }
                        i += 1;
                    }
                }
            }
        }

        // Check that all row maxima in this block are finite.
        let mut all_finite = true;
        {
            let m_ptr = maxes.as_ptr();
            let mut i = 0_usize;
            while i + 4 <= nr {
                // SAFETY: `i + 4 <= nr <= BLOCK`.
                unsafe {
                    let m0 = _mm256_loadu_pd(m_ptr.add(i));
                    let ok = _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_GT_OQ>(m0, neg_inf),
                        _mm256_cmp_pd::<_CMP_LT_OQ>(m0, pos_inf),
                    );
                    if _mm256_movemask_pd(ok) != 0b1111 {
                        all_finite = false;
                        break;
                    }
                }
                i += 4;
            }
            if all_finite {
                while i < nr {
                    all_finite &= maxes[i].is_finite();
                    i += 1;
                }
            }
        }

        if all_finite {
            // 2. Fused shift -> division-free exp -> store to `softmax` & accumulate `sums`.
            sums[..nr].fill(0.0);
            {
                let m_ptr = maxes.as_ptr();
                let s_ptr = sums.as_mut_ptr();
                let w_ptr = softmax.as_mut_ptr();
                for j in 0..cols {
                    // SAFETY: `j * rows + r0 + nr <= rows * cols` and `nr <= BLOCK`.
                    unsafe {
                        let col = x_ptr.add(j * rows + r0);
                        let wcol = w_ptr.add(j * rows + r0);
                        let mut i = 0_usize;
                        while i + 8 <= nr {
                            let d0 = _mm256_sub_pd(
                                _mm256_loadu_pd(col.add(i)),
                                _mm256_loadu_pd(m_ptr.add(i)),
                            );
                            let d1 = _mm256_sub_pd(
                                _mm256_loadu_pd(col.add(i + 4)),
                                _mm256_loadu_pd(m_ptr.add(i + 4)),
                            );
                            let sh0 = _mm256_fmadd_pd(d0, log2_e, round_magic);
                            let sh1 = _mm256_fmadd_pd(d1, log2_e, round_magic);
                            let k0 = _mm256_sub_pd(sh0, round_magic);
                            let k1 = _mm256_sub_pd(sh1, round_magic);
                            let hi0 = _mm256_fnmadd_pd(k0, ln2_hi, d0);
                            let hi1 = _mm256_fnmadd_pd(k1, ln2_hi, d1);
                            let lo0 = _mm256_mul_pd(k0, ln2_lo);
                            let lo1 = _mm256_mul_pd(k1, ln2_lo);
                            let r0v = _mm256_sub_pd(hi0, lo0);
                            let r1v = _mm256_sub_pd(hi1, lo1);
                            let r2_0 = _mm256_mul_pd(r0v, r0v);
                            let r2_1 = _mm256_mul_pd(r1v, r1v);
                            let r4_0 = _mm256_mul_pd(r2_0, r2_0);
                            let r4_1 = _mm256_mul_pd(r2_1, r2_1);
                            let r8_0 = _mm256_mul_pd(r4_0, r4_0);
                            let r8_1 = _mm256_mul_pd(r4_1, r4_1);

                            let p01_0 = _mm256_fmadd_pd(r0v, c1, c0);
                            let p01_1 = _mm256_fmadd_pd(r1v, c1, c0);
                            let p23_0 = _mm256_fmadd_pd(r0v, c3, c2);
                            let p23_1 = _mm256_fmadd_pd(r1v, c3, c2);
                            let p45_0 = _mm256_fmadd_pd(r0v, c5, c4);
                            let p45_1 = _mm256_fmadd_pd(r1v, c5, c4);
                            let p67_0 = _mm256_fmadd_pd(r0v, c7, c6);
                            let p67_1 = _mm256_fmadd_pd(r1v, c7, c6);
                            let p89_0 = _mm256_fmadd_pd(r0v, c9, c8);
                            let p89_1 = _mm256_fmadd_pd(r1v, c9, c8);
                            let pab_0 = _mm256_fmadd_pd(r0v, c11, c10);
                            let pab_1 = _mm256_fmadd_pd(r1v, c11, c10);

                            let p03_0 = _mm256_fmadd_pd(r2_0, p23_0, p01_0);
                            let p03_1 = _mm256_fmadd_pd(r2_1, p23_1, p01_1);
                            let p47_0 = _mm256_fmadd_pd(r2_0, p67_0, p45_0);
                            let p47_1 = _mm256_fmadd_pd(r2_1, p67_1, p45_1);
                            let p8b_0 = _mm256_fmadd_pd(r2_0, pab_0, p89_0);
                            let p8b_1 = _mm256_fmadd_pd(r2_1, pab_1, p89_1);

                            let p07_0 = _mm256_fmadd_pd(r4_0, p47_0, p03_0);
                            let p07_1 = _mm256_fmadd_pd(r4_1, p47_1, p03_1);
                            let p0 = _mm256_fmadd_pd(r8_0, p8b_0, p07_0);
                            let p1 = _mm256_fmadd_pd(r8_1, p8b_1, p07_1);
                            let y0 = _mm256_add_pd(
                                one,
                                _mm256_add_pd(hi0, _mm256_fmsub_pd(r2_0, p0, lo0)),
                            );
                            let y1 = _mm256_add_pd(
                                one,
                                _mm256_add_pd(hi1, _mm256_fmsub_pd(r2_1, p1, lo1)),
                            );

                            let hs0 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(
                                _mm256_add_epi64(_mm256_castpd_si256(sh0), bias_1022),
                            ));
                            let hs1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(
                                _mm256_add_epi64(_mm256_castpd_si256(sh1), bias_1022),
                            ));
                            let e0 = _mm256_blendv_pd(
                                _mm256_mul_pd(_mm256_mul_pd(y0, hs0), two),
                                zero,
                                _mm256_cmp_pd::<_CMP_LT_OQ>(d0, exp_min),
                            );
                            let e1 = _mm256_blendv_pd(
                                _mm256_mul_pd(_mm256_mul_pd(y1, hs1), two),
                                zero,
                                _mm256_cmp_pd::<_CMP_LT_OQ>(d1, exp_min),
                            );
                            _mm256_storeu_pd(wcol.add(i), e0);
                            _mm256_storeu_pd(wcol.add(i + 4), e1);
                            _mm256_storeu_pd(
                                s_ptr.add(i),
                                _mm256_add_pd(_mm256_loadu_pd(s_ptr.add(i)), e0),
                            );
                            _mm256_storeu_pd(
                                s_ptr.add(i + 4),
                                _mm256_add_pd(_mm256_loadu_pd(s_ptr.add(i + 4)), e1),
                            );
                            i += 8;
                        }
                        while i + 4 <= nr {
                            let d0 = _mm256_sub_pd(
                                _mm256_loadu_pd(col.add(i)),
                                _mm256_loadu_pd(m_ptr.add(i)),
                            );
                            let sh0 = _mm256_fmadd_pd(d0, log2_e, round_magic);
                            let k0 = _mm256_sub_pd(sh0, round_magic);
                            let hi0 = _mm256_fnmadd_pd(k0, ln2_hi, d0);
                            let lo0 = _mm256_mul_pd(k0, ln2_lo);
                            let r0v = _mm256_sub_pd(hi0, lo0);
                            let r2_0 = _mm256_mul_pd(r0v, r0v);
                            let r4_0 = _mm256_mul_pd(r2_0, r2_0);
                            let r8_0 = _mm256_mul_pd(r4_0, r4_0);
                            let p03_0 = _mm256_fmadd_pd(
                                r2_0,
                                _mm256_fmadd_pd(r0v, c3, c2),
                                _mm256_fmadd_pd(r0v, c1, c0),
                            );
                            let p47_0 = _mm256_fmadd_pd(
                                r2_0,
                                _mm256_fmadd_pd(r0v, c7, c6),
                                _mm256_fmadd_pd(r0v, c5, c4),
                            );
                            let p8b_0 = _mm256_fmadd_pd(
                                r2_0,
                                _mm256_fmadd_pd(r0v, c11, c10),
                                _mm256_fmadd_pd(r0v, c9, c8),
                            );
                            let p0 =
                                _mm256_fmadd_pd(r8_0, p8b_0, _mm256_fmadd_pd(r4_0, p47_0, p03_0));
                            let y0 = _mm256_add_pd(
                                one,
                                _mm256_add_pd(hi0, _mm256_fmsub_pd(r2_0, p0, lo0)),
                            );
                            let hs0 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(
                                _mm256_add_epi64(_mm256_castpd_si256(sh0), bias_1022),
                            ));
                            let e0 = _mm256_blendv_pd(
                                _mm256_mul_pd(_mm256_mul_pd(y0, hs0), two),
                                zero,
                                _mm256_cmp_pd::<_CMP_LT_OQ>(d0, exp_min),
                            );
                            _mm256_storeu_pd(wcol.add(i), e0);
                            _mm256_storeu_pd(
                                s_ptr.add(i),
                                _mm256_add_pd(_mm256_loadu_pd(s_ptr.add(i)), e0),
                            );
                            i += 4;
                        }
                        while i < nr {
                            let e = exp_one::<true>(*col.add(i) - *m_ptr.add(i));
                            *wcol.add(i) = e;
                            *s_ptr.add(i) += e;
                            i += 1;
                        }
                    }
                }
            }

            // Verify all sums are finite and positive (catches any hidden NaN from `_mm256_max_pd`).
            let mut sums_ok = true;
            {
                let s_ptr = sums.as_ptr();
                let mut i = 0_usize;
                while i + 4 <= nr {
                    // SAFETY: `i + 4 <= nr <= BLOCK`.
                    unsafe {
                        let s0 = _mm256_loadu_pd(s_ptr.add(i));
                        let ok = _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_GT_OQ>(s0, zero),
                            _mm256_cmp_pd::<_CMP_LT_OQ>(s0, pos_inf),
                        );
                        if _mm256_movemask_pd(ok) != 0b1111 {
                            sums_ok = false;
                            break;
                        }
                    }
                    i += 4;
                }
                if sums_ok {
                    while i < nr {
                        sums_ok &= sums[i].is_finite() && sums[i] > 0.0;
                        i += 1;
                    }
                }
            }

            if sums_ok {
                // 3. `out = max + ln(sum)` and `sums = 1 / sum`.
                // SAFETY: `nr <= BLOCK`; both pointers are valid for `nr` elements.
                unsafe { ln_avx2(sums.as_ptr(), ln_sums.as_mut_ptr(), nr) };
                {
                    let m_ptr = maxes.as_ptr();
                    let ls_ptr = ln_sums.as_ptr();
                    let s_ptr = sums.as_mut_ptr();
                    let o_ptr = out.as_mut_ptr();
                    let mut i = 0_usize;
                    while i + 4 <= nr {
                        // SAFETY: `i + 4 <= nr <= BLOCK` and `r0 + i + 4 <= rows`.
                        unsafe {
                            let m0 = _mm256_loadu_pd(m_ptr.add(i));
                            let l0 = _mm256_loadu_pd(ls_ptr.add(i));
                            let s0 = _mm256_loadu_pd(s_ptr.add(i));
                            _mm256_storeu_pd(o_ptr.add(r0 + i), _mm256_add_pd(m0, l0));
                            _mm256_storeu_pd(s_ptr.add(i), _mm256_div_pd(one, s0));
                        }
                        i += 4;
                    }
                    while i < nr {
                        // SAFETY: `i < nr <= BLOCK` and `r0 + i < rows`.
                        unsafe {
                            *o_ptr.add(r0 + i) = *m_ptr.add(i) + *ls_ptr.add(i);
                            *s_ptr.add(i) = 1.0 / *s_ptr.add(i);
                        }
                        i += 1;
                    }
                }

                // 4. Normalize softmax weights across columns (unit-stride AVX2).
                {
                    let s_ptr = sums.as_ptr();
                    let w_ptr = softmax.as_mut_ptr();
                    for j in 0..cols {
                        // SAFETY: `j * rows + r0 + nr <= rows * cols` and `nr <= BLOCK`.
                        unsafe {
                            let wcol = w_ptr.add(j * rows + r0);
                            let mut i = 0_usize;
                            while i + 8 <= nr {
                                let w0 = _mm256_loadu_pd(wcol.add(i));
                                let w1 = _mm256_loadu_pd(wcol.add(i + 4));
                                let inv0 = _mm256_loadu_pd(s_ptr.add(i));
                                let inv1 = _mm256_loadu_pd(s_ptr.add(i + 4));
                                _mm256_storeu_pd(wcol.add(i), _mm256_mul_pd(w0, inv0));
                                _mm256_storeu_pd(wcol.add(i + 4), _mm256_mul_pd(w1, inv1));
                                i += 8;
                            }
                            while i + 4 <= nr {
                                let w0 = _mm256_loadu_pd(wcol.add(i));
                                let inv0 = _mm256_loadu_pd(s_ptr.add(i));
                                _mm256_storeu_pd(wcol.add(i), _mm256_mul_pd(w0, inv0));
                                i += 4;
                            }
                            while i < nr {
                                *wcol.add(i) *= *s_ptr.add(i);
                                i += 1;
                            }
                        }
                    }
                }
                r0 += nr;
                continue;
            }
        }

        for r in 0..nr {
            log_sum_exp_col_row_fallback(rows, cols, r0 + r, x, out, softmax);
        }
        r0 += nr;
    }
}

dispatch!(
    /// `out[i] = ln(1 + exp(x[i]))` and its derivative `sigmoid[i] = 1 / (1 + exp(-x[i]))`.
    softplus, softplus_loop, (x: &[f64], out: &mut [f64], sigmoid: &mut [f64])
);

/// `out[i] = ln(exp(a[i]) + exp(b[i]))` and its derivatives in `a` and `b`. Terms equal to
/// `-inf` contribute nothing. Uses 2×4 unrolled AVX2+FMA on `x86_64`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn log_add_exp(a: &[f64], b: &[f64], out: &mut [f64], da: &mut [f64], db: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    assert_eq!(a.len(), da.len());
    assert_eq!(a.len(), db.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if a.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe {
            log_add_exp_avx2(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                da.as_mut_ptr(),
                db.as_mut_ptr(),
                a.len(),
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(a: &[f64], b: &[f64], out: &mut [f64], da: &mut [f64], db: &mut [f64]) {
            log_add_exp_loop::<true>(a, b, out, da, db);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(a, b, out, da, db) };
            return;
        }
    }
    log_add_exp_loop::<false>(a, b, out, da, db);
}

/// 2×4 unrolled AVX2+FMA `log_add_exp` and partial derivatives `da`, `db`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
unsafe fn log_add_exp_avx2(
    a: *const f64,
    b: *const f64,
    out: *mut f64,
    da: *mut f64,
    db: *mut f64,
    n: usize,
) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GT_OQ, _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd, _mm256_cmp_pd,
        _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };

    let one = _mm256_set1_pd(1.0);
    let zero = _mm256_setzero_pd();
    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let neg_inf = _mm256_set1_pd(f64::NEG_INFINITY);

    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so all loads/stores at `i..i+8` are in bounds and AVX2+FMA is active.
        unsafe {
            let a0 = _mm256_loadu_pd(a.add(i));
            let a1 = _mm256_loadu_pd(a.add(i + 4));
            let b0 = _mm256_loadu_pd(b.add(i));
            let b1 = _mm256_loadu_pd(b.add(i + 4));
            let aw0 = _mm256_cmp_pd::<_CMP_GT_OQ>(a0, b0);
            let aw1 = _mm256_cmp_pd::<_CMP_GT_OQ>(a1, b1);
            let hi0 = _mm256_blendv_pd(b0, a0, aw0);
            let hi1 = _mm256_blendv_pd(b1, a1, aw1);
            let lo0 = _mm256_blendv_pd(a0, b0, aw0);
            let lo1 = _mm256_blendv_pd(a1, b1, aw1);
            let gap0 = exp_nonpos_4_avx2(_mm256_sub_pd(lo0, hi0));
            let gap1 = exp_nonpos_4_avx2(_mm256_sub_pd(lo1, hi1));
            let m0 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_EQ_OQ>(lo0, neg_inf),
                _mm256_cmp_pd::<_CMP_EQ_OQ>(hi0, hi0),
            );
            let m1 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_EQ_OQ>(lo1, neg_inf),
                _mm256_cmp_pd::<_CMP_EQ_OQ>(hi1, hi1),
            );
            let e0 = _mm256_blendv_pd(gap0, zero, m0);
            let e1 = _mm256_blendv_pd(gap1, zero, m1);
            let inv0 = _mm256_div_pd(one, _mm256_add_pd(one, e0));
            let inv1 = _mm256_div_pd(one, _mm256_add_pd(one, e1));
            let sum0 = _mm256_add_pd(hi0, ln_1p_unit_4_avx2(e0));
            let sum1 = _mm256_add_pd(hi1, ln_1p_unit_4_avx2(e1));
            let bp0 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_EQ_OQ>(hi0, pos_inf),
                _mm256_cmp_pd::<_CMP_EQ_OQ>(lo0, pos_inf),
            );
            let bp1 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_EQ_OQ>(hi1, pos_inf),
                _mm256_cmp_pd::<_CMP_EQ_OQ>(lo1, pos_inf),
            );
            let ei0 = _mm256_mul_pd(e0, inv0);
            let ei1 = _mm256_mul_pd(e1, inv1);
            _mm256_storeu_pd(out.add(i), _mm256_blendv_pd(sum0, pos_inf, bp0));
            _mm256_storeu_pd(out.add(i + 4), _mm256_blendv_pd(sum1, pos_inf, bp1));
            _mm256_storeu_pd(da.add(i), _mm256_blendv_pd(ei0, inv0, aw0));
            _mm256_storeu_pd(da.add(i + 4), _mm256_blendv_pd(ei1, inv1, aw1));
            _mm256_storeu_pd(db.add(i), _mm256_blendv_pd(inv0, ei0, aw0));
            _mm256_storeu_pd(db.add(i + 4), _mm256_blendv_pd(inv1, ei1, aw1));
        }
        i += 8;
    }
    if i < n {
        let rem = n - i;
        // SAFETY: `i + rem == n`, so all tail slices are in bounds and non-overlapping.
        unsafe {
            log_add_exp_loop::<true>(
                core::slice::from_raw_parts(a.add(i), rem),
                core::slice::from_raw_parts(b.add(i), rem),
                core::slice::from_raw_parts_mut(out.add(i), rem),
                core::slice::from_raw_parts_mut(da.add(i), rem),
                core::slice::from_raw_parts_mut(db.add(i), rem),
            );
        }
    }
}

/// `out[i] = ln(exp(a[i]) - exp(b[i]))` (Stan `log_diff_exp`).
#[inline(always)]
fn log_diff_exp_loop<const FMA: bool>(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len().min(a.len()).min(b.len());
    let (a, b, out) = (&a[..n], &b[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = crate::special::log_diff_exp(a[i], b[i]);
    }
}

/// `out[i] = ln(exp(a[i]) - exp(b[i]))` with an AVX2+FMA fast path on `x86_64`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn log_diff_exp(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if a.len() >= 4
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { log_diff_exp_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len()) };
        return;
    }
    log_diff_exp_loop::<false>(a, b, out);
}

/// 4-wide AVX2+FMA `log_diff_exp(a, b)` for `b < a`, finite `a`, and `b - a < -1e-300`,
/// with exact scalar fallback on edge chunks (`a == b`, `b > a`, `NaN`, `±Inf`, subnormal gaps).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines)]
unsafe fn log_diff_exp_avx2(a: *const f64, b: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd,
        _mm256_and_pd, _mm256_blendv_pd, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_div_pd, _mm256_fmadd_pd, _mm256_fmsub_pd, _mm256_fnmadd_pd, _mm256_loadu_pd,
        _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_slli_epi64, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let neg_ln2 = _mm256_set1_pd(-core::f64::consts::LN_2);
    let neg_tiny = _mm256_set1_pd(-1e-300);
    let exp_min = _mm256_set1_pd(EXP_MIN);
    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let rmagic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let bias_1022 = _mm256_set1_epi64x(1022);
    let c0 = _mm256_set1_pd(EXP_C0);
    let c1 = _mm256_set1_pd(EXP_C1);
    let c2 = _mm256_set1_pd(EXP_C2);
    let c3 = _mm256_set1_pd(EXP_C3);
    let c4 = _mm256_set1_pd(EXP_C4);
    let c5 = _mm256_set1_pd(EXP_C5);
    let c6 = _mm256_set1_pd(EXP_C6);
    let c7 = _mm256_set1_pd(EXP_C7);
    let c8 = _mm256_set1_pd(EXP_C8);
    let c9 = _mm256_set1_pd(EXP_C9);
    let c10 = _mm256_set1_pd(EXP_C10);
    let c11 = _mm256_set1_pd(EXP_C11);

    let mut i = 0_usize;
    while i.checked_add(4).is_some_and(|end| end <= n) {
        // SAFETY: `i + 4 <= n`, so loads/stores at `i..i+4` are in bounds and AVX2+FMA is active.
        unsafe {
            let av = _mm256_loadu_pd(a.add(i));
            let bv = _mm256_loadu_pd(b.add(i));
            let d = _mm256_sub_pd(bv, av);
            let ok = _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_LT_OQ>(bv, av),
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(_mm256_sub_pd(av, av), zero),
                ),
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_LT_OQ>(d, neg_tiny),
                    _mm256_cmp_pd::<_CMP_GE_OQ>(d, exp_min),
                ),
            );
            if _mm256_movemask_pd(ok) == 0b1111 {
                let sh = _mm256_fmadd_pd(d, log2_e, rmagic);
                let k = _mm256_sub_pd(sh, rmagic);
                let hi = _mm256_fnmadd_pd(k, ln2_hi, d);
                let lo = _mm256_mul_pd(k, ln2_lo);
                let r = _mm256_sub_pd(hi, lo);
                let r2 = _mm256_mul_pd(r, r);
                let r4 = _mm256_mul_pd(r2, r2);
                let r8 = _mm256_mul_pd(r4, r4);
                let p01 = _mm256_fmadd_pd(r, c1, c0);
                let p23 = _mm256_fmadd_pd(r, c3, c2);
                let p45 = _mm256_fmadd_pd(r, c5, c4);
                let p67 = _mm256_fmadd_pd(r, c7, c6);
                let p89 = _mm256_fmadd_pd(r, c9, c8);
                let pab = _mm256_fmadd_pd(r, c11, c10);
                let p03 = _mm256_fmadd_pd(r2, p23, p01);
                let p47 = _mm256_fmadd_pd(r2, p67, p45);
                let p8b = _mm256_fmadd_pd(r2, pab, p89);
                let p07 = _mm256_fmadd_pd(r4, p47, p03);
                let p = _mm256_fmadd_pd(r8, p8b, p07);
                let f = _mm256_add_pd(hi, _mm256_fmsub_pd(r2, p, lo));
                let hs = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                    _mm256_castpd_si256(sh),
                    bias_1022,
                )));
                // Far branch (`EXP_MIN <= d <= -ln 2`): `e = exp(d) in (0, 0.5]`, `u1 + err1 = 1 - e`.
                let e = _mm256_mul_pd(_mm256_mul_pd(_mm256_add_pd(one, f), hs), two);
                let neg_e = _mm256_sub_pd(zero, e);
                let u1 = _mm256_add_pd(one, neg_e);
                let v1 = _mm256_sub_pd(u1, one);
                let err1 = _mm256_add_pd(
                    _mm256_sub_pd(one, _mm256_sub_pd(u1, v1)),
                    _mm256_sub_pd(neg_e, v1),
                );
                // Close branch (`-ln 2 < d < 0`): `s = 2^k in {0.5, 1.0}`, `u2 = (1 - s) - s * f`.
                let s = _mm256_mul_pd(hs, two);
                let u2 = _mm256_fnmadd_pd(s, f, _mm256_sub_pd(one, s));

                let is_close = _mm256_cmp_pd::<_CMP_GT_OQ>(d, neg_ln2);
                let u = _mm256_blendv_pd(u1, u2, is_close);
                let err = _mm256_blendv_pd(err1, zero, is_close);
                let lnu = _mm256_add_pd(ln_4_avx2(u), _mm256_div_pd(err, u));
                _mm256_storeu_pd(out.add(i), _mm256_add_pd(av, lnu));
            } else {
                for k in 0..4 {
                    *out.add(i + k) = crate::special::log_diff_exp(*a.add(i + k), *b.add(i + k));
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = crate::special::log_diff_exp(*a.add(i), *b.add(i));
        }
        i += 1;
    }
}

/// `out[i] = -1.0 / (b[i] - a[i]).exp_m1()` (`d/da log_diff_exp(a, b)`).
#[inline(always)]
fn log_diff_exp_da_loop<const FMA: bool>(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len().min(a.len()).min(b.len());
    let (a, b, out) = (&a[..n], &b[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = -1.0 / (b[i] - a[i]).exp_m1();
    }
}

/// `out[i] = -1.0 / (b[i] - a[i]).exp_m1()` with an AVX2+FMA fast path on `x86_64`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn log_diff_exp_da(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if a.len() >= 4
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { log_diff_exp_da_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len()) };
        return;
    }
    log_diff_exp_da_loop::<false>(a, b, out);
}

/// 4-wide AVX2+FMA `-1.0 / expm1(b - a)` for `b < a` with exact scalar fallback on edge chunks.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn log_diff_exp_da_avx2(a: *const f64, b: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_blendv_pd,
        _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_fmadd_pd,
        _mm256_fmsub_pd, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_slli_epi64, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let one = _mm256_set1_pd(1.0);
    let neg_one = _mm256_set1_pd(-1.0);
    let two = _mm256_set1_pd(2.0);
    let neg_tiny = _mm256_set1_pd(-1e-300);
    let neg_sat = _mm256_set1_pd(-37.0);
    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let rmagic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let bias_1022 = _mm256_set1_epi64x(1022);
    let c0 = _mm256_set1_pd(EXP_C0);
    let c1 = _mm256_set1_pd(EXP_C1);
    let c2 = _mm256_set1_pd(EXP_C2);
    let c3 = _mm256_set1_pd(EXP_C3);
    let c4 = _mm256_set1_pd(EXP_C4);
    let c5 = _mm256_set1_pd(EXP_C5);
    let c6 = _mm256_set1_pd(EXP_C6);
    let c7 = _mm256_set1_pd(EXP_C7);
    let c8 = _mm256_set1_pd(EXP_C8);
    let c9 = _mm256_set1_pd(EXP_C9);
    let c10 = _mm256_set1_pd(EXP_C10);
    let c11 = _mm256_set1_pd(EXP_C11);

    let mut i = 0_usize;
    while i.checked_add(4).is_some_and(|end| end <= n) {
        // SAFETY: `i + 4 <= n`, so loads/stores at `i..i+4` are in bounds and AVX2+FMA is active.
        unsafe {
            let av = _mm256_loadu_pd(a.add(i));
            let bv = _mm256_loadu_pd(b.add(i));
            let d = _mm256_sub_pd(bv, av);
            if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(d, neg_tiny)) == 0b1111 {
                let d_clamped =
                    _mm256_blendv_pd(neg_sat, d, _mm256_cmp_pd::<_CMP_GT_OQ>(d, neg_sat));
                let sh = _mm256_fmadd_pd(d_clamped, log2_e, rmagic);
                let k = _mm256_sub_pd(sh, rmagic);
                let hi = _mm256_fnmadd_pd(k, ln2_hi, d_clamped);
                let lo = _mm256_mul_pd(k, ln2_lo);
                let r = _mm256_sub_pd(hi, lo);
                let r2 = _mm256_mul_pd(r, r);
                let r4 = _mm256_mul_pd(r2, r2);
                let r8 = _mm256_mul_pd(r4, r4);
                let p01 = _mm256_fmadd_pd(r, c1, c0);
                let p23 = _mm256_fmadd_pd(r, c3, c2);
                let p45 = _mm256_fmadd_pd(r, c5, c4);
                let p67 = _mm256_fmadd_pd(r, c7, c6);
                let p89 = _mm256_fmadd_pd(r, c9, c8);
                let pab = _mm256_fmadd_pd(r, c11, c10);
                let p03 = _mm256_fmadd_pd(r2, p23, p01);
                let p47 = _mm256_fmadd_pd(r2, p67, p45);
                let p8b = _mm256_fmadd_pd(r2, pab, p89);
                let p07 = _mm256_fmadd_pd(r4, p47, p03);
                let p = _mm256_fmadd_pd(r8, p8b, p07);
                let f = _mm256_add_pd(hi, _mm256_fmsub_pd(r2, p, lo));
                let hs = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                    _mm256_castpd_si256(sh),
                    bias_1022,
                )));
                let s = _mm256_mul_pd(hs, two);
                let em1 = _mm256_fmadd_pd(s, f, _mm256_sub_pd(s, one));
                let em1 = _mm256_blendv_pd(neg_one, em1, _mm256_cmp_pd::<_CMP_GT_OQ>(d, neg_sat));
                _mm256_storeu_pd(out.add(i), _mm256_div_pd(neg_one, em1));
            } else {
                for k in 0..4 {
                    *out.add(i + k) = -1.0 / (*b.add(i + k) - *a.add(i + k)).exp_m1();
                }
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = -1.0 / (*b.add(i) - *a.add(i)).exp_m1();
        }
        i += 1;
    }
}

/// `out[i] = x[i].exp_m1()`.
#[inline(always)]
fn expm1_loop(x: &[f64], out: &mut [f64]) {
    let n = out.len().min(x.len());
    let (x, out) = (&x[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = x[i].exp_m1();
    }
}

/// `out[i] = exp(x[i]) - 1` with an AVX2+FMA fast path on `x86_64`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn expm1(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if x.len() >= 8
        && (cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    {
        // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA; slices have equal length.
        unsafe { expm1_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    expm1_loop(x, out);
}

/// 2×4 unrolled AVX2+FMA `expm1(x)` for `x in (-37.0, 708.0)`, exact fallback outside.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn expm1_avx2(x: *const f64, out: *mut f64, n: usize) {
    use core::arch::x86_64::{
        _CMP_EQ_OQ, _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_epi64, _mm256_add_pd, _mm256_and_pd,
        _mm256_blendv_pd, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_fmsub_pd, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd, _mm256_slli_epi64, _mm256_storeu_pd,
        _mm256_sub_pd,
    };

    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let two = _mm256_set1_pd(2.0);
    let lo_lim = _mm256_set1_pd(-37.0);
    let hi_lim = _mm256_set1_pd(708.0);
    let log2_e = _mm256_set1_pd(core::f64::consts::LOG2_E);
    let rmagic = _mm256_set1_pd(ROUND_MAGIC);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let bias_1022 = _mm256_set1_epi64x(1022);
    let c0 = _mm256_set1_pd(EXP_C0);
    let c1 = _mm256_set1_pd(EXP_C1);
    let c2 = _mm256_set1_pd(EXP_C2);
    let c3 = _mm256_set1_pd(EXP_C3);
    let c4 = _mm256_set1_pd(EXP_C4);
    let c5 = _mm256_set1_pd(EXP_C5);
    let c6 = _mm256_set1_pd(EXP_C6);
    let c7 = _mm256_set1_pd(EXP_C7);
    let c8 = _mm256_set1_pd(EXP_C8);
    let c9 = _mm256_set1_pd(EXP_C9);
    let c10 = _mm256_set1_pd(EXP_C10);
    let c11 = _mm256_set1_pd(EXP_C11);

    let mut i = 0_usize;
    while i.checked_add(8).is_some_and(|end| end <= n) {
        // SAFETY: `i + 8 <= n`, so loads/stores at `i..i+8` are in bounds and AVX2+FMA is active.
        unsafe {
            let x0 = _mm256_loadu_pd(x.add(i));
            let x1 = _mm256_loadu_pd(x.add(i + 4));
            let ok0 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(x0, lo_lim),
                _mm256_cmp_pd::<_CMP_LT_OQ>(x0, hi_lim),
            );
            let ok1 = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(x1, lo_lim),
                _mm256_cmp_pd::<_CMP_LT_OQ>(x1, hi_lim),
            );
            if (_mm256_movemask_pd(ok0) & _mm256_movemask_pd(ok1)) == 0b1111 {
                let sh0 = _mm256_fmadd_pd(x0, log2_e, rmagic);
                let sh1 = _mm256_fmadd_pd(x1, log2_e, rmagic);
                let k0 = _mm256_sub_pd(sh0, rmagic);
                let k1 = _mm256_sub_pd(sh1, rmagic);
                let hi0 = _mm256_fnmadd_pd(k0, ln2_hi, x0);
                let hi1 = _mm256_fnmadd_pd(k1, ln2_hi, x1);
                let lo0 = _mm256_mul_pd(k0, ln2_lo);
                let lo1 = _mm256_mul_pd(k1, ln2_lo);
                let r0 = _mm256_sub_pd(hi0, lo0);
                let r1 = _mm256_sub_pd(hi1, lo1);
                let r2_0 = _mm256_mul_pd(r0, r0);
                let r2_1 = _mm256_mul_pd(r1, r1);
                let r4_0 = _mm256_mul_pd(r2_0, r2_0);
                let r4_1 = _mm256_mul_pd(r2_1, r2_1);
                let r8_0 = _mm256_mul_pd(r4_0, r4_0);
                let r8_1 = _mm256_mul_pd(r4_1, r4_1);
                let p01_0 = _mm256_fmadd_pd(r0, c1, c0);
                let p01_1 = _mm256_fmadd_pd(r1, c1, c0);
                let p23_0 = _mm256_fmadd_pd(r0, c3, c2);
                let p23_1 = _mm256_fmadd_pd(r1, c3, c2);
                let p45_0 = _mm256_fmadd_pd(r0, c5, c4);
                let p45_1 = _mm256_fmadd_pd(r1, c5, c4);
                let p67_0 = _mm256_fmadd_pd(r0, c7, c6);
                let p67_1 = _mm256_fmadd_pd(r1, c7, c6);
                let p89_0 = _mm256_fmadd_pd(r0, c9, c8);
                let p89_1 = _mm256_fmadd_pd(r1, c9, c8);
                let pab_0 = _mm256_fmadd_pd(r0, c11, c10);
                let pab_1 = _mm256_fmadd_pd(r1, c11, c10);
                let p03_0 = _mm256_fmadd_pd(r2_0, p23_0, p01_0);
                let p03_1 = _mm256_fmadd_pd(r2_1, p23_1, p01_1);
                let p47_0 = _mm256_fmadd_pd(r2_0, p67_0, p45_0);
                let p47_1 = _mm256_fmadd_pd(r2_1, p67_1, p45_1);
                let p8b_0 = _mm256_fmadd_pd(r2_0, pab_0, p89_0);
                let p8b_1 = _mm256_fmadd_pd(r2_1, pab_1, p89_1);
                let p07_0 = _mm256_fmadd_pd(r4_0, p47_0, p03_0);
                let p07_1 = _mm256_fmadd_pd(r4_1, p47_1, p03_1);
                let p0 = _mm256_fmadd_pd(r8_0, p8b_0, p07_0);
                let p1 = _mm256_fmadd_pd(r8_1, p8b_1, p07_1);
                let f0 = _mm256_add_pd(hi0, _mm256_fmsub_pd(r2_0, p0, lo0));
                let f1 = _mm256_add_pd(hi1, _mm256_fmsub_pd(r2_1, p1, lo1));
                let hs0 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                    _mm256_castpd_si256(sh0),
                    bias_1022,
                )));
                let hs1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
                    _mm256_castpd_si256(sh1),
                    bias_1022,
                )));
                let s0 = _mm256_mul_pd(hs0, two);
                let s1 = _mm256_mul_pd(hs1, two);
                let res0 = _mm256_fmadd_pd(s0, f0, _mm256_sub_pd(s0, one));
                let res1 = _mm256_fmadd_pd(s1, f1, _mm256_sub_pd(s1, one));
                // Preserve IEEE-754 signed zero: `expm1(-0.0) == -0.0`.
                let is_zero0 = _mm256_cmp_pd::<_CMP_EQ_OQ>(x0, zero);
                let is_zero1 = _mm256_cmp_pd::<_CMP_EQ_OQ>(x1, zero);
                _mm256_storeu_pd(out.add(i), _mm256_blendv_pd(res0, x0, is_zero0));
                _mm256_storeu_pd(out.add(i + 4), _mm256_blendv_pd(res1, x1, is_zero1));
            } else {
                for k in 0..8 {
                    *out.add(i + k) = (*x.add(i + k)).exp_m1();
                }
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *out.add(i) = (*x.add(i)).exp_m1();
        }
        i += 1;
    }
}

/// One argument of an elementwise operation.
#[derive(Clone, Copy, Debug)]
pub enum Operand<'a> {
    /// One value per element.
    Slice(&'a [f64]),
    /// The same value for every element.
    Same(f64),
}

/// Inline `out[i] = f(a[i], b[i])` for callers already compiled under a target-feature dispatch.
#[inline(always)]
pub fn zip_with_inlined(f: impl Fn(f64, f64) -> f64, a: Operand, b: Operand, out: &mut [f64]) {
    let n = out.len();
    match (a, b) {
        (Operand::Slice(a), Operand::Slice(b)) => {
            let (a, b) = (&a[..n], &b[..n]);
            for i in 0..n {
                out[i] = f(a[i], b[i]);
            }
        }
        (Operand::Slice(a), Operand::Same(b)) => {
            let a = &a[..n];
            for i in 0..n {
                out[i] = f(a[i], b);
            }
        }
        (Operand::Same(a), Operand::Slice(b)) => {
            let b = &b[..n];
            for i in 0..n {
                out[i] = f(a, b[i]);
            }
        }
        (Operand::Same(a), Operand::Same(b)) => out.fill(f(a, b)),
    }
}

/// Inline `dst[i] += x[i] * k[i]` for callers already compiled under a target-feature dispatch.
#[inline(always)]
pub fn add_product_inlined<const FMA: bool>(dst: &mut [f64], x: &[f64], k: Operand) {
    match k {
        Operand::Slice(k) => add_product_loop::<FMA>(dst, x, k),
        Operand::Same(k) => {
            let n = dst.len().min(x.len());
            let (dst, x) = (&mut dst[..n], &x[..n]);
            for i in 0..n {
                dst[i] = madd::<FMA>(x[i], k, dst[i]);
            }
        }
    }
}

/// Inline `out[i] = exp(x[i])` for callers already compiled under a target-feature dispatch.
#[inline(always)]
pub fn exp_inlined<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    exp_loop::<FMA>(x, out);
}

/// Inline `out[i] = ln(x[i])` for callers already compiled under a target-feature dispatch.
#[inline(always)]
pub fn ln_inlined<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    ln_loop::<FMA>(x, out);
}

/// Inline `out[i] = tanh(x[i])` for callers already compiled under a target-feature dispatch.
#[inline(always)]
pub fn tanh_inlined<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    tanh_loop::<FMA>(x, out);
}

/// Inline `out[i] = ln(1 + exp(x[i]))` and `sigmoid[i] = 1 / (1 + exp(-x[i]))`.
#[inline(always)]
pub fn softplus_inlined<const FMA: bool>(x: &[f64], out: &mut [f64], sigmoid: &mut [f64]) {
    softplus_loop::<FMA>(x, out, sigmoid);
}

/// Inline `out[i] = 1 / (1 + exp(-x[i]))` and its derivative `deriv[i]`.
#[inline(always)]
pub fn sigmoid_inlined<const FMA: bool>(x: &[f64], out: &mut [f64], deriv: &mut [f64]) {
    sigmoid_loop::<FMA>(x, out, deriv);
}

/// Inline `out[i] = ln(exp(a[i]) + exp(b[i]))` and its partials `da`, `db`.
#[inline(always)]
pub fn log_add_exp_inlined<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    da: &mut [f64],
    db: &mut [f64],
) {
    log_add_exp_loop::<FMA>(a, b, out, da, db);
}

/// Inline `out[i] = ln(exp(a[i]) - exp(b[i]))`.
#[inline(always)]
pub fn log_diff_exp_inlined<const FMA: bool>(a: &[f64], b: &[f64], out: &mut [f64]) {
    log_diff_exp_loop::<FMA>(a, b, out);
}

/// Inline `out[i] = -1.0 / (b[i] - a[i]).exp_m1()`.
#[inline(always)]
pub fn log_diff_exp_da_inlined<const FMA: bool>(a: &[f64], b: &[f64], out: &mut [f64]) {
    log_diff_exp_da_loop::<FMA>(a, b, out);
}

/// Inline `out[i] = exp(x[i]) - 1`.
#[inline(always)]
pub fn expm1_inlined(x: &[f64], out: &mut [f64]) {
    expm1_loop(x, out);
}

/// Inline `out[i] = erf(x[i])`.
#[inline(always)]
pub fn erf_inlined<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    erf_loop::<FMA>(x, out);
}

/// Inline `out[i] = ln Phi(x[i])`.
#[inline(always)]
pub fn normal_lcdf_inlined<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    normal_lcdf_loop::<FMA>(x, out);
}

/// Inline `out[i] = ln(1 - Phi(x[i]))`.
#[inline(always)]
pub fn normal_lccdf_inlined<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    normal_lccdf_loop::<FMA>(x, out);
}

/// Inline `out[i] = ln |Gamma(x[i])|`.
#[inline(always)]
pub fn lgamma_inlined<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    lgamma_loop::<FMA>(x, out);
}

/// Inline `dst[i] += g[i] * digamma(x[i])` (zero when `g[i] == 0`).
#[inline(always)]
pub fn add_lgamma_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    add_lgamma_grad_loop::<FMA>(dst, g, x);
}

/// Inline `dst[i] += g[i] * phi(x[i]) / Phi(x[i])`.
#[inline(always)]
pub fn add_normal_lcdf_grad_inlined<const FMA: bool>(
    dst: &mut [f64],
    g: &[f64],
    x: &[f64],
    out: &[f64],
) {
    add_normal_lcdf_grad_loop::<FMA>(dst, g, x, out);
}

/// Inline `dst[i] -= g[i] * phi(x[i]) / (1 - Phi(x[i]))`.
#[inline(always)]
pub fn add_normal_lccdf_grad_inlined<const FMA: bool>(
    dst: &mut [f64],
    g: &[f64],
    x: &[f64],
    out: &[f64],
) {
    add_normal_lccdf_grad_loop::<FMA>(dst, g, x, out);
}

/// Inline `dst[i] += g[i] * (2 / sqrt(pi)) * exp(-x[i]^2)`.
#[inline(always)]
pub fn add_erf_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    add_erf_grad_loop::<FMA>(dst, g, x);
}

/// Inline `sum_i x[i] * k[i]` for callers already compiled under a target-feature dispatch.
#[inline(always)]
#[must_use]
pub fn sum_product_inlined<const FMA: bool>(x: &[f64], k: Operand) -> f64 {
    match k {
        Operand::Slice(k) => {
            let n = x.len().min(k.len());
            let (x, k) = (&x[..n], &k[..n]);
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut i = 0_usize;
            while i + 4 <= n {
                s0 = madd::<FMA>(x[i], k[i], s0);
                s1 = madd::<FMA>(x[i + 1], k[i + 1], s1);
                s2 = madd::<FMA>(x[i + 2], k[i + 2], s2);
                s3 = madd::<FMA>(x[i + 3], k[i + 3], s3);
                i += 4;
            }
            let mut tail = 0.0_f64;
            while i < n {
                tail = madd::<FMA>(x[i], k[i], tail);
                i += 1;
            }
            ((s0 + s1) + (s2 + s3)) + tail
        }
        Operand::Same(k) => {
            let n = x.len();
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut i = 0_usize;
            while i + 4 <= n {
                s0 += x[i];
                s1 += x[i + 1];
                s2 += x[i + 2];
                s3 += x[i + 3];
                i += 4;
            }
            let mut tail = 0.0_f64;
            while i < n {
                tail += x[i];
                i += 1;
            }
            k * (((s0 + s1) + (s2 + s3)) + tail)
        }
    }
}

/// Direct AVX2+FMA `exp` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn exp_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { exp_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        exp_loop::<true>(x, out);
    }
}

/// Direct AVX2+FMA `ln` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn ln_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { ln_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        ln_loop::<true>(x, out);
    }
}

/// Direct AVX2+FMA `tanh` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn tanh_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { tanh_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        tanh_loop::<true>(x, out);
    }
}

/// Direct AVX2+FMA `normal_lcdf` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn normal_lcdf_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { normal_lcdf_avx2::<false>(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        normal_lcdf_loop::<true>(x, out);
    }
}

/// Direct AVX2+FMA `normal_lccdf` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn normal_lccdf_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { normal_lcdf_avx2::<true>(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        normal_lccdf_loop::<true>(x, out);
    }
}

/// Direct AVX2+FMA `hypot` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `a.len() != b.len()` or `a.len() != out.len()`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn hypot_avx2_slice(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    if a.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { hypot_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len()) };
    } else {
        hypot_loop::<true>(a, b, out);
    }
}

/// Direct AVX2+FMA `ln1p` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn ln1p_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 4 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { ln1p_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        ln1p_inlined(x, out);
    }
}

/// Direct AVX2+FMA `log1p_sq` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn log1p_sq_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 4 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { log1p_sq_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        log1p_sq_inlined(x, out);
    }
}

/// Direct AVX2+FMA `log1p_sq_div` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn log1p_sq_div_avx2_slice(a: Operand<'_>, b: Operand<'_>, out: &mut [f64]) {
    if let (Operand::Slice(zs), Operand::Same(nu)) = (a, b)
        && out.len() >= 4
        && zs.len() >= out.len()
    {
        // SAFETY: AVX2+FMA guaranteed by function precondition; `zs.len() >= out.len()`.
        unsafe { log1p_sq_div_avx2_scalar_nu(zs.as_ptr(), nu, out.as_mut_ptr(), out.len()) };
    } else {
        log1p_sq_div_inlined(a, b, out);
    }
}

/// Direct AVX2+FMA `lgamma` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn lgamma_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 4 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { lgamma_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        lgamma_loop::<true>(x, out);
    }
}

/// Direct AVX2+FMA `log_add_exp` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if the slices differ in length.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn log_add_exp_avx2_slice(
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    da: &mut [f64],
    db: &mut [f64],
) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    assert_eq!(a.len(), da.len());
    assert_eq!(a.len(), db.len());
    if a.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe {
            log_add_exp_avx2(
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                da.as_mut_ptr(),
                db.as_mut_ptr(),
                a.len(),
            );
        }
    } else {
        log_add_exp_loop::<true>(a, b, out, da, db);
    }
}

/// Direct AVX2+FMA `add_normal_lcdf_grad` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn add_normal_lcdf_grad_avx2_slice(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len()).min(out.len());
    if n >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; `n` bounds all 4 pointers.
        unsafe {
            add_normal_lcdf_grad_avx2(dst.as_mut_ptr(), g.as_ptr(), x.as_ptr(), out.as_ptr(), n);
        }
    } else {
        add_normal_lcdf_grad_loop::<true>(dst, g, x, out);
    }
}

/// Direct AVX2+FMA `add_normal_lccdf_grad` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn add_normal_lccdf_grad_avx2_slice(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len()).min(out.len());
    if n >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; `n` bounds all 4 pointers.
        unsafe {
            add_normal_lccdf_grad_avx2(dst.as_mut_ptr(), g.as_ptr(), x.as_ptr(), out.as_ptr(), n);
        }
    } else {
        add_normal_lccdf_grad_loop::<true>(dst, g, x, out);
    }
}

/// Direct AVX2+FMA `log_diff_exp` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if the slices differ in length.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn log_diff_exp_avx2_slice(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    if a.len() >= 4 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { log_diff_exp_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len()) };
    } else {
        log_diff_exp_loop::<true>(a, b, out);
    }
}

/// Direct AVX2+FMA `log_diff_exp_da` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if the slices differ in length.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn log_diff_exp_da_avx2_slice(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    if a.len() >= 4 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { log_diff_exp_da_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len()) };
    } else {
        log_diff_exp_da_loop::<true>(a, b, out);
    }
}

/// Direct AVX2+FMA `expm1` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn expm1_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { expm1_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        expm1_loop(x, out);
    }
}

/// Direct AVX2+FMA `erf` entrypoint for callers already inside `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
///
/// # Panics
/// Panics if `x.len() != out.len()`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn erf_avx2_slice(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    if x.len() >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; lengths match.
        unsafe { erf_avx2(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    } else {
        erf_loop::<true>(x, out);
    }
}

/// Direct AVX2+FMA `add_erf_grad` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn add_erf_grad_avx2_slice(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    if n >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; `n` bounds all 3 pointers.
        unsafe { add_erf_grad_avx2(dst.as_mut_ptr(), g.as_ptr(), x.as_ptr(), n) };
    } else {
        add_erf_grad_loop::<true>(dst, g, x);
    }
}

/// Direct AVX2+FMA `hypot_grad` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]`.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn hypot_grad_avx2_slice(
    a: &[f64],
    b: &[f64],
    out: &[f64],
    g: &[f64],
    ga: &mut [f64],
    gb: &mut [f64],
) {
    let n = a
        .len()
        .min(b.len())
        .min(out.len())
        .min(g.len())
        .min(ga.len())
        .min(gb.len());
    if n >= 8 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; `n` bounds all 6 pointers.
        unsafe {
            hypot_grad_avx2(
                a.as_ptr(),
                b.as_ptr(),
                out.as_ptr(),
                g.as_ptr(),
                ga.as_mut_ptr(),
                gb.as_mut_ptr(),
                n,
            );
        }
    } else {
        hypot_grad_loop::<true>(a, b, out, g, ga, gb);
    }
}

/// Direct AVX2+FMA `dst[i] += g[i] * digamma(x[i])` entrypoint for callers already inside
/// `#[target_feature(enable = "avx2,fma")]` (fused in YMM registers, zero temp buffer).
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn add_lgamma_grad_avx2_slice(dst: &mut [f64], g: &[f64], x: &[f64]) {
    let n = dst.len().min(g.len()).min(x.len());
    if n >= 4 {
        // SAFETY: AVX2+FMA guaranteed by function precondition; `n` bounds all 3 pointers.
        unsafe { add_lgamma_grad_avx2(dst.as_mut_ptr(), g.as_ptr(), x.as_ptr(), n) };
    } else {
        add_lgamma_grad_loop::<true>(dst, g, x);
    }
}

/// Inline `dst[i] += g[i] * sign(x[i])`.
#[inline(always)]
pub fn add_abs_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    add_abs_grad_loop::<FMA>(dst, g, x);
}

/// Inline `dst[i] += g[i] * (2 * x[i])`.
#[inline(always)]
pub fn add_square_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    add_square_grad_loop::<FMA>(dst, g, x);
}

/// Inline `dst[i] += g[i] / x[i]` (zero when `g[i] == 0`).
#[inline(always)]
pub fn add_ln_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    add_ln_grad_loop::<FMA>(dst, g, x);
}

/// Inline `dst[i] += g[i] * (2 * x[i]) / (1 + x[i]^2)` (overflow-safe for `|x| > 1e150`).
#[inline(always)]
pub fn add_log1p_sq_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    add_log1p_sq_grad_loop::<FMA>(dst, g, x);
}

/// Inline `dst[i] -= g[i] * out[i]^2` (zero when `g[i] == 0`).
#[inline(always)]
pub fn add_recip_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    add_recip_grad_loop::<FMA>(dst, g, out);
}

/// Inline `dst[i] += 0.5 * g[i] / out[i]` (zero when `g[i] == 0 || out[i] == 0`).
#[inline(always)]
pub fn add_sqrt_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    add_sqrt_grad_loop::<FMA>(dst, g, out);
}

/// Inline `dst[i] += g[i] * (1 - out[i]^2)`.
#[inline(always)]
pub fn add_tanh_grad_inlined<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    add_tanh_grad_loop::<FMA>(dst, g, out);
}

/// Inline `out[i] = hypot(a[i], b[i])`.
#[inline(always)]
pub fn hypot_inlined<const FMA: bool>(a: &[f64], b: &[f64], out: &mut [f64]) {
    hypot_loop::<FMA>(a, b, out);
}

/// Inline reverse-mode VJP of [`hypot`].
#[inline(always)]
pub fn hypot_grad_inlined<const FMA: bool>(
    a: &[f64],
    b: &[f64],
    out: &[f64],
    g: &[f64],
    ga: &mut [f64],
    gb: &mut [f64],
) {
    hypot_grad_loop::<FMA>(a, b, out, g, ga, gb);
}

/// `out[i] = f(a[i], b[i])`, compiled for the widest vectors the CPU supports.
///
/// # Panics
/// Panics if a slice operand differs in length from `out`.
#[inline]
pub fn zip_with(f: impl Fn(f64, f64) -> f64 + Copy, a: Operand, b: Operand, out: &mut [f64]) {
    #[inline(always)]
    fn run(f: impl Fn(f64, f64) -> f64, a: Operand, b: Operand, out: &mut [f64]) {
        let n = out.len();
        match (a, b) {
            (Operand::Slice(a), Operand::Slice(b)) => {
                let (a, b) = (&a[..n], &b[..n]);
                for i in 0..n {
                    out[i] = f(a[i], b[i]);
                }
            }
            (Operand::Slice(a), Operand::Same(b)) => {
                for (o, &a) in out.iter_mut().zip(&a[..n]) {
                    *o = f(a, b);
                }
            }
            (Operand::Same(a), Operand::Slice(b)) => {
                for (o, &b) in out.iter_mut().zip(&b[..n]) {
                    *o = f(a, b);
                }
            }
            (Operand::Same(a), Operand::Same(b)) => out.fill(f(a, b)),
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(f: impl Fn(f64, f64) -> f64, a: Operand, b: Operand, out: &mut [f64]) {
            run(f, a, b, out);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA were just detected on this CPU.
            unsafe { wide(f, a, b, out) };
            return;
        }
    }
    run(f, a, b, out);
}

/// `dst[i] += x[i] * k[i]`.
///
/// # Panics
/// Panics if the slices differ in length.
#[inline]
pub fn add_product(dst: &mut [f64], x: &[f64], k: Operand) {
    dispatch!(
        /// `dst[i] += x[i] * k[i]` over slices.
        slices, add_product_loop, (dst: &mut [f64], x: &[f64], k: &[f64])
    );
    match k {
        Operand::Slice(k) => slices(dst, x, k),
        Operand::Same(k) => crate::simd::axpy(dst, k, x),
    }
}

#[inline(always)]
fn add_product_loop<const FMA: bool>(dst: &mut [f64], x: &[f64], k: &[f64]) {
    let n = dst.len().min(x.len()).min(k.len());
    let (dst, x, k) = (&mut dst[..n], &x[..n], &k[..n]);
    for i in 0..n {
        dst[i] = madd::<FMA>(x[i], k[i], dst[i]);
    }
}

/// `sum_i x[i] * k[i]`.
#[inline]
#[must_use]
pub fn sum_product(x: &[f64], k: Operand) -> f64 {
    match k {
        Operand::Slice(k) => crate::simd::dot(x, k),
        Operand::Same(k) => {
            // Independent partial sums: one chain would wait for every addition.
            let (chunks, rest) = x.as_chunks::<8>();
            let mut acc = [0.0; 8];
            for c in chunks {
                for (a, &v) in acc.iter_mut().zip(c) {
                    *a += v;
                }
            }
            k * (acc.iter().sum::<f64>() + rest.iter().sum::<f64>())
        }
    }
}

#[cfg(test)]
mod ieee754_matrix;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elementwise_operations_match_scalar_code_for_every_operand_kind() {
        for n in [0_usize, 1, 3, 4, 7, 8, 21] {
            #[allow(clippy::cast_precision_loss)]
            let a: Vec<f64> = (0..n).map(|i| 1.5 + i as f64).collect();
            let b: Vec<f64> = a.iter().map(|x| 0.5 - x * x).collect();
            for (x, y) in [
                (Operand::Slice(&a), Operand::Slice(&b)),
                (Operand::Slice(&a), Operand::Same(-2.0)),
                (Operand::Same(3.0), Operand::Slice(&b)),
                (Operand::Same(3.0), Operand::Same(-2.0)),
            ] {
                let at = |o: Operand, i: usize| match o {
                    Operand::Slice(s) => s[i],
                    Operand::Same(v) => v,
                };
                let mut out = vec![0.0; n];
                zip_with(|p, q| p / q, x, y, &mut out);
                for (i, o) in out.iter().enumerate() {
                    assert_eq!(o.to_bits(), (at(x, i) / at(y, i)).to_bits());
                }
                let mut dst = b.clone();
                add_product(&mut dst, &a, y);
                let mut sum = 0.0;
                for i in 0..n {
                    close(dst[i], a[i].mul_add(at(y, i), b[i]), a[i]);
                    sum += a[i] * at(y, i);
                }
                assert!((sum_product(&a, y) - sum).abs() <= 1e-14 * sum.abs());
            }
        }
    }

    fn grid() -> Vec<f64> {
        let mut xs: Vec<f64> = (-28_000..28_000).map(|i| f64::from(i) * 0.025_1).collect();
        xs.extend([0.0, -0.0, 1e-300, -1e-18, 1e-9, -1e-9, 0.346_6, -0.881_4]);
        xs
    }

    fn close(got: f64, want: f64, x: f64) {
        assert!(
            (got - want).abs() <= 1e-15 * want.abs().max(1e-300),
            "x={x}: {got:e} vs {want:e}"
        );
    }

    /// Both builds of a kernel, so the portable one is covered on AVX2 machines too.
    #[test]
    fn exp_matches_std() {
        let xs = grid();
        let (mut fast, mut portable) = (vec![0.0; xs.len()], vec![0.0; xs.len()]);
        exp(&xs, &mut fast);
        exp_loop::<false>(&xs, &mut portable);
        for ((&x, &f), &p) in xs.iter().zip(&fast).zip(&portable) {
            close(f, x.exp(), x);
            close(p, x.exp(), x);
        }
    }

    #[test]
    fn tanh_matches_std_and_special_values() {
        let mut xs: Vec<f64> = (-20_000..=20_000).map(|i| f64::from(i) * 0.005).collect();
        xs.extend([
            0.0,
            -0.0,
            1e-300,
            -1e-300,
            5e-324,
            -5e-324,
            1e-16,
            -1e-16,
            1e-8,
            -1e-8,
            0.249_999,
            -0.249_999,
            0.25,
            -0.25,
            0.250_001,
            -0.250_001,
            19.99,
            -19.99,
            20.0,
            -20.0,
            50.0,
            -50.0,
            100.0,
            -100.0,
            1e9,
            -1e9,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]);
        let (mut fast, mut portable) = (vec![0.0; xs.len()], vec![0.0; xs.len()]);
        tanh(&xs, &mut fast);
        tanh_loop::<false>(&xs, &mut portable);
        for ((&x, &f), &p) in xs.iter().zip(&fast).zip(&portable) {
            let want = x.tanh();
            assert_eq!(f.is_sign_negative(), want.is_sign_negative(), "sign x={x}");
            assert_eq!(p.is_sign_negative(), want.is_sign_negative(), "sign x={x}");
            assert!(
                (f - want).abs() <= 1e-14 * want.abs().max(1e-300),
                "fast x={x}: {f:e} vs {want:e}"
            );
            assert!(
                (p - want).abs() <= 1e-14 * want.abs().max(1e-300),
                "portable x={x}: {p:e} vs {want:e}"
            );
        }
        let mut nan = [0.0];
        tanh(&[f64::NAN], &mut nan);
        assert!(nan[0].is_nan());

        // Exact odd symmetry `tanh(-x) == -tanh(x)` and monotonicity on `[-20, 20]`.
        let mono_x: Vec<f64> = (-2000..=2000).map(|i| f64::from(i) * 0.01).collect();
        let neg_x: Vec<f64> = mono_x.iter().map(|&v| -v).collect();
        let (mut y_pos, mut y_neg) = (vec![0.0; mono_x.len()], vec![0.0; mono_x.len()]);
        tanh(&mono_x, &mut y_pos);
        tanh(&neg_x, &mut y_neg);
        for (&yp, &yn) in y_pos.iter().zip(&y_neg) {
            assert_eq!(yn.to_bits(), (-yp).to_bits(), "odd symmetry mismatch");
        }
        for w in y_pos.windows(2) {
            assert!(w[0] <= w[1], "non-monotone: {} > {}", w[0], w[1]);
        }
        // Check ULP bound (<= 3 ULP) across subnormals, boundary points, and wide range.
        let special = [
            0.0, -0.0, 5e-324, -5e-324, 1e-308, -1e-308, 1e-10, -1e-10, 1e-4, -1e-4, 0.173_287,
            0.25, 0.5, 1.0, 5.0, 19.0, 19.1, 20.0, 100.0,
        ];
        let mut s_out = [0.0; 19];
        tanh(&special, &mut s_out);
        for (&x, &got) in special.iter().zip(&s_out) {
            let want = x.tanh();
            assert_eq!(got.is_sign_negative(), want.is_sign_negative());
            assert!(
                got.to_bits().abs_diff(want.to_bits()) <= 3,
                "x={x:e}: got={got:e} want={want:e} ulp={}",
                got.to_bits().abs_diff(want.to_bits())
            );
        }
    }

    #[test]
    fn sigmoid_and_unary_grad_helpers_match_exact_derivatives_and_edge_cases() {
        let xs = [
            -40.0,
            -20.0,
            -2.5,
            -0.5,
            0.0,
            0.5,
            2.5,
            20.0,
            40.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let (mut out, mut deriv) = ([0.0; 11], [0.0; 11]);
        sigmoid(&xs, &mut out, &mut deriv);
        for ((&x, &o), &d) in xs.iter().zip(&out).zip(&deriv) {
            let e = (-x.abs()).exp();
            let inv = 1.0 / (1.0 + e);
            let want_o = if x > 0.0 { inv } else { e * inv };
            let want_d = e * inv * inv;
            close(o, want_o, x);
            close(d, want_d, x);
            if x.is_finite() {
                assert!(d > 0.0, "x={x}: sigmoid derivative underflowed");
            }
        }
        let (mut nan_o, mut nan_d) = ([0.0], [0.0]);
        sigmoid(&[f64::NAN], &mut nan_o, &mut nan_d);
        assert!(nan_o[0].is_nan() && nan_d[0].is_nan());

        // Unary grad helpers handle g == 0.0 at singular inputs without NaN.
        let g = [0.0_f64, 2.0, -3.0, 0.0, 1.5, -0.5, 4.0, 0.0, 1.0];
        let x_pos = [0.0_f64, 0.5, 2.0, 0.0, 4.0, 9.0, 0.25, 0.0, 3.0];
        let sq_out: Vec<f64> = x_pos.iter().map(|v| v.sqrt()).collect();
        let rc_out: Vec<f64> = x_pos.iter().map(|v| 1.0 / v).collect();

        let mut grad_square = [1.0; 9];
        add_square_grad(&mut grad_square, &g, &x_pos);
        let mut grad_ln = [1.0; 9];
        add_ln_grad(&mut grad_ln, &g, &x_pos);
        let mut grad_recip = [1.0; 9];
        add_recip_grad(&mut grad_recip, &g, &rc_out);
        let mut grad_sqrt = [1.0; 9];
        add_sqrt_grad(&mut grad_sqrt, &g, &sq_out);
        for i in 0..9 {
            close(grad_square[i], 1.0 + g[i] * 2.0 * x_pos[i], x_pos[i]);
            let want_ln = if g[i] == 0.0 {
                1.0
            } else {
                1.0 + g[i] / x_pos[i]
            };
            close(grad_ln[i], want_ln, x_pos[i]);
            let want_rc = if g[i] == 0.0 {
                1.0
            } else {
                1.0 - g[i] * rc_out[i] * rc_out[i]
            };
            close(grad_recip[i], want_rc, x_pos[i]);
            let want_sr = if g[i] == 0.0 || sq_out[i] == 0.0 {
                1.0
            } else {
                1.0 + 0.5 * g[i] / sq_out[i]
            };
            close(grad_sqrt[i], want_sr, x_pos[i]);
        }
    }

    #[test]
    fn exp_handles_the_ends_of_the_range() {
        let xs = [
            709.78,
            709.8,
            f64::INFINITY,
            -707.9,
            -708.1,
            -1e9,
            f64::NEG_INFINITY,
        ];
        let mut out = [0.0; 7];
        exp(&xs, &mut out);
        close(out[0], 709.78_f64.exp(), 709.78);
        assert!(out[1].is_infinite() && out[2].is_infinite());
        close(out[3], (-707.9_f64).exp(), -707.9);
        assert_eq!(out[4..], [0.0; 3]);
        let mut nan = [0.0];
        exp(&[f64::NAN], &mut nan);
        assert!(nan[0].is_nan());
    }

    #[test]
    fn ln_matches_std_over_the_whole_range() {
        let mut xs: Vec<f64> = grid().iter().map(|x| x.exp()).collect();
        xs.extend((0..4000).map(|i| 0.6 + f64::from(i) * 2.5e-4));
        xs.extend([f64::MIN_POSITIVE, 5e-324, 1e-310, f64::MAX]);
        let (mut fast, mut portable) = (vec![0.0; xs.len()], vec![0.0; xs.len()]);
        ln(&xs, &mut fast);
        ln_loop::<false>(&xs, &mut portable);
        for ((&x, &f), &p) in xs.iter().zip(&fast).zip(&portable) {
            close(f, x.ln(), x);
            close(p, x.ln(), x);
        }
        let mut out = [0.0; 6];
        let special = [0.0, -0.0, f64::INFINITY, -1.0, f64::NEG_INFINITY, f64::NAN];
        ln(&special, &mut out);
        assert_eq!(out[..2], [f64::NEG_INFINITY; 2]);
        assert!(out[2] == f64::INFINITY && out[3..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn softplus_matches_std() {
        let xs = grid();
        let n = xs.len();
        let (mut v, mut s) = (vec![0.0; n], vec![0.0; n]);
        softplus(&xs, &mut v, &mut s);
        for i in 0..n {
            let x = xs[i];
            let e = (-x.abs()).exp();
            close(v[i], x.max(0.0) + e.ln_1p(), x);
            close(s[i], if x > 0.0 { 1.0 } else { e } / (1.0 + e), x);
        }
    }

    #[test]
    fn log_add_exp_matches_std_and_ignores_empty_terms() {
        let a = grid();
        let b: Vec<f64> = a.iter().rev().map(|x| 0.3 * x + 0.1).collect();
        let n = a.len();
        let (mut v, mut da, mut db) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        log_add_exp(&a, &b, &mut v, &mut da, &mut db);
        for i in 0..n {
            let (hi, lo) = (a[i].max(b[i]), a[i].min(b[i]));
            let want = hi + (lo - hi).exp().ln_1p();
            assert!((v[i] - want).abs() <= 2e-15 * hi.abs().max(1.0));
            assert!((da[i] + db[i] - 1.0).abs() < 1e-15);
        }
        let inf = f64::NEG_INFINITY;
        let pinf = f64::INFINITY;
        let nan = f64::NAN;
        let cases: &[(f64, f64, f64, f64, f64)] = &[
            (pinf, pinf, pinf, nan, nan),
            (inf, inf, inf, 0.0, 1.0),
            (pinf, inf, pinf, 1.0, 0.0),
            (inf, pinf, pinf, 0.0, 1.0),
            (pinf, 0.0, pinf, 1.0, 0.0),
            (0.0, pinf, pinf, 0.0, 1.0),
            (inf, 3.0, 3.0, 0.0, 1.0),
            (2.0, inf, 2.0, 1.0, 0.0),
            (nan, 0.0, nan, nan, nan),
            (0.0, nan, nan, nan, nan),
            (nan, pinf, nan, nan, nan),
            (pinf, nan, nan, nan, nan),
            (nan, inf, nan, nan, nan),
            (inf, nan, nan, nan, nan),
            (nan, nan, nan, nan, nan),
            (1000.0, 1000.0, 1000.0 + core::f64::consts::LN_2, 0.5, 0.5),
            (
                -1000.0,
                -1000.0,
                -1000.0 + core::f64::consts::LN_2,
                0.5,
                0.5,
            ),
        ];
        let av: Vec<f64> = cases.iter().map(|c| c.0).collect();
        let bv: Vec<f64> = cases.iter().map(|c| c.1).collect();
        let (mut ov, mut dav, mut dbv) = (
            vec![0.0; cases.len()],
            vec![0.0; cases.len()],
            vec![0.0; cases.len()],
        );
        log_add_exp(&av, &bv, &mut ov, &mut dav, &mut dbv);
        for (i, &(ai, bi, want_v, want_da, want_db)) in cases.iter().enumerate() {
            let sp = crate::special::log_add_exp(ai, bi);
            if want_v.is_nan() {
                assert!(ov[i].is_nan(), "case {i} ({ai}, {bi}): got {}", ov[i]);
                assert!(sp.is_nan(), "case {i} ({ai}, {bi}): special got {sp}");
            } else if want_v.is_infinite() {
                assert_eq!(ov[i], want_v, "case {i} ({ai}, {bi})");
                assert_eq!(sp, want_v, "case {i} ({ai}, {bi})");
            } else {
                assert!(
                    (ov[i] - want_v).abs() <= 2e-15 * want_v.abs().max(1.0),
                    "case {i} ({ai}, {bi}): got {}, want {want_v}",
                    ov[i]
                );
            }
            if want_da.is_nan() {
                assert!(dav[i].is_nan(), "case {i} ({ai}, {bi}): da={}", dav[i]);
            } else {
                assert_eq!(dav[i], want_da, "case {i} ({ai}, {bi}) da");
            }
            if want_db.is_nan() {
                assert!(dbv[i].is_nan(), "case {i} ({ai}, {bi}): db={}", dbv[i]);
            } else {
                assert_eq!(dbv[i], want_db, "case {i} ({ai}, {bi}) db");
            }
        }
    }

    /// Reference `erfc` via series (< 1.5) and Lentz CF (>= 1.5) for independent accuracy check.
    fn ref_erfc(x: f64) -> f64 {
        if x < 0.0 {
            return 2.0 - ref_erfc(-x);
        }
        if x < 1.5 {
            let x2 = x * x;
            let (mut term, mut sum, mut n) = (1.0, 1.0, 0.0);
            loop {
                n += 1.0;
                term *= 2.0 * x2 / (2.0 * n + 1.0);
                sum += term;
                if term < sum * 1e-17 || n > 400.0 {
                    break;
                }
            }
            1.0 - core::f64::consts::FRAC_2_SQRT_PI * x * (-x2).exp() * sum
        } else {
            if x > 28.0 {
                return 0.0;
            }
            let x_hi = f64::from_bits(x.to_bits() & !0x07FF_FFFF);
            let del = (x - x_hi) * (x + x_hi);
            let half_exp = (-0.5 * x_hi * x_hi).exp() * (-0.5 * del).exp();
            (half_exp / (ref_erfc_cf_f(x) * core::f64::consts::PI.sqrt())) * half_exp
        }
    }

    fn ref_erfc_cf_f(x: f64) -> f64 {
        let (mut f, mut c, mut d) = (x, x, 0.0);
        for k in 1..2000 {
            let a = f64::from(k) * 0.5;
            d = 1.0 / (x + a * d);
            c = x + a / c;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-17 {
                break;
            }
        }
        f
    }

    fn ref_normal_lcdf(x: f64) -> f64 {
        let z = x.abs() * core::f64::consts::FRAC_1_SQRT_2;
        if x >= 0.0 {
            (-0.5 * ref_erfc(z)).ln_1p()
        } else if z < 1.5 {
            -core::f64::consts::LN_2 + ref_erfc(z).ln()
        } else {
            -core::f64::consts::LN_2
                - 0.5 * x * x
                - ref_erfc_cf_f(z).ln()
                - 0.5 * core::f64::consts::PI.ln()
        }
    }

    #[test]
    fn exp_neg_abs_and_ln1p_matches_std_across_extreme_scales() {
        let mut xs = grid();
        xs.extend([-800.0, -50.0, 50.0, 800.0, f64::INFINITY, f64::NEG_INFINITY]);
        let n = xs.len();
        let (mut ex, mut tail) = (vec![0.0; n], vec![0.0; n]);
        exp_neg_abs_and_ln1p(&xs, &mut ex, &mut tail);
        for i in 0..n {
            let want_e = (-xs[i].abs()).exp();
            let want_t = want_e.ln_1p();
            close(ex[i], want_e, xs[i]);
            close(tail[i], want_t, xs[i]);
        }
        let (mut ne, mut nt) = ([0.0], [0.0]);
        exp_neg_abs_and_ln1p(&[f64::NAN], &mut ne, &mut nt);
        assert!(ne[0].is_nan() && nt[0].is_nan());
    }

    #[test]
    fn log_sum_exp_cols_matches_reference_across_remainders_and_special_values() {
        for (rows, cols) in [
            (1, 2),
            (1, 10),
            (2, 2),
            (3, 5),
            (7, 3),
            (8, 10),
            (9, 4),
            (15, 7),
            (17, 10),
            (24, 10),
            (25, 2),
            (65, 6),
            (131, 10),
        ] {
            let mut x = vec![0.0; rows * cols];
            for j in 0..cols {
                for r in 0..rows {
                    #[allow(clippy::cast_precision_loss)]
                    let v = ((r * 13 + j * 7) as f64 * 0.31).sin() * 6.0;
                    x[j * rows + r] = v;
                }
            }
            let mut out = vec![0.0; rows];
            let mut sm = vec![0.0; rows * cols];
            log_sum_exp_cols(rows, cols, &x, &mut out, &mut sm);

            let mut out_sc = vec![0.0; rows];
            let mut sm_sc = vec![0.0; rows * cols];
            log_sum_exp_cols_scalar(rows, cols, &x, &mut out_sc, &mut sm_sc);

            for r in 0..rows {
                let mut m = f64::NEG_INFINITY;
                for j in 0..cols {
                    m = m.max(x[j * rows + r]);
                }
                let s: f64 = (0..cols).map(|j| (x[j * rows + r] - m).exp()).sum();
                let want = m + s.ln();
                assert!(
                    (out[r] - want).abs() <= 1e-13 * (1.0 + want.abs()),
                    "({rows},{cols}) r={r}: {} vs {want}",
                    out[r]
                );
                assert!(
                    (out[r] - out_sc[r]).abs() <= 1e-13 * (1.0 + want.abs()),
                    "({rows},{cols}) avx vs scalar r={r}"
                );
                let mut psum = 0.0;
                for j in 0..cols {
                    let p = sm[j * rows + r];
                    let want_p = (x[j * rows + r] - want).exp();
                    assert!((p - want_p).abs() <= 1e-13);
                    assert!((p - sm_sc[j * rows + r]).abs() <= 1e-13);
                    psum += p;
                }
                assert!((psum - 1.0).abs() <= 1e-13);
            }
        }

        // Special values: extreme shifts, -inf mixed, all -inf, +inf, NaN in first/middle/last col.
        let rows = 9;
        let cols = 3;
        let row_data: [[f64; 3]; 9] = [
            [-1000.0, -999.5, -1001.0],
            [1000.0, 999.0, 1000.5],
            [-1000.0, 0.0, 1000.0],
            [f64::NEG_INFINITY, -5.0, f64::NEG_INFINITY],
            [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
            [f64::INFINITY, 1.0, -2.0],
            [f64::NAN, 1.0, 2.0],
            [1.0, f64::NAN, 2.0],
            [1.0, 2.0, f64::NAN],
        ];
        let mut x = vec![0.0; rows * cols];
        for r in 0..rows {
            for j in 0..cols {
                x[j * rows + r] = row_data[r][j];
            }
        }
        let mut out = vec![0.0; rows];
        let mut sm = vec![0.0; rows * cols];
        log_sum_exp_cols(rows, cols, &x, &mut out, &mut sm);
        assert!(
            (out[0] - (-999.5 + (1.0 + (-0.5_f64).exp() + (-1.5_f64).exp()).ln())).abs() < 1e-12
        );
        assert!(
            (out[1] - (1000.5 + (1.0 + (-0.5_f64).exp() + (-1.5_f64).exp()).ln())).abs() < 1e-12
        );
        assert!((out[2] - 1000.0).abs() < 1e-12);
        assert!((out[3] - (-5.0)).abs() < 1e-13);
        assert_eq!(out[4], f64::NEG_INFINITY);
        assert_eq!([sm[4], sm[rows + 4], sm[2 * rows + 4]], [0.0, 0.0, 0.0]);
        assert_eq!(out[5], f64::INFINITY);
        assert!(sm[5].is_nan() && sm[rows + 5].is_nan() && sm[2 * rows + 5].is_nan());
        for r in 6..9 {
            assert!(out[r].is_nan(), "row {r} expected NaN, got {}", out[r]);
            for j in 0..cols {
                assert!(sm[j * rows + r].is_nan(), "sm[{r},{j}] expected NaN");
            }
        }
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn log_sum_exp_cols_rejects_rows_cols_overflow() {
        let cols = (usize::MAX / 2) + 2;
        let x = [0.0_f64; 2];
        let mut out = [0.0_f64; 2];
        let mut softmax = [0.0_f64; 2];
        log_sum_exp_cols(2, cols, &x, &mut out, &mut softmax);
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    fn erfc_erf_and_normal_lcdf_match_reference_across_full_domain() {
        let mut xs: Vec<f64> = (-6000..=6000).map(|i| f64::from(i) * 0.01).collect();
        xs.extend([
            0.0,
            -0.0,
            1e-15,
            -1e-15,
            1e-8,
            -1e-8,
            0.499_999,
            0.5,
            0.500_001,
            3.999_999 * core::f64::consts::SQRT_2,
            4.0 * core::f64::consts::SQRT_2,
            4.000_001 * core::f64::consts::SQRT_2,
            26.5,
            27.0,
            27.2,
            28.0,
            40.0,
            -40.0,
            -100.0,
            -1000.0,
            -1e6,
            -1e100,
        ]);
        let n = xs.len();
        let (mut ec_fast, mut ec_port) = (vec![0.0; n], vec![0.0; n]);
        erfc(&xs, &mut ec_fast);
        erfc_loop::<false>(&xs, &mut ec_port);
        let (mut ef_fast, mut ef_port) = (vec![0.0; n], vec![0.0; n]);
        erf(&xs, &mut ef_fast);
        erf_loop::<false>(&xs, &mut ef_port);
        let (mut nl_fast, mut nl_port) = (vec![0.0; n], vec![0.0; n]);
        normal_lcdf(&xs, &mut nl_fast);
        normal_lcdf_loop::<false>(&xs, &mut nl_port);
        let mut ncc = vec![0.0; n];
        normal_lccdf(&xs, &mut ncc);

        for i in 0..n {
            let x = xs[i];
            let want_ec = ref_erfc(x);
            let tol_ec = 1e-13 * want_ec.abs().max(1e-305);
            assert!(
                (ec_fast[i] - want_ec).abs() <= tol_ec,
                "erfc fast x={x}: {} vs {want_ec}",
                ec_fast[i]
            );
            assert!(
                (ec_port[i] - want_ec).abs() <= tol_ec,
                "erfc port x={x}: {} vs {want_ec}",
                ec_port[i]
            );

            let want_ef = if x >= 0.0 {
                1.0 - want_ec
            } else {
                -(1.0 - ref_erfc(-x))
            };
            if x.abs() >= 1e-6 {
                let tol_ef = 1e-13 * want_ef.abs().max(1e-300);
                assert!(
                    (ef_fast[i] - want_ef).abs() <= tol_ef,
                    "erf fast x={x}: {} vs {want_ef}",
                    ef_fast[i]
                );
                assert!(
                    (ef_port[i] - want_ef).abs() <= tol_ef,
                    "erf port x={x}: {} vs {want_ef}",
                    ef_port[i]
                );
            }

            if x.abs() <= 1e6 {
                let want_nl = ref_normal_lcdf(x);
                let tol_nl = 1e-13 * want_nl.abs().max(1e-300);
                assert!(
                    (nl_fast[i] - want_nl).abs() <= tol_nl,
                    "normal_lcdf fast x={x}: {} vs {want_nl}",
                    nl_fast[i]
                );
                assert!(
                    (nl_port[i] - want_nl).abs() <= tol_nl,
                    "normal_lcdf port x={x}: {} vs {want_nl}",
                    nl_port[i]
                );
                let want_ncc = ref_normal_lcdf(-x);
                assert!(
                    (ncc[i] - want_ncc).abs() <= 1e-13 * want_ncc.abs().max(1e-300),
                    "normal_lccdf x={x}: {} vs {want_ncc}",
                    ncc[i]
                );
            } else {
                // Deep negative tail stays finite and matches asymptotic -0.5*x^2 - ln(-x) - 0.5*ln(2pi).
                assert!(nl_fast[i].is_finite(), "x={x}: {}", nl_fast[i]);
                let asym = -0.5 * x * x - (-x).ln() - HALF_LN_2PI;
                assert!(
                    (nl_fast[i] - asym).abs() <= 1e-13 * asym.abs(),
                    "deep tail x={x}: {} vs {asym}",
                    nl_fast[i]
                );
            }
        }

        // Special values and mixed sign blocks (lengths 1..=19 to exercise n % 8 remainders).
        for len in 1..=19 {
            let mixed: Vec<f64> = (0..len)
                .map(|k| {
                    if k % 2 == 0 {
                        0.3 * k as f64
                    } else {
                        -0.4 * k as f64
                    }
                })
                .collect();
            let (mut a, mut b) = (vec![0.0; len], vec![0.0; len]);
            normal_lcdf(&mixed, &mut a);
            normal_lcdf_loop::<false>(&mixed, &mut b);
            for (k, (&fa, &fb)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (fa - fb).abs() <= 1e-14 * fb.abs().max(1.0),
                    "len={len} k={k}"
                );
            }
        }
        let special = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        let mut s_nl = [0.0; 3];
        normal_lcdf(&special, &mut s_nl);
        assert_eq!(s_nl[0], 0.0);
        assert_eq!(s_nl[1], f64::NEG_INFINITY);
        assert!(s_nl[2].is_nan());
        let mut s_ec = [0.0; 3];
        erfc(&special, &mut s_ec);
        assert_eq!(s_ec[0], 0.0);
        assert_eq!(s_ec[1], 2.0);
        assert!(s_ec[2].is_nan());

        // Reverse-mode gradient helpers match finite differences.
        let gx = [-50.0, -5.0, -1.2, 0.0, 0.7, 3.5, 25.0, -1e5, 1e5];
        let mut lp = [0.0; 9];
        normal_lcdf(&gx, &mut lp);
        let seeds = [1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 4.0, 1.0, 0.0];
        let mut grad = [0.0; 9];
        add_normal_lcdf_grad(&mut grad, &seeds, &gx, &lp);
        for i in 0..7 {
            let h = 1e-5;
            let fd = (ref_normal_lcdf(gx[i] + h) - ref_normal_lcdf(gx[i] - h)) / (2.0 * h);
            let want = seeds[i] * fd;
            assert!(
                (grad[i] - want).abs() <= 1e-9 * want.abs().max(1e-12),
                "lcdf grad[{i}] x={}: {} vs {want}",
                gx[i],
                grad[i]
            );
        }
        assert!((grad[7] - (1e5 + 1e-5)).abs() <= 1e-9 * 1e5);
        assert_eq!(grad[8], 0.0);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn hypot_and_grad_match_std_including_extremes_and_remainders() {
        for len in [0_usize, 1, 3, 7, 8, 9, 15, 16, 17] {
            let a: Vec<f64> = (0..len).map(|i| (i as f64 - 5.0) * 1.37).collect();
            let b: Vec<f64> = (0..len).map(|i| (i as f64 + 2.0) * -0.83).collect();
            let mut out = vec![0.0; len];
            hypot(&a, &b, &mut out);
            let g = vec![1.5; len];
            let (mut ga, mut gb) = (vec![0.0; len], vec![0.0; len]);
            hypot_grad(&a, &b, &out, &g, &mut ga, &mut gb);
            for i in 0..len {
                let want = a[i].hypot(b[i]);
                close(out[i], want, a[i]);
                if want > 0.0 {
                    close(ga[i], g[i] * a[i] / want, a[i]);
                    close(gb[i], g[i] * b[i] / want, b[i]);
                }
            }
        }
        // Extremes: huge (1e200), tiny (1e-200), exact zero, inf, NaN.
        let a = [0.0, 3e200, 3e-200, 1.0, f64::INFINITY, f64::NAN, 3.0, 4.0];
        let b = [0.0, 4e200, 4e-200, 0.0, 2.0, 1.0, 4.0, 3.0];
        let mut out = [0.0; 8];
        hypot(&a, &b, &mut out);
        assert_eq!(out[0], 0.0);
        close(out[1], 5e200, 3e200);
        close(out[2], 5e-200, 3e-200);
        close(out[3], 1.0, 1.0);
        assert_eq!(out[4], f64::INFINITY);
        assert!(out[5].is_nan());
        close(out[6], 5.0, 3.0);
        close(out[7], 5.0, 4.0);

        let g = [1.0; 8];
        let (mut ga, mut gb) = ([0.0; 8], [0.0; 8]);
        hypot_grad(&a, &b, &out, &g, &mut ga, &mut gb);
        assert_eq!((ga[0], gb[0]), (0.0, 0.0));
        close(ga[1], 0.6, 3e200);
        close(gb[1], 0.8, 4e200);
        close(ga[2], 0.6, 3e-200);
        close(gb[2], 0.8, 4e-200);
        assert!(ga[4].is_nan() && gb[4].is_nan());
        assert!(ga[5].is_nan() && gb[5].is_nan());
    }

    #[test]
    fn avx2_pointer_helpers_miri_smoke() {
        for n in [8_usize, 9, 11, 12, 15, 16, 17] {
            let xs: Vec<f64> = (0..n)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let v = (i as f64 - 7.5) * 0.37;
                    v
                })
                .collect();
            let pos: Vec<f64> = (0..n)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let v = 0.05 + (i as f64) * 0.43;
                    v
                })
                .collect();
            let mut out = vec![0.0; n];
            exp(&xs, &mut out);
            for (&x, &y) in xs.iter().zip(&out) {
                assert!((y - x.exp()).abs() <= 1e-13 * x.exp().max(1.0));
            }
            tanh(&xs, &mut out);
            for (&x, &y) in xs.iter().zip(&out) {
                assert!((y - x.tanh()).abs() <= 1e-13);
            }
            ln(&pos, &mut out);
            for (&x, &y) in pos.iter().zip(&out) {
                assert!((y - x.ln()).abs() <= 1e-13 * (1.0 + x.ln().abs()));
            }
        }
        // Edge-case lanes in 8+ elements (triggers AVX2 fallback branches too).
        let special_ln = [
            1.0,
            f64::MIN_POSITIVE,
            5e-324,
            0.0,
            -1.0,
            f64::INFINITY,
            f64::NAN,
            2.5,
            3.5,
        ];
        let mut out_ln = [0.0; 9];
        ln(&special_ln, &mut out_ln);
        assert_eq!(out_ln[3], f64::NEG_INFINITY);
        assert!(out_ln[4].is_nan() && out_ln[6].is_nan());
        assert_eq!(out_ln[5], f64::INFINITY);
    }

    #[test]
    fn normal_lccdf_lgamma_and_sum_product_inlined_parity() {
        let mut xs: Vec<f64> = (-120..=120).map(|i| f64::from(i) * 0.25).collect();
        xs.extend([
            -40.0,
            -8.0,
            -0.0,
            0.0,
            8.0,
            40.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]);
        let mut fast = vec![0.0; xs.len()];
        let mut port = vec![0.0; xs.len()];
        normal_lccdf(&xs, &mut fast);
        normal_lccdf_inlined::<false>(&xs, &mut port);
        for ((&x, &f), &p) in xs.iter().zip(&fast).zip(&port) {
            if x.is_nan() {
                assert!(f.is_nan() && p.is_nan());
            } else if f.is_infinite() || p.is_infinite() {
                assert_eq!(f.to_bits(), p.to_bits(), "x={x}");
            } else {
                assert!(
                    (f - p).abs() <= 1e-13 * (1.0 + p.abs()),
                    "normal_lccdf x={x}: fast={f:e} port={p:e}"
                );
            }
        }

        let pos: Vec<f64> = [
            0.05, 0.25, 0.5, 0.99, 1.0, 1.5, 2.0, 3.5, 9.9, 10.0, 15.5, 16.0, 25.0, 100.0, 1e6,
        ]
        .to_vec();
        let mut lg_out = vec![0.0; pos.len()];
        lgamma_inlined::<false>(&pos, &mut lg_out);
        for (&x, &got) in pos.iter().zip(&lg_out) {
            let want = crate::special::lgamma(x);
            assert!(
                (got - want).abs() <= 1e-13 * (1.0 + want.abs()),
                "lgamma_inlined x={x}: got={got:e} want={want:e}"
            );
        }
        let g = vec![1.5_f64; pos.len()];
        let mut dst = vec![0.25_f64; pos.len()];
        add_lgamma_grad_inlined::<false>(&mut dst, &g, &pos);
        for ((&x, &gi), &d) in pos.iter().zip(&g).zip(&dst) {
            let want = 0.25 + gi * crate::special::digamma(x);
            assert!(
                (d - want).abs() <= 1e-13 * (1.0 + want.abs()),
                "add_lgamma_grad_inlined x={x}: got={d:e} want={want:e}"
            );
        }

        // Exact symmetry and oddness of `sum_product_inlined`.
        for n in [0_usize, 1, 3, 4, 7, 13, 32] {
            #[allow(clippy::cast_precision_loss)]
            let a: Vec<f64> = (0..n).map(|i| 0.3 * (i as f64) - 1.2).collect();
            #[allow(clippy::cast_precision_loss)]
            let b: Vec<f64> = (0..n).map(|i| -0.7 * (i as f64) + 2.1).collect();
            let ab = sum_product_inlined::<false>(&a, Operand::Slice(&b));
            let ba = sum_product_inlined::<false>(&b, Operand::Slice(&a));
            assert_eq!(ab.to_bits(), ba.to_bits(), "symmetry n={n}");
            let neg_a: Vec<f64> = a.iter().map(|&v| -v).collect();
            let nab = sum_product_inlined::<false>(&neg_a, Operand::Slice(&b));
            if ab != 0.0 {
                assert_eq!(nab.to_bits(), (-ab).to_bits(), "oddness n={n}");
            }
            let ref_dot = sum_product(&a, Operand::Slice(&b));
            assert!((ab - ref_dot).abs() <= 1e-13 * (1.0 + ref_dot.abs()));
        }
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    fn ln1p_log1p_sq_lgamma_digamma_avx2_and_fused_grad_parity() {
        for n in [0_usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
            let xs_ln1p: Vec<f64> = (0..n).map(|i| -0.45 + (i as f64) * 0.67).collect();
            let xs_pos: Vec<f64> = (0..n).map(|i| 0.52 + (i as f64) * 0.73).collect();
            let mut out = vec![0.0; n];

            ln1p(&xs_ln1p, &mut out);
            for (&x, &y) in xs_ln1p.iter().zip(&out) {
                let want = x.ln_1p();
                assert!(
                    (y - want).abs() <= 4.0 * f64::EPSILON * want.abs().max(1e-300),
                    "ln1p({x}): got {y} want {want}"
                );
            }

            lgamma(&xs_pos, &mut out);
            for (&x, &y) in xs_pos.iter().zip(&out) {
                let want = crate::special::lgamma(x);
                assert!(
                    (y - want).abs() <= 16.0 * f64::EPSILON * want.abs().max(1.0),
                    "lgamma({x}): got {y} want {want}"
                );
            }

            digamma(&xs_pos, &mut out);
            for (&x, &y) in xs_pos.iter().zip(&out) {
                let want = crate::special::digamma(x);
                assert!(
                    (y - want).abs() <= 16.0 * f64::EPSILON * want.abs().max(1.0),
                    "digamma({x}): got {y} want {want}"
                );
            }

            // Fused AVX2 `add_lgamma_grad_avx2_slice` parity (including mixed zero adjoints!).
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let g: Vec<f64> = (0..n)
                    .map(|i| {
                        if i % 3 == 0 {
                            0.0
                        } else {
                            -1.25 + 0.4 * (i as f64)
                        }
                    })
                    .collect();
                let mut x_mixed = xs_pos.clone();
                for i in (0..n).step_by(3) {
                    x_mixed[i] = if i % 2 == 0 { -1.0 } else { f64::NAN };
                }
                let mut dst_avx = vec![0.35_f64; n];
                let mut dst_ref = vec![0.35_f64; n];
                // SAFETY: AVX2+FMA detected above.
                unsafe { add_lgamma_grad_avx2_slice(&mut dst_avx, &g, &x_mixed) };
                add_lgamma_grad_inlined::<false>(&mut dst_ref, &g, &x_mixed);
                for i in 0..n {
                    assert!(
                        (dst_avx[i] - dst_ref[i]).abs() <= 6e-15 * dst_ref[i].abs().max(1.0),
                        "add_lgamma_grad_avx2_slice n={n} i={i}: got {} want {}",
                        dst_avx[i],
                        dst_ref[i]
                    );
                }
            }
        }
        let edge_ln1p = [
            -0.0_f64,
            0.0,
            1e-300,
            -1e-16,
            -0.99,
            -1.0,
            -2.0,
            1e100,
            1e200,
            f64::INFINITY,
            f64::NAN,
            0.25,
        ];
        let mut out = [0.0; 12];
        ln1p(&edge_ln1p, &mut out);
        assert!(out[0] == 0.0 && out[0].is_sign_negative());
        assert!(out[1] == 0.0 && out[1].is_sign_positive());
        assert_eq!(out[2], 1e-300);
        assert!((out[3] - (-1e-16_f64).ln_1p()).abs() <= 2e-31);
        assert!((out[4] - (-0.99_f64).ln_1p()).abs() <= 1e-14);
        assert_eq!(out[5], f64::NEG_INFINITY);
        assert!(out[6].is_nan());
        assert!((out[7] - (1e100_f64).ln_1p()).abs() <= 1e-12);
        assert!((out[8] - (1e200_f64).ln_1p()).abs() <= 1e-12);
        assert_eq!(out[9], f64::INFINITY);
        assert!(out[10].is_nan());

        let edge_sq = [
            -0.0_f64,
            0.0,
            1e-160,
            -1e-8,
            0.5,
            -3.25,
            1e140,
            -1e150,
            1e200,
            -1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1.0,
        ];
        let mut out_sq = [0.0; 14];
        log1p_sq(&edge_sq, &mut out_sq);
        assert_eq!(out_sq[0], 0.0);
        assert_eq!(out_sq[1], 0.0);
        assert_eq!(out_sq[2], (1e-160_f64 * 1e-160_f64).ln_1p());
        assert!((out_sq[3] - (1e-16_f64).ln_1p()).abs() <= 1e-30);
        assert!((out_sq[4] - 0.25_f64.ln_1p()).abs() <= 1e-15);
        assert!((out_sq[8] - 2.0 * 1e200_f64.ln()).abs() <= 1e-12);
        assert!((out_sq[9] - 2.0 * 1e300_f64.ln()).abs() <= 1e-12);
        assert_eq!(out_sq[10], f64::INFINITY);
        assert_eq!(out_sq[11], f64::INFINITY);
        assert!(out_sq[12].is_nan());
        assert!((out_sq[13] - core::f64::consts::LN_2).abs() <= 4.0 * f64::EPSILON);

        let root_grid: Vec<f64> = (0..1000).map(|i| 0.05 + f64::from(i) * 0.012).collect();
        let mut dg_avx = vec![0.0; root_grid.len()];
        let mut dg_port = vec![0.0; root_grid.len()];
        digamma(&root_grid, &mut dg_avx);
        digamma_portable::<false>(&root_grid, &mut dg_port);
        for i in 0..root_grid.len() {
            let x = root_grid[i];
            let ref_v = crate::special::digamma(x);
            let scale = ref_v.abs().max(1.0);
            assert!((dg_avx[i] - ref_v).abs() <= 6e-15 * scale);
            assert!((dg_port[i] - ref_v).abs() <= 6e-15 * scale);
        }
        let hetero = [
            0.05, 6.5, 1.4616, 12.3, 0.25, 1e100, 3.7, 9.5, 15.0, 20.0, 30.0, 100.0,
        ];
        let mut h_lg_avx = [0.0; 12];
        let mut h_dg_avx = [0.0; 12];
        lgamma(&hetero, &mut h_lg_avx);
        digamma(&hetero, &mut h_dg_avx);
        for i in 0..hetero.len() {
            let w_lg = crate::special::lgamma(hetero[i]);
            let w_dg = crate::special::digamma(hetero[i]);
            assert!((h_lg_avx[i] - w_lg).abs() <= 32.0 * f64::EPSILON * w_lg.abs().max(1.0));
            assert!((h_dg_avx[i] - w_dg).abs() <= 6e-15 * w_dg.abs().max(1.0));
        }
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    fn log1p_sq_grad_no_intermediate_overflow_and_unaligned_n137_fused_parity() {
        // P2.5 regression: compute `deriv = (2 * x) / (1 + x^2)` BEFORE multiplying by `g` so
        // `x = 1e100, g = 1e250` yields exact `2e150` instead of overflowing `2 * x * g -> +inf`.
        let xs = [1e100_f64, -1e100, 1e200, -0.0, 0.0];
        let gs = [1e250_f64, 1e250, 1e250, 1e250, 1e250];
        let mut dst_fma = [0.0_f64; 5];
        let mut dst_nofma = [0.0_f64; 5];
        add_log1p_sq_grad_inlined::<true>(&mut dst_fma, &gs, &xs);
        add_log1p_sq_grad_inlined::<false>(&mut dst_nofma, &gs, &xs);
        for dst in [&dst_fma, &dst_nofma] {
            assert!((dst[0] - 2e150).abs() <= 4.0 * f64::EPSILON * 2e150);
            assert!((dst[1] + 2e150).abs() <= 4.0 * f64::EPSILON * 2e150);
            assert!((dst[2] - 2e50).abs() <= 4.0 * f64::EPSILON * 2e50);
            assert_eq!(dst[3], 0.0);
            assert_eq!(dst[4], 0.0);
        }
        // Also verify fast-path (all `|x| <= 1e150`, no `0.0` in `g`) directly!
        let xs_fast = [1e100_f64, -1e100, 1e100, -1e100];
        let gs_fast = [1e250_f64; 4];
        let mut dst_fast = [0.0_f64; 4];
        add_log1p_sq_grad_inlined::<true>(&mut dst_fast, &gs_fast, &xs_fast);
        assert!((dst_fast[0] - 2e150).abs() <= 4.0 * f64::EPSILON * 2e150);
        assert!((dst_fast[1] + 2e150).abs() <= 4.0 * f64::EPSILON * 2e150);

        // P2.6: Explicitly offset unaligned `N = 137` (`&buf[1..138]`) across AVX2 forward &
        // fused gradient kernels (`ln1p`, `log1p_sq`, `log1p_sq_div`, `lgamma`, `digamma`,
        // `add_lgamma_grad_avx2_slice`, `add_log1p_sq_grad_inlined`, `add_log1p_sq_div_grad_inlined`).
        let n = 137_usize;
        let x_pos_buf: Vec<f64> = (0..n + 3).map(|i| 0.35 + (i as f64) * 0.17).collect();
        let x_signed_buf: Vec<f64> = (0..n + 3).map(|i| -8.5 + (i as f64) * 0.13).collect();
        let g_buf: Vec<f64> = (0..n + 3)
            .map(|i| {
                if i % 5 == 0 {
                    0.0
                } else {
                    -1.7 + 0.09 * (i as f64)
                }
            })
            .collect();

        for offset in [1_usize, 2, 3] {
            let xp = &x_pos_buf[offset..offset + n];
            let xs = &x_signed_buf[offset..offset + n];
            let g = &g_buf[offset..offset + n];

            let mut out_buf = vec![0.0_f64; n + 3];
            let out = &mut out_buf[offset..offset + n];
            lgamma(xp, out);
            for i in 0..n {
                let want = crate::special::lgamma(xp[i]);
                assert!(
                    (out[i] - want).abs() <= 16.0 * f64::EPSILON * want.abs().max(1.0),
                    "unaligned lgamma off={offset} i={i}"
                );
            }
            digamma(xp, out);
            for i in 0..n {
                let want = crate::special::digamma(xp[i]);
                assert!(
                    (out[i] - want).abs() <= 16.0 * f64::EPSILON * want.abs().max(1.0),
                    "unaligned digamma off={offset} i={i}"
                );
            }
            log1p_sq(xs, out);
            for i in 0..n {
                let want = crate::special::log1p_sq(xs[i]);
                assert!(
                    (out[i] - want).abs() <= 8.0 * f64::EPSILON * want.abs().max(1.0),
                    "unaligned log1p_sq off={offset} i={i}"
                );
            }

            let nu = 4.5_f64;
            log1p_sq_div(Operand::Slice(xs), Operand::Same(nu), out);
            for i in 0..n {
                let want = crate::special::log1p_sq_div(xs[i], nu);
                assert!(
                    (out[i] - want).abs() <= 8.0 * f64::EPSILON * want.abs().max(1.0),
                    "unaligned log1p_sq_div off={offset} i={i}"
                );
            }

            let mut da_buf = vec![0.25_f64; n + 3];
            let mut db_s = 0.1_f64;
            add_log1p_sq_div_grad_inlined::<true>(
                Some(&mut da_buf[offset..offset + n]),
                None,
                Some(&mut db_s),
                g,
                Operand::Slice(xs),
                Operand::Same(nu),
            );
            let mut ref_db = 0.1_f64;
            for i in 0..n {
                let (wa, wb) = log1p_sq_div_derivs_one(xs[i], nu);
                let want_a = 0.25 + if g[i] == 0.0 { 0.0 } else { g[i] * wa };
                if g[i] != 0.0 {
                    ref_db += g[i] * wb;
                }
                assert!(
                    (da_buf[offset + i] - want_a).abs() <= 1e-13 * want_a.abs().max(1.0),
                    "unaligned add_log1p_sq_div_grad_a off={offset} i={i}"
                );
            }
            assert!((db_s - ref_db).abs() <= 1e-12 * ref_db.abs().max(1.0));

            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let mut dst_avx_buf = vec![0.5_f64; n + 3];
                let mut dst_ref_buf = vec![0.5_f64; n + 3];
                // SAFETY: AVX2+FMA detected above; equal-length unaligned slices.
                unsafe {
                    add_lgamma_grad_avx2_slice(&mut dst_avx_buf[offset..offset + n], g, xp);
                }
                add_lgamma_grad_inlined::<false>(&mut dst_ref_buf[offset..offset + n], g, xp);
                for i in 0..n {
                    let got = dst_avx_buf[offset + i];
                    let want = dst_ref_buf[offset + i];
                    assert!(
                        (got - want).abs() <= 6e-15 * want.abs().max(1.0),
                        "unaligned add_lgamma_grad_avx2_slice off={offset} i={i}: got {got} want {want}"
                    );
                }
            }
        }

        // Astra R2 regressions on `add_log1p_sq_div_grad_inlined`:
        // 1) `z = 1e-250, nu = 1e-100` must NOT prematurely underflow `dnu = -1e-300` (nor `dz = 2e-150`).
        // 2) `z = 2e150, nu = 1e300` gives exact `dz = 8e-151, dnu = -8e-301`.
        // 3) `nu <= 0.0` (`-1.0`, `0.0`) gives `NaN` for both `da` and `db`.
        {
            let mut da = [0.0_f64; 1];
            let mut db_s = 0.0_f64;
            add_log1p_sq_div_grad_inlined::<true>(
                Some(&mut da),
                None,
                Some(&mut db_s),
                &[1.0],
                Operand::Slice(&[1e-250]),
                Operand::Same(1e-100),
            );
            assert!((da[0] - 2e-150).abs() <= 4.0 * f64::EPSILON * 2e-150);
            assert!((db_s + 1e-300).abs() <= 4.0 * f64::EPSILON * 1e-300);

            let mut da2 = [0.0_f64; 1];
            let mut db2 = [0.0_f64; 1];
            add_log1p_sq_div_grad_inlined::<false>(
                Some(&mut da2),
                Some(&mut db2),
                None,
                &[1.0],
                Operand::Slice(&[2e150]),
                Operand::Same(1e300),
            );
            assert!((da2[0] - 8e-151).abs() <= 4.0 * f64::EPSILON * 8e-151);
            assert!((db2[0] + 8e-301).abs() <= 4.0 * f64::EPSILON * 8e-301);

            for bad_nu in [-1.0_f64, 0.0] {
                let mut da_bad = [0.0_f64; 1];
                let mut db_bad = [0.0_f64; 1];
                add_log1p_sq_div_grad_inlined::<true>(
                    Some(&mut da_bad),
                    Some(&mut db_bad),
                    None,
                    &[1.0],
                    Operand::Slice(&[2.0]),
                    Operand::Same(bad_nu),
                );
                assert!(da_bad[0].is_nan(), "da at nu={bad_nu} must be NaN");
                assert!(db_bad[0].is_nan(), "db at nu={bad_nu} must be NaN");
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn avx2_erf_sigmoid_log_add_exp_hypot_grad_ieee754_parity() {
        let assert_close = |label: &str, got: f64, want: f64, tol: f64| {
            if want.is_nan() {
                assert!(got.is_nan(), "{label}: want NaN, got {got}");
            } else if want.is_infinite() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{label}: want {want}, got {got}"
                );
            } else if want == 0.0 {
                assert!(got == 0.0, "{label}: want 0.0, got {got}");
            } else {
                assert!(
                    (got - want).abs() <= tol * want.abs().max(1.0),
                    "{label}: want {want}, got {got}"
                );
            }
        };

        // 1. erf across small, medium, large, negative, signed zero, subnormal, inf, NaN
        let mut erf_x = vec![
            -0.0_f64,
            0.0,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1e-310,
            -1e-310,
            0.49999,
            0.5,
            0.50001,
            -0.5,
            3.999,
            4.0,
            4.001,
            -4.0,
            26.5,
            28.5,
            -28.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for k in -120..=120 {
            erf_x.push(f64::from(k) * 0.04);
        }
        let mut erf_got = vec![0.0; erf_x.len()];
        let mut erf_ref = vec![0.0; erf_x.len()];
        erf(&erf_x, &mut erf_got);
        erf_loop::<false>(&erf_x, &mut erf_ref);
        for i in 0..erf_x.len() {
            assert_close("erf", erf_got[i], erf_ref[i], 8.0 * f64::EPSILON);
            if erf_x[i] == 0.0 {
                assert_eq!(erf_got[i].to_bits(), erf_x[i].to_bits());
            }
        }

        // 2. add_erf_grad including g == 0 with NaN/inf x
        let gs = [0.0, -0.0, 1.5, -2.0, f64::NAN];
        let xs = [
            -0.0,
            0.0,
            0.5,
            -3.5,
            30.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let (mut gv, mut xv) = (Vec::new(), Vec::new());
        for &g in &gs {
            for &x in &xs {
                gv.push(g);
                xv.push(x);
            }
        }
        let mut eg_got = vec![0.25; gv.len()];
        let mut eg_ref = vec![0.25; gv.len()];
        add_erf_grad(&mut eg_got, &gv, &xv);
        add_erf_grad_loop::<false>(&mut eg_ref, &gv, &xv);
        for i in 0..gv.len() {
            assert_close("add_erf_grad", eg_got[i], eg_ref[i], 8.0 * f64::EPSILON);
        }

        // 3. sigmoid & log_add_exp full edge grids
        let edge = [
            f64::NEG_INFINITY,
            -1000.0,
            -708.0,
            -2.5,
            -0.0,
            0.0,
            1.5,
            708.0,
            1000.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let (mut sig_out, mut sig_deriv) = (vec![0.0; edge.len()], vec![0.0; edge.len()]);
        let (mut sig_out_ref, mut sig_deriv_ref) = (vec![0.0; edge.len()], vec![0.0; edge.len()]);
        sigmoid(&edge, &mut sig_out, &mut sig_deriv);
        sigmoid_loop::<false>(&edge, &mut sig_out_ref, &mut sig_deriv_ref);
        for i in 0..edge.len() {
            assert_close(
                "sigmoid out",
                sig_out[i],
                sig_out_ref[i],
                8.0 * f64::EPSILON,
            );
            assert_close(
                "sigmoid deriv",
                sig_deriv[i],
                sig_deriv_ref[i],
                8.0 * f64::EPSILON,
            );
        }

        let (mut la, mut lb) = (Vec::new(), Vec::new());
        for &x in &edge {
            for &y in &edge {
                la.push(x);
                lb.push(y);
            }
        }
        let m = la.len();
        let (mut lae_out, mut d_first, mut d_second) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        let (mut lae_out_ref, mut d_first_ref, mut d_second_ref) =
            (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        log_add_exp(&la, &lb, &mut lae_out, &mut d_first, &mut d_second);
        log_add_exp_loop::<false>(
            &la,
            &lb,
            &mut lae_out_ref,
            &mut d_first_ref,
            &mut d_second_ref,
        );
        for i in 0..m {
            assert_close(
                "log_add_exp out",
                lae_out[i],
                lae_out_ref[i],
                8.0 * f64::EPSILON,
            );
            assert_close(
                "log_add_exp da",
                d_first[i],
                d_first_ref[i],
                8.0 * f64::EPSILON,
            );
            assert_close(
                "log_add_exp db",
                d_second[i],
                d_second_ref[i],
                8.0 * f64::EPSILON,
            );
        }

        // 4. hypot_grad including g == 0, extreme magnitudes, inf, NaN, and unaligned n = 137
        let n = 137_usize;
        let ha: Vec<f64> = (0..n + 3)
            .map(|i| match i {
                5 => 1e-200,
                11 => 1e200,
                17 => f64::INFINITY,
                23 => f64::NAN,
                _ => -3.0 + 0.05 * (i as f64),
            })
            .collect();
        let hb: Vec<f64> = (0..n + 3)
            .map(|i| match i {
                5 => 2e-200,
                11 => 3e200,
                _ => 2.5 - 0.04 * (i as f64),
            })
            .collect();
        let hg: Vec<f64> = (0..n + 3)
            .map(|i| {
                if i % 7 == 0 {
                    0.0
                } else {
                    0.5 - 0.01 * (i as f64)
                }
            })
            .collect();
        for off in [0_usize, 1, 2, 3] {
            let a = &ha[off..off + n];
            let b = &hb[off..off + n];
            let g = &hg[off..off + n];
            let mut h_out = vec![0.0; n];
            hypot(a, b, &mut h_out);
            let (mut grad_first_got, mut grad_second_got) = (vec![0.1; n], vec![-0.2; n]);
            let (mut grad_first_ref, mut grad_second_ref) = (vec![0.1; n], vec![-0.2; n]);
            hypot_grad(a, b, &h_out, g, &mut grad_first_got, &mut grad_second_got);
            hypot_grad_loop::<false>(a, b, &h_out, g, &mut grad_first_ref, &mut grad_second_ref);
            for i in 0..n {
                assert_close(
                    "hypot_grad ga",
                    grad_first_got[i],
                    grad_first_ref[i],
                    16.0 * f64::EPSILON,
                );
                assert_close(
                    "hypot_grad gb",
                    grad_second_got[i],
                    grad_second_ref[i],
                    16.0 * f64::EPSILON,
                );
            }
        }
    }

    #[allow(
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::cast_precision_loss
    )]
    #[test]
    fn wave1c_avx2_kernels_match_scalar_across_lengths_alignments_and_ieee754_edges() {
        let assert_close = |name: &str, got: f64, want: f64, rel_tol: f64| {
            if want.is_nan() {
                assert!(got.is_nan(), "{name}: expected NaN, got {got}");
            } else if want.is_infinite() {
                assert_eq!(got, want, "{name}: expected {want}, got {got}");
            } else {
                let tol = rel_tol * want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= tol,
                    "{name}: got {got:e} want {want:e} diff {:e} > tol {tol:e}",
                    (got - want).abs()
                );
            }
        };

        // 1. Lengths 0..=39 and alignment offsets 0..=3 for all 5 kernels.
        let max_len = 39 + 3;
        let base_a: Vec<f64> = (0..max_len)
            .map(|i| -5.0 + 0.37 * (i as f64) + ((i as f64) * 1.1).sin())
            .collect();
        let base_b: Vec<f64> = (0..max_len)
            .map(|i| {
                let gap = match i % 5 {
                    0 => 1e-12,
                    1 => 0.15,
                    2 => core::f64::consts::LN_2,
                    3 => 2.5,
                    _ => 40.0,
                };
                base_a[i] - gap
            })
            .collect();
        let base_x: Vec<f64> = (0..max_len).map(|i| -12.0 + 0.62 * (i as f64)).collect();
        let base_g: Vec<f64> = (0..max_len)
            .map(|i| {
                if i % 6 == 0 {
                    0.0
                } else {
                    -0.7 + 0.09 * (i as f64)
                }
            })
            .collect();
        let mut base_lcdf = vec![0.0; max_len];
        let mut base_lccdf = vec![0.0; max_len];
        normal_lcdf(&base_x, &mut base_lcdf);
        normal_lccdf(&base_x, &mut base_lccdf);

        for n in 0..=39 {
            for off in 0..=3 {
                let a = &base_a[off..off + n];
                let b = &base_b[off..off + n];
                let x = &base_x[off..off + n];
                let g = &base_g[off..off + n];
                let lcdf = &base_lcdf[off..off + n];
                let lccdf = &base_lccdf[off..off + n];

                let (mut lde_got, mut lde_ref) = (vec![0.0; n], vec![0.0; n]);
                log_diff_exp(a, b, &mut lde_got);
                log_diff_exp_loop::<false>(a, b, &mut lde_ref);
                for i in 0..n {
                    assert_close("log_diff_exp", lde_got[i], lde_ref[i], 32.0 * f64::EPSILON);
                }

                let (mut ldeda_got, mut ldeda_ref) = (vec![0.0; n], vec![0.0; n]);
                log_diff_exp_da(a, b, &mut ldeda_got);
                log_diff_exp_da_loop::<false>(a, b, &mut ldeda_ref);
                for i in 0..n {
                    assert_close(
                        "log_diff_exp_da",
                        ldeda_got[i],
                        ldeda_ref[i],
                        32.0 * f64::EPSILON,
                    );
                }

                let (mut em1_got, mut em1_ref) = (vec![0.0; n], vec![0.0; n]);
                expm1(x, &mut em1_got);
                expm1_loop(x, &mut em1_ref);
                for i in 0..n {
                    assert_close("expm1", em1_got[i], em1_ref[i], 16.0 * f64::EPSILON);
                }

                let (mut g_lcdf_got, mut g_lcdf_ref, mut g_lcdf_fma) =
                    (vec![0.25; n], vec![0.25; n], vec![0.25; n]);
                add_normal_lcdf_grad(&mut g_lcdf_got, g, x, lcdf);
                add_normal_lcdf_grad_loop::<false>(&mut g_lcdf_ref, g, x, lcdf);
                add_normal_lcdf_grad_loop::<true>(&mut g_lcdf_fma, g, x, lcdf);
                for i in 0..n {
                    assert_close(
                        "add_normal_lcdf_grad vs fma",
                        g_lcdf_got[i],
                        g_lcdf_fma[i],
                        4.0 * f64::EPSILON,
                    );
                    assert_close(
                        "add_normal_lcdf_grad",
                        g_lcdf_got[i],
                        g_lcdf_ref[i],
                        128.0 * f64::EPSILON,
                    );
                }

                let (mut g_lccdf_got, mut g_lccdf_ref, mut g_lccdf_fma) =
                    (vec![-0.5; n], vec![-0.5; n], vec![-0.5; n]);
                add_normal_lccdf_grad(&mut g_lccdf_got, g, x, lccdf);
                add_normal_lccdf_grad_loop::<false>(&mut g_lccdf_ref, g, x, lccdf);
                add_normal_lccdf_grad_loop::<true>(&mut g_lccdf_fma, g, x, lccdf);
                for i in 0..n {
                    assert_close(
                        "add_normal_lccdf_grad vs fma",
                        g_lccdf_got[i],
                        g_lccdf_fma[i],
                        4.0 * f64::EPSILON,
                    );
                    assert_close(
                        "add_normal_lccdf_grad",
                        g_lccdf_got[i],
                        g_lccdf_ref[i],
                        128.0 * f64::EPSILON,
                    );
                }
            }
        }

        // 2. Full adversarial IEEE-754 edge grid for log_diff_exp & log_diff_exp_da.
        let lde_edges = [
            f64::NEG_INFINITY,
            -1e100,
            -710.0,
            -40.0,
            -core::f64::consts::LN_2,
            -core::f64::consts::LN_2 - 1e-12,
            -core::f64::consts::LN_2 + 1e-12,
            -0.35,
            -1e-15,
            -1e-305,
            -1e-315,
            -0.0,
            0.0,
            1e-315,
            1e-15,
            1.5,
            100.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let (mut la, mut lb) = (Vec::new(), Vec::new());
        for &x in &lde_edges {
            for &y in &lde_edges {
                la.push(x);
                lb.push(y);
            }
        }
        let m = la.len();
        let (mut lde_got, mut lde_ref) = (vec![0.0; m], vec![0.0; m]);
        let (mut ldeda_got, mut ldeda_ref) = (vec![0.0; m], vec![0.0; m]);
        log_diff_exp(&la, &lb, &mut lde_got);
        log_diff_exp_loop::<false>(&la, &lb, &mut lde_ref);
        log_diff_exp_da(&la, &lb, &mut ldeda_got);
        log_diff_exp_da_loop::<false>(&la, &lb, &mut ldeda_ref);
        for i in 0..m {
            assert_close(
                "log_diff_exp edge",
                lde_got[i],
                lde_ref[i],
                32.0 * f64::EPSILON,
            );
            assert_close(
                "log_diff_exp_da edge",
                ldeda_got[i],
                ldeda_ref[i],
                32.0 * f64::EPSILON,
            );
        }

        // 3. Adversarial IEEE-754 edge grid for expm1.
        let em1_edges = [
            f64::NEG_INFINITY,
            -1000.0,
            -38.0,
            -37.0,
            -36.9,
            -1.0,
            -core::f64::consts::LN_2 * 0.5,
            -1e-15,
            -1e-310,
            -0.0,
            0.0,
            1e-310,
            1e-15,
            0.346_573_59,
            1.0,
            100.0,
            707.9,
            708.0,
            709.78,
            710.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let (mut em1_got, mut em1_ref) = (vec![0.0; em1_edges.len()], vec![0.0; em1_edges.len()]);
        expm1(&em1_edges, &mut em1_got);
        expm1_loop(&em1_edges, &mut em1_ref);
        for i in 0..em1_edges.len() {
            assert_close("expm1 edge", em1_got[i], em1_ref[i], 16.0 * f64::EPSILON);
        }

        // 4. Adversarial edge grid for add_normal_lcdf_grad & add_normal_lccdf_grad
        //    including g == 0 with NaN/Inf x, deep tails |x| > 1e4, and +/-inf.
        let gs = [0.0, -0.0, 1.0, -2.5, f64::NAN, f64::INFINITY];
        let xs = [
            f64::NEG_INFINITY,
            -1e6,
            -1e4 - 1.0,
            -1e4,
            -30.0,
            -2.0,
            0.0,
            2.0,
            30.0,
            1e4,
            1e4 + 1.0,
            1e6,
            f64::INFINITY,
            f64::NAN,
        ];
        let (mut gv, mut xv) = (Vec::new(), Vec::new());
        for &g in &gs {
            for &x in &xs {
                gv.push(g);
                xv.push(x);
            }
        }
        let k = gv.len();
        let (mut lcdf, mut lccdf) = (vec![0.0; k], vec![0.0; k]);
        normal_lcdf(&xv, &mut lcdf);
        normal_lccdf(&xv, &mut lccdf);
        let (mut d1_got, mut d1_ref, mut d1_fma) = (vec![1.25; k], vec![1.25; k], vec![1.25; k]);
        let (mut d2_got, mut d2_ref, mut d2_fma) = (vec![-0.75; k], vec![-0.75; k], vec![-0.75; k]);
        add_normal_lcdf_grad(&mut d1_got, &gv, &xv, &lcdf);
        add_normal_lcdf_grad_loop::<false>(&mut d1_ref, &gv, &xv, &lcdf);
        add_normal_lcdf_grad_loop::<true>(&mut d1_fma, &gv, &xv, &lcdf);
        add_normal_lccdf_grad(&mut d2_got, &gv, &xv, &lccdf);
        add_normal_lccdf_grad_loop::<false>(&mut d2_ref, &gv, &xv, &lccdf);
        add_normal_lccdf_grad_loop::<true>(&mut d2_fma, &gv, &xv, &lccdf);
        for i in 0..k {
            assert_close(
                "add_normal_lcdf_grad edge vs fma",
                d1_got[i],
                d1_fma[i],
                4.0 * f64::EPSILON,
            );
            assert_close(
                "add_normal_lcdf_grad edge",
                d1_got[i],
                d1_ref[i],
                512.0 * f64::EPSILON,
            );
            assert_close(
                "add_normal_lccdf_grad edge vs fma",
                d2_got[i],
                d2_fma[i],
                4.0 * f64::EPSILON,
            );
            assert_close(
                "add_normal_lccdf_grad edge",
                d2_got[i],
                d2_ref[i],
                512.0 * f64::EPSILON,
            );
        }
    }

    #[test]
    fn wave1c_expm1_signed_zero_and_log_diff_exp_deep_tail() {
        // P2 #6a: `expm1(-0.0)` MUST preserve IEEE-754 negative zero sign bit across AVX2 lanes.
        let xs = [
            -0.0_f64, 0.0, -0.0, 1e-12, -1e-12, -0.0, 0.5, -0.5, -0.0, 0.0, -1.0, 1.0, -0.0, 2.0,
            -2.0, -0.0,
        ];
        let mut out = vec![0.0; xs.len()];
        expm1(&xs, &mut out);
        for (i, (&x, &got)) in xs.iter().zip(&out).enumerate() {
            let expected = x.exp_m1();
            if x == 0.0 {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "expm1 signed zero mismatch at lane {i} for x={x:?} (bits={:#x})",
                    x.to_bits()
                );
            } else {
                let tol = 8.0 * f64::EPSILON * expected.abs().max(1.0);
                assert!(
                    (got - expected).abs() <= tol,
                    "expm1 mismatch at lane {i}: got={got:e} expected={expected:e}"
                );
            }
        }

        // P2 #6b: `log_diff_exp(0.0, -708.1)` MUST NOT flush subnormal `exp(-708.1)` to 0.0.
        let a = [0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0];
        let b = [-708.1, -710.0, -740.0, -745.0, -706.6, -708.0, -10.0, -0.5];
        let mut lde_out = vec![0.0; a.len()];
        log_diff_exp(&a, &b, &mut lde_out);
        for i in 0..a.len() {
            let expected = crate::special::log_diff_exp(a[i], b[i]);
            let tol = 8.0 * f64::EPSILON * expected.abs();
            assert!(
                (lde_out[i] - expected).abs() <= tol,
                "log_diff_exp deep tail mismatch at lane {i} (a={}, b={}): got={:e} expected={:e}",
                a[i],
                b[i],
                lde_out[i],
                expected
            );
        }
        assert!(
            lde_out[0] < 0.0 && lde_out[0].is_finite(),
            "log_diff_exp(0.0, -708.1) must stay strictly negative (-2.99e-308), got {:e}",
            lde_out[0]
        );
    }

    #[allow(
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::cast_precision_loss
    )]
    #[test]
    #[ignore = "empirical 5-seed ablation microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_wave1c_vmath_ablation() {
        use std::hint::black_box;
        use std::time::Instant;

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide_lcdf_grad(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
            add_normal_lcdf_grad_loop::<true>(dst, g, x, out);
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide_lccdf_grad(dst: &mut [f64], g: &[f64], x: &[f64], out: &[f64]) {
            add_normal_lccdf_grad_loop::<true>(dst, g, x, out);
        }

        let shapes = [64_usize, 256, 1024, 4096];
        let seeds = 5_usize;
        for &n in &shapes {
            let iters = (400_000 / n).max(200);
            let mut lde_base = Vec::with_capacity(seeds);
            let mut lde_opt = Vec::with_capacity(seeds);
            let mut ldeda_base = Vec::with_capacity(seeds);
            let mut ldeda_opt = Vec::with_capacity(seeds);
            let mut em1_base = Vec::with_capacity(seeds);
            let mut em1_opt = Vec::with_capacity(seeds);
            let mut lcdf_base = Vec::with_capacity(seeds);
            let mut lcdf_opt = Vec::with_capacity(seeds);
            let mut lccdf_base = Vec::with_capacity(seeds);
            let mut lccdf_opt = Vec::with_capacity(seeds);

            for seed in 0..seeds {
                let s = (seed as f64) * 0.13 + 0.1;
                let a: Vec<f64> = (0..n).map(|i| -2.0 + s + 0.01 * (i as f64)).collect();
                let b: Vec<f64> = (0..n)
                    .map(|i| a[i] - (0.05 + 0.35 * ((i % 7) as f64)))
                    .collect();
                let x: Vec<f64> = (0..n)
                    .map(|i| -4.0 + s + 8.0 * (i as f64) / (n as f64))
                    .collect();
                let g: Vec<f64> = (0..n).map(|i| 0.5 + 0.01 * ((i % 13) as f64)).collect();
                let mut lcdf = vec![0.0; n];
                let mut lccdf = vec![0.0; n];
                normal_lcdf(&x, &mut lcdf);
                normal_lccdf(&x, &mut lccdf);
                let mut out = vec![0.0; n];
                let mut dst = vec![0.0; n];

                // Interleave baseline vs AVX2.
                let t0 = Instant::now();
                for _ in 0..iters {
                    log_diff_exp_loop::<false>(black_box(&a), black_box(&b), black_box(&mut out));
                }
                lde_base.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                let t1 = Instant::now();
                for _ in 0..iters {
                    log_diff_exp(black_box(&a), black_box(&b), black_box(&mut out));
                }
                lde_opt.push(t1.elapsed().as_nanos() as f64 / iters as f64);

                let t0 = Instant::now();
                for _ in 0..iters {
                    log_diff_exp_da_loop::<false>(
                        black_box(&a),
                        black_box(&b),
                        black_box(&mut out),
                    );
                }
                ldeda_base.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                let t1 = Instant::now();
                for _ in 0..iters {
                    log_diff_exp_da(black_box(&a), black_box(&b), black_box(&mut out));
                }
                ldeda_opt.push(t1.elapsed().as_nanos() as f64 / iters as f64);

                let t0 = Instant::now();
                for _ in 0..iters {
                    expm1_loop(black_box(&x), black_box(&mut out));
                }
                em1_base.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                let t1 = Instant::now();
                for _ in 0..iters {
                    expm1(black_box(&x), black_box(&mut out));
                }
                em1_opt.push(t1.elapsed().as_nanos() as f64 / iters as f64);

                let t0 = Instant::now();
                for _ in 0..iters {
                    dst.fill(0.0);
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: Only executed on x86_64 CPUs in this ignored local ablation bench.
                    unsafe {
                        wide_lcdf_grad(
                            black_box(&mut dst),
                            black_box(&g),
                            black_box(&x),
                            black_box(&lcdf),
                        );
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    add_normal_lcdf_grad_loop::<false>(&mut dst, &g, &x, &lcdf);
                }
                lcdf_base.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                let t1 = Instant::now();
                for _ in 0..iters {
                    dst.fill(0.0);
                    add_normal_lcdf_grad(
                        black_box(&mut dst),
                        black_box(&g),
                        black_box(&x),
                        black_box(&lcdf),
                    );
                }
                lcdf_opt.push(t1.elapsed().as_nanos() as f64 / iters as f64);

                let t0 = Instant::now();
                for _ in 0..iters {
                    dst.fill(0.0);
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: Only executed on x86_64 CPUs in this ignored local ablation bench.
                    unsafe {
                        wide_lccdf_grad(
                            black_box(&mut dst),
                            black_box(&g),
                            black_box(&x),
                            black_box(&lccdf),
                        );
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    add_normal_lccdf_grad_loop::<false>(&mut dst, &g, &x, &lccdf);
                }
                lccdf_base.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                let t1 = Instant::now();
                for _ in 0..iters {
                    dst.fill(0.0);
                    add_normal_lccdf_grad(
                        black_box(&mut dst),
                        black_box(&g),
                        black_box(&x),
                        black_box(&lccdf),
                    );
                }
                lccdf_opt.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            }

            let median = |v: &mut Vec<f64>| -> f64 {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let report = |name: &str, b: &mut Vec<f64>, o: &mut Vec<f64>| {
                let mb = median(b);
                let mo = median(o);
                println!(
                    "{name:24} n={n:4}: base={mb:8.1}ns  avx2={mo:8.1}ns  speedup={:.2}x",
                    mb / mo
                );
            };
            report("log_diff_exp", &mut lde_base, &mut lde_opt);
            report("log_diff_exp_da", &mut ldeda_base, &mut ldeda_opt);
            report("expm1", &mut em1_base, &mut em1_opt);
            report("add_normal_lcdf_grad", &mut lcdf_base, &mut lcdf_opt);
            report("add_normal_lccdf_grad", &mut lccdf_base, &mut lccdf_opt);
        }
    }
}
