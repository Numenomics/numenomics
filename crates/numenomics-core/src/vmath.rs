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

#[inline(always)]
pub(crate) fn exp_one<const FMA: bool>(x: f64) -> f64 {
    let shifted = madd::<FMA>(x, core::f64::consts::LOG2_E, ROUND_MAGIC);
    let k = shifted - ROUND_MAGIC;
    let hi = madd::<FMA>(-k, LN2_HI, x);
    let lo = k * LN2_LO;
    let r = hi - lo;
    let t = r * r;
    let mut p = madd::<FMA>(t, 4.138_136_797_057_238_5e-8, -1.653_390_220_546_525_2e-6);
    p = madd::<FMA>(t, p, 6.613_756_321_437_934e-5);
    p = madd::<FMA>(t, p, -2.777_777_777_701_559_3e-3);
    p = madd::<FMA>(t, p, 1.666_666_666_666_660_2e-1);
    let c = r - t * p;
    let y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    // Scale by `2^(k - 1) * 2`, so `k = 1024` does not overflow the exponent field.
    let half_scale = f64::from_bits(shifted.to_bits().wrapping_add(1022) << 52);
    let scaled = y * half_scale * 2.0;
    let capped = if x > EXP_MAX { f64::INFINITY } else { scaled };
    if x < EXP_MIN { 0.0 } else { capped }
}

/// `ln(1 + e)` for `e` in `[0, 1]`.
#[inline(always)]
fn ln_1p_unit<const FMA: bool>(e: f64) -> f64 {
    // Reduce `1 + e` to `2^k (1 + f)` with `1 + f` in `[sqrt(1/2), sqrt(2)]`; `f` is exact.
    let upper = e > core::f64::consts::SQRT_2 - 1.0;
    let f = if upper { 0.5 * (e - 1.0) } else { e };
    let k = if upper { 1.0 } else { 0.0 };
    ln_reduced::<FMA>(k, f)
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
    for (o, &xi) in out.iter_mut().zip(x) {
        *o = ln_one::<FMA>(xi);
    }
}

#[inline(always)]
pub(crate) fn exp_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    for (o, &xi) in out.iter_mut().zip(x) {
        *o = exp_one::<FMA>(xi);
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
    for (o, &xi) in out.iter_mut().zip(x) {
        *o = tanh_one::<FMA>(xi);
    }
}

#[inline(always)]
fn add_tanh_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    for ((d, &gi), &ti) in dst.iter_mut().zip(g).zip(out) {
        let deriv = madd::<FMA>(-ti, ti, 1.0);
        *d = madd::<FMA>(gi, deriv, *d);
    }
}

#[inline(always)]
fn add_square_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    for ((d, &gi), &xi) in dst.iter_mut().zip(g).zip(x) {
        *d = madd::<FMA>(gi, xi + xi, *d);
    }
}

#[inline(always)]
fn add_ln_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], x: &[f64]) {
    for ((d, &gi), &xi) in dst.iter_mut().zip(g).zip(x) {
        let term = if gi == 0.0 { 0.0 } else { gi / xi };
        *d += term;
    }
}

#[inline(always)]
fn add_recip_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    for ((d, &gi), &vi) in dst.iter_mut().zip(g).zip(out) {
        let sq = vi * vi;
        let term = if gi == 0.0 { 0.0 } else { -(gi * sq) };
        *d += term;
    }
}

#[inline(always)]
fn add_sqrt_grad_loop<const FMA: bool>(dst: &mut [f64], g: &[f64], out: &[f64]) {
    for ((d, &gi), &vi) in dst.iter_mut().zip(g).zip(out) {
        let term = if gi == 0.0 || vi == 0.0 {
            0.0
        } else {
            (0.5 * gi) / vi
        };
        *d += term;
    }
}

#[inline(always)]
fn sigmoid_loop<const FMA: bool>(x: &[f64], out: &mut [f64], deriv: &mut [f64]) {
    for ((o, d), &xi) in out.iter_mut().zip(deriv).zip(x) {
        let e = exp_one::<FMA>(-xi.abs());
        let inv = 1.0 / (1.0 + e);
        let e_inv = e * inv;
        *o = if xi > 0.0 { inv } else { e_inv };
        *d = e_inv * inv;
    }
}

/// Two short passes per block: as one loop body, the dependency chain of `exp` followed by the
/// logarithm is too long for the CPU to overlap consecutive elements, which costs a third.
#[inline(always)]
fn softplus_loop<const FMA: bool>(x: &[f64], out: &mut [f64], sigmoid: &mut [f64]) {
    const BLOCK: usize = 256;
    let blocks = out.chunks_mut(BLOCK).zip(sigmoid.chunks_mut(BLOCK));
    for ((out, sigmoid), x) in blocks.zip(x.chunks(BLOCK)) {
        for (e, &xi) in sigmoid.iter_mut().zip(x) {
            *e = exp_one::<FMA>(-xi.abs());
        }
        for ((o, s), &xi) in out.iter_mut().zip(sigmoid).zip(x) {
            let e = *s;
            let tail = ln_1p_unit::<FMA>(e);
            let inv = 1.0 / (1.0 + e);
            *o = if xi > 0.0 { xi + tail } else { tail };
            *s = if xi > 0.0 { inv } else { e * inv };
        }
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
    for ((((o, da), db), &ai), &bi) in out.iter_mut().zip(da).zip(db).zip(a).zip(b) {
        let a_wins = ai >= bi;
        let hi = if a_wins { ai } else { bi };
        let lo = if a_wins { bi } else { ai };
        let gap = exp_one::<FMA>(lo - hi);
        // Covers `lo = hi = -inf`, where the gap itself is undefined.
        let e = if lo == f64::NEG_INFINITY { 0.0 } else { gap };
        let inv = 1.0 / (1.0 + e);
        *o = hi + ln_1p_unit::<FMA>(e);
        *da = if a_wins { inv } else { e * inv };
        *db = if a_wins { e * inv } else { inv };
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

dispatch!(
    /// `out[i] = exp(x[i])`.
    exp, exp_loop, (x: &[f64], out: &mut [f64])
);

/// `out[i] = tanh(x[i])`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn tanh(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if x.len() >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime check confirmed AVX2 + FMA; `x` and `out` have equal length.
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
dispatch!(
    /// `out[i] = 1 / (1 + exp(-x[i]))` and its cancellation-free derivative
    /// `deriv[i] = exp(-|x[i]|) / (1 + exp(-|x[i]|))^2`.
    sigmoid, sigmoid_loop, (x: &[f64], out: &mut [f64], deriv: &mut [f64])
);

/// `out[i] = ln(x[i])`; NaN for negative `x[i]`.
///
/// # Panics
/// Panics if the slices differ in length.
pub fn ln(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if x.len() >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime check confirmed AVX2 + FMA; `x` and `out` have equal length.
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
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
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

                let hsq0 = _mm256_mul_pd(half, _mm256_mul_pd(f0, f0));
                let hsq1 = _mm256_mul_pd(half, _mm256_mul_pd(f1, f1));
                let r0 =
                    _mm256_fmadd_pd(s0, _mm256_fmadd_pd(z0, p0, hsq0), _mm256_mul_pd(k0, ln2_lo));
                let r1 =
                    _mm256_fmadd_pd(s1, _mm256_fmadd_pd(z1, p1, hsq1), _mm256_mul_pd(k1, ln2_lo));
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

/// 2×4 unrolled branch-free AVX2+FMA `tanh` using the single-path `expm1(-2|x|)` identity.
///
/// Evaluates `f = exp(r) - 1 = r + r^2 * P(r)` with a 4-level Estrin polynomial (zero division
/// inside the exponential) and finishes with a single `vdivpd`:
/// `tanh(|x|) = ((1 - s) - s * f) / ((1 + s) + s * f)` for every `x` (including `|x| < 0.25`,
/// subnormals, `±inf`, and `NaN`) with zero scalar fallback.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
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
dispatch!(
    /// `out[i] = ln(1 + exp(x[i]))` and its derivative `sigmoid[i] = 1 / (1 + exp(-x[i]))`.
    softplus, softplus_loop, (x: &[f64], out: &mut [f64], sigmoid: &mut [f64])
);
dispatch!(
    /// `out[i] = ln(exp(a[i]) + exp(b[i]))` and its derivatives in `a` and `b`. Terms equal to
    /// `-inf` contribute nothing.
    log_add_exp, log_add_exp_loop,
    (a: &[f64], b: &[f64], out: &mut [f64], da: &mut [f64], db: &mut [f64])
);

/// One argument of an elementwise operation.
#[derive(Clone, Copy, Debug)]
pub enum Operand<'a> {
    /// One value per element.
    Slice(&'a [f64]),
    /// The same value for every element.
    Same(f64),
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
    for ((d, &x), &k) in dst.iter_mut().zip(x).zip(k) {
        *d = madd::<FMA>(x, k, *d);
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
        let (mut v, mut da, mut db) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        log_add_exp(&[inf, 2.0, inf], &[3.0, inf, inf], &mut v, &mut da, &mut db);
        assert_eq!((v[0], v[1], v[2]), (3.0, 2.0, inf));
        assert_eq!((da[0], db[0], da[1], db[1]), (0.0, 1.0, 1.0, 0.0));
    }
}
