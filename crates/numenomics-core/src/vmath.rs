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
fn exp_one<const FMA: bool>(x: f64) -> f64 {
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
fn ln_one<const FMA: bool>(x: f64) -> f64 {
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
fn exp_loop<const FMA: bool>(x: &[f64], out: &mut [f64]) {
    for (o, &xi) in out.iter_mut().zip(x) {
        *o = exp_one::<FMA>(xi);
    }
}

/// Branch-free `tanh(x)`: `[7/6]` Padé on `|x| < 0.25` (eliminates cancellation near zero)
/// and `(1 - exp(-2|x|)) / (1 + exp(-2|x|))` otherwise, sharing one division.
#[inline(always)]
fn tanh_one<const FMA: bool>(x: f64) -> f64 {
    let a = x.abs();
    let t = a * a;
    let p_num = madd::<FMA>(t, madd::<FMA>(t, t + 378.0, 17_325.0), 135_135.0);
    let num_small = a * p_num;
    let den_small = madd::<FMA>(
        t,
        madd::<FMA>(t, madd::<FMA>(t, 28.0, 3_150.0), 62_370.0),
        135_135.0,
    );
    // `exp_one` flushes inputs `< -708` (including `-inf`) to `0.0`, so `a >= 20` saturates to
    // `1.0` without overflow, and `NaN` propagates cleanly.
    let e = exp_one::<FMA>(-2.0 * a);
    let num_large = 1.0 - e;
    let den_large = 1.0 + e;
    let small = a < 0.25;
    let num = if small { num_small } else { num_large };
    let den = if small { den_small } else { den_large };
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
dispatch!(
    /// `out[i] = tanh(x[i])`.
    tanh, tanh_loop, (x: &[f64], out: &mut [f64])
);
dispatch!(
    /// `dst[i] += g[i] * (1 - out[i]^2)`, the reverse-mode VJP of [`tanh`].
    add_tanh_grad, add_tanh_grad_loop, (dst: &mut [f64], g: &[f64], out: &[f64])
);
dispatch!(
    /// `out[i] = ln(x[i])`; NaN for negative `x[i]`.
    ln, ln_loop, (x: &[f64], out: &mut [f64])
);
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
