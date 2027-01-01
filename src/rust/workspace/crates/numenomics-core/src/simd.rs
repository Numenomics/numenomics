//! Hardware-aware multi-accumulator SIMD linear algebra and fused HMC/NUTS kernels.
//!
//! Dispatches to explicit 256-bit AVX2 + FMA (`vfmadd231pd`) on `x86_64` CPUs at runtime via
//! `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` while preserving
//! portable builds (including `wasm32-unknown-unknown` and `aarch64`) via 4/8-way unrolled
//! scalar fallbacks.
//!
//! Every reduction uses a fixed, symmetric tree accumulation order so:
//! - `dot(a, b) == dot(b, a)` bit-for-bit,
//! - `dot(-a, b) == -dot(a, b)` bit-for-bit (preserving exact HMC/WALNUTS reversibility),
//! - results are 100% deterministic across threads and calls.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::missing_panics_doc
)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256d, _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_unpackhi_pd, _mm256_add_pd,
    _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd,
    _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
};

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum256_pd(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
}

/// Clear the upper 128 bits of all `YMM` registers on `x86_64` CPUs with AVX when compiled
/// without compile-time AVX (`-C target-feature=+avx` / `-C target-cpu=native`).
///
/// Upstream `private-gemm-x86` (`faer 0.24.4`) microkernels return with dirty upper `YMM`
/// state (missing `vzeroupper`), causing severe AVX↔SSE transition stalls (~10×–47×) on
/// subsequent scalar `libm` calls (`exp`, `ln`, `powf`, etc.) in portable `x86_64` builds.
/// Calling `vzeroupper()` immediately after `faer` matmul or eigendecomposition boundaries
/// eliminates the transition penalty with zero ULP impact.
///
/// No-op on non-`x86_64` targets, under Miri, when AVX is enabled at compile time, or on
/// CPUs without AVX.
#[inline]
pub fn vzeroupper() {
    #[cfg(all(target_arch = "x86_64", not(miri), not(target_feature = "avx")))]
    {
        #[target_feature(enable = "avx")]
        fn do_vzeroupper() {
            core::arch::x86_64::_mm256_zeroupper();
        }
        if std::is_x86_feature_detected!("avx") {
            // SAFETY: Runtime check confirmed AVX support; `_mm256_zeroupper` only clears
            // the upper 128 bits of caller-saved YMM registers and has no memory effects.
            unsafe { do_vzeroupper() };
        }
    }
}

/// Returns `+0.0` for every finite `f64` and `NaN` for `±inf` or `NaN`.
#[inline]
#[allow(clippy::eq_op)]
#[must_use]
pub fn finite_zero(x: f64) -> f64 {
    x - x
}

// ============================================================================
// Core Vector Primitives: dot, norm_sq, norm_sq_and_dot, dot2, dot3, axpy, axpy4
// ============================================================================

/// Inner product `<a, b>` over `n = a.len().min(b.len())`.
#[inline]
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    if n < 4 {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += a[i] * b[i];
        }
        return s;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; `a` and `b` both have length `n`.
        return unsafe { dot_avx2(a.as_ptr(), b.as_ptr(), n) };
    }
    dot_scalar(a, b)
}

#[inline]
fn dot_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut tail = 0.0_f64;
    for (&x, &y) in ar.iter().zip(br) {
        tail += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_avx2(a: *const f64, b: *const f64, n: usize) -> f64 {
    let mut i = 0_usize;
    let mut acc0 = _mm256_setzero_pd();
    if n >= 16 {
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, so all four 4-element loads are in bounds for `a` and `b`.
            unsafe {
                acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)), acc0);
                acc1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(a.add(i + 4)),
                    _mm256_loadu_pd(b.add(i + 4)),
                    acc1,
                );
                acc2 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(a.add(i + 8)),
                    _mm256_loadu_pd(b.add(i + 8)),
                    acc2,
                );
                acc3 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(a.add(i + 12)),
                    _mm256_loadu_pd(b.add(i + 12)),
                    acc3,
                );
            }
            i += 16;
        }
        acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`, so loads at `i..i+4` are in bounds.
        unsafe {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)), acc0);
        }
        i += 4;
    }
    let mut sum = hsum256_pd(acc0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            sum += *a.add(i) * *b.add(i);
        }
        i += 1;
    }
    sum
}

/// Squared L2 norm `||v||^2`.
#[inline]
#[must_use]
pub fn norm_sq(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 4 {
        let mut s = 0.0_f64;
        for &x in v {
            s += x * x;
        }
        return s;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; `v` has length `n`.
        return unsafe { norm_sq_avx2(v.as_ptr(), n) };
    }
    norm_sq_scalar(v)
}

#[inline]
fn norm_sq_scalar(v: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (vc, vr) = v.as_chunks::<4>();
    for x in vc {
        s0 += x[0] * x[0];
        s1 += x[1] * x[1];
        s2 += x[2] * x[2];
        s3 += x[3] * x[3];
    }
    let mut tail = 0.0_f64;
    for &x in vr {
        tail += x * x;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn norm_sq_avx2(v: *const f64, n: usize) -> f64 {
    let mut i = 0_usize;
    let mut acc0 = _mm256_setzero_pd();
    if n >= 16 {
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let x0 = _mm256_loadu_pd(v.add(i));
                let x1 = _mm256_loadu_pd(v.add(i + 4));
                let x2 = _mm256_loadu_pd(v.add(i + 8));
                let x3 = _mm256_loadu_pd(v.add(i + 12));
                acc0 = _mm256_fmadd_pd(x0, x0, acc0);
                acc1 = _mm256_fmadd_pd(x1, x1, acc1);
                acc2 = _mm256_fmadd_pd(x2, x2, acc2);
                acc3 = _mm256_fmadd_pd(x3, x3, acc3);
            }
            i += 16;
        }
        acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let x0 = _mm256_loadu_pd(v.add(i));
            acc0 = _mm256_fmadd_pd(x0, x0, acc0);
        }
        i += 4;
    }
    let mut sum = hsum256_pd(acc0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let x = *v.add(i);
            sum += x * x;
        }
        i += 1;
    }
    sum
}

/// Fused `(||a||^2, <a, b>)` in a single pass.
#[inline]
#[must_use]
pub fn norm_sq_and_dot(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    if n < 4 {
        let mut ns = 0.0_f64;
        let mut dp = 0.0_f64;
        for i in 0..n {
            ns += a[i] * a[i];
            dp += a[i] * b[i];
        }
        return (ns, dp);
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; both slices have length `n`.
        return unsafe { norm_sq_and_dot_avx2(a.as_ptr(), b.as_ptr(), n) };
    }
    let mut n0 = 0.0_f64;
    let mut n1 = 0.0_f64;
    let mut n2 = 0.0_f64;
    let mut n3 = 0.0_f64;
    let mut d0 = 0.0_f64;
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;
    let mut d3 = 0.0_f64;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (xa, xb) in ac.iter().zip(bc) {
        n0 += xa[0] * xa[0];
        n1 += xa[1] * xa[1];
        n2 += xa[2] * xa[2];
        n3 += xa[3] * xa[3];
        d0 += xa[0] * xb[0];
        d1 += xa[1] * xb[1];
        d2 += xa[2] * xb[2];
        d3 += xa[3] * xb[3];
    }
    let mut nt = 0.0_f64;
    let mut dt = 0.0_f64;
    for (&x, &y) in ar.iter().zip(br) {
        nt += x * x;
        dt += x * y;
    }
    (((n0 + n1) + (n2 + n3)) + nt, ((d0 + d1) + (d2 + d3)) + dt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn norm_sq_and_dot_avx2(a: *const f64, b: *const f64, n: usize) -> (f64, f64) {
    let mut i = 0_usize;
    let mut n0 = _mm256_setzero_pd();
    let mut d0 = _mm256_setzero_pd();
    if n >= 16 {
        let mut n1 = _mm256_setzero_pd();
        let mut n2 = _mm256_setzero_pd();
        let mut n3 = _mm256_setzero_pd();
        let mut d1 = _mm256_setzero_pd();
        let mut d2 = _mm256_setzero_pd();
        let mut d3 = _mm256_setzero_pd();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let a0 = _mm256_loadu_pd(a.add(i));
                let a1 = _mm256_loadu_pd(a.add(i + 4));
                let a2 = _mm256_loadu_pd(a.add(i + 8));
                let a3 = _mm256_loadu_pd(a.add(i + 12));
                n0 = _mm256_fmadd_pd(a0, a0, n0);
                n1 = _mm256_fmadd_pd(a1, a1, n1);
                n2 = _mm256_fmadd_pd(a2, a2, n2);
                n3 = _mm256_fmadd_pd(a3, a3, n3);
                d0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(b.add(i)), d0);
                d1 = _mm256_fmadd_pd(a1, _mm256_loadu_pd(b.add(i + 4)), d1);
                d2 = _mm256_fmadd_pd(a2, _mm256_loadu_pd(b.add(i + 8)), d2);
                d3 = _mm256_fmadd_pd(a3, _mm256_loadu_pd(b.add(i + 12)), d3);
            }
            i += 16;
        }
        n0 = _mm256_add_pd(_mm256_add_pd(n0, n1), _mm256_add_pd(n2, n3));
        d0 = _mm256_add_pd(_mm256_add_pd(d0, d1), _mm256_add_pd(d2, d3));
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let a0 = _mm256_loadu_pd(a.add(i));
            n0 = _mm256_fmadd_pd(a0, a0, n0);
            d0 = _mm256_fmadd_pd(a0, _mm256_loadu_pd(b.add(i)), d0);
        }
        i += 4;
    }
    let mut ns = hsum256_pd(n0);
    let mut dp = hsum256_pd(d0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let x = *a.add(i);
            ns += x * x;
            dp += x * *b.add(i);
        }
        i += 1;
    }
    (ns, dp)
}

/// Fused 2-way dot product `(<u, a>, <u, b>)` reading `u` once.
#[inline]
#[must_use]
pub fn dot2(u: &[f64], a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = u.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    if n < 4 {
        let mut sa = 0.0_f64;
        let mut sb = 0.0_f64;
        for i in 0..n {
            sa += u[i] * a[i];
            sb += u[i] * b[i];
        }
        return (sa, sb);
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all slices have length `n`.
        return unsafe { dot2_avx2(u.as_ptr(), a.as_ptr(), b.as_ptr(), n) };
    }
    (dot_scalar(u, a), dot_scalar(u, b))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot2_avx2(u: *const f64, a: *const f64, b: *const f64, n: usize) -> (f64, f64) {
    let mut i = 0_usize;
    let mut a0 = _mm256_setzero_pd();
    let mut b0 = _mm256_setzero_pd();
    if n >= 8 {
        let mut a1 = _mm256_setzero_pd();
        let mut b1 = _mm256_setzero_pd();
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let u0 = _mm256_loadu_pd(u.add(i));
                let u1 = _mm256_loadu_pd(u.add(i + 4));
                a0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(a.add(i)), a0);
                a1 = _mm256_fmadd_pd(u1, _mm256_loadu_pd(a.add(i + 4)), a1);
                b0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(b.add(i)), b0);
                b1 = _mm256_fmadd_pd(u1, _mm256_loadu_pd(b.add(i + 4)), b1);
            }
            i += 8;
        }
        a0 = _mm256_add_pd(a0, a1);
        b0 = _mm256_add_pd(b0, b1);
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let u0 = _mm256_loadu_pd(u.add(i));
            a0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(a.add(i)), a0);
            b0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(b.add(i)), b0);
        }
        i += 4;
    }
    let mut sa = hsum256_pd(a0);
    let mut sb = hsum256_pd(b0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let ui = *u.add(i);
            sa += ui * *a.add(i);
            sb += ui * *b.add(i);
        }
        i += 1;
    }
    (sa, sb)
}

/// Fused 2-way dot product with summed left vector `(<a + b, u>, <a + b, v>)`.
///
/// Eliminates intermediate `tmp[i] = a[i] + b[i]` buffer writes in NUTS U-turn checks.
/// Strictly invariant under orbit reversal `(a, b, u, v) -> (-b, -a, -v, -u)` bit-for-bit.
#[inline]
#[must_use]
pub fn dot2_sum(a: &[f64], b: &[f64], u: &[f64], v: &[f64]) -> (f64, f64) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(u.len(), n);
    assert_eq!(v.len(), n);
    if n < 4 {
        let mut su = 0.0_f64;
        let mut sv = 0.0_f64;
        for i in 0..n {
            let s = a[i] + b[i];
            su += s * u[i];
            sv += s * v[i];
        }
        return (su, sv);
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all four slices have length `n`.
        return unsafe { dot2_sum_avx2(a.as_ptr(), b.as_ptr(), u.as_ptr(), v.as_ptr(), n) };
    }
    dot2_sum_scalar(a, b, u, v)
}

#[inline]
fn dot2_sum_scalar(a: &[f64], b: &[f64], u: &[f64], v: &[f64]) -> (f64, f64) {
    let mut u0 = 0.0_f64;
    let mut u1 = 0.0_f64;
    let mut u2 = 0.0_f64;
    let mut u3 = 0.0_f64;
    let mut v0 = 0.0_f64;
    let mut v1 = 0.0_f64;
    let mut v2 = 0.0_f64;
    let mut v3 = 0.0_f64;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    let (uc, ur) = u.as_chunks::<4>();
    let (vc, vr) = v.as_chunks::<4>();
    for (((xa, xb), xu), xv) in ac.iter().zip(bc).zip(uc).zip(vc) {
        let s0 = xa[0] + xb[0];
        let s1 = xa[1] + xb[1];
        let s2 = xa[2] + xb[2];
        let s3 = xa[3] + xb[3];
        u0 += s0 * xu[0];
        u1 += s1 * xu[1];
        u2 += s2 * xu[2];
        u3 += s3 * xu[3];
        v0 += s0 * xv[0];
        v1 += s1 * xv[1];
        v2 += s2 * xv[2];
        v3 += s3 * xv[3];
    }
    let mut ut = 0.0_f64;
    let mut vt = 0.0_f64;
    for (((&ai, &bi), &ui), &vi) in ar.iter().zip(br).zip(ur).zip(vr) {
        let s = ai + bi;
        ut += s * ui;
        vt += s * vi;
    }
    (((u0 + u1) + (u2 + u3)) + ut, ((v0 + v1) + (v2 + v3)) + vt)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot2_sum_avx2(
    a: *const f64,
    b: *const f64,
    u: *const f64,
    v: *const f64,
    n: usize,
) -> (f64, f64) {
    let mut i = 0_usize;
    let mut au0 = _mm256_setzero_pd();
    let mut av0 = _mm256_setzero_pd();
    if n >= 8 {
        let mut au1 = _mm256_setzero_pd();
        let mut av1 = _mm256_setzero_pd();
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let s0 = _mm256_add_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)));
                let s1 =
                    _mm256_add_pd(_mm256_loadu_pd(a.add(i + 4)), _mm256_loadu_pd(b.add(i + 4)));
                au0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(u.add(i)), au0);
                au1 = _mm256_fmadd_pd(s1, _mm256_loadu_pd(u.add(i + 4)), au1);
                av0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(v.add(i)), av0);
                av1 = _mm256_fmadd_pd(s1, _mm256_loadu_pd(v.add(i + 4)), av1);
            }
            i += 8;
        }
        au0 = _mm256_add_pd(au0, au1);
        av0 = _mm256_add_pd(av0, av1);
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let s0 = _mm256_add_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)));
            au0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(u.add(i)), au0);
            av0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(v.add(i)), av0);
        }
        i += 4;
    }
    let mut su = hsum256_pd(au0);
    let mut sv = hsum256_pd(av0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let s = *a.add(i) + *b.add(i);
            su += s * *u.add(i);
            sv += s * *v.add(i);
        }
        i += 1;
    }
    (su, sv)
}

/// Elementwise in-place scaling `dst[i] *= scale[i]` with AVX2 acceleration.
#[inline]
pub fn mul_in_place(dst: &mut [f64], scale: &[f64]) {
    let n = dst.len();
    assert_eq!(scale.len(), n);
    #[cfg(target_arch = "x86_64")]
    if n >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; `dst` and `scale` have length `n`.
        unsafe {
            mul_in_place_avx2(dst.as_mut_ptr(), scale.as_ptr(), n);
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(scale) {
        *d *= s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mul_in_place_avx2(dst: *mut f64, scale: *const f64, n: usize) {
    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let d0 = _mm256_mul_pd(_mm256_loadu_pd(dst.add(i)), _mm256_loadu_pd(scale.add(i)));
            let d1 = _mm256_mul_pd(
                _mm256_loadu_pd(dst.add(i + 4)),
                _mm256_loadu_pd(scale.add(i + 4)),
            );
            _mm256_storeu_pd(dst.add(i), d0);
            _mm256_storeu_pd(dst.add(i + 4), d1);
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let d0 = _mm256_mul_pd(_mm256_loadu_pd(dst.add(i)), _mm256_loadu_pd(scale.add(i)));
            _mm256_storeu_pd(dst.add(i), d0);
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *dst.add(i) *= *scale.add(i);
        }
        i += 1;
    }
}

/// Fused 3-way dot product `(<basis, v0>, <basis, v1>, <basis, v2>)` reading `basis` once.
#[inline]
#[must_use]
pub fn dot3(basis: &[f64], v0: &[f64], v1: &[f64], v2: &[f64]) -> (f64, f64, f64) {
    let n = basis.len();
    assert_eq!(v0.len(), n);
    assert_eq!(v1.len(), n);
    assert_eq!(v2.len(), n);
    if n < 4 {
        let mut a = 0.0_f64;
        let mut b = 0.0_f64;
        let mut c = 0.0_f64;
        for i in 0..n {
            let u = basis[i];
            a += u * v0[i];
            b += u * v1[i];
            c += u * v2[i];
        }
        return (a, b, c);
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all four slices have length `n`.
        return unsafe { dot3_avx2(basis.as_ptr(), v0.as_ptr(), v1.as_ptr(), v2.as_ptr(), n) };
    }
    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    let mut a3 = 0.0_f64;
    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut b3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;
    let (uc, ur) = basis.as_chunks::<4>();
    let (v0c, v0r) = v0.as_chunks::<4>();
    let (v1c, v1r) = v1.as_chunks::<4>();
    let (v2c, v2r) = v2.as_chunks::<4>();
    for (((xu, xa), xb), xc) in uc.iter().zip(v0c).zip(v1c).zip(v2c) {
        a0 += xu[0] * xa[0];
        a1 += xu[1] * xa[1];
        a2 += xu[2] * xa[2];
        a3 += xu[3] * xa[3];
        b0 += xu[0] * xb[0];
        b1 += xu[1] * xb[1];
        b2 += xu[2] * xb[2];
        b3 += xu[3] * xb[3];
        c0 += xu[0] * xc[0];
        c1 += xu[1] * xc[1];
        c2 += xu[2] * xc[2];
        c3 += xu[3] * xc[3];
    }
    let mut at = 0.0_f64;
    let mut bt = 0.0_f64;
    let mut ct = 0.0_f64;
    for (((&ui, &ai), &bi), &ci) in ur.iter().zip(v0r).zip(v1r).zip(v2r) {
        at += ui * ai;
        bt += ui * bi;
        ct += ui * ci;
    }
    (
        ((a0 + a1) + (a2 + a3)) + at,
        ((b0 + b1) + (b2 + b3)) + bt,
        ((c0 + c1) + (c2 + c3)) + ct,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot3_avx2(
    u: *const f64,
    v0: *const f64,
    v1: *const f64,
    v2: *const f64,
    n: usize,
) -> (f64, f64, f64) {
    let mut i = 0_usize;
    let mut a0 = _mm256_setzero_pd();
    let mut b0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    if n >= 8 {
        let mut a1 = _mm256_setzero_pd();
        let mut b1 = _mm256_setzero_pd();
        let mut c1 = _mm256_setzero_pd();
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let u0 = _mm256_loadu_pd(u.add(i));
                let u1 = _mm256_loadu_pd(u.add(i + 4));
                a0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(v0.add(i)), a0);
                a1 = _mm256_fmadd_pd(u1, _mm256_loadu_pd(v0.add(i + 4)), a1);
                b0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(v1.add(i)), b0);
                b1 = _mm256_fmadd_pd(u1, _mm256_loadu_pd(v1.add(i + 4)), b1);
                c0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(v2.add(i)), c0);
                c1 = _mm256_fmadd_pd(u1, _mm256_loadu_pd(v2.add(i + 4)), c1);
            }
            i += 8;
        }
        a0 = _mm256_add_pd(a0, a1);
        b0 = _mm256_add_pd(b0, b1);
        c0 = _mm256_add_pd(c0, c1);
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let u0 = _mm256_loadu_pd(u.add(i));
            a0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(v0.add(i)), a0);
            b0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(v1.add(i)), b0);
            c0 = _mm256_fmadd_pd(u0, _mm256_loadu_pd(v2.add(i)), c0);
        }
        i += 4;
    }
    let mut sa = hsum256_pd(a0);
    let mut sb = hsum256_pd(b0);
    let mut sc = hsum256_pd(c0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let ui = *u.add(i);
            sa += ui * *v0.add(i);
            sb += ui * *v1.add(i);
            sc += ui * *v2.add(i);
        }
        i += 1;
    }
    (sa, sb, sc)
}

/// `dst[i] += coeff * src[i]`.
#[inline]
pub fn axpy(dst: &mut [f64], coeff: f64, src: &[f64]) {
    let n = dst.len();
    assert_eq!(src.len(), n);
    if n < 4 {
        for i in 0..n {
            dst[i] += coeff * src[i];
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; `dst` and `src` have length `n` and do not alias.
        unsafe { axpy_avx2(dst.as_mut_ptr(), coeff, src.as_ptr(), n) };
        return;
    }
    for i in 0..n {
        dst[i] += coeff * src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_avx2(dst: *mut f64, coeff: f64, src: *const f64, n: usize) {
    let vc = _mm256_set1_pd(coeff);
    let mut i = 0_usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let d0 = _mm256_loadu_pd(dst.add(i));
            let d1 = _mm256_loadu_pd(dst.add(i + 4));
            let d2 = _mm256_loadu_pd(dst.add(i + 8));
            let d3 = _mm256_loadu_pd(dst.add(i + 12));
            _mm256_storeu_pd(
                dst.add(i),
                _mm256_fmadd_pd(vc, _mm256_loadu_pd(src.add(i)), d0),
            );
            _mm256_storeu_pd(
                dst.add(i + 4),
                _mm256_fmadd_pd(vc, _mm256_loadu_pd(src.add(i + 4)), d1),
            );
            _mm256_storeu_pd(
                dst.add(i + 8),
                _mm256_fmadd_pd(vc, _mm256_loadu_pd(src.add(i + 8)), d2),
            );
            _mm256_storeu_pd(
                dst.add(i + 12),
                _mm256_fmadd_pd(vc, _mm256_loadu_pd(src.add(i + 12)), d3),
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let d0 = _mm256_loadu_pd(dst.add(i));
            _mm256_storeu_pd(
                dst.add(i),
                _mm256_fmadd_pd(vc, _mm256_loadu_pd(src.add(i)), d0),
            );
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *dst.add(i) += coeff * *src.add(i);
        }
        i += 1;
    }
}

/// Fused 4-source AXPY: `dst[i] += c0*s0[i] + c1*s1[i] + c2*s2[i] + c3*s3[i]`.
/// Reads and writes `dst` once per 4 source vectors instead of 4 times.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn axpy4(
    dst: &mut [f64],
    c0: f64,
    s0: &[f64],
    c1: f64,
    s1: &[f64],
    c2: f64,
    s2: &[f64],
    c3: f64,
    s3: &[f64],
) {
    let n = dst.len();
    assert_eq!(s0.len(), n);
    assert_eq!(s1.len(), n);
    assert_eq!(s2.len(), n);
    assert_eq!(s3.len(), n);
    #[cfg(target_arch = "x86_64")]
    if n >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all slices have length `n`.
        unsafe {
            axpy4_avx2(
                dst.as_mut_ptr(),
                c0,
                s0.as_ptr(),
                c1,
                s1.as_ptr(),
                c2,
                s2.as_ptr(),
                c3,
                s3.as_ptr(),
                n,
            );
        }
        return;
    }
    for i in 0..n {
        dst[i] += c0 * s0[i] + c1 * s1[i] + c2 * s2[i] + c3 * s3[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy4_avx2(
    dst: *mut f64,
    c0: f64,
    s0: *const f64,
    c1: f64,
    s1: *const f64,
    c2: f64,
    s2: *const f64,
    c3: f64,
    s3: *const f64,
    n: usize,
) {
    let vc0 = _mm256_set1_pd(c0);
    let vc1 = _mm256_set1_pd(c1);
    let vc2 = _mm256_set1_pd(c2);
    let vc3 = _mm256_set1_pd(c3);
    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let mut d0 = _mm256_loadu_pd(dst.add(i));
            let mut d1 = _mm256_loadu_pd(dst.add(i + 4));
            d0 = _mm256_fmadd_pd(vc0, _mm256_loadu_pd(s0.add(i)), d0);
            d1 = _mm256_fmadd_pd(vc0, _mm256_loadu_pd(s0.add(i + 4)), d1);
            d0 = _mm256_fmadd_pd(vc1, _mm256_loadu_pd(s1.add(i)), d0);
            d1 = _mm256_fmadd_pd(vc1, _mm256_loadu_pd(s1.add(i + 4)), d1);
            d0 = _mm256_fmadd_pd(vc2, _mm256_loadu_pd(s2.add(i)), d0);
            d1 = _mm256_fmadd_pd(vc2, _mm256_loadu_pd(s2.add(i + 4)), d1);
            d0 = _mm256_fmadd_pd(vc3, _mm256_loadu_pd(s3.add(i)), d0);
            d1 = _mm256_fmadd_pd(vc3, _mm256_loadu_pd(s3.add(i + 4)), d1);
            _mm256_storeu_pd(dst.add(i), d0);
            _mm256_storeu_pd(dst.add(i + 4), d1);
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let mut d0 = _mm256_loadu_pd(dst.add(i));
            d0 = _mm256_fmadd_pd(vc0, _mm256_loadu_pd(s0.add(i)), d0);
            d0 = _mm256_fmadd_pd(vc1, _mm256_loadu_pd(s1.add(i)), d0);
            d0 = _mm256_fmadd_pd(vc2, _mm256_loadu_pd(s2.add(i)), d0);
            d0 = _mm256_fmadd_pd(vc3, _mm256_loadu_pd(s3.add(i)), d0);
            _mm256_storeu_pd(dst.add(i), d0);
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *dst.add(i) += c0 * *s0.add(i) + c1 * *s1.add(i) + c2 * *s2.add(i) + c3 * *s3.add(i);
        }
        i += 1;
    }
}

/// Weighted squared norm `sum_i diag[i] * p[i]^2`.
#[inline]
#[must_use]
pub fn weighted_norm_sq(diag: &[f64], p: &[f64]) -> f64 {
    let n = diag.len().min(p.len());
    let diag = &diag[..n];
    let p = &p[..n];
    if n < 4 {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += p[i] * (diag[i] * p[i]);
        }
        return s;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; both slices have length `n`.
        return unsafe { weighted_norm_sq_avx2(diag.as_ptr(), p.as_ptr(), n) };
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (dc, dr) = diag.as_chunks::<4>();
    let (pc, pr) = p.as_chunks::<4>();
    for (xd, xp) in dc.iter().zip(pc) {
        s0 += xp[0] * (xd[0] * xp[0]);
        s1 += xp[1] * (xd[1] * xp[1]);
        s2 += xp[2] * (xd[2] * xp[2]);
        s3 += xp[3] * (xd[3] * xp[3]);
    }
    let mut tail = 0.0_f64;
    for (&di, &pi) in dr.iter().zip(pr) {
        tail += pi * (di * pi);
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn weighted_norm_sq_avx2(diag: *const f64, p: *const f64, n: usize) -> f64 {
    let mut i = 0_usize;
    let mut acc0 = _mm256_setzero_pd();
    if n >= 16 {
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let p0 = _mm256_loadu_pd(p.add(i));
                let p1 = _mm256_loadu_pd(p.add(i + 4));
                let p2 = _mm256_loadu_pd(p.add(i + 8));
                let p3 = _mm256_loadu_pd(p.add(i + 12));
                let v0 = _mm256_mul_pd(_mm256_loadu_pd(diag.add(i)), p0);
                let v1 = _mm256_mul_pd(_mm256_loadu_pd(diag.add(i + 4)), p1);
                let v2 = _mm256_mul_pd(_mm256_loadu_pd(diag.add(i + 8)), p2);
                let v3 = _mm256_mul_pd(_mm256_loadu_pd(diag.add(i + 12)), p3);
                acc0 = _mm256_fmadd_pd(p0, v0, acc0);
                acc1 = _mm256_fmadd_pd(p1, v1, acc1);
                acc2 = _mm256_fmadd_pd(p2, v2, acc2);
                acc3 = _mm256_fmadd_pd(p3, v3, acc3);
            }
            i += 16;
        }
        acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let p0 = _mm256_loadu_pd(p.add(i));
            let v0 = _mm256_mul_pd(_mm256_loadu_pd(diag.add(i)), p0);
            acc0 = _mm256_fmadd_pd(p0, v0, acc0);
        }
        i += 4;
    }
    let mut sum = hsum256_pd(acc0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let pi = *p.add(i);
            sum += pi * (*diag.add(i) * pi);
        }
        i += 1;
    }
    sum
}

/// Fused diagonal U-turn dots `(sum rho[i]*diag[i]*p_minus[i], sum rho[i]*diag[i]*p_plus[i])`.
#[inline]
#[must_use]
pub fn diag_uturn_dots(rho: &[f64], p_minus: &[f64], p_plus: &[f64], diag: &[f64]) -> (f64, f64) {
    let n = rho.len();
    assert_eq!(p_minus.len(), n);
    assert_eq!(p_plus.len(), n);
    assert_eq!(diag.len(), n);
    #[cfg(target_arch = "x86_64")]
    if n >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all slices have length `n`.
        return unsafe {
            diag_uturn_dots_avx2(
                rho.as_ptr(),
                p_minus.as_ptr(),
                p_plus.as_ptr(),
                diag.as_ptr(),
                n,
            )
        };
    }
    let mut dm0 = 0.0_f64;
    let mut dm1 = 0.0_f64;
    let mut dm2 = 0.0_f64;
    let mut dm3 = 0.0_f64;
    let mut dp0 = 0.0_f64;
    let mut dp1 = 0.0_f64;
    let mut dp2 = 0.0_f64;
    let mut dp3 = 0.0_f64;
    let (rc, rr) = rho.as_chunks::<4>();
    let (pmc, pmr) = p_minus.as_chunks::<4>();
    let (ppc, ppr) = p_plus.as_chunks::<4>();
    let (dc, dr) = diag.as_chunks::<4>();
    for (((xr, xpm), xpp), xd) in rc.iter().zip(pmc).zip(ppc).zip(dc) {
        let s0 = xr[0] * xd[0];
        let s1 = xr[1] * xd[1];
        let s2 = xr[2] * xd[2];
        let s3 = xr[3] * xd[3];
        dm0 += s0 * xpm[0];
        dm1 += s1 * xpm[1];
        dm2 += s2 * xpm[2];
        dm3 += s3 * xpm[3];
        dp0 += s0 * xpp[0];
        dp1 += s1 * xpp[1];
        dp2 += s2 * xpp[2];
        dp3 += s3 * xpp[3];
    }
    let mut dmt = 0.0_f64;
    let mut dpt = 0.0_f64;
    for (((&ri, &pmi), &ppi), &di) in rr.iter().zip(pmr).zip(ppr).zip(dr) {
        let s = ri * di;
        dmt += s * pmi;
        dpt += s * ppi;
    }
    (
        ((dm0 + dm1) + (dm2 + dm3)) + dmt,
        ((dp0 + dp1) + (dp2 + dp3)) + dpt,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn diag_uturn_dots_avx2(
    rho: *const f64,
    pm: *const f64,
    pp: *const f64,
    diag: *const f64,
    n: usize,
) -> (f64, f64) {
    let mut i = 0_usize;
    let mut dm0 = _mm256_setzero_pd();
    let mut dp0 = _mm256_setzero_pd();
    if n >= 8 {
        let mut dm1 = _mm256_setzero_pd();
        let mut dp1 = _mm256_setzero_pd();
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let s0 = _mm256_mul_pd(_mm256_loadu_pd(rho.add(i)), _mm256_loadu_pd(diag.add(i)));
                let s1 = _mm256_mul_pd(
                    _mm256_loadu_pd(rho.add(i + 4)),
                    _mm256_loadu_pd(diag.add(i + 4)),
                );
                dm0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(pm.add(i)), dm0);
                dm1 = _mm256_fmadd_pd(s1, _mm256_loadu_pd(pm.add(i + 4)), dm1);
                dp0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(pp.add(i)), dp0);
                dp1 = _mm256_fmadd_pd(s1, _mm256_loadu_pd(pp.add(i + 4)), dp1);
            }
            i += 8;
        }
        dm0 = _mm256_add_pd(dm0, dm1);
        dp0 = _mm256_add_pd(dp0, dp1);
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let s0 = _mm256_mul_pd(_mm256_loadu_pd(rho.add(i)), _mm256_loadu_pd(diag.add(i)));
            dm0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(pm.add(i)), dm0);
            dp0 = _mm256_fmadd_pd(s0, _mm256_loadu_pd(pp.add(i)), dp0);
        }
        i += 4;
    }
    let mut sm = hsum256_pd(dm0);
    let mut sp = hsum256_pd(dp0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let s = *rho.add(i) * *diag.add(i);
            sm += s * *pm.add(i);
            sp += s * *pp.add(i);
        }
        i += 1;
    }
    (sm, sp)
}

/// Fused diagonal U-turn dots with summed momentum:
/// `(sum (a[i] + b[i]) * diag[i] * p_minus[i], sum (a[i] + b[i]) * diag[i] * p_plus[i])`.
///
/// Eliminates both per-state `vel` storage and intermediate `p_sum_tmp` buffers for diagonal
/// mass matrices, while remaining bit-exact under orbit reversal
/// `(a, b, p_minus, p_plus) -> (-b, -a, -p_plus, -p_minus)`.
#[inline]
#[must_use]
pub fn diag_uturn_dots_sum(
    a: &[f64],
    b: &[f64],
    p_minus: &[f64],
    p_plus: &[f64],
    diag: &[f64],
) -> (f64, f64) {
    let n = a.len();
    assert_eq!(b.len(), n);
    assert_eq!(p_minus.len(), n);
    assert_eq!(p_plus.len(), n);
    assert_eq!(diag.len(), n);
    #[cfg(target_arch = "x86_64")]
    if n >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all five slices have length `n`.
        return unsafe {
            diag_uturn_dots_sum_avx2(
                a.as_ptr(),
                b.as_ptr(),
                p_minus.as_ptr(),
                p_plus.as_ptr(),
                diag.as_ptr(),
                n,
            )
        };
    }
    let mut dm0 = 0.0_f64;
    let mut dm1 = 0.0_f64;
    let mut dm2 = 0.0_f64;
    let mut dm3 = 0.0_f64;
    let mut dp0 = 0.0_f64;
    let mut dp1 = 0.0_f64;
    let mut dp2 = 0.0_f64;
    let mut dp3 = 0.0_f64;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    let (pmc, pmr) = p_minus.as_chunks::<4>();
    let (ppc, ppr) = p_plus.as_chunks::<4>();
    let (dc, dr) = diag.as_chunks::<4>();
    for ((((xa, xb), xpm), xpp), xd) in ac.iter().zip(bc).zip(pmc).zip(ppc).zip(dc) {
        let r0 = xa[0] + xb[0];
        let r1 = xa[1] + xb[1];
        let r2 = xa[2] + xb[2];
        let r3 = xa[3] + xb[3];
        dm0 += r0 * (xd[0] * xpm[0]);
        dm1 += r1 * (xd[1] * xpm[1]);
        dm2 += r2 * (xd[2] * xpm[2]);
        dm3 += r3 * (xd[3] * xpm[3]);
        dp0 += r0 * (xd[0] * xpp[0]);
        dp1 += r1 * (xd[1] * xpp[1]);
        dp2 += r2 * (xd[2] * xpp[2]);
        dp3 += r3 * (xd[3] * xpp[3]);
    }
    let mut dmt = 0.0_f64;
    let mut dpt = 0.0_f64;
    for ((((&ai, &bi), &pmi), &ppi), &di) in ar.iter().zip(br).zip(pmr).zip(ppr).zip(dr) {
        let r = ai + bi;
        dmt += r * (di * pmi);
        dpt += r * (di * ppi);
    }
    (
        ((dm0 + dm1) + (dm2 + dm3)) + dmt,
        ((dp0 + dp1) + (dp2 + dp3)) + dpt,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn diag_uturn_dots_sum_avx2(
    a: *const f64,
    b: *const f64,
    pm: *const f64,
    pp: *const f64,
    diag: *const f64,
    n: usize,
) -> (f64, f64) {
    let mut i = 0_usize;
    let mut dm0 = _mm256_setzero_pd();
    let mut dp0 = _mm256_setzero_pd();
    if n >= 8 {
        let mut dm1 = _mm256_setzero_pd();
        let mut dp1 = _mm256_setzero_pd();
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let r0 = _mm256_add_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)));
                let r1 =
                    _mm256_add_pd(_mm256_loadu_pd(a.add(i + 4)), _mm256_loadu_pd(b.add(i + 4)));
                let d0 = _mm256_loadu_pd(diag.add(i));
                let d1 = _mm256_loadu_pd(diag.add(i + 4));
                let vm0 = _mm256_mul_pd(d0, _mm256_loadu_pd(pm.add(i)));
                let vm1 = _mm256_mul_pd(d1, _mm256_loadu_pd(pm.add(i + 4)));
                let vp0 = _mm256_mul_pd(d0, _mm256_loadu_pd(pp.add(i)));
                let vp1 = _mm256_mul_pd(d1, _mm256_loadu_pd(pp.add(i + 4)));
                dm0 = _mm256_fmadd_pd(r0, vm0, dm0);
                dm1 = _mm256_fmadd_pd(r1, vm1, dm1);
                dp0 = _mm256_fmadd_pd(r0, vp0, dp0);
                dp1 = _mm256_fmadd_pd(r1, vp1, dp1);
            }
            i += 8;
        }
        dm0 = _mm256_add_pd(dm0, dm1);
        dp0 = _mm256_add_pd(dp0, dp1);
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let r0 = _mm256_add_pd(_mm256_loadu_pd(a.add(i)), _mm256_loadu_pd(b.add(i)));
            let d0 = _mm256_loadu_pd(diag.add(i));
            let vm0 = _mm256_mul_pd(d0, _mm256_loadu_pd(pm.add(i)));
            let vp0 = _mm256_mul_pd(d0, _mm256_loadu_pd(pp.add(i)));
            dm0 = _mm256_fmadd_pd(r0, vm0, dm0);
            dp0 = _mm256_fmadd_pd(r0, vp0, dp0);
        }
        i += 4;
    }
    let mut sm = hsum256_pd(dm0);
    let mut sp = hsum256_pd(dp0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let r = *a.add(i) + *b.add(i);
            let di = *diag.add(i);
            sm += r * (di * *pm.add(i));
            sp += r * (di * *pp.add(i));
        }
        i += 1;
    }
    (sm, sp)
}

// ============================================================================
// Fused Matrix-Vector & Triangular Kernels (4-row unrolled AVX2 + FMA)
// ============================================================================

/// Row-major dense matrix-vector multiply `y[0..rows] = A[0..rows*cols] * x[0..cols]`.
///
/// Uses 4-row-unrolled AVX2+FMA so each load of `x` is reused across 4 rows of `A`,
/// saturating Zen 3's dual FMA pipes.
#[inline]
pub fn gemv_row_major(a: &[f64], rows: usize, cols: usize, x: &[f64], y: &mut [f64]) {
    let required = rows
        .checked_mul(cols)
        .expect("gemv_row_major: rows * cols overflowed usize");
    assert!(a.len() >= required);
    assert!(x.len() >= cols);
    assert!(y.len() >= rows);
    #[cfg(target_arch = "x86_64")]
    if cols >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe { gemv_row_major_avx2(a.as_ptr(), rows, cols, x.as_ptr(), y.as_mut_ptr()) };
        return;
    }
    for r in 0..rows {
        y[r] = dot_scalar(&a[r * cols..(r + 1) * cols], &x[..cols]);
    }
}

/// Accumulating row-major GEMV: `y[0..rows] += A[0..rows*cols] * x[0..cols]`, where `A` has
/// row stride `stride >= cols`.
#[inline]
pub fn gemv_row_major_accum_strided(
    a: &[f64],
    rows: usize,
    cols: usize,
    stride: usize,
    x: &[f64],
    y: &mut [f64],
) {
    assert!(stride >= cols);
    let required = strided_required_len(rows, cols, stride);
    assert!(a.len() >= required);
    assert!(x.len() >= cols);
    assert!(y.len() >= rows);
    #[cfg(target_arch = "x86_64")]
    if cols >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe {
            gemv_row_major_accum_strided_avx2(
                a.as_ptr(),
                rows,
                cols,
                stride,
                x.as_ptr(),
                y.as_mut_ptr(),
            );
        }
        return;
    }
    for r in 0..rows {
        y[r] += dot_scalar(&a[r * stride..r * stride + cols], &x[..cols]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_row_major_avx2(a: *const f64, rows: usize, cols: usize, x: *const f64, y: *mut f64) {
    let mut r = 0_usize;
    while r + 4 <= rows {
        // SAFETY: `r + 4 <= rows`, all row pointers lie inside `a[0..rows*cols]`.
        unsafe {
            let r0 = a.add(r * cols);
            let r1 = a.add((r + 1) * cols);
            let r2 = a.add((r + 2) * cols);
            let r3 = a.add((r + 3) * cols);

            let mut a00 = _mm256_setzero_pd();
            let mut a10 = _mm256_setzero_pd();
            let mut a20 = _mm256_setzero_pd();
            let mut a30 = _mm256_setzero_pd();
            let mut c = 0_usize;
            if cols >= 8 {
                let mut a01 = _mm256_setzero_pd();
                let mut a11 = _mm256_setzero_pd();
                let mut a21 = _mm256_setzero_pd();
                let mut a31 = _mm256_setzero_pd();
                while c + 8 <= cols {
                    let x0 = _mm256_loadu_pd(x.add(c));
                    let x1 = _mm256_loadu_pd(x.add(c + 4));
                    a00 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c)), x0, a00);
                    a01 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c + 4)), x1, a01);
                    a10 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c)), x0, a10);
                    a11 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c + 4)), x1, a11);
                    a20 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c)), x0, a20);
                    a21 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c + 4)), x1, a21);
                    a30 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c)), x0, a30);
                    a31 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c + 4)), x1, a31);
                    c += 8;
                }
                a00 = _mm256_add_pd(a00, a01);
                a10 = _mm256_add_pd(a10, a11);
                a20 = _mm256_add_pd(a20, a21);
                a30 = _mm256_add_pd(a30, a31);
            }
            while c + 4 <= cols {
                let x0 = _mm256_loadu_pd(x.add(c));
                a00 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c)), x0, a00);
                a10 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c)), x0, a10);
                a20 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c)), x0, a20);
                a30 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c)), x0, a30);
                c += 4;
            }
            let mut s0 = hsum256_pd(a00);
            let mut s1 = hsum256_pd(a10);
            let mut s2 = hsum256_pd(a20);
            let mut s3 = hsum256_pd(a30);
            while c < cols {
                let xc = *x.add(c);
                s0 += *r0.add(c) * xc;
                s1 += *r1.add(c) * xc;
                s2 += *r2.add(c) * xc;
                s3 += *r3.add(c) * xc;
                c += 1;
            }
            *y.add(r) = s0;
            *y.add(r + 1) = s1;
            *y.add(r + 2) = s2;
            *y.add(r + 3) = s3;
        }
        r += 4;
    }
    while r < rows {
        // SAFETY: `r < rows`.
        unsafe {
            *y.add(r) = dot_avx2(a.add(r * cols), x, cols);
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_row_major_accum_strided_avx2(
    a: *const f64,
    rows: usize,
    cols: usize,
    stride: usize,
    x: *const f64,
    y: *mut f64,
) {
    let mut r = 0_usize;
    while r + 4 <= rows {
        // SAFETY: `r + 4 <= rows`, all row slices `0..cols` lie in bounds.
        unsafe {
            let r0 = a.add(r * stride);
            let r1 = a.add((r + 1) * stride);
            let r2 = a.add((r + 2) * stride);
            let r3 = a.add((r + 3) * stride);

            let mut a00 = _mm256_setzero_pd();
            let mut a10 = _mm256_setzero_pd();
            let mut a20 = _mm256_setzero_pd();
            let mut a30 = _mm256_setzero_pd();
            let mut c = 0_usize;
            if cols >= 8 {
                let mut a01 = _mm256_setzero_pd();
                let mut a11 = _mm256_setzero_pd();
                let mut a21 = _mm256_setzero_pd();
                let mut a31 = _mm256_setzero_pd();
                while c + 8 <= cols {
                    let x0 = _mm256_loadu_pd(x.add(c));
                    let x1 = _mm256_loadu_pd(x.add(c + 4));
                    a00 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c)), x0, a00);
                    a01 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c + 4)), x1, a01);
                    a10 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c)), x0, a10);
                    a11 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c + 4)), x1, a11);
                    a20 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c)), x0, a20);
                    a21 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c + 4)), x1, a21);
                    a30 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c)), x0, a30);
                    a31 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c + 4)), x1, a31);
                    c += 8;
                }
                a00 = _mm256_add_pd(a00, a01);
                a10 = _mm256_add_pd(a10, a11);
                a20 = _mm256_add_pd(a20, a21);
                a30 = _mm256_add_pd(a30, a31);
            }
            while c + 4 <= cols {
                let x0 = _mm256_loadu_pd(x.add(c));
                a00 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c)), x0, a00);
                a10 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c)), x0, a10);
                a20 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c)), x0, a20);
                a30 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c)), x0, a30);
                c += 4;
            }
            let mut s0 = hsum256_pd(a00);
            let mut s1 = hsum256_pd(a10);
            let mut s2 = hsum256_pd(a20);
            let mut s3 = hsum256_pd(a30);
            while c < cols {
                let xc = *x.add(c);
                s0 += *r0.add(c) * xc;
                s1 += *r1.add(c) * xc;
                s2 += *r2.add(c) * xc;
                s3 += *r3.add(c) * xc;
                c += 1;
            }
            *y.add(r) += s0;
            *y.add(r + 1) += s1;
            *y.add(r + 2) += s2;
            *y.add(r + 3) += s3;
        }
        r += 4;
    }
    while r < rows {
        // SAFETY: `r < rows`.
        unsafe {
            *y.add(r) += dot_avx2(a.add(r * stride), x, cols);
        }
        r += 1;
    }
}

#[inline]
fn strided_required_len(rows: usize, cols: usize, stride: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    (rows - 1)
        .checked_mul(stride)
        .and_then(|off| off.checked_add(cols))
        .expect("strided GEMV: (rows - 1) * stride + cols overflowed usize")
}

#[inline]
fn upper_tri_required_len(p: usize) -> usize {
    p.checked_mul(p)
        .expect("square matrix kernel: n * n overflowed usize")
}

/// Accumulating transposed row-major GEMV: `y[0..cols] += sum_{r=0..rows} coeff[r] * A[r, 0..cols]`
/// where row `r` starts at `a[r * stride]`.
///
/// On `x86_64` with AVX2 + FMA, executes the entire 4-row-batched accumulation inside a single
/// `#[target_feature(enable = "avx2,fma")]` region (eliminating per-4-row dispatch and `vzeroupper`
/// crossings).
///
/// # Panics
/// Panics if `stride < cols`, `(rows - 1) * stride + cols` overflows `usize`, or any slice is too
/// short for the requested dimensions.
#[inline]
pub fn gemv_t_accum_strided(
    a: &[f64],
    rows: usize,
    cols: usize,
    stride: usize,
    coeff: &[f64],
    y: &mut [f64],
) {
    assert!(stride >= cols);
    let required = strided_required_len(rows, cols, stride);
    assert!(a.len() >= required);
    assert!(coeff.len() >= rows);
    assert!(y.len() >= cols);
    let y = &mut y[..cols];
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if cols >= 4 && rows > 0 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe {
            gemv_t_accum_strided_avx2(
                a.as_ptr(),
                rows,
                cols,
                stride,
                coeff.as_ptr(),
                y.as_mut_ptr(),
            );
        }
        return;
    }
    let mut r = 0_usize;
    while r + 4 <= rows {
        let s0 = &a[r * stride..r * stride + cols];
        let s1 = &a[(r + 1) * stride..(r + 1) * stride + cols];
        let s2 = &a[(r + 2) * stride..(r + 2) * stride + cols];
        let s3 = &a[(r + 3) * stride..(r + 3) * stride + cols];
        axpy4(
            y,
            coeff[r],
            s0,
            coeff[r + 1],
            s1,
            coeff[r + 2],
            s2,
            coeff[r + 3],
            s3,
        );
        r += 4;
    }
    while r < rows {
        axpy(y, coeff[r], &a[r * stride..r * stride + cols]);
        r += 1;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_t_accum_strided_avx2(
    a: *const f64,
    rows: usize,
    cols: usize,
    stride: usize,
    coeff: *const f64,
    y: *mut f64,
) {
    let mut r = 0_usize;
    while r + 4 <= rows {
        // SAFETY: `r + 4 <= rows`; all 4 row slices `0..cols` and `coeff[r..r+4]` are in bounds.
        unsafe {
            axpy4_avx2(
                y,
                *coeff.add(r),
                a.add(r * stride),
                *coeff.add(r + 1),
                a.add((r + 1) * stride),
                *coeff.add(r + 2),
                a.add((r + 2) * stride),
                *coeff.add(r + 3),
                a.add((r + 3) * stride),
                cols,
            );
        }
        r += 4;
    }
    while r < rows {
        // SAFETY: `r < rows`; row slice `0..cols` and `coeff[r]` are in bounds.
        unsafe {
            axpy_avx2(y, *coeff.add(r), a.add(r * stride), cols);
        }
        r += 1;
    }
}

/// Fused upper-triangular residual sum of squares and optional gradient backprop:
/// computes `rss = sum_{i=0..p} (q[i] + sum_{j=i..p} R[i*p + j] * z[j])^2`; when `GRAD == true`,
/// accumulates `back[j] += sum_{i<=j} (-prec * res[i]) * R[i*p + j]` into `back[0..p]`.
///
/// Executes inside a single 4-row-unrolled AVX2 + FMA region on `x86_64`, reusing `z` loads across
/// 4 rows of `R` and fusing the `-prec * res` backprop via 4-way `axpy4_avx2`.
///
/// # Panics
/// Panics if `q.len() * q.len()` overflows `usize`, or if `r`, `z`, or (when `GRAD`) `back` are
/// too short.
#[inline]
#[must_use]
pub fn upper_tri_residual_rss_grad<const GRAD: bool>(
    r: &[f64],
    q: &[f64],
    z: &[f64],
    prec: f64,
    back: &mut [f64],
) -> f64 {
    let p = q.len();
    let required_r = upper_tri_required_len(p);
    assert!(r.len() >= required_r);
    assert!(z.len() >= p);
    if GRAD {
        assert!(back.len() >= p);
    }
    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    if p >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        return unsafe {
            upper_tri_residual_rss_grad_avx2::<GRAD>(
                r.as_ptr(),
                q.as_ptr(),
                z.as_ptr(),
                p,
                prec,
                back.as_mut_ptr(),
            )
        };
    }
    let mut rss = 0.0_f64;
    for (i, &qi) in q.iter().enumerate() {
        let row = &r[i * p + i..(i + 1) * p];
        let res = qi + dot_scalar(row, &z[i..p]);
        rss += res * res;
        if GRAD {
            let c = -prec * res;
            for (dst, &rv) in back[i..p].iter_mut().zip(row) {
                *dst += c * rv;
            }
        }
    }
    rss
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines)]
unsafe fn upper_tri_residual_rss_grad_avx2<const GRAD: bool>(
    r: *const f64,
    q: *const f64,
    z: *const f64,
    p: usize,
    prec: f64,
    back: *mut f64,
) -> f64 {
    let mut total = 0.0_f64;
    let mut i = 0_usize;
    while i + 4 <= p {
        // SAFETY: `i + 4 <= p`; all row accesses stay inside `r[0..p*p]`, `q[0..p]`, `z[0..p]`,
        // and (when `GRAD`) `back[0..p]`.
        unsafe {
            let r0 = r.add(i * p);
            let r1 = r.add((i + 1) * p);
            let r2 = r.add((i + 2) * p);
            let r3 = r.add((i + 3) * p);

            let zi0 = *z.add(i);
            let zi1 = *z.add(i + 1);
            let zi2 = *z.add(i + 2);
            let zi3 = *z.add(i + 3);

            let r00 = *r0.add(i);
            let r01 = *r0.add(i + 1);
            let r02 = *r0.add(i + 2);
            let r03 = *r0.add(i + 3);
            let r11 = *r1.add(i + 1);
            let r12 = *r1.add(i + 2);
            let r13 = *r1.add(i + 3);
            let r22 = *r2.add(i + 2);
            let r23 = *r2.add(i + 3);
            let r33 = *r3.add(i + 3);

            // Accumulate the full row dot product `R[i, i..p] · z[i..p]` BEFORE adding `q[i]`
            // so large cancelling terms in `R * z` cannot wipe out a small `q[i]` (matching the
            // portable scalar loop and `DenseRows::accumulate_hvp` reduction order).
            let mut d0 = r00 * zi0 + r01 * zi1 + r02 * zi2 + r03 * zi3;
            let mut d1 = r11 * zi1 + r12 * zi2 + r13 * zi3;
            let mut d2 = r22 * zi2 + r23 * zi3;
            let mut d3 = r33 * zi3;

            let mut j = i + 4;
            let mut a0 = _mm256_setzero_pd();
            let mut a1 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            let mut a3 = _mm256_setzero_pd();
            if j + 8 <= p {
                let mut b0 = _mm256_setzero_pd();
                let mut b1 = _mm256_setzero_pd();
                let mut b2 = _mm256_setzero_pd();
                let mut b3 = _mm256_setzero_pd();
                while j + 8 <= p {
                    let z0 = _mm256_loadu_pd(z.add(j));
                    let z1 = _mm256_loadu_pd(z.add(j + 4));
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), z0, a0);
                    b0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j + 4)), z1, b0);
                    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), z0, a1);
                    b1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j + 4)), z1, b1);
                    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), z0, a2);
                    b2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j + 4)), z1, b2);
                    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), z0, a3);
                    b3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j + 4)), z1, b3);
                    j += 8;
                }
                a0 = _mm256_add_pd(a0, b0);
                a1 = _mm256_add_pd(a1, b1);
                a2 = _mm256_add_pd(a2, b2);
                a3 = _mm256_add_pd(a3, b3);
            }
            while j + 4 <= p {
                let z0 = _mm256_loadu_pd(z.add(j));
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), z0, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), z0, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), z0, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), z0, a3);
                j += 4;
            }
            d0 += hsum256_pd(a0);
            d1 += hsum256_pd(a1);
            d2 += hsum256_pd(a2);
            d3 += hsum256_pd(a3);
            while j < p {
                let zj = *z.add(j);
                d0 += *r0.add(j) * zj;
                d1 += *r1.add(j) * zj;
                d2 += *r2.add(j) * zj;
                d3 += *r3.add(j) * zj;
                j += 1;
            }
            let s0 = *q.add(i) + d0;
            let s1 = *q.add(i + 1) + d1;
            let s2 = *q.add(i + 2) + d2;
            let s3 = *q.add(i + 3) + d3;
            total += (s0 * s0 + s1 * s1) + (s2 * s2 + s3 * s3);

            if GRAD {
                let c0 = -prec * s0;
                let c1 = -prec * s1;
                let c2 = -prec * s2;
                let c3 = -prec * s3;
                *back.add(i) += c0 * r00;
                *back.add(i + 1) += c0 * r01 + c1 * r11;
                *back.add(i + 2) += c0 * r02 + c1 * r12 + c2 * r22;
                *back.add(i + 3) += c0 * r03 + c1 * r13 + c2 * r23 + c3 * r33;
                let rem = p - (i + 4);
                if rem > 0 {
                    axpy4_avx2(
                        back.add(i + 4),
                        c0,
                        r0.add(i + 4),
                        c1,
                        r1.add(i + 4),
                        c2,
                        r2.add(i + 4),
                        c3,
                        r3.add(i + 4),
                        rem,
                    );
                }
            }
        }
        i += 4;
    }
    while i < p {
        // SAFETY: `i < p`.
        unsafe {
            let row = r.add(i * p + i);
            let len = p - i;
            let res = *q.add(i) + dot_avx2(row, z.add(i), len);
            total += res * res;
            if GRAD {
                axpy_avx2(back.add(i), -prec * res, row, len);
            }
        }
        i += 1;
    }
    total
}

/// Row-major upper-triangular matvec `y[i] = sum_{j=i..n} U[i*n + j] * x[j]`.
///
/// Uses 4-row-unrolled AVX2+FMA over the shared suffix `j >= i + 4` so `x` loads are shared
/// across 4 rows.
#[inline]
pub fn upper_tri_matvec(u: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    let required = upper_tri_required_len(n);
    assert!(u.len() >= required);
    assert!(x.len() >= n);
    assert!(y.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe { upper_tri_matvec_avx2(u.as_ptr(), n, x.as_ptr(), y.as_mut_ptr()) };
        return;
    }
    for i in 0..n {
        y[i] = dot(&u[i * n + i..i * n + n], &x[i..n]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn upper_tri_matvec_avx2(u: *const f64, n: usize, x: *const f64, y: *mut f64) {
    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`, all row accesses stay within `u[0..n*n]` and `x[0..n]`.
        unsafe {
            let r0 = u.add(i * n);
            let r1 = u.add((i + 1) * n);
            let r2 = u.add((i + 2) * n);
            let r3 = u.add((i + 3) * n);

            let xi0 = *x.add(i);
            let xi1 = *x.add(i + 1);
            let xi2 = *x.add(i + 2);
            let xi3 = *x.add(i + 3);

            // Small upper-triangular 4x4 corner
            let mut s0 = *r0.add(i) * xi0
                + *r0.add(i + 1) * xi1
                + *r0.add(i + 2) * xi2
                + *r0.add(i + 3) * xi3;
            let mut s1 = *r1.add(i + 1) * xi1 + *r1.add(i + 2) * xi2 + *r1.add(i + 3) * xi3;
            let mut s2 = *r2.add(i + 2) * xi2 + *r2.add(i + 3) * xi3;
            let mut s3 = *r3.add(i + 3) * xi3;

            let mut j = i + 4;
            let mut a0 = _mm256_setzero_pd();
            let mut a1 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            let mut a3 = _mm256_setzero_pd();
            if j + 8 <= n {
                let mut b0 = _mm256_setzero_pd();
                let mut b1 = _mm256_setzero_pd();
                let mut b2 = _mm256_setzero_pd();
                let mut b3 = _mm256_setzero_pd();
                while j + 8 <= n {
                    let x0 = _mm256_loadu_pd(x.add(j));
                    let x1 = _mm256_loadu_pd(x.add(j + 4));
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), x0, a0);
                    b0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j + 4)), x1, b0);
                    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), x0, a1);
                    b1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j + 4)), x1, b1);
                    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), x0, a2);
                    b2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j + 4)), x1, b2);
                    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), x0, a3);
                    b3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j + 4)), x1, b3);
                    j += 8;
                }
                a0 = _mm256_add_pd(a0, b0);
                a1 = _mm256_add_pd(a1, b1);
                a2 = _mm256_add_pd(a2, b2);
                a3 = _mm256_add_pd(a3, b3);
            }
            while j + 4 <= n {
                let x0 = _mm256_loadu_pd(x.add(j));
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), x0, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), x0, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), x0, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), x0, a3);
                j += 4;
            }
            s0 += hsum256_pd(a0);
            s1 += hsum256_pd(a1);
            s2 += hsum256_pd(a2);
            s3 += hsum256_pd(a3);
            while j < n {
                let xj = *x.add(j);
                s0 += *r0.add(j) * xj;
                s1 += *r1.add(j) * xj;
                s2 += *r2.add(j) * xj;
                s3 += *r3.add(j) * xj;
                j += 1;
            }
            *y.add(i) = s0;
            *y.add(i + 1) = s1;
            *y.add(i + 2) = s2;
            *y.add(i + 3) = s3;
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *y.add(i) = dot_avx2(u.add(i * n + i), x.add(i), n - i);
        }
        i += 1;
    }
}

/// Fused `||U * x||^2 = sum_{i=0..n} (sum_{j=i..n} U[i*n + j] * x[j])^2` for row-major
/// upper-triangular `U` with zero temporary buffer writes.
#[inline]
#[must_use]
pub fn upper_tri_matvec_norm_sq(u: &[f64], n: usize, x: &[f64]) -> f64 {
    let required = upper_tri_required_len(n);
    assert!(u.len() >= required);
    assert!(x.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        return unsafe { upper_tri_matvec_norm_sq_avx2(u.as_ptr(), n, x.as_ptr()) };
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let v = dot(&u[i * n + i..i * n + n], &x[i..n]);
        sum += v * v;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn upper_tri_matvec_norm_sq_avx2(u: *const f64, n: usize, x: *const f64) -> f64 {
    let mut total = 0.0_f64;
    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let r0 = u.add(i * n);
            let r1 = u.add((i + 1) * n);
            let r2 = u.add((i + 2) * n);
            let r3 = u.add((i + 3) * n);

            let xi0 = *x.add(i);
            let xi1 = *x.add(i + 1);
            let xi2 = *x.add(i + 2);
            let xi3 = *x.add(i + 3);

            let mut s0 = *r0.add(i) * xi0
                + *r0.add(i + 1) * xi1
                + *r0.add(i + 2) * xi2
                + *r0.add(i + 3) * xi3;
            let mut s1 = *r1.add(i + 1) * xi1 + *r1.add(i + 2) * xi2 + *r1.add(i + 3) * xi3;
            let mut s2 = *r2.add(i + 2) * xi2 + *r2.add(i + 3) * xi3;
            let mut s3 = *r3.add(i + 3) * xi3;

            let mut j = i + 4;
            let mut a0 = _mm256_setzero_pd();
            let mut a1 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            let mut a3 = _mm256_setzero_pd();
            if j + 8 <= n {
                let mut b0 = _mm256_setzero_pd();
                let mut b1 = _mm256_setzero_pd();
                let mut b2 = _mm256_setzero_pd();
                let mut b3 = _mm256_setzero_pd();
                while j + 8 <= n {
                    let x0 = _mm256_loadu_pd(x.add(j));
                    let x1 = _mm256_loadu_pd(x.add(j + 4));
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), x0, a0);
                    b0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j + 4)), x1, b0);
                    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), x0, a1);
                    b1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j + 4)), x1, b1);
                    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), x0, a2);
                    b2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j + 4)), x1, b2);
                    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), x0, a3);
                    b3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j + 4)), x1, b3);
                    j += 8;
                }
                a0 = _mm256_add_pd(a0, b0);
                a1 = _mm256_add_pd(a1, b1);
                a2 = _mm256_add_pd(a2, b2);
                a3 = _mm256_add_pd(a3, b3);
            }
            while j + 4 <= n {
                let x0 = _mm256_loadu_pd(x.add(j));
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), x0, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), x0, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), x0, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), x0, a3);
                j += 4;
            }
            s0 += hsum256_pd(a0);
            s1 += hsum256_pd(a1);
            s2 += hsum256_pd(a2);
            s3 += hsum256_pd(a3);
            while j < n {
                let xj = *x.add(j);
                s0 += *r0.add(j) * xj;
                s1 += *r1.add(j) * xj;
                s2 += *r2.add(j) * xj;
                s3 += *r3.add(j) * xj;
                j += 1;
            }
            total += (s0 * s0 + s1 * s1) + (s2 * s2 + s3 * s3);
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let v = dot_avx2(u.add(i * n + i), x.add(i), n - i);
            total += v * v;
        }
        i += 1;
    }
    total
}

/// Fused 3-vector upper-triangular matvec reading `U` once:
/// `y0 = U * x0`, `y1 = U * x1`, `y2 = U * x2`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn upper_tri_matvec3(
    u: &[f64],
    n: usize,
    x0: &[f64],
    x1: &[f64],
    x2: &[f64],
    y0: &mut [f64],
    y1: &mut [f64],
    y2: &mut [f64],
) {
    let required = upper_tri_required_len(n);
    assert!(u.len() >= required);
    assert!(x0.len() >= n && x1.len() >= n && x2.len() >= n);
    assert!(y0.len() >= n && y1.len() >= n && y2.len() >= n);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe {
            upper_tri_matvec3_avx2(
                u.as_ptr(),
                n,
                x0.as_ptr(),
                x1.as_ptr(),
                x2.as_ptr(),
                y0.as_mut_ptr(),
                y1.as_mut_ptr(),
                y2.as_mut_ptr(),
            );
        }
        return;
    }
    for i in 0..n {
        let row = &u[i * n + i..i * n + n];
        let (a, b, c) = dot3(row, &x0[i..n], &x1[i..n], &x2[i..n]);
        y0[i] = a;
        y1[i] = b;
        y2[i] = c;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn upper_tri_matvec3_avx2(
    u: *const f64,
    n: usize,
    x0: *const f64,
    x1: *const f64,
    x2: *const f64,
    y0: *mut f64,
    y1: *mut f64,
    y2: *mut f64,
) {
    let mut i = 0_usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n`, all row accesses stay within `u[0..n*n]` and `x*[0..n]`.
        unsafe {
            let r0 = u.add(i * n);
            let r1 = u.add((i + 1) * n);

            let u00 = *r0.add(i);
            let u01 = *r0.add(i + 1);
            let u11 = *r1.add(i + 1);

            let x0_0 = *x0.add(i);
            let x0_1 = *x0.add(i + 1);
            let x1_0 = *x1.add(i);
            let x1_1 = *x1.add(i + 1);
            let x2_0 = *x2.add(i);
            let x2_1 = *x2.add(i + 1);

            let mut s00 = u00 * x0_0 + u01 * x0_1;
            let mut s01 = u00 * x1_0 + u01 * x1_1;
            let mut s02 = u00 * x2_0 + u01 * x2_1;
            let mut s10 = u11 * x0_1;
            let mut s11 = u11 * x1_1;
            let mut s12 = u11 * x2_1;

            let mut a00 = _mm256_setzero_pd();
            let mut a01 = _mm256_setzero_pd();
            let mut a02 = _mm256_setzero_pd();
            let mut a10 = _mm256_setzero_pd();
            let mut a11 = _mm256_setzero_pd();
            let mut a12 = _mm256_setzero_pd();

            let mut j = i + 2;
            while j + 4 <= n {
                let ur0 = _mm256_loadu_pd(r0.add(j));
                let ur1 = _mm256_loadu_pd(r1.add(j));
                let vx0 = _mm256_loadu_pd(x0.add(j));
                let vx1 = _mm256_loadu_pd(x1.add(j));
                let vx2 = _mm256_loadu_pd(x2.add(j));
                a00 = _mm256_fmadd_pd(ur0, vx0, a00);
                a01 = _mm256_fmadd_pd(ur0, vx1, a01);
                a02 = _mm256_fmadd_pd(ur0, vx2, a02);
                a10 = _mm256_fmadd_pd(ur1, vx0, a10);
                a11 = _mm256_fmadd_pd(ur1, vx1, a11);
                a12 = _mm256_fmadd_pd(ur1, vx2, a12);
                j += 4;
            }
            s00 += hsum256_pd(a00);
            s01 += hsum256_pd(a01);
            s02 += hsum256_pd(a02);
            s10 += hsum256_pd(a10);
            s11 += hsum256_pd(a11);
            s12 += hsum256_pd(a12);
            while j < n {
                let ur0 = *r0.add(j);
                let ur1 = *r1.add(j);
                let vx0 = *x0.add(j);
                let vx1 = *x1.add(j);
                let vx2 = *x2.add(j);
                s00 += ur0 * vx0;
                s01 += ur0 * vx1;
                s02 += ur0 * vx2;
                s10 += ur1 * vx0;
                s11 += ur1 * vx1;
                s12 += ur1 * vx2;
                j += 1;
            }
            *y0.add(i) = s00;
            *y1.add(i) = s01;
            *y2.add(i) = s02;
            *y0.add(i + 1) = s10;
            *y1.add(i + 1) = s11;
            *y2.add(i + 1) = s12;
        }
        i += 2;
    }
    if i < n {
        // SAFETY: `i < n` and `n - i == 1`, so only the diagonal entry contributes.
        unsafe {
            let d = *u.add(i * n + i);
            *y0.add(i) = d * *x0.add(i);
            *y1.add(i) = d * *x1.add(i);
            *y2.add(i) = d * *x2.add(i);
        }
    }
}

/// Fused 2-vector upper-triangular matvec reading `U` once:
/// `y0 = U * x0`, `y1 = U * x1`.
#[inline]
pub fn upper_tri_matvec2(
    u: &[f64],
    n: usize,
    x0: &[f64],
    x1: &[f64],
    y0: &mut [f64],
    y1: &mut [f64],
) {
    let required = upper_tri_required_len(n);
    assert!(u.len() >= required);
    assert!(x0.len() >= n && x1.len() >= n);
    assert!(y0.len() >= n && y1.len() >= n);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe {
            upper_tri_matvec2_avx2(
                u.as_ptr(),
                n,
                x0.as_ptr(),
                x1.as_ptr(),
                y0.as_mut_ptr(),
                y1.as_mut_ptr(),
            );
        }
        return;
    }
    for i in 0..n {
        let row = &u[i * n + i..i * n + n];
        let (a, b) = dot2(row, &x0[i..n], &x1[i..n]);
        y0[i] = a;
        y1[i] = b;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
unsafe fn upper_tri_matvec2_avx2(
    u: *const f64,
    n: usize,
    x0: *const f64,
    x1: *const f64,
    y0: *mut f64,
    y1: *mut f64,
) {
    let mut i = 0_usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n`, all row accesses stay within `u[0..n*n]` and `x*[0..n]`.
        unsafe {
            let r0 = u.add(i * n);
            let r1 = u.add((i + 1) * n);

            let u00 = *r0.add(i);
            let u01 = *r0.add(i + 1);
            let u11 = *r1.add(i + 1);

            let x0_0 = *x0.add(i);
            let x0_1 = *x0.add(i + 1);
            let x1_0 = *x1.add(i);
            let x1_1 = *x1.add(i + 1);

            let mut s00 = u00 * x0_0 + u01 * x0_1;
            let mut s01 = u00 * x1_0 + u01 * x1_1;
            let mut s10 = u11 * x0_1;
            let mut s11 = u11 * x1_1;

            let mut a00 = _mm256_setzero_pd();
            let mut a01 = _mm256_setzero_pd();
            let mut a10 = _mm256_setzero_pd();
            let mut a11 = _mm256_setzero_pd();

            let mut j = i + 2;
            if j + 8 <= n {
                let mut b00 = _mm256_setzero_pd();
                let mut b01 = _mm256_setzero_pd();
                let mut b10 = _mm256_setzero_pd();
                let mut b11 = _mm256_setzero_pd();
                while j + 8 <= n {
                    let ur0a = _mm256_loadu_pd(r0.add(j));
                    let ur0b = _mm256_loadu_pd(r0.add(j + 4));
                    let ur1a = _mm256_loadu_pd(r1.add(j));
                    let ur1b = _mm256_loadu_pd(r1.add(j + 4));
                    let vx0a = _mm256_loadu_pd(x0.add(j));
                    let vx0b = _mm256_loadu_pd(x0.add(j + 4));
                    let vx1a = _mm256_loadu_pd(x1.add(j));
                    let vx1b = _mm256_loadu_pd(x1.add(j + 4));
                    a00 = _mm256_fmadd_pd(ur0a, vx0a, a00);
                    b00 = _mm256_fmadd_pd(ur0b, vx0b, b00);
                    a01 = _mm256_fmadd_pd(ur0a, vx1a, a01);
                    b01 = _mm256_fmadd_pd(ur0b, vx1b, b01);
                    a10 = _mm256_fmadd_pd(ur1a, vx0a, a10);
                    b10 = _mm256_fmadd_pd(ur1b, vx0b, b10);
                    a11 = _mm256_fmadd_pd(ur1a, vx1a, a11);
                    b11 = _mm256_fmadd_pd(ur1b, vx1b, b11);
                    j += 8;
                }
                a00 = _mm256_add_pd(a00, b00);
                a01 = _mm256_add_pd(a01, b01);
                a10 = _mm256_add_pd(a10, b10);
                a11 = _mm256_add_pd(a11, b11);
            }
            while j + 4 <= n {
                let ur0 = _mm256_loadu_pd(r0.add(j));
                let ur1 = _mm256_loadu_pd(r1.add(j));
                let vx0 = _mm256_loadu_pd(x0.add(j));
                let vx1 = _mm256_loadu_pd(x1.add(j));
                a00 = _mm256_fmadd_pd(ur0, vx0, a00);
                a01 = _mm256_fmadd_pd(ur0, vx1, a01);
                a10 = _mm256_fmadd_pd(ur1, vx0, a10);
                a11 = _mm256_fmadd_pd(ur1, vx1, a11);
                j += 4;
            }
            s00 += hsum256_pd(a00);
            s01 += hsum256_pd(a01);
            s10 += hsum256_pd(a10);
            s11 += hsum256_pd(a11);
            while j < n {
                let ur0 = *r0.add(j);
                let ur1 = *r1.add(j);
                let vx0 = *x0.add(j);
                let vx1 = *x1.add(j);
                s00 += ur0 * vx0;
                s01 += ur0 * vx1;
                s10 += ur1 * vx0;
                s11 += ur1 * vx1;
                j += 1;
            }
            *y0.add(i) = s00;
            *y1.add(i) = s01;
            *y0.add(i + 1) = s10;
            *y1.add(i + 1) = s11;
        }
        i += 2;
    }
    if i < n {
        // SAFETY: `i < n` and `n - i == 1`, so only the diagonal entry contributes.
        unsafe {
            let d = *u.add(i * n + i);
            *y0.add(i) = d * *x0.add(i);
            *y1.add(i) = d * *x1.add(i);
        }
    }
}

/// Row-major lower-triangular matvec `y[i] = sum_{j=0..=i} L[i*n + j] * x[j]`.
#[inline]
pub fn lower_tri_matvec(l: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    let required = upper_tri_required_len(n);
    assert!(l.len() >= required);
    assert!(x.len() >= n);
    assert!(y.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe { lower_tri_matvec_avx2(l.as_ptr(), n, x.as_ptr(), y.as_mut_ptr()) };
        return;
    }
    for i in 0..n {
        y[i] = dot(&l[i * n..=i * n + i], &x[..=i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lower_tri_matvec_avx2(l: *const f64, n: usize, x: *const f64, y: *mut f64) {
    let mut i = 0_usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let r0 = l.add(i * n);
            let r1 = l.add((i + 1) * n);
            let r2 = l.add((i + 2) * n);
            let r3 = l.add((i + 3) * n);

            let mut a0 = _mm256_setzero_pd();
            let mut a1 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            let mut a3 = _mm256_setzero_pd();
            let mut j = 0_usize;
            if i >= 8 {
                let mut b0 = _mm256_setzero_pd();
                let mut b1 = _mm256_setzero_pd();
                let mut b2 = _mm256_setzero_pd();
                let mut b3 = _mm256_setzero_pd();
                while j + 8 <= i {
                    let x0 = _mm256_loadu_pd(x.add(j));
                    let x1 = _mm256_loadu_pd(x.add(j + 4));
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), x0, a0);
                    b0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j + 4)), x1, b0);
                    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), x0, a1);
                    b1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j + 4)), x1, b1);
                    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), x0, a2);
                    b2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j + 4)), x1, b2);
                    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), x0, a3);
                    b3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j + 4)), x1, b3);
                    j += 8;
                }
                a0 = _mm256_add_pd(a0, b0);
                a1 = _mm256_add_pd(a1, b1);
                a2 = _mm256_add_pd(a2, b2);
                a3 = _mm256_add_pd(a3, b3);
            }
            while j + 4 <= i {
                let x0 = _mm256_loadu_pd(x.add(j));
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(j)), x0, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(j)), x0, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(j)), x0, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(j)), x0, a3);
                j += 4;
            }
            let mut s0 = hsum256_pd(a0);
            let mut s1 = hsum256_pd(a1);
            let mut s2 = hsum256_pd(a2);
            let mut s3 = hsum256_pd(a3);
            while j < i {
                let xj = *x.add(j);
                s0 += *r0.add(j) * xj;
                s1 += *r1.add(j) * xj;
                s2 += *r2.add(j) * xj;
                s3 += *r3.add(j) * xj;
                j += 1;
            }
            // Lower-triangular 4x4 diagonal block
            let xi0 = *x.add(i);
            let xi1 = *x.add(i + 1);
            let xi2 = *x.add(i + 2);
            let xi3 = *x.add(i + 3);
            *y.add(i) = s0 + *r0.add(i) * xi0;
            *y.add(i + 1) = s1 + *r1.add(i) * xi0 + *r1.add(i + 1) * xi1;
            *y.add(i + 2) = s2 + *r2.add(i) * xi0 + *r2.add(i + 1) * xi1 + *r2.add(i + 2) * xi2;
            *y.add(i + 3) = s3
                + *r3.add(i) * xi0
                + *r3.add(i + 1) * xi1
                + *r3.add(i + 2) * xi2
                + *r3.add(i + 3) * xi3;
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *y.add(i) = dot_avx2(l.add(i * n), x, i + 1);
        }
        i += 1;
    }
}

/// Solve lower-triangular `L x = b` in place with single-dispatch AVX2+FMA.
#[inline]
pub fn solve_lower_in_place(l: &[f64], n: usize, b: &mut [f64]) {
    let required = upper_tri_required_len(n);
    assert!(l.len() >= required);
    assert!(b.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe { solve_lower_in_place_avx2(l.as_ptr(), n, b.as_mut_ptr()) };
        return;
    }
    for i in 0..n {
        let s = b[i] - dot_scalar(&l[i * n..i * n + i], &b[..i]);
        b[i] = s / l[i * n + i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn solve_lower_in_place_avx2(l: *const f64, n: usize, b: *mut f64) {
    for i in 0..n {
        // SAFETY: `i < n`, row `i` covers `0..=i`, `b` covers `0..n`.
        unsafe {
            let row = l.add(i * n);
            let s = *b.add(i) - dot_avx2(row, b, i);
            *b.add(i) = s / *row.add(i);
        }
    }
}

/// Solve `L^T x = b` in place using unit-stride row-oriented AVX2+FMA `axpy` updates.
#[inline]
pub fn solve_upper_t_in_place(l: &[f64], n: usize, b: &mut [f64]) {
    let required = upper_tri_required_len(n);
    assert!(l.len() >= required);
    assert!(b.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; bounds verified above.
        unsafe { solve_upper_t_in_place_avx2(l.as_ptr(), n, b.as_mut_ptr()) };
        return;
    }
    for k in (0..n).rev() {
        let xk = b[k] / l[k * n + k];
        b[k] = xk;
        let row = &l[k * n..k * n + k];
        for i in 0..k {
            b[i] -= xk * row[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn solve_upper_t_in_place_avx2(l: *const f64, n: usize, b: *mut f64) {
    for k in (0..n).rev() {
        // SAFETY: `k < n`, row `k` covers `0..=k`, `b` covers `0..n`.
        unsafe {
            let row = l.add(k * n);
            let xk = *b.add(k) / *row.add(k);
            *b.add(k) = xk;
            if k > 0 {
                axpy_avx2(b, -xk, row, k);
            }
        }
    }
}

/// Lower Cholesky factor `L` of a symmetric positive definite `A = L L^T`, in place.
///
/// `a` holds `A` in row-major order and only its lower triangle is read. On success it holds `L`,
/// with a positive diagonal and zeros above it; that `L` is unique. The computed factor is exact
/// for a matrix `A + E` with `|E| <= (n + 1) eps |L| |L|^T` up to second order (Higham,
/// *Accuracy and Stability of Numerical Algorithms*, theorem 10.3). `ln det A` is then twice the
/// sum of `ln L_ii` (pudding `cholesky_log_det`).
///
/// There is no jitter and no pivoting: `A` is accepted iff every pivot is positive and finite in
/// floating point. A NaN or an infinity in the lower triangle reaches the pivot of its row and is
/// thus rejected. The empty matrix has the empty factor.
///
/// Uses a kernel for four rows at a time on CPUs with AVX2 and FMA.
///
/// # Errors
/// `(i, pivot)` for the first pivot that is not positive and finite. `a` is then unspecified.
///
/// # Panics
/// Panics if `a` is shorter than `n * n`.
pub fn cholesky_in_place(a: &mut [f64], n: usize) -> Result<(), (usize, f64)> {
    cholesky_rows::<false>(a, n)
}

/// [`cholesky_in_place`] for a lower triangle packed by rows: `A_ij` with `j <= i` is at
/// `i (i + 1) / 2 + j`. The same computation, so the factor has the same bits.
///
/// # Errors
/// As [`cholesky_in_place`].
///
/// # Panics
/// Panics if `a` is shorter than `n (n + 1) / 2`.
pub fn cholesky_packed_in_place(a: &mut [f64], n: usize) -> Result<(), (usize, f64)> {
    cholesky_rows::<true>(a, n)
}

/// Checked storage length for an `n x n` lower triangle (packed or full row-major).
#[inline]
fn cholesky_required_len<const PACKED: bool>(n: usize) -> usize {
    let len = if PACKED {
        // Compute `n * (n + 1) / 2` without overflowing on `n + 1` or `n * (n + 1)`
        // (including `n == usize::MAX`).
        if n.is_multiple_of(2) {
            (n / 2).checked_mul(n + 1)
        } else {
            n.checked_mul((n / 2) + 1)
        }
    } else {
        n.checked_mul(n)
    };
    len.expect("cholesky: matrix storage length overflowed usize")
}

/// Offset of row `i` in packed or full row-major storage (caller must have validated `n` via
/// [`cholesky_required_len`]).
#[inline(always)]
#[allow(clippy::inline_always)]
const fn cholesky_row<const PACKED: bool>(i: usize, n: usize) -> usize {
    if PACKED { i * (i + 1) / 2 } else { i * n }
}

fn cholesky_rows<const PACKED: bool>(a: &mut [f64], n: usize) -> Result<(), (usize, f64)> {
    let required = cholesky_required_len::<PACKED>(n);
    assert!(a.len() >= required);
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; `a` holds all `n` rows.
        return unsafe { cholesky_rows_avx2::<PACKED>(a.as_mut_ptr(), n) };
    }
    for i in 0..n {
        let (done, rest) = a.split_at_mut(cholesky_row::<PACKED>(i, n));
        let row_i = &mut rest[..if PACKED { i + 1 } else { n }];
        for j in 0..i {
            let start = cholesky_row::<PACKED>(j, n);
            let row_j = &done[start..=start + j];
            let s = row_i[j] - dot_scalar(&row_i[..j], &row_j[..j]);
            row_i[j] = s / row_j[j];
        }
        let d = row_i[i] - norm_sq_scalar(&row_i[..i]);
        if !d.is_finite() || d <= 0.0 {
            return Err((i, d));
        }
        row_i[i] = d.sqrt();
        row_i[i + 1..].fill(0.0);
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cholesky_rows_avx2<const PACKED: bool>(
    a: *mut f64,
    n: usize,
) -> Result<(), (usize, f64)> {
    let row = |i| cholesky_row::<PACKED>(i, n);
    for i in 0..n {
        // SAFETY: `i < n`, `row_i` is disjoint from all previous rows `0..i`.
        unsafe {
            let row_i = a.add(row(i));
            let mut j = 0_usize;
            while j + 4 <= i {
                let r0 = a.add(row(j));
                let r1 = a.add(row(j + 1));
                let r2 = a.add(row(j + 2));
                let r3 = a.add(row(j + 3));

                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                let mut a2 = _mm256_setzero_pd();
                let mut a3 = _mm256_setzero_pd();
                let mut c = 0_usize;
                if j >= 8 {
                    let mut b0 = _mm256_setzero_pd();
                    let mut b1 = _mm256_setzero_pd();
                    let mut b2 = _mm256_setzero_pd();
                    let mut b3 = _mm256_setzero_pd();
                    while c + 8 <= j {
                        let x0 = _mm256_loadu_pd(row_i.add(c));
                        let x1 = _mm256_loadu_pd(row_i.add(c + 4));
                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c)), x0, a0);
                        b0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c + 4)), x1, b0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c)), x0, a1);
                        b1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c + 4)), x1, b1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c)), x0, a2);
                        b2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c + 4)), x1, b2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c)), x0, a3);
                        b3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c + 4)), x1, b3);
                        c += 8;
                    }
                    a0 = _mm256_add_pd(a0, b0);
                    a1 = _mm256_add_pd(a1, b1);
                    a2 = _mm256_add_pd(a2, b2);
                    a3 = _mm256_add_pd(a3, b3);
                }
                while c + 4 <= j {
                    let x0 = _mm256_loadu_pd(row_i.add(c));
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(r0.add(c)), x0, a0);
                    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(r1.add(c)), x0, a1);
                    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(r2.add(c)), x0, a2);
                    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(r3.add(c)), x0, a3);
                    c += 4;
                }
                let mut d0 = hsum256_pd(a0);
                let mut d1 = hsum256_pd(a1);
                let mut d2 = hsum256_pd(a2);
                let mut d3 = hsum256_pd(a3);
                while c < j {
                    let xc = *row_i.add(c);
                    d0 += *r0.add(c) * xc;
                    d1 += *r1.add(c) * xc;
                    d2 += *r2.add(c) * xc;
                    d3 += *r3.add(c) * xc;
                    c += 1;
                }

                let x0 = (*row_i.add(j) - d0) / *r0.add(j);
                *row_i.add(j) = x0;
                let x1 = (*row_i.add(j + 1) - (d1 + *r1.add(j) * x0)) / *r1.add(j + 1);
                *row_i.add(j + 1) = x1;
                let x2 = (*row_i.add(j + 2) - (d2 + *r2.add(j) * x0 + *r2.add(j + 1) * x1))
                    / *r2.add(j + 2);
                *row_i.add(j + 2) = x2;
                let x3 = (*row_i.add(j + 3)
                    - (d3 + *r3.add(j) * x0 + *r3.add(j + 1) * x1 + *r3.add(j + 2) * x2))
                    / *r3.add(j + 3);
                *row_i.add(j + 3) = x3;
                j += 4;
            }
            while j < i {
                let row_j = a.add(row(j));
                let s = *row_i.add(j) - dot_avx2(row_i, row_j, j);
                *row_i.add(j) = s / *row_j.add(j);
                j += 1;
            }
            let d = *row_i.add(i) - norm_sq_avx2(row_i, i);
            if !d.is_finite() || d <= 0.0 {
                return Err((i, d));
            }
            *row_i.add(i) = d.sqrt();
            let mut k = i + 1;
            while !PACKED && k < n {
                *row_i.add(k) = 0.0;
                k += 1;
            }
        }
    }
    Ok(())
}

// ============================================================================
// Fused Leapfrog & Checked Vector Kernels
// ============================================================================

/// Fused diagonal leapfrog kick + drift + branchless finiteness check:
/// - `p_half[i] = p[i] + half_eps * grad[i]`
/// - `theta_new[i] = theta[i] + eps * inv_mass[i] * p_half[i]`
///
/// Returns `true` iff every computed `p_half[i]` and `theta_new[i]` is finite.
#[inline]
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn leapfrog_diag_kick_drift(
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    inv_mass: &[f64],
    half_eps: f64,
    eps: f64,
    p_half: &mut [f64],
    theta_new: &mut [f64],
) -> bool {
    let n = theta.len();
    assert_eq!(p.len(), n);
    assert_eq!(grad.len(), n);
    assert_eq!(inv_mass.len(), n);
    assert_eq!(p_half.len(), n);
    assert_eq!(theta_new.len(), n);
    #[cfg(target_arch = "x86_64")]
    if n >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all slices have length `n`.
        return unsafe {
            leapfrog_diag_kick_drift_avx2(
                theta.as_ptr(),
                p.as_ptr(),
                grad.as_ptr(),
                inv_mass.as_ptr(),
                half_eps,
                eps,
                p_half.as_mut_ptr(),
                theta_new.as_mut_ptr(),
                n,
            )
        };
    }
    let mut nan_acc = 0.0_f64;
    for i in 0..n {
        let ph = p[i] + half_eps * grad[i];
        let tn = theta[i] + eps * inv_mass[i] * ph;
        p_half[i] = ph;
        theta_new[i] = tn;
        nan_acc += finite_zero(ph) + finite_zero(tn);
    }
    nan_acc.is_finite()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn leapfrog_diag_kick_drift_avx2(
    theta: *const f64,
    p: *const f64,
    grad: *const f64,
    inv_mass: *const f64,
    half_eps: f64,
    eps: f64,
    p_half: *mut f64,
    theta_new: *mut f64,
    n: usize,
) -> bool {
    let vhe = _mm256_set1_pd(half_eps);
    let ve = _mm256_set1_pd(eps);
    let mut nan0 = _mm256_setzero_pd();
    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let ph0 = _mm256_fmadd_pd(vhe, _mm256_loadu_pd(grad.add(i)), _mm256_loadu_pd(p.add(i)));
            let ph1 = _mm256_fmadd_pd(
                vhe,
                _mm256_loadu_pd(grad.add(i + 4)),
                _mm256_loadu_pd(p.add(i + 4)),
            );
            let mv0 = _mm256_mul_pd(_mm256_loadu_pd(inv_mass.add(i)), ph0);
            let mv1 = _mm256_mul_pd(_mm256_loadu_pd(inv_mass.add(i + 4)), ph1);
            let tn0 = _mm256_fmadd_pd(ve, mv0, _mm256_loadu_pd(theta.add(i)));
            let tn1 = _mm256_fmadd_pd(ve, mv1, _mm256_loadu_pd(theta.add(i + 4)));
            _mm256_storeu_pd(p_half.add(i), ph0);
            _mm256_storeu_pd(p_half.add(i + 4), ph1);
            _mm256_storeu_pd(theta_new.add(i), tn0);
            _mm256_storeu_pd(theta_new.add(i + 4), tn1);
            let z0 = _mm256_add_pd(_mm256_sub_pd(ph0, ph0), _mm256_sub_pd(tn0, tn0));
            let z1 = _mm256_add_pd(_mm256_sub_pd(ph1, ph1), _mm256_sub_pd(tn1, tn1));
            nan0 = _mm256_add_pd(nan0, _mm256_add_pd(z0, z1));
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let ph0 = _mm256_fmadd_pd(vhe, _mm256_loadu_pd(grad.add(i)), _mm256_loadu_pd(p.add(i)));
            let mv0 = _mm256_mul_pd(_mm256_loadu_pd(inv_mass.add(i)), ph0);
            let tn0 = _mm256_fmadd_pd(ve, mv0, _mm256_loadu_pd(theta.add(i)));
            _mm256_storeu_pd(p_half.add(i), ph0);
            _mm256_storeu_pd(theta_new.add(i), tn0);
            nan0 = _mm256_add_pd(
                nan0,
                _mm256_add_pd(_mm256_sub_pd(ph0, ph0), _mm256_sub_pd(tn0, tn0)),
            );
        }
        i += 4;
    }
    let mut nan_s = hsum256_pd(nan0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let ph = *p.add(i) + half_eps * *grad.add(i);
            let tn = *theta.add(i) + eps * *inv_mass.add(i) * ph;
            *p_half.add(i) = ph;
            *theta_new.add(i) = tn;
            nan_s += finite_zero(ph) + finite_zero(tn);
        }
        i += 1;
    }
    nan_s.is_finite()
}

/// Fused checked affine update `out[i] = base[i] + scale * dir[i]` checking finiteness of
/// `dir[i]` (when `check_dir`) and `out[i]`.
#[inline]
#[must_use]
pub fn affine_update_checked(
    base: &[f64],
    dir: &[f64],
    scale: f64,
    out: &mut [f64],
    check_dir: bool,
) -> bool {
    let n = base.len();
    assert_eq!(dir.len(), n);
    assert_eq!(out.len(), n);
    #[cfg(target_arch = "x86_64")]
    if n >= 4 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; all slices have length `n`.
        return unsafe {
            affine_update_checked_avx2(
                base.as_ptr(),
                dir.as_ptr(),
                scale,
                out.as_mut_ptr(),
                n,
                check_dir,
            )
        };
    }
    let mut nan_acc = 0.0_f64;
    for i in 0..n {
        let di = dir[i];
        let oi = base[i] + scale * di;
        out[i] = oi;
        nan_acc += finite_zero(oi);
        if check_dir {
            nan_acc += finite_zero(di);
        }
    }
    nan_acc.is_finite()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn affine_update_checked_avx2(
    base: *const f64,
    dir: *const f64,
    scale: f64,
    out: *mut f64,
    n: usize,
    check_dir: bool,
) -> bool {
    let vs = _mm256_set1_pd(scale);
    let mut nan0 = _mm256_setzero_pd();
    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let d0 = _mm256_loadu_pd(dir.add(i));
            let d1 = _mm256_loadu_pd(dir.add(i + 4));
            let o0 = _mm256_fmadd_pd(vs, d0, _mm256_loadu_pd(base.add(i)));
            let o1 = _mm256_fmadd_pd(vs, d1, _mm256_loadu_pd(base.add(i + 4)));
            _mm256_storeu_pd(out.add(i), o0);
            _mm256_storeu_pd(out.add(i + 4), o1);
            let mut z = _mm256_add_pd(_mm256_sub_pd(o0, o0), _mm256_sub_pd(o1, o1));
            if check_dir {
                z = _mm256_add_pd(
                    z,
                    _mm256_add_pd(_mm256_sub_pd(d0, d0), _mm256_sub_pd(d1, d1)),
                );
            }
            nan0 = _mm256_add_pd(nan0, z);
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let d0 = _mm256_loadu_pd(dir.add(i));
            let o0 = _mm256_fmadd_pd(vs, d0, _mm256_loadu_pd(base.add(i)));
            _mm256_storeu_pd(out.add(i), o0);
            let mut z = _mm256_sub_pd(o0, o0);
            if check_dir {
                z = _mm256_add_pd(z, _mm256_sub_pd(d0, d0));
            }
            nan0 = _mm256_add_pd(nan0, z);
        }
        i += 4;
    }
    let mut nan_s = hsum256_pd(nan0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let di = *dir.add(i);
            let oi = *base.add(i) + scale * di;
            *out.add(i) = oi;
            nan_s += finite_zero(oi);
            if check_dir {
                nan_s += finite_zero(di);
            }
        }
        i += 1;
    }
    nan_s.is_finite()
}

/// Branchless SIMD finiteness check over a slice.
#[inline]
#[must_use]
pub fn all_finite(xs: &[f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if xs.len() >= 8 && has_avx2_fma() {
        // SAFETY: runtime check confirmed AVX2 + FMA; `xs` has length `xs.len()`.
        return unsafe { all_finite_avx2(xs.as_ptr(), xs.len()) };
    }
    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    let mut a3 = 0.0_f64;
    let (chunks, rem) = xs.as_chunks::<4>();
    for c in chunks {
        a0 += finite_zero(c[0]);
        a1 += finite_zero(c[1]);
        a2 += finite_zero(c[2]);
        a3 += finite_zero(c[3]);
    }
    let mut tail = 0.0_f64;
    for &x in rem {
        tail += finite_zero(x);
    }
    (((a0 + a1) + (a2 + a3)) + tail).is_finite()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn all_finite_avx2(xs: *const f64, n: usize) -> bool {
    let mut i = 0_usize;
    let mut z0 = _mm256_setzero_pd();
    let mut z1 = _mm256_setzero_pd();
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let x0 = _mm256_loadu_pd(xs.add(i));
            let x1 = _mm256_loadu_pd(xs.add(i + 4));
            z0 = _mm256_add_pd(z0, _mm256_sub_pd(x0, x0));
            z1 = _mm256_add_pd(z1, _mm256_sub_pd(x1, x1));
        }
        i += 8;
    }
    z0 = _mm256_add_pd(z0, z1);
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            let x0 = _mm256_loadu_pd(xs.add(i));
            z0 = _mm256_add_pd(z0, _mm256_sub_pd(x0, x0));
        }
        i += 4;
    }
    let mut s = hsum256_pd(z0);
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            s += finite_zero(*xs.add(i));
        }
        i += 1;
    }
    s.is_finite()
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::cast_lossless)]
mod tests {
    use super::*;

    #[test]
    fn dot_is_exact_symmetric_and_odd_across_lengths() {
        for n in [
            0, 1, 2, 3, 4, 5, 7, 8, 10, 15, 16, 17, 31, 32, 49, 100, 199, 244,
        ] {
            let a: Vec<f64> = (0..n).map(|i| (((i + 1) as f64) * 0.37).sin()).collect();
            let b: Vec<f64> = (0..n).map(|i| (((i + 1) as f64) * 0.71).cos()).collect();
            let neg_a: Vec<f64> = a.iter().map(|&x| -x).collect();
            let ab = dot(&a, &b);
            let ba = dot(&b, &a);
            let nab = dot(&neg_a, &b);
            assert_eq!(ab.to_bits(), ba.to_bits(), "symmetry failed at n={n}");
            if n > 0 {
                assert_eq!((-ab).to_bits(), nab.to_bits(), "sign flip failed at n={n}");
            } else {
                assert_eq!(ab.to_bits(), 0.0_f64.to_bits());
                assert_eq!(nab.to_bits(), 0.0_f64.to_bits());
            }
            let ref_sum: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!((ab - ref_sum).abs() < 1e-12 * (1.0 + ref_sum.abs()));
        }
    }

    #[test]
    fn gemv_and_triangular_match_reference() {
        for n in [1, 3, 4, 7, 8, 10, 17, 49] {
            let mut a = vec![0.0; n * n];
            let mut u = vec![0.0; n * n];
            let mut l = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let v = ((i * 7 + j * 13) as f64 * 0.1).sin();
                    a[i * n + j] = v;
                    if j >= i {
                        u[i * n + j] = v;
                    }
                    if j <= i {
                        l[i * n + j] = v;
                    }
                }
            }
            let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos()).collect();
            let mut y = vec![0.0; n];
            gemv_row_major(&a, n, n, &x, &mut y);
            for i in 0..n {
                let expected: f64 = (0..n).map(|j| a[i * n + j] * x[j]).sum();
                assert!((y[i] - expected).abs() < 1e-12);
            }

            let mut yu = vec![0.0; n];
            upper_tri_matvec(&u, n, &x, &mut yu);
            let mut expected_norm_sq = 0.0;
            for i in 0..n {
                let expected: f64 = (i..n).map(|j| u[i * n + j] * x[j]).sum();
                assert!((yu[i] - expected).abs() < 1e-12);
                expected_norm_sq += expected * expected;
            }
            let got_ns = upper_tri_matvec_norm_sq(&u, n, &x);
            assert!((got_ns - expected_norm_sq).abs() < 1e-11 * (1.0 + expected_norm_sq));

            let mut yl = vec![0.0; n];
            lower_tri_matvec(&l, n, &x, &mut yl);
            for i in 0..n {
                let expected: f64 = (0..=i).map(|j| l[i * n + j] * x[j]).sum();
                assert!((yl[i] - expected).abs() < 1e-12);
            }

            let mut y2a = vec![0.0; n];
            let mut y2b = vec![0.0; n];
            upper_tri_matvec2(&u, n, &x, &x, &mut y2a, &mut y2b);
            let mut y3a = vec![0.0; n];
            let mut y3b = vec![0.0; n];
            let mut y3c = vec![0.0; n];
            upper_tri_matvec3(&u, n, &x, &x, &x, &mut y3a, &mut y3b, &mut y3c);
            for i in 0..n {
                assert!((y2a[i] - yu[i]).abs() < 1e-12);
                assert!((y2b[i] - yu[i]).abs() < 1e-12);
                assert!((y3a[i] - yu[i]).abs() < 1e-12);
                assert!((y3b[i] - yu[i]).abs() < 1e-12);
                assert!((y3c[i] - yu[i]).abs() < 1e-12);
            }
        }
        vzeroupper();
    }

    #[test]
    fn leapfrog_diag_and_finite_guard_work() {
        let theta = vec![1.0; 25];
        let p = vec![0.5; 25];
        let g = vec![-0.25; 25];
        let m = vec![2.0; 25];
        let mut ph = vec![0.0; 25];
        let mut tn = vec![0.0; 25];
        assert!(leapfrog_diag_kick_drift(
            &theta, &p, &g, &m, 0.05, 0.1, &mut ph, &mut tn
        ));
        let mut g_bad = g.clone();
        g_bad[17] = f64::NAN;
        assert!(!leapfrog_diag_kick_drift(
            &theta, &p, &g_bad, &m, 0.05, 0.1, &mut ph, &mut tn
        ));
    }

    #[test]
    fn dot2_sum_diag_uturn_dots_sum_and_mul_in_place_match_and_reverse() {
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 64, 129, 256] {
            let a: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.31 + 0.2).sin()).collect();
            let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.53 - 0.1).cos()).collect();
            let pm: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19 + 0.7).sin()).collect();
            let pp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41 - 0.3).cos()).collect();
            let diag: Vec<f64> = (0..n).map(|i| 0.25 + ((i % 9) as f64) * 0.3).collect();
            let sum_ab: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();

            // dot2_sum matches dot2(a + b, pm, pp) bit-for-bit and reverses cleanly.
            let (dm, dp) = dot2_sum(&a, &b, &pm, &pp);
            let (ref_m, ref_p) = dot2(&sum_ab, &pm, &pp);
            assert_eq!(dm.to_bits(), ref_m.to_bits(), "dot2_sum m n={n}");
            assert_eq!(dp.to_bits(), ref_p.to_bits(), "dot2_sum p n={n}");

            let neg_a: Vec<f64> = a.iter().map(|&x| -x).collect();
            let neg_b: Vec<f64> = b.iter().map(|&x| -x).collect();
            let neg_pm: Vec<f64> = pm.iter().map(|&x| -x).collect();
            let neg_pp: Vec<f64> = pp.iter().map(|&x| -x).collect();
            let (rdm, rdp) = dot2_sum(&neg_b, &neg_a, &neg_pp, &neg_pm);
            assert_eq!(rdm.to_bits(), dp.to_bits(), "dot2_sum rev m n={n}");
            assert_eq!(rdp.to_bits(), dm.to_bits(), "dot2_sum rev p n={n}");

            // diag_uturn_dots_sum matches dot2(a + b, diag * pm, diag * pp) bit-for-bit.
            let vm: Vec<f64> = diag.iter().zip(&pm).map(|(d, p)| d * p).collect();
            let vp: Vec<f64> = diag.iter().zip(&pp).map(|(d, p)| d * p).collect();
            let (ddm, ddp) = diag_uturn_dots_sum(&a, &b, &pm, &pp, &diag);
            let (dref_m, dref_p) = dot2(&sum_ab, &vm, &vp);
            assert_eq!(
                ddm.to_bits(),
                dref_m.to_bits(),
                "diag_uturn_dots_sum m n={n}"
            );
            assert_eq!(
                ddp.to_bits(),
                dref_p.to_bits(),
                "diag_uturn_dots_sum p n={n}"
            );
            let (rddm, rddp) = diag_uturn_dots_sum(&neg_b, &neg_a, &neg_pp, &neg_pm, &diag);
            assert_eq!(
                rddm.to_bits(),
                ddp.to_bits(),
                "diag_uturn_dots_sum rev m n={n}"
            );
            assert_eq!(
                rddp.to_bits(),
                ddm.to_bits(),
                "diag_uturn_dots_sum rev p n={n}"
            );

            // weighted_norm_sq(diag, pm) matches dot(pm, diag * pm) bit-for-bit.
            assert_eq!(
                weighted_norm_sq(&diag, &pm).to_bits(),
                dot(&pm, &vm).to_bits(),
                "weighted_norm_sq n={n}"
            );

            // Scalar fallback `dot2_sum_scalar` matches `(dot_scalar(a+b, u), dot_scalar(a+b, v))`.
            let (sdm, sdp) = dot2_sum_scalar(&a, &b, &pm, &pp);
            assert_eq!(
                sdm.to_bits(),
                dot_scalar(&sum_ab, &pm).to_bits(),
                "dot2_sum_scalar m n={n}"
            );
            assert_eq!(
                sdp.to_bits(),
                dot_scalar(&sum_ab, &pp).to_bits(),
                "dot2_sum_scalar p n={n}"
            );

            // mul_in_place matches elementwise product bit-for-bit.
            let mut dst = a.clone();
            mul_in_place(&mut dst, &diag);
            for i in 0..n {
                assert_eq!(dst[i].to_bits(), (a[i] * diag[i]).to_bits());
            }
        }
    }

    #[test]
    fn gemv_t_and_upper_tri_residual_rss_grad_match_reference() {
        for p in [0_usize, 1, 2, 3, 4, 5, 7, 8, 13, 17, 64] {
            let mut r = vec![0.0; p * p];
            for i in 0..p {
                for j in i..p {
                    r[i * p + j] = (((i * 7 + j * 13) as f64) * 0.13).sin();
                }
            }
            let q: Vec<f64> = (0..p).map(|i| ((i as f64) * 0.21).cos()).collect();
            let z: Vec<f64> = (0..p).map(|i| ((i as f64) * 0.37).sin()).collect();
            let prec = 1.75;

            let mut back_got = vec![0.0; p];
            let rss_got = upper_tri_residual_rss_grad::<true>(&r, &q, &z, prec, &mut back_got);
            let rss_nograd = upper_tri_residual_rss_grad::<false>(&r, &q, &z, prec, &mut []);

            let mut back_ref = vec![0.0; p];
            let mut rss_ref = 0.0;
            for (i, &qi) in q.iter().enumerate() {
                let res = qi + (i..p).map(|j| r[i * p + j] * z[j]).sum::<f64>();
                rss_ref += res * res;
                for j in i..p {
                    back_ref[j] += (-prec * res) * r[i * p + j];
                }
            }
            assert!((rss_got - rss_ref).abs() <= 1e-11 * (1.0 + rss_ref.abs()));
            assert!((rss_nograd - rss_ref).abs() <= 1e-11 * (1.0 + rss_ref.abs()));
            for j in 0..p {
                assert!((back_got[j] - back_ref[j]).abs() <= 1e-11 * (1.0 + back_ref[j].abs()));
            }

            if p > 0 {
                let mut y_got = vec![0.5; p];
                gemv_t_accum_strided(&r, p, p, p, &q, &mut y_got);
                for j in 0..p {
                    let expected = 0.5 + (0..p).map(|i| q[i] * r[i * p + j]).sum::<f64>();
                    assert!((y_got[j] - expected).abs() <= 1e-11 * (1.0 + expected.abs()));
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn gemv_t_accum_strided_rejects_stride_add_overflow() {
        let a = [0.0_f64; 16];
        let coeff = [1.0_f64; 2];
        let mut y = [0.0_f64; 4];
        gemv_t_accum_strided(&a, 2, 4, usize::MAX, &coeff, &mut y);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn gemv_t_accum_strided_rejects_row_mul_overflow() {
        let a = [0.0_f64; 16];
        let mut y = [0.0_f64; 4];
        gemv_t_accum_strided(&a, usize::MAX / 2 + 1, 4, 4, &[], &mut y);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn upper_tri_residual_rss_grad_rejects_dim_sq_overflow() {
        let _ = upper_tri_required_len(1_usize << (usize::BITS / 2));
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn cholesky_in_place_rejects_dim_sq_overflow() {
        let _ = cholesky_in_place(&mut [], 1_usize << (usize::BITS / 2));
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn cholesky_packed_in_place_rejects_usize_max_overflow() {
        let _ = cholesky_packed_in_place(&mut [], usize::MAX);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn cholesky_packed_in_place_rejects_even_overflow() {
        let _ = cholesky_packed_in_place(&mut [], usize::MAX - 1);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn gemv_row_major_accum_strided_rejects_mul_overflow() {
        let a = [0.0_f64; 16];
        let x = [0.0_f64; 4];
        let mut y = [0.0_f64; 17];
        // On 64-bit: `stride = 1 << 60`, `(17 - 1) * (1 << 60) = 1 << 64` wraps to 0.
        let stride = 1_usize << (usize::BITS - 4);
        gemv_row_major_accum_strided(&a, 17, 4, stride, &x, &mut y);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn gemv_row_major_accum_strided_rejects_add_overflow() {
        let a = [0.0_f64; 16];
        let x = [0.0_f64; 4];
        let mut y = [0.0_f64; 2];
        // `(2 - 1) * (usize::MAX - 3) + 4` wraps to 0.
        gemv_row_major_accum_strided(&a, 2, 4, usize::MAX - 3, &x, &mut y);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn gemv_row_major_rejects_rows_cols_overflow() {
        let mut y = [0.0_f64; 2];
        gemv_row_major(&[], 2, (usize::MAX / 2) + 1, &[], &mut y);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn upper_tri_matvec_rejects_dim_sq_overflow() {
        upper_tri_matvec(&[], 1_usize << (usize::BITS / 2), &[], &mut []);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn upper_tri_matvec_norm_sq_rejects_dim_sq_overflow() {
        let _ = upper_tri_matvec_norm_sq(&[], 1_usize << (usize::BITS / 2), &[]);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn upper_tri_matvec2_rejects_dim_sq_overflow() {
        upper_tri_matvec2(
            &[],
            1_usize << (usize::BITS / 2),
            &[],
            &[],
            &mut [],
            &mut [],
        );
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn upper_tri_matvec3_rejects_dim_sq_overflow() {
        upper_tri_matvec3(
            &[],
            1_usize << (usize::BITS / 2),
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
        );
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn lower_tri_matvec_rejects_dim_sq_overflow() {
        lower_tri_matvec(&[], 1_usize << (usize::BITS / 2), &[], &mut []);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn solve_lower_in_place_rejects_dim_sq_overflow() {
        solve_lower_in_place(&[], 1_usize << (usize::BITS / 2), &mut []);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn solve_upper_t_in_place_rejects_dim_sq_overflow() {
        solve_upper_t_in_place(&[], 1_usize << (usize::BITS / 2), &mut []);
    }

    #[test]
    fn upper_tri_residual_rss_grad_preserves_small_q_under_rz_cancellation() {
        // Adversarial cancellation: large R * z terms cancel to 0, leaving q[0] = 1.0 intact.
        for (p, cancel_col) in [(4_usize, 1_usize), (5, 4), (8, 4), (12, 8)] {
            let mut r = vec![0.0_f64; p * p];
            r[0] = 1e16;
            r[cancel_col] = -1e16;
            let mut q = vec![0.0_f64; p];
            q[0] = 1.0;
            let z = vec![1.0_f64; p];
            let prec = 1.0;

            let mut back = vec![0.0_f64; p];
            let rss_grad = upper_tri_residual_rss_grad::<true>(&r, &q, &z, prec, &mut back);
            let rss_nograd = upper_tri_residual_rss_grad::<false>(&r, &q, &z, prec, &mut []);

            assert_eq!(rss_grad.to_bits(), 1.0_f64.to_bits(), "p={p}");
            assert_eq!(rss_nograd.to_bits(), 1.0_f64.to_bits(), "p={p}");
            assert_eq!(back[0].to_bits(), (-1e16_f64).to_bits(), "p={p}");
            assert_eq!(back[cancel_col].to_bits(), (1e16_f64).to_bits(), "p={p}");
            for (j, &bj) in back.iter().enumerate() {
                if j != 0 && j != cancel_col {
                    assert_eq!(bj.to_bits(), 0.0_f64.to_bits(), "p={p}, j={j}");
                }
            }
        }
    }
}
