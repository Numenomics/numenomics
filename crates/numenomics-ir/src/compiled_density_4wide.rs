//! 4-wide lockstep AVX2+FMA evaluator (`W = 4`) over [`CompiledDensity`].
//!
//! Stores every program value, adjoint, and auxiliary intermediate in `AoSoA` `[n][4]` layout
//! (`[lane0, lane1, lane2, lane3]` contiguous in one 256-bit YMM register) so 4 MCMC chains
//! share all constant model data (`X`, `y`, `group` indices, upper-triangular `R`, `c`,
//! `coefs`, and batch metadata) in L1/L2 cache while reusing `vmath`'s AVX2+FMA transcendental
//! kernels directly on flattened `4 * n` slices.
//!
//! Any program containing operations not yet natively vectorized 4-wide (`CondBranchBatch`,
//! `SelectBatch`, `CondBranch`), or any lane hitting extreme Gaussian scales outside
//! `[FAST_PATH_SIGMA_MIN, FAST_PATH_SIGMA_MAX]` / `RetryScaled`, fails closed cleanly to
//! exact per-lane scalar evaluation while keeping unaffected lanes bit-for-bit isolated.

use numenomics_core::vmath::{self, Operand};

use super::{
    ColumnRows, CompiledDensity, DenseRows, DensityScratch, FAST_PATH_SIGMA_MAX,
    FAST_PATH_SIGMA_MIN,
};
use crate::array_map::{ArrayMap, ConstMatrix, packed};
use crate::graph::expr::{apply_bin, apply_un, bin_derivatives, un_derivative};
use crate::graph::{BinOp, UnOp};
use crate::program::{
    Index, Op, OpKind, Program, madd_fma, sigmoid_with_subnormal_tail,
    softplus_with_subnormal_tail, vmath_add_erf_grad_inlined, vmath_add_lgamma_grad_inlined,
    vmath_add_normal_lccdf_grad_inlined, vmath_add_normal_lcdf_grad_inlined, vmath_erf_inlined,
    vmath_exp_inlined, vmath_expm1_inlined, vmath_hypot_grad_inlined, vmath_hypot_inlined,
    vmath_lgamma_inlined, vmath_ln_inlined, vmath_ln1p_inlined, vmath_log_add_exp_inlined,
    vmath_log_diff_exp_da_inlined, vmath_log_diff_exp_inlined, vmath_log1p_sq_div_inlined,
    vmath_log1p_sq_inlined, vmath_normal_lccdf_inlined, vmath_normal_lcdf_inlined,
    vmath_tanh_inlined,
};

/// Reusable zero-allocation scratch buffers for 4-wide lockstep evaluation of a
/// [`CompiledDensity`] (one instance per worker thread).
#[derive(Clone, Debug, Default)]
pub struct DensityScratch4Wide {
    vals: Vec<[f64; 4]>,
    adj: Vec<[f64; 4]>,
    aux: Vec<[f64; 4]>,
    ta: Vec<[f64; 4]>,
    tb: Vec<[f64; 4]>,
    tc: Vec<[f64; 4]>,
    /// Reusable scalar fallback buffers for exotic `ArrayMap` ops.
    fb_x: Vec<f64>,
    fb_out: Vec<f64>,
    fb_work: Vec<f64>,
    fb_gout: Vec<f64>,
    fb_gin: Vec<f64>,
    /// Reusable scalar fallback buffers for fail-closed per-lane evaluation.
    fb_theta: Vec<f64>,
    fb_grad: Vec<f64>,
    scalar_scratch: DensityScratch,
    /// Auxiliary packed inverse diagonals for 4-wide Cholesky.
    chol_inv_diag: Vec<[f64; 4]>,
    /// Cached `(dx/dy, d ln|dx/dy| / dy)` per constrained transform across 4 lanes.
    transform_derivs: Vec<([f64; 4], [f64; 4])>,
    bound_program_id: u64,
    bound_supports_4wide: bool,
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn madd4<const FMA: bool>(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // Callers only instantiate `FMA = true` inside `#[target_feature(enable = "avx2,fma")]`.
        return [
            a[0].mul_add(b[0], c[0]),
            a[1].mul_add(b[1], c[1]),
            a[2].mul_add(b[2], c[2]),
            a[3].mul_add(b[3], c[3]),
        ];
    }
    [
        a[0] * b[0] + c[0],
        a[1] * b[1] + c[1],
        a[2] * b[2] + c[2],
        a[3] * b[3] + c[3],
    ]
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn madd4_scalar<const FMA: bool>(k: f64, b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    madd4::<FMA>([k; 4], b, c)
}

#[derive(Clone, Copy)]
enum Operand4<'a> {
    Slice(&'a [[f64; 4]]),
    Same([f64; 4]),
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn read_index_4<'a>(
    idx: &Index,
    vals: &'a [[f64; 4]],
    n: usize,
    buf: &'a mut Vec<[f64; 4]>,
) -> Operand4<'a> {
    match idx {
        Index::Run(s) => Operand4::Slice(&vals[*s..*s + n]),
        Index::Same(i) => Operand4::Same(vals[*i]),
        Index::List(ids) => {
            buf.clear();
            buf.reserve(ids.len());
            for &id in ids {
                buf.push(vals[id as usize]);
            }
            Operand4::Slice(buf.as_slice())
        }
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn slice_index_4<'a>(
    idx: &Index,
    vals: &'a [[f64; 4]],
    n: usize,
    buf: &'a mut Vec<[f64; 4]>,
) -> &'a [[f64; 4]] {
    match idx {
        Index::Run(s) => &vals[*s..*s + n],
        Index::Same(i) => {
            buf.clear();
            buf.resize(n, vals[*i]);
            buf.as_slice()
        }
        Index::List(ids) => {
            buf.clear();
            buf.reserve(ids.len());
            for &id in ids {
                buf.push(vals[id as usize]);
            }
            buf.as_slice()
        }
    }
}

// ============================================================================
// Explicit AVX2+FMA 4-Wide Hot Kernels (zero libm::fma, zero vzeroupper)
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2_kernels {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_broadcast_sd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_fnmadd_pd,
        _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
        _mm256_sub_pd,
    };

    use crate::array_map::{ConstMatrix, packed};

    #[inline]
    fn checked_mul2(a: usize, b: usize, ctx: &str) -> usize {
        a.checked_mul(b)
            .unwrap_or_else(|| panic!("{ctx}: size overflow ({a} * {b})"))
    }

    #[inline]
    fn checked_packed_tri(n: usize, ctx: &str) -> usize {
        let n1 = n
            .checked_add(1)
            .unwrap_or_else(|| panic!("{ctx}: packed triangle overflow (n={n})"));
        let tri = checked_mul2(n, n1, ctx) / 2;
        assert!(
            tri.checked_mul(4).is_some(),
            "{ctx}: 4-wide stride overflow (tri={tri})"
        );
        tri
    }

    /// 4-row register-blocked AVX2+FMA `out (r x 4) = X (r x k) @ B (k x 4)` using `m.xt`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn const_matmul_4wide_forward_avx2(
        m: &ConstMatrix,
        b: &[[f64; 4]],
        out: &mut [[f64; 4]],
    ) {
        let r = m.rows;
        let k = m.cols;
        let rk = checked_mul2(r, k, "const_matmul_4wide_forward_avx2");
        assert!(r.checked_mul(4).is_some() && k.checked_mul(4).is_some());
        assert!(b.len() >= k);
        assert!(out.len() >= r);
        assert!(m.xt_data().len() >= rk);
        if r == 0 {
            return;
        }
        if k == 0 {
            out[..r].fill([0.0; 4]);
            return;
        }
        let xt = m.xt_data().as_ptr();
        let bp = b.as_ptr().cast::<f64>();
        let op = out.as_mut_ptr().cast::<f64>();

        let mut i = 0_usize;
        while i + 4 <= r {
            // SAFETY: Bounds asserted above: `i + 4 <= r`, all row offsets `< r * k`, `j < k`
            // is in-bounds for `bp` (`4 * k` f64s) and `op` (`4 * r` f64s).
            unsafe {
                let r0 = xt.add(i * k);
                let r1 = xt.add((i + 1) * k);
                let r2 = xt.add((i + 2) * k);
                let r3 = xt.add((i + 3) * k);
                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                let mut a2 = _mm256_setzero_pd();
                let mut a3 = _mm256_setzero_pd();
                for j in 0..k {
                    let bj = _mm256_loadu_pd(bp.add(j * 4));
                    a0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*r0.add(j)), bj, a0);
                    a1 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*r1.add(j)), bj, a1);
                    a2 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*r2.add(j)), bj, a2);
                    a3 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*r3.add(j)), bj, a3);
                }
                _mm256_storeu_pd(op.add(i * 4), a0);
                _mm256_storeu_pd(op.add((i + 1) * 4), a1);
                _mm256_storeu_pd(op.add((i + 2) * 4), a2);
                _mm256_storeu_pd(op.add((i + 3) * 4), a3);
            }
            i += 4;
        }
        while i < r {
            // SAFETY: Bounds asserted above: `i < r`, `j < k`.
            unsafe {
                let r0 = xt.add(i * k);
                let mut a0 = _mm256_setzero_pd();
                for j in 0..k {
                    let bj = _mm256_loadu_pd(bp.add(j * 4));
                    a0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*r0.add(j)), bj, a0);
                }
                _mm256_storeu_pd(op.add(i * 4), a0);
            }
            i += 1;
        }
    }

    /// L1-tiled 8-column register-blocked AVX2+FMA `g_in (k x 4) += X^T (k x r) @ g_out (r x 4)`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn const_matmul_4wide_vjp_avx2(
        m: &ConstMatrix,
        g_out: &[[f64; 4]],
        g_in: &mut [[f64; 4]],
    ) {
        let r = m.rows;
        let k = m.cols;
        let rk = checked_mul2(r, k, "const_matmul_4wide_vjp_avx2");
        assert!(r.checked_mul(4).is_some() && k.checked_mul(4).is_some());
        assert!(g_out.len() >= r);
        assert!(g_in.len() >= k);
        assert!(m.data().len() >= rk);
        if r == 0 || k == 0 {
            return;
        }
        let xp = m.data().as_ptr();
        let gp = g_out.as_ptr().cast::<f64>();
        let ip = g_in.as_mut_ptr().cast::<f64>();
        const ROW_BLK: usize = 512;
        let mut r0 = 0_usize;
        while r0 < r {
            let r1 = (r0 + ROW_BLK).min(r);
            let len = r1 - r0;
            // SAFETY: `r0 < r <= g_out.len()`, so `r0 * 4` is within `g_out`'s `4 * r` f64 buffer.
            let g_blk = unsafe { gp.add(r0 * 4) };
            let mut j = 0_usize;
            while j + 8 <= k {
                // SAFETY: `j + 8 <= k`, `r0 + len <= r`, all offsets verified by entry assertions.
                unsafe {
                    let c0 = xp.add(j * r + r0);
                    let c1 = xp.add((j + 1) * r + r0);
                    let c2 = xp.add((j + 2) * r + r0);
                    let c3 = xp.add((j + 3) * r + r0);
                    let c4 = xp.add((j + 4) * r + r0);
                    let c5 = xp.add((j + 5) * r + r0);
                    let c6 = xp.add((j + 6) * r + r0);
                    let c7 = xp.add((j + 7) * r + r0);
                    let mut a0 = _mm256_loadu_pd(ip.add(j * 4));
                    let mut a1 = _mm256_loadu_pd(ip.add((j + 1) * 4));
                    let mut a2 = _mm256_loadu_pd(ip.add((j + 2) * 4));
                    let mut a3 = _mm256_loadu_pd(ip.add((j + 3) * 4));
                    let mut a4 = _mm256_loadu_pd(ip.add((j + 4) * 4));
                    let mut a5 = _mm256_loadu_pd(ip.add((j + 5) * 4));
                    let mut a6 = _mm256_loadu_pd(ip.add((j + 6) * 4));
                    let mut a7 = _mm256_loadu_pd(ip.add((j + 7) * 4));
                    for i in 0..len {
                        let gi = _mm256_loadu_pd(g_blk.add(i * 4));
                        a0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c0.add(i)), gi, a0);
                        a1 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c1.add(i)), gi, a1);
                        a2 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c2.add(i)), gi, a2);
                        a3 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c3.add(i)), gi, a3);
                        a4 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c4.add(i)), gi, a4);
                        a5 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c5.add(i)), gi, a5);
                        a6 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c6.add(i)), gi, a6);
                        a7 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c7.add(i)), gi, a7);
                    }
                    _mm256_storeu_pd(ip.add(j * 4), a0);
                    _mm256_storeu_pd(ip.add((j + 1) * 4), a1);
                    _mm256_storeu_pd(ip.add((j + 2) * 4), a2);
                    _mm256_storeu_pd(ip.add((j + 3) * 4), a3);
                    _mm256_storeu_pd(ip.add((j + 4) * 4), a4);
                    _mm256_storeu_pd(ip.add((j + 5) * 4), a5);
                    _mm256_storeu_pd(ip.add((j + 6) * 4), a6);
                    _mm256_storeu_pd(ip.add((j + 7) * 4), a7);
                }
                j += 8;
            }
            while j + 4 <= k {
                // SAFETY: `j + 4 <= k`, `r0 + len <= r`, all offsets verified by entry assertions.
                unsafe {
                    let c0 = xp.add(j * r + r0);
                    let c1 = xp.add((j + 1) * r + r0);
                    let c2 = xp.add((j + 2) * r + r0);
                    let c3 = xp.add((j + 3) * r + r0);
                    let mut a0 = _mm256_loadu_pd(ip.add(j * 4));
                    let mut a1 = _mm256_loadu_pd(ip.add((j + 1) * 4));
                    let mut a2 = _mm256_loadu_pd(ip.add((j + 2) * 4));
                    let mut a3 = _mm256_loadu_pd(ip.add((j + 3) * 4));
                    for i in 0..len {
                        let gi = _mm256_loadu_pd(g_blk.add(i * 4));
                        a0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c0.add(i)), gi, a0);
                        a1 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c1.add(i)), gi, a1);
                        a2 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c2.add(i)), gi, a2);
                        a3 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c3.add(i)), gi, a3);
                    }
                    _mm256_storeu_pd(ip.add(j * 4), a0);
                    _mm256_storeu_pd(ip.add((j + 1) * 4), a1);
                    _mm256_storeu_pd(ip.add((j + 2) * 4), a2);
                    _mm256_storeu_pd(ip.add((j + 3) * 4), a3);
                }
                j += 4;
            }
            while j < k {
                // SAFETY: `j < k`, `r0 + len <= r`, all offsets verified by entry assertions.
                unsafe {
                    let c0 = xp.add(j * r + r0);
                    let mut a0 = _mm256_loadu_pd(ip.add(j * 4));
                    for i in 0..len {
                        let gi = _mm256_loadu_pd(g_blk.add(i * 4));
                        a0 = _mm256_fmadd_pd(_mm256_broadcast_sd(&*c0.add(i)), gi, a0);
                    }
                    _mm256_storeu_pd(ip.add(j * 4), a0);
                }
                j += 1;
            }
            r0 = r1;
        }
    }

    /// 4-wide AVX2+FMA packed Cholesky factorization (`L L^T = A`) across 4 independent SPD matrices.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cholesky_4wide_forward_avx2(
        n: usize,
        a: &[[f64; 4]],
        l: &mut [[f64; 4]],
        inv_diag: &mut Vec<[f64; 4]>,
    ) {
        let tri = checked_packed_tri(n, "cholesky_4wide_forward_avx2");
        assert!(n.checked_mul(4).is_some());
        assert!(a.len() >= tri);
        assert!(l.len() >= tri);
        let mut lane_ok = [true; 4];
        inv_diag.clear();
        inv_diag.resize(n, [0.0; 4]);
        let ap = a.as_ptr().cast::<f64>();
        let lp = l.as_mut_ptr().cast::<f64>();
        let idp = inv_diag.as_mut_ptr().cast::<f64>();

        for i in 0..n {
            let row_i = packed(i, 0);
            for j in 0..i {
                let row_j = packed(j, 0);
                // SAFETY: `row_i + j < packed(n, 0) <= a.len(), l.len()`, `j < n == inv_diag.len()`.
                unsafe {
                    let mut s0 = _mm256_setzero_pd();
                    let mut s1 = _mm256_setzero_pd();
                    let mut s2 = _mm256_setzero_pd();
                    let mut s3 = _mm256_setzero_pd();
                    let mut k = 0_usize;
                    while k + 4 <= j {
                        s0 = _mm256_fmadd_pd(
                            _mm256_loadu_pd(lp.add((row_i + k) * 4)),
                            _mm256_loadu_pd(lp.add((row_j + k) * 4)),
                            s0,
                        );
                        s1 = _mm256_fmadd_pd(
                            _mm256_loadu_pd(lp.add((row_i + k + 1) * 4)),
                            _mm256_loadu_pd(lp.add((row_j + k + 1) * 4)),
                            s1,
                        );
                        s2 = _mm256_fmadd_pd(
                            _mm256_loadu_pd(lp.add((row_i + k + 2) * 4)),
                            _mm256_loadu_pd(lp.add((row_j + k + 2) * 4)),
                            s2,
                        );
                        s3 = _mm256_fmadd_pd(
                            _mm256_loadu_pd(lp.add((row_i + k + 3) * 4)),
                            _mm256_loadu_pd(lp.add((row_j + k + 3) * 4)),
                            s3,
                        );
                        k += 4;
                    }
                    let mut sum = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
                    while k < j {
                        sum = _mm256_fmadd_pd(
                            _mm256_loadu_pd(lp.add((row_i + k) * 4)),
                            _mm256_loadu_pd(lp.add((row_j + k) * 4)),
                            sum,
                        );
                        k += 1;
                    }
                    let a_ij = _mm256_loadu_pd(ap.add((row_i + j) * 4));
                    let inv_d = _mm256_loadu_pd(idp.add(j * 4));
                    let val = _mm256_mul_pd(_mm256_sub_pd(a_ij, sum), inv_d);
                    _mm256_storeu_pd(lp.add((row_i + j) * 4), val);
                }
            }
            let mut sum_arr = [0.0_f64; 4];
            // SAFETY: `row_i + i < packed(n, 0) <= l.len()`, `sum_arr` has 4 `f64` elements.
            unsafe {
                let mut s0 = _mm256_setzero_pd();
                let mut s1 = _mm256_setzero_pd();
                let mut s2 = _mm256_setzero_pd();
                let mut s3 = _mm256_setzero_pd();
                let mut k = 0_usize;
                while k + 4 <= i {
                    let v0 = _mm256_loadu_pd(lp.add((row_i + k) * 4));
                    let v1 = _mm256_loadu_pd(lp.add((row_i + k + 1) * 4));
                    let v2 = _mm256_loadu_pd(lp.add((row_i + k + 2) * 4));
                    let v3 = _mm256_loadu_pd(lp.add((row_i + k + 3) * 4));
                    s0 = _mm256_fmadd_pd(v0, v0, s0);
                    s1 = _mm256_fmadd_pd(v1, v1, s1);
                    s2 = _mm256_fmadd_pd(v2, v2, s2);
                    s3 = _mm256_fmadd_pd(v3, v3, s3);
                    k += 4;
                }
                let mut sum = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
                while k < i {
                    let v0 = _mm256_loadu_pd(lp.add((row_i + k) * 4));
                    sum = _mm256_fmadd_pd(v0, v0, sum);
                    k += 1;
                }
                _mm256_storeu_pd(sum_arr.as_mut_ptr(), sum);
            }
            let a_ii = a[row_i + i];
            let mut diag = [0.0_f64; 4];
            let mut id = [0.0_f64; 4];
            for lane in 0..4 {
                let d2 = a_ii[lane] - sum_arr[lane];
                if lane_ok[lane] && d2 > 0.0 && d2.is_finite() {
                    let d = d2.sqrt();
                    diag[lane] = d;
                    id[lane] = 1.0 / d;
                } else {
                    lane_ok[lane] = false;
                    diag[lane] = 1.0;
                    id[lane] = 1.0;
                }
            }
            l[row_i + i] = diag;
            inv_diag[i] = id;
        }
        for lane in 0..4 {
            if !lane_ok[lane] {
                for entry in &mut l[..tri] {
                    entry[lane] = f64::NAN;
                }
            }
        }
    }

    /// 4-wide AVX2+FMA packed Cholesky reverse VJP.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn cholesky_4wide_vjp_avx2(
        n: usize,
        l: &[[f64; 4]],
        g_l: &mut [[f64; 4]],
        g_a: &mut [[f64; 4]],
    ) {
        let tri = checked_packed_tri(n, "cholesky_4wide_vjp_avx2");
        assert!(l.len() >= tri);
        assert!(g_l.len() >= tri);
        assert!(g_a.len() >= tri);
        let lp = l.as_ptr().cast::<f64>();
        let glp = g_l.as_mut_ptr().cast::<f64>();
        let gap = g_a.as_mut_ptr().cast::<f64>();
        let half = _mm256_set1_pd(0.5);
        let two = _mm256_set1_pd(2.0);

        for i in (0..n).rev() {
            let row_i = packed(i, 0);
            // SAFETY: All packed indices are strictly `< packed(n, 0)`, verified at entry.
            unsafe {
                let g = _mm256_div_pd(
                    _mm256_mul_pd(half, _mm256_loadu_pd(glp.add((row_i + i) * 4))),
                    _mm256_loadu_pd(lp.add((row_i + i) * 4)),
                );
                _mm256_storeu_pd(
                    gap.add((row_i + i) * 4),
                    _mm256_add_pd(_mm256_loadu_pd(gap.add((row_i + i) * 4)), g),
                );
                let g2 = _mm256_mul_pd(two, g);
                for k in 0..i {
                    let cur = _mm256_loadu_pd(glp.add((row_i + k) * 4));
                    let lk = _mm256_loadu_pd(lp.add((row_i + k) * 4));
                    _mm256_storeu_pd(glp.add((row_i + k) * 4), _mm256_fnmadd_pd(g2, lk, cur));
                }
                for j in (0..i).rev() {
                    let row_j = packed(j, 0);
                    let gj = _mm256_div_pd(
                        _mm256_loadu_pd(glp.add((row_i + j) * 4)),
                        _mm256_loadu_pd(lp.add((row_j + j) * 4)),
                    );
                    _mm256_storeu_pd(
                        gap.add((row_i + j) * 4),
                        _mm256_add_pd(_mm256_loadu_pd(gap.add((row_i + j) * 4)), gj),
                    );
                    let mut k = 0_usize;
                    while k + 2 <= j {
                        let ri0 = (row_i + k) * 4;
                        let ri1 = (row_i + k + 1) * 4;
                        let rj0 = (row_j + k) * 4;
                        let rj1 = (row_j + k + 1) * 4;
                        let li0 = _mm256_loadu_pd(lp.add(ri0));
                        let li1 = _mm256_loadu_pd(lp.add(ri1));
                        let lj0 = _mm256_loadu_pd(lp.add(rj0));
                        let lj1 = _mm256_loadu_pd(lp.add(rj1));
                        _mm256_storeu_pd(
                            glp.add(ri0),
                            _mm256_fnmadd_pd(gj, lj0, _mm256_loadu_pd(glp.add(ri0))),
                        );
                        _mm256_storeu_pd(
                            glp.add(ri1),
                            _mm256_fnmadd_pd(gj, lj1, _mm256_loadu_pd(glp.add(ri1))),
                        );
                        _mm256_storeu_pd(
                            glp.add(rj0),
                            _mm256_fnmadd_pd(gj, li0, _mm256_loadu_pd(glp.add(rj0))),
                        );
                        _mm256_storeu_pd(
                            glp.add(rj1),
                            _mm256_fnmadd_pd(gj, li1, _mm256_loadu_pd(glp.add(rj1))),
                        );
                        k += 2;
                    }
                    if k < j {
                        let ri0 = (row_i + k) * 4;
                        let rj0 = (row_j + k) * 4;
                        let li0 = _mm256_loadu_pd(lp.add(ri0));
                        let lj0 = _mm256_loadu_pd(lp.add(rj0));
                        _mm256_storeu_pd(
                            glp.add(ri0),
                            _mm256_fnmadd_pd(gj, lj0, _mm256_loadu_pd(glp.add(ri0))),
                        );
                        _mm256_storeu_pd(
                            glp.add(rj0),
                            _mm256_fnmadd_pd(gj, li0, _mm256_loadu_pd(glp.add(rj0))),
                        );
                    }
                    let rij = (row_i + j) * 4;
                    let rjj = (row_j + j) * 4;
                    _mm256_storeu_pd(
                        glp.add(rjj),
                        _mm256_fnmadd_pd(
                            gj,
                            _mm256_loadu_pd(lp.add(rij)),
                            _mm256_loadu_pd(glp.add(rjj)),
                        ),
                    );
                }
            }
        }
    }

    /// 4-wide AVX2+FMA `out = A B` (`A`: `r x k`, `B`: `k x c`, column-major).
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn matmul_4wide_forward_avx2(
        r: usize,
        k: usize,
        c: usize,
        a: &[[f64; 4]],
        b: &[[f64; 4]],
        out: &mut [[f64; 4]],
    ) {
        let rk = checked_mul2(r, k, "matmul_4wide_forward_avx2");
        let kc = checked_mul2(k, c, "matmul_4wide_forward_avx2");
        let rc = checked_mul2(r, c, "matmul_4wide_forward_avx2");
        assert!(rk.checked_mul(4).is_some());
        assert!(kc.checked_mul(4).is_some());
        assert!(rc.checked_mul(4).is_some());
        assert!(a.len() >= rk);
        assert!(b.len() >= kc);
        assert!(out.len() >= rc);
        out[..rc].fill([0.0; 4]);
        let ap = a.as_ptr().cast::<f64>();
        let bp = b.as_ptr().cast::<f64>();
        let op = out.as_mut_ptr().cast::<f64>();
        for col in 0..c {
            // SAFETY: `col < c`, `out.len() >= r * c`, `b.len() >= k * c`.
            let (o_col, b_col) = unsafe { (op.add(col * r * 4), bp.add(col * k * 4)) };
            for kk in 0..k {
                // SAFETY: `kk < k`, `i < r`, `a.len() >= r * k`.
                unsafe {
                    let bk = _mm256_loadu_pd(b_col.add(kk * 4));
                    let a_col = ap.add(kk * r * 4);
                    for i in 0..r {
                        let o = _mm256_loadu_pd(o_col.add(i * 4));
                        let ai = _mm256_loadu_pd(a_col.add(i * 4));
                        _mm256_storeu_pd(o_col.add(i * 4), _mm256_fmadd_pd(ai, bk, o));
                    }
                }
            }
        }
    }

    /// 4-wide AVX2+FMA VJP of `out = A B`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn matmul_4wide_vjp_avx2(
        r: usize,
        k: usize,
        c: usize,
        active: [bool; 2],
        a: &[[f64; 4]],
        b: &[[f64; 4]],
        g_out: &[[f64; 4]],
        g_a: &mut [[f64; 4]],
        g_b: &mut [[f64; 4]],
    ) {
        let rk = checked_mul2(r, k, "matmul_4wide_vjp_avx2");
        let kc = checked_mul2(k, c, "matmul_4wide_vjp_avx2");
        let rc = checked_mul2(r, c, "matmul_4wide_vjp_avx2");
        assert!(rk.checked_mul(4).is_some());
        assert!(kc.checked_mul(4).is_some());
        assert!(rc.checked_mul(4).is_some());
        assert!(a.len() >= rk);
        assert!(b.len() >= kc);
        assert!(g_out.len() >= rc);
        if active[0] {
            assert!(g_a.len() >= rk);
        }
        if active[1] {
            assert!(g_b.len() >= kc);
        }
        let ap = a.as_ptr().cast::<f64>();
        let bp = b.as_ptr().cast::<f64>();
        let gp = g_out.as_ptr().cast::<f64>();
        let gap = g_a.as_mut_ptr().cast::<f64>();
        let gbp = g_b.as_mut_ptr().cast::<f64>();
        for col in 0..c {
            // SAFETY: `col < c` and `g_out.len() >= r * c`.
            let g_col = unsafe { gp.add(col * r * 4) };
            if active[0] {
                // SAFETY: `col < c` and `b.len() >= k * c`.
                let b_col = unsafe { bp.add(col * k * 4) };
                for kk in 0..k {
                    // SAFETY: `kk < k`, `i < r`, `g_a.len() >= r * k`.
                    unsafe {
                        let bk = _mm256_loadu_pd(b_col.add(kk * 4));
                        let ga_col = gap.add(kk * r * 4);
                        for i in 0..r {
                            let ga = _mm256_loadu_pd(ga_col.add(i * 4));
                            let gi = _mm256_loadu_pd(g_col.add(i * 4));
                            _mm256_storeu_pd(ga_col.add(i * 4), _mm256_fmadd_pd(gi, bk, ga));
                        }
                    }
                }
            }
            if active[1] {
                // SAFETY: `col < c` and `g_b.len() >= k * c`.
                let gb_col = unsafe { gbp.add(col * k * 4) };
                for kk in 0..k {
                    // SAFETY: `kk < k`, `i < r`, `a.len() >= r * k`.
                    unsafe {
                        let a_col = ap.add(kk * r * 4);
                        let mut s0 = _mm256_setzero_pd();
                        let mut s1 = _mm256_setzero_pd();
                        let mut i = 0_usize;
                        while i + 2 <= r {
                            s0 = _mm256_fmadd_pd(
                                _mm256_loadu_pd(a_col.add(i * 4)),
                                _mm256_loadu_pd(g_col.add(i * 4)),
                                s0,
                            );
                            s1 = _mm256_fmadd_pd(
                                _mm256_loadu_pd(a_col.add((i + 1) * 4)),
                                _mm256_loadu_pd(g_col.add((i + 1) * 4)),
                                s1,
                            );
                            i += 2;
                        }
                        let mut sum = _mm256_add_pd(s0, s1);
                        if i < r {
                            sum = _mm256_fmadd_pd(
                                _mm256_loadu_pd(a_col.add(i * 4)),
                                _mm256_loadu_pd(g_col.add(i * 4)),
                                sum,
                            );
                        }
                        let cur = _mm256_loadu_pd(gb_col.add(kk * 4));
                        _mm256_storeu_pd(gb_col.add(kk * 4), _mm256_add_pd(cur, sum));
                    }
                }
            }
        }
    }

    /// 4-wide AVX2+FMA lower-triangular solve `L y = b`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn solve_lower_4wide_forward_avx2(
        n: usize,
        l: &[[f64; 4]],
        b: &[[f64; 4]],
        out: &mut [[f64; 4]],
    ) {
        let tri = checked_packed_tri(n, "solve_lower_4wide_forward_avx2");
        assert!(n.checked_mul(4).is_some());
        assert!(l.len() >= tri);
        assert!(b.len() >= n);
        assert!(out.len() >= n);
        let lp = l.as_ptr().cast::<f64>();
        let bp = b.as_ptr().cast::<f64>();
        let op = out.as_mut_ptr().cast::<f64>();
        for i in 0..n {
            let row_i = packed(i, 0);
            // SAFETY: `row_i + i < packed(n, 0) <= l.len()`, `i < n <= b.len(), out.len()`.
            unsafe {
                let mut s0 = _mm256_setzero_pd();
                let mut s1 = _mm256_setzero_pd();
                let mut k = 0_usize;
                while k + 2 <= i {
                    s0 = _mm256_fmadd_pd(
                        _mm256_loadu_pd(lp.add((row_i + k) * 4)),
                        _mm256_loadu_pd(op.add(k * 4)),
                        s0,
                    );
                    s1 = _mm256_fmadd_pd(
                        _mm256_loadu_pd(lp.add((row_i + k + 1) * 4)),
                        _mm256_loadu_pd(op.add((k + 1) * 4)),
                        s1,
                    );
                    k += 2;
                }
                let mut sum = _mm256_add_pd(s0, s1);
                if k < i {
                    sum = _mm256_fmadd_pd(
                        _mm256_loadu_pd(lp.add((row_i + k) * 4)),
                        _mm256_loadu_pd(op.add(k * 4)),
                        sum,
                    );
                }
                let bi = _mm256_loadu_pd(bp.add(i * 4));
                let di = _mm256_loadu_pd(lp.add((row_i + i) * 4));
                _mm256_storeu_pd(op.add(i * 4), _mm256_div_pd(_mm256_sub_pd(bi, sum), di));
            }
        }
    }

    /// 4-wide AVX2+FMA VJP of lower-triangular solve `L y = b`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA target features are available at runtime.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn solve_lower_4wide_vjp_avx2(
        n: usize,
        l: &[[f64; 4]],
        out: &[[f64; 4]],
        g_out: &mut [[f64; 4]],
        g_l: &mut [[f64; 4]],
        g_b: &mut [[f64; 4]],
    ) {
        let tri = checked_packed_tri(n, "solve_lower_4wide_vjp_avx2");
        assert!(n.checked_mul(4).is_some());
        assert!(l.len() >= tri);
        assert!(g_l.len() >= tri);
        assert!(out.len() >= n);
        assert!(g_out.len() >= n);
        assert!(g_b.len() >= n);
        let lp = l.as_ptr().cast::<f64>();
        let op = out.as_ptr().cast::<f64>();
        let gop = g_out.as_mut_ptr().cast::<f64>();
        let glp = g_l.as_mut_ptr().cast::<f64>();
        let gbp = g_b.as_mut_ptr().cast::<f64>();
        for i in (0..n).rev() {
            let row_i = packed(i, 0);
            // SAFETY: All indices are strictly within bounds asserted at entry.
            unsafe {
                let g = _mm256_div_pd(
                    _mm256_loadu_pd(gop.add(i * 4)),
                    _mm256_loadu_pd(lp.add((row_i + i) * 4)),
                );
                _mm256_storeu_pd(
                    gbp.add(i * 4),
                    _mm256_add_pd(_mm256_loadu_pd(gbp.add(i * 4)), g),
                );
                for k in 0..i {
                    let rik = (row_i + k) * 4;
                    _mm256_storeu_pd(
                        gop.add(k * 4),
                        _mm256_fnmadd_pd(
                            g,
                            _mm256_loadu_pd(lp.add(rik)),
                            _mm256_loadu_pd(gop.add(k * 4)),
                        ),
                    );
                    _mm256_storeu_pd(
                        glp.add(rik),
                        _mm256_fnmadd_pd(
                            g,
                            _mm256_loadu_pd(op.add(k * 4)),
                            _mm256_loadu_pd(glp.add(rik)),
                        ),
                    );
                }
                let rii = (row_i + i) * 4;
                _mm256_storeu_pd(
                    glp.add(rii),
                    _mm256_fnmadd_pd(
                        g,
                        _mm256_loadu_pd(op.add(i * 4)),
                        _mm256_loadu_pd(glp.add(rii)),
                    ),
                );
            }
        }
    }
}

/// Add `g[i] * k[i]` (4-wide per element) into `adj` according to `idx`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn scatter_add_4_vec<const FMA: bool>(
    idx: &Index,
    adj: &mut [[f64; 4]],
    g: &[[f64; 4]],
    k: Operand4<'_>,
) {
    match idx {
        Index::Run(s) => {
            let dst = &mut adj[*s..*s + g.len()];
            match k {
                Operand4::Slice(ks) => {
                    for ((d, &gi), &ki) in dst.iter_mut().zip(g).zip(ks) {
                        *d = madd4::<FMA>(gi, ki, *d);
                    }
                }
                Operand4::Same(kv) => {
                    for (d, &gi) in dst.iter_mut().zip(g) {
                        *d = madd4::<FMA>(gi, kv, *d);
                    }
                }
            }
        }
        Index::Same(i) => {
            let mut acc0 = [0.0_f64; 4];
            let mut acc1 = [0.0_f64; 4];
            match k {
                Operand4::Slice(ks) => {
                    let (gc, gr) = g.as_chunks::<2>();
                    let (kc, kr) = ks.as_chunks::<2>();
                    for (xg, xk) in gc.iter().zip(kc) {
                        acc0 = madd4::<FMA>(xg[0], xk[0], acc0);
                        acc1 = madd4::<FMA>(xg[1], xk[1], acc1);
                    }
                    for (&gi, &ki) in gr.iter().zip(kr) {
                        acc0 = madd4::<FMA>(gi, ki, acc0);
                    }
                }
                Operand4::Same(kv) => {
                    let (gc, gr) = g.as_chunks::<2>();
                    for xg in gc {
                        acc0 = madd4::<FMA>(xg[0], kv, acc0);
                        acc1 = madd4::<FMA>(xg[1], kv, acc1);
                    }
                    for &gi in gr {
                        acc0 = madd4::<FMA>(gi, kv, acc0);
                    }
                }
            }
            let d = &mut adj[*i];
            for l in 0..4 {
                d[l] += acc0[l] + acc1[l];
            }
        }
        Index::List(ids) => match k {
            Operand4::Slice(ks) => {
                for ((&id, &gi), &ki) in ids.iter().zip(g).zip(ks) {
                    let d = &mut adj[id as usize];
                    *d = madd4::<FMA>(gi, ki, *d);
                }
            }
            Operand4::Same(kv) => {
                for (&id, &gi) in ids.iter().zip(g) {
                    let d = &mut adj[id as usize];
                    *d = madd4::<FMA>(gi, kv, *d);
                }
            }
        },
    }
}

/// Add `g[i] * k_scalar[i]` (where `k_scalar` is shared across all 4 chains) into `adj`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn scatter_add_4_scalar_k<const FMA: bool>(
    idx: &Index,
    adj: &mut [[f64; 4]],
    g: &[[f64; 4]],
    k: Operand<'_>,
) {
    match idx {
        Index::Run(s) => {
            let dst = &mut adj[*s..*s + g.len()];
            match k {
                Operand::Slice(ks) => {
                    for ((d, &gi), &ki) in dst.iter_mut().zip(g).zip(ks) {
                        *d = madd4_scalar::<FMA>(ki, gi, *d);
                    }
                }
                Operand::Same(kv) => {
                    for (d, &gi) in dst.iter_mut().zip(g) {
                        *d = madd4_scalar::<FMA>(kv, gi, *d);
                    }
                }
            }
        }
        Index::Same(i) => {
            let mut acc0 = [0.0_f64; 4];
            let mut acc1 = [0.0_f64; 4];
            match k {
                Operand::Slice(ks) => {
                    let (gc, gr) = g.as_chunks::<2>();
                    let (kc, kr) = ks.as_chunks::<2>();
                    for (xg, xk) in gc.iter().zip(kc) {
                        acc0 = madd4_scalar::<FMA>(xk[0], xg[0], acc0);
                        acc1 = madd4_scalar::<FMA>(xk[1], xg[1], acc1);
                    }
                    for (&gi, &ki) in gr.iter().zip(kr) {
                        acc0 = madd4_scalar::<FMA>(ki, gi, acc0);
                    }
                }
                Operand::Same(kv) => {
                    let (gc, gr) = g.as_chunks::<2>();
                    for xg in gc {
                        acc0 = madd4_scalar::<FMA>(kv, xg[0], acc0);
                        acc1 = madd4_scalar::<FMA>(kv, xg[1], acc1);
                    }
                    for &gi in gr {
                        acc0 = madd4_scalar::<FMA>(kv, gi, acc0);
                    }
                }
            }
            let d = &mut adj[*i];
            for l in 0..4 {
                d[l] += acc0[l] + acc1[l];
            }
        }
        Index::List(ids) => match k {
            Operand::Slice(ks) => {
                for ((&id, &gi), &ki) in ids.iter().zip(g).zip(ks) {
                    let d = &mut adj[id as usize];
                    *d = madd4_scalar::<FMA>(ki, gi, *d);
                }
            }
            Operand::Same(kv) => {
                for (&id, &gi) in ids.iter().zip(g) {
                    let d = &mut adj[id as usize];
                    *d = madd4_scalar::<FMA>(kv, gi, *d);
                }
            }
        },
    }
}

/// Add `g_const * k_scalar[i]` (`g[i] = [1.0; 4]` for linear terms) into `adj`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn scatter_add_4_ones_scalar_k(idx: &Index, adj: &mut [[f64; 4]], n: usize, k: Operand<'_>) {
    match idx {
        Index::Run(s) => {
            let dst = &mut adj[*s..*s + n];
            match k {
                Operand::Slice(ks) => {
                    for (d, &ki) in dst.iter_mut().zip(ks) {
                        for l in 0..4 {
                            d[l] += ki;
                        }
                    }
                }
                Operand::Same(kv) => {
                    for d in dst.iter_mut() {
                        for l in 0..4 {
                            d[l] += kv;
                        }
                    }
                }
            }
        }
        Index::Same(i) => {
            let sum = match k {
                Operand::Slice(ks) => ks.iter().sum::<f64>(),
                Operand::Same(kv) => kv * (n as f64),
            };
            let d = &mut adj[*i];
            for l in 0..4 {
                d[l] += sum;
            }
        }
        Index::List(ids) => match k {
            Operand::Slice(ks) => {
                for (&id, &ki) in ids.iter().zip(ks) {
                    let d = &mut adj[id as usize];
                    for l in 0..4 {
                        d[l] += ki;
                    }
                }
            }
            Operand::Same(kv) => {
                for &id in ids {
                    let d = &mut adj[id as usize];
                    for l in 0..4 {
                        d[l] += kv;
                    }
                }
            }
        },
    }
}

fn const_matmul_4wide_forward<const FMA: bool>(
    m: &ConstMatrix,
    b: &[[f64; 4]],
    out: &mut [[f64; 4]],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::const_matmul_4wide_forward_avx2(m, b, out) };
        return;
    }
    let r = m.rows;
    let k = m.cols;
    let xt = m.xt_data();
    for i in 0..r {
        let ri = &xt[i * k..(i + 1) * k];
        let mut a0 = [0.0_f64; 4];
        for j in 0..k {
            a0 = madd4_scalar::<false>(ri[j], b[j], a0);
        }
        out[i] = a0;
    }
}

fn const_matmul_4wide_vjp<const FMA: bool>(
    m: &ConstMatrix,
    g_out: &[[f64; 4]],
    g_in: &mut [[f64; 4]],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::const_matmul_4wide_vjp_avx2(m, g_out, g_in) };
        return;
    }
    let r = m.rows;
    let k = m.cols;
    let x = m.data();
    for j in 0..k {
        let col = &x[j * r..(j + 1) * r];
        let mut a0 = g_in[j];
        for i in 0..r {
            a0 = madd4_scalar::<false>(col[i], g_out[i], a0);
        }
        g_in[j] = a0;
    }
}

fn cholesky_4wide_forward<const FMA: bool>(
    n: usize,
    a: &[[f64; 4]],
    l: &mut [[f64; 4]],
    inv_diag: &mut Vec<[f64; 4]>,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::cholesky_4wide_forward_avx2(n, a, l, inv_diag) };
        return;
    }
    let mut lane_ok = [true; 4];
    inv_diag.clear();
    inv_diag.resize(n, [0.0; 4]);
    for i in 0..n {
        let row_i = packed(i, 0);
        for j in 0..i {
            let row_j = packed(j, 0);
            let mut sum = [0.0_f64; 4];
            for k in 0..j {
                sum = madd4::<false>(l[row_i + k], l[row_j + k], sum);
            }
            for lane in 0..4 {
                l[row_i + j][lane] = (a[row_i + j][lane] - sum[lane]) * inv_diag[j][lane];
            }
        }
        let mut sum = [0.0_f64; 4];
        for k in 0..i {
            sum = madd4::<false>(l[row_i + k], l[row_i + k], sum);
        }
        for lane in 0..4 {
            let d2 = a[row_i + i][lane] - sum[lane];
            if lane_ok[lane] && d2 > 0.0 && d2.is_finite() {
                let d = d2.sqrt();
                l[row_i + i][lane] = d;
                inv_diag[i][lane] = 1.0 / d;
            } else {
                lane_ok[lane] = false;
                l[row_i + i][lane] = 1.0;
                inv_diag[i][lane] = 1.0;
            }
        }
    }
    for lane in 0..4 {
        if !lane_ok[lane] {
            for entry in l.iter_mut() {
                entry[lane] = f64::NAN;
            }
        }
    }
}

fn cholesky_4wide_vjp<const FMA: bool>(
    n: usize,
    l: &[[f64; 4]],
    g_l: &mut [[f64; 4]],
    g_a: &mut [[f64; 4]],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::cholesky_4wide_vjp_avx2(n, l, g_l, g_a) };
        return;
    }
    for i in (0..n).rev() {
        let row_i = packed(i, 0);
        let row = &l[row_i..=row_i + i];
        let (g_above, g_row) = g_l.split_at_mut(row_i);
        let mut neg2g = [0.0_f64; 4];
        for lane in 0..4 {
            let gv = 0.5 * g_row[i][lane] / row[i][lane];
            neg2g[lane] = -2.0 * gv;
            g_a[row_i + i][lane] += gv;
        }
        for k in 0..i {
            g_row[k] = madd4::<false>(neg2g, row[k], g_row[k]);
        }
        for j in (0..i).rev() {
            let row_j = packed(j, 0);
            let other = &l[row_j..=row_j + j];
            let mut neg_gj = [0.0_f64; 4];
            for lane in 0..4 {
                let gv = g_row[j][lane] / other[j][lane];
                neg_gj[lane] = -gv;
                g_a[row_i + j][lane] += gv;
            }
            let g_other = &mut g_above[row_j..=row_j + j];
            for k in 0..j {
                g_row[k] = madd4::<false>(neg_gj, other[k], g_row[k]);
                g_other[k] = madd4::<false>(neg_gj, row[k], g_other[k]);
            }
            g_other[j] = madd4::<false>(neg_gj, row[j], g_other[j]);
        }
    }
}

fn solve_lower_4wide_forward<const FMA: bool>(
    n: usize,
    l: &[[f64; 4]],
    b: &[[f64; 4]],
    out: &mut [[f64; 4]],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::solve_lower_4wide_forward_avx2(n, l, b, out) };
        return;
    }
    for i in 0..n {
        let row_i = packed(i, 0);
        let mut s = [0.0_f64; 4];
        for k in 0..i {
            s = madd4::<false>(l[row_i + k], out[k], s);
        }
        for lane in 0..4 {
            out[i][lane] = (b[i][lane] - s[lane]) / l[row_i + i][lane];
        }
    }
}

fn solve_lower_4wide_vjp<const FMA: bool>(
    n: usize,
    l: &[[f64; 4]],
    out: &[[f64; 4]],
    g_out: &mut [[f64; 4]],
    g_l: &mut [[f64; 4]],
    g_b: &mut [[f64; 4]],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::solve_lower_4wide_vjp_avx2(n, l, out, g_out, g_l, g_b) };
        return;
    }
    for i in (0..n).rev() {
        let row_i = packed(i, 0);
        let mut neg_g = [0.0_f64; 4];
        for lane in 0..4 {
            let gv = g_out[i][lane] / l[row_i + i][lane];
            neg_g[lane] = -gv;
            g_b[i][lane] += gv;
        }
        for k in 0..i {
            g_out[k] = madd4::<false>(neg_g, l[row_i + k], g_out[k]);
            g_l[row_i + k] = madd4::<false>(neg_g, out[k], g_l[row_i + k]);
        }
        g_l[row_i + i] = madd4::<false>(neg_g, out[i], g_l[row_i + i]);
    }
}

fn matmul_4wide_forward<const FMA: bool>(
    r: usize,
    k: usize,
    c: usize,
    a: &[[f64; 4]],
    b: &[[f64; 4]],
    out: &mut [[f64; 4]],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::matmul_4wide_forward_avx2(r, k, c, a, b, out) };
        return;
    }
    out.fill([0.0; 4]);
    for col in 0..c {
        let out_col = &mut out[col * r..(col + 1) * r];
        let b_col = &b[col * k..(col + 1) * k];
        for kk in 0..k {
            let bk = b_col[kk];
            let a_col = &a[kk * r..(kk + 1) * r];
            for i in 0..r {
                out_col[i] = madd4::<false>(a_col[i], bk, out_col[i]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul_4wide_vjp<const FMA: bool>(
    r: usize,
    k: usize,
    c: usize,
    active: [bool; 2],
    a: &[[f64; 4]],
    b: &[[f64; 4]],
    g_out: &[[f64; 4]],
    g_a: &mut [[f64; 4]],
    g_b: &mut [[f64; 4]],
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if FMA {
        // SAFETY: `FMA == true` only when runtime check confirmed AVX2 + FMA.
        unsafe { avx2_kernels::matmul_4wide_vjp_avx2(r, k, c, active, a, b, g_out, g_a, g_b) };
        return;
    }
    for col in 0..c {
        let g_col = &g_out[col * r..(col + 1) * r];
        if active[0] {
            let b_col = &b[col * k..(col + 1) * k];
            for kk in 0..k {
                let bk = b_col[kk];
                let ga_col = &mut g_a[kk * r..(kk + 1) * r];
                for i in 0..r {
                    ga_col[i] = madd4::<false>(g_col[i], bk, ga_col[i]);
                }
            }
        }
        if active[1] {
            let gb_col = &mut g_b[col * k..(col + 1) * k];
            for kk in 0..k {
                let a_col = &a[kk * r..(kk + 1) * r];
                let mut acc = [0.0_f64; 4];
                for i in 0..r {
                    acc = madd4::<false>(a_col[i], g_col[i], acc);
                }
                for lane in 0..4 {
                    gb_col[kk][lane] += acc[lane];
                }
            }
        }
    }
}

impl ColumnRows {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn accumulate_4wide<const FMA: bool, const GRAD: bool>(
        &self,
        prec: [f64; 4],
        vals: &[[f64; 4]],
        adj: &mut [[f64; 4]],
        buf: &mut Vec<[f64; 4]>,
        res: &mut Vec<[f64; 4]>,
    ) -> [f64; 4] {
        let n = self.c.len();
        res.clear();
        res.reserve(n);
        for &ci in &self.c {
            res.push([ci; 4]);
        }
        for (atoms, k) in &self.columns {
            let z = read_index_4(atoms, vals, n, buf);
            match (z, k.operand()) {
                (Operand4::Slice(zs), Operand::Slice(ks)) => {
                    for ((r, &zi), &ki) in res.iter_mut().zip(zs).zip(ks) {
                        *r = madd4_scalar::<FMA>(ki, zi, *r);
                    }
                }
                (Operand4::Slice(zs), Operand::Same(kv)) => {
                    for (r, &zi) in res.iter_mut().zip(zs) {
                        *r = madd4_scalar::<FMA>(kv, zi, *r);
                    }
                }
                (Operand4::Same(zv), Operand::Slice(ks)) => {
                    for (r, &ki) in res.iter_mut().zip(ks) {
                        *r = madd4_scalar::<FMA>(ki, zv, *r);
                    }
                }
                (Operand4::Same(zv), Operand::Same(kv)) => {
                    let term = [kv * zv[0], kv * zv[1], kv * zv[2], kv * zv[3]];
                    for r in res.iter_mut() {
                        for l in 0..4 {
                            r[l] += term[l];
                        }
                    }
                }
            }
        }
        let mut s0 = [0.0_f64; 4];
        let mut s1 = [0.0_f64; 4];
        let (rc, rr) = res.as_chunks::<2>();
        for xr in rc {
            s0 = madd4::<FMA>(xr[0], xr[0], s0);
            s1 = madd4::<FMA>(xr[1], xr[1], s1);
        }
        for &r in rr {
            s0 = madd4::<FMA>(r, r, s0);
        }
        let rss = [s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]];
        if GRAD {
            let neg_prec = [-prec[0], -prec[1], -prec[2], -prec[3]];
            for r in res.iter_mut() {
                for l in 0..4 {
                    r[l] *= neg_prec[l];
                }
            }
            for (atoms, k) in &self.columns {
                scatter_add_4_scalar_k::<FMA>(atoms, adj, res, k.operand());
            }
        }
        rss
    }
}

impl DenseRows {
    /// 4-wide lockstep evaluation of `|q + R z|^2` reading `q` and upper-triangular `R` once
    /// across all 4 chains with zero horizontal reductions in the inner dot product.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn accumulate_4wide<const FMA: bool, const GRAD: bool>(
        &self,
        prec: [f64; 4],
        vals: &[[f64; 4]],
        adj: &mut [[f64; 4]],
        z_buf: &mut Vec<[f64; 4]>,
        back: &mut Vec<[f64; 4]>,
    ) -> [f64; 4] {
        let p = self.q.len();
        let z = slice_index_4(&self.atoms, vals, p, z_buf);
        if GRAD {
            back.clear();
            back.resize(p, [0.0; 4]);
        }
        let mut rss = [0.0_f64; 4];
        let neg_prec = [-prec[0], -prec[1], -prec[2], -prec[3]];
        for (i, &q) in self.q.iter().enumerate() {
            let row = &self.r[i * p + i..(i + 1) * p];
            let z_sub = &z[i..p];
            let mut acc0 = [q; 4];
            let mut acc1 = [0.0_f64; 4];
            let mut k = 0_usize;
            let len = row.len();
            while k + 2 <= len {
                acc0 = madd4_scalar::<FMA>(row[k], z_sub[k], acc0);
                acc1 = madd4_scalar::<FMA>(row[k + 1], z_sub[k + 1], acc1);
                k += 2;
            }
            if k < len {
                acc0 = madd4_scalar::<FMA>(row[k], z_sub[k], acc0);
            }
            let res = [
                acc0[0] + acc1[0],
                acc0[1] + acc1[1],
                acc0[2] + acc1[2],
                acc0[3] + acc1[3],
            ];
            rss = madd4::<FMA>(res, res, rss);
            if GRAD {
                let scale = [
                    neg_prec[0] * res[0],
                    neg_prec[1] * res[1],
                    neg_prec[2] * res[2],
                    neg_prec[3] * res[3],
                ];
                let b_sub = &mut back[i..p];
                for (bk, &rk) in b_sub.iter_mut().zip(row) {
                    *bk = madd4_scalar::<FMA>(rk, scale, *bk);
                }
            }
        }
        if GRAD {
            scatter_add_4_scalar_k::<FMA>(&self.atoms, adj, back, Operand::Same(1.0));
        }
        rss
    }
}

impl Program {
    /// Returns `true` iff every batch in this program can execute on the native 4-wide path
    /// without needing conditional-branch or masked-select scalar fallback.
    fn supports_native_4wide(&self) -> bool {
        if self.has_select_batch {
            return false;
        }
        for batch in &self.batches {
            match &batch.op {
                Op::CondBranchBatch { .. } | Op::SelectBatch { .. } => return false,
                Op::Map(m, _) | Op::Map2(m, _, _) => {
                    if matches!(
                        **m,
                        ArrayMap::CondBranch(_)
                            | ArrayMap::CondBranchBatch { .. }
                            | ArrayMap::SelectBatch { .. }
                            | ArrayMap::CirculantWhiten(_)
                    ) {
                        return false;
                    }
                }
                Op::Un(_, _) | Op::Tanh(_) | Op::Bin(_, _, _) | Op::Steps(_) => {}
            }
        }
        true
    }

    fn prepare_4wide(&self, sc: &mut DensityScratch4Wide) -> bool {
        if sc.bound_program_id == self.id {
            return sc.bound_supports_4wide;
        }
        let supports = self.supports_native_4wide();
        sc.bound_program_id = self.id;
        sc.bound_supports_4wide = supports;
        if !supports {
            return false;
        }
        sc.vals.resize(self.n_vals, [0.0; 4]);
        sc.aux.resize(self.n_aux, [0.0; 4]);
        for (dst, &c) in sc.vals[self.n_slots..][..self.constants.len()]
            .iter_mut()
            .zip(&self.constants)
        {
            *dst = [c; 4];
        }
        true
    }

    fn clear_adjoints_4wide(&self, sc: &mut DensityScratch4Wide) {
        if sc.adj.len() == self.n_vals {
            sc.adj.fill([0.0; 4]);
        } else {
            sc.adj.clear();
            sc.adj.resize(self.n_vals, [0.0; 4]);
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn run_4wide_impl<const FMA: bool, const GRAD: bool>(&self, sc: &mut DensityScratch4Wide) {
        let DensityScratch4Wide {
            vals,
            aux,
            ta,
            tb,
            fb_x,
            fb_out,
            fb_work,
            chol_inv_diag,
            ..
        } = sc;
        for batch in &self.batches {
            let n = batch.n;
            let (done, rest) = vals.split_at_mut(batch.out);
            let out = &mut rest[..n];
            match &batch.op {
                Op::Un(op, a) => {
                    let a_sl = slice_index_4(a, done, n, ta);
                    let a_flat = a_sl.as_flattened();
                    let out_flat = out.as_flattened_mut();
                    match op {
                        UnOp::Exp => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_exp_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::Ln => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_ln_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::Ln1p => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_ln1p_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::Log1pSq => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_log1p_sq_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::Softplus => {
                            let aux_flat = aux[batch.aux..batch.aux + n].as_flattened_mut();
                            softplus_with_subnormal_tail::<FMA>(a_flat, out_flat, aux_flat);
                        }
                        UnOp::Sigmoid => {
                            let aux_flat = aux[batch.aux..batch.aux + n].as_flattened_mut();
                            sigmoid_with_subnormal_tail::<FMA>(a_flat, out_flat, aux_flat);
                        }
                        UnOp::Neg => {
                            for (o, &x) in out_flat.iter_mut().zip(a_flat) {
                                *o = -x;
                            }
                        }
                        UnOp::Abs => {
                            for (o, &x) in out_flat.iter_mut().zip(a_flat) {
                                *o = x.abs();
                            }
                        }
                        UnOp::Square => {
                            for (o, &x) in out_flat.iter_mut().zip(a_flat) {
                                *o = x * x;
                            }
                        }
                        UnOp::Sqrt => {
                            for (o, &x) in out_flat.iter_mut().zip(a_flat) {
                                *o = x.sqrt();
                            }
                        }
                        UnOp::Recip => {
                            for (o, &x) in out_flat.iter_mut().zip(a_flat) {
                                *o = 1.0 / x;
                            }
                        }
                        UnOp::NormalLcdf => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_normal_lcdf_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::NormalLccdf => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_normal_lccdf_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::Erf => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_erf_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::Lgamma => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_lgamma_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::Expm1 => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe { vmath_expm1_inlined::<FMA>(a_flat, out_flat) };
                        }
                        UnOp::AssertPosFinite => {
                            for (o, &x) in out_flat.iter_mut().zip(a_flat) {
                                *o = if x > 0.0 && x.is_finite() {
                                    0.0
                                } else {
                                    f64::NAN
                                };
                            }
                        }
                        _ => {
                            for (o, x) in out_flat.iter_mut().zip(a_flat) {
                                *o = apply_un(*op, x);
                            }
                        }
                    }
                }
                Op::Tanh(a) => {
                    let a_sl = slice_index_4(a, done, n, ta);
                    // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                    unsafe {
                        vmath_tanh_inlined::<FMA>(a_sl.as_flattened(), out.as_flattened_mut());
                    }
                }
                Op::Bin(BinOp::LogDiffExp, a, b) => {
                    let a_sl = slice_index_4(a, done, n, ta);
                    let b_sl = slice_index_4(b, done, n, tb);
                    // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                    unsafe {
                        vmath_log_diff_exp_inlined::<FMA>(
                            a_sl.as_flattened(),
                            b_sl.as_flattened(),
                            out.as_flattened_mut(),
                        );
                    }
                }
                Op::Bin(BinOp::LogAddExp, a, b) => {
                    let a_sl = slice_index_4(a, done, n, ta);
                    let b_sl = slice_index_4(b, done, n, tb);
                    let (da, db) = aux[batch.aux..batch.aux + 2 * n].split_at_mut(n);
                    // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                    unsafe {
                        vmath_log_add_exp_inlined::<FMA>(
                            a_sl.as_flattened(),
                            b_sl.as_flattened(),
                            out.as_flattened_mut(),
                            da.as_flattened_mut(),
                            db.as_flattened_mut(),
                        );
                    }
                }
                Op::Bin(op, a, b) => {
                    let oa = read_index_4(a, done, n, ta);
                    let ob = read_index_4(b, done, n, tb);
                    match (oa, ob) {
                        (Operand4::Slice(xs), Operand4::Slice(ys)) => {
                            let xf = xs.as_flattened();
                            let yf = ys.as_flattened();
                            let of = out.as_flattened_mut();
                            match op {
                                BinOp::Add => {
                                    for ((o, &x), &y) in of.iter_mut().zip(xf).zip(yf) {
                                        *o = x + y;
                                    }
                                }
                                BinOp::Sub => {
                                    for ((o, &x), &y) in of.iter_mut().zip(xf).zip(yf) {
                                        *o = x - y;
                                    }
                                }
                                BinOp::Mul => {
                                    for ((o, &x), &y) in of.iter_mut().zip(xf).zip(yf) {
                                        *o = x * y;
                                    }
                                }
                                BinOp::Div => {
                                    for ((o, &x), &y) in of.iter_mut().zip(xf).zip(yf) {
                                        *o = x / y;
                                    }
                                }
                                BinOp::Log1pSqDiv => {
                                    // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                                    unsafe {
                                        vmath_log1p_sq_div_inlined::<FMA>(
                                            Operand::Slice(xf),
                                            Operand::Slice(yf),
                                            of,
                                        );
                                    }
                                }
                                _ => {
                                    for ((o, &x), &y) in of.iter_mut().zip(xf).zip(yf) {
                                        *o = apply_bin(*op, x, y);
                                    }
                                }
                            }
                        }
                        (Operand4::Slice(xs), Operand4::Same(yv)) => match op {
                            BinOp::Add => {
                                for (o, &x) in out.iter_mut().zip(xs) {
                                    for l in 0..4 {
                                        o[l] = x[l] + yv[l];
                                    }
                                }
                            }
                            BinOp::Sub => {
                                for (o, &x) in out.iter_mut().zip(xs) {
                                    for l in 0..4 {
                                        o[l] = x[l] - yv[l];
                                    }
                                }
                            }
                            BinOp::Mul => {
                                for (o, &x) in out.iter_mut().zip(xs) {
                                    for l in 0..4 {
                                        o[l] = x[l] * yv[l];
                                    }
                                }
                            }
                            BinOp::Div => {
                                for (o, &x) in out.iter_mut().zip(xs) {
                                    for l in 0..4 {
                                        o[l] = x[l] / yv[l];
                                    }
                                }
                            }
                            _ => {
                                for (o, &x) in out.iter_mut().zip(xs) {
                                    for l in 0..4 {
                                        o[l] = apply_bin(*op, x[l], yv[l]);
                                    }
                                }
                            }
                        },
                        (Operand4::Same(xv), Operand4::Slice(ys)) => match op {
                            BinOp::Add => {
                                for (o, &y) in out.iter_mut().zip(ys) {
                                    for l in 0..4 {
                                        o[l] = xv[l] + y[l];
                                    }
                                }
                            }
                            BinOp::Sub => {
                                for (o, &y) in out.iter_mut().zip(ys) {
                                    for l in 0..4 {
                                        o[l] = xv[l] - y[l];
                                    }
                                }
                            }
                            BinOp::Mul => {
                                for (o, &y) in out.iter_mut().zip(ys) {
                                    for l in 0..4 {
                                        o[l] = xv[l] * y[l];
                                    }
                                }
                            }
                            BinOp::Div => {
                                for (o, &y) in out.iter_mut().zip(ys) {
                                    for l in 0..4 {
                                        o[l] = xv[l] / y[l];
                                    }
                                }
                            }
                            _ => {
                                for (o, &y) in out.iter_mut().zip(ys) {
                                    for l in 0..4 {
                                        o[l] = apply_bin(*op, xv[l], y[l]);
                                    }
                                }
                            }
                        },
                        (Operand4::Same(xv), Operand4::Same(yv)) => {
                            let mut v = [0.0_f64; 4];
                            for l in 0..4 {
                                v[l] = apply_bin(*op, xv[l], yv[l]);
                            }
                            out.fill(v);
                        }
                    }
                }
                Op::Steps(steps) => {
                    for (at, s) in (batch.out..).zip(steps) {
                        let a = vals[s.a as usize];
                        let res = match s.op {
                            OpKind::Un(op) => [
                                apply_un(op, &a[0]),
                                apply_un(op, &a[1]),
                                apply_un(op, &a[2]),
                                apply_un(op, &a[3]),
                            ],
                            OpKind::Tanh => [a[0].tanh(), a[1].tanh(), a[2].tanh(), a[3].tanh()],
                            OpKind::Bin(op) => {
                                let b = vals[s.b as usize];
                                [
                                    apply_bin(op, a[0], b[0]),
                                    apply_bin(op, a[1], b[1]),
                                    apply_bin(op, a[2], b[2]),
                                    apply_bin(op, a[3], b[3]),
                                ]
                            }
                        };
                        vals[at] = res;
                    }
                }
                Op::Map(map, args) => {
                    let x = slice_index_4(args, done, map.n_in(), ta);
                    match &**map {
                        ArrayMap::ConstMatMul { m, c: 1 } => {
                            const_matmul_4wide_forward::<FMA>(m, x, out);
                        }
                        ArrayMap::Cholesky { n: cn } => {
                            cholesky_4wide_forward::<FMA>(*cn, x, out, chol_inv_diag);
                        }
                        ArrayMap::SparseRows(sr) => {
                            sr.forward_4wide(x, out);
                        }
                        ArrayMap::MatMul { r, k, c, .. } => {
                            let (a_m, b_m) = x.split_at(r * k);
                            matmul_4wide_forward::<FMA>(*r, *k, *c, a_m, b_m, out);
                        }
                        ArrayMap::SolveLower { n: sn } => {
                            let (l_m, b_m) = x.split_at(packed(*sn, 0));
                            solve_lower_4wide_forward::<FMA>(*sn, l_m, b_m, out);
                        }
                        _ => {
                            let nin = map.n_in();
                            let nout = map.n_out();
                            let nw = map.n_work();
                            fb_x.resize(nin, 0.0);
                            fb_out.resize(nout, 0.0);
                            fb_work.resize(nw, 0.0);
                            for lane in 0..4 {
                                for i in 0..nin {
                                    fb_x[i] = x[i][lane];
                                }
                                map.forward_mode::<GRAD>(
                                    &fb_x[..nin],
                                    &mut fb_out[..nout],
                                    &mut fb_work[..nw],
                                );
                                for i in 0..nout {
                                    out[i][lane] = fb_out[i];
                                }
                                for i in 0..nw {
                                    aux[batch.aux + i][lane] = fb_work[i];
                                }
                            }
                        }
                    }
                }
                Op::Map2(map, a, b) => {
                    let (na, nb) = map.pair_lens().expect("Map2 requires a pair ArrayMap");
                    let xa = slice_index_4(a, done, na, ta);
                    let xb = slice_index_4(b, done, nb, tb);
                    match &**map {
                        ArrayMap::MatMul { r, k, c, .. } => {
                            matmul_4wide_forward::<FMA>(*r, *k, *c, xa, xb, out);
                        }
                        ArrayMap::SolveLower { n: sn } => {
                            solve_lower_4wide_forward::<FMA>(*sn, xa, xb, out);
                        }
                        ArrayMap::HypotBatch { .. } => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe {
                                vmath_hypot_inlined::<FMA>(
                                    xa.as_flattened(),
                                    xb.as_flattened(),
                                    out.as_flattened_mut(),
                                );
                            }
                        }
                        _ => {
                            let nout = map.n_out();
                            let nw = map.n_work();
                            fb_x.resize(na + nb, 0.0);
                            fb_out.resize(nout, 0.0);
                            fb_work.resize(nw, 0.0);
                            for lane in 0..4 {
                                for i in 0..na {
                                    fb_x[i] = xa[i][lane];
                                }
                                for i in 0..nb {
                                    fb_x[na + i] = xb[i][lane];
                                }
                                map.forward_pair(
                                    &fb_x[..na],
                                    &fb_x[na..na + nb],
                                    &mut fb_out[..nout],
                                    &mut fb_work[..nw],
                                );
                                for i in 0..nout {
                                    out[i][lane] = fb_out[i];
                                }
                                for i in 0..nw {
                                    aux[batch.aux + i][lane] = fb_work[i];
                                }
                            }
                        }
                    }
                }
                Op::SelectBatch { .. } | Op::CondBranchBatch { .. } => {
                    unreachable!("checked by supports_native_4wide before entering run_4wide_impl");
                }
            }
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn reverse_4wide_impl<const FMA: bool>(&self, sc: &mut DensityScratch4Wide) {
        let DensityScratch4Wide {
            vals,
            adj,
            aux,
            ta,
            tb,
            tc,
            fb_x,
            fb_out,
            fb_work,
            fb_gout,
            fb_gin,
            ..
        } = sc;
        let constants = self.n_slots..self.n_slots + self.constants.len();
        let active = |i: &Index, len: usize| !i.is_all_constants(len, &constants);
        for batch in self.batches.iter().rev() {
            let n = batch.n;
            let (done, rest) = adj.split_at_mut(batch.out);
            let g = &mut rest[..n];
            let out = &vals[batch.out..batch.out + n];
            let one = Operand::Same(1.0);
            match &batch.op {
                Op::Un(UnOp::Exp, a) => {
                    scatter_add_4_vec::<FMA>(a, done, g, Operand4::Slice(out));
                }
                Op::Un(UnOp::Softplus | UnOp::Sigmoid, a) => {
                    scatter_add_4_vec::<FMA>(
                        a,
                        done,
                        g,
                        Operand4::Slice(&aux[batch.aux..batch.aux + n]),
                    );
                }
                Op::Un(UnOp::Neg, a) => {
                    scatter_add_4_scalar_k::<FMA>(a, done, g, Operand::Same(-1.0));
                }
                Op::Un(UnOp::Square, a) => {
                    if let Index::Run(s) = a {
                        vmath::add_square_grad_inlined::<FMA>(
                            done[*s..*s + n].as_flattened_mut(),
                            g.as_flattened(),
                            vals[*s..*s + n].as_flattened(),
                        );
                    } else {
                        let x = slice_index_4(a, vals, n, ta);
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        for (d, &xi) in tb.iter_mut().zip(x) {
                            for l in 0..4 {
                                d[l] = xi[l] + xi[l];
                            }
                        }
                        scatter_add_4_vec::<FMA>(a, done, g, Operand4::Slice(tb));
                    }
                }
                Op::Un(UnOp::Ln, a) => match a {
                    Index::Run(s) => {
                        vmath::add_ln_grad_inlined::<FMA>(
                            done[*s..*s + n].as_flattened_mut(),
                            g.as_flattened(),
                            vals[*s..*s + n].as_flattened(),
                        );
                    }
                    Index::Same(i) => {
                        let xv = vals[*i];
                        let mut acc = [0.0_f64; 4];
                        for gi in &*g {
                            for l in 0..4 {
                                if gi[l] != 0.0 {
                                    acc[l] += gi[l] / xv[l];
                                }
                            }
                        }
                        for l in 0..4 {
                            done[*i][l] += acc[l];
                        }
                    }
                    Index::List(ids) => {
                        for (&id, gi) in ids.iter().zip(&*g) {
                            let idx = id as usize;
                            let xv = vals[idx];
                            for l in 0..4 {
                                if gi[l] != 0.0 {
                                    done[idx][l] += gi[l] / xv[l];
                                }
                            }
                        }
                    }
                },
                Op::Un(UnOp::Recip, a) => {
                    if let Index::Run(s) = a {
                        vmath::add_recip_grad_inlined::<FMA>(
                            done[*s..*s + n].as_flattened_mut(),
                            g.as_flattened(),
                            out.as_flattened(),
                        );
                    } else {
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        for ((d, gi), vi) in tb.iter_mut().zip(&*g).zip(out) {
                            for l in 0..4 {
                                d[l] = if gi[l] == 0.0 {
                                    0.0
                                } else {
                                    -(gi[l] * vi[l] * vi[l])
                                };
                            }
                        }
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(UnOp::Sqrt, a) => {
                    if let Index::Run(s) = a {
                        vmath::add_sqrt_grad_inlined::<FMA>(
                            done[*s..*s + n].as_flattened_mut(),
                            g.as_flattened(),
                            out.as_flattened(),
                        );
                    } else {
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        for ((d, gi), vi) in tb.iter_mut().zip(&*g).zip(out) {
                            for l in 0..4 {
                                d[l] = if gi[l] == 0.0 || vi[l] == 0.0 {
                                    0.0
                                } else {
                                    (0.5 * gi[l]) / vi[l]
                                };
                            }
                        }
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(UnOp::NormalLcdf, a) => {
                    if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_normal_lcdf_grad_inlined::<FMA>(
                                done[*s..*s + n].as_flattened_mut(),
                                g.as_flattened(),
                                vals[*s..*s + n].as_flattened(),
                                out.as_flattened(),
                            );
                        }
                    } else {
                        let x = slice_index_4(a, vals, n, ta);
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_normal_lcdf_grad_inlined::<FMA>(
                                tb.as_flattened_mut(),
                                g.as_flattened(),
                                x.as_flattened(),
                                out.as_flattened(),
                            );
                        }
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(UnOp::NormalLccdf, a) => {
                    if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_normal_lccdf_grad_inlined::<FMA>(
                                done[*s..*s + n].as_flattened_mut(),
                                g.as_flattened(),
                                vals[*s..*s + n].as_flattened(),
                                out.as_flattened(),
                            );
                        }
                    } else {
                        let x = slice_index_4(a, vals, n, ta);
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_normal_lccdf_grad_inlined::<FMA>(
                                tb.as_flattened_mut(),
                                g.as_flattened(),
                                x.as_flattened(),
                                out.as_flattened(),
                            );
                        }
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(UnOp::Erf, a) => {
                    if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_erf_grad_inlined::<FMA>(
                                done[*s..*s + n].as_flattened_mut(),
                                g.as_flattened(),
                                vals[*s..*s + n].as_flattened(),
                            );
                        }
                    } else {
                        let x = slice_index_4(a, vals, n, ta);
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_erf_grad_inlined::<FMA>(
                                tb.as_flattened_mut(),
                                g.as_flattened(),
                                x.as_flattened(),
                            );
                        }
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(UnOp::Lgamma, a) => {
                    if let Index::Run(s) = a {
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_lgamma_grad_inlined::<FMA>(
                                done[*s..*s + n].as_flattened_mut(),
                                g.as_flattened(),
                                vals[*s..*s + n].as_flattened(),
                            );
                        }
                    } else {
                        let x = slice_index_4(a, vals, n, ta);
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                        unsafe {
                            vmath_add_lgamma_grad_inlined::<FMA>(
                                tb.as_flattened_mut(),
                                g.as_flattened(),
                                x.as_flattened(),
                            );
                        }
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(UnOp::Log1pSq, a) => {
                    if let Index::Run(s) = a {
                        vmath::add_log1p_sq_grad_inlined::<FMA>(
                            done[*s..*s + n].as_flattened_mut(),
                            g.as_flattened(),
                            vals[*s..*s + n].as_flattened(),
                        );
                    } else {
                        let x = slice_index_4(a, vals, n, ta);
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        vmath::add_log1p_sq_grad_inlined::<FMA>(
                            tb.as_flattened_mut(),
                            g.as_flattened(),
                            x.as_flattened(),
                        );
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(UnOp::AssertPosFinite, a) => {
                    // Derivative is identically 0 whenever forward succeeded (`x > 0 && finite`).
                    if out.as_flattened().iter().any(|v| !v.is_finite()) {
                        let x = slice_index_4(a, vals, n, ta);
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        for (((d, &xi), &vi), &gi) in tb.iter_mut().zip(x).zip(out).zip(&*g) {
                            for l in 0..4 {
                                d[l] = if gi[l] == 0.0 || vi[l].is_finite() {
                                    0.0
                                } else {
                                    un_derivative(UnOp::AssertPosFinite, xi[l], vi[l])
                                };
                            }
                        }
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                }
                Op::Un(op, a) => {
                    let x = slice_index_4(a, vals, n, ta);
                    tb.clear();
                    tb.resize(n, [0.0; 4]);
                    for (((d, &xi), &vi), &gi) in tb.iter_mut().zip(x).zip(out).zip(&*g) {
                        for l in 0..4 {
                            d[l] = if gi[l] == 0.0 {
                                0.0
                            } else {
                                un_derivative(*op, xi[l], vi[l])
                            };
                        }
                    }
                    scatter_add_4_vec::<FMA>(a, done, g, Operand4::Slice(tb));
                }
                Op::Tanh(a) => {
                    if let Index::Run(s) = a {
                        vmath::add_tanh_grad_inlined::<FMA>(
                            done[*s..*s + n].as_flattened_mut(),
                            g.as_flattened(),
                            out.as_flattened(),
                        );
                    } else {
                        tb.clear();
                        tb.resize(n, [0.0; 4]);
                        for (d, &ti) in tb.iter_mut().zip(out) {
                            for l in 0..4 {
                                d[l] = madd_fma::<FMA>(-ti[l], ti[l], 1.0);
                            }
                        }
                        scatter_add_4_vec::<FMA>(a, done, g, Operand4::Slice(tb));
                    }
                }
                Op::Bin(op @ (BinOp::Add | BinOp::Sub), a, b) => {
                    if active(a, n) {
                        scatter_add_4_scalar_k::<FMA>(a, done, g, one);
                    }
                    if active(b, n) {
                        let sign = if *op == BinOp::Add { 1.0 } else { -1.0 };
                        scatter_add_4_scalar_k::<FMA>(b, done, g, Operand::Same(sign));
                    }
                }
                Op::Bin(BinOp::Mul, a, b) => {
                    if active(a, n) {
                        let bv = read_index_4(b, vals, n, ta);
                        scatter_add_4_vec::<FMA>(a, done, g, bv);
                    }
                    if active(b, n) {
                        let av = read_index_4(a, vals, n, ta);
                        scatter_add_4_vec::<FMA>(b, done, g, av);
                    }
                }
                Op::Bin(BinOp::Div, a, b) => {
                    let act_a = active(a, n);
                    let act_b = active(b, n);
                    if self.hoist_inv_div
                        && let Index::Same(bi) = b
                    {
                        let bv = vals[*bi];
                        let mut inv_y = [0.0_f64; 4];
                        let mut lane_safe = [false; 4];
                        let mut any_unsafe = false;
                        for l in 0..4 {
                            let yv = bv[l];
                            let inv = 1.0 / yv;
                            if yv.is_normal() && inv.is_normal() {
                                let lim = f64::MAX / inv.abs();
                                let ok = inv.abs() <= 1.0
                                    || g.iter().all(|gi| !gi[l].is_finite() || gi[l].abs() < lim);
                                if ok {
                                    inv_y[l] = inv;
                                    lane_safe[l] = true;
                                } else {
                                    any_unsafe = true;
                                }
                            } else {
                                any_unsafe = true;
                            }
                        }
                        if act_a {
                            // Mask unsafe lanes to 0.0 so safe lanes remain bit-for-bit identical.
                            scatter_add_4_vec::<FMA>(a, done, g, Operand4::Same(inv_y));
                            if any_unsafe {
                                for l in 0..4 {
                                    if !lane_safe[l] {
                                        let yv = bv[l];
                                        match a {
                                            Index::Run(s) => {
                                                for (k_i, gi) in g.iter().enumerate() {
                                                    done[*s + k_i][l] += gi[l] / yv;
                                                }
                                            }
                                            Index::Same(i) => {
                                                let mut acc = 0.0;
                                                for gi in &*g {
                                                    acc += gi[l] / yv;
                                                }
                                                done[*i][l] += acc;
                                            }
                                            Index::List(ids) => {
                                                for (&id, gi) in ids.iter().zip(&*g) {
                                                    done[id as usize][l] += gi[l] / yv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if act_b {
                            let mut acc = [0.0_f64; 4];
                            for (&gi, &oi) in g.iter().zip(out) {
                                let scaled = [
                                    gi[0] * inv_y[0],
                                    gi[1] * inv_y[1],
                                    gi[2] * inv_y[2],
                                    gi[3] * inv_y[3],
                                ];
                                acc = madd4::<FMA>(scaled, oi, acc);
                            }
                            for l in 0..4 {
                                if lane_safe[l] && acc[l].is_finite() {
                                    done[*bi][l] -= acc[l];
                                } else {
                                    let yv = bv[l];
                                    let inv = 1.0 / yv;
                                    let mut sum = 0.0_f64;
                                    for (&gi, &oi) in g.iter().zip(out) {
                                        let g_l = gi[l];
                                        let o_l = oi[l];
                                        if g_l == 0.0 {
                                            continue;
                                        }
                                        let mut t = g_l * inv;
                                        if !t.is_finite() && g_l.is_finite() {
                                            t = g_l / yv;
                                        }
                                        let mut prod = t * o_l;
                                        if !prod.is_finite() && g_l.is_finite() && o_l.is_finite() {
                                            let alt = g_l * (o_l / yv);
                                            prod = if alt.is_finite() {
                                                alt
                                            } else {
                                                (g_l / yv) * o_l
                                            };
                                        }
                                        sum += prod;
                                    }
                                    done[*bi][l] -= sum;
                                }
                            }
                        }
                        continue;
                    }
                    let y = read_index_4(b, vals, n, ta);
                    tb.resize(n, [0.0; 4]);
                    match y {
                        Operand4::Slice(ys) => {
                            for ((t, &gi), &yi) in tb.iter_mut().zip(&*g).zip(ys) {
                                for l in 0..4 {
                                    t[l] = gi[l] / yi[l];
                                }
                            }
                        }
                        Operand4::Same(yv) => {
                            for (t, &gi) in tb.iter_mut().zip(&*g) {
                                for l in 0..4 {
                                    t[l] = gi[l] / yv[l];
                                }
                            }
                        }
                    }
                    if act_a {
                        scatter_add_4_scalar_k::<FMA>(a, done, tb, one);
                    }
                    if act_b {
                        for t in tb.iter_mut() {
                            for l in 0..4 {
                                t[l] = -t[l];
                            }
                        }
                        scatter_add_4_vec::<FMA>(b, done, tb, Operand4::Slice(out));
                    }
                }
                Op::Bin(BinOp::LogDiffExp, a, b) => {
                    tb.resize(n, [0.0; 4]);
                    let x = slice_index_4(a, vals, n, ta);
                    let y = slice_index_4(b, vals, n, tc);
                    // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                    unsafe {
                        vmath_log_diff_exp_da_inlined::<FMA>(
                            x.as_flattened(),
                            y.as_flattened(),
                            tb.as_flattened_mut(),
                        );
                    }
                    if active(a, n) {
                        scatter_add_4_vec::<FMA>(a, done, g, Operand4::Slice(tb));
                    }
                    if active(b, n) {
                        for t in tb.iter_mut() {
                            for l in 0..4 {
                                t[l] = 1.0 - t[l];
                            }
                        }
                        scatter_add_4_vec::<FMA>(b, done, g, Operand4::Slice(tb));
                    }
                }
                Op::Bin(BinOp::LogAddExp, a, b) => {
                    let (da, db) = aux[batch.aux..batch.aux + 2 * n].split_at(n);
                    scatter_add_4_vec::<FMA>(a, done, g, Operand4::Slice(da));
                    scatter_add_4_vec::<FMA>(b, done, g, Operand4::Slice(db));
                }
                Op::Bin(op, a, b) => {
                    let x = slice_index_4(a, vals, n, ta);
                    let y = slice_index_4(b, vals, n, tc);
                    tb.clear();
                    tb.resize(n, [0.0; 4]);
                    let act_a = active(a, n);
                    let act_b = active(b, n);
                    if act_a {
                        for ((t, &xi), &yi) in tb.iter_mut().zip(x).zip(y) {
                            for l in 0..4 {
                                t[l] = bin_derivatives(*op, xi[l], yi[l]).0;
                            }
                        }
                        scatter_add_4_vec::<FMA>(a, done, g, Operand4::Slice(tb));
                    }
                    if act_b {
                        for ((t, &xi), &yi) in tb.iter_mut().zip(x).zip(y) {
                            for l in 0..4 {
                                t[l] = bin_derivatives(*op, xi[l], yi[l]).1;
                            }
                        }
                        scatter_add_4_vec::<FMA>(b, done, g, Operand4::Slice(tb));
                    }
                }
                Op::Steps(steps) => {
                    for (at, s) in (batch.out..batch.out + n).zip(steps).rev() {
                        let gv = adj[at];
                        if gv.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        let av = vals[s.a as usize];
                        let out_v = vals[at];
                        match s.op {
                            OpKind::Un(op) => {
                                let dst = &mut adj[s.a as usize];
                                for l in 0..4 {
                                    if gv[l] != 0.0 {
                                        dst[l] += gv[l] * un_derivative(op, av[l], out_v[l]);
                                    }
                                }
                            }
                            OpKind::Tanh => {
                                let dst = &mut adj[s.a as usize];
                                for l in 0..4 {
                                    if gv[l] != 0.0 {
                                        dst[l] += gv[l] * madd_fma::<FMA>(-out_v[l], out_v[l], 1.0);
                                    }
                                }
                            }
                            OpKind::Bin(BinOp::Div) => {
                                // Scale `gv` by `1 / b` before multiplying by `out_v = a / b`
                                // so tiny denominators do not overflow `(a / b) / b`.
                                let bv = vals[s.b as usize];
                                let mut da = [0.0_f64; 4];
                                let mut db = [0.0_f64; 4];
                                for l in 0..4 {
                                    if gv[l] != 0.0 {
                                        let t = gv[l] / bv[l];
                                        da[l] = t;
                                        db[l] = -t * out_v[l];
                                    }
                                }
                                let dst_a = &mut adj[s.a as usize];
                                for l in 0..4 {
                                    dst_a[l] += da[l];
                                }
                                let dst_b = &mut adj[s.b as usize];
                                for l in 0..4 {
                                    dst_b[l] += db[l];
                                }
                            }
                            OpKind::Bin(op) => {
                                let bv = vals[s.b as usize];
                                let mut da = [0.0_f64; 4];
                                let mut db = [0.0_f64; 4];
                                for l in 0..4 {
                                    if gv[l] != 0.0 {
                                        let (d0, d1) = bin_derivatives(op, av[l], bv[l]);
                                        da[l] = gv[l] * d0;
                                        db[l] = gv[l] * d1;
                                    }
                                }
                                let dst_a = &mut adj[s.a as usize];
                                for l in 0..4 {
                                    dst_a[l] += da[l];
                                }
                                let dst_b = &mut adj[s.b as usize];
                                for l in 0..4 {
                                    dst_b[l] += db[l];
                                }
                            }
                        }
                    }
                }
                Op::Map(map, args) => {
                    if g.as_flattened().iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let n_in = map.n_in();
                    let x = slice_index_4(args, vals, n_in, ta);
                    let mut run_vjp = |g_in: &mut [[f64; 4]], g_out: &mut [[f64; 4]]| match &**map {
                        ArrayMap::ConstMatMul { m, c: 1 } => {
                            const_matmul_4wide_vjp::<FMA>(m, g_out, g_in);
                        }
                        ArrayMap::Cholesky { n: cn } => {
                            cholesky_4wide_vjp::<FMA>(*cn, out, g_out, g_in);
                        }
                        ArrayMap::SparseRows(sr) => {
                            sr.vjp_4wide(g_out, g_in);
                        }
                        ArrayMap::MatMul { r, k, c, active } => {
                            let (a_m, b_m) = x.split_at(r * k);
                            let (ga, gb) = g_in.split_at_mut(r * k);
                            matmul_4wide_vjp::<FMA>(*r, *k, *c, *active, a_m, b_m, g_out, ga, gb);
                        }
                        ArrayMap::SolveLower { n: sn } => {
                            let p = packed(*sn, 0);
                            let (l_m, _) = x.split_at(p);
                            let (gl, gb) = g_in.split_at_mut(p);
                            solve_lower_4wide_vjp::<FMA>(*sn, l_m, out, g_out, gl, gb);
                        }
                        _ => {
                            let nout = map.n_out();
                            let nw = map.n_work();
                            fb_x.resize(n_in, 0.0);
                            fb_out.resize(nout, 0.0);
                            fb_work.resize(nw, 0.0);
                            fb_gout.resize(nout, 0.0);
                            fb_gin.resize(n_in, 0.0);
                            for lane in 0..4 {
                                for i in 0..n_in {
                                    fb_x[i] = x[i][lane];
                                }
                                for i in 0..nout {
                                    fb_out[i] = out[i][lane];
                                    fb_gout[i] = g_out[i][lane];
                                }
                                for i in 0..nw {
                                    fb_work[i] = aux[batch.aux + i][lane];
                                }
                                fb_gin[..n_in].fill(0.0);
                                map.vjp(
                                    &fb_x[..n_in],
                                    &fb_out[..nout],
                                    &mut fb_work[..nw],
                                    &mut fb_gout[..nout],
                                    &mut fb_gin[..n_in],
                                );
                                for i in 0..n_in {
                                    g_in[i][lane] += fb_gin[i];
                                }
                            }
                        }
                    };
                    if let Index::Run(s) = args {
                        run_vjp(&mut done[*s..*s + n_in], g);
                    } else {
                        tb.clear();
                        tb.resize(n_in, [0.0; 4]);
                        run_vjp(tb, g);
                        scatter_add_4_scalar_k::<FMA>(args, done, tb, one);
                    }
                }
                Op::Map2(map, a, b) => {
                    if g.as_flattened().iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let (na, nb) = map.pair_lens().expect("Map2 requires a pair ArrayMap");
                    let xa = slice_index_4(a, vals, na, ta);
                    let xb = slice_index_4(b, vals, nb, tb);
                    tc.clear();
                    tc.resize(na + nb, [0.0; 4]);
                    let (ga, gb) = tc.split_at_mut(na);
                    match &**map {
                        ArrayMap::MatMul { r, k, c, active } => {
                            matmul_4wide_vjp::<FMA>(*r, *k, *c, *active, xa, xb, g, ga, gb);
                        }
                        ArrayMap::SolveLower { n: sn } => {
                            solve_lower_4wide_vjp::<FMA>(*sn, xa, out, g, ga, gb);
                        }
                        ArrayMap::HypotBatch { .. } => {
                            // SAFETY: `FMA == true` only under `#[target_feature(enable = "avx2,fma")]`.
                            unsafe {
                                vmath_hypot_grad_inlined::<FMA>(
                                    xa.as_flattened(),
                                    xb.as_flattened(),
                                    out.as_flattened(),
                                    g.as_flattened(),
                                    ga.as_flattened_mut(),
                                    gb.as_flattened_mut(),
                                );
                            }
                        }
                        _ => {
                            let nout = map.n_out();
                            let nw = map.n_work();
                            fb_x.resize(na + nb, 0.0);
                            fb_out.resize(nout, 0.0);
                            fb_work.resize(nw, 0.0);
                            fb_gout.resize(nout, 0.0);
                            fb_gin.resize(na + nb, 0.0);
                            for lane in 0..4 {
                                for i in 0..na {
                                    fb_x[i] = xa[i][lane];
                                }
                                for i in 0..nb {
                                    fb_x[na + i] = xb[i][lane];
                                }
                                for i in 0..nout {
                                    fb_out[i] = out[i][lane];
                                    fb_gout[i] = g[i][lane];
                                }
                                for i in 0..nw {
                                    fb_work[i] = aux[batch.aux + i][lane];
                                }
                                fb_gin[..na + nb].fill(0.0);
                                let (fga, fgb) = fb_gin[..na + nb].split_at_mut(na);
                                map.vjp_pair(
                                    &fb_x[..na],
                                    &fb_x[na..na + nb],
                                    &fb_out[..nout],
                                    &mut fb_work[..nw],
                                    &mut fb_gout[..nout],
                                    fga,
                                    fgb,
                                );
                                for i in 0..na {
                                    ga[i][lane] += fb_gin[i];
                                }
                                for i in 0..nb {
                                    gb[i][lane] += fb_gin[na + i];
                                }
                            }
                        }
                    }
                    if active(a, na) {
                        scatter_add_4_scalar_k::<FMA>(a, done, ga, one);
                    }
                    if active(b, nb) {
                        scatter_add_4_scalar_k::<FMA>(b, done, gb, one);
                    }
                }
                Op::SelectBatch { .. } | Op::CondBranchBatch { .. } => {
                    unreachable!(
                        "checked by supports_native_4wide before entering reverse_4wide_impl"
                    );
                }
            }
        }
    }
}

impl CompiledDensity {
    /// Human-readable structural breakdown of compiled operations (batches, `ArrayMap`s,
    /// linear terms, Gaussian `narrow`/`wide`/`dense` blocks) for performance diagnostics.
    #[must_use]
    pub fn structure_summary(&self) -> String {
        let mut parts = Vec::new();
        parts.push(format!(
            "dim={}, ops={}, n_vals={}, gauss_rows={}->{}",
            self.dim,
            self.stats.operations,
            self.program.n_vals,
            self.stats.gaussian_rows,
            self.stats.reduced_rows
        ));
        let mut batch_desc = Vec::new();
        for b in &self.program.batches {
            let tag = match &b.op {
                Op::Un(op, idx) => format!("Un({op:?},{},n={})", idx_tag(idx), b.n),
                Op::Tanh(idx) => format!("Tanh({},n={})", idx_tag(idx), b.n),
                Op::Bin(op, ia, ib) => {
                    format!("Bin({op:?},{},{},n={})", idx_tag(ia), idx_tag(ib), b.n)
                }
                Op::Steps(s) => format!("Steps(n={})", s.len()),
                Op::Map(m, _) => format!("Map({},n={})", map_tag(m), b.n),
                Op::Map2(m, _, _) => format!("Map2({},n={})", map_tag(m), b.n),
                Op::CondBranchBatch { n_lanes, .. } => format!("CondBranchBatch(n={n_lanes})"),
                Op::SelectBatch { .. } => format!("SelectBatch(n={})", b.n),
            };
            batch_desc.push(tag);
        }
        parts.push(format!(
            "batches[{}]=[{}]",
            batch_desc.len(),
            batch_desc.join(", ")
        ));
        let lin_n: usize = self.linear.iter().map(|t| t.n).sum();
        parts.push(format!("linear_segs={}(n={lin_n})", self.linear.len()));
        let mut g_desc = Vec::new();
        for g in &self.gaussians {
            let narrow_rows: usize = g.narrow.iter().map(|r| r.c.len()).sum();
            let narrow_lists: usize = g
                .narrow
                .iter()
                .flat_map(|r| r.columns.iter())
                .filter(|(idx, _)| matches!(idx, Index::List(_)))
                .count();
            let dense_summary = if g.dense.len() > 8 {
                format!(
                    "[count={}, p_min={}, p_max={}]",
                    g.dense.len(),
                    g.dense.iter().map(|d| d.q.len()).min().unwrap_or(0),
                    g.dense.iter().map(|d| d.q.len()).max().unwrap_or(0)
                )
            } else {
                let ps: Vec<usize> = g.dense.iter().map(|d| d.q.len()).collect();
                format!("{ps:?}")
            };
            g_desc.push(format!(
                "G(n={},narrow={}(rows={},list_cols={}),wide={},dense={dense_summary})",
                g.n,
                g.narrow.len(),
                narrow_rows,
                narrow_lists,
                g.wide.len(),
            ));
        }
        if !g_desc.is_empty() {
            parts.push(format!("gaussians=[{}]", g_desc.join(", ")));
        }
        parts.join(" | ")
    }

    /// Returns `true` iff this compiled density runs on the native 4-wide SIMD path
    /// (rather than failing closed to exact per-lane scalar evaluation for conditional
    /// branches or masked selects).
    #[must_use]
    pub fn supports_native_4wide(&self) -> bool {
        self.program.supports_native_4wide()
    }

    /// 4-wide lockstep log-density evaluation over 4 chains stored in `AoSoA` `[dim][4]` layout.
    ///
    /// Fails closed cleanly to exact per-lane scalar evaluation for any program containing
    /// operations not yet natively vectorized 4-wide (e.g. `CondBranchBatch`, `SelectBatch`)
    /// or any lane hitting extreme Gaussian scales outside `[1e-100, 1e100]` / `RetryScaled`.
    ///
    /// # Panics
    /// Panics if `theta4.len() != dim()`.
    #[must_use]
    pub fn log_density_4wide(
        &self,
        theta4: &[[f64; 4]],
        scratch: &mut DensityScratch4Wide,
    ) -> [f64; 4] {
        assert_eq!(theta4.len(), self.dim);
        if !self.program.prepare_4wide(scratch) {
            return self.eval_4wide_scalar_lanes::<false>(theta4, &mut [], [true; 4], scratch);
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            #[target_feature(enable = "avx2,fma")]
            fn eval_avx2(
                d: &CompiledDensity,
                theta4: &[[f64; 4]],
                sc: &mut DensityScratch4Wide,
            ) -> [f64; 4] {
                d.eval_4wide_impl::<true, false>(theta4, &mut [], sc)
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Runtime check confirmed AVX2 + FMA.
                return unsafe { eval_avx2(self, theta4, scratch) };
            }
        }
        self.eval_4wide_impl::<false, false>(theta4, &mut [], scratch)
    }

    /// 4-wide lockstep log-density and gradient evaluation (`eval_vg_4wide`) over 4 chains
    /// stored in `AoSoA` `[dim][4]` layout.
    ///
    /// Fails closed cleanly to exact per-lane scalar evaluation for any program containing
    /// operations not yet natively vectorized 4-wide or any lane hitting extreme Gaussian
    /// scales outside `[1e-100, 1e100]` / `RetryScaled`. Non-finite or out-of-support lanes
    /// return `f64::NEG_INFINITY` with zeroed lane gradient without affecting other lanes.
    ///
    /// # Panics
    /// Panics if `theta4.len() != dim()` or `grad4.len() != dim()`.
    pub fn log_density_grad_4wide(
        &self,
        theta4: &[[f64; 4]],
        grad4: &mut [[f64; 4]],
        scratch: &mut DensityScratch4Wide,
    ) -> [f64; 4] {
        assert_eq!(theta4.len(), self.dim);
        assert_eq!(grad4.len(), self.dim);
        if !self.program.prepare_4wide(scratch) {
            return self.eval_4wide_scalar_lanes::<true>(theta4, grad4, [true; 4], scratch);
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            #[target_feature(enable = "avx2,fma")]
            fn eval_avx2(
                d: &CompiledDensity,
                theta4: &[[f64; 4]],
                grad4: &mut [[f64; 4]],
                sc: &mut DensityScratch4Wide,
            ) -> [f64; 4] {
                d.eval_4wide_impl::<true, true>(theta4, grad4, sc)
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: Runtime check confirmed AVX2 + FMA.
                return unsafe { eval_avx2(self, theta4, grad4, scratch) };
            }
        }
        self.eval_4wide_impl::<false, true>(theta4, grad4, scratch)
    }

    /// Exact per-lane scalar fallback for the subset of lanes flagged in `lanes`, writing
    /// `lp[l]` (and `grad4[..][l]` when `GRAD == true`) without touching unflagged lanes.
    fn eval_4wide_scalar_lanes<const GRAD: bool>(
        &self,
        theta4: &[[f64; 4]],
        grad4: &mut [[f64; 4]],
        lanes: [bool; 4],
        sc: &mut DensityScratch4Wide,
    ) -> [f64; 4] {
        let mut lp = [f64::NEG_INFINITY; 4];
        sc.fb_theta.resize(self.dim, 0.0);
        if GRAD {
            sc.fb_grad.resize(self.dim, 0.0);
        }
        for l in 0..4 {
            if !lanes[l] {
                continue;
            }
            for j in 0..self.dim {
                sc.fb_theta[j] = theta4[j][l];
            }
            if GRAD {
                lp[l] = self.log_density_grad(
                    &sc.fb_theta[..self.dim],
                    &mut sc.fb_grad[..self.dim],
                    &mut sc.scalar_scratch,
                );
                for j in 0..self.dim {
                    grad4[j][l] = sc.fb_grad[j];
                }
            } else {
                lp[l] = self.log_density(&sc.fb_theta[..self.dim], &mut sc.scalar_scratch);
            }
        }
        lp
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn eval_4wide_impl<const FMA: bool, const GRAD: bool>(
        &self,
        theta4: &[[f64; 4]],
        grad4: &mut [[f64; 4]],
        sc: &mut DensityScratch4Wide,
    ) -> [f64; 4] {
        let mut lane_input_ok = [true; 4];
        for v in theta4 {
            for l in 0..4 {
                if !v[l].is_finite() {
                    lane_input_ok[l] = false;
                }
            }
        }
        let Some(first_ok) = lane_input_ok.iter().position(|&ok| ok) else {
            if GRAD {
                grad4.fill([0.0; 4]);
            }
            return [f64::NEG_INFINITY; 4];
        };

        // 1. Forward pass: write slots + transforms, run program.
        let mut lj = [0.0_f64; 4];
        if GRAD {
            sc.transform_derivs.clear();
            sc.transform_derivs.reserve(self.transforms.len());
        }
        {
            let slots = &mut sc.vals[..self.program.n_slots];
            if lane_input_ok.iter().all(|&ok| ok) {
                slots.copy_from_slice(theta4);
            } else {
                // Mirror a valid lane's finite inputs into invalid lanes so they never trigger
                // slow subnormal traps or extreme-scale fallbacks; invalid lanes are unconditionally
                // masked to `-inf` (and zeroed grad) below.
                for (dst, src) in slots.iter_mut().zip(theta4) {
                    let safe = src[first_ok];
                    for l in 0..4 {
                        dst[l] = if lane_input_ok[l] { src[l] } else { safe };
                    }
                }
            }
            for &(c, t) in &self.transforms {
                let ci = c as usize;
                let y = slots[ci];
                let mut x = [0.0_f64; 4];
                let mut dx = [0.0_f64; 4];
                let mut dlj = [0.0_f64; 4];
                for l in 0..4 {
                    let (xi, dxi, li, dlji) = t.apply(y[l]);
                    x[l] = xi;
                    dx[l] = dxi;
                    lj[l] += li;
                    dlj[l] = dlji;
                }
                slots[ci] = x;
                if GRAD {
                    sc.transform_derivs.push((dx, dlj));
                }
            }
        }
        self.program.run_4wide_impl::<FMA, GRAD>(sc);

        // 2. Objective & adjoint seeding.
        if GRAD {
            self.program.clear_adjoints_4wide(sc);
        }
        let (mut lp, lane_needs_scalar) = self.objective_4wide::<FMA, GRAD>(lj, lane_input_ok, sc);
        for l in 0..4 {
            if !lane_input_ok[l] || (!lane_needs_scalar[l] && !lp[l].is_finite()) {
                lp[l] = f64::NEG_INFINITY;
            }
        }

        let any_scalar = lane_needs_scalar.iter().any(|&b| b);
        if !GRAD {
            if any_scalar {
                let fb_lp =
                    self.eval_4wide_scalar_lanes::<false>(theta4, grad4, lane_needs_scalar, sc);
                for l in 0..4 {
                    if lane_needs_scalar[l] {
                        lp[l] = fb_lp[l];
                    }
                }
            }
            return lp;
        }

        let any_fast_valid = (0..4).any(|l| !lane_needs_scalar[l] && lp[l].is_finite());
        if any_fast_valid {
            // 3. Reverse pass for lanes on the 4-wide fast path.
            self.program.reverse_4wide_impl::<FMA>(sc);

            grad4.copy_from_slice(&sc.adj[..self.dim]);
            for (&(c, _), &(dx, dlj)) in self.transforms.iter().zip(&sc.transform_derivs) {
                let ci = c as usize;
                let g = &mut grad4[ci];
                *g = madd4::<FMA>(*g, dx, dlj);
            }

            // 4. Per-lane finiteness guard on fast-path lanes.
            for l in 0..4 {
                if lane_needs_scalar[l] {
                    continue;
                }
                let ok = lp[l].is_finite() && grad4.iter().all(|g| g[l].is_finite());
                if !ok {
                    lp[l] = f64::NEG_INFINITY;
                    for g in grad4.iter_mut() {
                        g[l] = 0.0;
                    }
                }
            }
        } else {
            grad4.fill([0.0; 4]);
        }

        if any_scalar {
            let fb_lp = self.eval_4wide_scalar_lanes::<true>(theta4, grad4, lane_needs_scalar, sc);
            for l in 0..4 {
                if lane_needs_scalar[l] {
                    lp[l] = fb_lp[l];
                }
            }
        }
        lp
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn objective_4wide<const FMA: bool, const GRAD: bool>(
        &self,
        lj: [f64; 4],
        lane_input_ok: [bool; 4],
        sc: &mut DensityScratch4Wide,
    ) -> ([f64; 4], [bool; 4]) {
        let DensityScratch4Wide {
            vals, adj, ta, tb, ..
        } = sc;
        let mut lp = [
            self.offset + lj[0],
            self.offset + lj[1],
            self.offset + lj[2],
            self.offset + lj[3],
        ];
        let mut lane_needs_scalar = [false; 4];
        for t in &self.linear {
            let z = read_index_4(&t.atoms, vals, t.n, ta);
            let k = t.coefs.operand();
            let mut acc0 = [0.0_f64; 4];
            let mut acc1 = [0.0_f64; 4];
            match (z, k) {
                (Operand4::Slice(zs), Operand::Slice(ks)) => {
                    let (zc, zr) = zs.as_chunks::<2>();
                    let (kc, kr) = ks.as_chunks::<2>();
                    for (xz, xk) in zc.iter().zip(kc) {
                        acc0 = madd4_scalar::<FMA>(xk[0], xz[0], acc0);
                        acc1 = madd4_scalar::<FMA>(xk[1], xz[1], acc1);
                    }
                    for (&zi, &ki) in zr.iter().zip(kr) {
                        acc0 = madd4_scalar::<FMA>(ki, zi, acc0);
                    }
                }
                (Operand4::Slice(zs), Operand::Same(kv)) => {
                    let (zc, zr) = zs.as_chunks::<2>();
                    for xz in zc {
                        acc0 = madd4_scalar::<FMA>(kv, xz[0], acc0);
                        acc1 = madd4_scalar::<FMA>(kv, xz[1], acc1);
                    }
                    for &zi in zr {
                        acc0 = madd4_scalar::<FMA>(kv, zi, acc0);
                    }
                }
                (Operand4::Same(zv), Operand::Slice(ks)) => {
                    let sk: f64 = ks.iter().sum();
                    acc0 = [sk * zv[0], sk * zv[1], sk * zv[2], sk * zv[3]];
                }
                (Operand4::Same(zv), Operand::Same(kv)) => {
                    let sk = kv * (t.n as f64);
                    acc0 = [sk * zv[0], sk * zv[1], sk * zv[2], sk * zv[3]];
                }
            }
            for l in 0..4 {
                lp[l] += acc0[l] + acc1[l];
            }
            if GRAD {
                scatter_add_4_ones_scalar_k(&t.atoms, adj, t.n, k);
            }
        }
        for g in &self.gaussians {
            let sigma = g.sigma.map_or([1.0; 4], |s| vals[s as usize]);
            let mut lane_fast = [false; 4];
            let mut lane_outside = [false; 4];
            let mut prec = [0.0_f64; 4];
            let rss_0_ok = g.res_0 == 0.0 || (g.rss_0 >= f64::MIN_POSITIVE && g.rss_0.is_finite());
            for l in 0..4 {
                if !lane_input_ok[l] {
                    lane_outside[l] = true;
                    continue;
                }
                if !(sigma[l] > 0.0 && sigma[l].is_finite()) {
                    lane_outside[l] = true;
                    continue;
                }
                let in_fast = if g.sigma.is_some() {
                    (FAST_PATH_SIGMA_MIN..=FAST_PATH_SIGMA_MAX).contains(&sigma[l]) && rss_0_ok
                } else {
                    rss_0_ok
                };
                if in_fast {
                    prec[l] = 1.0 / (sigma[l] * sigma[l]);
                    lane_fast[l] = true;
                } else {
                    // Valid positive-finite sigma outside fast range (or subnormal/overflowing
                    // `rss_0`): fail closed to exact scalar standardized-residual path (`#409`).
                    lane_needs_scalar[l] = true;
                }
            }
            if !lane_fast.iter().any(|&f| f) {
                for l in 0..4 {
                    if lane_outside[l] {
                        lp[l] = f64::NEG_INFINITY;
                    }
                }
                continue;
            }
            let mut rss = [g.rss_0; 4];
            for rows in &g.narrow {
                let r = rows.accumulate_4wide::<FMA, GRAD>(prec, vals, adj, ta, tb);
                for l in 0..4 {
                    rss[l] += r[l];
                }
            }
            for row in &g.wide {
                let res = match &row.atoms {
                    Index::List(ids) => {
                        let mut acc = [row.c; 4];
                        for (&id, &ki) in ids.iter().zip(&row.coefs) {
                            acc = madd4_scalar::<FMA>(ki, vals[id as usize], acc);
                        }
                        if GRAD {
                            let scale = [
                                -prec[0] * acc[0],
                                -prec[1] * acc[1],
                                -prec[2] * acc[2],
                                -prec[3] * acc[3],
                            ];
                            for (&id, &ki) in ids.iter().zip(&row.coefs) {
                                let d = &mut adj[id as usize];
                                *d = madd4_scalar::<FMA>(ki, scale, *d);
                            }
                        }
                        acc
                    }
                    Index::Run(s) => {
                        let len = row.coefs.len();
                        let z = &vals[*s..*s + len];
                        let mut acc = [row.c; 4];
                        for (&ki, &zi) in row.coefs.iter().zip(z) {
                            acc = madd4_scalar::<FMA>(ki, zi, acc);
                        }
                        if GRAD {
                            let scale = [
                                -prec[0] * acc[0],
                                -prec[1] * acc[1],
                                -prec[2] * acc[2],
                                -prec[3] * acc[3],
                            ];
                            for (d, &ki) in adj[*s..*s + len].iter_mut().zip(&row.coefs) {
                                *d = madd4_scalar::<FMA>(ki, scale, *d);
                            }
                        }
                        acc
                    }
                    Index::Same(i) => {
                        let sum_c: f64 = row.coefs.iter().sum();
                        let acc = madd4_scalar::<FMA>(sum_c, vals[*i], [row.c; 4]);
                        if GRAD {
                            let scale = [
                                -prec[0] * acc[0],
                                -prec[1] * acc[1],
                                -prec[2] * acc[2],
                                -prec[3] * acc[3],
                            ];
                            let d = &mut adj[*i];
                            *d = madd4_scalar::<FMA>(sum_c, scale, *d);
                        }
                        acc
                    }
                };
                rss = madd4::<FMA>(res, res, rss);
            }
            for d in &g.dense {
                let r = d.accumulate_4wide::<FMA, GRAD>(prec, vals, adj, ta, tb);
                for l in 0..4 {
                    rss[l] += r[l];
                }
            }
            for l in 0..4 {
                if lane_outside[l] {
                    lp[l] = f64::NEG_INFINITY;
                    continue;
                }
                if !lane_fast[l] {
                    continue;
                }
                if g.sigma.is_some() && !rss[l].is_finite() {
                    // Intermediate `rss` overflow with finite positive `sigma`: trigger exact
                    // per-lane `RetryScaled` scalar fallback (`#409`).
                    lane_needs_scalar[l] = true;
                    continue;
                }
                lp[l] -= 0.5 * prec[l] * rss[l];
                if let Some(s) = g.sigma {
                    lp[l] -= g.n * sigma[l].ln();
                    if GRAD {
                        let d_sigma = (prec[l] * rss[l] - g.n) / sigma[l];
                        if d_sigma.is_finite() {
                            adj[s as usize][l] += d_sigma;
                        } else if let Some(ls) = g.log_sigma {
                            adj[ls as usize][l] += prec[l] * rss[l] - g.n;
                        } else {
                            lane_needs_scalar[l] = true;
                        }
                    }
                }
            }
        }
        (lp, lane_needs_scalar)
    }
}

fn idx_tag(idx: &Index) -> &'static str {
    match idx {
        Index::Run(_) => "Run",
        Index::Same(_) => "Same",
        Index::List(_) => "List",
    }
}

fn map_tag(map: &ArrayMap) -> String {
    match map {
        ArrayMap::ConstMatMul { m, c } => format!("ConstMatMul({}x{},c={c})", m.rows, m.cols),
        ArrayMap::Cholesky { n } => format!("Cholesky({n})"),
        ArrayMap::SolveLower { n } => format!("SolveLower({n})"),
        ArrayMap::SolveLowerMulti { n, rhs } => format!("SolveLowerMulti({n},{rhs})"),
        ArrayMap::MatMul { r, k, c, .. } => format!("MatMul({r}x{k}x{c})"),
        ArrayMap::SparseRows(sr) => format!("SparseRows(in={},out={})", sr.n_in(), sr.n_out()),
        other => format!("{other:?}").chars().take(24).collect(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;
    use crate::density_builder::{BranchCmp, NativeDensityBuilder, packed_lower_idx};
    use crate::graph::{
        BinOp, CondBranchFactorSpec, Expr, FactorGraph, FactorKind, LocalTape, TNode, UnOp,
    };
    use crate::schema::{SupportConstraint, VarType};

    fn assert_4wide_matches_scalar(
        label: &str,
        cd: &CompiledDensity,
        theta4: &[[f64; 4]],
        tol: f64,
    ) {
        let dim = cd.dim();
        let mut sc1 = DensityScratch::default();
        let mut sc4 = DensityScratch4Wide::default();
        let mut grad4 = vec![[f64::NAN; 4]; dim];
        let lp4_vg = cd.log_density_grad_4wide(theta4, &mut grad4, &mut sc4);
        let lp4_v = cd.log_density_4wide(theta4, &mut sc4);

        let mut theta1 = vec![0.0_f64; dim];
        let mut grad1 = vec![0.0_f64; dim];
        for lane in 0..4 {
            for j in 0..dim {
                theta1[j] = theta4[j][lane];
            }
            let lp1_v = cd.log_density(&theta1, &mut sc1);
            let lp1_vg = cd.log_density_grad(&theta1, &mut grad1, &mut sc1);
            if lp1_vg == f64::NEG_INFINITY {
                assert_eq!(
                    lp4_vg[lane],
                    f64::NEG_INFINITY,
                    "{label} lane {lane}: expected -inf for vg, got {}",
                    lp4_vg[lane]
                );
                assert_eq!(
                    lp4_v[lane], lp1_v,
                    "{label} lane {lane}: expected lp_v={lp1_v}, got {}",
                    lp4_v[lane]
                );
                for j in 0..dim {
                    assert_eq!(
                        grad4[j][lane].to_bits(),
                        0.0_f64.to_bits(),
                        "{label} lane {lane} grad[{j}]: expected 0.0 on -inf lane, got {}",
                        grad4[j][lane]
                    );
                }
            } else {
                let scale = lp1_vg.abs().max(1.0);
                assert!(
                    (lp4_vg[lane] - lp1_vg).abs() <= tol * scale,
                    "{label} lane {lane}: lp_vg mismatch 4wide={} vs scalar={lp1_vg}",
                    lp4_vg[lane]
                );
                assert!(
                    (lp4_v[lane] - lp1_v).abs() <= tol * lp1_v.abs().max(1.0),
                    "{label} lane {lane}: lp_v mismatch 4wide={} vs scalar={lp1_v}",
                    lp4_v[lane]
                );
                let g_inf = grad1.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                for j in 0..dim {
                    let diff = (grad4[j][lane] - grad1[j]).abs();
                    assert!(
                        diff <= tol * grad1[j].abs().max(g_inf),
                        "{label} lane {lane} grad[{j}]: 4wide={:e} vs scalar={:e}",
                        grad4[j][lane],
                        grad1[j]
                    );
                }
            }
        }
    }

    #[test]
    fn parity_standard_models_transforms_cholesky_and_special_ops() {
        // 1. Constrained transforms (LowerBound, UpperBound, Bounded) + special ops
        //    (NormalLcdf, NormalLccdf, Erf, Lgamma, Expm1, LogAddExp, LogDiffExp, Log1pSq,
        //    Log1pSqDiv, Tanh, Div).
        let mut fg = FactorGraph::new();
        fg.add_block(
            "pos",
            VarType::Constrained(SupportConstraint::LowerBound(0.5)),
            &[],
            false,
        )
        .unwrap();
        fg.add_block(
            "neg",
            VarType::Constrained(SupportConstraint::UpperBound(-0.2)),
            &[],
            false,
        )
        .unwrap();
        fg.add_block(
            "unit",
            VarType::Constrained(SupportConstraint::Bounded { lo: -1.0, hi: 2.0 }),
            &[],
            false,
        )
        .unwrap();
        fg.add_block("z", VarType::Continuous, &[8], false).unwrap();

        let pos = Expr::slot(0);
        let neg = Expr::slot(1);
        let unit = Expr::slot(2);
        fg.add_factor(
            "p0",
            FactorKind::Normal,
            &[pos.clone(), Expr::c(1.0), Expr::c(2.0)],
        )
        .unwrap();
        fg.add_factor(
            "p1",
            FactorKind::Normal,
            &[neg.clone(), Expr::c(-1.0), Expr::c(1.5)],
        )
        .unwrap();
        fg.add_factor("p2", FactorKind::StdNormal, std::slice::from_ref(&unit))
            .unwrap();
        for i in 0..8 {
            let zi = Expr::slot(3 + i);
            let shifted = zi.clone() + unit.clone();
            fg.add_factor(
                format!("lcdf_{i}"),
                FactorKind::Expression,
                &[shifted.clone().apply(UnOp::NormalLcdf)],
            )
            .unwrap();
            fg.add_factor(
                format!("lccdf_{i}"),
                FactorKind::Expression,
                &[shifted.clone().apply(UnOp::NormalLccdf)],
            )
            .unwrap();
            fg.add_factor(
                format!("erf_{i}"),
                FactorKind::Expression,
                &[shifted.clone().apply(UnOp::Erf)],
            )
            .unwrap();
            fg.add_factor(
                format!("lgamma_{i}"),
                FactorKind::Expression,
                &[(pos.clone() + Expr::c(0.5 + 0.1 * (i as f64))).apply(UnOp::Lgamma)],
            )
            .unwrap();
            fg.add_factor(
                format!("expm1_{i}"),
                FactorKind::Expression,
                &[(-zi.clone().abs()).apply(UnOp::Expm1)],
            )
            .unwrap();
            fg.add_factor(
                format!("lae_{i}"),
                FactorKind::Expression,
                &[Expr::Bin(
                    BinOp::LogAddExp,
                    Arc::new(zi.clone()),
                    Arc::new(neg.clone()),
                )],
            )
            .unwrap();
            let hi = zi.clone() + Expr::c(2.5);
            let lo = zi.clone() - Expr::c(0.5);
            fg.add_factor(
                format!("lde_{i}"),
                FactorKind::Expression,
                &[Expr::Bin(BinOp::LogDiffExp, Arc::new(hi), Arc::new(lo))],
            )
            .unwrap();
            fg.add_factor(
                format!("l1sq_{i}"),
                FactorKind::Expression,
                &[zi.clone().apply(UnOp::Log1pSq)],
            )
            .unwrap();
            fg.add_factor(
                format!("l1sqd_{i}"),
                FactorKind::Expression,
                &[Expr::Bin(
                    BinOp::Log1pSqDiv,
                    Arc::new(zi.clone()),
                    Arc::new(pos.clone()),
                )],
            )
            .unwrap();
            fg.add_factor(
                format!("div_{i}"),
                FactorKind::Expression,
                &[Expr::Bin(
                    BinOp::Div,
                    Arc::new(zi.clone()),
                    Arc::new(pos.clone()),
                )],
            )
            .unwrap();
            fg.add_factor(
                format!("tanh_{i}"),
                FactorKind::Expression,
                &[Expr::c(2.0) * (Expr::c(2.0) * zi).apply(UnOp::Sigmoid) - Expr::c(1.0)],
            )
            .unwrap();
        }
        let cd = CompiledDensity::compile(&fg).expect("compile special ops");
        let mut rng = Substream::new(202_701, PhaseDomain::Pilot, 0, 0);
        let mut theta4 = vec![[0.0; 4]; cd.dim()];
        for row in &mut theta4 {
            for v in row.iter_mut() {
                *v = 0.4 * rng.normal_f64();
            }
        }
        assert_4wide_matches_scalar("special_ops_and_transforms", &cd, &theta4, 1e-12);

        // 2. Cholesky + SolveLower + MatMul + ConstMatMul + SparseRows + DenseRows.
        const M: usize = 6;
        const D: usize = 2 + M;
        let mut b = NativeDensityBuilder::over_reals(D);
        let log_alpha = Expr::slot(0);
        let log_rho = Expr::slot(1);
        let zs: Vec<Expr> = (0..M).map(|i| Expr::slot(2 + i)).collect();
        let a2 = b
            .bind(&Expr::Un(
                UnOp::Exp,
                Arc::new(Expr::c(2.0) * log_alpha.clone()),
            ))
            .unwrap();
        let inv2r2 = b
            .bind(&(Expr::c(-0.5) * (-Expr::c(2.0) * log_rho.clone()).exp()))
            .unwrap();
        let mut k_packed = Vec::with_capacity(packed_lower_idx(M, 0));
        for i in 0..M {
            for j in 0..=i {
                if i == j {
                    k_packed.push(b.bind(&(a2.clone() + Expr::c(0.1))).unwrap());
                } else {
                    let d = (i as f64) - (j as f64);
                    let e = Expr::c(d * d) * inv2r2.clone();
                    k_packed.push(b.bind(&(a2.clone() * e.exp())).unwrap());
                }
            }
        }
        let l_packed = b.cholesky_op(M, &k_packed).unwrap();
        let solved = b.solve_lower(M, &l_packed, &zs).unwrap();
        for (i, si) in solved.iter().enumerate() {
            b.add_factor(
                &FactorKind::Normal,
                &[Expr::c(0.1 * (i as f64)), si.clone(), Expr::c(0.8)],
            )
            .unwrap();
        }
        let mut x_mat = vec![0.0_f64; 16 * M];
        for r in 0..16 {
            for c in 0..M {
                x_mat[r + 16 * c] = ((r as f64) * 0.3 + (c as f64) * 0.7).sin();
            }
        }
        let eta = b.const_mat_mul(16, M, x_mat, 1, &zs).unwrap();
        for (i, ei) in eta.iter().enumerate() {
            b.add_factor(
                &FactorKind::BernoulliLogit { y: i % 2 == 0 },
                std::slice::from_ref(ei),
            )
            .unwrap();
        }
        let cd_gp = b.finish().expect("compile gp+glm");
        let mut theta4_gp = vec![[0.0; 4]; D];
        for row in &mut theta4_gp {
            for v in row.iter_mut() {
                *v = 0.3 * rng.normal_f64();
            }
        }
        assert_4wide_matches_scalar("cholesky_solve_lower_glm", &cd_gp, &theta4_gp, 1e-12);
    }

    #[test]
    fn parity_cond_branch_and_select_batch_fail_closed() {
        // 1. Plated CondBranchExpression (`CondBranchBatch`) with NormalLcdf fast arm and
        //    mixed `then` / `else` lanes across the 4 chains, plus AssertPosFinite in an arm.
        let make_spec = || {
            let push_node = |tape: &mut LocalTape, node: TNode| -> u32 {
                let id = u32::try_from(tape.nodes.len()).expect("tape node id");
                tape.nodes.push(node);
                id
            };
            let mut then_tape = LocalTape::new();
            let s0 = push_node(&mut then_tape, TNode::Slot(0));
            let then_root = push_node(&mut then_tape, TNode::Un(UnOp::NormalLcdf, s0));

            let mut else_tape = LocalTape::new();
            let e0 = push_node(&mut else_tape, TNode::Slot(0));
            let c1 = push_node(&mut else_tape, TNode::Const(1.0));
            let guard_in = push_node(&mut else_tape, TNode::Bin(BinOp::Add, e0, c1));
            let guard = push_node(&mut else_tape, TNode::Un(UnOp::AssertPosFinite, guard_in));
            let neg_e0 = push_node(&mut else_tape, TNode::Un(UnOp::Neg, e0));
            let sq = push_node(&mut else_tape, TNode::Un(UnOp::Square, neg_e0));
            let half = push_node(&mut else_tape, TNode::Const(-0.5));
            let quad = push_node(&mut else_tape, TNode::Bin(BinOp::Mul, half, sq));
            let else_root = push_node(&mut else_tape, TNode::Bin(BinOp::Add, guard, quad));

            CondBranchFactorSpec {
                cmp: BranchCmp::Ge,
                scale: 1.0,
                n_captured: 1,
                then_tape,
                then_root,
                else_tape,
                else_root,
            }
        };

        let mut fg = FactorGraph::new();
        fg.add_block("x", VarType::Continuous, &[3], false).unwrap();
        for j in 0..3 {
            fg.add_factor(format!("p_{j}"), FactorKind::StdNormal, &[Expr::slot(j)])
                .unwrap();
        }
        for i in 0..12 {
            let lin = Expr::slot(0)
                + Expr::c(0.2 * (f64::from(i) - 6.0)) * Expr::slot(1)
                + Expr::c(0.1) * Expr::slot(2);
            fg.add_factor(
                format!("cb_{i}"),
                FactorKind::CondBranchExpression(Box::new(make_spec())),
                &[lin.clone(), Expr::c(0.0), lin],
            )
            .unwrap();
        }
        let cd_cb = CompiledDensity::compile(&fg).expect("compile CondBranchBatch");
        assert!(
            cd_cb.cond_branch_summary().batch_count >= 1,
            "expected CondBranchBatch in compiled density"
        );
        // Lane 0: all then; Lane 1: mixed then/else (valid); Lane 2: triggers AssertPosFinite
        // failure (`x < -1.0` in else arm -> -inf); Lane 3: negative valid else arm.
        let theta4_cb = [
            [2.0, 0.1, -3.5, -0.4],
            [0.3, 0.8, 0.1, 0.05],
            [0.1, -0.2, 0.0, 0.2],
        ];
        assert_4wide_matches_scalar("cond_branch_batch_mixed", &cd_cb, &theta4_cb, 1e-12);

        // 2. SelectBatch where untaken branch evaluates `ln(x)` at `x <= 0` (must NOT poison
        //    gradient with `0.0 * Inf = NaN`).
        let mut fg_sel = FactorGraph::new();
        fg_sel
            .add_block("x", VarType::Continuous, &[4], false)
            .unwrap();
        for i in 0..4 {
            let xi = Expr::slot(i);
            fg_sel
                .add_factor(
                    format!("sel_{i}"),
                    FactorKind::SelectExpression { cmp: BranchCmp::Gt },
                    &[xi.clone(), Expr::c(0.0), xi.clone().ln(), -xi.square()],
                )
                .unwrap();
        }
        let cd_sel = CompiledDensity::compile(&fg_sel).expect("compile SelectBatch");
        let theta4_sel = [
            [1.5, -0.5, 0.0, 2.0],
            [-1.0, 0.7, 1.2, -0.3],
            [0.0, 0.0, -2.0, 0.5],
            [0.8, -1.2, 0.4, 0.0],
        ];
        assert_4wide_matches_scalar("select_batch_no_nan_poison", &cd_sel, &theta4_sel, 1e-12);
    }

    #[test]
    fn parity_wide_gaussian_extreme_scales_and_retry_scaled() {
        // 1. `g.wide` (5 atoms in one Normal residual) + `g.narrow` + `g.dense` (QR-reduced).
        let mut fg = FactorGraph::new();
        fg.add_block("b", VarType::Continuous, &[5], false).unwrap();
        fg.add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        let sigma = Expr::slot(5).exp();
        let sum_b = Expr::slot(0) + Expr::slot(1) + Expr::slot(2) + Expr::slot(3) + Expr::slot(4);
        fg.add_factor(
            "wide",
            FactorKind::Normal,
            &[Expr::c(2e-200), sum_b, sigma.clone()],
        )
        .unwrap();
        fg.add_factor(
            "narrow",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(0), sigma.clone()],
        )
        .unwrap();
        for (i, &(a0, a1)) in [
            (1.0, 0.5),
            (0.5, -1.0),
            (-0.5, 1.0),
            (1.0, 1.0),
            (0.25, -0.75),
        ]
        .iter()
        .enumerate()
        {
            let mu = Expr::c(a0) * Expr::slot(0) + Expr::c(a1) * Expr::slot(1);
            fg.add_factor(
                format!("dense_{i}"),
                FactorKind::Normal,
                &[Expr::c(0.0), mu, sigma.clone()],
            )
            .unwrap();
        }
        let cd = CompiledDensity::compile(&fg).expect("compile wide+narrow+dense");
        assert!(cd.gaussians.iter().any(|g| !g.wide.is_empty()));
        assert!(cd.gaussians.iter().any(|g| !g.dense.is_empty()));

        // Pack all 4 extreme regimes into ONE 4-wide evaluation:
        // - lane 0: sigma = 1e154 (> FAST_PATH_SIGMA_MAX = 1e100)
        // - lane 1: sigma = 1e-200 (< FAST_PATH_SIGMA_MIN = 1e-100)
        // - lane 2: sigma = exp(-1000) == 0.0 (outside support -> -inf & zeroed grad)
        // - lane 3: normal scale sigma = 1.5 (fast path)
        let theta4 = [
            [1e153, 1e-200, 0.1, 0.3],
            [-0.5e153, -1e-200, 0.2, -0.4],
            [0.2e153, 0.5e-200, 0.0, 0.2],
            [0.1e153, 0.0, -0.1, 0.5],
            [0.0, 0.0, 0.3, -0.2],
            [1e154_f64.ln(), 1e-200_f64.ln(), -1000.0, 1.5_f64.ln()],
        ];
        assert_4wide_matches_scalar("extreme_scales_mixed_4lanes", &cd, &theta4, 1e-11);

        // 2. `RetryScaled` (`sigma = 10.0` in fast range, residual = `2e154` overflows `rss`
        //    on lane 0, while lanes 1..3 remain normal and MUST be bit-for-bit identical to a
        //    clean 4-lane run!).
        let mut fg_rs = FactorGraph::new();
        fg_rs
            .add_block("x", VarType::Continuous, &[2], false)
            .unwrap();
        fg_rs
            .add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        let s_rs = Expr::slot(2).exp();
        for (i, &(a0, a1)) in [
            (1.0, 0.5),
            (0.5, -1.0),
            (-0.5, 1.0),
            (1.0, 1.0),
            (0.25, -0.75),
        ]
        .iter()
        .enumerate()
        {
            let mu = Expr::c(a0) * Expr::slot(0) + Expr::c(a1) * Expr::slot(1);
            fg_rs
                .add_factor(
                    format!("obs_{i}"),
                    FactorKind::Normal,
                    &[Expr::c(0.0), mu, s_rs.clone()],
                )
                .unwrap();
        }
        let cd_rs = CompiledDensity::compile(&fg_rs).expect("compile retry_scaled");
        let clean = [
            [0.5, -0.3, 1.2, -0.8],
            [-0.4, 0.7, -0.2, 0.9],
            [0.2, -0.1, 0.4, 0.0],
        ];
        let mut poisoned = clean;
        // Lane 0 triggers `rss = +inf` with `sigma = 10.0` inside `[1e-100, 1e100]`.
        poisoned[0][0] = 2e154;
        poisoned[1][0] = 0.0;
        poisoned[2][0] = 10.0_f64.ln();

        assert_4wide_matches_scalar("retry_scaled_lane0", &cd_rs, &poisoned, 1e-11);

        let mut sc_clean = DensityScratch4Wide::default();
        let mut sc_pois = DensityScratch4Wide::default();
        let mut g_clean = vec![[0.0; 4]; 3];
        let mut g_pois = vec![[0.0; 4]; 3];
        let lp_clean = cd_rs.log_density_grad_4wide(&clean, &mut g_clean, &mut sc_clean);
        let lp_pois = cd_rs.log_density_grad_4wide(&poisoned, &mut g_pois, &mut sc_pois);
        for lane in [1, 2, 3] {
            assert_eq!(
                lp_pois[lane].to_bits(),
                lp_clean[lane].to_bits(),
                "lane {lane} lp changed when lane 0 triggered RetryScaled"
            );
            for j in 0..3 {
                assert_eq!(
                    g_pois[j][lane].to_bits(),
                    g_clean[j][lane].to_bits(),
                    "lane {lane} grad[{j}] changed when lane 0 triggered RetryScaled"
                );
            }
        }
    }

    #[test]
    fn mixed_valid_and_out_of_support_lanes_bit_identical_isolation() {
        let mut fg = FactorGraph::new();
        fg.add_block("x", VarType::Continuous, &[2], false).unwrap();
        fg.add_block("sigma", VarType::Continuous, &[], false)
            .unwrap();
        fg.add_factor(
            "n0",
            FactorKind::Normal,
            &[Expr::c(0.5), Expr::slot(0), Expr::slot(2)],
        )
        .unwrap();
        fg.add_factor(
            "n1",
            FactorKind::Normal,
            &[Expr::c(-0.2), Expr::slot(1), Expr::slot(2)],
        )
        .unwrap();
        fg.add_factor(
            "guard",
            FactorKind::Expression,
            &[Expr::slot(2).apply(UnOp::AssertPosFinite)],
        )
        .unwrap();
        let cd = CompiledDensity::compile(&fg).expect("compile");

        let clean = [
            [0.3, -0.4, 1.1, -0.7],
            [-0.2, 0.5, -0.6, 0.8],
            [1.2, 0.9, 1.5, 0.7],
        ];
        let mut sc_c = DensityScratch4Wide::default();
        let mut g_c = vec![[0.0; 4]; 3];
        let lp_c = cd.log_density_grad_4wide(&clean, &mut g_c, &mut sc_c);

        for bad_case in [
            [f64::NAN, 0.5, 1.0],
            [f64::INFINITY, 0.5, 1.0],
            [f64::NEG_INFINITY, 0.5, 1.0],
            [0.2, 0.5, 0.0],
            [0.2, 0.5, -1.5],
        ] {
            let mut mixed = clean;
            for j in 0..3 {
                mixed[j][1] = bad_case[j];
            }
            let mut sc_m = DensityScratch4Wide::default();
            let mut g_m = vec![[99.0; 4]; 3];
            let lp_m = cd.log_density_grad_4wide(&mixed, &mut g_m, &mut sc_m);
            assert_eq!(lp_m[1], f64::NEG_INFINITY);
            for j in 0..3 {
                assert_eq!(g_m[j][1].to_bits(), 0.0_f64.to_bits());
            }
            for lane in [0, 2, 3] {
                assert_eq!(
                    lp_m[lane].to_bits(),
                    lp_c[lane].to_bits(),
                    "bad_case={bad_case:?} altered clean lane {lane} lp"
                );
                for j in 0..3 {
                    assert_eq!(
                        g_m[j][lane].to_bits(),
                        g_c[j][lane].to_bits(),
                        "bad_case={bad_case:?} altered clean lane {lane} grad[{j}]"
                    );
                }
            }
        }
    }

    #[test]
    fn parity_matmul_remainder_shapes_and_hypot_batch() {
        let mut rng = Substream::new(202_709, PhaseDomain::Pilot, 0, 0);

        // 1. `MatMul` across non-multiple-of-4 remainder shapes and all active-flag combinations.
        for (r, k, c, active) in [
            (5_usize, 3_usize, 3_usize, [true, true]),
            (7_usize, 5_usize, 2_usize, [true, true]),
            (3_usize, 7_usize, 1_usize, [true, false]),
            (5_usize, 5_usize, 3_usize, [false, true]),
        ] {
            let dim = r * k + k * c;
            let mut b = NativeDensityBuilder::over_reals(dim);
            let a_exprs: Vec<Expr> = (0..r * k)
                .map(|i| {
                    if active[0] {
                        Expr::slot(i)
                    } else {
                        Expr::c(((i as f64) * 0.37).sin())
                    }
                })
                .collect();
            let b_exprs: Vec<Expr> = (0..k * c)
                .map(|i| {
                    if active[1] {
                        Expr::slot(r * k + i)
                    } else {
                        Expr::c(((i as f64) * 0.61).cos())
                    }
                })
                .collect();
            let prod = b.mat_mul(r, k, c, active, &a_exprs, &b_exprs).unwrap();
            for (idx, p) in prod.iter().enumerate() {
                let target = ((idx as f64) * 0.29).sin();
                b.add_factor(
                    &FactorKind::Normal,
                    &[Expr::c(target), p.clone(), Expr::c(0.9)],
                )
                .unwrap();
            }
            // Add tiny priors on all slots so inactive-operand slots stay active in the graph.
            for j in 0..dim {
                b.add_factor(&FactorKind::StdNormal, &[Expr::slot(j)])
                    .unwrap();
            }
            let cd = b.finish().expect("compile matmul remainder");
            assert!(
                cd.supports_native_4wide(),
                "MatMul({r}x{k}x{c}) must stay on native 4-wide path"
            );
            assert!(
                cd.structure_summary().contains("MatMul"),
                "expected MatMul op in summary: {}",
                cd.structure_summary()
            );
            let mut theta4 = vec![[0.0; 4]; dim];
            for row in &mut theta4 {
                for v in row.iter_mut() {
                    *v = 0.4 * rng.normal_f64();
                }
            }
            assert_4wide_matches_scalar(
                &format!("matmul_{r}x{k}x{c}_{active:?}"),
                &cd,
                &theta4,
                1e-12,
            );
        }

        // 2. `HypotBatch` across non-multiple-of-4 lengths (n = 5 and n = 13), including
        //    mixed signs, zero-zero, and extreme overflow/underflow-safe magnitudes.
        for n in [5_usize, 13_usize] {
            let dim = 2 * n;
            let mut b = NativeDensityBuilder::over_reals(dim);
            for i in 0..n {
                let h = b.hypot(Expr::slot(i), Expr::slot(n + i)).unwrap();
                b.add_factor(
                    &FactorKind::Normal,
                    &[Expr::c(1.0 + 0.1 * (i as f64)), h, Expr::c(1.2)],
                )
                .unwrap();
            }
            let cd = b.finish().expect("compile hypot batch");
            assert!(
                cd.supports_native_4wide(),
                "HypotBatch(n={n}) must stay on native 4-wide path"
            );
            assert!(
                cd.structure_summary().contains("HypotBatch"),
                "expected HypotBatch fusion in summary: {}",
                cd.structure_summary()
            );
            let mut theta4 = vec![[0.0; 4]; dim];
            for row in &mut theta4 {
                for v in row.iter_mut() {
                    *v = 0.8 * rng.normal_f64();
                }
            }
            // Exercise edge pairs across lanes: (0, 0), negative/positive, tiny, and large.
            theta4[0][0] = 0.0;
            theta4[n][0] = 0.0;
            theta4[1][1] = -3.0;
            theta4[n + 1][1] = 4.0;
            theta4[2][2] = 1e-150;
            theta4[n + 2][2] = -2e-150;
            theta4[3][3] = 1e150;
            theta4[n + 3][3] = -2e150;
            assert_4wide_matches_scalar(&format!("hypot_batch_n{n}"), &cd, &theta4, 1e-12);
        }
    }

    #[test]
    fn circulant_whiten_disables_native_4wide_and_matches_scalar_lanes() {
        use numenomics_core::circulant_gp::{CirculantEmbedding1D, StationaryKernel};
        use numenomics_core::rng::{PhaseDomain, Substream};

        let d = 16usize;
        let m = 64usize;
        let h = 1.0 / ((d - 1) as f64);
        let base = CirculantEmbedding1D::from_uniform_fixed_embed(
            d,
            m,
            h,
            StationaryKernel::Matern32,
            1.0,
            0.35,
            1e-6,
            false,
            0.0,
        )
        .expect("circulant 1D");

        // Dynamic (alpha, rho) circulant whitening program: slots [0..m] = w, m = log_alpha, m+1 = log_rho.
        let dim = m + 2;
        let mut b = NativeDensityBuilder::over_reals(dim);
        let w_slots: Vec<Expr> = (0..m).map(Expr::slot).collect();
        let alpha = Expr::slot(m).exp();
        let rho = Expr::slot(m + 1).exp();
        let f_exprs = b
            .circulant_whiten_1d(base, &w_slots, Some((&alpha, &rho, 1e-6)))
            .expect("circulant_whiten_1d");
        for w in &w_slots {
            b.add_factor(&FactorKind::StdNormal, std::slice::from_ref(w))
                .unwrap();
        }
        b.add_factor(&FactorKind::StdNormal, &[Expr::slot(m)])
            .unwrap();
        b.add_factor(&FactorKind::StdNormal, &[Expr::slot(m + 1)])
            .unwrap();
        for (i, fi) in f_exprs.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let y_i = 0.25 * (i as f64).sin();
            b.add_factor(
                &FactorKind::Normal,
                &[Expr::c(y_i), fi.clone(), Expr::c(0.8)],
            )
            .unwrap();
        }
        let cd = b.finish().expect("compile circulant density");
        assert!(
            !cd.supports_native_4wide(),
            "CompiledDensity containing ArrayMap::CirculantWhiten MUST report supports_native_4wide() == false"
        );

        let mut rng = Substream::new(4242, PhaseDomain::Pilot, 1, 0);
        let mut theta4 = vec![[0.0; 4]; dim];
        for row in &mut theta4 {
            for v in row.iter_mut() {
                *v = 0.2 * rng.normal_f64();
            }
        }
        // Keep rho in the PSD cone across all 4 lanes.
        theta4[m + 1] = [-1.1, -0.9, -0.8, -1.2];
        assert_4wide_matches_scalar("circulant_whiten_dynamic_1d", &cd, &theta4, 1e-12);
    }
}
