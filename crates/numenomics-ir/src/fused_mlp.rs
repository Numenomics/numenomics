//! Fused 2-layer tanh MLP (`X * W1 [+ b1] -> tanh -> * W2 [+ b2] -> softmax/logit loss`)
//! with 24-row L1-resident tiled forward + backward passes and a single pre-packed copy of `X`.
//!
//! Each tile of up to `TILE_ROWS = 24` rows streams through forward and backward together while
//! `X_blk`, `act_blk`, `logits_blk`, `dlogits_blk`, and `dact_blk` remain hot in L1d cache,
//! reading `X` from L2/L3 only once per density+gradient evaluation and avoiding `O(N * (H + C))`
//! intermediate value/adjoint/aux buffers.
//!
//! On `x86_64` with AVX2 + FMA, matrix products use an `8 x 4` forward/dact microkernel and a
//! `4 x 2` weight-gradient microkernel (8 YMM accumulators + <= 3 input YMMs = <= 11 live YMMs,
//! staying well below the 16-register ceiling to prevent LLVM accumulator spills). All other
//! targets and Miri run the portable safe-Rust implementation of the exact same tiling logic.

use numenomics_core::{simd, vmath};

/// Number of rows processed per L1-resident tile (`3 * 8`, matching the `8 x 4` AVX2 microkernel).
const TILE_ROWS: usize = 24;
/// Stack-buffer width threshold (`TILE_ROWS * STACK_WIDTH = 768 f64 = 6 KiB` per tile buffer).
const STACK_WIDTH: usize = 32;

/// Output likelihood head fused into [`FusedDenseMlp`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DenseHead {
    /// Multiclass cross-entropy `sum_i (logits[i, y[i]] - log_sum_exp(logits[i, ..]))`.
    /// Requires `c >= 2`, `y.len() == n`, and `y[i] < c` for every `i`.
    SoftmaxCrossEntropy { y: Vec<u32> },
    /// Binary or binomial logit likelihood
    /// `sum_i (y[i] * logit[i] - trials[i] * softplus(logit[i]))`.
    /// Requires `c == 1` and `y.len() == n && trials.len() == n`.
    BinomialLogit { y: Vec<f64>, trials: Vec<f64> },
}

/// Fused 2-layer tanh MLP operator with pre-packed constant design matrix `X`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FusedDenseMlp {
    pub(crate) n: usize,
    pub(crate) d_in: usize,
    pub(crate) h: usize,
    pub(crate) c: usize,
    pub(crate) has_b1: bool,
    pub(crate) has_b2: bool,
    /// Single copy of `X` pre-packed into `TILE_ROWS`-row column-major panels:
    /// tile `r0..r0+nr` occupies `nr * d_in` contiguous `f64`s with entry `(i, k)` at
    /// `tile_offset + k * nr + i`.
    x_packed: Vec<f64>,
    pub(crate) head: DenseHead,
}

impl FusedDenseMlp {
    /// Pack column-major `n x d_in` design matrix `x_col_major` into `TILE_ROWS`-row panels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        n: usize,
        d_in: usize,
        h: usize,
        c: usize,
        has_b1: bool,
        has_b2: bool,
        x_col_major: &[f64],
        head: DenseHead,
    ) -> Self {
        assert_eq!(x_col_major.len(), n * d_in);
        match &head {
            DenseHead::SoftmaxCrossEntropy { y } => {
                assert!(c >= 2, "SoftmaxCrossEntropy requires c >= 2");
                assert_eq!(y.len(), n);
                debug_assert!(y.iter().all(|&yi| (yi as usize) < c));
            }
            DenseHead::BinomialLogit { y, trials } => {
                assert_eq!(c, 1, "BinomialLogit requires c == 1");
                assert_eq!(y.len(), n);
                assert_eq!(trials.len(), n);
            }
        }
        let mut x_packed = vec![0.0_f64; n * d_in];
        let mut r0 = 0_usize;
        let mut off = 0_usize;
        while r0 < n {
            let nr = (n - r0).min(TILE_ROWS);
            for k in 0..d_in {
                let src = &x_col_major[k * n + r0..k * n + r0 + nr];
                let dst = &mut x_packed[off + k * nr..off + (k + 1) * nr];
                dst.copy_from_slice(src);
            }
            off += nr * d_in;
            r0 += nr;
        }
        Self {
            n,
            d_in,
            h,
            c,
            has_b1,
            has_b2,
            x_packed,
            head,
        }
    }

    /// Mix all immutable structural content of [`FusedDenseMlp`] into `h`.
    pub(crate) fn mix_fingerprint(&self, h_out: &mut u64) {
        use crate::program::fnv_mix_u64;
        let Self {
            n,
            d_in,
            h,
            c,
            has_b1,
            has_b2,
            x_packed,
            head,
        } = self;
        fnv_mix_u64(h_out, *n as u64);
        fnv_mix_u64(h_out, *d_in as u64);
        fnv_mix_u64(h_out, *h as u64);
        fnv_mix_u64(h_out, *c as u64);
        fnv_mix_u64(h_out, u64::from(*has_b1));
        fnv_mix_u64(h_out, u64::from(*has_b2));
        fnv_mix_u64(h_out, x_packed.len() as u64);
        for &v in x_packed {
            fnv_mix_u64(h_out, v.to_bits());
        }
        match head {
            DenseHead::SoftmaxCrossEntropy { y } => {
                fnv_mix_u64(h_out, 1);
                fnv_mix_u64(h_out, y.len() as u64);
                for &yi in y {
                    fnv_mix_u64(h_out, u64::from(yi));
                }
            }
            DenseHead::BinomialLogit { y, trials } => {
                fnv_mix_u64(h_out, 2);
                fnv_mix_u64(h_out, y.len() as u64);
                for &yi in y {
                    fnv_mix_u64(h_out, yi.to_bits());
                }
                fnv_mix_u64(h_out, trials.len() as u64);
                for &ti in trials {
                    fnv_mix_u64(h_out, ti.to_bits());
                }
            }
        }
    }

    pub(crate) const fn n_in(&self) -> usize {
        self.d_in * self.h
            + if self.has_b1 { self.h } else { 0 }
            + self.h * self.c
            + if self.has_b2 { self.c } else { 0 }
    }

    pub(crate) const fn n_work(&self) -> usize {
        self.n_in()
    }

    /// Split flat input/gradient slice into `(w1, b1, w2, b2)`.
    fn split_params<'a>(
        &self,
        params: &'a [f64],
    ) -> (&'a [f64], Option<&'a [f64]>, &'a [f64], Option<&'a [f64]>) {
        let n_w1 = self.d_in * self.h;
        let n_b1 = if self.has_b1 { self.h } else { 0 };
        let n_w2 = self.h * self.c;
        let (w1, rest) = params.split_at(n_w1);
        let (b1, rest) = rest.split_at(n_b1);
        let (w2, b2) = rest.split_at(n_w2);
        (w1, self.has_b1.then_some(b1), w2, self.has_b2.then_some(b2))
    }

    /// Split flat gradient buffer into `(g_w1, g_b1, g_w2, g_b2)`.
    fn split_params_mut<'a>(
        &self,
        grad: &'a mut [f64],
    ) -> (
        &'a mut [f64],
        Option<&'a mut [f64]>,
        &'a mut [f64],
        Option<&'a mut [f64]>,
    ) {
        let n_w1 = self.d_in * self.h;
        let n_b1 = if self.has_b1 { self.h } else { 0 };
        let n_w2 = self.h * self.c;
        let (g_w1, rest) = grad.split_at_mut(n_w1);
        let (g_b1, rest) = rest.split_at_mut(n_b1);
        let (g_w2, g_b2) = rest.split_at_mut(n_w2);
        (
            g_w1,
            self.has_b1.then_some(g_b1),
            g_w2,
            self.has_b2.then_some(g_b2),
        )
    }

    /// Evaluate scalar log-likelihood into `out[0]`. When `GRAD` is `true`, also computes the
    /// exact unscaled gradient w.r.t. `params` into `work` inside the same 24-row tiles.
    pub(crate) fn forward<const GRAD: bool>(
        &self,
        params: &[f64],
        out: &mut [f64],
        work: &mut [f64],
    ) {
        if self.n == 0 {
            out[0] = 0.0;
            if GRAD {
                work.fill(0.0);
            }
            return;
        }
        if self.h <= STACK_WIDTH && self.c <= STACK_WIDTH {
            let mut pre_buf = [0.0_f64; TILE_ROWS * STACK_WIDTH];
            let mut act_buf = [0.0_f64; TILE_ROWS * STACK_WIDTH];
            let mut logits_buf = [0.0_f64; TILE_ROWS * STACK_WIDTH];
            let mut dlogits_buf = [0.0_f64; TILE_ROWS * STACK_WIDTH];
            self.run_tiled::<GRAD>(
                params,
                out,
                work,
                &mut pre_buf,
                &mut act_buf,
                &mut logits_buf,
                &mut dlogits_buf,
            );
        } else {
            let mut pre_buf = vec![0.0_f64; TILE_ROWS * self.h];
            let mut act_buf = vec![0.0_f64; TILE_ROWS * self.h];
            let mut logits_buf = vec![0.0_f64; TILE_ROWS * self.c];
            let mut dlogits_buf = vec![0.0_f64; TILE_ROWS * self.c];
            self.run_tiled::<GRAD>(
                params,
                out,
                work,
                &mut pre_buf,
                &mut act_buf,
                &mut logits_buf,
                &mut dlogits_buf,
            );
        }
    }

    /// Accumulate `g_in += g_out[0] * work` using gradients cached during `forward::<true>`.
    pub(crate) fn vjp(work: &[f64], g_out: &[f64], g_in: &mut [f64]) {
        let g = g_out[0];
        if g != 0.0 {
            simd::axpy(g_in, g, work);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tiled<const GRAD: bool>(
        &self,
        params: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        pre_buf: &mut [f64],
        act_buf: &mut [f64],
        logits_buf: &mut [f64],
        dlogits_buf: &mut [f64],
    ) {
        #[cfg(all(
            target_arch = "x86_64",
            any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
        ))]
        if cfg!(all(target_feature = "avx2", target_feature = "fma"))
            || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime or compile-time check confirmed AVX2 + FMA.
            unsafe {
                self.run_tiled_avx2::<GRAD>(
                    params,
                    out,
                    work,
                    pre_buf,
                    act_buf,
                    logits_buf,
                    dlogits_buf,
                );
            }
            return;
        }
        self.run_tiled_portable::<GRAD>(
            params,
            out,
            work,
            pre_buf,
            act_buf,
            logits_buf,
            dlogits_buf,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tiled_portable<const GRAD: bool>(
        &self,
        params: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        pre_buf: &mut [f64],
        act_buf: &mut [f64],
        logits_buf: &mut [f64],
        dlogits_buf: &mut [f64],
    ) {
        let (w1, b1, w2, b2) = self.split_params(params);
        if GRAD {
            work.fill(0.0);
        }
        let mut grad_parts = if GRAD {
            Some(self.split_params_mut(work))
        } else {
            None
        };

        let mut lse_or_sp = [0.0_f64; TILE_ROWS];
        let mut loss = 0.0_f64;
        let mut r0 = 0_usize;
        let mut x_off = 0_usize;

        while r0 < self.n {
            let nr = (self.n - r0).min(TILE_ROWS);
            let x_blk = &self.x_packed[x_off..x_off + nr * self.d_in];
            let pre = &mut pre_buf[..nr * self.h];
            let act = &mut act_buf[..nr * self.h];
            let logits = &mut logits_buf[..nr * self.c];
            let dlogits = &mut dlogits_buf[..nr * self.c];

            // 1. pre = X_blk * W1 + b1
            gemm_bias_nt_portable(nr, self.d_in, self.h, x_blk, w1, b1, pre);
            // 2. act = tanh(pre)
            vmath::tanh(pre, act);
            // 3. logits = act * W2 + b2
            gemm_bias_nt_portable(nr, self.h, self.c, act, w2, b2, logits);
            // 4. Head loss & dlogits
            loss += self.eval_head::<GRAD>(r0, nr, logits, &mut lse_or_sp[..nr], dlogits);

            if let Some((g_w1, g_b1, g_w2, g_b2)) = &mut grad_parts {
                // 5. g_b2 += sum_rows(dlogits)
                if let Some(gb2) = g_b2 {
                    for (l, gb) in gb2.iter_mut().enumerate() {
                        *gb += dlogits[l * nr..(l + 1) * nr].iter().sum::<f64>();
                    }
                }
                // 6. g_W2 += act^T * dlogits
                gemm_at_b_accum_portable(nr, self.h, self.c, act, dlogits, g_w2);
                // 7. dact = dlogits * W2^T (reusing `pre` buffer)
                gemm_nt_bt_portable(nr, self.c, self.h, dlogits, w2, pre);
                // 8. dpre = dact * (1 - act^2) and g_b1 += sum_rows(dpre)
                for j in 0..self.h {
                    let a_col = &act[j * nr..(j + 1) * nr];
                    let d_col = &mut pre[j * nr..(j + 1) * nr];
                    let mut sum_col = 0.0_f64;
                    for (d, &a) in d_col.iter_mut().zip(a_col) {
                        *d *= a.mul_add(-a, 1.0);
                        sum_col += *d;
                    }
                    if let Some(gb1) = g_b1 {
                        gb1[j] += sum_col;
                    }
                }
                // 9. g_W1 += X_blk^T * dpre
                gemm_at_b_accum_portable(nr, self.d_in, self.h, x_blk, pre, g_w1);
            }

            x_off += nr * self.d_in;
            r0 += nr;
        }
        out[0] = loss;
    }

    #[cfg(all(
        target_arch = "x86_64",
        any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
    ))]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_tiled_avx2<const GRAD: bool>(
        &self,
        params: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        pre_buf: &mut [f64],
        act_buf: &mut [f64],
        logits_buf: &mut [f64],
        dlogits_buf: &mut [f64],
    ) {
        let (w1, b1, w2, b2) = self.split_params(params);
        if GRAD {
            work.fill(0.0);
        }
        let mut grad_parts = if GRAD {
            Some(self.split_params_mut(work))
        } else {
            None
        };

        let mut lse_or_sp = [0.0_f64; TILE_ROWS];
        let mut loss = 0.0_f64;
        let mut r0 = 0_usize;
        let mut x_off = 0_usize;

        while r0 < self.n {
            let nr = (self.n - r0).min(TILE_ROWS);
            let x_blk = &self.x_packed[x_off..x_off + nr * self.d_in];
            let pre = &mut pre_buf[..nr * self.h];
            let act = &mut act_buf[..nr * self.h];
            let logits = &mut logits_buf[..nr * self.c];
            let dlogits = &mut dlogits_buf[..nr * self.c];

            // SAFETY: Slice lengths match `(nr, d_in, h, c)` and AVX2+FMA is enabled.
            unsafe {
                gemm_bias_nt_avx2(nr, self.d_in, self.h, x_blk, w1, b1, pre);
            }
            vmath::tanh(pre, act);
            // SAFETY: Slice lengths match `(nr, h, c)` and AVX2+FMA is enabled.
            unsafe {
                gemm_bias_nt_avx2(nr, self.h, self.c, act, w2, b2, logits);
            }
            loss += self.eval_head::<GRAD>(r0, nr, logits, &mut lse_or_sp[..nr], dlogits);

            if let Some((g_w1, g_b1, g_w2, g_b2)) = &mut grad_parts {
                if let Some(gb2) = g_b2 {
                    for (l, gb) in gb2.iter_mut().enumerate() {
                        *gb += sum_slice_avx2(&dlogits[l * nr..(l + 1) * nr]);
                    }
                }
                // SAFETY: Slice lengths match `(nr, h, c)` and AVX2+FMA is enabled.
                unsafe {
                    gemm_at_b_accum_avx2(nr, self.h, self.c, act, dlogits, g_w2);
                    gemm_nt_bt_avx2(nr, self.c, self.h, dlogits, w2, pre);
                    tanh_bwd_and_bias_avx2(nr, self.h, act, pre, g_b1.as_deref_mut());
                    gemm_at_b_accum_avx2(nr, self.d_in, self.h, x_blk, pre, g_w1);
                }
            }

            x_off += nr * self.d_in;
            r0 += nr;
        }
        out[0] = loss;
    }

    #[inline]
    fn eval_head<const GRAD: bool>(
        &self,
        r0: usize,
        nr: usize,
        logits: &[f64],
        lse_or_sp: &mut [f64],
        dlogits: &mut [f64],
    ) -> f64 {
        match &self.head {
            DenseHead::SoftmaxCrossEntropy { y } => {
                vmath::log_sum_exp_cols(nr, self.c, logits, lse_or_sp, dlogits);
                let mut tile_loss = 0.0_f64;
                for i in 0..nr {
                    let yi = y[r0 + i] as usize;
                    tile_loss += logits[yi * nr + i] - lse_or_sp[i];
                }
                if GRAD {
                    for p in dlogits.iter_mut() {
                        *p = -*p;
                    }
                    for i in 0..nr {
                        let yi = y[r0 + i] as usize;
                        dlogits[yi * nr + i] += 1.0;
                    }
                }
                tile_loss
            }
            DenseHead::BinomialLogit { y, trials } => {
                vmath::softplus(logits, lse_or_sp, dlogits);
                let mut tile_loss = 0.0_f64;
                for i in 0..nr {
                    let yi = y[r0 + i];
                    let ni = trials[r0 + i];
                    if yi != 0.0 {
                        tile_loss += yi * logits[i];
                    }
                    if ni != 0.0 {
                        tile_loss -= ni * lse_or_sp[i];
                    }
                    if GRAD {
                        dlogits[i] = yi - ni * dlogits[i];
                    }
                }
                tile_loss
            }
        }
    }
}

// ============================================================================
// Portable safe-Rust tile kernels (used on non-x86_64, non-AVX2, and Miri)
// ============================================================================

fn gemm_bias_nt_portable(
    nr: usize,
    k_dim: usize,
    n_cols: usize,
    a: &[f64],
    b: &[f64],
    bias: Option<&[f64]>,
    out: &mut [f64],
) {
    for j in 0..n_cols {
        let out_col = &mut out[j * nr..(j + 1) * nr];
        out_col.fill(bias.map_or(0.0, |bv| bv[j]));
        let b_col = &b[j * k_dim..(j + 1) * k_dim];
        for (k, &bkj) in b_col.iter().enumerate() {
            let a_col = &a[k * nr..(k + 1) * nr];
            for (o, &aik) in out_col.iter_mut().zip(a_col) {
                *o += aik * bkj;
            }
        }
    }
}

fn gemm_nt_bt_portable(
    nr: usize,
    c_dim: usize,
    h_dim: usize,
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    out.fill(0.0);
    for l in 0..c_dim {
        let a_col = &a[l * nr..(l + 1) * nr];
        let b_col = &b[l * h_dim..(l + 1) * h_dim];
        for j in 0..h_dim {
            let w = b_col[j];
            let out_col = &mut out[j * nr..(j + 1) * nr];
            for (o, &ail) in out_col.iter_mut().zip(a_col) {
                *o += ail * w;
            }
        }
    }
}

fn gemm_at_b_accum_portable(
    nr: usize,
    m_out: usize,
    n_out: usize,
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    for j in 0..n_out {
        let b_col = &b[j * nr..(j + 1) * nr];
        let out_col = &mut out[j * m_out..(j + 1) * m_out];
        for (k, okj) in out_col.iter_mut().enumerate() {
            let a_col = &a[k * nr..(k + 1) * nr];
            let mut s = 0.0_f64;
            for (&aik, &bij) in a_col.iter().zip(b_col) {
                s += aik * bij;
            }
            *okj += s;
        }
    }
}

// ============================================================================
// AVX2 + FMA microkernels (`8 x 4` forward/dact, `4 x 2` weight-grad, <= 11 YMM)
// ============================================================================

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum256_pd(v: core::arch::x86_64::__m256d) -> f64 {
    use core::arch::x86_64::{
        _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_unpackhi_pd, _mm256_castpd256_pd128,
        _mm256_extractf128_pd,
    };
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum4_pd(
    v0: core::arch::x86_64::__m256d,
    v1: core::arch::x86_64::__m256d,
    v2: core::arch::x86_64::__m256d,
    v3: core::arch::x86_64::__m256d,
) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_hadd_pd, _mm256_permute2f128_pd};
    let t0 = _mm256_hadd_pd(v0, v1);
    let t1 = _mm256_hadd_pd(v2, v3);
    let lo = _mm256_permute2f128_pd::<0x20>(t0, t1);
    let hi = _mm256_permute2f128_pd::<0x31>(t0, t1);
    _mm256_add_pd(lo, hi)
}

#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2")]
fn sum_slice_avx2(xs: &[f64]) -> f64 {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_setzero_pd};
    let n = xs.len();
    let ptr = xs.as_ptr();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0_usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(ptr.add(i)));
            acc1 = _mm256_add_pd(acc1, _mm256_loadu_pd(ptr.add(i + 4)));
        }
        i += 8;
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(ptr.add(i)));
        }
        i += 4;
    }
    let mut sum = hsum256_pd(acc0);
    while i < n {
        sum += xs[i];
        i += 1;
    }
    sum
}

/// Fused `dpre = dact * (1 - act^2)` in place on `d_buf`, plus optional `g_b1[j] += sum_i dpre[i, j]`.
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_bwd_and_bias_avx2(
    nr: usize,
    h: usize,
    act: &[f64],
    d_buf: &mut [f64],
    mut g_b1: Option<&mut [f64]>,
) {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd,
    };
    let one = _mm256_set1_pd(1.0);
    let a_ptr = act.as_ptr();
    let d_ptr = d_buf.as_mut_ptr();
    for j in 0..h {
        let base = j * nr;
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut i = 0_usize;
        while i + 8 <= nr {
            // SAFETY: `base + i + 8 <= h * nr`.
            unsafe {
                let a0 = _mm256_loadu_pd(a_ptr.add(base + i));
                let a1 = _mm256_loadu_pd(a_ptr.add(base + i + 4));
                let d0 = _mm256_loadu_pd(d_ptr.add(base + i));
                let d1 = _mm256_loadu_pd(d_ptr.add(base + i + 4));
                let r0 = _mm256_mul_pd(d0, _mm256_fnmadd_pd(a0, a0, one));
                let r1 = _mm256_mul_pd(d1, _mm256_fnmadd_pd(a1, a1, one));
                _mm256_storeu_pd(d_ptr.add(base + i), r0);
                _mm256_storeu_pd(d_ptr.add(base + i + 4), r1);
                s0 = _mm256_add_pd(s0, r0);
                s1 = _mm256_add_pd(s1, r1);
            }
            i += 8;
        }
        s0 = _mm256_add_pd(s0, s1);
        while i + 4 <= nr {
            // SAFETY: `base + i + 4 <= h * nr`.
            unsafe {
                let a0 = _mm256_loadu_pd(a_ptr.add(base + i));
                let d0 = _mm256_loadu_pd(d_ptr.add(base + i));
                let r0 = _mm256_mul_pd(d0, _mm256_fnmadd_pd(a0, a0, one));
                _mm256_storeu_pd(d_ptr.add(base + i), r0);
                s0 = _mm256_add_pd(s0, r0);
            }
            i += 4;
        }
        let mut sum = hsum256_pd(s0);
        while i < nr {
            // SAFETY: `base + i < h * nr`.
            unsafe {
                let a = *a_ptr.add(base + i);
                let r = *d_ptr.add(base + i) * a.mul_add(-a, 1.0);
                *d_ptr.add(base + i) = r;
                sum += r;
            }
            i += 1;
        }
        if let Some(gb1) = g_b1.as_deref_mut() {
            gb1[j] += sum;
        }
    }
}

/// `out (nr x n_cols) = a (nr x k_dim) * b (k_dim x n_cols) [+ bias]` with an `8 x 4` AVX2+FMA
/// register tile (8 YMM accumulators, 0 spills).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn gemm_bias_nt_avx2(
    nr: usize,
    k_dim: usize,
    n_cols: usize,
    a: &[f64],
    b: &[f64],
    bias: Option<&[f64]>,
    out: &mut [f64],
) {
    use core::arch::x86_64::{_mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};

    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let op = out.as_mut_ptr();

    let mut j = 0_usize;
    // 4-column strips (`8 x 4`, `4 x 4`, scalar row tail).
    while j + 4 <= n_cols {
        let bv0 = _mm256_set1_pd(bias.map_or(0.0, |v| v[j]));
        let bv1 = _mm256_set1_pd(bias.map_or(0.0, |v| v[j + 1]));
        let bv2 = _mm256_set1_pd(bias.map_or(0.0, |v| v[j + 2]));
        let bv3 = _mm256_set1_pd(bias.map_or(0.0, |v| v[j + 3]));
        let b0_col = (j) * k_dim;
        let b1_col = (j + 1) * k_dim;
        let b2_col = (j + 2) * k_dim;
        let b3_col = (j + 3) * k_dim;

        let mut r = 0_usize;
        while r + 8 <= nr {
            let (mut c00, mut c10) = (bv0, bv0);
            let (mut c01, mut c11) = (bv1, bv1);
            let (mut c02, mut c12) = (bv2, bv2);
            let (mut c03, mut c13) = (bv3, bv3);
            for k in 0..k_dim {
                // SAFETY: `k * nr + r + 8 <= k_dim * nr` and `b3_col + k < k_dim * n_cols`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(k * nr + r));
                    let a1 = _mm256_loadu_pd(ap.add(k * nr + r + 4));
                    let w0 = _mm256_set1_pd(*bp.add(b0_col + k));
                    c00 = _mm256_fmadd_pd(a0, w0, c00);
                    c10 = _mm256_fmadd_pd(a1, w0, c10);
                    let w1 = _mm256_set1_pd(*bp.add(b1_col + k));
                    c01 = _mm256_fmadd_pd(a0, w1, c01);
                    c11 = _mm256_fmadd_pd(a1, w1, c11);
                    let w2 = _mm256_set1_pd(*bp.add(b2_col + k));
                    c02 = _mm256_fmadd_pd(a0, w2, c02);
                    c12 = _mm256_fmadd_pd(a1, w2, c12);
                    let w3 = _mm256_set1_pd(*bp.add(b3_col + k));
                    c03 = _mm256_fmadd_pd(a0, w3, c03);
                    c13 = _mm256_fmadd_pd(a1, w3, c13);
                }
            }
            // SAFETY: `(j + 3) * nr + r + 8 <= n_cols * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add(j * nr + r + 4), c10);
                _mm256_storeu_pd(op.add((j + 1) * nr + r), c01);
                _mm256_storeu_pd(op.add((j + 1) * nr + r + 4), c11);
                _mm256_storeu_pd(op.add((j + 2) * nr + r), c02);
                _mm256_storeu_pd(op.add((j + 2) * nr + r + 4), c12);
                _mm256_storeu_pd(op.add((j + 3) * nr + r), c03);
                _mm256_storeu_pd(op.add((j + 3) * nr + r + 4), c13);
            }
            r += 8;
        }
        while r + 4 <= nr {
            let (mut c00, mut c01, mut c02, mut c03) = (bv0, bv1, bv2, bv3);
            for k in 0..k_dim {
                // SAFETY: `k * nr + r + 4 <= k_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(k * nr + r));
                    c00 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b0_col + k)), c00);
                    c01 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b1_col + k)), c01);
                    c02 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b2_col + k)), c02);
                    c03 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b3_col + k)), c03);
                }
            }
            // SAFETY: `(j + 3) * nr + r + 4 <= n_cols * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add((j + 1) * nr + r), c01);
                _mm256_storeu_pd(op.add((j + 2) * nr + r), c02);
                _mm256_storeu_pd(op.add((j + 3) * nr + r), c03);
            }
            r += 4;
        }
        while r < nr {
            let mut s0 = bias.map_or(0.0, |v| v[j]);
            let mut s1 = bias.map_or(0.0, |v| v[j + 1]);
            let mut s2 = bias.map_or(0.0, |v| v[j + 2]);
            let mut s3 = bias.map_or(0.0, |v| v[j + 3]);
            for k in 0..k_dim {
                let aik = a[k * nr + r];
                s0 = aik.mul_add(b[b0_col + k], s0);
                s1 = aik.mul_add(b[b1_col + k], s1);
                s2 = aik.mul_add(b[b2_col + k], s2);
                s3 = aik.mul_add(b[b3_col + k], s3);
            }
            // SAFETY: `(j + 3) * nr + r < n_cols * nr`.
            unsafe {
                *op.add(j * nr + r) = s0;
                *op.add((j + 1) * nr + r) = s1;
                *op.add((j + 2) * nr + r) = s2;
                *op.add((j + 3) * nr + r) = s3;
            }
            r += 1;
        }
        j += 4;
    }

    // 2-column strip (e.g. remainder of `C = 10 = 4 + 4 + 2` or `C = 2`).
    while j + 2 <= n_cols {
        let bv0 = _mm256_set1_pd(bias.map_or(0.0, |v| v[j]));
        let bv1 = _mm256_set1_pd(bias.map_or(0.0, |v| v[j + 1]));
        let b0_col = j * k_dim;
        let b1_col = (j + 1) * k_dim;
        let mut r = 0_usize;
        while r + 8 <= nr {
            let (mut c00, mut c10) = (bv0, bv0);
            let (mut c01, mut c11) = (bv1, bv1);
            for k in 0..k_dim {
                // SAFETY: `k * nr + r + 8 <= k_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(k * nr + r));
                    let a1 = _mm256_loadu_pd(ap.add(k * nr + r + 4));
                    let w0 = _mm256_set1_pd(*bp.add(b0_col + k));
                    c00 = _mm256_fmadd_pd(a0, w0, c00);
                    c10 = _mm256_fmadd_pd(a1, w0, c10);
                    let w1 = _mm256_set1_pd(*bp.add(b1_col + k));
                    c01 = _mm256_fmadd_pd(a0, w1, c01);
                    c11 = _mm256_fmadd_pd(a1, w1, c11);
                }
            }
            // SAFETY: `(j + 1) * nr + r + 8 <= n_cols * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add(j * nr + r + 4), c10);
                _mm256_storeu_pd(op.add((j + 1) * nr + r), c01);
                _mm256_storeu_pd(op.add((j + 1) * nr + r + 4), c11);
            }
            r += 8;
        }
        while r + 4 <= nr {
            let (mut c00, mut c01) = (bv0, bv1);
            for k in 0..k_dim {
                // SAFETY: `k * nr + r + 4 <= k_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(k * nr + r));
                    c00 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b0_col + k)), c00);
                    c01 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b1_col + k)), c01);
                }
            }
            // SAFETY: `(j + 1) * nr + r + 4 <= n_cols * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add((j + 1) * nr + r), c01);
            }
            r += 4;
        }
        while r < nr {
            let mut s0 = bias.map_or(0.0, |v| v[j]);
            let mut s1 = bias.map_or(0.0, |v| v[j + 1]);
            for k in 0..k_dim {
                let aik = a[k * nr + r];
                s0 = aik.mul_add(b[b0_col + k], s0);
                s1 = aik.mul_add(b[b1_col + k], s1);
            }
            // SAFETY: `(j + 1) * nr + r < n_cols * nr`.
            unsafe {
                *op.add(j * nr + r) = s0;
                *op.add((j + 1) * nr + r) = s1;
            }
            r += 1;
        }
        j += 2;
    }

    // 1-column strip (e.g. binary logit head `C = 1` or odd `H`).
    while j < n_cols {
        let bv0 = _mm256_set1_pd(bias.map_or(0.0, |v| v[j]));
        let b0_col = j * k_dim;
        let mut r = 0_usize;
        while r + 8 <= nr {
            let (mut c00, mut c10) = (bv0, bv0);
            for k in 0..k_dim {
                // SAFETY: `k * nr + r + 8 <= k_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(k * nr + r));
                    let a1 = _mm256_loadu_pd(ap.add(k * nr + r + 4));
                    let w0 = _mm256_set1_pd(*bp.add(b0_col + k));
                    c00 = _mm256_fmadd_pd(a0, w0, c00);
                    c10 = _mm256_fmadd_pd(a1, w0, c10);
                }
            }
            // SAFETY: `j * nr + r + 8 <= n_cols * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add(j * nr + r + 4), c10);
            }
            r += 8;
        }
        while r + 4 <= nr {
            let mut c00 = bv0;
            for k in 0..k_dim {
                // SAFETY: `k * nr + r + 4 <= k_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(k * nr + r));
                    c00 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b0_col + k)), c00);
                }
            }
            // SAFETY: `j * nr + r + 4 <= n_cols * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
            }
            r += 4;
        }
        while r < nr {
            let mut s0 = bias.map_or(0.0, |v| v[j]);
            for k in 0..k_dim {
                s0 = a[k * nr + r].mul_add(b[b0_col + k], s0);
            }
            // SAFETY: `j * nr + r < n_cols * nr`.
            unsafe {
                *op.add(j * nr + r) = s0;
            }
            r += 1;
        }
        j += 1;
    }
}

/// `out (nr x h_dim) = a (nr x c_dim) * b^T (c_dim x h_dim)` where `b` is column-major
/// `h_dim x c_dim`, using an `8 x 4` AVX2+FMA register tile (8 YMM accumulators, 0 spills).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn gemm_nt_bt_avx2(
    nr: usize,
    c_dim: usize,
    h_dim: usize,
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    use core::arch::x86_64::{
        _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };

    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let op = out.as_mut_ptr();
    let zero = _mm256_setzero_pd();

    let mut j = 0_usize;
    while j + 4 <= h_dim {
        let mut r = 0_usize;
        while r + 8 <= nr {
            let (mut c00, mut c10) = (zero, zero);
            let (mut c01, mut c11) = (zero, zero);
            let (mut c02, mut c12) = (zero, zero);
            let (mut c03, mut c13) = (zero, zero);
            for l in 0..c_dim {
                // SAFETY: `l * nr + r + 8 <= c_dim * nr` and `l * h_dim + j + 4 <= c_dim * h_dim`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(l * nr + r));
                    let a1 = _mm256_loadu_pd(ap.add(l * nr + r + 4));
                    let b_base = l * h_dim + j;
                    let w0 = _mm256_set1_pd(*bp.add(b_base));
                    c00 = _mm256_fmadd_pd(a0, w0, c00);
                    c10 = _mm256_fmadd_pd(a1, w0, c10);
                    let w1 = _mm256_set1_pd(*bp.add(b_base + 1));
                    c01 = _mm256_fmadd_pd(a0, w1, c01);
                    c11 = _mm256_fmadd_pd(a1, w1, c11);
                    let w2 = _mm256_set1_pd(*bp.add(b_base + 2));
                    c02 = _mm256_fmadd_pd(a0, w2, c02);
                    c12 = _mm256_fmadd_pd(a1, w2, c12);
                    let w3 = _mm256_set1_pd(*bp.add(b_base + 3));
                    c03 = _mm256_fmadd_pd(a0, w3, c03);
                    c13 = _mm256_fmadd_pd(a1, w3, c13);
                }
            }
            // SAFETY: `(j + 3) * nr + r + 8 <= h_dim * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add(j * nr + r + 4), c10);
                _mm256_storeu_pd(op.add((j + 1) * nr + r), c01);
                _mm256_storeu_pd(op.add((j + 1) * nr + r + 4), c11);
                _mm256_storeu_pd(op.add((j + 2) * nr + r), c02);
                _mm256_storeu_pd(op.add((j + 2) * nr + r + 4), c12);
                _mm256_storeu_pd(op.add((j + 3) * nr + r), c03);
                _mm256_storeu_pd(op.add((j + 3) * nr + r + 4), c13);
            }
            r += 8;
        }
        while r + 4 <= nr {
            let (mut c00, mut c01, mut c02, mut c03) = (zero, zero, zero, zero);
            for l in 0..c_dim {
                // SAFETY: `l * nr + r + 4 <= c_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(l * nr + r));
                    let b_base = l * h_dim + j;
                    c00 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b_base)), c00);
                    c01 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b_base + 1)), c01);
                    c02 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b_base + 2)), c02);
                    c03 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(b_base + 3)), c03);
                }
            }
            // SAFETY: `(j + 3) * nr + r + 4 <= h_dim * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add((j + 1) * nr + r), c01);
                _mm256_storeu_pd(op.add((j + 2) * nr + r), c02);
                _mm256_storeu_pd(op.add((j + 3) * nr + r), c03);
            }
            r += 4;
        }
        while r < nr {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
            for l in 0..c_dim {
                let ail = a[l * nr + r];
                let b_base = l * h_dim + j;
                s0 = ail.mul_add(b[b_base], s0);
                s1 = ail.mul_add(b[b_base + 1], s1);
                s2 = ail.mul_add(b[b_base + 2], s2);
                s3 = ail.mul_add(b[b_base + 3], s3);
            }
            // SAFETY: `(j + 3) * nr + r < h_dim * nr`.
            unsafe {
                *op.add(j * nr + r) = s0;
                *op.add((j + 1) * nr + r) = s1;
                *op.add((j + 2) * nr + r) = s2;
                *op.add((j + 3) * nr + r) = s3;
            }
            r += 1;
        }
        j += 4;
    }

    while j < h_dim {
        let mut r = 0_usize;
        while r + 8 <= nr {
            let (mut c00, mut c10) = (zero, zero);
            for l in 0..c_dim {
                // SAFETY: `l * nr + r + 8 <= c_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(l * nr + r));
                    let a1 = _mm256_loadu_pd(ap.add(l * nr + r + 4));
                    let w0 = _mm256_set1_pd(*bp.add(l * h_dim + j));
                    c00 = _mm256_fmadd_pd(a0, w0, c00);
                    c10 = _mm256_fmadd_pd(a1, w0, c10);
                }
            }
            // SAFETY: `j * nr + r + 8 <= h_dim * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
                _mm256_storeu_pd(op.add(j * nr + r + 4), c10);
            }
            r += 8;
        }
        while r + 4 <= nr {
            let mut c00 = zero;
            for l in 0..c_dim {
                // SAFETY: `l * nr + r + 4 <= c_dim * nr`.
                unsafe {
                    let a0 = _mm256_loadu_pd(ap.add(l * nr + r));
                    c00 = _mm256_fmadd_pd(a0, _mm256_set1_pd(*bp.add(l * h_dim + j)), c00);
                }
            }
            // SAFETY: `j * nr + r + 4 <= h_dim * nr`.
            unsafe {
                _mm256_storeu_pd(op.add(j * nr + r), c00);
            }
            r += 4;
        }
        while r < nr {
            let mut s0 = 0.0;
            for l in 0..c_dim {
                s0 = a[l * nr + r].mul_add(b[l * h_dim + j], s0);
            }
            // SAFETY: `j * nr + r < h_dim * nr`.
            unsafe {
                *op.add(j * nr + r) = s0;
            }
            r += 1;
        }
        j += 1;
    }
}

/// `out (m_out x n_out) += a^T (m_out x nr) * b (nr x n_out)` where `a` (`nr x m_out`) and
/// `b` (`nr x n_out`) are column-major, using a `4 x 2` AVX2+FMA register tile (8 YMM
/// accumulators, 0 spills, 4-wide vector store into `out`).
#[cfg(all(
    target_arch = "x86_64",
    any(not(miri), all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn gemm_at_b_accum_avx2(
    nr: usize,
    m_out: usize,
    n_out: usize,
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };

    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let op = out.as_mut_ptr();
    let zero = _mm256_setzero_pd();

    let mut j = 0_usize;
    while j + 2 <= n_out {
        let b0_base = j * nr;
        let b1_base = (j + 1) * nr;
        let o0_base = j * m_out;
        let o1_base = (j + 1) * m_out;

        let mut k = 0_usize;
        while k + 4 <= m_out {
            let (mut a00, mut a10, mut a20, mut a30) = (zero, zero, zero, zero);
            let (mut a01, mut a11, mut a21, mut a31) = (zero, zero, zero, zero);
            let k0 = k * nr;
            let k1 = (k + 1) * nr;
            let k2 = (k + 2) * nr;
            let k3 = (k + 3) * nr;
            let mut i = 0_usize;
            while i + 4 <= nr {
                // SAFETY: `i + 4 <= nr`, `k + 4 <= m_out`, `j + 2 <= n_out`.
                unsafe {
                    let b0 = _mm256_loadu_pd(bp.add(b0_base + i));
                    let b1 = _mm256_loadu_pd(bp.add(b1_base + i));
                    let x0 = _mm256_loadu_pd(ap.add(k0 + i));
                    a00 = _mm256_fmadd_pd(x0, b0, a00);
                    a01 = _mm256_fmadd_pd(x0, b1, a01);
                    let x1 = _mm256_loadu_pd(ap.add(k1 + i));
                    a10 = _mm256_fmadd_pd(x1, b0, a10);
                    a11 = _mm256_fmadd_pd(x1, b1, a11);
                    let x2 = _mm256_loadu_pd(ap.add(k2 + i));
                    a20 = _mm256_fmadd_pd(x2, b0, a20);
                    a21 = _mm256_fmadd_pd(x2, b1, a21);
                    let x3 = _mm256_loadu_pd(ap.add(k3 + i));
                    a30 = _mm256_fmadd_pd(x3, b0, a30);
                    a31 = _mm256_fmadd_pd(x3, b1, a31);
                }
                i += 4;
            }
            let s0 = hsum4_pd(a00, a10, a20, a30);
            let s1 = hsum4_pd(a01, a11, a21, a31);
            // SAFETY: `o1_base + k + 4 <= m_out * n_out`.
            unsafe {
                _mm256_storeu_pd(
                    op.add(o0_base + k),
                    _mm256_add_pd(_mm256_loadu_pd(op.add(o0_base + k)), s0),
                );
                _mm256_storeu_pd(
                    op.add(o1_base + k),
                    _mm256_add_pd(_mm256_loadu_pd(op.add(o1_base + k)), s1),
                );
            }
            while i < nr {
                let bv0 = b[b0_base + i];
                let bv1 = b[b1_base + i];
                for m in 0..4 {
                    let xv = a[(k + m) * nr + i];
                    // SAFETY: `o1_base + k + m < m_out * n_out`.
                    unsafe {
                        let p0 = op.add(o0_base + k + m);
                        *p0 = xv.mul_add(bv0, *p0);
                        let p1 = op.add(o1_base + k + m);
                        *p1 = xv.mul_add(bv1, *p1);
                    }
                }
                i += 1;
            }
            k += 4;
        }
        while k < m_out {
            let (mut a00, mut a01) = (zero, zero);
            let k0 = k * nr;
            let mut i = 0_usize;
            while i + 4 <= nr {
                // SAFETY: `i + 4 <= nr`.
                unsafe {
                    let x0 = _mm256_loadu_pd(ap.add(k0 + i));
                    a00 = _mm256_fmadd_pd(x0, _mm256_loadu_pd(bp.add(b0_base + i)), a00);
                    a01 = _mm256_fmadd_pd(x0, _mm256_loadu_pd(bp.add(b1_base + i)), a01);
                }
                i += 4;
            }
            let mut s0 = hsum256_pd(a00);
            let mut s1 = hsum256_pd(a01);
            while i < nr {
                let xv = a[k0 + i];
                s0 = xv.mul_add(b[b0_base + i], s0);
                s1 = xv.mul_add(b[b1_base + i], s1);
                i += 1;
            }
            // SAFETY: `o1_base + k < m_out * n_out`.
            unsafe {
                *op.add(o0_base + k) += s0;
                *op.add(o1_base + k) += s1;
            }
            k += 1;
        }
        j += 2;
    }

    while j < n_out {
        let b0_base = j * nr;
        let o0_base = j * m_out;
        let mut k = 0_usize;
        while k + 4 <= m_out {
            let (mut a00, mut a10, mut a20, mut a30) = (zero, zero, zero, zero);
            let k0 = k * nr;
            let k1 = (k + 1) * nr;
            let k2 = (k + 2) * nr;
            let k3 = (k + 3) * nr;
            let mut i = 0_usize;
            while i + 4 <= nr {
                // SAFETY: `i + 4 <= nr` and `k + 4 <= m_out`.
                unsafe {
                    let b0 = _mm256_loadu_pd(bp.add(b0_base + i));
                    a00 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(k0 + i)), b0, a00);
                    a10 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(k1 + i)), b0, a10);
                    a20 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(k2 + i)), b0, a20);
                    a30 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(k3 + i)), b0, a30);
                }
                i += 4;
            }
            let s0 = hsum4_pd(a00, a10, a20, a30);
            // SAFETY: `o0_base + k + 4 <= m_out * n_out`.
            unsafe {
                _mm256_storeu_pd(
                    op.add(o0_base + k),
                    _mm256_add_pd(_mm256_loadu_pd(op.add(o0_base + k)), s0),
                );
            }
            while i < nr {
                let bv0 = b[b0_base + i];
                for m in 0..4 {
                    let xv = a[(k + m) * nr + i];
                    // SAFETY: `o0_base + k + m < m_out * n_out`.
                    unsafe {
                        let p0 = op.add(o0_base + k + m);
                        *p0 = xv.mul_add(bv0, *p0);
                    }
                }
                i += 1;
            }
            k += 4;
        }
        while k < m_out {
            let mut a00 = zero;
            let k0 = k * nr;
            let mut i = 0_usize;
            while i + 4 <= nr {
                // SAFETY: `i + 4 <= nr`.
                unsafe {
                    a00 = _mm256_fmadd_pd(
                        _mm256_loadu_pd(ap.add(k0 + i)),
                        _mm256_loadu_pd(bp.add(b0_base + i)),
                        a00,
                    );
                }
                i += 4;
            }
            let mut s0 = hsum256_pd(a00);
            while i < nr {
                s0 = a[k0 + i].mul_add(b[b0_base + i], s0);
                i += 1;
            }
            // SAFETY: `o0_base + k < m_out * n_out`.
            unsafe {
                *op.add(o0_base + k) += s0;
            }
            k += 1;
        }
        j += 1;
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    fn normals(n: usize, seed: u64, scale: f64) -> Vec<f64> {
        let mut r = Substream::new(seed, PhaseDomain::Production, 0, 0);
        (0..n).map(|_| scale * r.normal_f64()).collect()
    }

    /// Naive reference forward + gradient for a 2-layer tanh MLP with either softmax or logit head.
    #[allow(clippy::too_many_arguments)]
    fn naive_mlp_ref(
        n: usize,
        d_in: usize,
        h: usize,
        c: usize,
        has_b1: bool,
        has_b2: bool,
        x_col: &[f64],
        params: &[f64],
        head: &DenseHead,
    ) -> (f64, Vec<f64>) {
        let n_w1 = d_in * h;
        let n_b1 = if has_b1 { h } else { 0 };
        let n_w2 = h * c;
        let (w1, rest) = params.split_at(n_w1);
        let (b1, rest) = rest.split_at(n_b1);
        let (w2, b2) = rest.split_at(n_w2);

        let mut loss = 0.0_f64;
        let mut g = vec![0.0_f64; params.len()];
        let (g_w1, rest) = g.split_at_mut(n_w1);
        let (g_b1, rest) = rest.split_at_mut(n_b1);
        let (g_w2, g_b2) = rest.split_at_mut(n_w2);

        for i in 0..n {
            let mut act = vec![0.0; h];
            for j in 0..h {
                let mut pre = if has_b1 { b1[j] } else { 0.0 };
                for k in 0..d_in {
                    pre += x_col[k * n + i] * w1[j * d_in + k];
                }
                act[j] = pre.tanh();
            }
            let mut logits = vec![0.0; c];
            for l in 0..c {
                let mut z = if has_b2 { b2[l] } else { 0.0 };
                for j in 0..h {
                    z += act[j] * w2[l * h + j];
                }
                logits[l] = z;
            }
            let mut dlogits = vec![0.0; c];
            match head {
                DenseHead::SoftmaxCrossEntropy { y } => {
                    let mut m = logits[0];
                    for &v in &logits[1..] {
                        if v.is_nan() || v > m {
                            m = v;
                        }
                    }
                    let (lse, probs) = if m.is_finite() {
                        let exps: Vec<f64> = logits.iter().map(|&v| (v - m).exp()).collect();
                        let s: f64 = exps.iter().sum();
                        (m + s.ln(), exps.into_iter().map(|e| e / s).collect())
                    } else if m == f64::NEG_INFINITY {
                        (f64::NEG_INFINITY, vec![0.0; c])
                    } else {
                        (m, vec![f64::NAN; c])
                    };
                    let yi = y[i] as usize;
                    loss += logits[yi] - lse;
                    for l in 0..c {
                        dlogits[l] = if l == yi { 1.0 } else { 0.0 } - probs[l];
                    }
                }
                DenseHead::BinomialLogit { y, trials } => {
                    let z = logits[0];
                    let e = (-z.abs()).exp();
                    let sp = if z > 0.0 { z + e.ln_1p() } else { e.ln_1p() };
                    let sig = if z > 0.0 {
                        1.0 / (1.0 + e)
                    } else {
                        e / (1.0 + e)
                    };
                    if y[i] != 0.0 {
                        loss += y[i] * z;
                    }
                    if trials[i] != 0.0 {
                        loss -= trials[i] * sp;
                    }
                    dlogits[0] = y[i] - trials[i] * sig;
                }
            }
            if has_b2 {
                for l in 0..c {
                    g_b2[l] += dlogits[l];
                }
            }
            for l in 0..c {
                for j in 0..h {
                    g_w2[l * h + j] += act[j] * dlogits[l];
                }
            }
            for j in 0..h {
                let mut dact = 0.0;
                for l in 0..c {
                    dact += dlogits[l] * w2[l * h + j];
                }
                let dpre = dact * (1.0 - act[j] * act[j]);
                if has_b1 {
                    g_b1[j] += dpre;
                }
                for k in 0..d_in {
                    g_w1[j * d_in + k] += x_col[k * n + i] * dpre;
                }
            }
        }
        (loss, g)
    }

    #[test]
    fn fused_mlp_matches_naive_and_richardson_fd_across_shapes_and_remainders() {
        let softmax_shapes = [
            (1, 3, 1, 2, true, true),
            (1, 5, 8, 10, true, true),
            (7, 4, 1, 2, false, false),
            (9, 6, 8, 3, true, false),
            (15, 7, 16, 5, false, true),
            (23, 5, 8, 10, true, true),
            (24, 8, 8, 10, true, true),
            (25, 9, 16, 6, true, true),
            (50, 12, 8, 10, true, true),
            // Exceeds STACK_WIDTH (32) to exercise heap tile buffers.
            (27, 5, 35, 34, true, true),
        ];
        for (idx, &(n, d_in, h, c, has_b1, has_b2)) in softmax_shapes.iter().enumerate() {
            let x = normals(n * d_in, 100 + idx as u64, 0.5);
            let y: Vec<u32> = (0..n)
                .map(|i| u32::try_from((i * 7 + 3) % c).unwrap())
                .collect();
            let head = DenseHead::SoftmaxCrossEntropy { y };
            let mlp = FusedDenseMlp::new(n, d_in, h, c, has_b1, has_b2, &x, head.clone());
            let params = normals(mlp.n_in(), 200 + idx as u64, 0.4);
            let (ref_loss, ref_g) =
                naive_mlp_ref(n, d_in, h, c, has_b1, has_b2, &x, &params, &head);

            let mut out_grad = [0.0];
            let mut work = vec![0.0; mlp.n_work()];
            mlp.forward::<true>(&params, &mut out_grad, &mut work);
            let mut out_val = [0.0];
            mlp.forward::<false>(&params, &mut out_val, &mut []);

            assert!(
                (out_grad[0] - ref_loss).abs() <= 1e-12 * ref_loss.abs().max(1.0),
                "softmax ({n},{d_in},{h},{c}): {} vs {ref_loss}",
                out_grad[0]
            );
            assert!(
                (out_val[0] - out_grad[0]).abs() <= 1e-14 * ref_loss.abs().max(1.0),
                "val-only vs grad-fwd mismatch"
            );

            let scale = -1.75_f64;
            let mut g_in = normals(mlp.n_in(), 300 + idx as u64, 0.2);
            let init = g_in.clone();
            FusedDenseMlp::vjp(&work, &[scale], &mut g_in);
            let top = ref_g.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (k, ((&got, &base), &want)) in g_in.iter().zip(&init).zip(&ref_g).enumerate() {
                let d = got - base;
                let w = scale * want;
                assert!(
                    (d - w).abs() <= 1e-12 * top * scale.abs(),
                    "softmax ({n},{d_in},{h},{c}) grad[{k}]: {d} vs {w}"
                );
            }

            // 4th-order Richardson finite differences on representative shapes (<= 1e-10).
            if mlp.n_in() <= 250 {
                let step = 1e-3;
                let eval_at = |pt: &[f64]| {
                    let mut o = [0.0];
                    mlp.forward::<false>(pt, &mut o, &mut []);
                    o[0]
                };
                for p in 0..mlp.n_in() {
                    let at = |delta: f64| {
                        let mut pt = params.clone();
                        pt[p] += delta;
                        eval_at(&pt)
                    };
                    let fd = (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step)))
                        / (12.0 * step);
                    assert!(
                        (work[p] - fd).abs() <= 1e-10 * top,
                        "softmax ({n},{d_in},{h},{c}) Richardson FD[{p}]: {} vs {fd}",
                        work[p]
                    );
                }
            }
        }

        // BinomialLogit head across remainders & shapes (`C = 1`).
        for (idx, &(n, d_in, h, has_b1, has_b2)) in [
            (1, 3, 1, true, true),
            (7, 5, 8, true, true),
            (23, 30, 8, true, true),
            (25, 11, 16, false, true),
            (49, 7, 3, true, false),
        ]
        .iter()
        .enumerate()
        {
            let x = normals(n * d_in, 400 + idx as u64, 0.5);
            let y: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
            let trials: Vec<f64> = (0..n).map(|i| ((i % 3) + 1) as f64).collect();
            let head = DenseHead::BinomialLogit { y, trials };
            let mlp = FusedDenseMlp::new(n, d_in, h, 1, has_b1, has_b2, &x, head.clone());
            let params = normals(mlp.n_in(), 500 + idx as u64, 0.35);
            let (ref_loss, ref_g) =
                naive_mlp_ref(n, d_in, h, 1, has_b1, has_b2, &x, &params, &head);

            let mut out = [0.0];
            let mut work = vec![0.0; mlp.n_work()];
            mlp.forward::<true>(&params, &mut out, &mut work);
            assert!(
                (out[0] - ref_loss).abs() <= 1e-12 * ref_loss.abs().max(1.0),
                "logit ({n},{d_in},{h}): {} vs {ref_loss}",
                out[0]
            );
            let top = ref_g.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (k, (&got, &want)) in work.iter().zip(&ref_g).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-12 * top,
                    "logit ({n},{d_in},{h}) grad[{k}]: {got} vs {want}"
                );
            }
            if mlp.n_in() <= 200 {
                let step = 1e-3;
                for p in 0..mlp.n_in() {
                    let at = |delta: f64| {
                        let mut pt = params.clone();
                        pt[p] += delta;
                        let mut o = [0.0];
                        mlp.forward::<false>(&pt, &mut o, &mut []);
                        o[0]
                    };
                    let fd = (8.0 * (at(step) - at(-step)) - (at(2.0 * step) - at(-2.0 * step)))
                        / (12.0 * step);
                    assert!(
                        (work[p] - fd).abs() <= 1e-10 * top,
                        "logit ({n},{d_in},{h}) Richardson FD[{p}]: {} vs {fd}",
                        work[p]
                    );
                }
            }
        }
    }

    #[test]
    fn fused_mlp_edge_cases_saturated_tanh_inf_and_nan() {
        let (n, d_in, h, c) = (11, 4, 8, 3);
        let x = normals(n * d_in, 701, 20.0);
        let y: Vec<u32> = (0..n).map(|i| u32::try_from(i % c).unwrap()).collect();
        let head = DenseHead::SoftmaxCrossEntropy { y };
        let mlp = FusedDenseMlp::new(n, d_in, h, c, true, true, &x, head.clone());

        // Saturated tanh (`|pre| >> 20`): activations saturate to ±1, dpre -> 0, finite loss & grad.
        let mut sat_params = normals(mlp.n_in(), 702, 5.0);
        for p in &mut sat_params[..d_in * h] {
            *p *= 10.0;
        }
        let (ref_loss, ref_g) = naive_mlp_ref(n, d_in, h, c, true, true, &x, &sat_params, &head);
        let mut out = [0.0];
        let mut work = vec![0.0; mlp.n_work()];
        mlp.forward::<true>(&sat_params, &mut out, &mut work);
        assert!(out[0].is_finite());
        assert!((out[0] - ref_loss).abs() <= 1e-12 * ref_loss.abs().max(1.0));
        let top = ref_g.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (&got, &want) in work.iter().zip(&ref_g) {
            assert!(got.is_finite());
            assert!((got - want).abs() <= 1e-12 * top);
        }

        // NaN bias propagates NaN to output and gradients.
        let mut nan_params = normals(mlp.n_in(), 703, 0.2);
        *nan_params.last_mut().unwrap() = f64::NAN;
        mlp.forward::<true>(&nan_params, &mut out, &mut work);
        assert!(out[0].is_nan());
        assert!(work.iter().any(|v| v.is_nan()));

        // +Inf bias in softmax produces NaN loss (`+inf - +inf`) and NaN gradients.
        let mut inf_params = normals(mlp.n_in(), 704, 0.2);
        *inf_params.last_mut().unwrap() = f64::INFINITY;
        mlp.forward::<true>(&inf_params, &mut out, &mut work);
        assert!(out[0].is_nan());
        assert!(work.iter().any(|v| v.is_nan()));
    }

    #[test]
    fn fused_mlp_avx2_pointer_helpers_miri_smoke() {
        // Exercises every tile/microkernel remainder path (rows: 1, 3, 7, 9, 24, 25; cols/hidden:
        // 1, 2, 3, 5, 8; with/without biases; softmax & binomial logit; val-only & grad+vjp).
        for (idx, &(n, d_in, h, c, has_b1, has_b2)) in [
            (1, 3, 1, 2, true, true),
            (7, 5, 5, 3, false, true),
            (9, 6, 8, 5, true, false),
            (25, 5, 5, 4, true, true),
        ]
        .iter()
        .enumerate()
        {
            let x = normals(n * d_in, 800 + idx as u64, 0.5);
            let y: Vec<u32> = (0..n).map(|i| u32::try_from(i % c).unwrap()).collect();
            let head = DenseHead::SoftmaxCrossEntropy { y };
            let mlp = FusedDenseMlp::new(n, d_in, h, c, has_b1, has_b2, &x, head.clone());
            let params = normals(mlp.n_in(), 900 + idx as u64, 0.4);
            let (ref_loss, ref_g) =
                naive_mlp_ref(n, d_in, h, c, has_b1, has_b2, &x, &params, &head);
            let mut out = [0.0];
            let mut work = vec![0.0; mlp.n_work()];
            mlp.forward::<true>(&params, &mut out, &mut work);
            assert!((out[0] - ref_loss).abs() <= 1e-12 * ref_loss.abs().max(1.0));
            let top = ref_g.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (&g, &w) in work.iter().zip(&ref_g) {
                assert!((g - w).abs() <= 1e-12 * top);
            }
            let mut out_val = [0.0];
            mlp.forward::<false>(&params, &mut out_val, &mut []);
            assert!((out_val[0] - out[0]).abs() <= 1e-13 * ref_loss.abs().max(1.0));
        }

        // BinomialLogit head (`C = 1`) with remainder rows.
        let (n, d_in, h) = (13, 5, 5);
        let x = normals(n * d_in, 950, 0.4);
        let y: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let trials = vec![2.0; n];
        let head = DenseHead::BinomialLogit { y, trials };
        let mlp = FusedDenseMlp::new(n, d_in, h, 1, true, true, &x, head.clone());
        let params = normals(mlp.n_in(), 951, 0.3);
        let (ref_loss, ref_g) = naive_mlp_ref(n, d_in, h, 1, true, true, &x, &params, &head);
        let mut out = [0.0];
        let mut work = vec![0.0; mlp.n_work()];
        mlp.forward::<true>(&params, &mut out, &mut work);
        assert!((out[0] - ref_loss).abs() <= 1e-12 * ref_loss.abs().max(1.0));
        let top = ref_g.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (&g, &w) in work.iter().zip(&ref_g) {
            assert!((g - w).abs() <= 1e-12 * top);
        }
    }
}
