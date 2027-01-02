//! Pure-Rust neural network, optimizer, Student-$t$, and Rational-Quadratic Spline primitives.
//!
//! Zero external BLAS/LAPACK, zero OS threads, WASM-clean, deterministic via `Substream`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use faer::{Accum, MatMut, MatRef, Par};
use numenomics_core::rng::Substream;
use numenomics_core::special::{HALF_LN_2PI, lgamma, sigmoid, softplus};
use serde::{Deserialize, Serialize};

/// Minimum spline bin width for RQS.
pub(crate) const RQS_MIN_BIN_WIDTH: f64 = 1e-3;
/// Minimum spline bin height for RQS.
pub(crate) const RQS_MIN_BIN_HEIGHT: f64 = 1e-3;
/// Minimum spline knot derivative for RQS.
pub(crate) const RQS_MIN_DERIVATIVE: f64 = 1e-3;
/// Maximum supported RQS bins for stack-resident arrays.
pub const RQS_MAX_BINS: usize = 16;

/// `SiLU(x) = x * sigmoid(x)`.
#[inline]
pub(crate) fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// Derivative `d/dx SiLU(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))`.
#[inline]
pub(crate) fn silu_deriv(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// Sample `Gamma(alpha, rate = 1)` via Marsaglia & Tsang (2000) using `Substream`.
pub(crate) fn sample_gamma(alpha: f64, rng: &mut Substream) -> f64 {
    if alpha < 1.0 {
        let g = sample_gamma(alpha + 1.0, rng);
        let u = rng.uniform_f64();
        return g * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let z = rng.normal_f64();
        let v_root = 1.0 + c * z;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = rng.uniform_f64();
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 {
            return d * v;
        }
        if u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Sample `Chi2(df)` = `2 * Gamma(df / 2, 1)`.
#[inline]
pub(crate) fn sample_chi2(df: f64, rng: &mut Substream) -> f64 {
    2.0 * sample_gamma(0.5 * df, rng)
}

/// Sample isotropic multivariate Student-t(`df`, 0, `I`) into `out`.
pub(crate) fn sample_standard_t(df: f64, rng: &mut Substream, out: &mut [f64]) {
    let chi2 = sample_chi2(df, rng);
    let scale = (df / chi2).sqrt();
    for x in out.iter_mut() {
        *x = rng.normal_f64() * scale;
    }
}

/// Exact log-density of isotropic multivariate Student-t(`df`, 0, `I`) at `x`.
pub(crate) fn log_pdf_standard_t(x: &[f64], df: f64) -> f64 {
    let d = x.len() as f64;
    let sq_norm: f64 = x.iter().map(|&v| v * v).sum();
    let log_norm = lgamma(f64::midpoint(df, d)) - lgamma(0.5 * df) - 0.5 * d * (df * PI).ln();
    log_norm - f64::midpoint(df, d) * (sq_norm / df).ln_1p()
}

/// Exact log-density of standard multivariate normal `N(0, I_d)` at `x`.
pub(crate) fn log_pdf_standard_normal(x: &[f64]) -> f64 {
    let d = x.len() as f64;
    let sq_norm: f64 = x.iter().map(|&v| v * v).sum();
    -d * HALF_LN_2PI - 0.5 * sq_norm
}

/// Sample an index from normalized probabilities `probs` (must sum to ~1).
pub(crate) fn sample_categorical(probs: &[f64], rng: &mut Substream) -> usize {
    let u = rng.uniform_f64();
    let mut cdf = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u <= cdf {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

/// Deterministic Fisher-Yates shuffle using `Substream`.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn shuffle_indices(indices: &mut [usize], rng: &mut Substream) {
    let n = indices.len();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
}

/// Dense affine layer `y = W x + b` (`W` stored row-major `[out_dim, in_dim]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Linear {
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) w: Vec<f64>,
    pub(crate) b: Vec<f64>,
}

impl Linear {
    pub(crate) fn new_xavier(
        in_dim: usize,
        out_dim: usize,
        scale: f64,
        rng: &mut Substream,
    ) -> Self {
        let std = scale / (in_dim.max(1) as f64).sqrt();
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            w.push(std * rng.normal_f64());
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
        }
    }

    pub(crate) fn new_zeros(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            w: vec![0.0; out_dim * in_dim],
            b: vec![0.0; out_dim],
        }
    }

    #[inline]
    pub(crate) fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }

    #[inline]
    pub(crate) fn forward(&self, x: &[f64], out: &mut [f64]) {
        let in_d = self.in_dim;
        for o in 0..self.out_dim {
            let row = &self.w[o * in_d..(o + 1) * in_d];
            let mut acc = self.b[o];
            for i in 0..in_d {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }

    /// 4x4 register-blocked pure-Rust batched linear forward (`out = x * W^T + b`).
    /// Bit-identical to [`Self::forward`] per row (identical left-to-right summation order,
    /// independent of `batch_size`).
    pub(crate) fn forward_batch_blocked(&self, x: &[f64], batch: usize, out: &mut [f64]) {
        if batch == 0 || self.out_dim == 0 {
            return;
        }
        debug_assert_eq!(x.len(), batch * self.in_dim);
        debug_assert_eq!(out.len(), batch * self.out_dim);
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        let mut b = 0;
        while b + 4 <= batch {
            let x0 = &x[b * in_d..(b + 1) * in_d];
            let x1 = &x[(b + 1) * in_d..(b + 2) * in_d];
            let x2 = &x[(b + 2) * in_d..(b + 3) * in_d];
            let x3 = &x[(b + 3) * in_d..(b + 4) * in_d];
            let mut o = 0;
            while o + 4 <= out_d {
                let w0 = &self.w[o * in_d..(o + 1) * in_d];
                let w1 = &self.w[(o + 1) * in_d..(o + 2) * in_d];
                let w2 = &self.w[(o + 2) * in_d..(o + 3) * in_d];
                let w3 = &self.w[(o + 3) * in_d..(o + 4) * in_d];
                let (b0, b1, b2, b3) = (self.b[o], self.b[o + 1], self.b[o + 2], self.b[o + 3]);
                let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2, b3);
                let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2, b3);
                let (mut c20, mut c21, mut c22, mut c23) = (b0, b1, b2, b3);
                let (mut c30, mut c31, mut c32, mut c33) = (b0, b1, b2, b3);
                for i in 0..in_d {
                    let (v0, v1, v2, v3) = (x0[i], x1[i], x2[i], x3[i]);
                    let (r0, r1, r2, r3) = (w0[i], w1[i], w2[i], w3[i]);
                    c00 += r0 * v0;
                    c01 += r1 * v0;
                    c02 += r2 * v0;
                    c03 += r3 * v0;
                    c10 += r0 * v1;
                    c11 += r1 * v1;
                    c12 += r2 * v1;
                    c13 += r3 * v1;
                    c20 += r0 * v2;
                    c21 += r1 * v2;
                    c22 += r2 * v2;
                    c23 += r3 * v2;
                    c30 += r0 * v3;
                    c31 += r1 * v3;
                    c32 += r2 * v3;
                    c33 += r3 * v3;
                }
                let r0 = &mut out[b * out_d + o..b * out_d + o + 4];
                r0[0] = c00;
                r0[1] = c01;
                r0[2] = c02;
                r0[3] = c03;
                let r1 = &mut out[(b + 1) * out_d + o..(b + 1) * out_d + o + 4];
                r1[0] = c10;
                r1[1] = c11;
                r1[2] = c12;
                r1[3] = c13;
                let r2 = &mut out[(b + 2) * out_d + o..(b + 2) * out_d + o + 4];
                r2[0] = c20;
                r2[1] = c21;
                r2[2] = c22;
                r2[3] = c23;
                let r3 = &mut out[(b + 3) * out_d + o..(b + 3) * out_d + o + 4];
                r3[0] = c30;
                r3[1] = c31;
                r3[2] = c32;
                r3[3] = c33;
                o += 4;
            }
            while o < out_d {
                let row = &self.w[o * in_d..(o + 1) * in_d];
                let bias = self.b[o];
                let (mut a0, mut a1, mut a2, mut a3) = (bias, bias, bias, bias);
                for i in 0..in_d {
                    let w = row[i];
                    a0 += w * x0[i];
                    a1 += w * x1[i];
                    a2 += w * x2[i];
                    a3 += w * x3[i];
                }
                out[b * out_d + o] = a0;
                out[(b + 1) * out_d + o] = a1;
                out[(b + 2) * out_d + o] = a2;
                out[(b + 3) * out_d + o] = a3;
                o += 1;
            }
            b += 4;
        }
        while b < batch {
            self.forward(
                &x[b * in_d..(b + 1) * in_d],
                &mut out[b * out_d..(b + 1) * out_d],
            );
            b += 1;
        }
    }

    /// Batched `faer` GEMM forward pass: `out = x * W^T + 1 * b^T` for row-major
    /// `x: [batch_size, in_dim]` and `out: [batch_size, out_dim]`.
    pub(crate) fn forward_batch(&self, x: &[f64], batch_size: usize, out: &mut [f64]) {
        if batch_size == 0 || self.out_dim == 0 {
            return;
        }
        debug_assert_eq!(x.len(), batch_size * self.in_dim);
        debug_assert_eq!(out.len(), batch_size * self.out_dim);
        if self.in_dim > 0 {
            // Row-major `[rows, cols]` is zero-copy identical to column-major `[cols, rows]`.
            // Compute `Out^T = W * X^T` with a column-major destination (`row_stride == 1`)
            // so `faer`'s native SIMD microkernel runs directly with explicit `Par::Seq`.
            let x_t = MatRef::from_column_major_slice(x, self.in_dim, batch_size);
            let w_t = MatRef::from_column_major_slice(&self.w, self.in_dim, self.out_dim);
            let out_t = MatMut::from_column_major_slice_mut(out, self.out_dim, batch_size);
            faer::linalg::matmul::matmul(
                out_t,
                Accum::Replace,
                w_t.transpose(),
                x_t,
                1.0,
                Par::Seq,
            );
            for row in out.chunks_exact_mut(self.out_dim) {
                for (y, &bi) in row.iter_mut().zip(self.b.iter()) {
                    *y += bi;
                }
            }
        } else {
            for row in out.chunks_exact_mut(self.out_dim) {
                row.copy_from_slice(&self.b);
            }
        }
    }

    /// Accumulate parameter gradients into `(gw, gb)` and write `dx = W^T dy`.
    #[inline]
    pub(crate) fn backward_accum(
        &self,
        x: &[f64],
        dy: &[f64],
        gw: &mut [f64],
        gb: &mut [f64],
        dx: &mut [f64],
    ) {
        let in_d = self.in_dim;
        dx.fill(0.0);
        for o in 0..self.out_dim {
            let dyo = dy[o];
            gb[o] += dyo;
            let row = &self.w[o * in_d..(o + 1) * in_d];
            let grow = &mut gw[o * in_d..(o + 1) * in_d];
            for i in 0..in_d {
                grow[i] += dyo * x[i];
                dx[i] += row[i] * dyo;
            }
        }
    }

    /// Batched `faer` GEMM backward pass: accumulates `gw += dy^T * x`, `gb += sum_rows(dy)`,
    /// and overwrites `dx = dy * W` for row-major `[batch_size, dim]` slices.
    pub(crate) fn backward_batch(
        &self,
        x: &[f64],
        dy: &[f64],
        batch_size: usize,
        gw: &mut [f64],
        gb: &mut [f64],
        dx: &mut [f64],
    ) {
        if batch_size == 0 || self.out_dim == 0 {
            if self.out_dim == 0 {
                dx.fill(0.0);
            }
            return;
        }
        debug_assert_eq!(x.len(), batch_size * self.in_dim);
        debug_assert_eq!(dy.len(), batch_size * self.out_dim);
        debug_assert_eq!(gw.len(), self.out_dim * self.in_dim);
        debug_assert_eq!(gb.len(), self.out_dim);
        debug_assert_eq!(dx.len(), batch_size * self.in_dim);

        if self.in_dim > 0 {
            let x_t = MatRef::from_column_major_slice(x, self.in_dim, batch_size);
            let dy_t = MatRef::from_column_major_slice(dy, self.out_dim, batch_size);
            let w_t = MatRef::from_column_major_slice(&self.w, self.in_dim, self.out_dim);
            let gw_t = MatMut::from_column_major_slice_mut(gw, self.in_dim, self.out_dim);
            let dx_t = MatMut::from_column_major_slice_mut(dx, self.in_dim, batch_size);

            // gw^T += X^T * dY
            faer::linalg::matmul::matmul(gw_t, Accum::Add, x_t, dy_t.transpose(), 1.0, Par::Seq);
            // dX^T = W^T * dY^T
            faer::linalg::matmul::matmul(dx_t, Accum::Replace, w_t, dy_t, 1.0, Par::Seq);
        }
        for dy_row in dy.chunks_exact(self.out_dim) {
            for (gbi, &dyo) in gb.iter_mut().zip(dy_row.iter()) {
                *gbi += dyo;
            }
        }
    }

    /// Update `(w, b)` in-place via `AdamState` without intermediate flattening.
    pub(crate) fn adam_step(
        &mut self,
        gw: &[f64],
        gb: &[f64],
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
    ) {
        adam.step_slice(offset, &mut self.w, gw, step);
        adam.step_slice(offset, &mut self.b, gb, step);
    }

    /// Append `(w, b)` into a flat parameter buffer.
    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        dst.extend_from_slice(&self.w);
        dst.extend_from_slice(&self.b);
    }

    /// Load `(w, b)` from a flat slice starting at `offset`, advancing `offset`.
    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        let wn = self.w.len();
        self.w.copy_from_slice(&src[*offset..*offset + wn]);
        *offset += wn;
        let bn = self.b.len();
        self.b.copy_from_slice(&src[*offset..*offset + bn]);
        *offset += bn;
    }
}

/// 2-hidden-layer `SiLU` MLP with residual connection on the second hidden layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ResMlp {
    pub(crate) l0: Linear,
    pub(crate) l1: Linear,
    pub(crate) l2: Linear,
    pub(crate) hidden_dim: usize,
    pub(crate) out_dim: usize,
}

/// Forward activation cache for [`ResMlp`].
#[derive(Clone, Debug)]
pub(crate) struct ResMlpCache {
    pub(crate) z0: Vec<f64>,
    pub(crate) h0: Vec<f64>,
    pub(crate) z1: Vec<f64>,
    pub(crate) h1: Vec<f64>,
}

/// Reusable zero-allocation batch workspace and activation cache for [`ResMlp`].
#[derive(Clone, Debug, Default)]
pub(crate) struct ResMlpBatchWorkspace {
    pub(crate) z0: Vec<f64>,
    pub(crate) h0: Vec<f64>,
    pub(crate) z1: Vec<f64>,
    pub(crate) h1: Vec<f64>,
    pub(crate) dh1: Vec<f64>,
    pub(crate) dz1: Vec<f64>,
    pub(crate) dh0: Vec<f64>,
    pub(crate) dz0: Vec<f64>,
}

impl ResMlpBatchWorkspace {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub(crate) fn ensure_forward(&mut self, batch_size: usize, hidden_dim: usize) {
        let n = batch_size * hidden_dim;
        if self.z0.len() < n {
            self.z0.resize(n, 0.0);
            self.h0.resize(n, 0.0);
            self.z1.resize(n, 0.0);
            self.h1.resize(n, 0.0);
        }
    }

    #[inline]
    pub(crate) fn ensure_backward(&mut self, batch_size: usize, hidden_dim: usize) {
        let n = batch_size * hidden_dim;
        if self.dh1.len() < n {
            self.dh1.resize(n, 0.0);
            self.dz1.resize(n, 0.0);
            self.dh0.resize(n, 0.0);
            self.dz0.resize(n, 0.0);
        }
    }
}

/// Gradient accumulator for [`ResMlp`].
#[derive(Clone, Debug)]
pub(crate) struct ResMlpGrads {
    pub(crate) gw0: Vec<f64>,
    pub(crate) gb0: Vec<f64>,
    pub(crate) gw1: Vec<f64>,
    pub(crate) gb1: Vec<f64>,
    pub(crate) gw2: Vec<f64>,
    pub(crate) gb2: Vec<f64>,
}

impl ResMlpGrads {
    pub(crate) fn zeros_like(mlp: &ResMlp) -> Self {
        Self {
            gw0: vec![0.0; mlp.l0.w.len()],
            gb0: vec![0.0; mlp.l0.b.len()],
            gw1: vec![0.0; mlp.l1.w.len()],
            gb1: vec![0.0; mlp.l1.b.len()],
            gw2: vec![0.0; mlp.l2.w.len()],
            gb2: vec![0.0; mlp.l2.b.len()],
        }
    }

    pub(crate) fn zero(&mut self) {
        self.gw0.fill(0.0);
        self.gb0.fill(0.0);
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gw2.fill(0.0);
        self.gb2.fill(0.0);
    }

    pub(crate) fn add_diff_assign(&mut self, pos: &Self, neg: &Self) {
        for (dst, (p_slice, n_slice)) in [
            (&mut self.gw0, (&pos.gw0, &neg.gw0)),
            (&mut self.gb0, (&pos.gb0, &neg.gb0)),
            (&mut self.gw1, (&pos.gw1, &neg.gw1)),
            (&mut self.gb1, (&pos.gb1, &neg.gb1)),
            (&mut self.gw2, (&pos.gw2, &neg.gw2)),
            (&mut self.gb2, (&pos.gb2, &neg.gb2)),
        ] {
            for (d, (&p, &n)) in dst.iter_mut().zip(p_slice.iter().zip(n_slice.iter())) {
                *d += p - n;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn append_to(&self, dst: &mut Vec<f64>) {
        dst.extend_from_slice(&self.gw0);
        dst.extend_from_slice(&self.gb0);
        dst.extend_from_slice(&self.gw1);
        dst.extend_from_slice(&self.gb1);
        dst.extend_from_slice(&self.gw2);
        dst.extend_from_slice(&self.gb2);
    }

    pub(crate) fn grad_sq_norm(&self) -> f64 {
        let mut sq = 0.0;
        for slice in [
            self.gw0.as_slice(),
            self.gb0.as_slice(),
            self.gw1.as_slice(),
            self.gb1.as_slice(),
            self.gw2.as_slice(),
            self.gb2.as_slice(),
        ] {
            for &g in slice {
                sq += g * g;
            }
        }
        sq
    }
}

impl ResMlp {
    pub(crate) fn new(
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        out_scale: f64,
        rng: &mut Substream,
    ) -> Self {
        Self {
            l0: Linear::new_xavier(in_dim, hidden_dim, 1.0, rng),
            l1: Linear::new_xavier(hidden_dim, hidden_dim, 0.5, rng),
            l2: if out_scale == 0.0 {
                Linear::new_zeros(hidden_dim, out_dim)
            } else {
                Linear::new_xavier(hidden_dim, out_dim, out_scale, rng)
            },
            hidden_dim,
            out_dim,
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.l0.param_count() + self.l1.param_count() + self.l2.param_count()
    }

    pub(crate) fn forward(&self, x: &[f64], out: &mut [f64]) {
        let mut z0 = vec![0.0; self.hidden_dim];
        let mut h0 = vec![0.0; self.hidden_dim];
        let mut z1 = vec![0.0; self.hidden_dim];
        let mut h1 = vec![0.0; self.hidden_dim];
        self.l0.forward(x, &mut z0);
        for i in 0..self.hidden_dim {
            h0[i] = silu(z0[i]);
        }
        self.l1.forward(&h0, &mut z1);
        for i in 0..self.hidden_dim {
            h1[i] = h0[i] + silu(z1[i]);
        }
        self.l2.forward(&h1, out);
    }

    pub(crate) fn forward_cached(&self, x: &[f64], out: &mut [f64]) -> ResMlpCache {
        let mut z0 = vec![0.0; self.hidden_dim];
        let mut h0 = vec![0.0; self.hidden_dim];
        let mut z1 = vec![0.0; self.hidden_dim];
        let mut h1 = vec![0.0; self.hidden_dim];
        self.l0.forward(x, &mut z0);
        for i in 0..self.hidden_dim {
            h0[i] = silu(z0[i]);
        }
        self.l1.forward(&h0, &mut z1);
        for i in 0..self.hidden_dim {
            h1[i] = h0[i] + silu(z1[i]);
        }
        self.l2.forward(&h1, out);
        ResMlpCache { z0, h0, z1, h1 }
    }

    pub(crate) fn backward_accum(
        &self,
        x: &[f64],
        dy: &[f64],
        cache: &ResMlpCache,
        grads: &mut ResMlpGrads,
        dx: &mut [f64],
    ) {
        let h = self.hidden_dim;
        let mut dh1 = vec![0.0; h];
        self.l2
            .backward_accum(&cache.h1, dy, &mut grads.gw2, &mut grads.gb2, &mut dh1);
        let mut dz1 = vec![0.0; h];
        for i in 0..h {
            dz1[i] = dh1[i] * silu_deriv(cache.z1[i]);
        }
        let mut dh0 = vec![0.0; h];
        self.l1
            .backward_accum(&cache.h0, &dz1, &mut grads.gw1, &mut grads.gb1, &mut dh0);
        let mut dz0 = vec![0.0; h];
        for i in 0..h {
            dz0[i] = (dh0[i] + dh1[i]) * silu_deriv(cache.z0[i]);
        }
        self.l0
            .backward_accum(x, &dz0, &mut grads.gw0, &mut grads.gb0, dx);
    }

    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        self.l0.append_params(dst);
        self.l1.append_params(dst);
        self.l2.append_params(dst);
    }

    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        self.l0.load_params(src, offset);
        self.l1.load_params(src, offset);
        self.l2.load_params(src, offset);
    }

    /// Batched `faer` GEMM forward pass caching activations in `ws`.
    pub(crate) fn forward_batch_cached(
        &self,
        x: &[f64],
        batch_size: usize,
        out: &mut [f64],
        ws: &mut ResMlpBatchWorkspace,
    ) {
        if batch_size == 0 {
            return;
        }
        let h = self.hidden_dim;
        let n = batch_size * h;
        ws.ensure_forward(batch_size, h);
        let z0 = &mut ws.z0[..n];
        let h0 = &mut ws.h0[..n];
        let z1 = &mut ws.z1[..n];
        let h1 = &mut ws.h1[..n];

        self.l0.forward_batch(x, batch_size, z0);
        for i in 0..n {
            h0[i] = silu(z0[i]);
        }
        self.l1.forward_batch(h0, batch_size, z1);
        for i in 0..n {
            h1[i] = h0[i] + silu(z1[i]);
        }
        self.l2.forward_batch(h1, batch_size, out);
    }

    /// Batched `faer` GEMM forward pass using reusable workspace `ws`.
    pub(crate) fn forward_batch(
        &self,
        x: &[f64],
        batch_size: usize,
        out: &mut [f64],
        ws: &mut ResMlpBatchWorkspace,
    ) {
        self.forward_batch_cached(x, batch_size, out, ws);
    }

    /// Bit-exact 4x4 register-blocked batched forward pass, independent of `batch_size`
    /// (matches [`Self::forward`] bit-for-bit on every row).
    pub(crate) fn forward_batch_blocked(
        &self,
        x: &[f64],
        batch_size: usize,
        out: &mut [f64],
        ws: &mut ResMlpBatchWorkspace,
    ) {
        if batch_size == 0 {
            return;
        }
        let h = self.hidden_dim;
        let n = batch_size * h;
        ws.ensure_forward(batch_size, h);
        let z0 = &mut ws.z0[..n];
        let h0 = &mut ws.h0[..n];
        let z1 = &mut ws.z1[..n];
        let h1 = &mut ws.h1[..n];
        self.l0.forward_batch_blocked(x, batch_size, z0);
        for i in 0..n {
            h0[i] = silu(z0[i]);
        }
        self.l1.forward_batch_blocked(h0, batch_size, z1);
        for i in 0..n {
            h1[i] = h0[i] + silu(z1[i]);
        }
        self.l2.forward_batch_blocked(h1, batch_size, out);
    }

    /// Batched `faer` GEMM backward pass accumulating into `grads` and writing `dx`.
    pub(crate) fn backward_batch_accum(
        &self,
        x: &[f64],
        dy: &[f64],
        batch_size: usize,
        ws: &mut ResMlpBatchWorkspace,
        grads: &mut ResMlpGrads,
        dx: &mut [f64],
    ) {
        if batch_size == 0 {
            return;
        }
        let h = self.hidden_dim;
        let n = batch_size * h;
        ws.ensure_forward(batch_size, h);
        ws.ensure_backward(batch_size, h);

        let z0 = &ws.z0[..n];
        let h0 = &ws.h0[..n];
        let z1 = &ws.z1[..n];
        let h1 = &ws.h1[..n];
        let dh1 = &mut ws.dh1[..n];
        let dz1 = &mut ws.dz1[..n];
        let dh0 = &mut ws.dh0[..n];
        let dz0 = &mut ws.dz0[..n];

        self.l2
            .backward_batch(h1, dy, batch_size, &mut grads.gw2, &mut grads.gb2, dh1);
        for i in 0..n {
            dz1[i] = dh1[i] * silu_deriv(z1[i]);
        }
        self.l1
            .backward_batch(h0, dz1, batch_size, &mut grads.gw1, &mut grads.gb1, dh0);
        for i in 0..n {
            dz0[i] = (dh0[i] + dh1[i]) * silu_deriv(z0[i]);
        }
        self.l0
            .backward_batch(x, dz0, batch_size, &mut grads.gw0, &mut grads.gb0, dx);
    }

    /// Update all layers in-place via `AdamState` without intermediate parameter flattening.
    pub(crate) fn adam_step(
        &mut self,
        grads: &ResMlpGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
    ) {
        self.l0
            .adam_step(&grads.gw0, &grads.gb0, adam, offset, step);
        self.l1
            .adam_step(&grads.gw1, &grads.gb1, adam, offset, step);
        self.l2
            .adam_step(&grads.gw2, &grads.gb2, adam, offset, step);
    }

    /// Precompute weight products `W0x = W0[:, 0..d]`, `c[k] = (W0x * W2)[k, k]`, and
    /// `Q[m, k] = W1[m, k] * (W0x * W2)[k, m]` for `O(H^2)` exact analytical Jacobian trace
    /// evaluation independent of `d` and free of any weight-gradient terms.
    pub(crate) fn prepare_trace_precomp(&self, d: usize) -> ResMlpTracePrecomp {
        debug_assert_eq!(self.out_dim, d);
        debug_assert!(self.l0.in_dim >= d);
        let h = self.hidden_dim;
        let in_dim = self.l0.in_dim;

        let mut w0x_rm = vec![0.0; h * d];
        for k in 0..h {
            w0x_rm[k * d..(k + 1) * d].copy_from_slice(&self.l0.w[k * in_dim..k * in_dim + d]);
        }

        // Compute P = W0x * W2 ([h, h] row-major) via col-major P^T = W2^T * W0x^T.
        let mut p_rm = vec![0.0; h * h];
        if h > 0 && d > 0 {
            let w0x_t = MatRef::from_column_major_slice(&w0x_rm, d, h);
            let w2_t = MatRef::from_column_major_slice(&self.l2.w, h, d);
            let p_t = MatMut::from_column_major_slice_mut(&mut p_rm, h, h);
            faer::linalg::matmul::matmul(p_t, Accum::Replace, w2_t, w0x_t, 1.0, Par::Seq);
        }

        let mut c = vec![0.0; h];
        let mut q_rm = vec![0.0; h * h];
        for m in 0..h {
            c[m] = p_rm[m * h + m];
            let w1_row = &self.l1.w[m * h..(m + 1) * h];
            let q_row = &mut q_rm[m * h..(m + 1) * h];
            for k in 0..h {
                q_row[k] = w1_row[k] * p_rm[k * h + m];
            }
        }

        ResMlpTracePrecomp {
            d,
            h,
            w0x_rm,
            c,
            q_rm,
        }
    }

    /// Forward pass for a batch of inputs sharing a pre-folded conditioning bias `b0_eff` (`[H]`),
    /// storing hidden pre-activations `z0, z1` in `ws` for analytical divergence computation.
    pub(crate) fn forward_prefix_batch(
        &self,
        x: &[f64],
        b0_eff: &[f64],
        precomp: &ResMlpTracePrecomp,
        batch_size: usize,
        out: &mut [f64],
        ws: &mut ResMlpDivWorkspace,
    ) {
        if batch_size == 0 {
            return;
        }
        let d = precomp.d;
        let h = precomp.h;
        let n = batch_size * h;
        ws.ensure(batch_size, h, d);
        let z0 = &mut ws.z0[..n];
        let h0 = &mut ws.h0[..n];
        let z1 = &mut ws.z1[..n];
        let h1 = &mut ws.h1[..n];
        let s0p = &mut ws.s0p[..n];
        let s1p = &mut ws.s1p[..n];

        if batch_size == 1 {
            // Tight scalar path avoids `faer` dispatch overhead for single-point calls.
            for k in 0..h {
                let row = &precomp.w0x_rm[k * d..(k + 1) * d];
                let mut acc = b0_eff[k];
                for j in 0..d {
                    acc += row[j] * x[j];
                }
                z0[k] = acc;
                let s = sigmoid(acc);
                h0[k] = acc * s;
                s0p[k] = s * (1.0 + acc * (1.0 - s));
            }
            for m in 0..h {
                let row = &self.l1.w[m * h..(m + 1) * h];
                let mut acc = self.l1.b[m];
                for k in 0..h {
                    acc += row[k] * h0[k];
                }
                z1[m] = acc;
                let s = sigmoid(acc);
                h1[m] = h0[m] + acc * s;
                s1p[m] = s * (1.0 + acc * (1.0 - s));
            }
            self.l2.forward(h1, out);
            return;
        }

        if d > 0 && h > 0 {
            let x_t = MatRef::from_column_major_slice(x, d, batch_size);
            let w0x_t = MatRef::from_column_major_slice(&precomp.w0x_rm, d, h);
            let z0_t = MatMut::from_column_major_slice_mut(z0, h, batch_size);
            faer::linalg::matmul::matmul(
                z0_t,
                Accum::Replace,
                w0x_t.transpose(),
                x_t,
                1.0,
                Par::Seq,
            );
            for row in z0.chunks_exact_mut(h) {
                for (v, &b) in row.iter_mut().zip(b0_eff.iter()) {
                    *v += b;
                }
            }
        } else {
            for row in z0.chunks_exact_mut(h) {
                row.copy_from_slice(b0_eff);
            }
        }

        for i in 0..n {
            let z = z0[i];
            let s = sigmoid(z);
            h0[i] = z * s;
            s0p[i] = s * (1.0 + z * (1.0 - s));
        }
        self.l1.forward_batch(h0, batch_size, z1);
        for i in 0..n {
            let z = z1[i];
            let s = sigmoid(z);
            h1[i] = h0[i] + z * s;
            s1p[i] = s * (1.0 + z * (1.0 - s));
        }
        self.l2.forward_batch(h1, batch_size, out);
    }

    /// Compute the exact analytical Jacobian trace `tr(dv / dx)` for every particle in the batch
    /// cached in `ws` via `tr(J) = c · s0' + (s1')^T Q s0'`, reusing `s0', s1'` already cached
    /// during [`Self::forward_prefix_batch`] (zero extra `exp()` calls, zero allocations, `O(H^2)`
    /// work per particle independent of `d`).
    pub(crate) fn exact_trace_from_workspace(
        precomp: &ResMlpTracePrecomp,
        batch_size: usize,
        div_out: &mut [f64],
        ws: &mut ResMlpDivWorkspace,
    ) {
        if batch_size == 0 {
            return;
        }
        let h = precomp.h;
        let n = batch_size * h;
        let s0p = &ws.s0p[..n];
        let s1p = &ws.s1p[..n];

        if batch_size == 1 {
            let mut trace = 0.0;
            for k in 0..h {
                trace += precomp.c[k] * s0p[k];
            }
            for m in 0..h {
                let q_row = &precomp.q_rm[m * h..(m + 1) * h];
                let mut dot = 0.0;
                for k in 0..h {
                    dot += q_row[k] * s0p[k];
                }
                trace += s1p[m] * dot;
            }
            div_out[0] = trace;
            return;
        }

        let u = &mut ws.q_s0p[..n];
        if h > 0 {
            // U^T = Q * (S0')^T  ([h, h] * [h, batch_size])
            let s0p_t = MatRef::from_column_major_slice(s0p, h, batch_size);
            let q_t = MatRef::from_column_major_slice(&precomp.q_rm, h, h);
            let u_t = MatMut::from_column_major_slice_mut(u, h, batch_size);
            faer::linalg::matmul::matmul(
                u_t,
                Accum::Replace,
                q_t.transpose(),
                s0p_t,
                1.0,
                Par::Seq,
            );
        }

        for b in 0..batch_size {
            let off = b * h;
            let s0_b = &s0p[off..off + h];
            let s1_b = &s1p[off..off + h];
            let u_b = &u[off..off + h];
            let mut trace = 0.0;
            for k in 0..h {
                trace += precomp.c[k] * s0_b[k] + s1_b[k] * u_b[k];
            }
            div_out[b] = trace;
        }
    }

    /// Compute stochastic Hutchinson divergence `(1/K) sum_k eps_k^T J eps_k` for every particle
    /// in the batch cached in `ws`, with zero `ResMlpGrads` and zero per-stage heap allocations.
    pub(crate) fn hutchinson_trace_from_workspace(
        &self,
        precomp: &ResMlpTracePrecomp,
        n_probes: usize,
        batch_size: usize,
        rngs: &mut [Substream],
        div_out: &mut [f64],
        ws: &mut ResMlpDivWorkspace,
    ) {
        if batch_size == 0 {
            return;
        }
        let d = precomp.d;
        let h = precomp.h;
        let k_probes = n_probes.max(1);
        let inv_k = 1.0 / (k_probes as f64);

        let dh1 = &mut ws.dh1[..h];
        let dz1 = &mut ws.dz1[..h];
        let dh0 = &mut ws.dh0[..h];
        let dz0 = &mut ws.dz0[..h];
        let eps = &mut ws.eps[..d];

        for b in 0..batch_size {
            let off = b * h;
            let s0_b = &ws.s0p[off..off + h];
            let s1_b = &ws.s1p[off..off + h];
            let rng = &mut rngs[b];
            let mut acc = 0.0;

            for _ in 0..k_probes {
                for j in 0..d {
                    eps[j] = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                }
                // dh1 = W2^T * eps
                dh1.fill(0.0);
                for o in 0..d {
                    let eo = eps[o];
                    let row = &self.l2.w[o * h..(o + 1) * h];
                    for m in 0..h {
                        dh1[m] += row[m] * eo;
                    }
                }
                for m in 0..h {
                    dz1[m] = dh1[m] * s1_b[m];
                }
                // dh0 = W1^T * dz1
                dh0.fill(0.0);
                for m in 0..h {
                    let dm = dz1[m];
                    let row = &self.l1.w[m * h..(m + 1) * h];
                    for k in 0..h {
                        dh0[k] += row[k] * dm;
                    }
                }
                for k in 0..h {
                    dz0[k] = (dh0[k] + dh1[k]) * s0_b[k];
                }
                // acc += eps · (W0x^T * dz0) = dz0 · (W0x * eps)
                for k in 0..h {
                    let row = &precomp.w0x_rm[k * d..(k + 1) * d];
                    let mut w0x_eps = 0.0;
                    for j in 0..d {
                        w0x_eps += row[j] * eps[j];
                    }
                    acc += dz0[k] * w0x_eps;
                }
            }
            div_out[b] = acc * inv_k;
        }
    }
}

/// Precomputed weight products for `O(H^2)` exact analytical Jacobian trace evaluation of a
/// 2-hidden-layer [`ResMlp`].
#[derive(Clone, Debug)]
pub(crate) struct ResMlpTracePrecomp {
    pub(crate) d: usize,
    pub(crate) h: usize,
    pub(crate) w0x_rm: Vec<f64>,
    pub(crate) c: Vec<f64>,
    pub(crate) q_rm: Vec<f64>,
}

/// Reusable zero-allocation scratch workspace for batched velocity + divergence evaluation.
#[derive(Clone, Debug, Default)]
pub(crate) struct ResMlpDivWorkspace {
    pub(crate) z0: Vec<f64>,
    pub(crate) h0: Vec<f64>,
    pub(crate) z1: Vec<f64>,
    pub(crate) h1: Vec<f64>,
    pub(crate) s0p: Vec<f64>,
    pub(crate) s1p: Vec<f64>,
    pub(crate) q_s0p: Vec<f64>,
    pub(crate) dh1: Vec<f64>,
    pub(crate) dz1: Vec<f64>,
    pub(crate) dh0: Vec<f64>,
    pub(crate) dz0: Vec<f64>,
    pub(crate) eps: Vec<f64>,
}

impl ResMlpDivWorkspace {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub(crate) fn ensure(&mut self, batch_size: usize, h: usize, d: usize) {
        let n = batch_size * h;
        if self.z0.len() < n {
            self.z0.resize(n, 0.0);
            self.h0.resize(n, 0.0);
            self.z1.resize(n, 0.0);
            self.h1.resize(n, 0.0);
            self.s0p.resize(n, 0.0);
            self.s1p.resize(n, 0.0);
            self.q_s0p.resize(n, 0.0);
        }
        if self.dh1.len() < h {
            self.dh1.resize(h, 0.0);
            self.dz1.resize(h, 0.0);
            self.dh0.resize(h, 0.0);
            self.dz0.resize(h, 0.0);
        }
        if self.eps.len() < d {
            self.eps.resize(d, 0.0);
        }
    }
}

/// Precomputed per-step scalar state for zero-allocation slice-wise `AdamW` updates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AdamStep {
    pub(crate) lr: f64,
    pub(crate) weight_decay: f64,
    pub(crate) clip_scale: f64,
    pub(crate) bc1: f64,
    pub(crate) bc2: f64,
}

/// Bias-corrected `AdamW` optimizer operating on flat parameter vectors or in-place slices.
#[derive(Clone, Debug)]
pub(crate) struct AdamState {
    m: Vec<f64>,
    v: Vec<f64>,
    step: u64,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl AdamState {
    pub(crate) fn new(n_params: usize) -> Self {
        Self {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    /// Begin a global-norm-clipped `AdamW` step from precomputed `grad_sq = ||grad||_2^2`.
    pub(crate) fn begin_step(
        &mut self,
        grad_sq: f64,
        lr: f64,
        weight_decay: f64,
        max_grad_norm: f64,
    ) -> Option<AdamStep> {
        self.step += 1;
        let grad_norm = grad_sq.sqrt();
        if !grad_norm.is_finite() {
            return None;
        }
        let clip_scale = if grad_norm > max_grad_norm && max_grad_norm > 0.0 {
            max_grad_norm / grad_norm
        } else {
            1.0
        };
        #[allow(clippy::cast_possible_truncation)]
        let t = self.step.min(i32::MAX as u64) as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);
        Some(AdamStep {
            lr,
            weight_decay,
            clip_scale,
            bc1,
            bc2,
        })
    }

    /// Apply an in-place `AdamW` step to `(params, grads)` starting at `offset`, advancing `offset`.
    pub(crate) fn step_slice(
        &mut self,
        offset: &mut usize,
        params: &mut [f64],
        grads: &[f64],
        step: AdamStep,
    ) {
        let n = params.len();
        debug_assert_eq!(grads.len(), n);
        let off = *offset;
        debug_assert!(off + n <= self.m.len());
        for i in 0..n {
            let idx = off + i;
            let g = grads[i] * step.clip_scale;
            self.m[idx] = self.beta1 * self.m[idx] + (1.0 - self.beta1) * g;
            self.v[idx] = self.beta2 * self.v[idx] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[idx] / step.bc1;
            let v_hat = self.v[idx] / step.bc2;
            params[i] -=
                step.lr * (m_hat / (v_hat.sqrt() + self.eps) + step.weight_decay * params[i]);
        }
        *offset += n;
    }

    /// Perform one `AdamW` update with global L2 gradient clipping (`max_grad_norm`).
    pub(crate) fn update(
        &mut self,
        params: &mut [f64],
        grads: &[f64],
        lr: f64,
        weight_decay: f64,
        max_grad_norm: f64,
    ) {
        debug_assert_eq!(params.len(), self.m.len());
        debug_assert_eq!(grads.len(), self.m.len());
        let grad_sq: f64 = grads.iter().map(|&g| g * g).sum();
        if let Some(step) = self.begin_step(grad_sq, lr, weight_decay, max_grad_norm) {
            let mut offset = 0;
            self.step_slice(&mut offset, params, grads, step);
        }
    }
}

// ============================================================================
// Exact 1D Rational-Quadratic Spline (Durkan et al., 2019)
// ============================================================================

/// Raw parameters per coordinate for an `n_bins`-bin 1D RQS transform: `3 * n_bins - 1`.
#[inline]
#[must_use]
pub const fn rqs_params_per_dim(n_bins: usize) -> usize {
    3 * n_bins - 1
}

#[inline]
fn rqs_sp_offset() -> f64 {
    (1.0 - RQS_MIN_DERIVATIVE).exp_m1().ln()
}

/// Unpacked stack-resident 1D RQS knot parameters.
#[derive(Clone, Debug)]
pub(crate) struct RqsKnots {
    pub(crate) p_w: [f64; RQS_MAX_BINS],
    pub(crate) p_h: [f64; RQS_MAX_BINS],
    pub(crate) widths: [f64; RQS_MAX_BINS],
    pub(crate) heights: [f64; RQS_MAX_BINS],
    pub(crate) x_knots: [f64; RQS_MAX_BINS + 1],
    pub(crate) y_knots: [f64; RQS_MAX_BINS + 1],
    pub(crate) derivs: [f64; RQS_MAX_BINS + 1],
    pub(crate) sig_d: [f64; RQS_MAX_BINS + 1],
}

pub(crate) fn rqs_unpack_knots(raw: &[f64], n_bins: usize, bound: f64) -> RqsKnots {
    let raw_w = &raw[0..n_bins];
    let raw_h = &raw[n_bins..2 * n_bins];
    let raw_d = &raw[2 * n_bins..rqs_params_per_dim(n_bins)];

    let max_w = raw_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let max_h = raw_h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p_w = [0.0; RQS_MAX_BINS];
    let mut p_h = [0.0; RQS_MAX_BINS];
    let mut sum_w = 0.0;
    let mut sum_h = 0.0;
    for i in 0..n_bins {
        let ew = (raw_w[i] - max_w).exp();
        let eh = (raw_h[i] - max_h).exp();
        p_w[i] = ew;
        p_h[i] = eh;
        sum_w += ew;
        sum_h += eh;
    }
    let inv_sw = 1.0 / sum_w;
    let inv_sh = 1.0 / sum_h;
    let w_avail = 2.0 * bound - (n_bins as f64) * RQS_MIN_BIN_WIDTH;
    let h_avail = 2.0 * bound - (n_bins as f64) * RQS_MIN_BIN_HEIGHT;

    let mut widths = [0.0; RQS_MAX_BINS];
    let mut heights = [0.0; RQS_MAX_BINS];
    let mut x_knots = [0.0; RQS_MAX_BINS + 1];
    let mut y_knots = [0.0; RQS_MAX_BINS + 1];
    x_knots[0] = -bound;
    y_knots[0] = -bound;
    for i in 0..n_bins {
        p_w[i] *= inv_sw;
        p_h[i] *= inv_sh;
        widths[i] = RQS_MIN_BIN_WIDTH + w_avail * p_w[i];
        heights[i] = RQS_MIN_BIN_HEIGHT + h_avail * p_h[i];
        x_knots[i + 1] = x_knots[i] + widths[i];
        y_knots[i + 1] = y_knots[i] + heights[i];
    }
    x_knots[n_bins] = bound;
    y_knots[n_bins] = bound;

    let c_sp = rqs_sp_offset();
    let mut derivs = [1.0; RQS_MAX_BINS + 1];
    let mut sig_d = [0.0; RQS_MAX_BINS + 1];
    for m in 1..n_bins {
        let arg = raw_d[m - 1] + c_sp;
        derivs[m] = RQS_MIN_DERIVATIVE + softplus(arg);
        sig_d[m] = sigmoid(arg);
    }

    RqsKnots {
        p_w,
        p_h,
        widths,
        heights,
        x_knots,
        y_knots,
        derivs,
        sig_d,
    }
}

#[inline]
fn rqs_find_bin(val: f64, knots: &[f64], n_bins: usize) -> usize {
    let mut lo = 0_usize;
    let mut hi = n_bins - 1;
    while lo < hi {
        let mid = usize::midpoint(lo, hi + 1);
        if val >= knots[mid] {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Forward 1D monotonic RQS transform `x -> (y, log |dy/dx|)` with linear identity tails outside `[-bound, bound]`.
#[must_use]
pub fn rqs_forward_1d(x: f64, raw: &[f64], n_bins: usize, bound: f64) -> (f64, f64) {
    if !(-bound..bound).contains(&x) {
        return (x, 0.0);
    }
    let kn = rqs_unpack_knots(raw, n_bins, bound);
    let k = rqs_find_bin(x, &kn.x_knots, n_bins);
    let w = kn.widths[k];
    let h = kn.heights[k];
    let s = h / w;
    let d0 = kn.derivs[k];
    let d1 = kn.derivs[k + 1];

    let xi = ((x - kn.x_knots[k]) / w).clamp(0.0, 1.0);
    let eta = 1.0 - xi;
    let xi_om = xi * eta;

    let num = s * xi * xi + d0 * xi_om;
    let den = s + (d1 + d0 - 2.0 * s) * xi_om;
    let y = kn.y_knots[k] + h * (num / den);

    let deriv_num = d1 * xi * xi + 2.0 * s * xi_om + d0 * eta * eta;
    let log_deriv = 2.0 * s.ln() + deriv_num.ln() - 2.0 * den.ln();
    (y, log_deriv)
}

#[inline]
fn rqs_forward_xi(xi: f64, s: f64, d0: f64, d1: f64) -> f64 {
    let xi_om = xi * (1.0 - xi);
    let num = s * xi * xi + d0 * xi_om;
    let den = s + (d1 + d0 - 2.0 * s) * xi_om;
    (num / den).clamp(0.0, 1.0)
}

fn rqs_bisect_xi(dy_u: f64, s: f64, d0: f64, d1: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if rqs_forward_xi(mid, s, d0, d1) < dy_u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

/// Exact analytical inverse 1D RQS transform `y -> (x, log |dx/dy|)` with identity tails outside `[-bound, bound]`.
#[must_use]
pub fn rqs_inverse_1d(y: f64, raw: &[f64], n_bins: usize, bound: f64) -> (f64, f64) {
    if !(-bound..bound).contains(&y) {
        return (y, 0.0);
    }
    let kn = rqs_unpack_knots(raw, n_bins, bound);
    let k = rqs_find_bin(y, &kn.y_knots, n_bins);
    let w = kn.widths[k];
    let h = kn.heights[k];
    let s = h / w;
    let d0 = kn.derivs[k];
    let d1 = kn.derivs[k + 1];

    let dy_u = ((y - kn.y_knots[k]) / h).clamp(0.0, 1.0);
    let one_m_y = 1.0 - dy_u;

    let diff = one_m_y * d0 - dy_u * d1;
    let a = -diff + (one_m_y - dy_u) * s;
    let b = diff + 2.0 * dy_u * s;
    let c = -dy_u * s;

    let scale = a.abs().max(b.abs()).max(c.abs());
    let xi = if !scale.is_finite() || scale == 0.0 {
        rqs_bisect_xi(dy_u, s, d0, d1)
    } else {
        let a_s = a / scale;
        let b_s = b / scale;
        let c_s = c / scale;
        let disc = (b_s * b_s - 4.0 * a_s * c_s).max(0.0).sqrt();
        let xi_raw = if b_s >= 0.0 {
            let denom = b_s + disc;
            if denom > 0.0 {
                (-2.0 * c_s) / denom
            } else {
                rqs_bisect_xi(dy_u, s, d0, d1)
            }
        } else {
            let denom = 2.0 * a_s;
            if denom.abs() > 1e-15 {
                (-b_s + disc) / denom
            } else {
                rqs_bisect_xi(dy_u, s, d0, d1)
            }
        };
        if xi_raw.is_finite() && (0.0..=1.0).contains(&xi_raw) {
            xi_raw
        } else {
            rqs_bisect_xi(dy_u, s, d0, d1)
        }
    };

    let x = kn.x_knots[k] + w * xi;
    let eta = 1.0 - xi;
    let xi_om = xi * eta;
    let den = s + (d1 + d0 - 2.0 * s) * xi_om;
    let deriv_num = d1 * xi * xi + 2.0 * s * xi_om + d0 * eta * eta;
    let log_dy_dx = 2.0 * s.ln() + deriv_num.ln() - 2.0 * den.ln();
    (x, -log_dy_dx)
}

/// Exact analytical backward pass for [`rqs_forward_1d`]: given `(dy, d_log_det)` returns `(dx, d_raw)`.
pub fn rqs_backward_1d(
    x: f64,
    raw: &[f64],
    n_bins: usize,
    bound: f64,
    dy: f64,
    d_log_det: f64,
    d_raw_out: &mut [f64],
) -> f64 {
    d_raw_out.fill(0.0);
    if !(-bound..bound).contains(&x) {
        return dy;
    }
    let kn = rqs_unpack_knots(raw, n_bins, bound);
    let k = rqs_find_bin(x, &kn.x_knots, n_bins);
    let w = kn.widths[k];
    let h = kn.heights[k];
    let s = h / w;
    let d0 = kn.derivs[k];
    let d1 = kn.derivs[k + 1];

    let xi = ((x - kn.x_knots[k]) / w).clamp(0.0, 1.0);
    let eta = 1.0 - xi;
    let xi_om = xi * eta;

    let num = s * xi * xi + d0 * xi_om;
    let r = d1 + d0 - 2.0 * s;
    let den = s + r * xi_om;
    let g = num / den; // y = y_k + h * g
    let deriv_num = d1 * xi * xi + 2.0 * s * xi_om + d0 * eta * eta;
    // log_det = 2 ln(s) + ln(deriv_num) - 2 ln(den)

    // Partials w.r.t. (xi, s, d0, d1)
    let d_xi_om_d_xi = 1.0 - 2.0 * xi;
    let d_num_d_xi = 2.0 * s * xi + d0 * d_xi_om_d_xi;
    let d_den_d_xi = r * d_xi_om_d_xi;
    let dg_d_xi = (d_num_d_xi * den - num * d_den_d_xi) / (den * den);
    let d_deriv_num_d_xi = 2.0 * d1 * xi + 2.0 * s * d_xi_om_d_xi - 2.0 * d0 * eta;

    let d_xi =
        dy * h * dg_d_xi + d_log_det * (d_deriv_num_d_xi / deriv_num - 2.0 * d_den_d_xi / den);

    // Partials w.r.t. s
    let d_num_d_s = xi * xi;
    let d_den_d_s = 1.0 - 2.0 * xi_om;
    let dg_d_s = (d_num_d_s * den - num * d_den_d_s) / (den * den);
    let d_deriv_num_d_s = 2.0 * xi_om;
    let d_s = dy * h * dg_d_s
        + d_log_det * (2.0 / s + d_deriv_num_d_s / deriv_num - 2.0 * d_den_d_s / den);

    // Partials w.r.t. d0
    let d_num_d_d0 = xi_om;
    let d_den_d_d0 = xi_om;
    let dg_d_d0 = (d_num_d_d0 * den - num * d_den_d_d0) / (den * den);
    let d_deriv_num_d_d0 = eta * eta;
    let d_d0 =
        dy * h * dg_d_d0 + d_log_det * (d_deriv_num_d_d0 / deriv_num - 2.0 * d_den_d_d0 / den);

    // Partials w.r.t. d1
    let d_den_d_d1 = xi_om;
    let dg_d_d1 = (-num * d_den_d_d1) / (den * den);
    let d_deriv_num_d_d1 = xi * xi;
    let d_d1 =
        dy * h * dg_d_d1 + d_log_det * (d_deriv_num_d_d1 / deriv_num - 2.0 * d_den_d_d1 / den);

    // Backprop through xi = (x - x_k) / w, y = y_k + h * g, s = h / w
    let dx = d_xi / w;
    let d_xk = -d_xi / w;
    let d_yk = dy;
    let d_wk = -d_xi * xi / w - d_s * (h / (w * w));
    let d_hk = dy * g + d_s / w;

    // Accumulate into per-bin d_widths[j] and d_heights[j]:
    // x_k = -bound + sum_{j < k} widths[j], y_k = -bound + sum_{j < k} heights[j].
    let mut d_widths = [0.0; RQS_MAX_BINS];
    let mut d_heights = [0.0; RQS_MAX_BINS];
    for j in 0..k {
        d_widths[j] += d_xk;
        d_heights[j] += d_yk;
    }
    d_widths[k] += d_wk;
    d_heights[k] += d_hk;

    // Backprop widths[j] = min_w + w_avail * p_w[j] through softmax(raw_w)
    let w_avail = 2.0 * bound - (n_bins as f64) * RQS_MIN_BIN_WIDTH;
    let h_avail = 2.0 * bound - (n_bins as f64) * RQS_MIN_BIN_HEIGHT;
    let mut dot_w = 0.0;
    let mut dot_h = 0.0;
    for j in 0..n_bins {
        dot_w += d_widths[j] * w_avail * kn.p_w[j];
        dot_h += d_heights[j] * h_avail * kn.p_h[j];
    }
    for j in 0..n_bins {
        d_raw_out[j] = kn.p_w[j] * (d_widths[j] * w_avail - dot_w);
        d_raw_out[n_bins + j] = kn.p_h[j] * (d_heights[j] * h_avail - dot_h);
    }

    // Backprop derivs[k] and derivs[k+1] (boundary derivs 0 and n_bins are fixed = 1.0)
    if k >= 1 && k < n_bins {
        d_raw_out[2 * n_bins + (k - 1)] += d_d0 * kn.sig_d[k];
    }
    if k + 1 >= 1 && k + 1 < n_bins {
        d_raw_out[2 * n_bins + k] += d_d1 * kn.sig_d[k + 1];
    }

    dx
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;

    fn linear_forward_row_major_ref(lin: &Linear, x: &[f64], batch_size: usize) -> Vec<f64> {
        let mut out = vec![0.0; batch_size * lin.out_dim];
        if batch_size == 0 || lin.out_dim == 0 {
            return out;
        }
        if lin.in_dim > 0 {
            let x_mat = MatRef::from_row_major_slice(x, batch_size, lin.in_dim);
            let w_mat = MatRef::from_row_major_slice(&lin.w, lin.out_dim, lin.in_dim);
            let out_mat = MatMut::from_row_major_slice_mut(&mut out, batch_size, lin.out_dim);
            faer::linalg::matmul::matmul(
                out_mat,
                Accum::Replace,
                x_mat,
                w_mat.transpose(),
                1.0,
                Par::Seq,
            );
            for row in out.chunks_exact_mut(lin.out_dim) {
                for (y, &bi) in row.iter_mut().zip(lin.b.iter()) {
                    *y += bi;
                }
            }
        } else {
            for row in out.chunks_exact_mut(lin.out_dim) {
                row.copy_from_slice(&lin.b);
            }
        }
        out
    }

    fn linear_backward_row_major_ref(
        lin: &Linear,
        x: &[f64],
        dy: &[f64],
        batch_size: usize,
        gw_init: &[f64],
        gb_init: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut gw = gw_init.to_vec();
        let mut gb = gb_init.to_vec();
        let mut dx = vec![0.0; batch_size * lin.in_dim];
        if batch_size == 0 || lin.out_dim == 0 {
            return (gw, gb, dx);
        }
        if lin.in_dim > 0 {
            let x_mat = MatRef::from_row_major_slice(x, batch_size, lin.in_dim);
            let dy_mat = MatRef::from_row_major_slice(dy, batch_size, lin.out_dim);
            let w_mat = MatRef::from_row_major_slice(&lin.w, lin.out_dim, lin.in_dim);
            let gw_mat = MatMut::from_row_major_slice_mut(&mut gw, lin.out_dim, lin.in_dim);
            let dx_mat = MatMut::from_row_major_slice_mut(&mut dx, batch_size, lin.in_dim);
            faer::linalg::matmul::matmul(
                gw_mat,
                Accum::Add,
                dy_mat.transpose(),
                x_mat,
                1.0,
                Par::Seq,
            );
            faer::linalg::matmul::matmul(dx_mat, Accum::Replace, dy_mat, w_mat, 1.0, Par::Seq);
        }
        for dy_row in dy.chunks_exact(lin.out_dim) {
            for (gbi, &dyo) in gb.iter_mut().zip(dy_row.iter()) {
                *gbi += dyo;
            }
        }
        (gw, gb, dx)
    }

    #[test]
    fn linear_col_major_transpose_is_bit_exact_across_shapes() {
        let mut rng = Substream::new(202_604, PhaseDomain::Pilot, 0, 0);
        let shapes = [(1, 1), (7, 13), (19, 4), (64, 64), (32, 9), (0, 5), (5, 0)];
        let batches = [0_usize, 1, 3, 32, 256];

        for &(in_dim, out_dim) in &shapes {
            let mut lin = Linear::new_xavier(in_dim, out_dim, 1.0, &mut rng);
            for bi in &mut lin.b {
                *bi = rng.normal_f64() * 0.25;
            }
            for &bs in &batches {
                let x: Vec<f64> = (0..bs * in_dim).map(|_| rng.normal_f64()).collect();
                let dy: Vec<f64> = (0..bs * out_dim).map(|_| rng.normal_f64()).collect();
                let gw_init: Vec<f64> = (0..out_dim * in_dim).map(|_| rng.normal_f64()).collect();
                let gb_init: Vec<f64> = (0..out_dim).map(|_| rng.normal_f64()).collect();

                let ref_out = linear_forward_row_major_ref(&lin, &x, bs);
                let mut got_out = vec![0.0; bs * out_dim];
                lin.forward_batch(&x, bs, &mut got_out);
                for (a, b) in ref_out.iter().zip(got_out.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "forward_batch mismatch for shape=({in_dim},{out_dim}) bs={bs}"
                    );
                }

                let (ref_gw, ref_gb, ref_dx) =
                    linear_backward_row_major_ref(&lin, &x, &dy, bs, &gw_init, &gb_init);
                let mut got_gw = gw_init.clone();
                let mut got_gb = gb_init.clone();
                let mut got_dx = vec![99.0; bs * in_dim];
                lin.backward_batch(&x, &dy, bs, &mut got_gw, &mut got_gb, &mut got_dx);
                for (a, b) in ref_gw.iter().zip(got_gw.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "backward_batch gw mismatch for shape=({in_dim},{out_dim}) bs={bs}"
                    );
                }
                for (a, b) in ref_gb.iter().zip(got_gb.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "backward_batch gb mismatch for shape=({in_dim},{out_dim}) bs={bs}"
                    );
                }
                for (a, b) in ref_dx.iter().zip(got_dx.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "backward_batch dx mismatch for shape=({in_dim},{out_dim}) bs={bs}"
                    );
                }
            }
        }
    }

    #[test]
    fn res_mlp_analytical_trace_matches_backprop_and_finite_diff() {
        let mut rng = Substream::new(9001, PhaseDomain::Pilot, 0, 0);
        let cond_dim = 5;
        let h = 24;
        for &d in &[1_usize, 8, 32] {
            let mlp = ResMlp::new(d + cond_dim, h, d, 0.5, &mut rng);
            let cond: Vec<f64> = (0..cond_dim).map(|_| rng.normal_f64()).collect();
            let precomp = mlp.prepare_trace_precomp(d);
            let mut b0_eff = mlp.l0.b.clone();
            for k in 0..h {
                for c in 0..cond_dim {
                    b0_eff[k] += mlp.l0.w[k * (d + cond_dim) + d + c] * cond[c];
                }
            }

            let mut ws = ResMlpDivWorkspace::new();
            for &bs in &[0_usize, 1, 7, 32, 65] {
                let mut xs: Vec<f64> = (0..bs * d).map(|_| rng.normal_f64() * 2.0).collect();
                // Inject extreme inputs on the last row when bs >= 2.
                if bs >= 2 {
                    for j in 0..d {
                        xs[(bs - 1) * d + j] = if j % 2 == 0 { 40.0 } else { -40.0 };
                    }
                }
                let mut vel_got = vec![0.0; bs * d];
                let mut div_got = vec![0.0; bs];
                mlp.forward_prefix_batch(&xs, &b0_eff, &precomp, bs, &mut vel_got, &mut ws);
                ResMlp::exact_trace_from_workspace(&precomp, bs, &mut div_got, &mut ws);

                let mut dummy_grads = ResMlpGrads::zeros_like(&mlp);
                let mut inp = vec![0.0; d + cond_dim];
                let mut d_inp = vec![0.0; d + cond_dim];
                let mut vel_ref = vec![0.0; d];
                let mut e_j = vec![0.0; d];

                for b in 0..bs {
                    let x_b = &xs[b * d..(b + 1) * d];
                    inp[..d].copy_from_slice(x_b);
                    inp[d..].copy_from_slice(&cond);
                    let cache = mlp.forward_cached(&inp, &mut vel_ref);
                    for j in 0..d {
                        assert!(
                            (vel_got[b * d + j] - vel_ref[j]).abs() < 1e-12,
                            "velocity mismatch d={d} bs={bs} b={b} j={j}"
                        );
                    }
                    let mut trace_ref = 0.0;
                    for j in 0..d {
                        e_j[j] = 1.0;
                        mlp.backward_accum(&inp, &e_j, &cache, &mut dummy_grads, &mut d_inp);
                        trace_ref += d_inp[j];
                        e_j[j] = 0.0;
                    }
                    let rel_err = (div_got[b] - trace_ref).abs() / trace_ref.abs().max(1.0);
                    assert!(
                        rel_err < 1e-12,
                        "trace mismatch vs backprop d={d} bs={bs} b={b}: got={} ref={} rel={rel_err:.3e}",
                        div_got[b],
                        trace_ref
                    );

                    // Central finite-difference check on first row of each batch.
                    if b == 0 {
                        let eps = 1e-6;
                        let mut trace_fd = 0.0;
                        let mut vp = vec![0.0; d];
                        let mut vm = vec![0.0; d];
                        for j in 0..d {
                            let orig = inp[j];
                            inp[j] = orig + eps;
                            mlp.forward(&inp, &mut vp);
                            inp[j] = orig - eps;
                            mlp.forward(&inp, &mut vm);
                            inp[j] = orig;
                            trace_fd += (vp[j] - vm[j]) / (2.0 * eps);
                        }
                        let fd_err = (div_got[b] - trace_fd).abs() / trace_fd.abs().max(1.0);
                        assert!(
                            fd_err < 1e-7,
                            "trace mismatch vs finite diff d={d}: got={} fd={} rel={fd_err:.3e}",
                            div_got[b],
                            trace_fd
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sigmoid_handles_extreme_inputs_cleanly() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-15);
        assert!((sigmoid(1000.0) - 1.0).abs() < 1e-15);
        assert!(sigmoid(-1000.0).abs() < 1e-15);
        assert!(sigmoid(f64::INFINITY).is_finite());
        assert!((sigmoid(f64::INFINITY) - 1.0).abs() < 1e-15);
        assert!(sigmoid(f64::NEG_INFINITY).is_finite());
        assert!(sigmoid(f64::NEG_INFINITY).abs() < 1e-15);
        assert!(sigmoid(f64::NAN).is_nan());
    }
}
