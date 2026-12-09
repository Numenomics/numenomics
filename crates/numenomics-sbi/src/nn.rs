//! Pure-Rust neural network, optimizer, Student-$t$, and Rational-Quadratic Spline primitives.
//!
//! Zero external BLAS/LAPACK, zero OS threads, WASM-clean, deterministic via `Substream`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::{PI, TAU};

use faer::{Accum, MatMut, MatRef, Par};
use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};

/// `0.5 * ln(2 * pi)`.
pub(crate) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Minimum spline bin width for RQS.
pub(crate) const RQS_MIN_BIN_WIDTH: f64 = 1e-3;
/// Minimum spline bin height for RQS.
pub(crate) const RQS_MIN_BIN_HEIGHT: f64 = 1e-3;
/// Minimum spline knot derivative for RQS.
pub(crate) const RQS_MIN_DERIVATIVE: f64 = 1e-3;
/// Maximum supported RQS bins for stack-resident arrays.
pub(crate) const RQS_MAX_BINS: usize = 16;

/// Numerically stable `log(sum_i exp(x_i))`.
#[inline]
pub(crate) fn log_sum_exp(xs: &[f64]) -> f64 {
    let max_x = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_x.is_finite() {
        return max_x;
    }
    let sum: f64 = xs.iter().map(|&x| (x - max_x).exp()).sum();
    max_x + sum.ln()
}

/// Numerically stable `log(exp(a) + exp(b))`.
#[inline]
pub(crate) fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))`.
#[inline]
pub(crate) fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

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

/// Lanczos approximation to `ln(Gamma(z))` for `z > 0` (accurate to `< 1e-14`).
#[allow(clippy::excessive_precision)]
pub(crate) fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_10,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + (i as f64));
    }
    let t = z + 7.5;
    0.5 * TAU.ln() + (z + 0.5) * t.ln() - t + x.ln()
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
    let log_norm = ln_gamma(f64::midpoint(df, d)) - ln_gamma(0.5 * df) - 0.5 * d * (df * PI).ln();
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

    /// Batched `faer` GEMM forward pass: `out = x * W^T + 1 * b^T` for row-major
    /// `x: [batch_size, in_dim]` and `out: [batch_size, out_dim]`.
    pub(crate) fn forward_batch(&self, x: &[f64], batch_size: usize, out: &mut [f64]) {
        if batch_size == 0 || self.out_dim == 0 {
            return;
        }
        debug_assert_eq!(x.len(), batch_size * self.in_dim);
        debug_assert_eq!(out.len(), batch_size * self.out_dim);
        if self.in_dim > 0 {
            let x_mat = MatRef::from_row_major_slice(x, batch_size, self.in_dim);
            let w_mat = MatRef::from_row_major_slice(&self.w, self.out_dim, self.in_dim);
            let out_mat = MatMut::from_row_major_slice_mut(out, batch_size, self.out_dim);
            faer::linalg::matmul::matmul(
                out_mat,
                Accum::Replace,
                x_mat,
                w_mat.transpose(),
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
            let x_mat = MatRef::from_row_major_slice(x, batch_size, self.in_dim);
            let dy_mat = MatRef::from_row_major_slice(dy, batch_size, self.out_dim);
            let w_mat = MatRef::from_row_major_slice(&self.w, self.out_dim, self.in_dim);
            let gw_mat = MatMut::from_row_major_slice_mut(gw, self.out_dim, self.in_dim);
            let dx_mat = MatMut::from_row_major_slice_mut(dx, batch_size, self.in_dim);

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
pub(crate) const fn rqs_params_per_dim(n_bins: usize) -> usize {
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
pub(crate) fn rqs_forward_1d(x: f64, raw: &[f64], n_bins: usize, bound: f64) -> (f64, f64) {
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
pub(crate) fn rqs_inverse_1d(y: f64, raw: &[f64], n_bins: usize, bound: f64) -> (f64, f64) {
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
pub(crate) fn rqs_backward_1d(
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
