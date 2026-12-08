//! Native Rust Mixture-NPE SBI Engine (`CascadeMdn`).
//!
//! Implements a WASM-clean (`#[cfg(feature = "parallel")]` Rayon-parallel), deterministic
//! `K`-component full-Cholesky Residual MLP Mixture Density Network (`CascadeMdn`):
//! - Input standardization `(y - mu_y) / sd_y` + signed `log1p` feature augmentation (`2 * d_y`).
//! - Target standardization `(theta - mu_th) / sd_th`.
//! - 2-layer `SiLU` residual MLP predicting `K` mixture logits (`K = 1..=8`), component means `mu_k`,
//!   and lower-triangular Cholesky precision factors `L_k` (`diag = exp(a_k)` + strict lower triangle).
//! - Trained with mini-batch Adam + cosine LR schedule + disjoint train/val early stopping.
//! - Exact deterministic `Philox-4x32-10` sampling from `q(theta | y_obs)` and batch `log q(theta | y_obs)`
//!   evaluation for downstream Cascade IS/SMC polish.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use core::f64::consts::PI;

use numenomics_core::oracle::OracleError;
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{HALF_LN_2PI, log_sum_exp};

/// Clamping range for log-diagonal precision entries `a_{k,i}` (`L_k[i,i] = exp(a_{k,i})`).
const LOG_DIAG_CLAMP: f64 = 3.5;
/// Maximum supported mixture components `K`.
pub const MAX_MDN_COMPONENTS: usize = 8;

/// Hyperparameters for training [`CascadeMdn`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeMdnConfig {
    /// Number of Gaussian mixture components `K` (`1..=8`).
    pub n_components: usize,
    /// Hidden width `H` of the 2-layer `SiLU` residual MLP.
    pub hidden_dim: usize,
    /// Maximum training epochs.
    pub max_epochs: usize,
    /// Mini-batch size for Adam updates.
    pub batch_size: usize,
    /// Peak Adam learning rate (cosine-decayed to `0.05 * learning_rate`).
    pub learning_rate: f64,
    /// L2 weight decay coefficient on linear weight matrices.
    pub weight_decay: f64,
    /// Early-stopping patience in epochs on validation NLL.
    pub patience: usize,
    /// Fraction of training pairs held out for validation early stopping (`0.0..0.5`).
    pub val_fraction: f64,
    /// Deterministic Philox root seed for weight init, train/val split, and batch shuffling.
    pub seed: u64,
}

impl Default for CascadeMdnConfig {
    fn default() -> Self {
        Self {
            n_components: 4,
            hidden_dim: 64,
            max_epochs: 150,
            batch_size: 128,
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            patience: 25,
            val_fraction: 0.10,
            seed: 42,
        }
    }
}

/// Training summary emitted alongside a fitted [`CascadeMdn`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeMdnSummary {
    /// Number of pairs used for gradient updates.
    pub n_train: usize,
    /// Number of held-out validation pairs.
    pub n_val: usize,
    /// Observation dimension `d_y`.
    pub d_y: usize,
    /// Parameter dimension `d_theta`.
    pub d_theta: usize,
    /// Number of mixture components `K`.
    pub n_components: usize,
    /// Residual MLP hidden width `H`.
    pub hidden_dim: usize,
    /// Total epochs executed before convergence or `max_epochs`.
    pub epochs_run: usize,
    /// Epoch index (1-based) achieving the best validation NLL.
    pub best_epoch: usize,
    /// Mean negative log-likelihood on the training split at the final epoch (in standardized space).
    pub final_train_nll: f64,
    /// Best mean negative log-likelihood on the validation split (in standardized space).
    pub best_val_nll: f64,
}

/// Dense linear layer `y = W x + b` (`W` stored row-major `[out_dim, in_dim]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f64>,
    b: Vec<f64>,
}

impl LinearLayer {
    fn new_xavier(in_dim: usize, out_dim: usize, scale: f64, rng: &mut Substream) -> Self {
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

    #[inline]
    fn forward(&self, x: &[f64], out: &mut [f64]) {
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

    /// Accumulate parameter gradients into `(gw, gb)` and write input gradient into `dx`.
    #[inline]
    fn backward_accum(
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

    #[inline]
    fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }

    /// Batched forward `Y[B, out] = X[B, in] * W^T[in, out] + b` via a 4-row register-blocked
    /// pure-Rust SIMD-vectorizable kernel (zero heap allocation, WASM-clean).
    fn forward_batch(&self, x_batch: &[f64], b: usize, out_batch: &mut [f64]) {
        if b == 0 {
            return;
        }
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        let w = &self.w;
        let bias = &self.b;
        let mut row = 0_usize;
        while row + 4 <= b {
            let x0 = &x_batch[row * in_d..(row + 1) * in_d];
            let x1 = &x_batch[(row + 1) * in_d..(row + 2) * in_d];
            let x2 = &x_batch[(row + 2) * in_d..(row + 3) * in_d];
            let x3 = &x_batch[(row + 3) * in_d..(row + 4) * in_d];
            let (y01, y23) = out_batch[row * out_d..(row + 4) * out_d].split_at_mut(2 * out_d);
            let (y0, y1) = y01.split_at_mut(out_d);
            let (y2, y3) = y23.split_at_mut(out_d);
            for o in 0..out_d {
                let wr = &w[o * in_d..(o + 1) * in_d];
                let bo = bias[o];
                let mut s0 = [0.0_f64; 4];
                let mut s1 = [0.0_f64; 4];
                let mut s2 = [0.0_f64; 4];
                let mut s3 = [0.0_f64; 4];
                let mut i = 0_usize;
                while i + 4 <= in_d {
                    let w0 = wr[i];
                    let w1 = wr[i + 1];
                    let w2 = wr[i + 2];
                    let w3 = wr[i + 3];
                    s0[0] += x0[i] * w0;
                    s0[1] += x0[i + 1] * w1;
                    s0[2] += x0[i + 2] * w2;
                    s0[3] += x0[i + 3] * w3;
                    s1[0] += x1[i] * w0;
                    s1[1] += x1[i + 1] * w1;
                    s1[2] += x1[i + 2] * w2;
                    s1[3] += x1[i + 3] * w3;
                    s2[0] += x2[i] * w0;
                    s2[1] += x2[i + 1] * w1;
                    s2[2] += x2[i + 2] * w2;
                    s2[3] += x2[i + 3] * w3;
                    s3[0] += x3[i] * w0;
                    s3[1] += x3[i + 1] * w1;
                    s3[2] += x3[i + 2] * w2;
                    s3[3] += x3[i + 3] * w3;
                    i += 4;
                }
                let mut a0 = bo + (s0[0] + s0[1]) + (s0[2] + s0[3]);
                let mut a1 = bo + (s1[0] + s1[1]) + (s1[2] + s1[3]);
                let mut a2 = bo + (s2[0] + s2[1]) + (s2[2] + s2[3]);
                let mut a3 = bo + (s3[0] + s3[1]) + (s3[2] + s3[3]);
                while i < in_d {
                    let wi = wr[i];
                    a0 += x0[i] * wi;
                    a1 += x1[i] * wi;
                    a2 += x2[i] * wi;
                    a3 += x3[i] * wi;
                    i += 1;
                }
                y0[o] = a0;
                y1[o] = a1;
                y2[o] = a2;
                y3[o] = a3;
            }
            row += 4;
        }
        while row < b {
            let xr = &x_batch[row * in_d..(row + 1) * in_d];
            let yr = &mut out_batch[row * out_d..(row + 1) * out_d];
            for o in 0..out_d {
                let wr = &w[o * in_d..(o + 1) * in_d];
                let mut acc = bias[o];
                for i in 0..in_d {
                    acc += xr[i] * wr[i];
                }
                yr[o] = acc;
            }
            row += 1;
        }
    }

    /// Batched backward `dW += dY^T * X`, `db += sum_b dY`, `dX = dY * W` via contiguous
    /// SIMD-vectorizable pure-Rust DAXPY loops (zero heap allocation, WASM-clean).
    fn backward_batch_accum(
        &self,
        x_batch: &[f64],
        dy_batch: &[f64],
        b: usize,
        gw: &mut [f64],
        gb: &mut [f64],
        dx_batch: &mut [f64],
    ) {
        if b == 0 {
            return;
        }
        let in_d = self.in_dim;
        let out_d = self.out_dim;
        let w = &self.w;

        // 1. dX[row, :] = sum_o dY[row, o] * W[o, :] and db[o] += dY[row, o].
        dx_batch[..b * in_d].fill(0.0);
        for row in 0..b {
            let dy_row = &dy_batch[row * out_d..(row + 1) * out_d];
            let dx_row = &mut dx_batch[row * in_d..(row + 1) * in_d];
            for o in 0..out_d {
                let dyo = dy_row[o];
                gb[o] += dyo;
                let wr = &w[o * in_d..(o + 1) * in_d];
                for i in 0..in_d {
                    dx_row[i] += dyo * wr[i];
                }
            }
        }

        // 2. dW[o, :] += sum_row dY[row, o] * X[row, :] (4-row unrolled for register reuse).
        for o in 0..out_d {
            let grow = &mut gw[o * in_d..(o + 1) * in_d];
            let mut row = 0_usize;
            while row + 4 <= b {
                let d0 = dy_batch[row * out_d + o];
                let d1 = dy_batch[(row + 1) * out_d + o];
                let d2 = dy_batch[(row + 2) * out_d + o];
                let d3 = dy_batch[(row + 3) * out_d + o];
                let x0 = &x_batch[row * in_d..(row + 1) * in_d];
                let x1 = &x_batch[(row + 1) * in_d..(row + 2) * in_d];
                let x2 = &x_batch[(row + 2) * in_d..(row + 3) * in_d];
                let x3 = &x_batch[(row + 3) * in_d..(row + 4) * in_d];
                for i in 0..in_d {
                    grow[i] += d0 * x0[i] + d1 * x1[i] + d2 * x2[i] + d3 * x3[i];
                }
                row += 4;
            }
            while row < b {
                let d0 = dy_batch[row * out_d + o];
                let x0 = &x_batch[row * in_d..(row + 1) * in_d];
                for i in 0..in_d {
                    grow[i] += d0 * x0[i];
                }
                row += 1;
            }
        }
    }
}

/// Fitted `K`-component full-Cholesky Residual MLP Mixture Density Network.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeMdn {
    d_y: usize,
    d_theta: usize,
    n_components: usize,
    hidden_dim: usize,
    mu_y: Vec<f64>,
    sd_y: Vec<f64>,
    mu_th: Vec<f64>,
    sd_th: Vec<f64>,
    log_det_sd_th: f64,
    l0: LinearLayer,
    l1: LinearLayer,
    l2: LinearLayer,
    l_out: LinearLayer,
}

/// Flat gradient accumulator matching the 4 linear layers of [`CascadeMdn`].
#[derive(Clone, Debug)]
struct MdnGrads {
    gw0: Vec<f64>,
    gb0: Vec<f64>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    gw2: Vec<f64>,
    gb2: Vec<f64>,
    gw_out: Vec<f64>,
    gb_out: Vec<f64>,
    loss_sum: f64,
}

impl MdnGrads {
    fn zeros_like(net: &CascadeMdn) -> Self {
        Self {
            gw0: vec![0.0; net.l0.w.len()],
            gb0: vec![0.0; net.l0.b.len()],
            gw1: vec![0.0; net.l1.w.len()],
            gb1: vec![0.0; net.l1.b.len()],
            gw2: vec![0.0; net.l2.w.len()],
            gb2: vec![0.0; net.l2.b.len()],
            gw_out: vec![0.0; net.l_out.w.len()],
            gb_out: vec![0.0; net.l_out.b.len()],
            loss_sum: 0.0,
        }
    }

    fn zero_out(&mut self) {
        self.gw0.fill(0.0);
        self.gb0.fill(0.0);
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gw2.fill(0.0);
        self.gb2.fill(0.0);
        self.gw_out.fill(0.0);
        self.gb_out.fill(0.0);
        self.loss_sum = 0.0;
    }

    #[cfg(feature = "parallel")]
    fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.gw0.iter_mut().zip(other.gw0.iter()) {
            *a += b;
        }
        for (a, &b) in self.gb0.iter_mut().zip(other.gb0.iter()) {
            *a += b;
        }
        for (a, &b) in self.gw1.iter_mut().zip(other.gw1.iter()) {
            *a += b;
        }
        for (a, &b) in self.gb1.iter_mut().zip(other.gb1.iter()) {
            *a += b;
        }
        for (a, &b) in self.gw2.iter_mut().zip(other.gw2.iter()) {
            *a += b;
        }
        for (a, &b) in self.gb2.iter_mut().zip(other.gb2.iter()) {
            *a += b;
        }
        for (a, &b) in self.gw_out.iter_mut().zip(other.gw_out.iter()) {
            *a += b;
        }
        for (a, &b) in self.gb_out.iter_mut().zip(other.gb_out.iter()) {
            *a += b;
        }
        self.loss_sum += other.loss_sum;
    }

    fn l2_norm_sq(&self) -> f64 {
        let s = |v: &[f64]| -> f64 { v.iter().map(|&x| x * x).sum() };
        s(&self.gw0)
            + s(&self.gb0)
            + s(&self.gw1)
            + s(&self.gb1)
            + s(&self.gw2)
            + s(&self.gb2)
            + s(&self.gw_out)
            + s(&self.gb_out)
    }

    fn scale(&mut self, fac: f64) {
        for v in [
            &mut self.gw0,
            &mut self.gb0,
            &mut self.gw1,
            &mut self.gb1,
            &mut self.gw2,
            &mut self.gb2,
            &mut self.gw_out,
            &mut self.gb_out,
        ] {
            for x in v.iter_mut() {
                *x *= fac;
            }
        }
    }
}

/// Reusable per-thread forward-only scratch buffers for [`CascadeMdn`] validation & inference.
struct MdnScratch {
    z0: Vec<f64>,
    h0: Vec<f64>,
    z1: Vec<f64>,
    h1: Vec<f64>,
    z2: Vec<f64>,
    h2: Vec<f64>,
    out: Vec<f64>,
    r_buf: Vec<f64>,
    z_buf: Vec<f64>,
}

impl MdnScratch {
    fn new(_d_in: usize, hidden: usize, d_out: usize, d_theta: usize) -> Self {
        Self {
            z0: vec![0.0; hidden],
            h0: vec![0.0; hidden],
            z1: vec![0.0; hidden],
            h1: vec![0.0; hidden],
            z2: vec![0.0; hidden],
            h2: vec![0.0; hidden],
            out: vec![0.0; d_out],
            r_buf: vec![0.0; d_theta],
            z_buf: vec![0.0; d_theta],
        }
    }
}

/// Reusable mini-batch GEMM scratch buffers for [`CascadeMdn::forward_backward_batch`].
struct MdnBatchScratch {
    x_buf: Vec<f64>,
    z0: Vec<f64>,
    h0: Vec<f64>,
    z1: Vec<f64>,
    h1: Vec<f64>,
    z2: Vec<f64>,
    h2: Vec<f64>,
    drop0: Vec<f64>,
    drop1: Vec<f64>,
    drop2: Vec<f64>,
    out: Vec<f64>,
    d_out: Vec<f64>,
    dh2: Vec<f64>,
    dz2: Vec<f64>,
    dh1: Vec<f64>,
    dz1: Vec<f64>,
    dh0: Vec<f64>,
    dz0: Vec<f64>,
    dx_unused: Vec<f64>,
    r_all: Vec<f64>,
    z_all: Vec<f64>,
}

impl MdnBatchScratch {
    fn new(max_b: usize, d_in: usize, hidden: usize, d_out: usize, d_theta: usize) -> Self {
        Self {
            x_buf: vec![0.0; max_b * d_in],
            z0: vec![0.0; max_b * hidden],
            h0: vec![0.0; max_b * hidden],
            z1: vec![0.0; max_b * hidden],
            h1: vec![0.0; max_b * hidden],
            z2: vec![0.0; max_b * hidden],
            h2: vec![0.0; max_b * hidden],
            drop0: vec![1.0; max_b * hidden],
            drop1: vec![1.0; max_b * hidden],
            drop2: vec![1.0; max_b * hidden],
            out: vec![0.0; max_b * d_out],
            d_out: vec![0.0; max_b * d_out],
            dh2: vec![0.0; max_b * hidden],
            dz2: vec![0.0; max_b * hidden],
            dh1: vec![0.0; max_b * hidden],
            dz1: vec![0.0; max_b * hidden],
            dh0: vec![0.0; max_b * hidden],
            dz0: vec![0.0; max_b * hidden],
            dx_unused: vec![0.0; max_b * d_in],
            r_all: vec![0.0; MAX_MDN_COMPONENTS * d_theta],
            z_all: vec![0.0; MAX_MDN_COMPONENTS * d_theta],
        }
    }

    fn ensure_batch(&mut self, b: usize, d_in: usize, hidden: usize, d_out: usize) {
        if self.x_buf.len() < b * d_in {
            self.x_buf.resize(b * d_in, 0.0);
            self.dx_unused.resize(b * d_in, 0.0);
        }
        if self.z0.len() < b * hidden {
            let bh = b * hidden;
            self.z0.resize(bh, 0.0);
            self.h0.resize(bh, 0.0);
            self.z1.resize(bh, 0.0);
            self.h1.resize(bh, 0.0);
            self.z2.resize(bh, 0.0);
            self.h2.resize(bh, 0.0);
            self.drop0.resize(bh, 1.0);
            self.drop1.resize(bh, 1.0);
            self.drop2.resize(bh, 1.0);
            self.dh2.resize(bh, 0.0);
            self.dz2.resize(bh, 0.0);
            self.dh1.resize(bh, 0.0);
            self.dz1.resize(bh, 0.0);
            self.dh0.resize(bh, 0.0);
            self.dz0.resize(bh, 0.0);
        }
        if self.out.len() < b * d_out {
            self.out.resize(b * d_out, 0.0);
            self.d_out.resize(b * d_out, 0.0);
        }
    }
}

/// Adam optimizer state across all 4 linear layers.
struct AdamState {
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl AdamState {
    fn new(n_params: usize) -> Self {
        Self {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            t: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_slice(
        params: &mut [f64],
        grads: &[f64],
        m: &mut [f64],
        v: &mut [f64],
        lr: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
    ) {
        const BETA1: f64 = 0.9;
        const BETA2: f64 = 0.999;
        const EPS: f64 = 1e-8;
        for i in 0..params.len() {
            let g = grads[i];
            let mi = BETA1 * m[i] + (1.0 - BETA1) * g;
            let vi = BETA2 * v[i] + (1.0 - BETA2) * g * g;
            m[i] = mi;
            v[i] = vi;
            let m_hat = mi / bc1;
            let v_hat = vi / bc2;
            params[i] -= lr * (m_hat / (v_hat.sqrt() + EPS) + wd * params[i]);
        }
    }

    fn step(&mut self, net: &mut CascadeMdn, grads: &MdnGrads, lr: f64, wd: f64) {
        self.t += 1;
        let t_i = self.t as i32;
        let bc1 = 1.0 - 0.9_f64.powi(t_i);
        let bc2 = 1.0 - 0.999_f64.powi(t_i);
        let mut off = 0_usize;

        let mut apply = |p: &mut [f64], g: &[f64], decay: f64| {
            let n = p.len();
            Self::step_slice(
                p,
                g,
                &mut self.m[off..off + n],
                &mut self.v[off..off + n],
                lr,
                decay,
                bc1,
                bc2,
            );
            off += n;
        };

        apply(&mut net.l0.w, &grads.gw0, wd);
        apply(&mut net.l0.b, &grads.gb0, 0.0);
        apply(&mut net.l1.w, &grads.gw1, wd);
        apply(&mut net.l1.b, &grads.gb1, 0.0);
        apply(&mut net.l2.w, &grads.gw2, wd);
        apply(&mut net.l2.b, &grads.gb2, 0.0);
        apply(&mut net.l_out.w, &grads.gw_out, wd);
        apply(&mut net.l_out.b, &grads.gb_out, 0.0);
    }
}

/// Shared Philox stream ID for train/val splitting so `CascadeMdn` and `CascadeFlow`
/// evaluate on the exact same held-out validation subset for a given seed.
const SBI_SPLIT_STREAM_ID: u32 = 0x5B10_0001;

/// Deterministic disjoint train/validation index split shared across all `CascadeSbiAuto` members.
fn build_train_val_split(
    n_train: usize,
    val_fraction: f64,
    split_seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    let mut perm: Vec<usize> = (0..n_train).collect();
    let mut split_rng = Substream::new(split_seed, PhaseDomain::Pilot, SBI_SPLIT_STREAM_ID, 0);
    for i in (1..n_train).rev() {
        let j = (split_rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    #[allow(clippy::cast_sign_loss)]
    let n_val = if n_train >= 20 && val_fraction > 0.0 {
        ((n_train as f64) * val_fraction.clamp(0.05, 0.35)).round() as usize
    } else {
        0
    }
    .min(n_train / 2);
    let n_tr = n_train - n_val;
    let val_indices = perm.split_off(n_tr);
    (perm, val_indices)
}

/// Linear warmup (up to 5 epochs) followed by cosine decay to `0.02 * lr_max`.
#[inline]
fn warmup_cosine_lr(epoch: usize, max_epochs: usize, lr_max: f64) -> f64 {
    if max_epochs <= 1 {
        return lr_max;
    }
    let lr_min = 0.02 * lr_max;
    let warmup = (max_epochs / 10).clamp(1, 5);
    if epoch < warmup {
        let frac = ((epoch + 1) as f64) / (warmup as f64);
        lr_min + (lr_max - lr_min) * frac
    } else {
        let denom = (max_epochs - warmup).max(1) as f64;
        let progress = ((epoch - warmup) as f64) / denom;
        lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (PI * progress).cos())
    }
}

/// Generate a deterministic Haar-random orthogonal matrix `Q in O(d)` (row-major `[d, d]`)
/// via double-pass Modified Gram-Schmidt on i.i.d. `N(0, 1)` columns (exact Haar measure on `O(d)`).
fn sample_haar_orthogonal(d: usize, rng: &mut Substream) -> Vec<f64> {
    let mut cols = vec![vec![0.0; d]; d];
    for j in 0..d {
        loop {
            for i in 0..d {
                cols[j][i] = rng.normal_f64();
            }
            for _pass in 0..2 {
                for k in 0..j {
                    let dot: f64 = (0..d).map(|i| cols[k][i] * cols[j][i]).sum();
                    for i in 0..d {
                        cols[j][i] -= dot * cols[k][i];
                    }
                }
            }
            let norm = cols[j].iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-10 && norm.is_finite() {
                let inv = 1.0 / norm;
                for v in &mut cols[j] {
                    *v *= inv;
                }
                break;
            }
        }
    }
    let mut rot = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            rot[i * d + j] = cols[j][i];
        }
    }
    rot
}

/// Apply orthogonal rotation `out = Q * inp` (row-major `Q[d, d]`). Empty `rot` is identity.
#[inline]
fn apply_rot(rot: &[f64], d: usize, inp: &[f64], out: &mut [f64]) {
    if rot.is_empty() {
        out.copy_from_slice(inp);
        return;
    }
    for i in 0..d {
        let row = &rot[i * d..(i + 1) * d];
        let mut acc = 0.0;
        for j in 0..d {
            acc += row[j] * inp[j];
        }
        out[i] = acc;
    }
}

/// Apply transpose orthogonal rotation `out = Q^T * inp` (row-major `Q[d, d]`). Empty `rot` is identity.
#[inline]
fn apply_rot_t(rot: &[f64], d: usize, inp: &[f64], out: &mut [f64]) {
    if rot.is_empty() {
        out.copy_from_slice(inp);
        return;
    }
    out.fill(0.0);
    for i in 0..d {
        let row = &rot[i * d..(i + 1) * d];
        let v = inp[i];
        for j in 0..d {
            out[j] += row[j] * v;
        }
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

#[inline]
fn silu_deriv(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn signed_log1p(x: f64) -> f64 {
    x.signum() * x.abs().ln_1p()
}

/// Number of lower-triangular Cholesky entries for dimension `d`: `d * (d + 1) / 2`.
#[inline]
const fn chol_len(d: usize) -> usize {
    d * (d + 1) / 2
}

/// Index into packed row-major lower-triangular array for `0 <= j <= i < d`.
#[inline]
const fn tril_idx(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// Compute column-wise `(mean, sd)` for row-major `[n, d]` data, flooring `sd` at `1e-6`.
fn compute_mean_sd(data: &[f64], n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mu = vec![0.0; d];
    let n_f = n as f64;
    for i in 0..n {
        let row = &data[i * d..(i + 1) * d];
        for j in 0..d {
            mu[j] += row[j];
        }
    }
    for m in &mut mu {
        *m /= n_f;
    }
    let mut var = vec![0.0; d];
    for i in 0..n {
        let row = &data[i * d..(i + 1) * d];
        for j in 0..d {
            let diff = row[j] - mu[j];
            var[j] += diff * diff;
        }
    }
    let sd: Vec<f64> = var
        .into_iter()
        .map(|v| (v / n_f).sqrt().max(1e-6))
        .collect();
    (mu, sd)
}

impl CascadeMdn {
    /// Dimension of observation input `y`.
    #[inline]
    #[must_use]
    pub const fn d_y(&self) -> usize {
        self.d_y
    }

    /// Dimension of parameter vector `theta`.
    #[inline]
    #[must_use]
    pub const fn d_theta(&self) -> usize {
        self.d_theta
    }

    /// Number of mixture components `K`.
    #[inline]
    #[must_use]
    pub const fn n_components(&self) -> usize {
        self.n_components
    }

    /// Log determinant of parameter standardization scales `sum_j ln(sd_theta[j])`.
    #[inline]
    #[must_use]
    pub const fn log_det_sd_th(&self) -> f64 {
        self.log_det_sd_th
    }

    /// Output vector length of the MDN head.
    #[inline]
    const fn d_out(&self) -> usize {
        let k = self.n_components;
        let d = self.d_theta;
        k + k * d + k * chol_len(d)
    }

    /// Encode raw observation `y` (`d_y`) into standardized + signed `log1p` features (`2 * d_y`).
    fn encode_y(&self, y: &[f64], out: &mut [f64]) {
        let d = self.d_y;
        for j in 0..d {
            let ys = (y[j] - self.mu_y[j]) / self.sd_y[j];
            out[j] = ys;
            out[d + j] = signed_log1p(ys);
        }
    }

    /// Forward pass through the 2-layer `SiLU` residual MLP, populating `ws.out`.
    fn forward_mlp(&self, x: &[f64], ws: &mut MdnScratch) {
        let h = self.hidden_dim;
        self.l0.forward(x, &mut ws.z0);
        for i in 0..h {
            ws.h0[i] = silu(ws.z0[i]);
        }
        self.l1.forward(&ws.h0, &mut ws.z1);
        for i in 0..h {
            ws.h1[i] = ws.h0[i] + silu(ws.z1[i]);
        }
        self.l2.forward(&ws.h1, &mut ws.z2);
        for i in 0..h {
            ws.h2[i] = ws.h1[i] + silu(ws.z2[i]);
        }
        self.l_out.forward(&ws.h2, &mut ws.out);
    }

    /// Batched GEMM evaluation of mean standardized-space validation NLL.
    fn val_nll_batch(
        &self,
        val_x: &[f64],
        val_t: &[f64],
        n_val: usize,
        chunk_size: usize,
        bws: &mut MdnBatchScratch,
    ) -> f64 {
        let d_in = 2 * self.d_y;
        let d = self.d_theta;
        let h = self.hidden_dim;
        let d_out = self.d_out();
        let mut r_buf = vec![0.0; d];
        let mut z_buf = vec![0.0; d];
        let mut val_loss = 0.0;
        let mut start = 0_usize;
        while start < n_val {
            let b = (start + chunk_size).min(n_val) - start;
            bws.ensure_batch(b, d_in, h, d_out);
            let x_chunk = &val_x[start * d_in..(start + b) * d_in];
            let bh = b * h;
            self.l0.forward_batch(x_chunk, b, &mut bws.z0);
            for i in 0..bh {
                bws.h0[i] = silu(bws.z0[i]);
            }
            self.l1.forward_batch(&bws.h0, b, &mut bws.z1);
            for i in 0..bh {
                bws.h1[i] = bws.h0[i] + silu(bws.z1[i]);
            }
            self.l2.forward_batch(&bws.h1, b, &mut bws.z2);
            for i in 0..bh {
                bws.h2[i] = bws.h1[i] + silu(bws.z2[i]);
            }
            self.l_out.forward_batch(&bws.h2, b, &mut bws.out);
            for row in 0..b {
                let out_row = &bws.out[row * d_out..(row + 1) * d_out];
                let t_row = &val_t[(start + row) * d..(start + row + 1) * d];
                let lq = self.log_density_std_from_out(out_row, t_row, &mut r_buf, &mut z_buf);
                val_loss -= lq;
            }
            start += b;
        }
        val_loss / (n_val as f64)
    }

    /// Evaluate standardized-space `log q(theta_std | out)` for a single head output `out`.
    fn log_density_std_from_out(
        &self,
        out: &[f64],
        theta_std: &[f64],
        r_buf: &mut [f64],
        z_buf: &mut [f64],
    ) -> f64 {
        let k_n = self.n_components;
        let d = self.d_theta;
        let clen = chol_len(d);
        let logits = &out[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let mu_base = k_n;
        let chol_base = k_n + k_n * d;
        let const_norm = -(d as f64) * HALF_LN_2PI;

        let mut comp_lps = [f64::NEG_INFINITY; MAX_MDN_COMPONENTS];
        for k in 0..k_n {
            let log_pi = logits[k] - lse_logits;
            let mu_k = &out[mu_base + k * d..mu_base + (k + 1) * d];
            let l_k = &out[chol_base + k * clen..chol_base + (k + 1) * clen];

            for i in 0..d {
                r_buf[i] = theta_std[i] - mu_k[i];
            }
            let mut log_det = 0.0;
            let mut quad = 0.0;
            for i in 0..d {
                let a_ii = l_k[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                let l_ii = a_ii.exp();
                log_det += a_ii;
                let mut zi = l_ii * r_buf[i];
                let row_off = i * (i + 1) / 2;
                for j in 0..i {
                    zi += l_k[row_off + j] * r_buf[j];
                }
                z_buf[i] = zi;
                quad += zi * zi;
            }
            comp_lps[k] = log_pi + log_det + const_norm - 0.5 * quad;
        }
        log_sum_exp(&comp_lps[..k_n])
    }

    /// Mini-batch GEMM forward + backward pass over `indices`, reusing `bws` and caching
    /// Cholesky forward-solves `L_k (theta_std - mu_k)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn forward_backward_batch(
        &self,
        tr_x: &[f64],
        tr_t: &[f64],
        indices: &[usize],
        hidden_drop: f64,
        reg_rng: Option<&mut Substream>,
        bws: &mut MdnBatchScratch,
        grads: &mut MdnGrads,
    ) {
        let b = indices.len();
        if b == 0 {
            return;
        }
        let d_in = self.l0.in_dim;
        let h = self.hidden_dim;
        let d_out = self.d_out();
        let d = self.d_theta;
        let k_n = self.n_components;
        let clen = chol_len(d);
        let mu_base = k_n;
        let chol_base = k_n + k_n * d;
        let const_norm = -(d as f64) * HALF_LN_2PI;

        bws.ensure_batch(b, d_in, h, d_out);

        // Gather mini-batch inputs into contiguous [B, d_in].
        for (row, &s_idx) in indices.iter().enumerate() {
            bws.x_buf[row * d_in..(row + 1) * d_in]
                .copy_from_slice(&tr_x[s_idx * d_in..(s_idx + 1) * d_in]);
        }

        // Batched GEMM forward through 2-layer SiLU residual MLP with optional inverted hidden dropout.
        let bh = b * h;
        let use_drop = hidden_drop > 0.0 && reg_rng.is_some();
        if let Some(rng) = reg_rng
            && hidden_drop > 0.0
        {
            let scale = 1.0 / (1.0 - hidden_drop);
            for i in 0..bh {
                bws.drop0[i] = if rng.uniform_f64() >= hidden_drop {
                    scale
                } else {
                    0.0
                };
                bws.drop1[i] = if rng.uniform_f64() >= hidden_drop {
                    scale
                } else {
                    0.0
                };
                bws.drop2[i] = if rng.uniform_f64() >= hidden_drop {
                    scale
                } else {
                    0.0
                };
            }
        }
        self.l0.forward_batch(&bws.x_buf, b, &mut bws.z0);
        if use_drop {
            for i in 0..bh {
                bws.h0[i] = silu(bws.z0[i]) * bws.drop0[i];
            }
        } else {
            for i in 0..bh {
                bws.h0[i] = silu(bws.z0[i]);
            }
        }
        self.l1.forward_batch(&bws.h0, b, &mut bws.z1);
        if use_drop {
            for i in 0..bh {
                bws.h1[i] = bws.h0[i] + silu(bws.z1[i]) * bws.drop1[i];
            }
        } else {
            for i in 0..bh {
                bws.h1[i] = bws.h0[i] + silu(bws.z1[i]);
            }
        }
        self.l2.forward_batch(&bws.h1, b, &mut bws.z2);
        if use_drop {
            for i in 0..bh {
                bws.h2[i] = bws.h1[i] + silu(bws.z2[i]) * bws.drop2[i];
            }
        } else {
            for i in 0..bh {
                bws.h2[i] = bws.h1[i] + silu(bws.z2[i]);
            }
        }
        self.l_out.forward_batch(&bws.h2, b, &mut bws.out);

        // Per-sample mixture NLL + head gradient with cached Cholesky solves.
        bws.d_out[..b * d_out].fill(0.0);
        for (row, &s_idx) in indices.iter().enumerate() {
            let out = &bws.out[row * d_out..(row + 1) * d_out];
            let d_out_row = &mut bws.d_out[row * d_out..(row + 1) * d_out];
            let theta_std = &tr_t[s_idx * d..(s_idx + 1) * d];
            let logits = &out[0..k_n];
            let lse_logits = log_sum_exp(logits);

            let mut comp_lps = [f64::NEG_INFINITY; MAX_MDN_COMPONENTS];
            for k in 0..k_n {
                let log_pi = logits[k] - lse_logits;
                let mu_k = &out[mu_base + k * d..mu_base + (k + 1) * d];
                let l_k = &out[chol_base + k * clen..chol_base + (k + 1) * clen];
                let r_k = &mut bws.r_all[k * d..(k + 1) * d];
                let z_k = &mut bws.z_all[k * d..(k + 1) * d];
                for i in 0..d {
                    r_k[i] = theta_std[i] - mu_k[i];
                }
                let mut log_det = 0.0;
                let mut quad = 0.0;
                for i in 0..d {
                    let a_ii = l_k[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                    let l_ii = a_ii.exp();
                    log_det += a_ii;
                    let mut zi = l_ii * r_k[i];
                    let row_off = i * (i + 1) / 2;
                    for j in 0..i {
                        zi += l_k[row_off + j] * r_k[j];
                    }
                    z_k[i] = zi;
                    quad += zi * zi;
                }
                comp_lps[k] = log_pi + log_det + const_norm - 0.5 * quad;
            }

            let log_q = log_sum_exp(&comp_lps[..k_n]);
            if !log_q.is_finite() {
                continue;
            }
            grads.loss_sum -= log_q;

            for k in 0..k_n {
                let pi_k = (logits[k] - lse_logits).exp();
                let resp_k = (comp_lps[k] - log_q).exp();
                d_out_row[k] = pi_k - resp_k;
                if resp_k <= 1e-18 || !resp_k.is_finite() {
                    continue;
                }
                let l_k = &out[chol_base + k * clen..chol_base + (k + 1) * clen];
                let r_k = &bws.r_all[k * d..(k + 1) * d];
                let z_k = &bws.z_all[k * d..(k + 1) * d];

                let (d_head_and_mu, d_chol_all) = d_out_row.split_at_mut(chol_base);
                let d_mu = &mut d_head_and_mu[mu_base + k * d..mu_base + (k + 1) * d];
                let d_l = &mut d_chol_all[k * clen..(k + 1) * clen];

                for i in 0..d {
                    let zi = z_k[i];
                    let rzi = resp_k * zi;
                    let a_raw = l_k[tril_idx(i, i)];
                    let a_ii = a_raw.clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                    let l_ii = a_ii.exp();
                    let da = resp_k * (zi * r_k[i] * l_ii - 1.0);
                    let saturated = (a_raw <= -LOG_DIAG_CLAMP && da > 0.0)
                        || (a_raw >= LOG_DIAG_CLAMP && da < 0.0);
                    d_l[tril_idx(i, i)] = if saturated { 0.0 } else { da };
                    d_mu[i] -= rzi * l_ii;
                    let row_off = i * (i + 1) / 2;
                    for j in 0..i {
                        d_l[row_off + j] = rzi * r_k[j];
                        d_mu[j] -= rzi * l_k[row_off + j];
                    }
                }
            }
        }

        // Batched GEMM backward through output head -> residual blocks -> input layer.
        self.l_out.backward_batch_accum(
            &bws.h2,
            &bws.d_out,
            b,
            &mut grads.gw_out,
            &mut grads.gb_out,
            &mut bws.dh2,
        );
        if use_drop {
            for i in 0..bh {
                bws.dz2[i] = bws.dh2[i] * bws.drop2[i] * silu_deriv(bws.z2[i]);
            }
        } else {
            for i in 0..bh {
                bws.dz2[i] = bws.dh2[i] * silu_deriv(bws.z2[i]);
            }
        }
        self.l2.backward_batch_accum(
            &bws.h1,
            &bws.dz2,
            b,
            &mut grads.gw2,
            &mut grads.gb2,
            &mut bws.dh1,
        );
        if use_drop {
            for i in 0..bh {
                bws.dh1[i] += bws.dh2[i];
                bws.dz1[i] = bws.dh1[i] * bws.drop1[i] * silu_deriv(bws.z1[i]);
            }
        } else {
            for i in 0..bh {
                bws.dh1[i] += bws.dh2[i];
                bws.dz1[i] = bws.dh1[i] * silu_deriv(bws.z1[i]);
            }
        }
        self.l1.backward_batch_accum(
            &bws.h0,
            &bws.dz1,
            b,
            &mut grads.gw1,
            &mut grads.gb1,
            &mut bws.dh0,
        );
        if use_drop {
            for i in 0..bh {
                bws.dh0[i] += bws.dh1[i];
                bws.dz0[i] = bws.dh0[i] * bws.drop0[i] * silu_deriv(bws.z0[i]);
            }
        } else {
            for i in 0..bh {
                bws.dh0[i] += bws.dh1[i];
                bws.dz0[i] = bws.dh0[i] * silu_deriv(bws.z0[i]);
            }
        }
        self.l0.backward_batch_accum(
            &bws.x_buf,
            &bws.dz0,
            b,
            &mut grads.gw0,
            &mut grads.gb0,
            &mut bws.dx_unused,
        );
    }

    /// Fit a [`CascadeMdn`] on `(train_y, train_theta)` simulation pairs using `AdamW` + warmup-cosine
    /// LR + disjoint train/validation early stopping.
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] if dimensions or configuration are invalid.
    pub fn fit(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_theta: &[f64],
        d_theta: usize,
        config: &CascadeMdnConfig,
    ) -> Result<(Self, CascadeMdnSummary), OracleError> {
        Self::fit_with_seeds(
            train_y,
            n_train,
            d_y,
            train_theta,
            d_theta,
            config,
            config.seed,
            config.seed,
            8,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn fit_with_seeds(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_theta: &[f64],
        d_theta: usize,
        config: &CascadeMdnConfig,
        split_seed: u64,
        init_seed: u64,
        max_inner_workers: usize,
        hidden_drop: f64,
    ) -> Result<(Self, CascadeMdnSummary), OracleError> {
        if n_train < 4 || d_y == 0 || d_theta == 0 {
            return Err(OracleError::DomainError {
                message: format!(
                    "CascadeMdn requires n_train >= 4, d_y >= 1, d_theta >= 1 (got n_train={n_train}, d_y={d_y}, d_theta={d_theta})"
                ),
            });
        }
        if train_y.len() != n_train * d_y || train_theta.len() != n_train * d_theta {
            return Err(OracleError::DomainError {
                message: format!(
                    "CascadeMdn buffer length mismatch: train_y={} (expected {}), train_theta={} (expected {})",
                    train_y.len(),
                    n_train * d_y,
                    train_theta.len(),
                    n_train * d_theta
                ),
            });
        }
        let k = config.n_components.clamp(1, MAX_MDN_COMPONENTS);
        let hidden = config.hidden_dim.clamp(8, 512);
        let max_epochs = config.max_epochs.max(1);
        let batch_size = config.batch_size.max(16).min(n_train);

        // Deterministic Philox permutation for disjoint train/val split.
        let (tr_indices, val_indices) =
            build_train_val_split(n_train, config.val_fraction, split_seed);
        let n_tr = tr_indices.len();
        let n_val = val_indices.len();

        // Compute standardization statistics strictly on the training split (no val leakage).
        let mut tr_y_raw = Vec::with_capacity(n_tr * d_y);
        let mut tr_th_raw = Vec::with_capacity(n_tr * d_theta);
        for &idx in &tr_indices {
            tr_y_raw.extend_from_slice(&train_y[idx * d_y..(idx + 1) * d_y]);
            tr_th_raw.extend_from_slice(&train_theta[idx * d_theta..(idx + 1) * d_theta]);
        }
        let (mu_y, sd_y) = compute_mean_sd(&tr_y_raw, n_tr, d_y);
        let (mu_th, sd_th) = compute_mean_sd(&tr_th_raw, n_tr, d_theta);
        let log_det_sd_th: f64 = sd_th.iter().map(|s| s.ln()).sum();

        let d_in = 2 * d_y;
        let d_out = k + k * d_theta + k * chol_len(d_theta);

        let mut init_rng = Substream::new(init_seed, PhaseDomain::Pilot, 0x5B10_0002, 0);
        let l0 = LinearLayer::new_xavier(d_in, hidden, 1.0, &mut init_rng);
        let l1 = LinearLayer::new_xavier(hidden, hidden, 0.5, &mut init_rng);
        let l2 = LinearLayer::new_xavier(hidden, hidden, 0.5, &mut init_rng);
        let mut l_out = LinearLayer::new_xavier(hidden, d_out, 0.1, &mut init_rng);
        // Break symmetry across component means so K components specialize immediately.
        if k > 1 {
            for comp in 0..k {
                for j in 0..d_theta {
                    l_out.b[k + comp * d_theta + j] = 0.4 * init_rng.normal_f64();
                }
            }
        }

        let mut net = Self {
            d_y,
            d_theta,
            n_components: k,
            hidden_dim: hidden,
            mu_y,
            sd_y,
            mu_th,
            sd_th,
            log_det_sd_th,
            l0,
            l1,
            l2,
            l_out,
        };

        // Pre-encode all training and validation features & targets once.
        let mut tr_x = vec![0.0; n_tr * d_in];
        let mut tr_t = vec![0.0; n_tr * d_theta];
        for (slot, &idx) in tr_indices.iter().enumerate() {
            net.encode_y(
                &train_y[idx * d_y..(idx + 1) * d_y],
                &mut tr_x[slot * d_in..(slot + 1) * d_in],
            );
            let th = &train_theta[idx * d_theta..(idx + 1) * d_theta];
            let dst = &mut tr_t[slot * d_theta..(slot + 1) * d_theta];
            for j in 0..d_theta {
                dst[j] = (th[j] - net.mu_th[j]) / net.sd_th[j];
            }
        }

        let mut val_x = vec![0.0; n_val * d_in];
        let mut val_t = vec![0.0; n_val * d_theta];
        for (slot, &idx) in val_indices.iter().enumerate() {
            net.encode_y(
                &train_y[idx * d_y..(idx + 1) * d_y],
                &mut val_x[slot * d_in..(slot + 1) * d_in],
            );
            let th = &train_theta[idx * d_theta..(idx + 1) * d_theta];
            let dst = &mut val_t[slot * d_theta..(slot + 1) * d_theta];
            for j in 0..d_theta {
                dst[j] = (th[j] - net.mu_th[j]) / net.sd_th[j];
            }
        }

        let n_params = net.l0.param_count()
            + net.l1.param_count()
            + net.l2.param_count()
            + net.l_out.param_count();
        let mut adam = AdamState::new(n_params);
        let mut grads = MdnGrads::zeros_like(&net);
        let mut bws = MdnBatchScratch::new(batch_size, d_in, hidden, d_out, d_theta);
        #[cfg(feature = "parallel")]
        let mut par_workers: Vec<(MdnBatchScratch, MdnGrads)> = if max_inner_workers > 1 {
            let n_w = rayon::current_num_threads().clamp(1, max_inner_workers);
            (0..n_w)
                .map(|_| {
                    (
                        MdnBatchScratch::new(
                            batch_size.div_ceil(n_w).max(16),
                            d_in,
                            hidden,
                            d_out,
                            d_theta,
                        ),
                        MdnGrads::zeros_like(&net),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        #[cfg(not(feature = "parallel"))]
        let _ = max_inner_workers;
        let mut order: Vec<usize> = (0..n_tr).collect();
        let shuffle_key = Philox4x32::derive_phase_key(init_seed, PhaseDomain::Pilot);

        let mut best_val_nll = f64::INFINITY;
        let mut best_epoch = 1_usize;
        let mut best_weights: Option<(LinearLayer, LinearLayer, LinearLayer, LinearLayer)> = None;
        let mut stale_epochs = 0_usize;
        let mut epochs_run = 0_usize;
        let mut final_train_nll = f64::INFINITY;

        let lr_max = config.learning_rate.max(1e-5);

        for epoch in 0..max_epochs {
            epochs_run = epoch + 1;
            let lr = warmup_cosine_lr(epoch, max_epochs, lr_max);

            // Deterministic per-epoch mini-batch shuffle.
            let mut shuf_rng = Substream::from_phase_key(shuffle_key, 0x5B10_0003, epoch as u64);
            for i in (1..n_tr).rev() {
                let j = (shuf_rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }

            let mut epoch_loss = 0.0;
            let mut start = 0_usize;
            let mut batch_idx = 0_u64;
            while start < n_tr {
                let end = (start + batch_size).min(n_tr);
                let b_slice = &order[start..end];
                let b_len = b_slice.len();
                let batch_nonce = ((epoch as u64) << 20) | batch_idx;
                batch_idx += 1;

                #[cfg(feature = "parallel")]
                if b_len >= 64 && par_workers.len() > 1 {
                    let n_w = par_workers.len().min(b_len.div_ceil(32)).max(1);
                    let chunk_sz = b_len.div_ceil(n_w);
                    b_slice
                        .par_chunks(chunk_sz)
                        .zip(par_workers[..n_w].par_iter_mut())
                        .enumerate()
                        .for_each(|(w_idx, (chunk, (local_bws, local_g)))| {
                            local_g.zero_out();
                            let mut reg_rng = Substream::from_phase_key(
                                shuffle_key,
                                0x5B10_0004_u32.wrapping_add(w_idx as u32),
                                batch_nonce,
                            );
                            net.forward_backward_batch(
                                &tr_x,
                                &tr_t,
                                chunk,
                                hidden_drop,
                                Some(&mut reg_rng),
                                local_bws,
                                local_g,
                            );
                        });
                    grads.zero_out();
                    for (_, cg) in &par_workers[..n_w] {
                        grads.add_assign(cg);
                    }
                } else {
                    grads.zero_out();
                    let mut reg_rng =
                        Substream::from_phase_key(shuffle_key, 0x5B10_0004, batch_nonce);
                    net.forward_backward_batch(
                        &tr_x,
                        &tr_t,
                        b_slice,
                        hidden_drop,
                        Some(&mut reg_rng),
                        &mut bws,
                        &mut grads,
                    );
                }

                #[cfg(not(feature = "parallel"))]
                {
                    grads.zero_out();
                    let mut reg_rng =
                        Substream::from_phase_key(shuffle_key, 0x5B10_0004, batch_nonce);
                    net.forward_backward_batch(
                        &tr_x,
                        &tr_t,
                        b_slice,
                        hidden_drop,
                        Some(&mut reg_rng),
                        &mut bws,
                        &mut grads,
                    );
                }

                epoch_loss += grads.loss_sum;
                let inv_b = 1.0 / (b_len as f64);
                grads.scale(inv_b);

                // Global gradient norm clipping at 5.0 for stability on heavy-tailed / multimodal targets.
                let gnorm = grads.l2_norm_sq().sqrt();
                if gnorm > 5.0 && gnorm.is_finite() {
                    grads.scale(5.0 / gnorm);
                }

                adam.step(&mut net, &grads, lr, config.weight_decay);
                start = end;
            }

            final_train_nll = epoch_loss / (n_tr as f64);

            // Evaluate validation NLL for early stopping via batched GEMM.
            if n_val > 0 {
                let val_nll = net.val_nll_batch(&val_x, &val_t, n_val, batch_size, &mut bws);
                if val_nll < best_val_nll - 1e-4 {
                    best_val_nll = val_nll;
                    best_epoch = epochs_run;
                    best_weights = Some((
                        net.l0.clone(),
                        net.l1.clone(),
                        net.l2.clone(),
                        net.l_out.clone(),
                    ));
                    stale_epochs = 0;
                } else {
                    stale_epochs += 1;
                    if config.patience > 0 && stale_epochs >= config.patience {
                        break;
                    }
                }
            } else {
                best_val_nll = final_train_nll;
                best_epoch = epochs_run;
            }
        }

        if let Some((b0, b1, b2, bo)) = best_weights {
            net.l0 = b0;
            net.l1 = b1;
            net.l2 = b2;
            net.l_out = bo;
        }

        let summary = CascadeMdnSummary {
            n_train: n_tr,
            n_val,
            d_y,
            d_theta,
            n_components: k,
            hidden_dim: hidden,
            epochs_run,
            best_epoch,
            final_train_nll,
            best_val_nll,
        };
        Ok((net, summary))
    }

    /// Batched GEMM evaluation of exact unstandardized `log q(theta[idx] | y[idx])` for indexed pairs.
    #[allow(clippy::too_many_lines)]
    fn log_density_pairs(&self, all_y: &[f64], all_theta: &[f64], indices: &[usize]) -> Vec<f64> {
        let n = indices.len();
        if n == 0 {
            return Vec::new();
        }
        let d_in = 2 * self.d_y;
        let d = self.d_theta;
        let h = self.hidden_dim;
        let d_out = self.d_out();
        let mut xs = vec![0.0; n * d_in];
        let mut ts = vec![0.0; n * d];
        for (slot, &idx) in indices.iter().enumerate() {
            self.encode_y(
                &all_y[idx * self.d_y..(idx + 1) * self.d_y],
                &mut xs[slot * d_in..(slot + 1) * d_in],
            );
            let th = &all_theta[idx * d..(idx + 1) * d];
            let dst = &mut ts[slot * d..(slot + 1) * d];
            for j in 0..d {
                dst[j] = (th[j] - self.mu_th[j]) / self.sd_th[j];
            }
        }
        let chunk = 256.min(n);
        let mut bws = MdnBatchScratch::new(chunk, d_in, h, d_out, d);
        let mut r_buf = vec![0.0; d];
        let mut z_buf = vec![0.0; d];
        let mut out = Vec::with_capacity(n);
        let mut start = 0_usize;
        while start < n {
            let b = (start + chunk).min(n) - start;
            bws.ensure_batch(b, d_in, h, d_out);
            let x_chunk = &xs[start * d_in..(start + b) * d_in];
            let bh = b * h;
            self.l0.forward_batch(x_chunk, b, &mut bws.z0);
            for i in 0..bh {
                bws.h0[i] = silu(bws.z0[i]);
            }
            self.l1.forward_batch(&bws.h0, b, &mut bws.z1);
            for i in 0..bh {
                bws.h1[i] = bws.h0[i] + silu(bws.z1[i]);
            }
            self.l2.forward_batch(&bws.h1, b, &mut bws.z2);
            for i in 0..bh {
                bws.h2[i] = bws.h1[i] + silu(bws.z2[i]);
            }
            self.l_out.forward_batch(&bws.h2, b, &mut bws.out);
            for row in 0..b {
                let out_row = &bws.out[row * d_out..(row + 1) * d_out];
                let t_row = &ts[(start + row) * d..(start + row + 1) * d];
                let lq = self.log_density_std_from_out(out_row, t_row, &mut r_buf, &mut z_buf);
                out.push(lq - self.log_det_sd_th);
            }
            start += b;
        }
        out
    }

    /// Compute the MDN head vector for a single raw observation `y_obs`.
    fn forward_head_for_y(&self, y_obs: &[f64]) -> Vec<f64> {
        let d_in = 2 * self.d_y;
        let mut x = vec![0.0; d_in];
        self.encode_y(y_obs, &mut x);
        let mut ws = MdnScratch::new(d_in, self.hidden_dim, self.d_out(), self.d_theta);
        self.forward_mlp(&x, &mut ws);
        ws.out
    }

    /// Evaluate exact unstandardized `log q(theta_i | head_out)` for `n_thetas` samples.
    fn log_density_batch_from_head(
        &self,
        head_out: &[f64],
        thetas: &[f64],
        n_thetas: usize,
        out_lq: &mut [f64],
    ) {
        let d = self.d_theta;
        let mut th_std = vec![0.0; d];
        let mut r_buf = vec![0.0; d];
        let mut z_buf = vec![0.0; d];
        for i in 0..n_thetas {
            let th = &thetas[i * d..(i + 1) * d];
            for j in 0..d {
                th_std[j] = (th[j] - self.mu_th[j]) / self.sd_th[j];
            }
            let lq_std = self.log_density_std_from_out(head_out, &th_std, &mut r_buf, &mut z_buf);
            out_lq[i] = lq_std - self.log_det_sd_th;
        }
    }

    /// Evaluate exact `log q(theta | y_obs)` in original `theta`-space.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] on shape mismatch.
    pub fn log_density(&self, y_obs: &[f64], theta: &[f64]) -> Result<f64, OracleError> {
        if y_obs.len() != self.d_y {
            return Err(OracleError::DimensionMismatch {
                expected: self.d_y,
                actual: y_obs.len(),
            });
        }
        if theta.len() != self.d_theta {
            return Err(OracleError::DimensionMismatch {
                expected: self.d_theta,
                actual: theta.len(),
            });
        }
        let d_in = 2 * self.d_y;
        let mut x = vec![0.0; d_in];
        self.encode_y(y_obs, &mut x);
        let mut ws = MdnScratch::new(d_in, self.hidden_dim, self.d_out(), self.d_theta);
        self.forward_mlp(&x, &mut ws);

        let mut th_std = vec![0.0; self.d_theta];
        for j in 0..self.d_theta {
            th_std[j] = (theta[j] - self.mu_th[j]) / self.sd_th[j];
        }
        let lq_std = self.log_density_std_from_out(&ws.out, &th_std, &mut ws.r_buf, &mut ws.z_buf);
        Ok(lq_std - self.log_det_sd_th)
    }

    /// Evaluate exact `log q(theta_i | y_obs)` for a batch of `n_thetas` parameter vectors
    /// (row-major `[n_thetas, d_theta]`) using a single MLP forward pass for `y_obs`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] on shape mismatch.
    pub fn log_density_batch(
        &self,
        y_obs: &[f64],
        thetas: &[f64],
        n_thetas: usize,
    ) -> Result<Vec<f64>, OracleError> {
        if y_obs.len() != self.d_y {
            return Err(OracleError::DimensionMismatch {
                expected: self.d_y,
                actual: y_obs.len(),
            });
        }
        if thetas.len() != n_thetas * self.d_theta {
            return Err(OracleError::DimensionMismatch {
                expected: n_thetas * self.d_theta,
                actual: thetas.len(),
            });
        }
        let d_in = 2 * self.d_y;
        let mut x = vec![0.0; d_in];
        self.encode_y(y_obs, &mut x);
        let mut ws = MdnScratch::new(d_in, self.hidden_dim, self.d_out(), self.d_theta);
        self.forward_mlp(&x, &mut ws);

        let d = self.d_theta;
        let mut out_lq = Vec::with_capacity(n_thetas);
        let mut th_std = vec![0.0; d];
        for i in 0..n_thetas {
            let th = &thetas[i * d..(i + 1) * d];
            for j in 0..d {
                th_std[j] = (th[j] - self.mu_th[j]) / self.sd_th[j];
            }
            let lq_std =
                self.log_density_std_from_out(&ws.out, &th_std, &mut ws.r_buf, &mut ws.z_buf);
            out_lq.push(lq_std - self.log_det_sd_th);
        }
        Ok(out_lq)
    }

    /// Draw a single sample from the precomputed MDN head output `head_out` using `rng`,
    /// writing into `theta_out` (`d_theta`) and returning `log q(theta | y_obs)`.
    fn sample_one_from_out(
        &self,
        head_out: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
        th_std: &mut [f64],
        r_buf: &mut [f64],
        z_buf: &mut [f64],
    ) -> f64 {
        let k_n = self.n_components;
        let d = self.d_theta;
        let clen = chol_len(d);
        let logits = &head_out[0..k_n];
        let lse_logits = log_sum_exp(logits);

        // 1. Sample mixture component k ~ Categorical(softmax(logits)).
        let u = rng.uniform_f64();
        let mut acc = 0.0;
        let mut chosen = k_n - 1;
        for k in 0..k_n {
            acc += (logits[k] - lse_logits).exp();
            if u <= acc {
                chosen = k;
                break;
            }
        }

        // 2. Sample eps ~ N(0, I) and solve L_k * r = eps by forward substitution.
        let mu_k = &head_out[k_n + chosen * d..k_n + (chosen + 1) * d];
        let l_k = &head_out[k_n + k_n * d + chosen * clen..k_n + k_n * d + (chosen + 1) * clen];
        for i in 0..d {
            let eps_i = rng.normal_f64();
            let a_ii = l_k[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
            let l_ii = a_ii.exp();
            let row_off = i * (i + 1) / 2;
            let mut rhs = eps_i;
            for j in 0..i {
                rhs -= l_k[row_off + j] * r_buf[j];
            }
            r_buf[i] = rhs / l_ii;
            th_std[i] = mu_k[i] + r_buf[i];
            theta_out[i] = self.mu_th[i] + self.sd_th[i] * th_std[i];
        }

        // 3. Evaluate exact mixture log-density at the drawn sample.
        let lq_std = self.log_density_std_from_out(head_out, th_std, r_buf, z_buf);
        lq_std - self.log_det_sd_th
    }

    /// Deterministically sample `n_samples` posterior draws from `q(theta | y_obs)` using
    /// index-keyed `Philox-4x32-10` substreams, returning `(samples [n_samples * d_theta], log_q [n_samples])`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `y_obs.len() != d_y`.
    pub fn sample(
        &self,
        y_obs: &[f64],
        n_samples: usize,
        seed: u64,
    ) -> Result<(Vec<f64>, Vec<f64>), OracleError> {
        self.sample_eval_batch(y_obs, 1, n_samples, seed)
    }

    /// Deterministically sample `n_samples_per_eval` posterior draws for each of `n_eval`
    /// observation vectors `eval_y` (`[n_eval, d_y]` row-major), returning
    /// `(samples [n_eval * n_samples_per_eval * d_theta], log_q [n_eval * n_samples_per_eval])`.
    ///
    /// Bit-identical across 1-thread and N-thread Rayon executions.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `eval_y.len() != n_eval * d_y`.
    pub fn sample_eval_batch(
        &self,
        eval_y: &[f64],
        n_eval: usize,
        n_samples_per_eval: usize,
        seed: u64,
    ) -> Result<(Vec<f64>, Vec<f64>), OracleError> {
        if eval_y.len() != n_eval * self.d_y {
            return Err(OracleError::DimensionMismatch {
                expected: n_eval * self.d_y,
                actual: eval_y.len(),
            });
        }
        let d = self.d_theta;
        let d_in = 2 * self.d_y;
        let d_out = self.d_out();
        let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

        let total_samples = n_eval * n_samples_per_eval;
        let mut samples = vec![0.0; total_samples * d];
        let mut log_q = vec![0.0; total_samples];

        // Compute MDN head outputs for each evaluation observation once.
        let mut heads = vec![0.0; n_eval * d_out];
        {
            let mut x = vec![0.0; d_in];
            let mut ws = MdnScratch::new(d_in, self.hidden_dim, d_out, d);
            for e in 0..n_eval {
                self.encode_y(&eval_y[e * self.d_y..(e + 1) * self.d_y], &mut x);
                self.forward_mlp(&x, &mut ws);
                heads[e * d_out..(e + 1) * d_out].copy_from_slice(&ws.out);
            }
        }

        #[cfg(feature = "parallel")]
        {
            samples
                .par_chunks_mut(d)
                .zip(log_q.par_iter_mut())
                .enumerate()
                .for_each_init(
                    || (vec![0.0; d], vec![0.0; d], vec![0.0; d]),
                    |(th_std, r_buf, z_buf), (flat_idx, (slot, lq_slot))| {
                        let e = flat_idx / n_samples_per_eval;
                        let s = flat_idx % n_samples_per_eval;
                        let head_out = &heads[e * d_out..(e + 1) * d_out];
                        let mut rng = Substream::from_phase_key(prod_key, e as u32, s as u64);
                        *lq_slot = self
                            .sample_one_from_out(head_out, &mut rng, slot, th_std, r_buf, z_buf);
                    },
                );
        }

        #[cfg(not(feature = "parallel"))]
        {
            let mut th_std = vec![0.0; d];
            let mut r_buf = vec![0.0; d];
            let mut z_buf = vec![0.0; d];
            for e in 0..n_eval {
                let head_out = &heads[e * d_out..(e + 1) * d_out];
                for s in 0..n_samples_per_eval {
                    let flat_idx = e * n_samples_per_eval + s;
                    let slot = &mut samples[flat_idx * d..(flat_idx + 1) * d];
                    let mut rng = Substream::from_phase_key(prod_key, e as u32, s as u64);
                    log_q[flat_idx] = self.sample_one_from_out(
                        head_out,
                        &mut rng,
                        slot,
                        &mut th_std,
                        &mut r_buf,
                        &mut z_buf,
                    );
                }
            }
        }

        Ok((samples, log_q))
    }
}

// ============================================================================
// Conditional RealNVP Affine Coupling Flow (`CascadeFlow`)
// ============================================================================

/// Clamp scale for affine coupling log-scales `s_k = FLOW_LOG_SCALE_BOUND * tanh(s_raw / FLOW_LOG_SCALE_BOUND)`.
const FLOW_LOG_SCALE_BOUND: f64 = 2.0;

/// Number of bins `K` for newly trained 1D Rational-Quadratic Spline (RQS) coupling (Durkan et al. 2019).
const RQS_BINS: usize = 10;
/// Maximum supported RQS bin count for stack-resident spline evaluation (supports legacy 8-bin, current 10-bin, up to 16-bin).
const RQS_MAX_BINS: usize = 16;
/// Tail boundary `B` for newly trained RQS coupling (`[-B, B]` with linear identity tails outside).
const RQS_BOUND: f64 = 5.0;
/// Legacy v0.1.x RQS bin count used when deserializing payloads without explicit `rqs_bins`.
const LEGACY_RQS_BINS: usize = 8;
/// Legacy v0.1.x RQS tail boundary used when deserializing payloads without explicit `rqs_bound`.
const LEGACY_RQS_BOUND: f64 = 5.0;
/// Maximum supported RQS tail boundary `B` to keep spline knot geometry well-conditioned in binary64.
const RQS_MAX_BOUND: f64 = 1.0e6;
/// Minimum spline bin width.
const RQS_MIN_BIN_WIDTH: f64 = 1e-3;
/// Minimum spline bin height.
const RQS_MIN_BIN_HEIGHT: f64 = 1e-3;
/// Minimum knot derivative.
const RQS_MIN_DERIVATIVE: f64 = 1e-3;
/// Raw MLP outputs per transformed coordinate for a given RQS bin count `k`: `3k - 1`.
#[inline]
const fn rqs_params_per_dim(n_bins: usize) -> usize {
    3 * n_bins - 1
}
/// Raw MLP outputs per transformed coordinate for newly trained RQS flows.
const RQS_PARAMS_PER_DIM: usize = rqs_params_per_dim(RQS_BINS);

const fn default_use_rqs() -> bool {
    true
}

#[inline]
fn rqs_sp_offset() -> f64 {
    (1.0 - RQS_MIN_DERIVATIVE).exp_m1().ln()
}

/// Unpacked stack-resident 1D Rational-Quadratic Spline knot parameters.
struct RqsKnots {
    p_w: [f64; RQS_MAX_BINS],
    p_h: [f64; RQS_MAX_BINS],
    widths: [f64; RQS_MAX_BINS],
    heights: [f64; RQS_MAX_BINS],
    x_knots: [f64; RQS_MAX_BINS + 1],
    y_knots: [f64; RQS_MAX_BINS + 1],
    derivs: [f64; RQS_MAX_BINS + 1],
}

fn rqs_unpack_knots_with(raw: &[f64], n_bins: usize, bound: f64) -> RqsKnots {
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
    for m in 1..n_bins {
        derivs[m] = RQS_MIN_DERIVATIVE + softplus(raw_d[m - 1] + c_sp);
    }

    RqsKnots {
        p_w,
        p_h,
        widths,
        heights,
        x_knots,
        y_knots,
        derivs,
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

/// Forward 1D monotonic RQS transform `x -> (y, log |dy/dx|)` with identity tails outside `[-bound, bound]`.
fn rqs_forward_1d_with(x: f64, raw: &[f64], n_bins: usize, bound: f64) -> (f64, f64) {
    if !(-bound..bound).contains(&x) {
        return (x, 0.0);
    }
    let kn = rqs_unpack_knots_with(raw, n_bins, bound);
    let k = rqs_find_bin(x, &kn.x_knots, n_bins);
    let w = kn.widths[k];
    let h = kn.heights[k];
    let s = h / w;
    let d0 = kn.derivs[k];
    let d1 = kn.derivs[k + 1];

    let dx_lo = (x - kn.x_knots[k]).max(0.0);
    let dx_hi = (kn.x_knots[k + 1] - x).max(0.0);
    let near_right = dx_hi < dx_lo;
    let (xi, eta) = if near_right {
        let eta = (dx_hi / w).clamp(0.0, 1.0);
        (1.0 - eta, eta)
    } else {
        let xi = (dx_lo / w).clamp(0.0, 1.0);
        (xi, 1.0 - xi)
    };
    let xi_om = xi * eta;

    let d_max = s.abs().max(d0.abs()).max(d1.abs());
    let (y, log_deriv) = if d_max.is_finite() && d_max > 0.0 {
        let s_n = s / d_max;
        let d0_n = d0 / d_max;
        let d1_n = d1 / d_max;
        let r_n = d1_n + d0_n - 2.0 * s_n;
        let den = s_n + r_n * xi_om;
        let y = if xi <= 0.0 {
            kn.y_knots[k]
        } else if eta <= 0.0 {
            kn.y_knots[k + 1]
        } else {
            // Compute both normalized output distances directly and reconstruct from the nearer
            // output knot, preventing cancellation at both ends (e.g. `d0=1, d1=1e200, x=0.75`
            // where `y ~= 4e-200` is near `y_k`, AND `d0=d1=1e200, x=-5e-201` near `y_{k+1}`).
            let num_lo = s_n * xi * xi + d0_n * xi_om;
            let num_hi = s_n * eta * eta + d1_n * xi_om;
            if num_hi < num_lo {
                let one_m_y_rel = (num_hi / den).clamp(0.0, 1.0);
                kn.y_knots[k + 1] - h * one_m_y_rel
            } else {
                let y_rel = (num_lo / den).clamp(0.0, 1.0);
                kn.y_knots[k] + h * y_rel
            }
        };
        let log_deriv = if xi <= 0.0 {
            d0.ln()
        } else if eta <= 0.0 {
            d1.ln()
        } else {
            let deriv_num = d1_n * xi * xi + 2.0 * s_n * xi_om + d0_n * eta * eta;
            2.0 * s.ln() - d_max.ln() + deriv_num.ln() - 2.0 * den.ln()
        };
        (y, log_deriv)
    } else {
        let y = if near_right {
            kn.y_knots[k + 1] - h * eta
        } else {
            kn.y_knots[k] + h * xi
        };
        (y, 0.0)
    };
    (y, log_deriv)
}

#[cfg(test)]
fn rqs_forward_1d(x: f64, raw: &[f64]) -> (f64, f64) {
    rqs_forward_1d_with(x, raw, RQS_BINS, RQS_BOUND)
}

#[inline]
fn rqs_forward_xi(xi: f64, s_n: f64, d0_n: f64, d1_n: f64) -> f64 {
    let xi_om = xi * (1.0 - xi);
    let num = s_n * xi * xi + d0_n * xi_om;
    let den = s_n + (d1_n + d0_n - 2.0 * s_n) * xi_om;
    (num / den).clamp(0.0, 1.0)
}

fn rqs_bisect_xi(dy_u: f64, s_n: f64, d0_n: f64, d1_n: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if rqs_forward_xi(mid, s_n, d0_n, d1_n) < dy_u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

/// Overflow-free, cancellation-free solver for the unique root `xi in [0, 1]` of the normalized
/// RQS bin forward map `y_rel(xi) = dy_u`, taking both normalized distances `dy_u = (y - y_k) / h`
/// and `one_m_y = (y_{k+1} - y) / h` directly so neither endpoint loses precision when `dy_u << 1`
/// or `one_m_y << 1`.
fn rqs_solve_bin_xi_dual(dy_u: f64, one_m_y: f64, s: f64, d0: f64, d1: f64) -> f64 {
    if dy_u <= 0.0 {
        return 0.0;
    }
    if one_m_y <= 0.0 {
        return 1.0;
    }
    // `y_rel(xi)` is homogeneous of degree 1 in `(s, d0, d1)`, so normalizing by `d_max`
    // leaves the root identically unchanged while keeping every coefficient in O(1) even for
    // `d_k = 1e300`.
    let d_max = s.abs().max(d0.abs()).max(d1.abs());
    if !d_max.is_finite() || d_max == 0.0 {
        return dy_u;
    }
    let s_n = s / d_max;
    let d0_n = d0 / d_max;
    let d1_n = d1 / d_max;
    // Group `one_m_y * d0_n - dy_u * d1_n` before adding the `s_n` terms so `s_n` is never
    // swamped by `d0_n + d1_n` when `d0, d1 >> s`.
    let diff = one_m_y * d0_n - dy_u * d1_n;
    let a = -diff + (one_m_y - dy_u) * s_n;
    let b = diff + 2.0 * dy_u * s_n;
    let c = -dy_u * s_n;

    let scale = a.abs().max(b.abs()).max(c.abs());
    if !scale.is_finite() || scale == 0.0 {
        return rqs_bisect_xi(dy_u, s_n, d0_n, d1_n);
    }
    let a_s = a / scale;
    let b_s = b / scale;
    let c_s = c / scale;
    let disc_sq = b_s * b_s - 4.0 * a_s * c_s;
    if !disc_sq.is_finite() {
        return rqs_bisect_xi(dy_u, s_n, d0_n, d1_n);
    }
    let sd = disc_sq.max(0.0).sqrt();

    // Because f(0) = c_s < 0 and f(1) = a_s + b_s + c_s > 0, the unique root in (0, 1) is
    // always the algebraic branch (-b_s + sd) / (2 a_s) == (-2 c_s) / (b_s + sd). Choose the
    // sign-matched Citardauq form with zero catastrophic cancellation.
    let xi_raw = if b_s >= 0.0 {
        let denom = b_s + sd;
        if denom > 0.0 {
            (-2.0 * c_s) / denom
        } else {
            return rqs_bisect_xi(dy_u, s_n, d0_n, d1_n);
        }
    } else if a_s.abs() > 1e-14 {
        (-b_s + sd) / (2.0 * a_s)
    } else if b_s.abs() > 0.0 {
        -c_s / b_s
    } else {
        return rqs_bisect_xi(dy_u, s_n, d0_n, d1_n);
    };

    if xi_raw.is_finite() {
        xi_raw.clamp(0.0, 1.0)
    } else {
        rqs_bisect_xi(dy_u, s_n, d0_n, d1_n)
    }
}

#[cfg(test)]
fn rqs_solve_bin_xi(dy_u: f64, s: f64, d0: f64, d1: f64) -> f64 {
    rqs_solve_bin_xi_dual(dy_u, 1.0 - dy_u, s, d0, d1)
}

/// Exact analytic inverse 1D monotonic RQS transform `y -> (x, log |dy/dx|)` via the
/// overflow-free, cancellation-free Citardauq quadratic formula.
fn rqs_inverse_1d_with(y: f64, raw: &[f64], n_bins: usize, bound: f64) -> (f64, f64) {
    if !(-bound..bound).contains(&y) {
        return (y, 0.0);
    }
    let kn = rqs_unpack_knots_with(raw, n_bins, bound);
    let k = rqs_find_bin(y, &kn.y_knots, n_bins);
    let w = kn.widths[k];
    let h = kn.heights[k];
    let s = h / w;
    let d0 = kn.derivs[k];
    let d1 = kn.derivs[k + 1];

    let dy_u = ((y - kn.y_knots[k]) / h).clamp(0.0, 1.0);
    let one_m_dy_u = ((kn.y_knots[k + 1] - y) / h).clamp(0.0, 1.0);

    // Choose the input reconstruction knot (`x_k` vs `x_{k+1}`) by comparing `y` against the
    // exact spline value at the input midpoint `xi = 0.5` without dividing (which can round
    // `y_rel_mid` to `1.0` when `d0 >> d1, s`):
    //   `dy_u / (dy_u + one_m_dy_u) > (s + d0) / (2s + d0 + d1)`
    //   <=> `dy_u * (s + d1) > one_m_dy_u * (s + d0)`
    // preserving full 53-bit precision across every asymmetric extreme derivative ratio.
    let d_max = s.abs().max(d0.abs()).max(d1.abs());
    let near_right_x = if d_max.is_finite() && d_max > 0.0 {
        let s_n = s / d_max;
        let d0_n = d0 / d_max;
        let d1_n = d1 / d_max;
        dy_u * (s_n + d1_n) > one_m_dy_u * (s_n + d0_n)
    } else {
        one_m_dy_u < dy_u
    };

    let (x, xi, eta) = if near_right_x {
        // Exact left-right RQS symmetry: `1 - y_rel(1 - eta; s, d0, d1) == y_rel(eta; s, d1, d0)`.
        let eta = rqs_solve_bin_xi_dual(one_m_dy_u, dy_u, s, d1, d0);
        let x = kn.x_knots[k + 1] - w * eta;
        (x, 1.0 - eta, eta)
    } else {
        let xi = rqs_solve_bin_xi_dual(dy_u, one_m_dy_u, s, d0, d1);
        let x = kn.x_knots[k] + w * xi;
        (x, xi, 1.0 - xi)
    };

    let log_deriv = if xi <= 0.0 {
        d0.ln()
    } else if eta <= 0.0 {
        d1.ln()
    } else {
        let d_max = s.abs().max(d0.abs()).max(d1.abs());
        let s_n = s / d_max;
        let d0_n = d0 / d_max;
        let d1_n = d1 / d_max;
        let r_n = d1_n + d0_n - 2.0 * s_n;
        let xi_om = xi * eta;
        let den_n = s_n + r_n * xi_om;
        let deriv_num_n = d1_n * xi * xi + 2.0 * s_n * xi_om + d0_n * eta * eta;
        2.0 * s.ln() - d_max.ln() + deriv_num_n.ln() - 2.0 * den_n.ln()
    };
    (x, log_deriv)
}

#[cfg(test)]
fn rqs_inverse_1d(y: f64, raw: &[f64]) -> (f64, f64) {
    rqs_inverse_1d_with(y, raw, RQS_BINS, RQS_BOUND)
}

/// Exact reverse-mode derivative of 1D RQS w.r.t. `x` (returned) and `raw[0..3*n_bins-1]`
/// (written into `d_raw`), given upstream `gy = dL/dy` and `g_ld = dL/d(log |dy/dx|)`.
fn rqs_backward_1d_with(
    x: f64,
    raw: &[f64],
    n_bins: usize,
    bound: f64,
    gy: f64,
    g_ld: f64,
    d_raw: &mut [f64],
) -> f64 {
    let n_params = rqs_params_per_dim(n_bins);
    if !(-bound..bound).contains(&x) {
        d_raw[..n_params].fill(0.0);
        return gy;
    }
    let kn = rqs_unpack_knots_with(raw, n_bins, bound);
    let k = rqs_find_bin(x, &kn.x_knots, n_bins);
    let w = kn.widths[k];
    let h = kn.heights[k];
    let s = h / w;
    let d0 = kn.derivs[k];
    let d1 = kn.derivs[k + 1];

    let xi = ((x - kn.x_knots[k]) / w).clamp(0.0, 1.0);
    let one_m_xi = 1.0 - xi;
    let xi_om = xi * one_m_xi;
    let r = d1 + d0 - 2.0 * s;

    let num = s * xi * xi + d0 * xi_om;
    let den = s + r * xi_om;
    let deriv_num = d1 * xi * xi + 2.0 * s * xi_om + d0 * one_m_xi * one_m_xi;

    // 1. Upstream partials on y = y_k + h * num / den and ld = 2 ln s + ln deriv_num - 2 ln den.
    let bar_yk = gy;
    let bar_h_direct = gy * (num / den);
    let bar_num = gy * (h / den);
    let bar_den = -gy * (h * num / (den * den)) - 2.0 * g_ld / den;
    let bar_dn = g_ld / deriv_num;
    let mut bar_s = 2.0 * g_ld / s;
    let mut bar_d0 = 0.0;
    let mut bar_d1 = 0.0;
    let mut bar_xi = 0.0;

    // 2. From deriv_num = d1 * xi^2 + 2 s * xi(1-xi) + d0 * (1-xi)^2.
    bar_d1 += bar_dn * (xi * xi);
    bar_d0 += bar_dn * (one_m_xi * one_m_xi);
    bar_s += bar_dn * (2.0 * xi_om);
    bar_xi += bar_dn * (2.0 * d1 * xi + 2.0 * s * (1.0 - 2.0 * xi) - 2.0 * d0 * one_m_xi);

    // 3. From den = s + (d1 + d0 - 2s) * xi(1-xi).
    bar_s += bar_den * (1.0 - 2.0 * xi_om);
    bar_d1 += bar_den * xi_om;
    bar_d0 += bar_den * xi_om;
    bar_xi += bar_den * r * (1.0 - 2.0 * xi);

    // 4. From num = s * xi^2 + d0 * xi(1-xi).
    bar_s += bar_num * (xi * xi);
    bar_d0 += bar_num * xi_om;
    bar_xi += bar_num * (2.0 * s * xi + d0 * (1.0 - 2.0 * xi));

    // 5. From s = h / w and xi = (x - x_k) / w.
    let dx = bar_xi / w;
    let bar_xk = -dx;
    let bar_hk = bar_h_direct + bar_s / w;
    let bar_wk = -bar_s * (h / (w * w)) - bar_xi * (xi / w);

    // 6. Softmax pullback for widths and heights.
    let w_avail = 2.0 * bound - (n_bins as f64) * RQS_MIN_BIN_WIDTH;
    let h_avail = 2.0 * bound - (n_bins as f64) * RQS_MIN_BIN_HEIGHT;
    let mut bar_pw = [0.0; RQS_MAX_BINS];
    let mut bar_ph = [0.0; RQS_MAX_BINS];
    for j in 0..k {
        bar_pw[j] = w_avail * bar_xk;
        bar_ph[j] = h_avail * bar_yk;
    }
    bar_pw[k] = w_avail * bar_wk;
    bar_ph[k] = h_avail * bar_hk;

    let mut dot_w = 0.0;
    let mut dot_h = 0.0;
    for j in 0..n_bins {
        dot_w += kn.p_w[j] * bar_pw[j];
        dot_h += kn.p_h[j] * bar_ph[j];
    }
    for j in 0..n_bins {
        d_raw[j] = kn.p_w[j] * (bar_pw[j] - dot_w);
        d_raw[n_bins + j] = kn.p_h[j] * (bar_ph[j] - dot_h);
    }

    // 7. Softplus pullback for interior knot derivatives d_1 .. d_{K-1}.
    let raw_d = &raw[2 * n_bins..n_params];
    let d_raw_d = &mut d_raw[2 * n_bins..n_params];
    d_raw_d.fill(0.0);
    let c_sp = rqs_sp_offset();
    if k >= 1 {
        d_raw_d[k - 1] += bar_d0 * sigmoid(raw_d[k - 1] + c_sp);
    }
    if k + 1 < n_bins {
        d_raw_d[k] += bar_d1 * sigmoid(raw_d[k] + c_sp);
    }

    dx
}

#[cfg(test)]
fn rqs_backward_1d(x: f64, raw: &[f64], gy: f64, g_ld: f64, d_raw: &mut [f64]) -> f64 {
    rqs_backward_1d_with(x, raw, RQS_BINS, RQS_BOUND, gy, g_ld, d_raw)
}

/// Hyperparameters for training [`CascadeFlow`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeFlowConfig {
    /// Number of coupling blocks (`2..=8`, default `6`).
    pub n_blocks: usize,
    /// Hidden width `H` of each coupling block's residual `SiLU` MLP (default `64`).
    pub hidden_dim: usize,
    /// Maximum training epochs (default `120`).
    pub max_epochs: usize,
    /// Mini-batch size for Adam updates (default `256`).
    pub batch_size: usize,
    /// Peak Adam learning rate (cosine-decayed to `0.05 * learning_rate`).
    pub learning_rate: f64,
    /// L2 weight decay coefficient on linear weight matrices.
    pub weight_decay: f64,
    /// Early-stopping patience in epochs on validation NLL.
    pub patience: usize,
    /// Fraction of training pairs held out for validation early stopping (`0.0..0.5`).
    pub val_fraction: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
    /// Use monotonic 1D Rational-Quadratic Spline (RQS) coupling instead of affine `RealNVP`
    /// (default `true`).
    #[serde(default = "default_use_rqs")]
    pub use_rqs: bool,
}

impl Default for CascadeFlowConfig {
    fn default() -> Self {
        Self {
            n_blocks: 6,
            hidden_dim: 64,
            max_epochs: 150,
            batch_size: 128,
            learning_rate: 2.5e-3,
            weight_decay: 1e-3,
            patience: 25,
            val_fraction: 0.10,
            seed: 42,
            use_rqs: true,
        }
    }
}

/// Training summary emitted alongside a fitted [`CascadeFlow`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeFlowSummary {
    /// Number of pairs used for gradient updates.
    pub n_train: usize,
    /// Number of held-out validation pairs.
    pub n_val: usize,
    /// Observation dimension `d_y`.
    pub d_y: usize,
    /// Parameter dimension `d_theta`.
    pub d_theta: usize,
    /// Number of affine coupling blocks.
    pub n_blocks: usize,
    /// Coupling MLP hidden width `H`.
    pub hidden_dim: usize,
    /// Total epochs executed before convergence or `max_epochs`.
    pub epochs_run: usize,
    /// Epoch index (1-based) achieving the best validation NLL.
    pub best_epoch: usize,
    /// Mean negative log-likelihood on the training split at the final epoch (standardized space).
    pub final_train_nll: f64,
    /// Best mean negative log-likelihood on the validation split (standardized space).
    pub best_val_nll: f64,
}

/// One conditional coupling block with optional fixed Haar-random orthogonal mixing `Q in O(d_theta)`
/// and a residual `SiLU` conditioning MLP.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct CouplingBlock {
    fixed_idx: Vec<usize>,
    trans_idx: Vec<usize>,
    /// Fixed Haar-random orthogonal rotation matrix `Q in O(d_theta)` stored row-major `[d_theta, d_theta]`.
    /// Empty means identity (`block_idx == 0` or `d_theta == 1`).
    #[serde(default)]
    rot: Vec<f64>,
    l0: LinearLayer,
    l1: LinearLayer,
    l_out: LinearLayer,
}

impl CouplingBlock {
    #[allow(clippy::too_many_arguments)]
    fn new(
        fixed_idx: Vec<usize>,
        trans_idx: Vec<usize>,
        d_theta: usize,
        block_idx: usize,
        d_ctx: usize,
        hidden_dim: usize,
        use_rqs: bool,
        use_haar_rot: bool,
        rng: &mut Substream,
    ) -> Self {
        let rot = if use_haar_rot && d_theta >= 2 && block_idx >= 1 {
            sample_haar_orthogonal(d_theta, rng)
        } else {
            Vec::new()
        };
        let in_dim = fixed_idx.len() + d_ctx;
        let out_dim = if use_rqs {
            RQS_PARAMS_PER_DIM * trans_idx.len()
        } else {
            2 * trans_idx.len()
        };
        let l0 = LinearLayer::new_xavier(in_dim, hidden_dim, 1.0, rng);
        let l1 = LinearLayer::new_xavier(hidden_dim, hidden_dim, 0.5, rng);
        let l_out = LinearLayer::new_xavier(hidden_dim, out_dim, 0.05, rng);
        Self {
            fixed_idx,
            trans_idx,
            rot,
            l0,
            l1,
            l_out,
        }
    }

    fn param_count(&self) -> usize {
        self.l0.param_count() + self.l1.param_count() + self.l_out.param_count()
    }
}

#[derive(Clone, Debug)]
struct CouplingBlockGrads {
    gw0: Vec<f64>,
    gb0: Vec<f64>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    gw_out: Vec<f64>,
    gb_out: Vec<f64>,
}

impl CouplingBlockGrads {
    fn zeros_like(b: &CouplingBlock) -> Self {
        Self {
            gw0: vec![0.0; b.l0.w.len()],
            gb0: vec![0.0; b.l0.b.len()],
            gw1: vec![0.0; b.l1.w.len()],
            gb1: vec![0.0; b.l1.b.len()],
            gw_out: vec![0.0; b.l_out.w.len()],
            gb_out: vec![0.0; b.l_out.b.len()],
        }
    }

    fn zero_out(&mut self) {
        self.gw0.fill(0.0);
        self.gb0.fill(0.0);
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gw_out.fill(0.0);
        self.gb_out.fill(0.0);
    }

    #[cfg(feature = "parallel")]
    fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.gw0.iter_mut().zip(other.gw0.iter()) {
            *a += b;
        }
        for (a, &b) in self.gb0.iter_mut().zip(other.gb0.iter()) {
            *a += b;
        }
        for (a, &b) in self.gw1.iter_mut().zip(other.gw1.iter()) {
            *a += b;
        }
        for (a, &b) in self.gb1.iter_mut().zip(other.gb1.iter()) {
            *a += b;
        }
        for (a, &b) in self.gw_out.iter_mut().zip(other.gw_out.iter()) {
            *a += b;
        }
        for (a, &b) in self.gb_out.iter_mut().zip(other.gb_out.iter()) {
            *a += b;
        }
    }

    fn l2_norm_sq(&self) -> f64 {
        let s = |v: &[f64]| -> f64 { v.iter().map(|&x| x * x).sum() };
        s(&self.gw0)
            + s(&self.gb0)
            + s(&self.gw1)
            + s(&self.gb1)
            + s(&self.gw_out)
            + s(&self.gb_out)
    }

    fn scale(&mut self, fac: f64) {
        for v in [
            &mut self.gw0,
            &mut self.gb0,
            &mut self.gw1,
            &mut self.gb1,
            &mut self.gw_out,
            &mut self.gb_out,
        ] {
            for x in v.iter_mut() {
                *x *= fac;
            }
        }
    }
}

#[derive(Clone, Debug)]
struct FlowGrads {
    blocks: Vec<CouplingBlockGrads>,
    loss_sum: f64,
}

impl FlowGrads {
    fn zeros_like(flow: &CascadeFlow) -> Self {
        Self {
            blocks: flow
                .blocks
                .iter()
                .map(CouplingBlockGrads::zeros_like)
                .collect(),
            loss_sum: 0.0,
        }
    }

    fn zero_out(&mut self) {
        for b in &mut self.blocks {
            b.zero_out();
        }
        self.loss_sum = 0.0;
    }

    #[cfg(feature = "parallel")]
    fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            a.add_assign(b);
        }
        self.loss_sum += other.loss_sum;
    }

    fn l2_norm_sq(&self) -> f64 {
        self.blocks.iter().map(CouplingBlockGrads::l2_norm_sq).sum()
    }

    fn scale(&mut self, fac: f64) {
        for b in &mut self.blocks {
            b.scale(fac);
        }
    }
}

/// Forward activations cached per coupling block for exact analytic backpropagation.
struct FlowBlockCache {
    u_in: Vec<f64>,
    inp: Vec<f64>,
    z0: Vec<f64>,
    h0: Vec<f64>,
    z1: Vec<f64>,
    h1: Vec<f64>,
    drop0: Vec<f64>,
    drop1: Vec<f64>,
    out: Vec<f64>,
}

struct FlowScratch {
    caches: Vec<FlowBlockCache>,
    u_cur: Vec<f64>,
    rot_tmp: Vec<f64>,
}

impl FlowScratch {
    fn new(flow: &CascadeFlow) -> Self {
        let d = flow.d_theta;
        let h = flow.hidden_dim;
        let caches = flow
            .blocks
            .iter()
            .map(|b| FlowBlockCache {
                u_in: vec![0.0; d],
                inp: vec![0.0; b.l0.in_dim],
                z0: vec![0.0; h],
                h0: vec![0.0; h],
                z1: vec![0.0; h],
                h1: vec![0.0; h],
                drop0: Vec::new(),
                drop1: Vec::new(),
                out: vec![0.0; b.l_out.out_dim],
            })
            .collect();
        Self {
            caches,
            u_cur: vec![0.0; d],
            rot_tmp: vec![0.0; d],
        }
    }
}

/// Compact L2-cache-resident scratch buffer for batched inference (`log_density_batch` and
/// `inverse_sample_batch`), avoiding allocation of per-block training backpropagation caches.
struct FlowInferScratch {
    u_cur: Vec<f64>,
    u_in: Vec<f64>,
    inp: Vec<f64>,
    z0: Vec<f64>,
    h0: Vec<f64>,
    z1: Vec<f64>,
    h1: Vec<f64>,
    out: Vec<f64>,
    log_det: Vec<f64>,
}

impl FlowInferScratch {
    fn new(flow: &CascadeFlow, max_b: usize) -> Self {
        let b = max_b.max(1);
        let d = flow.d_theta;
        let h = flow.hidden_dim;
        let max_in = flow
            .blocks
            .iter()
            .map(|blk| blk.l0.in_dim)
            .max()
            .unwrap_or(1);
        let max_out = flow
            .blocks
            .iter()
            .map(|blk| blk.l_out.out_dim)
            .max()
            .unwrap_or(2);
        Self {
            u_cur: vec![0.0; b * d],
            u_in: vec![0.0; b * d],
            inp: vec![0.0; b * max_in],
            z0: vec![0.0; b * h],
            h0: vec![0.0; b * h],
            z1: vec![0.0; b * h],
            h1: vec![0.0; b * h],
            out: vec![0.0; b * max_out],
            log_det: vec![0.0; b],
        }
    }

    fn ensure_batch(&mut self, flow: &CascadeFlow, b: usize) {
        if self.log_det.len() >= b {
            return;
        }
        let d = flow.d_theta;
        let h = flow.hidden_dim;
        let max_in = flow
            .blocks
            .iter()
            .map(|blk| blk.l0.in_dim)
            .max()
            .unwrap_or(1);
        let max_out = flow
            .blocks
            .iter()
            .map(|blk| blk.l_out.out_dim)
            .max()
            .unwrap_or(2);
        self.u_cur.resize(b * d, 0.0);
        self.u_in.resize(b * d, 0.0);
        self.inp.resize(b * max_in, 0.0);
        self.z0.resize(b * h, 0.0);
        self.h0.resize(b * h, 0.0);
        self.z1.resize(b * h, 0.0);
        self.h1.resize(b * h, 0.0);
        self.out.resize(b * max_out, 0.0);
        self.log_det.resize(b, 0.0);
    }
}

/// Reusable mini-batch GEMM scratch buffers for [`CascadeFlow::forward_backward_batch`].
struct FlowBatchScratch {
    caches: Vec<FlowBlockCache>,
    ctx_buf: Vec<f64>,
    u_cur: Vec<f64>,
    log_det: Vec<f64>,
    valid: Vec<bool>,
    du: Vec<f64>,
    du_prev: Vec<f64>,
    d_out: Vec<f64>,
    dh1: Vec<f64>,
    dz1: Vec<f64>,
    dh0: Vec<f64>,
    dz0: Vec<f64>,
    d_inp: Vec<f64>,
}

impl FlowBatchScratch {
    fn new(flow: &CascadeFlow, max_b: usize) -> Self {
        let d = flow.d_theta;
        let d_ctx = 2 * flow.d_y;
        let h = flow.hidden_dim;
        let max_in = flow.blocks.iter().map(|b| b.l0.in_dim).max().unwrap_or(1);
        let max_out = flow
            .blocks
            .iter()
            .map(|b| b.l_out.out_dim)
            .max()
            .unwrap_or(2);
        let caches = flow
            .blocks
            .iter()
            .map(|b| FlowBlockCache {
                u_in: vec![0.0; max_b * d],
                inp: vec![0.0; max_b * b.l0.in_dim],
                z0: vec![0.0; max_b * h],
                h0: vec![0.0; max_b * h],
                z1: vec![0.0; max_b * h],
                h1: vec![0.0; max_b * h],
                drop0: vec![1.0; max_b * h],
                drop1: vec![1.0; max_b * h],
                out: vec![0.0; max_b * b.l_out.out_dim],
            })
            .collect();
        Self {
            caches,
            ctx_buf: vec![0.0; max_b * d_ctx],
            u_cur: vec![0.0; max_b * d],
            log_det: vec![0.0; max_b],
            valid: vec![false; max_b],
            du: vec![0.0; max_b * d],
            du_prev: vec![0.0; max_b * d],
            d_out: vec![0.0; max_b * max_out],
            dh1: vec![0.0; max_b * h],
            dz1: vec![0.0; max_b * h],
            dh0: vec![0.0; max_b * h],
            dz0: vec![0.0; max_b * h],
            d_inp: vec![0.0; max_b * max_in],
        }
    }

    fn ensure_batch(&mut self, flow: &CascadeFlow, b: usize) {
        if self.log_det.len() >= b {
            return;
        }
        let d = flow.d_theta;
        let d_ctx = 2 * flow.d_y;
        let h = flow.hidden_dim;
        let max_in = flow
            .blocks
            .iter()
            .map(|blk| blk.l0.in_dim)
            .max()
            .unwrap_or(1);
        let max_out = flow
            .blocks
            .iter()
            .map(|blk| blk.l_out.out_dim)
            .max()
            .unwrap_or(2);
        for (cache, blk) in self.caches.iter_mut().zip(flow.blocks.iter()) {
            cache.u_in.resize(b * d, 0.0);
            cache.inp.resize(b * blk.l0.in_dim, 0.0);
            cache.z0.resize(b * h, 0.0);
            cache.h0.resize(b * h, 0.0);
            cache.z1.resize(b * h, 0.0);
            cache.h1.resize(b * h, 0.0);
            cache.drop0.resize(b * h, 1.0);
            cache.drop1.resize(b * h, 1.0);
            cache.out.resize(b * blk.l_out.out_dim, 0.0);
        }
        self.ctx_buf.resize(b * d_ctx, 0.0);
        self.u_cur.resize(b * d, 0.0);
        self.log_det.resize(b, 0.0);
        self.valid.resize(b, false);
        self.du.resize(b * d, 0.0);
        self.du_prev.resize(b * d, 0.0);
        self.d_out.resize(b * max_out, 0.0);
        self.dh1.resize(b * h, 0.0);
        self.dz1.resize(b * h, 0.0);
        self.dh0.resize(b * h, 0.0);
        self.dz0.resize(b * h, 0.0);
        self.d_inp.resize(b * max_in, 0.0);
    }
}

const fn default_inferred_rqs_bins() -> usize {
    usize::MAX
}

const fn default_legacy_rqs_bound() -> f64 {
    LEGACY_RQS_BOUND
}

#[derive(Deserialize)]
struct CascadeFlowWire {
    d_y: usize,
    d_theta: usize,
    n_blocks: usize,
    hidden_dim: usize,
    #[serde(default)]
    use_rqs: bool,
    #[serde(default = "default_inferred_rqs_bins")]
    rqs_bins: usize,
    #[serde(default = "default_legacy_rqs_bound")]
    rqs_bound: f64,
    mu_y: Vec<f64>,
    sd_y: Vec<f64>,
    mu_th: Vec<f64>,
    sd_th: Vec<f64>,
    log_det_sd_th: f64,
    blocks: Vec<CouplingBlock>,
}

fn validate_orthogonal_rotation(rot: &[f64], d: usize, b_idx: usize) -> Result<(), String> {
    if rot.is_empty() {
        return Ok(());
    }
    if rot.len() != d * d {
        return Err(format!(
            "CascadeFlow block {b_idx} rotation length mismatch: {}",
            rot.len()
        ));
    }
    if !rot.iter().all(|v| v.is_finite()) {
        return Err(format!(
            "CascadeFlow block {b_idx} rotation contains non-finite entries"
        ));
    }
    for i in 0..d {
        for j in 0..d {
            let mut dot = 0.0;
            for k in 0..d {
                dot += rot[k * d + i] * rot[k * d + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            if !dot.is_finite() || (dot - target).abs() > 1e-6 {
                return Err(format!(
                    "CascadeFlow block {b_idx} rotation is not orthogonal: (Q^T Q)[{i},{j}]={dot}"
                ));
            }
        }
    }
    Ok(())
}

impl TryFrom<CascadeFlowWire> for CascadeFlow {
    type Error = String;

    #[allow(clippy::too_many_lines)]
    fn try_from(wire: CascadeFlowWire) -> Result<Self, Self::Error> {
        if wire.d_y == 0 || wire.d_theta == 0 || wire.hidden_dim == 0 {
            return Err("CascadeFlow dimensions must be positive".to_owned());
        }
        if wire.blocks.len() != wire.n_blocks {
            return Err(format!(
                "CascadeFlow block count mismatch: n_blocks={}, blocks.len()={}",
                wire.n_blocks,
                wire.blocks.len()
            ));
        }
        if wire.mu_y.len() != wire.d_y
            || wire.sd_y.len() != wire.d_y
            || wire.mu_th.len() != wire.d_theta
            || wire.sd_th.len() != wire.d_theta
        {
            return Err("CascadeFlow standardization vector length mismatch".to_owned());
        }
        if !wire.mu_y.iter().all(|v| v.is_finite())
            || !wire.mu_th.iter().all(|v| v.is_finite())
            || !wire.sd_y.iter().all(|v| v.is_finite() && *v > 0.0)
            || !wire.sd_th.iter().all(|v| v.is_finite() && *v > 0.0)
            || !wire.log_det_sd_th.is_finite()
        {
            return Err(
                "CascadeFlow standardization parameters must be finite and positive".to_owned(),
            );
        }
        let rqs_bins = if wire.rqs_bins == usize::MAX {
            if wire.use_rqs {
                if let Some(first) = wire.blocks.first() {
                    let n_tr = first.trans_idx.len();
                    if n_tr == 0 || !first.l_out.out_dim.is_multiple_of(n_tr) {
                        return Err(
                            "CascadeFlow block 0 l_out.out_dim is not divisible by trans_idx.len()"
                                .to_owned(),
                        );
                    }
                    let per_dim = first.l_out.out_dim / n_tr;
                    let Some(per_dim_plus_one) = per_dim.checked_add(1) else {
                        return Err(format!(
                            "CascadeFlow block 0 RQS output width {per_dim} overflows 3K-1"
                        ));
                    };
                    if !per_dim_plus_one.is_multiple_of(3) {
                        return Err(format!(
                            "CascadeFlow block 0 RQS output width {per_dim} is not 3K-1"
                        ));
                    }
                    per_dim_plus_one / 3
                } else {
                    LEGACY_RQS_BINS
                }
            } else {
                RQS_BINS
            }
        } else {
            wire.rqs_bins
        };
        let rqs_bound = wire.rqs_bound;
        if wire.use_rqs {
            if !(2..=RQS_MAX_BINS).contains(&rqs_bins) {
                return Err(format!(
                    "CascadeFlow rqs_bins={rqs_bins} out of supported range 2..={RQS_MAX_BINS}"
                ));
            }
            let min_span = (rqs_bins as f64) * RQS_MIN_BIN_WIDTH.max(RQS_MIN_BIN_HEIGHT);
            let span = 2.0 * rqs_bound;
            if !rqs_bound.is_finite()
                || !span.is_finite()
                || rqs_bound <= 0.0
                || rqs_bound > RQS_MAX_BOUND
                || span <= min_span
            {
                return Err(format!(
                    "CascadeFlow rqs_bound={rqs_bound} invalid for rqs_bins={rqs_bins}"
                ));
            }
        }
        let d_ctx = 2 * wire.d_y;
        let h = wire.hidden_dim;
        for (b_idx, blk) in wire.blocks.iter().enumerate() {
            if blk.trans_idx.is_empty()
                || blk.fixed_idx.iter().any(|&i| i >= wire.d_theta)
                || blk.trans_idx.iter().any(|&i| i >= wire.d_theta)
            {
                return Err(format!(
                    "CascadeFlow block {b_idx} has invalid coupling indices"
                ));
            }
            validate_orthogonal_rotation(&blk.rot, wire.d_theta, b_idx)?;
            let expected_in = blk.fixed_idx.len() + d_ctx;
            if blk.l0.in_dim != expected_in
                || blk.l0.out_dim != h
                || blk.l0.w.len() != expected_in * h
                || blk.l0.b.len() != h
                || !blk.l0.w.iter().all(|v| v.is_finite())
                || !blk.l0.b.iter().all(|v| v.is_finite())
            {
                return Err(format!(
                    "CascadeFlow block {b_idx} l0 shape or values invalid"
                ));
            }
            if blk.l1.in_dim != h
                || blk.l1.out_dim != h
                || blk.l1.w.len() != h * h
                || blk.l1.b.len() != h
                || !blk.l1.w.iter().all(|v| v.is_finite())
                || !blk.l1.b.iter().all(|v| v.is_finite())
            {
                return Err(format!(
                    "CascadeFlow block {b_idx} l1 shape or values invalid"
                ));
            }
            let expected_out = if wire.use_rqs {
                rqs_params_per_dim(rqs_bins) * blk.trans_idx.len()
            } else {
                2 * blk.trans_idx.len()
            };
            if blk.l_out.in_dim != h
                || blk.l_out.out_dim != expected_out
                || blk.l_out.w.len() != h * expected_out
                || blk.l_out.b.len() != expected_out
                || !blk.l_out.w.iter().all(|v| v.is_finite())
                || !blk.l_out.b.iter().all(|v| v.is_finite())
            {
                return Err(format!(
                    "CascadeFlow block {b_idx} l_out shape or values invalid: expected out_dim={expected_out}, got {}",
                    blk.l_out.out_dim
                ));
            }
        }
        Ok(Self {
            d_y: wire.d_y,
            d_theta: wire.d_theta,
            n_blocks: wire.n_blocks,
            hidden_dim: wire.hidden_dim,
            use_rqs: wire.use_rqs,
            rqs_bins,
            rqs_bound,
            mu_y: wire.mu_y,
            sd_y: wire.sd_y,
            mu_th: wire.mu_th,
            sd_th: wire.sd_th,
            log_det_sd_th: wire.log_det_sd_th,
            blocks: wire.blocks,
        })
    }
}

/// Fitted conditional `RealNVP` affine coupling normalizing flow (`CascadeFlow`).
///
/// Maps standardized parameters `theta_std` bijectively to `z ~ N(0, I)` conditioned on
/// context features `x = [y_std, signed_log1p(y_std)]` with exact analytic forward, inverse,
/// and log-det Jacobian. 100% WASM-clean.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "CascadeFlowWire")]
pub struct CascadeFlow {
    d_y: usize,
    d_theta: usize,
    n_blocks: usize,
    hidden_dim: usize,
    #[serde(default)]
    use_rqs: bool,
    rqs_bins: usize,
    rqs_bound: f64,
    mu_y: Vec<f64>,
    sd_y: Vec<f64>,
    mu_th: Vec<f64>,
    sd_th: Vec<f64>,
    log_det_sd_th: f64,
    blocks: Vec<CouplingBlock>,
}

fn build_coupling_mask(d_theta: usize, block_idx: usize) -> (Vec<usize>, Vec<usize>) {
    if d_theta == 1 {
        return (Vec::new(), vec![0]);
    }
    let mut fixed = Vec::with_capacity(d_theta);
    let mut trans = Vec::with_capacity(d_theta);
    let half = d_theta / 2;
    if d_theta >= 4 {
        // 6-pattern coordinate permutation/partition schedule so every pair of coordinates
        // interacts across 6 coupling blocks.
        let shift = block_idx % d_theta;
        for j in 0..d_theta {
            let jp = (j + shift) % d_theta;
            let is_fixed = match block_idx % 6 {
                0 => jp.is_multiple_of(2),
                1 => !jp.is_multiple_of(2),
                2 => jp < half,
                3 => jp >= half,
                4 => (jp / 2).is_multiple_of(2),
                _ => !(jp / 2).is_multiple_of(2),
            };
            if is_fixed {
                fixed.push(j);
            } else {
                trans.push(j);
            }
        }
    } else {
        for j in 0..d_theta {
            let is_fixed = match block_idx % 4 {
                0 => j.is_multiple_of(2),
                1 => !j.is_multiple_of(2),
                2 => j < half,
                _ => j >= half,
            };
            if is_fixed {
                fixed.push(j);
            } else {
                trans.push(j);
            }
        }
    }
    if trans.is_empty() {
        if let Some(last) = fixed.pop() {
            trans.push(last);
        }
    } else if fixed.is_empty()
        && let Some(last) = trans.pop()
    {
        fixed.push(last);
    }
    (fixed, trans)
}

impl CascadeFlow {
    /// Dimension of observation input `y`.
    #[inline]
    #[must_use]
    pub const fn d_y(&self) -> usize {
        self.d_y
    }

    /// Dimension of parameter vector `theta`.
    #[inline]
    #[must_use]
    pub const fn d_theta(&self) -> usize {
        self.d_theta
    }

    /// Number of coupling blocks.
    #[inline]
    #[must_use]
    pub const fn n_blocks(&self) -> usize {
        self.n_blocks
    }

    /// Whether this flow uses Rational-Quadratic Spline (RQS) coupling (`true`) or affine `RealNVP` (`false`).
    #[inline]
    #[must_use]
    pub const fn use_rqs(&self) -> bool {
        self.use_rqs
    }

    /// Log determinant of parameter standardization scales `sum_j ln(sd_theta[j])`.
    #[inline]
    #[must_use]
    pub const fn log_det_sd_th(&self) -> f64 {
        self.log_det_sd_th
    }

    fn encode_y(&self, y: &[f64], out: &mut [f64]) {
        let d = self.d_y;
        for j in 0..d {
            let ys = (y[j] - self.mu_y[j]) / self.sd_y[j];
            out[j] = ys;
            out[d + j] = signed_log1p(ys);
        }
    }

    /// Forward pass `theta_std -> z` returning standardized-space `log q_std(theta_std | ctx)`.
    fn forward_std_cached(&self, ctx: &[f64], theta_std: &[f64], ws: &mut FlowScratch) -> f64 {
        let d = self.d_theta;
        let h = self.hidden_dim;
        ws.u_cur.copy_from_slice(theta_std);
        let mut log_det = 0.0;

        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let cache = &mut ws.caches[b_idx];
            apply_rot(&blk.rot, d, &ws.u_cur, &mut cache.u_in);
            ws.u_cur.copy_from_slice(&cache.u_in);
            let n_fix = blk.fixed_idx.len();
            for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                cache.inp[k] = cache.u_in[fi];
            }
            cache.inp[n_fix..n_fix + ctx.len()].copy_from_slice(ctx);

            blk.l0.forward(&cache.inp, &mut cache.z0);
            for i in 0..h {
                cache.h0[i] = silu(cache.z0[i]);
            }
            blk.l1.forward(&cache.h0, &mut cache.z1);
            for i in 0..h {
                cache.h1[i] = cache.h0[i] + silu(cache.z1[i]);
            }
            blk.l_out.forward(&cache.h1, &mut cache.out);

            let n_tr = blk.trans_idx.len();
            if self.use_rqs {
                let stride = rqs_params_per_dim(self.rqs_bins);
                for (k, &ti) in blk.trans_idx.iter().enumerate() {
                    let raw = &cache.out[k * stride..(k + 1) * stride];
                    let (y_val, ld) =
                        rqs_forward_1d_with(cache.u_in[ti], raw, self.rqs_bins, self.rqs_bound);
                    ws.u_cur[ti] = y_val;
                    log_det += ld;
                }
            } else {
                for (k, &ti) in blk.trans_idx.iter().enumerate() {
                    let s_raw = cache.out[k];
                    let s_clamped = FLOW_LOG_SCALE_BOUND * (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                    let t_k = cache.out[n_tr + k];
                    ws.u_cur[ti] = cache.u_in[ti] * s_clamped.exp() + t_k;
                    log_det += s_clamped;
                }
            }
        }

        let quad: f64 = ws.u_cur.iter().map(|&z| z * z).sum();
        -(self.d_theta as f64) * HALF_LN_2PI - 0.5 * quad + log_det
    }

    /// Batched GEMM evaluation of mean standardized-space validation NLL.
    fn val_nll_batch(
        &self,
        val_x: &[f64],
        val_t: &[f64],
        n_val: usize,
        chunk_size: usize,
        bws: &mut FlowBatchScratch,
    ) -> f64 {
        let d_ctx = 2 * self.d_y;
        let d = self.d_theta;
        let h = self.hidden_dim;
        let const_norm = -(d as f64) * HALF_LN_2PI;
        let mut val_loss = 0.0;
        let mut start = 0_usize;
        while start < n_val {
            let b = (start + chunk_size).min(n_val) - start;
            bws.ensure_batch(self, b);
            bws.u_cur[..b * d].copy_from_slice(&val_t[start * d..(start + b) * d]);
            bws.log_det[..b].fill(0.0);
            let bh = b * h;
            for (b_idx, blk) in self.blocks.iter().enumerate() {
                let cache = &mut bws.caches[b_idx];
                for row in 0..b {
                    apply_rot(
                        &blk.rot,
                        d,
                        &bws.u_cur[row * d..(row + 1) * d],
                        &mut cache.u_in[row * d..(row + 1) * d],
                    );
                }
                bws.u_cur[..b * d].copy_from_slice(&cache.u_in[..b * d]);
                let n_fix = blk.fixed_idx.len();
                let in_dim = blk.l0.in_dim;
                let n_tr = blk.trans_idx.len();
                let out_dim = blk.l_out.out_dim;

                for row in 0..b {
                    let u_row = &cache.u_in[row * d..(row + 1) * d];
                    let inp_row = &mut cache.inp[row * in_dim..(row + 1) * in_dim];
                    for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                        inp_row[k] = u_row[fi];
                    }
                    inp_row[n_fix..n_fix + d_ctx]
                        .copy_from_slice(&val_x[(start + row) * d_ctx..(start + row + 1) * d_ctx]);
                }

                blk.l0.forward_batch(&cache.inp, b, &mut cache.z0);
                for i in 0..bh {
                    cache.h0[i] = silu(cache.z0[i]);
                }
                blk.l1.forward_batch(&cache.h0, b, &mut cache.z1);
                for i in 0..bh {
                    cache.h1[i] = cache.h0[i] + silu(cache.z1[i]);
                }
                blk.l_out.forward_batch(&cache.h1, b, &mut cache.out);

                for row in 0..b {
                    let out_row = &cache.out[row * out_dim..(row + 1) * out_dim];
                    let u_in_row = &cache.u_in[row * d..(row + 1) * d];
                    let u_cur_row = &mut bws.u_cur[row * d..(row + 1) * d];
                    let mut ld = 0.0;
                    if self.use_rqs {
                        let stride = rqs_params_per_dim(self.rqs_bins);
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let raw = &out_row[k * stride..(k + 1) * stride];
                            let (y_val, ld_k) = rqs_forward_1d_with(
                                u_in_row[ti],
                                raw,
                                self.rqs_bins,
                                self.rqs_bound,
                            );
                            u_cur_row[ti] = y_val;
                            ld += ld_k;
                        }
                    } else {
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let s_raw = out_row[k];
                            let s_clamped =
                                FLOW_LOG_SCALE_BOUND * (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                            let t_k = out_row[n_tr + k];
                            u_cur_row[ti] = u_in_row[ti] * s_clamped.exp() + t_k;
                            ld += s_clamped;
                        }
                    }
                    bws.log_det[row] += ld;
                }
            }
            for row in 0..b {
                let u_row = &bws.u_cur[row * d..(row + 1) * d];
                let quad: f64 = u_row.iter().map(|&z| z * z).sum();
                let log_q = const_norm - 0.5 * quad + bws.log_det[row];
                val_loss -= log_q;
            }
            start += b;
        }
        val_loss / (n_val as f64)
    }

    /// Mini-batch GEMM forward + backward pass over `indices`, reusing `bws` across batches.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn forward_backward_batch(
        &self,
        tr_x: &[f64],
        tr_t: &[f64],
        indices: &[usize],
        hidden_drop: f64,
        mut reg_rng: Option<&mut Substream>,
        bws: &mut FlowBatchScratch,
        grads: &mut FlowGrads,
    ) {
        let b = indices.len();
        if b == 0 {
            return;
        }
        let d_ctx = 2 * self.d_y;
        let d = self.d_theta;
        let h = self.hidden_dim;
        bws.ensure_batch(self, b);

        // Initialize u_cur = theta_std[indices] and gather per-sample contexts.
        for (row, &s_idx) in indices.iter().enumerate() {
            bws.u_cur[row * d..(row + 1) * d].copy_from_slice(&tr_t[s_idx * d..(s_idx + 1) * d]);
            bws.ctx_buf[row * d_ctx..(row + 1) * d_ctx]
                .copy_from_slice(&tr_x[s_idx * d_ctx..(s_idx + 1) * d_ctx]);
        }
        bws.log_det[..b].fill(0.0);
        let use_drop = hidden_drop > 0.0 && reg_rng.is_some();
        let drop_scale = if use_drop {
            1.0 / (1.0 - hidden_drop)
        } else {
            1.0
        };

        let bh = b * h;
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let cache = &mut bws.caches[b_idx];
            for row in 0..b {
                apply_rot(
                    &blk.rot,
                    d,
                    &bws.u_cur[row * d..(row + 1) * d],
                    &mut cache.u_in[row * d..(row + 1) * d],
                );
            }
            bws.u_cur[..b * d].copy_from_slice(&cache.u_in[..b * d]);
            let n_fix = blk.fixed_idx.len();
            let in_dim = blk.l0.in_dim;
            let n_tr = blk.trans_idx.len();
            let out_dim = blk.l_out.out_dim;

            for row in 0..b {
                let u_row = &cache.u_in[row * d..(row + 1) * d];
                let inp_row = &mut cache.inp[row * in_dim..(row + 1) * in_dim];
                for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                    inp_row[k] = u_row[fi];
                }
                inp_row[n_fix..n_fix + d_ctx]
                    .copy_from_slice(&bws.ctx_buf[row * d_ctx..(row + 1) * d_ctx]);
            }

            if let Some(rng) = reg_rng.as_deref_mut()
                && hidden_drop > 0.0
            {
                for i in 0..bh {
                    cache.drop0[i] = if rng.uniform_f64() >= hidden_drop {
                        drop_scale
                    } else {
                        0.0
                    };
                    cache.drop1[i] = if rng.uniform_f64() >= hidden_drop {
                        drop_scale
                    } else {
                        0.0
                    };
                }
            }

            blk.l0.forward_batch(&cache.inp, b, &mut cache.z0);
            if use_drop {
                for i in 0..bh {
                    cache.h0[i] = silu(cache.z0[i]) * cache.drop0[i];
                }
            } else {
                for i in 0..bh {
                    cache.h0[i] = silu(cache.z0[i]);
                }
            }
            blk.l1.forward_batch(&cache.h0, b, &mut cache.z1);
            if use_drop {
                for i in 0..bh {
                    cache.h1[i] = cache.h0[i] + silu(cache.z1[i]) * cache.drop1[i];
                }
            } else {
                for i in 0..bh {
                    cache.h1[i] = cache.h0[i] + silu(cache.z1[i]);
                }
            }
            blk.l_out.forward_batch(&cache.h1, b, &mut cache.out);

            for row in 0..b {
                let out_row = &cache.out[row * out_dim..(row + 1) * out_dim];
                let u_in_row = &cache.u_in[row * d..(row + 1) * d];
                let u_cur_row = &mut bws.u_cur[row * d..(row + 1) * d];
                let mut ld = 0.0;
                if self.use_rqs {
                    let stride = rqs_params_per_dim(self.rqs_bins);
                    for (k, &ti) in blk.trans_idx.iter().enumerate() {
                        let raw = &out_row[k * stride..(k + 1) * stride];
                        let (y_val, ld_k) =
                            rqs_forward_1d_with(u_in_row[ti], raw, self.rqs_bins, self.rqs_bound);
                        u_cur_row[ti] = y_val;
                        ld += ld_k;
                    }
                } else {
                    for (k, &ti) in blk.trans_idx.iter().enumerate() {
                        let s_raw = out_row[k];
                        let s_clamped =
                            FLOW_LOG_SCALE_BOUND * (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                        let t_k = out_row[n_tr + k];
                        u_cur_row[ti] = u_in_row[ti] * s_clamped.exp() + t_k;
                        ld += s_clamped;
                    }
                }
                bws.log_det[row] += ld;
            }
        }

        // Loss & base dL / dz = z (zero gradient for non-finite samples).
        let const_norm = -(d as f64) * HALF_LN_2PI;
        for row in 0..b {
            let u_row = &bws.u_cur[row * d..(row + 1) * d];
            let quad: f64 = u_row.iter().map(|&z| z * z).sum();
            let log_q = const_norm - 0.5 * quad + bws.log_det[row];
            let du_row = &mut bws.du[row * d..(row + 1) * d];
            if log_q.is_finite() {
                grads.loss_sum -= log_q;
                du_row.copy_from_slice(u_row);
                bws.valid[row] = true;
            } else {
                du_row.fill(0.0);
                bws.valid[row] = false;
            }
        }

        // Reverse through coupling blocks with batched GEMM backward.
        for b_idx in (0..self.blocks.len()).rev() {
            let blk = &self.blocks[b_idx];
            let cache = &bws.caches[b_idx];
            let bg = &mut grads.blocks[b_idx];
            let n_tr = blk.trans_idx.len();
            let out_dim = blk.l_out.out_dim;
            let in_dim = blk.l0.in_dim;

            bws.du_prev[..b * d].copy_from_slice(&bws.du[..b * d]);
            for row in 0..b {
                let d_out_row = &mut bws.d_out[row * out_dim..(row + 1) * out_dim];
                if !bws.valid[row] {
                    d_out_row.fill(0.0);
                    continue;
                }
                let out_row = &cache.out[row * out_dim..(row + 1) * out_dim];
                let u_in_row = &cache.u_in[row * d..(row + 1) * d];
                let du_row = &bws.du[row * d..(row + 1) * d];
                let du_prev_row = &mut bws.du_prev[row * d..(row + 1) * d];
                if self.use_rqs {
                    let stride = rqs_params_per_dim(self.rqs_bins);
                    for (k, &ti) in blk.trans_idx.iter().enumerate() {
                        let off = k * stride;
                        let raw = &out_row[off..off + stride];
                        let d_raw = &mut d_out_row[off..off + stride];
                        du_prev_row[ti] = rqs_backward_1d_with(
                            u_in_row[ti],
                            raw,
                            self.rqs_bins,
                            self.rqs_bound,
                            du_row[ti],
                            -1.0,
                            d_raw,
                        );
                    }
                } else {
                    for (k, &ti) in blk.trans_idx.iter().enumerate() {
                        let s_raw = out_row[k];
                        let th = (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                        let s_clamped = FLOW_LOG_SCALE_BOUND * th;
                        let exp_s = s_clamped.exp();
                        let du_k = du_row[ti];
                        let ds_clamped = du_k * (u_in_row[ti] * exp_s) - 1.0;
                        d_out_row[k] = ds_clamped * (1.0 - th * th);
                        d_out_row[n_tr + k] = du_k;
                        du_prev_row[ti] = du_k * exp_s;
                    }
                }
            }

            blk.l_out.backward_batch_accum(
                &cache.h1,
                &bws.d_out,
                b,
                &mut bg.gw_out,
                &mut bg.gb_out,
                &mut bws.dh1,
            );
            if use_drop {
                for i in 0..bh {
                    bws.dz1[i] = bws.dh1[i] * cache.drop1[i] * silu_deriv(cache.z1[i]);
                }
            } else {
                for i in 0..bh {
                    bws.dz1[i] = bws.dh1[i] * silu_deriv(cache.z1[i]);
                }
            }
            blk.l1.backward_batch_accum(
                &cache.h0,
                &bws.dz1,
                b,
                &mut bg.gw1,
                &mut bg.gb1,
                &mut bws.dh0,
            );
            if use_drop {
                for i in 0..bh {
                    bws.dh0[i] += bws.dh1[i];
                    bws.dz0[i] = bws.dh0[i] * cache.drop0[i] * silu_deriv(cache.z0[i]);
                }
            } else {
                for i in 0..bh {
                    bws.dh0[i] += bws.dh1[i];
                    bws.dz0[i] = bws.dh0[i] * silu_deriv(cache.z0[i]);
                }
            }
            blk.l0.backward_batch_accum(
                &cache.inp,
                &bws.dz0,
                b,
                &mut bg.gw0,
                &mut bg.gb0,
                &mut bws.d_inp,
            );

            for row in 0..b {
                if !bws.valid[row] {
                    continue;
                }
                let d_inp_row = &bws.d_inp[row * in_dim..(row + 1) * in_dim];
                let du_prev_row = &mut bws.du_prev[row * d..(row + 1) * d];
                for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                    du_prev_row[fi] += d_inp_row[k];
                }
            }
            for row in 0..b {
                apply_rot_t(
                    &blk.rot,
                    d,
                    &bws.du_prev[row * d..(row + 1) * d],
                    &mut bws.du[row * d..(row + 1) * d],
                );
            }
        }
    }

    fn adam_step(&mut self, adam: &mut AdamState, grads: &FlowGrads, lr: f64, wd: f64) {
        adam.t += 1;
        let t_i = adam.t as i32;
        let bc1 = 1.0 - 0.9_f64.powi(t_i);
        let bc2 = 1.0 - 0.999_f64.powi(t_i);
        let mut off = 0_usize;

        for (blk, bg) in self.blocks.iter_mut().zip(grads.blocks.iter()) {
            let mut apply = |p: &mut [f64], g: &[f64], decay: f64| {
                let n = p.len();
                AdamState::step_slice(
                    p,
                    g,
                    &mut adam.m[off..off + n],
                    &mut adam.v[off..off + n],
                    lr,
                    decay,
                    bc1,
                    bc2,
                );
                off += n;
            };
            apply(&mut blk.l0.w, &bg.gw0, wd);
            apply(&mut blk.l0.b, &bg.gb0, 0.0);
            apply(&mut blk.l1.w, &bg.gw1, wd);
            apply(&mut blk.l1.b, &bg.gb1, 0.0);
            apply(&mut blk.l_out.w, &bg.gw_out, wd);
            apply(&mut blk.l_out.b, &bg.gb_out, 0.0);
        }
    }

    /// Fit a [`CascadeFlow`] on `(train_y, train_theta)` simulation pairs using `AdamW` + warmup-cosine
    /// LR + held-out validation NLL early stopping.
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] on invalid dimensions or configuration.
    pub fn fit(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_theta: &[f64],
        d_theta: usize,
        config: &CascadeFlowConfig,
    ) -> Result<(Self, CascadeFlowSummary), OracleError> {
        Self::fit_with_seeds(
            train_y,
            n_train,
            d_y,
            train_theta,
            d_theta,
            config,
            config.seed,
            config.seed,
            8,
            true,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn fit_with_seeds(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_theta: &[f64],
        d_theta: usize,
        config: &CascadeFlowConfig,
        split_seed: u64,
        init_seed: u64,
        max_inner_workers: usize,
        use_haar_rot: bool,
        hidden_drop: f64,
    ) -> Result<(Self, CascadeFlowSummary), OracleError> {
        if n_train < 4 || d_y == 0 || d_theta == 0 {
            return Err(OracleError::DomainError {
                message: format!(
                    "CascadeFlow requires n_train >= 4, d_y >= 1, d_theta >= 1 (got n_train={n_train}, d_y={d_y}, d_theta={d_theta})"
                ),
            });
        }
        if train_y.len() != n_train * d_y || train_theta.len() != n_train * d_theta {
            return Err(OracleError::DomainError {
                message: format!(
                    "CascadeFlow buffer length mismatch: train_y={} (expected {}), train_theta={} (expected {})",
                    train_y.len(),
                    n_train * d_y,
                    train_theta.len(),
                    n_train * d_theta
                ),
            });
        }

        let n_blocks = config.n_blocks.clamp(2, 8);
        let hidden = config.hidden_dim.clamp(8, 512);
        let max_epochs = config.max_epochs.max(1);
        let batch_size = config.batch_size.max(16).min(n_train);

        let (tr_indices, val_indices) =
            build_train_val_split(n_train, config.val_fraction, split_seed);
        let n_tr = tr_indices.len();
        let n_val = val_indices.len();

        let mut tr_y_raw = Vec::with_capacity(n_tr * d_y);
        let mut tr_th_raw = Vec::with_capacity(n_tr * d_theta);
        for &idx in &tr_indices {
            tr_y_raw.extend_from_slice(&train_y[idx * d_y..(idx + 1) * d_y]);
            tr_th_raw.extend_from_slice(&train_theta[idx * d_theta..(idx + 1) * d_theta]);
        }
        let (mu_y, sd_y) = compute_mean_sd(&tr_y_raw, n_tr, d_y);
        let (mu_th, sd_th) = compute_mean_sd(&tr_th_raw, n_tr, d_theta);
        let log_det_sd_th: f64 = sd_th.iter().map(|s| s.ln()).sum();

        let d_ctx = 2 * d_y;
        let use_rqs = config.use_rqs;
        let mut init_rng = Substream::new(init_seed, PhaseDomain::Pilot, 0x5B20_0002, 0);
        let blocks: Vec<CouplingBlock> = (0..n_blocks)
            .map(|b| {
                let (fixed, trans) = build_coupling_mask(d_theta, b);
                CouplingBlock::new(
                    fixed,
                    trans,
                    d_theta,
                    b,
                    d_ctx,
                    hidden,
                    use_rqs,
                    use_haar_rot,
                    &mut init_rng,
                )
            })
            .collect();

        let mut flow = Self {
            d_y,
            d_theta,
            n_blocks,
            hidden_dim: hidden,
            use_rqs,
            rqs_bins: RQS_BINS,
            rqs_bound: RQS_BOUND,
            mu_y,
            sd_y,
            mu_th,
            sd_th,
            log_det_sd_th,
            blocks,
        };

        let mut tr_x = vec![0.0; n_tr * d_ctx];
        let mut tr_t = vec![0.0; n_tr * d_theta];
        for (slot, &idx) in tr_indices.iter().enumerate() {
            flow.encode_y(
                &train_y[idx * d_y..(idx + 1) * d_y],
                &mut tr_x[slot * d_ctx..(slot + 1) * d_ctx],
            );
            let th = &train_theta[idx * d_theta..(idx + 1) * d_theta];
            let dst = &mut tr_t[slot * d_theta..(slot + 1) * d_theta];
            for j in 0..d_theta {
                dst[j] = (th[j] - flow.mu_th[j]) / flow.sd_th[j];
            }
        }

        let mut val_x = vec![0.0; n_val * d_ctx];
        let mut val_t = vec![0.0; n_val * d_theta];
        for (slot, &idx) in val_indices.iter().enumerate() {
            flow.encode_y(
                &train_y[idx * d_y..(idx + 1) * d_y],
                &mut val_x[slot * d_ctx..(slot + 1) * d_ctx],
            );
            let th = &train_theta[idx * d_theta..(idx + 1) * d_theta];
            let dst = &mut val_t[slot * d_theta..(slot + 1) * d_theta];
            for j in 0..d_theta {
                dst[j] = (th[j] - flow.mu_th[j]) / flow.sd_th[j];
            }
        }

        let n_params: usize = flow.blocks.iter().map(CouplingBlock::param_count).sum();
        let mut adam = AdamState::new(n_params);
        let mut grads = FlowGrads::zeros_like(&flow);
        let mut bws = FlowBatchScratch::new(&flow, batch_size);
        #[cfg(feature = "parallel")]
        let mut par_workers: Vec<(FlowBatchScratch, FlowGrads)> = if max_inner_workers > 1 {
            let n_w = rayon::current_num_threads().clamp(1, max_inner_workers);
            (0..n_w)
                .map(|_| {
                    (
                        FlowBatchScratch::new(&flow, batch_size.div_ceil(n_w).max(16)),
                        FlowGrads::zeros_like(&flow),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        #[cfg(not(feature = "parallel"))]
        let _ = max_inner_workers;
        let mut order: Vec<usize> = (0..n_tr).collect();
        let shuffle_key = Philox4x32::derive_phase_key(init_seed, PhaseDomain::Pilot);

        let mut best_val_nll = f64::INFINITY;
        let mut best_epoch = 1_usize;
        let mut best_blocks: Option<Vec<CouplingBlock>> = None;
        let mut stale_epochs = 0_usize;
        let mut epochs_run = 0_usize;
        let mut final_train_nll = f64::INFINITY;

        let lr_max = config.learning_rate.max(1e-5);

        for epoch in 0..max_epochs {
            epochs_run = epoch + 1;
            let lr = warmup_cosine_lr(epoch, max_epochs, lr_max);

            let mut shuf_rng = Substream::from_phase_key(shuffle_key, 0x5B20_0003, epoch as u64);
            for i in (1..n_tr).rev() {
                let j = (shuf_rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }

            let mut epoch_loss = 0.0;
            let mut start = 0_usize;
            let mut batch_idx = 0_u64;
            while start < n_tr {
                let end = (start + batch_size).min(n_tr);
                let b_slice = &order[start..end];
                let b_len = b_slice.len();
                let batch_nonce = ((epoch as u64) << 20) | batch_idx;
                batch_idx += 1;

                #[cfg(feature = "parallel")]
                if b_len >= 64 && par_workers.len() > 1 {
                    let n_w = par_workers.len().min(b_len.div_ceil(32)).max(1);
                    let chunk_sz = b_len.div_ceil(n_w);
                    b_slice
                        .par_chunks(chunk_sz)
                        .zip(par_workers[..n_w].par_iter_mut())
                        .enumerate()
                        .for_each(|(w_idx, (chunk, (local_bws, local_g)))| {
                            local_g.zero_out();
                            let mut reg_rng = Substream::from_phase_key(
                                shuffle_key,
                                0x5B20_0004_u32.wrapping_add(w_idx as u32),
                                batch_nonce,
                            );
                            flow.forward_backward_batch(
                                &tr_x,
                                &tr_t,
                                chunk,
                                hidden_drop,
                                Some(&mut reg_rng),
                                local_bws,
                                local_g,
                            );
                        });
                    grads.zero_out();
                    for (_, cg) in &par_workers[..n_w] {
                        grads.add_assign(cg);
                    }
                } else {
                    grads.zero_out();
                    let mut reg_rng =
                        Substream::from_phase_key(shuffle_key, 0x5B20_0004, batch_nonce);
                    flow.forward_backward_batch(
                        &tr_x,
                        &tr_t,
                        b_slice,
                        hidden_drop,
                        Some(&mut reg_rng),
                        &mut bws,
                        &mut grads,
                    );
                }

                #[cfg(not(feature = "parallel"))]
                {
                    grads.zero_out();
                    let mut reg_rng =
                        Substream::from_phase_key(shuffle_key, 0x5B20_0004, batch_nonce);
                    flow.forward_backward_batch(
                        &tr_x,
                        &tr_t,
                        b_slice,
                        hidden_drop,
                        Some(&mut reg_rng),
                        &mut bws,
                        &mut grads,
                    );
                }

                epoch_loss += grads.loss_sum;
                grads.scale(1.0 / (b_len as f64));
                let gnorm = grads.l2_norm_sq().sqrt();
                if gnorm > 5.0 && gnorm.is_finite() {
                    grads.scale(5.0 / gnorm);
                }
                flow.adam_step(&mut adam, &grads, lr, config.weight_decay);
                start = end;
            }

            final_train_nll = epoch_loss / (n_tr as f64);

            if n_val > 0 {
                let val_nll = flow.val_nll_batch(&val_x, &val_t, n_val, batch_size, &mut bws);
                if val_nll < best_val_nll - 1e-4 {
                    best_val_nll = val_nll;
                    best_epoch = epochs_run;
                    best_blocks = Some(flow.blocks.clone());
                    stale_epochs = 0;
                } else {
                    stale_epochs += 1;
                    if config.patience > 0 && stale_epochs >= config.patience {
                        break;
                    }
                }
            } else {
                best_val_nll = final_train_nll;
                best_epoch = epochs_run;
            }
        }

        if let Some(bb) = best_blocks {
            flow.blocks = bb;
        }

        let summary = CascadeFlowSummary {
            n_train: n_tr,
            n_val,
            d_y,
            d_theta,
            n_blocks,
            hidden_dim: hidden,
            epochs_run,
            best_epoch,
            final_train_nll,
            best_val_nll,
        };
        Ok((flow, summary))
    }

    /// Evaluate exact `log q(theta | y_obs)` in original `theta`-space.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] on shape mismatch.
    pub fn log_density(&self, y_obs: &[f64], theta: &[f64]) -> Result<f64, OracleError> {
        if y_obs.len() != self.d_y {
            return Err(OracleError::DimensionMismatch {
                expected: self.d_y,
                actual: y_obs.len(),
            });
        }
        if theta.len() != self.d_theta {
            return Err(OracleError::DimensionMismatch {
                expected: self.d_theta,
                actual: theta.len(),
            });
        }
        let mut ctx = vec![0.0; 2 * self.d_y];
        self.encode_y(y_obs, &mut ctx);
        let mut th_std = vec![0.0; self.d_theta];
        for j in 0..self.d_theta {
            th_std[j] = (theta[j] - self.mu_th[j]) / self.sd_th[j];
        }
        let mut ws = FlowScratch::new(self);
        let lq_std = self.forward_std_cached(&ctx, &th_std, &mut ws);
        Ok(lq_std - self.log_det_sd_th)
    }

    /// Batched GEMM evaluation of exact unstandardized `log q(theta_i | y_obs)` for `n_thetas`
    /// parameter vectors (row-major `[n_thetas, d_theta]`).
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] on shape mismatch.
    pub fn log_density_batch(
        &self,
        y_obs: &[f64],
        thetas: &[f64],
        n_thetas: usize,
    ) -> Result<Vec<f64>, OracleError> {
        if y_obs.len() != self.d_y {
            return Err(OracleError::DimensionMismatch {
                expected: self.d_y,
                actual: y_obs.len(),
            });
        }
        if thetas.len() != n_thetas * self.d_theta {
            return Err(OracleError::DimensionMismatch {
                expected: n_thetas * self.d_theta,
                actual: thetas.len(),
            });
        }
        let mut ctx = vec![0.0; 2 * self.d_y];
        self.encode_y(y_obs, &mut ctx);
        let mut out_lq = vec![0.0; n_thetas];
        let mut iws = FlowInferScratch::new(self, n_thetas.clamp(1, 64));
        self.log_density_batch_for_ctx(&ctx, thetas, n_thetas, &mut out_lq, &mut iws);
        Ok(out_lq)
    }

    /// Batched GEMM forward log-density for a single encoded context `ctx` and `n` raw `thetas`
    /// using compact L2-cache-resident `FlowInferScratch`.
    fn log_density_batch_for_ctx(
        &self,
        ctx: &[f64],
        thetas: &[f64],
        n: usize,
        out_lq: &mut [f64],
        iws: &mut FlowInferScratch,
    ) {
        if n == 0 {
            return;
        }
        let d_ctx = 2 * self.d_y;
        let d = self.d_theta;
        let h = self.hidden_dim;
        let const_norm = -(d as f64) * HALF_LN_2PI - self.log_det_sd_th;
        let chunk = 64;
        let mut start = 0_usize;
        while start < n {
            let b = (start + chunk).min(n) - start;
            iws.ensure_batch(self, b);
            for row in 0..b {
                let th = &thetas[(start + row) * d..(start + row + 1) * d];
                let dst = &mut iws.u_cur[row * d..(row + 1) * d];
                for j in 0..d {
                    dst[j] = (th[j] - self.mu_th[j]) / self.sd_th[j];
                }
            }
            iws.log_det[..b].fill(0.0);
            let bh = b * h;
            for blk in &self.blocks {
                for row in 0..b {
                    apply_rot(
                        &blk.rot,
                        d,
                        &iws.u_cur[row * d..(row + 1) * d],
                        &mut iws.u_in[row * d..(row + 1) * d],
                    );
                }
                iws.u_cur[..b * d].copy_from_slice(&iws.u_in[..b * d]);
                let n_fix = blk.fixed_idx.len();
                let in_dim = blk.l0.in_dim;
                let n_tr = blk.trans_idx.len();
                let out_dim = blk.l_out.out_dim;

                for row in 0..b {
                    let u_row = &iws.u_in[row * d..(row + 1) * d];
                    let inp_row = &mut iws.inp[row * in_dim..(row + 1) * in_dim];
                    for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                        inp_row[k] = u_row[fi];
                    }
                    inp_row[n_fix..n_fix + d_ctx].copy_from_slice(ctx);
                }

                blk.l0.forward_batch(&iws.inp, b, &mut iws.z0);
                for i in 0..bh {
                    iws.h0[i] = silu(iws.z0[i]);
                }
                blk.l1.forward_batch(&iws.h0, b, &mut iws.z1);
                for i in 0..bh {
                    iws.h1[i] = iws.h0[i] + silu(iws.z1[i]);
                }
                blk.l_out.forward_batch(&iws.h1, b, &mut iws.out);

                for row in 0..b {
                    let out_row = &iws.out[row * out_dim..(row + 1) * out_dim];
                    let u_in_row = &iws.u_in[row * d..(row + 1) * d];
                    let u_cur_row = &mut iws.u_cur[row * d..(row + 1) * d];
                    let mut ld = 0.0;
                    if self.use_rqs {
                        let stride = rqs_params_per_dim(self.rqs_bins);
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let raw = &out_row[k * stride..(k + 1) * stride];
                            let (y_val, ld_k) = rqs_forward_1d_with(
                                u_in_row[ti],
                                raw,
                                self.rqs_bins,
                                self.rqs_bound,
                            );
                            u_cur_row[ti] = y_val;
                            ld += ld_k;
                        }
                    } else {
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let s_raw = out_row[k];
                            let s_clamped =
                                FLOW_LOG_SCALE_BOUND * (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                            let t_k = out_row[n_tr + k];
                            u_cur_row[ti] = u_in_row[ti] * s_clamped.exp() + t_k;
                            ld += s_clamped;
                        }
                    }
                    iws.log_det[row] += ld;
                }
            }
            for row in 0..b {
                let u_row = &iws.u_cur[row * d..(row + 1) * d];
                let quad: f64 = u_row.iter().map(|&z| z * z).sum();
                out_lq[start + row] = const_norm - 0.5 * quad + iws.log_det[row];
            }
            start += b;
        }
    }

    /// Batched GEMM evaluation of exact unstandardized `log q(theta[idx] | y[idx])` for indexed pairs.
    #[allow(clippy::too_many_lines)]
    fn log_density_pairs(&self, all_y: &[f64], all_theta: &[f64], indices: &[usize]) -> Vec<f64> {
        let n = indices.len();
        if n == 0 {
            return Vec::new();
        }
        let d_ctx = 2 * self.d_y;
        let d = self.d_theta;
        let h = self.hidden_dim;
        let const_norm = -(d as f64) * HALF_LN_2PI - self.log_det_sd_th;
        let mut xs = vec![0.0; n * d_ctx];
        let mut ts = vec![0.0; n * d];
        for (slot, &idx) in indices.iter().enumerate() {
            self.encode_y(
                &all_y[idx * self.d_y..(idx + 1) * self.d_y],
                &mut xs[slot * d_ctx..(slot + 1) * d_ctx],
            );
            let th = &all_theta[idx * d..(idx + 1) * d];
            let dst = &mut ts[slot * d..(slot + 1) * d];
            for j in 0..d {
                dst[j] = (th[j] - self.mu_th[j]) / self.sd_th[j];
            }
        }
        let chunk = 64.min(n);
        let mut iws = FlowInferScratch::new(self, chunk);
        let mut out = Vec::with_capacity(n);
        let mut start = 0_usize;
        while start < n {
            let b = (start + chunk).min(n) - start;
            iws.ensure_batch(self, b);
            iws.u_cur[..b * d].copy_from_slice(&ts[start * d..(start + b) * d]);
            iws.log_det[..b].fill(0.0);
            let bh = b * h;
            for blk in &self.blocks {
                for row in 0..b {
                    apply_rot(
                        &blk.rot,
                        d,
                        &iws.u_cur[row * d..(row + 1) * d],
                        &mut iws.u_in[row * d..(row + 1) * d],
                    );
                }
                iws.u_cur[..b * d].copy_from_slice(&iws.u_in[..b * d]);
                let n_fix = blk.fixed_idx.len();
                let in_dim = blk.l0.in_dim;
                let n_tr = blk.trans_idx.len();
                let out_dim = blk.l_out.out_dim;

                for row in 0..b {
                    let u_row = &iws.u_in[row * d..(row + 1) * d];
                    let inp_row = &mut iws.inp[row * in_dim..(row + 1) * in_dim];
                    for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                        inp_row[k] = u_row[fi];
                    }
                    inp_row[n_fix..n_fix + d_ctx]
                        .copy_from_slice(&xs[(start + row) * d_ctx..(start + row + 1) * d_ctx]);
                }

                blk.l0.forward_batch(&iws.inp, b, &mut iws.z0);
                for i in 0..bh {
                    iws.h0[i] = silu(iws.z0[i]);
                }
                blk.l1.forward_batch(&iws.h0, b, &mut iws.z1);
                for i in 0..bh {
                    iws.h1[i] = iws.h0[i] + silu(iws.z1[i]);
                }
                blk.l_out.forward_batch(&iws.h1, b, &mut iws.out);

                for row in 0..b {
                    let out_row = &iws.out[row * out_dim..(row + 1) * out_dim];
                    let u_in_row = &iws.u_in[row * d..(row + 1) * d];
                    let u_cur_row = &mut iws.u_cur[row * d..(row + 1) * d];
                    let mut ld = 0.0;
                    if self.use_rqs {
                        let stride = rqs_params_per_dim(self.rqs_bins);
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let raw = &out_row[k * stride..(k + 1) * stride];
                            let (y_val, ld_k) = rqs_forward_1d_with(
                                u_in_row[ti],
                                raw,
                                self.rqs_bins,
                                self.rqs_bound,
                            );
                            u_cur_row[ti] = y_val;
                            ld += ld_k;
                        }
                    } else {
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let s_raw = out_row[k];
                            let s_clamped =
                                FLOW_LOG_SCALE_BOUND * (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                            let t_k = out_row[n_tr + k];
                            u_cur_row[ti] = u_in_row[ti] * s_clamped.exp() + t_k;
                            ld += s_clamped;
                        }
                    }
                    iws.log_det[row] += ld;
                }
            }
            for row in 0..b {
                let u_row = &iws.u_cur[row * d..(row + 1) * d];
                let quad: f64 = u_row.iter().map(|&z| z * z).sum();
                out.push(const_norm - 0.5 * quad + iws.log_det[row]);
            }
            start += b;
        }
        out
    }

    /// Exact inverse pass `z ~ N(0, I) -> theta`, returning `log q(theta | ctx)`.
    #[allow(dead_code)]
    fn inverse_sample_one(
        &self,
        ctx: &[f64],
        rng: &mut Substream,
        theta_out: &mut [f64],
        ws: &mut FlowScratch,
    ) -> f64 {
        let d = self.d_theta;
        let h = self.hidden_dim;
        let mut quad = 0.0;
        for j in 0..d {
            let zj = rng.normal_f64();
            ws.u_cur[j] = zj;
            quad += zj * zj;
        }
        let mut log_det = 0.0;

        for (b_idx, blk) in self.blocks.iter().enumerate().rev() {
            let cache = &mut ws.caches[b_idx];
            let n_fix = blk.fixed_idx.len();
            for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                cache.inp[k] = ws.u_cur[fi];
            }
            cache.inp[n_fix..n_fix + ctx.len()].copy_from_slice(ctx);

            blk.l0.forward(&cache.inp, &mut cache.z0);
            for i in 0..h {
                cache.h0[i] = silu(cache.z0[i]);
            }
            blk.l1.forward(&cache.h0, &mut cache.z1);
            for i in 0..h {
                cache.h1[i] = cache.h0[i] + silu(cache.z1[i]);
            }
            blk.l_out.forward(&cache.h1, &mut cache.out);

            let n_tr = blk.trans_idx.len();
            if self.use_rqs {
                let stride = rqs_params_per_dim(self.rqs_bins);
                for (k, &ti) in blk.trans_idx.iter().enumerate() {
                    let raw = &cache.out[k * stride..(k + 1) * stride];
                    let (x_val, ld) =
                        rqs_inverse_1d_with(ws.u_cur[ti], raw, self.rqs_bins, self.rqs_bound);
                    ws.u_cur[ti] = x_val;
                    log_det += ld;
                }
            } else {
                for (k, &ti) in blk.trans_idx.iter().enumerate() {
                    let s_raw = cache.out[k];
                    let s_clamped = FLOW_LOG_SCALE_BOUND * (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                    let t_k = cache.out[n_tr + k];
                    ws.u_cur[ti] = (ws.u_cur[ti] - t_k) * (-s_clamped).exp();
                    log_det += s_clamped;
                }
            }
            if !blk.rot.is_empty() {
                apply_rot_t(&blk.rot, d, &ws.u_cur, &mut ws.rot_tmp);
                ws.u_cur.copy_from_slice(&ws.rot_tmp);
            }
        }

        for j in 0..d {
            theta_out[j] = self.mu_th[j] + self.sd_th[j] * ws.u_cur[j];
        }
        -(d as f64) * HALF_LN_2PI - 0.5 * quad + log_det - self.log_det_sd_th
    }

    /// Batched GEMM exact inverse pass `z_batch [n, d] -> (out_thetas [n, d], out_lq [n])`
    /// for a single encoded context `ctx` using compact L2-cache-resident `FlowInferScratch`.
    fn inverse_sample_batch_for_ctx(
        &self,
        ctx: &[f64],
        z_batch: &[f64],
        n: usize,
        out_thetas: &mut [f64],
        out_lq: &mut [f64],
        iws: &mut FlowInferScratch,
    ) {
        if n == 0 {
            return;
        }
        let d = self.d_theta;
        let d_ctx = 2 * self.d_y;
        let h = self.hidden_dim;
        let const_norm = -(d as f64) * HALF_LN_2PI - self.log_det_sd_th;
        let chunk = 64;
        let mut start = 0_usize;
        while start < n {
            let b = (start + chunk).min(n) - start;
            iws.ensure_batch(self, b);
            iws.u_cur[..b * d].copy_from_slice(&z_batch[start * d..(start + b) * d]);
            iws.log_det[..b].fill(0.0);
            for row in 0..b {
                let z_row = &iws.u_cur[row * d..(row + 1) * d];
                let quad: f64 = z_row.iter().map(|&z| z * z).sum();
                out_lq[start + row] = const_norm - 0.5 * quad;
            }
            let bh = b * h;
            for blk in self.blocks.iter().rev() {
                let n_fix = blk.fixed_idx.len();
                let in_dim = blk.l0.in_dim;
                let n_tr = blk.trans_idx.len();
                let out_dim = blk.l_out.out_dim;

                for row in 0..b {
                    let u_row = &iws.u_cur[row * d..(row + 1) * d];
                    let inp_row = &mut iws.inp[row * in_dim..(row + 1) * in_dim];
                    for (k, &fi) in blk.fixed_idx.iter().enumerate() {
                        inp_row[k] = u_row[fi];
                    }
                    inp_row[n_fix..n_fix + d_ctx].copy_from_slice(ctx);
                }

                blk.l0.forward_batch(&iws.inp, b, &mut iws.z0);
                for i in 0..bh {
                    iws.h0[i] = silu(iws.z0[i]);
                }
                blk.l1.forward_batch(&iws.h0, b, &mut iws.z1);
                for i in 0..bh {
                    iws.h1[i] = iws.h0[i] + silu(iws.z1[i]);
                }
                blk.l_out.forward_batch(&iws.h1, b, &mut iws.out);

                for row in 0..b {
                    let out_row = &iws.out[row * out_dim..(row + 1) * out_dim];
                    let u_cur_row = &mut iws.u_cur[row * d..(row + 1) * d];
                    let mut ld = 0.0;
                    if self.use_rqs {
                        let stride = rqs_params_per_dim(self.rqs_bins);
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let raw = &out_row[k * stride..(k + 1) * stride];
                            let (x_val, ld_k) = rqs_inverse_1d_with(
                                u_cur_row[ti],
                                raw,
                                self.rqs_bins,
                                self.rqs_bound,
                            );
                            u_cur_row[ti] = x_val;
                            ld += ld_k;
                        }
                    } else {
                        for (k, &ti) in blk.trans_idx.iter().enumerate() {
                            let s_raw = out_row[k];
                            let s_clamped =
                                FLOW_LOG_SCALE_BOUND * (s_raw / FLOW_LOG_SCALE_BOUND).tanh();
                            let t_k = out_row[n_tr + k];
                            u_cur_row[ti] = (u_cur_row[ti] - t_k) * (-s_clamped).exp();
                            ld += s_clamped;
                        }
                    }
                    iws.log_det[row] += ld;
                }

                if !blk.rot.is_empty() {
                    for row in 0..b {
                        apply_rot_t(
                            &blk.rot,
                            d,
                            &iws.u_cur[row * d..(row + 1) * d],
                            &mut iws.u_in[row * d..(row + 1) * d],
                        );
                    }
                    iws.u_cur[..b * d].copy_from_slice(&iws.u_in[..b * d]);
                }
            }
            for row in 0..b {
                let u_row = &iws.u_cur[row * d..(row + 1) * d];
                let dst = &mut out_thetas[(start + row) * d..(start + row + 1) * d];
                for j in 0..d {
                    dst[j] = self.mu_th[j] + self.sd_th[j] * u_row[j];
                }
                out_lq[start + row] += iws.log_det[row];
            }
            start += b;
        }
    }

    /// Deterministically sample `n_samples` posterior draws from `q(theta | y_obs)`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `y_obs.len() != d_y`.
    pub fn sample(
        &self,
        y_obs: &[f64],
        n_samples: usize,
        seed: u64,
    ) -> Result<(Vec<f64>, Vec<f64>), OracleError> {
        self.sample_eval_batch(y_obs, 1, n_samples, seed)
    }

    /// Deterministically sample `n_samples_per_eval` posterior draws for each of `n_eval`
    /// observations `eval_y` (`[n_eval, d_y]` row-major) using batched GEMM.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `eval_y.len() != n_eval * d_y`.
    #[allow(clippy::too_many_lines)]
    pub fn sample_eval_batch(
        &self,
        eval_y: &[f64],
        n_eval: usize,
        n_samples_per_eval: usize,
        seed: u64,
    ) -> Result<(Vec<f64>, Vec<f64>), OracleError> {
        if eval_y.len() != n_eval * self.d_y {
            return Err(OracleError::DimensionMismatch {
                expected: n_eval * self.d_y,
                actual: eval_y.len(),
            });
        }
        let d = self.d_theta;
        let d_ctx = 2 * self.d_y;
        let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
        let total = n_eval * n_samples_per_eval;
        let mut samples = vec![0.0; total * d];
        let mut log_q = vec![0.0; total];
        if total == 0 {
            return Ok((samples, log_q));
        }

        let mut ctxs = vec![0.0; n_eval * d_ctx];
        for e in 0..n_eval {
            self.encode_y(
                &eval_y[e * self.d_y..(e + 1) * self.d_y],
                &mut ctxs[e * d_ctx..(e + 1) * d_ctx],
            );
        }

        #[cfg(feature = "parallel")]
        if n_eval > 1 {
            samples
                .par_chunks_mut(n_samples_per_eval * d)
                .zip(log_q.par_chunks_mut(n_samples_per_eval))
                .enumerate()
                .for_each_init(
                    || {
                        (
                            FlowInferScratch::new(self, n_samples_per_eval.clamp(1, 64)),
                            vec![0.0; n_samples_per_eval * d],
                        )
                    },
                    |(iws, z_buf), (e, (obs_s, obs_lq))| {
                        let ctx = &ctxs[e * d_ctx..(e + 1) * d_ctx];
                        for s in 0..n_samples_per_eval {
                            let mut rng = Substream::from_phase_key(prod_key, e as u32, s as u64);
                            for j in 0..d {
                                z_buf[s * d + j] = rng.normal_f64();
                            }
                        }
                        self.inverse_sample_batch_for_ctx(
                            ctx,
                            z_buf,
                            n_samples_per_eval,
                            obs_s,
                            obs_lq,
                            iws,
                        );
                    },
                );
            return Ok((samples, log_q));
        }

        #[cfg(feature = "parallel")]
        if n_eval == 1 && n_samples_per_eval >= 128 {
            let ctx = &ctxs[0..d_ctx];
            let mut z_buf = vec![0.0; n_samples_per_eval * d];
            for s in 0..n_samples_per_eval {
                let mut rng = Substream::from_phase_key(prod_key, 0, s as u64);
                for j in 0..d {
                    z_buf[s * d + j] = rng.normal_f64();
                }
            }
            let chunk = 64;
            samples
                .par_chunks_mut(chunk * d)
                .zip(log_q.par_chunks_mut(chunk))
                .zip(z_buf.par_chunks(chunk * d))
                .for_each_init(
                    || FlowInferScratch::new(self, chunk),
                    |iws, ((s_chunk, lq_chunk), z_chunk)| {
                        let cnt = lq_chunk.len();
                        self.inverse_sample_batch_for_ctx(
                            ctx, z_chunk, cnt, s_chunk, lq_chunk, iws,
                        );
                    },
                );
            return Ok((samples, log_q));
        }

        let mut iws = FlowInferScratch::new(self, n_samples_per_eval.clamp(1, 64));
        let mut z_buf = vec![0.0; n_samples_per_eval * d];
        for e in 0..n_eval {
            let ctx = &ctxs[e * d_ctx..(e + 1) * d_ctx];
            for s in 0..n_samples_per_eval {
                let mut rng = Substream::from_phase_key(prod_key, e as u32, s as u64);
                for j in 0..d {
                    z_buf[s * d + j] = rng.normal_f64();
                }
            }
            let obs_s = &mut samples[e * n_samples_per_eval * d..(e + 1) * n_samples_per_eval * d];
            let obs_lq = &mut log_q[e * n_samples_per_eval..(e + 1) * n_samples_per_eval];
            self.inverse_sample_batch_for_ctx(
                ctx,
                &z_buf,
                n_samples_per_eval,
                obs_s,
                obs_lq,
                &mut iws,
            );
        }

        Ok((samples, log_q))
    }
}

// ============================================================================
// Auto-Selected SBI (`CascadeSbiAuto`: CascadeMdn vs CascadeFlow by Val NLL)
// ============================================================================

/// Configuration for [`CascadeSbiAuto`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeSbiAutoConfig {
    /// Number of mixture components `K` for the `CascadeMdn` candidate (default `4`).
    pub n_components: usize,
    /// Number of affine coupling blocks for the `CascadeFlow` candidate (default `4`).
    pub n_flow_blocks: usize,
    /// Shared MLP hidden width `H` (default `64`).
    pub hidden_dim: usize,
    /// Maximum training epochs per candidate (default `120`).
    pub max_epochs: usize,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for CascadeSbiAutoConfig {
    fn default() -> Self {
        Self {
            n_components: MAX_MDN_COMPONENTS,
            n_flow_blocks: 6,
            hidden_dim: 64,
            max_epochs: 120,
            seed: 42,
        }
    }
}

/// Summary of [`CascadeSbiAuto`] model selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeSbiAutoSummary {
    /// Name of selected density estimator (`"CascadeMdn"` or `"CascadeFlow"`).
    pub selected_model: String,
    /// Held-out validation NLL of `CascadeMdn` (standardized space).
    pub mdn_val_nll: f64,
    /// Held-out validation NLL of `CascadeFlow` (standardized space).
    pub flow_val_nll: f64,
    /// Winning validation NLL.
    pub best_val_nll: f64,
    /// Observation dimension `d_y`.
    pub d_y: usize,
    /// Parameter dimension `d_theta`.
    pub d_theta: usize,
    /// Number of training simulation pairs.
    pub n_train: usize,
}

/// Optimize simplex mixture weights `w` (`sum w_m = 1, w_m >= 0`) to minimize held-out
/// ensemble NLL `-mean_i log(sum_m w_m exp(log_densities[m][i]))` via exact convex EM,
/// pruning members below `min_weight`, capping active members at `max_active` for fast
/// inference, and re-polishing surviving weights.
#[allow(clippy::too_many_lines)]
fn optimize_ensemble_weights(
    log_densities: &[Vec<f64>],
    min_weight: f64,
    max_active: usize,
) -> (Vec<f64>, f64) {
    let m_tot = log_densities.len();
    if m_tot == 0 {
        return (Vec::new(), f64::INFINITY);
    }
    let n_val = log_densities[0].len();
    if n_val == 0 {
        return (vec![1.0 / (m_tot as f64); m_tot], f64::INFINITY);
    }

    let valid: Vec<bool> = log_densities
        .iter()
        .map(|row| row.len() == n_val && row.iter().all(|v| v.is_finite()))
        .collect();
    let n_valid = valid.iter().filter(|&&v| v).count();
    if n_valid == 0 {
        return (vec![0.0; m_tot], f64::INFINITY);
    }

    // Track the exact best single candidate on these same validation rows so pruning
    // or finite EM iterations can never return a mixture worse than the best single member.
    // Multiply by `1 / n_val` per term to avoid overflow when individual log-densities are huge.
    let inv_n = 1.0 / (n_val as f64);
    let mut best_single_m = 0_usize;
    let mut best_single_nll = f64::INFINITY;
    for (m, row) in log_densities.iter().enumerate() {
        if valid[m] {
            let single_nll: f64 = row.iter().map(|&lp| -lp * inv_n).sum();
            if single_nll.is_finite() && single_nll < best_single_nll {
                best_single_nll = single_nll;
                best_single_m = m;
            }
        }
    }
    if !best_single_nll.is_finite() {
        return (vec![0.0; m_tot], f64::INFINITY);
    }

    let mut w: Vec<f64> = valid
        .iter()
        .map(|&ok| if ok { 1.0 / (n_valid as f64) } else { 0.0 })
        .collect();

    let run_em = |weights: &mut [f64], iters: usize| {
        let mut log_w = vec![f64::NEG_INFINITY; m_tot];
        let mut terms = vec![f64::NEG_INFINITY; m_tot];
        let mut w_new = vec![0.0; m_tot];
        for _ in 0..iters {
            for m in 0..m_tot {
                log_w[m] = if weights[m] > 0.0 {
                    weights[m].ln()
                } else {
                    f64::NEG_INFINITY
                };
            }
            w_new.fill(0.0);
            for i in 0..n_val {
                for m in 0..m_tot {
                    terms[m] = if weights[m] > 0.0 {
                        log_w[m] + log_densities[m][i]
                    } else {
                        f64::NEG_INFINITY
                    };
                }
                let lse = log_sum_exp(&terms);
                if lse.is_finite() {
                    for m in 0..m_tot {
                        if weights[m] > 0.0 {
                            w_new[m] += (terms[m] - lse).exp();
                        }
                    }
                }
            }
            let total: f64 = w_new.iter().sum();
            if total > 0.0 && total.is_finite() {
                for m in 0..m_tot {
                    weights[m] = w_new[m] / total;
                }
            }
        }
    };

    run_em(&mut w, 40);

    // Iteratively prune negligible members below `min_weight` and enforce `max_active` cap.
    loop {
        let mut best_m = 0_usize;
        for m in 1..m_tot {
            if w[m] > w[best_m] {
                best_m = m;
            }
        }
        let mut pruned_any = false;
        for m in 0..m_tot {
            if w[m] > 0.0 && w[m] < min_weight {
                w[m] = 0.0;
                pruned_any = true;
            }
        }
        if !pruned_any {
            let active_cnt = w.iter().filter(|&&v| v > 0.0).count();
            if max_active > 0 && active_cnt > max_active {
                // Drop the smallest active member and re-polish.
                let mut min_m = best_m;
                for m in 0..m_tot {
                    if w[m] > 0.0 && w[m] < w[min_m] {
                        min_m = m;
                    }
                }
                w[min_m] = 0.0;
                pruned_any = true;
            }
        }
        if !pruned_any {
            break;
        }
        let sum_kept: f64 = w.iter().sum();
        if sum_kept > 0.0 {
            for v in &mut w {
                *v /= sum_kept;
            }
            run_em(&mut w, 15);
        } else {
            w.fill(0.0);
            w[best_m] = 1.0;
            break;
        }
    }

    // Evaluate exact held-out ensemble NLL and guard against returning a mixture worse than the best single candidate.
    let log_w: Vec<f64> = w
        .iter()
        .map(|&wm| if wm > 0.0 { wm.ln() } else { f64::NEG_INFINITY })
        .collect();
    let mut terms = vec![f64::NEG_INFINITY; m_tot];
    let mut ens_nll = 0.0;
    for i in 0..n_val {
        for m in 0..m_tot {
            terms[m] = if w[m] > 0.0 {
                log_w[m] + log_densities[m][i]
            } else {
                f64::NEG_INFINITY
            };
        }
        ens_nll -= log_sum_exp(&terms) * inv_n;
    }
    if !ens_nll.is_finite() || best_single_nll <= ens_nll {
        w.fill(0.0);
        w[best_single_m] = 1.0;
        return (w, best_single_nll);
    }
    (w, ens_nll)
}

/// Automatically selected or validation-weighted ensemble conditional density estimator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CascadeSbiAuto {
    /// Mixture Density Network (`CascadeMdn`).
    Mdn(Box<CascadeMdn>),
    /// Conditional Normalizing Flow (`CascadeFlow`).
    Flow(Box<CascadeFlow>),
    /// Validation-NLL-weighted deep mixture ensemble of diverse `CascadeFlow` and `CascadeMdn`
    /// members (`weights[0..flows.len()]` correspond to `flows`, `weights[flows.len()..]` to `mdns`).
    Ensemble {
        /// Simplex mixture weights summing to `1.0` (`weights.len() == flows.len() + mdns.len()`).
        weights: Vec<f64>,
        /// Active `CascadeFlow` members.
        flows: Vec<CascadeFlow>,
        /// Active `CascadeMdn` members.
        mdns: Vec<CascadeMdn>,
        /// Whether total flow weight is at least total MDN weight (for `const fn selected_model_name`).
        #[serde(default)]
        dominant_is_flow: bool,
    },
}

/// Internal candidate specification for parallel `CascadeSbiAuto::fit`.
enum AutoCandidateSpec {
    Flow(CascadeFlowConfig, u64, bool, f64),
    Mdn(CascadeMdnConfig, u64, f64),
}

enum AutoCandidateFitted {
    Flow(CascadeFlow),
    Mdn(Box<CascadeMdn>),
}

impl CascadeSbiAuto {
    /// Fit a diverse pool of 3 Haar-rotated RQS `CascadeFlow` members plus `CascadeMdn`
    /// candidates on the exact same train/validation split and combine them via convex
    /// validation-NLL EM simplex weighting.
    ///
    /// # Errors
    /// Propagates any [`OracleError`] from invalid shapes or configurations.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_theta: &[f64],
        d_theta: usize,
        config: &CascadeSbiAutoConfig,
    ) -> Result<(Self, CascadeSbiAutoSummary), OracleError> {
        let mdn_cfg = CascadeMdnConfig {
            n_components: config.n_components,
            hidden_dim: config.hidden_dim,
            max_epochs: config.max_epochs,
            seed: config.seed,
            ..CascadeMdnConfig::default()
        };
        let flow_cfg = CascadeFlowConfig {
            n_blocks: config.n_flow_blocks,
            hidden_dim: config.hidden_dim,
            max_epochs: config.max_epochs,
            seed: config.seed,
            ..CascadeFlowConfig::default()
        };

        let (_, val_indices) = build_train_val_split(n_train, flow_cfg.val_fraction, config.seed);
        let n_val = val_indices.len();

        // Fallback for tiny datasets with no validation split: single Flow vs single MDN.
        if n_val == 0 {
            #[cfg(feature = "parallel")]
            let (mdn_res, flow_res) = rayon::join(
                || {
                    CascadeMdn::fit_with_seeds(
                        train_y,
                        n_train,
                        d_y,
                        train_theta,
                        d_theta,
                        &mdn_cfg,
                        config.seed,
                        config.seed,
                        1,
                        0.0,
                    )
                },
                || {
                    CascadeFlow::fit_with_seeds(
                        train_y,
                        n_train,
                        d_y,
                        train_theta,
                        d_theta,
                        &flow_cfg,
                        config.seed,
                        config.seed,
                        1,
                        true,
                        0.0,
                    )
                },
            );
            #[cfg(not(feature = "parallel"))]
            let (mdn_res, flow_res) = (
                CascadeMdn::fit_with_seeds(
                    train_y,
                    n_train,
                    d_y,
                    train_theta,
                    d_theta,
                    &mdn_cfg,
                    config.seed,
                    config.seed,
                    1,
                    0.0,
                ),
                CascadeFlow::fit_with_seeds(
                    train_y,
                    n_train,
                    d_y,
                    train_theta,
                    d_theta,
                    &flow_cfg,
                    config.seed,
                    config.seed,
                    1,
                    true,
                    0.0,
                ),
            );
            let (mdn, _mdn_sum) = mdn_res?;
            let (flow, _flow_sum) = flow_res?;
            let all_indices: Vec<usize> = (0..n_train).collect();
            let inv_n = 1.0 / (n_train as f64);
            let mdn_lps = mdn.log_density_pairs(train_y, train_theta, &all_indices);
            let flow_lps = flow.log_density_pairs(train_y, train_theta, &all_indices);
            let mdn_val_nll = if mdn_lps.len() == n_train && mdn_lps.iter().all(|v| v.is_finite()) {
                mdn_lps.iter().map(|&lp| -lp * inv_n).sum::<f64>()
            } else {
                f64::INFINITY
            };
            let flow_val_nll =
                if flow_lps.len() == n_train && flow_lps.iter().all(|v| v.is_finite()) {
                    flow_lps.iter().map(|&lp| -lp * inv_n).sum::<f64>()
                } else {
                    f64::INFINITY
                };
            if !flow_val_nll.is_finite() && !mdn_val_nll.is_finite() {
                return Err(OracleError::DomainError {
                    message: "CascadeSbiAuto::fit: no candidate produced finite log-densities"
                        .to_owned(),
                });
            }
            let choose_flow = flow_val_nll.is_finite()
                && (!mdn_val_nll.is_finite() || flow_val_nll < mdn_val_nll);
            let (model, selected_model, best_val_nll) = if choose_flow {
                (
                    Self::Flow(Box::new(flow)),
                    "CascadeFlow".to_owned(),
                    flow_val_nll,
                )
            } else {
                (
                    Self::Mdn(Box::new(mdn)),
                    "CascadeMdn".to_owned(),
                    mdn_val_nll,
                )
            };
            return Ok((
                model,
                CascadeSbiAutoSummary {
                    selected_model,
                    mdn_val_nll,
                    flow_val_nll,
                    best_val_nll,
                    d_y,
                    d_theta,
                    n_train,
                },
            ));
        }

        // Build diverse candidate pool on the exact same train/val split (`split_seed = config.seed`):
        // Sample-efficient widths prevent overparameterization on 2k-10k simulation budgets while
        // spanning axis-aligned (box/sign-symmetric) + Haar-rotated (oblique/crescent) flows + MDNs.
        let h_compact = if n_train < 12_000 {
            config.hidden_dim.min(64)
        } else {
            config.hidden_dim.min(96)
        };
        let h_mid = if n_train < 12_000 {
            config.hidden_dim.min(80)
        } else {
            config.hidden_dim
        };
        let flow_specs: [(u64, usize, f64, bool, f64); 4] = [
            (0, h_compact, 1.0e-3, false, 0.0),
            (0x9E37_79B9_7F4A_7C15, h_compact, 2.0e-3, false, 0.15),
            (0xBF58_476D_1CE4_E5B9, h_compact, 1.0e-3, true, 0.0),
            (0xD1B5_4A32_D192_ED03, h_mid, 2.0e-3, true, 0.15),
        ];
        let mut specs: Vec<AutoCandidateSpec> = Vec::with_capacity(6);
        for &(off, hid, wd, use_rot, h_drop) in &flow_specs {
            let mut fcfg = flow_cfg.clone();
            fcfg.hidden_dim = hid;
            fcfg.weight_decay = wd;
            specs.push(AutoCandidateSpec::Flow(
                fcfg,
                config.seed.wrapping_add(off),
                use_rot,
                h_drop,
            ));
        }
        let mut mdn_k_cfg = mdn_cfg.clone();
        mdn_k_cfg.hidden_dim = h_mid;
        mdn_k_cfg.weight_decay = 2.0e-3;
        specs.push(AutoCandidateSpec::Mdn(mdn_k_cfg, config.seed, 0.10));
        if mdn_cfg.n_components > 1 {
            let mut mdn1_cfg = mdn_cfg;
            mdn1_cfg.n_components = 1;
            mdn1_cfg.hidden_dim = h_compact;
            mdn1_cfg.weight_decay = 2.0e-3;
            specs.push(AutoCandidateSpec::Mdn(
                mdn1_cfg,
                config.seed.wrapping_add(0x94D0_49BB_1331_11EB),
                0.05,
            ));
        }

        let fit_one = |spec: &AutoCandidateSpec| -> Result<AutoCandidateFitted, OracleError> {
            match spec {
                AutoCandidateSpec::Flow(cfg, init_seed, use_rot, h_drop) => {
                    let (f, _) = CascadeFlow::fit_with_seeds(
                        train_y,
                        n_train,
                        d_y,
                        train_theta,
                        d_theta,
                        cfg,
                        config.seed,
                        *init_seed,
                        4,
                        *use_rot,
                        *h_drop,
                    )?;
                    Ok(AutoCandidateFitted::Flow(f))
                }
                AutoCandidateSpec::Mdn(cfg, init_seed, h_drop) => {
                    let (m, _) = CascadeMdn::fit_with_seeds(
                        train_y,
                        n_train,
                        d_y,
                        train_theta,
                        d_theta,
                        cfg,
                        config.seed,
                        *init_seed,
                        4,
                        *h_drop,
                    )?;
                    Ok(AutoCandidateFitted::Mdn(Box::new(m)))
                }
            }
        };

        #[cfg(feature = "parallel")]
        let fitted_results: Vec<Result<AutoCandidateFitted, OracleError>> =
            specs.par_iter().map(fit_one).collect();
        #[cfg(not(feature = "parallel"))]
        let fitted_results: Vec<Result<AutoCandidateFitted, OracleError>> =
            specs.iter().map(fit_one).collect();

        let mut cand_flows: Vec<CascadeFlow> = Vec::new();
        let mut cand_mdns: Vec<CascadeMdn> = Vec::new();
        for res in fitted_results {
            match res? {
                AutoCandidateFitted::Flow(f) => {
                    cand_flows.push(f);
                }
                AutoCandidateFitted::Mdn(m) => {
                    cand_mdns.push(*m);
                }
            }
        }

        // Compute exact held-out per-sample unstandardized log-density matrix L[m, i] on val split,
        // and derive per-family validation NLL summaries from those exact same held-out scores
        // using overflow-safe per-row scaling.
        let n_cf = cand_flows.len();
        let inv_n_val = 1.0 / (n_val as f64);
        let mut val_lps: Vec<Vec<f64>> = Vec::with_capacity(n_cf + cand_mdns.len());
        let mut best_flow_nll = f64::INFINITY;
        for f in &cand_flows {
            let row = f.log_density_pairs(train_y, train_theta, &val_indices);
            if row.len() == n_val && row.iter().all(|v| v.is_finite()) {
                let vnll: f64 = row.iter().map(|&lp| -lp * inv_n_val).sum();
                if vnll.is_finite() && vnll < best_flow_nll {
                    best_flow_nll = vnll;
                }
            }
            val_lps.push(row);
        }
        let mut best_mdn_nll = f64::INFINITY;
        for m in &cand_mdns {
            let row = m.log_density_pairs(train_y, train_theta, &val_indices);
            if row.len() == n_val && row.iter().all(|v| v.is_finite()) {
                let vnll: f64 = row.iter().map(|&lp| -lp * inv_n_val).sum();
                if vnll.is_finite() && vnll < best_mdn_nll {
                    best_mdn_nll = vnll;
                }
            }
            val_lps.push(row);
        }

        let (weights_all, ens_val_nll) = optimize_ensemble_weights(&val_lps, 0.02, 3);

        let mut active_flows: Vec<CascadeFlow> = Vec::new();
        let mut active_mdns: Vec<CascadeMdn> = Vec::new();
        let mut active_weights: Vec<f64> = Vec::new();
        let mut flow_weight_sum = 0.0;
        let mut mdn_weight_sum = 0.0;

        for (idx, f) in cand_flows.into_iter().enumerate() {
            let wm = weights_all[idx];
            if wm > 0.0 {
                active_flows.push(f);
                active_weights.push(wm);
                flow_weight_sum += wm;
            }
        }
        for (idx, m) in cand_mdns.into_iter().enumerate() {
            let wm = weights_all[n_cf + idx];
            if wm > 0.0 {
                active_mdns.push(m);
                active_weights.push(wm);
                mdn_weight_sum += wm;
            }
        }

        let total_active = active_flows.len() + active_mdns.len();
        let dominant_is_flow = flow_weight_sum >= mdn_weight_sum;
        if !ens_val_nll.is_finite() || total_active == 0 {
            return Err(OracleError::DomainError {
                message:
                    "CascadeSbiAuto::fit: no candidate produced finite validation log-densities"
                        .to_owned(),
            });
        }

        let model = match total_active.cmp(&1) {
            std::cmp::Ordering::Less => {
                return Err(OracleError::DomainError {
                    message:
                        "CascadeSbiAuto::fit: no candidate produced finite validation log-densities"
                            .to_owned(),
                });
            }
            std::cmp::Ordering::Equal => {
                if let Some(f) = active_flows.into_iter().next() {
                    Self::Flow(Box::new(f))
                } else if let Some(m) = active_mdns.into_iter().next() {
                    Self::Mdn(Box::new(m))
                } else {
                    return Err(OracleError::DomainError {
                        message: "CascadeSbiAuto::fit: no candidate produced finite validation log-densities"
                            .to_owned(),
                    });
                }
            }
            std::cmp::Ordering::Greater => Self::Ensemble {
                weights: active_weights,
                flows: active_flows,
                mdns: active_mdns,
                dominant_is_flow,
            },
        };

        let selected_model = model.selected_model_name().to_owned();
        let summary = CascadeSbiAutoSummary {
            selected_model,
            mdn_val_nll: best_mdn_nll,
            flow_val_nll: best_flow_nll,
            best_val_nll: ens_val_nll,
            d_y,
            d_theta,
            n_train,
        };
        Ok((model, summary))
    }

    /// Name of the selected or dominant underlying model family (`"CascadeMdn"` or `"CascadeFlow"`).
    #[must_use]
    pub const fn selected_model_name(&self) -> &'static str {
        match self {
            Self::Mdn(_) => "CascadeMdn",
            Self::Flow(_) => "CascadeFlow",
            Self::Ensemble {
                dominant_is_flow, ..
            } => {
                if *dominant_is_flow {
                    "CascadeFlow"
                } else {
                    "CascadeMdn"
                }
            }
        }
    }

    /// Simplex mixture weights if this model is an active [`CascadeSbiAuto::Ensemble`], else `None`.
    #[must_use]
    pub fn ensemble_weights(&self) -> Option<&[f64]> {
        match self {
            Self::Ensemble { weights, .. } => Some(weights.as_slice()),
            Self::Mdn(_) | Self::Flow(_) => None,
        }
    }

    /// Evaluate exact `log q(theta | y_obs)` in original `theta`-space.
    ///
    /// # Errors
    /// Propagates [`OracleError::DimensionMismatch`].
    pub fn log_density(&self, y_obs: &[f64], theta: &[f64]) -> Result<f64, OracleError> {
        match self {
            Self::Mdn(m) => m.log_density(y_obs, theta),
            Self::Flow(f) => f.log_density(y_obs, theta),
            Self::Ensemble {
                weights,
                flows,
                mdns,
                ..
            } => {
                let mut terms = Vec::with_capacity(weights.len());
                for (fi, f) in flows.iter().enumerate() {
                    terms.push(weights[fi].ln() + f.log_density(y_obs, theta)?);
                }
                let n_f = flows.len();
                for (mi, m) in mdns.iter().enumerate() {
                    terms.push(weights[n_f + mi].ln() + m.log_density(y_obs, theta)?);
                }
                Ok(log_sum_exp(&terms))
            }
        }
    }

    /// Deterministically sample `n_samples_per_eval` posterior draws for each of `n_eval` observations.
    ///
    /// # Errors
    /// Propagates [`OracleError::DimensionMismatch`].
    #[allow(clippy::too_many_lines)]
    pub fn sample_eval_batch(
        &self,
        eval_y: &[f64],
        n_eval: usize,
        n_samples_per_eval: usize,
        seed: u64,
    ) -> Result<(Vec<f64>, Vec<f64>), OracleError> {
        match self {
            Self::Mdn(m) => m.sample_eval_batch(eval_y, n_eval, n_samples_per_eval, seed),
            Self::Flow(f) => f.sample_eval_batch(eval_y, n_eval, n_samples_per_eval, seed),
            Self::Ensemble {
                weights,
                flows,
                mdns,
                ..
            } => {
                // Golden-ratio conjugate for low-discrepancy stratified component interleaving so
                // every prefix has exact mixture proportions.
                const PHI_CONJ: f64 = 0.618_033_988_749_894_9;

                let (d_y, d_theta) = if let Some(f) = flows.first() {
                    (f.d_y(), f.d_theta())
                } else if let Some(m) = mdns.first() {
                    (m.d_y(), m.d_theta())
                } else {
                    return Err(OracleError::DomainError {
                        message: "CascadeSbiAuto::Ensemble has no active members".to_owned(),
                    });
                };
                if eval_y.len() != n_eval * d_y {
                    return Err(OracleError::DimensionMismatch {
                        expected: n_eval * d_y,
                        actual: eval_y.len(),
                    });
                }
                let total = n_eval * n_samples_per_eval;
                let mut samples = vec![0.0; total * d_theta];
                let mut log_q = vec![0.0; total];
                if total == 0 {
                    return Ok((samples, log_q));
                }

                let m_tot = weights.len();
                let n_f = flows.len();
                let mut cdf = vec![0.0; m_tot];
                let mut acc = 0.0;
                for m in 0..m_tot {
                    acc += weights[m];
                    cdf[m] = acc;
                }
                if let Some(last) = cdf.last_mut() {
                    *last = 1.0;
                }
                let log_w: Vec<f64> = weights.iter().map(|&w| w.ln()).collect();
                let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

                let sample_one_obs = |e: usize, obs_s: &mut [f64], obs_lq: &mut [f64]| {
                    let y_e = &eval_y[e * d_y..(e + 1) * d_y];
                    let u0 = Substream::from_phase_key(prod_key, e as u32, u64::MAX).uniform_f64();
                    let mut slots: Vec<Vec<usize>> = vec![Vec::new(); m_tot];
                    for s in 0..n_samples_per_eval {
                        let u_s = (u0 + (s as f64) * PHI_CONJ).fract();
                        let mut chosen = m_tot - 1;
                        for m in 0..m_tot {
                            if u_s <= cdf[m] {
                                chosen = m;
                                break;
                            }
                        }
                        slots[chosen].push(s);
                    }

                    // Pre-encode contexts for all active flows once for observation `e`.
                    let flow_ctxs: Vec<Vec<f64>> = flows
                        .iter()
                        .map(|f| {
                            let mut ctx = vec![0.0; 2 * d_y];
                            f.encode_y(y_e, &mut ctx);
                            ctx
                        })
                        .collect();

                    // Pre-compute MDN heads once for observation `e` (reused for sampling & log_q).
                    let mdn_heads: Vec<Vec<f64>> =
                        mdns.iter().map(|m| m.forward_head_for_y(y_e)).collect();

                    // 1. Sample from each active Flow member via compact L2-resident batched GEMM.
                    let sample_flow_member = |fi: usize| -> Vec<f64> {
                        let comp_slots = &slots[fi];
                        let cnt = comp_slots.len();
                        if cnt == 0 {
                            return Vec::new();
                        }
                        let f = &flows[fi];
                        let mut z_buf = vec![0.0; cnt * d_theta];
                        for (k, &s) in comp_slots.iter().enumerate() {
                            let mut rng = Substream::from_phase_key(prod_key, e as u32, s as u64);
                            for j in 0..d_theta {
                                z_buf[k * d_theta + j] = rng.normal_f64();
                            }
                        }
                        let mut tmp_th = vec![0.0; cnt * d_theta];
                        let mut tmp_lq = vec![0.0; cnt];
                        #[cfg(feature = "parallel")]
                        if n_eval == 1 && cnt >= 128 {
                            let chunk = 64;
                            tmp_th
                                .par_chunks_mut(chunk * d_theta)
                                .zip(tmp_lq.par_chunks_mut(chunk))
                                .zip(z_buf.par_chunks(chunk * d_theta))
                                .for_each_init(
                                    || FlowInferScratch::new(f, chunk),
                                    |iws, ((s_ch, lq_ch), z_ch)| {
                                        let c = lq_ch.len();
                                        f.inverse_sample_batch_for_ctx(
                                            &flow_ctxs[fi],
                                            z_ch,
                                            c,
                                            s_ch,
                                            lq_ch,
                                            iws,
                                        );
                                    },
                                );
                            return tmp_th;
                        }
                        let mut iws = FlowInferScratch::new(f, cnt.clamp(1, 64));
                        f.inverse_sample_batch_for_ctx(
                            &flow_ctxs[fi],
                            &z_buf,
                            cnt,
                            &mut tmp_th,
                            &mut tmp_lq,
                            &mut iws,
                        );
                        tmp_th
                    };

                    #[cfg(feature = "parallel")]
                    let flow_draws: Vec<Vec<f64>> = if n_eval == 1 && n_f > 1 {
                        (0..n_f).into_par_iter().map(sample_flow_member).collect()
                    } else {
                        (0..n_f).map(sample_flow_member).collect()
                    };
                    #[cfg(not(feature = "parallel"))]
                    let flow_draws: Vec<Vec<f64>> = (0..n_f).map(sample_flow_member).collect();

                    for (fi, tmp_th) in flow_draws.into_iter().enumerate() {
                        for (k, &s) in slots[fi].iter().enumerate() {
                            obs_s[s * d_theta..(s + 1) * d_theta]
                                .copy_from_slice(&tmp_th[k * d_theta..(k + 1) * d_theta]);
                        }
                    }

                    // 2. Sample from each active MDN member reusing precomputed heads.
                    let mut th_std = vec![0.0; d_theta];
                    let mut r_buf = vec![0.0; d_theta];
                    let mut z_buf_m = vec![0.0; d_theta];
                    for (mi, m) in mdns.iter().enumerate() {
                        let comp_slots = &slots[n_f + mi];
                        if comp_slots.is_empty() {
                            continue;
                        }
                        let head = &mdn_heads[mi];
                        for &s in comp_slots {
                            let mut rng = Substream::from_phase_key(prod_key, e as u32, s as u64);
                            let dst = &mut obs_s[s * d_theta..(s + 1) * d_theta];
                            let _ = m.sample_one_from_out(
                                head,
                                &mut rng,
                                dst,
                                &mut th_std,
                                &mut r_buf,
                                &mut z_buf_m,
                            );
                        }
                    }

                    // 3. Evaluate exact mixture log-density across all active members via compact batched GEMM.
                    let mut member_lps: Vec<Vec<f64>> = vec![vec![0.0; n_samples_per_eval]; m_tot];
                    #[cfg(feature = "parallel")]
                    if n_eval == 1 && n_samples_per_eval >= 64 && n_f > 0 {
                        member_lps[..n_f]
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(fi, dst)| {
                                let f = &flows[fi];
                                let chunk = 64;
                                dst.par_chunks_mut(chunk)
                                    .zip(obs_s.par_chunks(chunk * d_theta))
                                    .for_each_init(
                                        || FlowInferScratch::new(f, chunk),
                                        |iws, (lq_ch, th_ch)| {
                                            let c = lq_ch.len();
                                            f.log_density_batch_for_ctx(
                                                &flow_ctxs[fi],
                                                th_ch,
                                                c,
                                                lq_ch,
                                                iws,
                                            );
                                        },
                                    );
                            });
                    } else {
                        for (fi, f) in flows.iter().enumerate() {
                            let mut iws = FlowInferScratch::new(f, n_samples_per_eval.clamp(1, 64));
                            f.log_density_batch_for_ctx(
                                &flow_ctxs[fi],
                                obs_s,
                                n_samples_per_eval,
                                &mut member_lps[fi],
                                &mut iws,
                            );
                        }
                    }
                    #[cfg(not(feature = "parallel"))]
                    {
                        for (fi, f) in flows.iter().enumerate() {
                            let mut iws = FlowInferScratch::new(f, n_samples_per_eval.clamp(1, 64));
                            f.log_density_batch_for_ctx(
                                &flow_ctxs[fi],
                                obs_s,
                                n_samples_per_eval,
                                &mut member_lps[fi],
                                &mut iws,
                            );
                        }
                    }

                    for (mi, m) in mdns.iter().enumerate() {
                        m.log_density_batch_from_head(
                            &mdn_heads[mi],
                            obs_s,
                            n_samples_per_eval,
                            &mut member_lps[n_f + mi],
                        );
                    }

                    let mut terms = vec![f64::NEG_INFINITY; m_tot];
                    for s in 0..n_samples_per_eval {
                        for m in 0..m_tot {
                            terms[m] = log_w[m] + member_lps[m][s];
                        }
                        obs_lq[s] = log_sum_exp(&terms);
                    }
                };

                #[cfg(feature = "parallel")]
                if n_eval > 1 {
                    samples
                        .par_chunks_mut(n_samples_per_eval * d_theta)
                        .zip(log_q.par_chunks_mut(n_samples_per_eval))
                        .enumerate()
                        .for_each(|(e, (obs_s, obs_lq))| sample_one_obs(e, obs_s, obs_lq));
                    return Ok((samples, log_q));
                }

                for e in 0..n_eval {
                    let obs_s = &mut samples
                        [e * n_samples_per_eval * d_theta..(e + 1) * n_samples_per_eval * d_theta];
                    let obs_lq = &mut log_q[e * n_samples_per_eval..(e + 1) * n_samples_per_eval];
                    sample_one_obs(e, obs_s, obs_lq);
                }
                Ok((samples, log_q))
            }
        }
    }
}

// ============================================================================
// Permutation-Invariant DeepSet Encoder (`DeepSetEncoder` + `CascadeDeepSetSbi`)
// ============================================================================

/// Configuration for joint training of [`DeepSetEncoder`] + MDN posterior head.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeepSetConfig {
    /// Element embedding dimension produced by `psi(x_i)` (default `32`).
    pub embed_dim: usize,
    /// Permutation-invariant summary dimension produced by `rho(...)` (default `16`).
    pub summary_dim: usize,
    /// Hidden width for `psi`, `rho`, and MDN head (default `48`).
    pub hidden_dim: usize,
    /// Number of MDN mixture components `K` (default `4`).
    pub n_components: usize,
    /// Maximum training epochs (default `120`).
    pub max_epochs: usize,
    /// Mini-batch size (number of observation sets per Adam step, default `64`).
    pub batch_size: usize,
    /// Peak Adam learning rate (default `3e-3`).
    pub learning_rate: f64,
    /// L2 weight decay coefficient (default `1e-4`).
    pub weight_decay: f64,
    /// Early-stopping patience on validation NLL (default `20`).
    pub patience: usize,
    /// Fraction of training sets held out for validation (default `0.10`).
    pub val_fraction: f64,
    /// Deterministic Philox root seed (default `42`).
    pub seed: u64,
}

impl Default for DeepSetConfig {
    fn default() -> Self {
        Self {
            embed_dim: 32,
            summary_dim: 16,
            hidden_dim: 48,
            n_components: 4,
            max_epochs: 120,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 1e-4,
            patience: 20,
            val_fraction: 0.10,
            seed: 42,
        }
    }
}

/// Training summary emitted alongside [`CascadeDeepSetSbi`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeepSetSummary {
    /// Number of training observation sets.
    pub n_train: usize,
    /// Number of held-out validation observation sets.
    pub n_val: usize,
    /// Per-element observation dimension `d_x`.
    pub d_x: usize,
    /// Parameter dimension `d_theta`.
    pub d_theta: usize,
    /// Element embedding dimension (`psi` output).
    pub embed_dim: usize,
    /// Set summary dimension (`rho` output).
    pub summary_dim: usize,
    /// Number of MDN mixture components `K`.
    pub n_components: usize,
    /// Total epochs executed.
    pub epochs_run: usize,
    /// Best validation epoch (1-based).
    pub best_epoch: usize,
    /// Final training NLL (standardized space).
    pub final_train_nll: f64,
    /// Best validation NLL (standardized space).
    pub best_val_nll: f64,
}

/// Strictly permutation-invariant encoder for variable-`N` exchangeable sets `{x_1, ..., x_N}`:
/// `rho(concat(mean(psi(x_i)), std(psi(x_i)), max(psi(x_i))))`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeepSetEncoder {
    d_x: usize,
    embed_dim: usize,
    summary_dim: usize,
    hidden_dim: usize,
    mu_x: Vec<f64>,
    sd_x: Vec<f64>,
    psi0: LinearLayer,
    psi1: LinearLayer,
    rho0: LinearLayer,
    rho1: LinearLayer,
}

impl DeepSetEncoder {
    /// Per-element input dimension `d_x`.
    #[inline]
    #[must_use]
    pub const fn d_x(&self) -> usize {
        self.d_x
    }

    /// Output summary dimension of `rho(...)`.
    #[inline]
    #[must_use]
    pub const fn summary_dim(&self) -> usize {
        self.summary_dim
    }

    fn param_count(&self) -> usize {
        self.psi0.param_count()
            + self.psi1.param_count()
            + self.rho0.param_count()
            + self.rho1.param_count()
    }

    /// Encode a variable-`N` exchangeable set `obs_set` (`[n_obs, d_x]` row-major) into a
    /// strictly permutation-invariant summary vector of length `summary_dim`.
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] if `n_obs == 0` or `obs_set.len() != n_obs * d_x`.
    pub fn encode_set(&self, obs_set: &[f64], n_obs: usize) -> Result<Vec<f64>, OracleError> {
        if n_obs == 0 || obs_set.len() != n_obs * self.d_x {
            return Err(OracleError::DomainError {
                message: format!(
                    "DeepSetEncoder::encode_set requires n_obs >= 1 and len == n_obs * d_x (got n_obs={n_obs}, len={}, d_x={})",
                    obs_set.len(),
                    self.d_x
                ),
            });
        }
        let d_x = self.d_x;
        let d_in_psi = 2 * d_x;
        let h = self.hidden_dim;
        let e = self.embed_dim;

        let mut x_all = vec![0.0; n_obs * d_in_psi];
        let mut pz0_all = vec![0.0; n_obs * h];
        let mut ph0_all = vec![0.0; n_obs * h];
        let mut pz1_all = vec![0.0; n_obs * e];
        let mut all_emb = vec![0.0; n_obs * e];

        for i in 0..n_obs {
            let row = &obs_set[i * d_x..(i + 1) * d_x];
            let xs = &mut x_all[i * d_in_psi..(i + 1) * d_in_psi];
            for j in 0..d_x {
                let v = (row[j] - self.mu_x[j]) / self.sd_x[j];
                xs[j] = v;
                xs[d_x + j] = signed_log1p(v);
            }
        }
        self.psi0.forward_batch(&x_all, n_obs, &mut pz0_all);
        for k in 0..(n_obs * h) {
            ph0_all[k] = silu(pz0_all[k]);
        }
        self.psi1.forward_batch(&ph0_all, n_obs, &mut pz1_all);
        for k in 0..(n_obs * e) {
            all_emb[k] = silu(pz1_all[k]);
        }

        let inv_n = 1.0 / (n_obs as f64);
        let mut pooled = vec![0.0; 3 * e + 1];
        for k in 0..e {
            let mut sum = 0.0;
            let mut mx = f64::NEG_INFINITY;
            for i in 0..n_obs {
                let v = all_emb[i * e + k];
                sum += v;
                if v > mx {
                    mx = v;
                }
            }
            let mean = sum * inv_n;
            let mut var = 0.0;
            for i in 0..n_obs {
                let diff = all_emb[i * e + k] - mean;
                var += diff * diff;
            }
            let sd = (var * inv_n + 1e-6).sqrt();
            pooled[k] = mean;
            pooled[e + k] = sd;
            pooled[2 * e + k] = mx;
        }
        pooled[3 * e] = (n_obs as f64).ln();

        let mut rz0 = vec![0.0; h];
        let mut rh0 = vec![0.0; h];
        let mut summary = vec![0.0; self.summary_dim];
        self.rho0.forward(&pooled, &mut rz0);
        for k in 0..h {
            rh0[k] = silu(rz0[k]);
        }
        self.rho1.forward(&rh0, &mut summary);
        Ok(summary)
    }
}

/// Jointly trained [`DeepSetEncoder`] + full-Cholesky MDN density head for variable-`N`
/// exchangeable observation sets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeDeepSetSbi {
    /// Permutation-invariant set encoder `rho(concat(mean(psi), std(psi), max(psi)))`.
    pub encoder: DeepSetEncoder,
    d_theta: usize,
    n_components: usize,
    hidden_dim: usize,
    mu_th: Vec<f64>,
    sd_th: Vec<f64>,
    log_det_sd_th: f64,
    head_l0: LinearLayer,
    head_l1: LinearLayer,
    head_out: LinearLayer,
}

#[derive(Clone, Debug)]
struct DeepSetGrads {
    g_psi0_w: Vec<f64>,
    g_psi0_b: Vec<f64>,
    g_psi1_w: Vec<f64>,
    g_psi1_b: Vec<f64>,
    g_rho0_w: Vec<f64>,
    g_rho0_b: Vec<f64>,
    g_rho1_w: Vec<f64>,
    g_rho1_b: Vec<f64>,
    g_h0_w: Vec<f64>,
    g_h0_b: Vec<f64>,
    g_h1_w: Vec<f64>,
    g_h1_b: Vec<f64>,
    g_ho_w: Vec<f64>,
    g_ho_b: Vec<f64>,
    loss_sum: f64,
}

impl DeepSetGrads {
    fn zeros_like(m: &CascadeDeepSetSbi) -> Self {
        Self {
            g_psi0_w: vec![0.0; m.encoder.psi0.w.len()],
            g_psi0_b: vec![0.0; m.encoder.psi0.b.len()],
            g_psi1_w: vec![0.0; m.encoder.psi1.w.len()],
            g_psi1_b: vec![0.0; m.encoder.psi1.b.len()],
            g_rho0_w: vec![0.0; m.encoder.rho0.w.len()],
            g_rho0_b: vec![0.0; m.encoder.rho0.b.len()],
            g_rho1_w: vec![0.0; m.encoder.rho1.w.len()],
            g_rho1_b: vec![0.0; m.encoder.rho1.b.len()],
            g_h0_w: vec![0.0; m.head_l0.w.len()],
            g_h0_b: vec![0.0; m.head_l0.b.len()],
            g_h1_w: vec![0.0; m.head_l1.w.len()],
            g_h1_b: vec![0.0; m.head_l1.b.len()],
            g_ho_w: vec![0.0; m.head_out.w.len()],
            g_ho_b: vec![0.0; m.head_out.b.len()],
            loss_sum: 0.0,
        }
    }

    fn zero_out(&mut self) {
        for v in [
            &mut self.g_psi0_w,
            &mut self.g_psi0_b,
            &mut self.g_psi1_w,
            &mut self.g_psi1_b,
            &mut self.g_rho0_w,
            &mut self.g_rho0_b,
            &mut self.g_rho1_w,
            &mut self.g_rho1_b,
            &mut self.g_h0_w,
            &mut self.g_h0_b,
            &mut self.g_h1_w,
            &mut self.g_h1_b,
            &mut self.g_ho_w,
            &mut self.g_ho_b,
        ] {
            v.fill(0.0);
        }
        self.loss_sum = 0.0;
    }

    #[cfg(feature = "parallel")]
    fn add_assign(&mut self, other: &Self) {
        let pairs: [(&mut [f64], &[f64]); 14] = [
            (&mut self.g_psi0_w, &other.g_psi0_w),
            (&mut self.g_psi0_b, &other.g_psi0_b),
            (&mut self.g_psi1_w, &other.g_psi1_w),
            (&mut self.g_psi1_b, &other.g_psi1_b),
            (&mut self.g_rho0_w, &other.g_rho0_w),
            (&mut self.g_rho0_b, &other.g_rho0_b),
            (&mut self.g_rho1_w, &other.g_rho1_w),
            (&mut self.g_rho1_b, &other.g_rho1_b),
            (&mut self.g_h0_w, &other.g_h0_w),
            (&mut self.g_h0_b, &other.g_h0_b),
            (&mut self.g_h1_w, &other.g_h1_w),
            (&mut self.g_h1_b, &other.g_h1_b),
            (&mut self.g_ho_w, &other.g_ho_w),
            (&mut self.g_ho_b, &other.g_ho_b),
        ];
        for (dst, src) in pairs {
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        }
        self.loss_sum += other.loss_sum;
    }

    fn l2_norm_sq(&self) -> f64 {
        let s = |v: &[f64]| -> f64 { v.iter().map(|&x| x * x).sum() };
        s(&self.g_psi0_w)
            + s(&self.g_psi0_b)
            + s(&self.g_psi1_w)
            + s(&self.g_psi1_b)
            + s(&self.g_rho0_w)
            + s(&self.g_rho0_b)
            + s(&self.g_rho1_w)
            + s(&self.g_rho1_b)
            + s(&self.g_h0_w)
            + s(&self.g_h0_b)
            + s(&self.g_h1_w)
            + s(&self.g_h1_b)
            + s(&self.g_ho_w)
            + s(&self.g_ho_b)
    }

    fn scale(&mut self, fac: f64) {
        for v in [
            &mut self.g_psi0_w,
            &mut self.g_psi0_b,
            &mut self.g_psi1_w,
            &mut self.g_psi1_b,
            &mut self.g_rho0_w,
            &mut self.g_rho0_b,
            &mut self.g_rho1_w,
            &mut self.g_rho1_b,
            &mut self.g_h0_w,
            &mut self.g_h0_b,
            &mut self.g_h1_w,
            &mut self.g_h1_b,
            &mut self.g_ho_w,
            &mut self.g_ho_b,
        ] {
            for x in v.iter_mut() {
                *x *= fac;
            }
        }
    }
}

/// Reusable per-worker forward/backward scratch buffers for [`CascadeDeepSetSbi`],
/// hoisting all ~33 per-set `Vec` allocations out of `forward_backward_set`.
struct DeepSetScratch {
    x_all: Vec<f64>,
    pz0_all: Vec<f64>,
    ph0_all: Vec<f64>,
    pz1_all: Vec<f64>,
    emb_all: Vec<f64>,
    dpz1_all: Vec<f64>,
    dph0_all: Vec<f64>,
    dpz0_all: Vec<f64>,
    dx_unused_all: Vec<f64>,
    pooled: Vec<f64>,
    argmax: Vec<usize>,
    rz0: Vec<f64>,
    rh0: Vec<f64>,
    summary: Vec<f64>,
    hz0: Vec<f64>,
    hh0: Vec<f64>,
    hz1: Vec<f64>,
    hh1: Vec<f64>,
    out: Vec<f64>,
    d_out: Vec<f64>,
    r_all: Vec<f64>,
    z_all: Vec<f64>,
    dhh1: Vec<f64>,
    dhz1: Vec<f64>,
    dhh0: Vec<f64>,
    dhz0: Vec<f64>,
    d_summary: Vec<f64>,
    drh0: Vec<f64>,
    drz0: Vec<f64>,
    d_pooled: Vec<f64>,
}

impl DeepSetScratch {
    fn new(m: &CascadeDeepSetSbi) -> Self {
        let h = m.hidden_dim;
        let e = m.encoder.embed_dim;
        let s_dim = m.encoder.summary_dim;
        let d_out = m.d_out();
        let d = m.d_theta;
        Self {
            x_all: Vec::new(),
            pz0_all: Vec::new(),
            ph0_all: Vec::new(),
            pz1_all: Vec::new(),
            emb_all: Vec::new(),
            dpz1_all: Vec::new(),
            dph0_all: Vec::new(),
            dpz0_all: Vec::new(),
            dx_unused_all: Vec::new(),
            pooled: vec![0.0; 3 * e + 1],
            argmax: vec![0; e],
            rz0: vec![0.0; h],
            rh0: vec![0.0; h],
            summary: vec![0.0; s_dim],
            hz0: vec![0.0; h],
            hh0: vec![0.0; h],
            hz1: vec![0.0; h],
            hh1: vec![0.0; h],
            out: vec![0.0; d_out],
            d_out: vec![0.0; d_out],
            r_all: vec![0.0; MAX_MDN_COMPONENTS * d],
            z_all: vec![0.0; MAX_MDN_COMPONENTS * d],
            dhh1: vec![0.0; h],
            dhz1: vec![0.0; h],
            dhh0: vec![0.0; h],
            dhz0: vec![0.0; h],
            d_summary: vec![0.0; s_dim],
            drh0: vec![0.0; h],
            drz0: vec![0.0; h],
            d_pooled: vec![0.0; 3 * e + 1],
        }
    }

    fn ensure_n_obs(&mut self, n_obs: usize, d_in_psi: usize, h: usize, e: usize) {
        if self.x_all.len() < n_obs * d_in_psi {
            self.x_all.resize(n_obs * d_in_psi, 0.0);
            self.dx_unused_all.resize(n_obs * d_in_psi, 0.0);
        }
        if self.pz0_all.len() < n_obs * h {
            self.pz0_all.resize(n_obs * h, 0.0);
            self.ph0_all.resize(n_obs * h, 0.0);
            self.dph0_all.resize(n_obs * h, 0.0);
            self.dpz0_all.resize(n_obs * h, 0.0);
        }
        if self.pz1_all.len() < n_obs * e {
            self.pz1_all.resize(n_obs * e, 0.0);
            self.emb_all.resize(n_obs * e, 0.0);
            self.dpz1_all.resize(n_obs * e, 0.0);
        }
    }
}

impl CascadeDeepSetSbi {
    /// Parameter dimension `d_theta`.
    #[inline]
    #[must_use]
    pub const fn d_theta(&self) -> usize {
        self.d_theta
    }

    #[inline]
    const fn d_out(&self) -> usize {
        let k = self.n_components;
        let d = self.d_theta;
        k + k * d + k * chol_len(d)
    }

    fn forward_head(&self, summary: &[f64]) -> Vec<f64> {
        let h = self.hidden_dim;
        let mut z0 = vec![0.0; h];
        let mut h0 = vec![0.0; h];
        let mut z1 = vec![0.0; h];
        let mut h1 = vec![0.0; h];
        let mut out = vec![0.0; self.d_out()];
        self.head_l0.forward(summary, &mut z0);
        for i in 0..h {
            h0[i] = silu(z0[i]);
        }
        self.head_l1.forward(&h0, &mut z1);
        for i in 0..h {
            h1[i] = h0[i] + silu(z1[i]);
        }
        self.head_out.forward(&h1, &mut out);
        out
    }

    fn log_density_std_from_head(&self, head_out: &[f64], theta_std: &[f64]) -> f64 {
        let k_n = self.n_components;
        let d = self.d_theta;
        let clen = chol_len(d);
        let logits = &head_out[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let mu_base = k_n;
        let chol_base = k_n + k_n * d;
        let const_norm = -(d as f64) * HALF_LN_2PI;
        let mut r_buf = vec![0.0; d];
        let mut comp_lps = [f64::NEG_INFINITY; MAX_MDN_COMPONENTS];
        for k in 0..k_n {
            let log_pi = logits[k] - lse_logits;
            let mu_k = &head_out[mu_base + k * d..mu_base + (k + 1) * d];
            let l_k = &head_out[chol_base + k * clen..chol_base + (k + 1) * clen];
            for i in 0..d {
                r_buf[i] = theta_std[i] - mu_k[i];
            }
            let mut log_det = 0.0;
            let mut quad = 0.0;
            for i in 0..d {
                let a_ii = l_k[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                let l_ii = a_ii.exp();
                log_det += a_ii;
                let mut zi = l_ii * r_buf[i];
                let row_off = i * (i + 1) / 2;
                for j in 0..i {
                    zi += l_k[row_off + j] * r_buf[j];
                }
                quad += zi * zi;
            }
            comp_lps[k] = log_pi + log_det + const_norm - 0.5 * quad;
        }
        log_sum_exp(&comp_lps[..k_n])
    }

    #[allow(clippy::too_many_lines)]
    fn forward_backward_set(
        &self,
        obs_set: &[f64],
        n_obs: usize,
        theta_std: &[f64],
        ws: &mut DeepSetScratch,
        grads: &mut DeepSetGrads,
    ) {
        let d_x = self.encoder.d_x;
        let d_in_psi = 2 * d_x;
        let h = self.hidden_dim;
        let e = self.encoder.embed_dim;
        let d_out = self.d_out();

        ws.ensure_n_obs(n_obs, d_in_psi, h, e);

        // 1. Batched GEMM forward psi over all N elements in the set (with signed_log1p).
        for i in 0..n_obs {
            let row = &obs_set[i * d_x..(i + 1) * d_x];
            let xs = &mut ws.x_all[i * d_in_psi..(i + 1) * d_in_psi];
            for j in 0..d_x {
                let v = (row[j] - self.encoder.mu_x[j]) / self.encoder.sd_x[j];
                xs[j] = v;
                xs[d_x + j] = signed_log1p(v);
            }
        }
        self.encoder
            .psi0
            .forward_batch(&ws.x_all, n_obs, &mut ws.pz0_all);
        for k in 0..(n_obs * h) {
            ws.ph0_all[k] = silu(ws.pz0_all[k]);
        }
        self.encoder
            .psi1
            .forward_batch(&ws.ph0_all, n_obs, &mut ws.pz1_all);
        for k in 0..(n_obs * e) {
            ws.emb_all[k] = silu(ws.pz1_all[k]);
        }

        // 2. Permutation-invariant pooling: concat(mean, std, max, ln(n_obs)).
        let inv_n = 1.0 / (n_obs as f64);
        for k in 0..e {
            let mut sum = 0.0;
            let mut mx = f64::NEG_INFINITY;
            let mut mx_i = 0_usize;
            for i in 0..n_obs {
                let v = ws.emb_all[i * e + k];
                sum += v;
                if v > mx {
                    mx = v;
                    mx_i = i;
                }
            }
            let mean = sum * inv_n;
            let mut var = 0.0;
            for i in 0..n_obs {
                let diff = ws.emb_all[i * e + k] - mean;
                var += diff * diff;
            }
            ws.pooled[k] = mean;
            ws.pooled[e + k] = (var * inv_n + 1e-6).sqrt();
            ws.pooled[2 * e + k] = mx;
            ws.argmax[k] = mx_i;
        }
        ws.pooled[3 * e] = (n_obs as f64).ln();

        // 3. Forward rho -> summary -> MDN head.
        self.encoder.rho0.forward(&ws.pooled, &mut ws.rz0);
        for k in 0..h {
            ws.rh0[k] = silu(ws.rz0[k]);
        }
        self.encoder.rho1.forward(&ws.rh0, &mut ws.summary);

        self.head_l0.forward(&ws.summary, &mut ws.hz0);
        for k in 0..h {
            ws.hh0[k] = silu(ws.hz0[k]);
        }
        self.head_l1.forward(&ws.hh0, &mut ws.hz1);
        for k in 0..h {
            ws.hh1[k] = ws.hh0[k] + silu(ws.hz1[k]);
        }
        self.head_out.forward(&ws.hh1, &mut ws.out);

        // 4. MDN loss & d_out with cached Cholesky forward-solves (zero duplicate solves).
        let k_n = self.n_components;
        let d = self.d_theta;
        let clen = chol_len(d);
        let logits = &ws.out[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let mu_base = k_n;
        let chol_base = k_n + k_n * d;
        let const_norm = -(d as f64) * HALF_LN_2PI;

        let mut comp_lps = [f64::NEG_INFINITY; MAX_MDN_COMPONENTS];
        for k in 0..k_n {
            let log_pi = logits[k] - lse_logits;
            let mu_k = &ws.out[mu_base + k * d..mu_base + (k + 1) * d];
            let l_k = &ws.out[chol_base + k * clen..chol_base + (k + 1) * clen];
            let r_k = &mut ws.r_all[k * d..(k + 1) * d];
            let z_k = &mut ws.z_all[k * d..(k + 1) * d];
            for i in 0..d {
                r_k[i] = theta_std[i] - mu_k[i];
            }
            let mut log_det = 0.0;
            let mut quad = 0.0;
            for i in 0..d {
                let a_ii = l_k[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                let l_ii = a_ii.exp();
                log_det += a_ii;
                let mut zi = l_ii * r_k[i];
                let row_off = i * (i + 1) / 2;
                for j in 0..i {
                    zi += l_k[row_off + j] * r_k[j];
                }
                z_k[i] = zi;
                quad += zi * zi;
            }
            comp_lps[k] = log_pi + log_det + const_norm - 0.5 * quad;
        }
        let log_q = log_sum_exp(&comp_lps[..k_n]);
        if !log_q.is_finite() {
            return;
        }
        grads.loss_sum -= log_q;

        ws.d_out[..d_out].fill(0.0);
        for k in 0..k_n {
            let pi_k = (logits[k] - lse_logits).exp();
            let resp_k = (comp_lps[k] - log_q).exp();
            ws.d_out[k] = pi_k - resp_k;
            if resp_k <= 1e-18 || !resp_k.is_finite() {
                continue;
            }
            let l_k = &ws.out[chol_base + k * clen..chol_base + (k + 1) * clen];
            let r_k = &ws.r_all[k * d..(k + 1) * d];
            let z_k = &ws.z_all[k * d..(k + 1) * d];
            let (d_head_mu, d_chol_all) = ws.d_out.split_at_mut(chol_base);
            let d_mu = &mut d_head_mu[mu_base + k * d..mu_base + (k + 1) * d];
            let d_l = &mut d_chol_all[k * clen..(k + 1) * clen];
            for i in 0..d {
                let zi = z_k[i];
                let rzi = resp_k * zi;
                let a_raw = l_k[tril_idx(i, i)];
                let a_ii = a_raw.clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                let l_ii = a_ii.exp();
                let da = resp_k * (zi * r_k[i] * l_ii - 1.0);
                let saturated =
                    (a_raw <= -LOG_DIAG_CLAMP && da > 0.0) || (a_raw >= LOG_DIAG_CLAMP && da < 0.0);
                d_l[tril_idx(i, i)] = if saturated { 0.0 } else { da };
                d_mu[i] -= rzi * l_ii;
                let row_off = i * (i + 1) / 2;
                for j in 0..i {
                    d_l[row_off + j] = rzi * r_k[j];
                    d_mu[j] -= rzi * l_k[row_off + j];
                }
            }
        }

        // 5. Backprop through MDN head -> d_summary -> rho -> d_pooled -> batched GEMM psi.
        self.head_out.backward_accum(
            &ws.hh1,
            &ws.d_out,
            &mut grads.g_ho_w,
            &mut grads.g_ho_b,
            &mut ws.dhh1,
        );
        for k in 0..h {
            ws.dhz1[k] = ws.dhh1[k] * silu_deriv(ws.hz1[k]);
        }
        self.head_l1.backward_accum(
            &ws.hh0,
            &ws.dhz1,
            &mut grads.g_h1_w,
            &mut grads.g_h1_b,
            &mut ws.dhh0,
        );
        for k in 0..h {
            ws.dhh0[k] += ws.dhh1[k];
            ws.dhz0[k] = ws.dhh0[k] * silu_deriv(ws.hz0[k]);
        }
        self.head_l0.backward_accum(
            &ws.summary,
            &ws.dhz0,
            &mut grads.g_h0_w,
            &mut grads.g_h0_b,
            &mut ws.d_summary,
        );

        self.encoder.rho1.backward_accum(
            &ws.rh0,
            &ws.d_summary,
            &mut grads.g_rho1_w,
            &mut grads.g_rho1_b,
            &mut ws.drh0,
        );
        for k in 0..h {
            ws.drz0[k] = ws.drh0[k] * silu_deriv(ws.rz0[k]);
        }
        self.encoder.rho0.backward_accum(
            &ws.pooled,
            &ws.drz0,
            &mut grads.g_rho0_w,
            &mut grads.g_rho0_b,
            &mut ws.d_pooled,
        );

        // Backprop through (mean, std, max) pooling into batched GEMM psi1 & psi0.
        for i in 0..n_obs {
            let dpz1_row = &mut ws.dpz1_all[i * e..(i + 1) * e];
            for k in 0..e {
                let mean = ws.pooled[k];
                let sd = ws.pooled[e + k];
                let v = ws.emb_all[i * e + k];
                let mut g = ws.d_pooled[k] * inv_n + ws.d_pooled[e + k] * ((v - mean) * inv_n / sd);
                if i == ws.argmax[k] {
                    g += ws.d_pooled[2 * e + k];
                }
                dpz1_row[k] = g * silu_deriv(ws.pz1_all[i * e + k]);
            }
        }
        self.encoder.psi1.backward_batch_accum(
            &ws.ph0_all,
            &ws.dpz1_all,
            n_obs,
            &mut grads.g_psi1_w,
            &mut grads.g_psi1_b,
            &mut ws.dph0_all,
        );
        for k in 0..(n_obs * h) {
            ws.dpz0_all[k] = ws.dph0_all[k] * silu_deriv(ws.pz0_all[k]);
        }
        self.encoder.psi0.backward_batch_accum(
            &ws.x_all,
            &ws.dpz0_all,
            n_obs,
            &mut grads.g_psi0_w,
            &mut grads.g_psi0_b,
            &mut ws.dx_unused_all,
        );
    }

    fn adam_step(&mut self, adam: &mut AdamState, grads: &DeepSetGrads, lr: f64, wd: f64) {
        adam.t += 1;
        let t_i = adam.t as i32;
        let bc1 = 1.0 - 0.9_f64.powi(t_i);
        let bc2 = 1.0 - 0.999_f64.powi(t_i);
        let mut off = 0_usize;

        let mut apply = |p: &mut [f64], g: &[f64], decay: f64| {
            let n = p.len();
            AdamState::step_slice(
                p,
                g,
                &mut adam.m[off..off + n],
                &mut adam.v[off..off + n],
                lr,
                decay,
                bc1,
                bc2,
            );
            off += n;
        };
        apply(&mut self.encoder.psi0.w, &grads.g_psi0_w, wd);
        apply(&mut self.encoder.psi0.b, &grads.g_psi0_b, 0.0);
        apply(&mut self.encoder.psi1.w, &grads.g_psi1_w, wd);
        apply(&mut self.encoder.psi1.b, &grads.g_psi1_b, 0.0);
        apply(&mut self.encoder.rho0.w, &grads.g_rho0_w, wd);
        apply(&mut self.encoder.rho0.b, &grads.g_rho0_b, 0.0);
        apply(&mut self.encoder.rho1.w, &grads.g_rho1_w, wd);
        apply(&mut self.encoder.rho1.b, &grads.g_rho1_b, 0.0);
        apply(&mut self.head_l0.w, &grads.g_h0_w, wd);
        apply(&mut self.head_l0.b, &grads.g_h0_b, 0.0);
        apply(&mut self.head_l1.w, &grads.g_h1_w, wd);
        apply(&mut self.head_l1.b, &grads.g_h1_b, 0.0);
        apply(&mut self.head_out.w, &grads.g_ho_w, wd);
        apply(&mut self.head_out.b, &grads.g_ho_b, 0.0);
    }

    /// Jointly train a [`DeepSetEncoder`] and MDN density head on variable-`N` exchangeable
    /// observation sets.
    ///
    /// Each element `sets[m]` is a flat row-major `[n_m, d_x]` slice with `n_m >= 1`.
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] if dimensions or set lengths are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        sets: &[&[f64]],
        d_x: usize,
        train_theta: &[f64],
        d_theta: usize,
        config: &DeepSetConfig,
    ) -> Result<(Self, DeepSetSummary), OracleError> {
        let n_sets = sets.len();
        if n_sets < 4 || d_x == 0 || d_theta == 0 {
            return Err(OracleError::DomainError {
                message: format!(
                    "CascadeDeepSetSbi requires n_sets >= 4, d_x >= 1, d_theta >= 1 (got n_sets={n_sets}, d_x={d_x}, d_theta={d_theta})"
                ),
            });
        }
        if train_theta.len() != n_sets * d_theta {
            return Err(OracleError::DomainError {
                message: format!(
                    "CascadeDeepSetSbi train_theta length mismatch: got {}, expected {}",
                    train_theta.len(),
                    n_sets * d_theta
                ),
            });
        }
        for (m, s) in sets.iter().enumerate() {
            if s.is_empty() || !s.len().is_multiple_of(d_x) {
                return Err(OracleError::DomainError {
                    message: format!(
                        "CascadeDeepSetSbi set {m} has invalid length {} for d_x={d_x}",
                        s.len()
                    ),
                });
            }
        }

        let embed_dim = config.embed_dim.clamp(4, 256);
        let summary_dim = config.summary_dim.clamp(4, 256);
        let hidden = config.hidden_dim.clamp(8, 256);
        let k = config.n_components.clamp(1, MAX_MDN_COMPONENTS);
        let max_epochs = config.max_epochs.max(1);
        let batch_size = config.batch_size.max(8).min(n_sets);

        let mut perm: Vec<usize> = (0..n_sets).collect();
        let mut split_rng = Substream::new(config.seed, PhaseDomain::Pilot, 0x5B30_0001, 0);
        for i in (1..n_sets).rev() {
            let j = (split_rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }

        #[allow(clippy::cast_sign_loss)]
        let n_val = if n_sets >= 20 && config.val_fraction > 0.0 {
            ((n_sets as f64) * config.val_fraction.clamp(0.05, 0.35)).round() as usize
        } else {
            0
        }
        .min(n_sets / 2);
        let n_tr = n_sets - n_val;
        let tr_indices = &perm[0..n_tr];
        let val_indices = &perm[n_tr..n_sets];

        let mut all_tr_x = Vec::new();
        let mut tr_th_raw = Vec::with_capacity(n_tr * d_theta);
        for &idx in tr_indices {
            all_tr_x.extend_from_slice(sets[idx]);
            tr_th_raw.extend_from_slice(&train_theta[idx * d_theta..(idx + 1) * d_theta]);
        }
        let n_total_obs = all_tr_x.len() / d_x;
        let (mu_x, sd_x) = compute_mean_sd(&all_tr_x, n_total_obs, d_x);
        let (mu_th, sd_th) = compute_mean_sd(&tr_th_raw, n_tr, d_theta);
        let log_det_sd_th: f64 = sd_th.iter().map(|s| s.ln()).sum();

        let mut init_rng = Substream::new(config.seed, PhaseDomain::Pilot, 0x5B30_0002, 0);
        let encoder = DeepSetEncoder {
            d_x,
            embed_dim,
            summary_dim,
            hidden_dim: hidden,
            mu_x,
            sd_x,
            psi0: LinearLayer::new_xavier(2 * d_x, hidden, 1.0, &mut init_rng),
            psi1: LinearLayer::new_xavier(hidden, embed_dim, 0.5, &mut init_rng),
            rho0: LinearLayer::new_xavier(3 * embed_dim + 1, hidden, 1.0, &mut init_rng),
            rho1: LinearLayer::new_xavier(hidden, summary_dim, 0.5, &mut init_rng),
        };
        let d_out = k + k * d_theta + k * chol_len(d_theta);
        let head_l0 = LinearLayer::new_xavier(summary_dim, hidden, 1.0, &mut init_rng);
        let head_l1 = LinearLayer::new_xavier(hidden, hidden, 0.5, &mut init_rng);
        let mut head_out = LinearLayer::new_xavier(hidden, d_out, 0.1, &mut init_rng);
        if k > 1 {
            for comp in 0..k {
                for j in 0..d_theta {
                    head_out.b[k + comp * d_theta + j] = 0.4 * init_rng.normal_f64();
                }
            }
        }

        let mut model = Self {
            encoder,
            d_theta,
            n_components: k,
            hidden_dim: hidden,
            mu_th,
            sd_th,
            log_det_sd_th,
            head_l0,
            head_l1,
            head_out,
        };

        let mut tr_t = vec![0.0; n_tr * d_theta];
        for (slot, &idx) in tr_indices.iter().enumerate() {
            let th = &train_theta[idx * d_theta..(idx + 1) * d_theta];
            for j in 0..d_theta {
                tr_t[slot * d_theta + j] = (th[j] - model.mu_th[j]) / model.sd_th[j];
            }
        }
        let mut val_t = vec![0.0; n_val * d_theta];
        for (slot, &idx) in val_indices.iter().enumerate() {
            let th = &train_theta[idx * d_theta..(idx + 1) * d_theta];
            for j in 0..d_theta {
                val_t[slot * d_theta + j] = (th[j] - model.mu_th[j]) / model.sd_th[j];
            }
        }

        let n_params = model.encoder.param_count()
            + model.head_l0.param_count()
            + model.head_l1.param_count()
            + model.head_out.param_count();
        let mut adam = AdamState::new(n_params);
        let mut grads = DeepSetGrads::zeros_like(&model);
        let mut ds_ws = DeepSetScratch::new(&model);
        #[cfg(feature = "parallel")]
        let mut ds_workers: Vec<(DeepSetScratch, DeepSetGrads)> = {
            let n_w = rayon::current_num_threads().clamp(1, 8);
            (0..n_w)
                .map(|_| {
                    (
                        DeepSetScratch::new(&model),
                        DeepSetGrads::zeros_like(&model),
                    )
                })
                .collect()
        };
        let mut order: Vec<usize> = (0..n_tr).collect();
        let shuffle_key = Philox4x32::derive_phase_key(config.seed, PhaseDomain::Pilot);

        let mut best_val_nll = f64::INFINITY;
        let mut best_epoch = 1_usize;
        let mut best_model: Option<Self> = None;
        let mut stale_epochs = 0_usize;
        let mut epochs_run = 0_usize;
        let mut final_train_nll = f64::INFINITY;

        let lr_max = config.learning_rate.max(1e-5);
        let lr_min = 0.05 * lr_max;

        for epoch in 0..max_epochs {
            epochs_run = epoch + 1;
            let progress = (epoch as f64) / (max_epochs.max(1) as f64);
            let lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (PI * progress).cos());

            let mut shuf_rng = Substream::from_phase_key(shuffle_key, 0x5B30_0003, epoch as u64);
            for i in (1..n_tr).rev() {
                let j = (shuf_rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }

            let mut epoch_loss = 0.0;
            let mut start = 0_usize;
            while start < n_tr {
                let end = (start + batch_size).min(n_tr);
                let b_slice = &order[start..end];
                let b_len = b_slice.len();
                #[cfg(feature = "parallel")]
                if b_len >= 16 && ds_workers.len() > 1 {
                    let n_w = ds_workers.len().min(b_len.div_ceil(4)).max(1);
                    let chunk_sz = b_len.div_ceil(n_w);
                    b_slice
                        .par_chunks(chunk_sz)
                        .zip(ds_workers[..n_w].par_iter_mut())
                        .for_each(|(chunk, (local_ws, local_g))| {
                            local_g.zero_out();
                            for &slot in chunk {
                                let orig_idx = tr_indices[slot];
                                let s = sets[orig_idx];
                                let n_obs = s.len() / d_x;
                                let t = &tr_t[slot * d_theta..(slot + 1) * d_theta];
                                model.forward_backward_set(s, n_obs, t, local_ws, local_g);
                            }
                        });
                    grads.zero_out();
                    for (_, cg) in &ds_workers[..n_w] {
                        grads.add_assign(cg);
                    }
                } else {
                    grads.zero_out();
                    for &slot in b_slice {
                        let orig_idx = tr_indices[slot];
                        let s = sets[orig_idx];
                        let n_obs = s.len() / d_x;
                        let t = &tr_t[slot * d_theta..(slot + 1) * d_theta];
                        model.forward_backward_set(s, n_obs, t, &mut ds_ws, &mut grads);
                    }
                }

                #[cfg(not(feature = "parallel"))]
                {
                    grads.zero_out();
                    for &slot in b_slice {
                        let orig_idx = tr_indices[slot];
                        let s = sets[orig_idx];
                        let n_obs = s.len() / d_x;
                        let t = &tr_t[slot * d_theta..(slot + 1) * d_theta];
                        model.forward_backward_set(s, n_obs, t, &mut ds_ws, &mut grads);
                    }
                }
                epoch_loss += grads.loss_sum;
                grads.scale(1.0 / (b_len as f64));
                let gnorm = grads.l2_norm_sq().sqrt();
                if gnorm > 5.0 && gnorm.is_finite() {
                    grads.scale(5.0 / gnorm);
                }
                model.adam_step(&mut adam, &grads, lr, config.weight_decay);
                start = end;
            }

            final_train_nll = epoch_loss / (n_tr as f64);

            if n_val > 0 {
                let mut val_loss = 0.0;
                for (slot, &orig_idx) in val_indices.iter().enumerate() {
                    let s = sets[orig_idx];
                    let n_obs = s.len() / d_x;
                    let summary = model.encoder.encode_set(s, n_obs)?;
                    let head_out = model.forward_head(&summary);
                    let t = &val_t[slot * d_theta..(slot + 1) * d_theta];
                    val_loss -= model.log_density_std_from_head(&head_out, t);
                }
                let val_nll = val_loss / (n_val as f64);
                if val_nll < best_val_nll - 1e-4 {
                    best_val_nll = val_nll;
                    best_epoch = epochs_run;
                    best_model = Some(model.clone());
                    stale_epochs = 0;
                } else {
                    stale_epochs += 1;
                    if config.patience > 0 && stale_epochs >= config.patience {
                        break;
                    }
                }
            } else {
                best_val_nll = final_train_nll;
                best_epoch = epochs_run;
            }
        }

        if let Some(bm) = best_model {
            model = bm;
        }

        let summary = DeepSetSummary {
            n_train: n_tr,
            n_val,
            d_x,
            d_theta,
            embed_dim,
            summary_dim,
            n_components: k,
            epochs_run,
            best_epoch,
            final_train_nll,
            best_val_nll,
        };
        Ok((model, summary))
    }

    /// Evaluate exact `log q(theta | obs_set)` for a variable-`N` exchangeable set.
    ///
    /// # Errors
    /// Returns [`OracleError`] on invalid shapes.
    pub fn log_density(
        &self,
        obs_set: &[f64],
        n_obs: usize,
        theta: &[f64],
    ) -> Result<f64, OracleError> {
        if theta.len() != self.d_theta {
            return Err(OracleError::DimensionMismatch {
                expected: self.d_theta,
                actual: theta.len(),
            });
        }
        let summary = self.encoder.encode_set(obs_set, n_obs)?;
        let head_out = self.forward_head(&summary);
        let mut th_std = vec![0.0; self.d_theta];
        for j in 0..self.d_theta {
            th_std[j] = (theta[j] - self.mu_th[j]) / self.sd_th[j];
        }
        Ok(self.log_density_std_from_head(&head_out, &th_std) - self.log_det_sd_th)
    }

    /// Deterministically sample `n_samples` posterior draws given a variable-`N` exchangeable set.
    ///
    /// # Errors
    /// Returns [`OracleError`] on invalid set shape.
    pub fn sample(
        &self,
        obs_set: &[f64],
        n_obs: usize,
        n_samples: usize,
        seed: u64,
    ) -> Result<(Vec<f64>, Vec<f64>), OracleError> {
        let summary = self.encoder.encode_set(obs_set, n_obs)?;
        let head_out = self.forward_head(&summary);
        let k_n = self.n_components;
        let d = self.d_theta;
        let clen = chol_len(d);
        let logits = &head_out[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

        let mut samples = vec![0.0; n_samples * d];
        let mut log_q = vec![0.0; n_samples];

        #[cfg(feature = "parallel")]
        if n_samples >= 64 {
            samples
                .par_chunks_mut(d)
                .zip(log_q.par_iter_mut())
                .enumerate()
                .for_each(|(s, (slot, lq_out))| {
                    let mut th_std = vec![0.0; d];
                    let mut r_buf = vec![0.0; d];
                    let mut rng = Substream::from_phase_key(prod_key, 0x5B30_0004, s as u64);
                    let u = rng.uniform_f64();
                    let mut acc = 0.0;
                    let mut chosen = k_n - 1;
                    for k in 0..k_n {
                        acc += (logits[k] - lse_logits).exp();
                        if u <= acc {
                            chosen = k;
                            break;
                        }
                    }
                    let mu_k = &head_out[k_n + chosen * d..k_n + (chosen + 1) * d];
                    let l_k = &head_out
                        [k_n + k_n * d + chosen * clen..k_n + k_n * d + (chosen + 1) * clen];
                    for i in 0..d {
                        let eps_i = rng.normal_f64();
                        let a_ii = l_k[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                        let l_ii = a_ii.exp();
                        let row_off = i * (i + 1) / 2;
                        let mut rhs = eps_i;
                        for j in 0..i {
                            rhs -= l_k[row_off + j] * r_buf[j];
                        }
                        r_buf[i] = rhs / l_ii;
                        th_std[i] = mu_k[i] + r_buf[i];
                        slot[i] = self.mu_th[i] + self.sd_th[i] * th_std[i];
                    }
                    *lq_out =
                        self.log_density_std_from_head(&head_out, &th_std) - self.log_det_sd_th;
                });
            return Ok((samples, log_q));
        }

        let mut th_std = vec![0.0; d];
        let mut r_buf = vec![0.0; d];

        for s in 0..n_samples {
            let mut rng = Substream::from_phase_key(prod_key, 0x5B30_0004, s as u64);
            let u = rng.uniform_f64();
            let mut acc = 0.0;
            let mut chosen = k_n - 1;
            for k in 0..k_n {
                acc += (logits[k] - lse_logits).exp();
                if u <= acc {
                    chosen = k;
                    break;
                }
            }
            let mu_k = &head_out[k_n + chosen * d..k_n + (chosen + 1) * d];
            let l_k = &head_out[k_n + k_n * d + chosen * clen..k_n + k_n * d + (chosen + 1) * clen];
            let slot = &mut samples[s * d..(s + 1) * d];
            for i in 0..d {
                let eps_i = rng.normal_f64();
                let a_ii = l_k[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                let l_ii = a_ii.exp();
                let row_off = i * (i + 1) / 2;
                let mut rhs = eps_i;
                for j in 0..i {
                    rhs -= l_k[row_off + j] * r_buf[j];
                }
                r_buf[i] = rhs / l_ii;
                th_std[i] = mu_k[i] + r_buf[i];
                slot[i] = self.mu_th[i] + self.sd_th[i] * th_std[i];
            }
            log_q[s] = self.log_density_std_from_head(&head_out, &th_std) - self.log_det_sd_th;
        }
        Ok((samples, log_q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_mdn_recovers_two_moons_crescents_and_four_modes() {
        // 1. Two-Moons-like 2-mode crescent posterior p(theta | y):
        //    theta in [-1, 1]^2, y = (-|theta_0 + theta_1|/sqrt(2), (-theta_0 + theta_1)/sqrt(2))
        //    + crescent arc around r ~ N(0.1, 0.01^2), alpha ~ U(-pi/2, pi/2).
        let n_train = 2000_usize;
        let mut rng = Substream::new(2026_0501, PhaseDomain::Pilot, 0, 0);
        let mut train_theta = Vec::with_capacity(n_train * 2);
        let mut train_y = Vec::with_capacity(n_train * 2);
        let inv_sqrt2 = 0.5_f64.sqrt();
        for _ in 0..n_train {
            let t0 = 2.0 * rng.uniform_f64() - 1.0;
            let t1 = 2.0 * rng.uniform_f64() - 1.0;
            let a = (rng.uniform_f64() - 0.5) * PI;
            let r = 0.1 + 0.01 * rng.normal_f64();
            let p0 = r * a.cos() + 0.25;
            let p1 = r * a.sin();
            let y0 = p0 - (t0 + t1).abs() * inv_sqrt2;
            let y1 = p1 + (-t0 + t1) * inv_sqrt2;
            train_theta.push(t0);
            train_theta.push(t1);
            train_y.push(y0);
            train_y.push(y1);
        }

        let cfg = CascadeMdnConfig {
            n_components: 4,
            hidden_dim: 48,
            max_epochs: 80,
            batch_size: 256,
            seed: 123,
            ..CascadeMdnConfig::default()
        };
        let (mdn, summary) =
            CascadeMdn::fit(&train_y, n_train, 2, &train_theta, 2, &cfg).expect("fit two moons");
        assert!(summary.best_val_nll.is_finite());

        // At y_obs = (0.0, 0.0), posterior has two symmetric crescents in quadrants (+,+) and (-,-).
        let (samples, log_q) = mdn.sample(&[0.0, 0.0], 1000, 999).expect("sample");
        let mut q_pos = 0_usize;
        let mut q_neg = 0_usize;
        for i in 0..1000 {
            assert!(log_q[i].is_finite());
            let t0 = samples[2 * i];
            let t1 = samples[2 * i + 1];
            if t0 + t1 > 0.0 {
                q_pos += 1;
            } else {
                q_neg += 1;
            }
        }
        assert!(
            q_pos > 250 && q_neg > 250,
            "expected both crescent modes recovered: pos={q_pos}, neg={q_neg}"
        );

        // Verify batch log_density matches sample log_q bit-for-bit (within 1e-12).
        let lq_batch = mdn
            .log_density_batch(&[0.0, 0.0], &samples, 1000)
            .expect("log_density_batch");
        for i in 0..1000 {
            assert!(
                (lq_batch[i] - log_q[i]).abs() < 1e-12,
                "log_q mismatch at {i}: {} vs {}",
                lq_batch[i],
                log_q[i]
            );
        }

        // 2. 4-mode conditional mixture: y = theta^2 + eps (each coord sign +/- is a mode -> 4 modes).
        let n_train4 = 2000_usize;
        let mut rng4 = Substream::new(2026_0502, PhaseDomain::Pilot, 0, 0);
        let mut th4 = Vec::with_capacity(n_train4 * 2);
        let mut y4 = Vec::with_capacity(n_train4 * 2);
        for _ in 0..n_train4 {
            let t0 = 1.5 * rng4.normal_f64();
            let t1 = 1.5 * rng4.normal_f64();
            let y0 = t0 * t0 + 0.15 * rng4.normal_f64();
            let y1 = t1 * t1 + 0.15 * rng4.normal_f64();
            th4.push(t0);
            th4.push(t1);
            y4.push(y0);
            y4.push(y1);
        }
        let cfg4 = CascadeMdnConfig {
            n_components: 6,
            hidden_dim: 48,
            max_epochs: 80,
            batch_size: 256,
            seed: 456,
            ..CascadeMdnConfig::default()
        };
        let (mdn4, summary4) =
            CascadeMdn::fit(&y4, n_train4, 2, &th4, 2, &cfg4).expect("fit 4-mode");
        assert!(summary4.best_val_nll.is_finite());

        // At y_obs = (2.25, 2.25), all 4 modes at (+/-1.5, +/-1.5) should have substantial mass.
        let (s4, _) = mdn4
            .sample(&[2.25, 2.25], 1200, 777)
            .expect("sample 4-mode");
        let mut counts = [0_usize; 4];
        for i in 0..1200 {
            let t0 = s4[2 * i];
            let t1 = s4[2 * i + 1];
            let idx = (usize::from(t0 > 0.0) << 1) | usize::from(t1 > 0.0);
            counts[idx] += 1;
        }
        for (q, &c) in counts.iter().enumerate() {
            assert!(
                c > 120,
                "expected all 4 modes recovered (quadrant {q} got {c}/1200, counts={counts:?})"
            );
        }
    }

    #[test]
    fn deepset_encoder_is_strictly_permutation_invariant_and_variable_n() {
        // Variable-N exchangeable sets: theta = (mu, log_sd), x_i ~ N(mu, exp(log_sd)^2) for N in 5..=25.
        let n_sets = 240_usize;
        let mut rng = Substream::new(2026_0601, PhaseDomain::Pilot, 0, 0);
        let mut raw_sets: Vec<Vec<f64>> = Vec::with_capacity(n_sets);
        let mut train_theta = Vec::with_capacity(n_sets * 2);
        for m in 0..n_sets {
            let mu = 1.5 * rng.normal_f64();
            let log_sd = -0.3 + 0.4 * rng.normal_f64();
            let sd = log_sd.exp();
            let n_obs = 5 + (m % 21); // variable N in [5, 25]
            let mut s = Vec::with_capacity(n_obs * 2);
            for _ in 0..n_obs {
                let x0 = mu + sd * rng.normal_f64();
                let x1 = -0.5 * mu + sd * rng.normal_f64();
                s.push(x0);
                s.push(x1);
            }
            raw_sets.push(s);
            train_theta.push(mu);
            train_theta.push(log_sd);
        }
        let set_refs: Vec<&[f64]> = raw_sets.iter().map(Vec::as_slice).collect();
        let cfg = DeepSetConfig {
            embed_dim: 16,
            summary_dim: 12,
            hidden_dim: 32,
            n_components: 2,
            max_epochs: 60,
            batch_size: 32,
            seed: 77,
            ..DeepSetConfig::default()
        };
        let (model, summary) =
            CascadeDeepSetSbi::fit(&set_refs, 2, &train_theta, 2, &cfg).expect("fit DeepSet");
        assert!(summary.best_val_nll.is_finite());

        // Test exact permutation invariance across two different set sizes (N = 7 and N = 19).
        for &n_test in &[7_usize, 19_usize] {
            let mut obs = Vec::with_capacity(n_test * 2);
            let true_mu = 1.25;
            let true_sd = 0.6;
            for _ in 0..n_test {
                obs.push(true_mu + true_sd * rng.normal_f64());
                obs.push(-0.5 * true_mu + true_sd * rng.normal_f64());
            }
            // Reverse/shuffle order of observations.
            let mut perm_obs = Vec::with_capacity(n_test * 2);
            for i in (0..n_test).rev() {
                perm_obs.push(obs[2 * i]);
                perm_obs.push(obs[2 * i + 1]);
            }

            let enc_a = model.encoder.encode_set(&obs, n_test).expect("encode a");
            let enc_b = model
                .encoder
                .encode_set(&perm_obs, n_test)
                .expect("encode b");
            for (k, (&a, &b)) in enc_a.iter().zip(enc_b.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-12,
                    "DeepSet summary not permutation-invariant at N={n_test}, k={k}: {a} vs {b}"
                );
            }

            let lp_a = model
                .log_density(&obs, n_test, &[true_mu, true_sd.ln()])
                .expect("lp a");
            let lp_b = model
                .log_density(&perm_obs, n_test, &[true_mu, true_sd.ln()])
                .expect("lp b");
            assert!(
                (lp_a - lp_b).abs() < 1e-12,
                "DeepSet log_density not permutation-invariant at N={n_test}: {lp_a} vs {lp_b}"
            );
        }

        // Check posterior mean recovery on N = 20 observations from mu = 1.5, sd = 0.5.
        let mut eval_obs = Vec::with_capacity(20 * 2);
        for _ in 0..20 {
            eval_obs.push(1.5 + 0.5 * rng.normal_f64());
            eval_obs.push(-0.75 + 0.5 * rng.normal_f64());
        }
        let (draws, lqs) = model.sample(&eval_obs, 20, 400, 99).expect("sample");
        assert!(lqs.iter().all(|v| v.is_finite()));
        let mean_mu: f64 = (0..400).map(|i| draws[2 * i]).sum::<f64>() / 400.0;
        assert!(
            (mean_mu - 1.5).abs() < 0.6,
            "expected DeepSet posterior mean near 1.5, got {mean_mu}"
        );
    }

    #[test]
    fn cascade_flow_recovers_8d_correlated_non_gaussian_posterior_and_auto_selects() {
        // 8D correlated non-Gaussian posterior:
        // theta_0..7 ~ correlated latent with nonlinear quadratic warp on theta_1, theta_3
        // y = A * theta + noise
        let d_th = 8_usize;
        let d_y = 8_usize;
        let n_train = 1500_usize;
        let mut rng = Substream::new(2026_0602, PhaseDomain::Pilot, 0, 0);
        let mut train_theta = Vec::with_capacity(n_train * d_th);
        let mut train_y = Vec::with_capacity(n_train * d_y);

        for _ in 0..n_train {
            let mut z = [0.0; 8];
            for v in &mut z {
                *v = rng.normal_f64();
            }
            let mut th = [0.0; 8];
            th[0] = z[0];
            th[1] = 0.7 * z[0] + 0.4 * z[0] * z[0] + 0.5 * z[1];
            th[2] = 0.6 * z[1] + 0.7 * z[2];
            th[3] = 0.5 * z[2] - 0.3 * z[2] * z[2] + 0.6 * z[3];
            for j in 4..8 {
                th[j] = 0.6 * th[j - 1] + 0.6 * z[j];
            }
            train_theta.extend_from_slice(&th);
            for j in 0..d_y {
                train_y.push(th[j] + 0.25 * rng.normal_f64());
            }
        }

        let cfg = CascadeFlowConfig {
            n_blocks: 4,
            hidden_dim: 48,
            max_epochs: 70,
            batch_size: 256,
            seed: 314,
            ..CascadeFlowConfig::default()
        };
        let (flow, summary) =
            CascadeFlow::fit(&train_y, n_train, d_y, &train_theta, d_th, &cfg).expect("fit flow");
        assert!(summary.best_val_nll.is_finite());

        // True theta_0 = 1.0, etc.
        let y_obs = [1.0, 1.1, 0.5, 0.2, 0.1, 0.0, 0.0, 0.0];
        let (samples, log_q) = flow.sample(&y_obs, 400, 1234).expect("sample flow");
        for i in 0..20 {
            let th = &samples[i * d_th..(i + 1) * d_th];
            let lq_check = flow.log_density(&y_obs, th).expect("log_density");
            assert!(
                (lq_check - log_q[i]).abs() < 1e-10,
                "CascadeFlow forward/inverse log_density mismatch at {i}: {lq_check} vs {}",
                log_q[i]
            );
        }
        // Check marginal mean recovery for each coordinate (posterior should track y_obs).
        for j in 0..d_th {
            let m: f64 = (0..400).map(|i| samples[i * d_th + j]).sum::<f64>() / 400.0;
            assert!(
                (m - y_obs[j]).abs() < 0.65,
                "8D CascadeFlow dim {j}: expected mean near {}, got {m}",
                y_obs[j]
            );
        }

        // Verify CascadeSbiAuto fits both and selects the better val NLL model cleanly.
        let auto_cfg = CascadeSbiAutoConfig {
            n_components: 2,
            n_flow_blocks: 4,
            hidden_dim: 32,
            max_epochs: 30,
            seed: 55,
        };
        let (auto_model, auto_sum) =
            CascadeSbiAuto::fit(&train_y, n_train, d_y, &train_theta, d_th, &auto_cfg)
                .expect("fit auto");
        assert!(auto_sum.best_val_nll.is_finite());
        assert_eq!(auto_model.selected_model_name(), auto_sum.selected_model);
        let (auto_s, auto_lq) = auto_model
            .sample_eval_batch(&y_obs, 1, 16, 88)
            .expect("auto sample");
        assert_eq!(auto_s.len(), 16 * d_th);
        assert!(auto_lq.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn rqs_forward_inverse_logdet_and_backward_match_finite_differences() {
        let mut rng = Substream::new(2026_0701, PhaseDomain::Pilot, 0xABCD, 0);
        let h = 1e-6;

        // 1. Identity at zero raw parameters.
        let zero_raw = [0.0; RQS_PARAMS_PER_DIM];
        for &x in &[-6.5, -4.9, -1.3, 0.0, 2.7, 4.99, 7.2] {
            let (y, ld) = rqs_forward_1d(x, &zero_raw);
            assert!(
                (y - x).abs() < 1e-12,
                "zero-param RQS not identity: {y} vs {x}"
            );
            assert!(ld.abs() < 1e-12, "zero-param RQS log-det nonzero: {ld}");
        }

        // 2. Random spline parameters: forward/inverse, log-det, and backward vs central finite diffs.
        for trial in 0..8 {
            let mut raw = [0.0; RQS_PARAMS_PER_DIM];
            for v in &mut raw {
                *v = 0.8 * rng.normal_f64();
            }
            for &x in &[-6.0, -3.7, -1.15, 0.23, 2.41, 4.35, 6.5] {
                let (y, ld) = rqs_forward_1d(x, &raw);
                let (x_inv, ld_inv) = rqs_inverse_1d(y, &raw);
                assert!(
                    (x_inv - x).abs() < 1e-11,
                    "trial {trial} x={x}: inverse mismatch {x_inv}"
                );
                assert!(
                    (ld_inv - ld).abs() < 1e-11,
                    "trial {trial} x={x}: inverse log-det mismatch {ld_inv} vs {ld}"
                );

                // Check log-det against finite-diff of forward map.
                let (yp, _) = rqs_forward_1d(x + h, &raw);
                let (ym, _) = rqs_forward_1d(x - h, &raw);
                let fd_ld = ((yp - ym) / (2.0 * h)).ln();
                assert!(
                    (ld - fd_ld).abs() < 1e-6,
                    "trial {trial} x={x}: log-det {ld} vs fd {fd_ld}"
                );

                // Check backward pass for L = gy * y + g_ld * ld.
                let gy = 0.73;
                let g_ld = -1.0;
                let mut d_raw = [0.0; RQS_PARAMS_PER_DIM];
                let dx = rqs_backward_1d(x, &raw, gy, g_ld, &mut d_raw);

                let loss_at = |xv: f64, rv: &[f64]| -> f64 {
                    let (yv, ldv) = rqs_forward_1d(xv, rv);
                    gy * yv + g_ld * ldv
                };
                let fd_dx = (loss_at(x + h, &raw) - loss_at(x - h, &raw)) / (2.0 * h);
                let rel_dx = (dx - fd_dx).abs() / fd_dx.abs().max(1.0);
                assert!(
                    rel_dx < 1e-6,
                    "trial {trial} x={x}: dx analytic={dx} fd={fd_dx} rel={rel_dx}"
                );

                for p in 0..RQS_PARAMS_PER_DIM {
                    let mut rp = raw;
                    let mut rm = raw;
                    rp[p] += h;
                    rm[p] -= h;
                    let fd_p = (loss_at(x, &rp) - loss_at(x, &rm)) / (2.0 * h);
                    let rel_p = (d_raw[p] - fd_p).abs() / fd_p.abs().max(1.0);
                    assert!(
                        rel_p < 1e-6,
                        "trial {trial} x={x} param {p}: analytic={} fd={fd_p} rel={rel_p}",
                        d_raw[p]
                    );
                }
            }
        }

        // 3. End-to-end multi-block RQS CascadeFlow gradient check vs central finite differences.
        let d_y = 2;
        let d_th = 3;
        let d_ctx = 2 * d_y;
        let hidden = 8;
        let mut init_rng = Substream::new(2026_0702, PhaseDomain::Pilot, 1, 0);
        let blocks: Vec<CouplingBlock> = (0..3)
            .map(|b| {
                let (fixed, trans) = build_coupling_mask(d_th, b);
                CouplingBlock::new(
                    fixed,
                    trans,
                    d_th,
                    b,
                    d_ctx,
                    hidden,
                    true,
                    true,
                    &mut init_rng,
                )
            })
            .collect();
        let mut flow = CascadeFlow {
            d_y,
            d_theta: d_th,
            n_blocks: 3,
            hidden_dim: hidden,
            use_rqs: true,
            rqs_bins: RQS_BINS,
            rqs_bound: RQS_BOUND,
            mu_y: vec![0.0; d_y],
            sd_y: vec![1.0; d_y],
            mu_th: vec![0.0; d_th],
            sd_th: vec![1.0; d_th],
            log_det_sd_th: 0.0,
            blocks,
        };
        let tr_x = vec![0.3, -0.4, 0.26, -0.34, -0.5, 0.7, -0.41, 0.53];
        let tr_t = vec![0.4, -0.6, 0.2, -0.8, 0.5, -0.3];
        let indices = [0_usize, 1];
        let mut bws = FlowBatchScratch::new(&flow, 2);
        let mut grads = FlowGrads::zeros_like(&flow);
        flow.forward_backward_batch(&tr_x, &tr_t, &indices, 0.0, None, &mut bws, &mut grads);

        let eval_loss = |f: &CascadeFlow| -> f64 {
            let mut ws = FlowScratch::new(f);
            let mut loss = 0.0;
            for &idx in &indices {
                loss -= f.forward_std_cached(
                    &tr_x[idx * d_ctx..(idx + 1) * d_ctx],
                    &tr_t[idx * d_th..(idx + 1) * d_th],
                    &mut ws,
                );
            }
            loss
        };
        // Verify block 0 has identity rotation and blocks >= 1 are exact Haar-orthogonal matrices.
        assert_eq!(flow.blocks[0].rot, Vec::<f64>::new());
        for b_idx in 1..flow.blocks.len() {
            let rot = &flow.blocks[b_idx].rot;
            assert_eq!(rot.len(), d_th * d_th);
            for i in 0..d_th {
                for j in 0..d_th {
                    let dot: f64 = (0..d_th)
                        .map(|k| rot[k * d_th + i] * rot[k * d_th + j])
                        .sum();
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - target).abs() < 1e-13,
                        "block {b_idx} Q^T Q[{i},{j}] = {dot}, expected {target}"
                    );
                }
            }
        }

        // Verify batched inverse sampling and forward log_density round-trip on Haar-rotated RQS flow.
        let (s_rot, lq_rot) = flow
            .sample(&[0.3, -0.4], 16, 4242)
            .expect("sample rotated flow");
        let lq_batch = flow
            .log_density_batch(&[0.3, -0.4], &s_rot, 16)
            .expect("log_density_batch rotated flow");
        for i in 0..16 {
            let lq_one = flow
                .log_density(&[0.3, -0.4], &s_rot[i * d_th..(i + 1) * d_th])
                .expect("log_density rotated flow");
            assert!(
                (lq_one - lq_rot[i]).abs() < 1e-10,
                "rotated RQS inverse/forward mismatch at {i}: {lq_one} vs {}",
                lq_rot[i]
            );
            assert!(
                (lq_batch[i] - lq_rot[i]).abs() < 1e-10,
                "rotated RQS batch/inverse mismatch at {i}: {} vs {}",
                lq_batch[i],
                lq_rot[i]
            );
        }

        for b_idx in 0..flow.blocks.len() {
            for w_idx in [0, 7, 15, flow.blocks[b_idx].l_out.w.len() - 1] {
                let orig = flow.blocks[b_idx].l_out.w[w_idx];
                flow.blocks[b_idx].l_out.w[w_idx] = orig + h;
                let lp = eval_loss(&flow);
                flow.blocks[b_idx].l_out.w[w_idx] = orig - h;
                let lm = eval_loss(&flow);
                flow.blocks[b_idx].l_out.w[w_idx] = orig;
                let fd = (lp - lm) / (2.0 * h);
                let an = grads.blocks[b_idx].gw_out[w_idx];
                let rel = (an - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1e-6,
                    "block {b_idx} l_out.w[{w_idx}]: analytic={an} fd={fd} rel={rel}"
                );
            }
            for w_idx in [0, 3, flow.blocks[b_idx].l0.w.len() - 1] {
                let orig = flow.blocks[b_idx].l0.w[w_idx];
                flow.blocks[b_idx].l0.w[w_idx] = orig + h;
                let lp = eval_loss(&flow);
                flow.blocks[b_idx].l0.w[w_idx] = orig - h;
                let lm = eval_loss(&flow);
                flow.blocks[b_idx].l0.w[w_idx] = orig;
                let fd = (lp - lm) / (2.0 * h);
                let an = grads.blocks[b_idx].gw0[w_idx];
                let rel = (an - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1e-6,
                    "block {b_idx} l0.w[{w_idx}]: analytic={an} fd={fd} rel={rel}"
                );
            }
        }
    }

    #[test]
    fn ensemble_log_density_sampling_and_val_nll_dominance() {
        let n_train = 400_usize;
        let mut rng = Substream::new(2026_0801, PhaseDomain::Pilot, 0, 0);
        let mut ys = Vec::with_capacity(n_train * 2);
        let mut ths = Vec::with_capacity(n_train * 2);
        for _ in 0..n_train {
            let t0 = 2.0 * rng.uniform_f64() - 1.0;
            let t1 = 2.0 * rng.uniform_f64() - 1.0;
            let y0 = t0 * t0 - t1 + 0.15 * rng.normal_f64();
            let y1 = t0 + 0.5 * t1 * t1 + 0.15 * rng.normal_f64();
            ys.push(y0);
            ys.push(y1);
            ths.push(t0);
            ths.push(t1);
        }
        let cfg = CascadeSbiAutoConfig {
            n_components: 4,
            n_flow_blocks: 4,
            hidden_dim: 32,
            max_epochs: 35,
            seed: 777,
        };
        let (model, summary) =
            CascadeSbiAuto::fit(&ys, n_train, 2, &ths, 2, &cfg).expect("fit ensemble");
        assert!(summary.best_val_nll.is_finite());
        assert!(
            summary.best_val_nll <= summary.mdn_val_nll.min(summary.flow_val_nll) + 1e-5,
            "ensemble val NLL ({}) should not be worse than best single member (mdn={}, flow={})",
            summary.best_val_nll,
            summary.mdn_val_nll,
            summary.flow_val_nll
        );
        if let Some(ws) = model.ensemble_weights() {
            let sum_w: f64 = ws.iter().sum();
            assert!((sum_w - 1.0).abs() < 1e-10, "weights must sum to 1: {ws:?}");
            assert!(
                ws.iter().all(|&w| w >= 0.02 - 1e-9),
                "pruned weights: {ws:?}"
            );
        }

        // Exact log_q consistency between sample_eval_batch and point log_density, plus determinism.
        let eval_y = [0.2, -0.1, -0.4, 0.5];
        let (s1, lq1) = model
            .sample_eval_batch(&eval_y, 2, 32, 999)
            .expect("sample 1");
        let (s2, lq2) = model
            .sample_eval_batch(&eval_y, 2, 32, 999)
            .expect("sample 2");
        assert_eq!(s1, s2, "ensemble sampling must be deterministic");
        assert_eq!(lq1, lq2, "ensemble log_q must be deterministic");
        for e in 0..2 {
            let y_e = &eval_y[e * 2..(e + 1) * 2];
            for s in 0..32 {
                let idx = e * 32 + s;
                let th = &s1[idx * 2..(idx + 1) * 2];
                let lp = model.log_density(y_e, th).expect("point log_density");
                assert!(
                    (lp - lq1[idx]).abs() < 1e-10,
                    "ensemble log_q mismatch at e={e}, s={s}: {lp} vs {}",
                    lq1[idx]
                );
            }
        }

        // Clone preserves predictions identically.
        let cloned = model.clone();
        assert_eq!(model, cloned);
        let lp_a = model
            .log_density(&[0.2, -0.1], &[0.1, -0.2])
            .expect("lp orig");
        let lp_b = cloned
            .log_density(&[0.2, -0.1], &[0.1, -0.2])
            .expect("lp cloned");
        assert!((lp_a - lp_b).abs() < 1e-12);
    }

    fn energy_score_1obs(draws: &[f64], n: usize, d: usize, truth: &[f64]) -> f64 {
        let mut term1 = 0.0;
        for i in 0..n {
            let mut sq = 0.0;
            for j in 0..d {
                let diff = draws[i * d + j] - truth[j];
                sq += diff * diff;
            }
            term1 += sq.sqrt();
        }
        term1 /= n as f64;
        let mut term2 = 0.0;
        for i in 0..n {
            for k in (i + 1)..n {
                let mut sq = 0.0;
                for j in 0..d {
                    let diff = draws[i * d + j] - draws[k * d + j];
                    sq += diff * diff;
                }
                term2 += 2.0 * sq.sqrt();
            }
        }
        term2 /= (n * n.saturating_sub(1).max(1)) as f64;
        term1 - 0.5 * term2
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cascade_sbi_auto_rqs_and_mdn8_beats_affine_on_multimodal_2d_and_5d() {
        // --- 1. 2D Two-Moons-like crescent multimodal posterior ---
        let n_train_2d = 1200_usize;
        let n_test_2d = 120_usize;
        let mut rng = Substream::new(2026_0703, PhaseDomain::Pilot, 0, 0);
        let gen_2d = |n: usize, r: &mut Substream| -> (Vec<f64>, Vec<f64>) {
            let mut ys = Vec::with_capacity(n * 2);
            let mut ths = Vec::with_capacity(n * 2);
            for _ in 0..n {
                let th0 = -1.0 + 2.0 * r.uniform_f64();
                let th1 = -1.0 + 2.0 * r.uniform_f64();
                let a = -0.5 * PI + PI * r.uniform_f64();
                let rad = 0.1 + 0.01 * r.normal_f64();
                let p0 = rad * a.cos() + 0.25;
                let p1 = rad * a.sin();
                let s = (th0 + th1).abs() / 2.0_f64.sqrt();
                let d_rot = (-th0 + th1) / 2.0_f64.sqrt();
                ys.push(p0 - s);
                ys.push(p1 + d_rot);
                ths.push(th0);
                ths.push(th1);
            }
            (ys, ths)
        };
        let (tr_y2, tr_th2) = gen_2d(n_train_2d, &mut rng);
        let (te_y2, te_th2) = gen_2d(n_test_2d, &mut rng);

        let affine_cfg = CascadeFlowConfig {
            n_blocks: 6,
            hidden_dim: 48,
            max_epochs: 50,
            batch_size: 256,
            seed: 101,
            use_rqs: false,
            ..CascadeFlowConfig::default()
        };
        let (affine_2d, _) =
            CascadeFlow::fit(&tr_y2, n_train_2d, 2, &tr_th2, 2, &affine_cfg).expect("affine 2d");
        let auto_cfg = CascadeSbiAutoConfig {
            n_components: MAX_MDN_COMPONENTS,
            n_flow_blocks: 6,
            hidden_dim: 48,
            max_epochs: 50,
            seed: 101,
        };
        let (auto_2d, auto_sum_2d) =
            CascadeSbiAuto::fit(&tr_y2, n_train_2d, 2, &tr_th2, 2, &auto_cfg).expect("auto 2d");
        assert!(auto_sum_2d.mdn_val_nll.is_finite() && auto_sum_2d.flow_val_nll.is_finite());

        let mut affine_nll_2d = 0.0;
        let mut auto_nll_2d = 0.0;
        let mut affine_es_2d = 0.0;
        let mut auto_es_2d = 0.0;
        for i in 0..n_test_2d {
            let y = &te_y2[i * 2..(i + 1) * 2];
            let th = &te_th2[i * 2..(i + 1) * 2];
            affine_nll_2d -= affine_2d.log_density(y, th).expect("affine ld");
            auto_nll_2d -= auto_2d.log_density(y, th).expect("auto ld");
            let (s_aff, _) = affine_2d.sample(y, 48, 500 + i as u64).expect("aff s");
            let (s_aut, _) = auto_2d
                .sample_eval_batch(y, 1, 48, 500 + i as u64)
                .expect("auto s");
            affine_es_2d += energy_score_1obs(&s_aff, 48, 2, th);
            auto_es_2d += energy_score_1obs(&s_aut, 48, 2, th);
        }
        affine_nll_2d /= n_test_2d as f64;
        auto_nll_2d /= n_test_2d as f64;
        affine_es_2d /= n_test_2d as f64;
        auto_es_2d /= n_test_2d as f64;
        eprintln!(
            "2D two-moons: selected={} mdn_val={:.4} rqs_val={:.4} | auto_nll={:.4} vs affine_nll={:.4} | auto_es={:.4} vs affine_es={:.4}",
            auto_sum_2d.selected_model,
            auto_sum_2d.mdn_val_nll,
            auto_sum_2d.flow_val_nll,
            auto_nll_2d,
            affine_nll_2d,
            auto_es_2d,
            affine_es_2d
        );
        assert!(
            auto_nll_2d < affine_nll_2d - 0.25,
            "2D two-moons: expected CascadeSbiAuto NLL ({auto_nll_2d:.4}) << affine ({affine_nll_2d:.4})"
        );
        assert!(
            auto_es_2d < affine_es_2d,
            "2D two-moons: expected CascadeSbiAuto ES ({auto_es_2d:.4}) < affine ({affine_es_2d:.4})"
        );

        // --- 2. 5D multimodal sign-ambiguity + quadratic-banana SBI problem ---
        let n_train_5d = 1200_usize;
        let n_test_5d = 120_usize;
        let gen_5d = |n: usize, r: &mut Substream| -> (Vec<f64>, Vec<f64>) {
            let mut ys = Vec::with_capacity(n * 5);
            let mut ths = Vec::with_capacity(n * 5);
            for _ in 0..n {
                let mut th = [0.0; 5];
                for v in &mut th {
                    *v = r.normal_f64();
                }
                // Multimodal in th[0], th[1] via squared observations + curved coupling.
                ys.push(th[0] * th[0] + 0.15 * r.normal_f64());
                ys.push(th[1] * th[1] + 0.15 * r.normal_f64());
                ys.push(th[2] - 0.5 * th[0] * th[0] + 0.2 * r.normal_f64());
                ys.push(th[3] + 0.5 * th[1] * th[2] + 0.2 * r.normal_f64());
                ys.push(th[4] + 0.4 * th[3] + 0.2 * r.normal_f64());
                ths.extend_from_slice(&th);
            }
            (ys, ths)
        };
        let (tr_y5, tr_th5) = gen_5d(n_train_5d, &mut rng);
        let (te_y5, te_th5) = gen_5d(n_test_5d, &mut rng);

        let (affine_5d, _) =
            CascadeFlow::fit(&tr_y5, n_train_5d, 5, &tr_th5, 5, &affine_cfg).expect("affine 5d");
        let (auto_5d, auto_sum_5d) =
            CascadeSbiAuto::fit(&tr_y5, n_train_5d, 5, &tr_th5, 5, &auto_cfg).expect("auto 5d");

        let mut affine_nll_5d = 0.0;
        let mut auto_nll_5d = 0.0;
        let mut affine_es_5d = 0.0;
        let mut auto_es_5d = 0.0;
        for i in 0..n_test_5d {
            let y = &te_y5[i * 5..(i + 1) * 5];
            let th = &te_th5[i * 5..(i + 1) * 5];
            affine_nll_5d -= affine_5d.log_density(y, th).expect("affine ld 5d");
            auto_nll_5d -= auto_5d.log_density(y, th).expect("auto ld 5d");
            let (s_aff, _) = affine_5d.sample(y, 48, 900 + i as u64).expect("aff s5");
            let (s_aut, _) = auto_5d
                .sample_eval_batch(y, 1, 48, 900 + i as u64)
                .expect("auto s5");
            affine_es_5d += energy_score_1obs(&s_aff, 48, 5, th);
            auto_es_5d += energy_score_1obs(&s_aut, 48, 5, th);
        }
        affine_nll_5d /= n_test_5d as f64;
        auto_nll_5d /= n_test_5d as f64;
        affine_es_5d /= n_test_5d as f64;
        auto_es_5d /= n_test_5d as f64;
        eprintln!(
            "5D multimodal: selected={} mdn_val={:.4} rqs_val={:.4} | auto_nll={:.4} vs affine_nll={:.4} | auto_es={:.4} vs affine_es={:.4}",
            auto_sum_5d.selected_model,
            auto_sum_5d.mdn_val_nll,
            auto_sum_5d.flow_val_nll,
            auto_nll_5d,
            affine_nll_5d,
            auto_es_5d,
            affine_es_5d
        );
        assert!(
            auto_nll_5d < affine_nll_5d - 0.25,
            "5D multimodal: expected CascadeSbiAuto NLL ({auto_nll_5d:.4}) << affine ({affine_nll_5d:.4})"
        );
        assert!(
            auto_es_5d < affine_es_5d,
            "5D multimodal: expected CascadeSbiAuto ES ({auto_es_5d:.4}) < affine ({affine_es_5d:.4})"
        );
    }

    #[test]
    fn small_sample_batch_size_does_not_panic_mdn_flow_deepset() {
        // n_train = 8 (< 16) for MDN and Flow; n_sets = 5 (< 8) for DeepSet.
        let n_train = 8_usize;
        let d_y = 2_usize;
        let d_theta = 2_usize;
        let train_y: Vec<f64> = (0..n_train * d_y).map(|i| (i as f64) * 0.1).collect();
        let train_theta: Vec<f64> = (0..n_train * d_theta)
            .map(|i| -0.5 + (i as f64) * 0.07)
            .collect();

        let mdn_cfg = CascadeMdnConfig {
            max_epochs: 2,
            batch_size: 32,
            ..CascadeMdnConfig::default()
        };
        let (_, mdn_sum) = CascadeMdn::fit(&train_y, n_train, d_y, &train_theta, d_theta, &mdn_cfg)
            .expect("MDN fit with n_train=8 must not panic");
        assert_eq!(mdn_sum.n_train, n_train);

        let flow_cfg = CascadeFlowConfig {
            max_epochs: 2,
            batch_size: 32,
            ..CascadeFlowConfig::default()
        };
        let (_, flow_sum) =
            CascadeFlow::fit(&train_y, n_train, d_y, &train_theta, d_theta, &flow_cfg)
                .expect("Flow fit with n_train=8 must not panic");
        assert_eq!(flow_sum.n_train, n_train);

        let n_sets = 5_usize;
        let set_size = 3_usize;
        let d_x = 2_usize;
        let set_bufs: Vec<Vec<f64>> = (0..n_sets)
            .map(|s| {
                (0..set_size * d_x)
                    .map(|i| ((s * set_size * d_x + i) as f64) * 0.05)
                    .collect()
            })
            .collect();
        let sets: Vec<&[f64]> = set_bufs.iter().map(Vec::as_slice).collect();
        let train_th_sets: Vec<f64> = (0..n_sets * d_theta)
            .map(|i| -0.3 + (i as f64) * 0.11)
            .collect();
        let ds_cfg = DeepSetConfig {
            max_epochs: 2,
            batch_size: 16,
            ..DeepSetConfig::default()
        };
        let (_, ds_sum) = CascadeDeepSetSbi::fit(&sets, d_x, &train_th_sets, d_theta, &ds_cfg)
            .expect("DeepSet fit with n_sets=5 must not panic");
        assert_eq!(ds_sum.n_train, n_sets);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn legacy_8bin_rqs_flow_deserializes_and_runs_inference_and_rejects_bad_head_shape() {
        let d_y = 2_usize;
        let d_theta = 2_usize;
        let hidden = 8_usize;
        let d_ctx = 2 * d_y;
        let mut rng = Substream::new(777, PhaseDomain::Pilot, 0, 0);
        let legacy_stride = rqs_params_per_dim(LEGACY_RQS_BINS);
        assert_eq!(legacy_stride, 23);

        let mut blocks = Vec::new();
        for b in 0..2 {
            let (fixed_idx, trans_idx) = build_coupling_mask(d_theta, b);
            let in_dim = fixed_idx.len() + d_ctx;
            let out_dim = legacy_stride * trans_idx.len();
            blocks.push(CouplingBlock {
                fixed_idx,
                trans_idx,
                rot: Vec::new(),
                l0: LinearLayer::new_xavier(in_dim, hidden, 1.0, &mut rng),
                l1: LinearLayer::new_xavier(hidden, hidden, 0.5, &mut rng),
                l_out: LinearLayer::new_xavier(hidden, out_dim, 0.05, &mut rng),
            });
        }

        // Legacy payload omits `rqs_bins` and `rqs_bound` (v0.1.x 8-bin / 3.5-bound wire format).
        let legacy_json = serde_json::json!({
            "d_y": d_y,
            "d_theta": d_theta,
            "n_blocks": 2,
            "hidden_dim": hidden,
            "use_rqs": true,
            "mu_y": vec![0.0; d_y],
            "sd_y": vec![1.0; d_y],
            "mu_th": vec![0.0; d_theta],
            "sd_th": vec![1.0; d_theta],
            "log_det_sd_th": 0.0,
            "blocks": blocks,
        });
        let flow: CascadeFlow = serde_json::from_value(legacy_json)
            .expect("legacy 8-bin RQS flow must deserialize cleanly");
        assert_eq!(flow.rqs_bins, LEGACY_RQS_BINS);
        assert!((flow.rqs_bound - LEGACY_RQS_BOUND).abs() < 1e-12);

        let y = [0.2, -0.3];
        let th = [0.4, -0.5];
        let lq = flow.log_density(&y, &th).expect("legacy log_density");
        assert!(lq.is_finite());
        let (draws, draw_lqs) = flow.sample(&y, 16, 42).expect("legacy sample");
        assert_eq!(draws.len(), 16 * d_theta);
        assert!(draw_lqs.iter().all(|v| v.is_finite()));
        for i in 0..16 {
            let lq_check = flow
                .log_density(&y, &draws[i * d_theta..(i + 1) * d_theta])
                .expect("round-trip log_density");
            assert!(
                (lq_check - draw_lqs[i]).abs() < 1e-9,
                "legacy 8-bin forward/inverse log_q mismatch: {lq_check} vs {}",
                draw_lqs[i]
            );
        }

        // A mismatched head width (e.g. claiming 10 bins with 23-output head) must fail on deserialize.
        let bad_json = serde_json::json!({
            "d_y": d_y,
            "d_theta": d_theta,
            "n_blocks": 2,
            "hidden_dim": hidden,
            "use_rqs": true,
            "rqs_bins": 10,
            "rqs_bound": 5.0,
            "mu_y": vec![0.0; d_y],
            "sd_y": vec![1.0; d_y],
            "mu_th": vec![0.0; d_theta],
            "sd_th": vec![1.0; d_theta],
            "log_det_sd_th": 0.0,
            "blocks": blocks,
        });
        assert!(
            serde_json::from_value::<CascadeFlow>(bad_json).is_err(),
            "mismatched RQS head shape must be rejected on deserialize"
        );

        // Overflowing rqs_bound (2 * 1e308 = inf) must be rejected on deserialize.
        let bad_bound = serde_json::json!({
            "d_y": d_y,
            "d_theta": d_theta,
            "n_blocks": 2,
            "hidden_dim": hidden,
            "use_rqs": true,
            "rqs_bins": 8,
            "rqs_bound": 1e308,
            "mu_y": vec![0.0; d_y],
            "sd_y": vec![1.0; d_y],
            "mu_th": vec![0.0; d_theta],
            "sd_th": vec![1.0; d_theta],
            "log_det_sd_th": 0.0,
            "blocks": blocks,
        });
        assert!(
            serde_json::from_value::<CascadeFlow>(bad_bound).is_err(),
            "overflowing rqs_bound=1e308 must be rejected on deserialize"
        );

        // Zero / non-orthogonal rotation matrix must be rejected on deserialize.
        let mut bad_rot_blocks = blocks.clone();
        bad_rot_blocks[0].rot = vec![0.0; d_theta * d_theta];
        let bad_rot = serde_json::json!({
            "d_y": d_y,
            "d_theta": d_theta,
            "n_blocks": 2,
            "hidden_dim": hidden,
            "use_rqs": true,
            "rqs_bins": 8,
            "rqs_bound": 5.0,
            "mu_y": vec![0.0; d_y],
            "sd_y": vec![1.0; d_y],
            "mu_th": vec![0.0; d_theta],
            "sd_th": vec![1.0; d_theta],
            "log_det_sd_th": 0.0,
            "blocks": bad_rot_blocks,
        });
        assert!(
            serde_json::from_value::<CascadeFlow>(bad_rot).is_err(),
            "non-orthogonal rotation matrix must be rejected on deserialize"
        );

        // Metadata-free 10-bin payload (omitted rqs_bins & rqs_bound) must infer 10 bins and 5.0 bound.
        let mut blocks10 = Vec::new();
        for b in 0..2 {
            let (fixed_idx, trans_idx) = build_coupling_mask(d_theta, b);
            blocks10.push(CouplingBlock::new(
                fixed_idx, trans_idx, d_theta, b, d_ctx, hidden, true, false, &mut rng,
            ));
        }
        let meta_free_10 = serde_json::json!({
            "d_y": d_y,
            "d_theta": d_theta,
            "n_blocks": 2,
            "hidden_dim": hidden,
            "use_rqs": true,
            "mu_y": vec![0.0; d_y],
            "sd_y": vec![1.0; d_y],
            "mu_th": vec![0.0; d_theta],
            "sd_th": vec![1.0; d_theta],
            "log_det_sd_th": 0.0,
            "blocks": blocks10,
        });
        let flow10: CascadeFlow = serde_json::from_value(meta_free_10)
            .expect("metadata-free 10-bin RQS flow must deserialize cleanly");
        assert_eq!(flow10.rqs_bins, 10);
        assert!((flow10.rqs_bound - 5.0).abs() < 1e-12);
        assert!(
            flow10
                .log_density(&y, &th)
                .expect("10-bin log_density")
                .is_finite()
        );
    }

    #[test]
    fn sbi_auto_fit_rejects_overflow_non_finite_candidates_and_never_worsens_val_nll() {
        // N6 regression: 20 finite 1e308 targets trigger standardization overflow -> must return Err,
        // never an empty Ensemble.
        let n_overflow = 20_usize;
        let train_y = vec![0.0_f64; n_overflow];
        let train_theta_big = vec![1e308_f64; n_overflow];
        let cfg = CascadeSbiAutoConfig {
            max_epochs: 2,
            hidden_dim: 8,
            n_flow_blocks: 2,
            n_components: 2,
            seed: 40,
        };
        let err = CascadeSbiAuto::fit(&train_y, n_overflow, 1, &train_theta_big, 1, &cfg);
        assert!(
            err.is_err(),
            "all non-finite candidates must return Err, not an empty Ensemble"
        );

        // N7 regression: constant observations, targets i/20, seed 40, 2 epochs -> returned model
        // validation NLL must be <= best single candidate NLL on the exact same validation split.
        let train_theta_lin: Vec<f64> = (0..n_overflow).map(|i| (i as f64) / 20.0).collect();
        let (model, summary) =
            CascadeSbiAuto::fit(&train_y, n_overflow, 1, &train_theta_lin, 1, &cfg)
                .expect("valid small fit succeeds");
        assert!(summary.best_val_nll.is_finite());
        let (_, val_indices) = build_train_val_split(
            n_overflow,
            CascadeFlowConfig::default().val_fraction,
            cfg.seed,
        );
        let mut model_nll = 0.0;
        for &idx in &val_indices {
            model_nll -= model
                .log_density(&train_y[idx..=idx], &train_theta_lin[idx..=idx])
                .expect("valid model log_density");
        }
        model_nll /= val_indices.len() as f64;
        assert!(
            (model_nll - summary.best_val_nll).abs() < 1e-9,
            "summary.best_val_nll ({}) must match evaluated model val NLL ({model_nll})",
            summary.best_val_nll
        );
        assert!(
            model_nll <= summary.flow_val_nll.min(summary.mdn_val_nll) + 1e-9,
            "returned model val NLL ({model_nll}) must not exceed best single candidate ({})",
            summary.flow_val_nll.min(summary.mdn_val_nll)
        );
        // N6 regression (n_val == 0 small-data path): 4 observations of 1e308 and zero targets must
        // return Err instead of succeeding with 0 training loss and NaN/-inf log_density.
        let small_y_big = vec![1e308_f64; 4];
        let small_th_zero = vec![0.0_f64; 4];
        assert!(
            CascadeSbiAuto::fit(&small_y_big, 4, 1, &small_th_zero, 1, &cfg).is_err(),
            "n_val == 0 with 1e308 obs must return Err"
        );

        // Also verify directly on optimize_ensemble_weights that a suboptimal mixture falls back
        // and that summing large finite log-densities near -7.2e307 does not overflow.
        let lps = vec![vec![-1.0, -1.0, -1.0, -1.0], vec![-1.2, -1.2, -1.2, -1.2]];
        let (w, best_nll) = optimize_ensemble_weights(&lps, 0.02, 3);
        assert!(best_nll <= 1.0 + 1e-12);
        assert!((w[0] - 1.0).abs() < 1e-12);

        let huge_lps = vec![vec![-7.2e307; 4], vec![-7.5e307; 4]];
        let (w_huge, huge_nll) = optimize_ensemble_weights(&huge_lps, 0.02, 3);
        assert!(huge_nll.is_finite() && (huge_nll - 7.2e307).abs() < 1e300);
        assert!((w_huge[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn rqs_inverse_overflow_and_cancellation_free_extreme_derivatives() {
        // S4 regression 1: unit-secant bin s = 1.0 with d_k = d_{k+1} = 1e10 at 75% interior point.
        // Previously (-b - sqrt(disc)) suffered catastrophic cancellation and snapped xi to 1.0
        // (y_rt = 1.0, error 0.25). Exact root is xi* ~= 1.0 - 0.5e-10.
        let xi_75 = rqs_solve_bin_xi(0.75, 1.0, 1e10, 1e10);
        let xi_expected = 1.0 - 0.5 / (1e10 + 1.0);
        assert!(
            xi_75.is_finite() && xi_75 > 0.0 && xi_75 < 1.0,
            "interior 75% point must stay strictly inside (0, 1), got {xi_75}"
        );
        assert!(
            (xi_75 - xi_expected).abs() < 1e-15,
            "rqs_solve_bin_xi(0.75, 1, 1e10, 1e10) xi error too large: {xi_75} vs {xi_expected}"
        );
        // Forward -> inverse round-trip on xi_75 must be exact to < 1e-12; inverse -> forward
        // error is bounded by 0.5 * ULP(xi) * |dy/dxi| (~1.4e-7, vs 0.25 before).
        let y_rt = rqs_forward_xi(xi_75, 1e-10, 1.0, 1.0);
        assert!(
            (y_rt - 0.75).abs() < 1e-6,
            "rqs_solve_bin_xi(0.75, 1, 1e10, 1e10) y_rt too far from 0.75: y_rt={y_rt}"
        );
        let xi_rt = rqs_solve_bin_xi(y_rt, 1.0, 1e10, 1e10);
        assert!(
            (xi_rt - xi_75).abs() < 1e-12,
            "forward->inverse xi round-trip error too large: {xi_rt} vs {xi_75}"
        );

        // End-to-end 1D RQS forward/inverse round-trip on an interior bin with d_k = d_{k+1} ~= 1e10.
        let n_bins = 4_usize;
        let bound = 2.0_f64; // 4 equal bins of width 1.0, height 1.0 => s = 1.0
        let mut raw = vec![0.0_f64; rqs_params_per_dim(n_bins)];
        // Interior knots 1, 2, 3 (indices 2*n_bins + 0..3) set to 1e10 so bin 1 has d0 = d1 ~= 1e10.
        for slot in 0..(n_bins - 1) {
            raw[2 * n_bins + slot] = 1e10;
        }
        // Bin 1 spans [-1.0, 0.0], so 75% interior point is y = -0.25.
        let y_query = -0.25_f64;
        let (x_inv, ld_inv) = rqs_inverse_1d_with(y_query, &raw, n_bins, bound);
        assert!(
            x_inv.is_finite() && ld_inv.is_finite() && x_inv > -1.0 && x_inv < 0.0,
            "end-to-end 1e10 inverse must stay strictly interior, got x={x_inv}, ld={ld_inv}"
        );
        let (y_fwd, ld_fwd) = rqs_forward_1d_with(x_inv, &raw, n_bins, bound);
        assert!(
            (y_fwd - y_query).abs() < 1e-6,
            "end-to-end 1e10 inverse->forward mismatch: {y_fwd} vs {y_query}"
        );
        let (x_rt, ld_rt) = rqs_inverse_1d_with(y_fwd, &raw, n_bins, bound);
        assert!(
            (x_rt - x_inv).abs() < 1e-12,
            "end-to-end 1e10 forward->inverse x round-trip mismatch: {x_rt} vs {x_inv}"
        );
        assert!(
            (ld_fwd - ld_inv).abs() < 1e-6 && (ld_rt - ld_fwd).abs() < 1e-9,
            "end-to-end 1e10 log_deriv mismatch: inv={ld_inv}, fwd={ld_fwd}, rt={ld_rt}"
        );

        // S4 regression 2: huge finite derivatives d_k = d_{k+1} = 1e200 (b*b would overflow f64).
        // Both scaled-secant (exact round-trip) and unit-secant (finite, no NaN/Inf) must succeed.
        let xi_huge_scaled = rqs_solve_bin_xi(0.75, 1e195, 1e200, 1e200);
        let y_huge_rt = rqs_forward_xi(xi_huge_scaled, 1e-5, 1.0, 1.0);
        assert!(
            xi_huge_scaled.is_finite() && (y_huge_rt - 0.75).abs() < 1e-11,
            "1e200 scaled-secant round-trip failed: xi={xi_huge_scaled}, y_rt={y_huge_rt}"
        );
        let xi_huge_rt = rqs_solve_bin_xi(y_huge_rt, 1e195, 1e200, 1e200);
        assert!(
            (xi_huge_rt - xi_huge_scaled).abs() < 1e-12,
            "1e200 scaled-secant xi round-trip failed: {xi_huge_rt} vs {xi_huge_scaled}"
        );

        let mut raw_huge = vec![0.0_f64; rqs_params_per_dim(n_bins)];
        for slot in 0..(n_bins - 1) {
            raw_huge[2 * n_bins + slot] = 1e200;
        }
        for &yq in &[-0.75_f64, -0.5_f64, -0.25_f64, 0.25_f64] {
            let (xh, ldh) = rqs_inverse_1d_with(yq, &raw_huge, n_bins, bound);
            assert!(
                xh.is_finite() && ldh.is_finite(),
                "1e200 inverse produced non-finite output for y={yq}: x={xh}, ld={ldh}"
            );
            let (yf, ldf) = rqs_forward_1d_with(xh, &raw_huge, n_bins, bound);
            assert!(
                yf.is_finite() && ldf.is_finite(),
                "1e200 forward produced non-finite output for x={xh}: y={yf}, ld={ldf}"
            );
            // At y = -0.25 (bin [-1, 0], x ~= -5e-201), y = +0.25 (bin [0, 1], x ~= +5e-201),
            // and midpoint y = -0.5 (x = -0.5), the exact preimage is representable in f64 and
            // must round-trip strictly inside the bin to < 1e-12.
            if (yq + 0.75).abs() > 1e-12 {
                assert!(
                    (yf - yq).abs() < 1e-12,
                    "1e200 inverse->forward round-trip failed for y={yq}: x={xh}, yf={yf}"
                );
                assert!(
                    (ldf - ldh).abs() < 1e-9,
                    "1e200 log_deriv mismatch for y={yq}: ldh={ldh}, ldf={ldf}"
                );
            }
        }

        // S4 & S10 asymmetric extreme-derivative regressions on unit bin [0, 1] (bin 2 of [-2, 2]):
        // 1) d0 = 1e200, d1 = 1e199, y = 0.75 => exact x ~= 4.2857e-200 (near left knot 0, y_mid ~= 0.909).
        let mut raw_asym_l = vec![0.0_f64; rqs_params_per_dim(n_bins)];
        raw_asym_l[2 * n_bins + 1] = 1e200; // knot 2 (x = 0)
        raw_asym_l[2 * n_bins + 2] = 1e199; // knot 3 (x = 1)
        let (x_al, ld_al) = rqs_inverse_1d_with(0.75, &raw_asym_l, n_bins, bound);
        assert!(
            x_al.is_finite() && x_al > 0.0 && (x_al - 3.0 / 7.0e199).abs() < 1e-210,
            "asymmetric steep-left inverse failed: x={x_al}, ld={ld_al}"
        );
        let (y_al, ld_al_f) = rqs_forward_1d_with(x_al, &raw_asym_l, n_bins, bound);
        assert!(
            (y_al - 0.75).abs() < 1e-12 && (ld_al_f - ld_al).abs() < 1e-9,
            "asymmetric steep-left round-trip failed: y={y_al}, ld={ld_al} vs {ld_al_f}"
        );

        // 2) d0 ~= 1.0 (raw = 0.0), d1 = 1e200, x = 0.75 => y ~= 4e-200 -> x = 0.75.
        let mut raw_asym_r = vec![0.0_f64; rqs_params_per_dim(n_bins)];
        raw_asym_r[2 * n_bins + 2] = 1e200; // knot 3 (x = 1)
        let (y_ar, ld_ar_f) = rqs_forward_1d_with(0.75, &raw_asym_r, n_bins, bound);
        assert!(
            y_ar.is_finite() && y_ar > 0.0 && (y_ar - 4e-200).abs() < 1e-201,
            "asymmetric steep-right forward failed: y={y_ar}, ld={ld_ar_f}"
        );
        let (x_ar, ld_ar_i) = rqs_inverse_1d_with(y_ar, &raw_asym_r, n_bins, bound);
        assert!(
            (x_ar - 0.75).abs() < 1e-12 && (ld_ar_i - ld_ar_f).abs() < 1e-9,
            "asymmetric steep-right round-trip failed: x={x_ar}, ld={ld_ar_f} vs {ld_ar_i}"
        );

        // 3) Unit bin [-1, 0] (bin 1 of [-2, 2]) with d0 = 1e100, d1 = 1.0, x = -1e-110:
        //    `y_rel_mid` would round to `1.0`, so cross-multiplied comparison must select right knot
        //    and recover `x = -1e-110` instead of snapping to `0.0`.
        let mut raw_asym_mid = vec![0.0_f64; rqs_params_per_dim(n_bins)];
        raw_asym_mid[2 * n_bins] = 1e100; // knot 1 (x = -1)
        let x_tiny = -1e-110_f64;
        let (y_tiny, ld_tiny_f) = rqs_forward_1d_with(x_tiny, &raw_asym_mid, n_bins, bound);
        assert!(
            y_tiny.is_finite() && y_tiny < 0.0 && (y_tiny - x_tiny).abs() < 1e-120,
            "d0=1e100, d1=1 forward failed at x=-1e-110: y={y_tiny}, ld={ld_tiny_f}"
        );
        let (x_tiny_rt, ld_tiny_i) = rqs_inverse_1d_with(y_tiny, &raw_asym_mid, n_bins, bound);
        assert!(
            x_tiny_rt.is_finite()
                && x_tiny_rt < 0.0
                && (x_tiny_rt - x_tiny).abs() < 1e-120
                && (ld_tiny_i - ld_tiny_f).abs() < 1e-9,
            "d0=1e100, d1=1 inverse round-trip failed: x={x_tiny_rt} vs {x_tiny}, ld={ld_tiny_f} vs {ld_tiny_i}"
        );
    }
}
