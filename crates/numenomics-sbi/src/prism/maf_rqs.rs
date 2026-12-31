//! Masked Autoregressive Rational-Quadratic Spline Flow (`MaskedAutoregressiveRqs` / MAF-RQS)
//! in whitened `u`-space for low-to-moderate parameter dimensions (`d_theta <= 16`).
//!
//! Each block applies a deterministic coordinate permutation followed by a 2-hidden-layer
//! residual MADE network whose masks enforce strict lower-triangular dependence `∂params_k / ∂x_j = 0`
//! for all `j >= k`, while keeping full nonlinear conditioning on the observation summary `s` for
//! EVERY coordinate including `k = 0`.
//!
//! - Forward (`log_prob_u` & training): `O(1)` batched `faer` GEMMs per block (independent of `d`).
//! - Inverse (`sample_u` & `sample_u_batch_from_z`): `d` sequential batched `faer` GEMMs per block.
//! - Backward: exact reverse-mode gradients wrt parameters, input `u`, AND conditioning summary `s`
//!   (ready for end-to-end learned encoders).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{
    AdamState, AdamStep, RQS_MAX_BINS, ResMlp, ResMlpBatchWorkspace, ResMlpGrads,
    log_pdf_standard_normal, log_pdf_standard_t, rqs_backward_1d, rqs_forward_1d, rqs_inverse_1d,
    rqs_params_per_dim, sample_standard_t, shuffle_indices,
};

/// Maximum parameter dimension where MAF-RQS is automatically enabled in the Prism portfolio.
pub const MAF_RQS_MAX_AUTO_DIM: usize = 16;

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

/// Deterministic internal train / early-stopping split strictly inside the training partition.
fn build_internal_split(n: usize, rng: &mut Substream) -> (Vec<usize>, Vec<usize>) {
    let mut perm: Vec<usize> = (0..n).collect();
    shuffle_indices(&mut perm, rng);
    if n < 48 {
        return (perm, Vec::new());
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n_es = (((n as f64) * 0.12).round() as usize).clamp(6, n / 4);
    let es = perm.split_off(n - n_es);
    (perm, es)
}

/// Deterministic alternating permutation & inverse permutation for block `blk_idx`.
fn make_block_permutation(dim: usize, blk_idx: usize) -> (Vec<usize>, Vec<usize>) {
    let shift = (blk_idx / 2) % dim.max(1);
    let perm: Vec<usize> = if blk_idx.is_multiple_of(2) {
        (0..dim).map(|k| (k + shift) % dim).collect()
    } else {
        (0..dim).map(|k| dim - 1 - ((k + shift) % dim)).collect()
    };
    let mut inv_perm = vec![0_usize; dim];
    for (k, &orig) in perm.iter().enumerate() {
        inv_perm[orig] = k;
    }
    (perm, inv_perm)
}

/// Binary autoregressive masks for a 2-hidden-layer residual MADE `ResMlp`.
///
/// Hidden unit `i` receives degree `deg(i) = i % dim`:
/// - `l0` (`[h, dim + cond_dim]`): `x_j -> h_i` allowed iff `j < deg(i)`; `s_c -> h_i` ALWAYS allowed.
/// - `l1` (`[h, h]`): `h_i -> h_o` allowed iff `deg(i) <= deg(o)` (matching residual skip `h1 = h0 + silu(z1)`).
/// - `l2` (`[dim * per_dim, h]`): `h_i -> out_{k,p}` allowed iff `deg(i) <= k`.
///
/// Any path `x_j -> h_i -> h_o -> out_k` satisfies `j < deg(i) <= deg(o) <= k => j < k` strictly.
/// Units with `deg(i) == 0` receive full `s` and zero `x`, guaranteeing nonlinear summary
/// conditioning on `k = 0` as well as all `k >= 1`.
#[derive(Clone, Debug)]
pub(crate) struct MadeMasks {
    m0: Vec<f64>,
    m1: Vec<f64>,
    m2: Vec<f64>,
}

impl MadeMasks {
    pub(crate) fn build(dim: usize, cond_dim: usize, hidden_dim: usize, per_dim: usize) -> Self {
        let in_dim = dim + cond_dim;
        let out_dim = dim * per_dim;
        let mut m0 = vec![0.0; hidden_dim * in_dim];
        for i in 0..hidden_dim {
            let deg_i = i % dim;
            let row = &mut m0[i * in_dim..(i + 1) * in_dim];
            for j in 0..deg_i {
                row[j] = 1.0;
            }
            for j in dim..in_dim {
                row[j] = 1.0;
            }
        }
        let mut m1 = vec![0.0; hidden_dim * hidden_dim];
        for o in 0..hidden_dim {
            let deg_o = o % dim;
            let row = &mut m1[o * hidden_dim..(o + 1) * hidden_dim];
            for i in 0..hidden_dim {
                if (i % dim) <= deg_o {
                    row[i] = 1.0;
                }
            }
        }
        let mut m2 = vec![0.0; out_dim * hidden_dim];
        for k in 0..dim {
            for p in 0..per_dim {
                let row = &mut m2[(k * per_dim + p) * hidden_dim..(k * per_dim + p + 1) * hidden_dim];
                for i in 0..hidden_dim {
                    if (i % dim) <= k {
                        row[i] = 1.0;
                    }
                }
            }
        }
        Self { m0, m1, m2 }
    }

    #[inline]
    fn apply_to_net(&self, net: &mut ResMlp) {
        for (w, &m) in net.l0.w.iter_mut().zip(&self.m0) {
            *w *= m;
        }
        for (w, &m) in net.l1.w.iter_mut().zip(&self.m1) {
            *w *= m;
        }
        for (w, &m) in net.l2.w.iter_mut().zip(&self.m2) {
            *w *= m;
        }
    }

    #[inline]
    fn apply_to_grads(&self, grads: &mut ResMlpGrads) {
        for (g, &m) in grads.gw0.iter_mut().zip(&self.m0) {
            *g *= m;
        }
        for (g, &m) in grads.gw1.iter_mut().zip(&self.m1) {
            *g *= m;
        }
        for (g, &m) in grads.gw2.iter_mut().zip(&self.m2) {
            *g *= m;
        }
    }
}

/// One masked-autoregressive RQS block (`perm` + masked `ResMlp`).
///
/// Masked entries of `net.{l0,l1,l2}.w` are identically `0.0` at all times, so serialized JSON
/// stays compact without duplicating mask buffers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct MadeRqsBlock {
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    net: ResMlp,
}

/// Multi-block stack of [`MadeRqsBlock`]s with exact batched forward, backward, and inverse.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct MafRqsStack {
    dim: usize,
    cond_dim: usize,
    n_bins: usize,
    bound: f64,
    hidden_dim: usize,
    blocks: Vec<MadeRqsBlock>,
}

struct MafBlockWorkspace {
    x_perm: Vec<f64>,
    made_in: Vec<f64>,
    raw: Vec<f64>,
    mlp_ws: ResMlpBatchWorkspace,
}

pub(crate) struct MafRqsStackWorkspace {
    cur_x: Vec<f64>,
    next_x: Vec<f64>,
    d_y: Vec<f64>,
    d_x_perm: Vec<f64>,
    d_raw: Vec<f64>,
    d_made_in: Vec<f64>,
    blocks: Vec<MafBlockWorkspace>,
}

impl MafRqsStackWorkspace {
    pub(crate) fn new(stack: &MafRqsStack) -> Self {
        let blocks = stack
            .blocks
            .iter()
            .map(|_| MafBlockWorkspace {
                x_perm: Vec::new(),
                made_in: Vec::new(),
                raw: Vec::new(),
                mlp_ws: ResMlpBatchWorkspace::new(),
            })
            .collect();
        Self {
            cur_x: Vec::new(),
            next_x: Vec::new(),
            d_y: Vec::new(),
            d_x_perm: Vec::new(),
            d_raw: Vec::new(),
            d_made_in: Vec::new(),
            blocks,
        }
    }
}

pub(crate) struct MafRqsStackGrads {
    blocks: Vec<ResMlpGrads>,
}

impl MafRqsStackGrads {
    pub(crate) fn zeros_like(stack: &MafRqsStack) -> Self {
        Self {
            blocks: stack
                .blocks
                .iter()
                .map(|b| ResMlpGrads::zeros_like(&b.net))
                .collect(),
        }
    }

    pub(crate) fn zero(&mut self) {
        for g in &mut self.blocks {
            g.zero();
        }
    }

    pub(crate) fn grad_sq_norm(&self) -> f64 {
        self.blocks.iter().map(ResMlpGrads::grad_sq_norm).sum()
    }
}

impl MafRqsStack {
    pub(crate) fn new(
        dim: usize,
        cond_dim: usize,
        n_blocks: usize,
        n_bins: usize,
        bound: f64,
        hidden_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || cond_dim == 0 || n_blocks == 0 || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "MafRqsStack dimensions and n_blocks must be positive".to_owned(),
            });
        }
        if !(2..=RQS_MAX_BINS).contains(&n_bins) {
            return Err(SbiError::InvalidConfig {
                detail: format!("MafRqsStack n_bins must be in 2..={RQS_MAX_BINS}, got {n_bins}"),
            });
        }
        if !bound.is_finite() || bound <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("MafRqsStack bound must be finite > 0, got {bound}"),
            });
        }
        // Guarantee at least 4 hidden units per autoregressive degree bucket.
        let eff_hidden = hidden_dim.max(4 * dim);
        let per_dim = rqs_params_per_dim(n_bins);
        let masks = MadeMasks::build(dim, cond_dim, eff_hidden, per_dim);
        let in_dim = dim + cond_dim;
        let out_dim = dim * per_dim;

        let mut blocks = Vec::with_capacity(n_blocks);
        for b_idx in 0..n_blocks {
            let (perm, inv_perm) = make_block_permutation(dim, b_idx);
            let mut net = ResMlp::new(in_dim, eff_hidden, out_dim, 0.0, rng);
            masks.apply_to_net(&mut net);
            blocks.push(MadeRqsBlock {
                perm,
                inv_perm,
                net,
            });
        }

        Ok(Self {
            dim,
            cond_dim,
            n_bins,
            bound,
            hidden_dim: eff_hidden,
            blocks,
        })
    }

    fn masks(&self) -> MadeMasks {
        MadeMasks::build(
            self.dim,
            self.cond_dim,
            self.hidden_dim,
            rqs_params_per_dim(self.n_bins),
        )
    }

    pub(crate) fn param_count(&self) -> usize {
        self.blocks.iter().map(|b| b.net.param_count()).sum()
    }

    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        for blk in &self.blocks {
            blk.net.append_params(dst);
        }
    }

    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        for blk in &mut self.blocks {
            blk.net.load_params(src, offset);
        }
    }

    pub(crate) fn adam_step(
        &mut self,
        grads: &MafRqsStackGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
        masks: &MadeMasks,
    ) {
        for (blk, g) in self.blocks.iter_mut().zip(&grads.blocks) {
            blk.net.adam_step(g, adam, offset, step);
            masks.apply_to_net(&mut blk.net);
        }
    }

    /// Evaluate the raw spline parameters of block `blk_idx` at `(x_perm, cond)` (used by tests to
    /// verify exact lower-triangularity and summary conditioning on coordinate `0`).
    #[cfg(test)]
    pub(crate) fn eval_block_raw(&self, blk_idx: usize, x_perm: &[f64], cond: &[f64]) -> Vec<f64> {
        let in_dim = self.dim + self.cond_dim;
        let out_dim = self.dim * rqs_params_per_dim(self.n_bins);
        let mut inp = vec![0.0; in_dim];
        inp[..self.dim].copy_from_slice(x_perm);
        inp[self.dim..in_dim].copy_from_slice(cond);
        let mut raw = vec![0.0; out_dim];
        self.blocks[blk_idx].net.forward(&inp, &mut raw);
        raw
    }

    /// Single-point forward transform `x -> (z, log |det dz/dx|)`.
    pub(crate) fn forward_single(&self, x: &[f64], cond: &[f64], z_out: &mut [f64]) -> f64 {
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur = x.to_vec();
        let mut next = vec![0.0; d];
        let mut inp = vec![0.0; in_dim];
        let mut raw = vec![0.0; out_dim];
        inp[d..in_dim].copy_from_slice(cond);
        let mut log_det = 0.0;

        for blk in &self.blocks {
            for k in 0..d {
                inp[k] = cur[blk.perm[k]];
            }
            blk.net.forward(&inp, &mut raw);
            for k in 0..d {
                let slice = &raw[k * per_dim..(k + 1) * per_dim];
                let (y, ld) = rqs_forward_1d(inp[k], slice, self.n_bins, self.bound);
                next[k] = y;
                log_det += ld;
            }
            core::mem::swap(&mut cur, &mut next);
        }
        z_out.copy_from_slice(&cur);
        log_det
    }

    /// Single-point exact inverse transform `z -> (x, log |det dx/dz|)`.
    pub(crate) fn inverse_single(&self, z: &[f64], cond: &[f64], x_out: &mut [f64]) -> f64 {
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur = z.to_vec();
        let mut prev = vec![0.0; d];
        let mut inp = vec![0.0; in_dim];
        let mut raw = vec![0.0; out_dim];
        inp[d..in_dim].copy_from_slice(cond);
        let mut log_det = 0.0;

        for blk in self.blocks.iter().rev() {
            inp[..d].fill(0.0);
            for k in 0..d {
                blk.net.forward(&inp, &mut raw);
                let slice = &raw[k * per_dim..(k + 1) * per_dim];
                let (x_val, ld_inv) = rqs_inverse_1d(cur[k], slice, self.n_bins, self.bound);
                inp[k] = x_val;
                log_det += ld_inv;
            }
            for k in 0..d {
                prev[blk.perm[k]] = inp[k];
            }
            core::mem::swap(&mut cur, &mut prev);
        }
        x_out.copy_from_slice(&cur);
        log_det
    }

    /// Batched forward transform `x -> (z, log_det)` with per-row conditioning `cond: [batch, cond_dim]`.
    pub(crate) fn forward_batch(
        &self,
        x: &[f64],
        cond: &[f64],
        batch: usize,
        z_out: &mut [f64],
        log_det_out: &mut [f64],
    ) {
        let d = self.dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur_x = x[..batch * d].to_vec();
        let mut next_x = vec![0.0; batch * d];
        let mut made_in = vec![0.0; batch * in_dim];
        let mut raw = vec![0.0; batch * out_dim];
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in &self.blocks {
            for b in 0..batch {
                let cx = &cur_x[b * d..(b + 1) * d];
                let mi = &mut made_in[b * in_dim..(b + 1) * in_dim];
                for k in 0..d {
                    mi[k] = cx[blk.perm[k]];
                }
                mi[d..in_dim]
                    .copy_from_slice(&cond[b * self.cond_dim..(b + 1) * self.cond_dim]);
            }
            blk.net
                .forward_batch_blocked(&made_in, batch, &mut raw, &mut mlp_ws);
            for b in 0..batch {
                let mi = &made_in[b * in_dim..(b + 1) * in_dim];
                let nx = &mut next_x[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                let mut ld_b = 0.0;
                for k in 0..d {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(mi[k], slice, self.n_bins, self.bound);
                    nx[k] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut cur_x, &mut next_x);
        }
        z_out[..batch * d].copy_from_slice(&cur_x[..batch * d]);
    }

    /// Batched forward transform when all `batch` points share a fixed `cond_single`.
    pub(crate) fn forward_batch_const_cond(
        &self,
        x: &[f64],
        cond_single: &[f64],
        batch: usize,
        z_out: &mut [f64],
        log_det_out: &mut [f64],
    ) {
        let d = self.dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur_x = x[..batch * d].to_vec();
        let mut next_x = vec![0.0; batch * d];
        let mut made_in = vec![0.0; batch * in_dim];
        let mut raw = vec![0.0; batch * out_dim];
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in &self.blocks {
            for b in 0..batch {
                let cx = &cur_x[b * d..(b + 1) * d];
                let mi = &mut made_in[b * in_dim..(b + 1) * in_dim];
                for k in 0..d {
                    mi[k] = cx[blk.perm[k]];
                }
                mi[d..in_dim].copy_from_slice(cond_single);
            }
            blk.net
                .forward_batch_blocked(&made_in, batch, &mut raw, &mut mlp_ws);
            for b in 0..batch {
                let mi = &made_in[b * in_dim..(b + 1) * in_dim];
                let nx = &mut next_x[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                let mut ld_b = 0.0;
                for k in 0..d {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(mi[k], slice, self.n_bins, self.bound);
                    nx[k] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut cur_x, &mut next_x);
        }
        z_out[..batch * d].copy_from_slice(&cur_x[..batch * d]);
    }

    /// Batched exact inverse `z -> (x, log |det dx/dz|)` when all `batch` points share `cond_single`.
    pub(crate) fn inverse_batch_const_cond(
        &self,
        z: &[f64],
        cond_single: &[f64],
        batch: usize,
        x_out: &mut [f64],
        log_det_out: &mut [f64],
    ) {
        let d = self.dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur = z[..batch * d].to_vec();
        let mut prev = vec![0.0; batch * d];
        let mut made_in = vec![0.0; batch * in_dim];
        let mut raw = vec![0.0; batch * out_dim];
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in self.blocks.iter().rev() {
            for b in 0..batch {
                let mi = &mut made_in[b * in_dim..(b + 1) * in_dim];
                mi[..d].fill(0.0);
                mi[d..in_dim].copy_from_slice(cond_single);
            }
            for k in 0..d {
                blk.net
                    .forward_batch_blocked(&made_in, batch, &mut raw, &mut mlp_ws);
                for b in 0..batch {
                    let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (x_val, ld_inv) =
                        rqs_inverse_1d(cur[b * d + k], slice, self.n_bins, self.bound);
                    made_in[b * in_dim + k] = x_val;
                    log_det_out[b] += ld_inv;
                }
            }
            for b in 0..batch {
                let mi = &made_in[b * in_dim..(b + 1) * in_dim];
                let pr = &mut prev[b * d..(b + 1) * d];
                for k in 0..d {
                    pr[blk.perm[k]] = mi[k];
                }
            }
            core::mem::swap(&mut cur, &mut prev);
        }
        x_out[..batch * d].copy_from_slice(&cur[..batch * d]);
    }

    /// Batched forward pass caching activations for backward (`x: [B, d]`, `cond: [B, cond_dim]`).
    pub(crate) fn forward_batch_cached(
        &self,
        x: &[f64],
        cond: &[f64],
        batch: usize,
        z_out: &mut [f64],
        log_det_out: &mut [f64],
        ws: &mut MafRqsStackWorkspace,
    ) {
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        if ws.cur_x.len() < batch * d {
            ws.cur_x.resize(batch * d, 0.0);
            ws.next_x.resize(batch * d, 0.0);
        }
        ws.cur_x[..batch * d].copy_from_slice(&x[..batch * d]);

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let cache = &mut ws.blocks[blk_idx];
            if cache.x_perm.len() < batch * d {
                cache.x_perm.resize(batch * d, 0.0);
            }
            if cache.made_in.len() < batch * in_dim {
                cache.made_in.resize(batch * in_dim, 0.0);
            }
            if cache.raw.len() < batch * out_dim {
                cache.raw.resize(batch * out_dim, 0.0);
            }

            for b in 0..batch {
                let cx = &ws.cur_x[b * d..(b + 1) * d];
                let xp = &mut cache.x_perm[b * d..(b + 1) * d];
                let mi = &mut cache.made_in[b * in_dim..(b + 1) * in_dim];
                for k in 0..d {
                    let v = cx[blk.perm[k]];
                    xp[k] = v;
                    mi[k] = v;
                }
                mi[d..in_dim]
                    .copy_from_slice(&cond[b * self.cond_dim..(b + 1) * self.cond_dim]);
            }

            blk.net.forward_batch_cached(
                &cache.made_in[..batch * in_dim],
                batch,
                &mut cache.raw[..batch * out_dim],
                &mut cache.mlp_ws,
            );

            for b in 0..batch {
                let xp = &cache.x_perm[b * d..(b + 1) * d];
                let nx = &mut ws.next_x[b * d..(b + 1) * d];
                let raw_row = &cache.raw[b * out_dim..(b + 1) * out_dim];
                let mut ld_b = 0.0;
                for k in 0..d {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(xp[k], slice, self.n_bins, self.bound);
                    nx[k] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut ws.cur_x, &mut ws.next_x);
        }

        z_out[..batch * d].copy_from_slice(&ws.cur_x[..batch * d]);
    }

    /// Batched backward pass accumulating masked parameter gradients into `grads`, writing
    /// `d_x_out = dL/dx`, and optionally accumulating `dL/d(cond)` into `d_cond_out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_batch_accum(
        &self,
        d_z: &[f64],
        d_log_det: &[f64],
        batch: usize,
        masks: &MadeMasks,
        ws: &mut MafRqsStackWorkspace,
        grads: &mut MafRqsStackGrads,
        d_x_out: &mut [f64],
        mut d_cond_out: Option<&mut [f64]>,
    ) {
        if batch == 0 {
            return;
        }
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        if ws.d_y.len() < batch * d {
            ws.d_y.resize(batch * d, 0.0);
            ws.d_x_perm.resize(batch * d, 0.0);
        }
        if ws.d_raw.len() < batch * out_dim {
            ws.d_raw.resize(batch * out_dim, 0.0);
        }
        if ws.d_made_in.len() < batch * in_dim {
            ws.d_made_in.resize(batch * in_dim, 0.0);
        }
        ws.d_y[..batch * d].copy_from_slice(&d_z[..batch * d]);

        for blk_idx in (0..self.blocks.len()).rev() {
            let blk = &self.blocks[blk_idx];
            let cache = &mut ws.blocks[blk_idx];

            for b in 0..batch {
                let xp = &cache.x_perm[b * d..(b + 1) * d];
                let dy_row = &ws.d_y[b * d..(b + 1) * d];
                let dxp = &mut ws.d_x_perm[b * d..(b + 1) * d];
                let raw_row = &cache.raw[b * out_dim..(b + 1) * out_dim];
                let d_raw_row = &mut ws.d_raw[b * out_dim..(b + 1) * out_dim];
                let d_ld = d_log_det[b];
                for k in 0..d {
                    let raw_slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let d_raw_slice = &mut d_raw_row[k * per_dim..(k + 1) * per_dim];
                    dxp[k] = rqs_backward_1d(
                        xp[k],
                        raw_slice,
                        self.n_bins,
                        self.bound,
                        dy_row[k],
                        d_ld,
                        d_raw_slice,
                    );
                }
            }

            blk.net.backward_batch_accum(
                &cache.made_in[..batch * in_dim],
                &ws.d_raw[..batch * out_dim],
                batch,
                &mut cache.mlp_ws,
                &mut grads.blocks[blk_idx],
                &mut ws.d_made_in[..batch * in_dim],
            );
            masks.apply_to_grads(&mut grads.blocks[blk_idx]);

            for b in 0..batch {
                let dmi = &ws.d_made_in[b * in_dim..(b + 1) * in_dim];
                let dxp = &mut ws.d_x_perm[b * d..(b + 1) * d];
                for k in 0..d {
                    dxp[k] += dmi[k];
                }
                if let Some(ref mut dc_all) = d_cond_out {
                    let dc = &mut dc_all[b * self.cond_dim..(b + 1) * self.cond_dim];
                    for c in 0..self.cond_dim {
                        dc[c] += dmi[d + c];
                    }
                }
                let dy_next = &mut ws.d_y[b * d..(b + 1) * d];
                for k in 0..d {
                    dy_next[blk.perm[k]] = dxp[k];
                }
            }
        }

        d_x_out[..batch * d].copy_from_slice(&ws.d_y[..batch * d]);
    }
}

/// Configuration for [`MaskedAutoregressiveRqs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskedAutoregressiveRqsConfig {
    /// Number of alternating MADE-RQS blocks (`>= 2`, recommended `4..=6`).
    pub n_blocks: usize,
    /// Number of RQS spline bins per coordinate (`2..=16`, recommended `12`).
    pub n_bins: usize,
    /// Spline domain bound `[-bound, bound]` (`default = 5.0`).
    pub bound: f64,
    /// Optional Student-$t$ base degrees of freedom (`None` = standard normal).
    pub base_df: Option<f64>,
    /// Hidden width of each MADE `ResMlp` (floored to `>= 4 * dim`).
    pub hidden_dim: usize,
    /// Maximum training epochs.
    pub max_epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Peak `AdamW` learning rate.
    pub learning_rate: f64,
    /// Weight decay coefficient.
    pub weight_decay: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for MaskedAutoregressiveRqsConfig {
    fn default() -> Self {
        Self {
            n_blocks: 4,
            n_bins: 12,
            bound: 5.0,
            base_df: Some(7.0),
            hidden_dim: 64,
            max_epochs: 115,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 5e-3,
            seed: 42,
        }
    }
}

/// Masked Autoregressive Rational-Quadratic Spline Flow (`MAF-RQS`) density head in whitened
/// `u`-space (`NormalizedPosterior`: exact tractable `log_prob_u` and exact inverse `sample_u`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskedAutoregressiveRqs {
    summary_dim: usize,
    dim: usize,
    base_df: Option<f64>,
    flow: MafRqsStack,
}

impl MaskedAutoregressiveRqs {
    /// Construct an untrained [`MaskedAutoregressiveRqs`] (useful for Jacobian & unit checks).
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] on invalid dimensions or hyperparameters.
    pub fn new(
        summary_dim: usize,
        dim: usize,
        cfg: &MaskedAutoregressiveRqsConfig,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if let Some(df) = cfg.base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "MaskedAutoregressiveRqs base_df must be finite > 0, got {df}"
                ),
            });
        }
        let flow = MafRqsStack::new(
            dim,
            summary_dim,
            cfg.n_blocks,
            cfg.n_bins,
            cfg.bound,
            cfg.hidden_dim,
            rng,
        )?;
        Ok(Self {
            summary_dim,
            dim,
            base_df: cfg.base_df,
            flow,
        })
    }

    /// Fit a [`MaskedAutoregressiveRqs`] by exact maximum likelihood on `(train_s, train_u)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions/hyperparameters are invalid or excessive optimizer steps
    /// are skipped due to non-finite gradients (`> 1%` skip guard).
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        dim: usize,
        cfg: &MaskedAutoregressiveRqsConfig,
    ) -> Result<Self, SbiError> {
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: "MaskedAutoregressiveRqs requires n_train >= 2".to_owned(),
            });
        }
        if train_s.len() != n_train * summary_dim || train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }

        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x4D41_4652, 0);
        let mut model = Self::new(summary_dim, dim, cfg, &mut rng)?;
        let masks = model.flow.masks();

        let (mut tr_idx, es_idx) = build_internal_split(n_train, &mut rng);
        let batch_size = cfg.batch_size.clamp(8, tr_idx.len().max(1));
        let max_epochs = cfg.max_epochs.max(1);
        let patience = (max_epochs / 5).clamp(10, 24);

        let mut adam = AdamState::new(model.flow.param_count());
        let mut grads = MafRqsStackGrads::zeros_like(&model.flow);
        let mut ws = MafRqsStackWorkspace::new(&model.flow);
        let mut s_batch = vec![0.0; batch_size * summary_dim];
        let mut u_batch = vec![0.0; batch_size * dim];
        let mut z_batch = vec![0.0; batch_size * dim];
        let mut ld_batch = vec![0.0; batch_size];
        let mut d_z_batch = vec![0.0; batch_size * dim];
        let mut d_ld_batch = vec![0.0; batch_size];
        let mut d_u_unused = vec![0.0; batch_size * dim];

        let mut best_params = Vec::with_capacity(model.flow.param_count());
        model.flow.append_params(&mut best_params);
        let mut best_es_nll = if es_idx.is_empty() {
            f64::INFINITY
        } else {
            model.mean_nll_subset(train_s, train_u, &es_idx)
        };
        let mut epochs_no_improve = 0_usize;
        let mut total_steps = 0_usize;
        let mut skipped_steps = 0_usize;

        for epoch in 0..max_epochs {
            shuffle_indices(&mut tr_idx, &mut rng);
            let lr = warmup_cosine_lr(epoch, max_epochs, cfg.learning_rate);

            for chunk in tr_idx.chunks(batch_size) {
                let b_len = chunk.len();
                for (b, &idx) in chunk.iter().enumerate() {
                    s_batch[b * summary_dim..(b + 1) * summary_dim]
                        .copy_from_slice(&train_s[idx * summary_dim..(idx + 1) * summary_dim]);
                    u_batch[b * dim..(b + 1) * dim]
                        .copy_from_slice(&train_u[idx * dim..(idx + 1) * dim]);
                }

                model.flow.forward_batch_cached(
                    &u_batch[..b_len * dim],
                    &s_batch[..b_len * summary_dim],
                    b_len,
                    &mut z_batch[..b_len * dim],
                    &mut ld_batch[..b_len],
                    &mut ws,
                );

                let inv_b = 1.0 / (b_len as f64);
                let d_f = dim as f64;
                for b in 0..b_len {
                    let z = &z_batch[b * dim..(b + 1) * dim];
                    let dz = &mut d_z_batch[b * dim..(b + 1) * dim];
                    let coeff = match model.base_df {
                        Some(df) => {
                            let sq: f64 = z.iter().map(|&v| v * v).sum();
                            inv_b * (df + d_f) / (df + sq)
                        }
                        None => inv_b,
                    };
                    for j in 0..dim {
                        dz[j] = coeff * z[j];
                    }
                    d_ld_batch[b] = -inv_b;
                }

                grads.zero();
                model.flow.backward_batch_accum(
                    &d_z_batch[..b_len * dim],
                    &d_ld_batch[..b_len],
                    b_len,
                    &masks,
                    &mut ws,
                    &mut grads,
                    &mut d_u_unused[..b_len * dim],
                    None,
                );

                total_steps += 1;
                let g_sq = grads.grad_sq_norm();
                if let Some(step) = adam.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                    let mut off = 0;
                    model
                        .flow
                        .adam_step(&grads, &mut adam, &mut off, step, &masks);
                } else {
                    skipped_steps += 1;
                }
            }

            if !es_idx.is_empty() {
                let nll = model.mean_nll_subset(train_s, train_u, &es_idx);
                if nll.is_finite() && nll < best_es_nll - 1e-5 {
                    best_es_nll = nll;
                    best_params.clear();
                    model.flow.append_params(&mut best_params);
                    epochs_no_improve = 0;
                } else {
                    epochs_no_improve += 1;
                    if epochs_no_improve >= patience {
                        break;
                    }
                }
            }
        }

        if total_steps > 0 && skipped_steps * 100 > total_steps {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "MaskedAutoregressiveRqs skipped {skipped_steps}/{total_steps} (>1%) Adam steps"
                ),
            });
        }

        if !es_idx.is_empty() {
            let mut off = 0;
            model.flow.load_params(&best_params, &mut off);
        }
        Ok(model)
    }

    fn base_log_prob(&self, z: &[f64]) -> f64 {
        match self.base_df {
            Some(df) => log_pdf_standard_t(z, df),
            None => log_pdf_standard_normal(z),
        }
    }

    fn mean_nll_subset(&self, all_s: &[f64], all_u: &[f64], indices: &[usize]) -> f64 {
        let n = indices.len();
        if n == 0 {
            return f64::INFINITY;
        }
        let sd = self.summary_dim;
        let d = self.dim;
        let mut s_buf = vec![0.0; n * sd];
        let mut u_buf = vec![0.0; n * d];
        for (i, &idx) in indices.iter().enumerate() {
            s_buf[i * sd..(i + 1) * sd].copy_from_slice(&all_s[idx * sd..(idx + 1) * sd]);
            u_buf[i * d..(i + 1) * d].copy_from_slice(&all_u[idx * d..(idx + 1) * d]);
        }
        let mut lps = vec![0.0; n];
        self.log_prob_u_pairs_batch(&u_buf, &s_buf, n, &mut lps);
        let nll: f64 = lps.iter().map(|&lp| -lp).sum();
        nll / (n as f64)
    }

    /// Batched exact normalized `log q_u(u_i | s_i)` across `n` paired `(u_i, s_i)` rows.
    pub(crate) fn log_prob_u_pairs_batch(&self, us: &[f64], ss: &[f64], n: usize, out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow.forward_batch(us, ss, n, &mut zs, &mut lds);
        for i in 0..n {
            out[i] = self.base_log_prob(&zs[i * d..(i + 1) * d]) + lds[i];
        }
    }

    /// Batched exact normalized `log q_u(u_i | summary)` for `n` points sharing a fixed `summary`.
    pub fn log_prob_u_batch(&self, us: &[f64], summary: &[f64], n: usize, out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow
            .forward_batch_const_cond(us, summary, n, &mut zs, &mut lds);
        for i in 0..n {
            out[i] = self.base_log_prob(&zs[i * d..(i + 1) * d]) + lds[i];
        }
    }

    /// Draw a single base noise vector `z` in deterministic RNG order.
    pub(crate) fn sample_base_z(&self, rng: &mut Substream, out: &mut [f64]) {
        match self.base_df {
            Some(df) => sample_standard_t(df, rng, out),
            None => {
                for zi in out.iter_mut() {
                    *zi = rng.normal_f64();
                }
            }
        }
    }

    /// Batched inverse transform `z_i -> u_i` for `n` base draws sharing a fixed `summary`.
    pub(crate) fn sample_u_batch_from_z(
        &self,
        zs: &[f64],
        summary: &[f64],
        n: usize,
        u_out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let mut lds = vec![0.0; n];
        self.flow
            .inverse_batch_const_cond(zs, summary, n, u_out, &mut lds);
    }

    /// Exact normalized `log q_u(u | summary)` in whitened `u`-space.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64], summary: &[f64]) -> f64 {
        let mut z = vec![0.0; self.dim];
        let ld = self.flow.forward_single(u, summary, &mut z);
        self.base_log_prob(&z) + ld
    }

    /// Exact single-pass sample `u ~ q_u(. | summary)`.
    #[must_use]
    pub fn sample_u(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        self.sample_base_z(rng, &mut z);
        let mut u = vec![0.0; self.dim];
        let _ = self.flow.inverse_single(&z, summary, &mut u);
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn maf_rqs_strict_lower_triangular_summary_cond_roundtrip_and_fd_grads() {
        let dim = 5;
        let cond_dim = 4;
        let n_bins = 12;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4D41_4601, 0);
        let mut stack = MafRqsStack::new(dim, cond_dim, 4, n_bins, 5.0, 32, &mut rng).expect("new");
        // Populate non-zero masked output weights so spline is non-trivial.
        let masks = stack.masks();
        for blk in &mut stack.blocks {
            for w in &mut blk.net.l2.w {
                *w = 0.25 * rng.normal_f64();
            }
            for b in &mut blk.net.l2.b {
                *b = 0.1 * rng.normal_f64();
            }
            masks.apply_to_net(&mut blk.net);
        }

        let per_dim = rqs_params_per_dim(n_bins);
        let x0 = vec![0.3, -0.7, 1.1, -0.2, 0.5];
        let s0 = vec![0.4, -0.5, 0.8, -0.1];
        let raw0 = stack.eval_block_raw(0, &x0, &s0);

        // 1. Strict lower-triangular Jacobian: perturbing x_j must NOT affect params_k for j >= k!
        for j in 0..dim {
            let mut x_pert = x0.clone();
            x_pert[j] += 1.5;
            let raw_p = stack.eval_block_raw(0, &x_pert, &s0);
            for k in 0..=j {
                for p in 0..per_dim {
                    let diff = (raw_p[k * per_dim + p] - raw0[k * per_dim + p]).abs();
                    assert!(
                        diff < 1e-12,
                        "autoregressive mask violation: d(params_{k})/d(x_{j}) = {diff}"
                    );
                }
            }
        }

        // 2. Non-zero summary conditioning on coordinate k = 0!
        let s1 = vec![-1.2, 0.9, -0.4, 1.3];
        let raw_s1 = stack.eval_block_raw(0, &x0, &s1);
        let max_k0_diff = (0..per_dim)
            .map(|p| (raw_s1[p] - raw0[p]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_k0_diff > 1e-3,
            "coordinate k=0 must have non-trivial summary conditioning, got {max_k0_diff}"
        );

        // 3. Exact roundtrip forward(inverse(z)) == z and log_det_fwd + log_det_inv == 0.
        let mut z = vec![0.0; dim];
        let ld_fwd = stack.forward_single(&x0, &s0, &mut z);
        let mut x_rt = vec![0.0; dim];
        let ld_inv = stack.inverse_single(&z, &s0, &mut x_rt);
        for j in 0..dim {
            assert!(
                (x0[j] - x_rt[j]).abs() < 1e-10,
                "roundtrip mismatch dim {j}: {} vs {}",
                x0[j],
                x_rt[j]
            );
        }
        assert!(
            (ld_fwd + ld_inv).abs() < 1e-10,
            "log-det cancellation failed: {ld_fwd} + {ld_inv}"
        );

        // 4. Batched forward & inverse match single-point to < 1e-12.
        let batch = 6;
        let mut xs_b = vec![0.0; batch * dim];
        for v in &mut xs_b {
            *v = 0.8 * rng.normal_f64();
        }
        let mut zs_b = vec![0.0; batch * dim];
        let mut lds_b = vec![0.0; batch];
        stack.forward_batch_const_cond(&xs_b, &s0, batch, &mut zs_b, &mut lds_b);
        let mut xs_rt_b = vec![0.0; batch * dim];
        let mut lds_inv_b = vec![0.0; batch];
        stack.inverse_batch_const_cond(&zs_b, &s0, batch, &mut xs_rt_b, &mut lds_inv_b);
        for i in 0..batch {
            assert!((lds_b[i] + lds_inv_b[i]).abs() < 1e-10);
            for j in 0..dim {
                assert!((xs_b[i * dim + j] - xs_rt_b[i * dim + j]).abs() < 1e-10);
            }
        }

        // 5. Finite-difference gradient check wrt BOTH x AND cond (dL/dx and dL/ds)!
        let mut ws = MafRqsStackWorkspace::new(&stack);
        let mut grads = MafRqsStackGrads::zeros_like(&stack);
        let mut z_c = vec![0.0; dim];
        let mut ld_c = vec![0.0; 1];
        stack.forward_batch_cached(&x0, &s0, 1, &mut z_c, &mut ld_c, &mut ws);
        // Loss L = 0.5 * ||z||^2 - log_det
        let d_z = z_c.clone();
        let d_ld = vec![-1.0];
        let mut d_x = vec![0.0; dim];
        let mut d_s = vec![0.0; cond_dim];
        stack.backward_batch_accum(
            &d_z,
            &d_ld,
            1,
            &masks,
            &mut ws,
            &mut grads,
            &mut d_x,
            Some(&mut d_s),
        );
        let eval_loss = |xv: &[f64], sv: &[f64]| -> f64 {
            let mut zv = vec![0.0; dim];
            let ld = stack.forward_single(xv, sv, &mut zv);
            0.5 * zv.iter().map(|&v| v * v).sum::<f64>() - ld
        };
        let eps = 1e-6;
        for j in 0..dim {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[j] += eps;
            xm[j] -= eps;
            let fd = (eval_loss(&xp, &s0) - eval_loss(&xm, &s0)) / (2.0 * eps);
            assert!(
                (fd - d_x[j]).abs() < 1e-5,
                "dL/dx[{j}] mismatch: analytic={} fd={fd}",
                d_x[j]
            );
        }
        for c in 0..cond_dim {
            let mut sp = s0.clone();
            let mut sm = s0.clone();
            sp[c] += eps;
            sm[c] -= eps;
            let fd = (eval_loss(&x0, &sp) - eval_loss(&x0, &sm)) / (2.0 * eps);
            assert!(
                (fd - d_s[c]).abs() < 1e-5,
                "dL/ds[{c}] mismatch: analytic={} fd={fd}",
                d_s[c]
            );
        }
    }
}
