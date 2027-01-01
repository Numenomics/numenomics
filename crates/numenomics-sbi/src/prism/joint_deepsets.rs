//! End-to-end jointly trained `CountAwareDeepSets` v2 (`[mean, min, max, std_safe, PMA_4,
//! ln(N), 1/sqrt(N)]`) + `MaskedAutoregressiveRqs` (with optional `ConditionalGmmBase`) density
//! head (`JointSetMafRqs`) for variable-cardinality
//! [`crate::prism::ObservationSchema::ExchangeableSet`].
//!
//! Pre-pooling item representations `h_i = phi1(SiLU(phi0(x_i)))` are strictly linear (no
//! trailing `SiLU`) so `min` and `max` order statistics are symmetric and unbounded, while
//! `std_safe = sqrt(var + 1e-6)` and shift-invariant `PMA` softmax attention gradients remain
//! exact and finite at `N = 1` and on all-identical constant sets.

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
    AdamState, AdamStep, Linear, log_pdf_standard_normal, log_pdf_standard_t, sample_standard_t,
    shuffle_indices, silu, silu_deriv,
};
use crate::prism::maf_rqs::{
    ConditionalGmmBase, ConditionalGmmGrads, ConditionalGmmWorkspace, GMM_USAGE_REG_INIT,
    MAF_RQS_MAX_AUTO_DIM, MadeMasks, MafRqsStack, MafRqsStackGrads, MafRqsStackWorkspace,
};

/// Variance floor inside `std_safe = sqrt(var + STD_SAFE_EPS)` so gradients stay bounded at
/// `N = 1` and on all-identical items (`sqrt(1e-6) = 1e-3`).
const STD_SAFE_EPS: f64 = 1e-6;
/// Number of orthogonal softmax-attention pooling heads (PMA).
const PMA_HEADS: usize = 4;

/// Smooth linear-core tail damping `z` for `|z| <= 6` and logarithmic beyond `6`.
#[inline]
fn smooth_item_damp(z: f64) -> f64 {
    let az = z.abs();
    if az <= 6.0 {
        z
    } else {
        z.signum() * (6.0 + (1.0 + (az - 6.0) / 4.0).ln() * 4.0)
    }
}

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

/// Sample `k` orthonormal query vectors in `R^h` via Modified Gram-Schmidt (`[k, h]` row-major).
fn sample_orthogonal_queries(k: usize, h: usize, rng: &mut Substream) -> Vec<f64> {
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut v = vec![0.0; h];
        loop {
            for x in &mut v {
                *x = rng.normal_f64();
            }
            for _pass in 0..2 {
                for prev in &rows {
                    let dot: f64 = prev.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                    for j in 0..h {
                        v[j] -= dot * prev[j];
                    }
                }
            }
            let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm > 1e-8 && norm.is_finite() {
                for x in &mut v {
                    *x /= norm;
                }
                break;
            }
        }
        rows.push(v);
    }
    let mut flat = Vec::with_capacity(k * h);
    for r in rows {
        flat.extend_from_slice(&r);
    }
    flat
}

/// Permutation-invariant, count-aware ragged set encoder (`phi_psi` with linear pre-pooling
/// output + `[mean, min, max, std_safe, PMA_4, ln(N), 1/sqrt(N)]` + projection head).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CountAwareDeepSets {
    item_dim: usize,
    hidden_dim: usize,
    embed_dim: usize,
    item_mean: Vec<f64>,
    item_std: Vec<f64>,
    phi0: Linear,
    phi1: Linear,
    /// Orthogonal-initialized softmax attention query vectors `[PMA_HEADS, hidden_dim]`.
    attn_q: Vec<f64>,
    proj: Linear,
}

struct DeepSetsGrads {
    gw0: Vec<f64>,
    gb0: Vec<f64>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    gq: Vec<f64>,
    gwp: Vec<f64>,
    gbp: Vec<f64>,
}

impl DeepSetsGrads {
    fn zeros_like(enc: &CountAwareDeepSets) -> Self {
        Self {
            gw0: vec![0.0; enc.phi0.w.len()],
            gb0: vec![0.0; enc.phi0.b.len()],
            gw1: vec![0.0; enc.phi1.w.len()],
            gb1: vec![0.0; enc.phi1.b.len()],
            gq: vec![0.0; enc.attn_q.len()],
            gwp: vec![0.0; enc.proj.w.len()],
            gbp: vec![0.0; enc.proj.b.len()],
        }
    }

    fn zero(&mut self) {
        self.gw0.fill(0.0);
        self.gb0.fill(0.0);
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gq.fill(0.0);
        self.gwp.fill(0.0);
        self.gbp.fill(0.0);
    }

    fn grad_sq_norm(&self) -> f64 {
        let mut sq = 0.0;
        for slice in [
            self.gw0.as_slice(),
            self.gb0.as_slice(),
            self.gw1.as_slice(),
            self.gb1.as_slice(),
            self.gq.as_slice(),
            self.gwp.as_slice(),
            self.gbp.as_slice(),
        ] {
            for &g in slice {
                sq += g * g;
            }
        }
        sq
    }
}

#[derive(Default)]
struct DeepSetsBatchCache {
    norm_items: Vec<f64>,
    z0: Vec<f64>,
    h0: Vec<f64>,
    h1: Vec<f64>,
    pooled: Vec<f64>,
    argmin: Vec<usize>,
    argmax: Vec<usize>,
    /// Attention weights `[total_items, PMA_HEADS]`.
    attn_alpha: Vec<f64>,
    proj_pre: Vec<f64>,
    // Backward scratch buffers
    d_proj_pre: Vec<f64>,
    d_pooled: Vec<f64>,
    d_h1: Vec<f64>,
    d_h0: Vec<f64>,
    d_z0: Vec<f64>,
    d_items_unused: Vec<f64>,
}

impl CountAwareDeepSets {
    /// Construct a new [`CountAwareDeepSets`] normalized strictly from training items.
    pub(crate) fn new(
        item_dim: usize,
        hidden_dim: usize,
        embed_dim: usize,
        item_mean: Vec<f64>,
        item_std: Vec<f64>,
        rng: &mut Substream,
    ) -> Self {
        let h = hidden_dim.max(PMA_HEADS);
        let pool_dim = (4 + PMA_HEADS) * h + 2;
        Self {
            item_dim,
            hidden_dim: h,
            embed_dim,
            item_mean,
            item_std,
            phi0: Linear::new_xavier(item_dim, h, 1.0, rng),
            phi1: Linear::new_xavier(h, h, 0.7, rng),
            attn_q: sample_orthogonal_queries(PMA_HEADS, h, rng),
            // Small output scale so joint training starts smoothly near the frozen baseline summary.
            proj: Linear::new_xavier(pool_dim, embed_dim, 0.12, rng),
        }
    }

    #[must_use]
    pub const fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    #[must_use]
    pub(crate) fn param_count(&self) -> usize {
        self.phi0.param_count()
            + self.phi1.param_count()
            + self.attn_q.len()
            + self.proj.param_count()
    }

    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        self.phi0.append_params(dst);
        self.phi1.append_params(dst);
        dst.extend_from_slice(&self.attn_q);
        self.proj.append_params(dst);
    }

    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        self.phi0.load_params(src, offset);
        self.phi1.load_params(src, offset);
        let qn = self.attn_q.len();
        self.attn_q.copy_from_slice(&src[*offset..*offset + qn]);
        *offset += qn;
        self.proj.load_params(src, offset);
    }

    fn adam_step(
        &mut self,
        grads: &DeepSetsGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
    ) {
        self.phi0
            .adam_step(&grads.gw0, &grads.gb0, adam, offset, step);
        self.phi1
            .adam_step(&grads.gw1, &grads.gb1, adam, offset, step);
        adam.step_slice(offset, &mut self.attn_q, &grads.gq, step);
        self.proj
            .adam_step(&grads.gwp, &grads.gbp, adam, offset, step);
    }

    /// Encode a single ragged set (`items.len() == n_items * item_dim`, `n_items >= 1`) into `out`
    /// (`len == embed_dim`). Strictly permutation-invariant.
    pub fn encode_single(&self, items: &[f64], n_items: usize, out: &mut [f64]) {
        debug_assert!(n_items >= 1);
        debug_assert_eq!(items.len(), n_items * self.item_dim);
        debug_assert_eq!(out.len(), self.embed_dim);

        let d = self.item_dim;
        let h = self.hidden_dim;
        let inv_sqrt_h = 1.0 / (h as f64).sqrt();
        let mut norm_items = vec![0.0; n_items * d];
        for i in 0..n_items {
            for j in 0..d {
                let raw = items[i * d + j];
                norm_items[i * d + j] =
                    smooth_item_damp((raw - self.item_mean[j]) / self.item_std[j]);
            }
        }
        let mut z0 = vec![0.0; n_items * h];
        let mut h0 = vec![0.0; n_items * h];
        let mut h1 = vec![0.0; n_items * h];
        self.phi0
            .forward_batch_blocked(&norm_items, n_items, &mut z0);
        for i in 0..(n_items * h) {
            h0[i] = silu(z0[i]);
        }
        // Strictly linear pre-pooling representation so `min` & `max` are symmetric & unbounded.
        self.phi1.forward_batch_blocked(&h0, n_items, &mut h1);

        let n_f = n_items as f64;
        let inv_n = 1.0 / n_f;
        let pool_dim = (4 + PMA_HEADS) * h + 2;
        let mut pooled = vec![0.0; pool_dim];
        for k in 0..h {
            let mut sum = 0.0;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for i in 0..n_items {
                let v = h1[i * h + k];
                sum += v;
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let mean = sum * inv_n;
            let mut var_sum = 0.0;
            for i in 0..n_items {
                let diff = h1[i * h + k] - mean;
                var_sum += diff * diff;
            }
            pooled[k] = mean;
            pooled[h + k] = min_v;
            pooled[2 * h + k] = max_v;
            pooled[3 * h + k] = (var_sum * inv_n + STD_SAFE_EPS).sqrt();
        }

        // `PMA_HEADS` softmax attention pooling heads (numerically shift-invariant).
        let mut logits = vec![0.0; n_items];
        for m in 0..PMA_HEADS {
            let q_row = &self.attn_q[m * h..(m + 1) * h];
            let mut max_a = f64::NEG_INFINITY;
            for i in 0..n_items {
                let h_row = &h1[i * h..(i + 1) * h];
                let mut dot = 0.0;
                for k in 0..h {
                    dot += q_row[k] * h_row[k];
                }
                let a = dot * inv_sqrt_h;
                logits[i] = a;
                if a > max_a {
                    max_a = a;
                }
            }
            let mut sum_exp = 0.0;
            for i in 0..n_items {
                let e = (logits[i] - max_a).exp();
                logits[i] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-30);
            let dst = &mut pooled[(4 + m) * h..(5 + m) * h];
            dst.fill(0.0);
            for i in 0..n_items {
                let alpha = logits[i] * inv_sum;
                let h_row = &h1[i * h..(i + 1) * h];
                for k in 0..h {
                    dst[k] += alpha * h_row[k];
                }
            }
        }

        pooled[(4 + PMA_HEADS) * h] = n_f.ln();
        pooled[(4 + PMA_HEADS) * h + 1] = 1.0 / n_f.sqrt();

        let mut pre = vec![0.0; self.embed_dim];
        self.proj.forward(&pooled, &mut pre);
        for k in 0..self.embed_dim {
            out[k] = 3.0 * (pre[k] / 3.0).tanh();
        }
    }

    /// Batched forward pass across a CSR mini-batch (`set_offsets.len() == batch + 1`), caching
    /// activations in `cache` for exact reverse-mode backpropagation.
    #[allow(clippy::too_many_lines)]
    fn forward_batch_cached(
        &self,
        items_flat: &[f64],
        set_offsets: &[usize],
        batch: usize,
        out: &mut [f64],
        cache: &mut DeepSetsBatchCache,
    ) {
        let d = self.item_dim;
        let h = self.hidden_dim;
        let e_dim = self.embed_dim;
        let inv_sqrt_h = 1.0 / (h as f64).sqrt();
        let pool_dim = (4 + PMA_HEADS) * h + 2;
        let total_items = set_offsets[batch];

        cache.norm_items.resize(total_items * d, 0.0);
        for i in 0..total_items {
            for j in 0..d {
                let raw = items_flat[i * d + j];
                cache.norm_items[i * d + j] =
                    smooth_item_damp((raw - self.item_mean[j]) / self.item_std[j]);
            }
        }

        let nh = total_items * h;
        cache.z0.resize(nh, 0.0);
        cache.h0.resize(nh, 0.0);
        cache.h1.resize(nh, 0.0);

        self.phi0.forward_batch(
            &cache.norm_items[..total_items * d],
            total_items,
            &mut cache.z0[..nh],
        );
        for i in 0..nh {
            cache.h0[i] = silu(cache.z0[i]);
        }
        // Strictly linear pre-pooling representation (no trailing SiLU).
        self.phi1
            .forward_batch(&cache.h0[..nh], total_items, &mut cache.h1[..nh]);

        cache.pooled.resize(batch * pool_dim, 0.0);
        cache.argmin.resize(batch * h, 0);
        cache.argmax.resize(batch * h, 0);
        cache.attn_alpha.resize(total_items * PMA_HEADS, 0.0);

        let mut logits_buf = Vec::new();
        for b in 0..batch {
            let s0 = set_offsets[b];
            let s1 = set_offsets[b + 1];
            let n_items = (s1 - s0).max(1);
            let n_f = n_items as f64;
            let inv_n = 1.0 / n_f;
            let p_row = &mut cache.pooled[b * pool_dim..(b + 1) * pool_dim];
            let amin_row = &mut cache.argmin[b * h..(b + 1) * h];
            let amax_row = &mut cache.argmax[b * h..(b + 1) * h];

            for k in 0..h {
                let mut sum = 0.0;
                let mut min_v = f64::INFINITY;
                let mut max_v = f64::NEG_INFINITY;
                let mut min_i = s0;
                let mut max_i = s0;
                for i in s0..s1 {
                    let v = cache.h1[i * h + k];
                    sum += v;
                    if v < min_v {
                        min_v = v;
                        min_i = i;
                    }
                    if v > max_v {
                        max_v = v;
                        max_i = i;
                    }
                }
                let mean = sum * inv_n;
                let mut var_sum = 0.0;
                for i in s0..s1 {
                    let diff = cache.h1[i * h + k] - mean;
                    var_sum += diff * diff;
                }
                p_row[k] = mean;
                p_row[h + k] = min_v;
                p_row[2 * h + k] = max_v;
                p_row[3 * h + k] = (var_sum * inv_n + STD_SAFE_EPS).sqrt();
                amin_row[k] = min_i;
                amax_row[k] = max_i;
            }

            logits_buf.resize(n_items, 0.0);
            for m in 0..PMA_HEADS {
                let q_row = &self.attn_q[m * h..(m + 1) * h];
                let mut max_a = f64::NEG_INFINITY;
                for (loc, i) in (s0..s1).enumerate() {
                    let h_row = &cache.h1[i * h..(i + 1) * h];
                    let mut dot = 0.0;
                    for k in 0..h {
                        dot += q_row[k] * h_row[k];
                    }
                    let a = dot * inv_sqrt_h;
                    logits_buf[loc] = a;
                    if a > max_a {
                        max_a = a;
                    }
                }
                let mut sum_exp = 0.0;
                for loc in 0..n_items {
                    let e = (logits_buf[loc] - max_a).exp();
                    logits_buf[loc] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-30);
                let dst = &mut p_row[(4 + m) * h..(5 + m) * h];
                dst.fill(0.0);
                for (loc, i) in (s0..s1).enumerate() {
                    let alpha = logits_buf[loc] * inv_sum;
                    cache.attn_alpha[i * PMA_HEADS + m] = alpha;
                    let h_row = &cache.h1[i * h..(i + 1) * h];
                    for k in 0..h {
                        dst[k] += alpha * h_row[k];
                    }
                }
            }

            p_row[(4 + PMA_HEADS) * h] = n_f.ln();
            p_row[(4 + PMA_HEADS) * h + 1] = 1.0 / n_f.sqrt();
        }

        cache.proj_pre.resize(batch * e_dim, 0.0);
        self.proj.forward_batch(
            &cache.pooled[..batch * pool_dim],
            batch,
            &mut cache.proj_pre[..batch * e_dim],
        );
        for i in 0..(batch * e_dim) {
            out[i] = 3.0 * (cache.proj_pre[i] / 3.0).tanh();
        }
    }

    /// Exact reverse-mode backpropagation through the CSR mini-batch into `grads`.
    #[allow(clippy::too_many_lines)]
    fn backward_batch_accum(
        &self,
        set_offsets: &[usize],
        batch: usize,
        d_out: &[f64],
        cache: &mut DeepSetsBatchCache,
        grads: &mut DeepSetsGrads,
    ) {
        let d = self.item_dim;
        let h = self.hidden_dim;
        let e_dim = self.embed_dim;
        let inv_sqrt_h = 1.0 / (h as f64).sqrt();
        let pool_dim = (4 + PMA_HEADS) * h + 2;
        let total_items = set_offsets[batch];
        let nh = total_items * h;

        cache.d_proj_pre.resize(batch * e_dim, 0.0);
        for i in 0..(batch * e_dim) {
            let th = (cache.proj_pre[i] / 3.0).tanh();
            cache.d_proj_pre[i] = d_out[i] * (1.0 - th * th);
        }

        cache.d_pooled.resize(batch * pool_dim, 0.0);
        self.proj.backward_batch(
            &cache.pooled[..batch * pool_dim],
            &cache.d_proj_pre[..batch * e_dim],
            batch,
            &mut grads.gwp,
            &mut grads.gbp,
            &mut cache.d_pooled[..batch * pool_dim],
        );

        cache.d_h1.resize(nh, 0.0);
        cache.d_h1[..nh].fill(0.0);
        for b in 0..batch {
            let s0 = set_offsets[b];
            let s1 = set_offsets[b + 1];
            let n_items = (s1 - s0).max(1);
            let inv_n = 1.0 / (n_items as f64);
            let p_row = &cache.pooled[b * pool_dim..(b + 1) * pool_dim];
            let dp_row = &cache.d_pooled[b * pool_dim..(b + 1) * pool_dim];
            let amin_row = &cache.argmin[b * h..(b + 1) * h];
            let amax_row = &cache.argmax[b * h..(b + 1) * h];

            // 1. Moment + extrema pooling gradients (`mean`, `min`, `max`, `std_safe`).
            for k in 0..h {
                let mean = p_row[k];
                let std_safe = p_row[3 * h + k];
                let d_mean = dp_row[k] * inv_n;
                let d_min = dp_row[h + k];
                let d_max = dp_row[2 * h + k];
                let d_std_coeff = dp_row[3 * h + k] * inv_n / std_safe;
                let min_i = amin_row[k];
                let max_i = amax_row[k];

                for i in s0..s1 {
                    let v = cache.h1[i * h + k];
                    let mut g = d_mean + d_std_coeff * (v - mean);
                    if i == min_i {
                        g += d_min;
                    }
                    if i == max_i {
                        g += d_max;
                    }
                    cache.d_h1[i * h + k] = g;
                }
            }

            // 2. Shift-invariant PMA softmax-attention backward:
            //    `dL/da_{m,i} = alpha_{m,i} * dot(g_m, h_i - h_bar_m)` (strictly 0 at N=1!).
            for m in 0..PMA_HEADS {
                let h_bar = &p_row[(4 + m) * h..(5 + m) * h];
                let g_m = &dp_row[(4 + m) * h..(5 + m) * h];
                let q_row = &self.attn_q[m * h..(m + 1) * h];
                let gq_row = &mut grads.gq[m * h..(m + 1) * h];

                for i in s0..s1 {
                    let alpha = cache.attn_alpha[i * PMA_HEADS + m];
                    let h_row = &cache.h1[i * h..(i + 1) * h];
                    let mut dot_diff = 0.0;
                    for k in 0..h {
                        dot_diff += g_m[k] * (h_row[k] - h_bar[k]);
                    }
                    let d_a = alpha * dot_diff * inv_sqrt_h;
                    let dh_row = &mut cache.d_h1[i * h..(i + 1) * h];
                    for k in 0..h {
                        dh_row[k] += alpha * g_m[k] + d_a * q_row[k];
                        gq_row[k] += d_a * h_row[k];
                    }
                }
            }
        }

        // Backprop through linear `phi1` -> `silu` -> `phi0`.
        cache.d_h0.resize(nh, 0.0);
        self.phi1.backward_batch(
            &cache.h0[..nh],
            &cache.d_h1[..nh],
            total_items,
            &mut grads.gw1,
            &mut grads.gb1,
            &mut cache.d_h0[..nh],
        );
        cache.d_z0.resize(nh, 0.0);
        for i in 0..nh {
            cache.d_z0[i] = cache.d_h0[i] * silu_deriv(cache.z0[i]);
        }
        cache.d_items_unused.resize(total_items * d, 0.0);
        self.phi0.backward_batch(
            &cache.norm_items[..total_items * d],
            &cache.d_z0[..nh],
            total_items,
            &mut grads.gw0,
            &mut grads.gb0,
            &mut cache.d_items_unused[..total_items * d],
        );
    }
}

/// Configuration for [`JointSetMafRqs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JointSetMafRqsConfig {
    /// Per-item `CountAwareDeepSets` hidden width (default `24`).
    pub set_hidden_dim: usize,
    /// Learned set embedding dimension concatenated onto `s_base` (default `16`).
    pub embed_dim: usize,
    /// Number of alternating MADE-RQS blocks (default `4`).
    pub n_blocks: usize,
    /// Number of RQS spline bins per coordinate (`2..=16`, default `12`).
    pub n_bins: usize,
    /// Spline domain bound `[-bound, bound]` (`default = 5.0`).
    pub bound: f64,
    /// Optional Student-$t$ base degrees of freedom (`Some(7.0)` default; ignored when `n_base_components >= 2`).
    pub base_df: Option<f64>,
    /// Number of latent base components (`1` = unimodal, `2..=12` = conditional diagonal GMM base).
    pub n_base_components: usize,
    /// Flow MADE hidden width.
    pub flow_hidden_dim: usize,
    /// Maximum training epochs.
    pub max_epochs: usize,
    /// Mini-batch size (number of sets per step).
    pub batch_size: usize,
    /// Peak `AdamW` learning rate.
    pub learning_rate: f64,
    /// Weight decay coefficient.
    pub weight_decay: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for JointSetMafRqsConfig {
    fn default() -> Self {
        Self {
            set_hidden_dim: 24,
            embed_dim: 16,
            n_blocks: 4,
            n_bins: 12,
            bound: 5.0,
            base_df: Some(7.0),
            n_base_components: 1,
            flow_hidden_dim: 48,
            max_epochs: 90,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 5e-3,
            seed: 42,
        }
    }
}

/// End-to-end jointly trained `CountAwareDeepSets` v2 + `MaskedAutoregressiveRqs` (with optional
/// conditional diagonal-GMM base) density head.
///
/// Always owns its private set encoder while leaving the frozen baseline `PrismEncoder` as the
/// sole owner of the OOD reference bank.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointSetMafRqs {
    base_summary_dim: usize,
    dim: usize,
    base_df: Option<f64>,
    #[serde(default)]
    base_gmm: Option<ConditionalGmmBase>,
    encoder: CountAwareDeepSets,
    flow: MafRqsStack,
}

impl JointSetMafRqs {
    /// Fit a [`JointSetMafRqs`] end-to-end on training sets `(tr_items, tr_offsets)`, frozen
    /// baseline summaries `tr_base_s`, and whitened parameters `tr_u`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid inputs or if `> 1%` of Adam steps are skipped.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn fit(
        tr_items: &[f64],
        tr_offsets: &[usize],
        item_dim: usize,
        tr_base_s: &[f64],
        tr_u: &[f64],
        n_train: usize,
        base_summary_dim: usize,
        dim: usize,
        cfg: &JointSetMafRqsConfig,
    ) -> Result<Self, SbiError> {
        if n_train < 2 || n_train.checked_add(1) != Some(tr_offsets.len()) {
            return Err(SbiError::InsufficientData {
                detail: "JointSetMafRqs requires n_train >= 2 and valid CSR offsets".to_owned(),
            });
        }
        if item_dim == 0 || dim == 0 || dim > MAF_RQS_MAX_AUTO_DIM {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "JointSetMafRqs requires item_dim > 0 and 1 <= dim <= {MAF_RQS_MAX_AUTO_DIM}"
                ),
            });
        }
        super::encoder::validate_csr_offsets(tr_offsets, tr_items.len(), item_dim)?;
        let expected_s =
            n_train
                .checked_mul(base_summary_dim)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "n_train * base_summary_dim overflow".to_owned(),
                })?;
        let expected_u = n_train
            .checked_mul(dim)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "n_train * dim overflow".to_owned(),
            })?;
        if tr_base_s.len() != expected_s {
            return Err(SbiError::DimensionMismatch {
                expected: expected_s,
                actual: tr_base_s.len(),
            });
        }
        if tr_u.len() != expected_u {
            return Err(SbiError::DimensionMismatch {
                expected: expected_u,
                actual: tr_u.len(),
            });
        }
        if let Some(df) = cfg.base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("JointSetMafRqs base_df must be finite > 0, got {df}"),
            });
        }

        // Compute train-only item mean & std for CountAwareDeepSets input normalization.
        let total_items = tr_offsets[n_train];
        let mut item_mean = vec![0.0; item_dim];
        let inv_tot = 1.0 / (total_items.max(1) as f64);
        for i in 0..total_items {
            for j in 0..item_dim {
                item_mean[j] += tr_items[i * item_dim + j] * inv_tot;
            }
        }
        let mut item_var = vec![0.0; item_dim];
        for i in 0..total_items {
            for j in 0..item_dim {
                let d = tr_items[i * item_dim + j] - item_mean[j];
                item_var[j] += d * d * inv_tot;
            }
        }
        let item_std: Vec<f64> = item_var.iter().map(|&v| v.sqrt().max(1e-6)).collect();

        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x4A53_4D46, 0);
        let encoder = CountAwareDeepSets::new(
            item_dim,
            cfg.set_hidden_dim.max(8),
            cfg.embed_dim.max(4),
            item_mean,
            item_std,
            &mut rng,
        );
        let joint_s_dim = base_summary_dim + encoder.embed_dim();
        let base_gmm = if cfg.n_base_components >= 2 {
            let gmm_h = (cfg.flow_hidden_dim / 2).clamp(24, 48);
            Some(ConditionalGmmBase::new(
                joint_s_dim,
                dim,
                cfg.n_base_components,
                gmm_h,
                cfg.base_df,
                &mut rng,
            )?)
        } else {
            None
        };
        let eff_flow_h = cfg.flow_hidden_dim.max(4 * dim);
        let flow = MafRqsStack::new(
            dim,
            joint_s_dim,
            cfg.n_blocks,
            cfg.n_bins,
            cfg.bound,
            eff_flow_h,
            &mut rng,
        )?;
        let masks = MadeMasks::build(
            dim,
            joint_s_dim,
            eff_flow_h,
            crate::nn::rqs_params_per_dim(cfg.n_bins),
        );

        let mut model = Self {
            base_summary_dim,
            dim,
            base_df: cfg.base_df,
            base_gmm,
            encoder,
            flow,
        };

        let (mut tr_idx, es_idx) = build_internal_split(n_train, &mut rng);
        let batch_size = cfg.batch_size.clamp(8, tr_idx.len().max(1));
        let max_epochs = cfg.max_epochs.max(1);
        let patience = (max_epochs / 5).clamp(10, 20);
        let reg_epochs = (max_epochs / 4).max(1);

        let gmm_params = model
            .base_gmm
            .as_ref()
            .map_or(0, ConditionalGmmBase::param_count);
        let total_params = model.encoder.param_count() + gmm_params + model.flow.param_count();
        let mut adam = AdamState::new(total_params);
        let mut enc_grads = DeepSetsGrads::zeros_like(&model.encoder);
        let mut gmm_grads = model.base_gmm.as_ref().map(ConditionalGmmGrads::zeros_like);
        let mut gmm_ws = ConditionalGmmWorkspace::default();
        let mut flow_grads = MafRqsStackGrads::zeros_like(&model.flow);
        let mut enc_cache = DeepSetsBatchCache::default();
        let mut flow_ws = MafRqsStackWorkspace::new(&model.flow);

        let e_dim = model.encoder.embed_dim();
        let mut batch_items: Vec<f64> = Vec::new();
        let mut batch_offsets: Vec<usize> = Vec::with_capacity(batch_size + 1);
        let mut embed_batch = vec![0.0; batch_size * e_dim];
        let mut joint_s_batch = vec![0.0; batch_size * joint_s_dim];
        let mut u_batch = vec![0.0; batch_size * dim];
        let mut z_batch = vec![0.0; batch_size * dim];
        let mut ld_batch = vec![0.0; batch_size];
        let mut d_z_batch = vec![0.0; batch_size * dim];
        let mut d_ld_batch = vec![0.0; batch_size];
        let mut d_u_unused = vec![0.0; batch_size * dim];
        let mut d_joint_s = vec![0.0; batch_size * joint_s_dim];
        let mut d_embed = vec![0.0; batch_size * e_dim];

        let mut best_params = Vec::with_capacity(total_params);
        model.encoder.append_params(&mut best_params);
        if let Some(g) = &model.base_gmm {
            g.append_params(&mut best_params);
        }
        model.flow.append_params(&mut best_params);
        let mut best_es_nll = if es_idx.is_empty() {
            f64::INFINITY
        } else {
            model.mean_nll_subset(tr_items, tr_offsets, tr_base_s, tr_u, &es_idx)
        };
        let mut epochs_no_improve = 0_usize;
        let mut total_steps = 0_usize;
        let mut skipped_steps = 0_usize;

        for epoch in 0..max_epochs {
            shuffle_indices(&mut tr_idx, &mut rng);
            let lr = warmup_cosine_lr(epoch, max_epochs, cfg.learning_rate);
            let usage_beta = if epoch < reg_epochs {
                GMM_USAGE_REG_INIT * (1.0 - (epoch as f64) / (reg_epochs as f64))
            } else {
                0.0
            };

            for chunk in tr_idx.chunks(batch_size) {
                let b_len = chunk.len();
                batch_items.clear();
                batch_offsets.clear();
                batch_offsets.push(0);
                for (b, &idx) in chunk.iter().enumerate() {
                    let s0 = tr_offsets[idx];
                    let s1 = tr_offsets[idx + 1];
                    batch_items.extend_from_slice(&tr_items[s0 * item_dim..s1 * item_dim]);
                    batch_offsets.push(batch_items.len() / item_dim);
                    u_batch[b * dim..(b + 1) * dim]
                        .copy_from_slice(&tr_u[idx * dim..(idx + 1) * dim]);
                }

                // 1. Forward CountAwareDeepSets v2 on packed CSR mini-batch.
                model.encoder.forward_batch_cached(
                    &batch_items,
                    &batch_offsets,
                    b_len,
                    &mut embed_batch[..b_len * e_dim],
                    &mut enc_cache,
                );

                // 2. Concatenate `[s_base, embed]` into `joint_s_batch`.
                for (b, &idx) in chunk.iter().enumerate() {
                    let dst = &mut joint_s_batch[b * joint_s_dim..(b + 1) * joint_s_dim];
                    dst[..base_summary_dim].copy_from_slice(
                        &tr_base_s[idx * base_summary_dim..(idx + 1) * base_summary_dim],
                    );
                    dst[base_summary_dim..joint_s_dim]
                        .copy_from_slice(&embed_batch[b * e_dim..(b + 1) * e_dim]);
                }

                // 3. Forward MAF-RQS flow.
                model.flow.forward_batch_cached(
                    &u_batch[..b_len * dim],
                    &joint_s_batch[..b_len * joint_s_dim],
                    b_len,
                    &mut z_batch[..b_len * dim],
                    &mut ld_batch[..b_len],
                    &mut flow_ws,
                );

                let inv_b = 1.0 / (b_len as f64);
                for b in 0..b_len {
                    d_ld_batch[b] = -inv_b;
                }
                d_joint_s[..b_len * joint_s_dim].fill(0.0);

                if let (Some(gmm), Some(gg)) = (&model.base_gmm, &mut gmm_grads) {
                    gg.zero();
                    let _ = gmm.forward_backward_batch_accum(
                        &z_batch[..b_len * dim],
                        &joint_s_batch[..b_len * joint_s_dim],
                        b_len,
                        usage_beta,
                        &mut gmm_ws,
                        gg,
                        &mut d_z_batch[..b_len * dim],
                        Some(&mut d_joint_s[..b_len * joint_s_dim]),
                    );
                } else {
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
                    }
                }

                // 4. Backward MAF-RQS -> flow_grads + dL/d(joint_s).
                flow_grads.zero();
                model.flow.backward_batch_accum(
                    &d_z_batch[..b_len * dim],
                    &d_ld_batch[..b_len],
                    b_len,
                    &masks,
                    &mut flow_ws,
                    &mut flow_grads,
                    &mut d_u_unused[..b_len * dim],
                    Some(&mut d_joint_s[..b_len * joint_s_dim]),
                );

                // 5. Extract `dL/d(embed)` and backprop through CountAwareDeepSets v2!
                for b in 0..b_len {
                    d_embed[b * e_dim..(b + 1) * e_dim].copy_from_slice(
                        &d_joint_s[b * joint_s_dim + base_summary_dim..(b + 1) * joint_s_dim],
                    );
                }
                enc_grads.zero();
                model.encoder.backward_batch_accum(
                    &batch_offsets,
                    b_len,
                    &d_embed[..b_len * e_dim],
                    &mut enc_cache,
                    &mut enc_grads,
                );

                // 6. Joint AdamW step with global gradient clipping and <=1% skip guard.
                total_steps += 1;
                let g_sq = enc_grads.grad_sq_norm()
                    + gmm_grads
                        .as_ref()
                        .map_or(0.0, ConditionalGmmGrads::grad_sq_norm)
                    + flow_grads.grad_sq_norm();
                if let Some(step) = adam.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                    let mut off = 0;
                    model
                        .encoder
                        .adam_step(&enc_grads, &mut adam, &mut off, step);
                    if let (Some(gmm), Some(gg)) = (&mut model.base_gmm, &gmm_grads) {
                        gmm.adam_step(gg, &mut adam, &mut off, step);
                    }
                    model
                        .flow
                        .adam_step(&flow_grads, &mut adam, &mut off, step, &masks);
                } else {
                    skipped_steps += 1;
                }
            }

            if !es_idx.is_empty() {
                let nll = model.mean_nll_subset(tr_items, tr_offsets, tr_base_s, tr_u, &es_idx);
                if nll.is_finite() && nll < best_es_nll - 1e-5 {
                    best_es_nll = nll;
                    best_params.clear();
                    model.encoder.append_params(&mut best_params);
                    if let Some(g) = &model.base_gmm {
                        g.append_params(&mut best_params);
                    }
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
                    "JointSetMafRqs skipped {skipped_steps}/{total_steps} (>1%) Adam steps"
                ),
            });
        }

        if !es_idx.is_empty() {
            let mut off = 0;
            model.encoder.load_params(&best_params, &mut off);
            if let Some(g) = &mut model.base_gmm {
                g.load_params(&best_params, &mut off);
            }
            model.flow.load_params(&best_params, &mut off);
        }
        Ok(model)
    }

    /// Build the joint summary `[base_summary, deepsets_embed(items, n_items)]` for one observation.
    #[must_use]
    pub fn build_joint_summary(
        &self,
        base_summary: &[f64],
        items: &[f64],
        n_items: usize,
    ) -> Vec<f64> {
        let e_dim = self.encoder.embed_dim();
        let mut joint = Vec::with_capacity(self.base_summary_dim + e_dim);
        joint.extend_from_slice(base_summary);
        let start = joint.len();
        joint.resize(start + e_dim, 0.0);
        self.encoder
            .encode_single(items, n_items, &mut joint[start..start + e_dim]);
        joint
    }

    /// Precompute raw conditional GMM base parameters from a cached `joint_summary`.
    pub(crate) fn eval_base_raw_from_joint(&self, joint_summary: &[f64]) -> Option<Vec<f64>> {
        self.base_gmm
            .as_ref()
            .map(|g| g.eval_raw_single(joint_summary))
    }

    fn base_log_prob_unimodal(&self, z: &[f64]) -> f64 {
        match self.base_df {
            Some(df) => log_pdf_standard_t(z, df),
            None => log_pdf_standard_normal(z),
        }
    }

    fn mean_nll_subset(
        &self,
        all_items: &[f64],
        all_offsets: &[usize],
        all_base_s: &[f64],
        all_u: &[f64],
        indices: &[usize],
    ) -> f64 {
        let n = indices.len();
        if n == 0 {
            return f64::INFINITY;
        }
        let d = self.dim;
        let item_dim = self.encoder.item_dim;
        let joint_s_dim = self.base_summary_dim + self.encoder.embed_dim();
        let mut joint_ss = vec![0.0; n * joint_s_dim];
        let mut us = vec![0.0; n * d];
        for (i, &idx) in indices.iter().enumerate() {
            let s0 = all_offsets[idx];
            let s1 = all_offsets[idx + 1];
            let js = self.build_joint_summary(
                &all_base_s[idx * self.base_summary_dim..(idx + 1) * self.base_summary_dim],
                &all_items[s0 * item_dim..s1 * item_dim],
                s1 - s0,
            );
            joint_ss[i * joint_s_dim..(i + 1) * joint_s_dim].copy_from_slice(&js);
            us[i * d..(i + 1) * d].copy_from_slice(&all_u[idx * d..(idx + 1) * d]);
        }
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow
            .forward_batch(&us, &joint_ss, n, &mut zs, &mut lds);
        let mut nll = 0.0;
        if let Some(gmm) = &self.base_gmm {
            let mut blps = vec![0.0; n];
            gmm.log_prob_pairs_batch(&zs, &joint_ss, n, &mut blps);
            for i in 0..n {
                nll -= blps[i] + lds[i];
            }
        } else {
            for i in 0..n {
                nll -= self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
        nll / (n as f64)
    }

    /// Evaluate batched `log q_u(u_i | (base_s_i, items_i))` across a CSR split (used on Selection).
    pub(crate) fn log_prob_u_ragged_split(
        &self,
        us: &[f64],
        base_ss: &[f64],
        items_flat: &[f64],
        offsets: &[usize],
        n: usize,
        out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let item_dim = self.encoder.item_dim;
        let joint_s_dim = self.base_summary_dim + self.encoder.embed_dim();
        let mut joint_ss = vec![0.0; n * joint_s_dim];
        for i in 0..n {
            let s0 = offsets[i];
            let s1 = offsets[i + 1];
            let js = self.build_joint_summary(
                &base_ss[i * self.base_summary_dim..(i + 1) * self.base_summary_dim],
                &items_flat[s0 * item_dim..s1 * item_dim],
                s1 - s0,
            );
            joint_ss[i * joint_s_dim..(i + 1) * joint_s_dim].copy_from_slice(&js);
        }
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow.forward_batch(us, &joint_ss, n, &mut zs, &mut lds);
        if let Some(gmm) = &self.base_gmm {
            let mut blps = vec![0.0; n];
            gmm.log_prob_pairs_batch(&zs, &joint_ss, n, &mut blps);
            for i in 0..n {
                out[i] = blps[i] + lds[i];
            }
        } else {
            for i in 0..n {
                out[i] = self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
    }

    /// Evaluate exact `log q_u(u | joint_summary)` from a cached joint summary.
    #[must_use]
    pub fn log_prob_u_from_joint(&self, u: &[f64], joint_summary: &[f64]) -> f64 {
        let mut z = vec![0.0; self.dim];
        let ld = self.flow.forward_single(u, joint_summary, &mut z);
        let blp = if let Some(gmm) = &self.base_gmm {
            let raw = gmm.eval_raw_single(joint_summary);
            gmm.log_prob_from_raw(&z, &raw)
        } else {
            self.base_log_prob_unimodal(&z)
        };
        blp + ld
    }

    /// Batched exact `log q_u(u_i | joint_summary)` for `n` points sharing a cached joint summary.
    pub fn log_prob_u_batch_from_joint(
        &self,
        us: &[f64],
        joint_summary: &[f64],
        n: usize,
        out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow
            .forward_batch_const_cond(us, joint_summary, n, &mut zs, &mut lds);
        if let Some(gmm) = &self.base_gmm {
            let raw = gmm.eval_raw_single(joint_summary);
            for i in 0..n {
                out[i] = gmm.log_prob_from_raw(&zs[i * d..(i + 1) * d], &raw) + lds[i];
            }
        } else {
            for i in 0..n {
                out[i] = self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
    }

    /// Draw a single base noise vector `z` in deterministic RNG order (using precomputed `base_raw`
    /// when `base_gmm` is active).
    pub(crate) fn sample_base_z_with_raw(
        &self,
        base_raw: Option<&[f64]>,
        rng: &mut Substream,
        out: &mut [f64],
    ) {
        if let (Some(gmm), Some(raw)) = (&self.base_gmm, base_raw) {
            gmm.sample_z_from_raw(raw, rng, out);
        } else {
            match self.base_df {
                Some(df) => sample_standard_t(df, rng, out),
                None => {
                    for zi in out.iter_mut() {
                        *zi = rng.normal_f64();
                    }
                }
            }
        }
    }

    /// Batched exact inverse `z_i -> u_i` for `n` base draws sharing a cached joint summary.
    pub(crate) fn sample_u_batch_from_joint(
        &self,
        zs: &[f64],
        joint_summary: &[f64],
        n: usize,
        u_out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let mut lds = vec![0.0; n];
        self.flow
            .inverse_batch_const_cond(zs, joint_summary, n, u_out, &mut lds);
    }

    /// Single-point exact sample `u ~ q_u(. | joint_summary)`.
    #[must_use]
    pub fn sample_u_from_joint(&self, joint_summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        let raw = self.eval_base_raw_from_joint(joint_summary);
        self.sample_base_z_with_raw(raw.as_deref(), rng, &mut z);
        let mut u = vec![0.0; self.dim];
        let _ = self.flow.inverse_single(&z, joint_summary, &mut u);
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_aware_deepsets_permutation_invariance_and_fd_grads_incl_n1_and_constant() {
        let item_dim = 2;
        let hidden_dim = 8;
        let embed_dim = 5;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4453_0001, 0);
        let enc = CountAwareDeepSets::new(
            item_dim,
            hidden_dim,
            embed_dim,
            vec![0.0, 0.5],
            vec![1.0, 0.8],
            &mut rng,
        );

        // 1. Permutation invariance on variable-N set (including min, max, std_safe & PMA heads).
        let set_a = vec![1.0, 0.4, -1.0, 0.9, 1.0, 0.25, -1.0, 1.3];
        let set_b = vec![-1.0, 1.3, 1.0, 0.25, 1.0, 0.4, -1.0, 0.9];
        let mut out_a = vec![0.0; embed_dim];
        let mut out_b = vec![0.0; embed_dim];
        enc.encode_single(&set_a, 4, &mut out_a);
        enc.encode_single(&set_b, 4, &mut out_b);
        for k in 0..embed_dim {
            assert!(
                (out_a[k] - out_b[k]).abs() < 1e-13,
                "DeepSets v2 permutation invariance failed at {k}: {} vs {}",
                out_a[k],
                out_b[k]
            );
        }

        // 2. Finite-difference gradient check across a batch containing:
        //    - Set 0: N = 1 singleton!
        //    - Set 1: N = 4 all-identical constant items!
        //    - Set 2: N = 5 general heterogeneous items!
        let items: Vec<f64> = vec![
            1.0, 0.6, // Set 0 (N=1)
            -1.0, 0.8, -1.0, 0.8, -1.0, 0.8, -1.0, 0.8, // Set 1 (N=4 constant)
            1.0, 0.2, -1.0, 0.7, 1.0, 1.1, -1.0, 0.4, 1.0, 0.9, // Set 2 (N=5)
        ];
        let offsets = vec![0_usize, 1, 5, 10];
        let batch = 3;
        let weights: Vec<f64> = (0..batch * embed_dim)
            .map(|i| 0.3 * ((i as f64) - 5.0))
            .collect();

        let mut cache = DeepSetsBatchCache::default();
        let mut grads = DeepSetsGrads::zeros_like(&enc);
        let mut out = vec![0.0; batch * embed_dim];
        enc.forward_batch_cached(&items, &offsets, batch, &mut out, &mut cache);
        enc.backward_batch_accum(&offsets, batch, &weights, &mut cache, &mut grads);

        let mut analytic = Vec::new();
        for slice in [
            &grads.gw0, &grads.gb0, &grads.gw1, &grads.gb1, &grads.gq, &grads.gwp, &grads.gbp,
        ] {
            analytic.extend_from_slice(slice);
        }
        assert!(
            analytic.iter().all(|g| g.is_finite()),
            "all DeepSets v2 gradients must be finite even on N=1 and constant sets"
        );

        let mut params = Vec::new();
        enc.append_params(&mut params);
        assert_eq!(params.len(), analytic.len());

        let eval_loss = |p: &[f64]| -> f64 {
            let mut e = enc.clone();
            let mut off = 0;
            e.load_params(p, &mut off);
            let mut c = DeepSetsBatchCache::default();
            let mut o = vec![0.0; batch * embed_dim];
            e.forward_batch_cached(&items, &offsets, batch, &mut o, &mut c);
            o.iter().zip(&weights).map(|(&a, &b)| a * b).sum()
        };

        let eps = 1e-6;
        for idx in (0..params.len()).step_by(5) {
            let mut pp = params.clone();
            let mut pm = params.clone();
            pp[idx] += eps;
            pm[idx] -= eps;
            let fd = (eval_loss(&pp) - eval_loss(&pm)) / (2.0 * eps);
            assert!(
                (fd - analytic[idx]).abs() < 1e-5,
                "DeepSets v2 grad[{idx}] mismatch: analytic={} fd={fd}",
                analytic[idx]
            );
        }
    }
}
