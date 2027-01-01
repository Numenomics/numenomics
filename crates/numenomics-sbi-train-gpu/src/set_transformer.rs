//! Length-bucketed GPU `SetTransformerEncoder` with count-aware pooling
//! (`[mean, std_safe, min, max, 4-head masked softmax PMA, log(N), 1/sqrt(N)]`) and optional
//! token-sequence output (`ConditioningRep`) for cross-attention / plate-aware topologies.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use serde::{Deserialize, Serialize};

/// Locked power-of-two bucket sizes preventing per-shape CubeCL JIT recompilation on variable-`N` sets.
pub const SET_BUCKETS: [usize; 6] = [16, 32, 64, 128, 256, 512];

/// Choose the smallest bucket size `>= max_len` (or round up to the next multiple of 128 above 512).
#[must_use]
pub const fn bucket_set_len(max_len: usize) -> usize {
    let mut i = 0;
    while i < SET_BUCKETS.len() {
        if max_len <= SET_BUCKETS[i] {
            return SET_BUCKETS[i];
        }
        i += 1;
    }
    max_len.div_ceil(128) * 128
}

/// Padded, length-bucketed batch of variable-`N` sets ready for GPU upload.
#[derive(Clone, Debug)]
pub struct BucketedSetBatch {
    /// Batch size `B`.
    pub batch: usize,
    /// Fixed bucket length `L`.
    pub bucket_len: usize,
    /// Item feature dimension `D_item`.
    pub item_dim: usize,
    /// Row-major padded items `[B * L * D_item]`.
    pub items: Vec<f32>,
    /// Row-major validity mask `[B * L]` (`1.0` valid, `0.0` pad).
    pub mask: Vec<f32>,
}

impl BucketedSetBatch {
    /// Pack ragged slice-of-sets into a fixed-bucket padded batch.
    #[must_use]
    pub fn pack(sets: &[&[f32]], item_dim: usize) -> Self {
        let batch = sets.len();
        let max_n = sets
            .iter()
            .map(|s| s.len() / item_dim.max(1))
            .max()
            .unwrap_or(1)
            .max(1);
        let bucket_len = bucket_set_len(max_n);
        let mut items = vec![0.0_f32; batch * bucket_len * item_dim];
        let mut mask = vec![0.0_f32; batch * bucket_len];
        for (b, s) in sets.iter().enumerate() {
            let n = s.len() / item_dim;
            let dst_off = b * bucket_len * item_dim;
            items[dst_off..dst_off + n * item_dim].copy_from_slice(&s[..n * item_dim]);
            for i in 0..n {
                mask[b * bucket_len + i] = 1.0;
            }
        }
        Self {
            batch,
            bucket_len,
            item_dim,
            items,
            mask,
        }
    }
}

/// Configuration for [`SetTransformerEncoder`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SetTransformerConfig {
    /// Per-item input feature dimension.
    pub item_dim: usize,
    /// Per-item hidden embedding width `H`.
    pub hidden_dim: usize,
    /// Number of PMA attention pooling heads (`>= 1`, default `4`).
    pub n_pma_heads: usize,
    /// Compact output embedding dimension.
    pub embed_dim: usize,
}

impl Default for SetTransformerConfig {
    fn default() -> Self {
        Self {
            item_dim: 4,
            hidden_dim: 64,
            n_pma_heads: 4,
            embed_dim: 32,
        }
    }
}

/// Permutation-invariant, count-aware GPU Set Encoder (`phi` + symmetric `min`/`max`/`mean`/`std_safe`
/// + `K`-head masked softmax PMA + `[log N, 1/sqrt(N)]` -> `rho` bottleneck).
#[derive(Module, Debug)]
pub struct SetTransformerEncoder {
    phi0: Linear,
    phi1: Linear,
    pma_keys: Linear,
    rho0: Linear,
    rho1: Linear,
    hidden_dim: usize,
    n_pma_heads: usize,
}

impl SetTransformerEncoder {
    /// Initialize encoder on `device`.
    pub fn new(cfg: &SetTransformerConfig, device: &Device) -> Self {
        let h = cfg.hidden_dim;
        let k = cfg.n_pma_heads.max(1);
        let pooled_dim = (4 + k) * h + 2;
        Self {
            phi0: LinearConfig::new(cfg.item_dim, h).init(device),
            phi1: LinearConfig::new(h, h).init(device),
            pma_keys: LinearConfig::new(h, k).init(device),
            rho0: LinearConfig::new(pooled_dim, h).init(device),
            rho1: LinearConfig::new(h, cfg.embed_dim).init(device),
            hidden_dim: h,
            n_pma_heads: k,
        }
    }

    /// Encode per-item token representations `[B, L, H]` before pooling (for cross-attention heads).
    pub fn encode_tokens(&self, items: Tensor<3>) -> Tensor<3> {
        let h0 = silu(self.phi0.forward(items));
        self.phi1.forward(h0)
    }

    /// Encode a bucketed set batch `(items: [B, L, D_item], mask: [B, L])` -> `[B, embed_dim]`.
    ///
    /// Masked slots (`mask <= 0`) are zeroed before linear/nonlinear layers, and empty sets
    /// (`sum(mask) == 0`) map cleanly to finite zero pooled statistics.
    pub fn forward(&self, items: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let [batch, seq_len, item_dim] = items.dims();
        let h = self.hidden_dim;
        let k = self.n_pma_heads;

        let valid_bool = mask.greater_scalar(0.0);
        let valid_items = valid_bool
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, item_dim]);
        let zeros_in = Tensor::<3>::zeros([batch, seq_len, item_dim], &items.device());
        let items_clean = items.mask_where(valid_items.bool_not(), zeros_in);

        let emb = self.encode_tokens(items_clean);

        let mask3 = valid_bool.float().unsqueeze_dim::<3>(2);
        let mask3_h = mask3.clone().expand([batch, seq_len, h]);
        let raw_counts = mask3.clone().squeeze_dim::<2>(2).sum_dim(1); // [B, 1]
        let has_any = raw_counts.clone().greater_scalar(0.0).float(); // [B, 1]
        let has_any_h = has_any.clone().expand([batch, h]);
        let counts = raw_counts.clamp_min(1.0);
        let counts3 = counts.clone().unsqueeze_dim::<3>(2).expand([batch, 1, h]);

        let masked_emb = emb.clone() * mask3_h.clone();
        let mean =
            (masked_emb.sum_dim(1) / counts3.clone()).squeeze_dim::<2>(1) * has_any_h.clone();

        let diff = (emb.clone()
            - mean
                .clone()
                .unsqueeze_dim::<3>(1)
                .expand([batch, seq_len, h]))
            * mask3_h.clone();
        let var = ((diff.clone() * diff).sum_dim(1) / counts3).squeeze_dim::<2>(1);
        let std_safe = var.add_scalar(1e-6).sqrt() * has_any_h.clone();

        let pad_mask = mask3_h.neg().add_scalar(1.0);
        let max_pool = (emb.clone() - pad_mask.clone().mul_scalar(1e9))
            .max_dim(1)
            .squeeze_dim::<2>(1)
            * has_any_h.clone();
        let min_pool = (emb.clone() + pad_mask.mul_scalar(1e9))
            .min_dim(1)
            .squeeze_dim::<2>(1)
            * has_any_h;

        let inv_sqrt_h = 1.0 / (h as f32).sqrt();
        let valid_k = mask3.clone().expand([batch, seq_len, k]);
        let pad_k = valid_k.clone().neg().add_scalar(1.0);
        let attn_logits =
            self.pma_keys.forward(emb.clone()).mul_scalar(inv_sqrt_h) - pad_k.mul_scalar(1e9);
        let attn_weights = softmax(attn_logits, 1) * valid_k;
        let pma = attn_weights
            .swap_dims(1, 2)
            .matmul(emb)
            .reshape([batch, k * h]);

        let log_n = counts.clone().log() * has_any.clone();
        let inv_sqrt_n = counts.sqrt().recip() * has_any;

        let pooled = Tensor::cat(
            vec![mean, std_safe, min_pool, max_pool, pma, log_n, inv_sqrt_n],
            1,
        );
        self.rho1.forward(silu(self.rho0.forward(pooled)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_transformer_is_permutation_and_bucket_invariant() {
        let cfg = SetTransformerConfig {
            item_dim: 3,
            hidden_dim: 16,
            n_pma_heads: 4,
            embed_dim: 12,
        };
        let device = Device::default();
        let enc = SetTransformerEncoder::new(&cfg, &device);

        let set_a = [1.0_f32, -0.5, 0.2, -0.4, 1.3, 0.8, 0.1, 0.2, -0.9];
        let set_a_perm = [0.1_f32, 0.2, -0.9, 1.0, -0.5, 0.2, -0.4, 1.3, 0.8];
        let set_single = [0.7_f32, -0.3, 1.1];

        let b1 = BucketedSetBatch::pack(&[&set_a, &set_single], 3);
        let b2 = BucketedSetBatch::pack(&[&set_a_perm, &set_single], 3);
        assert_eq!(b1.bucket_len, 16);

        let i1 = Tensor::<1>::from_floats(b1.items.as_slice(), &device).reshape([
            b1.batch,
            b1.bucket_len,
            b1.item_dim,
        ]);
        let m1 = Tensor::<1>::from_floats(b1.mask.as_slice(), &device)
            .reshape([b1.batch, b1.bucket_len]);
        let i2 = Tensor::<1>::from_floats(b2.items.as_slice(), &device).reshape([
            b2.batch,
            b2.bucket_len,
            b2.item_dim,
        ]);
        let m2 = Tensor::<1>::from_floats(b2.mask.as_slice(), &device)
            .reshape([b2.batch, b2.bucket_len]);

        let o1: Vec<f32> = enc.forward(i1, m1).into_data().try_to_vec().unwrap();
        let o2: Vec<f32> = enc.forward(i2, m2).into_data().try_to_vec().unwrap();
        assert!(o1.iter().all(|v| v.is_finite()));
        for (idx, (&v1, &v2)) in o1.iter().zip(o2.iter()).enumerate() {
            assert!(
                (v1 - v2).abs() < 1e-5,
                "permutation invariance violated at {idx}: {v1} vs {v2}"
            );
        }

        // Non-finite values in masked slots and empty sets must stay finite and invariant.
        let b_empty = BucketedSetBatch::pack(&[&set_a, &[]], 3);
        let mut items_corrupt = b_empty.items.clone();
        for slot in 3..b_empty.bucket_len {
            items_corrupt[slot * 3] = f32::NAN;
            items_corrupt[slot * 3 + 1] = 1e30;
        }
        for slot in 0..b_empty.bucket_len {
            let base = (b_empty.bucket_len + slot) * 3;
            items_corrupt[base] = f32::NAN;
            items_corrupt[base + 1] = -1e30;
        }
        let m_e = Tensor::<1>::from_floats(b_empty.mask.as_slice(), &device)
            .reshape([b_empty.batch, b_empty.bucket_len]);
        let o_clean: Vec<f32> = enc
            .forward(
                Tensor::<1>::from_floats(b_empty.items.as_slice(), &device).reshape([
                    b_empty.batch,
                    b_empty.bucket_len,
                    b_empty.item_dim,
                ]),
                m_e.clone(),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let o_corrupt: Vec<f32> = enc
            .forward(
                Tensor::<1>::from_floats(items_corrupt.as_slice(), &device).reshape([
                    b_empty.batch,
                    b_empty.bucket_len,
                    b_empty.item_dim,
                ]),
                m_e,
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            o_clean.iter().all(|v| v.is_finite() && v.abs() < 1e4),
            "empty/masked set produced sentinel-scale output: {o_clean:?}"
        );
        for (idx, (&a, &b)) in o_clean.iter().zip(o_corrupt.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "masked padding leaked into SetTransformer at {idx}: {a} vs {b}"
            );
        }
    }
}
