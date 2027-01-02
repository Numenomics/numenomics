//! Length-bucketed GPU `SetTransformerEncoder` with count-aware pooling
//! (`[mean, std_safe, min, max, 4-head masked softmax PMA, log(N), 1/sqrt(N)]`) and optional
//! token-sequence output (`ConditioningRep`) for cross-attention / plate-aware topologies.

use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{relu, silu, softmax};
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

const fn default_true() -> bool {
    true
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
    /// Enable learned key-only `GOAT` sink lane (`v_sink = 0`) + bounded RMSNorm value
    /// projections so heavy-tailed outliers cannot hijack PMA pooling (`true` default).
    #[serde(default = "default_true")]
    pub use_goat_sink: bool,
    /// Enable elementwise observation-dependent per-key reliability logit
    /// `r_phi(x_i) = -softplus(g_phi(x_i)) <= 0` so unreliable items can be selectively
    /// attenuated beyond the uniform mass shrinkage of a key-only sink (`true` default;
    /// purely elementwise, preserving exact permutation and bucket-padding invariance).
    #[serde(default = "default_true")]
    pub use_reliability_logit: bool,
}

impl Default for SetTransformerConfig {
    fn default() -> Self {
        Self {
            item_dim: 4,
            hidden_dim: 64,
            n_pma_heads: 4,
            embed_dim: 32,
            use_goat_sink: true,
            use_reliability_logit: true,
        }
    }
}

/// Overflow-safe non-positive reliability logit `r(u) = -softplus(u) = -(relu(u) + ln(1 + exp(-|u|)))`.
fn neg_softplus_safe(u: Tensor<3>) -> Tensor<3> {
    let sp = relu(u.clone()) + u.abs().neg().exp().add_scalar(1.0).log();
    sp.neg()
}

/// Permutation-invariant, count-aware GPU Set Encoder (`phi` + symmetric `min`/`max`/`mean`/`std_safe`
/// + `K`-head outlier-gated `GOAT` masked softmax PMA + `[log N, 1/sqrt(N)]` -> `rho` bottleneck).
#[derive(Module, Debug)]
pub struct SetTransformerEncoder {
    phi0: Linear,
    phi1: Linear,
    pma_keys: Linear,
    /// Elementwise per-key reliability gate `g_phi(x_i)` (routed strictly to `ScalarOrHead`).
    reliability_gate: Linear,
    /// Learned per-head key-only sink logit (`v_sink = 0`, routed strictly to `ScalarOrHead`).
    goat_sink_logits: Param<Tensor<1>>,
    /// Learned RMSNorm gain bounding PMA value projections (`ScalarOrHead`).
    v_norm_gain: Param<Tensor<1>>,
    rho0: Linear,
    rho1: Linear,
    hidden_dim: usize,
    n_pma_heads: usize,
    use_goat_sink: bool,
    use_reliability_logit: bool,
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
            reliability_gate: LinearConfig::new(h, k).init(device),
            goat_sink_logits: Param::from_tensor(Tensor::<1>::zeros([k], device)),
            v_norm_gain: Param::from_tensor(Tensor::<1>::ones([h], device)),
            rho0: LinearConfig::new(pooled_dim, h).init(device),
            rho1: LinearConfig::new(h, cfg.embed_dim).init(device),
            hidden_dim: h,
            n_pma_heads: k,
            use_goat_sink: cfg.use_goat_sink,
            use_reliability_logit: cfg.use_reliability_logit,
        }
    }

    /// Encode per-item token representations `[B, L, H]` before pooling (for cross-attention heads).
    pub fn encode_tokens(&self, items: Tensor<3>) -> Tensor<3> {
        let h0 = silu(self.phi0.forward(items));
        self.phi1.forward(h0)
    }

    fn sanitize_inputs(&self, items: Tensor<3>, mask: Tensor<2>) -> (Tensor<3>, Tensor<2>) {
        let [batch, seq_len, item_dim] = items.dims();
        assert!(seq_len >= 1, "SetTransformerEncoder requires seq_len >= 1");
        assert_eq!(
            mask.dims(),
            [batch, seq_len],
            "SetTransformerEncoder mask shape mismatch"
        );
        let mask_finite = mask
            .clone()
            .is_nan()
            .bool_not()
            .bool_and(mask.clone().is_inf().bool_not());
        let mask_pos = mask.greater_scalar(0.0).bool_and(mask_finite);
        let items_finite = items
            .clone()
            .is_nan()
            .bool_not()
            .bool_and(items.clone().is_inf().bool_not());
        let step_finite = items_finite
            .clone()
            .float()
            .min_dim(2)
            .squeeze_dim::<2>(2)
            .greater_scalar(0.5);
        let valid_bool = mask_pos.bool_and(step_finite);
        let valid_items = valid_bool
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, item_dim])
            .bool_and(items_finite);
        let zeros_in = Tensor::<3>::zeros([batch, seq_len, item_dim], &items.device());
        let items_clean = items.mask_where(valid_items.bool_not(), zeros_in);
        (items_clean, valid_bool.float())
    }

    fn pma_weights_and_values(
        &self,
        emb: &Tensor<3>,
        valid_f: &Tensor<2>,
    ) -> (Tensor<3>, Tensor<3>) {
        let [batch, seq_len, h] = emb.dims();
        let k = self.n_pma_heads;
        let inv_sqrt_h = 1.0 / (h as f32).sqrt();

        let valid_k = valid_f
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, k]);
        let pad_k_bool = valid_k.clone().lower_equal_elem(0.5);

        let mut item_logits = self.pma_keys.forward(emb.clone()).mul_scalar(inv_sqrt_h);
        if self.use_reliability_logit {
            let r_phi = neg_softplus_safe(self.reliability_gate.forward(emb.clone()));
            item_logits = item_logits + r_phi;
        }
        let masked_item_logits = item_logits.mask_fill(pad_k_bool, f32::NEG_INFINITY);

        let (attn_weights, v_pma) = if self.use_goat_sink {
            // Key-only sink lane always unmasked with zero value contribution (`v_sink = 0`).
            // Since the sink logit is always finite, softmax never sees an all-`-inf` row.
            let sink_logit = self
                .goat_sink_logits
                .val()
                .unsqueeze_dim::<2>(0)
                .unsqueeze_dim::<3>(0)
                .expand([batch, 1, k]);
            let all_logits = Tensor::cat(vec![masked_item_logits, sink_logit], 1);
            let all_weights = softmax(all_logits, 1);
            let item_weights = all_weights.slice([0..batch, 0..seq_len, 0..k]) * valid_k;

            // Bounded value projection via per-item RMSNorm so heavy-tailed outliers cannot
            // hijack pooled PMA outputs through unbounded ||v_i||.
            let rms = (emb.clone() * emb.clone())
                .mean_dim(2)
                .add_scalar(1e-6)
                .sqrt();
            let gain = self
                .v_norm_gain
                .val()
                .unsqueeze_dim::<2>(0)
                .unsqueeze_dim::<3>(0);
            let v_bounded = (emb.clone() / rms) * gain;
            (item_weights, v_bounded)
        } else {
            // Explicit empty-row handling so softmax never evaluates all `-inf`.
            let empty_k = valid_f
                .clone()
                .sum_dim(1)
                .lower_equal_elem(0.5)
                .unsqueeze_dim::<3>(2)
                .expand([batch, seq_len, k]);
            let safe_logits = masked_item_logits.mask_fill(empty_k, 0.0);
            let item_weights = softmax(safe_logits, 1) * valid_k;
            (item_weights, emb.clone())
        };

        (attn_weights, v_pma)
    }

    /// Inspect PMA item attention weights `[B, L, n_pma_heads]` (sink mass = `1 - sum_l w[b, l, k]`
    /// when `use_goat_sink` is enabled).
    #[must_use]
    pub fn pma_attention_weights(&self, items: Tensor<3>, mask: Tensor<2>) -> Tensor<3> {
        let (items_clean, valid_f) = self.sanitize_inputs(items, mask);
        let emb = self.encode_tokens(items_clean);
        let (weights, _) = self.pma_weights_and_values(&emb, &valid_f);
        weights
    }

    /// Compute strictly the PMA pooled representation `[B, n_pma_heads * hidden_dim]`
    /// (exposing outlier-gated `GOAT` sink + bounded `V` behavior directly for ablations).
    #[must_use]
    pub fn pma_pool(&self, items: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let batch = items.dims()[0];
        let (items_clean, valid_f) = self.sanitize_inputs(items, mask);
        let emb = self.encode_tokens(items_clean);
        let (attn_weights, v_pma) = self.pma_weights_and_values(&emb, &valid_f);
        attn_weights
            .swap_dims(1, 2)
            .matmul(v_pma)
            .reshape([batch, self.n_pma_heads * self.hidden_dim])
    }

    /// Encode a bucketed set batch `(items: [B, L, D_item], mask: [B, L])` -> `[B, embed_dim]`.
    ///
    /// Masked slots (`mask <= 0` or non-finite `mask`) and any item with non-finite coordinates
    /// are zeroed and excluded before linear/nonlinear layers; empty sets (`sum(mask) == 0`)
    /// map cleanly to finite zero pooled statistics.
    pub fn forward(&self, items: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let [batch, seq_len, _] = items.dims();
        let h = self.hidden_dim;
        let k = self.n_pma_heads;

        let (items_clean, valid_f) = self.sanitize_inputs(items, mask);
        let emb = self.encode_tokens(items_clean);

        let mask3 = valid_f.clone().unsqueeze_dim::<3>(2);
        let mask3_h = mask3.expand([batch, seq_len, h]);
        let raw_counts = valid_f.clone().sum_dim(1); // [B, 1]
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

        let pad_bool_h = mask3_h.lower_equal_elem(0.5);
        let empty_row_h = has_any
            .clone()
            .lower_equal_elem(0.5)
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, h]);
        let max_in = emb
            .clone()
            .mask_fill(pad_bool_h.clone(), f32::NEG_INFINITY)
            .mask_fill(empty_row_h.clone(), 0.0);
        let max_pool = max_in.max_dim(1).squeeze_dim::<2>(1) * has_any_h.clone();

        let min_in = emb
            .clone()
            .mask_fill(pad_bool_h, f32::INFINITY)
            .mask_fill(empty_row_h, 0.0);
        let min_pool = min_in.min_dim(1).squeeze_dim::<2>(1) * has_any_h;

        let (attn_weights, v_pma) = self.pma_weights_and_values(&emb, &valid_f);
        let pma = attn_weights
            .swap_dims(1, 2)
            .matmul(v_pma)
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
        let device = Device::default();
        let set_a = [1.0_f32, -0.5, 0.2, -0.4, 1.3, 0.8, 0.1, 0.2, -0.9];
        let set_a_perm = [0.1_f32, 0.2, -0.9, 1.0, -0.5, 0.2, -0.4, 1.3, 0.8];
        let set_single = [0.7_f32, -0.3, 1.1];

        for (use_goat_sink, use_reliability_logit) in [(false, false), (true, false), (true, true)]
        {
            let cfg = SetTransformerConfig {
                item_dim: 3,
                hidden_dim: 16,
                n_pma_heads: 4,
                embed_dim: 12,
                use_goat_sink,
                use_reliability_logit,
            };
            let enc = SetTransformerEncoder::new(&cfg, &device);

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

            let o1: Vec<f32> = enc
                .forward(i1.clone(), m1.clone())
                .into_data()
                .try_to_vec()
                .unwrap();
            let o2: Vec<f32> = enc.forward(i2, m2).into_data().try_to_vec().unwrap();
            assert!(o1.iter().all(|v| v.is_finite()));
            for (idx, (&v1, &v2)) in o1.iter().zip(o2.iter()).enumerate() {
                assert!(
                    (v1 - v2).abs() < 1e-5,
                    "permutation invariance violated (sink={use_goat_sink}, rel={use_reliability_logit}) at {idx}: {v1} vs {v2}"
                );
            }

            // Explicit bucket-padding invariance: N=3 in bucket 16 vs bucket 64
            let mut items64 = vec![0.0_f32; 64 * 3];
            let mut mask64 = vec![0.0_f32; 64];
            items64[..set_a.len()].copy_from_slice(&set_a);
            mask64[..3].fill(1.0);
            let o16_row0 = &o1[..12];
            let o64: Vec<f32> = enc
                .forward(
                    Tensor::<1>::from_floats(items64.as_slice(), &device).reshape([1, 64, 3]),
                    Tensor::<1>::from_floats(mask64.as_slice(), &device).reshape([1, 64]),
                )
                .into_data()
                .try_to_vec()
                .unwrap();
            for (idx, (&v16, &v64)) in o16_row0.iter().zip(o64.iter()).enumerate() {
                assert!(
                    (v16 - v64).abs() < 1e-5,
                    "bucket invariance violated (sink={use_goat_sink}, rel={use_reliability_logit}) at {idx}: {v16} vs {v64}"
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
                    m_e.clone(),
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

            if use_goat_sink {
                // On an empty set, the GOAT sink absorbs 100% of attention mass (item weights == 0)
                let w_e: Vec<f32> = enc
                    .pma_attention_weights(
                        Tensor::<1>::from_floats(b_empty.items.as_slice(), &device).reshape([
                            b_empty.batch,
                            b_empty.bucket_len,
                            b_empty.item_dim,
                        ]),
                        m_e,
                    )
                    .into_data()
                    .try_to_vec()
                    .unwrap();
                let empty_row_offset = b_empty.bucket_len * cfg.n_pma_heads;
                let empty_sum: f32 = w_e[empty_row_offset..].iter().sum();
                assert!(
                    empty_sum.abs() < 1e-6,
                    "GOAT sink must absorb 100% mass on empty set, got item weight sum {empty_sum}"
                );
            }
        }
    }

    #[test]
    fn goat_sink_bounds_outlier_pma_and_reliability_breaks_ratio_invariance() {
        let device = Device::default();
        let cfg = SetTransformerConfig {
            item_dim: 3,
            hidden_dim: 16,
            n_pma_heads: 4,
            embed_dim: 12,
            use_goat_sink: true,
            use_reliability_logit: true,
        };
        let enc = SetTransformerEncoder::new(&cfg, &device);
        let mut enc_sink_only = enc.clone();
        enc_sink_only.use_reliability_logit = false;

        // Clean items + extreme heavy-tailed Student-t(2)-like outlier (1e6)
        let set_outlier = [
            0.5_f32, -0.2, 0.3, // clean 0
            -0.3, 0.6, -0.1, // clean 1
            1.0e6, -1.0e6, 5.0e5, // extreme outlier 2
        ];
        let b = BucketedSetBatch::pack(&[&set_outlier], 3);
        let items = Tensor::<1>::from_floats(b.items.as_slice(), &device).reshape([
            b.batch,
            b.bucket_len,
            b.item_dim,
        ]);
        let mask =
            Tensor::<1>::from_floats(b.mask.as_slice(), &device).reshape([b.batch, b.bucket_len]);

        // Bounded RMSNorm V + GOAT sink keeps PMA output strictly bounded even with 1e6 outlier
        let pma_out: Vec<f32> = enc
            .pma_pool(items.clone(), mask.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            pma_out.iter().all(|v| v.is_finite() && v.abs() < 10.0),
            "GOAT bounded-V PMA exploded on 1e6 outlier: max={}",
            pma_out.iter().map(|v| v.abs()).fold(0.0_f32, f32::max)
        );

        // Verify per-key reliability logit selectively alters item weight ratios relative to a
        // key-only sink (which scales all items uniformly without changing relative item weights).
        let set_mod = [
            0.5_f32, -0.2, 0.3, // clean 0
            -0.3, 0.6, -0.1, // clean 1
            2.5, -2.0, 1.5, // moderate shift 2
        ];
        let bm = BucketedSetBatch::pack(&[&set_mod], 3);
        let im = Tensor::<1>::from_floats(bm.items.as_slice(), &device).reshape([
            bm.batch,
            bm.bucket_len,
            bm.item_dim,
        ]);
        let mm = Tensor::<1>::from_floats(bm.mask.as_slice(), &device)
            .reshape([bm.batch, bm.bucket_len]);
        let w_rel: Vec<f32> = enc
            .pma_attention_weights(im.clone(), mm.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        let w_sink: Vec<f32> = enc_sink_only
            .pma_attention_weights(im, mm)
            .into_data()
            .try_to_vec()
            .unwrap();
        let mut max_ratio_diff = 0.0_f32;
        for h in 0..cfg.n_pma_heads {
            let r_rel = w_rel[h] / (w_rel[2 * cfg.n_pma_heads + h] + 1e-8);
            let r_sink = w_sink[h] / (w_sink[2 * cfg.n_pma_heads + h] + 1e-8);
            max_ratio_diff = max_ratio_diff.max((r_rel - r_sink).abs());
        }
        assert!(
            max_ratio_diff > 1e-4,
            "per-key reliability logit must alter relative item attention ratios vs sink-only (diff={max_ratio_diff})"
        );
    }
}
