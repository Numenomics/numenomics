//! Length-bucketed GPU `SetTransformerEncoder` with count-aware pooling
//! (`[mean, std_safe, min, max, 4-head masked softmax PMA, log(N), 1/sqrt(N)]`) and optional
//! token-sequence output (`ConditioningRep`) for cross-attention / plate-aware topologies.

use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{relu, sigmoid, silu, softmax};
pub use numenomics_sbi::prism::graph_ir_structured::{
    CpuFullSabSnapshot, CpuSetLinear, CpuSetTransformerSnapshot,
};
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

const fn default_sab_heads() -> usize {
    4
}

const fn default_ffn_mult() -> usize {
    4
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
    /// Number of Full Self-Attention Blocks (`Full-SAB` with Pre-RMSNorm, QK-RMSNorm,
    /// SwiGLU FFN, and gated residuals) applied before pooling (`0` default for lightweight
    /// DeepSets+PMA; set `2` via [`Self::frontier_full_sab`] for hierarchical/relational sets
    /// with `L <= 512`).
    #[serde(default)]
    pub n_sab_layers: usize,
    /// Number of attention heads per `Full-SAB` block (`hidden_dim % n_sab_heads == 0`, default `4`).
    #[serde(default = "default_sab_heads")]
    pub n_sab_heads: usize,
    /// SwiGLU FFN expansion multiplier per `Full-SAB` block (default `4`).
    #[serde(default = "default_ffn_mult")]
    pub sab_ffn_mult: usize,
}

impl SetTransformerConfig {
    /// Frontier 2-layer Full-SAB preset (`d_model=64`, 4-head QK-RMSNorm attention, SwiGLU 4x,
    /// gated residuals, 8-head GOAT PMA + symmetric stats, `embed_dim=48`) validated on
    /// variable-`N` hierarchical sets (`L <= 512`).
    #[must_use]
    pub const fn frontier_full_sab(item_dim: usize) -> Self {
        Self {
            item_dim,
            hidden_dim: 64,
            n_pma_heads: 8,
            embed_dim: 48,
            use_goat_sink: true,
            use_reliability_logit: true,
            n_sab_layers: 2,
            n_sab_heads: 4,
            sab_ffn_mult: 4,
        }
    }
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
            n_sab_layers: 0,
            n_sab_heads: 4,
            sab_ffn_mult: 4,
        }
    }
}

/// Overflow-safe non-positive reliability logit `r(u) = -softplus(u) = -(relu(u) + ln(1 + exp(-|u|)))`.
fn neg_softplus_safe(u: Tensor<3>) -> Tensor<3> {
    let sp = relu(u.clone()) + u.abs().neg().exp().add_scalar(1.0).log();
    sp.neg()
}

/// 3D RMSNorm along the trailing feature axis `[B, L, H]`.
fn rms_norm_3d(x: Tensor<3>, gain: Tensor<1>) -> Tensor<3> {
    let rms = (x.clone() * x.clone())
        .mean_dim(2)
        .add_scalar(1e-6_f32)
        .sqrt();
    let g = gain.unsqueeze_dim::<2>(0).unsqueeze_dim::<3>(0);
    (x / rms) * g
}

/// 4D QK-RMSNorm along the per-head axis `[B, n_heads, L, d_head]`.
fn rms_norm_4d(x: Tensor<4>, gain: Tensor<1>) -> Tensor<4> {
    let rms = (x.clone() * x.clone())
        .mean_dim(3)
        .add_scalar(1e-6_f32)
        .sqrt();
    let g = gain
        .unsqueeze_dim::<2>(0)
        .unsqueeze_dim::<3>(0)
        .unsqueeze_dim::<4>(0);
    (x / rms) * g
}

/// Permutation-equivariant Full Self-Attention Block (`Full-SAB`) with Pre-RMSNorm, QK-RMSNorm,
/// exact `-inf` padding-key masking, gated residuals, and SwiGLU FFN.
#[derive(Module, Debug)]
struct FullSabBlock {
    attn_norm_gain: Param<Tensor<1>>,
    q_norm_gain: Param<Tensor<1>>,
    k_norm_gain: Param<Tensor<1>>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    attn_gate: Param<Tensor<1>>,
    ffn_norm_gain: Param<Tensor<1>>,
    ffn_w_glu: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
    ffn_res_gate: Param<Tensor<1>>,
    hidden_dim: usize,
    n_heads: usize,
    d_head: usize,
}

impl FullSabBlock {
    fn new(hidden_dim: usize, n_heads: usize, ffn_mult: usize, device: &Device) -> Self {
        assert!(
            n_heads >= 1 && hidden_dim >= n_heads && hidden_dim.is_multiple_of(n_heads),
            "FullSabBlock requires hidden_dim ({hidden_dim}) divisible by n_heads ({n_heads}) >= 1"
        );
        assert!(ffn_mult >= 1, "FullSabBlock requires ffn_mult >= 1");
        let d_head = hidden_dim / n_heads;
        let ffn_dim = hidden_dim * ffn_mult;
        Self {
            attn_norm_gain: Param::from_tensor(Tensor::<1>::ones([hidden_dim], device)),
            q_norm_gain: Param::from_tensor(Tensor::<1>::ones([d_head], device)),
            k_norm_gain: Param::from_tensor(Tensor::<1>::ones([d_head], device)),
            q_proj: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            k_proj: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            v_proj: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            out_proj: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            attn_gate: Param::from_tensor(Tensor::<1>::zeros([hidden_dim], device)),
            ffn_norm_gain: Param::from_tensor(Tensor::<1>::ones([hidden_dim], device)),
            ffn_w_glu: LinearConfig::new(hidden_dim, ffn_dim).init(device),
            ffn_up: LinearConfig::new(hidden_dim, ffn_dim).init(device),
            ffn_down: LinearConfig::new(ffn_dim, hidden_dim).init(device),
            ffn_res_gate: Param::from_tensor(Tensor::<1>::zeros([hidden_dim], device)),
            hidden_dim,
            n_heads,
            d_head,
        }
    }

    /// Masked permutation-equivariant self-attention + SwiGLU block (`[B, L, H]` -> `[B, L, H]`).
    ///
    /// Padded keys receive `-inf` attention logits (zero post-softmax weight) and padded token
    /// outputs are zeroed after every residual update for exact bucket-padding invariance.
    fn forward(&self, x: Tensor<3>, valid_f: &Tensor<2>) -> Tensor<3> {
        let [batch, seq_len, h] = x.dims();
        assert_eq!(
            h, self.hidden_dim,
            "FullSabBlock hidden_dim mismatch: got {h}, expected {}",
            self.hidden_dim
        );
        let nh = self.n_heads;
        let dh = self.d_head;

        let valid_h = valid_f
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, h]);
        let pad_h = valid_h.lower_equal_elem(0.5_f32);

        // 1. Pre-RMSNorm + Multi-Head Self-Attention with QK-RMSNorm + Gated Residual
        let h_attn = rms_norm_3d(x.clone(), self.attn_norm_gain.val());
        let q = self
            .q_proj
            .forward(h_attn.clone())
            .reshape([batch, seq_len, nh, dh])
            .swap_dims(1, 2); // [B, nh, L, dh]
        let k = self
            .k_proj
            .forward(h_attn.clone())
            .reshape([batch, seq_len, nh, dh])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(h_attn)
            .reshape([batch, seq_len, nh, dh])
            .swap_dims(1, 2);

        let q = rms_norm_4d(q, self.q_norm_gain.val());
        let k = rms_norm_4d(k, self.k_norm_gain.val());

        let scale = 1.0_f32 / (dh as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale); // [B, nh, L, L]

        let valid_keys = valid_f
            .clone()
            .unsqueeze_dim::<3>(1)
            .unsqueeze_dim::<4>(1)
            .expand([batch, nh, seq_len, seq_len]);
        let pad_keys = valid_keys.clone().lower_equal_elem(0.5_f32);
        let empty_row = valid_f
            .clone()
            .sum_dim(1)
            .lower_equal_elem(0.5_f32)
            .unsqueeze_dim::<3>(2)
            .unsqueeze_dim::<4>(3)
            .expand([batch, nh, seq_len, seq_len]);

        let safe_scores = scores
            .mask_fill(pad_keys, f32::NEG_INFINITY)
            .mask_fill(empty_row, 0.0_f32);
        let attn = softmax(safe_scores, 3) * valid_keys;
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([batch, seq_len, h]);
        let attn_out = self.out_proj.forward(ctx);
        let a_gate = sigmoid(self.attn_gate.val())
            .unsqueeze_dim::<2>(0)
            .unsqueeze_dim::<3>(0);
        let x = (x + attn_out * a_gate).mask_fill(pad_h.clone(), 0.0_f32);

        // 2. Pre-RMSNorm + SwiGLU FFN + Gated Residual
        let h_ffn = rms_norm_3d(x.clone(), self.ffn_norm_gain.val());
        let swiglu = silu(self.ffn_w_glu.forward(h_ffn.clone())) * self.ffn_up.forward(h_ffn);
        let ffn_out = self.ffn_down.forward(swiglu);
        let f_gate = sigmoid(self.ffn_res_gate.val())
            .unsqueeze_dim::<2>(0)
            .unsqueeze_dim::<3>(0);
        (x + ffn_out * f_gate).mask_fill(pad_h, 0.0_f32)
    }
}

/// Permutation-invariant, count-aware GPU Set Encoder (`phi` + optional `Full-SAB` stack +
/// symmetric `min`/`max`/`mean`/`std_safe` + `K`-head outlier-gated `GOAT` masked softmax PMA
/// + `[log N, 1/sqrt(N)]` -> `rho` bottleneck).
#[derive(Module, Debug)]
pub struct SetTransformerEncoder {
    phi0: Linear,
    phi1: Linear,
    sab_blocks: Vec<FullSabBlock>,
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
        let sab_blocks = (0..cfg.n_sab_layers)
            .map(|_| FullSabBlock::new(h, cfg.n_sab_heads, cfg.sab_ffn_mult, device))
            .collect();
        Self {
            phi0: LinearConfig::new(cfg.item_dim, h).init(device),
            phi1: LinearConfig::new(h, h).init(device),
            sab_blocks,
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

    /// Encode per-item token representations `[B, L, H]` before pooling (for cross-attention heads),
    /// assuming all `L` tokens are valid. Use [`Self::encode_tokens_masked`] for padded batches.
    pub fn encode_tokens(&self, items: Tensor<3>) -> Tensor<3> {
        let [batch, seq_len, _] = items.dims();
        let dev = items.device();
        let h0 = silu(self.phi0.forward(items));
        let mut emb = self.phi1.forward(h0);
        if !self.sab_blocks.is_empty() {
            let valid_all = Tensor::<2>::ones([batch, seq_len], &dev);
            for sab in &self.sab_blocks {
                emb = sab.forward(emb, &valid_all);
            }
        }
        emb
    }

    /// Encode masked per-item token representations `[B, L, H]` with exact padding-key isolation.
    #[must_use]
    pub fn encode_tokens_masked(&self, items: Tensor<3>, mask: Tensor<2>) -> Tensor<3> {
        let (items_clean, valid_f) = self.sanitize_inputs(items, mask);
        self.encode_tokens_clean(items_clean, &valid_f)
    }

    fn encode_tokens_clean(&self, items_clean: Tensor<3>, valid_f: &Tensor<2>) -> Tensor<3> {
        let [batch, seq_len, _] = items_clean.dims();
        let h = self.hidden_dim;
        let h0 = silu(self.phi0.forward(items_clean));
        let mut emb = self.phi1.forward(h0);
        if !self.sab_blocks.is_empty() {
            let pad_h = valid_f
                .clone()
                .unsqueeze_dim::<3>(2)
                .expand([batch, seq_len, h])
                .lower_equal_elem(0.5_f32);
            emb = emb.mask_fill(pad_h, 0.0_f32);
            for sab in &self.sab_blocks {
                emb = sab.forward(emb, valid_f);
            }
        }
        emb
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
        let emb = self.encode_tokens_clean(items_clean, &valid_f);
        let (weights, _) = self.pma_weights_and_values(&emb, &valid_f);
        weights
    }

    /// Compute strictly the PMA pooled representation `[B, n_pma_heads * hidden_dim]`
    /// (exposing outlier-gated `GOAT` sink + bounded `V` behavior directly for ablations).
    #[must_use]
    pub fn pma_pool(&self, items: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let batch = items.dims()[0];
        let (items_clean, valid_f) = self.sanitize_inputs(items, mask);
        let emb = self.encode_tokens_clean(items_clean, &valid_f);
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
        let emb = self.encode_tokens_clean(items_clean, &valid_f);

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

    /// Extract exact Burn autodiff gradient of `rho1.bias` for end-to-end encoder VJP parity.
    #[must_use]
    pub fn rho1_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let g = self.rho1.bias.as_ref()?.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Extract exact Burn autodiff gradient of early input projection `phi0.bias` so end-to-end
    /// VJP parity exercises gradients through `Full-SAB`, `GOAT` PMA, and `rho` layers.
    #[must_use]
    pub fn phi0_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let g = self.phi0.bias.as_ref()?.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Export backend-free CPU `f64` snapshot for portable `.numsbi/v1` deployment & parity checks.
    #[must_use]
    pub fn export_cpu_snapshot(&self) -> CpuSetTransformerSnapshot {
        let extract_lin = |l: &Linear| -> CpuSetLinear {
            let [in_dim, out_dim] = l.weight.dims();
            let w: Vec<f32> = l.weight.val().into_data().try_to_vec().unwrap();
            let b: Vec<f32> = match &l.bias {
                Some(b) => b.val().into_data().try_to_vec().unwrap(),
                None => vec![0.0_f32; out_dim],
            };
            CpuSetLinear {
                in_dim,
                out_dim,
                weight: w.into_iter().map(f64::from).collect(),
                bias: b.into_iter().map(f64::from).collect(),
            }
        };
        let extract_vec = |p: &Param<Tensor<1>>| -> Vec<f64> {
            p.val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect()
        };
        let sab_blocks = self
            .sab_blocks
            .iter()
            .map(|b| CpuFullSabSnapshot {
                attn_norm_gain: extract_vec(&b.attn_norm_gain),
                q_norm_gain: extract_vec(&b.q_norm_gain),
                k_norm_gain: extract_vec(&b.k_norm_gain),
                q_proj: extract_lin(&b.q_proj),
                k_proj: extract_lin(&b.k_proj),
                v_proj: extract_lin(&b.v_proj),
                out_proj: extract_lin(&b.out_proj),
                attn_gate: extract_vec(&b.attn_gate),
                ffn_norm_gain: extract_vec(&b.ffn_norm_gain),
                ffn_w_glu: extract_lin(&b.ffn_w_glu),
                ffn_up: extract_lin(&b.ffn_up),
                ffn_down: extract_lin(&b.ffn_down),
                ffn_res_gate: extract_vec(&b.ffn_res_gate),
                hidden_dim: b.hidden_dim,
                n_heads: b.n_heads,
                d_head: b.d_head,
            })
            .collect();
        CpuSetTransformerSnapshot {
            item_dim: self.phi0.weight.dims()[0],
            embed_dim: self.rho1.weight.dims()[1],
            hidden_dim: self.hidden_dim,
            n_pma_heads: self.n_pma_heads,
            use_goat_sink: self.use_goat_sink,
            use_reliability_logit: self.use_reliability_logit,
            phi0: extract_lin(&self.phi0),
            phi1: extract_lin(&self.phi1),
            sab_blocks,
            pma_keys: extract_lin(&self.pma_keys),
            reliability_gate: extract_lin(&self.reliability_gate),
            goat_sink_logits: extract_vec(&self.goat_sink_logits),
            v_norm_gain: extract_vec(&self.v_norm_gain),
            rho0: extract_lin(&self.rho0),
            rho1: extract_lin(&self.rho1),
        }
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
                ..SetTransformerConfig::default()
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
            ..SetTransformerConfig::default()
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

    #[test]
    fn frontier_full_sab_is_permutation_bucket_nan_invariant_and_couples_items() {
        let dev = Device::default().autodiff();
        let cfg = SetTransformerConfig::frontier_full_sab(3);
        assert_eq!(cfg.n_sab_layers, 2);
        assert_eq!(cfg.n_sab_heads, 4);
        assert_eq!(cfg.n_pma_heads, 8);
        assert_eq!(cfg.embed_dim, 48);
        let enc = SetTransformerEncoder::new(&cfg, &dev);

        // Verify SAB 1D norms & residual gates route to ScalarOrHead and 2D dense
        // projections (including SwiGLU `ffn_w_glu`) route to Matrix2dHidden.
        for name in [
            "sab_blocks.0.attn_norm_gain",
            "sab_blocks.0.q_norm_gain",
            "sab_blocks.0.k_norm_gain",
            "sab_blocks.0.attn_gate",
            "sab_blocks.0.ffn_norm_gain",
            "sab_blocks.0.ffn_res_gate",
        ] {
            assert_eq!(
                crate::optimizers::classify_param_group(name, 1),
                crate::optimizers::ParamGroupKind::ScalarOrHead
            );
        }
        for name in [
            "sab_blocks.0.q_proj.weight",
            "sab_blocks.0.k_proj.weight",
            "sab_blocks.0.v_proj.weight",
            "sab_blocks.0.out_proj.weight",
            "sab_blocks.0.ffn_w_glu.weight",
            "sab_blocks.0.ffn_up.weight",
            "sab_blocks.0.ffn_down.weight",
        ] {
            assert_eq!(
                crate::optimizers::classify_param_group(name, 2),
                crate::optimizers::ParamGroupKind::Matrix2dHidden
            );
        }

        let set_a = [
            1.0_f32, -0.5, 0.2, -0.4, 1.3, 0.8, 0.1, 0.2, -0.9, 0.6, -0.7, 0.4,
        ];
        let set_a_perm = [
            0.6_f32, -0.7, 0.4, 0.1, 0.2, -0.9, 1.0, -0.5, 0.2, -0.4, 1.3, 0.8,
        ];
        let b1 = BucketedSetBatch::pack(&[&set_a], 3);
        let b2 = BucketedSetBatch::pack(&[&set_a_perm], 3);

        let i1 = Tensor::<1>::from_floats(b1.items.as_slice(), &dev)
            .reshape([1, b1.bucket_len, 3])
            .require_grad();
        let m1 = Tensor::<1>::from_floats(b1.mask.as_slice(), &dev).reshape([1, b1.bucket_len]);
        let i2 = Tensor::<1>::from_floats(b2.items.as_slice(), &dev).reshape([1, b2.bucket_len, 3]);
        let m2 = Tensor::<1>::from_floats(b2.mask.as_slice(), &dev).reshape([1, b2.bucket_len]);

        let out1 = enc.forward(i1.clone(), m1.clone());
        let out2 = enc.forward(i2, m2);
        let v1: Vec<f32> = out1.clone().into_data().try_to_vec().unwrap();
        let v2: Vec<f32> = out2.into_data().try_to_vec().unwrap();
        for (a, b) in v1.iter().zip(v2.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Full-SAB permutation invariance violated: {a} vs {b}"
            );
        }

        // Autodiff backward through Full-SAB + QK-RMSNorm + SwiGLU must stay finite on both
        // padded rows and an all-empty row.
        let b_with_empty = BucketedSetBatch::pack(&[&set_a, &[]], 3);
        let i_ad = Tensor::<1>::from_floats(b_with_empty.items.as_slice(), &dev)
            .reshape([2, b_with_empty.bucket_len, 3])
            .require_grad();
        let m_ad = Tensor::<1>::from_floats(b_with_empty.mask.as_slice(), &dev)
            .reshape([2, b_with_empty.bucket_len]);
        let out_ad = enc.forward(i_ad.clone(), m_ad);
        let grads = out_ad.sum().backward();
        let gi: Vec<f32> = i_ad.grad(&grads).unwrap().into_data().try_to_vec().unwrap();
        assert!(gi.iter().all(|g| g.is_finite()));
        // Valid item gradients must be non-zero, while padded/empty slots must have zero gradient
        assert!(gi[..12].iter().any(|g| g.abs() > 1e-8));
        assert!(gi[12..].iter().all(|g| g.abs() < 1e-7));

        // Bucket-padding invariance (L = 16 vs L = 32 with NaN/Inf in padded slots) + empty set
        let dev_plain = Device::default();
        let enc_plain = SetTransformerEncoder::new(&cfg, &dev_plain);
        let i1_p = Tensor::<1>::from_floats(b1.items.as_slice(), &dev_plain).reshape([1, 16, 3]);
        let m1_p = Tensor::<1>::from_floats(b1.mask.as_slice(), &dev_plain).reshape([1, 16]);
        let v16: Vec<f32> = enc_plain
            .forward(i1_p.clone(), m1_p.clone())
            .into_data()
            .try_to_vec()
            .unwrap();

        let mut items32 = vec![f32::NAN; 32 * 3];
        items32[..set_a.len()].copy_from_slice(&set_a);
        items32[20 * 3] = f32::INFINITY;
        let mut mask32 = vec![0.0_f32; 32];
        mask32[..4].fill(1.0);
        let i32 = Tensor::<1>::from_floats(items32.as_slice(), &dev_plain).reshape([1, 32, 3]);
        let m32 = Tensor::<1>::from_floats(mask32.as_slice(), &dev_plain).reshape([1, 32]);
        let v32: Vec<f32> = enc_plain
            .forward(i32, m32)
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in v16.iter().zip(v32.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Full-SAB bucket/NaN-padding invariance violated: {a} vs {b}"
            );
        }

        // Empty-set row must produce finite output
        let empty_out: Vec<f32> = enc_plain
            .forward(
                Tensor::<3>::zeros([1, 16, 3], &dev_plain),
                Tensor::<2>::zeros([1, 16], &dev_plain),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(empty_out.iter().all(|v| v.is_finite()));

        // Cross-item interaction: perturbing item 1 MUST change item 0's token representation
        let mut set_b = set_a;
        set_b[3] += 3.0;
        let bb = BucketedSetBatch::pack(&[&set_b], 3);
        let ib = Tensor::<1>::from_floats(bb.items.as_slice(), &dev_plain).reshape([1, 16, 3]);
        let mb = Tensor::<1>::from_floats(bb.mask.as_slice(), &dev_plain).reshape([1, 16]);
        let tok_a: Vec<f32> = enc_plain
            .encode_tokens_masked(i1_p, m1_p)
            .into_data()
            .try_to_vec()
            .unwrap();
        let tok_b: Vec<f32> = enc_plain
            .encode_tokens_masked(ib, mb)
            .into_data()
            .try_to_vec()
            .unwrap();
        let diff_item0: f32 = (0..cfg.hidden_dim)
            .map(|d| (tok_a[d] - tok_b[d]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_item0 > 1e-4,
            "Full-SAB must couple item 0 to item 1, got max diff={diff_item0}"
        );
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn frontier_full_sab_runs_on_wgpu() {
        let dev = Device::default();
        let cfg = SetTransformerConfig::frontier_full_sab(3);
        let enc = SetTransformerEncoder::new(&cfg, &dev);
        let set_a = [1.0_f32, -0.5, 0.2, -0.4, 1.3, 0.8, 0.1, 0.2, -0.9];
        let b = BucketedSetBatch::pack(&[&set_a], 3);
        let items =
            Tensor::<1>::from_floats(b.items.as_slice(), &dev).reshape([1, b.bucket_len, 3]);
        let mask = Tensor::<1>::from_floats(b.mask.as_slice(), &dev).reshape([1, b.bucket_len]);
        let out: Vec<f32> = enc.forward(items, mask).into_data().try_to_vec().unwrap();
        assert_eq!(out.len(), 48);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn set_transformer_cpu_snapshot_matches_burn_for_frontier_full_sab() {
        let dev = Device::default();
        let cfg = SetTransformerConfig::frontier_full_sab(3);
        let enc = SetTransformerEncoder::new(&cfg, &dev);
        let snap = enc.export_cpu_snapshot();

        let items_f64 = vec![
            vec![1.0_f64, -0.5, 0.2],
            vec![-0.4, 1.3, 0.8],
            vec![0.1, 0.2, -0.9],
            vec![-1.2, 0.7, 0.4],
        ];
        let items_f32: Vec<Vec<f32>> = items_f64
            .iter()
            .map(|r| r.iter().map(|&v| v as f32).collect())
            .collect();
        let flat: Vec<f32> = items_f32.iter().flatten().copied().collect();
        let b = BucketedSetBatch::pack(&[&flat], 3);
        let burn_out: Vec<f32> = enc
            .forward(
                Tensor::<1>::from_floats(b.items.as_slice(), &dev).reshape([1, b.bucket_len, 3]),
                Tensor::<1>::from_floats(b.mask.as_slice(), &dev).reshape([1, b.bucket_len]),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let cpu64_out = snap.forward_f64(&items_f64);
        let cpu32_out = snap.forward_cpu_f32(&items_f32);
        assert_eq!(burn_out.len(), 48);
        // Burn 0.22.1 CUDA silently promotes matmul to TF32 (~5e-4 drift, burn#6140);
        // exact IEEE f32 backends (`ndarray`/`wgpu`) hold < 1e-4.
        let tol_f64 = if cfg!(feature = "cuda") { 2e-3 } else { 1e-4 };
        let tol_f32 = if cfg!(feature = "cuda") {
            2e-3_f32
        } else {
            1e-4_f32
        };
        for i in 0..48 {
            assert!(
                (f64::from(burn_out[i]) - cpu64_out[i]).abs() < tol_f64,
                "Full-SAB Burn vs CPU f64 mismatch at {i}: {} vs {}",
                burn_out[i],
                cpu64_out[i]
            );
            assert!(
                (burn_out[i] - cpu32_out[i]).abs() < tol_f32,
                "Full-SAB Burn vs CPU f32 mismatch at {i}: {} vs {}",
                burn_out[i],
                cpu32_out[i]
            );
        }

        // Empty set parity
        let burn_empty: Vec<f32> = enc
            .forward(
                Tensor::<3>::zeros([1, 16, 3], &dev),
                Tensor::<2>::zeros([1, 16], &dev),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let cpu_empty = snap.forward_f64(&[]);
        for i in 0..48 {
            assert!(
                (f64::from(burn_empty[i]) - cpu_empty[i]).abs() < 1e-5,
                "Empty set Burn vs CPU mismatch at {i}"
            );
        }
    }
}
