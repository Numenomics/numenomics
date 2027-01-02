//! Patch-Causal Autoregressive Normalizing-Flow Transformer (`TarFlow` / `STARFlow`,
//! `ArtifactCapability::NormalizedPosterior`).
//!
//! Operates on `K = dim / patch_dim` non-overlapping parameter patches across `n_blocks`
//! alternating-direction (forward / reverse) causal Transformer flow blocks with:
//! - Pre-RMSNorm + AdaLN-Zero observation conditioning,
//! - Per-head QK-RMSNorm + strict boolean `mask_fill(-inf)` causal self-attention,
//! - SwiGLU feed-forward residual blocks,
//! - Zero-initialized affine patch heads with smooth `abs`-free `shifted_softplus(arcsinh(s))`
//!   scales (`f(0) = 1`, `f'(0) = 1 - exp(-1) ~= 0.632`), giving exact identity at initialization,
//! - 1-pass parallel exact `log_prob` and exact O(K) KV-cached incremental CPU `f64` inversion.
//!
//! 100% portable Burn tensor ops across `ndarray`, `wgpu`, and `cuda` (zero cuSOLVER or
//! backend-specific kernels).

use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use numenomics_core::rng::Substream;
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::artifact_v1::{CouplingVisitSpec, NamedTensorBlob};
use serde::{Deserialize, Serialize};

use crate::batched_ensemble::shifted_softplus_arcsinh_burn;

/// Choose a portable default patch size for `dim` (`>= 128 -> 16 or 8`, ensuring `K = dim / P >= 4`),
/// returning `None` if no clean divisor exists.
#[must_use]
pub const fn default_tarflow_patch_dim(dim: usize) -> Option<usize> {
    if dim < 4 {
        return None;
    }
    if dim >= 384 && dim.is_multiple_of(16) && dim / 16 >= 4 {
        return Some(16);
    }
    if dim.is_multiple_of(8) && dim / 8 >= 4 {
        return Some(8);
    }
    if dim.is_multiple_of(5) && dim / 5 >= 4 {
        return Some(5);
    }
    if dim.is_multiple_of(4) && dim / 4 >= 4 {
        return Some(4);
    }
    if dim.is_multiple_of(2) && dim / 2 >= 4 {
        return Some(2);
    }
    if dim <= 64 {
        return Some(1);
    }
    None
}

/// Configuration for [`TarFlowCausalTransformer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TarFlowConfig {
    /// Total parameter dimensionality `D`.
    pub dim: usize,
    /// Raw/scaled conditioning observation dimensionality `C`.
    pub cond_dim: usize,
    /// Patch size `P` dividing `dim` (`n_tokens = dim / P >= 2`).
    pub patch_dim: usize,
    /// Transformer hidden dimension (`d_model % n_heads == 0`).
    pub d_model: usize,
    /// Number of attention heads (`>= 1`).
    pub n_heads: usize,
    /// Number of alternating-direction causal flow blocks (`>= 2`).
    pub n_blocks: usize,
    /// Number of Pre-RMSNorm causal Transformer layers per block (`>= 1`).
    pub n_layers: usize,
}

impl TarFlowConfig {
    /// Recommended high-D preset validated on `hier_128d`, `darcy_256d`, and `spatial_field_512d`.
    #[must_use]
    pub fn high_dim_preset(dim: usize, cond_dim: usize) -> Self {
        let patch_dim = default_tarflow_patch_dim(dim).unwrap_or(1);
        let d_model = if dim > 256 { 160 } else { 128 };
        Self {
            dim,
            cond_dim,
            patch_dim,
            d_model,
            n_heads: 4,
            n_blocks: 4,
            n_layers: 2,
        }
    }
}

fn rms_norm_3d(x: Tensor<3>, gain: Tensor<1>, eps: f32) -> Tensor<3> {
    let [b, k, d] = x.dims();
    let ms = x.clone().powf_scalar(2.0).mean_dim(2);
    let inv = (ms + eps).sqrt().recip();
    x * inv * gain.reshape([1, 1, d]).expand([b, k, d])
}

fn rms_norm_4d(x: Tensor<4>, gain: Tensor<1>, eps: f32) -> Tensor<4> {
    let [b, h, k, dh] = x.dims();
    let ms = x.clone().powf_scalar(2.0).mean_dim(3);
    let inv = (ms + eps).sqrt().recip();
    x * inv * gain.reshape([1, 1, 1, dh]).expand([b, h, k, dh])
}

/// One Pre-RMSNorm + AdaLN-Zero + QK-RMSNorm Causal Transformer layer.
#[derive(Module, Debug)]
struct TarFlowAttnLayer {
    norm1_gain: Param<Tensor<1>>,
    q_norm_gain: Param<Tensor<1>>,
    k_norm_gain: Param<Tensor<1>>,
    qkv: Linear,
    out_proj: Linear,
    norm2_gain: Param<Tensor<1>>,
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
    cond_mod: Linear,
    d_model: usize,
    n_heads: usize,
    d_head: usize,
}

impl TarFlowAttnLayer {
    fn new(d_model: usize, n_heads: usize, eff_cond: usize, device: &Device) -> Self {
        let d_head = d_model / n_heads;
        let ffn_h = d_model * 2;
        Self {
            norm1_gain: Param::from_tensor(Tensor::ones([d_model], device)),
            q_norm_gain: Param::from_tensor(Tensor::ones([d_head], device)),
            k_norm_gain: Param::from_tensor(Tensor::ones([d_head], device)),
            qkv: LinearConfig::new(d_model, 3 * d_model)
                .with_bias(false)
                .init(device),
            out_proj: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            norm2_gain: Param::from_tensor(Tensor::ones([d_model], device)),
            w_gate: LinearConfig::new(d_model, ffn_h)
                .with_bias(false)
                .init(device),
            w_up: LinearConfig::new(d_model, ffn_h)
                .with_bias(false)
                .init(device),
            w_down: LinearConfig::new(ffn_h, d_model)
                .with_bias(false)
                .init(device),
            cond_mod: LinearConfig::new(eff_cond, 2 * d_model)
                .with_initializer(Initializer::Zeros)
                .init(device),
            d_model,
            n_heads,
            d_head,
        }
    }

    fn forward(&self, x: Tensor<3>, cond: Tensor<2>, causal_mask: Tensor<4, Bool>) -> Tensor<3> {
        let [b, k, d] = x.dims();
        let mod_raw = self.cond_mod.forward(cond); // [B, 2*d]
        let shift = mod_raw
            .clone()
            .slice([0..b, 0..d])
            .reshape([b, 1, d])
            .expand([b, k, d]);
        let scale = mod_raw
            .slice([0..b, d..(2 * d)])
            .reshape([b, 1, d])
            .expand([b, k, d]);

        let h = rms_norm_3d(x.clone(), self.norm1_gain.val(), 1e-6) * (scale + 1.0) + shift;
        let qkv = self.qkv.forward(h); // [B, K, 3*d]
        let q = rms_norm_4d(
            qkv.clone()
                .slice([0..b, 0..k, 0..d])
                .reshape([b, k, self.n_heads, self.d_head])
                .swap_dims(1, 2),
            self.q_norm_gain.val(),
            1e-6,
        );
        let kk = rms_norm_4d(
            qkv.clone()
                .slice([0..b, 0..k, d..(2 * d)])
                .reshape([b, k, self.n_heads, self.d_head])
                .swap_dims(1, 2),
            self.k_norm_gain.val(),
            1e-6,
        );
        let v = qkv
            .slice([0..b, 0..k, (2 * d)..(3 * d)])
            .reshape([b, k, self.n_heads, self.d_head])
            .swap_dims(1, 2);

        let inv_sqrt = 1.0_f32 / (self.d_head as f32).sqrt();
        let scores = (q.matmul(kk.swap_dims(2, 3)) * inv_sqrt).mask_fill(
            causal_mask.expand([b, self.n_heads, k, k]),
            f32::NEG_INFINITY,
        );
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, k, d]);
        let x = x + self.out_proj.forward(ctx);

        let h2 = rms_norm_3d(x.clone(), self.norm2_gain.val(), 1e-6);
        let ffn = self
            .w_down
            .forward(silu(self.w_gate.forward(h2.clone())) * self.w_up.forward(h2));
        x + ffn
    }

    fn export_cpu_snapshot(&self) -> CpuTarFlowLayerSnapshot {
        CpuTarFlowLayerSnapshot {
            norm1_gain: tensor1_to_f64(&self.norm1_gain.val()),
            q_norm_gain: tensor1_to_f64(&self.q_norm_gain.val()),
            k_norm_gain: tensor1_to_f64(&self.k_norm_gain.val()),
            qkv: linear_to_cpu(&self.qkv),
            out_proj: linear_to_cpu(&self.out_proj),
            norm2_gain: tensor1_to_f64(&self.norm2_gain.val()),
            w_gate: linear_to_cpu(&self.w_gate),
            w_up: linear_to_cpu(&self.w_up),
            w_down: linear_to_cpu(&self.w_down),
            cond_mod: linear_to_cpu(&self.cond_mod),
            d_model: self.d_model,
            n_heads: self.n_heads,
            d_head: self.d_head,
        }
    }
}

/// One alternating-direction patch-causal normalizing-flow Transformer block.
#[derive(Module, Debug)]
struct TarFlowBlock {
    in_proj: Linear,
    bos_proj: Linear,
    pos_emb: Param<Tensor<3>>, // [1, K, d_model]
    layers: Vec<TarFlowAttnLayer>,
    out_norm_gain: Param<Tensor<1>>,
    head: Linear, // zero-initialized -> exact identity at step 0!
    n_tokens: usize,
    patch_dim: usize,
    d_model: usize,
    reverse: bool,
}

impl TarFlowBlock {
    fn new(
        cfg: &TarFlowConfig,
        n_tokens: usize,
        eff_cond: usize,
        reverse: bool,
        device: &Device,
    ) -> Self {
        // Small deterministic sinusoidal positional initialization (zero RNG nondeterminism)
        let mut pe = Vec::with_capacity(n_tokens * cfg.d_model);
        for t in 0..n_tokens {
            for c in 0..cfg.d_model {
                let angle = ((t + 1) as f64) * 0.17 + ((c + 1) as f64) * 0.031;
                pe.push((0.02 * angle.sin()) as f32);
            }
        }
        let pos_emb =
            Tensor::<1>::from_floats(pe.as_slice(), device).reshape([1, n_tokens, cfg.d_model]);
        let layers = (0..cfg.n_layers)
            .map(|_| TarFlowAttnLayer::new(cfg.d_model, cfg.n_heads, eff_cond, device))
            .collect();
        Self {
            in_proj: LinearConfig::new(cfg.patch_dim, cfg.d_model).init(device),
            bos_proj: LinearConfig::new(eff_cond, cfg.d_model).init(device),
            pos_emb: Param::from_tensor(pos_emb),
            layers,
            out_norm_gain: Param::from_tensor(Tensor::ones([cfg.d_model], device)),
            head: LinearConfig::new(cfg.d_model, 2 * cfg.patch_dim)
                .with_initializer(Initializer::Zeros)
                .init(device),
            n_tokens,
            patch_dim: cfg.patch_dim,
            d_model: cfg.d_model,
            reverse,
        }
    }

    fn forward_pass(
        &self,
        x_tok: Tensor<3>,
        cond: Tensor<2>,
        causal_mask: Tensor<4, Bool>,
        rev_idx: Tensor<1, Int>,
    ) -> (Tensor<3>, Tensor<1>) {
        let [b, k, p] = x_tok.dims();
        let z = if self.reverse {
            x_tok.select(1, rev_idx.clone())
        } else {
            x_tok
        };
        let bos = self
            .bos_proj
            .forward(cond.clone())
            .reshape([b, 1, self.d_model]);
        let prev = self
            .in_proj
            .forward(z.clone().slice([0..b, 0..(k - 1), 0..p]));
        let mut h =
            Tensor::cat(vec![bos, prev], 1) + self.pos_emb.val().expand([b, k, self.d_model]);
        for layer in &self.layers {
            h = layer.forward(h, cond.clone(), causal_mask.clone());
        }
        let st = self
            .head
            .forward(rms_norm_3d(h, self.out_norm_gain.val(), 1e-6));
        let mu = st.clone().slice([0..b, 0..k, 0..p]);
        let raw_s = st.slice([0..b, 0..k, p..(2 * p)]);
        let sig = shifted_softplus_arcsinh_burn(raw_s);
        let y = z * sig.clone() + mu;
        let ld = sig.log().sum_dim(2).sum_dim(1).reshape([b]);
        let out = if self.reverse {
            y.select(1, rev_idx)
        } else {
            y
        };
        (out, ld)
    }

    fn export_cpu_snapshot(&self) -> CpuTarFlowBlockSnapshot {
        let pe_flat: Vec<f64> = self
            .pos_emb
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .expect("pos_emb f32")
            .into_iter()
            .map(f64::from)
            .collect();
        CpuTarFlowBlockSnapshot {
            in_proj: linear_to_cpu(&self.in_proj),
            bos_proj: linear_to_cpu(&self.bos_proj),
            pos_emb: pe_flat,
            layers: self
                .layers
                .iter()
                .map(TarFlowAttnLayer::export_cpu_snapshot)
                .collect(),
            out_norm_gain: tensor1_to_f64(&self.out_norm_gain.val()),
            head: linear_to_cpu(&self.head),
            n_tokens: self.n_tokens,
            patch_dim: self.patch_dim,
            d_model: self.d_model,
            reverse: self.reverse,
        }
    }
}

/// Portable Burn `TarFlowCausalTransformer` (`ArtifactCapability::NormalizedPosterior`).
#[derive(Module, Debug)]
pub struct TarFlowCausalTransformer {
    cond_fc1: Linear,
    cond_fc2: Linear,
    blocks: Vec<TarFlowBlock>,
    causal_mask: Tensor<4, Bool>,
    rev_idx: Tensor<1, Int>,
    dim: usize,
    cond_dim: usize,
    eff_cond_dim: usize,
    patch_dim: usize,
    n_tokens: usize,
}

impl TarFlowCausalTransformer {
    /// Build a new zero-initialized (exact identity) `TarFlowCausalTransformer`.
    ///
    /// # Panics
    /// Panics if `cfg` dimensions/divisibility invariants are violated.
    #[must_use]
    pub fn new(cfg: TarFlowConfig, device: &Device) -> Self {
        assert!(cfg.dim >= 4, "TarFlow requires dim >= 4");
        assert!(cfg.cond_dim >= 1, "TarFlow requires cond_dim >= 1");
        assert!(
            cfg.patch_dim >= 1 && cfg.dim.is_multiple_of(cfg.patch_dim),
            "patch_dim ({}) must divide dim ({})",
            cfg.patch_dim,
            cfg.dim
        );
        let n_tokens = cfg.dim / cfg.patch_dim;
        assert!(
            n_tokens >= 2,
            "TarFlow requires n_tokens = dim/patch_dim >= 2"
        );
        assert!(
            cfg.n_heads >= 1
                && cfg.d_model >= cfg.n_heads
                && cfg.d_model.is_multiple_of(cfg.n_heads),
            "d_model ({}) must be divisible by n_heads ({})",
            cfg.d_model,
            cfg.n_heads
        );
        assert!(
            cfg.n_blocks >= 1 && cfg.n_layers >= 1,
            "n_blocks/n_layers must be >= 1"
        );

        let eff_cond_dim = cfg.cond_dim.min(128);
        let cond_fc1 = LinearConfig::new(cfg.cond_dim, eff_cond_dim).init(device);
        let cond_fc2 = LinearConfig::new(eff_cond_dim, eff_cond_dim).init(device);
        let blocks = (0..cfg.n_blocks)
            .map(|bi| TarFlowBlock::new(&cfg, n_tokens, eff_cond_dim, bi % 2 == 1, device))
            .collect();

        // Strictly upper-triangular boolean causal mask [1, 1, K, K]
        let mut mask_vals = vec![false; n_tokens * n_tokens];
        for i in 0..n_tokens {
            for j in (i + 1)..n_tokens {
                mask_vals[i * n_tokens + j] = true;
            }
        }
        let causal_mask = Tensor::<4, Bool>::from_data(
            TensorData::new(mask_vals, [1, 1, n_tokens, n_tokens]),
            device,
        );
        let rev_vals: Vec<i32> = (0..n_tokens).rev().map(|v| v as i32).collect();
        let rev_idx = Tensor::<1, Int>::from_data(TensorData::new(rev_vals, [n_tokens]), device);

        Self {
            cond_fc1,
            cond_fc2,
            blocks,
            causal_mask,
            rev_idx,
            dim: cfg.dim,
            cond_dim: cfg.cond_dim,
            eff_cond_dim,
            patch_dim: cfg.patch_dim,
            n_tokens,
        }
    }

    /// Parallel 1-pass exact normalized `log q(z | cond)` (`[B, D], [B, C] -> [B]`).
    #[must_use]
    pub fn log_prob(&self, z: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        let [b, d] = z.dims();
        debug_assert_eq!(d, self.dim);
        let c = silu(self.cond_fc2.forward(silu(self.cond_fc1.forward(cond))));
        let mut x = z.reshape([b, self.n_tokens, self.patch_dim]);
        let mut ld = Tensor::<1>::zeros([b], &x.device());
        for blk in &self.blocks {
            let (nx, ld_b) =
                blk.forward_pass(x, c.clone(), self.causal_mask.clone(), self.rev_idx.clone());
            x = nx;
            ld = ld + ld_b;
        }
        let flat = x.reshape([b, self.dim]);
        let const_term = -0.5_f32 * (self.dim as f32) * (2.0_f32 * core::f32::consts::PI).ln();
        let quad = flat.powf_scalar(2.0).sum_dim(1).reshape([b]) * (-0.5_f32);
        quad + const_term + ld
    }

    /// Extract gradients on `blocks[0].head.bias` for full-batch VJP `GradParityReceipt`.
    #[must_use]
    pub fn first_head_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let bias = self.blocks.first()?.head.bias.as_ref()?;
        let g = bias.grad(grads)?;
        let v: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(v.into_iter().map(f64::from).collect())
    }

    /// Extract gradients on `cond_fc2.bias` for conditioning-path VJP `GradParityReceipt`.
    #[must_use]
    pub fn cond_fc2_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let bias = self.cond_fc2.bias.as_ref()?;
        let g = bias.grad(grads)?;
        let v: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(v.into_iter().map(f64::from).collect())
    }

    /// Export a backend-free pure-Rust CPU `f64` snapshot for `.numsbi/v1` serialization.
    #[must_use]
    pub fn export_cpu_snapshot(&self) -> CpuTarFlowSnapshot {
        CpuTarFlowSnapshot {
            dim: self.dim,
            cond_dim: self.cond_dim,
            eff_cond_dim: self.eff_cond_dim,
            patch_dim: self.patch_dim,
            n_tokens: self.n_tokens,
            cond_fc1: linear_to_cpu(&self.cond_fc1),
            cond_fc2: linear_to_cpu(&self.cond_fc2),
            blocks: self
                .blocks
                .iter()
                .map(TarFlowBlock::export_cpu_snapshot)
                .collect(),
        }
    }
}

// =============================================================================
// Pure-Rust CPU f64 & f32 Snapshot (Zero Burn Runtime Dependency at Inference)
// =============================================================================

fn tensor1_to_f64(t: &Tensor<1>) -> Vec<f64> {
    t.clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("1D f32 tensor")
        .into_iter()
        .map(f64::from)
        .collect()
}

fn linear_to_cpu(lin: &Linear) -> CpuTarFlowLinear {
    let [in_dim, out_dim] = lin.weight.val().dims();
    let weight: Vec<f64> = lin
        .weight
        .val()
        .into_data()
        .try_to_vec::<f32>()
        .expect("linear weight f32")
        .into_iter()
        .map(f64::from)
        .collect();
    let bias = match &lin.bias {
        Some(b) => tensor1_to_f64(&b.val()),
        None => Vec::new(),
    };
    CpuTarFlowLinear {
        in_dim,
        out_dim,
        weight,
        bias,
    }
}

/// Plain backend-free linear layer snapshot (`[in_dim, out_dim]` row-major weight + optional bias).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuTarFlowLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f64>,
    #[serde(default)]
    pub bias: Vec<f64>,
}

impl CpuTarFlowLinear {
    fn validate_dims(
        &self,
        exp_in: usize,
        exp_out: usize,
        expect_bias: bool,
        label: &str,
    ) -> Result<(), SbiError> {
        if self.in_dim != exp_in || self.out_dim != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} dims ({}, {}) != expected ({exp_in}, {exp_out})",
                    self.in_dim, self.out_dim
                ),
            });
        }
        let exp_w = exp_in.saturating_mul(exp_out);
        let exp_b = if expect_bias { exp_out } else { 0 };
        if self.weight.len() != exp_w || (self.bias.len() != exp_b && self.bias.len() != exp_out) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} buffer lengths ({}, {}) invalid for ({exp_in}, {exp_out})",
                    self.weight.len(),
                    self.bias.len()
                ),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite weight/bias in {label}"),
            });
        }
        Ok(())
    }

    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let mut out = if self.bias.len() == self.out_dim {
            self.bias.clone()
        } else {
            vec![0.0_f64; self.out_dim]
        };
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * w;
            }
        }
        out
    }

    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let mut out = if self.bias.len() == self.out_dim {
            self.bias.iter().map(|&v| v as f32).collect()
        } else {
            vec![0.0_f32; self.out_dim]
        };
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * (w as f32);
            }
        }
        out
    }
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn rms_norm_vec_f64(x: &[f64], gain: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (ms + 1e-6).sqrt();
    x.iter()
        .zip(gain.iter())
        .map(|(&v, &g)| v * inv * g)
        .collect()
}

#[inline]
fn rms_norm_vec_f32(x: &[f32], gain: &[f64]) -> Vec<f32> {
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0_f32 / (ms + 1e-6_f32).sqrt();
    x.iter()
        .zip(gain.iter())
        .map(|(&v, &g)| v * inv * (g as f32))
        .collect()
}

#[inline]
fn shifted_softplus_arcsinh_f64(raw: f64) -> f64 {
    let shift = (core::f64::consts::E - 1.0).ln();
    let z = raw.asinh() + shift;
    let sp = if z > 20.0 {
        z
    } else if z < -20.0 {
        z.exp()
    } else {
        z.exp().ln_1p()
    };
    sp.max(1e-5)
}

#[inline]
fn shifted_softplus_arcsinh_f32(raw: f32) -> f32 {
    let shift = (core::f32::consts::E - 1.0_f32).ln();
    let z = raw.asinh() + shift;
    let sp = if z > 20.0_f32 {
        z
    } else if z < -20.0_f32 {
        z.exp()
    } else {
        z.exp().ln_1p()
    };
    sp.max(1e-5_f32)
}

/// Plain CPU snapshot of one causal attention layer inside [`CpuTarFlowBlockSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuTarFlowLayerSnapshot {
    pub norm1_gain: Vec<f64>,
    pub q_norm_gain: Vec<f64>,
    pub k_norm_gain: Vec<f64>,
    pub qkv: CpuTarFlowLinear,
    pub out_proj: CpuTarFlowLinear,
    pub norm2_gain: Vec<f64>,
    pub w_gate: CpuTarFlowLinear,
    pub w_up: CpuTarFlowLinear,
    pub w_down: CpuTarFlowLinear,
    pub cond_mod: CpuTarFlowLinear,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_head: usize,
}

impl CpuTarFlowLayerSnapshot {
    fn validate(&self, d_model: usize, eff_cond: usize, label: &str) -> Result<(), SbiError> {
        if self.d_model != d_model
            || self.n_heads == 0
            || self.d_head == 0
            || self.n_heads.saturating_mul(self.d_head) != d_model
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} invalid heads: d_model={}, n_heads={}, d_head={}",
                    self.d_model, self.n_heads, self.d_head
                ),
            });
        }
        if self.norm1_gain.len() != d_model
            || self.norm2_gain.len() != d_model
            || self.q_norm_gain.len() != self.d_head
            || self.k_norm_gain.len() != self.d_head
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label} norm gain length mismatch"),
            });
        }
        if !self.norm1_gain.iter().all(|v| v.is_finite())
            || !self.norm2_gain.iter().all(|v| v.is_finite())
            || !self.q_norm_gain.iter().all(|v| v.is_finite())
            || !self.k_norm_gain.iter().all(|v| v.is_finite())
        {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite norm gain in {label}"),
            });
        }
        self.qkv
            .validate_dims(d_model, 3 * d_model, false, &format!("{label}.qkv"))?;
        self.out_proj
            .validate_dims(d_model, d_model, false, &format!("{label}.out_proj"))?;
        let ffn_h = self.w_gate.out_dim;
        if ffn_h == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label}.w_gate out_dim must be >= 1"),
            });
        }
        self.w_gate
            .validate_dims(d_model, ffn_h, false, &format!("{label}.w_gate"))?;
        self.w_up
            .validate_dims(d_model, ffn_h, false, &format!("{label}.w_up"))?;
        self.w_down
            .validate_dims(ffn_h, d_model, false, &format!("{label}.w_down"))?;
        self.cond_mod
            .validate_dims(eff_cond, 2 * d_model, true, &format!("{label}.cond_mod"))?;
        Ok(())
    }

    /// Single-step causal attention with KV cache for O(K) incremental decoding (`f64`).
    #[allow(clippy::needless_range_loop)]
    fn forward_step_cached_f64(
        &self,
        x_t: &[f64],
        shift: &[f64],
        scale: &[f64],
        k_cache: &mut [Vec<Vec<f64>>], // [H][<=t][d_head]
        v_cache: &mut [Vec<Vec<f64>>], // [H][<=t][d_head]
    ) -> Vec<f64> {
        let d = self.d_model;
        let h_norm = rms_norm_vec_f64(x_t, &self.norm1_gain);
        let h_mod: Vec<f64> = (0..d)
            .map(|i| h_norm[i] * (1.0 + scale[i]) + shift[i])
            .collect();
        let qkv = self.qkv.forward_f64(&h_mod);
        let inv_sqrt = 1.0 / (self.d_head as f64).sqrt();
        let mut ctx = vec![0.0_f64; d];
        for hd in 0..self.n_heads {
            let s0 = hd * self.d_head;
            let q_hd = rms_norm_vec_f64(&qkv[s0..s0 + self.d_head], &self.q_norm_gain);
            let k_hd = rms_norm_vec_f64(&qkv[d + s0..d + s0 + self.d_head], &self.k_norm_gain);
            let v_hd = qkv[2 * d + s0..2 * d + s0 + self.d_head].to_vec();
            k_cache[hd].push(k_hd);
            v_cache[hd].push(v_hd);

            let t_len = k_cache[hd].len();
            let mut scores = Vec::with_capacity(t_len);
            let mut max_s = f64::NEG_INFINITY;
            for j in 0..t_len {
                let dot: f64 = q_hd
                    .iter()
                    .zip(k_cache[hd][j].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let sc = dot * inv_sqrt;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            let mut w_sum = 0.0_f64;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                w_sum += *sc;
            }
            for (j, &wj) in scores.iter().enumerate() {
                let p = wj / w_sum;
                for m in 0..self.d_head {
                    ctx[s0 + m] += p * v_cache[hd][j][m];
                }
            }
        }
        let attn_out = self.out_proj.forward_f64(&ctx);
        let x1: Vec<f64> = x_t
            .iter()
            .zip(attn_out.iter())
            .map(|(a, b)| a + b)
            .collect();
        let h2 = rms_norm_vec_f64(&x1, &self.norm2_gain);
        let gate = self.w_gate.forward_f64(&h2);
        let up = self.w_up.forward_f64(&h2);
        let act: Vec<f64> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| silu_f64(g) * u)
            .collect();
        let ffn = self.w_down.forward_f64(&act);
        x1.iter().zip(ffn.iter()).map(|(a, b)| a + b).collect()
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_seq_f32(&self, seq: &[Vec<f32>], cond: &[f32]) -> Vec<Vec<f32>> {
        let k_len = seq.len();
        let d = self.d_model;
        let mod_raw = self.cond_mod.forward_f32(cond);
        let shift = &mod_raw[..d];
        let scale = &mod_raw[d..2 * d];
        let mut qs = vec![vec![vec![0.0_f32; self.d_head]; k_len]; self.n_heads];
        let mut ks = vec![vec![vec![0.0_f32; self.d_head]; k_len]; self.n_heads];
        let mut vs = vec![vec![vec![0.0_f32; self.d_head]; k_len]; self.n_heads];
        for t in 0..k_len {
            let hn = rms_norm_vec_f32(&seq[t], &self.norm1_gain);
            let hm: Vec<f32> = (0..d)
                .map(|i| hn[i] * (1.0_f32 + scale[i]) + shift[i])
                .collect();
            let qkv = self.qkv.forward_f32(&hm);
            for hd in 0..self.n_heads {
                let s0 = hd * self.d_head;
                qs[hd][t] = rms_norm_vec_f32(&qkv[s0..s0 + self.d_head], &self.q_norm_gain);
                ks[hd][t] = rms_norm_vec_f32(&qkv[d + s0..d + s0 + self.d_head], &self.k_norm_gain);
                vs[hd][t] = qkv[2 * d + s0..2 * d + s0 + self.d_head].to_vec();
            }
        }
        let inv_sqrt = 1.0_f32 / (self.d_head as f32).sqrt();
        let mut out_seq = Vec::with_capacity(k_len);
        for t in 0..k_len {
            let mut ctx = vec![0.0_f32; d];
            for hd in 0..self.n_heads {
                let s0 = hd * self.d_head;
                let mut scores = Vec::with_capacity(t + 1);
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..=t {
                    let dot: f32 = qs[hd][t]
                        .iter()
                        .zip(ks[hd][j].iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let sc = dot * inv_sqrt;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut w_sum = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    w_sum += *sc;
                }
                for (j, &wj) in scores.iter().enumerate() {
                    let p = wj / w_sum;
                    for m in 0..self.d_head {
                        ctx[s0 + m] += p * vs[hd][j][m];
                    }
                }
            }
            let ao = self.out_proj.forward_f32(&ctx);
            let x1: Vec<f32> = seq[t].iter().zip(ao.iter()).map(|(a, b)| a + b).collect();
            let h2 = rms_norm_vec_f32(&x1, &self.norm2_gain);
            let gate = self.w_gate.forward_f32(&h2);
            let up = self.w_up.forward_f32(&h2);
            let act: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| silu_f32(g) * u)
                .collect();
            let ffn = self.w_down.forward_f32(&act);
            out_seq.push(x1.iter().zip(ffn.iter()).map(|(a, b)| a + b).collect());
        }
        out_seq
    }
}

/// Plain CPU snapshot of one alternating-direction patch-causal block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuTarFlowBlockSnapshot {
    pub in_proj: CpuTarFlowLinear,
    pub bos_proj: CpuTarFlowLinear,
    pub pos_emb: Vec<f64>,
    pub layers: Vec<CpuTarFlowLayerSnapshot>,
    pub out_norm_gain: Vec<f64>,
    pub head: CpuTarFlowLinear,
    pub n_tokens: usize,
    pub patch_dim: usize,
    pub d_model: usize,
    pub reverse: bool,
}

impl CpuTarFlowBlockSnapshot {
    fn validate(
        &self,
        n_tokens: usize,
        patch_dim: usize,
        eff_cond: usize,
        label: &str,
    ) -> Result<(), SbiError> {
        if self.n_tokens != n_tokens || self.patch_dim != patch_dim || self.d_model == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} dims ({}, {}, {}) != expected ({n_tokens}, {patch_dim}, >0)",
                    self.n_tokens, self.patch_dim, self.d_model
                ),
            });
        }
        let d = self.d_model;
        if self.pos_emb.len() != n_tokens.saturating_mul(d)
            || !self.pos_emb.iter().all(|v| v.is_finite())
            || self.out_norm_gain.len() != d
            || !self.out_norm_gain.iter().all(|v| v.is_finite())
            || self.layers.is_empty()
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label} pos_emb/out_norm/layers invalid"),
            });
        }
        self.in_proj
            .validate_dims(patch_dim, d, true, &format!("{label}.in_proj"))?;
        self.bos_proj
            .validate_dims(eff_cond, d, true, &format!("{label}.bos_proj"))?;
        for (li, lyr) in self.layers.iter().enumerate() {
            lyr.validate(d, eff_cond, &format!("{label}.layers[{li}]"))?;
        }
        self.head
            .validate_dims(d, 2 * patch_dim, true, &format!("{label}.head"))?;
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_f64(&self, x_tok: &[Vec<f64>], cond: &[f64]) -> (Vec<Vec<f64>>, f64) {
        let k = self.n_tokens;
        let p = self.patch_dim;
        let d = self.d_model;
        let z: Vec<&Vec<f64>> = if self.reverse {
            x_tok.iter().rev().collect()
        } else {
            x_tok.iter().collect()
        };
        let mods: Vec<Vec<f64>> = self
            .layers
            .iter()
            .map(|l| l.cond_mod.forward_f64(cond))
            .collect();
        let mut k_caches: Vec<Vec<Vec<Vec<f64>>>> = self
            .layers
            .iter()
            .map(|l| vec![Vec::with_capacity(k); l.n_heads])
            .collect();
        let mut v_caches: Vec<Vec<Vec<Vec<f64>>>> = self
            .layers
            .iter()
            .map(|l| vec![Vec::with_capacity(k); l.n_heads])
            .collect();

        let bos = self.bos_proj.forward_f64(cond);
        let mut y_scan = Vec::with_capacity(k);
        let mut ld = 0.0_f64;
        for t in 0..k {
            let base_in = if t == 0 {
                bos.clone()
            } else {
                self.in_proj.forward_f64(z[t - 1])
            };
            let pe = &self.pos_emb[t * d..(t + 1) * d];
            let mut h: Vec<f64> = base_in.iter().zip(pe.iter()).map(|(a, b)| a + b).collect();
            for (li, lyr) in self.layers.iter().enumerate() {
                h = lyr.forward_step_cached_f64(
                    &h,
                    &mods[li][..d],
                    &mods[li][d..2 * d],
                    &mut k_caches[li],
                    &mut v_caches[li],
                );
            }
            let st = self
                .head
                .forward_f64(&rms_norm_vec_f64(&h, &self.out_norm_gain));
            let mut yt = vec![0.0_f64; p];
            for j in 0..p {
                let s = shifted_softplus_arcsinh_f64(st[p + j]);
                yt[j] = z[t][j] * s + st[j];
                ld += s.ln();
            }
            y_scan.push(yt);
        }
        if self.reverse {
            y_scan.reverse();
        }
        (y_scan, ld)
    }

    /// Exact O(K) KV-cached incremental inversion in IEEE `f64`.
    #[allow(clippy::needless_range_loop)]
    fn inverse_f64(&self, y_tok: &[Vec<f64>], cond: &[f64]) -> Vec<Vec<f64>> {
        let k = self.n_tokens;
        let p = self.patch_dim;
        let d = self.d_model;
        let y: Vec<&Vec<f64>> = if self.reverse {
            y_tok.iter().rev().collect()
        } else {
            y_tok.iter().collect()
        };
        let mods: Vec<Vec<f64>> = self
            .layers
            .iter()
            .map(|l| l.cond_mod.forward_f64(cond))
            .collect();
        let mut k_caches: Vec<Vec<Vec<Vec<f64>>>> = self
            .layers
            .iter()
            .map(|l| vec![Vec::with_capacity(k); l.n_heads])
            .collect();
        let mut v_caches: Vec<Vec<Vec<Vec<f64>>>> = self
            .layers
            .iter()
            .map(|l| vec![Vec::with_capacity(k); l.n_heads])
            .collect();

        let bos = self.bos_proj.forward_f64(cond);
        let mut z_scan: Vec<Vec<f64>> = Vec::with_capacity(k);
        for t in 0..k {
            let base_in = if t == 0 {
                bos.clone()
            } else {
                self.in_proj.forward_f64(&z_scan[t - 1])
            };
            let pe = &self.pos_emb[t * d..(t + 1) * d];
            let mut h: Vec<f64> = base_in.iter().zip(pe.iter()).map(|(a, b)| a + b).collect();
            for (li, lyr) in self.layers.iter().enumerate() {
                h = lyr.forward_step_cached_f64(
                    &h,
                    &mods[li][..d],
                    &mods[li][d..2 * d],
                    &mut k_caches[li],
                    &mut v_caches[li],
                );
            }
            let st = self
                .head
                .forward_f64(&rms_norm_vec_f64(&h, &self.out_norm_gain));
            let mut zt = vec![0.0_f64; p];
            for j in 0..p {
                let s = shifted_softplus_arcsinh_f64(st[p + j]);
                zt[j] = (y[t][j] - st[j]) / s;
            }
            z_scan.push(zt);
        }
        if self.reverse {
            z_scan.reverse();
        }
        z_scan
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_f32(&self, x_tok: &[Vec<f32>], cond: &[f32]) -> (Vec<Vec<f32>>, f32) {
        let k = self.n_tokens;
        let p = self.patch_dim;
        let d = self.d_model;
        let z: Vec<&Vec<f32>> = if self.reverse {
            x_tok.iter().rev().collect()
        } else {
            x_tok.iter().collect()
        };
        let bos = self.bos_proj.forward_f32(cond);
        let mut seq = Vec::with_capacity(k);
        for t in 0..k {
            let base = if t == 0 {
                bos.clone()
            } else {
                self.in_proj.forward_f32(z[t - 1])
            };
            let pe = &self.pos_emb[t * d..(t + 1) * d];
            seq.push(
                base.iter()
                    .zip(pe.iter())
                    .map(|(&a, &b)| a + (b as f32))
                    .collect(),
            );
        }
        for lyr in &self.layers {
            seq = lyr.forward_seq_f32(&seq, cond);
        }
        let mut y_scan = Vec::with_capacity(k);
        let mut ld = 0.0_f32;
        for t in 0..k {
            let st = self
                .head
                .forward_f32(&rms_norm_vec_f32(&seq[t], &self.out_norm_gain));
            let mut yt = vec![0.0_f32; p];
            for j in 0..p {
                let s = shifted_softplus_arcsinh_f32(st[p + j]);
                yt[j] = z[t][j] * s + st[j];
                ld += s.ln();
            }
            y_scan.push(yt);
        }
        if self.reverse {
            y_scan.reverse();
        }
        (y_scan, ld)
    }
}

/// Complete backend-free CPU `f64` / `f32` snapshot of [`TarFlowCausalTransformer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuTarFlowSnapshot {
    pub dim: usize,
    pub cond_dim: usize,
    pub eff_cond_dim: usize,
    pub patch_dim: usize,
    pub n_tokens: usize,
    pub cond_fc1: CpuTarFlowLinear,
    pub cond_fc2: CpuTarFlowLinear,
    pub blocks: Vec<CpuTarFlowBlockSnapshot>,
}

impl CpuTarFlowSnapshot {
    /// Fail-closed structural and finiteness validation for untrusted deserialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, patch split, or parameter is invalid.
    pub fn validate(&self, expected_dim: usize, expected_cond_dim: usize) -> Result<(), SbiError> {
        if self.dim < 4
            || self.dim != expected_dim
            || self.cond_dim == 0
            || self.cond_dim != expected_cond_dim
            || self.eff_cond_dim == 0
            || self.patch_dim == 0
            || self.n_tokens < 2
            || self.n_tokens.saturating_mul(self.patch_dim) != self.dim
            || self.blocks.is_empty()
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "CpuTarFlowSnapshot invalid dims: dim={} (expected {expected_dim}), cond_dim={} (expected {expected_cond_dim}), patch_dim={}, n_tokens={}, blocks={}",
                    self.dim,
                    self.cond_dim,
                    self.patch_dim,
                    self.n_tokens,
                    self.blocks.len()
                ),
            });
        }
        self.cond_fc1
            .validate_dims(self.cond_dim, self.eff_cond_dim, true, "tarflow.cond_fc1")?;
        self.cond_fc2.validate_dims(
            self.eff_cond_dim,
            self.eff_cond_dim,
            true,
            "tarflow.cond_fc2",
        )?;
        for (bi, blk) in self.blocks.iter().enumerate() {
            blk.validate(
                self.n_tokens,
                self.patch_dim,
                self.eff_cond_dim,
                &format!("tarflow.blocks[{bi}]"),
            )?;
        }
        Ok(())
    }

    fn encode_cond_f64(&self, cond: &[f64]) -> Vec<f64> {
        let h1: Vec<f64> = self
            .cond_fc1
            .forward_f64(cond)
            .into_iter()
            .map(silu_f64)
            .collect();
        self.cond_fc2
            .forward_f64(&h1)
            .into_iter()
            .map(silu_f64)
            .collect()
    }

    fn encode_cond_f32(&self, cond: &[f32]) -> Vec<f32> {
        let h1: Vec<f32> = self
            .cond_fc1
            .forward_f32(cond)
            .into_iter()
            .map(silu_f32)
            .collect();
        self.cond_fc2
            .forward_f32(&h1)
            .into_iter()
            .map(silu_f32)
            .collect()
    }

    /// Exact pure-Rust CPU `f64` normalized `log q(z | cond)`.
    #[must_use]
    pub fn log_prob_z_f64(&self, z: &[f64], cond: &[f64]) -> f64 {
        let c = self.encode_cond_f64(cond);
        let mut x: Vec<Vec<f64>> = (0..self.n_tokens)
            .map(|t| z[t * self.patch_dim..(t + 1) * self.patch_dim].to_vec())
            .collect();
        let mut ld = 0.0_f64;
        for blk in &self.blocks {
            let (nx, ld_b) = blk.forward_f64(&x, &c);
            x = nx;
            ld += ld_b;
        }
        let quad: f64 = x.iter().flat_map(|v| v.iter()).map(|&v| v * v).sum();
        let base = -0.5 * ((self.dim as f64) * (2.0 * core::f64::consts::PI).ln() + quad);
        base + ld
    }

    /// Pure-Rust CPU `f32` reference evaluation for `SbiGpuArtifactRef.lean` intrinsic calibration.
    #[must_use]
    pub fn log_prob_z_cpu_f32(&self, z: &[f32], cond: &[f32]) -> f64 {
        let c = self.encode_cond_f32(cond);
        let mut x: Vec<Vec<f32>> = (0..self.n_tokens)
            .map(|t| z[t * self.patch_dim..(t + 1) * self.patch_dim].to_vec())
            .collect();
        let mut ld = 0.0_f32;
        for blk in &self.blocks {
            let (nx, ld_b) = blk.forward_f32(&x, &c);
            x = nx;
            ld += ld_b;
        }
        let quad: f32 = x.iter().flat_map(|v| v.iter()).map(|&v| v * v).sum();
        let base = -0.5_f32 * ((self.dim as f32) * (2.0_f32 * core::f32::consts::PI).ln() + quad);
        f64::from(base + ld)
    }

    /// Exact forward transform `z -> y` in IEEE `f64` (used for roundtrip/Jacobian tests).
    #[must_use]
    pub fn forward_z_f64(&self, z: &[f64], cond: &[f64]) -> (Vec<f64>, f64) {
        let c = self.encode_cond_f64(cond);
        let mut x: Vec<Vec<f64>> = (0..self.n_tokens)
            .map(|t| z[t * self.patch_dim..(t + 1) * self.patch_dim].to_vec())
            .collect();
        let mut ld = 0.0_f64;
        for blk in &self.blocks {
            let (nx, ld_b) = blk.forward_f64(&x, &c);
            x = nx;
            ld += ld_b;
        }
        (x.into_iter().flatten().collect(), ld)
    }

    /// Exact O(K) KV-cached inverse transform `y -> z` in IEEE `f64`.
    #[must_use]
    pub fn inverse_z_f64(&self, y: &[f64], cond: &[f64]) -> Vec<f64> {
        let c = self.encode_cond_f64(cond);
        let mut x: Vec<Vec<f64>> = (0..self.n_tokens)
            .map(|t| y[t * self.patch_dim..(t + 1) * self.patch_dim].to_vec())
            .collect();
        for blk in self.blocks.iter().rev() {
            x = blk.inverse_f64(&x, &c);
        }
        x.into_iter().flatten().collect()
    }

    /// Exact pure-Rust CPU `f64` draw `z ~ q(z | cond)` using O(K) KV-cached inversion.
    #[must_use]
    pub fn sample_z_f64(&self, cond: &[f64], rng: &mut Substream) -> Vec<f64> {
        let eps: Vec<f64> = (0..self.dim).map(|_| rng.normal_f64()).collect();
        self.inverse_z_f64(&eps, cond)
    }

    /// Build `SbiDagFlowRef`-compliant coupling visit specs covering all `dim` coordinates.
    #[must_use]
    pub fn coupling_visits(&self) -> Vec<CouplingVisitSpec> {
        let mut visits = Vec::with_capacity(self.blocks.len() * self.n_tokens);
        for blk in &self.blocks {
            for t in 0..self.n_tokens {
                let tok = if blk.reverse {
                    self.n_tokens - 1 - t
                } else {
                    t
                };
                let mut mask = vec![false; self.dim];
                for j in 0..self.patch_dim {
                    mask[tok * self.patch_dim + j] = true;
                }
                visits.push(CouplingVisitSpec {
                    mask,
                    edges: Vec::new(),
                });
            }
        }
        visits
    }

    /// Serialize all parameters as backend-free `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        fn push_lin(blobs: &mut Vec<NamedTensorBlob>, prefix: &str, l: &CpuTarFlowLinear) {
            blobs.push(NamedTensorBlob {
                name: format!("{prefix}.weight"),
                shape: vec![l.in_dim, l.out_dim],
                data: l.weight.clone(),
            });
            if !l.bias.is_empty() {
                blobs.push(NamedTensorBlob {
                    name: format!("{prefix}.bias"),
                    shape: vec![l.out_dim],
                    data: l.bias.clone(),
                });
            }
        }
        let mut blobs = Vec::new();
        push_lin(&mut blobs, "tarflow.cond_fc1", &self.cond_fc1);
        push_lin(&mut blobs, "tarflow.cond_fc2", &self.cond_fc2);
        for (bi, blk) in self.blocks.iter().enumerate() {
            let bp = format!("tarflow.b{bi}");
            push_lin(&mut blobs, &format!("{bp}.in_proj"), &blk.in_proj);
            push_lin(&mut blobs, &format!("{bp}.bos_proj"), &blk.bos_proj);
            blobs.push(NamedTensorBlob {
                name: format!("{bp}.pos_emb"),
                shape: vec![1, blk.n_tokens, blk.d_model],
                data: blk.pos_emb.clone(),
            });
            for (li, lyr) in blk.layers.iter().enumerate() {
                let lp = format!("{bp}.l{li}");
                blobs.push(NamedTensorBlob {
                    name: format!("{lp}.norm1_gain"),
                    shape: vec![lyr.d_model],
                    data: lyr.norm1_gain.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("{lp}.q_norm_gain"),
                    shape: vec![lyr.d_head],
                    data: lyr.q_norm_gain.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("{lp}.k_norm_gain"),
                    shape: vec![lyr.d_head],
                    data: lyr.k_norm_gain.clone(),
                });
                push_lin(&mut blobs, &format!("{lp}.qkv"), &lyr.qkv);
                push_lin(&mut blobs, &format!("{lp}.out_proj"), &lyr.out_proj);
                blobs.push(NamedTensorBlob {
                    name: format!("{lp}.norm2_gain"),
                    shape: vec![lyr.d_model],
                    data: lyr.norm2_gain.clone(),
                });
                push_lin(&mut blobs, &format!("{lp}.w_gate"), &lyr.w_gate);
                push_lin(&mut blobs, &format!("{lp}.w_up"), &lyr.w_up);
                push_lin(&mut blobs, &format!("{lp}.w_down"), &lyr.w_down);
                push_lin(&mut blobs, &format!("{lp}.cond_mod"), &lyr.cond_mod);
            }
            blobs.push(NamedTensorBlob {
                name: format!("{bp}.out_norm_gain"),
                shape: vec![blk.d_model],
                data: blk.out_norm_gain.clone(),
            });
            push_lin(&mut blobs, &format!("{bp}.head"), &blk.head);
        }
        blobs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{AdamWConfig, GradientsParams};
    use numenomics_core::rng::PhaseDomain;

    #[test]
    fn tarflow_exact_identity_kv_roundtrip_fd_jacobian_burn_parity_and_training() {
        let dev = Device::default().autodiff();
        let cfg = TarFlowConfig {
            dim: 12,
            cond_dim: 8,
            patch_dim: 3,
            d_model: 24,
            n_heads: 4,
            n_blocks: 2,
            n_layers: 1,
        };
        let mut model = TarFlowCausalTransformer::new(cfg, &dev);

        // 1) Zero-init head gives exact N(0, I) identity at step 0
        let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x5441_5246, 0);
        let batch = 16;
        let z_vec: Vec<f32> = (0..batch * cfg.dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let c_vec: Vec<f32> = (0..batch * cfg.cond_dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let tz = Tensor::<1>::from_floats(z_vec.as_slice(), &dev).reshape([batch, cfg.dim]);
        let tc = Tensor::<1>::from_floats(c_vec.as_slice(), &dev).reshape([batch, cfg.cond_dim]);
        let lp0: Vec<f32> = model
            .log_prob(tz.clone(), tc.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        let const_n = -0.5_f64 * (cfg.dim as f64) * (2.0 * core::f64::consts::PI).ln();
        for i in 0..batch {
            let q: f64 = z_vec[i * cfg.dim..(i + 1) * cfg.dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let exact = const_n - 0.5 * q;
            assert!(
                (f64::from(lp0[i]) - exact).abs() < 1e-4,
                "zero-init identity drift: {} vs {exact}",
                lp0[i]
            );
        }

        // 2) Zero-init scale head receives strictly nonzero gradients & 12 steps reduce NLL
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-3)
            .with_cautious_weight_decay(true)
            .init();
        let mut target_z = Vec::with_capacity(batch * cfg.dim);
        for i in 0..batch {
            for j in 0..cfg.dim {
                let cv = c_vec[i * cfg.cond_dim + (j % cfg.cond_dim)];
                target_z.push(0.6 * cv + 0.3 * (rng.normal_f64() as f32));
            }
        }
        let tz_tr = Tensor::<1>::from_floats(target_z.as_slice(), &dev).reshape([batch, cfg.dim]);
        let loss0 = model.log_prob(tz_tr.clone(), tc.clone()).mean().neg();
        let l0_val: f32 = loss0.clone().into_data().try_to_vec::<f32>().unwrap()[0];
        let grads0 = loss0.backward();
        let g_head = model.first_head_bias_grad_f64(&grads0).unwrap();
        let max_scale_g = g_head[cfg.patch_dim..]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_scale_g > 1e-4,
            "zero-init TarFlow scale head must get nonzero grad, got {max_scale_g}"
        );
        let gp0 = GradientsParams::from_grads(grads0, &model);
        model = optim.step(5e-3, model, gp0);
        for _ in 0..12 {
            let lv = model.log_prob(tz_tr.clone(), tc.clone()).mean().neg();
            let gp = GradientsParams::from_grads(lv.backward(), &model);
            model = optim.step(5e-3, model, gp);
        }
        let l_end: f32 = model
            .log_prob(tz_tr.clone(), tc.clone())
            .mean()
            .neg()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            l_end < l0_val - 0.5,
            "TarFlow NLL should decrease: {l0_val} -> {l_end}"
        );

        // 3) Export CPU snapshot -> validate -> exact f64 KV-cached roundtrip -> FD Jacobian -> Burn parity
        let snap = model.export_cpu_snapshot();
        snap.validate(cfg.dim, cfg.cond_dim).unwrap();
        let z0_f64: Vec<f64> = target_z[..cfg.dim].iter().map(|&v| f64::from(v)).collect();
        let c0_f64: Vec<f64> = c_vec[..cfg.cond_dim]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let (y0, ld0) = snap.forward_z_f64(&z0_f64, &c0_f64);
        let z0_rec = snap.inverse_z_f64(&y0, &c0_f64);
        let max_rt = z0_f64
            .iter()
            .zip(z0_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_rt < 1e-11,
            "TarFlow KV-cached f64 roundtrip failed: {max_rt:.3e}"
        );

        // Numerical central-FD Jacobian determinant in f64 (Gaussian elimination det on 12x12)
        let eps = 1e-6_f64;
        let d = cfg.dim;
        let mut jmat = vec![vec![0.0_f64; d]; d];
        for col in 0..d {
            let mut zp = z0_f64.clone();
            let mut zm = z0_f64.clone();
            zp[col] += eps;
            zm[col] -= eps;
            let (yp, _) = snap.forward_z_f64(&zp, &c0_f64);
            let (ym, _) = snap.forward_z_f64(&zm, &c0_f64);
            for row in 0..d {
                jmat[row][col] = (yp[row] - ym[row]) / (2.0 * eps);
            }
        }
        // Compute log|det J| via partial-pivoting LU
        let mut fd_ld = 0.0_f64;
        for k in 0..d {
            let mut piv = k;
            for i in (k + 1)..d {
                if jmat[i][k].abs() > jmat[piv][k].abs() {
                    piv = i;
                }
            }
            jmat.swap(k, piv);
            let diag = jmat[k][k];
            fd_ld += diag.abs().ln();
            for i in (k + 1)..d {
                let f = jmat[i][k] / diag;
                for j in k..d {
                    jmat[i][j] -= f * jmat[k][j];
                }
            }
        }
        assert!(
            (fd_ld - ld0).abs() < 1e-6,
            "TarFlow analytic log_det ({ld0:.8}) != FD ({fd_ld:.8})"
        );

        // Burn f32 vs CPU f64 & CPU f32 parity across batch
        let lp_burn: Vec<f32> = model.log_prob(tz_tr, tc).into_data().try_to_vec().unwrap();
        let tol = if cfg!(feature = "cuda") { 3e-3 } else { 2e-4 };
        for i in 0..batch {
            let zi64: Vec<f64> = target_z[i * d..(i + 1) * d]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let ci64: Vec<f64> = c_vec[i * cfg.cond_dim..(i + 1) * cfg.cond_dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let lp64 = snap.log_prob_z_f64(&zi64, &ci64);
            let lp32 = snap.log_prob_z_cpu_f32(
                &target_z[i * d..(i + 1) * d],
                &c_vec[i * cfg.cond_dim..(i + 1) * cfg.cond_dim],
            );
            assert!(
                (f64::from(lp_burn[i]) - lp64).abs() < tol,
                "TarFlow Burn vs f64 mismatch at {i}: {} vs {lp64}",
                lp_burn[i]
            );
            assert!(
                (lp32 - lp64).abs() < 2e-4,
                "TarFlow cpu32 vs f64 mismatch at {i}: {lp32} vs {lp64}"
            );
        }

        // Fail-closed validation check
        let mut bad = snap.clone();
        bad.blocks[0].pos_emb.pop();
        assert!(bad.validate(cfg.dim, cfg.cond_dim).is_err());
        assert!(!snap.to_named_tensor_blobs().is_empty());
        assert_eq!(
            snap.coupling_visits().len(),
            cfg.n_blocks * (cfg.dim / cfg.patch_dim)
        );
    }
}
