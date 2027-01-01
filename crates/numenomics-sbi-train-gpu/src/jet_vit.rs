//! **`Jet` Coupling-ViT (`JetCouplingFlow`, `NormalizedPosterior`, `arXiv:2412.15129`)** —
//! scale-agnostic token-sequence cross-attention conditioning inside alternating RQS coupling
//! blocks with exact single-pass `log q` AND exact single-pass inverse sampling.
//!
//! Operates directly over variable-length padded observation token sequences `[B, T, D_obs]` +
//! explicit mask `[B, T]` (zero fixed-summary-vector bottleneck!), preserving strict
//! batch-composition invariance (`B = 1` vs `B = N`) and exact bijectivity.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

use crate::gmm_coupling::ConditionalBaseHead;
use crate::rqs::{rqs_forward_burn, rqs_inverse_burn, rqs_params_per_dim};

/// Extensible conditioning representation avoiding fixed-summary-vector assumptions.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum ConditioningRep {
    /// Fixed-width summary vector `[B, S]`.
    DenseSummary(Tensor<2>),
    /// Variable-length token sequence `[B, T, D_tok]` with validity mask `[B, T]` (`1.0` valid, `0.0` pad).
    TokenSequence {
        /// Encoded observation tokens `[B, T, D_tok]`.
        tokens: Tensor<3>,
        /// Validity mask `[B, T]`.
        mask: Tensor<2>,
    },
}

/// Configuration for [`JetCouplingFlow`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JetCouplingConfig {
    /// Target parameter dimension `d_theta >= 2`.
    pub dim: usize,
    /// Input observation token width `D_tok >= 1`.
    pub token_dim: usize,
    /// Internal Transformer model width `D_model` (divisible by `n_heads`).
    pub d_model: usize,
    /// Number of attention heads (`>= 1`).
    pub n_heads: usize,
    /// Number of alternating coupling-ViT blocks (`>= 2`).
    pub n_blocks: usize,
    /// Spline bins per transformed coordinate.
    pub n_bins: usize,
    /// Spline half-width `[-bound, bound]`.
    pub bound: f32,
    /// Conditional mixture base components (`>= 1`).
    pub n_components: usize,
    /// Optional Student-$t$ degrees of freedom.
    pub base_df: Option<f32>,
}

/// Single alternating `Jet` Coupling-ViT block: embeds the unchanged half `keep` as a query token,
/// cross-attends over all observation tokens `[B, T, D_tok]` with masked multi-head attention,
/// and predicts exact RQS spline parameters for the transformed half `trans`.
#[derive(Module, Debug)]
pub struct JetCouplingBlock {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    ff0: Linear,
    ff1: Linear,
    rqs_head: Linear,
    dim_a: usize,
    d_model: usize,
    n_heads: usize,
    n_bins: usize,
    bound: f32,
    swap: bool,
}

impl JetCouplingBlock {
    /// Construct one `Jet` cross-attention coupling block on `device`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        token_dim: usize,
        d_model: usize,
        n_heads: usize,
        n_bins: usize,
        bound: f32,
        swap: bool,
        device: &Device,
    ) -> Self {
        assert_eq!(d_model % n_heads, 0, "d_model must be divisible by n_heads");
        let dim_a = dim / 2;
        let dim_b = dim - dim_a;
        let (in_part, out_part) = if swap { (dim_b, dim_a) } else { (dim_a, dim_b) };
        let out_rqs = out_part * rqs_params_per_dim(n_bins);
        Self {
            q_proj: LinearConfig::new(in_part, d_model).init(device),
            k_proj: LinearConfig::new(token_dim, d_model).init(device),
            v_proj: LinearConfig::new(token_dim, d_model).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            ff0: LinearConfig::new(d_model, d_model * 2).init(device),
            ff1: LinearConfig::new(d_model * 2, d_model).init(device),
            rqs_head: LinearConfig::new(d_model, out_rqs).init(device),
            dim_a,
            d_model,
            n_heads,
            n_bins,
            bound,
            swap,
        }
    }

    fn condition_raw(
        &self,
        keep: Tensor<2>,
        tokens: Tensor<3>,
        mask: Tensor<2>,
        out_part: usize,
    ) -> Tensor<3> {
        let [batch, seq_len, tok_dim] = tokens.dims();
        let h_dim = self.d_model / self.n_heads;
        let scale = 1.0 / (h_dim as f32).sqrt();

        // Sanitize padded token slots before linear projections so non-finite padding
        // can never leak into key/value activations or gradients.
        let valid_bool = mask.greater_scalar(0.0);
        let valid_3 = valid_bool
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, tok_dim]);
        let zeros_tok = Tensor::<3>::zeros([batch, seq_len, tok_dim], &tokens.device());
        let tokens_clean = tokens.mask_where(valid_3.bool_not(), zeros_tok);

        // Query: `[B, H, 1, d_head]`; Key/Value: `[B, H, T, d_head]`
        let q = self
            .q_proj
            .forward(keep)
            .reshape([batch, self.n_heads, 1, h_dim]);
        let k = self
            .k_proj
            .forward(tokens_clean.clone())
            .reshape([batch, seq_len, self.n_heads, h_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(tokens_clean)
            .reshape([batch, seq_len, self.n_heads, h_dim])
            .swap_dims(1, 2);

        let valid_4 = valid_bool.float().reshape([batch, 1, 1, seq_len]).expand([
            batch,
            self.n_heads,
            1,
            seq_len,
        ]);
        let pad_mask = valid_4.clone().neg().add_scalar(1.0);
        let scores =
            q.clone().matmul(k.swap_dims(2, 3)).mul_scalar(scale) - pad_mask.mul_scalar(1e9);
        // Zero attention weights on masked positions explicitly so an all-masked row produces
        // a clean zero context instead of uniform weights over padded slots.
        let attn = softmax(scores, 3) * valid_4; // [B, H, 1, T]
        let ctx = attn.matmul(v).reshape([batch, self.d_model]);
        let q_flat = q.reshape([batch, self.d_model]);
        let h = q_flat + self.out_proj.forward(ctx);
        let ff = h.clone() + self.ff1.forward(silu(self.ff0.forward(h)));
        self.rqs_head.forward(ff).mul_scalar(0.1).reshape([
            batch,
            out_part,
            rqs_params_per_dim(self.n_bins),
        ])
    }

    /// Exact forward transform `(u, tokens, mask) -> (z, log_det: [B])`.
    pub fn forward(
        &self,
        u: Tensor<2>,
        tokens: Tensor<3>,
        mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let [batch, dim] = u.dims();
        let u_a = u.clone().slice([0..batch, 0..self.dim_a]);
        let u_b = u.slice([0..batch, self.dim_a..dim]);
        let (keep, trans) = if self.swap { (u_b, u_a) } else { (u_a, u_b) };
        let out_part = trans.dims()[1];
        let raw = self.condition_raw(keep.clone(), tokens, mask, out_part);
        let (y_trans, ld) = rqs_forward_burn(trans, raw, self.n_bins, self.bound);
        let out = if self.swap {
            Tensor::cat(vec![y_trans, keep], 1)
        } else {
            Tensor::cat(vec![keep, y_trans], 1)
        };
        (out, ld.sum_dim(1).squeeze_dim::<1>(1))
    }

    /// Exact inverse transform `(z, tokens, mask) -> (u, log_det_inv: [B])`.
    pub fn inverse(
        &self,
        z: Tensor<2>,
        tokens: Tensor<3>,
        mask: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let [batch, dim] = z.dims();
        let z_a = z.clone().slice([0..batch, 0..self.dim_a]);
        let z_b = z.slice([0..batch, self.dim_a..dim]);
        let (keep, trans) = if self.swap { (z_b, z_a) } else { (z_a, z_b) };
        let out_part = trans.dims()[1];
        let raw = self.condition_raw(keep.clone(), tokens, mask, out_part);
        let (u_trans, ld_inv) = rqs_inverse_burn(trans, raw, self.n_bins, self.bound);
        let out = if self.swap {
            Tensor::cat(vec![u_trans, keep], 1)
        } else {
            Tensor::cat(vec![keep, u_trans], 1)
        };
        (out, ld_inv.sum_dim(1).squeeze_dim::<1>(1))
    }
}

/// Complete `Jet` Coupling-ViT normalizing flow (`ArtifactCapability::NormalizedPosterior`).
#[derive(Module, Debug)]
pub struct JetCouplingFlow {
    blocks: Vec<JetCouplingBlock>,
    base: ConditionalBaseHead,
}

impl JetCouplingFlow {
    /// Statistical capability: strictly `NormalizedPosterior`.
    #[must_use]
    pub const fn capability() -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Construct a [`JetCouplingFlow`] on `device`.
    pub fn new(cfg: &JetCouplingConfig, device: &Device) -> Self {
        let blocks = (0..cfg.n_blocks)
            .map(|i| {
                JetCouplingBlock::new(
                    cfg.dim,
                    cfg.token_dim,
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.n_bins,
                    cfg.bound,
                    i % 2 == 1,
                    device,
                )
            })
            .collect();
        let base = ConditionalBaseHead::new(
            cfg.token_dim,
            cfg.dim,
            cfg.n_components.max(1),
            cfg.d_model.clamp(16, 128),
            cfg.base_df,
            device,
        );
        Self { blocks, base }
    }

    fn unpack_rep(rep: &ConditioningRep) -> (Tensor<3>, Tensor<2>) {
        match rep {
            ConditioningRep::TokenSequence { tokens, mask } => (tokens.clone(), mask.clone()),
            ConditioningRep::DenseSummary(s) => {
                let [batch, d] = s.dims();
                let mask = Tensor::<2>::ones([batch, 1], &s.device());
                (s.clone().reshape([batch, 1, d]), mask)
            }
        }
    }

    fn pooled_base_cond(tokens: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let [batch, seq_len, d] = tokens.dims();
        let valid_bool = mask.greater_scalar(0.0);
        let valid_3 = valid_bool
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, d]);
        let zeros = Tensor::<3>::zeros([batch, seq_len, d], &tokens.device());
        let tokens_clean = tokens.mask_where(valid_3.bool_not(), zeros);
        let counts = valid_bool
            .float()
            .sum_dim(1)
            .clamp_min(1.0)
            .unsqueeze_dim::<3>(2)
            .expand([batch, 1, d]);
        (tokens_clean.sum_dim(1) / counts).squeeze_dim::<2>(1)
    }

    /// Exact forward flow `(u, rep) -> (z, log_det: [B])`.
    pub fn forward_flow(&self, u: Tensor<2>, rep: &ConditioningRep) -> (Tensor<2>, Tensor<1>) {
        let (tokens, mask) = Self::unpack_rep(rep);
        let [batch, _] = u.dims();
        let mut x = u;
        let mut total_ld = Tensor::<1>::zeros([batch], &x.device());
        for blk in &self.blocks {
            let (nx, ld) = blk.forward(x, tokens.clone(), mask.clone());
            x = nx;
            total_ld = total_ld + ld;
        }
        (x, total_ld)
    }

    /// Exact inverse flow `(z, rep) -> (u, log_det_inv: [B])`.
    pub fn inverse_flow(&self, z: Tensor<2>, rep: &ConditioningRep) -> (Tensor<2>, Tensor<1>) {
        let (tokens, mask) = Self::unpack_rep(rep);
        let [batch, _] = z.dims();
        let mut x = z;
        let mut total_ld = Tensor::<1>::zeros([batch], &x.device());
        for blk in self.blocks.iter().rev() {
            let (nx, ld) = blk.inverse(x, tokens.clone(), mask.clone());
            x = nx;
            total_ld = total_ld + ld;
        }
        (x, total_ld)
    }

    /// Exact normalized `log q(u | rep)`.
    pub fn log_prob_u(&self, u: Tensor<2>, rep: &ConditioningRep) -> Tensor<1> {
        let (tokens, mask) = Self::unpack_rep(rep);
        let (z, ld) = self.forward_flow(u, rep);
        let cond_pool = Self::pooled_base_cond(tokens, mask);
        self.base.log_prob(z, cond_pool) + ld
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn jet_coupling_vit_is_invertible_and_batch_composition_invariant() {
        assert_eq!(
            JetCouplingFlow::capability(),
            ArtifactCapability::NormalizedPosterior
        );
        let cfg = JetCouplingConfig {
            dim: 6,
            token_dim: 8,
            d_model: 32,
            n_heads: 4,
            n_blocks: 4,
            n_bins: 8,
            bound: 5.0,
            n_components: 4,
            base_df: Some(7.0),
        };
        let dev = Device::default();
        let model = JetCouplingFlow::new(&cfg, &dev);

        let batch = 6_usize;
        let seq_len = 10_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4A45_5401, 0);
        let u_v: Vec<f32> = (0..batch * cfg.dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let tok_v: Vec<f32> = (0..batch * seq_len * cfg.token_dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let mut mask_v = vec![0.0_f32; batch * seq_len];
        for b in 0..batch {
            let valid = (b % seq_len).max(2);
            for t in 0..valid {
                mask_v[b * seq_len + t] = 1.0;
            }
        }

        let u_b = Tensor::<1>::from_floats(u_v.as_slice(), &dev).reshape([batch, cfg.dim]);
        let tok_b = Tensor::<1>::from_floats(tok_v.as_slice(), &dev).reshape([
            batch,
            seq_len,
            cfg.token_dim,
        ]);
        let mask_b = Tensor::<1>::from_floats(mask_v.as_slice(), &dev).reshape([batch, seq_len]);
        let rep_b = ConditioningRep::TokenSequence {
            tokens: tok_b.clone(),
            mask: mask_b.clone(),
        };

        // Exact forward/inverse roundtrip
        let (z_b, ld_f) = model.forward_flow(u_b.clone(), &rep_b);
        let (u_rt, ld_i) = model.inverse_flow(z_b, &rep_b);
        let u_rt_v: Vec<f32> = u_rt.into_data().try_to_vec().unwrap();
        let ld_sum: Vec<f32> = (ld_f + ld_i).into_data().try_to_vec().unwrap();
        for i in 0..u_v.len() {
            assert!(
                (u_rt_v[i] - u_v[i]).abs() < 1e-3,
                "Jet roundtrip mismatch at {i}"
            );
        }
        for &s in &ld_sum {
            assert!(s.abs() < 1e-3, "Jet log_det mismatch: {s}");
        }

        // Strict batch-composition invariance (`B=1` vs `B=6`)
        let lp_batch: Vec<f32> = model
            .log_prob_u(u_b, &rep_b)
            .into_data()
            .try_to_vec()
            .unwrap();
        let u_0 = Tensor::<1>::from_floats(&u_v[..cfg.dim], &dev).reshape([1, cfg.dim]);
        let tok_0 = Tensor::<1>::from_floats(&tok_v[..seq_len * cfg.token_dim], &dev).reshape([
            1,
            seq_len,
            cfg.token_dim,
        ]);
        let mask_0 = Tensor::<1>::from_floats(&mask_v[..seq_len], &dev).reshape([1, seq_len]);
        let lp_single: Vec<f32> = model
            .log_prob_u(
                u_0,
                &ConditioningRep::TokenSequence {
                    tokens: tok_0,
                    mask: mask_0,
                },
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            (lp_batch[0] - lp_single[0]).abs() < 1e-4,
            "Jet batch-composition invariance failed: {} vs {}",
            lp_batch[0],
            lp_single[0]
        );

        // Masked padding replacement (including NaN / 1e30) and all-masked rows must not leak.
        let mut tok_corrupt = tok_v[..seq_len * cfg.token_dim].to_vec();
        let mut mask_partial = vec![0.0_f32; seq_len];
        for slot in mask_partial.iter_mut().take(3) {
            *slot = 1.0;
        }
        let mut tok_clean = tok_corrupt.clone();
        for t in 3..seq_len {
            for d in 0..cfg.token_dim {
                tok_clean[t * cfg.token_dim + d] = 0.0;
                tok_corrupt[t * cfg.token_dim + d] = if t == 3 { f32::NAN } else { 1e30 };
            }
        }
        let u_one = Tensor::<1>::from_floats(&u_v[..cfg.dim], &dev).reshape([1, cfg.dim]);
        let m_part = Tensor::<1>::from_floats(mask_partial.as_slice(), &dev).reshape([1, seq_len]);
        let lp_clean: Vec<f32> = model
            .log_prob_u(
                u_one.clone(),
                &ConditioningRep::TokenSequence {
                    tokens: Tensor::<1>::from_floats(tok_clean.as_slice(), &dev).reshape([
                        1,
                        seq_len,
                        cfg.token_dim,
                    ]),
                    mask: m_part.clone(),
                },
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let lp_corrupt: Vec<f32> = model
            .log_prob_u(
                u_one.clone(),
                &ConditioningRep::TokenSequence {
                    tokens: Tensor::<1>::from_floats(tok_corrupt.as_slice(), &dev).reshape([
                        1,
                        seq_len,
                        cfg.token_dim,
                    ]),
                    mask: m_part,
                },
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            lp_clean[0].is_finite() && (lp_clean[0] - lp_corrupt[0]).abs() < 1e-6,
            "masked tokens contaminated Jet output: clean={} corrupt={}",
            lp_clean[0],
            lp_corrupt[0]
        );

        let all_zero_mask = Tensor::<2>::zeros([1, seq_len], &dev);
        let lp_all_masked_clean: Vec<f32> = model
            .log_prob_u(
                u_one.clone(),
                &ConditioningRep::TokenSequence {
                    tokens: Tensor::<1>::from_floats(tok_clean.as_slice(), &dev).reshape([
                        1,
                        seq_len,
                        cfg.token_dim,
                    ]),
                    mask: all_zero_mask.clone(),
                },
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let lp_all_masked_corrupt: Vec<f32> = model
            .log_prob_u(
                u_one,
                &ConditioningRep::TokenSequence {
                    tokens: Tensor::<1>::from_floats(tok_corrupt.as_slice(), &dev).reshape([
                        1,
                        seq_len,
                        cfg.token_dim,
                    ]),
                    mask: all_zero_mask,
                },
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            lp_all_masked_clean[0].is_finite()
                && (lp_all_masked_clean[0] - lp_all_masked_corrupt[0]).abs() < 1e-6,
            "all-masked row leaked padding: {} vs {}",
            lp_all_masked_clean[0],
            lp_all_masked_corrupt[0]
        );
    }
}
