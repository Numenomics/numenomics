//! Mask-Invariant Token Encoder (`MaskInvariantTokenEncoder`) for missing observations
//! (`missing_obs_mcar`, `missing_obs_block`) and arbitrary conditioning queries `p(z_T | z_C)`.
//!
//! Mirrors `NumenomicsPlan.SbiMaskCondRef`:
//! - Unobserved coordinates (`obs_mask == false`) are overwritten with `0.0` via boolean
//!   `mask_fill` BEFORE any linear layer or reduction (`maskedDot_invariant_on_missing`).
//! - Masked mean pooling divides strictly by `max(sum(obs_mask), 1.0)` and zeroes out
//!   contributions from masked tokens (`maskedPool_invariant_on_missing`), guaranteeing exact
//!   invariance under arbitrary corruption (`NaN`, `±inf`, `±1e30`) of unobserved entries.

use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use serde::{Deserialize, Serialize};

/// Configuration for [`MaskInvariantTokenEncoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskEncoderConfig {
    /// Total number of joint/observation coordinate slots `D >= 1`.
    pub num_slots: usize,
    /// Per-token embedding width `d_model >= 4`.
    pub token_dim: usize,
    /// Output summary conditioning dimension `d_out >= 1`.
    pub out_dim: usize,
}

impl Default for MaskEncoderConfig {
    fn default() -> Self {
        Self {
            num_slots: 16,
            token_dim: 32,
            out_dim: 32,
        }
    }
}

/// Pure-Burn mask-invariant coordinate-token encoder producing a fixed `[B, out_dim]` summary
/// strictly invariant to values stored at unobserved (`obs_mask == false`) coordinates.
#[derive(Module, Debug)]
pub struct MaskInvariantTokenEncoder {
    /// Learned per-slot coordinate embeddings `[num_slots, token_dim]`.
    slot_embed: Param<Tensor<2>>,
    /// Value+mask projection `[2 -> token_dim]`.
    val_proj: Linear,
    /// Token refinement MLP `[token_dim -> token_dim]`.
    token_mlp: Linear,
    /// Pooled summary head `[token_dim + 1 -> out_dim]` (includes observed fraction).
    out_proj: Linear,
    num_slots: usize,
    token_dim: usize,
}

impl MaskInvariantTokenEncoder {
    /// Construct a new [`MaskInvariantTokenEncoder`].
    ///
    /// # Panics
    /// Panics if `cfg.num_slots == 0`, `cfg.token_dim == 0`, or `cfg.out_dim == 0`.
    #[must_use]
    pub fn new(cfg: &MaskEncoderConfig, device: &Device) -> Self {
        assert!(cfg.num_slots >= 1, "num_slots must be >= 1");
        assert!(cfg.token_dim >= 1, "token_dim must be >= 1");
        assert!(cfg.out_dim >= 1, "out_dim must be >= 1");
        let mut emb_init = vec![0.0_f32; cfg.num_slots * cfg.token_dim];
        for s in 0..cfg.num_slots {
            for k in 0..cfg.token_dim {
                let angle = ((s * 19 + k * 7 + 1) as f32) * 0.23;
                emb_init[s * cfg.token_dim + k] = 0.2 * angle.sin();
            }
        }
        let slot_embed = Param::from_tensor(
            Tensor::<1>::from_floats(emb_init.as_slice(), device)
                .reshape([cfg.num_slots, cfg.token_dim]),
        );
        let val_proj = LinearConfig::new(2, cfg.token_dim).init(device);
        let token_mlp = LinearConfig::new(cfg.token_dim, cfg.token_dim).init(device);
        let out_proj = LinearConfig::new(cfg.token_dim + 1, cfg.out_dim).init(device);
        Self {
            slot_embed,
            val_proj,
            token_mlp,
            out_proj,
            num_slots: cfg.num_slots,
            token_dim: cfg.token_dim,
        }
    }

    /// Encode `(values: [B, num_slots], obs_mask: [B, num_slots])` into `[B, out_dim]`.
    ///
    /// `obs_mask[b, j] == true` means coordinate `j` is observed; `false` entries are strictly
    /// zeroed via `mask_fill` before any arithmetic so `NaN`/`±inf` in unobserved slots cannot
    /// contaminate outputs or gradients. Observed entries (`obs_mask[b, j] == true`) are assumed
    /// finite and propagate directly without silent zeroing.
    ///
    /// # Panics
    /// Panics if `values` or `obs_mask` dimensions do not match `[B, self.num_slots]`.
    #[must_use]
    pub fn forward(&self, values: Tensor<2>, obs_mask: Tensor<2, Bool>) -> Tensor<2> {
        let [batch, d] = values.dims();
        assert_eq!(d, self.num_slots, "MaskInvariantTokenEncoder slot mismatch");
        assert_eq!(obs_mask.dims(), [batch, d], "obs_mask shape mismatch");

        let missing = obs_mask.clone().bool_not();
        // Exact maskedDot_invariant_on_missing: overwrite missing slots before any linear op
        let clean_vals = values.mask_fill(missing.clone(), 0.0);
        let mask_f = obs_mask.float(); // 1.0 where observed, 0.0 where missing

        // Per-token features [B, D, 2] -> [B * D, 2]
        let feat = Tensor::cat(
            vec![
                clean_vals.unsqueeze_dim::<3>(2),
                mask_f.clone().unsqueeze_dim::<3>(2),
            ],
            2,
        )
        .reshape([batch * d, 2]);
        let val_emb = self
            .val_proj
            .forward(feat)
            .reshape([batch, d, self.token_dim]);
        let slot_e = self
            .slot_embed
            .val()
            .unsqueeze_dim::<3>(0)
            .expand([batch, d, self.token_dim]);
        let tok_in = silu(val_emb + slot_e).reshape([batch * d, self.token_dim]);
        let tok = silu(self.token_mlp.forward(tok_in)).reshape([batch, d, self.token_dim]);

        // Exact maskedPool_invariant_on_missing: zero masked tokens and divide by max(count, 1)
        let missing_3d = missing
            .unsqueeze_dim::<3>(2)
            .expand([batch, d, self.token_dim]);
        let tok_masked = tok.mask_fill(missing_3d, 0.0);
        let sum_tok = tok_masked.sum_dim(1).squeeze_dim::<2>(1); // [B, token_dim]
        let obs_count = mask_f.sum_dim(1); // [B, 1]
        let denom = obs_count.clone().clamp_min(1.0);
        let mean_tok = sum_tok / denom;
        let obs_frac = obs_count / (d as f32);

        let pooled = Tensor::cat(vec![mean_tok, obs_frac], 1);
        self.out_proj.forward(pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_encoder_is_bit_invariant_to_nan_inf_and_extreme_missing_corruption() {
        let dev = Device::default();
        let cfg = MaskEncoderConfig {
            num_slots: 6,
            token_dim: 12,
            out_dim: 8,
        };
        let enc = MaskInvariantTokenEncoder::new(&cfg, &dev);

        let mask_data = [
            true, false, true, false, true, false, // row 0: half missing
            false, false, false, false, false, false, // row 1: all missing (safe 0/1)
        ];
        let obs_mask =
            Tensor::<1, Bool>::from_bool(TensorData::from(mask_data), &dev).reshape([2, 6]);

        let clean_vals = Tensor::<1>::from_floats(
            [
                0.5_f32, 0.0, -0.3, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
            .as_slice(),
            &dev,
        )
        .reshape([2, 6]);
        let corrupt_vals = Tensor::<1>::from_floats(
            [
                0.5_f32,
                f32::NAN,
                -0.3,
                f32::INFINITY,
                1.2,
                -1e30,
                f32::NAN,
                f32::NEG_INFINITY,
                1e30,
                f32::NAN,
                f32::INFINITY,
                -1e25,
            ]
            .as_slice(),
            &dev,
        )
        .reshape([2, 6]);

        let out_clean: Vec<f32> = enc
            .forward(clean_vals, obs_mask.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        let out_corrupt: Vec<f32> = enc
            .forward(corrupt_vals, obs_mask)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_eq!(out_clean.len(), 16);
        assert!(out_clean.iter().all(|v| v.is_finite()));
        assert_eq!(out_clean, out_corrupt);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn mask_encoder_invariance_runs_on_wgpu() {
        let dev = Device::default();
        let cfg = MaskEncoderConfig {
            num_slots: 6,
            token_dim: 12,
            out_dim: 8,
        };
        let enc = MaskInvariantTokenEncoder::new(&cfg, &dev);
        let mask_data = [true, false, true, false, true, false];
        let obs_mask =
            Tensor::<1, Bool>::from_bool(TensorData::from(mask_data), &dev).reshape([1, 6]);
        let clean = Tensor::<1>::from_floats([0.5_f32, 0.0, -0.3, 0.0, 1.2, 0.0].as_slice(), &dev)
            .reshape([1, 6]);
        let corrupt = Tensor::<1>::from_floats(
            [0.5_f32, f32::NAN, -0.3, f32::INFINITY, 1.2, -1e20].as_slice(),
            &dev,
        )
        .reshape([1, 6]);
        let a: Vec<f32> = enc
            .forward(clean, obs_mask.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        let b: Vec<f32> = enc
            .forward(corrupt, obs_mask)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(a.iter().all(|v| v.is_finite()));
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}
