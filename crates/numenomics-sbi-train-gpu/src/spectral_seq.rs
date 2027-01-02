//! Masked 1D Spectral Conv + `FNSE` lag-channel + Sliding-Window Attention `SWA(w, 4)` sequence
//! encoder (`SpectralSequenceEncoder`) for variable-length time-series and spectral inverse tasks
//! (e.g., `frontier_damped_spectral_24d`, `holdout_ricker_chaotic_ts`).
//!
//! Architectural invariants:
//! - **Length-normalized real DFT features (zero complex tensors):** Computes real cosine/sine
//!   projections over valid unmasked timesteps at fixed Nyquist grid frequencies
//!   `omega_k = pi * (k + 1) / K`, normalized by `1 / sqrt(max(L_valid, 1))`, emitting smooth
//!   log-power `ln(1 + C_k^2 + S_k^2)` and stabilized unit phase `(C_k, S_k) / sqrt(C_k^2 + S_k^2 + 1e-6)`
//!   so bucket padding never shifts spectral amplitudes.
//! - **`FNSE` lag channels (`arXiv:2411.02728`):** Optionally augments `[y_t]` with
//!   `[y_t - y_{t-1}, y_t * y_{t-1}]`, strictly zeroed at `t = 0` and padding/gap boundaries.
//! - **`SWA(w, 4)` (`arXiv:2608.28444`):** Prepends `n_sinks` (default `4`) learned global sink
//!   tokens always attendable by every valid query alongside the local symmetric window
//!   `|t - s| <= w / 2`. Disallowed keys are masked with exact boolean `mask_fill(-inf)` before
//!   softmax and padded query outputs are zeroed after attention, guaranteeing exact length-bucket
//!   padding invariance and finite outputs on empty (`sum(mask) == 0`) sequences.
//! - **Finite-input sanitization policy:** Any masked timestep (`mask <= 0` or non-finite `mask`)
//!   AND any valid timestep containing a non-finite (`NaN` / `±Inf`) channel is zeroed and
//!   treated as masked out before DFT, lag channels, convolutions, and attention so corrupt
//!   observations cannot poison outputs or propagate into padded positions.
//! - **Optimizer routing hygiene:** `Conv1d` fields (`conv0`, `conv1`) and `sink_tokens` are
//!   routed strictly to [`crate::optimizers::ParamGroupKind::ScalarOrHead`].

use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig1d};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::artifact_v1::NamedTensorBlob;
use serde::{Deserialize, Serialize};

/// Configuration for [`SpectralSequenceEncoder`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectralSequenceConfig {
    /// Per-timestep input channel count `C >= 1`.
    pub input_channels: usize,
    /// Internal sequence model width `D_model` (divisible by `n_heads`).
    pub d_model: usize,
    /// Number of attention heads in `SWA(w, n_sinks)` (`>= 1`).
    pub n_heads: usize,
    /// Odd 1D convolution kernel size (`>= 1`, odd, default `5`).
    pub kernel_size: usize,
    /// Symmetric local attention window width `w >= 1` (`|t - s| <= w / 2`, default `16`).
    pub window_size: usize,
    /// Number of learned global sink tokens prepended to K/V (`>= 1`, default `4`).
    pub n_sinks: usize,
    /// Number of fixed Nyquist-grid real DFT frequency bins `K >= 1` (default `16`).
    pub n_freq_bins: usize,
    /// Compact pooled summary output dimension (`>= 1`).
    pub embed_dim: usize,
    /// Whether to prepend `FNSE` lag channels `[y_t, y_t - y_{t-1}, y_t * y_{t-1}]` (`true` default).
    pub use_fnse_lags: bool,
}

impl Default for SpectralSequenceConfig {
    fn default() -> Self {
        Self {
            input_channels: 1,
            d_model: 64,
            n_heads: 4,
            kernel_size: 5,
            window_size: 16,
            n_sinks: 4,
            n_freq_bins: 16,
            embed_dim: 32,
            use_fnse_lags: true,
        }
    }
}

/// Masked 1D Spectral Conv + `FNSE` lag-channel + `SWA(w, 4)` sequence encoder.
#[derive(Module, Debug)]
pub struct SpectralSequenceEncoder {
    conv0: Conv1d,
    conv1: Conv1d,
    sink_tokens: Param<Tensor<3>>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    rho0: Linear,
    rho1: Linear,
    input_channels: usize,
    d_model: usize,
    n_heads: usize,
    window_half: usize,
    n_sinks: usize,
    n_freq_bins: usize,
    use_fnse_lags: bool,
}

impl SpectralSequenceEncoder {
    /// Initialize encoder on `device`.
    ///
    /// # Panics
    /// Panics if any structural dimension is zero, `d_model % n_heads != 0`, or `kernel_size` is even.
    pub fn new(cfg: &SpectralSequenceConfig, device: &Device) -> Self {
        assert!(cfg.input_channels >= 1, "input_channels must be >= 1");
        assert!(cfg.d_model >= 1, "d_model must be >= 1");
        assert!(cfg.n_heads >= 1, "n_heads must be >= 1");
        assert_eq!(
            cfg.d_model % cfg.n_heads,
            0,
            "d_model must be divisible by n_heads"
        );
        assert!(
            cfg.kernel_size >= 1 && cfg.kernel_size % 2 == 1,
            "kernel_size must be a positive odd integer"
        );
        assert!(cfg.window_size >= 1, "window_size must be >= 1");
        assert!(cfg.n_sinks >= 1, "n_sinks must be >= 1");
        assert!(cfg.n_freq_bins >= 1, "n_freq_bins must be >= 1");
        assert!(cfg.embed_dim >= 1, "embed_dim must be >= 1");

        let in_ch = if cfg.use_fnse_lags {
            cfg.input_channels * 3
        } else {
            cfg.input_channels
        };
        let pad = cfg.kernel_size / 2;
        let conv0 = Conv1dConfig::new(in_ch, cfg.d_model, cfg.kernel_size)
            .with_padding(PaddingConfig1d::Explicit(pad, pad))
            .init(device);
        let conv1 = Conv1dConfig::new(cfg.d_model, cfg.d_model, cfg.kernel_size)
            .with_padding(PaddingConfig1d::Explicit(pad, pad))
            .init(device);

        // Deterministic small distinct sink token initialization `[1, n_sinks, d_model]`
        let mut sink_init = Vec::with_capacity(cfg.n_sinks * cfg.d_model);
        for s in 0..cfg.n_sinks {
            for d in 0..cfg.d_model {
                let phase = ((s + 1) * (d + 3)) as f64 * 0.37;
                sink_init.push((0.02 * phase.sin()) as f32);
            }
        }
        let sink_tokens = Param::from_tensor(
            Tensor::<1>::from_floats(sink_init.as_slice(), device).reshape([
                1,
                cfg.n_sinks,
                cfg.d_model,
            ]),
        );

        let d = cfg.d_model;
        let spectral_dim = 3 * cfg.input_channels * cfg.n_freq_bins;
        let pooled_dim = 3 * d + spectral_dim + 2;

        Self {
            conv0,
            conv1,
            sink_tokens,
            q_proj: LinearConfig::new(d, d).init(device),
            k_proj: LinearConfig::new(d, d).init(device),
            v_proj: LinearConfig::new(d, d).init(device),
            out_proj: LinearConfig::new(d, d).init(device),
            rho0: LinearConfig::new(pooled_dim, d).init(device),
            rho1: LinearConfig::new(d, cfg.embed_dim).init(device),
            input_channels: cfg.input_channels,
            d_model: d,
            n_heads: cfg.n_heads,
            window_half: cfg.window_size / 2,
            n_sinks: cfg.n_sinks,
            n_freq_bins: cfg.n_freq_bins,
            use_fnse_lags: cfg.use_fnse_lags,
        }
    }

    fn sanitize_inputs(&self, seq: Tensor<3>, mask: Tensor<2>) -> (Tensor<3>, Tensor<2>) {
        let [batch, seq_len, channels] = seq.dims();
        assert!(
            seq_len >= 1,
            "SpectralSequenceEncoder requires seq_len >= 1"
        );
        assert_eq!(
            channels, self.input_channels,
            "SpectralSequenceEncoder input channel mismatch"
        );
        assert_eq!(
            mask.dims(),
            [batch, seq_len],
            "SpectralSequenceEncoder mask shape mismatch"
        );
        let mask_finite = mask
            .clone()
            .is_nan()
            .bool_not()
            .bool_and(mask.clone().is_inf().bool_not());
        let mask_pos = mask.greater_scalar(0.0).bool_and(mask_finite);
        let seq_finite = seq
            .clone()
            .is_nan()
            .bool_not()
            .bool_and(seq.clone().is_inf().bool_not());
        // Any timestep with any non-finite channel is treated as masked out.
        let step_finite = seq_finite
            .clone()
            .float()
            .min_dim(2)
            .squeeze_dim::<2>(2)
            .greater_scalar(0.5);
        let valid_bool = mask_pos.bool_and(step_finite);
        let valid_3 = valid_bool
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, channels])
            .bool_and(seq_finite);
        let zeros = Tensor::<3>::zeros([batch, seq_len, channels], &seq.device());
        let seq_clean = seq.mask_where(valid_3.bool_not(), zeros);
        (seq_clean, valid_bool.float())
    }

    /// Compute length-normalized real DFT spectral features `[B, 3 * C * n_freq_bins]`
    /// (`[ln(1 + C_k^2 + S_k^2), C_k / sqrt(C_k^2 + S_k^2 + 1e-6), S_k / sqrt(C_k^2 + S_k^2 + 1e-6)]`)
    /// strictly over valid unmasked timesteps.
    #[must_use]
    pub fn spectral_features(&self, seq: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let (seq_clean, valid_f) = self.sanitize_inputs(seq, mask);
        self.spectral_features_clean(&seq_clean, &valid_f)
    }

    fn spectral_features_clean(&self, seq_clean: &Tensor<3>, valid_f: &Tensor<2>) -> Tensor<2> {
        let [batch, seq_len, channels] = seq_clean.dims();
        let dev = seq_clean.device();
        let k_bins = self.n_freq_bins;

        // Fixed Nyquist-grid frequencies independent of bucket length L
        let mut cos_v = Vec::with_capacity(seq_len * k_bins);
        let mut sin_v = Vec::with_capacity(seq_len * k_bins);
        for t in 0..seq_len {
            let tf = t as f64;
            for k in 0..k_bins {
                let omega = std::f64::consts::PI * ((k + 1) as f64) / (k_bins as f64);
                let angle = omega * tf;
                cos_v.push(angle.cos() as f32);
                sin_v.push(angle.sin() as f32);
            }
        }
        let cos_mat = Tensor::<1>::from_floats(cos_v.as_slice(), &dev)
            .reshape([1, seq_len, k_bins])
            .expand([batch, seq_len, k_bins]);
        let sin_mat = Tensor::<1>::from_floats(sin_v.as_slice(), &dev)
            .reshape([1, seq_len, k_bins])
            .expand([batch, seq_len, k_bins]);

        let raw_counts = valid_f.clone().sum_dim(1); // [B, 1]
        let has_any = raw_counts.clone().greater_scalar(0.0).float(); // [B, 1]
        let inv_sqrt_l = raw_counts
            .clamp_min(1.0)
            .sqrt()
            .recip()
            .unsqueeze_dim::<3>(2)
            .expand([batch, channels, k_bins]);
        let has_any_3 = has_any
            .unsqueeze_dim::<3>(2)
            .expand([batch, channels, k_bins]);

        // seq_clean is already zeroed at masked slots -> [B, C, L] x [B, L, K] -> [B, C, K]
        let y_cl = seq_clean.clone().swap_dims(1, 2);
        let ck = y_cl.clone().matmul(cos_mat) * inv_sqrt_l.clone();
        let sk = y_cl.matmul(sin_mat) * inv_sqrt_l;

        let power = ck.clone() * ck.clone() + sk.clone() * sk.clone();
        let log_power = power.clone().add_scalar(1.0).log() * has_any_3.clone();
        let amp = power.add_scalar(1e-6).sqrt();
        let unit_cos = (ck / amp.clone()) * has_any_3.clone();
        let unit_sin = (sk / amp) * has_any_3;

        let n_feat = channels * k_bins;
        Tensor::cat(
            vec![
                log_power.reshape([batch, n_feat]),
                unit_cos.reshape([batch, n_feat]),
                unit_sin.reshape([batch, n_feat]),
            ],
            1,
        )
    }

    /// Encode masked variable-length sequence `(seq: [B, L, C], mask: [B, L])` into per-timestep
    /// contextual tokens `[B, L, d_model]` via optional `FNSE` lag channels, masked `Conv1d`, and
    /// `SWA(w, n_sinks)`. Padded query slots are guaranteed exact `0.0`.
    #[must_use]
    pub fn encode_tokens(&self, seq: Tensor<3>, mask: Tensor<2>) -> Tensor<3> {
        let (seq_clean, valid_f) = self.sanitize_inputs(seq, mask);
        self.encode_tokens_clean(&seq_clean, &valid_f)
    }

    fn encode_tokens_clean(&self, seq_clean: &Tensor<3>, valid_f: &Tensor<2>) -> Tensor<3> {
        let [batch, seq_len, channels] = seq_clean.dims();
        let dev = seq_clean.device();

        let conv_in = if self.use_fnse_lags {
            let (y_prev, m_prev) = if seq_len > 1 {
                let z_y = Tensor::<3>::zeros([batch, 1, channels], &dev);
                let z_m = Tensor::<2>::zeros([batch, 1], &dev);
                let yp = Tensor::cat(
                    vec![
                        z_y,
                        seq_clean
                            .clone()
                            .slice([0..batch, 0..(seq_len - 1), 0..channels]),
                    ],
                    1,
                );
                let mp = Tensor::cat(
                    vec![z_m, valid_f.clone().slice([0..batch, 0..(seq_len - 1)])],
                    1,
                );
                (yp, mp)
            } else {
                (
                    Tensor::<3>::zeros([batch, 1, channels], &dev),
                    Tensor::<2>::zeros([batch, 1], &dev),
                )
            };
            let pair_valid = (valid_f.clone() * m_prev)
                .unsqueeze_dim::<3>(2)
                .expand([batch, seq_len, channels]);
            let lag_diff = (seq_clean.clone() - y_prev.clone()) * pair_valid.clone();
            let lag_prod = (seq_clean.clone() * y_prev) * pair_valid;
            Tensor::cat(vec![seq_clean.clone(), lag_diff, lag_prod], 2)
        } else {
            seq_clean.clone()
        };

        let mask3_d = valid_f
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, self.d_model]);

        // Masked 1D spectral convolutions (zeroing padded outputs after every conv preserves
        // exact bucket-padding invariance even when conv biases are non-zero).
        let h0 =
            silu(self.conv0.forward(conv_in.swap_dims(1, 2)).swap_dims(1, 2)) * mask3_d.clone();
        let h = silu(self.conv1.forward(h0.swap_dims(1, 2)).swap_dims(1, 2)) * mask3_d.clone();

        // SWA(w, n_sinks): prepend learned global sink tokens to K/V
        let total_k = self.n_sinks + seq_len;
        let sinks = self
            .sink_tokens
            .val()
            .expand([batch, self.n_sinks, self.d_model]);
        let kv_in = Tensor::cat(vec![sinks, h.clone()], 1); // [B, n_sinks + L, D]

        let h_dim = self.d_model / self.n_heads;
        let scale = 1.0 / (h_dim as f32).sqrt();

        let q = self
            .q_proj
            .forward(h.clone())
            .reshape([batch, seq_len, self.n_heads, h_dim])
            .swap_dims(1, 2); // [B, H, L, d_h]
        let k = self
            .k_proj
            .forward(kv_in.clone())
            .reshape([batch, total_k, self.n_heads, h_dim])
            .swap_dims(1, 2); // [B, H, n_sinks + L, d_h]
        let v = self
            .v_proj
            .forward(kv_in)
            .reshape([batch, total_k, self.n_heads, h_dim])
            .swap_dims(1, 2);

        // Static sliding-window mask: global sinks [0..n_sinks] are always allowed; local keys
        // s in 0..L are allowed iff |t - s| <= window_half.
        let mut win_v = vec![0.0_f32; seq_len * total_k];
        for t in 0..seq_len {
            let row = t * total_k;
            for s in 0..self.n_sinks {
                win_v[row + s] = 1.0;
            }
            for s in 0..seq_len {
                if t.abs_diff(s) <= self.window_half {
                    win_v[row + self.n_sinks + s] = 1.0;
                }
            }
        }
        let win_mask = Tensor::<1>::from_floats(win_v.as_slice(), &dev)
            .reshape([1, 1, seq_len, total_k])
            .expand([batch, 1, seq_len, total_k]);

        // Key validity mask: sinks are always valid (1.0), sequence keys use valid_f
        let sink_valid = Tensor::<2>::ones([batch, self.n_sinks], &dev);
        let key_valid = Tensor::cat(vec![sink_valid, valid_f.clone()], 1)
            .reshape([batch, 1, 1, total_k])
            .expand([batch, 1, seq_len, total_k]);

        let allowed = (win_mask * key_valid).expand([batch, self.n_heads, seq_len, total_k]);
        let disallowed_bool = allowed.clone().lower_equal_elem(0.5);

        // Every row has at least `n_sinks >= 1` allowed keys so `-inf` masking never yields NaN.
        let logits = q
            .matmul(k.swap_dims(2, 3))
            .mul_scalar(scale)
            .mask_fill(disallowed_bool, f32::NEG_INFINITY);
        let attn = softmax(logits, 3) * allowed;
        let ctx = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, seq_len, self.d_model]);

        (h + self.out_proj.forward(ctx)) * mask3_d
    }

    /// Encode a bucketed sequence batch `(seq: [B, L, C], mask: [B, L])` into a fixed-width
    /// summary `[B, embed_dim]` combining `SWA(w, n_sinks)` pooled moments, length-normalized
    /// real DFT features, and `[log(L_valid), 1/sqrt(L_valid)]`.
    #[must_use]
    pub fn forward(&self, seq: Tensor<3>, mask: Tensor<2>) -> Tensor<2> {
        let (seq_clean, valid_f) = self.sanitize_inputs(seq, mask);
        let [batch, seq_len, _] = seq_clean.dims();
        let d = self.d_model;

        let tokens = self.encode_tokens_clean(&seq_clean, &valid_f);
        let spectral = self.spectral_features_clean(&seq_clean, &valid_f);

        let mask3_d = valid_f
            .clone()
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, d]);
        let raw_counts = valid_f.sum_dim(1); // [B, 1]
        let has_any = raw_counts.clone().greater_scalar(0.0).float(); // [B, 1]
        let has_any_d = has_any.clone().expand([batch, d]);
        let counts = raw_counts.clamp_min(1.0);
        let counts3 = counts.clone().unsqueeze_dim::<3>(2).expand([batch, 1, d]);

        let mean =
            (tokens.clone().sum_dim(1) / counts3.clone()).squeeze_dim::<2>(1) * has_any_d.clone();
        let diff = (tokens.clone()
            - mean
                .clone()
                .unsqueeze_dim::<3>(1)
                .expand([batch, seq_len, d]))
            * mask3_d.clone();
        let var = ((diff.clone() * diff).sum_dim(1) / counts3).squeeze_dim::<2>(1);
        let std_safe = var.add_scalar(1e-6).sqrt() * has_any_d.clone();

        // Exact `-inf` boolean masking for max-pooling with explicit empty-row zeroing (no finite sentinel).
        let pad_bool_d = mask3_d.lower_equal_elem(0.5);
        let empty_row_d = has_any
            .clone()
            .lower_equal_elem(0.5)
            .unsqueeze_dim::<3>(2)
            .expand([batch, seq_len, d]);
        let max_in = tokens
            .mask_fill(pad_bool_d, f32::NEG_INFINITY)
            .mask_fill(empty_row_d, 0.0);
        let max_pool = max_in.max_dim(1).squeeze_dim::<2>(1) * has_any_d;

        let log_l = counts.clone().log() * has_any.clone();
        let inv_sqrt_l = counts.sqrt().recip() * has_any;

        let pooled = Tensor::cat(
            vec![mean, std_safe, max_pool, spectral, log_l, inv_sqrt_l],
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

    /// Export backend-free CPU `f64` snapshot for portable `.numsbi/v1` deployment & parity checks.
    #[must_use]
    pub fn export_cpu_snapshot(&self) -> CpuSpectralSequenceSnapshot {
        let extract_lin = |l: &Linear| -> CpuSeqLinear {
            let [in_dim, out_dim] = l.weight.dims();
            let w: Vec<f32> = l.weight.val().into_data().try_to_vec().unwrap();
            let b: Vec<f32> = match &l.bias {
                Some(b) => b.val().into_data().try_to_vec().unwrap(),
                None => vec![0.0_f32; out_dim],
            };
            CpuSeqLinear {
                in_dim,
                out_dim,
                weight: w.into_iter().map(f64::from).collect(),
                bias: b.into_iter().map(f64::from).collect(),
            }
        };
        let extract_conv = |c: &Conv1d| -> CpuSeqConv1d {
            let [out_ch, in_ch, kernel_size] = c.weight.dims();
            let w: Vec<f32> = c.weight.val().into_data().try_to_vec().unwrap();
            let b: Vec<f32> = match &c.bias {
                Some(b) => b.val().into_data().try_to_vec().unwrap(),
                None => vec![0.0_f32; out_ch],
            };
            CpuSeqConv1d {
                in_ch,
                out_ch,
                kernel_size,
                weight: w.into_iter().map(f64::from).collect(),
                bias: b.into_iter().map(f64::from).collect(),
            }
        };
        let sink_tokens: Vec<f64> = self
            .sink_tokens
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        CpuSpectralSequenceSnapshot {
            input_channels: self.input_channels,
            d_model: self.d_model,
            n_heads: self.n_heads,
            window_half: self.window_half,
            n_sinks: self.n_sinks,
            n_freq_bins: self.n_freq_bins,
            embed_dim: self.rho1.weight.dims()[1],
            use_fnse_lags: self.use_fnse_lags,
            conv0: extract_conv(&self.conv0),
            conv1: extract_conv(&self.conv1),
            sink_tokens,
            q_proj: extract_lin(&self.q_proj),
            k_proj: extract_lin(&self.k_proj),
            v_proj: extract_lin(&self.v_proj),
            out_proj: extract_lin(&self.out_proj),
            rho0: extract_lin(&self.rho0),
            rho1: extract_lin(&self.rho1),
        }
    }
}

/// Plain backend-free linear layer snapshot (`y = x W + b`, row-major `[in_dim, out_dim]`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuSeqLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
}

impl CpuSeqLinear {
    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        if self.in_dim != exp_in || self.out_dim != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} dims ({}, {}) != expected ({exp_in}, {exp_out})",
                    self.in_dim, self.out_dim
                ),
            });
        }
        if self.weight.len() != exp_in.saturating_mul(exp_out) || self.bias.len() != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} weight/bias lengths ({}, {}) do not match ({exp_in}, {exp_out})",
                    self.weight.len(),
                    self.bias.len()
                ),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite weight or bias in {label}"),
            });
        }
        Ok(())
    }

    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.bias.clone();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * w;
            }
        }
        out
    }

    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = self.bias.iter().map(|&v| v as f32).collect();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * (w as f32);
            }
        }
        out
    }

    fn push_blobs(&self, prefix: &str, out: &mut Vec<NamedTensorBlob>) {
        out.push(NamedTensorBlob {
            name: format!("{prefix}.weight"),
            shape: vec![self.in_dim, self.out_dim],
            data: self.weight.clone(),
        });
        out.push(NamedTensorBlob {
            name: format!("{prefix}.bias"),
            shape: vec![self.out_dim],
            data: self.bias.clone(),
        });
    }
}

/// Plain backend-free 1D convolution snapshot (`weight: [out_ch, in_ch, kernel_size]`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuSeqConv1d {
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel_size: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
}

impl CpuSeqConv1d {
    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        if self.in_ch != exp_in || self.out_ch != exp_out || self.kernel_size == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} conv dims (in={}, out={}, k={}) != expected ({exp_in}, {exp_out})",
                    self.in_ch, self.out_ch, self.kernel_size
                ),
            });
        }
        let exp_w = exp_out
            .saturating_mul(exp_in)
            .saturating_mul(self.kernel_size);
        if self.weight.len() != exp_w || self.bias.len() != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} conv weight/bias lengths ({}, {}) != ({exp_w}, {exp_out})",
                    self.weight.len(),
                    self.bias.len()
                ),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("non-finite conv weight or bias in {label}"),
            });
        }
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_masked_silu_f64(&self, seq: &[Vec<f64>], valid: &[bool]) -> Vec<Vec<f64>> {
        let len = seq.len();
        let pad = self.kernel_size / 2;
        let mut out = vec![vec![0.0_f64; self.out_ch]; len];
        for t in 0..len {
            if !valid[t] {
                continue;
            }
            for oc in 0..self.out_ch {
                let mut acc = self.bias[oc];
                let w_oc = oc * self.in_ch * self.kernel_size;
                for ic in 0..self.in_ch {
                    let w_ic = w_oc + ic * self.kernel_size;
                    for k in 0..self.kernel_size {
                        let s_idx = (t as isize) + (k as isize) - (pad as isize);
                        if s_idx >= 0 && (s_idx as usize) < len {
                            acc += seq[s_idx as usize][ic] * self.weight[w_ic + k];
                        }
                    }
                }
                out[t][oc] = acc / (1.0 + (-acc).exp());
            }
        }
        out
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_masked_silu_f32(&self, seq: &[Vec<f32>], valid: &[bool]) -> Vec<Vec<f32>> {
        let len = seq.len();
        let pad = self.kernel_size / 2;
        let mut out = vec![vec![0.0_f32; self.out_ch]; len];
        for t in 0..len {
            if !valid[t] {
                continue;
            }
            for oc in 0..self.out_ch {
                let mut acc = self.bias[oc] as f32;
                let w_oc = oc * self.in_ch * self.kernel_size;
                for ic in 0..self.in_ch {
                    let w_ic = w_oc + ic * self.kernel_size;
                    for k in 0..self.kernel_size {
                        let s_idx = (t as isize) + (k as isize) - (pad as isize);
                        if s_idx >= 0 && (s_idx as usize) < len {
                            acc += seq[s_idx as usize][ic] * (self.weight[w_ic + k] as f32);
                        }
                    }
                }
                out[t][oc] = acc / (1.0_f32 + (-acc).exp());
            }
        }
        out
    }

    fn push_blobs(&self, prefix: &str, out: &mut Vec<NamedTensorBlob>) {
        out.push(NamedTensorBlob {
            name: format!("{prefix}.weight"),
            shape: vec![self.out_ch, self.in_ch, self.kernel_size],
            data: self.weight.clone(),
        });
        out.push(NamedTensorBlob {
            name: format!("{prefix}.bias"),
            shape: vec![self.out_ch],
            data: self.bias.clone(),
        });
    }
}

/// Complete backend-free CPU `f64`/`f32` snapshot of [`SpectralSequenceEncoder`] for `.numsbi/v1`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuSpectralSequenceSnapshot {
    pub input_channels: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub window_half: usize,
    pub n_sinks: usize,
    pub n_freq_bins: usize,
    pub embed_dim: usize,
    pub use_fnse_lags: bool,
    pub conv0: CpuSeqConv1d,
    pub conv1: CpuSeqConv1d,
    pub sink_tokens: Vec<f64>,
    pub q_proj: CpuSeqLinear,
    pub k_proj: CpuSeqLinear,
    pub v_proj: CpuSeqLinear,
    pub out_proj: CpuSeqLinear,
    pub rho0: CpuSeqLinear,
    pub rho1: CpuSeqLinear,
}

impl CpuSpectralSequenceSnapshot {
    /// Fail-closed structural and finiteness validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, head count, buffer length, or parameter is invalid.
    pub fn validate(&self, expected_channels: usize) -> Result<(), SbiError> {
        if self.input_channels == 0
            || self.input_channels != expected_channels
            || self.d_model == 0
            || self.n_heads == 0
            || !self.d_model.is_multiple_of(self.n_heads)
            || self.n_freq_bins == 0
            || self.embed_dim == 0
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "CpuSpectralSequenceSnapshot invalid dims: input_channels={} (expected {expected_channels}), d_model={}, n_heads={}, n_freq_bins={}, embed_dim={}",
                    self.input_channels,
                    self.d_model,
                    self.n_heads,
                    self.n_freq_bins,
                    self.embed_dim
                ),
            });
        }
        let d = self.d_model;
        let conv_in_ch = if self.use_fnse_lags {
            3 * self.input_channels
        } else {
            self.input_channels
        };
        self.conv0.validate_dims(conv_in_ch, d, "seq.conv0")?;
        self.conv1.validate_dims(d, d, "seq.conv1")?;
        if self.sink_tokens.len() != self.n_sinks.saturating_mul(d)
            || !self.sink_tokens.iter().all(|v| v.is_finite())
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "seq.sink_tokens length {} != {} * {d} or non-finite",
                    self.sink_tokens.len(),
                    self.n_sinks
                ),
            });
        }
        self.q_proj.validate_dims(d, d, "seq.q_proj")?;
        self.k_proj.validate_dims(d, d, "seq.k_proj")?;
        self.v_proj.validate_dims(d, d, "seq.v_proj")?;
        self.out_proj.validate_dims(d, d, "seq.out_proj")?;
        let spectral_dim = 3 * self.input_channels * self.n_freq_bins;
        let pooled_dim = 3 * d + spectral_dim + 2;
        self.rho0.validate_dims(pooled_dim, d, "seq.rho0")?;
        self.rho1.validate_dims(d, self.embed_dim, "seq.rho1")?;
        Ok(())
    }

    /// Pure-Rust CPU `f64` encoding of a variable-length sequence (`&[Vec<f64>]`).
    #[allow(clippy::needless_range_loop)]
    #[must_use]
    pub fn forward_f64(&self, seq: &[Vec<f64>]) -> Vec<f64> {
        let len = seq.len();
        let c = self.input_channels;
        let d = self.d_model;
        let k_bins = self.n_freq_bins;
        let spectral_dim = 3 * c * k_bins;
        let mut pooled = vec![0.0_f64; 3 * d + spectral_dim + 2];

        let mut valid = vec![false; len];
        let mut clean = vec![vec![0.0_f64; c]; len];
        let mut n_valid = 0_usize;
        for t in 0..len {
            if seq[t].len() == c && seq[t].iter().all(|v| v.is_finite()) {
                valid[t] = true;
                clean[t].copy_from_slice(&seq[t]);
                n_valid += 1;
            }
        }

        if n_valid > 0 {
            let conv_in: Vec<Vec<f64>> = if self.use_fnse_lags {
                (0..len)
                    .map(|t| {
                        let mut row = vec![0.0_f64; 3 * c];
                        row[..c].copy_from_slice(&clean[t]);
                        if t > 0 && valid[t] && valid[t - 1] {
                            for ch in 0..c {
                                row[c + ch] = clean[t][ch] - clean[t - 1][ch];
                                row[2 * c + ch] = clean[t][ch] * clean[t - 1][ch];
                            }
                        }
                        row
                    })
                    .collect()
            } else {
                clean.clone()
            };

            let h0 = self.conv0.forward_masked_silu_f64(&conv_in, &valid);
            let h = self.conv1.forward_masked_silu_f64(&h0, &valid);

            // SWA(w, n_sinks)
            let total_k = self.n_sinks + len;
            let nh = self.n_heads;
            let dh = d / nh;
            let scale = 1.0 / (dh as f64).sqrt();

            let mut kv_in = Vec::with_capacity(total_k);
            for s in 0..self.n_sinks {
                kv_in.push(self.sink_tokens[s * d..(s + 1) * d].to_vec());
            }
            for ht in &h {
                kv_in.push(ht.clone());
            }
            let ks: Vec<Vec<f64>> = kv_in.iter().map(|r| self.k_proj.forward_f64(r)).collect();
            let vs: Vec<Vec<f64>> = kv_in.iter().map(|r| self.v_proj.forward_f64(r)).collect();

            let mut tokens = vec![vec![0.0_f64; d]; len];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                let q = self.q_proj.forward_f64(&h[t]);
                let mut ctx = vec![0.0_f64; d];
                for hd in 0..nh {
                    let s_off = hd * dh;
                    let mut allowed_idx =
                        Vec::with_capacity(self.n_sinks + 2 * self.window_half + 1);
                    for s in 0..self.n_sinks {
                        allowed_idx.push(s);
                    }
                    let lo = t.saturating_sub(self.window_half);
                    let hi = (t + self.window_half + 1).min(len);
                    for s in lo..hi {
                        if valid[s] {
                            allowed_idx.push(self.n_sinks + s);
                        }
                    }
                    let mut lmax = f64::NEG_INFINITY;
                    let mut logits = Vec::with_capacity(allowed_idx.len());
                    for &ki in &allowed_idx {
                        let mut dot = 0.0_f64;
                        for j in 0..dh {
                            dot += q[s_off + j] * ks[ki][s_off + j];
                        }
                        let sc = dot * scale;
                        if sc > lmax {
                            lmax = sc;
                        }
                        logits.push(sc);
                    }
                    let mut wsum = 0.0_f64;
                    for sc in &mut logits {
                        *sc = (*sc - lmax).exp();
                        wsum += *sc;
                    }
                    for (&ki, &w) in allowed_idx.iter().zip(logits.iter()) {
                        let wn = w / wsum;
                        for j in 0..dh {
                            ctx[s_off + j] += wn * vs[ki][s_off + j];
                        }
                    }
                }
                let proj = self.out_proj.forward_f64(&ctx);
                for j in 0..d {
                    tokens[t][j] = h[t][j] + proj[j];
                }
            }

            let nf = n_valid as f64;
            let mut mean = vec![0.0_f64; d];
            let mut max_p = vec![f64::NEG_INFINITY; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    mean[j] += tokens[t][j] / nf;
                    if tokens[t][j] > max_p[j] {
                        max_p[j] = tokens[t][j];
                    }
                }
            }
            let mut std_safe = vec![0.0_f64; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    let diff = tokens[t][j] - mean[j];
                    std_safe[j] += (diff * diff) / nf;
                }
            }
            for s in &mut std_safe {
                *s = (*s + 1e-6_f64).sqrt();
            }

            // Real DFT spectral features
            let inv_sqrt_l = 1.0 / nf.sqrt();
            let n_feat = c * k_bins;
            let mut log_power = vec![0.0_f64; n_feat];
            let mut unit_cos = vec![0.0_f64; n_feat];
            let mut unit_sin = vec![0.0_f64; n_feat];
            for ch in 0..c {
                for k in 0..k_bins {
                    let omega = std::f64::consts::PI * ((k + 1) as f64) / (k_bins as f64);
                    let mut ck = 0.0_f64;
                    let mut sk = 0.0_f64;
                    for t in 0..len {
                        if !valid[t] {
                            continue;
                        }
                        let angle = omega * (t as f64);
                        ck += clean[t][ch] * angle.cos();
                        sk += clean[t][ch] * angle.sin();
                    }
                    ck *= inv_sqrt_l;
                    sk *= inv_sqrt_l;
                    let pwr = ck * ck + sk * sk;
                    let amp = (pwr + 1e-6_f64).sqrt();
                    let idx = ch * k_bins + k;
                    log_power[idx] = (1.0 + pwr).ln();
                    unit_cos[idx] = ck / amp;
                    unit_sin[idx] = sk / amp;
                }
            }

            pooled[0..d].copy_from_slice(&mean);
            pooled[d..2 * d].copy_from_slice(&std_safe);
            pooled[2 * d..3 * d].copy_from_slice(&max_p);
            pooled[3 * d..3 * d + n_feat].copy_from_slice(&log_power);
            pooled[3 * d + n_feat..3 * d + 2 * n_feat].copy_from_slice(&unit_cos);
            pooled[3 * d + 2 * n_feat..3 * d + 3 * n_feat].copy_from_slice(&unit_sin);
            pooled[3 * d + spectral_dim] = nf.ln();
            pooled[3 * d + spectral_dim + 1] = inv_sqrt_l;
        }
        let r0: Vec<f64> = self
            .rho0
            .forward_f64(&pooled)
            .into_iter()
            .map(|x| x / (1.0 + (-x).exp()))
            .collect();
        self.rho1.forward_f64(&r0)
    }

    /// Intrinsic CPU `f32` encoding of a variable-length sequence for `ParityEvidence` calibration.
    #[allow(clippy::needless_range_loop)]
    #[must_use]
    pub fn forward_cpu_f32(&self, seq: &[Vec<f32>]) -> Vec<f32> {
        let len = seq.len();
        let c = self.input_channels;
        let d = self.d_model;
        let k_bins = self.n_freq_bins;
        let spectral_dim = 3 * c * k_bins;
        let mut pooled = vec![0.0_f32; 3 * d + spectral_dim + 2];

        let mut valid = vec![false; len];
        let mut clean = vec![vec![0.0_f32; c]; len];
        let mut n_valid = 0_usize;
        for t in 0..len {
            if seq[t].len() == c && seq[t].iter().all(|v| v.is_finite()) {
                valid[t] = true;
                clean[t].copy_from_slice(&seq[t]);
                n_valid += 1;
            }
        }

        if n_valid > 0 {
            let conv_in: Vec<Vec<f32>> = if self.use_fnse_lags {
                (0..len)
                    .map(|t| {
                        let mut row = vec![0.0_f32; 3 * c];
                        row[..c].copy_from_slice(&clean[t]);
                        if t > 0 && valid[t] && valid[t - 1] {
                            for ch in 0..c {
                                row[c + ch] = clean[t][ch] - clean[t - 1][ch];
                                row[2 * c + ch] = clean[t][ch] * clean[t - 1][ch];
                            }
                        }
                        row
                    })
                    .collect()
            } else {
                clean.clone()
            };

            let h0 = self.conv0.forward_masked_silu_f32(&conv_in, &valid);
            let h = self.conv1.forward_masked_silu_f32(&h0, &valid);

            let total_k = self.n_sinks + len;
            let nh = self.n_heads;
            let dh = d / nh;
            let scale = 1.0_f32 / (dh as f32).sqrt();

            let mut kv_in = Vec::with_capacity(total_k);
            for s in 0..self.n_sinks {
                kv_in.push(
                    self.sink_tokens[s * d..(s + 1) * d]
                        .iter()
                        .map(|&v| v as f32)
                        .collect(),
                );
            }
            for ht in &h {
                kv_in.push(ht.clone());
            }
            let ks: Vec<Vec<f32>> = kv_in.iter().map(|r| self.k_proj.forward_f32(r)).collect();
            let vs: Vec<Vec<f32>> = kv_in.iter().map(|r| self.v_proj.forward_f32(r)).collect();

            let mut tokens = vec![vec![0.0_f32; d]; len];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                let q = self.q_proj.forward_f32(&h[t]);
                let mut ctx = vec![0.0_f32; d];
                for hd in 0..nh {
                    let s_off = hd * dh;
                    let mut allowed_idx =
                        Vec::with_capacity(self.n_sinks + 2 * self.window_half + 1);
                    for s in 0..self.n_sinks {
                        allowed_idx.push(s);
                    }
                    let lo = t.saturating_sub(self.window_half);
                    let hi = (t + self.window_half + 1).min(len);
                    for s in lo..hi {
                        if valid[s] {
                            allowed_idx.push(self.n_sinks + s);
                        }
                    }
                    let mut lmax = f32::NEG_INFINITY;
                    let mut logits = Vec::with_capacity(allowed_idx.len());
                    for &ki in &allowed_idx {
                        let mut dot = 0.0_f32;
                        for j in 0..dh {
                            dot += q[s_off + j] * ks[ki][s_off + j];
                        }
                        let sc = dot * scale;
                        if sc > lmax {
                            lmax = sc;
                        }
                        logits.push(sc);
                    }
                    let mut wsum = 0.0_f32;
                    for sc in &mut logits {
                        *sc = (*sc - lmax).exp();
                        wsum += *sc;
                    }
                    for (&ki, &w) in allowed_idx.iter().zip(logits.iter()) {
                        let wn = w / wsum;
                        for j in 0..dh {
                            ctx[s_off + j] += wn * vs[ki][s_off + j];
                        }
                    }
                }
                let proj = self.out_proj.forward_f32(&ctx);
                for j in 0..d {
                    tokens[t][j] = h[t][j] + proj[j];
                }
            }

            let nf = n_valid as f32;
            let mut mean = vec![0.0_f32; d];
            let mut max_p = vec![f32::NEG_INFINITY; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    mean[j] += tokens[t][j];
                    if tokens[t][j] > max_p[j] {
                        max_p[j] = tokens[t][j];
                    }
                }
            }
            for m in &mut mean {
                *m /= nf;
            }
            let mut std_safe = vec![0.0_f32; d];
            for t in 0..len {
                if !valid[t] {
                    continue;
                }
                for j in 0..d {
                    let diff = tokens[t][j] - mean[j];
                    std_safe[j] += diff * diff;
                }
            }
            for s in &mut std_safe {
                *s = (*s / nf + 1e-6_f32).sqrt();
            }

            let inv_sqrt_l = 1.0_f32 / nf.sqrt();
            let n_feat = c * k_bins;
            let mut log_power = vec![0.0_f32; n_feat];
            let mut unit_cos = vec![0.0_f32; n_feat];
            let mut unit_sin = vec![0.0_f32; n_feat];
            for ch in 0..c {
                for k in 0..k_bins {
                    let omega = std::f64::consts::PI * ((k + 1) as f64) / (k_bins as f64);
                    let mut ck = 0.0_f32;
                    let mut sk = 0.0_f32;
                    for t in 0..len {
                        if !valid[t] {
                            continue;
                        }
                        let angle = omega * (t as f64);
                        ck += clean[t][ch] * (angle.cos() as f32);
                        sk += clean[t][ch] * (angle.sin() as f32);
                    }
                    ck *= inv_sqrt_l;
                    sk *= inv_sqrt_l;
                    let pwr = ck * ck + sk * sk;
                    let amp = (pwr + 1e-6_f32).sqrt();
                    let idx = ch * k_bins + k;
                    log_power[idx] = (1.0_f32 + pwr).ln();
                    unit_cos[idx] = ck / amp;
                    unit_sin[idx] = sk / amp;
                }
            }

            pooled[0..d].copy_from_slice(&mean);
            pooled[d..2 * d].copy_from_slice(&std_safe);
            pooled[2 * d..3 * d].copy_from_slice(&max_p);
            pooled[3 * d..3 * d + n_feat].copy_from_slice(&log_power);
            pooled[3 * d + n_feat..3 * d + 2 * n_feat].copy_from_slice(&unit_cos);
            pooled[3 * d + 2 * n_feat..3 * d + 3 * n_feat].copy_from_slice(&unit_sin);
            pooled[3 * d + spectral_dim] = nf.ln();
            pooled[3 * d + spectral_dim + 1] = inv_sqrt_l;
        }
        let r0: Vec<f32> = self
            .rho0
            .forward_f32(&pooled)
            .into_iter()
            .map(|x| x / (1.0_f32 + (-x).exp()))
            .collect();
        self.rho1.forward_f32(&r0)
    }

    /// Serialize encoder weights into backend-free `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        let mut blobs = Vec::new();
        self.conv0.push_blobs("encoder.seq.conv0", &mut blobs);
        self.conv1.push_blobs("encoder.seq.conv1", &mut blobs);
        blobs.push(NamedTensorBlob {
            name: "encoder.seq.sink_tokens".to_owned(),
            shape: vec![self.n_sinks, self.d_model],
            data: self.sink_tokens.clone(),
        });
        self.q_proj.push_blobs("encoder.seq.q_proj", &mut blobs);
        self.k_proj.push_blobs("encoder.seq.k_proj", &mut blobs);
        self.v_proj.push_blobs("encoder.seq.v_proj", &mut blobs);
        self.out_proj.push_blobs("encoder.seq.out_proj", &mut blobs);
        self.rho0.push_blobs("encoder.seq.rho0", &mut blobs);
        self.rho1.push_blobs("encoder.seq.rho1", &mut blobs);
        blobs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizers::{ParamGroupKind, classify_param_group};

    #[test]
    fn spectral_sequence_encoder_is_bucket_padding_invariant_and_nan_safe() {
        let cfg = SpectralSequenceConfig {
            input_channels: 2,
            d_model: 16,
            n_heads: 4,
            kernel_size: 5,
            window_size: 8,
            n_sinks: 4,
            n_freq_bins: 8,
            embed_dim: 12,
            use_fnse_lags: true,
        };
        let dev = Device::default();
        let enc = SpectralSequenceEncoder::new(&cfg, &dev);

        // Exact length-bucket padding invariance: L_valid = 40 in bucket 64 vs bucket 128
        let valid_len = 40_usize;
        let c = cfg.input_channels;
        let mut signal = vec![0.0_f32; valid_len * c];
        for t in 0..valid_len {
            let tf = t as f32;
            signal[t * c] = (-0.04 * tf).exp() * (0.45 * tf).sin();
            signal[t * c + 1] = (0.2 * tf).cos() + 0.1 * (0.7 * tf).sin();
        }

        let pack_bucket = |bucket_len: usize, poison_pad: bool| -> (Tensor<3>, Tensor<2>) {
            let mut x = vec![0.0_f32; 2 * bucket_len * c];
            let mut m = vec![0.0_f32; 2 * bucket_len];
            // Batch item 0: valid_len = 40 signal
            x[..valid_len * c].copy_from_slice(&signal);
            m[..valid_len].fill(1.0);
            // Batch item 1: all-masked empty sequence
            if poison_pad {
                for t in valid_len..bucket_len {
                    x[t * c] = f32::NAN;
                    x[t * c + 1] = 1e30;
                }
                for t in 0..bucket_len {
                    let base = (bucket_len + t) * c;
                    x[base] = f32::NAN;
                    x[base + 1] = -1e30;
                }
            }
            (
                Tensor::<1>::from_floats(x.as_slice(), &dev).reshape([2, bucket_len, c]),
                Tensor::<1>::from_floats(m.as_slice(), &dev).reshape([2, bucket_len]),
            )
        };

        let (x64, m64) = pack_bucket(64, false);
        let (x128, m128) = pack_bucket(128, true);

        let f64_spec: Vec<f32> = enc
            .spectral_features(x64.clone(), m64.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        let f128_spec: Vec<f32> = enc
            .spectral_features(x128.clone(), m128.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        for (i, (&a, &b)) in f64_spec.iter().zip(f128_spec.iter()).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            assert!(
                (a - b).abs() < 1e-5,
                "spectral DFT bucket invariance violated at {i}: {a} vs {b}"
            );
        }

        let o64: Vec<f32> = enc.forward(x64, m64).into_data().try_to_vec().unwrap();
        let o128: Vec<f32> = enc.forward(x128, m128).into_data().try_to_vec().unwrap();
        assert!(
            o64.iter().all(|v| v.is_finite() && v.abs() < 1e4),
            "non-finite or sentinel-scale output in bucket 64: {o64:?}"
        );
        assert!(
            o128.iter().all(|v| v.is_finite() && v.abs() < 1e4),
            "non-finite or sentinel-scale output in bucket 128: {o128:?}"
        );
        for (i, (&a, &b)) in o64.iter().zip(o128.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "SpectralSequenceEncoder bucket-padding invariance violated at {i}: {a} vs {b}"
            );
        }

        // Valid-slot non-finite observations (NaN / +Inf) are sanitized identically to masking them out
        let mut x_valid_nan = vec![0.0_f32; 64 * c];
        let mut m_valid_nan = vec![0.0_f32; 64];
        x_valid_nan[..valid_len * c].copy_from_slice(&signal);
        m_valid_nan[..valid_len].fill(1.0);
        let mut m_masked_ref = m_valid_nan.clone();
        // Inject NaN at valid t = 5 and +Inf at valid t = 12
        x_valid_nan[5 * c] = f32::NAN;
        x_valid_nan[12 * c + 1] = f32::INFINITY;
        m_masked_ref[5] = 0.0;
        m_masked_ref[12] = 0.0;
        let x_ref_t = Tensor::<1>::from_floats(x_valid_nan.as_slice(), &dev).reshape([1, 64, c]);
        let out_valid_nan: Vec<f32> = enc
            .forward(
                x_ref_t.clone(),
                Tensor::<1>::from_floats(m_valid_nan.as_slice(), &dev).reshape([1, 64]),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let out_masked_ref: Vec<f32> = enc
            .forward(
                x_ref_t,
                Tensor::<1>::from_floats(m_masked_ref.as_slice(), &dev).reshape([1, 64]),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        for (i, (&a, &b)) in out_valid_nan.iter().zip(out_masked_ref.iter()).enumerate() {
            assert!(
                a.is_finite() && (a - b).abs() < 1e-6,
                "valid-slot NaN/Inf sanitization mismatch at {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn spectral_sequence_conv_and_sink_params_route_to_scalar_or_head() {
        for (name, rank) in [
            ("conv0.weight", 3),
            ("conv0.weight", 2),
            ("conv1.weight", 3),
            ("conv1.bias", 1),
            ("sink_tokens", 3),
            ("sink_tokens", 2),
        ] {
            assert_eq!(
                classify_param_group(name, rank),
                ParamGroupKind::ScalarOrHead,
                "expected {name} (rank={rank}) to route strictly to ScalarOrHead"
            );
        }
        assert_eq!(
            classify_param_group("q_proj.weight", 2),
            ParamGroupKind::Matrix2dHidden
        );
    }

    #[test]
    fn spectral_sequence_cpu_snapshot_matches_burn_f64_and_f32() {
        let cfg = SpectralSequenceConfig {
            input_channels: 2,
            d_model: 16,
            n_heads: 4,
            kernel_size: 5,
            window_size: 8,
            n_sinks: 4,
            n_freq_bins: 8,
            embed_dim: 12,
            use_fnse_lags: true,
        };
        let dev = Device::default();
        let enc = SpectralSequenceEncoder::new(&cfg, &dev);
        let snap = enc.export_cpu_snapshot();

        let len = 36_usize;
        let seq_f64: Vec<Vec<f64>> = (0..len)
            .map(|t| {
                let tf = t as f64;
                vec![
                    (-0.04 * tf).exp() * (0.45 * tf).sin(),
                    (0.2 * tf).cos() + 0.1 * (0.7 * tf).sin(),
                ]
            })
            .collect();
        let seq_f32: Vec<Vec<f32>> = seq_f64
            .iter()
            .map(|r| r.iter().map(|&v| v as f32).collect())
            .collect();
        let mut x64 = vec![0.0_f32; 64 * 2];
        let mut m64 = vec![0.0_f32; 64];
        for t in 0..len {
            x64[t * 2] = seq_f32[t][0];
            x64[t * 2 + 1] = seq_f32[t][1];
            m64[t] = 1.0;
        }
        let burn_out: Vec<f32> = enc
            .forward(
                Tensor::<1>::from_floats(x64.as_slice(), &dev).reshape([1, 64, 2]),
                Tensor::<1>::from_floats(m64.as_slice(), &dev).reshape([1, 64]),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let cpu64_out = snap.forward_f64(&seq_f64);
        let cpu32_out = snap.forward_cpu_f32(&seq_f32);
        // Burn 0.22.1 CUDA silently promotes matmul/conv to TF32 (~5e-4 drift, burn#6140);
        // exact IEEE f32 backends (`ndarray`/`wgpu`) hold < 1e-4.
        let tol_f64 = if cfg!(feature = "cuda") { 2e-3 } else { 1e-4 };
        let tol_f32 = if cfg!(feature = "cuda") {
            2e-3_f32
        } else {
            1e-4_f32
        };
        for i in 0..12 {
            assert!(
                (f64::from(burn_out[i]) - cpu64_out[i]).abs() < tol_f64,
                "SpectralSeq Burn vs CPU f64 mismatch at {i}: {} vs {}",
                burn_out[i],
                cpu64_out[i]
            );
            assert!(
                (burn_out[i] - cpu32_out[i]).abs() < tol_f32,
                "SpectralSeq Burn vs CPU f32 mismatch at {i}: {} vs {}",
                burn_out[i],
                cpu32_out[i]
            );
        }

        // Empty sequence parity
        let burn_empty: Vec<f32> = enc
            .forward(
                Tensor::<3>::zeros([1, 16, 2], &dev),
                Tensor::<2>::zeros([1, 16], &dev),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let cpu_empty = snap.forward_f64(&[]);
        for i in 0..12 {
            assert!(
                (f64::from(burn_empty[i]) - cpu_empty[i]).abs() < 1e-5,
                "Empty sequence Burn vs CPU mismatch at {i}"
            );
        }
    }
}
