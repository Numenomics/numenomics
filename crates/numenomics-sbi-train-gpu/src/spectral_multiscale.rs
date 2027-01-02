//! Portable Real-Arithmetic 2D DCT-II Spectral Encoder + Coarse-to-Fine 3-Band Multiscale Flow
//! (`SpectralMultiscaleFlow`, `ArtifactCapability::NormalizedPosterior`).
//!
//! Designed for high-dimensional 2D spatial fields (`D >= 128`, e.g., `spatial_field_512d` on a
//! `16 x 32` grid) using **100% real-arithmetic `Tensor::matmul` operations** (zero complex tensors,
//! zero FFT backend dependencies, zero cuSOLVER) so the exact same module runs natively on CPU
//! `ndarray`, consumer Vulkan/Metal/DX12 `wgpu` (including notebook iGPUs), and `cuda`:
//! 1. **Exact Orthonormal 2D DCT-II (`Q_dct^T Q_dct = I`, `log |det Q_dct| = 0`):** Maps pixel-space
//!    spatial fields into radial-wavenumber-ordered (`k_y^2 + k_x^2`) spectral coefficients.
//! 2. **Train-Only Diagonal Spectral Standardization:** Standardizes each DCT mode in `f64` with
//!    exact constant Jacobian `spec_ld = -sum_i ln(spec_std[i])`, keeping steep Matérn spectral
//!    tails well-conditioned without mixing spatial bands.
//! 3. **Real-DCT 2D Spectral Encoder:** Computes separable `Q_h @ Y @ Q_w^T`, extracts the low-mode
//!    `(mh x mw)` spectral block + global field mean/std + residual skip into a compact conditioning
//!    vector `c` (scaled by `1/3` via [`scale_shared_context_grad`] across the 3 bands during training).
//! 4. **Coarse-to-Fine 3-Band Exact Factorization:**
//!    `log p(theta | y) = log p(s_low | c) + log p(s_mid | c, s_low) + log p(s_high | c, s_low, s_mid) + spec_ld`.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use numenomics_core::rng::Substream;
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::artifact_v1::{CouplingVisitSpec, NamedTensorBlob};
use serde::{Deserialize, Serialize};

use crate::batched_ensemble::{
    BatchedDualCouplingConfig, BatchedDualCouplingEnsemble, CpuDualCouplingEnsembleSnapshot,
    scale_shared_context_grad,
};

/// Exact orthonormal 1D Type-II DCT matrix `Q` (`[n, n]` row-major `f64`, `Q^T Q = I`).
#[must_use]
pub fn make_dct1d_f64(n: usize) -> Vec<f64> {
    let mut q = vec![0.0_f64; n * n];
    let scale = (2.0 / (n as f64)).sqrt();
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
    for k in 0..n {
        let s = if k == 0 { scale * inv_sqrt2 } else { scale };
        for i in 0..n {
            let angle = core::f64::consts::PI * ((i as f64) + 0.5) * (k as f64) / (n as f64);
            q[k * n + i] = s * angle.cos();
        }
    }
    q
}

/// Exact radial wavenumber `(ky, kx)` ordering (`ky^2 + kx^2`, ties lexicographic) for an `h x w`
/// 2D DCT-II grid.
#[must_use]
pub fn make_dct2d_radial_modes(h: usize, w: usize) -> Vec<(usize, usize)> {
    let mut modes: Vec<(usize, usize)> = Vec::with_capacity(h * w);
    for ky in 0..h {
        for kx in 0..w {
            modes.push((ky, kx));
        }
    }
    modes.sort_by_key(|&(ky, kx)| (ky * ky + kx * kx, ky, kx));
    modes
}

/// Exact orthonormal 2D Type-II DCT matrix `Q` (`[h*w, h*w]` row-major `f64`, `Q^T Q = I`),
/// with rows ordered by radial wavenumber `k_y^2 + k_x^2` (ties broken lexicographically).
#[must_use]
pub fn make_dct2d_radial_f64(h: usize, w: usize) -> Vec<f64> {
    let d = h * w;
    let qh = make_dct1d_f64(h);
    let qw = make_dct1d_f64(w);
    let modes = make_dct2d_radial_modes(h, w);
    let mut q = vec![0.0_f64; d * d];
    for (row, &(ky, kx)) in modes.iter().enumerate() {
        for iy in 0..h {
            let cy = qh[ky * h + iy];
            for ix in 0..w {
                q[row * d + iy * w + ix] = cy * qw[kx * w + ix];
            }
        }
    }
    q
}

#[allow(clippy::needless_range_loop)]
fn dct2d_radial_forward_f64(
    z: &[f64],
    h: usize,
    w: usize,
    qh: &[f64],
    qw: &[f64],
    modes: &[(usize, usize)],
) -> Vec<f64> {
    let d = h * w;
    let mut tmp = vec![0.0_f64; d];
    for ky in 0..h {
        let qh_row = &qh[ky * h..(ky + 1) * h];
        for ix in 0..w {
            let mut acc = 0.0_f64;
            for iy in 0..h {
                acc += qh_row[iy] * z[iy * w + ix];
            }
            tmp[ky * w + ix] = acc;
        }
    }
    let mut spec2d = vec![0.0_f64; d];
    for ky in 0..h {
        let t_row = &tmp[ky * w..(ky + 1) * w];
        for kx in 0..w {
            let qw_row = &qw[kx * w..(kx + 1) * w];
            let mut acc = 0.0_f64;
            for ix in 0..w {
                acc += t_row[ix] * qw_row[ix];
            }
            spec2d[ky * w + kx] = acc;
        }
    }
    modes.iter().map(|&(ky, kx)| spec2d[ky * w + kx]).collect()
}

#[allow(clippy::needless_range_loop)]
fn idct2d_radial_inverse_f64(
    s: &[f64],
    h: usize,
    w: usize,
    qh: &[f64],
    qw: &[f64],
    modes: &[(usize, usize)],
) -> Vec<f64> {
    let d = h * w;
    let mut spec2d = vec![0.0_f64; d];
    for (r, &(ky, kx)) in modes.iter().enumerate() {
        spec2d[ky * w + kx] = s[r];
    }
    let mut tmp = vec![0.0_f64; d];
    for ky in 0..h {
        let s_row = &spec2d[ky * w..(ky + 1) * w];
        for ix in 0..w {
            let mut acc = 0.0_f64;
            for kx in 0..w {
                acc += s_row[kx] * qw[kx * w + ix];
            }
            tmp[ky * w + ix] = acc;
        }
    }
    let mut z = vec![0.0_f64; d];
    for iy in 0..h {
        for ix in 0..w {
            let mut acc = 0.0_f64;
            for ky in 0..h {
                acc += qh[ky * h + iy] * tmp[ky * w + ix];
            }
            z[iy * w + ix] = acc;
        }
    }
    z
}

#[allow(clippy::needless_range_loop)]
fn dct2d_radial_forward_f32(
    z: &[f32],
    h: usize,
    w: usize,
    qh: &[f32],
    qw: &[f32],
    modes: &[(usize, usize)],
) -> Vec<f32> {
    let d = h * w;
    let mut tmp = vec![0.0_f32; d];
    for ky in 0..h {
        let qh_row = &qh[ky * h..(ky + 1) * h];
        for ix in 0..w {
            let mut acc = 0.0_f32;
            for iy in 0..h {
                acc += qh_row[iy] * z[iy * w + ix];
            }
            tmp[ky * w + ix] = acc;
        }
    }
    let mut spec2d = vec![0.0_f32; d];
    for ky in 0..h {
        let t_row = &tmp[ky * w..(ky + 1) * w];
        for kx in 0..w {
            let qw_row = &qw[kx * w..(kx + 1) * w];
            let mut acc = 0.0_f32;
            for ix in 0..w {
                acc += t_row[ix] * qw_row[ix];
            }
            spec2d[ky * w + kx] = acc;
        }
    }
    modes.iter().map(|&(ky, kx)| spec2d[ky * w + kx]).collect()
}

/// Compute `(d_low, d_mid, d_high)` radial frequency band partition summing to `dim >= 32`.
#[must_use]
pub const fn multiscale_band_dims(dim: usize) -> (usize, usize, usize) {
    let d_low = if dim / 8 > 8 { dim / 8 } else { 8 };
    let d_mid = if (3 * dim) / 8 > 16 {
        (3 * dim) / 8
    } else {
        16
    };
    let d_high = dim - d_low - d_mid;
    (d_low, d_mid, d_high)
}

/// Configuration for [`SpectralMultiscaleFlow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpectralMultiscaleConfig {
    /// Spatial grid height `H >= 4`.
    pub grid_h: usize,
    /// Spatial grid width `W >= 4` (`dim = H * W >= 32`).
    pub grid_w: usize,
    /// Conditioning embedding dimension emitted by the Real-DCT 2D spectral encoder.
    pub enc_dim: usize,
    /// Number of batched ensemble members per frequency band (`2` default for portable `<= 1 GB` VRAM).
    pub num_members: usize,
    /// Coupling block hidden width per band.
    pub hidden_width: usize,
    /// Deterministic initialization seed.
    pub seed: u64,
}

impl SpectralMultiscaleConfig {
    /// Recommended portable preset validated on `spatial_field_512d` (`16 x 32`).
    #[must_use]
    pub const fn spatial_preset(grid_h: usize, grid_w: usize, seed: u64) -> Self {
        Self {
            grid_h,
            grid_w,
            enc_dim: 128,
            num_members: 2,
            hidden_width: 128,
            seed,
        }
    }
}

/// Portable real-arithmetic 2D DCT-II spectral encoder (`Q_h @ Y @ Q_w^T`, zero complex/FFT ops).
#[derive(Module, Debug)]
struct RealDct2dEncoder {
    qh: Tensor<2>,   // [H, H] orthonormal 1D DCT-II along height
    qw_t: Tensor<2>, // [W, W] transposed (`Q_w^T`) along width
    fc1: Linear,
    fc2: Linear,
    skip: Linear,
    grid_h: usize,
    grid_w: usize,
    modes_h: usize,
    modes_w: usize,
    enc_dim: usize,
}

impl RealDct2dEncoder {
    fn new(grid_h: usize, grid_w: usize, enc_dim: usize, device: &Device) -> Self {
        let modes_h = grid_h.min(8);
        let modes_w = grid_w.min(12);
        let dim = grid_h * grid_w;
        let qh_f32: Vec<f32> = make_dct1d_f64(grid_h)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let qw_f32: Vec<f32> = make_dct1d_f64(grid_w)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let qh = Tensor::<1>::from_floats(qh_f32.as_slice(), device).reshape([grid_h, grid_h]);
        let qw_t = Tensor::<1>::from_floats(qw_f32.as_slice(), device)
            .reshape([grid_w, grid_w])
            .transpose();
        let feat_in = modes_h * modes_w + 2;
        Self {
            qh,
            qw_t,
            fc1: LinearConfig::new(feat_in, enc_dim).init(device),
            fc2: LinearConfig::new(enc_dim, enc_dim).init(device),
            skip: LinearConfig::new(dim, enc_dim).init(device),
            grid_h,
            grid_w,
            modes_h,
            modes_w,
            enc_dim,
        }
    }

    fn forward(&self, y: Tensor<2>) -> Tensor<2> {
        let [b, d] = y.dims();
        debug_assert_eq!(d, self.grid_h * self.grid_w);
        // Separable 2D DCT-II: S = Q_h @ Y @ Q_w^T (`[B, H, W]`)
        let grid = y.clone().reshape([b, self.grid_h, self.grid_w]);
        let qh_b = self
            .qh
            .clone()
            .unsqueeze_dim::<3>(0)
            .expand([b, self.grid_h, self.grid_h]);
        let qw_tb = self
            .qw_t
            .clone()
            .unsqueeze_dim::<3>(0)
            .expand([b, self.grid_w, self.grid_w]);
        let spec = qh_b.matmul(grid).matmul(qw_tb);
        let low = spec
            .slice([0..b, 0..self.modes_h, 0..self.modes_w])
            .reshape([b, self.modes_h * self.modes_w]);

        // Global spatial mean and stabilized std
        let mean = y.clone().mean_dim(1); // [B, 1]
        let diff = y.clone() - mean.clone().expand([b, d]);
        let std = (diff.powf_scalar(2.0).mean_dim(1) + 1e-6_f32).sqrt();
        let feat = Tensor::cat(vec![low, mean, std], 1);
        let h = silu(self.fc2.forward(silu(self.fc1.forward(feat))));
        h + self.skip.forward(y).mul_scalar(0.5)
    }

    fn export_cpu_snapshot(&self) -> CpuRealDctEncoderSnapshot {
        CpuRealDctEncoderSnapshot {
            grid_h: self.grid_h,
            grid_w: self.grid_w,
            modes_h: self.modes_h,
            modes_w: self.modes_w,
            enc_dim: self.enc_dim,
            fc1: linear_to_cpu(&self.fc1),
            fc2: linear_to_cpu(&self.fc2),
            skip: linear_to_cpu(&self.skip),
        }
    }
}

/// Portable Burn 3-band real-DCT multiscale normalizing flow (`NormalizedPosterior`).
///
/// Operates directly on exact `f64`-precomputed, unit-variance radial 2D DCT-II spectral
/// coefficients `s = (Q_dct @ z - spec_mean) / spec_std` (preventing TF32/f32 cancellation
/// amplification across steep high-frequency spatial spectra), while [`CpuSpectralMultiscaleSnapshot`]
/// preserves the complete exact `f64` separable 2D DCT/IDCT pixel-space bijection and Jacobian.
#[derive(Module, Debug)]
pub struct SpectralMultiscaleFlow {
    encoder: RealDct2dEncoder,
    flow_low: BatchedDualCouplingEnsemble,
    flow_mid: BatchedDualCouplingEnsemble,
    flow_high: BatchedDualCouplingEnsemble,
    dim: usize,
    d_low: usize,
    d_mid: usize,
    d_high: usize,
    num_members: usize,
    grid_h: usize,
    grid_w: usize,
}

impl SpectralMultiscaleFlow {
    /// Construct a new [`SpectralMultiscaleFlow`] operating on exact standardized radial DCT modes.
    ///
    /// # Panics
    /// Panics if `grid_h < 4`, `grid_w < 4`, or `grid_h * grid_w < 32`.
    #[must_use]
    pub fn new(cfg: SpectralMultiscaleConfig, device: &Device) -> Self {
        let dim = cfg
            .grid_h
            .checked_mul(cfg.grid_w)
            .expect("SpectralMultiscaleFlow grid_h * grid_w overflow");
        assert!(
            cfg.grid_h >= 4 && cfg.grid_w >= 4 && dim >= 32,
            "SpectralMultiscaleFlow requires grid >= 4x4 and dim >= 32"
        );

        let (d_low, d_mid, d_high) = multiscale_band_dims(dim);
        let encoder = RealDct2dEncoder::new(cfg.grid_h, cfg.grid_w, cfg.enc_dim, device);
        let flow_low = BatchedDualCouplingEnsemble::new(
            &BatchedDualCouplingConfig {
                num_members: cfg.num_members,
                dim: d_low,
                cond_dim: cfg.enc_dim,
                depth: 6,
                hidden_dim: cfg.hidden_width,
                seed: cfg.seed,
                use_conformal_mobius: true,
                mobius_max_ball_norm: 0.85,
                low_rank_dim: d_low.min(8),
            },
            device,
        );
        let flow_mid = BatchedDualCouplingEnsemble::new(
            &BatchedDualCouplingConfig {
                num_members: cfg.num_members,
                dim: d_mid,
                cond_dim: cfg.enc_dim + d_low,
                depth: 4,
                hidden_dim: cfg.hidden_width,
                seed: cfg.seed.wrapping_add(13),
                use_conformal_mobius: true,
                mobius_max_ball_norm: 0.85,
                low_rank_dim: d_mid.min(8),
            },
            device,
        );
        let flow_high = BatchedDualCouplingEnsemble::new(
            &BatchedDualCouplingConfig {
                num_members: cfg.num_members,
                dim: d_high,
                cond_dim: cfg.enc_dim + d_low + d_mid,
                depth: 4,
                hidden_dim: cfg.hidden_width,
                seed: cfg.seed.wrapping_add(29),
                use_conformal_mobius: true,
                mobius_max_ball_norm: 0.85,
                low_rank_dim: d_high.min(8),
            },
            device,
        );

        Self {
            encoder,
            flow_low,
            flow_mid,
            flow_high,
            dim,
            d_low,
            d_mid,
            d_high,
            num_members: cfg.num_members,
            grid_h: cfg.grid_h,
            grid_w: cfg.grid_w,
        }
    }

    /// Transform a batch of pixel-space rows into exact `f64` standardized radial 2D DCT-II modes.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any row has mismatched length or non-finite values.
    pub fn transform_rows_to_spectral_f64(
        rows: &[Vec<f64>],
        grid_h: usize,
        grid_w: usize,
        spec_mean: &[f64],
        spec_std: &[f64],
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let d = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "spatial grid overflow".to_owned(),
            })?;
        if spec_mean.len() != d || spec_std.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: spec_mean.len(),
            });
        }
        let qh = make_dct1d_f64(grid_h);
        let qw = make_dct1d_f64(grid_w);
        let modes = make_dct2d_radial_modes(grid_h, grid_w);
        let mut out = Vec::with_capacity(rows.len());
        for (idx, r) in rows.iter().enumerate() {
            if r.len() != d {
                return Err(SbiError::DimensionMismatch {
                    expected: d,
                    actual: r.len(),
                });
            }
            if !r.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite spatial row {idx}"),
                });
            }
            let mut s = dct2d_radial_forward_f64(r, grid_h, grid_w, &qh, &qw, &modes);
            for k in 0..d {
                s[k] = (s[k] - spec_mean[k]) / spec_std[k];
            }
            out.push(s);
        }
        Ok(out)
    }

    /// Fit exact train-only `f64` diagonal DCT standardization `(spec_mean, spec_std)` from pixel rows.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `rows` is empty, has wrong length, or contains non-finite values.
    pub fn fit_spectral_norm_f64(
        rows: &[Vec<f64>],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), SbiError> {
        let d = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "spatial grid overflow".to_owned(),
            })?;
        if rows.len() < 2 || d < 32 {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "SpectralMultiscaleFlow requires >= 2 rows and dim >= 32 (got n={}, d={d})",
                    rows.len()
                ),
            });
        }
        let qh = make_dct1d_f64(grid_h);
        let qw = make_dct1d_f64(grid_w);
        let modes = make_dct2d_radial_modes(grid_h, grid_w);
        let n = rows.len();
        let inv_n = 1.0 / (n as f64);
        let mut mean = vec![0.0_f64; d];
        let mut specs = Vec::with_capacity(n);
        for (idx, r) in rows.iter().enumerate() {
            if r.len() != d {
                return Err(SbiError::DimensionMismatch {
                    expected: d,
                    actual: r.len(),
                });
            }
            if !r.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite spatial row {idx}"),
                });
            }
            let s = dct2d_radial_forward_f64(r, grid_h, grid_w, &qh, &qw, &modes);
            for k in 0..d {
                mean[k] += s[k] * inv_n;
            }
            specs.push(s);
        }
        let mut var = vec![0.0_f64; d];
        for s in &specs {
            for k in 0..d {
                let diff = s[k] - mean[k];
                var[k] += diff * diff * inv_n;
            }
        }
        let std: Vec<f64> = var.into_iter().map(|v| v.sqrt().max(1e-3)).collect();
        Ok((mean, std))
    }

    /// Joint 3-band training NLL on standardized radial DCT coefficients `s` with `1/(3 * M)`
    /// shared-encoder gradient balancing.
    #[must_use]
    pub fn train_loss_spectral(&self, s: Tensor<2>, y: Tensor<2>) -> Tensor<1> {
        let [b, _] = s.dims();
        let c = scale_shared_context_grad(self.encoder.forward(y), 3 * self.num_members);
        let c_dim = c.dims()[1];
        let s_low = s.clone().slice([0..b, 0..self.d_low]);
        let s_mid = s
            .clone()
            .slice([0..b, self.d_low..(self.d_low + self.d_mid)]);
        let s_high = s.slice([0..b, (self.d_low + self.d_mid)..self.dim]);

        let c_low_m = c
            .clone()
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, b, c_dim]);
        let sl_m = s_low
            .clone()
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, b, self.d_low]);
        let loss_low = self
            .flow_low
            .log_prob_members(sl_m, c_low_m)
            .mean_dim(1)
            .sum()
            .neg();

        let c_mid = Tensor::cat(vec![c.clone(), s_low.clone()], 1);
        let c_mid_dim = c_mid.dims()[1];
        let c_mid_m = c_mid
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, b, c_mid_dim]);
        let sm_m = s_mid
            .clone()
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, b, self.d_mid]);
        let loss_mid = self
            .flow_mid
            .log_prob_members(sm_m, c_mid_m)
            .mean_dim(1)
            .sum()
            .neg();

        let c_high = Tensor::cat(vec![c, s_low, s_mid], 1);
        let c_high_dim = c_high.dims()[1];
        let c_high_m = c_high
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, b, c_high_dim]);
        let sh_m = s_high
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, b, self.d_high]);
        let loss_high = self
            .flow_high
            .log_prob_members(sh_m, c_high_m)
            .mean_dim(1)
            .sum()
            .neg();

        loss_low + loss_mid + loss_high
    }

    /// Exact normalized spectral-space `log q(s | y)` summing all 3 stacked frequency bands.
    #[must_use]
    pub fn log_prob_spectral_stacked(
        &self,
        s: Tensor<2>,
        y: Tensor<2>,
        w_low: &[f32],
        w_mid: &[f32],
        w_high: &[f32],
    ) -> Tensor<1> {
        let [b, _] = s.dims();
        let c = self.encoder.forward(y);
        let s_low = s.clone().slice([0..b, 0..self.d_low]);
        let s_mid = s
            .clone()
            .slice([0..b, self.d_low..(self.d_low + self.d_mid)]);
        let s_high = s.slice([0..b, (self.d_low + self.d_mid)..self.dim]);

        let lp_low = self
            .flow_low
            .log_prob_stacked(s_low.clone(), c.clone(), w_low);
        let lp_mid = self.flow_mid.log_prob_stacked(
            s_mid.clone(),
            Tensor::cat(vec![c.clone(), s_low.clone()], 1),
            w_mid,
        );
        let lp_high =
            self.flow_high
                .log_prob_stacked(s_high, Tensor::cat(vec![c, s_low, s_mid], 1), w_high);
        lp_low + lp_mid + lp_high
    }

    /// Per-member validation spectral-space log-density matrices `(low, mid, high)` for EM
    /// simplex stacking on each of the 3 frequency bands.
    #[allow(clippy::type_complexity)]
    #[must_use]
    pub fn eval_band_member_lps_spectral(
        &self,
        s: Tensor<2>,
        y: Tensor<2>,
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let [b, _] = s.dims();
        let c = self.encoder.forward(y);
        let c_dim = c.dims()[1];
        let s_low = s.clone().slice([0..b, 0..self.d_low]);
        let s_mid = s
            .clone()
            .slice([0..b, self.d_low..(self.d_low + self.d_mid)]);
        let s_high = s.slice([0..b, (self.d_low + self.d_mid)..self.dim]);

        let to_mat = |t: Tensor<2>| -> Vec<Vec<f64>> {
            let flat: Vec<f32> = t.into_data().try_to_vec().unwrap();
            (0..self.num_members)
                .map(|mi| {
                    flat[mi * b..(mi + 1) * b]
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect()
                })
                .collect()
        };

        let m_low = to_mat(
            self.flow_low.log_prob_members(
                s_low
                    .clone()
                    .unsqueeze_dim::<3>(0)
                    .expand([self.num_members, b, self.d_low]),
                c.clone()
                    .unsqueeze_dim::<3>(0)
                    .expand([self.num_members, b, c_dim]),
            ),
        );
        let c_mid = Tensor::cat(vec![c.clone(), s_low.clone()], 1);
        let m_mid = to_mat(
            self.flow_mid.log_prob_members(
                s_mid
                    .clone()
                    .unsqueeze_dim::<3>(0)
                    .expand([self.num_members, b, self.d_mid]),
                c_mid
                    .clone()
                    .unsqueeze_dim::<3>(0)
                    .expand([self.num_members, b, c_mid.dims()[1]]),
            ),
        );
        let c_high = Tensor::cat(vec![c, s_low, s_mid], 1);
        let m_high = to_mat(
            self.flow_high.log_prob_members(
                s_high
                    .unsqueeze_dim::<3>(0)
                    .expand([self.num_members, b, self.d_high]),
                c_high.clone().unsqueeze_dim::<3>(0).expand([
                    self.num_members,
                    b,
                    c_high.dims()[1],
                ]),
            ),
        );
        (m_low, m_mid, m_high)
    }

    /// Extract gradients on `encoder.fc2.bias` for joint VJP `GradParityReceipt`.
    #[must_use]
    pub fn enc_fc2_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let b = self.encoder.fc2.bias.as_ref()?;
        let g = b.grad(grads)?;
        let v: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(v.into_iter().map(f64::from).collect())
    }

    /// Extract gradients on `flow_low.acts[0].bias` for joint VJP `GradParityReceipt`.
    #[must_use]
    pub fn flow_low_act_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        self.flow_low.first_actnorm_bias_grad_f64(grads)
    }

    /// Export backend-free pure-Rust CPU `f64` snapshot for `.numsbi/v1` serialization.
    #[must_use]
    pub fn export_cpu_snapshot(
        &self,
        spec_mean: Vec<f64>,
        spec_std: Vec<f64>,
        w_low: Vec<f64>,
        w_mid: Vec<f64>,
        w_high: Vec<f64>,
    ) -> CpuSpectralMultiscaleSnapshot {
        let spec_ld: f64 = -spec_std.iter().map(|&s| s.ln()).sum::<f64>();
        CpuSpectralMultiscaleSnapshot {
            grid_h: self.grid_h,
            grid_w: self.grid_w,
            dim: self.dim,
            d_low: self.d_low,
            d_mid: self.d_mid,
            d_high: self.d_high,
            spec_mean,
            spec_std,
            spec_ld,
            encoder: self.encoder.export_cpu_snapshot(),
            flow_low: self.flow_low.to_cpu_snapshot(w_low),
            flow_mid: self.flow_mid.to_cpu_snapshot(w_mid),
            flow_high: self.flow_high.to_cpu_snapshot(w_high),
        }
    }
}

// =============================================================================
// Pure-Rust CPU f64 & f32 Snapshot
// =============================================================================

fn linear_to_cpu(lin: &Linear) -> CpuSpecLinear {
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
    let bias: Vec<f64> = match &lin.bias {
        Some(b) => b
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .expect("linear bias f32")
            .into_iter()
            .map(f64::from)
            .collect(),
        None => Vec::new(),
    };
    CpuSpecLinear {
        in_dim,
        out_dim,
        weight,
        bias,
    }
}

/// Plain backend-free linear layer snapshot (`[in_dim, out_dim]` row-major + bias).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuSpecLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
}

impl CpuSpecLinear {
    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        if self.in_dim != exp_in || self.out_dim != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} dims ({}, {}) != ({exp_in}, {exp_out})",
                    self.in_dim, self.out_dim
                ),
            });
        }
        let exp_w = exp_in
            .checked_mul(exp_out)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("{label} weight size overflow"),
            })?;
        if self.weight.len() != exp_w || self.bias.len() != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label} buffer length mismatch"),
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
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

/// Pure-Rust CPU snapshot of [`RealDct2dEncoder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuRealDctEncoderSnapshot {
    pub grid_h: usize,
    pub grid_w: usize,
    pub modes_h: usize,
    pub modes_w: usize,
    pub enc_dim: usize,
    pub fc1: CpuSpecLinear,
    pub fc2: CpuSpecLinear,
    pub skip: CpuSpecLinear,
}

impl CpuRealDctEncoderSnapshot {
    fn validate(&self, expected_h: usize, expected_w: usize) -> Result<(), SbiError> {
        if self.grid_h != expected_h
            || self.grid_w != expected_w
            || self.modes_h == 0
            || self.modes_h > self.grid_h
            || self.modes_w == 0
            || self.modes_w > self.grid_w
            || self.enc_dim == 0
        {
            return Err(SbiError::InvalidConfig {
                detail: "CpuRealDctEncoderSnapshot invalid grid/mode/enc_dim".to_owned(),
            });
        }
        let dim = self
            .grid_h
            .checked_mul(self.grid_w)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "grid_h * grid_w overflow".to_owned(),
            })?;
        let feat_in = self
            .modes_h
            .checked_mul(self.modes_w)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "modes_h * modes_w + 2 overflow".to_owned(),
            })?;
        self.fc1
            .validate_dims(feat_in, self.enc_dim, "spec_enc.fc1")?;
        self.fc2
            .validate_dims(self.enc_dim, self.enc_dim, "spec_enc.fc2")?;
        self.skip
            .validate_dims(dim, self.enc_dim, "spec_enc.skip")?;
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_f64(&self, y: &[f64]) -> Vec<f64> {
        let h = self.grid_h;
        let w = self.grid_w;
        let d = h * w;
        let qh = make_dct1d_f64(h);
        let qw = make_dct1d_f64(w);
        // Step 1: tmp[ky, ix] = sum_iy qh[ky, iy] * y[iy, ix]
        let mut tmp = vec![0.0_f64; self.modes_h * w];
        for ky in 0..self.modes_h {
            for ix in 0..w {
                let mut acc = 0.0_f64;
                for iy in 0..h {
                    acc += qh[ky * h + iy] * y[iy * w + ix];
                }
                tmp[ky * w + ix] = acc;
            }
        }
        // Step 2: low[ky, kx] = sum_ix tmp[ky, ix] * qw[kx, ix]
        let mut feat = Vec::with_capacity(self.modes_h * self.modes_w + 2);
        for ky in 0..self.modes_h {
            for kx in 0..self.modes_w {
                let mut acc = 0.0_f64;
                for ix in 0..w {
                    acc += tmp[ky * w + ix] * qw[kx * w + ix];
                }
                feat.push(acc);
            }
        }
        let mean = y.iter().sum::<f64>() / (d as f64);
        let var = y.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (d as f64);
        feat.push(mean);
        feat.push((var + 1e-6).sqrt());

        let h1: Vec<f64> = self
            .fc1
            .forward_f64(&feat)
            .into_iter()
            .map(silu_f64)
            .collect();
        let h2: Vec<f64> = self
            .fc2
            .forward_f64(&h1)
            .into_iter()
            .map(silu_f64)
            .collect();
        let sk = self.skip.forward_f64(y);
        h2.iter()
            .zip(sk.iter())
            .map(|(&a, &b)| a + 0.5 * b)
            .collect()
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_f32(&self, y: &[f32]) -> Vec<f32> {
        let h = self.grid_h;
        let w = self.grid_w;
        let d = h * w;
        let qh: Vec<f32> = make_dct1d_f64(h).into_iter().map(|v| v as f32).collect();
        let qw: Vec<f32> = make_dct1d_f64(w).into_iter().map(|v| v as f32).collect();
        let mut tmp = vec![0.0_f32; self.modes_h * w];
        for ky in 0..self.modes_h {
            for ix in 0..w {
                let mut acc = 0.0_f32;
                for iy in 0..h {
                    acc += qh[ky * h + iy] * y[iy * w + ix];
                }
                tmp[ky * w + ix] = acc;
            }
        }
        let mut feat = Vec::with_capacity(self.modes_h * self.modes_w + 2);
        for ky in 0..self.modes_h {
            for kx in 0..self.modes_w {
                let mut acc = 0.0_f32;
                for ix in 0..w {
                    acc += tmp[ky * w + ix] * qw[kx * w + ix];
                }
                feat.push(acc);
            }
        }
        let mean = y.iter().sum::<f32>() / (d as f32);
        let var = y.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        feat.push(mean);
        feat.push((var + 1e-6_f32).sqrt());

        let h1: Vec<f32> = self
            .fc1
            .forward_f32(&feat)
            .into_iter()
            .map(silu_f32)
            .collect();
        let h2: Vec<f32> = self
            .fc2
            .forward_f32(&h1)
            .into_iter()
            .map(silu_f32)
            .collect();
        let sk = self.skip.forward_f32(y);
        h2.iter()
            .zip(sk.iter())
            .map(|(&a, &b)| a + 0.5_f32 * b)
            .collect()
    }
}

/// Complete backend-free pure-Rust CPU `f64`/`f32` snapshot of [`SpectralMultiscaleFlow`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuSpectralMultiscaleSnapshot {
    pub grid_h: usize,
    pub grid_w: usize,
    pub dim: usize,
    pub d_low: usize,
    pub d_mid: usize,
    pub d_high: usize,
    pub spec_mean: Vec<f64>,
    pub spec_std: Vec<f64>,
    pub spec_ld: f64,
    pub encoder: CpuRealDctEncoderSnapshot,
    pub flow_low: CpuDualCouplingEnsembleSnapshot,
    pub flow_mid: CpuDualCouplingEnsembleSnapshot,
    pub flow_high: CpuDualCouplingEnsembleSnapshot,
}

impl CpuSpectralMultiscaleSnapshot {
    /// Fail-closed structural, spectral-norm, encoder, and 3-band flow validation.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, spectral scale, encoder, or flow field is invalid.
    pub fn validate(&self, expected_dim: usize, expected_obs_dim: usize) -> Result<(), SbiError> {
        let grid_dim =
            self.grid_h
                .checked_mul(self.grid_w)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "grid_h * grid_w overflow".to_owned(),
                })?;
        let band_sum = self
            .d_low
            .checked_add(self.d_mid)
            .and_then(|v| v.checked_add(self.d_high));
        if self.grid_h < 4
            || self.grid_w < 4
            || self.dim < 32
            || grid_dim != self.dim
            || self.dim != expected_dim
            || expected_obs_dim != self.dim
            || self.d_low == 0
            || self.d_mid == 0
            || self.d_high == 0
            || band_sum != Some(self.dim)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "CpuSpectralMultiscaleSnapshot invalid dims: grid={}x{} dim={} bands=({},{},{})",
                    self.grid_h, self.grid_w, self.dim, self.d_low, self.d_mid, self.d_high
                ),
            });
        }
        if self.spec_mean.len() != self.dim
            || self.spec_std.len() != self.dim
            || !self.spec_mean.iter().all(|v| v.is_finite())
            || !self.spec_std.iter().all(|&s| s.is_finite() && s > 0.0)
            || !self.spec_ld.is_finite()
        {
            return Err(SbiError::InvalidConfig {
                detail: "invalid spectral standardization parameters".to_owned(),
            });
        }
        let exp_ld: f64 = -self.spec_std.iter().map(|&s| s.ln()).sum::<f64>();
        if (self.spec_ld - exp_ld).abs() > 1e-9 * (1.0 + exp_ld.abs()) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "spec_ld ({}) inconsistent with spec_std ({exp_ld})",
                    self.spec_ld
                ),
            });
        }
        self.encoder.validate(self.grid_h, self.grid_w)?;
        let c_dim = self.encoder.enc_dim;
        let mid_cond = c_dim
            .checked_add(self.d_low)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "mid_cond overflow".to_owned(),
            })?;
        let high_cond =
            mid_cond
                .checked_add(self.d_mid)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "high_cond overflow".to_owned(),
                })?;
        if self.flow_low.dim != self.d_low || self.flow_low.cond_dim != c_dim {
            return Err(SbiError::InvalidConfig {
                detail: "flow_low dims mismatch".to_owned(),
            });
        }
        if self.flow_mid.dim != self.d_mid || self.flow_mid.cond_dim != mid_cond {
            return Err(SbiError::InvalidConfig {
                detail: "flow_mid dims mismatch".to_owned(),
            });
        }
        if self.flow_high.dim != self.d_high || self.flow_high.cond_dim != high_cond {
            return Err(SbiError::InvalidConfig {
                detail: "flow_high dims mismatch".to_owned(),
            });
        }
        self.flow_low.validate()?;
        self.flow_mid.validate()?;
        self.flow_high.validate()?;
        Ok(())
    }

    fn to_spectral_f64(&self, z: &[f64]) -> Vec<f64> {
        let qh = make_dct1d_f64(self.grid_h);
        let qw = make_dct1d_f64(self.grid_w);
        let modes = make_dct2d_radial_modes(self.grid_h, self.grid_w);
        let mut s = dct2d_radial_forward_f64(z, self.grid_h, self.grid_w, &qh, &qw, &modes);
        for k in 0..self.dim {
            s[k] = (s[k] - self.spec_mean[k]) / self.spec_std[k];
        }
        s
    }

    fn invert_spectral_f64(&self, s_norm: &[f64]) -> Vec<f64> {
        let qh = make_dct1d_f64(self.grid_h);
        let qw = make_dct1d_f64(self.grid_w);
        let modes = make_dct2d_radial_modes(self.grid_h, self.grid_w);
        let s: Vec<f64> = (0..self.dim)
            .map(|k| s_norm[k] * self.spec_std[k] + self.spec_mean[k])
            .collect();
        idct2d_radial_inverse_f64(&s, self.grid_h, self.grid_w, &qh, &qw, &modes)
    }

    /// Exact pure-Rust CPU `f64` spectral-space `log q(s | y)` (excluding the constant `spec_ld`
    /// Jacobian of the exact `f64` 2D DCT + standardization bijection).
    #[must_use]
    pub fn log_prob_s_f64(&self, s: &[f64], y: &[f64]) -> f64 {
        let c = self.encoder.forward_f64(y);
        let s_low = &s[..self.d_low];
        let s_mid = &s[self.d_low..self.d_low + self.d_mid];
        let s_high = &s[self.d_low + self.d_mid..];

        let lp_low = self.flow_low.log_prob_z_f64(s_low, &c);
        let mut c_mid = c.clone();
        c_mid.extend_from_slice(s_low);
        let lp_mid = self.flow_mid.log_prob_z_f64(s_mid, &c_mid);
        let mut c_high = c_mid;
        c_high.extend_from_slice(s_mid);
        let lp_high = self.flow_high.log_prob_z_f64(s_high, &c_high);
        lp_low + lp_mid + lp_high
    }

    /// Pure-Rust CPU `f32` spectral-space reference `log q(s | y)` for `ParityEvidence`.
    #[must_use]
    pub fn log_prob_s_cpu_f32(&self, s: &[f32], y: &[f32]) -> f64 {
        let c = self.encoder.forward_f32(y);
        let s_low = &s[..self.d_low];
        let s_mid = &s[self.d_low..self.d_low + self.d_mid];
        let s_high = &s[self.d_low + self.d_mid..];
        let lp_low = self.flow_low.log_prob_z_cpu_f32(s_low, &c);
        let mut c_mid = c.clone();
        c_mid.extend_from_slice(s_low);
        let lp_mid = self.flow_mid.log_prob_z_cpu_f32(s_mid, &c_mid);
        let mut c_high = c_mid;
        c_high.extend_from_slice(s_mid);
        let lp_high = self.flow_high.log_prob_z_cpu_f32(s_high, &c_high);
        lp_low + lp_mid + lp_high
    }

    /// Exact pure-Rust CPU `f64` normalized pixel-space `log q(z | y)`.
    #[must_use]
    pub fn log_prob_z_f64(&self, z: &[f64], y: &[f64]) -> f64 {
        let s = self.to_spectral_f64(z);
        self.log_prob_s_f64(&s, y) + self.spec_ld
    }

    /// Pure-Rust CPU `f32` pixel-space reference evaluation.
    #[must_use]
    pub fn log_prob_z_cpu_f32(&self, z: &[f32], y: &[f32]) -> f64 {
        let qh: Vec<f32> = make_dct1d_f64(self.grid_h)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let qw: Vec<f32> = make_dct1d_f64(self.grid_w)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let modes = make_dct2d_radial_modes(self.grid_h, self.grid_w);
        let mut s = dct2d_radial_forward_f32(z, self.grid_h, self.grid_w, &qh, &qw, &modes);
        for k in 0..self.dim {
            s[k] = (s[k] - (self.spec_mean[k] as f32)) / (self.spec_std[k] as f32);
        }
        self.log_prob_s_cpu_f32(&s, y) + f64::from(self.spec_ld as f32)
    }

    fn sample_band_f64(
        band: &CpuDualCouplingEnsembleSnapshot,
        cond: &[f64],
        rng: &mut Substream,
    ) -> Result<Vec<f64>, SbiError> {
        let w_sum: f64 = band
            .stack_weights
            .iter()
            .copied()
            .filter(|&w| w > 0.0)
            .sum();
        if !(w_sum > 0.0 && w_sum.is_finite()) {
            return Err(SbiError::InvalidConfig {
                detail: "band stack_weights must have finite positive sum".to_owned(),
            });
        }
        let u = rng.uniform_f64() * w_sum;
        let mut cdf = 0.0_f64;
        let mut chosen = band
            .stack_weights
            .iter()
            .rposition(|&w| w > 0.0)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "no positive stack weight available".to_owned(),
            })?;
        for (mi, &w) in band.stack_weights.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            cdf += w;
            if u < cdf {
                chosen = mi;
                break;
            }
        }
        let single = CpuDualCouplingEnsembleSnapshot {
            dim: band.dim,
            cond_dim: band.cond_dim,
            stack_weights: vec![1.0],
            members: vec![band.members[chosen].clone()],
        };
        Ok(single.sample_z_f64(cond, rng))
    }

    /// Exact pure-Rust CPU `f64` draw `z ~ q(z | y)` via coarse -> mid -> fine sampling + IDCT.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any band has invalid stack weights.
    pub fn sample_z_f64(&self, y: &[f64], rng: &mut Substream) -> Result<Vec<f64>, SbiError> {
        let c = self.encoder.forward_f64(y);
        let s_low = Self::sample_band_f64(&self.flow_low, &c, rng)?;
        let mut c_mid = c.clone();
        c_mid.extend_from_slice(&s_low);
        let s_mid = Self::sample_band_f64(&self.flow_mid, &c_mid, rng)?;
        let mut c_high = c_mid;
        c_high.extend_from_slice(&s_mid);
        let s_high = Self::sample_band_f64(&self.flow_high, &c_high, rng)?;
        let mut s_all = Vec::with_capacity(self.dim);
        s_all.extend_from_slice(&s_low);
        s_all.extend_from_slice(&s_mid);
        s_all.extend_from_slice(&s_high);
        Ok(self.invert_spectral_f64(&s_all))
    }

    /// Build `SbiDagFlowRef`-compliant coupling visit specs across all 3 frequency bands.
    #[must_use]
    pub fn coupling_visits(&self) -> Vec<CouplingVisitSpec> {
        let mut visits = Vec::new();
        for (offset, sub) in [
            (0_usize, &self.flow_low),
            (self.d_low, &self.flow_mid),
            (self.d_low + self.d_mid, &self.flow_high),
        ] {
            for v in sub.coupling_visits() {
                let mut full_mask = vec![false; self.dim];
                for (j, &flag) in v.mask.iter().enumerate() {
                    full_mask[offset + j] = flag;
                }
                visits.push(CouplingVisitSpec {
                    mask: full_mask,
                    edges: v
                        .edges
                        .iter()
                        .map(|&(src, dst)| (offset + src, offset + dst))
                        .collect(),
                });
            }
        }
        visits
    }

    /// Serialize all parameters as backend-free `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        fn push_lin(blobs: &mut Vec<NamedTensorBlob>, prefix: &str, l: &CpuSpecLinear) {
            blobs.push(NamedTensorBlob {
                name: format!("{prefix}.weight"),
                shape: vec![l.in_dim, l.out_dim],
                data: l.weight.clone(),
            });
            blobs.push(NamedTensorBlob {
                name: format!("{prefix}.bias"),
                shape: vec![l.out_dim],
                data: l.bias.clone(),
            });
        }
        let mut blobs = vec![
            NamedTensorBlob {
                name: "spectral.spec_mean".to_owned(),
                shape: vec![self.dim],
                data: self.spec_mean.clone(),
            },
            NamedTensorBlob {
                name: "spectral.spec_std".to_owned(),
                shape: vec![self.dim],
                data: self.spec_std.clone(),
            },
        ];
        push_lin(&mut blobs, "spectral.enc.fc1", &self.encoder.fc1);
        push_lin(&mut blobs, "spectral.enc.fc2", &self.encoder.fc2);
        push_lin(&mut blobs, "spectral.enc.skip", &self.encoder.skip);
        for (tag, sub) in [
            ("low", &self.flow_low),
            ("mid", &self.flow_mid),
            ("high", &self.flow_high),
        ] {
            for mut b in sub.to_named_tensor_blobs() {
                b.name = format!("spectral.{tag}.{}", b.name);
                blobs.push(b);
            }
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
    fn dct2d_radial_basis_is_exact_orthonormal_and_multiscale_flow_matches_cpu_f64() {
        // 1) Exact 2D DCT-II orthonormality Q^T Q = I to < 1e-12
        let (h, w) = (6_usize, 6_usize);
        let d = h * w;
        let q = make_dct2d_radial_f64(h, w);
        let mut max_err = 0.0_f64;
        for i in 0..d {
            for j in 0..d {
                let mut dot = 0.0_f64;
                for k in 0..d {
                    dot += q[k * d + i] * q[k * d + j];
                }
                let exp = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - exp).abs());
            }
        }
        assert!(max_err < 1e-12, "2D DCT-II not orthonormal: {max_err:.3e}");

        // 2) Train + Burn/CPU f64 & f32 parity + sampling + fail-closed validation
        let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x5350_4543, 0);
        let n = 24;
        let mut rows_z = Vec::with_capacity(n);
        let mut rows_y = Vec::with_capacity(n);
        for _ in 0..n {
            let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let y: Vec<f64> = z
                .iter()
                .map(|&v| 0.8 * v + 0.2 * rng.normal_f64())
                .collect();
            rows_z.push(z);
            rows_y.push(y);
        }
        let (s_mean, s_std) = SpectralMultiscaleFlow::fit_spectral_norm_f64(&rows_z, h, w).unwrap();
        let rows_s =
            SpectralMultiscaleFlow::transform_rows_to_spectral_f64(&rows_z, h, w, &s_mean, &s_std)
                .unwrap();

        let dev = Device::default().autodiff();
        let cfg = SpectralMultiscaleConfig {
            grid_h: h,
            grid_w: w,
            enc_dim: 24,
            num_members: 2,
            hidden_width: 32,
            seed: 77,
        };
        let mut model = SpectralMultiscaleFlow::new(cfg, &dev);
        let s_f32: Vec<f32> = rows_s
            .iter()
            .flat_map(|r| r.iter().map(|&v| v as f32))
            .collect();
        let y_f32: Vec<f32> = rows_y
            .iter()
            .flat_map(|r| r.iter().map(|&v| v as f32))
            .collect();
        let ts = Tensor::<1>::from_floats(s_f32.as_slice(), &dev).reshape([n, d]);
        let ty = Tensor::<1>::from_floats(y_f32.as_slice(), &dev).reshape([n, d]);

        let l0: f32 = model
            .train_loss_spectral(ts.clone(), ty.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-3)
            .with_cautious_weight_decay(true)
            .init();
        for _ in 0..8 {
            let lv = model.train_loss_spectral(ts.clone(), ty.clone());
            let gp = GradientsParams::from_grads(lv.backward(), &model);
            model = optim.step(3e-3, model, gp);
        }
        let l1: f32 = model
            .train_loss_spectral(ts.clone(), ty.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            l1 < l0,
            "SpectralMultiscaleFlow loss did not drop: {l0} -> {l1}"
        );

        let w_eq = vec![0.5_f64, 0.5_f64];
        let w_eq32 = [0.5_f32, 0.5_f32];
        let snap = model.export_cpu_snapshot(s_mean, s_std, w_eq.clone(), w_eq.clone(), w_eq);
        snap.validate(d, d).unwrap();
        let lp_burn: Vec<f32> = model
            .log_prob_spectral_stacked(ts, ty, &w_eq32, &w_eq32, &w_eq32)
            .into_data()
            .try_to_vec()
            .unwrap();
        let tol = if cfg!(feature = "cuda") { 1e-2 } else { 3e-4 };
        for i in 0..n {
            let lp64_s = snap.log_prob_s_f64(&rows_s[i], &rows_y[i]);
            let lp32_s =
                snap.log_prob_s_cpu_f32(&s_f32[i * d..(i + 1) * d], &y_f32[i * d..(i + 1) * d]);
            let lp64_z = snap.log_prob_z_f64(&rows_z[i], &rows_y[i]);
            assert!(
                (f64::from(lp_burn[i]) - lp64_s).abs() < tol,
                "SpectralMultiscale Burn vs f64 mismatch at {i}: {} vs {lp64_s}",
                lp_burn[i]
            );
            assert!(
                (lp32_s - lp64_s).abs() < 3e-4,
                "SpectralMultiscale cpu32 vs f64 mismatch at {i}: {lp32_s} vs {lp64_s}"
            );
            assert!(
                (lp64_z - (lp64_s + snap.spec_ld)).abs() < 1e-11,
                "pixel vs spectral log_prob mismatch at {i}"
            );
        }
        let draw = snap.sample_z_f64(&rows_y[0], &mut rng).unwrap();
        assert_eq!(draw.len(), d);
        assert!(draw.iter().all(|v| v.is_finite()));
        // Verify exact separable DCT/IDCT roundtrip
        let z_rt = snap.invert_spectral_f64(&snap.to_spectral_f64(&rows_z[0]));
        let rt_err = rows_z[0]
            .iter()
            .zip(z_rt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            rt_err < 1e-12,
            "separable DCT/IDCT roundtrip error: {rt_err:.3e}"
        );

        // Fail-closed validation (bad spec_std, mismatched spec_ld, bad band sum)
        let mut bad = snap.clone();
        bad.spec_std[0] = 0.0;
        assert!(bad.validate(d, d).is_err());
        let mut bad_ld = snap.clone();
        bad_ld.spec_ld += 1e-4;
        assert!(bad_ld.validate(d, d).is_err());
        let mut bad_band = snap.clone();
        bad_band.d_high += 1;
        assert!(bad_band.validate(d, d).is_err());
        assert!(!snap.to_named_tensor_blobs().is_empty());
        assert!(!snap.coupling_visits().is_empty());
    }
}
