//! Pure-Rust CPU `f64` runtime for `.numsbi/v1` dense `GraphIr` posteriors (`NormalizedPosterior`).
//!
//! Zero Burn, `CubeCL`, or GPU dependencies: enables `numenomics-sbi` and downstream pure-Rust
//! consumers (`numenomics sbi` CLI, Python, FFI, WASM, R, Julia) to contract-verify, validate,
//! score (`log q(theta | y)`), and sample (`theta ~ q(theta | y)`) directly from GPU-trained
//! `.numsbi/v1` `ArtifactPayloadV1::GraphIr` artifacts exported by `numenomics-sbi-train-gpu`.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::f64::consts::PI;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::cholesky_in_place;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{rqs_forward_1d, rqs_inverse_1d, rqs_params_per_dim, sample_chi2};
use crate::prism::artifact_v1::{CouplingVisitSpec, NamedTensorBlob};

/// Midpoint of the bounded GMM log-std transform matching `gmm_coupling` and `maf_rqs`.
pub const GRAPH_IR_GMM_LOG_STD_MID: f32 = -0.25;
/// Half-width of the bounded GMM log-std transform matching `gmm_coupling` and `maf_rqs`.
pub const GRAPH_IR_GMM_LOG_STD_HALF: f32 = 2.25;
/// Shifted-softplus offset `ln(e - 1)` so `softplus(asinh(0) + offset) == 1.0`.
pub const GRAPH_IR_SHIFTED_SP_OFFSET: f32 = 0.541_324_85_f32;
/// Minimum diagonal precision floor for `LowRankDiagGaussianBase`.
pub const MIN_DIAG_PREC: f64 = 1e-4;
/// Maximum diagonal precision ceiling for `LowRankDiagGaussianBase`.
pub const MAX_DIAG_PREC: f64 = 1e4;

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn hard_silu_f64(x: f64) -> f64 {
    x * (x + 3.0).clamp(0.0, 6.0) / 6.0
}

#[inline]
fn hard_silu_f32(x: f32) -> f32 {
    x * (x + 3.0).clamp(0.0, 6.0) / 6.0
}

#[inline]
fn shifted_softplus_arcsinh_f64(raw: f64) -> f64 {
    let x = raw.clamp(-1.0e18, 1.0e18);
    let z = x.asinh() + f64::from(GRAPH_IR_SHIFTED_SP_OFFSET);
    let sp = if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    };
    sp.max(1e-5)
}

#[inline]
fn shifted_softplus_arcsinh_f32(raw: f32) -> f32 {
    let x = raw.clamp(-1.0e18, 1.0e18);
    let z = x.asinh() + GRAPH_IR_SHIFTED_SP_OFFSET;
    let sp = if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    };
    sp.max(1e-5)
}

// ============================================================================
// Coordinate Support Bijection
// ============================================================================

/// Coordinate support specification matching `apin`'s `ParamBound`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SupportBoundSpec {
    Unbounded,
    Bounded { lo: f64, hi: f64 },
    Lower { lo: f64 },
    Upper { hi: f64 },
}

impl SupportBoundSpec {
    /// Validate finite ordered support parameters with finite interval span.
    #[must_use]
    pub fn is_valid(self) -> bool {
        match self {
            Self::Unbounded => true,
            Self::Bounded { lo, hi } => {
                lo.is_finite() && hi.is_finite() && hi > lo && (hi - lo).is_finite()
            }
            Self::Lower { lo } => lo.is_finite(),
            Self::Upper { hi } => hi.is_finite(),
        }
    }

    /// Check whether unconstrained coordinate `u` saturates the support chart boundary
    /// (matching [`crate::prism::ParamSupport`]: `|u| >= 36.0` for `Bounded`, `|u| >= 700.0` for
    /// half-bounded supports).
    #[must_use]
    pub fn is_saturated_u(self, u: f64) -> bool {
        if !u.is_finite() {
            return true;
        }
        match self {
            Self::Unbounded => false,
            Self::Bounded { .. } => u.abs() >= 36.0,
            Self::Lower { .. } | Self::Upper { .. } => u.abs() >= 700.0,
        }
    }

    /// Check whether `theta` lies strictly inside the open declared support.
    #[must_use]
    pub fn is_in_strict_support(self, theta: f64) -> bool {
        if !theta.is_finite() {
            return false;
        }
        match self {
            Self::Unbounded => true,
            Self::Bounded { lo, hi } => {
                lo.is_finite() && hi.is_finite() && theta > lo && theta < hi
            }
            Self::Lower { lo } => lo.is_finite() && theta > lo,
            Self::Upper { hi } => hi.is_finite() && theta < hi,
        }
    }

    /// Exact `f64` forward support map `theta -> (u, log|det du/dtheta|)`.
    /// Returns `None` if `theta` lies strictly outside declared support (or non-finite).
    /// When `clamp_interior` is `true`, values on closed interval boundaries (`theta == lo` or
    /// `theta == hi`) are nudged slightly into the open interior for training/validation; strictly
    /// out-of-support values (`theta < lo` or `theta > hi`) still return `None`.
    #[must_use]
    pub fn forward_f64(self, theta: f64, clamp_interior: bool) -> Option<(f64, f64)> {
        if !theta.is_finite() {
            return None;
        }
        match self {
            Self::Unbounded => Some((theta, 0.0)),
            Self::Bounded { lo, hi } => {
                let span = hi - lo;
                if !(span > 0.0 && span.is_finite()) {
                    return None;
                }
                if theta < lo || theta > hi {
                    return None;
                }
                let raw_p = (theta - lo) / span;
                if !clamp_interior && (raw_p <= 0.0 || raw_p >= 1.0) {
                    return None;
                }
                let p = if clamp_interior {
                    raw_p.clamp(1e-7, 1.0 - 1e-7)
                } else {
                    raw_p
                };
                let u = (p / (1.0 - p)).ln();
                let ld = -span.ln() - p.ln() - (1.0 - p).ln();
                Some((u, ld))
            }
            Self::Lower { lo } => {
                if !lo.is_finite() || theta < lo {
                    return None;
                }
                let diff = theta - lo;
                if !clamp_interior && diff <= 0.0 {
                    return None;
                }
                let d = if clamp_interior {
                    diff.max(1e-12)
                } else {
                    diff
                };
                let u = d.ln();
                Some((u, -u))
            }
            Self::Upper { hi } => {
                if !hi.is_finite() || theta > hi {
                    return None;
                }
                let diff = hi - theta;
                if !clamp_interior && diff <= 0.0 {
                    return None;
                }
                let d = if clamp_interior {
                    diff.max(1e-12)
                } else {
                    diff
                };
                let u = d.ln();
                Some((u, -u))
            }
        }
    }

    /// Exact `f64` inverse support map `u -> theta`.
    /// Clamps unbounded exponentials to `[-700, 700]` (matching `ParamSupport`) and keeps
    /// `Bounded` sigmoid outputs strictly interior so `forward_f64(inverse_f64(u), false)` remains
    /// finite across extreme `u`.
    #[must_use]
    pub fn inverse_f64(self, u: f64) -> f64 {
        match self {
            Self::Unbounded => u,
            Self::Bounded { lo, hi } => {
                let sig = if u >= 0.0 {
                    1.0 / (1.0 + (-u).exp())
                } else {
                    let eu = u.exp();
                    eu / (1.0 + eu)
                };
                let sig_safe = sig.clamp(1e-12, 1.0 - 1e-12);
                lo + (hi - lo) * sig_safe
            }
            Self::Lower { lo } => lo + u.clamp(-700.0, 700.0).exp(),
            Self::Upper { hi } => hi - u.clamp(-700.0, 700.0).exp(),
        }
    }
}

/// Forward support transform for a vector `theta -> (u, total_log_det)`.
#[must_use]
pub fn support_forward_vec(
    bounds: &[SupportBoundSpec],
    theta: &[f64],
    clamp_interior: bool,
) -> Option<(Vec<f64>, f64)> {
    if bounds.len() != theta.len() {
        return None;
    }
    let mut u = Vec::with_capacity(theta.len());
    let mut ld = 0.0_f64;
    for (&b, &t) in bounds.iter().zip(theta.iter()) {
        let (ui, ldi) = b.forward_f64(t, clamp_interior)?;
        u.push(ui);
        ld += ldi;
    }
    Some((u, ld))
}

/// Inverse support transform for a vector `u -> theta`.
#[must_use]
pub fn support_inverse_vec(bounds: &[SupportBoundSpec], u: &[f64]) -> Vec<f64> {
    bounds
        .iter()
        .zip(u.iter())
        .map(|(&b, &ui)| b.inverse_f64(ui))
        .collect()
}

// ============================================================================
// Isotropic RMS Observation Scaler
// ============================================================================

/// Train-only isotropic RMS observation standardizer with automatic heavy-tail/mixed-unit fallback.
///
/// When `max(std_j) / median(std_j) <= outlier_ratio_threshold` (default `100.0`), scales all
/// observation coordinates by the single global RMS `sqrt(mean_j var_j)` so low-variance pure-noise
/// sensors are never amplified relative to high-SNR sensors. Otherwise falls back to
/// `max(std_j, 0.1 * median(std))` per coordinate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IsotropicRmsScaler {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub used_isotropic: bool,
    pub max_to_median_std_ratio: f64,
}

impl IsotropicRmsScaler {
    /// Fit strictly on training observations `[N, D_y]`.
    ///
    /// # Panics
    /// Panics if `y_train` is empty, has zero width, inconsistent row widths, non-finite values,
    /// or `outlier_ratio_threshold <= 1.0`.
    #[must_use]
    pub fn fit_train_only(y_train: &[Vec<f64>], outlier_ratio_threshold: f64) -> Self {
        assert!(!y_train.is_empty(), "y_train must be non-empty");
        let n = y_train.len();
        let d = y_train[0].len();
        assert!(d >= 1, "observation dim must be >= 1");
        assert!(
            outlier_ratio_threshold > 1.0 && outlier_ratio_threshold.is_finite(),
            "outlier_ratio_threshold must be finite and > 1.0"
        );

        let mut mean = vec![0.0_f64; d];
        for row in y_train {
            assert_eq!(row.len(), d, "inconsistent observation dimension");
            for (j, &val) in row.iter().enumerate() {
                assert!(val.is_finite(), "y_train must contain only finite values");
                mean[j] += val;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }

        let mut var = vec![0.0_f64; d];
        for row in y_train {
            for (j, &val) in row.iter().enumerate() {
                let diff = val - mean[j];
                var[j] += diff * diff;
            }
        }
        for v in &mut var {
            *v /= n as f64;
        }

        let std_coord: Vec<f64> = var.iter().map(|v| v.sqrt().max(1e-6)).collect();
        let rms_global = (var.iter().sum::<f64>() / d as f64).sqrt().max(1e-6);

        let mut sorted = std_coord.clone();
        sorted.sort_by(f64::total_cmp);
        let med_std = if d % 2 == 1 {
            sorted[d / 2]
        } else {
            f64::midpoint(sorted[d / 2 - 1], sorted[d / 2])
        }
        .max(1e-6);
        let max_std = *sorted.last().unwrap_or(&1.0);
        let ratio = max_std / med_std;

        let (scale, used_isotropic) = if ratio > outlier_ratio_threshold {
            let floor = 0.1 * med_std;
            (std_coord.iter().map(|&s| s.max(floor)).collect(), false)
        } else {
            (vec![rms_global; d], true)
        };

        Self {
            mean,
            scale,
            used_isotropic,
            max_to_median_std_ratio: ratio,
        }
    }

    /// Transform a single observation vector.
    ///
    /// # Panics
    /// Panics if `row.len() != self.mean.len()`.
    #[must_use]
    pub fn transform_row(&self, row: &[f64]) -> Vec<f64> {
        assert_eq!(row.len(), self.mean.len(), "observation dimension mismatch");
        row.iter()
            .enumerate()
            .map(|(j, &v)| (v - self.mean[j]) / self.scale[j])
            .collect()
    }

    /// Transform a batch of observations into a flat row-major `Vec<f32>` for GPU upload.
    ///
    /// # Panics
    /// Panics if any row length differs from `self.mean.len()`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn transform_batch_f32(&self, rows: &[Vec<f64>]) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows.len() * self.mean.len());
        for row in rows {
            assert_eq!(row.len(), self.mean.len(), "observation dimension mismatch");
            for (j, &v) in row.iter().enumerate() {
                out.push(((v - self.mean[j]) / self.scale[j]) as f32);
            }
        }
        out
    }
}

// ============================================================================
// Stage-0 Schur-Complement Transport
// ============================================================================

/// Configuration for fitting a [`Stage0SchurTransport`] strictly on `Train` joint samples.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0TransportConfig {
    /// Shrinkage weight `alpha in [0, 1]` toward isotropic diagonal variance.
    pub shrinkage_alpha: f64,
    /// Strictly positive ridge floor `lambda > 0` added to covariance diagonal for guaranteed SPD.
    pub ridge_lambda: f64,
}

impl Default for Stage0TransportConfig {
    fn default() -> Self {
        Self {
            shrinkage_alpha: 0.05,
            ridge_lambda: 1e-4,
        }
    }
}

fn factor_spd_lower(a: &[f64], n: usize) -> Result<Vec<f64>, SbiError> {
    if n == 0 || a.len() != n * n {
        return Err(SbiError::DimensionMismatch {
            expected: n * n,
            actual: a.len(),
        });
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            l[i * n + j] = f64::midpoint(a[i * n + j], a[j * n + i]);
        }
    }
    let trace_scale = (0..n).map(|i| l[i * n + i].abs()).sum::<f64>() / (n as f64);
    let pivot_floor = (trace_scale.sqrt() * 1e-12).max(1e-150);
    cholesky_in_place(&mut l, n).map_err(|(idx, pivot)| SbiError::NumericalFailure {
        detail: format!("Stage0SchurTransport Cholesky pivot non-positive at index {idx}: {pivot}"),
    })?;
    for i in 0..n {
        if !l[i * n + i].is_finite() || l[i * n + i] <= pivot_floor {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "Stage0SchurTransport Cholesky diagonal non-finite/tiny at index {i}: {}",
                    l[i * n + i]
                ),
            });
        }
        for j in (i + 1)..n {
            l[i * n + j] = 0.0;
        }
    }
    Ok(l)
}

fn solve_lower(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

fn solve_lower_t(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Frozen conditional affine Gaussian transport `T_0(z_T | z_C)` for a specific conditioning mask.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchurConditionalTransform {
    /// Target dimension `|T| >= 1`.
    pub target_dim: usize,
    /// Conditional mean `mu_{T|C}` (`[target_dim]`).
    pub mean: Vec<f64>,
    /// Lower-triangular Cholesky factor `L_{T|C}` (`[target_dim * target_dim]`, row-major).
    pub chol_lower: Vec<f64>,
    /// Exact log-determinant of the whitening transform `-sum_i log L_{ii}`.
    pub log_det_whiten: f64,
}

impl SchurConditionalTransform {
    /// Exact `f64` forward whitening `eps = L^{-1} (z_t - mean)` and exact `log |det J|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `z_t.len() != self.target_dim` or contains non-finite values.
    pub fn whiten_f64(&self, z_t: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if z_t.len() != self.target_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.target_dim,
                actual: z_t.len(),
            });
        }
        if !z_t.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite target vector in SchurConditionalTransform::whiten_f64"
                    .to_owned(),
            });
        }
        let diff: Vec<f64> = z_t
            .iter()
            .zip(self.mean.iter())
            .map(|(a, b)| a - b)
            .collect();
        let eps = solve_lower(&self.chol_lower, self.target_dim, &diff);
        Ok((eps, self.log_det_whiten))
    }

    /// Exact `f64` inverse unwhitening `z_t = mean + L eps` and exact `log |det J^{-1}|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `eps.len() != self.target_dim` or contains non-finite values.
    pub fn unwhiten_f64(&self, eps: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if eps.len() != self.target_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.target_dim,
                actual: eps.len(),
            });
        }
        if !eps.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite latent vector in SchurConditionalTransform::unwhiten_f64"
                    .to_owned(),
            });
        }
        let d = self.target_dim;
        let mut z_t = self.mean.clone();
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..=i {
                acc += self.chol_lower[i * d + j] * eps[j];
            }
            z_t[i] += acc;
        }
        Ok((z_t, -self.log_det_whiten))
    }

    /// Exact `f64` conditional Gaussian `log p_0(z_t | z_C)` in zero gradient steps.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `z_t` has wrong length or non-finite values.
    pub fn log_density_f64(&self, z_t: &[f64]) -> Result<f64, SbiError> {
        let (eps, ld) = self.whiten_f64(z_t)?;
        let quad: f64 = eps.iter().map(|v| v * v).sum();
        let d = self.target_dim as f64;
        Ok(-0.5 * (d * (2.0 * core::f64::consts::PI).ln() + quad) + ld)
    }
}

/// Train-only Ridge-Cholesky joint Gaussian summary supporting both standard SBI Stage-0
/// transport and arbitrary conditioning masks `p_0(z_T | z_C)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0SchurTransport {
    /// Total joint dimension `D_joint = d_theta + d_y`.
    pub joint_dim: usize,
    /// Leading parameter dimension `d_theta` (for standard SBI convenience).
    pub theta_dim: usize,
    /// Joint empirical mean `[joint_dim]` fitted strictly on `Train`.
    pub mean: Vec<f64>,
    /// Ridge-shrunk SPD joint covariance `[joint_dim * joint_dim]` fitted strictly on `Train`.
    pub cov: Vec<f64>,
}

impl Stage0SchurTransport {
    /// Fit `(mean, cov)` strictly in `f64` from `n_train` row-major joint samples `[n_train, joint_dim]`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid config, insufficient data (`n_train < 2`), dimension mismatch,
    /// or non-finite inputs.
    pub fn fit_train_joint(
        z_train: &[f64],
        n_train: usize,
        joint_dim: usize,
        theta_dim: usize,
        cfg: &Stage0TransportConfig,
    ) -> Result<Self, SbiError> {
        if joint_dim == 0 || theta_dim == 0 || theta_dim > joint_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!("invalid joint_dim={joint_dim}, theta_dim={theta_dim}"),
            });
        }
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: format!("Stage0SchurTransport requires n_train >= 2, got {n_train}"),
            });
        }
        if z_train.len() != n_train * joint_dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * joint_dim,
                actual: z_train.len(),
            });
        }
        if !cfg.shrinkage_alpha.is_finite()
            || !(0.0..=1.0).contains(&cfg.shrinkage_alpha)
            || !cfg.ridge_lambda.is_finite()
            || cfg.ridge_lambda <= 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "invalid Stage0TransportConfig (alpha={}, ridge={})",
                    cfg.shrinkage_alpha, cfg.ridge_lambda
                ),
            });
        }
        if !z_train.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite entry in z_train for Stage0SchurTransport".to_owned(),
            });
        }

        let inv_n = 1.0 / (n_train as f64);
        let mut mean = vec![0.0_f64; joint_dim];
        for i in 0..n_train {
            let row = &z_train[i * joint_dim..(i + 1) * joint_dim];
            for j in 0..joint_dim {
                mean[j] += row[j] * inv_n;
            }
        }

        let inv_df = 1.0 / ((n_train - 1) as f64);
        let mut cov = vec![0.0_f64; joint_dim * joint_dim];
        for i in 0..n_train {
            let row = &z_train[i * joint_dim..(i + 1) * joint_dim];
            for a in 0..joint_dim {
                let da = row[a] - mean[a];
                for b in 0..=a {
                    cov[a * joint_dim + b] += da * (row[b] - mean[b]) * inv_df;
                }
            }
        }
        let mut avg_var = 0.0_f64;
        for a in 0..joint_dim {
            avg_var += cov[a * joint_dim + a];
            for b in 0..a {
                cov[b * joint_dim + a] = cov[a * joint_dim + b];
            }
        }
        let raw_avg_var = (avg_var / (joint_dim as f64)).max(0.0);
        let scale_ref = if raw_avg_var > 0.0 { raw_avg_var } else { 1.0 };
        let eff_ridge = (cfg.ridge_lambda * scale_ref).max(1e-30);
        let iso = cfg.shrinkage_alpha * raw_avg_var + eff_ridge;
        let keep = 1.0 - cfg.shrinkage_alpha;
        for a in 0..joint_dim {
            for b in 0..joint_dim {
                cov[a * joint_dim + b] *= keep;
            }
            cov[a * joint_dim + a] += iso;
        }
        let _ = factor_spd_lower(&cov, joint_dim)?;

        Ok(Self {
            joint_dim,
            theta_dim,
            mean,
            cov,
        })
    }

    /// Convenience wrapper over [`Self::condition_on_mask`] accepting a boolean observation mask.
    ///
    /// # Errors
    /// Returns [`SbiError`] on mask mismatch, empty target set, or non-finite observed coordinates.
    pub fn condition_on_bool_mask(
        &self,
        z_obs: &[f64],
        obs_mask: &[bool],
    ) -> Result<SchurConditionalTransform, SbiError> {
        if obs_mask.len() != self.joint_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.joint_dim,
                actual: obs_mask.len(),
            });
        }
        let mut cond_indices = Vec::new();
        let mut target_indices = Vec::new();
        for (i, &is_obs) in obs_mask.iter().enumerate() {
            if is_obs {
                cond_indices.push(i);
            } else {
                target_indices.push(i);
            }
        }
        self.condition_on_mask(z_obs, &cond_indices, &target_indices)
    }

    /// Compute the exact Schur-complement conditional transport `T_0(z_T | z_C)` for any disjoint
    /// `(cond_indices, target_indices)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if indices are invalid/overlapping or observed values are non-finite.
    pub fn condition_on_mask(
        &self,
        z_obs: &[f64],
        cond_indices: &[usize],
        target_indices: &[usize],
    ) -> Result<SchurConditionalTransform, SbiError> {
        let d = self.joint_dim;
        if z_obs.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: z_obs.len(),
            });
        }
        if target_indices.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: "target_indices must be non-empty".to_owned(),
            });
        }
        let mut seen = vec![0_u8; d];
        for &c in cond_indices {
            if c >= d {
                return Err(SbiError::InvalidConfig {
                    detail: format!("cond index {c} out of bounds 0..{d}"),
                });
            }
            if seen[c] != 0 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("duplicate cond index {c}"),
                });
            }
            seen[c] = 1;
            if !z_obs[c].is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: format!("observed conditioning value z_obs[{c}] is non-finite"),
                });
            }
        }
        for &t in target_indices {
            if t >= d {
                return Err(SbiError::InvalidConfig {
                    detail: format!("target index {t} out of bounds 0..{d}"),
                });
            }
            if seen[t] == 1 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("index {t} appears in both cond_indices and target_indices"),
                });
            }
            if seen[t] == 2 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("duplicate target index {t}"),
                });
            }
            seen[t] = 2;
        }

        let nt = target_indices.len();
        let nc = cond_indices.len();
        let mut mu_t: Vec<f64> = target_indices.iter().map(|&i| self.mean[i]).collect();
        let mut sig_tt = vec![0.0_f64; nt * nt];
        for (a, &ta) in target_indices.iter().enumerate() {
            for (b, &tb) in target_indices.iter().enumerate() {
                sig_tt[a * nt + b] = self.cov[ta * d + tb];
            }
        }

        if nc == 0 {
            let chol_lower = factor_spd_lower(&sig_tt, nt)?;
            let log_det_whiten: f64 = -(0..nt).map(|i| chol_lower[i * nt + i].ln()).sum::<f64>();
            return Ok(SchurConditionalTransform {
                target_dim: nt,
                mean: mu_t,
                chol_lower,
                log_det_whiten,
            });
        }

        let mut sig_cc = vec![0.0_f64; nc * nc];
        for (a, &ca) in cond_indices.iter().enumerate() {
            for (b, &cb) in cond_indices.iter().enumerate() {
                sig_cc[a * nc + b] = self.cov[ca * d + cb];
            }
        }
        let l_cc = factor_spd_lower(&sig_cc, nc)?;
        let diff_c: Vec<f64> = cond_indices
            .iter()
            .map(|&c| z_obs[c] - self.mean[c])
            .collect();
        let sol_c = solve_lower_t(&l_cc, nc, &solve_lower(&l_cc, nc, &diff_c));

        for (a, &ta) in target_indices.iter().enumerate() {
            let mut shift = 0.0_f64;
            for (b, &cb) in cond_indices.iter().enumerate() {
                shift += self.cov[ta * d + cb] * sol_c[b];
            }
            mu_t[a] += shift;
        }

        let mut v_cols = vec![0.0_f64; nt * nc];
        for (a, &ta) in target_indices.iter().enumerate() {
            let col_ct: Vec<f64> = cond_indices
                .iter()
                .map(|&cb| self.cov[cb * d + ta])
                .collect();
            let v_a = solve_lower(&l_cc, nc, &col_ct);
            v_cols[a * nc..(a + 1) * nc].copy_from_slice(&v_a);
        }
        for a in 0..nt {
            for b in 0..=a {
                let mut dot = 0.0_f64;
                for k in 0..nc {
                    dot += v_cols[a * nc + k] * v_cols[b * nc + k];
                }
                let val = sig_tt[a * nt + b] - dot;
                sig_tt[a * nt + b] = val;
                sig_tt[b * nt + a] = val;
            }
        }

        let chol_lower = factor_spd_lower(&sig_tt, nt)?;
        let log_det_whiten: f64 = -(0..nt).map(|i| chol_lower[i * nt + i].ln()).sum::<f64>();
        Ok(SchurConditionalTransform {
            target_dim: nt,
            mean: mu_t,
            chol_lower,
            log_det_whiten,
        })
    }

    /// Standard SBI convenience conditional `T_0(w_theta | y_obs)` where `cond = theta_dim..joint_dim`
    /// and `target = 0..theta_dim`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `y_obs.len() != joint_dim - theta_dim` or contains non-finite values.
    pub fn condition_standard_sbi(
        &self,
        y_obs: &[f64],
    ) -> Result<SchurConditionalTransform, SbiError> {
        let obs_dim = self.joint_dim.saturating_sub(self.theta_dim);
        if y_obs.len() != obs_dim {
            return Err(SbiError::DimensionMismatch {
                expected: obs_dim,
                actual: y_obs.len(),
            });
        }
        let mut z_full = vec![0.0_f64; self.joint_dim];
        z_full[self.theta_dim..].copy_from_slice(y_obs);
        let cond: Vec<usize> = (self.theta_dim..self.joint_dim).collect();
        let target: Vec<usize> = (0..self.theta_dim).collect();
        self.condition_on_mask(&z_full, &cond, &target)
    }
}

/// Train-only exact analytical LOO-GCV Ridge-Cholesky Stage-0 residual transport `T_0(u | x)`
/// (`ArtifactCapability::NormalizedPosterior`).
///
/// Fits `W* = (X_c^T X_c + lambda* I)^{-1} X_c^T U_c` strictly on `Train` in pure `f64` using
/// cyclic Jacobi eigendecomposition of `G = (1/N) X_c^T X_c` and closed-form Generalized
/// Cross-Validation (`GCV(lambda)`) over a scale-invariant log grid plus `lambda = +inf`
/// (`W = 0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage0RidgeTransport {
    /// Parameter dimension `d_theta >= 1`.
    pub param_dim: usize,
    /// Observation dimension `d_obs >= 1`.
    pub obs_dim: usize,
    /// Train mean of `u` (`[param_dim]`).
    pub mean_u: Vec<f64>,
    /// Train mean of `x` (`[obs_dim]`).
    pub mean_x: Vec<f64>,
    /// LOO-GCV Ridge regression weights `W*` (`[obs_dim * param_dim]`, row-major `[obs_dim, param_dim]`).
    pub weight: Vec<f64>,
    /// Lower-triangular Cholesky factor `L_res` of residual covariance (`[param_dim * param_dim]`).
    pub chol_lower: Vec<f64>,
    /// Exact constant whitening log-determinant `-sum_i log L_res[i, i]`.
    pub log_det_whiten: f64,
    /// Selected LOO-GCV ridge penalty (`None` when `lambda = +inf`, i.e., `W* = 0`).
    pub selected_ridge: Option<f64>,
}

/// Pure-`f64` cyclic Jacobi eigendecomposition of an `n x n` symmetric matrix `A = V diag(e) V^T`.
fn jacobi_sym_eigen(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = f64::midpoint(sym[i * n + j], sym[j * n + i]);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let diag_scale = (0..n).map(|i| a[i * n + i].abs()).fold(0.0_f64, f64::max);
    let tol = (diag_scale * 1e-13).max(1e-30);
    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let np = c * akp - s * akq;
                    let nq = s * akp + c * akq;
                    a[k * n + p] = np;
                    a[p * n + k] = np;
                    a[k * n + q] = nq;
                    a[q * n + k] = nq;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }
    let eigs = (0..n).map(|i| a[i * n + i].max(0.0)).collect();
    (eigs, v)
}

impl Stage0RidgeTransport {
    /// Fit LOO-GCV Ridge-Cholesky `T_0(u | x)` strictly on `Train` pairs `(u_rows, x_rows)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid dimensions, `< 2` rows, non-finite values, or Cholesky failure.
    pub fn fit_train_only(
        u_rows: &[Vec<f64>],
        x_rows: &[Vec<f64>],
        ridge_floor: f64,
    ) -> Result<Self, SbiError> {
        let n = u_rows.len();
        if n < 2 || x_rows.len() != n {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "Stage0RidgeTransport requires >= 2 matched rows, got u={n}, x={}",
                    x_rows.len()
                ),
            });
        }
        let param_dim = u_rows[0].len();
        let obs_dim = x_rows[0].len();
        if param_dim == 0 || obs_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "Stage0RidgeTransport requires param_dim >= 1 and obs_dim >= 1 (got {param_dim}, {obs_dim})"
                ),
            });
        }
        if !ridge_floor.is_finite() || ridge_floor <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("invalid ridge_floor={ridge_floor}"),
            });
        }
        for (i, (u, x)) in u_rows.iter().zip(x_rows.iter()).enumerate() {
            if u.len() != param_dim || x.len() != obs_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: param_dim + obs_dim,
                    actual: u.len() + x.len(),
                });
            }
            if !u.iter().all(|v| v.is_finite()) || !x.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite entry at row {i} in Stage0RidgeTransport"),
                });
            }
        }

        let inv_n = 1.0 / (n as f64);
        let mut mean_u = vec![0.0_f64; param_dim];
        let mut mean_x = vec![0.0_f64; obs_dim];
        for (u, x) in u_rows.iter().zip(x_rows.iter()) {
            for j in 0..param_dim {
                mean_u[j] += u[j] * inv_n;
            }
            for i in 0..obs_dim {
                mean_x[i] += x[i] * inv_n;
            }
        }

        let mut gram = vec![0.0_f64; obs_dim * obs_dim];
        let mut cross = vec![0.0_f64; obs_dim * param_dim];
        let mut tr_uu = 0.0_f64;
        let mut dx = vec![0.0_f64; obs_dim];
        let mut du = vec![0.0_f64; param_dim];
        for (u, x) in u_rows.iter().zip(x_rows.iter()) {
            for i in 0..obs_dim {
                dx[i] = x[i] - mean_x[i];
            }
            for j in 0..param_dim {
                du[j] = u[j] - mean_u[j];
                tr_uu += du[j] * du[j] * inv_n;
            }
            for a in 0..obs_dim {
                let dxa = dx[a] * inv_n;
                for b in 0..=a {
                    gram[a * obs_dim + b] += dxa * dx[b];
                }
                for j in 0..param_dim {
                    cross[a * param_dim + j] += dxa * du[j];
                }
            }
        }
        for a in 0..obs_dim {
            for b in 0..a {
                gram[b * obs_dim + a] = gram[a * obs_dim + b];
            }
        }

        let (eigs, vecs) = jacobi_sym_eigen(&gram, obs_dim);
        let avg_eig = (eigs.iter().sum::<f64>() / (obs_dim as f64)).max(0.0);

        let mut proj = vec![0.0_f64; obs_dim * param_dim];
        let mut p_norm2 = vec![0.0_f64; obs_dim];
        for k in 0..obs_dim {
            let mut n2 = 0.0_f64;
            for j in 0..param_dim {
                let mut acc = 0.0_f64;
                for i in 0..obs_dim {
                    acc += vecs[i * obs_dim + k] * cross[i * param_dim + j];
                }
                proj[k * param_dim + j] = acc;
                n2 += acc * acc;
            }
            p_norm2[k] = n2;
        }

        let gcv_zero = tr_uu.max(1e-30);
        let mut best_gcv = gcv_zero * 0.999;
        let mut selected_ridge: Option<f64> = None;
        if avg_eig > 1e-24 {
            for g_idx in 0..25 {
                let exp10 = -5.0 + 11.0 * f64::from(g_idx) / 24.0;
                let lam = avg_eig * 10.0_f64.powf(exp10);
                let mut df = 0.0_f64;
                let mut explained = 0.0_f64;
                for k in 0..obs_dim {
                    let ek = eigs[k];
                    let denom_k = ek + lam;
                    df += ek / denom_k;
                    explained += p_norm2[k] * (ek + 2.0 * lam) / (denom_k * denom_k);
                }
                let mse = (tr_uu - explained).max(1e-30);
                let gcv_denom = (1.0 - df / (n as f64)).max(0.05);
                let gcv = mse / (gcv_denom * gcv_denom);
                if gcv.is_finite() && gcv < best_gcv {
                    best_gcv = gcv;
                    selected_ridge = Some(lam);
                }
            }
        }

        let mut weight = vec![0.0_f64; obs_dim * param_dim];
        if let Some(lam) = selected_ridge {
            for i in 0..obs_dim {
                for j in 0..param_dim {
                    let mut acc = 0.0_f64;
                    for k in 0..obs_dim {
                        acc += vecs[i * obs_dim + k] * (proj[k * param_dim + j] / (eigs[k] + lam));
                    }
                    weight[i * param_dim + j] = acc;
                }
            }
        }

        let inv_df = 1.0 / ((n - 1) as f64);
        let mut cov_res = vec![0.0_f64; param_dim * param_dim];
        let mut res = vec![0.0_f64; param_dim];
        for (u, x) in u_rows.iter().zip(x_rows.iter()) {
            for i in 0..obs_dim {
                dx[i] = x[i] - mean_x[i];
            }
            for j in 0..param_dim {
                let mut pred = mean_u[j];
                if selected_ridge.is_some() {
                    for i in 0..obs_dim {
                        pred += dx[i] * weight[i * param_dim + j];
                    }
                }
                res[j] = u[j] - pred;
            }
            for a in 0..param_dim {
                for b in 0..=a {
                    cov_res[a * param_dim + b] += res[a] * res[b] * inv_df;
                }
            }
        }
        let mut avg_var = 0.0_f64;
        for a in 0..param_dim {
            avg_var += cov_res[a * param_dim + a];
            for b in 0..a {
                cov_res[b * param_dim + a] = cov_res[a * param_dim + b];
            }
        }
        let raw_avg_var = (avg_var / (param_dim as f64)).max(0.0);
        let scale_ref = if raw_avg_var > 0.0 { raw_avg_var } else { 1.0 };
        let eff_ridge = (ridge_floor * scale_ref).max(1e-30);
        for a in 0..param_dim {
            cov_res[a * param_dim + a] += eff_ridge;
        }

        let chol_lower = factor_spd_lower(&cov_res, param_dim)?;
        let log_det_whiten: f64 = -(0..param_dim)
            .map(|i| chol_lower[i * param_dim + i].ln())
            .sum::<f64>();

        Ok(Self {
            param_dim,
            obs_dim,
            mean_u,
            mean_x,
            weight,
            chol_lower,
            log_det_whiten,
            selected_ridge,
        })
    }

    /// Fail-closed structural and Cholesky-pivot validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch, non-finite entries, non-positive Cholesky
    /// pivots, or inconsistent `log_det_whiten`.
    pub fn validate(
        &self,
        expected_param_dim: usize,
        expected_obs_dim: usize,
    ) -> Result<(), SbiError> {
        if self.param_dim == 0
            || self.obs_dim == 0
            || self.param_dim != expected_param_dim
            || self.obs_dim != expected_obs_dim
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "Stage0RidgeTransport dims ({}, {}) != ({}, {})",
                    self.param_dim, self.obs_dim, expected_param_dim, expected_obs_dim
                ),
            });
        }
        let w_len =
            self.obs_dim
                .checked_mul(self.param_dim)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "Stage0RidgeTransport obs_dim * param_dim overflow".to_owned(),
                })?;
        let l_len =
            self.param_dim
                .checked_mul(self.param_dim)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "Stage0RidgeTransport param_dim * param_dim overflow".to_owned(),
                })?;
        if self.mean_u.len() != self.param_dim
            || self.mean_x.len() != self.obs_dim
            || self.weight.len() != w_len
            || self.chol_lower.len() != l_len
        {
            return Err(SbiError::InvalidConfig {
                detail: "Stage0RidgeTransport buffer length mismatch".to_owned(),
            });
        }
        if !self.mean_u.iter().all(|v| v.is_finite())
            || !self.mean_x.iter().all(|v| v.is_finite())
            || !self.weight.iter().all(|v| v.is_finite())
            || !self.chol_lower.iter().all(|v| v.is_finite())
            || !self.log_det_whiten.is_finite()
        {
            return Err(SbiError::InvalidConfig {
                detail: "Stage0RidgeTransport contains non-finite parameters".to_owned(),
            });
        }
        if let Some(lam) = self.selected_ridge
            && !(lam.is_finite() && lam >= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("Stage0RidgeTransport invalid selected_ridge={lam}"),
            });
        }
        let mut expected_ld = 0.0_f64;
        for i in 0..self.param_dim {
            let diag = self.chol_lower[i * self.param_dim + i];
            if !(diag.is_finite() && diag > 0.0) {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "Stage0RidgeTransport non-positive Cholesky diagonal at {i}: {diag}"
                    ),
                });
            }
            expected_ld -= diag.ln();
        }
        if !expected_ld.is_finite()
            || (self.log_det_whiten - expected_ld).abs() > 1e-6 * (1.0 + expected_ld.abs())
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "Stage0RidgeTransport log_det_whiten ({}) disagrees with Cholesky diagonal ({expected_ld})",
                    self.log_det_whiten
                ),
            });
        }
        Ok(())
    }

    fn conditional_mean(&self, x: &[f64]) -> Result<Vec<f64>, SbiError> {
        if x.len() != self.obs_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.obs_dim,
                actual: x.len(),
            });
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite observation x in Stage0RidgeTransport".to_owned(),
            });
        }
        let mut mu = self.mean_u.clone();
        if self.selected_ridge.is_some() {
            for (i, (&xi, &mxi)) in x.iter().zip(self.mean_x.iter()).enumerate() {
                let dxi = xi - mxi;
                let row = &self.weight[i * self.param_dim..(i + 1) * self.param_dim];
                for j in 0..self.param_dim {
                    mu[j] += dxi * row[j];
                }
            }
        }
        if !mu.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "Stage0RidgeTransport conditional mean overflowed".to_owned(),
            });
        }
        Ok(mu)
    }

    /// Exact `f64` forward whitening `z = L_res^{-1} (u - mu_u - (x - mu_x) W*)` and `log |det J|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn whiten_f64(&self, u: &[f64], x: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if u.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: u.len(),
            });
        }
        if !u.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite u in Stage0RidgeTransport::whiten_f64".to_owned(),
            });
        }
        let mu = self.conditional_mean(x)?;
        let diff: Vec<f64> = u.iter().zip(mu.iter()).map(|(a, b)| a - b).collect();
        let z = solve_lower(&self.chol_lower, self.param_dim, &diff);
        if !z.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "Stage0RidgeTransport::whiten_f64 overflowed".to_owned(),
            });
        }
        Ok((z, self.log_det_whiten))
    }

    /// Exact `f64` inverse unwhitening `u = mu_u + (x - mu_x) W* + L_res z` and `log |det J^{-1}|`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn unwhiten_f64(&self, z: &[f64], x: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if z.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: z.len(),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite z in Stage0RidgeTransport::unwhiten_f64".to_owned(),
            });
        }
        let mut u = self.conditional_mean(x)?;
        let d = self.param_dim;
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..=i {
                acc += self.chol_lower[i * d + j] * z[j];
            }
            u[i] += acc;
        }
        if !u.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "Stage0RidgeTransport::unwhiten_f64 overflowed".to_owned(),
            });
        }
        Ok((u, -self.log_det_whiten))
    }
}

/// Backend-free CPU `f64` Stage-0 residual preprocessor inside [`ExportedDensePosterior`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedStage0 {
    Ridge(Stage0RidgeTransport),
    Schur(Stage0SchurTransport),
}

impl ExportedStage0 {
    /// Fail-closed structural and SPD validation for untrusted serialized snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions, finiteness, or Cholesky pivots are invalid.
    pub fn validate(&self, param_dim: usize, obs_dim: usize) -> Result<(), SbiError> {
        match self {
            Self::Ridge(r) => r.validate(param_dim, obs_dim),
            Self::Schur(s) => {
                let expected_joint =
                    param_dim
                        .checked_add(obs_dim)
                        .ok_or_else(|| SbiError::InvalidConfig {
                            detail: "param_dim + obs_dim overflow".to_owned(),
                        })?;
                let cov_len = expected_joint.checked_mul(expected_joint).ok_or_else(|| {
                    SbiError::InvalidConfig {
                        detail: "joint_dim * joint_dim overflow".to_owned(),
                    }
                })?;
                if s.joint_dim != expected_joint || s.theta_dim != param_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "stage0 dims ({}, {}) do not match ({}, {})",
                            s.joint_dim, s.theta_dim, expected_joint, param_dim
                        ),
                    });
                }
                if s.mean.len() != expected_joint
                    || s.cov.len() != cov_len
                    || !s.mean.iter().all(|v| v.is_finite())
                    || !s.cov.iter().all(|v| v.is_finite())
                {
                    return Err(SbiError::InvalidConfig {
                        detail: "stage0 mean/cov shape mismatch or non-finite entries".to_owned(),
                    });
                }
                let _ = factor_spd_lower(&s.cov, expected_joint)?;
                Ok(())
            }
        }
    }

    /// Exact `f64` forward whitening `(u, x) -> (z, log |det dz/du|)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn whiten_f64(&self, u: &[f64], x: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        match self {
            Self::Ridge(r) => r.whiten_f64(u, x),
            Self::Schur(s) => s.condition_standard_sbi(x)?.whiten_f64(u),
        }
    }

    /// Exact `f64` inverse unwhitening `(z, x) -> (u, log |det du/dz|)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn unwhiten_f64(&self, z: &[f64], x: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        match self {
            Self::Ridge(r) => r.unwhiten_f64(z, x),
            Self::Schur(s) => s.condition_standard_sbi(x)?.unwhiten_f64(z),
        }
    }

    /// Exact whitening log-determinant `log |det dz/du|` for scaled observation `x`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on observation length mismatch or non-finite values.
    pub fn log_det_whiten_for_obs(&self, x: &[f64]) -> Result<f64, SbiError> {
        match self {
            Self::Ridge(r) => {
                let _ = r.conditional_mean(x)?;
                Ok(r.log_det_whiten)
            }
            Self::Schur(s) => Ok(s.condition_standard_sbi(x)?.log_det_whiten),
        }
    }
}

// ============================================================================
// Pure-Rust CPU Primitives: Conformal Möbius & Low-Rank + Diagonal Base
// ============================================================================

/// Checked cancellation-free `f64` `Spin+(D, 1)` conformal Möbius bijection (fail-closed, never panics).
fn conformal_mobius_forward_checked_f64(u: &[f64], a: &[f64]) -> Option<(Vec<f64>, f64)> {
    let d = u.len();
    if d == 0
        || a.len() != d
        || !u.iter().all(|v| v.is_finite())
        || !a.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let r2: f64 = u.iter().map(|v| v * v).sum();
    if !r2.is_finite() {
        return None;
    }
    let s = (1.0 + r2).sqrt();
    let inv_s = 1.0 / s;
    let x2 = r2 / (1.0 + r2);
    let a2: f64 = a.iter().map(|v| v * v).sum();
    if !(a2.is_finite() && a2 < 1.0) {
        return None;
    }
    let ax: f64 = u
        .iter()
        .zip(a.iter())
        .map(|(ui, ai)| (ui * inv_s) * ai)
        .sum();
    let denom = (1.0 + 2.0 * ax + a2 * x2).max(1e-15);
    let one_m_a2 = (1.0 - a2).max(1e-15);
    let c_a = 1.0 + 2.0 * ax + x2;
    let scale = s / (one_m_a2 * denom).sqrt();
    let v: Vec<f64> = u
        .iter()
        .zip(a.iter())
        .map(|(ui, ai)| (c_a * ai + one_m_a2 * (ui * inv_s)) * scale)
        .collect();
    let log_det = 0.5 * (d as f64 - 2.0) * (one_m_a2.ln() - denom.ln());
    if !log_det.is_finite() || !v.iter().all(|val| val.is_finite()) {
        return None;
    }
    Some((v, log_det))
}

/// Exact cancellation-free `f64` reference implementation of the `Spin+(D, 1)` conformal
/// Möbius bijection (`a` must satisfy `||a|| < 1`).
///
/// # Panics
/// Panics if `u.len() != a.len()`, any entry is non-finite, or `||a||^2 >= 1`.
#[must_use]
pub fn conformal_mobius_forward_f64(u: &[f64], a: &[f64]) -> (Vec<f64>, f64) {
    assert_eq!(u.len(), a.len(), "u and a dimensions must match");
    assert!(
        u.iter().all(|v| v.is_finite()),
        "input u must contain only finite values"
    );
    assert!(
        a.iter().all(|v| v.is_finite()),
        "Mobius parameter a must contain only finite values"
    );
    let d = u.len();
    let r2: f64 = u.iter().map(|v| v * v).sum();
    let s = (1.0 + r2).sqrt();
    let inv_s = 1.0 / s;
    let x2 = r2 / (1.0 + r2);
    let a2: f64 = a.iter().map(|v| v * v).sum();
    assert!(a2 < 1.0, "Mobius parameter ||a||^2 must be strictly < 1");
    let ax: f64 = u
        .iter()
        .zip(a.iter())
        .map(|(ui, ai)| (ui * inv_s) * ai)
        .sum();
    let denom = (1.0 + 2.0 * ax + a2 * x2).max(1e-15);
    let one_m_a2 = (1.0 - a2).max(1e-15);
    let c_a = 1.0 + 2.0 * ax + x2;
    let scale = s / (one_m_a2 * denom).sqrt();
    let v: Vec<f64> = u
        .iter()
        .zip(a.iter())
        .map(|(ui, ai)| (c_a * ai + one_m_a2 * (ui * inv_s)) * scale)
        .collect();
    let log_det = 0.5 * (d as f64 - 2.0) * (one_m_a2.ln() - denom.ln());
    (v, log_det)
}

/// Exact inverse of [`conformal_mobius_forward_f64`] (`a -> -a`).
///
/// # Panics
/// Panics under the same preconditions as [`conformal_mobius_forward_f64`].
#[must_use]
pub fn conformal_mobius_inverse_f64(v: &[f64], a: &[f64]) -> (Vec<f64>, f64) {
    let neg_a: Vec<f64> = a.iter().map(|ai| -ai).collect();
    conformal_mobius_forward_f64(v, &neg_a)
}

/// CPU `f32` reference of the `Spin+(D, 1)` conformal Möbius bijection for parity probing.
///
/// # Panics
/// Panics if `u.len() != a.len()`.
#[must_use]
pub fn conformal_mobius_forward_f32(u: &[f32], a: &[f32]) -> (Vec<f32>, f32) {
    assert_eq!(u.len(), a.len(), "u and a dimensions must match");
    let d = u.len();
    let r2: f32 = u.iter().map(|&v| v * v).sum();
    let one_p_r2 = r2 + 1.0_f32;
    let s = one_p_r2.sqrt();
    let x: Vec<f32> = u.iter().map(|&ui| ui / s).collect();
    let x2 = r2 / one_p_r2;

    let a2: f32 = a.iter().map(|&ai| ai * ai).sum();
    let ax: f32 = a.iter().zip(x.iter()).map(|(&ai, &xi)| ai * xi).sum();
    let denom = (2.0_f32 * ax + 1.0_f32 + a2 * x2).max(1e-6_f32);
    let one_m_a2 = (1.0_f32 - a2).max(1e-6_f32);

    let c_a = 2.0_f32 * ax + 1.0_f32 + x2;
    let scale = s / (one_m_a2 * denom).sqrt();
    let v: Vec<f32> = a
        .iter()
        .zip(x.iter())
        .map(|(&ai, &xi)| (c_a * ai + one_m_a2 * xi) * scale)
        .collect();
    let ld = 0.5_f32 * (d as f32 - 2.0_f32) * (one_m_a2.ln() - denom.ln());
    (v, ld)
}

fn factor_cap_lower(a: &[f64], r: usize) -> Result<Vec<f64>, SbiError> {
    let mut l = a.to_vec();
    cholesky_in_place(&mut l, r).map_err(|(idx, pivot)| SbiError::NumericalFailure {
        detail: format!("capacitance Cholesky pivot non-positive at {idx}: {pivot}"),
    })?;
    for i in 0..r {
        if !(l[i * r + i].is_finite() && l[i * r + i] > 0.0) {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "capacitance Cholesky diagonal non-finite/non-positive at {i}: {}",
                    l[i * r + i]
                ),
            });
        }
        for j in (i + 1)..r {
            l[i * r + j] = 0.0;
        }
    }
    Ok(l)
}

/// Exact `f64` Matrix Determinant Lemma + quadratic log-density for `Lambda = diag(d) + U U^T`.
///
/// `mu: [D]`, `diag_prec: [D]` (`> 0`), `u_mat: [D * rank]` (row-major `[D, rank]`).
///
/// # Errors
/// Returns [`SbiError`] on dimension mismatch, non-positive diagonal precision, or non-finite values.
pub fn low_rank_diag_log_prob_f64(
    z: &[f64],
    mu: &[f64],
    diag_prec: &[f64],
    u_mat: &[f64],
    rank: usize,
) -> Result<f64, SbiError> {
    let d = z.len();
    if d == 0 {
        return Err(SbiError::InvalidConfig {
            detail: "low_rank_diag_log_prob_f64 requires dim >= 1".to_owned(),
        });
    }
    if rank == 0 {
        return Err(SbiError::InvalidConfig {
            detail: "low_rank_diag_log_prob_f64 requires rank >= 1".to_owned(),
        });
    }
    let expected_u = d.checked_mul(rank).ok_or_else(|| SbiError::InvalidConfig {
        detail: "low_rank_diag_log_prob_f64 dim * rank overflow".to_owned(),
    })?;
    if mu.len() != d {
        return Err(SbiError::DimensionMismatch {
            expected: d,
            actual: mu.len(),
        });
    }
    if diag_prec.len() != d {
        return Err(SbiError::DimensionMismatch {
            expected: d,
            actual: diag_prec.len(),
        });
    }
    if u_mat.len() != expected_u {
        return Err(SbiError::DimensionMismatch {
            expected: expected_u,
            actual: u_mat.len(),
        });
    }
    if !z.iter().all(|v| v.is_finite())
        || !mu.iter().all(|v| v.is_finite())
        || !diag_prec.iter().all(|v| v.is_finite() && *v > 0.0)
        || !u_mat.iter().all(|v| v.is_finite())
    {
        return Err(SbiError::NumericalFailure {
            detail: "non-finite or non-positive input in low_rank_diag_log_prob_f64".to_owned(),
        });
    }

    let mut m_cap = vec![0.0_f64; rank * rank];
    for a in 0..rank {
        m_cap[a * rank + a] = 1.0;
    }
    let mut log_det_d = 0.0_f64;
    let mut quad_d = 0.0_f64;
    let mut ut_diff = vec![0.0_f64; rank];
    for i in 0..d {
        let di = diag_prec[i];
        let inv_di = 1.0 / di;
        log_det_d += di.ln();
        let diff_i = z[i] - mu[i];
        quad_d += di * diff_i * diff_i;
        let row = &u_mat[i * rank..(i + 1) * rank];
        for a in 0..rank {
            ut_diff[a] += row[a] * diff_i;
            let u_ia_inv = row[a] * inv_di;
            for b in 0..=a {
                m_cap[a * rank + b] += u_ia_inv * row[b];
            }
        }
    }
    for a in 0..rank {
        for b in 0..a {
            m_cap[b * rank + a] = m_cap[a * rank + b];
        }
    }
    let l_cap = factor_cap_lower(&m_cap, rank)?;
    let log_det_cap: f64 = 2.0 * (0..rank).map(|a| l_cap[a * rank + a].ln()).sum::<f64>();
    let quad_u: f64 = ut_diff.iter().map(|v| v * v).sum();
    let log_det_lambda = log_det_d + log_det_cap;
    let lp = -0.5 * ((d as f64) * (2.0 * PI).ln() - log_det_lambda + quad_d + quad_u);
    if !lp.is_finite() {
        return Err(SbiError::NumericalFailure {
            detail: "low_rank_diag_log_prob_f64 overflowed to non-finite value".to_owned(),
        });
    }
    Ok(lp)
}

/// Exact `O(D r^2)` Woodbury sample from `N(mu, (diag(d) + U U^T)^{-1})` given standard-normal
/// `xi: [D]` and `eta: [rank]`.
///
/// # Errors
/// Returns [`SbiError`] on dimension mismatch or non-positive/non-finite inputs.
pub fn low_rank_diag_sample_f64(
    mu: &[f64],
    diag_prec: &[f64],
    u_mat: &[f64],
    rank: usize,
    xi: &[f64],
    eta: &[f64],
) -> Result<Vec<f64>, SbiError> {
    let d = mu.len();
    let Some(expected_u) = d.checked_mul(rank) else {
        return Err(SbiError::InvalidConfig {
            detail: "low_rank_diag_sample_f64 dim * rank overflow".to_owned(),
        });
    };
    if d == 0
        || diag_prec.len() != d
        || xi.len() != d
        || rank == 0
        || eta.len() != rank
        || u_mat.len() != expected_u
    {
        return Err(SbiError::DimensionMismatch {
            expected: expected_u,
            actual: u_mat.len(),
        });
    }
    if !diag_prec.iter().all(|v| v.is_finite() && *v > 0.0)
        || !mu.iter().all(|v| v.is_finite())
        || !u_mat.iter().all(|v| v.is_finite())
        || !xi.iter().all(|v| v.is_finite())
        || !eta.iter().all(|v| v.is_finite())
    {
        return Err(SbiError::NumericalFailure {
            detail: "non-finite or non-positive input in low_rank_diag_sample_f64".to_owned(),
        });
    }

    let mut m_cap = vec![0.0_f64; rank * rank];
    for a in 0..rank {
        m_cap[a * rank + a] = 1.0;
    }
    let mut w = vec![0.0_f64; d];
    let mut rhs_r = vec![0.0_f64; rank];
    for i in 0..d {
        let di = diag_prec[i];
        let inv_di = 1.0 / di;
        let row = &u_mat[i * rank..(i + 1) * rank];
        let mut u_eta = 0.0_f64;
        for a in 0..rank {
            u_eta += row[a] * eta[a];
        }
        let wi = (di.sqrt() * xi[i] + u_eta) * inv_di;
        w[i] = wi;
        for a in 0..rank {
            rhs_r[a] += row[a] * wi;
            let u_inv = row[a] * inv_di;
            for b in 0..=a {
                m_cap[a * rank + b] += u_inv * row[b];
            }
        }
    }
    for a in 0..rank {
        for b in 0..a {
            m_cap[b * rank + a] = m_cap[a * rank + b];
        }
    }
    let l_cap = factor_cap_lower(&m_cap, rank)?;
    let mut y = vec![0.0_f64; rank];
    for a in 0..rank {
        let mut s = rhs_r[a];
        for b in 0..a {
            s -= l_cap[a * rank + b] * y[b];
        }
        y[a] = s / l_cap[a * rank + a];
    }
    let mut q = vec![0.0_f64; rank];
    for a in (0..rank).rev() {
        let mut s = y[a];
        for b in (a + 1)..rank {
            s -= l_cap[b * rank + a] * q[b];
        }
        q[a] = s / l_cap[a * rank + a];
    }

    let mut out = Vec::with_capacity(d);
    for i in 0..d {
        let row = &u_mat[i * rank..(i + 1) * rank];
        let mut uq = 0.0_f64;
        for a in 0..rank {
            uq += row[a] * q[a];
        }
        out.push(mu[i] + w[i] - uq / diag_prec[i]);
    }
    if !out.iter().all(|v| v.is_finite()) {
        return Err(SbiError::NumericalFailure {
            detail: "low_rank_diag_sample_f64 overflowed to non-finite sample".to_owned(),
        });
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust CPU Snapshots: GMM-RQS Coupling & DualCoupling Ensemble
// ============================================================================

/// Plain backend-free linear layer weights (`y = x W + b`, row-major `[in_dim, out_dim]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuLinearSnapshot {
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Flattened weight matrix `[in_dim, out_dim]` in row-major order.
    pub weight: Vec<f64>,
    /// Bias vector `[out_dim]`.
    pub bias: Vec<f64>,
}

/// Alias matching `batched_ensemble`'s exported linear member schema (`in_dim`, `out_dim`, `weight`, `bias`).
pub type CpuLinearMember = CpuLinearSnapshot;

impl CpuLinearSnapshot {
    /// Evaluate `y = x W + b` in IEEE-754 `f64`.
    #[must_use]
    pub fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let mut out = if self.bias.len() == self.out_dim {
            self.bias.clone()
        } else {
            vec![0.0; self.out_dim]
        };
        for i in 0..self.in_dim {
            let xi = x[i];
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for o in 0..self.out_dim {
                out[o] += xi * row[o];
            }
        }
        out
    }

    /// Evaluate `y = x W + b` in IEEE-754 `f32` (for intrinsic CPU `f32` parity calibration).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = if self.bias.len() == self.out_dim {
            self.bias.iter().map(|&v| v as f32).collect()
        } else {
            vec![0.0_f32; self.out_dim]
        };
        for i in 0..self.in_dim {
            let xi = x[i];
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for o in 0..self.out_dim {
                out[o] += xi * (row[o] as f32);
            }
        }
        out
    }

    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        if self.in_dim != exp_in || self.out_dim != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} shape mismatch: expected [{exp_in}, {exp_out}], got [{}, {}]",
                    self.in_dim, self.out_dim
                ),
            });
        }
        let expected_w = exp_in
            .checked_mul(exp_out)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("{label} weight dimension overflow"),
            })?;
        if self.weight.len() != expected_w {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label} weight len {} != {expected_w}", self.weight.len()),
            });
        }
        if self.bias.len() != exp_out {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label} bias len {} != {exp_out}", self.bias.len()),
            });
        }
        if !self.weight.iter().all(|v| v.is_finite()) || !self.bias.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: format!("{label} contains non-finite weights or biases"),
            });
        }
        Ok(())
    }
}

/// Plain backend-free RQS coupling block snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuCouplingBlockSnapshot {
    /// First MLP layer.
    pub l0: CpuLinearSnapshot,
    /// Second residual MLP layer.
    pub l1: CpuLinearSnapshot,
    /// Output RQS conditioner layer.
    pub l2: CpuLinearSnapshot,
    /// Leading split width.
    pub dim_a: usize,
    /// Trailing split width.
    pub dim_b: usize,
    /// Number of spline bins.
    pub n_bins: usize,
    /// Spline bound.
    pub bound: f64,
    /// Whether this block swaps conditioning/transformed partitions.
    pub swap: bool,
}

/// Plain backend-free CPU `f64` snapshot of a conditional GMM/Student-$t$ + RQS coupling flow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuCouplingFlowSnapshot {
    /// Parameter dimension.
    pub dim: usize,
    /// Conditioning summary dimension.
    pub cond_dim: usize,
    /// Coupling blocks.
    pub blocks: Vec<CpuCouplingBlockSnapshot>,
    /// Base mixture MLP layer 0.
    pub base_l0: CpuLinearSnapshot,
    /// Base mixture MLP layer 1.
    pub base_l1: CpuLinearSnapshot,
    /// Number of mixture components.
    pub n_components: usize,
    /// Optional Student-$t$ degrees of freedom.
    pub base_df: Option<f64>,
}

impl CpuCouplingFlowSnapshot {
    /// Verify every exported weight and bias is finite.
    #[must_use]
    pub fn all_weights_finite(&self) -> bool {
        let chk = |l: &CpuLinearSnapshot| {
            l.weight.iter().all(|v| v.is_finite()) && l.bias.iter().all(|v| v.is_finite())
        };
        chk(&self.base_l0)
            && chk(&self.base_l1)
            && self
                .blocks
                .iter()
                .all(|b| chk(&b.l0) && chk(&b.l1) && chk(&b.l2))
    }

    /// Validate structural shapes, spline config, and weight finiteness fail-closed.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, spline parameter, or weight is malformed.
    pub fn validate(&self) -> Result<(), SbiError> {
        if self.dim == 0 || self.cond_dim == 0 || self.n_components == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "GmmRqs snapshot requires dim/cond_dim/n_components >= 1 (got {}/{}/{})",
                    self.dim, self.cond_dim, self.n_components
                ),
            });
        }
        if let Some(df) = self.base_df
            && !(df.is_finite() && df > 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("GmmRqs base_df must be finite > 0, got {df}"),
            });
        }
        let h_base = self.base_l0.out_dim;
        if h_base == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "GmmRqs base_l0 out_dim must be >= 1".to_owned(),
            });
        }
        self.base_l0
            .validate_dims(self.cond_dim, h_base, "base_l0")?;
        let base_out = self
            .dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| self.n_components.checked_mul(v))
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "GmmRqs base output dim overflow".to_owned(),
            })?;
        self.base_l1.validate_dims(h_base, base_out, "base_l1")?;

        for (i, blk) in self.blocks.iter().enumerate() {
            if blk.dim_a == 0
                || blk.dim_b == 0
                || blk.dim_a.checked_add(blk.dim_b) != Some(self.dim)
            {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "GmmRqs block {i} split ({}+{}) != dim {}",
                        blk.dim_a, blk.dim_b, self.dim
                    ),
                });
            }
            if blk.n_bins == 0
                || blk.n_bins > crate::nn::RQS_MAX_BINS
                || !(blk.bound.is_finite() && blk.bound > 0.0)
            {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "GmmRqs block {i} invalid spline n_bins={} (max={}) bound={}",
                        blk.n_bins,
                        crate::nn::RQS_MAX_BINS,
                        blk.bound
                    ),
                });
            }
            // Ensure spline bin minimum span fits inside [-bound, bound]
            if 2.0 * blk.bound <= (blk.n_bins as f64) * 1e-3 {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "GmmRqs block {i} bound={} too small for n_bins={}",
                        blk.bound, blk.n_bins
                    ),
                });
            }
            let (keep_d, trans_d) = if blk.swap {
                (blk.dim_b, blk.dim_a)
            } else {
                (blk.dim_a, blk.dim_b)
            };
            let h = blk.l0.out_dim;
            if h == 0 {
                return Err(SbiError::InvalidConfig {
                    detail: format!("GmmRqs block {i} hidden dim must be >= 1"),
                });
            }
            let l0_in =
                keep_d
                    .checked_add(self.cond_dim)
                    .ok_or_else(|| SbiError::InvalidConfig {
                        detail: format!("GmmRqs block {i} input dim overflow"),
                    })?;
            blk.l0.validate_dims(l0_in, h, &format!("blocks.{i}.l0"))?;
            blk.l1.validate_dims(h, h, &format!("blocks.{i}.l1"))?;
            let out_d = trans_d
                .checked_mul(rqs_params_per_dim(blk.n_bins))
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: format!("GmmRqs block {i} output dim overflow"),
                })?;
            blk.l2.validate_dims(h, out_d, &format!("blocks.{i}.l2"))?;
        }
        Ok(())
    }

    /// Exact pure-CPU `f64` normalized `log q(u | cond)`.
    #[must_use]
    pub fn log_prob_u_f64(&self, u: &[f64], cond: &[f64]) -> f64 {
        let mut x = u.to_vec();
        let mut total_ld = 0.0_f64;

        for blk in &self.blocks {
            let (keep, trans) = if blk.swap {
                (&x[blk.dim_a..], &x[..blk.dim_a])
            } else {
                (&x[..blk.dim_a], &x[blk.dim_a..])
            };
            let mut inp = Vec::with_capacity(keep.len() + cond.len());
            inp.extend_from_slice(keep);
            inp.extend_from_slice(cond);
            let h0: Vec<f64> = blk.l0.forward_f64(&inp).into_iter().map(silu_f64).collect();
            let h1_pre = blk.l1.forward_f64(&h0);
            let h1: Vec<f64> = h1_pre
                .iter()
                .zip(h0.iter())
                .map(|(&a, &b)| silu_f64(a) + b)
                .collect();
            let raw_all: Vec<f64> = blk
                .l2
                .forward_f64(&h1)
                .into_iter()
                .map(|v| 0.1 * v)
                .collect();
            let p = rqs_params_per_dim(blk.n_bins);

            let mut y_trans = vec![0.0_f64; trans.len()];
            for j in 0..trans.len() {
                let (yj, ldj) = rqs_forward_1d(
                    trans[j],
                    &raw_all[j * p..(j + 1) * p],
                    blk.n_bins,
                    blk.bound,
                );
                y_trans[j] = yj;
                total_ld += ldj;
            }
            let mut next_x = Vec::with_capacity(self.dim);
            if blk.swap {
                next_x.extend_from_slice(&y_trans);
                next_x.extend_from_slice(keep);
            } else {
                next_x.extend_from_slice(keep);
                next_x.extend_from_slice(&y_trans);
            }
            x = next_x;
        }

        let h: Vec<f64> = self
            .base_l0
            .forward_f64(cond)
            .into_iter()
            .map(silu_f64)
            .collect();
        let raw = self.base_l1.forward_f64(&h);
        let k = self.n_components;
        let d = self.dim;
        let logits = &raw[..k];
        let lse_pi = log_sum_exp(logits);
        let d_f = d as f64;
        let const_term = match self.base_df {
            Some(df) => {
                lgamma(f64::midpoint(df, d_f))
                    - lgamma(0.5 * df)
                    - 0.5 * d_f * (df * core::f64::consts::PI).ln()
            }
            None => -d_f * HALF_LN_2PI,
        };
        let mut log_c = Vec::with_capacity(k);
        for c in 0..k {
            let mu = &raw[k + c * d..k + (c + 1) * d];
            let rls = &raw[k + k * d + c * d..k + k * d + (c + 1) * d];
            let mut sum_ls = 0.0;
            let mut q = 0.0;
            for j in 0..d {
                let ls = f64::from(GRAPH_IR_GMM_LOG_STD_MID)
                    + f64::from(GRAPH_IR_GMM_LOG_STD_HALF)
                        * (rls[j] / f64::from(GRAPH_IR_GMM_LOG_STD_HALF)).tanh();
                let e = (x[j] - mu[j]) * (-ls).exp();
                sum_ls += ls;
                q += e * e;
            }
            let kern = match self.base_df {
                Some(df) => -0.5 * (df + d_f) * (1.0 + q / df).ln(),
                None => -0.5 * q,
            };
            log_c.push((logits[c] - lse_pi) + const_term - sum_ls + kern);
        }
        log_sum_exp(&log_c) + total_ld
    }

    /// Exact pure-Rust CPU `f64` inverse draw `u ~ q(u | cond)` via `rqs_inverse_1d`.
    #[must_use]
    pub fn sample_u_f64(&self, cond: &[f64], rng: &mut Substream) -> Vec<f64> {
        let h: Vec<f64> = self
            .base_l0
            .forward_f64(cond)
            .into_iter()
            .map(silu_f64)
            .collect();
        let raw = self.base_l1.forward_f64(&h);
        let k = self.n_components;
        let d = self.dim;
        let logits = &raw[..k];
        let lse_pi = log_sum_exp(logits);

        let u_cat = rng.uniform_f64();
        let mut cdf = 0.0_f64;
        let mut comp = k - 1;
        for (c, &lg) in logits.iter().enumerate() {
            cdf += (lg - lse_pi).exp();
            if u_cat <= cdf {
                comp = c;
                break;
            }
        }

        let mu = &raw[k + comp * d..k + (comp + 1) * d];
        let rls = &raw[k + k * d + comp * d..k + k * d + (comp + 1) * d];
        let scale_t = match self.base_df {
            Some(df) => {
                let chi2 = sample_chi2(df, rng).max(1e-12);
                (df / chi2).sqrt()
            }
            None => 1.0_f64,
        };
        let mut x = vec![0.0_f64; d];
        for j in 0..d {
            let ls = f64::from(GRAPH_IR_GMM_LOG_STD_MID)
                + f64::from(GRAPH_IR_GMM_LOG_STD_HALF)
                    * (rls[j] / f64::from(GRAPH_IR_GMM_LOG_STD_HALF)).tanh();
            x[j] = mu[j] + ls.exp() * scale_t * rng.normal_f64();
        }

        for blk in self.blocks.iter().rev() {
            let (keep, trans) = if blk.swap {
                (&x[blk.dim_a..], &x[..blk.dim_a])
            } else {
                (&x[..blk.dim_a], &x[blk.dim_a..])
            };
            let mut inp = Vec::with_capacity(keep.len() + cond.len());
            inp.extend_from_slice(keep);
            inp.extend_from_slice(cond);
            let h0: Vec<f64> = blk.l0.forward_f64(&inp).into_iter().map(silu_f64).collect();
            let h1_pre = blk.l1.forward_f64(&h0);
            let h1: Vec<f64> = h1_pre
                .iter()
                .zip(h0.iter())
                .map(|(&a, &b)| silu_f64(a) + b)
                .collect();
            let raw_all: Vec<f64> = blk
                .l2
                .forward_f64(&h1)
                .into_iter()
                .map(|v| 0.1 * v)
                .collect();
            let p = rqs_params_per_dim(blk.n_bins);
            let mut u_trans = vec![0.0_f64; trans.len()];
            for j in 0..trans.len() {
                let (uj, _) = rqs_inverse_1d(
                    trans[j],
                    &raw_all[j * p..(j + 1) * p],
                    blk.n_bins,
                    blk.bound,
                );
                u_trans[j] = uj;
            }
            let mut prev_x = Vec::with_capacity(self.dim);
            if blk.swap {
                prev_x.extend_from_slice(&u_trans);
                prev_x.extend_from_slice(keep);
            } else {
                prev_x.extend_from_slice(keep);
                prev_x.extend_from_slice(&u_trans);
            }
            x = prev_x;
        }
        x
    }

    /// Build `SbiDagFlowRef`-compliant bipartite coupling visit descriptors for `.numsbi/v1`.
    #[must_use]
    pub fn coupling_visits(&self) -> Vec<CouplingVisitSpec> {
        self.blocks
            .iter()
            .map(|blk| {
                let mut mask = vec![false; self.dim];
                if blk.swap {
                    for m in &mut mask[..blk.dim_a] {
                        *m = true;
                    }
                } else {
                    for m in &mut mask[blk.dim_a..] {
                        *m = true;
                    }
                }
                let mut edges = Vec::new();
                for (src, &src_trans) in mask.iter().enumerate() {
                    if !src_trans {
                        for (dst, &dst_trans) in mask.iter().enumerate() {
                            if dst_trans {
                                edges.push((src, dst));
                            }
                        }
                    }
                }
                CouplingVisitSpec { mask, edges }
            })
            .collect()
    }

    /// Serialize all flow weights into backend-agnostic `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        let mut blobs = Vec::with_capacity(self.blocks.len() * 6 + 4);
        for (i, blk) in self.blocks.iter().enumerate() {
            for (tag, lin) in [("l0", &blk.l0), ("l1", &blk.l1), ("l2", &blk.l2)] {
                blobs.push(NamedTensorBlob {
                    name: format!("blocks.{i}.{tag}.weight"),
                    shape: vec![lin.in_dim, lin.out_dim],
                    data: lin.weight.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("blocks.{i}.{tag}.bias"),
                    shape: vec![lin.out_dim],
                    data: lin.bias.clone(),
                });
            }
        }
        for (tag, lin) in [("l0", &self.base_l0), ("l1", &self.base_l1)] {
            blobs.push(NamedTensorBlob {
                name: format!("base.{tag}.weight"),
                shape: vec![lin.in_dim, lin.out_dim],
                data: lin.weight.clone(),
            });
            blobs.push(NamedTensorBlob {
                name: format!("base.{tag}.bias"),
                shape: vec![lin.out_dim],
                data: lin.bias.clone(),
            });
        }
        blobs
    }
}

/// Backend-free CPU `f64` snapshot of a stacked `M`-member RQS `GmmCouplingFlow` ensemble.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuRqsEnsembleSnapshot {
    pub members: Vec<CpuCouplingFlowSnapshot>,
    pub stack_weights: Vec<f64>,
}

/// Sample an ensemble member index strictly among positive-weight entries (`w > 0.0`),
/// using strict `u < cdf` and falling back to the last positive-weight entry so zero-weight
/// members are never selected even on `u == 0.0` or floating-point rounding boundaries.
fn pick_positive_weight_member(weights: &[f64], rng: &mut Substream) -> Option<usize> {
    let w_sum: f64 = weights.iter().copied().filter(|&w| w > 0.0).sum();
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return None;
    }
    let last_pos = weights.iter().rposition(|&w| w > 0.0)?;
    let u = rng.uniform_f64() * w_sum;
    let mut cdf = 0.0_f64;
    for (mi, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        cdf += w;
        if u < cdf {
            return Some(mi);
        }
    }
    Some(last_pos)
}

impl CpuRqsEnsembleSnapshot {
    /// Fail-closed validation of ensemble dimensions, simplex weights, and all member snapshots.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any member or stacking weight is invalid.
    pub fn validate(&self, expected_dim: usize, expected_cond_dim: usize) -> Result<(), SbiError> {
        if self.members.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: "GmmRqsEnsemble requires at least 1 member".to_owned(),
            });
        }
        if self.stack_weights.len() != self.members.len() {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "GmmRqsEnsemble stack_weights len {} != members len {}",
                    self.stack_weights.len(),
                    self.members.len()
                ),
            });
        }
        let mut w_sum = 0.0_f64;
        for &w in &self.stack_weights {
            if !(w.is_finite() && w >= 0.0) {
                return Err(SbiError::InvalidConfig {
                    detail: format!("invalid GmmRqsEnsemble stack weight {w}"),
                });
            }
            w_sum += w;
        }
        if !(w_sum.is_finite() && w_sum > 0.0) {
            return Err(SbiError::InvalidConfig {
                detail: "GmmRqsEnsemble stack_weights must sum to a positive finite value"
                    .to_owned(),
            });
        }
        for (mi, mem) in self.members.iter().enumerate() {
            if mem.dim != expected_dim || mem.cond_dim != expected_cond_dim {
                return Err(SbiError::InvalidConfig {
                    detail: format!(
                        "GmmRqsEnsemble member {mi} dims ({}, {}) != ({}, {})",
                        mem.dim, mem.cond_dim, expected_dim, expected_cond_dim
                    ),
                });
            }
            mem.validate()?;
        }
        Ok(())
    }

    /// Checked pure-Rust CPU `f64` stacked mixture `log q(z | cond)` failing closed if any active
    /// member overflows to a non-finite value.
    ///
    /// # Errors
    /// Returns [`SbiError::NumericalFailure`] on invalid stack weights or non-finite member output.
    pub fn log_prob_u_checked_f64(&self, u: &[f64], cond: &[f64]) -> Result<f64, SbiError> {
        let w_sum: f64 = self.stack_weights.iter().sum();
        if !(w_sum > 0.0 && w_sum.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_NUMERICAL_FAILURE: invalid GmmRqsEnsemble stack_weights".to_owned(),
            });
        }
        let mut terms = Vec::with_capacity(self.members.len());
        for (mi, (mem, &w)) in self
            .members
            .iter()
            .zip(self.stack_weights.iter())
            .enumerate()
        {
            if w <= 0.0 {
                terms.push(f64::NEG_INFINITY);
            } else {
                let lp = mem.log_prob_u_f64(u, cond);
                if !lp.is_finite() {
                    return Err(SbiError::NumericalFailure {
                        detail: format!(
                            "NUMSBI_NUMERICAL_FAILURE: non-finite GmmRqsEnsemble member {mi} log_prob ({lp})"
                        ),
                    });
                }
                terms.push((w / w_sum).ln() + lp);
            }
        }
        let out = log_sum_exp(&terms);
        if !out.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "NUMSBI_NUMERICAL_FAILURE: non-finite GmmRqsEnsemble stacked log_prob ({out})"
                ),
            });
        }
        Ok(out)
    }

    /// Exact pure-Rust CPU `f64` stacked mixture `log q(z | cond)`.
    #[must_use]
    pub fn log_prob_u_f64(&self, u: &[f64], cond: &[f64]) -> f64 {
        let w_sum: f64 = self.stack_weights.iter().sum();
        if !(w_sum > 0.0 && w_sum.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let terms: Vec<f64> = self
            .members
            .iter()
            .zip(self.stack_weights.iter())
            .map(|(mem, &w)| {
                if w <= 0.0 {
                    f64::NEG_INFINITY
                } else {
                    (w / w_sum).ln() + mem.log_prob_u_f64(u, cond)
                }
            })
            .collect();
        log_sum_exp(&terms)
    }

    /// Exact pure-Rust CPU `f64` draw from the stacked `M`-member RQS ensemble.
    #[must_use]
    pub fn sample_u_f64(&self, cond: &[f64], rng: &mut Substream) -> Vec<f64> {
        if self.members.is_empty() {
            return Vec::new();
        }
        let chosen = pick_positive_weight_member(&self.stack_weights, rng)
            .unwrap_or_else(|| self.members.len() - 1);
        self.members[chosen].sample_u_f64(cond, rng)
    }
}

/// Plain backend-free two-layer `HardSiLU` MLP snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuCompactMlpMember {
    pub fc1: CpuLinearMember,
    pub fc2: CpuLinearMember,
    pub out: CpuLinearMember,
}

impl CpuCompactMlpMember {
    fn validate_dims(&self, exp_in: usize, exp_out: usize, label: &str) -> Result<(), SbiError> {
        let h1 = self.fc1.out_dim;
        let h2 = self.fc2.out_dim;
        if h1 == 0 || h2 == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label} hidden widths must be >= 1"),
            });
        }
        self.fc1
            .validate_dims(exp_in, h1, &format!("{label}.fc1"))?;
        self.fc2.validate_dims(h1, h2, &format!("{label}.fc2"))?;
        self.out
            .validate_dims(h2, exp_out, &format!("{label}.out"))?;
        Ok(())
    }

    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let h1: Vec<f64> = self
            .fc1
            .forward_f64(x)
            .into_iter()
            .map(hard_silu_f64)
            .collect();
        let h2: Vec<f64> = self
            .fc2
            .forward_f64(&h1)
            .into_iter()
            .map(hard_silu_f64)
            .collect();
        self.out.forward_f64(&h2)
    }

    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let h1: Vec<f32> = self
            .fc1
            .forward_f32(x)
            .into_iter()
            .map(hard_silu_f32)
            .collect();
        let h2: Vec<f32> = self
            .fc2
            .forward_f32(&h1)
            .into_iter()
            .map(hard_silu_f32)
            .collect();
        self.out.forward_f32(&h2)
    }
}

/// Plain backend-free `ActNorm` + Permutation + `DualCoupling` block snapshot for one member.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuDualCouplingBlockMember {
    pub act_log_scale: Vec<f64>,
    pub act_bias: Vec<f64>,
    pub perm_fwd: Vec<usize>,
    pub perm_inv: Vec<usize>,
    pub d1: usize,
    pub d2: usize,
    pub net1: CpuCompactMlpMember,
    pub net2: CpuCompactMlpMember,
}

/// Plain backend-free `Spin+(D, 1)` Conformal Möbius snapshot for one ensemble member.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuMobiusMember {
    pub mlp: CpuCompactMlpMember,
    pub max_ball_norm: f64,
}

impl CpuMobiusMember {
    fn validate(&self, dim: usize, cond_dim: usize, label: &str) -> Result<(), SbiError> {
        if !(self.max_ball_norm.is_finite() && self.max_ball_norm > 0.0 && self.max_ball_norm < 1.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} max_ball_norm ({}) must be finite and strictly in (0, 1)",
                    self.max_ball_norm
                ),
            });
        }
        self.mlp.validate_dims(cond_dim, dim, label)
    }

    fn ball_vector_checked_f64(&self, cond: &[f64]) -> Option<Vec<f64>> {
        let raw = self.mlp.forward_f64(cond);
        if !raw.iter().all(|v| v.is_finite()) {
            return None;
        }
        let max_abs = raw.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let out: Vec<f64> = if max_abs == 0.0 {
            vec![0.0_f64; raw.len()]
        } else if max_abs <= 1.0e100 {
            let n2: f64 = raw.iter().map(|&v| v * v).sum();
            let scale = self.max_ball_norm / (1.0 + n2).sqrt();
            raw.into_iter().map(|v| v * scale).collect()
        } else {
            let inv_m = 1.0 / max_abs;
            let n2_scaled: f64 = raw.iter().map(|&v| (v * inv_m) * (v * inv_m)).sum();
            let denom = (inv_m * inv_m + n2_scaled).sqrt();
            let scale = self.max_ball_norm / denom;
            raw.into_iter().map(|v| (v * inv_m) * scale).collect()
        };
        let a2: f64 = out.iter().map(|v| v * v).sum();
        if a2.is_finite() && a2 < 1.0 && out.iter().all(|v| v.is_finite()) {
            Some(out)
        } else {
            None
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn ball_vector_f32(&self, cond: &[f32]) -> Vec<f32> {
        let raw = self.mlp.forward_f32(cond);
        let n2: f32 = raw.iter().map(|&v| v * v).sum();
        let scale = (self.max_ball_norm as f32) / (1.0_f32 + n2).sqrt();
        raw.into_iter().map(|v| v * scale).collect()
    }

    fn forward_checked_f64(&self, u: &[f64], cond: &[f64]) -> Option<(Vec<f64>, f64)> {
        let a = self.ball_vector_checked_f64(cond)?;
        conformal_mobius_forward_checked_f64(u, &a)
    }

    fn forward_f32(&self, u: &[f32], cond: &[f32]) -> (Vec<f32>, f32) {
        let a = self.ball_vector_f32(cond);
        conformal_mobius_forward_f32(u, &a)
    }

    fn inverse_checked_f64(&self, v: &[f64], cond: &[f64]) -> Option<(Vec<f64>, f64)> {
        let a = self.ball_vector_checked_f64(cond)?;
        let neg_a: Vec<f64> = a.into_iter().map(|ai| -ai).collect();
        conformal_mobius_forward_checked_f64(v, &neg_a)
    }
}

/// Plain backend-free conditional Low-Rank + Diagonal precision Gaussian base snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuLowRankBaseMember {
    pub fc1: CpuLinearMember,
    pub out_mu: CpuLinearMember,
    pub out_log_d: CpuLinearMember,
    pub out_u: CpuLinearMember,
    pub dim: usize,
    pub rank: usize,
}

impl CpuLowRankBaseMember {
    fn validate(&self, dim: usize, cond_dim: usize, label: &str) -> Result<(), SbiError> {
        if self.dim != dim || self.rank == 0 || self.rank > dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "{label} invalid dim/rank ({}/{}) for expected dim {dim}",
                    self.dim, self.rank
                ),
            });
        }
        let h = self.fc1.out_dim;
        if h == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("{label}.fc1 hidden width must be >= 1"),
            });
        }
        let u_out = dim
            .checked_mul(self.rank)
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: format!("{label} dim * rank overflow"),
            })?;
        self.fc1
            .validate_dims(cond_dim, h, &format!("{label}.fc1"))?;
        self.out_mu
            .validate_dims(h, dim, &format!("{label}.out_mu"))?;
        self.out_log_d
            .validate_dims(h, dim, &format!("{label}.out_log_d"))?;
        self.out_u
            .validate_dims(h, u_out, &format!("{label}.out_u"))?;
        Ok(())
    }

    fn predict_f64(&self, cond: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let h: Vec<f64> = self
            .fc1
            .forward_f64(cond)
            .into_iter()
            .map(silu_f64)
            .collect();
        let mu = self.out_mu.forward_f64(&h);
        let lo = MIN_DIAG_PREC.ln();
        let hi = MAX_DIAG_PREC.ln();
        let diag_prec: Vec<f64> = self
            .out_log_d
            .forward_f64(&h)
            .into_iter()
            .map(|v| {
                if v.is_finite() {
                    v.clamp(lo, hi).exp()
                } else {
                    f64::NAN
                }
            })
            .collect();
        let u_mat = self.out_u.forward_f64(&h);
        (mu, diag_prec, u_mat)
    }

    fn log_prob_checked_f64(&self, eps: &[f64], cond: &[f64]) -> Result<f64, SbiError> {
        let (mu, diag_prec, u_mat) = self.predict_f64(cond);
        low_rank_diag_log_prob_f64(eps, &mu, &diag_prec, &u_mat, self.rank)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn log_prob_cpu_f32(&self, eps: &[f32], cond: &[f32]) -> f64 {
        let h: Vec<f32> = self
            .fc1
            .forward_f32(cond)
            .into_iter()
            .map(silu_f32)
            .collect();
        let mu: Vec<f64> = self
            .out_mu
            .forward_f32(&h)
            .into_iter()
            .map(f64::from)
            .collect();
        let lo = MIN_DIAG_PREC.ln() as f32;
        let hi = MAX_DIAG_PREC.ln() as f32;
        let diag_prec: Vec<f64> = self
            .out_log_d
            .forward_f32(&h)
            .into_iter()
            .map(|v| f64::from(v.clamp(lo, hi).exp()))
            .collect();
        let u_mat: Vec<f64> = self
            .out_u
            .forward_f32(&h)
            .into_iter()
            .map(f64::from)
            .collect();
        let eps64: Vec<f64> = eps.iter().map(|&v| f64::from(v)).collect();
        low_rank_diag_log_prob_f64(&eps64, &mu, &diag_prec, &u_mat, self.rank)
            .unwrap_or(f64::NEG_INFINITY)
    }

    fn sample_checked_f64(&self, cond: &[f64], rng: &mut Substream) -> Result<Vec<f64>, SbiError> {
        let (mu, diag_prec, u_mat) = self.predict_f64(cond);
        let xi: Vec<f64> = (0..self.dim).map(|_| rng.normal_f64()).collect();
        let eta: Vec<f64> = (0..self.rank).map(|_| rng.normal_f64()).collect();
        low_rank_diag_sample_f64(&mu, &diag_prec, &u_mat, self.rank, &xi, &eta)
    }
}

/// One member flow inside [`CpuDualCouplingEnsembleSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuDualCouplingMemberSnapshot {
    pub blocks: Vec<CpuDualCouplingBlockMember>,
    #[serde(default)]
    pub mobius: Option<CpuMobiusMember>,
    #[serde(default)]
    pub low_rank_base: Option<CpuLowRankBaseMember>,
}

impl CpuDualCouplingMemberSnapshot {
    fn log_prob_z_checked_f64(&self, z: &[f64], cond: &[f64]) -> Result<f64, SbiError> {
        let d = z.len();
        let mut h = z.to_vec();
        let mut ld = 0.0_f64;
        for blk in &self.blocks {
            for j in 0..d {
                let ls = blk.act_log_scale[j].clamp(-3.0, 3.0);
                h[j] = h[j] * ls.exp() + blk.act_bias[j];
                ld += ls;
            }
            let p: Vec<f64> = blk.perm_fwd.iter().map(|&idx| h[idx]).collect();
            let x1 = &p[..blk.d1];
            let x2 = &p[blk.d1..];

            let mut in1 = Vec::with_capacity(blk.d1 + cond.len());
            in1.extend_from_slice(x1);
            in1.extend_from_slice(cond);
            let p1 = blk.net1.forward_f64(&in1);
            let mut z2 = vec![0.0_f64; blk.d2];
            for j in 0..blk.d2 {
                let s = shifted_softplus_arcsinh_f64(p1[j]);
                z2[j] = x2[j] * s + p1[blk.d2 + j];
                ld += s.ln();
            }

            let mut in2 = Vec::with_capacity(blk.d2 + cond.len());
            in2.extend_from_slice(&z2);
            in2.extend_from_slice(cond);
            let p2 = blk.net2.forward_f64(&in2);
            let mut z1 = vec![0.0_f64; blk.d1];
            for j in 0..blk.d1 {
                let s = shifted_softplus_arcsinh_f64(p2[j]);
                z1[j] = x1[j] * s + p2[blk.d1 + j];
                ld += s.ln();
            }

            h.clear();
            h.extend_from_slice(&z1);
            h.extend_from_slice(&z2);
            if !ld.is_finite() || !h.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: "NUMSBI_NUMERICAL_FAILURE: DualCoupling block overflowed".to_owned(),
                });
            }
        }
        if let Some(mob) = &self.mobius {
            let (hm, ldm) =
                mob.forward_checked_f64(&h, cond)
                    .ok_or_else(|| SbiError::NumericalFailure {
                        detail: "NUMSBI_NUMERICAL_FAILURE: ConformalMobius forward overflowed"
                            .to_owned(),
                    })?;
            h = hm;
            ld += ldm;
        }
        let log_base = if let Some(base) = &self.low_rank_base {
            base.log_prob_checked_f64(&h, cond)?
        } else {
            let quad: f64 = h.iter().map(|&v| v * v).sum();
            -0.5 * quad - (d as f64) * HALF_LN_2PI
        };
        let total = log_base + ld;
        if !total.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "NUMSBI_NUMERICAL_FAILURE: non-finite DualCoupling member log_prob ({total})"
                ),
            });
        }
        Ok(total)
    }

    fn log_prob_z_f64(&self, z: &[f64], cond: &[f64]) -> f64 {
        self.log_prob_z_checked_f64(z, cond).unwrap_or(f64::NAN)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn log_prob_z_cpu_f32(&self, z: &[f32], cond: &[f32]) -> f64 {
        let d = z.len();
        let mut h = z.to_vec();
        let mut ld = 0.0_f32;
        for blk in &self.blocks {
            for j in 0..d {
                let ls = (blk.act_log_scale[j] as f32).clamp(-3.0, 3.0);
                h[j] = h[j] * ls.exp() + (blk.act_bias[j] as f32);
                ld += ls;
            }
            let p: Vec<f32> = blk.perm_fwd.iter().map(|&idx| h[idx]).collect();
            let x1 = &p[..blk.d1];
            let x2 = &p[blk.d1..];

            let mut in1 = Vec::with_capacity(blk.d1 + cond.len());
            in1.extend_from_slice(x1);
            in1.extend_from_slice(cond);
            let p1 = blk.net1.forward_f32(&in1);
            let mut z2 = vec![0.0_f32; blk.d2];
            for j in 0..blk.d2 {
                let s = shifted_softplus_arcsinh_f32(p1[j]);
                z2[j] = x2[j] * s + p1[blk.d2 + j];
                ld += s.ln();
            }

            let mut in2 = Vec::with_capacity(blk.d2 + cond.len());
            in2.extend_from_slice(&z2);
            in2.extend_from_slice(cond);
            let p2 = blk.net2.forward_f32(&in2);
            let mut z1 = vec![0.0_f32; blk.d1];
            for j in 0..blk.d1 {
                let s = shifted_softplus_arcsinh_f32(p2[j]);
                z1[j] = x1[j] * s + p2[blk.d1 + j];
                ld += s.ln();
            }

            h.clear();
            h.extend_from_slice(&z1);
            h.extend_from_slice(&z2);
        }
        if let Some(mob) = &self.mobius {
            let (hm, ldm) = mob.forward_f32(&h, cond);
            h = hm;
            ld += ldm;
        }
        let log_base = if let Some(base) = &self.low_rank_base {
            base.log_prob_cpu_f32(&h, cond)
        } else {
            let quad: f32 = h.iter().map(|&v| v * v).sum();
            f64::from(-0.5 * quad - (d as f32) * (HALF_LN_2PI as f32))
        };
        log_base + f64::from(ld)
    }

    fn sample_z_checked_f64(
        &self,
        cond: &[f64],
        dim: usize,
        rng: &mut Substream,
    ) -> Result<Vec<f64>, SbiError> {
        let mut h: Vec<f64> = match &self.low_rank_base {
            Some(base) => base.sample_checked_f64(cond, rng)?,
            None => (0..dim).map(|_| rng.normal_f64()).collect(),
        };
        if let Some(mob) = &self.mobius {
            let (hm, _) =
                mob.inverse_checked_f64(&h, cond)
                    .ok_or_else(|| SbiError::NumericalFailure {
                        detail: "NUMSBI_NUMERICAL_FAILURE: ConformalMobius inverse overflowed"
                            .to_owned(),
                    })?;
            h = hm;
        }
        for blk in self.blocks.iter().rev() {
            let z1 = &h[..blk.d1];
            let z2 = &h[blk.d1..];

            let mut in2 = Vec::with_capacity(blk.d2 + cond.len());
            in2.extend_from_slice(z2);
            in2.extend_from_slice(cond);
            let p2 = blk.net2.forward_f64(&in2);
            let mut x1 = vec![0.0_f64; blk.d1];
            for j in 0..blk.d1 {
                let s = shifted_softplus_arcsinh_f64(p2[j]);
                x1[j] = (z1[j] - p2[blk.d1 + j]) / s;
            }

            let mut in1 = Vec::with_capacity(blk.d1 + cond.len());
            in1.extend_from_slice(&x1);
            in1.extend_from_slice(cond);
            let p1 = blk.net1.forward_f64(&in1);
            let mut x2 = vec![0.0_f64; blk.d2];
            for j in 0..blk.d2 {
                let s = shifted_softplus_arcsinh_f64(p1[j]);
                x2[j] = (z2[j] - p1[blk.d2 + j]) / s;
            }

            let mut p = Vec::with_capacity(dim);
            p.extend_from_slice(&x1);
            p.extend_from_slice(&x2);
            let mut unperm: Vec<f64> = blk.perm_inv.iter().map(|&idx| p[idx]).collect();
            for j in 0..dim {
                let ls = blk.act_log_scale[j].clamp(-3.0, 3.0);
                unperm[j] = (unperm[j] - blk.act_bias[j]) * (-ls).exp();
            }
            if !unperm.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: "NUMSBI_NUMERICAL_FAILURE: DualCoupling inverse overflowed".to_owned(),
                });
            }
            h = unperm;
        }
        Ok(h)
    }

    fn sample_z_f64(&self, cond: &[f64], dim: usize, rng: &mut Substream) -> Vec<f64> {
        self.sample_z_checked_f64(cond, dim, rng)
            .unwrap_or_else(|_| vec![f64::NAN; dim])
    }
}

/// Complete backend-free CPU `f64` snapshot of a stacked `M`-member `DualCoupling` ensemble.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuDualCouplingEnsembleSnapshot {
    pub dim: usize,
    pub cond_dim: usize,
    pub stack_weights: Vec<f64>,
    pub members: Vec<CpuDualCouplingMemberSnapshot>,
}

fn validate_inverse_perm(perm_fwd: &[usize], perm_inv: &[usize], dim: usize) -> bool {
    if perm_fwd.len() != dim || perm_inv.len() != dim {
        return false;
    }
    let mut seen = vec![false; dim];
    for (i, &p) in perm_fwd.iter().enumerate() {
        if p >= dim || seen[p] || perm_inv[p] != i {
            return false;
        }
        seen[p] = true;
    }
    true
}

impl CpuDualCouplingEnsembleSnapshot {
    /// Validate ensemble member shapes, inverse permutations, stack weights, and weight finiteness.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any dimension, permutation, weight, or stack weight is invalid.
    pub fn validate(&self) -> Result<(), SbiError> {
        if self.dim < 2 || self.cond_dim == 0 || self.members.is_empty() {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "DualCouplingEnsemble requires dim >= 2, cond_dim >= 1, members >= 1 (got {}/{}/{})",
                    self.dim,
                    self.cond_dim,
                    self.members.len()
                ),
            });
        }
        if self.stack_weights.len() != self.members.len() {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "stack_weights len {} != members len {}",
                    self.stack_weights.len(),
                    self.members.len()
                ),
            });
        }
        let mut w_sum = 0.0_f64;
        for &w in &self.stack_weights {
            if !(w.is_finite() && w >= 0.0) {
                return Err(SbiError::InvalidConfig {
                    detail: format!("invalid ensemble stack weight {w}"),
                });
            }
            w_sum += w;
        }
        if !(w_sum.is_finite() && w_sum > 0.0) {
            return Err(SbiError::InvalidConfig {
                detail: "ensemble stack_weights must sum to a positive finite value".to_owned(),
            });
        }
        for (mi, mem) in self.members.iter().enumerate() {
            for (bi, blk) in mem.blocks.iter().enumerate() {
                if blk.d1 == 0 || blk.d2 == 0 || blk.d1.checked_add(blk.d2) != Some(self.dim) {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "member {mi} block {bi} split ({}+{}) != dim {}",
                            blk.d1, blk.d2, self.dim
                        ),
                    });
                }
                if blk.act_log_scale.len() != self.dim
                    || blk.act_bias.len() != self.dim
                    || !blk.act_log_scale.iter().all(|v| v.is_finite())
                    || !blk.act_bias.iter().all(|v| v.is_finite())
                {
                    return Err(SbiError::InvalidConfig {
                        detail: format!("member {mi} block {bi} invalid ActNorm parameters"),
                    });
                }
                if !validate_inverse_perm(&blk.perm_fwd, &blk.perm_inv, self.dim) {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "member {mi} block {bi} perm_fwd/perm_inv are not inverse bijections of 0..{}",
                            self.dim
                        ),
                    });
                }
                let n1_in =
                    blk.d1
                        .checked_add(self.cond_dim)
                        .ok_or_else(|| SbiError::InvalidConfig {
                            detail: format!("member {mi} block {bi} net1 input dim overflow"),
                        })?;
                let n1_out = blk
                    .d2
                    .checked_mul(2)
                    .ok_or_else(|| SbiError::InvalidConfig {
                        detail: format!("member {mi} block {bi} net1 output dim overflow"),
                    })?;
                blk.net1
                    .validate_dims(n1_in, n1_out, &format!("m{mi}.b{bi}.net1"))?;
                let n2_in =
                    blk.d2
                        .checked_add(self.cond_dim)
                        .ok_or_else(|| SbiError::InvalidConfig {
                            detail: format!("member {mi} block {bi} net2 input dim overflow"),
                        })?;
                let n2_out = blk
                    .d1
                    .checked_mul(2)
                    .ok_or_else(|| SbiError::InvalidConfig {
                        detail: format!("member {mi} block {bi} net2 output dim overflow"),
                    })?;
                blk.net2
                    .validate_dims(n2_in, n2_out, &format!("m{mi}.b{bi}.net2"))?;
            }
            if let Some(mob) = &mem.mobius {
                mob.validate(self.dim, self.cond_dim, &format!("m{mi}.mobius"))?;
            }
            if let Some(base) = &mem.low_rank_base {
                base.validate(self.dim, self.cond_dim, &format!("m{mi}.low_rank_base"))?;
            }
        }
        Ok(())
    }

    /// Checked pure-Rust CPU `f64` stacked mixture `log q(z | cond)` failing closed if any active
    /// member overflows to a non-finite value.
    ///
    /// # Errors
    /// Returns [`SbiError::NumericalFailure`] on invalid stack weights or non-finite member output.
    pub fn log_prob_z_checked_f64(&self, z: &[f64], cond: &[f64]) -> Result<f64, SbiError> {
        let w_sum: f64 = self.stack_weights.iter().sum();
        if !(w_sum > 0.0 && w_sum.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_NUMERICAL_FAILURE: invalid DualCouplingEnsemble stack_weights"
                    .to_owned(),
            });
        }
        let mut terms = Vec::with_capacity(self.members.len());
        for (mem, &w) in self.members.iter().zip(self.stack_weights.iter()) {
            if w <= 0.0 {
                terms.push(f64::NEG_INFINITY);
            } else {
                let lp = mem.log_prob_z_checked_f64(z, cond)?;
                terms.push((w / w_sum).ln() + lp);
            }
        }
        let out = log_sum_exp(&terms);
        if !out.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "NUMSBI_NUMERICAL_FAILURE: non-finite DualCouplingEnsemble stacked log_prob ({out})"
                ),
            });
        }
        Ok(out)
    }

    /// Exact pure-Rust CPU `f64` stacked mixture `log q(z | cond)`.
    #[must_use]
    pub fn log_prob_z_f64(&self, z: &[f64], cond: &[f64]) -> f64 {
        let w_sum: f64 = self.stack_weights.iter().sum();
        let terms: Vec<f64> = self
            .members
            .iter()
            .zip(self.stack_weights.iter())
            .map(|(mem, &w)| {
                if w == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    (w / w_sum).ln() + mem.log_prob_z_f64(z, cond)
                }
            })
            .collect();
        log_sum_exp(&terms)
    }

    /// Intrinsic CPU `f32` stacked mixture `log q(z | cond)` for `ParityEvidence` calibration.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn log_prob_z_cpu_f32(&self, z: &[f32], cond: &[f32]) -> f64 {
        let w_sum: f32 = self.stack_weights.iter().map(|&w| w as f32).sum();
        let terms: Vec<f32> = self
            .members
            .iter()
            .zip(self.stack_weights.iter())
            .map(|(mem, &w)| {
                let wf = w as f32;
                if wf == 0.0 {
                    f32::NEG_INFINITY
                } else {
                    (wf / w_sum).ln() + (mem.log_prob_z_cpu_f32(z, cond) as f32)
                }
            })
            .collect();
        let m = terms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !m.is_finite() {
            return f64::from(m);
        }
        let s: f32 = terms.iter().map(|&v| (v - m).exp()).sum();
        f64::from(m + s.ln())
    }

    /// Checked pure-Rust CPU `f64` draw from the stacked `M`-member ensemble.
    ///
    /// # Errors
    /// Returns [`SbiError::NumericalFailure`] if sampling overflows.
    pub fn sample_z_checked_f64(
        &self,
        cond: &[f64],
        rng: &mut Substream,
    ) -> Result<Vec<f64>, SbiError> {
        if self.members.is_empty() || self.stack_weights.len() != self.members.len() {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_NUMERICAL_FAILURE: invalid DualCouplingEnsemble stack_weights"
                    .to_owned(),
            });
        }
        let chosen = pick_positive_weight_member(&self.stack_weights, rng).ok_or_else(|| {
            SbiError::NumericalFailure {
                detail: "NUMSBI_NUMERICAL_FAILURE: invalid DualCouplingEnsemble stack_weights"
                    .to_owned(),
            }
        })?;
        self.members[chosen].sample_z_checked_f64(cond, self.dim, rng)
    }

    /// Exact pure-Rust CPU `f64` draw from the stacked `M`-member ensemble.
    #[must_use]
    pub fn sample_z_f64(&self, cond: &[f64], rng: &mut Substream) -> Vec<f64> {
        if self.members.is_empty() {
            return Vec::new();
        }
        let chosen = pick_positive_weight_member(&self.stack_weights, rng)
            .unwrap_or_else(|| self.members.len() - 1);
        self.members[chosen].sample_z_f64(cond, self.dim, rng)
    }

    /// Build `SbiDagFlowRef`-compliant bipartite coupling visits covering all `dim` coordinates.
    #[must_use]
    pub fn coupling_visits(&self) -> Vec<CouplingVisitSpec> {
        let d1 = self.dim / 2;
        let mut mask_b = vec![false; self.dim];
        for m in &mut mask_b[d1..] {
            *m = true;
        }
        let mut mask_a = vec![false; self.dim];
        for m in &mut mask_a[..d1] {
            *m = true;
        }
        let make_visit = |mask: Vec<bool>| {
            let mut edges = Vec::new();
            for (src, &st) in mask.iter().enumerate() {
                if !st {
                    for (dst, &dt) in mask.iter().enumerate() {
                        if dt {
                            edges.push((src, dst));
                        }
                    }
                }
            }
            CouplingVisitSpec { mask, edges }
        };
        let depth = self.members.first().map_or(1, |m| m.blocks.len());
        let mut visits = Vec::with_capacity(depth * 2);
        for _ in 0..depth {
            visits.push(make_visit(mask_b.clone()));
            visits.push(make_visit(mask_a.clone()));
        }
        visits
    }

    /// Serialize all ensemble weights into backend-agnostic `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        let mut blobs = Vec::new();
        blobs.push(NamedTensorBlob {
            name: "ensemble.stack_weights".to_owned(),
            shape: vec![self.stack_weights.len()],
            data: self.stack_weights.clone(),
        });
        for (mi, mem) in self.members.iter().enumerate() {
            for (bi, blk) in mem.blocks.iter().enumerate() {
                blobs.push(NamedTensorBlob {
                    name: format!("m{mi}.b{bi}.act.log_scale"),
                    shape: vec![self.dim],
                    data: blk.act_log_scale.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("m{mi}.b{bi}.act.bias"),
                    shape: vec![self.dim],
                    data: blk.act_bias.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("m{mi}.b{bi}.perm_fwd"),
                    shape: vec![self.dim],
                    data: blk.perm_fwd.iter().map(|&v| v as f64).collect(),
                });
                for (nt, net) in [("net1", &blk.net1), ("net2", &blk.net2)] {
                    for (lt, lin) in [("fc1", &net.fc1), ("fc2", &net.fc2), ("out", &net.out)] {
                        blobs.push(NamedTensorBlob {
                            name: format!("m{mi}.b{bi}.{nt}.{lt}.weight"),
                            shape: vec![lin.in_dim, lin.out_dim],
                            data: lin.weight.clone(),
                        });
                        blobs.push(NamedTensorBlob {
                            name: format!("m{mi}.b{bi}.{nt}.{lt}.bias"),
                            shape: vec![lin.out_dim],
                            data: lin.bias.clone(),
                        });
                    }
                }
            }
            if let Some(mob) = &mem.mobius {
                for (lt, lin) in [
                    ("fc1", &mob.mlp.fc1),
                    ("fc2", &mob.mlp.fc2),
                    ("out", &mob.mlp.out),
                ] {
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.mobius.{lt}.weight"),
                        shape: vec![lin.in_dim, lin.out_dim],
                        data: lin.weight.clone(),
                    });
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.mobius.{lt}.bias"),
                        shape: vec![lin.out_dim],
                        data: lin.bias.clone(),
                    });
                }
            }
            if let Some(base) = &mem.low_rank_base {
                for (lt, lin) in [
                    ("fc1", &base.fc1),
                    ("out_mu", &base.out_mu),
                    ("out_log_d", &base.out_log_d),
                    ("out_u", &base.out_u),
                ] {
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.low_rank_base.{lt}.weight"),
                        shape: vec![lin.in_dim, lin.out_dim],
                        data: lin.weight.clone(),
                    });
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.low_rank_base.{lt}.bias"),
                        shape: vec![lin.out_dim],
                        data: lin.bias.clone(),
                    });
                }
            }
        }
        blobs
    }
}

// ============================================================================
// ExportedDensePosterior (Portable GraphIr Runtime)
// ============================================================================

/// Pure-Rust backend-free exported flow variant inside [`ExportedDensePosterior`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ExportedFlowCore {
    GmmRqs(CpuCouplingFlowSnapshot),
    GmmRqsEnsemble(CpuRqsEnsembleSnapshot),
    DualCouplingEnsemble(CpuDualCouplingEnsembleSnapshot),
}

/// Complete backend-free CPU `f64` dense posterior snapshot embedded inside `.numsbi/v1` `GraphIr`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedDensePosterior {
    pub param_dim: usize,
    pub obs_dim: usize,
    pub bounds: Vec<SupportBoundSpec>,
    pub scaler: IsotropicRmsScaler,
    pub stage0: ExportedStage0,
    pub flow: ExportedFlowCore,
}

impl ExportedDensePosterior {
    /// Validate every dimension, bound, scaler parameter, Stage-0 transport, and flow tensor
    /// fail-closed before running inference on untrusted `.numsbi/v1` artifacts.
    ///
    /// # Errors
    /// Returns [`SbiError`] if any field is inconsistent, non-finite, or non-SPD.
    pub fn validate(&self) -> Result<(), SbiError> {
        if self.param_dim == 0 || self.obs_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ExportedDensePosterior requires param_dim/obs_dim >= 1 (got {}/{})",
                    self.param_dim, self.obs_dim
                ),
            });
        }
        if self.bounds.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: self.bounds.len(),
            });
        }
        for (j, &b) in self.bounds.iter().enumerate() {
            if !b.is_valid() {
                return Err(SbiError::InvalidConfig {
                    detail: format!("invalid support bound at coord {j}: {b:?}"),
                });
            }
        }
        if self.scaler.mean.len() != self.obs_dim || self.scaler.scale.len() != self.obs_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "scaler length mismatch: mean={} scale={} expected obs_dim={}",
                    self.scaler.mean.len(),
                    self.scaler.scale.len(),
                    self.obs_dim
                ),
            });
        }
        if !self.scaler.mean.iter().all(|v| v.is_finite())
            || !self.scaler.scale.iter().all(|&s| s.is_finite() && s > 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: "scaler mean/scale must be finite with scale > 0".to_owned(),
            });
        }
        self.stage0.validate(self.param_dim, self.obs_dim)?;
        match &self.flow {
            ExportedFlowCore::GmmRqs(snap) => {
                if snap.dim != self.param_dim || snap.cond_dim != self.obs_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "GmmRqs dims ({}, {}) != ({}, {})",
                            snap.dim, snap.cond_dim, self.param_dim, self.obs_dim
                        ),
                    });
                }
                snap.validate()?;
            }
            ExportedFlowCore::GmmRqsEnsemble(ens) => {
                ens.validate(self.param_dim, self.obs_dim)?;
            }
            ExportedFlowCore::DualCouplingEnsemble(snap) => {
                if snap.dim != self.param_dim || snap.cond_dim != self.obs_dim {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "DualCouplingEnsemble dims ({}, {}) != ({}, {})",
                            snap.dim, snap.cond_dim, self.param_dim, self.obs_dim
                        ),
                    });
                }
                snap.validate()?;
            }
        }
        Ok(())
    }

    /// Check whether `theta` lies strictly inside all coordinate supports.
    #[must_use]
    pub fn is_in_strict_support(&self, theta: &[f64]) -> bool {
        theta.len() == self.param_dim
            && self
                .bounds
                .iter()
                .zip(theta.iter())
                .all(|(&b, &t)| b.is_in_strict_support(t))
    }

    /// Checked pure-Rust CPU `f64` normalized `log q(theta | y)`.
    ///
    /// Returns `Ok(f64::NEG_INFINITY)` for strictly out-of-support `theta`, and fails closed with
    /// [`SbiError::NumericalFailure`] if an in-support evaluation overflows to `NaN` or `+inf`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch, non-finite observation, or numerical overflow.
    pub fn log_prob_theta_checked_f64(&self, theta: &[f64], y: &[f64]) -> Result<f64, SbiError> {
        if theta.len() != self.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.param_dim,
                actual: theta.len(),
            });
        }
        if y.len() != self.obs_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.obs_dim,
                actual: y.len(),
            });
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail:
                    "NUMSBI_NUMERICAL_FAILURE: non-finite observation in log_prob_theta_checked_f64"
                        .to_owned(),
            });
        }
        if !theta.iter().all(|v| v.is_finite()) {
            return Ok(f64::NEG_INFINITY);
        }
        if !self.is_in_strict_support(theta) {
            return Ok(f64::NEG_INFINITY);
        }
        let Some((u, ld_sup)) = support_forward_vec(&self.bounds, theta, false) else {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_SUPPORT_SATURATION: in-support point saturated support transform"
                    .to_owned(),
            });
        };
        if !ld_sup.is_finite()
            || self
                .bounds
                .iter()
                .zip(u.iter())
                .any(|(&b, &ui)| b.is_saturated_u(ui))
        {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_SUPPORT_SATURATION: in-support point saturated support transform"
                    .to_owned(),
            });
        }
        let x = self.scaler.transform_row(y);
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_NUMERICAL_FAILURE: observation scaling overflowed".to_owned(),
            });
        }
        let (z, ld_stage0) = self.stage0.whiten_f64(&u, &x)?;
        if !ld_stage0.is_finite() || !z.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "NUMSBI_NUMERICAL_FAILURE: stage0 whitening overflowed".to_owned(),
            });
        }
        let lp_z = match &self.flow {
            ExportedFlowCore::GmmRqs(snap) => snap.log_prob_u_f64(&z, &x),
            ExportedFlowCore::GmmRqsEnsemble(ens) => ens.log_prob_u_checked_f64(&z, &x)?,
            ExportedFlowCore::DualCouplingEnsemble(snap) => snap.log_prob_z_checked_f64(&z, &x)?,
        };
        let total = lp_z + ld_stage0 + ld_sup;
        if !lp_z.is_finite() || !total.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "NUMSBI_NUMERICAL_FAILURE: non-finite log_prob ({total}) for in-support query"
                ),
            });
        }
        Ok(total)
    }

    /// Exact pure-Rust CPU `f64` normalized `log q(theta | y)`.
    /// Returns `-inf` on invalid lengths, non-finite inputs, numerical overflow, or out-of-support `theta`
    /// (never returns `NaN` or `+inf`).
    #[must_use]
    pub fn log_prob_theta_f64(&self, theta: &[f64], y: &[f64]) -> f64 {
        match self.log_prob_theta_checked_f64(theta, y) {
            Ok(lp) if !lp.is_nan() && lp != f64::INFINITY => lp,
            _ => f64::NEG_INFINITY,
        }
    }

    /// Exact pure-Rust CPU `f64` posterior sampling `theta ~ q(theta | y)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `y` has invalid length, non-finite values, or if any sampled draw
    /// overflows to non-finite or out-of-support values.
    pub fn sample_theta_f64(
        &self,
        y: &[f64],
        n_draws: usize,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        if y.len() != self.obs_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "observation length mismatch in sample_theta_f64: expected {}, got {}",
                    self.obs_dim,
                    y.len()
                ),
            });
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail:
                    "NUMSBI_NUMERICAL_FAILURE: non-finite observation passed to sample_theta_f64"
                        .to_owned(),
            });
        }
        let x = self.scaler.transform_row(y);
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail:
                    "NUMSBI_NUMERICAL_FAILURE: observation scaling overflowed in sample_theta_f64"
                        .to_owned(),
            });
        }
        // Pre-validate Stage-0 conditioning once for this observation
        let _ = self.stage0.log_det_whiten_for_obs(&x)?;
        let mut draws = Vec::with_capacity(n_draws);
        for draw_idx in 0..n_draws {
            let z = match &self.flow {
                ExportedFlowCore::GmmRqs(snap) => snap.sample_u_f64(&x, rng),
                ExportedFlowCore::GmmRqsEnsemble(ens) => ens.sample_u_f64(&x, rng),
                ExportedFlowCore::DualCouplingEnsemble(snap) => {
                    snap.sample_z_checked_f64(&x, rng)?
                }
            };
            if !z.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "NUMSBI_NUMERICAL_FAILURE: non-finite latent draw at index {draw_idx}"
                    ),
                });
            }
            let (u, _) = self.stage0.unwhiten_f64(&z, &x)?;
            if !u.iter().all(|v| v.is_finite()) {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "NUMSBI_NUMERICAL_FAILURE: non-finite unwhitened draw at index {draw_idx}"
                    ),
                });
            }
            let theta = support_inverse_vec(&self.bounds, &u);
            if !theta.iter().all(|v| v.is_finite()) || !self.is_in_strict_support(&theta) {
                return Err(SbiError::NumericalFailure {
                    detail: format!(
                        "NUMSBI_NUMERICAL_FAILURE: non-finite or out-of-support draw at index {draw_idx}"
                    ),
                });
            }
            draws.push(theta);
        }
        Ok(draws)
    }

    /// Scan `n_points` row-major query points `[n_points, param_dim]` for support-chart saturation.
    ///
    /// Returns `Ok(out_of_support_count)` when no in-support point saturates, or fails closed with
    /// `NUMSBI_SUPPORT_SATURATION` if any in-support point saturates the support boundary.
    ///
    /// # Errors
    /// Returns [`SbiError`] on length mismatch/overflow or support-chart saturation.
    pub fn check_no_support_saturation(
        &self,
        flat_thetas: &[f64],
        n_points: usize,
    ) -> Result<usize, SbiError> {
        let expected =
            n_points
                .checked_mul(self.param_dim)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "n_points * param_dim overflow".to_owned(),
                })?;
        if flat_thetas.len() != expected {
            return Err(SbiError::DimensionMismatch {
                expected,
                actual: flat_thetas.len(),
            });
        }
        let d = self.param_dim;
        let mut saturation_count = 0_usize;
        let mut out_of_support_count = 0_usize;
        for i in 0..n_points {
            let th = &flat_thetas[i * d..(i + 1) * d];
            if self.is_in_strict_support(th) {
                match support_forward_vec(&self.bounds, th, false) {
                    Some((u, ld))
                        if ld.is_finite()
                            && !self
                                .bounds
                                .iter()
                                .zip(u.iter())
                                .any(|(&b, &ui)| b.is_saturated_u(ui)) => {}
                    _ => saturation_count += 1,
                }
            } else {
                out_of_support_count += 1;
            }
        }
        if saturation_count > 0 {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "NUMSBI_SUPPORT_SATURATION: {saturation_count}/{n_points} in-support query point(s) saturated the parameter support chart boundary"
                ),
            });
        }
        Ok(out_of_support_count)
    }

    /// Batched pure-Rust CPU `f64` posterior sampling over `n_eval` dense observations.
    ///
    /// Returns `(flat_samples: [n_eval * n_samples_per_eval * param_dim], flat_log_q)` where
    /// `flat_log_q` has length `n_eval * n_samples_per_eval` if `compute_log_q` is `true`, else empty.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch, non-finite inputs, or numerical overflow.
    pub fn sample_dense_batch_f64(
        &self,
        eval_y: &[f64],
        n_eval: usize,
        n_samples_per_eval: usize,
        seed: u64,
        compute_log_q: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), SbiError> {
        let expected_y =
            n_eval
                .checked_mul(self.obs_dim)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "n_eval * obs_dim overflow".to_owned(),
                })?;
        if eval_y.len() != expected_y {
            return Err(SbiError::DimensionMismatch {
                expected: expected_y,
                actual: eval_y.len(),
            });
        }
        let total_draws =
            n_eval
                .checked_mul(n_samples_per_eval)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "n_eval * n_samples_per_eval overflow".to_owned(),
                })?;
        let out_samples_len =
            total_draws
                .checked_mul(self.param_dim)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "total_draws * param_dim overflow".to_owned(),
                })?;
        let mut out_samples = Vec::with_capacity(out_samples_len);
        let mut out_log_q = if compute_log_q {
            Vec::with_capacity(total_draws)
        } else {
            Vec::new()
        };
        for obs_idx in 0..n_eval {
            let y_i = &eval_y[obs_idx * self.obs_dim..(obs_idx + 1) * self.obs_dim];
            let mut rng =
                Substream::new(seed, PhaseDomain::Production, 0x5052_534D, obs_idx as u64);
            let draws = self.sample_theta_f64(y_i, n_samples_per_eval, &mut rng)?;
            for draw in &draws {
                if compute_log_q {
                    let lp = self.log_prob_theta_checked_f64(draw, y_i)?;
                    if !lp.is_finite() {
                        return Err(SbiError::NumericalFailure {
                            detail: format!(
                                "NUMSBI_NUMERICAL_FAILURE: non-finite log_q ({lp}) for sampled draw"
                            ),
                        });
                    }
                    out_log_q.push(lp);
                }
                out_samples.extend_from_slice(draw);
            }
        }
        Ok((out_samples, out_log_q))
    }

    /// Batched pure-Rust CPU `f64` normalized `log q(theta | y)` over `n_eval` observations and
    /// `n_points_per_eval` query points per observation.
    ///
    /// Returns `(log_probs: [n_eval * n_points_per_eval], out_of_support_count)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch, `NUMSBI_SUPPORT_SATURATION`, or
    /// `NUMSBI_NUMERICAL_FAILURE`.
    pub fn log_prob_dense_batch_f64(
        &self,
        eval_y: &[f64],
        n_eval: usize,
        eval_theta: &[f64],
        n_points_per_eval: usize,
    ) -> Result<(Vec<f64>, usize), SbiError> {
        let expected_y =
            n_eval
                .checked_mul(self.obs_dim)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "n_eval * obs_dim overflow".to_owned(),
                })?;
        if eval_y.len() != expected_y {
            return Err(SbiError::DimensionMismatch {
                expected: expected_y,
                actual: eval_y.len(),
            });
        }
        let total_pts =
            n_eval
                .checked_mul(n_points_per_eval)
                .ok_or_else(|| SbiError::InvalidConfig {
                    detail: "n_eval * n_points_per_eval overflow".to_owned(),
                })?;
        let out_of_support = self.check_no_support_saturation(eval_theta, total_pts)?;
        let d = self.param_dim;
        let mut lps = Vec::with_capacity(total_pts);
        for obs_idx in 0..n_eval {
            let y_i = &eval_y[obs_idx * self.obs_dim..(obs_idx + 1) * self.obs_dim];
            for pt_idx in 0..n_points_per_eval {
                let off = (obs_idx * n_points_per_eval + pt_idx) * d;
                let th = &eval_theta[off..off + d];
                lps.push(self.log_prob_theta_checked_f64(th, y_i)?);
            }
        }
        Ok((lps, out_of_support))
    }

    /// Human-readable flow family label (`"GmmRqs"`, `"GmmRqsEnsemble"`, or `"DualCouplingEnsemble"`).
    #[must_use]
    pub const fn flow_kind_label(&self) -> &'static str {
        match &self.flow {
            ExportedFlowCore::GmmRqs(_) => "GmmRqs",
            ExportedFlowCore::GmmRqsEnsemble(_) => "GmmRqsEnsemble",
            ExportedFlowCore::DualCouplingEnsemble(_) => "DualCouplingEnsemble",
        }
    }

    /// Ensemble member count (`1` for `GmmRqs`, `M` for `GmmRqsEnsemble` / `DualCouplingEnsemble`).
    #[must_use]
    pub fn n_members(&self) -> usize {
        match &self.flow {
            ExportedFlowCore::GmmRqs(_) => 1,
            ExportedFlowCore::GmmRqsEnsemble(ens) => ens.members.len(),
            ExportedFlowCore::DualCouplingEnsemble(snap) => snap.members.len(),
        }
    }

    /// Ensemble convex stacking weights (`[1.0]` for `GmmRqs`).
    #[must_use]
    pub fn stack_weights(&self) -> Vec<f64> {
        match &self.flow {
            ExportedFlowCore::GmmRqs(_) => vec![1.0],
            ExportedFlowCore::GmmRqsEnsemble(ens) => ens.stack_weights.clone(),
            ExportedFlowCore::DualCouplingEnsemble(snap) => snap.stack_weights.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_linear(in_dim: usize, out_dim: usize) -> CpuLinearSnapshot {
        CpuLinearSnapshot {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        }
    }

    fn identity_stage0_schur(param_dim: usize, obs_dim: usize) -> ExportedStage0 {
        let j = param_dim + obs_dim;
        let mut cov = vec![0.0; j * j];
        for i in 0..j {
            cov[i * j + i] = 1.0;
        }
        ExportedStage0::Schur(Stage0SchurTransport {
            joint_dim: j,
            theta_dim: param_dim,
            mean: vec![0.0; j],
            cov,
        })
    }

    fn identity_stage0_ridge(param_dim: usize, obs_dim: usize) -> ExportedStage0 {
        let mut chol = vec![0.0; param_dim * param_dim];
        for i in 0..param_dim {
            chol[i * param_dim + i] = 1.0;
        }
        ExportedStage0::Ridge(Stage0RidgeTransport {
            param_dim,
            obs_dim,
            mean_u: vec![0.0; param_dim],
            mean_x: vec![0.0; obs_dim],
            weight: vec![0.0; obs_dim * param_dim],
            chol_lower: chol,
            log_det_whiten: 0.0,
            selected_ridge: None,
        })
    }

    #[test]
    fn exported_dense_posterior_dual_coupling_validates_scores_samples_and_rejects_tampering() {
        let d = 2;
        let obs_dim = 2;
        let blk = CpuDualCouplingBlockMember {
            act_log_scale: vec![0.0; d],
            act_bias: vec![0.0; d],
            perm_fwd: vec![1, 0],
            perm_inv: vec![1, 0],
            d1: 1,
            d2: 1,
            net1: CpuCompactMlpMember {
                fc1: zero_linear(1 + obs_dim, 4),
                fc2: zero_linear(4, 4),
                out: zero_linear(4, 2),
            },
            net2: CpuCompactMlpMember {
                fc1: zero_linear(1 + obs_dim, 4),
                fc2: zero_linear(4, 4),
                out: zero_linear(4, 2),
            },
        };
        let mobius = CpuMobiusMember {
            mlp: CpuCompactMlpMember {
                fc1: zero_linear(obs_dim, 4),
                fc2: zero_linear(4, 4),
                out: zero_linear(4, d),
            },
            max_ball_norm: 0.85,
        };
        let low_rank_base = CpuLowRankBaseMember {
            fc1: zero_linear(obs_dim, 4),
            out_mu: zero_linear(4, d),
            out_log_d: zero_linear(4, d),
            out_u: zero_linear(4, d),
            dim: d,
            rank: 1,
        };
        let post = ExportedDensePosterior {
            param_dim: d,
            obs_dim,
            bounds: vec![
                SupportBoundSpec::Bounded { lo: 0.0, hi: 1.0 },
                SupportBoundSpec::Unbounded,
            ],
            scaler: IsotropicRmsScaler {
                mean: vec![0.0, 0.0],
                scale: vec![1.0, 1.0],
                used_isotropic: true,
                max_to_median_std_ratio: 1.0,
            },
            stage0: identity_stage0_schur(d, obs_dim),
            flow: ExportedFlowCore::DualCouplingEnsemble(CpuDualCouplingEnsembleSnapshot {
                dim: d,
                cond_dim: obs_dim,
                stack_weights: vec![1.0],
                members: vec![CpuDualCouplingMemberSnapshot {
                    blocks: vec![blk],
                    mobius: Some(mobius),
                    low_rank_base: Some(low_rank_base),
                }],
            }),
        };
        post.validate()
            .expect("valid dual coupling + mobius + low_rank_base snapshot");

        let mut rng = Substream::new(42, PhaseDomain::Production, 1, 0);
        let draws = post.sample_theta_f64(&[0.2, -0.1], 16, &mut rng).unwrap();
        assert_eq!(draws.len(), 16);
        for dr in &draws {
            assert!(dr[0] > 0.0 && dr[0] < 1.0);
            assert!(post.log_prob_theta_f64(dr, &[0.2, -0.1]).is_finite());
        }
        assert_eq!(
            post.log_prob_theta_f64(&[-0.1, 0.0], &[0.2, -0.1]),
            f64::NEG_INFINITY
        );

        // Ridge Stage0 + Mobius + LowRankBase roundtrip and forged log_det_whiten rejection
        let mut ridge_post = post.clone();
        ridge_post.stage0 = identity_stage0_ridge(d, obs_dim);
        ridge_post.validate().expect("valid Ridge stage0 posterior");
        assert!(
            ridge_post
                .log_prob_theta_checked_f64(&[0.5, 0.2], &[0.2, -0.1])
                .is_ok()
        );
        assert!(
            ridge_post
                .sample_theta_f64(&[0.2, -0.1], 4, &mut rng)
                .is_ok()
        );

        let mut forged_ridge = ridge_post.clone();
        if let ExportedStage0::Ridge(ref mut r) = forged_ridge.stage0 {
            r.log_det_whiten = 12.34;
        }
        assert!(forged_ridge.validate().is_err());

        // Tampered non-bijective permutation must fail validate()
        let mut bad_perm = post.clone();
        if let ExportedFlowCore::DualCouplingEnsemble(ref mut snap) = bad_perm.flow {
            snap.members[0].blocks[0].perm_fwd = vec![0, 0];
        }
        assert!(bad_perm.validate().is_err());

        // Tampered Mobius max_ball_norm >= 1.0 must fail validate()
        let mut bad_mob = post.clone();
        if let ExportedFlowCore::DualCouplingEnsemble(ref mut snap) = bad_mob.flow {
            snap.members[0].mobius.as_mut().unwrap().max_ball_norm = 1.0;
        }
        assert!(bad_mob.validate().is_err());

        // Tampered non-positive scaler scale must fail validate()
        let mut bad_scale = post.clone();
        bad_scale.scaler.scale[0] = 0.0;
        assert!(bad_scale.validate().is_err());

        // Extreme finite weights (1e200) in DualCoupling + Mobius + LowRankBase must fail closed (no panic)
        let mut huge_weights = post.clone();
        if let ExportedFlowCore::DualCouplingEnsemble(ref mut snap) = huge_weights.flow {
            snap.members[0].blocks[0].net1.fc1.weight.fill(1.0e200);
            snap.members[0].blocks[0].net1.fc2.weight.fill(1.0e200);
            snap.members[0].blocks[0].net1.out.weight.fill(1.0e200);
            let lr = snap.members[0].low_rank_base.as_mut().unwrap();
            lr.fc1.weight.fill(1.0e200);
            lr.out_u.weight.fill(1.0e200);
        }
        huge_weights
            .validate()
            .expect("finite weights pass validate");
        let lp_err = huge_weights
            .log_prob_theta_checked_f64(&[0.5, 0.2], &[0.3, -0.4])
            .expect_err("overflowing weights must fail closed in checked log_prob");
        assert!(lp_err.to_string().contains("NUMSBI_NUMERICAL_FAILURE"));
        let lp_safe = huge_weights.log_prob_theta_f64(&[0.5, 0.2], &[0.3, -0.4]);
        assert!(!lp_safe.is_nan() && lp_safe != f64::INFINITY);
        let samp_err = huge_weights
            .sample_theta_f64(&[0.3, -0.4], 4, &mut rng)
            .expect_err("overflowing weights must fail closed in sample_theta_f64");
        assert!(samp_err.to_string().contains("NUMSBI_NUMERICAL_FAILURE"));

        // GmmRqsEnsemble validation, scoring, sampling, and member-overflow fail-closed
        let gmm_member = CpuCouplingFlowSnapshot {
            dim: d,
            cond_dim: obs_dim,
            blocks: Vec::new(),
            base_l0: zero_linear(obs_dim, 4),
            base_l1: zero_linear(4, 2 * (1 + 2 * d)),
            n_components: 2,
            base_df: Some(6.0),
        };
        let rqs_ens_post = ExportedDensePosterior {
            param_dim: d,
            obs_dim,
            bounds: vec![SupportBoundSpec::Unbounded; d],
            scaler: post.scaler.clone(),
            stage0: identity_stage0_ridge(d, obs_dim),
            flow: ExportedFlowCore::GmmRqsEnsemble(CpuRqsEnsembleSnapshot {
                members: vec![gmm_member.clone(), gmm_member],
                stack_weights: vec![0.7, 0.3],
            }),
        };
        rqs_ens_post.validate().expect("valid GmmRqsEnsemble");
        assert_eq!(rqs_ens_post.flow_kind_label(), "GmmRqsEnsemble");
        assert_eq!(rqs_ens_post.n_members(), 2);
        let rqs_draws = rqs_ens_post
            .sample_theta_f64(&[0.1, -0.2], 8, &mut rng)
            .unwrap();
        assert_eq!(rqs_draws.len(), 8);
        assert!(
            rqs_ens_post
                .log_prob_theta_checked_f64(&rqs_draws[0], &[0.1, -0.2])
                .unwrap()
                .is_finite()
        );

        // Huge GmmRqs dim must not panic with arithmetic overflow in validate()
        let bad_gmm = CpuCouplingFlowSnapshot {
            dim: usize::MAX / 2,
            cond_dim: 2,
            blocks: Vec::new(),
            base_l0: zero_linear(2, 4),
            base_l1: zero_linear(4, 1),
            n_components: 2,
            base_df: None,
        };
        assert!(bad_gmm.validate().is_err());

        // P0 #2 regression: n_bins > RQS_MAX_BINS (17 and usize::MAX) must be rejected before
        // rqs_params_per_dim or nn.rs fixed-size array indexing.
        for bad_bins in [crate::nn::RQS_MAX_BINS + 1, usize::MAX] {
            let bad_rqs = CpuCouplingFlowSnapshot {
                dim: 2,
                cond_dim: 2,
                blocks: vec![CpuCouplingBlockSnapshot {
                    dim_a: 1,
                    dim_b: 1,
                    swap: false,
                    n_bins: bad_bins,
                    bound: 5.0,
                    l0: zero_linear(3, 4),
                    l1: zero_linear(4, 4),
                    l2: zero_linear(4, 1),
                }],
                base_l0: zero_linear(2, 4),
                base_l1: zero_linear(4, 2 * (1 + 2 * 2)),
                n_components: 2,
                base_df: None,
            };
            assert!(
                bad_rqs.validate().is_err(),
                "n_bins={bad_bins} must be rejected by CpuCouplingFlowSnapshot::validate"
            );
        }

        // P0 #3 regression: d1 + d2 overflow (usize::MAX + 1) must not panic or wrap mod 2^64.
        let ExportedFlowCore::DualCouplingEnsemble(mut overflow_dual) = post.flow.clone() else {
            unreachable!()
        };
        overflow_dual.members[0].blocks[0].d1 = usize::MAX;
        overflow_dual.members[0].blocks[0].d2 = 1;
        assert!(overflow_dual.validate().is_err());

        // P1 #6 regressions: Bounded { -1e308, 1e308 } rejected (infinite span) & zero-weight
        // ensemble members never sampled.
        assert!(
            !SupportBoundSpec::Bounded {
                lo: -1e308,
                hi: 1e308
            }
            .is_valid()
        );
        assert!(
            SupportBoundSpec::Bounded {
                lo: -1e100,
                hi: 1e100
            }
            .is_valid()
        );
        for _ in 0..64 {
            assert_eq!(
                pick_positive_weight_member(&[0.0, 1.0, 0.0], &mut rng),
                Some(1)
            );
            assert_eq!(
                pick_positive_weight_member(&[0.0, 0.0, 1.0], &mut rng),
                Some(2)
            );
        }
        assert_eq!(pick_positive_weight_member(&[0.0, 0.0], &mut rng), None);
    }
}
