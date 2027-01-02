//! **Train-Only Isotropic RMS Observation Scaling (`IsotropicRmsScaler`)**.
//!
//! Aligned with `NumenomicsPlan.SbiConformalMobiusRef` (`Numenomics/pudding#214`, Part 3) and
//! live RTX 5090 high-D PDE / inverse-problem findings (`darcy_32d`, `inverse_64d`):
//! - Per-coordinate standardization `(y_j - mean_j) / std_j` equalizes low-energy boundary-sensor
//!   noise channels with high-energy interior signal channels (e.g. `35x` noise amplification on
//!   `darcy_32d`).
//! - [`IsotropicRmsScaler`] computes `Train`-only per-coordinate means `y_mean` and a single global
//!   RMS scale `rms_global = sqrt(mean_j var_j)`, preserving exact pairwise channel energy ratios
//!   and strict energy ordering (`(y - y_mean) / rms_global`) whenever
//!   `max_j(std_j) / median_j(std_j) <= anisotropy_ratio_threshold` (default `100.0`).
//! - When extreme cross-channel scale anisotropy or heavy-tailed distractors push the ratio above
//!   `anisotropy_ratio_threshold` (or when non-finite/extreme tails occur), it automatically
//!   falls back to [`TrainRobustScaler`] (median/IQR + `asinh` tail damping).

use burn::prelude::*;
use numenomics_core::stats::quantile_sorted;
use numenomics_sbi::SbiError;
use serde::{Deserialize, Serialize};

use crate::robust_dense::TrainRobustScaler;

/// Configuration for [`IsotropicRmsScaler`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IsotropicRmsConfig {
    /// Fall back to per-coordinate [`TrainRobustScaler`] only when `max(std) / median(std)`
    /// exceeds this threshold (default `100.0`).
    pub anisotropy_ratio_threshold: f64,
    /// Strictly positive floor on `rms_global` (default `1e-6`).
    pub min_rms_scale: f64,
}

impl Default for IsotropicRmsConfig {
    fn default() -> Self {
        Self {
            anisotropy_ratio_threshold: 100.0,
            min_rms_scale: 1e-6,
        }
    }
}

/// Active observation scaling regime selected strictly on the `Train` split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObservationScalingMode {
    /// Uniform isotropic scaling `(y - y_mean) / rms_global` preserving channel energy ratios.
    IsotropicRms,
    /// Per-coordinate median/IQR + `asinh` fallback for extreme anisotropy (`> threshold`).
    PerCoordRobust,
}

/// `Train`-only isotropic RMS observation scaler with automatic robust fallback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IsotropicRmsScaler {
    dim: usize,
    mode: ObservationScalingMode,
    means: Vec<f64>,
    rms_global: f64,
    anisotropy_ratio: f64,
    robust_fallback: Option<TrainRobustScaler>,
}

impl IsotropicRmsScaler {
    /// Fit strictly on `Train` observations `train_y: [n_train, dim]` (row-major).
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid config, empty data, shape mismatch, or non-finite inputs.
    pub fn fit_train_only(
        train_y: &[f64],
        n_train: usize,
        dim: usize,
        cfg: &IsotropicRmsConfig,
    ) -> Result<Self, SbiError> {
        if !cfg.anisotropy_ratio_threshold.is_finite()
            || cfg.anisotropy_ratio_threshold < 1.0
            || !cfg.min_rms_scale.is_finite()
            || cfg.min_rms_scale <= 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: "IsotropicRmsConfig requires anisotropy_ratio_threshold >= 1.0 and min_rms_scale > 0"
                    .to_owned(),
            });
        }
        if dim == 0 || n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "IsotropicRmsScaler requires n_train >= 2 and dim >= 1, got ({n_train}, {dim})"
                ),
            });
        }
        if train_y.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_y.len(),
            });
        }
        if !train_y.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite entry in train_y for IsotropicRmsScaler".to_owned(),
            });
        }

        let inv_n = 1.0 / (n_train as f64);
        let mut means = vec![0.0_f64; dim];
        for i in 0..n_train {
            let row = &train_y[i * dim..(i + 1) * dim];
            for j in 0..dim {
                means[j] += row[j] * inv_n;
            }
        }

        let inv_df = 1.0 / ((n_train - 1) as f64);
        let mut vars = vec![0.0_f64; dim];
        for i in 0..n_train {
            let row = &train_y[i * dim..(i + 1) * dim];
            for j in 0..dim {
                let d = row[j] - means[j];
                vars[j] += d * d * inv_df;
            }
        }

        let mean_var = vars.iter().sum::<f64>() / (dim as f64);
        let rms_global = mean_var.max(0.0).sqrt().max(cfg.min_rms_scale);

        let mut stds: Vec<f64> = vars.iter().map(|&v| v.max(0.0).sqrt()).collect();
        stds.sort_by(f64::total_cmp);
        let max_std = *stds.last().unwrap_or(&0.0);
        let med_std = quantile_sorted(&stds, 0.5);
        let anisotropy_ratio = if med_std > 1e-12 * max_std {
            max_std / med_std
        } else if max_std > 0.0 {
            f64::INFINITY
        } else {
            1.0
        };

        let (mode, robust_fallback) = if anisotropy_ratio <= cfg.anisotropy_ratio_threshold {
            (ObservationScalingMode::IsotropicRms, None)
        } else {
            (
                ObservationScalingMode::PerCoordRobust,
                Some(TrainRobustScaler::fit_train_only(train_y, n_train, dim)),
            )
        };

        Ok(Self {
            dim,
            mode,
            means,
            rms_global,
            anisotropy_ratio,
            robust_fallback,
        })
    }

    /// Observation dimension `D`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Selected scaling mode.
    #[must_use]
    pub const fn mode(&self) -> ObservationScalingMode {
        self.mode
    }

    /// Fitted global RMS scale (`> 0`).
    #[must_use]
    pub const fn rms_global(&self) -> f64 {
        self.rms_global
    }

    /// Measured `max(std) / median(std)` ratio on `Train`.
    #[must_use]
    pub const fn anisotropy_ratio(&self) -> f64 {
        self.anisotropy_ratio
    }

    /// Transform row-major observations `y: [n_rows, dim]` in `f64` (exact parity path).
    ///
    /// # Errors
    /// Returns [`SbiError`] on shape mismatch or non-finite inputs in `IsotropicRms` mode.
    pub fn transform_f64(&self, y: &[f64], n_rows: usize) -> Result<Vec<f64>, SbiError> {
        if y.len() != n_rows * self.dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_rows * self.dim,
                actual: y.len(),
            });
        }
        match self.mode {
            ObservationScalingMode::IsotropicRms => {
                if !y.iter().all(|v| v.is_finite()) {
                    return Err(SbiError::NumericalFailure {
                        detail: "non-finite observation in IsotropicRmsScaler::transform_f64"
                            .to_owned(),
                    });
                }
                let inv_rms = 1.0 / self.rms_global;
                let mut out = Vec::with_capacity(y.len());
                for i in 0..n_rows {
                    let row = &y[i * self.dim..(i + 1) * self.dim];
                    for j in 0..self.dim {
                        out.push((row[j] - self.means[j]) * inv_rms);
                    }
                }
                Ok(out)
            }
            ObservationScalingMode::PerCoordRobust => {
                let robust = self
                    .robust_fallback
                    .as_ref()
                    .expect("robust fallback present in PerCoordRobust mode");
                let max_asinh = f64::MAX.asinh();
                let mut out = Vec::with_capacity(y.len());
                for i in 0..n_rows {
                    let row = &y[i * self.dim..(i + 1) * self.dim];
                    for j in 0..self.dim {
                        let raw = row[j];
                        let z = if raw.is_finite() {
                            let med = robust.medians[j];
                            let sc = robust.scales[j];
                            let diff = raw - med;
                            let ratio = if diff.is_finite() {
                                diff / sc
                            } else {
                                let half_diff = 0.5 * raw - 0.5 * med;
                                if sc >= 2.0 {
                                    half_diff / (0.5 * sc)
                                } else {
                                    let sgn = if half_diff >= 0.0 { 1.0 } else { -1.0 };
                                    sgn * f64::INFINITY
                                }
                            };
                            if ratio.is_finite() {
                                ratio.asinh()
                            } else if ratio.is_sign_positive() {
                                max_asinh
                            } else {
                                -max_asinh
                            }
                        } else {
                            0.0
                        };
                        out.push(z);
                    }
                }
                Ok(out)
            }
        }
    }

    /// Transform a Burn tensor `y: [B, dim]` directly on the target device (`ndarray`/`wgpu`/`cuda`).
    ///
    /// Inputs are assumed finite (non-finite inputs propagate without silent masking in Burn).
    ///
    /// # Panics
    /// Panics if `y.dims()[1] != self.dim`.
    #[must_use]
    pub fn transform_burn(&self, y: Tensor<2>) -> Tensor<2> {
        let [_, d] = y.dims();
        assert_eq!(d, self.dim, "IsotropicRmsScaler dim mismatch");
        let dev = y.device();
        match self.mode {
            ObservationScalingMode::IsotropicRms => {
                let means_f32: Vec<f32> = self.means.iter().map(|&v| v as f32).collect();
                let mean_t = Tensor::<1>::from_floats(means_f32.as_slice(), &dev).reshape([1, d]);
                (y - mean_t) / (self.rms_global as f32)
            }
            ObservationScalingMode::PerCoordRobust => {
                let robust = self
                    .robust_fallback
                    .as_ref()
                    .expect("robust fallback present in PerCoordRobust mode");
                let meds_f32: Vec<f32> = robust.medians.iter().map(|&v| v as f32).collect();
                let scs_f32: Vec<f32> = robust.scales.iter().map(|&v| v as f32).collect();
                let med_t = Tensor::<1>::from_floats(meds_f32.as_slice(), &dev).reshape([1, d]);
                let sc_t = Tensor::<1>::from_floats(scs_f32.as_slice(), &dev).reshape([1, d]);
                let z = (y - med_t) / sc_t;
                // Stable symmetric asinh(z) for Burn f32
                let abs_z = z.clone().abs();
                let hi = abs_z.clone().greater_elem(1_000.0_f32);
                let safe_lo = abs_z.clone().clamp_max(1_000.0_f32);
                let safe_hi = abs_z.clamp_min(1_000.0_f32);
                let mag_lo = (safe_lo.clone() + (safe_lo.clone() * safe_lo + 1.0_f32).sqrt()).log();
                let mag_hi = safe_hi.log() + std::f32::consts::LN_2;
                let mag = mag_lo.mask_where(hi, mag_hi);
                mag.clone().mask_where(z.lower_elem(0.0_f32), mag.neg())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isotropic_rms_preserves_energy_ratio_and_falls_back_above_100x_anisotropy() {
        // 1. Darcy-like sensor grid: 3 interior signal channels (std ~ 1.0) + 1 boundary channel (std ~ 1/35)
        // max(std) / median(std) ~= 1.0 <= 100.0 -> IsotropicRms selected; 35x noise is NOT amplified!
        let n = 200;
        let d = 4;
        let mut y_darcy = Vec::with_capacity(n * d);
        for i in 0..n {
            let s0 = ((i as f64) / (n as f64) - 0.5) * 3.4;
            let s1 = (((i * 7) % n) as f64 / (n as f64) - 0.5) * 3.2;
            let s2 = (((i * 13) % n) as f64 / (n as f64) - 0.5) * 3.0;
            let boundary_noise = (((i * 19) % n) as f64 / (n as f64) - 0.5) * (3.4 / 35.0);
            y_darcy.extend_from_slice(&[s0, s1, s2, boundary_noise]);
        }
        let scaler =
            IsotropicRmsScaler::fit_train_only(&y_darcy, n, d, &IsotropicRmsConfig::default())
                .unwrap();
        assert_eq!(scaler.mode(), ObservationScalingMode::IsotropicRms);
        assert!(scaler.anisotropy_ratio() < 5.0);

        let scaled = scaler.transform_f64(&y_darcy, n).unwrap();
        // Verify exact pairwise energy-ratio preservation between channel 0 (signal) and channel 3 (boundary noise)
        let mut raw_e0 = 0.0;
        let mut raw_e3 = 0.0;
        let mut sc_e0 = 0.0;
        let mut sc_e3 = 0.0;
        for i in 0..n {
            let r0 = y_darcy[i * d] - scaler.means[0];
            let r3 = y_darcy[i * d + 3] - scaler.means[3];
            raw_e0 += r0 * r0;
            raw_e3 += r3 * r3;
            sc_e0 += scaled[i * d] * scaled[i * d];
            sc_e3 += scaled[i * d + 3] * scaled[i * d + 3];
        }
        let raw_ratio = raw_e0 / raw_e3;
        let sc_ratio = sc_e0 / sc_e3;
        assert!(
            (raw_ratio - sc_ratio).abs() / raw_ratio < 1e-12,
            "energy ratio must be preserved identically: {raw_ratio} vs {sc_ratio}"
        );
        assert!(
            sc_ratio > 1000.0,
            "boundary noise channel must stay ~35^2 smaller than signal"
        );

        // Burn tensor parity check
        let dev = Device::default();
        let y_f32: Vec<f32> = y_darcy[..4 * d].iter().map(|&v| v as f32).collect();
        let y_t = Tensor::<1>::from_floats(y_f32.as_slice(), &dev).reshape([4, d]);
        let sc_burn: Vec<f32> = scaler.transform_burn(y_t).into_data().try_to_vec().unwrap();
        for (a, b) in scaled[..4 * d].iter().zip(sc_burn.iter()) {
            assert!((*a as f32 - *b).abs() < 1e-4);
        }

        // 2. Extreme anisotropy (> 100x, ~1,400x distractor channel) falls back to PerCoordRobust
        let mut y_aniso = y_darcy;
        for i in 0..n {
            y_aniso[i * d + 3] *= 50_000.0;
        }
        let scaler_aniso =
            IsotropicRmsScaler::fit_train_only(&y_aniso, n, d, &IsotropicRmsConfig::default())
                .unwrap();
        assert_eq!(scaler_aniso.mode(), ObservationScalingMode::PerCoordRobust);
        assert!(scaler_aniso.anisotropy_ratio() > 100.0);
        let sc_aniso = scaler_aniso.transform_f64(&y_aniso[..4 * d], 4).unwrap();
        assert!(sc_aniso.iter().all(|v| v.is_finite() && v.abs() < 20.0));
        // Verify Burn vs f64 parity in PerCoordRobust fallback mode as well
        let y_aniso_f32: Vec<f32> = y_aniso[..4 * d].iter().map(|&v| v as f32).collect();
        let y_aniso_t = Tensor::<1>::from_floats(y_aniso_f32.as_slice(), &dev).reshape([4, d]);
        let sc_aniso_burn: Vec<f32> = scaler_aniso
            .transform_burn(y_aniso_t)
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in sc_aniso.iter().zip(sc_aniso_burn.iter()) {
            assert!(
                (*a as f32 - *b).abs() < 1e-3,
                "PerCoordRobust Burn vs f64 mismatch: {a} vs {b}"
            );
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn isotropic_rms_scaler_runs_on_wgpu() {
        let dev = Device::default();
        let y_train = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let scaler =
            IsotropicRmsScaler::fit_train_only(&y_train, 4, 2, &IsotropicRmsConfig::default())
                .unwrap();
        let y_t =
            Tensor::<1>::from_floats([1.0_f32, 2.0, 3.0, 4.0].as_slice(), &dev).reshape([2, 2]);
        let out: Vec<f32> = scaler.transform_burn(y_t).into_data().try_to_vec().unwrap();
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
