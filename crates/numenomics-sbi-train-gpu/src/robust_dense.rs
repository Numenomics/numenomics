//! Train-only robust dense preprocessing (`median` / `IQR` + `asinh` tail damping) and
//! column-wise proximal L2,1 group-lasso shrinkage for heavy-tailed distractor tasks such as
//! `slcp_distractors` (92 Student-$t(2)$ infinite-variance distractors alongside 8 signal coords).
//!
//! Aligns with `NumenomicsPlan.SbiEncoderRef.groupSoftThreshold` (`Numenomics/pudding#201`).

use burn::prelude::*;
use serde::{Deserialize, Serialize};

const NORMAL_IQR_TO_STD: f64 = 1.348_979_500_392_163_4;
const MIN_ROBUST_SCALE: f64 = 1e-6;

/// Train-only per-coordinate median/IQR + `asinh` robust scaler preventing infinite-variance
/// heavy-tailed distractors from destabilizing dense GPU encoder inputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainRobustScaler {
    /// Coordinate medians fitted strictly on `Train_opt`.
    pub medians: Vec<f64>,
    /// Strictly positive per-coordinate scales (`IQR / 1.34898`, MAD fallback, floored at `1e-6`).
    pub scales: Vec<f64>,
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    debug_assert!(n > 0);
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

impl TrainRobustScaler {
    /// Fit per-coordinate medians and IQR scales strictly on `train_y: [n_train, dim]`.
    ///
    /// # Panics
    /// Panics if `dim == 0`, `n_train == 0`, or `train_y.len() != n_train * dim`.
    #[must_use]
    pub fn fit_train_only(train_y: &[f64], n_train: usize, dim: usize) -> Self {
        assert!(
            dim > 0 && n_train > 0,
            "TrainRobustScaler requires n_train > 0 and dim > 0"
        );
        assert_eq!(
            train_y.len(),
            n_train * dim,
            "train_y length must equal n_train * dim"
        );
        let mut medians = Vec::with_capacity(dim);
        let mut scales = Vec::with_capacity(dim);
        let mut col = Vec::with_capacity(n_train);
        for j in 0..dim {
            col.clear();
            for i in 0..n_train {
                let v = train_y[i * dim + j];
                if v.is_finite() {
                    col.push(v);
                }
            }
            if col.is_empty() {
                medians.push(0.0);
                scales.push(1.0);
                continue;
            }
            col.sort_by(f64::total_cmp);
            let med = sorted_quantile(&col, 0.5);
            let q25 = sorted_quantile(&col, 0.25);
            let q75 = sorted_quantile(&col, 0.75);
            let iqr_scale = (q75 - q25) / NORMAL_IQR_TO_STD;
            let scale = if iqr_scale.is_finite() && iqr_scale >= MIN_ROBUST_SCALE {
                iqr_scale
            } else {
                // MAD fallback for discrete/sparse coordinates whose IQR collapses to 0
                let mut abs_dev: Vec<f64> = col.iter().map(|&v| (v - med).abs()).collect();
                abs_dev.sort_by(f64::total_cmp);
                let mad_scale = sorted_quantile(&abs_dev, 0.5) * 1.482_602_218_505_602;
                if mad_scale.is_finite() && mad_scale >= MIN_ROBUST_SCALE {
                    mad_scale
                } else {
                    1.0
                }
            };
            medians.push(med);
            scales.push(scale);
        }
        Self { medians, scales }
    }

    /// Feature dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.medians.len()
    }

    /// Transform a batch `y: [n_rows, dim]` into smooth `asinh`-damped `f32` features
    /// (`asinh((y - median) / scale)`), mapping non-finite inputs cleanly to `0.0`.
    #[must_use]
    pub fn transform_to_f32(&self, y: &[f64], n_rows: usize) -> Vec<f32> {
        let d = self.dim();
        assert_eq!(y.len(), n_rows * d, "y length must equal n_rows * dim");
        let max_asinh = f64::MAX.asinh();
        let mut out = Vec::with_capacity(y.len());
        for i in 0..n_rows {
            for j in 0..d {
                let raw = y[i * d + j];
                let z = if raw.is_finite() {
                    let med = self.medians[j];
                    let sc = self.scales[j];
                    let diff = raw - med;
                    let ratio = if diff.is_finite() {
                        diff / sc
                    } else {
                        // Overflow-safe half-scaled fallback (e.g. `f64::MAX - (-f64::MAX)`)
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
                out.push(z as f32);
            }
        }
        out
    }
}

/// Column-wise proximal L2,1 group-lasso soft-thresholding operator matching
/// `NumenomicsPlan.SbiEncoderRef.groupSoftThreshold`:
///
/// For an input-layer weight matrix `w: [H, D_in]` (or `[D_in, H]` when transposed before calling),
/// shrinks each column `j` by `max(0, 1 - threshold / ||w[:, j]||_2)`, setting pure-noise input
/// columns whose norm `<= threshold` to exact zero without scale-invariant gating instability.
///
/// Non-positive or non-finite `threshold` returns `w` unchanged.
#[must_use]
pub fn proximal_group_soft_threshold(w: Tensor<2>, threshold: f32) -> Tensor<2> {
    if !threshold.is_finite() || threshold <= 0.0 {
        return w;
    }
    let [rows, cols] = w.dims();
    let device = w.device();
    // Scale-normalized column L2 norm prevents `x^2` overflow on large weights (e.g. `1e20_f32`)
    // and avoids denominator-floor distortion on tiny nonzero columns (`1e-15_f32`).
    let col_max = w.clone().abs().max_dim(0); // [1, D_in]
    let is_zero = col_max.clone().lower_equal_scalar(0.0);
    let ones_row = Tensor::<2>::ones([1, cols], &device);
    let zeros_row = Tensor::<2>::zeros([1, cols], &device);
    let safe_max = col_max.mask_where(is_zero.clone(), ones_row);
    let w_scaled = w.clone() / safe_max.clone().expand([rows, cols]);
    let scaled_norm = (w_scaled.clone() * w_scaled).sum_dim(0).sqrt(); // >= 1.0 on nonzero cols
    // `shrink = max(0, 1 - (threshold / safe_max) / scaled_norm)`, zeroed on empty columns
    let ratio = safe_max.recip().mul_scalar(threshold) / scaled_norm;
    let shrink = ratio
        .neg()
        .add_scalar(1.0)
        .clamp_min(0.0)
        .mask_where(is_zero, zeros_row);
    let shrink_2d = shrink.expand([rows, cols]);
    w * shrink_2d
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn robust_scaler_bounds_heavy_tailed_distractors_and_preserves_signal() {
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x524F_4253, 0);
        let n = 256_usize;
        let dim = 4_usize;
        let mut y = Vec::with_capacity(n * dim);
        for i in 0..n {
            // Coord 0: clean N(2.0, 0.5^2); Coord 1: heavy-tailed Student-t(2) with massive outliers
            let sig = 2.0 + 0.5 * rng.normal_f64();
            let g1 = rng.normal_f64();
            let g2 = rng.normal_f64();
            let chi2 = (g1 * g1 + g2 * g2).max(1e-6);
            let mut t2 = rng.normal_f64() / (chi2 / 2.0).sqrt();
            if i == 0 {
                t2 = 1e9;
            } else if i == 1 {
                t2 = -1e9;
            }
            // Coord 2: constant (tests zero-IQR fallback); Coord 3: sparse binary
            let c3 = if i % 20 == 0 { 1.0 } else { 0.0 };
            y.extend_from_slice(&[sig, t2, 5.0, c3]);
        }

        let scaler = TrainRobustScaler::fit_train_only(&y, n, dim);
        assert!((scaler.medians[0] - 2.0).abs() < 0.25);
        assert!(scaler.scales[0] > 0.3 && scaler.scales[0] < 0.8);
        // Massive 1e9 outliers must NOT explode scale of coord 1
        assert!(
            scaler.scales[1] < 5.0,
            "IQR scale leaked heavy-tail outlier: {}",
            scaler.scales[1]
        );
        assert_eq!(scaler.scales[2], 1.0);

        let z = scaler.transform_to_f32(&y, n);
        assert!(z.iter().all(|v| v.is_finite()));
        // 1e9 outlier smoothly compressed to ~asinh(1e9) ≈ 21.4 (finite, bounded!)
        assert!(z[1].abs() < 30.0 && z[dim + 1].abs() < 30.0);

        // Extreme finite subtraction overflow (`f64::MAX - (-f64::MAX)`) must stay finite!
        let ext_scaler = TrainRobustScaler::fit_train_only(&[-f64::MAX], 1, 1);
        let z_ext = ext_scaler.transform_to_f32(&[f64::MAX], 1);
        assert!(
            z_ext[0].is_finite() && z_ext[0] > 0.0,
            "overflowed extreme transform: {z_ext:?}"
        );
    }

    #[test]
    fn proximal_group_soft_threshold_zeros_weak_columns_and_shrinks_strong_columns() {
        let dev = Device::default();
        // Shape [2, 5]: col 0 norm=5.0, col 1 norm=0.5 (<=1 -> 0), col 2 norm=0,
        // col 3 huge (1e20 -> no square overflow!), col 4 tiny (3e-15, 4e-15, norm=5e-15 > 1e-15).
        let w_vals = [3.0_f32, 0.3, 0.0, 3e20, 3e-15, 4.0, 0.4, 0.0, 4e20, 4e-15];
        let w = Tensor::<1>::from_floats(w_vals.as_slice(), &dev).reshape([2, 5]);
        let shrunk: Vec<f32> = proximal_group_soft_threshold(w.clone(), 1.0)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            shrunk.iter().all(|v| v.is_finite()),
            "non-finite shrinkage: {shrunk:?}"
        );
        // Col 0 scaled by (5 - 1)/5 = 0.8 -> [2.4, 3.2]
        assert!((shrunk[0] - 2.4).abs() < 1e-5);
        assert!((shrunk[5] - 3.2).abs() < 1e-5);
        // Col 1 (norm 0.5 <= 1.0) -> exact 0
        assert_eq!(shrunk[1], 0.0);
        assert_eq!(shrunk[6], 0.0);
        // Col 2 (zero norm) -> exact 0 (no 0/0 NaN)
        assert_eq!(shrunk[2], 0.0);
        assert_eq!(shrunk[7], 0.0);
        // Col 3 (1e20 scale) stays finite and essentially unchanged under threshold 1.0
        assert!((shrunk[3] - 3e20).abs() / 3e20 < 1e-6);
        assert!((shrunk[8] - 4e20).abs() / 4e20 < 1e-6);

        // Tiny nonzero column with tiny threshold (`1e-15`) shrinks accurately without floor distortion
        let shrunk_tiny: Vec<f32> = proximal_group_soft_threshold(w, 1e-15)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!((shrunk_tiny[4] - 2.4e-15).abs() < 1e-19);
        assert!((shrunk_tiny[9] - 3.2e-15).abs() < 1e-19);
    }
}
