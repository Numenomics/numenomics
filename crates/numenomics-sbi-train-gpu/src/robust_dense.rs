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
        let mut out = Vec::with_capacity(y.len());
        for i in 0..n_rows {
            for j in 0..d {
                let raw = y[i * d + j];
                let z = if raw.is_finite() {
                    ((raw - self.medians[j]) / self.scales[j]).asinh()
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
    // Column L2 norms: `[1, D_in]`
    let col_norm_sq = (w.clone() * w.clone()).sum_dim(0);
    let col_norm = col_norm_sq.sqrt();
    let safe_norm = col_norm.clone().clamp_min(1e-12);
    // `shrink = max(0, (||w_j|| - threshold) / ||w_j||)` — exact 0 whenever `||w_j|| <= threshold`
    let shrink = (col_norm.sub_scalar(threshold)).clamp_min(0.0) / safe_norm;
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
    }

    #[test]
    fn proximal_group_soft_threshold_zeros_weak_columns_and_shrinks_strong_columns() {
        let dev = Device::default();
        // Shape [2, 3]: col 0 norm = 5.0, col 1 norm = 0.5 (<= 1.0 -> exact 0), col 2 norm = 0.0 (no NaN)
        let w_vals = [3.0_f32, 0.3, 0.0, 4.0, 0.4, 0.0];
        let w = Tensor::<1>::from_floats(w_vals.as_slice(), &dev).reshape([2, 3]);
        let shrunk: Vec<f32> = proximal_group_soft_threshold(w, 1.0)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(shrunk.iter().all(|v| v.is_finite()));
        // Col 0 scaled by (5 - 1)/5 = 0.8 -> [2.4, 3.2]
        assert!((shrunk[0] - 2.4).abs() < 1e-5);
        assert!((shrunk[3] - 3.2).abs() < 1e-5);
        // Col 1 (norm 0.5 <= 1.0) -> exact 0
        assert_eq!(shrunk[1], 0.0);
        assert_eq!(shrunk[4], 0.0);
        // Col 2 (zero norm) -> exact 0 (no 0/0 NaN)
        assert_eq!(shrunk[2], 0.0);
        assert_eq!(shrunk[5], 0.0);
    }
}
