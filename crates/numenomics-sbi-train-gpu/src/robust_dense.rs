//! Train-only robust dense preprocessing (`median` / `IQR` + `asinh` tail damping),
//! train-only nonlinear rank-relevance soft gating ([`TrainNonlinearRankGate`]), and
//! column-wise proximal L2,1 group-lasso shrinkage for heavy-tailed distractor tasks such as
//! `slcp_distractors` (92 Student-$t(2)$ infinite-variance distractors alongside 8 signal coords).
//!
//! Aligns with `NumenomicsPlan.SbiEncoderRef.groupSoftThreshold` (`Numenomics/pudding#201`).

use burn::prelude::*;
use numenomics_core::stats::quantile_sorted;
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
            let med = quantile_sorted(&col, 0.5);
            let q25 = quantile_sorted(&col, 0.25);
            let q75 = quantile_sorted(&col, 0.75);
            let iqr_scale = (q75 - q25) / NORMAL_IQR_TO_STD;
            let scale = if iqr_scale.is_finite() && iqr_scale >= MIN_ROBUST_SCALE {
                iqr_scale
            } else {
                // MAD fallback for discrete/sparse coordinates whose IQR collapses to 0
                let mut abs_dev: Vec<f64> = col.iter().map(|&v| (v - med).abs()).collect();
                abs_dev.sort_by(f64::total_cmp);
                let mad_scale = quantile_sorted(&abs_dev, 0.5) * 1.482_602_218_505_602;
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

/// Tie-averaged uniform rank transform mapping finite entries of `col` into `[-1, 1]` and
/// non-finite entries to `0.0`.
fn uniform_ranks_signed(col: &[f64]) -> Vec<f64> {
    let n = col.len();
    let mut finite_idx: Vec<usize> = (0..n).filter(|&i| col[i].is_finite()).collect();
    let m = finite_idx.len();
    let mut out = vec![0.0_f64; n];
    if m < 2 {
        return out;
    }
    finite_idx.sort_by(|&a, &b| col[a].total_cmp(&col[b]).then_with(|| a.cmp(&b)));
    let denom = (m - 1) as f64;
    let mut i = 0_usize;
    while i < m {
        let mut j = i + 1;
        while j < m && col[finite_idx[j]] == col[finite_idx[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j - 1) as f64);
        let mapped = 2.0 * (avg_rank / denom) - 1.0;
        for &idx in &finite_idx[i..j] {
            out[idx] = mapped;
        }
        i = j;
    }
    out
}

/// Centered squared rank vector `r_i^2 - mean(r^2)` capturing variance/scale and symmetric-mode
/// dependencies without sensitivity to heavy-tailed outliers.
fn centered_sq(r: &[f64]) -> Vec<f64> {
    if r.is_empty() {
        return Vec::new();
    }
    let inv_n = 1.0 / (r.len() as f64);
    let mean_sq: f64 = r.iter().map(|&v| v * v).sum::<f64>() * inv_n;
    r.iter().map(|&v| v * v - mean_sq).collect()
}

/// Pearson correlation between two equal-length vectors (`0.0` if either has near-zero variance).
fn abs_pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 || b.len() != n {
        return 0.0;
    }
    let inv_n = 1.0 / (n as f64);
    let ma: f64 = a.iter().sum::<f64>() * inv_n;
    let mb: f64 = b.iter().sum::<f64>() * inv_n;
    let mut num = 0.0_f64;
    let mut va = 0.0_f64;
    let mut vb = 0.0_f64;
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        num += da * db;
        va += da * da;
        vb += db * db;
    }
    let denom = (va * vb).sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        return 0.0;
    }
    (num / denom).abs().clamp(0.0, 1.0)
}

/// Train-only nonlinear rank-relevance soft gate attenuating heavy-tailed distractor columns
/// prior to dense GPU encoder layers while keeping linear, variance/scale, and symmetric-mode
/// signal coordinates open.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainNonlinearRankGate {
    /// Per-coordinate nonlinear rank-relevance scores in `[0, 1]`.
    pub scores: Vec<f64>,
    /// Finite-sample multiple-testing noise floor `tau_null`.
    pub null_threshold: f64,
    /// Per-coordinate soft gate weights in `[min_gate, 1.0]`.
    pub gates: Vec<f64>,
}

impl TrainNonlinearRankGate {
    /// Fit per-coordinate nonlinear rank-relevance soft gates strictly on `Train_opt`
    /// `(train_y: [n_train, d_y], train_theta: [n_train, d_theta])`.
    ///
    /// # Panics
    /// Panics if `n_train == 0`, `d_y == 0`, `d_theta == 0`, or slice lengths mismatch.
    #[must_use]
    pub fn fit_train_only(
        train_y: &[f64],
        train_theta: &[f64],
        n_train: usize,
        d_y: usize,
        d_theta: usize,
        min_gate: f64,
        temperature: f64,
    ) -> Self {
        assert!(
            n_train > 0 && d_y > 0 && d_theta > 0,
            "TrainNonlinearRankGate requires n_train > 0, d_y > 0, d_theta > 0"
        );
        assert_eq!(train_y.len(), n_train * d_y, "train_y length mismatch");
        assert_eq!(
            train_theta.len(),
            n_train * d_theta,
            "train_theta length mismatch"
        );
        let eff_min = if min_gate.is_finite() {
            min_gate.clamp(1e-4, 1.0)
        } else {
            0.02
        };
        let eff_temp = if temperature.is_finite() && temperature > 1e-6 {
            temperature
        } else {
            0.05
        };

        // Precompute rank and centered-squared-rank columns for all `d_theta` targets.
        let mut th_r: Vec<Vec<f64>> = Vec::with_capacity(d_theta);
        let mut th_q: Vec<Vec<f64>> = Vec::with_capacity(d_theta);
        let mut col = vec![0.0_f64; n_train];
        for t in 0..d_theta {
            for i in 0..n_train {
                col[i] = train_theta[i * d_theta + t];
            }
            let r = uniform_ranks_signed(&col);
            let q = centered_sq(&r);
            th_r.push(r);
            th_q.push(q);
        }

        let n_tests = (4.0 * (d_y as f64) * (d_theta as f64) + 2.0).max(2.0);
        let null_threshold = ((2.0 * n_tests.ln()) / (n_train.max(2) as f64)).sqrt();

        let mut scores = Vec::with_capacity(d_y);
        let mut gates = Vec::with_capacity(d_y);
        for j in 0..d_y {
            for i in 0..n_train {
                col[i] = train_y[i * d_y + j];
            }
            let ry = uniform_ranks_signed(&col);
            let qy = centered_sq(&ry);
            let mut best = 0.0_f64;
            for t in 0..d_theta {
                let c_rr = abs_pearson_corr(&ry, &th_r[t]);
                let c_qr = abs_pearson_corr(&qy, &th_r[t]);
                let c_rq = abs_pearson_corr(&ry, &th_q[t]);
                let c_qq = abs_pearson_corr(&qy, &th_q[t]);
                best = best.max(c_rr).max(c_qr).max(c_rq).max(c_qq);
            }
            scores.push(best);
            // Center the logistic transition slightly above `null_threshold` (`+1.5 * eff_temp`)
            // so null coordinates below `tau_null` cleanly attenuate below ~0.20 while genuine
            // signals above `tau_null` stay open near 1.0.
            let center = null_threshold + 1.5 * eff_temp;
            let z = ((best - center) / eff_temp).clamp(-40.0, 40.0);
            let sig = 1.0 / (1.0 + (-z).exp());
            gates.push(eff_min + (1.0 - eff_min) * sig);
        }

        Self {
            scores,
            null_threshold,
            gates,
        }
    }

    /// Feature dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.gates.len()
    }

    /// Apply frozen soft gates elementwise to a flattened `[n_rows, d_y]` `f32` matrix.
    #[must_use]
    pub fn apply_f32(&self, z: &[f32], n_rows: usize) -> Vec<f32> {
        let d = self.dim();
        assert_eq!(z.len(), n_rows * d, "z length must equal n_rows * dim");
        let mut out = Vec::with_capacity(z.len());
        for i in 0..n_rows {
            for j in 0..d {
                out.push(z[i * d + j] * (self.gates[j] as f32));
            }
        }
        out
    }

    /// Export frozen soft gates as a `[1, d_y]` Burn `f32` tensor on `device` for GPU broadcast.
    #[must_use]
    pub fn gate_tensor(&self, device: &Device) -> Tensor<2> {
        let g32: Vec<f32> = self.gates.iter().map(|&v| v as f32).collect();
        Tensor::<1>::from_floats(g32.as_slice(), device).reshape([1, self.dim()])
    }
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

    #[test]
    fn nonlinear_rank_gate_separates_linear_and_variance_signals_from_student_t2_distractors() {
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5241_4E4B, 0);
        let n = 512_usize;
        let d_theta = 3_usize;
        let d_signal = 4_usize;
        let d_dist = 20_usize;
        let d_y = d_signal + d_dist;

        let mut train_th = Vec::with_capacity(n * d_theta);
        let mut train_y = Vec::with_capacity(n * d_y);
        for i in 0..n {
            let t0 = rng.normal_f64();
            let t1 = rng.normal_f64();
            let t2 = rng.normal_f64();
            train_th.extend_from_slice(&[t0, t1, t2]);

            // Signal 0: linear in t0
            let y0 = t0 + 0.3 * rng.normal_f64();
            // Signal 1: pure variance / scale modulation from t1 (zero linear correlation!)
            let scale1 = (0.9 * t1).exp();
            let y1 = scale1 * rng.normal_f64();
            // Signal 2: symmetric quadratic signal in t2^2
            let y2 = t2 * t2 + 0.25 * rng.normal_f64();
            // Signal 3: monotone nonlinear warp of t0
            let y3 = (1.5 * t0).sinh() + 0.2 * rng.normal_f64();
            train_y.extend_from_slice(&[y0, y1, y2, y3]);

            // 20 heavy-tailed Student-t(2) distractors (with 1e9 outlier on row 0)
            for k in 0..d_dist {
                let g1 = rng.normal_f64();
                let g2 = rng.normal_f64();
                let chi2 = (g1 * g1 + g2 * g2).max(1e-6);
                let mut dist = rng.normal_f64() / (chi2 / 2.0).sqrt();
                if i == 0 && k == 0 {
                    dist = 1e9;
                }
                train_y.push(dist);
            }
        }

        let gate = TrainNonlinearRankGate::fit_train_only(
            &train_y, &train_th, n, d_y, d_theta, 0.02, 0.02,
        );
        assert_eq!(gate.dim(), d_y);
        for j in 0..d_signal {
            assert!(
                gate.gates[j] > 0.80,
                "signal coord {j} gate too low: {} (score={}, tau={})",
                gate.gates[j],
                gate.scores[j],
                gate.null_threshold
            );
        }
        for j in d_signal..d_y {
            assert!(
                gate.gates[j] < 0.25,
                "distractor coord {j} gate leaked: {} (score={}, tau={})",
                gate.gates[j],
                gate.scores[j],
                gate.null_threshold
            );
        }

        let dev = Device::default();
        let gt = gate.gate_tensor(&dev);
        assert_eq!(gt.dims(), [1, d_y]);
        let ones = vec![1.0_f32; 2 * d_y];
        let applied = gate.apply_f32(&ones, 2);
        assert!((applied[0] - gate.gates[0] as f32).abs() < 1e-6);
    }
}
