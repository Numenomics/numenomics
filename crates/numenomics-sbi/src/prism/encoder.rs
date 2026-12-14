//! Structure-aware observation encoders (`ObservationSchema`, `PrismEncoder`).
//!
//! Supports three observation schemas with train-split-only fitting and zero leakage:
//! - [`ObservationSchema::DenseVector`]: robust median/IQR-or-std standardization + signed `log1p`,
//!   plus cross-validated ridge compression onto `[u, u^2]` when `dim > 16`.
//! - [`ObservationSchema::ExchangeableSet`]: variable-`N` `DeepSet++` permutation-invariant
//!   encoder combining exact 1st & 2nd empirical moments (mean, std, upper-triangular covariance,
//!   min, max, count features) with a deterministic multi-scale orthogonal `SiLU` feature bank
//!   pooled by `(mean, centered_std, max)` and compressed by train-split CV ridge onto
//!   `[u, u^2, u_a * u_b]`.
//! - [`ObservationSchema::Sequence1D`]: variable-length `T x channels` summary pooling global
//!   moments, start/end/peak position, first-difference statistics, lag-1/2 autocovariances,
//!   quartile segment means, cross-channel covariances, and length features.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use faer::linalg::matmul::matmul;
use faer::linalg::solvers::Solve;
use faer::{Accum, Mat, MatRef, Par, Side};
use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::silu;

/// Clipping bound for final standardized summary vectors.
const SUMMARY_CLIP: f64 = 20.0;
/// Random-feature bank width for `ExchangeableSet`.
const SET_RF_DIM: usize = 32;
/// Maximum raw dense dimension before applying ridge compression.
const DENSE_COMPRESS_THRESHOLD: usize = 16;

/// Observation structure schema handled by [`PrismEncoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObservationSchema {
    /// Fixed-length dense observation vector in `R^{dim}`.
    DenseVector {
        /// Observation vector length.
        dim: usize,
    },
    /// Variable-cardinality exchangeable set of `N >= 1` items in `R^{item_dim}`.
    ExchangeableSet {
        /// Per-item vector dimension.
        item_dim: usize,
    },
    /// Variable-length 1D multivariate time series of shape `[T, channels]` (`T >= 1`).
    Sequence1D {
        /// Number of channels per timestep.
        channels: usize,
    },
}

impl ObservationSchema {
    /// Validate that schema dimensions are positive.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if dimension is 0.
    pub fn validate(&self) -> Result<(), SbiError> {
        let d = match *self {
            Self::DenseVector { dim } => dim,
            Self::ExchangeableSet { item_dim } => item_dim,
            Self::Sequence1D { channels } => channels,
        };
        if d == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "ObservationSchema dimension must be positive".to_owned(),
            });
        }
        Ok(())
    }

    /// Underlying per-item / per-timestep / vector element dimension.
    #[must_use]
    pub const fn elem_dim(&self) -> usize {
        match *self {
            Self::DenseVector { dim } => dim,
            Self::ExchangeableSet { item_dim } => item_dim,
            Self::Sequence1D { channels } => channels,
        }
    }
}

/// Fitted linear ridge projection `out = x * W^T + b` (`W` row-major `[out_dim, in_dim]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct RidgeProjector {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f64>,
    b: Vec<f64>,
}

impl RidgeProjector {
    fn project(&self, x: &[f64], out: &mut [f64]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }
}

/// Deterministic multi-scale random-feature bank `phi(y) = SiLU(W * y + b)` for `ExchangeableSet`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SetFeatureBank {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f64>,
    b: Vec<f64>,
}

impl SetFeatureBank {
    fn new(in_dim: usize, out_dim: usize, rng: &mut Substream) -> Self {
        let scales = [0.5_f64, 1.0, 2.0];
        let inv_sqrt_d = 1.0 / (in_dim.max(1) as f64).sqrt();
        let mut w = Vec::with_capacity(out_dim * in_dim);
        let mut b = Vec::with_capacity(out_dim);
        for o in 0..out_dim {
            let sc = scales[o % scales.len()] * inv_sqrt_d;
            for _ in 0..in_dim {
                w.push(sc * rng.normal_f64());
            }
            b.push(0.5 * rng.normal_f64());
        }
        Self {
            in_dim,
            out_dim,
            w,
            b,
        }
    }
}

/// Structure-aware observation encoder producing compact, standardized summary vectors `s(Y)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismEncoder {
    schema: ObservationSchema,
    /// Per-element robust location (median) computed strictly on train split.
    elem_med: Vec<f64>,
    /// Per-element robust scale (IQR/1.349 or std, floored at 1e-6) computed strictly on train split.
    elem_scale: Vec<f64>,
    /// Optional random-feature bank for `ExchangeableSet`.
    set_rf: Option<SetFeatureBank>,
    /// Optional CV ridge projector mapping rich raw features to posterior-moment summaries.
    ridge: Option<RidgeProjector>,
    /// Indices of top-informative raw features kept alongside `ridge` when input is high-dimensional.
    kept_raw_indices: Vec<usize>,
    /// Output summary mean on train split (for final standardization).
    out_mean: Vec<f64>,
    /// Output summary std on train split (floored at 1e-6).
    out_sd: Vec<f64>,
}

#[inline]
fn signed_log1p(x: f64) -> f64 {
    x.signum() * x.abs().ln_1p()
}

/// Smooth $C^1$ identity-core / logarithmic-tail damping: exact identity for `|z| <= hinge`,
/// transitioning with derivative `1.0` at `|z| == hinge` to `asinh` tail compression.
#[inline]
fn smooth_tail_damp_with(z: f64, hinge: f64, scale: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    let a = z.abs();
    if a <= hinge {
        z
    } else {
        z.signum() * (hinge + scale * ((a - hinge) / scale).asinh())
    }
}

#[inline]
fn smooth_tail_damp(z: f64) -> f64 {
    const HINGE: f64 = 6.0;
    const SCALE: f64 = 2.5;
    smooth_tail_damp_with(z, HINGE, SCALE)
}

/// Linearly interpolated quantile `p in [0, 1]` on a pre-sorted non-empty slice.
#[inline]
fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p * ((n - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Compute column-wise robust `(median, scale)` on row-major `[n_rows, dim]` data.
fn compute_robust_loc_scale(data: &[f64], n_rows: usize, dim: usize) -> (Vec<f64>, Vec<f64>) {
    let mut med = vec![0.0; dim];
    let mut scale = vec![1.0; dim];
    if n_rows == 0 {
        return (med, scale);
    }
    let mut col = Vec::with_capacity(n_rows);
    for j in 0..dim {
        col.clear();
        let mut sum = 0.0;
        for i in 0..n_rows {
            let v = data[i * dim + j];
            if v.is_finite() {
                col.push(v);
                sum += v;
            }
        }
        if col.is_empty() {
            continue;
        }
        let n = col.len();
        col.sort_by(f64::total_cmp);
        med[j] = if n % 2 == 1 {
            col[n / 2]
        } else {
            f64::midpoint(col[n / 2 - 1], col[n / 2])
        };
        let q25 = col[n / 4];
        let q75 = col[(3 * n) / 4];
        let iqr_scale = (q75 - q25) / 1.348_979_500_392_163_4;
        let mean = sum / (n as f64);
        let var: f64 = col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>()
            / ((n.saturating_sub(1)).max(1) as f64);
        let sd = var.sqrt();
        scale[j] = if iqr_scale > 1e-6 {
            iqr_scale
        } else {
            sd.max(1e-6)
        };
    }
    (med, scale)
}

/// Build target posterior-moment matrix `T` from whitened `u` (`[n, d_u]`):
/// `[u, u^2]` (plus cross-products `u_a * u_b` when `include_cross && d_u <= 6`).
fn build_moment_targets(
    us: &[f64],
    n: usize,
    d_u: usize,
    include_cross: bool,
) -> (Vec<f64>, usize) {
    let n_cross = if include_cross && d_u <= 6 {
        d_u * (d_u.saturating_sub(1)) / 2
    } else {
        0
    };
    let t_dim = 2 * d_u + n_cross;
    let mut targets = Vec::with_capacity(n * t_dim);
    for i in 0..n {
        let u = &us[i * d_u..(i + 1) * d_u];
        for j in 0..d_u {
            targets.push(u[j]);
        }
        for j in 0..d_u {
            targets.push(u[j] * u[j] - 1.0);
        }
        if n_cross > 0 {
            for a in 0..d_u {
                for b in (a + 1)..d_u {
                    targets.push(u[a] * u[b]);
                }
            }
        }
    }
    (targets, t_dim)
}

/// Fit an internal 5-fold cross-validated ridge regression `X [n, p] -> T [n, q]` strictly inside
/// the train split. Returns `(RidgeProjector, per_feature_importance[p], oof_preds[n * q])`.
#[allow(clippy::too_many_lines)]
fn fit_cv_ridge(
    x_flat: &[f64],
    n: usize,
    p: usize,
    t_flat: &[f64],
    q: usize,
) -> (RidgeProjector, Vec<f64>, Vec<f64>) {
    // Candidate relative lambdas (scaled by n_fold).
    const LAMBDAS: [f64; 6] = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0];
    // Center X and T so intercept is unpenalized.
    let mut x_mean = vec![0.0; p];
    let mut t_mean = vec![0.0; q];
    let inv_n = 1.0 / (n.max(1) as f64);
    for i in 0..n {
        let xr = &x_flat[i * p..(i + 1) * p];
        for j in 0..p {
            x_mean[j] += xr[j];
        }
        let tr = &t_flat[i * q..(i + 1) * q];
        for j in 0..q {
            t_mean[j] += tr[j];
        }
    }
    for v in &mut x_mean {
        *v *= inv_n;
    }
    for v in &mut t_mean {
        *v *= inv_n;
    }

    let mut x_centered = vec![0.0; n * p];
    let mut t_centered = vec![0.0; n * q];
    for i in 0..n {
        for j in 0..p {
            x_centered[i * p + j] = x_flat[i * p + j] - x_mean[j];
        }
        for j in 0..q {
            t_centered[i * q + j] = t_flat[i * q + j] - t_mean[j];
        }
    }

    // Helper to solve (X_tr^T X_tr + lambda * n_tr * I) Beta = X_tr^T T_tr via faer LLT.
    let solve_ridge = |xtx: &Mat<f64>, xtt: &Mat<f64>, reg: f64| -> Mat<f64> {
        let mut a = xtx.clone();
        for j in 0..p {
            a[(j, j)] += reg;
        }
        if let Ok(chol) = a.as_ref().llt(Side::Lower) {
            chol.solve(xtt.as_ref())
        } else {
            for j in 0..p {
                a[(j, j)] += 1.0;
            }
            a.as_ref()
                .llt(Side::Lower)
                .map_or_else(|_| Mat::zeros(p, q), |chol| chol.solve(xtt.as_ref()))
        }
    };

    // Precompute full centered X^T X and X^T T.
    let x_all = MatRef::from_row_major_slice(&x_centered, n, p);
    let t_all = MatRef::from_row_major_slice(&t_centered, n, q);
    let mut xtx_full = Mat::<f64>::zeros(p, p);
    let mut xtt_full = Mat::<f64>::zeros(p, q);
    matmul(
        xtx_full.as_mut(),
        Accum::Replace,
        x_all.transpose(),
        x_all,
        1.0,
        Par::Seq,
    );
    matmul(
        xtt_full.as_mut(),
        Accum::Replace,
        x_all.transpose(),
        t_all,
        1.0,
        Par::Seq,
    );

    // 5-fold CV (or 2-fold if tiny n) strictly on train data with exact fold-excluded centering.
    let n_folds = if n >= 25 { 5 } else { 2 };
    let mut best_lambda = 1.0_f64;
    let mut best_mse = f64::INFINITY;
    let mut oof_preds = vec![0.0; n * q];

    if n >= 8 {
        let mut fold_tr_xtx = Vec::with_capacity(n_folds);
        let mut fold_tr_xtt = Vec::with_capacity(n_folds);
        let mut fold_dt_tr = Vec::with_capacity(n_folds);
        let mut fold_xf_shifted = Vec::with_capacity(n_folds);
        let mut fold_ranges = Vec::with_capacity(n_folds);

        for f in 0..n_folds {
            let start = (f * n) / n_folds;
            let end = ((f + 1) * n) / n_folds;
            let nf = end - start;
            let n_tr = (n - nf).max(1) as f64;
            fold_ranges.push((start, end));

            let xf = MatRef::from_row_major_slice(&x_centered[start * p..end * p], nf, p);
            let tf = MatRef::from_row_major_slice(&t_centered[start * q..end * q], nf, q);
            let mut fxtx = Mat::<f64>::zeros(p, p);
            let mut fxtt = Mat::<f64>::zeros(p, q);
            matmul(
                fxtx.as_mut(),
                Accum::Replace,
                xf.transpose(),
                xf,
                1.0,
                Par::Seq,
            );
            matmul(
                fxtt.as_mut(),
                Accum::Replace,
                xf.transpose(),
                tf,
                1.0,
                Par::Seq,
            );

            // Exact fold-excluded mean shifts relative to global mean:
            // sum_{i not in f} x_c[i] = -sum_{i in f} x_c[i], so dx_tr = -sum_f / n_tr.
            let mut dx_tr = vec![0.0; p];
            let mut dt_tr = vec![0.0; q];
            for i in start..end {
                let xr = &x_centered[i * p..(i + 1) * p];
                for j in 0..p {
                    dx_tr[j] -= xr[j];
                }
                let tr = &t_centered[i * q..(i + 1) * q];
                for c in 0..q {
                    dt_tr[c] -= tr[c];
                }
            }
            for v in &mut dx_tr {
                *v /= n_tr;
            }
            for v in &mut dt_tr {
                *v /= n_tr;
            }

            // Parallel-axis correction for exact fold-excluded centered Gram matrices.
            let mut tr_xtx = xtx_full.clone();
            let mut tr_xtt = xtt_full.clone();
            for r in 0..p {
                let n_dx_r = n_tr * dx_tr[r];
                for c in 0..p {
                    tr_xtx[(r, c)] -= fxtx[(r, c)] + n_dx_r * dx_tr[c];
                }
                for c in 0..q {
                    tr_xtt[(r, c)] -= fxtt[(r, c)] + n_dx_r * dt_tr[c];
                }
            }

            let mut xf_shift = vec![0.0; nf * p];
            for i in 0..nf {
                let src = &x_centered[(start + i) * p..(start + i + 1) * p];
                let dst = &mut xf_shift[i * p..(i + 1) * p];
                for j in 0..p {
                    dst[j] = src[j] - dx_tr[j];
                }
            }

            fold_tr_xtx.push(tr_xtx);
            fold_tr_xtt.push(tr_xtt);
            fold_dt_tr.push(dt_tr);
            fold_xf_shifted.push(xf_shift);
        }

        for &lam in &LAMBDAS {
            let mut mse_sum = 0.0;
            for f in 0..n_folds {
                let (start, end) = fold_ranges[f];
                let nf = end - start;
                let n_tr = (n - nf).max(1) as f64;
                let beta = solve_ridge(&fold_tr_xtx[f], &fold_tr_xtt[f], lam * n_tr);
                let xf = MatRef::from_row_major_slice(&fold_xf_shifted[f], nf, p);
                let mut pred = Mat::<f64>::zeros(nf, q);
                matmul(
                    pred.as_mut(),
                    Accum::Replace,
                    xf,
                    beta.as_ref(),
                    1.0,
                    Par::Seq,
                );
                let dt_tr = &fold_dt_tr[f];
                for i in 0..nf {
                    let tr_row = &t_centered[(start + i) * q..(start + i + 1) * q];
                    for c in 0..q {
                        let diff = (dt_tr[c] + pred[(i, c)]) - tr_row[c];
                        mse_sum += diff * diff;
                    }
                }
            }
            if mse_sum.is_finite() && mse_sum < best_mse {
                best_mse = mse_sum;
                best_lambda = lam;
            }
        }

        // Compute strict out-of-fold predictions at best_lambda.
        for f in 0..n_folds {
            let (start, end) = fold_ranges[f];
            let nf = end - start;
            let n_tr = (n - nf).max(1) as f64;
            let beta = solve_ridge(&fold_tr_xtx[f], &fold_tr_xtt[f], best_lambda * n_tr);
            let xf = MatRef::from_row_major_slice(&fold_xf_shifted[f], nf, p);
            let mut pred = Mat::<f64>::zeros(nf, q);
            matmul(
                pred.as_mut(),
                Accum::Replace,
                xf,
                beta.as_ref(),
                1.0,
                Par::Seq,
            );
            let dt_tr = &fold_dt_tr[f];
            for i in 0..nf {
                let dst = &mut oof_preds[(start + i) * q..(start + i + 1) * q];
                for c in 0..q {
                    dst[c] = t_mean[c] + dt_tr[c] + pred[(i, c)];
                }
            }
        }
    }

    // Refit on full train split with best_lambda.
    let beta = solve_ridge(&xtx_full, &xtt_full, best_lambda * (n.max(1) as f64));

    // Convert Beta [p, q] into row-major W [q, p] and intercept b = t_mean - W * x_mean.
    let mut w = vec![0.0; q * p];
    let mut b = vec![0.0; q];
    let mut importance = vec![0.0; p];
    for o in 0..q {
        let mut dot = 0.0;
        for j in 0..p {
            let v = beta[(j, o)];
            w[o * p + j] = v;
            dot += v * x_mean[j];
            importance[j] += v * v;
        }
        b[o] = t_mean[o] - dot;
    }

    let proj = RidgeProjector {
        in_dim: p,
        out_dim: q,
        w,
        b,
    };
    if n < 8 {
        for i in 0..n {
            proj.project(
                &x_flat[i * p..(i + 1) * p],
                &mut oof_preds[i * q..(i + 1) * q],
            );
        }
    }

    (proj, importance, oof_preds)
}

impl PrismEncoder {
    /// Fit a [`PrismEncoder`] for [`ObservationSchema::DenseVector`] strictly on train split,
    /// returning both the fitted encoder and the standardized (cross-fitted out-of-fold when ridge
    /// summaries are active) training summaries `[n_train, summary_dim]`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions are invalid or mismatch.
    #[allow(clippy::too_many_lines)]
    pub fn fit_dense_with_train_summaries(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_u: &[f64],
        d_theta: usize,
    ) -> Result<(Self, Vec<f64>), SbiError> {
        let schema = ObservationSchema::DenseVector { dim: d_y };
        schema.validate()?;
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: format!("PrismEncoder requires n_train >= 2, got {n_train}"),
            });
        }
        if train_y.len() != n_train * d_y {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * d_y,
                actual: train_y.len(),
            });
        }
        if train_u.len() != n_train * d_theta {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * d_theta,
                actual: train_u.len(),
            });
        }

        let (elem_med, elem_scale) = compute_robust_loc_scale(train_y, n_train, d_y);
        let raw_dim = 3 * d_y;
        let mut raw_feats = vec![0.0; n_train * raw_dim];
        for i in 0..n_train {
            let y_row = &train_y[i * d_y..(i + 1) * d_y];
            let f_row = &mut raw_feats[i * raw_dim..(i + 1) * raw_dim];
            for j in 0..d_y {
                let z = smooth_tail_damp((y_row[j] - elem_med[j]) / elem_scale[j]);
                f_row[j] = z;
                f_row[d_y + j] = signed_log1p(z);
                f_row[2 * d_y + j] = (z * z).ln_1p();
            }
        }

        let (ridge, kept_raw_indices, oof_preds) = if d_y > DENSE_COMPRESS_THRESHOLD {
            let (targets, t_dim) = build_moment_targets(train_u, n_train, d_theta, d_theta <= 6);
            let (proj, importance, oof) =
                fit_cv_ridge(&raw_feats, n_train, raw_dim, &targets, t_dim);
            // Keep up to 16 most informative raw features alongside the ridge moment projection
            // so total summary width stays compact (no MLP overfitting on 100D+ observations).
            let mut order: Vec<usize> = (0..raw_dim).collect();
            order.sort_by(|&a, &b| importance[b].total_cmp(&importance[a]));
            let n_keep = raw_dim.min(16);
            let mut kept = order[..n_keep].to_vec();
            kept.sort_unstable();
            (Some(proj), kept, Some(oof))
        } else if d_y >= 4 && n_train >= 64 {
            let (targets, t_dim) = build_moment_targets(train_u, n_train, d_theta, d_theta <= 3);
            let (proj, _, oof) = fit_cv_ridge(&raw_feats, n_train, raw_dim, &targets, t_dim);
            (Some(proj), (0..raw_dim).collect(), Some(oof))
        } else {
            (None, (0..raw_dim).collect(), None)
        };

        let mut enc = Self {
            schema,
            elem_med,
            elem_scale,
            set_rf: None,
            ridge,
            kept_raw_indices,
            out_mean: Vec::new(),
            out_sd: Vec::new(),
        };
        let s_dim = enc.raw_output_dim();
        let mut s_all = vec![0.0; n_train * s_dim];
        let n_keep = enc.kept_raw_indices.len();
        let ridge_dim = enc.ridge.as_ref().map_or(0, |r| r.out_dim);
        for i in 0..n_train {
            let raw_row = &raw_feats[i * raw_dim..(i + 1) * raw_dim];
            let s_row = &mut s_all[i * s_dim..(i + 1) * s_dim];
            if let Some(oof) = &oof_preds {
                for (k, &idx) in enc.kept_raw_indices.iter().enumerate() {
                    s_row[k] = raw_row[idx];
                }
                s_row[n_keep..n_keep + ridge_dim]
                    .copy_from_slice(&oof[i * ridge_dim..(i + 1) * ridge_dim]);
            } else {
                enc.assemble_from_raw(raw_row, s_row);
            }
        }
        enc.fit_output_standardizer(&s_all, n_train, s_dim);
        for i in 0..n_train {
            enc.standardize_output(&mut s_all[i * s_dim..(i + 1) * s_dim]);
        }
        Ok((enc, s_all))
    }

    /// Fit a [`PrismEncoder`] for [`ObservationSchema::DenseVector`] strictly on train split.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions are invalid or mismatch.
    pub fn fit_dense(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_u: &[f64],
        d_theta: usize,
    ) -> Result<Self, SbiError> {
        Self::fit_dense_with_train_summaries(train_y, n_train, d_y, train_u, d_theta)
            .map(|(enc, _)| enc)
    }

    /// Fit a [`PrismEncoder`] for [`ObservationSchema::ExchangeableSet`] or
    /// [`ObservationSchema::Sequence1D`] on CSR-packed ragged observations (`offsets.len() == n_train + 1`),
    /// returning both the fitted encoder and the standardized (cross-fitted out-of-fold when ridge
    /// summaries are active) training summaries `[n_train, summary_dim]`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is `DenseVector`, offsets are invalid/empty, or dimensions mismatch.
    #[allow(clippy::too_many_lines)]
    pub fn fit_ragged_with_train_summaries(
        schema: ObservationSchema,
        items_flat: &[f64],
        offsets: &[usize],
        train_u: &[f64],
        d_theta: usize,
        seed: u64,
    ) -> Result<(Self, Vec<f64>), SbiError> {
        schema.validate()?;
        if matches!(schema, ObservationSchema::DenseVector { .. }) {
            return Err(SbiError::InvalidConfig {
                detail: "use PrismEncoder::fit_dense for DenseVector schema".to_owned(),
            });
        }
        if offsets.len() < 3 {
            return Err(SbiError::InsufficientData {
                detail: "PrismEncoder::fit_ragged requires n_train >= 2 observations".to_owned(),
            });
        }
        let n_train = offsets.len() - 1;
        let elem_dim = schema.elem_dim();
        if train_u.len() != n_train * d_theta {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * d_theta,
                actual: train_u.len(),
            });
        }
        validate_csr_offsets(offsets, items_flat.len(), elem_dim)?;

        let total_items = offsets[n_train];
        let (elem_med, elem_scale) =
            compute_robust_loc_scale(&items_flat[..total_items * elem_dim], total_items, elem_dim);

        let set_rf = match schema {
            ObservationSchema::ExchangeableSet { item_dim } => {
                let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x5052_534D, 1);
                Some(SetFeatureBank::new(item_dim, SET_RF_DIM, &mut rng))
            }
            ObservationSchema::Sequence1D { .. } | ObservationSchema::DenseVector { .. } => None,
        };

        let mut enc = Self {
            schema,
            elem_med,
            elem_scale,
            set_rf,
            ridge: None,
            kept_raw_indices: Vec::new(),
            out_mean: Vec::new(),
            out_sd: Vec::new(),
        };

        // Extract raw structural features for every training observation.
        let (raw_dim, keep_prefix) = enc.ragged_feature_layout();
        let mut raw_feats = vec![0.0; n_train * raw_dim];
        for i in 0..n_train {
            let start = offsets[i] * elem_dim;
            let end = offsets[i + 1] * elem_dim;
            let n_items = offsets[i + 1] - offsets[i];
            enc.extract_ragged_raw(
                &items_flat[start..end],
                n_items,
                &mut raw_feats[i * raw_dim..(i + 1) * raw_dim],
            );
        }

        // Fit ridge compression for ExchangeableSet (compressing RF pool + moments) or high-dim Sequence1D.
        let include_cross = matches!(schema, ObservationSchema::ExchangeableSet { .. });
        let need_ridge =
            matches!(schema, ObservationSchema::ExchangeableSet { .. }) || raw_dim > 32;
        let oof_preds = if need_ridge {
            let (targets, t_dim) = build_moment_targets(train_u, n_train, d_theta, include_cross);
            let (proj, _, oof) = fit_cv_ridge(&raw_feats, n_train, raw_dim, &targets, t_dim);
            enc.ridge = Some(proj);
            enc.kept_raw_indices = (0..keep_prefix.min(raw_dim)).collect();
            Some(oof)
        } else {
            enc.kept_raw_indices = (0..raw_dim).collect();
            None
        };

        let s_dim = enc.raw_output_dim();
        let mut s_all = vec![0.0; n_train * s_dim];
        let n_keep = enc.kept_raw_indices.len();
        let ridge_dim = enc.ridge.as_ref().map_or(0, |r| r.out_dim);
        for i in 0..n_train {
            let raw_row = &raw_feats[i * raw_dim..(i + 1) * raw_dim];
            let s_row = &mut s_all[i * s_dim..(i + 1) * s_dim];
            if let Some(oof) = &oof_preds {
                for (k, &idx) in enc.kept_raw_indices.iter().enumerate() {
                    s_row[k] = raw_row[idx];
                }
                s_row[n_keep..n_keep + ridge_dim]
                    .copy_from_slice(&oof[i * ridge_dim..(i + 1) * ridge_dim]);
            } else {
                enc.assemble_from_raw(raw_row, s_row);
            }
        }
        enc.fit_output_standardizer(&s_all, n_train, s_dim);
        for i in 0..n_train {
            enc.standardize_output(&mut s_all[i * s_dim..(i + 1) * s_dim]);
        }
        Ok((enc, s_all))
    }

    /// Fit a [`PrismEncoder`] for [`ObservationSchema::ExchangeableSet`] or
    /// [`ObservationSchema::Sequence1D`] on CSR-packed ragged observations (`offsets.len() == n_train + 1`).
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is `DenseVector`, offsets are invalid/empty, or dimensions mismatch.
    pub fn fit_ragged(
        schema: ObservationSchema,
        items_flat: &[f64],
        offsets: &[usize],
        train_u: &[f64],
        d_theta: usize,
        seed: u64,
    ) -> Result<Self, SbiError> {
        Self::fit_ragged_with_train_summaries(schema, items_flat, offsets, train_u, d_theta, seed)
            .map(|(enc, _)| enc)
    }

    /// Observation schema of this encoder.
    #[must_use]
    pub const fn schema(&self) -> &ObservationSchema {
        &self.schema
    }

    /// Dimension of the encoded summary vector `s(Y)`.
    #[must_use]
    pub fn summary_dim(&self) -> usize {
        self.out_mean.len()
    }

    fn raw_output_dim(&self) -> usize {
        self.kept_raw_indices.len() + self.ridge.as_ref().map_or(0, |r| r.out_dim)
    }

    fn fit_output_standardizer(&mut self, s_all: &[f64], n: usize, s_dim: usize) {
        let mut mean = vec![0.0; s_dim];
        let inv_n = 1.0 / (n.max(1) as f64);
        for i in 0..n {
            let row = &s_all[i * s_dim..(i + 1) * s_dim];
            for j in 0..s_dim {
                mean[j] += row[j];
            }
        }
        for m in &mut mean {
            *m *= inv_n;
        }
        let mut var = vec![0.0; s_dim];
        let denom = ((n.saturating_sub(1)).max(1)) as f64;
        for i in 0..n {
            let row = &s_all[i * s_dim..(i + 1) * s_dim];
            for j in 0..s_dim {
                let d = row[j] - mean[j];
                var[j] += d * d;
            }
        }
        let sd: Vec<f64> = var.iter().map(|&v| (v / denom).sqrt().max(1e-6)).collect();
        self.out_mean = mean;
        self.out_sd = sd;
    }

    fn assemble_from_raw(&self, raw: &[f64], out: &mut [f64]) {
        let n_keep = self.kept_raw_indices.len();
        for (k, &idx) in self.kept_raw_indices.iter().enumerate() {
            out[k] = raw[idx];
        }
        if let Some(proj) = &self.ridge {
            proj.project(raw, &mut out[n_keep..n_keep + proj.out_dim]);
        }
    }

    fn standardize_output(&self, out: &mut [f64]) {
        for j in 0..out.len() {
            let z = (out[j] - self.out_mean[j]) / self.out_sd[j];
            out[j] = smooth_tail_damp_with(z, 8.0, 3.0).clamp(-SUMMARY_CLIP, SUMMARY_CLIP);
        }
    }

    /// Return `(total_raw_dim, exact_moment_prefix_len)` for ragged schemas.
    fn ragged_feature_layout(&self) -> (usize, usize) {
        match self.schema {
            ObservationSchema::DenseVector { dim } => (3 * dim, 3 * dim),
            ObservationSchema::ExchangeableSet { item_dim } => {
                let cov_len = if item_dim <= 8 {
                    item_dim * (item_dim + 1) / 2
                } else {
                    0
                };
                // mean + std + log_var + upper_tri_cov + min + max + 5 quantiles + [ln(N), 1/sqrt(N)]
                let moment_len = 10 * item_dim + cov_len + 2;
                let rf_len = self.set_rf.as_ref().map_or(0, |rf| 3 * rf.out_dim);
                (moment_len + rf_len, moment_len)
            }
            ObservationSchema::Sequence1D { channels } => {
                // Per channel: 7 global + 2 diff + 2 autocov + 4 quartiles = 15
                let cross_len = if (2..=6).contains(&channels) {
                    channels * (channels - 1) / 2
                } else {
                    0
                };
                let total = 15 * channels + cross_len + 2;
                let keep = total.min(32);
                (total, keep)
            }
        }
    }

    fn extract_ragged_raw(&self, items: &[f64], n_items: usize, out: &mut [f64]) {
        match self.schema {
            ObservationSchema::ExchangeableSet { item_dim } => {
                self.extract_set_raw(items, n_items, item_dim, out);
            }
            ObservationSchema::Sequence1D { channels } => {
                self.extract_sequence_raw(items, n_items, channels, out);
            }
            ObservationSchema::DenseVector { .. } => {}
        }
    }

    #[allow(clippy::too_many_lines)]
    fn extract_set_raw(&self, items: &[f64], n_items: usize, item_dim: usize, out: &mut [f64]) {
        let n_f = n_items as f64;
        let inv_n = 1.0 / n_f;
        let mut z_items = vec![0.0; n_items * item_dim];
        let mut mean = vec![0.0; item_dim];
        let mut min_v = vec![f64::INFINITY; item_dim];
        let mut max_v = vec![f64::NEG_INFINITY; item_dim];

        for i in 0..n_items {
            let src = &items[i * item_dim..(i + 1) * item_dim];
            let dst = &mut z_items[i * item_dim..(i + 1) * item_dim];
            for j in 0..item_dim {
                let z = smooth_tail_damp((src[j] - self.elem_med[j]) / self.elem_scale[j]);
                dst[j] = z;
                mean[j] += z;
                if z < min_v[j] {
                    min_v[j] = z;
                }
                if z > max_v[j] {
                    max_v[j] = z;
                }
            }
        }
        for m in &mut mean {
            *m *= inv_n;
        }

        let mut var = vec![0.0; item_dim];
        let cov_len = if item_dim <= 8 {
            item_dim * (item_dim + 1) / 2
        } else {
            0
        };
        let mut cov = vec![0.0; cov_len];
        for i in 0..n_items {
            let z = &z_items[i * item_dim..(i + 1) * item_dim];
            for a in 0..item_dim {
                let da = z[a] - mean[a];
                var[a] += da * da;
            }
            if cov_len > 0 {
                let mut idx = 0;
                for a in 0..item_dim {
                    let da = z[a] - mean[a];
                    for b in a..item_dim {
                        cov[idx] += da * (z[b] - mean[b]);
                        idx += 1;
                    }
                }
            }
        }

        let mut pos = 0;
        for j in 0..item_dim {
            out[pos] = mean[j];
            pos += 1;
        }
        for j in 0..item_dim {
            out[pos] = (var[j] * inv_n).sqrt();
            pos += 1;
        }
        for j in 0..item_dim {
            out[pos] = (var[j] * inv_n + 1e-6).ln();
            pos += 1;
        }
        for c in &cov {
            out[pos] = (*c) * inv_n;
            pos += 1;
        }
        let mut col = Vec::with_capacity(n_items);
        let mut q_lo = vec![0.0; item_dim];
        let mut q_hi = vec![0.0; item_dim];
        let mut q_mid = vec![0.0; item_dim * 5];
        for j in 0..item_dim {
            col.clear();
            for i in 0..n_items {
                col.push(z_items[i * item_dim + j]);
            }
            col.sort_by(f64::total_cmp);
            if n_items >= 16 {
                q_lo[j] = sorted_quantile(&col, 0.03);
                q_hi[j] = sorted_quantile(&col, 0.97);
            } else {
                q_lo[j] = min_v[j];
                q_hi[j] = max_v[j];
            }
            for (k, &p) in [0.10, 0.25, 0.50, 0.75, 0.90].iter().enumerate() {
                q_mid[j * 5 + k] = sorted_quantile(&col, p);
            }
        }
        for j in 0..item_dim {
            out[pos] = q_lo[j];
            pos += 1;
        }
        for j in 0..item_dim {
            out[pos] = q_hi[j];
            pos += 1;
        }
        out[pos..pos + item_dim * 5].copy_from_slice(&q_mid);
        pos += item_dim * 5;
        out[pos] = n_f.ln();
        out[pos + 1] = 1.0 / n_f.sqrt();
        pos += 2;

        // Multi-scale random-feature bank pooled by (mean, centered_std, upper-tail/max).
        if let Some(rf) = &self.set_rf {
            let d_rf = rf.out_dim;
            let mut phi_all = vec![0.0; n_items * d_rf];
            let mut rf_mean = vec![0.0; d_rf];
            let mut rf_max = vec![f64::NEG_INFINITY; d_rf];
            for i in 0..n_items {
                let z = &z_items[i * item_dim..(i + 1) * item_dim];
                let p_row = &mut phi_all[i * d_rf..(i + 1) * d_rf];
                for o in 0..d_rf {
                    let w_row = &rf.w[o * item_dim..(o + 1) * item_dim];
                    let mut acc = rf.b[o];
                    for j in 0..item_dim {
                        acc += w_row[j] * z[j];
                    }
                    let v = silu(acc);
                    p_row[o] = v;
                    rf_mean[o] += v;
                    if v > rf_max[o] {
                        rf_max[o] = v;
                    }
                }
            }
            for m in &mut rf_mean {
                *m *= inv_n;
            }
            let mut rf_var = vec![0.0; d_rf];
            for i in 0..n_items {
                let p_row = &phi_all[i * d_rf..(i + 1) * d_rf];
                for o in 0..d_rf {
                    let d = p_row[o] - rf_mean[o];
                    rf_var[o] += d * d;
                }
            }
            if n_items >= 16 {
                let mut rf_col = Vec::with_capacity(n_items);
                for o in 0..d_rf {
                    rf_col.clear();
                    for i in 0..n_items {
                        rf_col.push(phi_all[i * d_rf + o]);
                    }
                    rf_col.sort_by(f64::total_cmp);
                    rf_max[o] = sorted_quantile(&rf_col, 0.95);
                }
            }
            for o in 0..d_rf {
                out[pos + o] = rf_mean[o];
                out[pos + d_rf + o] = (rf_var[o] * inv_n).sqrt();
                out[pos + 2 * d_rf + o] = rf_max[o];
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn extract_sequence_raw(&self, data: &[f64], seq_len: usize, channels: usize, out: &mut [f64]) {
        let t_f = seq_len as f64;
        let inv_t = 1.0 / t_f;
        let mut z = vec![0.0; seq_len * channels];
        for t in 0..seq_len {
            let src = &data[t * channels..(t + 1) * channels];
            let dst = &mut z[t * channels..(t + 1) * channels];
            for c in 0..channels {
                dst[c] = smooth_tail_damp((src[c] - self.elem_med[c]) / self.elem_scale[c]);
            }
        }

        let mut means = vec![0.0; channels];
        let mut pos = 0;
        let denom_pos = ((seq_len.saturating_sub(1)).max(1)) as f64;

        for c in 0..channels {
            let mut sum = 0.0;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut argmax = 0_usize;
            for t in 0..seq_len {
                let v = z[t * channels + c];
                sum += v;
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                    argmax = t;
                }
            }
            let mean = sum * inv_t;
            means[c] = mean;
            let mut var = 0.0;
            for t in 0..seq_len {
                let d = z[t * channels + c] - mean;
                var += d * d;
            }
            let std = (var * inv_t).sqrt();
            let start_v = z[c];
            let end_v = z[(seq_len - 1) * channels + c];
            let peak_pos = (argmax as f64) / denom_pos;

            // First-difference statistics
            let (mean_abs_dy, std_dy) = if seq_len >= 2 {
                let n_d = (seq_len - 1) as f64;
                let mut sum_dy = 0.0;
                let mut sum_abs = 0.0;
                for t in 0..(seq_len - 1) {
                    let dy = z[(t + 1) * channels + c] - z[t * channels + c];
                    sum_dy += dy;
                    sum_abs += dy.abs();
                }
                let m_dy = sum_dy / n_d;
                let mut v_dy = 0.0;
                for t in 0..(seq_len - 1) {
                    let dy = z[(t + 1) * channels + c] - z[t * channels + c] - m_dy;
                    v_dy += dy * dy;
                }
                (sum_abs / n_d, (v_dy / n_d).sqrt())
            } else {
                (0.0, 0.0)
            };

            // Lag-1 and Lag-2 autocovariances
            let ac1 = if seq_len >= 2 {
                let mut acc = 0.0;
                for t in 0..(seq_len - 1) {
                    acc += (z[t * channels + c] - mean) * (z[(t + 1) * channels + c] - mean);
                }
                acc / ((seq_len - 1) as f64)
            } else {
                0.0
            };
            let ac2 = if seq_len >= 3 {
                let mut acc = 0.0;
                for t in 0..(seq_len - 2) {
                    acc += (z[t * channels + c] - mean) * (z[(t + 2) * channels + c] - mean);
                }
                acc / ((seq_len - 2) as f64)
            } else {
                0.0
            };

            // 4 temporal-segment quartile means
            let mut q_means = [0.0; 4];
            for q in 0..4 {
                let s0 = (q * seq_len) / 4;
                let s1 = ((q + 1) * seq_len) / 4;
                if s1 > s0 {
                    let mut qs = 0.0;
                    for t in s0..s1 {
                        qs += z[t * channels + c];
                    }
                    q_means[q] = qs / ((s1 - s0) as f64);
                } else {
                    let idx = ((q * seq_len) / 4).min(seq_len - 1);
                    q_means[q] = z[idx * channels + c];
                }
            }

            out[pos] = mean;
            out[pos + 1] = std;
            out[pos + 2] = min_v;
            out[pos + 3] = max_v;
            out[pos + 4] = start_v;
            out[pos + 5] = end_v;
            out[pos + 6] = peak_pos;
            out[pos + 7] = mean_abs_dy;
            out[pos + 8] = std_dy;
            out[pos + 9] = ac1;
            out[pos + 10] = ac2;
            out[pos + 11] = q_means[0];
            out[pos + 12] = q_means[1];
            out[pos + 13] = q_means[2];
            out[pos + 14] = q_means[3];
            pos += 15;
        }

        if (2..=6).contains(&channels) {
            for a in 0..channels {
                for b in (a + 1)..channels {
                    let mut acc = 0.0;
                    for t in 0..seq_len {
                        acc += (z[t * channels + a] - means[a]) * (z[t * channels + b] - means[b]);
                    }
                    out[pos] = acc * inv_t;
                    pos += 1;
                }
            }
        }

        out[pos] = t_f.ln();
        out[pos + 1] = 1.0 / t_f.sqrt();
    }

    /// Encode a single dense observation vector into `s_out` (`len == self.summary_dim()`).
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is not `DenseVector` or dimensions mismatch.
    pub fn encode_dense_into(&self, y: &[f64], s_out: &mut [f64]) -> Result<(), SbiError> {
        let ObservationSchema::DenseVector { dim } = self.schema else {
            return Err(SbiError::InvalidConfig {
                detail: "encode_dense_into called on non-DenseVector PrismEncoder".to_owned(),
            });
        };
        if y.len() != dim {
            return Err(SbiError::DimensionMismatch {
                expected: dim,
                actual: y.len(),
            });
        }
        if s_out.len() != self.summary_dim() {
            return Err(SbiError::DimensionMismatch {
                expected: self.summary_dim(),
                actual: s_out.len(),
            });
        }
        let mut raw = vec![0.0; 3 * dim];
        for j in 0..dim {
            let z = smooth_tail_damp((y[j] - self.elem_med[j]) / self.elem_scale[j]);
            raw[j] = z;
            raw[dim + j] = signed_log1p(z);
            raw[2 * dim + j] = (z * z).ln_1p();
        }
        self.assemble_from_raw(&raw, s_out);
        self.standardize_output(s_out);
        Ok(())
    }

    /// Encode a single dense observation vector and return the standardized summary vector.
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is not `DenseVector` or dimensions mismatch.
    pub fn encode_dense(&self, y: &[f64]) -> Result<Vec<f64>, SbiError> {
        let mut out = vec![0.0; self.summary_dim()];
        self.encode_dense_into(y, &mut out)?;
        Ok(out)
    }

    /// Encode a single exchangeable set or 1D sequence (`items.len() == n_items * elem_dim`,
    /// `n_items >= 1`) into `s_out`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if schema is `DenseVector`, `n_items == 0`, or dimensions mismatch.
    pub fn encode_ragged_into(
        &self,
        items: &[f64],
        n_items: usize,
        s_out: &mut [f64],
    ) -> Result<(), SbiError> {
        if matches!(self.schema, ObservationSchema::DenseVector { .. }) {
            return Err(SbiError::InvalidConfig {
                detail: "encode_ragged_into called on DenseVector PrismEncoder".to_owned(),
            });
        }
        if n_items == 0 {
            return Err(SbiError::InsufficientData {
                detail: "ragged observation must have at least 1 item/timestep".to_owned(),
            });
        }
        let elem_dim = self.schema.elem_dim();
        if items.len() != n_items * elem_dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_items * elem_dim,
                actual: items.len(),
            });
        }
        if s_out.len() != self.summary_dim() {
            return Err(SbiError::DimensionMismatch {
                expected: self.summary_dim(),
                actual: s_out.len(),
            });
        }
        let (raw_dim, _) = self.ragged_feature_layout();
        let mut raw = vec![0.0; raw_dim];
        self.extract_ragged_raw(items, n_items, &mut raw);
        self.assemble_from_raw(&raw, s_out);
        self.standardize_output(s_out);
        Ok(())
    }

    /// Encode a single exchangeable set or 1D sequence and return the standardized summary vector.
    ///
    /// # Errors
    /// Returns [`SbiError`] on schema or dimension mismatch.
    pub fn encode_ragged(&self, items: &[f64], n_items: usize) -> Result<Vec<f64>, SbiError> {
        let mut out = vec![0.0; self.summary_dim()];
        self.encode_ragged_into(items, n_items, &mut out)?;
        Ok(out)
    }
}

/// Validate CSR-style offsets `[0, ..., total_items]` for ragged observations.
///
/// # Errors
/// Returns [`SbiError`] if offsets are empty, non-monotonic, contain an empty observation,
/// or exceed `items_flat_len / elem_dim`.
pub(crate) fn validate_csr_offsets(
    offsets: &[usize],
    items_flat_len: usize,
    elem_dim: usize,
) -> Result<(), SbiError> {
    if offsets.is_empty() {
        return Err(SbiError::InvalidConfig {
            detail: "set_offsets must have length n + 1 >= 1".to_owned(),
        });
    }
    if elem_dim == 0 {
        return Err(SbiError::InvalidConfig {
            detail: "item_dim must be positive".to_owned(),
        });
    }
    for w in offsets.windows(2) {
        if w[1] <= w[0] {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "each ragged observation must have >= 1 item, found offset pair ({}, {})",
                    w[0], w[1]
                ),
            });
        }
    }
    let last = *offsets.last().unwrap_or(&0);
    let required = last
        .checked_mul(elem_dim)
        .ok_or_else(|| SbiError::InvalidConfig {
            detail: "set_offsets * item_dim overflow".to_owned(),
        })?;
    if required > items_flat_len {
        return Err(SbiError::DimensionMismatch {
            expected: required,
            actual: items_flat_len,
        });
    }
    Ok(())
}
