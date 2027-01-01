//! Structure-aware observation encoders (`ObservationSchema`, `PrismEncoder`).
//!
//! Supports three observation schemas with train-split-only fitting and zero leakage:
//! - [`ObservationSchema::DenseVector`]: discrete/binary coordinate deduplication, undamped linear
//!   standardization + heavy-tail `log1p` features, pairwise quadratic cross-products `z_a * z_b`
//!   (all pairs for `d_y <= 12`, top-informative continuous pairs for `d_y > 12`), and per-target
//!   5-fold CV ridge compression with out-of-fold $R^2$ pruning and SNR scaling.
//! - [`ObservationSchema::ExchangeableSet`]: variable-`N` `DeepSet++` permutation-invariant
//!   encoder combining exact undamped & robust 1st/2nd moments, exact sample extrema `(min, max)`
//!   at all sample sizes, 7 quantiles, subpopulation-gated conditional moments (choice/censoring/sign
//!   stratification + smooth `softplus` gates), and a deterministic multi-scale `SiLU` feature bank
//!   compressed by per-target CV ridge.
//! - [`ObservationSchema::Sequence1D`]: variable-length `T x channels` summary combining global &
//!   differential statistics, dyadic autocovariances, directed lagged cross-channel covariances,
//!   phase-preserving complex DFT features (real/imag + log-amplitude), quartile segment means, and
//!   a linearly resampled trajectory grid.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place as llt_solve_in_place;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::softplus;
use numenomics_core::stats;
use serde::{Deserialize, Serialize};

use std::collections::BTreeMap;

use crate::SbiError;
use crate::nn::silu;

/// Clipping bound for final standardized summary vectors.
const SUMMARY_CLIP: f64 = 20.0;
/// Random-feature bank width for `ExchangeableSet`.
const SET_RF_DIM: usize = 32;
/// Maximum raw dense dimension before applying high-D compression.
pub(crate) const DENSE_COMPRESS_THRESHOLD: usize = 16;
/// Maximum number of screened discrete pairwise interaction products `z_a * z_b` kept by the
/// discrete interaction candidate encoder.
const MAX_DISCRETE_INTERACTION_PAIRS: usize = 24;
/// Maximum number of sparse active dense coordinates selected by robust marginal SIS (`d_y > 16`).
const MAX_DENSE_SPARSE_ACTIVE_COLS: usize = 16;
/// Maximum number of active discrete columns screened exhaustively for pairwise interactions.
const MAX_DISCRETE_SCREEN_COLS: usize = 128;
/// Harmonic DFT frequencies extracted per sequence channel.
const SEQ_DFT_FREQS: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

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
    /// Two-level hierarchical nested set of `N >= 1` items in `R^{item_dim}` (`item_dim >= 2`),
    /// where column `0` holds the discrete group identifier `g_i` and columns `1..item_dim` hold
    /// the within-group observation values `x_{ij}`. Invariant under the wreath product `S_J ≀ S_{N_j}`
    /// (permutations of items within groups AND arbitrary renaming/reordering of group IDs).
    NestedSet {
        /// Per-item vector dimension (`>= 2`: `group_id` + `item_dim - 1` value coordinates).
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
        match *self {
            Self::DenseVector { dim: d }
            | Self::ExchangeableSet { item_dim: d }
            | Self::Sequence1D { channels: d } => {
                if d == 0 {
                    return Err(SbiError::InvalidConfig {
                        detail: "ObservationSchema dimension must be positive".to_owned(),
                    });
                }
            }
            Self::NestedSet { item_dim } => {
                if item_dim < 2 {
                    return Err(SbiError::InvalidConfig {
                        detail: format!(
                            "ObservationSchema::NestedSet requires item_dim >= 2 (group_id + values), got {item_dim}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Underlying per-item / per-timestep / vector element dimension.
    #[must_use]
    pub const fn elem_dim(&self) -> usize {
        match *self {
            Self::DenseVector { dim } => dim,
            Self::ExchangeableSet { item_dim } | Self::NestedSet { item_dim } => item_dim,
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
#[allow(clippy::struct_excessive_bools)]
pub struct PrismEncoder {
    schema: ObservationSchema,
    /// Per-element robust location (median) computed strictly on train split.
    elem_med: Vec<f64>,
    /// Per-element robust scale (IQR/1.349 or std, floored at 1e-6) computed strictly on train split.
    elem_scale: Vec<f64>,
    /// Per-element linear mean on train split (`#[serde(default)]` for v1 compatibility).
    #[serde(default)]
    elem_mean: Vec<f64>,
    /// Per-element linear std on train split (`#[serde(default)]` for v1 compatibility).
    #[serde(default)]
    elem_std: Vec<f64>,
    /// Per-element discrete-support indicator (`<= 3` distinct values on train split).
    #[serde(default)]
    col_is_discrete: Vec<bool>,
    /// Dense primary coordinate indices `0..dim` used to form pairwise cross-products `z_a * z_b`.
    #[serde(default)]
    dense_interaction_cols: Vec<usize>,
    /// Optional sparse active coordinate subset `S` (`1 <= |S| <= 16`, sorted ascending) selected
    /// by train-only robust marginal Sure Independence Screening on high-D dense inputs (`d_y > 16`).
    /// When empty, all `0..dim` coordinates are extracted as before.
    #[serde(default)]
    dense_active_cols: Vec<usize>,
    /// Explicit screened dense coordinate pairs `(a, b)` used to form pairwise cross-products
    /// `z_a * z_b` (used by the discrete pairwise-interaction candidate encoder).
    #[serde(default)]
    dense_explicit_pairs: Vec<(usize, usize)>,
    /// Whether v2 dense feature layout is active (`false` on deserialized v1 artifacts).
    #[serde(default)]
    dense_v2: bool,
    /// Whether v2 exchangeable-set feature layout is active (`false` on deserialized v1 artifacts).
    #[serde(default)]
    set_v2: bool,
    /// Train-discovered discrete grouping/condition key columns `(col_idx, sorted_levels)`
    /// (`3 <= K <= 12` distinct values) for `ExchangeableSet` per-level conditional pooling.
    #[serde(default)]
    set_discrete_keys: Vec<(usize, Vec<f64>)>,
    /// Whether v2 sequence feature layout is active (`false` on deserialized v1 artifacts).
    #[serde(default)]
    seq_v2: bool,
    /// Resampled temporal grid length per channel when `seq_v2` is active.
    #[serde(default)]
    seq_grid_len: usize,
    /// Number of leading coordinates in `s` that are direct linear observation coordinates.
    #[serde(default)]
    direct_linear_prefix: usize,
    /// Optional random-feature bank for `ExchangeableSet`.
    set_rf: Option<SetFeatureBank>,
    /// Optional CV ridge projector mapping rich raw features to posterior-moment summaries.
    ridge: Option<RidgeProjector>,
    /// Indices of top-informative raw features kept alongside `ridge`.
    kept_raw_indices: Vec<usize>,
    /// Output summary mean on train split (for final standardization).
    out_mean: Vec<f64>,
    /// Output summary std on train split (floored at 1e-6, incorporating SNR scaling on ridge cols).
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

#[inline]
fn smooth_linear_damp(z: f64) -> f64 {
    smooth_tail_damp_with(z, 12.0, 4.0)
}

struct ColumnStats {
    med: Vec<f64>,
    rob_scale: Vec<f64>,
    mean: Vec<f64>,
    std: Vec<f64>,
    is_discrete: Vec<bool>,
}

/// Compute column-wise robust `(median, rob_scale)`, linear `(mean, std)`, and `is_discrete` (`<= 3` distinct values).
fn compute_column_stats(data: &[f64], n_rows: usize, dim: usize) -> ColumnStats {
    let mut med = vec![0.0; dim];
    let mut rob_scale = vec![1.0; dim];
    let mut mean = vec![0.0; dim];
    let mut std = vec![1.0; dim];
    let mut is_discrete = vec![false; dim];
    if n_rows == 0 {
        return ColumnStats {
            med,
            rob_scale,
            mean,
            std,
            is_discrete,
        };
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
        med[j] = stats::quantile_sorted(&col, 0.5);
        let q25 = col[n / 4];
        let q75 = col[(3 * n) / 4];
        let iqr_scale = (q75 - q25) / 1.348_979_500_392_163_4;
        let m = sum / (n as f64);
        let var: f64 = col.iter().map(|&v| (v - m) * (v - m)).sum::<f64>()
            / ((n.saturating_sub(1)).max(1) as f64);
        let sd = var.sqrt().max(1e-6);
        mean[j] = m;
        std[j] = sd;
        rob_scale[j] = if iqr_scale > 1e-6 { iqr_scale } else { sd };

        if n >= 8 {
            let mut distinct = 1_usize;
            let tol = 1e-12 * (1.0 + col[0].abs().max(col[n - 1].abs()));
            let mut prev = col[0];
            for &v in &col[1..] {
                if (v - prev).abs() > tol {
                    distinct += 1;
                    prev = v;
                    if distinct > 3 {
                        break;
                    }
                }
            }
            is_discrete[j] = distinct <= 3;
        }
    }
    ColumnStats {
        med,
        rob_scale,
        mean,
        std,
        is_discrete,
    }
}

/// Build target posterior-moment matrix `T` from whitened `u` (`[n, d_u]`):
/// - `0..d_u`: primary linear posterior-mean targets `u_j`
/// - next `d_u` (if `include_sat && d_u <= 16`): orthogonalized bounded-score targets `tanh(1.25 * u_j) - c_j * u_j`
/// - next `d_u`: diagonal second-moment targets `u_j^2 - 1`
/// - remaining (if `include_cross && d_u <= 10`): off-diagonal cross-moments `u_a * u_b`
fn build_moment_targets(
    us: &[f64],
    n: usize,
    d_u: usize,
    include_cross: bool,
    include_sat: bool,
) -> (Vec<f64>, usize) {
    let use_sat = include_sat && d_u <= 16 && n >= 16;
    let sat_slopes = if use_sat {
        let mut slopes = vec![0.0; d_u];
        for j in 0..d_u {
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..n {
                let uj = us[i * d_u + j];
                let tj = (1.25 * uj).tanh();
                num += uj * tj;
                den += uj * uj;
            }
            slopes[j] = if den > 1e-12 { num / den } else { 0.0 };
        }
        slopes
    } else {
        Vec::new()
    };

    let n_sat = if use_sat { d_u } else { 0 };
    let n_cross = if include_cross && d_u <= 10 {
        d_u * (d_u.saturating_sub(1)) / 2
    } else {
        0
    };
    let t_dim = 2 * d_u + n_sat + n_cross;
    let mut targets = Vec::with_capacity(n * t_dim);
    for i in 0..n {
        let u = &us[i * d_u..(i + 1) * d_u];
        for j in 0..d_u {
            targets.push(u[j]);
        }
        if use_sat {
            for j in 0..d_u {
                targets.push((1.25 * u[j]).tanh() - sat_slopes[j] * u[j]);
            }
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

struct RidgeFitOutput {
    projector: RidgeProjector,
    importance: Vec<f64>,
    oof_preds: Vec<f64>,
    kept_col_r2: Vec<f64>,
}

/// Fit an internal 5-fold cross-validated multi-lambda ridge regression `X [n, p] -> T [n, q]`
/// strictly inside the train split, selecting the optimal L2 penalty per target column `c` and
/// pruning uninformative zero-signal columns so dead moment predictions are never amplified to unit variance.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn fit_cv_ridge_filtered(
    x_flat: &[f64],
    n: usize,
    p: usize,
    t_flat: &[f64],
    q: usize,
    primary_cols: usize,
    min_primary_r2: f64,
    min_secondary_r2: f64,
) -> RidgeFitOutput {
    const LAMBDAS: [f64; 12] = [
        3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0,
    ];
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
    let mut tss_col = vec![0.0; q];
    for i in 0..n {
        for j in 0..p {
            x_centered[i * p + j] = x_flat[i * p + j] - x_mean[j];
        }
        for c in 0..q {
            let tc = t_flat[i * q + c] - t_mean[c];
            t_centered[i * q + c] = tc;
            tss_col[c] += tc * tc;
        }
    }

    let solve_ridge = |xtx: &Mat<f64>, xtt: &Mat<f64>, reg: f64| -> Mat<f64> {
        let mut a = xtx.clone();
        for j in 0..p {
            a[(j, j)] += reg;
        }
        let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            p,
            Par::Seq,
            Spec::default(),
        ));
        let chol_ok = cholesky_in_place(
            a.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        )
        .is_ok();
        let factored = if chol_ok {
            true
        } else {
            a = xtx.clone();
            for j in 0..p {
                a[(j, j)] += reg + 1.0;
            }
            cholesky_in_place(
                a.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Spec::default(),
            )
            .is_ok()
        };
        if !factored {
            return Mat::zeros(p, q);
        }
        let mut rhs = xtt.clone();
        llt_solve_in_place(a.as_ref(), rhs.as_mut(), Par::Seq, MemStack::new(&mut []));
        rhs
    };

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
    numenomics_core::simd::vzeroupper();

    let n_folds = if n >= 25 { 5 } else { 2 };
    let mut best_lam_idx = vec![7_usize; q]; // default 1.0
    let mut best_mse_col = vec![f64::INFINITY; q];
    let mut oof_full = vec![0.0; n * q];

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
            numenomics_core::simd::vzeroupper();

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

        let mut mse_col = vec![0.0; q];
        for (l_idx, &lam) in LAMBDAS.iter().enumerate() {
            mse_col.fill(0.0);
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
                numenomics_core::simd::vzeroupper();
                let dt_tr = &fold_dt_tr[f];
                for i in 0..nf {
                    let tr_row = &t_centered[(start + i) * q..(start + i + 1) * q];
                    for c in 0..q {
                        let diff = (dt_tr[c] + pred[(i, c)]) - tr_row[c];
                        mse_col[c] += diff * diff;
                    }
                }
            }
            for c in 0..q {
                if mse_col[c].is_finite() && mse_col[c] < best_mse_col[c] {
                    best_mse_col[c] = mse_col[c];
                    best_lam_idx[c] = l_idx;
                }
            }
        }

        // Compute strict out-of-fold predictions for each distinct chosen lambda.
        for (l_idx, &lam) in LAMBDAS.iter().enumerate() {
            if !best_lam_idx.contains(&l_idx) {
                continue;
            }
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
                numenomics_core::simd::vzeroupper();
                let dt_tr = &fold_dt_tr[f];
                for i in 0..nf {
                    let dst = &mut oof_full[(start + i) * q..(start + i + 1) * q];
                    for c in 0..q {
                        if best_lam_idx[c] == l_idx {
                            dst[c] = t_mean[c] + dt_tr[c] + pred[(i, c)];
                        }
                    }
                }
            }
        }
    }

    // Compute per-target-column out-of-fold R^2 and filter uninformative columns.
    let mut col_r2 = vec![0.0; q];
    for c in 0..q {
        if n >= 8 && tss_col[c] > 1e-12 && best_mse_col[c].is_finite() {
            col_r2[c] = (1.0 - best_mse_col[c] / tss_col[c]).clamp(-1.0, 1.0);
        } else {
            col_r2[c] = 0.25;
        }
    }

    let mut kept_cols = Vec::with_capacity(q);
    for c in 0..q {
        let thresh = if c < primary_cols {
            min_primary_r2
        } else {
            min_secondary_r2
        };
        if col_r2[c] >= thresh {
            kept_cols.push(c);
        }
    }
    if kept_cols.is_empty() && q > 0 {
        // Always retain at least the highest-R^2 primary target column.
        let search_end = primary_cols.clamp(1, q);
        let mut best_c = 0;
        for c in 1..search_end {
            if col_r2[c] > col_r2[best_c] {
                best_c = c;
            }
        }
        kept_cols.push(best_c);
    }

    // Refit full-split Beta columns for each distinct chosen lambda among kept_cols.
    let q_kept = kept_cols.len();
    let mut beta_kept = Mat::<f64>::zeros(p, q_kept);
    for (l_idx, &lam) in LAMBDAS.iter().enumerate() {
        let mut uses_lam = false;
        for &c in &kept_cols {
            if best_lam_idx[c] == l_idx {
                uses_lam = true;
                break;
            }
        }
        if !uses_lam {
            continue;
        }
        let beta_l = solve_ridge(&xtx_full, &xtt_full, lam * (n.max(1) as f64));
        for (ko, &c) in kept_cols.iter().enumerate() {
            if best_lam_idx[c] == l_idx {
                for j in 0..p {
                    beta_kept[(j, ko)] = beta_l[(j, c)];
                }
            }
        }
    }

    // Normalize feature importance by per-target variance / R^2 so high-signal targets dominate.
    let mut w = vec![0.0; q_kept * p];
    let mut b = vec![0.0; q_kept];
    let mut importance = vec![0.0; p];
    let mut kept_col_r2 = Vec::with_capacity(q_kept);
    for (ko, &c) in kept_cols.iter().enumerate() {
        let r2_pos = col_r2[c].clamp(0.05, 1.0);
        kept_col_r2.push(r2_pos);
        let mut dot = 0.0;
        for j in 0..p {
            let v = beta_kept[(j, ko)];
            w[ko * p + j] = v;
            dot += v * x_mean[j];
            importance[j] += r2_pos * v * v;
        }
        b[ko] = t_mean[c] - dot;
    }

    let proj = RidgeProjector {
        in_dim: p,
        out_dim: q_kept,
        w,
        b,
    };

    let mut oof_kept = vec![0.0; n * q_kept];
    if n >= 8 {
        for i in 0..n {
            let src = &oof_full[i * q..(i + 1) * q];
            let dst = &mut oof_kept[i * q_kept..(i + 1) * q_kept];
            for (ko, &c) in kept_cols.iter().enumerate() {
                dst[ko] = src[c];
            }
        }
    } else {
        for i in 0..n {
            proj.project(
                &x_flat[i * p..(i + 1) * p],
                &mut oof_kept[i * q_kept..(i + 1) * q_kept],
            );
        }
    }

    RidgeFitOutput {
        projector: proj,
        importance,
        oof_preds: oof_kept,
        kept_col_r2,
    }
}

/// Train-only robust marginal Sure Independence Screening (SIS) for high-D continuous/mixed dense
/// observations (`d_y > 16`). Scores every coordinate `j` using median/IQR-damped
/// `[zr_j, signed_log1p(zr_j), ln(1 + zr_j^2)]` against standardized `(u, u^2 - 1)` targets —
/// immune to infinite-variance heavy-tailed distractors (e.g. Student-t(2)) and free of `p/n`
/// joint-ridge dilution. Returns a sorted sparse active subset `S` ONLY when
/// `1 <= |S| <= MAX_DENSE_SPARSE_ACTIVE_COLS` and `2 * |S| <= d_y`; otherwise returns empty so
/// genuinely dense tasks (e.g. Darcy tomography) remain on the full-dimensional ridge path.
fn screen_dense_sparse_active_cols(
    train_y: &[f64],
    n_train: usize,
    d_y: usize,
    stats: &ColumnStats,
    train_u: &[f64],
    d_theta: usize,
) -> Vec<usize> {
    if n_train < 64 || d_y <= DENSE_COMPRESS_THRESHOLD {
        return Vec::new();
    }
    let inv_n = 1.0 / (n_train as f64);
    let (raw_targets, t_dim) = build_moment_targets(train_u, n_train, d_theta, false, false);
    let mut t_cols: Vec<Vec<f64>> = Vec::with_capacity(t_dim);
    for c in 0..t_dim {
        let mut mean_c = 0.0;
        for i in 0..n_train {
            mean_c += raw_targets[i * t_dim + c];
        }
        mean_c *= inv_n;
        let mut col = vec![0.0; n_train];
        let mut norm_sq = 0.0;
        for i in 0..n_train {
            let v = raw_targets[i * t_dim + c] - mean_c;
            col[i] = v;
            norm_sq += v * v;
        }
        if norm_sq > 1e-12 {
            let inv_norm = 1.0 / norm_sq.sqrt();
            for v in &mut col {
                *v *= inv_norm;
            }
            t_cols.push(col);
        }
    }
    if t_cols.is_empty() {
        return Vec::new();
    }

    let n_tests = (3 * d_y * t_cols.len()).max(2) as f64;
    let f_crit = 2.0 * (n_tests.ln() + 2.5);
    let df = (n_train.saturating_sub(2)).max(1) as f64;
    let r2_thresh = (f_crit / (f_crit + df)).max(0.015);

    let mut f0 = vec![0.0; n_train];
    let mut f1 = vec![0.0; n_train];
    let mut f2 = vec![0.0; n_train];

    let max_r2_against_targets = |buf: &mut [f64]| -> f64 {
        let mean = buf.iter().sum::<f64>() * inv_n;
        let mut norm_sq = 0.0;
        for v in buf.iter_mut() {
            *v -= mean;
            norm_sq += (*v) * (*v);
        }
        if norm_sq <= 1e-12 {
            return 0.0;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        for v in buf.iter_mut() {
            *v *= inv_norm;
        }
        let mut best = 0.0_f64;
        for tc in &t_cols {
            let mut dot = 0.0;
            for i in 0..n_train {
                dot += buf[i] * tc[i];
            }
            let r2 = (dot * dot).clamp(0.0, 1.0);
            if r2 > best {
                best = r2;
            }
        }
        best
    };

    let mut scored: Vec<(usize, f64)> = Vec::new();
    for j in 0..d_y {
        let med_j = stats.med[j];
        let sc_j = stats.rob_scale[j];
        let is_disc = stats.is_discrete[j];
        for i in 0..n_train {
            let zr = smooth_tail_damp((train_y[i * d_y + j] - med_j) / sc_j);
            f0[i] = zr;
            if !is_disc {
                f1[i] = signed_log1p(zr);
                f2[i] = (zr * zr).ln_1p();
            }
        }
        let mut r2 = max_r2_against_targets(&mut f0);
        if !is_disc {
            r2 = r2.max(max_r2_against_targets(&mut f1));
            r2 = r2.max(max_r2_against_targets(&mut f2));
        }
        if r2 >= r2_thresh {
            scored.push((j, r2));
        }
    }

    if scored.is_empty() || scored.len() > MAX_DENSE_SPARSE_ACTIVE_COLS || scored.len() * 2 > d_y {
        return Vec::new();
    }
    let mut active: Vec<usize> = scored.into_iter().map(|(j, _)| j).collect();
    active.sort_unstable();
    active
}

/// Screen train-only centered discrete pairwise products `z_a * z_b` directly against
/// standardized posterior-moment targets of `train_u`, returning up to `max_pairs` non-collinear
/// pairs `(a, b)` (`a < b`) that clear the multiple-testing threshold.
#[allow(clippy::too_many_lines)]
fn screen_discrete_pairwise_interactions(
    train_y: &[f64],
    n_train: usize,
    d_y: usize,
    stats: &ColumnStats,
    train_u: &[f64],
    d_theta: usize,
    max_pairs: usize,
) -> Vec<(usize, usize)> {
    if n_train < 16 || d_y < 2 || max_pairs == 0 {
        return Vec::new();
    }

    let inv_n = 1.0 / (n_train as f64);
    let mut z_cols = vec![vec![0.0; n_train]; d_y];
    let mut z_vars = vec![0.0; d_y];
    let mut active_cols = Vec::with_capacity(d_y);
    for j in 0..d_y {
        let mean_j = stats.mean[j];
        let std_j = stats.std[j];
        let mut sum = 0.0;
        for i in 0..n_train {
            let z = smooth_linear_damp((train_y[i * d_y + j] - mean_j) / std_j);
            z_cols[j][i] = z;
            sum += z;
        }
        let zm = sum * inv_n;
        let var: f64 = z_cols[j].iter().map(|&v| (v - zm) * (v - zm)).sum();
        z_vars[j] = var;
        if var > 1e-12 {
            active_cols.push(j);
        }
    }
    if active_cols.len() < 2 {
        return Vec::new();
    }
    if active_cols.len() > MAX_DISCRETE_SCREEN_COLS {
        active_cols.sort_by(|&a, &b| z_vars[b].total_cmp(&z_vars[a]).then_with(|| a.cmp(&b)));
        active_cols.truncate(MAX_DISCRETE_SCREEN_COLS);
        active_cols.sort_unstable();
    }

    let (raw_targets, t_dim) = build_moment_targets(train_u, n_train, d_theta, d_theta <= 4, false);
    let mut t_cols: Vec<Vec<f64>> = Vec::with_capacity(t_dim);
    for c in 0..t_dim {
        let mut mean_c = 0.0;
        for i in 0..n_train {
            mean_c += raw_targets[i * t_dim + c];
        }
        mean_c *= inv_n;
        let mut col = vec![0.0; n_train];
        let mut norm_sq = 0.0;
        for i in 0..n_train {
            let v = raw_targets[i * t_dim + c] - mean_c;
            col[i] = v;
            norm_sq += v * v;
        }
        if norm_sq > 1e-12 {
            let inv_norm = 1.0 / norm_sq.sqrt();
            for v in &mut col {
                *v *= inv_norm;
            }
            t_cols.push(col);
        }
    }
    if t_cols.is_empty() {
        return Vec::new();
    }

    let m_active = active_cols.len();
    let n_pairs_total = m_active * (m_active - 1) / 2;
    let n_tests = (n_pairs_total * t_cols.len()).max(2) as f64;
    let f_crit = 2.0 * (n_tests.ln() + 2.5);
    let df = (n_train.saturating_sub(2)).max(1) as f64;
    let r2_thresh = (f_crit / (f_crit + df)).max(0.01);

    let mut prod = vec![0.0; n_train];
    let mut scored: Vec<(usize, usize, f64)> = Vec::new();
    for ia in 0..m_active {
        let a = active_cols[ia];
        let za = &z_cols[a];
        for ib in (ia + 1)..m_active {
            let b = active_cols[ib];
            let zb = &z_cols[b];
            let mut sum_p = 0.0;
            for i in 0..n_train {
                let p = smooth_linear_damp(za[i] * zb[i]);
                prod[i] = p;
                sum_p += p;
            }
            let mean_p = sum_p * inv_n;
            let mut var_p = 0.0;
            for i in 0..n_train {
                let d = prod[i] - mean_p;
                prod[i] = d;
                var_p += d * d;
            }
            if var_p <= 1e-12 {
                continue;
            }
            let inv_norm_p = 1.0 / var_p.sqrt();
            for v in &mut prod {
                *v *= inv_norm_p;
            }
            let mut best_r2 = 0.0_f64;
            for tc in &t_cols {
                let mut dot = 0.0;
                for i in 0..n_train {
                    dot += prod[i] * tc[i];
                }
                let r2 = (dot * dot).clamp(0.0, 1.0);
                if r2 > best_r2 {
                    best_r2 = r2;
                }
            }
            if best_r2 >= r2_thresh {
                scored.push((a, b, best_r2));
            }
        }
    }

    if scored.is_empty() {
        return Vec::new();
    }

    // Strict total order: quantized R^2 descending, tie-breaking deterministically by `(a, b)`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let score_key = |r2: f64| -> u64 { (r2.clamp(0.0, 1.0) * 1e9).round() as u64 };
    scored.sort_by(|&(a1, b1, r1), &(a2, b2, r2)| {
        score_key(r2)
            .cmp(&score_key(r1))
            .then_with(|| a1.cmp(&a2))
            .then_with(|| b1.cmp(&b2))
    });

    // Retain up to `max_pairs` non-collinear pairs (`|corr| <= 0.99` on train split).
    let mut selected: Vec<(usize, usize)> = Vec::with_capacity(max_pairs);
    let mut kept_vecs: Vec<Vec<f64>> = Vec::with_capacity(max_pairs);
    for (a, b, _) in scored {
        if selected.len() >= max_pairs {
            break;
        }
        let za = &z_cols[a];
        let zb = &z_cols[b];
        let mut p_vec = vec![0.0; n_train];
        let mut sum_p = 0.0;
        for i in 0..n_train {
            let p = smooth_linear_damp(za[i] * zb[i]);
            p_vec[i] = p;
            sum_p += p;
        }
        let mean_p = sum_p * inv_n;
        let mut var_p = 0.0;
        for v in &mut p_vec {
            *v -= mean_p;
            var_p += *v * *v;
        }
        if var_p <= 1e-12 {
            continue;
        }
        let inv_norm_p = 1.0 / var_p.sqrt();
        for v in &mut p_vec {
            *v *= inv_norm_p;
        }
        let collinear = kept_vecs.iter().any(|prev| {
            let dot: f64 = prev.iter().zip(&p_vec).map(|(x, y)| x * y).sum();
            dot.abs() > 0.99
        });
        if !collinear {
            selected.push((a, b));
            kept_vecs.push(p_vec);
        }
    }

    selected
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

        let stats = compute_column_stats(train_y, n_train, d_y);
        let n_cont = stats.is_discrete.iter().filter(|&&d| !d).count();
        let all_discrete = n_cont == 0;

        let mut enc = Self {
            schema,
            elem_med: stats.med.clone(),
            elem_scale: stats.rob_scale.clone(),
            elem_mean: stats.mean.clone(),
            elem_std: stats.std.clone(),
            col_is_discrete: stats.is_discrete.clone(),
            dense_interaction_cols: Vec::new(),
            dense_active_cols: Vec::new(),
            dense_explicit_pairs: Vec::new(),
            dense_v2: true,
            set_v2: false,
            set_discrete_keys: Vec::new(),
            seq_v2: false,
            seq_grid_len: 0,
            direct_linear_prefix: 0,
            set_rf: None,
            ridge: None,
            kept_raw_indices: Vec::new(),
            out_mean: Vec::new(),
            out_sd: Vec::new(),
        };

        // Determine sparse active subset (robust marginal SIS) & pairwise interaction columns
        // strictly on train split:
        // - For 2 <= d_y <= 12 with >= 2 continuous columns: include all pairs z_a * z_b.
        // - For d_y > 16 with >= 2 continuous columns and n_train >= 64: run robust marginal SIS
        //   first; if a sparse active subset `S` (1 <= |S| <= 16, 2|S| <= d_y) clears the
        //   multiple-testing threshold, restrict extraction, pairs, and CV ridge strictly to `S`
        //   (eliminating heavy-tailed Student-t(2) distractors and p/n ridge dilution).
        // - Otherwise for d_y > 12: run Stage-1 primary CV ridge to pick top-10 continuous coords.
        if n_cont >= 2 && (2..=12).contains(&d_y) {
            enc.dense_interaction_cols = (0..d_y).filter(|&j| !enc.col_is_discrete[j]).collect();
        } else if n_cont >= 2 && d_y > DENSE_COMPRESS_THRESHOLD && n_train >= 64 {
            let sparse_active =
                screen_dense_sparse_active_cols(train_y, n_train, d_y, &stats, train_u, d_theta);
            if sparse_active.is_empty() {
                let prim_dim = enc.dense_raw_dim();
                let mut prim_feats = vec![0.0; n_train * prim_dim];
                for i in 0..n_train {
                    enc.extract_dense_raw(
                        &train_y[i * d_y..(i + 1) * d_y],
                        &mut prim_feats[i * prim_dim..(i + 1) * prim_dim],
                    );
                }
                let (t1, q1) = build_moment_targets(train_u, n_train, d_theta, false, false);
                let stage1 = fit_cv_ridge_filtered(
                    &prim_feats,
                    n_train,
                    prim_dim,
                    &t1,
                    q1,
                    d_theta,
                    0.01,
                    0.02,
                );
                let mut coord_imp = vec![0.0; d_y];
                let mut nl_off = d_y;
                for j in 0..d_y {
                    coord_imp[j] += stage1.importance[j];
                    if !enc.col_is_discrete[j] {
                        coord_imp[j] += stage1.importance[nl_off] + stage1.importance[nl_off + 1];
                        nl_off += 2;
                    }
                }
                let mut cont_cols: Vec<usize> =
                    (0..d_y).filter(|&j| !enc.col_is_discrete[j]).collect();
                cont_cols.sort_by(|&a, &b| coord_imp[b].total_cmp(&coord_imp[a]));
                cont_cols.truncate(10);
                cont_cols.sort_unstable();
                enc.dense_interaction_cols = cont_cols;
            } else {
                enc.dense_active_cols = sparse_active;
                let mut cont_active: Vec<usize> = enc
                    .dense_active_cols
                    .iter()
                    .copied()
                    .filter(|&j| !enc.col_is_discrete[j])
                    .collect();
                cont_active.truncate(10);
                enc.dense_interaction_cols = cont_active;
            }
        } else if n_cont >= 2 && d_y > 12 && n_train >= 64 {
            let prim_dim = enc.dense_raw_dim();
            let mut prim_feats = vec![0.0; n_train * prim_dim];
            for i in 0..n_train {
                enc.extract_dense_raw(
                    &train_y[i * d_y..(i + 1) * d_y],
                    &mut prim_feats[i * prim_dim..(i + 1) * prim_dim],
                );
            }
            let (t1, q1) = build_moment_targets(train_u, n_train, d_theta, false, false);
            let stage1 =
                fit_cv_ridge_filtered(&prim_feats, n_train, prim_dim, &t1, q1, d_theta, 0.01, 0.02);
            let mut coord_imp = vec![0.0; d_y];
            let mut nl_off = d_y;
            for j in 0..d_y {
                coord_imp[j] += stage1.importance[j];
                if !enc.col_is_discrete[j] {
                    coord_imp[j] += stage1.importance[nl_off] + stage1.importance[nl_off + 1];
                    nl_off += 2;
                }
            }
            let mut cont_cols: Vec<usize> = (0..d_y).filter(|&j| !enc.col_is_discrete[j]).collect();
            cont_cols.sort_by(|&a, &b| coord_imp[b].total_cmp(&coord_imp[a]));
            cont_cols.truncate(10);
            cont_cols.sort_unstable();
            enc.dense_interaction_cols = cont_cols;
        }

        let raw_dim = enc.dense_raw_dim();
        let mut raw_feats = vec![0.0; n_train * raw_dim];
        for i in 0..n_train {
            enc.extract_dense_raw(
                &train_y[i * d_y..(i + 1) * d_y],
                &mut raw_feats[i * raw_dim..(i + 1) * raw_dim],
            );
        }

        let mut ridge_r2 = Vec::new();
        let oof_preds = if !enc.dense_active_cols.is_empty() {
            // Sparse active regime (`1 <= |S| <= 16` out of `d_y > 16`): retain all `|S|` active
            // coordinates directly plus top nonlinear/interaction features & clean CV ridge.
            let n_act = enc.dense_active_cols.len();
            let (targets, t_dim) =
                build_moment_targets(train_u, n_train, d_theta, d_theta <= 8, false);
            let fit = fit_cv_ridge_filtered(
                &raw_feats, n_train, raw_dim, &targets, t_dim, d_theta, 0.008, 0.02,
            );
            let mut kept: Vec<usize> = (0..n_act).collect();
            enc.direct_linear_prefix = n_act;
            if raw_dim > n_act {
                let mut extra: Vec<usize> = (n_act..raw_dim).collect();
                extra.sort_by(|&a, &b| fit.importance[b].total_cmp(&fit.importance[a]));
                extra.truncate(10);
                extra.sort_unstable();
                kept.extend(extra);
            }
            enc.ridge = Some(fit.projector);
            enc.kept_raw_indices = kept;
            ridge_r2 = fit.kept_col_r2;
            Some(fit.oof_preds)
        } else if d_y > DENSE_COMPRESS_THRESHOLD {
            let (targets, t_dim) =
                build_moment_targets(train_u, n_train, d_theta, d_theta <= 10, all_discrete);
            let fit = fit_cv_ridge_filtered(
                &raw_feats, n_train, raw_dim, &targets, t_dim, d_theta, 0.005, 0.02,
            );
            let kept = if all_discrete {
                // On high-D binary/discrete trials (e.g. Bernoulli GLM), individual single-trial
                // bits are discontinuous noise while X^T y linear projections are smooth sufficient
                // statistics. Omit raw noisy bits!
                Vec::new()
            } else {
                let mut order: Vec<usize> = (0..raw_dim).collect();
                order.sort_by(|&a, &b| fit.importance[b].total_cmp(&fit.importance[a]));
                let n_keep = raw_dim.min(12);
                let mut k = order[..n_keep].to_vec();
                k.sort_unstable();
                k
            };
            enc.ridge = Some(fit.projector);
            enc.kept_raw_indices = kept;
            ridge_r2 = fit.kept_col_r2;
            Some(fit.oof_preds)
        } else if (d_y >= 2 && n_train >= 64) || raw_dim > 24 {
            let (targets, t_dim) =
                build_moment_targets(train_u, n_train, d_theta, d_theta <= 8, all_discrete);
            let fit = fit_cv_ridge_filtered(
                &raw_feats, n_train, raw_dim, &targets, t_dim, d_theta, 0.008, 0.02,
            );
            // Always retain all `d_y` exact linear coordinates `0..d_y`, plus up to 10 top
            // nonlinear/interaction coordinates so `summary_dim` stays crisp without losing exact inputs.
            let mut kept: Vec<usize> = (0..d_y).collect();
            enc.direct_linear_prefix = d_y;
            if raw_dim > d_y {
                let mut extra: Vec<usize> = (d_y..raw_dim).collect();
                extra.sort_by(|&a, &b| fit.importance[b].total_cmp(&fit.importance[a]));
                let max_extra = if d_y <= 4 { 12 } else { 10 };
                extra.truncate(max_extra);
                extra.sort_unstable();
                kept.extend(extra);
            }
            enc.ridge = Some(fit.projector);
            enc.kept_raw_indices = kept;
            ridge_r2 = fit.kept_col_r2;
            Some(fit.oof_preds)
        } else {
            enc.direct_linear_prefix = d_y;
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
        enc.fit_output_standardizer_weighted(&s_all, n_train, s_dim, n_keep, &ridge_r2);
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

    /// Fit a separate train-only pairwise-interaction candidate [`PrismEncoder`] for all-discrete
    /// dense observations.
    ///
    /// Unlike [`Self::fit_dense_with_train_summaries`], which leaves all-discrete high-dimensional
    /// linear ridge compression untouched, this candidate screens centered pairwise products
    /// `z_a * z_b` directly against standardized posterior-moment targets of `train_u` (so pure
    /// XOR / interaction-only signals with zero marginal covariance are detected), retains at most
    /// `k <= 8` non-collinear screened interaction pairs, and fits CV ridge over `[z, screened_pairs]`.
    ///
    /// Returns `Ok(None)` when the training data is not all-discrete, has fewer than 2 coordinates
    /// or 16 rows, or no pairwise product clears the train-only multiple-testing screening threshold.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions are invalid or mismatch.
    #[allow(clippy::too_many_lines)]
    pub fn fit_dense_discrete_interaction_with_train_summaries(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_u: &[f64],
        d_theta: usize,
    ) -> Result<Option<(Self, Vec<f64>)>, SbiError> {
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

        let stats = compute_column_stats(train_y, n_train, d_y);
        let all_discrete = stats.is_discrete.iter().all(|&d| d);
        if !all_discrete || d_y < 2 || n_train < 16 {
            return Ok(None);
        }

        let selected_pairs = screen_discrete_pairwise_interactions(
            train_y,
            n_train,
            d_y,
            &stats,
            train_u,
            d_theta,
            MAX_DISCRETE_INTERACTION_PAIRS,
        );
        if selected_pairs.is_empty() {
            return Ok(None);
        }

        let n_pairs = selected_pairs.len();
        let mut enc = Self {
            schema,
            elem_med: stats.med,
            elem_scale: stats.rob_scale,
            elem_mean: stats.mean,
            elem_std: stats.std,
            col_is_discrete: stats.is_discrete,
            dense_interaction_cols: Vec::new(),
            dense_active_cols: Vec::new(),
            dense_explicit_pairs: selected_pairs,
            dense_v2: true,
            set_v2: false,
            set_discrete_keys: Vec::new(),
            seq_v2: false,
            seq_grid_len: 0,
            direct_linear_prefix: 0,
            set_rf: None,
            ridge: None,
            kept_raw_indices: Vec::new(),
            out_mean: Vec::new(),
            out_sd: Vec::new(),
        };

        let raw_dim = enc.dense_raw_dim();
        debug_assert_eq!(raw_dim, d_y + n_pairs);
        let mut raw_feats = vec![0.0; n_train * raw_dim];
        for i in 0..n_train {
            enc.extract_dense_raw(
                &train_y[i * d_y..(i + 1) * d_y],
                &mut raw_feats[i * raw_dim..(i + 1) * raw_dim],
            );
        }

        let (targets, t_dim) = build_moment_targets(train_u, n_train, d_theta, d_theta <= 10, true);
        let fit = fit_cv_ridge_filtered(
            &raw_feats, n_train, raw_dim, &targets, t_dim, d_theta, 0.005, 0.02,
        );
        let kept: Vec<usize> = if d_y > DENSE_COMPRESS_THRESHOLD {
            // Retain strictly the k <= 8 screened pairwise interaction features alongside the CV
            // ridge projections, avoiding raw-bit dimensional blow-up.
            (d_y..d_y + n_pairs).collect()
        } else {
            enc.direct_linear_prefix = d_y;
            (0..d_y + n_pairs).collect()
        };
        enc.ridge = Some(fit.projector);
        enc.kept_raw_indices = kept;

        let s_dim = enc.raw_output_dim();
        let mut s_all = vec![0.0; n_train * s_dim];
        let n_keep = enc.kept_raw_indices.len();
        let ridge_dim = enc.ridge.as_ref().map_or(0, |r| r.out_dim);
        for i in 0..n_train {
            let raw_row = &raw_feats[i * raw_dim..(i + 1) * raw_dim];
            let s_row = &mut s_all[i * s_dim..(i + 1) * s_dim];
            for (k, &idx) in enc.kept_raw_indices.iter().enumerate() {
                s_row[k] = raw_row[idx];
            }
            s_row[n_keep..n_keep + ridge_dim]
                .copy_from_slice(&fit.oof_preds[i * ridge_dim..(i + 1) * ridge_dim]);
        }
        enc.fit_output_standardizer_weighted(&s_all, n_train, s_dim, n_keep, &fit.kept_col_r2);
        for i in 0..n_train {
            enc.standardize_output(&mut s_all[i * s_dim..(i + 1) * s_dim]);
        }
        Ok(Some((enc, s_all)))
    }

    /// Fit a separate train-only pairwise-interaction candidate [`PrismEncoder`] for all-discrete
    /// dense observations.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions are invalid or mismatch.
    pub fn fit_dense_discrete_interaction(
        train_y: &[f64],
        n_train: usize,
        d_y: usize,
        train_u: &[f64],
        d_theta: usize,
    ) -> Result<Option<Self>, SbiError> {
        Self::fit_dense_discrete_interaction_with_train_summaries(
            train_y, n_train, d_y, train_u, d_theta,
        )
        .map(|opt| opt.map(|(enc, _)| enc))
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
        Self::fit_ragged_with_train_summaries_budget(
            schema, items_flat, offsets, train_u, d_theta, seed, 20,
        )
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn fit_ragged_with_train_summaries_budget(
        schema: ObservationSchema,
        items_flat: &[f64],
        offsets: &[usize],
        train_u: &[f64],
        d_theta: usize,
        seed: u64,
        max_extra: usize,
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
        let stats =
            compute_column_stats(&items_flat[..total_items * elem_dim], total_items, elem_dim);

        let set_rf = match schema {
            ObservationSchema::ExchangeableSet { item_dim } => {
                let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x5052_534D, 1);
                Some(SetFeatureBank::new(item_dim, SET_RF_DIM, &mut rng))
            }
            ObservationSchema::NestedSet { .. }
            | ObservationSchema::Sequence1D { .. }
            | ObservationSchema::DenseVector { .. } => None,
        };
        let set_discrete_keys = match schema {
            ObservationSchema::ExchangeableSet { item_dim } => discover_set_discrete_keys(
                &items_flat[..total_items * elem_dim],
                total_items,
                item_dim,
            ),
            ObservationSchema::NestedSet { .. }
            | ObservationSchema::Sequence1D { .. }
            | ObservationSchema::DenseVector { .. } => Vec::new(),
        };

        let seq_grid_len = match schema {
            ObservationSchema::Sequence1D { channels } => {
                let max_len = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1);
                let target = if channels <= 2 {
                    20
                } else if channels <= 4 {
                    12
                } else {
                    8
                };
                target.min(max_len).max(2)
            }
            ObservationSchema::ExchangeableSet { .. }
            | ObservationSchema::NestedSet { .. }
            | ObservationSchema::DenseVector { .. } => 0,
        };

        let mut enc = Self {
            schema,
            elem_med: stats.med,
            elem_scale: stats.rob_scale,
            elem_mean: stats.mean,
            elem_std: stats.std,
            col_is_discrete: stats.is_discrete,
            dense_interaction_cols: Vec::new(),
            dense_active_cols: Vec::new(),
            dense_explicit_pairs: Vec::new(),
            dense_v2: false,
            set_v2: matches!(schema, ObservationSchema::ExchangeableSet { .. }),
            set_discrete_keys,
            seq_v2: matches!(schema, ObservationSchema::Sequence1D { .. }),
            seq_grid_len,
            direct_linear_prefix: 0,
            set_rf,
            ridge: None,
            kept_raw_indices: Vec::new(),
            out_mean: Vec::new(),
            out_sd: Vec::new(),
        };

        let (raw_dim, moment_len) = enc.ragged_feature_layout();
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

        let pinned = enc.pinned_ragged_raw_indices();
        let mut ridge_r2 = Vec::new();
        let oof_preds = if n_train >= 16 {
            let (targets, t_dim) =
                build_moment_targets(train_u, n_train, d_theta, d_theta <= 8, false);
            let fit = fit_cv_ridge_filtered(
                &raw_feats, n_train, raw_dim, &targets, t_dim, d_theta, 0.008, 0.02,
            );
            // Always reserve pinned structural invariants (e.g. exact set extrema & count features),
            // then fill the extra budget with top importance-ranked features. For `ExchangeableSet`,
            // restrict direct raw retention strictly to structured moments (`0..moment_len`) so noisy
            // random-feature bank projections feed CV ridge without crowding out choice-gated quantiles.
            let candidate_end = match schema {
                ObservationSchema::ExchangeableSet { .. } if moment_len > 0 => moment_len,
                _ => raw_dim,
            };
            let mut order: Vec<usize> = (0..candidate_end)
                .filter(|idx| pinned.binary_search(idx).is_err())
                .collect();
            order.sort_by(|&a, &b| fit.importance[b].total_cmp(&fit.importance[a]));
            let eff_extra = order.len().min(max_extra);
            let mut kept = pinned;
            kept.extend_from_slice(&order[..eff_extra]);
            kept.sort_unstable();
            enc.ridge = Some(fit.projector);
            enc.kept_raw_indices = kept;
            ridge_r2 = fit.kept_col_r2;
            Some(fit.oof_preds)
        } else {
            let target_total = pinned.len() + max_extra;
            let mut kept = pinned.clone();
            for idx in 0..raw_dim {
                if kept.len() >= target_total {
                    break;
                }
                if pinned.binary_search(&idx).is_err() {
                    kept.push(idx);
                }
            }
            kept.sort_unstable();
            enc.kept_raw_indices = kept;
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
        enc.fit_output_standardizer_weighted(&s_all, n_train, s_dim, n_keep, &ridge_r2);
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

    /// Number of leading coordinates in `s(Y)` that correspond directly to standardized linear
    /// observation coordinates (`> 0` for low-to-moderate `DenseVector`).
    #[must_use]
    pub const fn direct_linear_prefix_dim(&self) -> usize {
        self.direct_linear_prefix
    }

    /// Whether every observation coordinate detected on the train split has discrete support.
    #[must_use]
    pub fn is_all_discrete(&self) -> bool {
        !self.col_is_discrete.is_empty() && self.col_is_discrete.iter().all(|&d| d)
    }

    /// Whether this encoder is in the high-dimensional all-discrete dense compression regime
    /// (`DenseVector { dim }` with `dim > 16` and every coordinate discrete).
    #[must_use]
    pub fn is_all_discrete_compressed(&self) -> bool {
        matches!(
            self.schema,
            ObservationSchema::DenseVector { dim } if dim > DENSE_COMPRESS_THRESHOLD
        ) && self.is_all_discrete()
    }

    /// Explicit screened pairwise interaction coordinate pairs `(a, b)` retained by this encoder.
    #[must_use]
    pub fn dense_explicit_pairs(&self) -> &[(usize, usize)] {
        &self.dense_explicit_pairs
    }

    /// Sparse active coordinate subset selected by train-only robust marginal SIS (`d_y > 16`).
    #[must_use]
    pub fn dense_active_cols(&self) -> &[usize] {
        &self.dense_active_cols
    }

    /// Indices of raw features retained directly alongside any CV-ridge projections.
    #[must_use]
    pub fn kept_raw_indices(&self) -> &[usize] {
        &self.kept_raw_indices
    }

    fn raw_output_dim(&self) -> usize {
        self.kept_raw_indices.len() + self.ridge.as_ref().map_or(0, |r| r.out_dim)
    }

    fn fit_output_standardizer_weighted(
        &mut self,
        s_all: &[f64],
        n: usize,
        s_dim: usize,
        n_keep: usize,
        ridge_r2: &[f64],
    ) {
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
        let mut sd = Vec::with_capacity(s_dim);
        for j in 0..s_dim {
            let raw_sd = (var[j] / denom).sqrt().max(1e-6);
            let snr_weight = if j >= n_keep && (j - n_keep) < ridge_r2.len() {
                ridge_r2[j - n_keep].clamp(0.10, 1.0).sqrt()
            } else {
                1.0
            };
            sd.push(raw_sd / snr_weight);
        }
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

    fn dense_raw_dim(&self) -> usize {
        let ObservationSchema::DenseVector { dim } = self.schema else {
            return 0;
        };
        if !self.dense_v2 {
            return 3 * dim;
        }
        let m_int = self.dense_interaction_cols.len();
        let n_pairs = m_int * (m_int.saturating_sub(1)) / 2 + self.dense_explicit_pairs.len();
        if !self.dense_active_cols.is_empty() {
            let n_act = self.dense_active_cols.len();
            let n_cont_act = self
                .dense_active_cols
                .iter()
                .filter(|&&j| !self.col_is_discrete.get(j).copied().unwrap_or(false))
                .count();
            return n_act + 2 * n_cont_act + n_pairs;
        }
        let n_cont = self.col_is_discrete.iter().filter(|&&d| !d).count();
        dim + 2 * n_cont + n_pairs
    }

    fn extract_dense_raw(&self, y: &[f64], out: &mut [f64]) {
        let dim = y.len();
        if !self.dense_v2 {
            for j in 0..dim {
                let z = smooth_tail_damp((y[j] - self.elem_med[j]) / self.elem_scale[j]);
                out[j] = z;
                out[dim + j] = signed_log1p(z);
                out[2 * dim + j] = (z * z).ln_1p();
            }
            return;
        }
        if !self.dense_active_cols.is_empty() {
            let n_act = self.dense_active_cols.len();
            for (k, &j) in self.dense_active_cols.iter().enumerate() {
                let mean_j = self
                    .elem_mean
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| self.elem_med[j]);
                let std_j = self
                    .elem_std
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| self.elem_scale[j]);
                // Fall back to robust median/IQR standardization on heavy-tailed coordinates
                out[k] = if std_j > 2.5 * self.elem_scale[j] {
                    smooth_tail_damp((y[j] - self.elem_med[j]) / self.elem_scale[j])
                } else {
                    smooth_linear_damp((y[j] - mean_j) / std_j)
                };
            }
            let mut pos = n_act;
            for &j in &self.dense_active_cols {
                if !self.col_is_discrete.get(j).copied().unwrap_or(false) {
                    let zr = smooth_tail_damp((y[j] - self.elem_med[j]) / self.elem_scale[j]);
                    out[pos] = signed_log1p(zr);
                    out[pos + 1] = (zr * zr).ln_1p();
                    pos += 2;
                }
            }
            let m_int = self.dense_interaction_cols.len();
            for ia in 0..m_int {
                let ca = self.dense_interaction_cols[ia];
                let ka = self
                    .dense_active_cols
                    .binary_search(&ca)
                    .expect("dense_interaction_cols must be subset of dense_active_cols");
                let za = out[ka];
                for ib in (ia + 1)..m_int {
                    let cb = self.dense_interaction_cols[ib];
                    let kb = self
                        .dense_active_cols
                        .binary_search(&cb)
                        .expect("dense_interaction_cols must be subset of dense_active_cols");
                    let zb = out[kb];
                    out[pos] = smooth_linear_damp(za * zb);
                    pos += 1;
                }
            }
            debug_assert_eq!(pos, out.len());
            return;
        }
        for j in 0..dim {
            let mean_j = self
                .elem_mean
                .get(j)
                .copied()
                .unwrap_or_else(|| self.elem_med[j]);
            let std_j = self
                .elem_std
                .get(j)
                .copied()
                .unwrap_or_else(|| self.elem_scale[j]);
            out[j] = smooth_linear_damp((y[j] - mean_j) / std_j);
        }
        let mut pos = dim;
        for j in 0..dim {
            if !self.col_is_discrete.get(j).copied().unwrap_or(false) {
                let zr = smooth_tail_damp((y[j] - self.elem_med[j]) / self.elem_scale[j]);
                out[pos] = signed_log1p(zr);
                out[pos + 1] = (zr * zr).ln_1p();
                pos += 2;
            }
        }
        let m_int = self.dense_interaction_cols.len();
        for ia in 0..m_int {
            let za = out[self.dense_interaction_cols[ia]];
            for ib in (ia + 1)..m_int {
                let zb = out[self.dense_interaction_cols[ib]];
                out[pos] = smooth_linear_damp(za * zb);
                pos += 1;
            }
        }
        for &(a, b) in &self.dense_explicit_pairs {
            debug_assert!(a < dim && b < dim);
            let za = out[a];
            let zb = out[b];
            out[pos] = smooth_linear_damp(za * zb);
            pos += 1;
        }
        debug_assert_eq!(pos, out.len());
    }

    /// Return sorted raw-feature indices that must always be retained for ragged schemas
    /// (exact global extrema `min_v`, `max_v`, and sample-size features `[ln(N), 1/sqrt(N)]`).
    fn pinned_ragged_raw_indices(&self) -> Vec<usize> {
        match self.schema {
            ObservationSchema::ExchangeableSet { item_dim } if self.set_v2 => {
                let cov_len = if item_dim <= 8 {
                    item_dim * (item_dim + 1) / 2
                } else {
                    0
                };
                let ext_start = 4 * item_dim + 2 * cov_len;
                let count_start = 13 * item_dim + 2 * cov_len;
                let mut pinned = Vec::with_capacity(2 * item_dim + 2);
                pinned.extend(ext_start..ext_start + 2 * item_dim);
                pinned.push(count_start);
                pinned.push(count_start + 1);
                pinned
            }
            ObservationSchema::NestedSet { item_dim } => {
                let val_dim = item_dim.saturating_sub(1);
                let mut pinned = Vec::with_capacity(10 + val_dim.min(4) * 11);
                // Always pin the 10 count & group-imbalance sufficient statistics.
                pinned.extend(0..10);
                if val_dim <= 4 {
                    for c in 0..val_dim {
                        let base = 10 + c * 30;
                        for &off in &[0_usize, 1, 3, 4, 6, 7, 9, 11, 12, 13, 14] {
                            pinned.push(base + off);
                        }
                    }
                }
                pinned
            }
            _ => Vec::new(),
        }
    }

    fn set_discrete_keys_feature_len(&self, item_dim: usize) -> usize {
        if self.set_discrete_keys.is_empty() || item_dim < 2 {
            return 0;
        }
        let other_dim = item_dim - 1;
        let pair_dim = if other_dim <= 6 {
            other_dim * (other_dim - 1) / 2
        } else {
            0
        };
        let per_level = 1 + 3 * other_dim + pair_dim;
        self.set_discrete_keys
            .iter()
            .map(|(_, levels)| levels.len() * per_level)
            .sum()
    }

    /// Return `(total_raw_dim, exact_moment_prefix_len)` for ragged schemas.
    fn ragged_feature_layout(&self) -> (usize, usize) {
        match self.schema {
            ObservationSchema::DenseVector { .. } => {
                let d = self.dense_raw_dim();
                (d, d)
            }
            ObservationSchema::ExchangeableSet { item_dim } => {
                let cov_len = if item_dim <= 8 {
                    item_dim * (item_dim + 1) / 2
                } else {
                    0
                };
                if !self.set_v2 {
                    let moment_len = 10 * item_dim + cov_len + 2;
                    let rf_len = self.set_rf.as_ref().map_or(0, |rf| 3 * rf.out_dim);
                    return (moment_len + rf_len, moment_len);
                }
                // v2: lin_mean(d) + lin_cov(cov) + rob_mean(d) + rob_std(d) + rob_log_var(d) + rob_cov(cov)
                //     + exact_min(d) + exact_max(d) + 7 quantiles(7d) + count(2) = 13*d + 2*cov + 2
                let global_len = 13 * item_dim + 2 * cov_len + 2;
                let n_gates = if (2..=8).contains(&item_dim) {
                    item_dim.min(4)
                } else {
                    0
                };
                // Per gate: frac_pos(1) + pos_stats(6*d) + neg_stats(6*d) + softplus_gated_mean(d) = 1 + 13*d
                let gated_len = n_gates * (1 + 13 * item_dim);
                let discrete_len = self.set_discrete_keys_feature_len(item_dim);
                let rf_len = self.set_rf.as_ref().map_or(0, |rf| 3 * rf.out_dim);
                // Keep direct raw-feature retention bounded to `global_len + gated_len` while
                // feeding per-level discrete-key statistics directly into CV ridge projection.
                let moment_len = global_len + gated_len;
                (moment_len + discrete_len + rf_len, moment_len)
            }
            ObservationSchema::NestedSet { item_dim } => {
                let val_dim = item_dim.saturating_sub(1);
                let cross_len = if (2..=8).contains(&val_dim) {
                    val_dim * (val_dim - 1)
                } else {
                    0
                };
                let total = 10 + 30 * val_dim + cross_len;
                (total, total)
            }
            ObservationSchema::Sequence1D { channels } => {
                if !self.seq_v2 {
                    let cross_len = if (2..=6).contains(&channels) {
                        channels * (channels - 1) / 2
                    } else {
                        0
                    };
                    let total = 15 * channels + cross_len + 2;
                    return (total, total.min(32));
                }
                // v2 per channel: 12 global/diff/rates + 4 dyadic autocov + 4 quartiles + 3*8 DFT + seq_grid_len
                let per_ch = 20 + 3 * SEQ_DFT_FREQS.len() + self.seq_grid_len;
                // Directed lagged cross-cov for pairs: lag 0 (1) + lags [1, 2, 4] forward & backward (6) = 7
                let cross_len = if (2..=6).contains(&channels) {
                    7 * (channels * (channels - 1) / 2)
                } else {
                    0
                };
                let total = per_ch * channels + cross_len + 2;
                (total, total.min(24))
            }
        }
    }

    fn extract_ragged_raw(&self, items: &[f64], n_items: usize, out: &mut [f64]) {
        match self.schema {
            ObservationSchema::ExchangeableSet { item_dim } => {
                if self.set_v2 {
                    self.extract_set_raw_v2(items, n_items, item_dim, out);
                } else {
                    self.extract_set_raw_v1(items, n_items, item_dim, out);
                }
            }
            ObservationSchema::NestedSet { item_dim } => {
                self.extract_nested_set_raw(items, n_items, item_dim, out);
            }
            ObservationSchema::Sequence1D { channels } => {
                if self.seq_v2 {
                    self.extract_sequence_raw_v2(items, n_items, channels, out);
                } else {
                    self.extract_sequence_raw_v1(items, n_items, channels, out);
                }
            }
            ObservationSchema::DenseVector { .. } => {}
        }
    }

    #[allow(clippy::too_many_lines)]
    fn extract_set_raw_v2(&self, items: &[f64], n_items: usize, item_dim: usize, out: &mut [f64]) {
        let n_f = n_items as f64;
        let inv_n = 1.0 / n_f;
        let mut z_rob = vec![0.0; n_items * item_dim];
        let mut z_lin = vec![0.0; n_items * item_dim];
        let mut rob_mean = vec![0.0; item_dim];
        let mut lin_mean = vec![0.0; item_dim];
        let mut min_v = vec![f64::INFINITY; item_dim];
        let mut max_v = vec![f64::NEG_INFINITY; item_dim];

        for i in 0..n_items {
            let src = &items[i * item_dim..(i + 1) * item_dim];
            let dst_r = &mut z_rob[i * item_dim..(i + 1) * item_dim];
            let dst_l = &mut z_lin[i * item_dim..(i + 1) * item_dim];
            for j in 0..item_dim {
                let zr = smooth_tail_damp((src[j] - self.elem_med[j]) / self.elem_scale[j]);
                let mean_j = self
                    .elem_mean
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| self.elem_med[j]);
                let std_j = self
                    .elem_std
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| self.elem_scale[j]);
                let zl = smooth_linear_damp((src[j] - mean_j) / std_j);
                dst_r[j] = zr;
                dst_l[j] = zl;
                rob_mean[j] += zr;
                lin_mean[j] += zl;
                if zl < min_v[j] {
                    min_v[j] = zl;
                }
                if zl > max_v[j] {
                    max_v[j] = zl;
                }
            }
        }
        for j in 0..item_dim {
            rob_mean[j] *= inv_n;
            lin_mean[j] *= inv_n;
        }

        let cov_len = if item_dim <= 8 {
            item_dim * (item_dim + 1) / 2
        } else {
            0
        };
        let mut rob_var = vec![0.0; item_dim];
        let mut rob_cov = vec![0.0; cov_len];
        let mut lin_cov = vec![0.0; cov_len];
        for i in 0..n_items {
            let zr = &z_rob[i * item_dim..(i + 1) * item_dim];
            let zl = &z_lin[i * item_dim..(i + 1) * item_dim];
            for a in 0..item_dim {
                let dra = zr[a] - rob_mean[a];
                rob_var[a] += dra * dra;
            }
            if cov_len > 0 {
                let mut idx = 0;
                for a in 0..item_dim {
                    let dra = zr[a] - rob_mean[a];
                    let dla = zl[a] - lin_mean[a];
                    for b in a..item_dim {
                        rob_cov[idx] += dra * (zr[b] - rob_mean[b]);
                        lin_cov[idx] += dla * (zl[b] - lin_mean[b]);
                        idx += 1;
                    }
                }
            }
        }

        let mut pos = 0;
        out[pos..pos + item_dim].copy_from_slice(&lin_mean);
        pos += item_dim;
        for c in &lin_cov {
            out[pos] = (*c) * inv_n;
            pos += 1;
        }
        out[pos..pos + item_dim].copy_from_slice(&rob_mean);
        pos += item_dim;
        for j in 0..item_dim {
            out[pos] = (rob_var[j] * inv_n).sqrt();
            pos += 1;
        }
        for j in 0..item_dim {
            out[pos] = (rob_var[j] * inv_n + 1e-6).ln();
            pos += 1;
        }
        for c in &rob_cov {
            out[pos] = (*c) * inv_n;
            pos += 1;
        }
        // Always emit exact sample extrema `(min_v, max_v)` at all sample sizes `N`!
        out[pos..pos + item_dim].copy_from_slice(&min_v);
        pos += item_dim;
        out[pos..pos + item_dim].copy_from_slice(&max_v);
        pos += item_dim;

        let mut col = Vec::with_capacity(n_items);
        let mut global_q50 = vec![0.0; item_dim];
        for j in 0..item_dim {
            col.clear();
            for i in 0..n_items {
                col.push(z_lin[i * item_dim + j]);
            }
            col.sort_by(f64::total_cmp);
            for (k, &p) in [0.03, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97]
                .iter()
                .enumerate()
            {
                let qv = stats::quantile_sorted(&col, p);
                if k == 3 {
                    global_q50[j] = qv;
                }
                out[pos + j * 7 + k] = qv;
            }
        }
        pos += 7 * item_dim;
        out[pos] = n_f.ln();
        out[pos + 1] = 1.0 / n_f.sqrt();
        pos += 2;

        // Permutation-invariant subpopulation-gated conditional moments & order statistics:
        // Splits items by `z_lin[:, g] > 0` vs `<= 0` (capturing choice-conditioned RT distributions,
        // censoring indicators, and signed stimulus regimes) plus smooth positive `softplus` gates.
        let n_gates = if (2..=8).contains(&item_dim) {
            item_dim.min(4)
        } else {
            0
        };
        if n_gates > 0 {
            let mut pos_vals = Vec::with_capacity(n_items);
            let mut neg_vals = Vec::with_capacity(n_items);
            for g in 0..n_gates {
                let mut n_pos = 0_usize;
                let mut gate_sum = 0.0;
                let mut soft_mean = vec![0.0; item_dim];
                for i in 0..n_items {
                    let zg = z_lin[i * item_dim + g];
                    if zg > 0.0 {
                        n_pos += 1;
                    }
                    let gw = softplus(1.5 * zg);
                    gate_sum += gw;
                    let row = &z_lin[i * item_dim..(i + 1) * item_dim];
                    for j in 0..item_dim {
                        soft_mean[j] += gw * row[j];
                    }
                }
                out[pos] = (n_pos as f64) * inv_n;
                pos += 1;

                // Emit `[mean, std, min, q10, q50, q90]` for positive and non-positive subpopulations.
                for j in 0..item_dim {
                    pos_vals.clear();
                    neg_vals.clear();
                    for i in 0..n_items {
                        let v = z_lin[i * item_dim + j];
                        if z_lin[i * item_dim + g] > 0.0 {
                            pos_vals.push(v);
                        } else {
                            neg_vals.push(v);
                        }
                    }
                    for subset in [&mut pos_vals, &mut neg_vals] {
                        if subset.is_empty() {
                            out[pos] = lin_mean[j];
                            out[pos + 1] = 0.0;
                            out[pos + 2] = min_v[j];
                            out[pos + 3] = global_q50[j];
                            out[pos + 4] = global_q50[j];
                            out[pos + 5] = global_q50[j];
                        } else {
                            subset.sort_by(f64::total_cmp);
                            let sn = subset.len() as f64;
                            let sm = subset.iter().sum::<f64>() / sn;
                            let sv = subset.iter().map(|&x| (x - sm) * (x - sm)).sum::<f64>() / sn;
                            out[pos] = sm;
                            out[pos + 1] = sv.sqrt();
                            out[pos + 2] = subset[0];
                            out[pos + 3] = stats::quantile_sorted(subset, 0.10);
                            out[pos + 4] = stats::quantile_sorted(subset, 0.50);
                            out[pos + 5] = stats::quantile_sorted(subset, 0.90);
                        }
                        pos += 6;
                    }
                }
                let inv_gate = 1.0 / gate_sum.max(1e-12);
                for j in 0..item_dim {
                    out[pos + j] = soft_mean[j] * inv_gate;
                }
                pos += item_dim;
            }
        }

        // Train-discovered discrete-key per-level conditional statistics (`[frac, mean, sd, min, pair_cov]`).
        // Strictly permutation-invariant over item order with graceful zero-fill on empty/unseen levels.
        if !self.set_discrete_keys.is_empty() && item_dim >= 2 {
            let other_dim = item_dim - 1;
            let pair_dim = if other_dim <= 6 {
                other_dim * (other_dim - 1) / 2
            } else {
                0
            };
            let per_level = 1 + 3 * other_dim + pair_dim;
            let mut other_cols = Vec::with_capacity(other_dim);
            for (key_col, levels) in &self.set_discrete_keys {
                let k_n = levels.len();
                let mut min_gap = f64::INFINITY;
                for w in levels.windows(2) {
                    let g = (w[1] - w[0]).abs();
                    if g > 1e-9 && g < min_gap {
                        min_gap = g;
                    }
                }
                let tol = if min_gap.is_finite() {
                    (0.25 * min_gap).max(1e-4)
                } else {
                    1e-3
                };

                other_cols.clear();
                for c in 0..item_dim {
                    if c != *key_col {
                        other_cols.push(c);
                    }
                }

                let mut counts = vec![0_usize; k_n];
                let mut sums = vec![0.0_f64; k_n * other_dim];
                let mut sum_sqs = vec![0.0_f64; k_n * other_dim];
                let mut mins = vec![f64::INFINITY; k_n * other_dim];
                let mut pair_sums = vec![0.0_f64; k_n * pair_dim];

                for i in 0..n_items {
                    let kv = items[i * item_dim + *key_col];
                    if !kv.is_finite() {
                        continue;
                    }
                    let mut best_k = usize::MAX;
                    let mut best_d = tol;
                    for (k, &lv) in levels.iter().enumerate() {
                        let d = (kv - lv).abs();
                        if d <= best_d {
                            best_d = d;
                            best_k = k;
                        }
                    }
                    if best_k == usize::MAX {
                        continue;
                    }
                    counts[best_k] += 1;
                    let zl = &z_lin[i * item_dim..(i + 1) * item_dim];
                    let off_o = best_k * other_dim;
                    for (oi, &c) in other_cols.iter().enumerate() {
                        let v = zl[c];
                        sums[off_o + oi] += v;
                        sum_sqs[off_o + oi] += v * v;
                        if v < mins[off_o + oi] {
                            mins[off_o + oi] = v;
                        }
                    }
                    if pair_dim > 0 {
                        let off_p = best_k * pair_dim;
                        let mut pi = 0;
                        for a in 0..other_dim {
                            let va = zl[other_cols[a]];
                            for b in (a + 1)..other_dim {
                                pair_sums[off_p + pi] += va * zl[other_cols[b]];
                                pi += 1;
                            }
                        }
                    }
                }

                for k in 0..k_n {
                    let cnt = counts[k];
                    out[pos] = (cnt as f64) * inv_n;
                    if cnt == 0 {
                        for j in 1..per_level {
                            out[pos + j] = 0.0;
                        }
                    } else {
                        let inv_c = 1.0 / (cnt as f64);
                        let off_o = k * other_dim;
                        let mut cur = pos + 1;
                        for oi in 0..other_dim {
                            let m = sums[off_o + oi] * inv_c;
                            let var = (sum_sqs[off_o + oi] * inv_c - m * m).max(0.0);
                            out[cur] = m;
                            out[cur + 1] = var.sqrt();
                            out[cur + 2] = mins[off_o + oi];
                            cur += 3;
                        }
                        if pair_dim > 0 {
                            let off_p = k * pair_dim;
                            for pi in 0..pair_dim {
                                out[cur + pi] = pair_sums[off_p + pi] * inv_c;
                            }
                        }
                    }
                    pos += per_level;
                }
            }
        }

        self.append_set_rf_pool(&z_rob, n_items, item_dim, &mut out[pos..]);
    }

    /// Two-level hierarchical unbalanced-ANOVA feature extractor for [`ObservationSchema::NestedSet`].
    ///
    /// Column `0` of each item is the discrete group identifier `g_i`; columns `1..item_dim` are the
    /// within-group value coordinates. Strictly invariant (bit-identical via canonical sorted reductions)
    /// to permuting items within groups AND arbitrarily reordering/renaming group IDs (`S_J ≀ S_{N_j}`).
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn extract_nested_set_raw(
        &self,
        items: &[f64],
        n_items: usize,
        item_dim: usize,
        out: &mut [f64],
    ) {
        struct GroupStats {
            n_j: usize,
            mean_zl: Vec<f64>,
            ss_zl: Vec<f64>,
            sd_zl: Vec<f64>,
            min_zl: Vec<f64>,
            max_zl: Vec<f64>,
            mean_zr: Vec<f64>,
            ss_zr: Vec<f64>,
            within_cross_zl: Vec<f64>,
        }

        let val_dim = item_dim.saturating_sub(1);
        let n_f = n_items as f64;

        // Group items by canonical exact IEEE-754 bit pattern of finite group identifier
        // (normalizing `-0.0` to `+0.0`). Because per-group statistics are sorted canonically
        // after grouping, distinct finite identifiers never collide under arbitrary bijective
        // renaming (including large IDs such as `1e12 + 1` vs `1e12 + 2`).
        let mut group_map: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for i in 0..n_items {
            let g = items[i * item_dim];
            let key = if g == 0.0 {
                0.0_f64.to_bits()
            } else if g.is_finite() {
                g.to_bits()
            } else {
                u64::MAX
            };
            group_map.entry(key).or_default().push(i);
        }

        let j_cnt = group_map.len().max(1);
        let j_f = j_cnt as f64;
        let df_within = n_items.saturating_sub(j_cnt);
        let df_within_f = (df_within.max(1)) as f64;

        // Pre-standardize value columns `1..item_dim` into linear (`zl`) and robust (`zr`).
        let mut zl_all = vec![0.0; n_items * val_dim];
        let mut zr_all = vec![0.0; n_items * val_dim];
        for i in 0..n_items {
            for c in 0..val_dim {
                let raw_v = items[i * item_dim + 1 + c];
                let mean_j = self
                    .elem_mean
                    .get(1 + c)
                    .copied()
                    .unwrap_or_else(|| self.elem_med[1 + c]);
                let std_j = self
                    .elem_std
                    .get(1 + c)
                    .copied()
                    .unwrap_or_else(|| self.elem_scale[1 + c]);
                zl_all[i * val_dim + c] = smooth_linear_damp((raw_v - mean_j) / std_j);
                zr_all[i * val_dim + c] =
                    smooth_tail_damp((raw_v - self.elem_med[1 + c]) / self.elem_scale[1 + c]);
            }
        }

        // Per-group canonical summaries (sorted internally per group for exact within-group
        // permutation invariance, then sorted lexicographically across groups for exact group-order
        // & group-ID-renaming invariance).
        let cross_pairs = if (2..=8).contains(&val_dim) {
            val_dim * (val_dim - 1) / 2
        } else {
            0
        };
        let mut groups: Vec<GroupStats> = Vec::with_capacity(j_cnt);
        let mut col_buf: Vec<f64> = Vec::new();
        let mut col_buf_r: Vec<f64> = Vec::new();
        for idxs in group_map.values() {
            let n_j = idxs.len();
            let nj_f = n_j as f64;
            let mut mean_zl = vec![0.0; val_dim];
            let mut ss_zl = vec![0.0; val_dim];
            let mut sd_zl = vec![0.0; val_dim];
            let mut min_zl = vec![0.0; val_dim];
            let mut max_zl = vec![0.0; val_dim];
            let mut mean_zr = vec![0.0; val_dim];
            let mut ss_zr = vec![0.0; val_dim];

            for c in 0..val_dim {
                col_buf.clear();
                col_buf_r.clear();
                for &idx in idxs {
                    col_buf.push(zl_all[idx * val_dim + c]);
                    col_buf_r.push(zr_all[idx * val_dim + c]);
                }
                col_buf.sort_by(f64::total_cmp);
                col_buf_r.sort_by(f64::total_cmp);

                let m_l = col_buf.iter().sum::<f64>() / nj_f;
                let ss_l: f64 = col_buf.iter().map(|&v| (v - m_l) * (v - m_l)).sum();
                mean_zl[c] = m_l;
                ss_zl[c] = ss_l;
                sd_zl[c] = if n_j >= 2 {
                    (ss_l / ((n_j - 1) as f64)).sqrt()
                } else {
                    0.0
                };
                min_zl[c] = col_buf[0];
                max_zl[c] = col_buf[n_j - 1];

                let m_r = col_buf_r.iter().sum::<f64>() / nj_f;
                let ss_r: f64 = col_buf_r.iter().map(|&v| (v - m_r) * (v - m_r)).sum();
                mean_zr[c] = m_r;
                ss_zr[c] = ss_r;
            }

            let mut within_cross_zl = vec![0.0; cross_pairs];
            if cross_pairs > 0 {
                let mut pair_vals: Vec<f64> = Vec::with_capacity(n_j);
                let mut p_idx = 0;
                for a in 0..val_dim {
                    for b in (a + 1)..val_dim {
                        pair_vals.clear();
                        for &idx in idxs {
                            pair_vals.push(
                                (zl_all[idx * val_dim + a] - mean_zl[a])
                                    * (zl_all[idx * val_dim + b] - mean_zl[b]),
                            );
                        }
                        pair_vals.sort_by(f64::total_cmp);
                        within_cross_zl[p_idx] = pair_vals.iter().sum();
                        p_idx += 1;
                    }
                }
            }

            groups.push(GroupStats {
                n_j,
                mean_zl,
                ss_zl,
                sd_zl,
                min_zl,
                max_zl,
                mean_zr,
                ss_zr,
                within_cross_zl,
            });
        }

        // Canonical sort across groups so float reduction order is independent of group IDs/order.
        groups.sort_by(|a, b| {
            a.n_j.cmp(&b.n_j).then_with(|| {
                for c in 0..val_dim {
                    let ord = a.mean_zl[c]
                        .total_cmp(&b.mean_zl[c])
                        .then_with(|| a.ss_zl[c].total_cmp(&b.ss_zl[c]))
                        .then_with(|| a.min_zl[c].total_cmp(&b.min_zl[c]))
                        .then_with(|| a.max_zl[c].total_cmp(&b.max_zl[c]));
                    if ord != std::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                std::cmp::Ordering::Equal
            })
        });

        // 1. Count & group-size imbalance features (10 features).
        let mut sum_inv_nj = 0.0;
        let mut sum_log_nj = 0.0;
        let mut min_nj = usize::MAX;
        let mut n_singletons = 0_usize;
        for g in &groups {
            let nj_f = g.n_j as f64;
            sum_inv_nj += 1.0 / nj_f;
            sum_log_nj += nj_f.ln();
            if g.n_j < min_nj {
                min_nj = g.n_j;
            }
            if g.n_j == 1 {
                n_singletons += 1;
            }
        }
        let mean_inv_nj = sum_inv_nj / j_f;
        let mean_log_nj = sum_log_nj / j_f;
        let mut var_log_nj = 0.0;
        for g in &groups {
            let d = (g.n_j as f64).ln() - mean_log_nj;
            var_log_nj += d * d;
        }
        let std_log_nj = (var_log_nj / j_f).sqrt();

        let mut pos = 0;
        out[pos] = j_f.ln();
        out[pos + 1] = 1.0 / j_f.sqrt();
        out[pos + 2] = n_f.ln();
        out[pos + 3] = 1.0 / n_f.sqrt();
        out[pos + 4] = df_within_f.ln();
        out[pos + 5] = mean_inv_nj;
        out[pos + 6] = mean_log_nj;
        out[pos + 7] = std_log_nj;
        out[pos + 8] = (min_nj.max(1) as f64).ln();
        out[pos + 9] = (n_singletons as f64) / j_f;
        pos += 10;

        // 2. Per-value-column unbalanced-ANOVA & hierarchical distribution summaries (30 features/col).
        let mut g_means_sorted = Vec::with_capacity(j_cnt);
        let mut grand_means_unw = vec![0.0; val_dim];
        for c in 0..val_dim {
            let mut sum_w = 0.0;
            let mut sum_unw = 0.0;
            let mut sum_ss_w = 0.0;
            let mut sum_rob_unw = 0.0;
            let mut sum_rob_ss_w = 0.0;
            let mut sum_min_j = 0.0;
            let mut sum_max_j = 0.0;
            let mut n_non_sing = 0_usize;
            let mut sum_sd_j = 0.0;
            let mut rob_min = f64::INFINITY;
            let mut rob_max = f64::NEG_INFINITY;

            g_means_sorted.clear();
            for g in &groups {
                let nj_f = g.n_j as f64;
                let xb = g.mean_zl[c];
                sum_w += nj_f * xb;
                sum_unw += xb;
                sum_ss_w += g.ss_zl[c];
                sum_rob_unw += g.mean_zr[c];
                sum_rob_ss_w += g.ss_zr[c];
                sum_min_j += g.min_zl[c];
                sum_max_j += g.max_zl[c];
                if g.n_j >= 2 {
                    n_non_sing += 1;
                    sum_sd_j += g.sd_zl[c];
                }
                g_means_sorted.push(xb);
            }
            for i in 0..n_items {
                let vr = zr_all[i * val_dim + c];
                if vr < rob_min {
                    rob_min = vr;
                }
                if vr > rob_max {
                    rob_max = vr;
                }
            }

            let grand_w = sum_w / n_f;
            let grand_unw = sum_unw / j_f;
            grand_means_unw[c] = grand_unw;
            let ms_within = if df_within > 0 {
                sum_ss_w / df_within_f
            } else {
                0.0
            };
            let sd_within = ms_within.sqrt();
            let log_ms_within = (ms_within + 1e-12).ln();

            let (var_between_unw, ms_between_w) = if j_cnt >= 2 {
                let denom_j = (j_cnt - 1) as f64;
                let mut ss_b_unw = 0.0;
                let mut ss_b_w = 0.0;
                for g in &groups {
                    let du = g.mean_zl[c] - grand_unw;
                    ss_b_unw += du * du;
                    let dw = g.mean_zl[c] - grand_w;
                    ss_b_w += (g.n_j as f64) * dw * dw;
                }
                (ss_b_unw / denom_j, ss_b_w / denom_j)
            } else {
                (0.0, 0.0)
            };
            let sd_between_unw = var_between_unw.sqrt();
            let log_var_between_unw = (var_between_unw + 1e-12).ln();
            let log_ms_between_w = (ms_between_w + 1e-12).ln();

            let noise_floor = ms_within * mean_inv_nj;
            let tau2_mom = (var_between_unw - noise_floor).max(0.0);
            let tau_mom = tau2_mom.sqrt();
            let log_tau2_mom = (tau2_mom + 1e-12).ln();
            let log_f_ratio = ((var_between_unw + 1e-12) / (noise_floor + 1e-12)).ln();
            let icc_hat = tau2_mom / (tau2_mom + ms_within + 1e-12);

            g_means_sorted.sort_by(f64::total_cmp);
            let q10 = stats::quantile_sorted(&g_means_sorted, 0.10);
            let q25 = stats::quantile_sorted(&g_means_sorted, 0.25);
            let q50 = stats::quantile_sorted(&g_means_sorted, 0.50);
            let q75 = stats::quantile_sorted(&g_means_sorted, 0.75);
            let q90 = stats::quantile_sorted(&g_means_sorted, 0.90);

            let mean_sd_j = if n_non_sing > 0 {
                sum_sd_j / (n_non_sing as f64)
            } else {
                0.0
            };
            let std_sd_j = if n_non_sing >= 2 {
                let mut vsd = 0.0;
                for g in &groups {
                    if g.n_j >= 2 {
                        let d = g.sd_zl[c] - mean_sd_j;
                        vsd += d * d;
                    }
                }
                (vsd / ((n_non_sing - 1) as f64)).sqrt()
            } else {
                0.0
            };
            let log_mean_sd_j = (mean_sd_j + 1e-12).ln();

            let rob_grand_unw = sum_rob_unw / j_f;
            let rob_ms_within = if df_within > 0 {
                sum_rob_ss_w / df_within_f
            } else {
                0.0
            };
            let rob_var_between = if j_cnt >= 2 {
                let mut ss_rb = 0.0;
                for g in &groups {
                    let dr = g.mean_zr[c] - rob_grand_unw;
                    ss_rb += dr * dr;
                }
                ss_rb / ((j_cnt - 1) as f64)
            } else {
                0.0
            };

            out[pos] = grand_w;
            out[pos + 1] = grand_unw;
            out[pos + 2] = ms_within;
            out[pos + 3] = sd_within;
            out[pos + 4] = log_ms_within;
            out[pos + 5] = var_between_unw;
            out[pos + 6] = sd_between_unw;
            out[pos + 7] = log_var_between_unw;
            out[pos + 8] = ms_between_w;
            out[pos + 9] = log_ms_between_w;
            out[pos + 10] = tau2_mom;
            out[pos + 11] = tau_mom;
            out[pos + 12] = log_tau2_mom;
            out[pos + 13] = log_f_ratio;
            out[pos + 14] = icc_hat;
            out[pos + 15] = q10;
            out[pos + 16] = q25;
            out[pos + 17] = q50;
            out[pos + 18] = q75;
            out[pos + 19] = q90;
            out[pos + 20] = mean_sd_j;
            out[pos + 21] = std_sd_j;
            out[pos + 22] = log_mean_sd_j;
            out[pos + 23] = sum_min_j / j_f;
            out[pos + 24] = sum_max_j / j_f;
            out[pos + 25] = rob_grand_unw;
            out[pos + 26] = (rob_ms_within + 1e-12).ln();
            out[pos + 27] = (rob_var_between + 1e-12).ln();
            out[pos + 28] = rob_min;
            out[pos + 29] = rob_max;
            pos += 30;
        }

        // 3. Cross-column within-group and between-group covariances (for multivariate hierarchical sets).
        if cross_pairs > 0 {
            for p_idx in 0..cross_pairs {
                let mut sum_w_cov = 0.0;
                for g in &groups {
                    sum_w_cov += g.within_cross_zl[p_idx];
                }
                out[pos] = if df_within > 0 {
                    sum_w_cov / df_within_f
                } else {
                    0.0
                };
                pos += 1;
            }
            let denom_j = (j_cnt.saturating_sub(1).max(1)) as f64;
            for a in 0..val_dim {
                for b in (a + 1)..val_dim {
                    let cov_b = if j_cnt >= 2 {
                        let mut acc = 0.0;
                        for g in &groups {
                            acc += (g.mean_zl[a] - grand_means_unw[a])
                                * (g.mean_zl[b] - grand_means_unw[b]);
                        }
                        acc / denom_j
                    } else {
                        0.0
                    };
                    out[pos] = cov_b;
                    pos += 1;
                }
            }
        }
        debug_assert_eq!(pos, out.len());
    }

    #[allow(clippy::too_many_lines)]
    fn extract_set_raw_v1(&self, items: &[f64], n_items: usize, item_dim: usize, out: &mut [f64]) {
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
                q_lo[j] = stats::quantile_sorted(&col, 0.03);
                q_hi[j] = stats::quantile_sorted(&col, 0.97);
            } else {
                q_lo[j] = min_v[j];
                q_hi[j] = max_v[j];
            }
            for (k, &p) in [0.10, 0.25, 0.50, 0.75, 0.90].iter().enumerate() {
                q_mid[j * 5 + k] = stats::quantile_sorted(&col, p);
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

        self.append_set_rf_pool(&z_items, n_items, item_dim, &mut out[pos..]);
    }

    fn append_set_rf_pool(
        &self,
        z_items: &[f64],
        n_items: usize,
        item_dim: usize,
        dst_rf: &mut [f64],
    ) {
        if let Some(rf) = &self.set_rf {
            let inv_n = 1.0 / (n_items as f64);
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
                    rf_max[o] = stats::quantile_sorted(&rf_col, 0.95);
                }
            }
            for o in 0..d_rf {
                dst_rf[o] = rf_mean[o];
                dst_rf[d_rf + o] = (rf_var[o] * inv_n).sqrt();
                dst_rf[2 * d_rf + o] = rf_max[o];
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn extract_sequence_raw_v2(
        &self,
        data: &[f64],
        seq_len: usize,
        channels: usize,
        out: &mut [f64],
    ) {
        let t_f = seq_len as f64;
        let inv_t = 1.0 / t_f;
        let mut z = vec![0.0; seq_len * channels];
        for t in 0..seq_len {
            let src = &data[t * channels..(t + 1) * channels];
            let dst = &mut z[t * channels..(t + 1) * channels];
            for c in 0..channels {
                let mean_c = self
                    .elem_mean
                    .get(c)
                    .copied()
                    .unwrap_or_else(|| self.elem_med[c]);
                let std_c = self
                    .elem_std
                    .get(c)
                    .copied()
                    .unwrap_or_else(|| self.elem_scale[c]);
                dst[c] = smooth_linear_damp((src[c] - mean_c) / std_c);
            }
        }

        let mut means = vec![0.0; channels];
        let mut pos = 0;
        let denom_pos = ((seq_len.saturating_sub(1)).max(1)) as f64;

        for c in 0..channels {
            let mut sum = 0.0;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut argmin = 0_usize;
            let mut argmax = 0_usize;
            for t in 0..seq_len {
                let v = z[t * channels + c];
                sum += v;
                if v < min_v {
                    min_v = v;
                    argmin = t;
                }
                if v > max_v {
                    max_v = v;
                    argmax = t;
                }
            }
            let mean = sum * inv_t;
            means[c] = mean;
            let mut var = 0.0;
            let mut zero_cross = 0_usize;
            for t in 0..seq_len {
                let d = z[t * channels + c] - mean;
                var += d * d;
                if t > 0 {
                    let prev_d = z[(t - 1) * channels + c] - mean;
                    if (prev_d <= 0.0 && d > 0.0) || (prev_d >= 0.0 && d < 0.0) {
                        zero_cross += 1;
                    }
                }
            }
            let std = (var * inv_t).sqrt();
            let start_v = z[c];
            let end_v = z[(seq_len - 1) * channels + c];
            let peak_pos = (argmax as f64) / denom_pos;
            let trough_pos = (argmin as f64) / denom_pos;
            let zc_rate = (zero_cross as f64) / denom_pos;

            let (mean_abs_dy, std_dy, turn_rate) = if seq_len >= 2 {
                let n_d = (seq_len - 1) as f64;
                let mut sum_dy = 0.0;
                let mut sum_abs = 0.0;
                let mut turns = 0_usize;
                let mut prev_dy = 0.0;
                for t in 0..(seq_len - 1) {
                    let dy = z[(t + 1) * channels + c] - z[t * channels + c];
                    sum_dy += dy;
                    sum_abs += dy.abs();
                    if t > 0 && ((prev_dy > 0.0 && dy < 0.0) || (prev_dy < 0.0 && dy > 0.0)) {
                        turns += 1;
                    }
                    prev_dy = dy;
                }
                let m_dy = sum_dy / n_d;
                let mut v_dy = 0.0;
                for t in 0..(seq_len - 1) {
                    let dy = z[(t + 1) * channels + c] - z[t * channels + c] - m_dy;
                    v_dy += dy * dy;
                }
                let tr = (turns as f64) / ((seq_len.saturating_sub(2)).max(1) as f64);
                (sum_abs / n_d, (v_dy / n_d).sqrt(), tr)
            } else {
                (0.0, 0.0, 0.0)
            };

            let mut acs = [0.0; 4];
            for (li, &lag) in [1_usize, 2, 4, 8].iter().enumerate() {
                if seq_len > lag {
                    let mut acc = 0.0;
                    for t in 0..(seq_len - lag) {
                        acc += (z[t * channels + c] - mean) * (z[(t + lag) * channels + c] - mean);
                    }
                    acs[li] = acc / ((seq_len - lag) as f64);
                }
            }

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
            out[pos + 7] = trough_pos;
            out[pos + 8] = mean_abs_dy;
            out[pos + 9] = std_dy;
            out[pos + 10] = zc_rate;
            out[pos + 11] = turn_rate;
            out[pos + 12..pos + 16].copy_from_slice(&acs);
            out[pos + 16..pos + 20].copy_from_slice(&q_means);
            pos += 20;

            // Phase-preserving complex DFT projections (real, imag, log-amplitude) at harmonic frequencies.
            for &freq in &SEQ_DFT_FREQS {
                if seq_len >= 2 * freq {
                    let omega = 2.0 * PI * (freq as f64) * inv_t;
                    let mut re = 0.0;
                    let mut im = 0.0;
                    for t in 0..seq_len {
                        let ang = omega * (t as f64);
                        let zc = z[t * channels + c] - mean;
                        re += zc * ang.cos();
                        im -= zc * ang.sin();
                    }
                    re *= inv_t;
                    im *= inv_t;
                    let amp = re.hypot(im);
                    out[pos] = re;
                    out[pos + 1] = im;
                    out[pos + 2] = amp.ln_1p();
                } else {
                    out[pos] = 0.0;
                    out[pos + 1] = 0.0;
                    out[pos + 2] = 0.0;
                }
                pos += 3;
            }

            // Linearly resampled trajectory grid (exact lossless samples when `seq_len == seq_grid_len`!).
            let g_len = self.seq_grid_len;
            if g_len > 0 {
                if seq_len == 1 {
                    for g in 0..g_len {
                        out[pos + g] = z[c];
                    }
                } else if g_len == seq_len {
                    for g in 0..g_len {
                        out[pos + g] = z[g * channels + c];
                    }
                } else {
                    let g_denom = (g_len.saturating_sub(1).max(1)) as f64;
                    let t_max = (seq_len - 1) as f64;
                    for g in 0..g_len {
                        let ft = ((g as f64) / g_denom) * t_max;
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let t0 = (ft.floor() as usize).min(seq_len - 1);
                        let t1 = (t0 + 1).min(seq_len - 1);
                        let frac = ft - (t0 as f64);
                        out[pos + g] =
                            z[t0 * channels + c] * (1.0 - frac) + z[t1 * channels + c] * frac;
                    }
                }
                pos += g_len;
            }
        }

        // Zero-lag and directed lagged cross-channel covariances (capturing predator-prey / multichannel phase lag).
        if (2..=6).contains(&channels) {
            for a in 0..channels {
                for b in (a + 1)..channels {
                    let mut c0 = 0.0;
                    for t in 0..seq_len {
                        c0 += (z[t * channels + a] - means[a]) * (z[t * channels + b] - means[b]);
                    }
                    out[pos] = c0 * inv_t;
                    pos += 1;

                    for &lag in &[1_usize, 2, 4] {
                        if seq_len > lag {
                            let inv_l = 1.0 / ((seq_len - lag) as f64);
                            let mut fwd = 0.0;
                            let mut bwd = 0.0;
                            for t in 0..(seq_len - lag) {
                                fwd += (z[t * channels + a] - means[a])
                                    * (z[(t + lag) * channels + b] - means[b]);
                                bwd += (z[(t + lag) * channels + a] - means[a])
                                    * (z[t * channels + b] - means[b]);
                            }
                            out[pos] = fwd * inv_l;
                            out[pos + 1] = bwd * inv_l;
                        } else {
                            out[pos] = 0.0;
                            out[pos + 1] = 0.0;
                        }
                        pos += 2;
                    }
                }
            }
        }

        out[pos] = t_f.ln();
        out[pos + 1] = 1.0 / t_f.sqrt();
        debug_assert_eq!(pos + 2, out.len());
    }

    #[allow(clippy::too_many_lines)]
    fn extract_sequence_raw_v1(
        &self,
        data: &[f64],
        seq_len: usize,
        channels: usize,
        out: &mut [f64],
    ) {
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
        let mut raw = vec![0.0; self.dense_raw_dim()];
        self.extract_dense_raw(y, &mut raw);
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

/// Discover discrete grouping/condition key columns strictly from `Train` items (`2 <= item_dim <= 8`).
///
/// A column qualifies when quantization at `1e-4` yields `3 <= K <= 12` distinct sorted values
/// covering `>= 99%` of finite training rows with max single-level share `<= 95%`. Keeps at most
/// the top `2` highest-entropy columns so per-level pooling remains compact.
#[allow(clippy::cast_possible_truncation)]
fn discover_set_discrete_keys(
    items_flat: &[f64],
    total_items: usize,
    item_dim: usize,
) -> Vec<(usize, Vec<f64>)> {
    if !(2..=8).contains(&item_dim) || total_items < 32 {
        return Vec::new();
    }
    let step = (total_items / 65_536).max(1);
    let mut candidates: Vec<(f64, usize, Vec<f64>)> = Vec::new();

    for col in 0..item_dim {
        let mut counts: BTreeMap<i64, (usize, f64)> = BTreeMap::new();
        let mut n_finite = 0_usize;
        let mut too_many = false;
        let mut idx = 0;
        while idx < total_items {
            let v = items_flat[idx * item_dim + col];
            if v.is_finite() {
                n_finite += 1;
                let q = (v.clamp(-1e12, 1e12) * 1e4).round() as i64;
                if let Some(entry) = counts.get_mut(&q) {
                    entry.0 += 1;
                    entry.1 += v;
                } else {
                    if counts.len() >= 16 {
                        too_many = true;
                        break;
                    }
                    counts.insert(q, (1, v));
                }
            }
            idx += step;
        }
        if too_many || n_finite < 32 {
            continue;
        }
        // Keep levels that appear at least twice (or >= 0.5% of sample) and verify >= 99% coverage.
        let min_cnt = (n_finite / 200).max(2);
        let mut kept: Vec<(usize, f64)> = counts
            .values()
            .filter(|&&(c, _)| c >= min_cnt)
            .map(|&(c, s)| (c, s / (c as f64)))
            .collect();
        if !(3..=12).contains(&kept.len()) {
            continue;
        }
        let covered: usize = kept.iter().map(|&(c, _)| c).sum();
        if (covered as f64) < 0.99 * (n_finite as f64) {
            continue;
        }
        let max_share = kept.iter().map(|&(c, _)| c).max().unwrap_or(0) as f64 / (covered as f64);
        if max_share > 0.95 {
            continue;
        }
        let mut entropy = 0.0_f64;
        for &(c, _) in &kept {
            let p = (c as f64) / (covered as f64);
            entropy -= p * p.ln();
        }
        kept.sort_by(|a, b| a.1.total_cmp(&b.1));
        let levels: Vec<f64> = kept.into_iter().map(|(_, v)| v).collect();
        candidates.push((entropy, col, levels));
    }

    // Prefer highest-entropy discrete grouping columns (e.g. uniform 8-subject ID, 6-level coherence).
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.truncate(2);
    candidates.sort_by_key(|c| c.1);
    candidates
        .into_iter()
        .map(|(_, col, levels)| (col, levels))
        .collect()
}
