//! End-to-end jointly trained dense encoder + `MaskedAutoregressiveRqs` (with optional
//! `ConditionalGmmBase`) density head (`JointDenseMafRqs`) for
//! [`crate::prism::ObservationSchema::DenseVector`].
//!
//! Operates in two structure-matched modes strictly on train-split-normalized coordinates:
//! - **Low/active-subset nonlinear MLP** (`active_cols.len() <= 24`, e.g., `slcp_distractors`
//!   after robust marginal SIS isolates the 8 signal coordinates, or low-D dense tasks): feeds
//!   smooth bounded features `[x, sqrt(x^2 + 1e-4) - 1e-2, ln(1 + x^2)]` into a 2-layer residual
//!   `SiLU` MLP over robust/linear-damped active coordinates `y[S]`.
//! - **High-D position-specific linear projection** (`d_y > 24` with no sparse active subset,
//!   e.g., fixed-stimulus `bernoulli_glm_raw` 100-spike vectors): zero-initialized residual
//!   position-specific linear map `delta_W * y + b` (`d_y -> embed_dim`) with L2 weight decay,
//!   starting from exact baseline ridge summaries (`s_base`) at step 0 with zero collinearity
//!   duplication.
//!
//! In both modes, the learned `embed_dim` vector is concatenated onto the frozen baseline
//! `PrismEncoder` summary `s_base` and trained end-to-end with `MafRqsStack` (+ optional
//! `ConditionalGmmBase`) via exact `dL/ds`, while the frozen baseline `PrismEncoder` remains
//! the sole owner of the OOD reference bank.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::stats;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{
    AdamState, AdamStep, Linear, log_pdf_standard_normal, log_pdf_standard_t, sample_standard_t,
    shuffle_indices, silu, silu_deriv,
};
use crate::prism::maf_rqs::{
    ConditionalGmmBase, ConditionalGmmGrads, ConditionalGmmWorkspace, GMM_USAGE_REG_INIT,
    MAF_RQS_MAX_AUTO_DIM, MadeMasks, MafRqsStack, MafRqsStackGrads, MafRqsStackWorkspace,
};

/// Maximum active dense coordinates for the 2-layer nonlinear MLP mode before switching to the
/// compact zero-initialized residual position-specific linear projection `delta_W y + b`.
const DENSE_MLP_MAX_ACTIVE_DIM: usize = 24;

#[inline]
fn smooth_linear_damp(z: f64) -> f64 {
    let az = z.abs();
    if az <= 6.0 {
        z
    } else {
        z.signum() * (6.0 + (1.0 + (az - 6.0) / 4.0).ln() * 4.0)
    }
}

#[inline]
fn smooth_tail_damp(z: f64) -> f64 {
    let az = z.abs();
    if az <= 3.0 {
        z
    } else {
        z.signum() * (3.0 + (1.0 + (az - 3.0) / 2.0).ln() * 2.0)
    }
}

#[inline]
fn warmup_cosine_lr(epoch: usize, max_epochs: usize, lr_max: f64) -> f64 {
    if max_epochs <= 1 {
        return lr_max;
    }
    let lr_min = 0.02 * lr_max;
    let warmup = (max_epochs / 10).clamp(1, 5);
    if epoch < warmup {
        let frac = ((epoch + 1) as f64) / (warmup as f64);
        lr_min + (lr_max - lr_min) * frac
    } else {
        let denom = (max_epochs - warmup).max(1) as f64;
        let progress = ((epoch - warmup) as f64) / denom;
        lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (PI * progress).cos())
    }
}

fn build_internal_split(n: usize, rng: &mut Substream) -> (Vec<usize>, Vec<usize>) {
    let mut perm: Vec<usize> = (0..n).collect();
    shuffle_indices(&mut perm, rng);
    if n < 48 {
        return (perm, Vec::new());
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n_es = (((n as f64) * 0.12).round() as usize).clamp(6, n / 4);
    let es = perm.split_off(n - n_es);
    (perm, es)
}

/// Architecture variant of [`DenseEmbeddingNet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum DenseEmbedKind {
    /// 2-layer residual `SiLU` MLP over smooth `[x, sqrt(x^2+1e-4)-1e-2, ln(1+x^2)]` (`in_dim = 3 * active`).
    NonlinearMlp {
        l0: Linear,
        l1: Linear,
        l2: Linear,
        hidden_dim: usize,
    },
    /// Compact zero-initialized residual position-specific linear projection `delta_W y + b` (`d_y > 24`).
    PositionLinear { proj: Linear },
}

/// Train-normalized end-to-end dense observation embedding network.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DenseEmbeddingNet {
    d_y: usize,
    /// Selected column indices in `0..d_y` (all `0..d_y` when no sparse SIS subset is active).
    active_cols: Vec<usize>,
    embed_dim: usize,
    /// Train-only per-active-column center (`mean` or `median` for heavy-tailed coordinates).
    center: Vec<f64>,
    /// Train-only per-active-column scale (`std` or IQR scale for heavy-tailed coordinates).
    scale: Vec<f64>,
    /// Whether each active column uses heavy-tail robust damping (`std > 2.5 * iqr_scale`).
    use_robust: Vec<bool>,
    kind: DenseEmbedKind,
}

enum DenseEmbedGrads {
    NonlinearMlp {
        gw0: Vec<f64>,
        gb0: Vec<f64>,
        gw1: Vec<f64>,
        gb1: Vec<f64>,
        gw2: Vec<f64>,
        gb2: Vec<f64>,
    },
    PositionLinear {
        gw: Vec<f64>,
        gb: Vec<f64>,
    },
}

impl DenseEmbedGrads {
    fn zeros_like(enc: &DenseEmbeddingNet) -> Self {
        match &enc.kind {
            DenseEmbedKind::NonlinearMlp { l0, l1, l2, .. } => Self::NonlinearMlp {
                gw0: vec![0.0; l0.w.len()],
                gb0: vec![0.0; l0.b.len()],
                gw1: vec![0.0; l1.w.len()],
                gb1: vec![0.0; l1.b.len()],
                gw2: vec![0.0; l2.w.len()],
                gb2: vec![0.0; l2.b.len()],
            },
            DenseEmbedKind::PositionLinear { proj } => Self::PositionLinear {
                gw: vec![0.0; proj.w.len()],
                gb: vec![0.0; proj.b.len()],
            },
        }
    }

    fn zero(&mut self) {
        match self {
            Self::NonlinearMlp {
                gw0,
                gb0,
                gw1,
                gb1,
                gw2,
                gb2,
            } => {
                gw0.fill(0.0);
                gb0.fill(0.0);
                gw1.fill(0.0);
                gb1.fill(0.0);
                gw2.fill(0.0);
                gb2.fill(0.0);
            }
            Self::PositionLinear { gw, gb } => {
                gw.fill(0.0);
                gb.fill(0.0);
            }
        }
    }

    fn grad_sq_norm(&self) -> f64 {
        let mut sq = 0.0;
        match self {
            Self::NonlinearMlp {
                gw0,
                gb0,
                gw1,
                gb1,
                gw2,
                gb2,
            } => {
                for slice in [
                    gw0.as_slice(),
                    gb0.as_slice(),
                    gw1.as_slice(),
                    gb1.as_slice(),
                    gw2.as_slice(),
                    gb2.as_slice(),
                ] {
                    for &g in slice {
                        sq += g * g;
                    }
                }
            }
            Self::PositionLinear { gw, gb } => {
                for &g in gw.iter().chain(gb.iter()) {
                    sq += g * g;
                }
            }
        }
        sq
    }
}

#[derive(Default)]
struct DenseEmbedCache {
    x_feat: Vec<f64>,
    z0: Vec<f64>,
    h0: Vec<f64>,
    z1: Vec<f64>,
    h1: Vec<f64>,
    pre: Vec<f64>,
    d_pre: Vec<f64>,
    d_h1: Vec<f64>,
    d_z1: Vec<f64>,
    d_h0: Vec<f64>,
    d_z0: Vec<f64>,
    d_x_unused: Vec<f64>,
}

impl DenseEmbeddingNet {
    /// Fit input normalizers strictly on `tr_y [n_train, d_y]` and construct the appropriate
    /// embedding architecture (`NonlinearMlp` for `active_cols.len() <= 24`, else `PositionLinear`).
    pub(crate) fn new_from_train(
        tr_y: &[f64],
        n_train: usize,
        d_y: usize,
        active_cols: Vec<usize>,
        hidden_dim: usize,
        embed_dim: usize,
        rng: &mut Substream,
    ) -> Self {
        let n_act = active_cols.len();
        let mut center = Vec::with_capacity(n_act);
        let mut scale = Vec::with_capacity(n_act);
        let mut use_robust = Vec::with_capacity(n_act);
        let mut col_vals = Vec::with_capacity(n_train);
        let inv_n = 1.0 / (n_train.max(1) as f64);

        for &col in &active_cols {
            col_vals.clear();
            let mut sum = 0.0;
            for i in 0..n_train {
                let v = tr_y[i * d_y + col];
                col_vals.push(v);
                sum += v;
            }
            let mean = sum * inv_n;
            let mut var = 0.0;
            for &v in &col_vals {
                let d = v - mean;
                var += d * d;
            }
            let std = (var * inv_n).sqrt().max(1e-6);
            col_vals.sort_by(f64::total_cmp);
            let med = stats::quantile_sorted(&col_vals, 0.50);
            let iqr =
                stats::quantile_sorted(&col_vals, 0.75) - stats::quantile_sorted(&col_vals, 0.25);
            let rob_scale = (iqr / 1.348_979_5).max(1e-6);
            if std > 2.5 * rob_scale {
                center.push(med);
                scale.push(rob_scale);
                use_robust.push(true);
            } else {
                center.push(mean);
                scale.push(std);
                use_robust.push(false);
            }
        }

        let kind = if n_act <= DENSE_MLP_MAX_ACTIVE_DIM {
            let h = hidden_dim.max(16);
            let feat_dim = 3 * n_act;
            DenseEmbedKind::NonlinearMlp {
                l0: Linear::new_xavier(feat_dim, h, 1.0, rng),
                l1: Linear::new_xavier(h, h, 0.6, rng),
                l2: Linear::new_xavier(h, embed_dim, 0.15, rng),
                hidden_dim: h,
            }
        } else {
            // Zero-initialized residual linear projection: starts cleanly from frozen ridge `s_base`
            // at step 0 without duplicating collinear random projections.
            DenseEmbedKind::PositionLinear {
                proj: Linear::new_zeros(n_act, embed_dim),
            }
        };

        Self {
            d_y,
            active_cols,
            embed_dim,
            center,
            scale,
            use_robust,
            kind,
        }
    }

    #[must_use]
    pub const fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    #[inline]
    fn feat_dim(&self) -> usize {
        match &self.kind {
            DenseEmbedKind::NonlinearMlp { .. } => 3 * self.active_cols.len(),
            DenseEmbedKind::PositionLinear { .. } => self.active_cols.len(),
        }
    }

    #[must_use]
    pub(crate) fn param_count(&self) -> usize {
        match &self.kind {
            DenseEmbedKind::NonlinearMlp { l0, l1, l2, .. } => {
                l0.param_count() + l1.param_count() + l2.param_count()
            }
            DenseEmbedKind::PositionLinear { proj } => proj.param_count(),
        }
    }

    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        match &self.kind {
            DenseEmbedKind::NonlinearMlp { l0, l1, l2, .. } => {
                l0.append_params(dst);
                l1.append_params(dst);
                l2.append_params(dst);
            }
            DenseEmbedKind::PositionLinear { proj } => proj.append_params(dst),
        }
    }

    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        match &mut self.kind {
            DenseEmbedKind::NonlinearMlp { l0, l1, l2, .. } => {
                l0.load_params(src, offset);
                l1.load_params(src, offset);
                l2.load_params(src, offset);
            }
            DenseEmbedKind::PositionLinear { proj } => proj.load_params(src, offset),
        }
    }

    fn adam_step(
        &mut self,
        grads: &DenseEmbedGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
    ) {
        match (&mut self.kind, grads) {
            (
                DenseEmbedKind::NonlinearMlp { l0, l1, l2, .. },
                DenseEmbedGrads::NonlinearMlp {
                    gw0,
                    gb0,
                    gw1,
                    gb1,
                    gw2,
                    gb2,
                },
            ) => {
                l0.adam_step(gw0, gb0, adam, offset, step);
                l1.adam_step(gw1, gb1, adam, offset, step);
                l2.adam_step(gw2, gb2, adam, offset, step);
            }
            (
                DenseEmbedKind::PositionLinear { proj },
                DenseEmbedGrads::PositionLinear { gw, gb },
            ) => {
                proj.adam_step(gw, gb, adam, offset, step);
            }
            _ => unreachable!("DenseEmbedKind and DenseEmbedGrads variant mismatch"),
        }
    }

    #[inline]
    fn extract_features(&self, y: &[f64], dst: &mut [f64]) {
        let n_act = self.active_cols.len();
        let is_mlp = matches!(self.kind, DenseEmbedKind::NonlinearMlp { .. });
        for (k, &col) in self.active_cols.iter().enumerate() {
            let z = (y[col] - self.center[k]) / self.scale[k];
            let x = if self.use_robust[k] {
                smooth_tail_damp(z)
            } else {
                smooth_linear_damp(z)
            };
            dst[k] = x;
            if is_mlp {
                let x2 = x * x;
                // Smooth bounded magnitude & log-scale features (zero kink, zero 4th-moment blowup).
                dst[n_act + k] = (x2 + 1e-4).sqrt() - 1e-2;
                dst[2 * n_act + k] = x2.ln_1p();
            }
        }
    }

    /// Encode a single raw dense observation `y` (`len == d_y`) into `out` (`len == embed_dim`).
    pub fn encode_single(&self, y: &[f64], out: &mut [f64]) {
        debug_assert_eq!(y.len(), self.d_y);
        debug_assert_eq!(out.len(), self.embed_dim);
        let f_dim = self.feat_dim();
        let mut x = vec![0.0; f_dim];
        self.extract_features(y, &mut x);
        let mut pre = vec![0.0; self.embed_dim];
        match &self.kind {
            DenseEmbedKind::NonlinearMlp {
                l0,
                l1,
                l2,
                hidden_dim,
            } => {
                let h = *hidden_dim;
                let mut z0 = vec![0.0; h];
                let mut h0 = vec![0.0; h];
                let mut z1 = vec![0.0; h];
                let mut h1 = vec![0.0; h];
                l0.forward(&x, &mut z0);
                for i in 0..h {
                    h0[i] = silu(z0[i]);
                }
                l1.forward(&h0, &mut z1);
                for i in 0..h {
                    h1[i] = h0[i] + silu(z1[i]);
                }
                l2.forward(&h1, &mut pre);
            }
            DenseEmbedKind::PositionLinear { proj } => {
                proj.forward(&x, &mut pre);
            }
        }
        for k in 0..self.embed_dim {
            out[k] = 3.0 * (pre[k] / 3.0).tanh();
        }
    }

    fn forward_batch_cached(
        &self,
        ys_batch: &[f64],
        batch: usize,
        out: &mut [f64],
        cache: &mut DenseEmbedCache,
    ) {
        let f_dim = self.feat_dim();
        let e_dim = self.embed_dim;
        cache.x_feat.resize(batch * f_dim, 0.0);
        for b in 0..batch {
            self.extract_features(
                &ys_batch[b * self.d_y..(b + 1) * self.d_y],
                &mut cache.x_feat[b * f_dim..(b + 1) * f_dim],
            );
        }
        cache.pre.resize(batch * e_dim, 0.0);
        match &self.kind {
            DenseEmbedKind::NonlinearMlp {
                l0,
                l1,
                l2,
                hidden_dim,
            } => {
                let nh = batch * (*hidden_dim);
                cache.z0.resize(nh, 0.0);
                cache.h0.resize(nh, 0.0);
                cache.z1.resize(nh, 0.0);
                cache.h1.resize(nh, 0.0);
                l0.forward_batch(&cache.x_feat[..batch * f_dim], batch, &mut cache.z0[..nh]);
                for i in 0..nh {
                    cache.h0[i] = silu(cache.z0[i]);
                }
                l1.forward_batch(&cache.h0[..nh], batch, &mut cache.z1[..nh]);
                for i in 0..nh {
                    cache.h1[i] = cache.h0[i] + silu(cache.z1[i]);
                }
                l2.forward_batch(&cache.h1[..nh], batch, &mut cache.pre[..batch * e_dim]);
            }
            DenseEmbedKind::PositionLinear { proj } => {
                proj.forward_batch(
                    &cache.x_feat[..batch * f_dim],
                    batch,
                    &mut cache.pre[..batch * e_dim],
                );
            }
        }
        for i in 0..(batch * e_dim) {
            out[i] = 3.0 * (cache.pre[i] / 3.0).tanh();
        }
    }

    fn backward_batch_accum(
        &self,
        batch: usize,
        d_out: &[f64],
        cache: &mut DenseEmbedCache,
        grads: &mut DenseEmbedGrads,
    ) {
        let f_dim = self.feat_dim();
        let e_dim = self.embed_dim;
        cache.d_pre.resize(batch * e_dim, 0.0);
        for i in 0..(batch * e_dim) {
            let th = (cache.pre[i] / 3.0).tanh();
            cache.d_pre[i] = d_out[i] * (1.0 - th * th);
        }
        cache.d_x_unused.resize(batch * f_dim, 0.0);
        match (&self.kind, grads) {
            (
                DenseEmbedKind::NonlinearMlp {
                    l0,
                    l1,
                    l2,
                    hidden_dim,
                },
                DenseEmbedGrads::NonlinearMlp {
                    gw0,
                    gb0,
                    gw1,
                    gb1,
                    gw2,
                    gb2,
                },
            ) => {
                let nh = batch * (*hidden_dim);
                cache.d_h1.resize(nh, 0.0);
                cache.d_z1.resize(nh, 0.0);
                cache.d_h0.resize(nh, 0.0);
                cache.d_z0.resize(nh, 0.0);
                l2.backward_batch(
                    &cache.h1[..nh],
                    &cache.d_pre[..batch * e_dim],
                    batch,
                    gw2,
                    gb2,
                    &mut cache.d_h1[..nh],
                );
                for i in 0..nh {
                    cache.d_z1[i] = cache.d_h1[i] * silu_deriv(cache.z1[i]);
                }
                l1.backward_batch(
                    &cache.h0[..nh],
                    &cache.d_z1[..nh],
                    batch,
                    gw1,
                    gb1,
                    &mut cache.d_h0[..nh],
                );
                for i in 0..nh {
                    cache.d_z0[i] = (cache.d_h0[i] + cache.d_h1[i]) * silu_deriv(cache.z0[i]);
                }
                l0.backward_batch(
                    &cache.x_feat[..batch * f_dim],
                    &cache.d_z0[..nh],
                    batch,
                    gw0,
                    gb0,
                    &mut cache.d_x_unused[..batch * f_dim],
                );
            }
            (
                DenseEmbedKind::PositionLinear { proj },
                DenseEmbedGrads::PositionLinear { gw, gb },
            ) => {
                proj.backward_batch(
                    &cache.x_feat[..batch * f_dim],
                    &cache.d_pre[..batch * e_dim],
                    batch,
                    gw,
                    gb,
                    &mut cache.d_x_unused[..batch * f_dim],
                );
            }
            _ => unreachable!("DenseEmbedKind and DenseEmbedGrads variant mismatch"),
        }
    }
}

/// Configuration for [`JointDenseMafRqs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JointDenseMafRqsConfig {
    /// Hidden width of the 2-layer dense MLP (ignored in `PositionLinear` mode).
    pub dense_hidden_dim: usize,
    /// Learned dense embedding dimension concatenated onto `s_base`.
    pub embed_dim: usize,
    /// Number of alternating MADE-RQS blocks.
    pub n_blocks: usize,
    /// Number of RQS spline bins per coordinate (`2..=16`).
    pub n_bins: usize,
    /// Spline domain bound `[-bound, bound]`.
    pub bound: f64,
    /// Optional Student-$t$ base degrees of freedom (ignored when `n_base_components >= 2`).
    pub base_df: Option<f64>,
    /// Number of latent base components (`1` = unimodal, `2..=12` = conditional diagonal GMM base).
    pub n_base_components: usize,
    /// Flow MADE hidden width.
    pub flow_hidden_dim: usize,
    /// Maximum training epochs.
    pub max_epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Peak `AdamW` learning rate.
    pub learning_rate: f64,
    /// Weight decay coefficient.
    pub weight_decay: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for JointDenseMafRqsConfig {
    fn default() -> Self {
        Self {
            dense_hidden_dim: 32,
            embed_dim: 16,
            n_blocks: 4,
            n_bins: 12,
            bound: 5.0,
            base_df: Some(7.0),
            n_base_components: 1,
            flow_hidden_dim: 48,
            max_epochs: 95,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 5e-3,
            seed: 42,
        }
    }
}

/// End-to-end jointly trained [`DenseEmbeddingNet`] + [`MafRqsStack`] (with optional
/// `ConditionalGmmBase`) density head.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointDenseMafRqs {
    base_summary_dim: usize,
    dim: usize,
    base_df: Option<f64>,
    #[serde(default)]
    base_gmm: Option<ConditionalGmmBase>,
    encoder: DenseEmbeddingNet,
    flow: MafRqsStack,
}

impl JointDenseMafRqs {
    /// Fit a [`JointDenseMafRqs`] end-to-end on raw training dense observations `tr_y [n_train, d_y]`,
    /// active columns `active_cols` (empty => all `0..d_y`), frozen baseline summaries `tr_base_s`,
    /// and whitened parameters `tr_u`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid inputs or if `> 1%` of Adam steps are skipped.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn fit(
        tr_y: &[f64],
        d_y: usize,
        active_cols: &[usize],
        tr_base_s: &[f64],
        tr_u: &[f64],
        n_train: usize,
        base_summary_dim: usize,
        dim: usize,
        cfg: &JointDenseMafRqsConfig,
    ) -> Result<Self, SbiError> {
        if n_train < 2 || d_y == 0 || dim == 0 || dim > MAF_RQS_MAX_AUTO_DIM {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "JointDenseMafRqs requires n_train >= 2, d_y > 0, and 1 <= dim <= {MAF_RQS_MAX_AUTO_DIM}"
                ),
            });
        }
        if tr_y.len() != n_train * d_y
            || tr_base_s.len() != n_train * base_summary_dim
            || tr_u.len() != n_train * dim
        {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: tr_u.len(),
            });
        }
        if let Some(df) = cfg.base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("JointDenseMafRqs base_df must be finite > 0, got {df}"),
            });
        }

        let cols: Vec<usize> = if active_cols.is_empty() {
            (0..d_y).collect()
        } else {
            active_cols.to_vec()
        };

        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x4A44_4D46, 0);
        let encoder = DenseEmbeddingNet::new_from_train(
            tr_y,
            n_train,
            d_y,
            cols,
            cfg.dense_hidden_dim.max(16),
            cfg.embed_dim.max(4),
            &mut rng,
        );
        let joint_s_dim = base_summary_dim + encoder.embed_dim();
        let base_gmm = if cfg.n_base_components >= 2 {
            let gmm_h = (cfg.flow_hidden_dim / 2).clamp(24, 48);
            Some(ConditionalGmmBase::new(
                joint_s_dim,
                dim,
                cfg.n_base_components,
                gmm_h,
                cfg.base_df,
                &mut rng,
            )?)
        } else {
            None
        };
        let eff_flow_h = cfg.flow_hidden_dim.max(4 * dim);
        let flow = MafRqsStack::new(
            dim,
            joint_s_dim,
            cfg.n_blocks,
            cfg.n_bins,
            cfg.bound,
            eff_flow_h,
            &mut rng,
        )?;
        let masks = MadeMasks::build(
            dim,
            joint_s_dim,
            eff_flow_h,
            crate::nn::rqs_params_per_dim(cfg.n_bins),
        );

        let mut model = Self {
            base_summary_dim,
            dim,
            base_df: cfg.base_df,
            base_gmm,
            encoder,
            flow,
        };

        let (mut tr_idx, es_idx) = build_internal_split(n_train, &mut rng);
        let batch_size = cfg.batch_size.clamp(8, tr_idx.len().max(1));
        let max_epochs = cfg.max_epochs.max(1);
        let patience = (max_epochs / 5).clamp(10, 20);
        let reg_epochs = (max_epochs / 4).max(1);

        let gmm_params = model
            .base_gmm
            .as_ref()
            .map_or(0, ConditionalGmmBase::param_count);
        let total_params = model.encoder.param_count() + gmm_params + model.flow.param_count();
        let mut adam = AdamState::new(total_params);
        let mut enc_grads = DenseEmbedGrads::zeros_like(&model.encoder);
        let mut gmm_grads = model
            .base_gmm
            .as_ref()
            .map(ConditionalGmmGrads::zeros_like);
        let mut gmm_ws = ConditionalGmmWorkspace::default();
        let mut flow_grads = MafRqsStackGrads::zeros_like(&model.flow);
        let mut enc_cache = DenseEmbedCache::default();
        let mut flow_ws = MafRqsStackWorkspace::new(&model.flow);

        let e_dim = model.encoder.embed_dim();
        let mut y_batch = vec![0.0; batch_size * d_y];
        let mut embed_batch = vec![0.0; batch_size * e_dim];
        let mut joint_s_batch = vec![0.0; batch_size * joint_s_dim];
        let mut u_batch = vec![0.0; batch_size * dim];
        let mut z_batch = vec![0.0; batch_size * dim];
        let mut ld_batch = vec![0.0; batch_size];
        let mut d_z_batch = vec![0.0; batch_size * dim];
        let mut d_ld_batch = vec![0.0; batch_size];
        let mut d_u_unused = vec![0.0; batch_size * dim];
        let mut d_joint_s = vec![0.0; batch_size * joint_s_dim];
        let mut d_embed = vec![0.0; batch_size * e_dim];

        let mut best_params = Vec::with_capacity(total_params);
        model.encoder.append_params(&mut best_params);
        if let Some(g) = &model.base_gmm {
            g.append_params(&mut best_params);
        }
        model.flow.append_params(&mut best_params);
        let mut best_es_nll = if es_idx.is_empty() {
            f64::INFINITY
        } else {
            model.mean_nll_subset(tr_y, tr_base_s, tr_u, &es_idx)
        };
        let mut epochs_no_improve = 0_usize;
        let mut total_steps = 0_usize;
        let mut skipped_steps = 0_usize;

        for epoch in 0..max_epochs {
            shuffle_indices(&mut tr_idx, &mut rng);
            let lr = warmup_cosine_lr(epoch, max_epochs, cfg.learning_rate);
            let usage_beta = if epoch < reg_epochs {
                GMM_USAGE_REG_INIT * (1.0 - (epoch as f64) / (reg_epochs as f64))
            } else {
                0.0
            };

            for chunk in tr_idx.chunks(batch_size) {
                let b_len = chunk.len();
                for (b, &idx) in chunk.iter().enumerate() {
                    y_batch[b * d_y..(b + 1) * d_y]
                        .copy_from_slice(&tr_y[idx * d_y..(idx + 1) * d_y]);
                    u_batch[b * dim..(b + 1) * dim]
                        .copy_from_slice(&tr_u[idx * dim..(idx + 1) * dim]);
                }

                model.encoder.forward_batch_cached(
                    &y_batch[..b_len * d_y],
                    b_len,
                    &mut embed_batch[..b_len * e_dim],
                    &mut enc_cache,
                );

                for (b, &idx) in chunk.iter().enumerate() {
                    let dst = &mut joint_s_batch[b * joint_s_dim..(b + 1) * joint_s_dim];
                    dst[..base_summary_dim].copy_from_slice(
                        &tr_base_s[idx * base_summary_dim..(idx + 1) * base_summary_dim],
                    );
                    dst[base_summary_dim..joint_s_dim]
                        .copy_from_slice(&embed_batch[b * e_dim..(b + 1) * e_dim]);
                }

                model.flow.forward_batch_cached(
                    &u_batch[..b_len * dim],
                    &joint_s_batch[..b_len * joint_s_dim],
                    b_len,
                    &mut z_batch[..b_len * dim],
                    &mut ld_batch[..b_len],
                    &mut flow_ws,
                );

                let inv_b = 1.0 / (b_len as f64);
                for b in 0..b_len {
                    d_ld_batch[b] = -inv_b;
                }
                d_joint_s[..b_len * joint_s_dim].fill(0.0);

                if let (Some(gmm), Some(gg)) = (&model.base_gmm, &mut gmm_grads) {
                    gg.zero();
                    let _ = gmm.forward_backward_batch_accum(
                        &z_batch[..b_len * dim],
                        &joint_s_batch[..b_len * joint_s_dim],
                        b_len,
                        usage_beta,
                        &mut gmm_ws,
                        gg,
                        &mut d_z_batch[..b_len * dim],
                        Some(&mut d_joint_s[..b_len * joint_s_dim]),
                    );
                } else {
                    let d_f = dim as f64;
                    for b in 0..b_len {
                        let z = &z_batch[b * dim..(b + 1) * dim];
                        let dz = &mut d_z_batch[b * dim..(b + 1) * dim];
                        let coeff = match model.base_df {
                            Some(df) => {
                                let sq: f64 = z.iter().map(|&v| v * v).sum();
                                inv_b * (df + d_f) / (df + sq)
                            }
                            None => inv_b,
                        };
                        for j in 0..dim {
                            dz[j] = coeff * z[j];
                        }
                    }
                }

                flow_grads.zero();
                model.flow.backward_batch_accum(
                    &d_z_batch[..b_len * dim],
                    &d_ld_batch[..b_len],
                    b_len,
                    &masks,
                    &mut flow_ws,
                    &mut flow_grads,
                    &mut d_u_unused[..b_len * dim],
                    Some(&mut d_joint_s[..b_len * joint_s_dim]),
                );

                for b in 0..b_len {
                    d_embed[b * e_dim..(b + 1) * e_dim].copy_from_slice(
                        &d_joint_s[b * joint_s_dim + base_summary_dim..(b + 1) * joint_s_dim],
                    );
                }
                enc_grads.zero();
                model.encoder.backward_batch_accum(
                    b_len,
                    &d_embed[..b_len * e_dim],
                    &mut enc_cache,
                    &mut enc_grads,
                );

                total_steps += 1;
                let g_sq = enc_grads.grad_sq_norm()
                    + gmm_grads
                        .as_ref()
                        .map_or(0.0, ConditionalGmmGrads::grad_sq_norm)
                    + flow_grads.grad_sq_norm();
                if let Some(step) = adam.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                    let mut off = 0;
                    model
                        .encoder
                        .adam_step(&enc_grads, &mut adam, &mut off, step);
                    if let (Some(gmm), Some(gg)) = (&mut model.base_gmm, &gmm_grads) {
                        gmm.adam_step(gg, &mut adam, &mut off, step);
                    }
                    model
                        .flow
                        .adam_step(&flow_grads, &mut adam, &mut off, step, &masks);
                } else {
                    skipped_steps += 1;
                }
            }

            if !es_idx.is_empty() {
                let nll = model.mean_nll_subset(tr_y, tr_base_s, tr_u, &es_idx);
                if nll.is_finite() && nll < best_es_nll - 1e-5 {
                    best_es_nll = nll;
                    best_params.clear();
                    model.encoder.append_params(&mut best_params);
                    if let Some(g) = &model.base_gmm {
                        g.append_params(&mut best_params);
                    }
                    model.flow.append_params(&mut best_params);
                    epochs_no_improve = 0;
                } else {
                    epochs_no_improve += 1;
                    if epochs_no_improve >= patience {
                        break;
                    }
                }
            }
        }

        if total_steps > 0 && skipped_steps * 100 > total_steps {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "JointDenseMafRqs skipped {skipped_steps}/{total_steps} (>1%) Adam steps"
                ),
            });
        }

        if !es_idx.is_empty() {
            let mut off = 0;
            model.encoder.load_params(&best_params, &mut off);
            if let Some(g) = &mut model.base_gmm {
                g.load_params(&best_params, &mut off);
            }
            model.flow.load_params(&best_params, &mut off);
        }
        Ok(model)
    }

    /// Build the joint summary `[base_summary, dense_embed(y)]` for one dense observation.
    #[must_use]
    pub fn build_joint_summary(&self, base_summary: &[f64], y: &[f64]) -> Vec<f64> {
        let e_dim = self.encoder.embed_dim();
        let mut joint = Vec::with_capacity(self.base_summary_dim + e_dim);
        joint.extend_from_slice(base_summary);
        let start = joint.len();
        joint.resize(start + e_dim, 0.0);
        self.encoder
            .encode_single(y, &mut joint[start..start + e_dim]);
        joint
    }

    /// Precompute raw conditional GMM base parameters from a cached `joint_summary`.
    pub(crate) fn eval_base_raw_from_joint(&self, joint_summary: &[f64]) -> Option<Vec<f64>> {
        self.base_gmm
            .as_ref()
            .map(|g| g.eval_raw_single(joint_summary))
    }

    fn base_log_prob_unimodal(&self, z: &[f64]) -> f64 {
        match self.base_df {
            Some(df) => log_pdf_standard_t(z, df),
            None => log_pdf_standard_normal(z),
        }
    }

    fn mean_nll_subset(
        &self,
        all_y: &[f64],
        all_base_s: &[f64],
        all_u: &[f64],
        indices: &[usize],
    ) -> f64 {
        let n = indices.len();
        if n == 0 {
            return f64::INFINITY;
        }
        let d = self.dim;
        let d_y = self.encoder.d_y;
        let joint_s_dim = self.base_summary_dim + self.encoder.embed_dim();
        let mut joint_ss = vec![0.0; n * joint_s_dim];
        let mut us = vec![0.0; n * d];
        for (i, &idx) in indices.iter().enumerate() {
            let js = self.build_joint_summary(
                &all_base_s[idx * self.base_summary_dim..(idx + 1) * self.base_summary_dim],
                &all_y[idx * d_y..(idx + 1) * d_y],
            );
            joint_ss[i * joint_s_dim..(i + 1) * joint_s_dim].copy_from_slice(&js);
            us[i * d..(i + 1) * d].copy_from_slice(&all_u[idx * d..(idx + 1) * d]);
        }
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow.forward_batch(&us, &joint_ss, n, &mut zs, &mut lds);
        let mut nll = 0.0;
        if let Some(gmm) = &self.base_gmm {
            let mut blps = vec![0.0; n];
            gmm.log_prob_pairs_batch(&zs, &joint_ss, n, &mut blps);
            for i in 0..n {
                nll -= blps[i] + lds[i];
            }
        } else {
            for i in 0..n {
                nll -= self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
        nll / (n as f64)
    }

    /// Evaluate batched `log q_u(u_i | (base_s_i, y_i))` across a dense split (Selection).
    pub(crate) fn log_prob_u_dense_split(
        &self,
        us: &[f64],
        base_ss: &[f64],
        ys: &[f64],
        n: usize,
        out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let d_y = self.encoder.d_y;
        let joint_s_dim = self.base_summary_dim + self.encoder.embed_dim();
        let mut joint_ss = vec![0.0; n * joint_s_dim];
        for i in 0..n {
            let js = self.build_joint_summary(
                &base_ss[i * self.base_summary_dim..(i + 1) * self.base_summary_dim],
                &ys[i * d_y..(i + 1) * d_y],
            );
            joint_ss[i * joint_s_dim..(i + 1) * joint_s_dim].copy_from_slice(&js);
        }
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow.forward_batch(us, &joint_ss, n, &mut zs, &mut lds);
        if let Some(gmm) = &self.base_gmm {
            let mut blps = vec![0.0; n];
            gmm.log_prob_pairs_batch(&zs, &joint_ss, n, &mut blps);
            for i in 0..n {
                out[i] = blps[i] + lds[i];
            }
        } else {
            for i in 0..n {
                out[i] = self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
    }

    /// Evaluate exact `log q_u(u | joint_summary)` from a cached joint summary.
    #[must_use]
    pub fn log_prob_u_from_joint(&self, u: &[f64], joint_summary: &[f64]) -> f64 {
        let mut z = vec![0.0; self.dim];
        let ld = self.flow.forward_single(u, joint_summary, &mut z);
        let blp = if let Some(gmm) = &self.base_gmm {
            let raw = gmm.eval_raw_single(joint_summary);
            gmm.log_prob_from_raw(&z, &raw)
        } else {
            self.base_log_prob_unimodal(&z)
        };
        blp + ld
    }

    /// Batched exact `log q_u(u_i | joint_summary)` for `n` points sharing a cached joint summary.
    pub fn log_prob_u_batch_from_joint(
        &self,
        us: &[f64],
        joint_summary: &[f64],
        n: usize,
        out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow
            .forward_batch_const_cond(us, joint_summary, n, &mut zs, &mut lds);
        if let Some(gmm) = &self.base_gmm {
            let raw = gmm.eval_raw_single(joint_summary);
            for i in 0..n {
                out[i] = gmm.log_prob_from_raw(&zs[i * d..(i + 1) * d], &raw) + lds[i];
            }
        } else {
            for i in 0..n {
                out[i] = self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
    }

    /// Draw a single base noise vector `z` in deterministic RNG order (using precomputed `base_raw`
    /// when `base_gmm` is active).
    pub(crate) fn sample_base_z_with_raw(
        &self,
        base_raw: Option<&[f64]>,
        rng: &mut Substream,
        out: &mut [f64],
    ) {
        if let (Some(gmm), Some(raw)) = (&self.base_gmm, base_raw) {
            gmm.sample_z_from_raw(raw, rng, out);
        } else {
            match self.base_df {
                Some(df) => sample_standard_t(df, rng, out),
                None => {
                    for zi in out.iter_mut() {
                        *zi = rng.normal_f64();
                    }
                }
            }
        }
    }

    /// Batched exact inverse `z_i -> u_i` for `n` base draws sharing a cached joint summary.
    pub(crate) fn sample_u_batch_from_joint(
        &self,
        zs: &[f64],
        joint_summary: &[f64],
        n: usize,
        u_out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let mut lds = vec![0.0; n];
        self.flow
            .inverse_batch_const_cond(zs, joint_summary, n, u_out, &mut lds);
    }

    /// Single-point exact sample `u ~ q_u(. | joint_summary)`.
    #[must_use]
    pub fn sample_u_from_joint(&self, joint_summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        let raw = self.eval_base_raw_from_joint(joint_summary);
        self.sample_base_z_with_raw(raw.as_deref(), rng, &mut z);
        let mut u = vec![0.0; self.dim];
        let _ = self.flow.inverse_single(&z, joint_summary, &mut u);
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_embedding_net_mlp_and_position_linear_match_finite_diff_grads() {
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4A44_0001, 0);
        for (d_y, active_cols) in [(12_usize, vec![1, 4, 7, 10]), (32_usize, (0..32).collect())] {
            let n_train = 40;
            let mut tr_y = vec![0.0; n_train * d_y];
            for v in &mut tr_y {
                *v = rng.normal_f64();
            }
            let enc = DenseEmbeddingNet::new_from_train(
                &tr_y,
                n_train,
                d_y,
                active_cols,
                16,
                6,
                &mut rng,
            );
            let batch = 4;
            let ys_b = &tr_y[..batch * d_y];
            let weights: Vec<f64> = (0..batch * 6).map(|i| 0.2 * ((i as f64) - 8.0)).collect();
            let mut cache = DenseEmbedCache::default();
            let mut grads = DenseEmbedGrads::zeros_like(&enc);
            let mut out = vec![0.0; batch * 6];
            enc.forward_batch_cached(ys_b, batch, &mut out, &mut cache);
            enc.backward_batch_accum(batch, &weights, &mut cache, &mut grads);

            let mut analytic = Vec::new();
            match &grads {
                DenseEmbedGrads::NonlinearMlp {
                    gw0,
                    gb0,
                    gw1,
                    gb1,
                    gw2,
                    gb2,
                } => {
                    for s in [gw0, gb0, gw1, gb1, gw2, gb2] {
                        analytic.extend_from_slice(s);
                    }
                }
                DenseEmbedGrads::PositionLinear { gw, gb } => {
                    analytic.extend_from_slice(gw);
                    analytic.extend_from_slice(gb);
                }
            }
            let mut params = Vec::new();
            enc.append_params(&mut params);
            assert_eq!(params.len(), analytic.len());

            let eval_loss = |p: &[f64]| -> f64 {
                let mut e = enc.clone();
                let mut off = 0;
                e.load_params(p, &mut off);
                let mut c = DenseEmbedCache::default();
                let mut o = vec![0.0; batch * 6];
                e.forward_batch_cached(ys_b, batch, &mut o, &mut c);
                o.iter().zip(&weights).map(|(&a, &b)| a * b).sum()
            };
            let eps = 1e-6;
            for idx in (0..params.len()).step_by(7) {
                let mut pp = params.clone();
                let mut pm = params.clone();
                pp[idx] += eps;
                pm[idx] -= eps;
                let fd = (eval_loss(&pp) - eval_loss(&pm)) / (2.0 * eps);
                assert!(
                    (fd - analytic[idx]).abs() < 1e-5,
                    "d_y={d_y} grad[{idx}] mismatch: analytic={} fd={fd}",
                    analytic[idx]
                );
            }
        }
    }
}
