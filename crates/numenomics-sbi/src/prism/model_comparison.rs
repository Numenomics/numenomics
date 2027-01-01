//! Native calibrated amortized Bayesian model comparison & Bayes factor engine
//! ([`PrismModelComparison`]) matching `prism_wave2b_leaps_spec.md` (v2) and
//! `NumenomicsPlan.SbiAdvancedRef`.
//!
//! Architecture & statistical safeguards:
//! - Strict 3-way disjoint split (`Train` / `Sel` / `Cal`) stratified across `K >= 2` models.
//! - Schema-aware [`PrismEncoder`] fitted strictly on `Train` (dense, exchangeable set, nested set,
//!   or 1D sequence observations).
//! - 2-member classifier portfolio (`L2-Multinomial-Logistic` + 2-layer `SiLU` `ResMlp`) trained on
//!   `Train`, with temperature scaling and convex simplex stacking fitted strictly on `Sel`.
//! - Prior-adjusted log Bayes factors computed from **unclipped** log-posterior probabilities:
//!   `log BF_{ij}(y) = log p_hat_i(y) - log p_hat_j(y) - log rho_i + log rho_j`.
//! - Frozen-before-`Cal` per-model conformal all-OOD abstention gate:
//!   - Nonconformity score `A_k(y)` (whitened Mahalanobis L2 distance to model `k`'s `Train_k`
//!     summary distribution) is fitted and frozen strictly on `Train_k` BEFORE touching `Cal_k`.
//!   - Exact finite-sample conformal p-value `p_k(y) = (1 + #{i in Cal_k : A_k(y_i) >= A_k(y)}) / (n_k + 1)`.
//!   - Union-null all-OOD p-value `p_union(y) = max_k p_k(y)` (`ModelComparisonVerdict::OodAbstain`
//!     when `p_union(y) < alpha_ood`, suppressing actionable Bayes factors), plus continuous OOD
//!     score `1.0 - p_union(y)` for Track D/7 AUROC/AUPRC evaluation.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::log_sum_exp;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{AdamState, AdamStep, Linear, shuffle_indices, silu, silu_deriv};
use crate::prism::encoder::{ObservationSchema, PrismEncoder};

/// Minimum display floor (`1e-6`) for probability simplex guarding without distorting raw log-BFs.
const DISPLAY_PROB_FLOOR: f64 = 1e-6;

/// Configuration for [`PrismModelComparison`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelComparisonConfig {
    /// Significance level `alpha_ood in (0, 1)` for the frozen conformal all-OOD abstention gate.
    pub alpha_ood: f64,
    /// Hidden width of the nonlinear `ResMlp` classifier member.
    pub hidden_dim: usize,
    /// Maximum training epochs per neural classifier member.
    pub max_epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Peak `AdamW` learning rate.
    pub learning_rate: f64,
    /// L2 weight decay coefficient.
    pub weight_decay: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for ModelComparisonConfig {
    fn default() -> Self {
        Self {
            alpha_ood: 0.05,
            hidden_dim: 48,
            max_epochs: 80,
            batch_size: 64,
            learning_rate: 5e-3,
            weight_decay: 1e-2,
            seed: 42,
        }
    }
}

/// Decision emitted by [`PrismModelComparison::evaluate_dense`] / [`PrismModelComparison::evaluate_ragged`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelComparisonVerdict {
    /// Observation is consistent with at least one candidate model (`max_k p_k >= alpha_ood`).
    Accepted {
        /// MAP model index `0..K`.
        best_model: usize,
    },
    /// All candidate models rejected at `alpha_ood` (`max_k p_k < alpha_ood`); Bayes factors suppressed.
    OodAbstain,
}

/// Complete calibrated model-comparison prediction for one observed dataset `y_obs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelComparisonPrediction {
    /// Final verdict (`Accepted` or `OodAbstain`).
    pub verdict: ModelComparisonVerdict,
    /// Calibrated unclipped log posterior probabilities `[K]` (under training sampling priors `rho`).
    pub log_probs: Vec<f64>,
    /// Display-safe posterior probabilities `[K]` summing to `1.0`.
    pub probs: Vec<f64>,
    /// Pairwise prior-adjusted log Bayes factor matrix `[K * K]` (`log_bf[i * K + j] = log BF_{ij}`),
    /// or `None` when `verdict == ModelComparisonVerdict::OodAbstain`.
    pub log_bayes_factors: Option<Vec<f64>>,
    /// Per-model finite-sample conformal p-values `[K]`.
    pub conformal_p_values: Vec<f64>,
    /// Union-null conformal p-value `max_k p_k(y)`.
    pub union_p_value: f64,
    /// Continuous OOD score `1.0 - max_k p_k(y)` (higher = more out-of-distribution).
    pub ood_score: f64,
}

/// Frozen per-model summary-space nonconformity scorer + sorted `Cal_k` reference scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct FrozenModelOodCalibrator {
    mean: Vec<f64>,
    inv_var: Vec<f64>,
    sorted_cal_scores: Vec<f64>,
}

impl FrozenModelOodCalibrator {
    fn fit_frozen(train_s: &[f64], n_tr: usize, cal_s: &[f64], n_cal: usize, s_dim: usize) -> Self {
        let mut mean = vec![0.0; s_dim];
        if n_tr > 0 {
            let inv_n = 1.0 / (n_tr as f64);
            for i in 0..n_tr {
                for j in 0..s_dim {
                    mean[j] += train_s[i * s_dim + j] * inv_n;
                }
            }
        }
        let mut inv_var = vec![1.0; s_dim];
        if n_tr > 1 {
            let inv_df = 1.0 / ((n_tr - 1) as f64);
            for j in 0..s_dim {
                let mut ss = 0.0;
                for i in 0..n_tr {
                    let d = train_s[i * s_dim + j] - mean[j];
                    ss += d * d;
                }
                // Shrink toward isotropic unit variance for small-sample stability
                let v = (ss * inv_df).max(1e-4) + 1e-3;
                inv_var[j] = 1.0 / v;
            }
        }
        let mut cal_scores = Vec::with_capacity(n_cal);
        for i in 0..n_cal {
            cal_scores.push(Self::score_with(
                &mean,
                &inv_var,
                &cal_s[i * s_dim..(i + 1) * s_dim],
            ));
        }
        cal_scores.sort_by(f64::total_cmp);
        Self {
            mean,
            inv_var,
            sorted_cal_scores: cal_scores,
        }
    }

    #[inline]
    fn score_with(mean: &[f64], inv_var: &[f64], s: &[f64]) -> f64 {
        let mut acc = 0.0;
        let d = mean.len().max(1) as f64;
        for j in 0..mean.len() {
            let diff = s[j] - mean[j];
            acc += diff * diff * inv_var[j];
        }
        acc / d
    }

    #[inline]
    fn score(&self, s: &[f64]) -> f64 {
        Self::score_with(&self.mean, &self.inv_var, s)
    }

    /// Exact finite-sample conformal p-value `(1 + #{i in Cal_k : A_k(y_i) >= A_k(y)}) / (n_k + 1)`.
    #[inline]
    fn conformal_p_value(&self, s: &[f64]) -> f64 {
        let n = self.sorted_cal_scores.len();
        if n == 0 {
            return 1.0;
        }
        let a = self.score(s);
        let first_ge = self.sorted_cal_scores.partition_point(|&v| v < a);
        let count_ge = n - first_ge;
        ((1 + count_ge) as f64) / ((n + 1) as f64)
    }
}

/// 2-layer `SiLU` residual MLP classifier head in summary space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ResMlpClassifier {
    l0: Linear,
    l1: Linear,
    l2: Linear,
    in_dim: usize,
    hidden_dim: usize,
    n_models: usize,
}

impl ResMlpClassifier {
    fn new(in_dim: usize, hidden_dim: usize, n_models: usize, rng: &mut Substream) -> Self {
        Self {
            l0: Linear::new_xavier(in_dim, hidden_dim, 1.0, rng),
            l1: Linear::new_xavier(hidden_dim, hidden_dim, 0.5, rng),
            l2: Linear::new_xavier(hidden_dim, n_models, 0.1, rng),
            in_dim,
            hidden_dim,
            n_models,
        }
    }

    fn logits(&self, s: &[f64]) -> Vec<f64> {
        let h = self.hidden_dim;
        let mut z0 = vec![0.0; h];
        let mut h0 = vec![0.0; h];
        self.l0.forward(s, &mut z0);
        for i in 0..h {
            h0[i] = silu(z0[i]);
        }
        let mut z1 = vec![0.0; h];
        let mut h1 = vec![0.0; h];
        self.l1.forward(&h0, &mut z1);
        for i in 0..h {
            h1[i] = silu(z1[i]) + h0[i];
        }
        let mut out = vec![0.0; self.n_models];
        self.l2.forward(&h1, &mut out);
        out
    }

    #[allow(clippy::too_many_lines)]
    fn fit(
        train_s: &[f64],
        train_labels: &[usize],
        n_tr: usize,
        in_dim: usize,
        n_models: usize,
        cfg: &ModelComparisonConfig,
        seed_offset: u64,
    ) -> Self {
        let mut rng = Substream::new(
            cfg.seed.wrapping_add(seed_offset),
            PhaseDomain::Pilot,
            0x4D43_4D4C,
            0,
        );
        let h = cfg.hidden_dim.clamp(16, 128);
        let mut model = Self::new(in_dim, h, n_models, &mut rng);
        let n_params = model.l0.param_count() + model.l1.param_count() + model.l2.param_count();
        let mut adam = AdamState::new(n_params);

        let mut order: Vec<usize> = (0..n_tr).collect();
        let bs_max = cfg.batch_size.clamp(16, n_tr.max(16));
        let epochs = cfg.max_epochs.max(10);

        let mut gw0 = vec![0.0; model.l0.w.len()];
        let mut gb0 = vec![0.0; model.l0.b.len()];
        let mut gw1 = vec![0.0; model.l1.w.len()];
        let mut gb1 = vec![0.0; model.l1.b.len()];
        let mut gw2 = vec![0.0; model.l2.w.len()];
        let mut gb2 = vec![0.0; model.l2.b.len()];

        let mut step_idx = 0_usize;
        for epoch in 0..epochs {
            shuffle_indices(&mut order, &mut rng);
            let prog = (epoch as f64) / (epochs as f64);
            let lr = cfg.learning_rate
                * (0.05 + 0.95 * 0.5 * (1.0 + (core::f64::consts::PI * prog).cos()));

            let mut start = 0;
            while start < n_tr {
                let end = (start + bs_max).min(n_tr);
                let bs = end - start;
                let inv_b = 1.0 / (bs as f64);

                gw0.fill(0.0);
                gb0.fill(0.0);
                gw1.fill(0.0);
                gb1.fill(0.0);
                gw2.fill(0.0);
                gb2.fill(0.0);

                let mut s_b = vec![0.0; bs * in_dim];
                let mut z0 = vec![0.0; bs * h];
                let mut h0 = vec![0.0; bs * h];
                let mut z1 = vec![0.0; bs * h];
                let mut h1 = vec![0.0; bs * h];
                let mut logits = vec![0.0; bs * n_models];
                let mut d_logits = vec![0.0; bs * n_models];

                for (bi, &idx) in order[start..end].iter().enumerate() {
                    s_b[bi * in_dim..(bi + 1) * in_dim]
                        .copy_from_slice(&train_s[idx * in_dim..(idx + 1) * in_dim]);
                }
                model.l0.forward_batch(&s_b, bs, &mut z0);
                for i in 0..(bs * h) {
                    h0[i] = silu(z0[i]);
                }
                model.l1.forward_batch(&h0, bs, &mut z1);
                for i in 0..(bs * h) {
                    h1[i] = silu(z1[i]) + h0[i];
                }
                model.l2.forward_batch(&h1, bs, &mut logits);

                for (bi, &idx) in order[start..end].iter().enumerate() {
                    let y = train_labels[idx];
                    let row = &logits[bi * n_models..(bi + 1) * n_models];
                    let lse = log_sum_exp(row);
                    let d_row = &mut d_logits[bi * n_models..(bi + 1) * n_models];
                    for k in 0..n_models {
                        let pk = (row[k] - lse).exp();
                        d_row[k] = (pk - if k == y { 1.0 } else { 0.0 }) * inv_b;
                    }
                }

                let mut d_h1 = vec![0.0; bs * h];
                let mut d_z1 = vec![0.0; bs * h];
                let mut d_h0 = vec![0.0; bs * h];
                let mut d_z0 = vec![0.0; bs * h];
                let mut d_s = vec![0.0; bs * in_dim];

                model
                    .l2
                    .backward_batch(&h1, &d_logits, bs, &mut gw2, &mut gb2, &mut d_h1);
                for i in 0..(bs * h) {
                    d_z1[i] = d_h1[i] * silu_deriv(z1[i]);
                }
                model
                    .l1
                    .backward_batch(&h0, &d_z1, bs, &mut gw1, &mut gb1, &mut d_h0);
                for i in 0..(bs * h) {
                    d_z0[i] = (d_h0[i] + d_h1[i]) * silu_deriv(z0[i]);
                }
                model
                    .l0
                    .backward_batch(&s_b, &d_z0, bs, &mut gw0, &mut gb0, &mut d_s);

                step_idx += 1;
                let t_i = i32::try_from(step_idx).unwrap_or(i32::MAX);
                let step = AdamStep {
                    lr,
                    weight_decay: cfg.weight_decay,
                    clip_scale: 1.0,
                    bc1: 1.0 - 0.9_f64.powi(t_i),
                    bc2: 1.0 - 0.999_f64.powi(t_i),
                };
                let mut off = 0;
                model.l0.adam_step(&gw0, &gb0, &mut adam, &mut off, step);
                model.l1.adam_step(&gw1, &gb1, &mut adam, &mut off, step);
                model.l2.adam_step(&gw2, &gb2, &mut adam, &mut off, step);
                start = end;
            }
        }
        model
    }
}

/// Linear L2-regularized multinomial logistic regression member.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LinearLogisticClassifier {
    head: Linear,
    in_dim: usize,
    n_models: usize,
}

impl LinearLogisticClassifier {
    fn logits(&self, s: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_models];
        self.head.forward(s, &mut out);
        out
    }

    #[allow(clippy::too_many_lines)]
    fn fit(
        train_s: &[f64],
        train_labels: &[usize],
        n_tr: usize,
        in_dim: usize,
        n_models: usize,
        cfg: &ModelComparisonConfig,
    ) -> Self {
        let mut rng = Substream::new(
            cfg.seed.wrapping_add(17),
            PhaseDomain::Pilot,
            0x4D43_4C47,
            0,
        );
        let mut head = Linear::new_zeros(in_dim, n_models);
        let mut adam = AdamState::new(head.param_count());
        let mut order: Vec<usize> = (0..n_tr).collect();
        let bs_max = cfg.batch_size.clamp(16, n_tr.max(16));
        let epochs = cfg.max_epochs.max(20);
        let mut gw = vec![0.0; head.w.len()];
        let mut gb = vec![0.0; head.b.len()];
        let mut step_idx = 0_usize;

        for epoch in 0..epochs {
            shuffle_indices(&mut order, &mut rng);
            let prog = (epoch as f64) / (epochs as f64);
            let lr = (2.0 * cfg.learning_rate)
                * (0.05 + 0.95 * 0.5 * (1.0 + (core::f64::consts::PI * prog).cos()));
            let mut start = 0;
            while start < n_tr {
                let end = (start + bs_max).min(n_tr);
                let bs = end - start;
                let inv_b = 1.0 / (bs as f64);
                gw.fill(0.0);
                gb.fill(0.0);
                let mut s_b = vec![0.0; bs * in_dim];
                let mut logits = vec![0.0; bs * n_models];
                let mut d_logits = vec![0.0; bs * n_models];
                let mut d_s = vec![0.0; bs * in_dim];
                for (bi, &idx) in order[start..end].iter().enumerate() {
                    s_b[bi * in_dim..(bi + 1) * in_dim]
                        .copy_from_slice(&train_s[idx * in_dim..(idx + 1) * in_dim]);
                }
                head.forward_batch(&s_b, bs, &mut logits);
                for (bi, &idx) in order[start..end].iter().enumerate() {
                    let y = train_labels[idx];
                    let row = &logits[bi * n_models..(bi + 1) * n_models];
                    let lse = log_sum_exp(row);
                    let d_row = &mut d_logits[bi * n_models..(bi + 1) * n_models];
                    for k in 0..n_models {
                        let pk = (row[k] - lse).exp();
                        d_row[k] = (pk - if k == y { 1.0 } else { 0.0 }) * inv_b;
                    }
                }
                head.backward_batch(&s_b, &d_logits, bs, &mut gw, &mut gb, &mut d_s);
                step_idx += 1;
                let t_i = i32::try_from(step_idx).unwrap_or(i32::MAX);
                let step = AdamStep {
                    lr,
                    weight_decay: cfg.weight_decay.max(1e-2),
                    clip_scale: 1.0,
                    bc1: 1.0 - 0.9_f64.powi(t_i),
                    bc2: 1.0 - 0.999_f64.powi(t_i),
                };
                let mut off = 0;
                head.adam_step(&gw, &gb, &mut adam, &mut off, step);
                start = end;
            }
        }
        Self {
            head,
            in_dim,
            n_models,
        }
    }
}

/// Fitted native Rust amortized model-comparison & Bayes factor artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismModelComparison {
    encoder: PrismEncoder,
    n_models: usize,
    /// Effective training classification sampling priors `rho_k > 0`, summing to `1.0`.
    training_priors: Vec<f64>,
    logistic: LinearLogisticClassifier,
    mlp: ResMlpClassifier,
    /// `Sel`-fitted temperature scaling factor `T > 0` for logistic member.
    temp_logistic: f64,
    /// `Sel`-fitted temperature scaling factor `T > 0` for MLP member.
    temp_mlp: f64,
    /// `Sel`-fitted convex ensemble weight on `mlp` (`1 - w_mlp` on `logistic`).
    w_mlp: f64,
    /// Per-model frozen conformal OOD calibrators (`Cal_k`).
    ood_calibrators: Vec<FrozenModelOodCalibrator>,
    alpha_ood: f64,
    selection_nll: f64,
}

fn log_probs_from_logits(logits: &[f64], temp: f64) -> Vec<f64> {
    let inv_t = 1.0 / temp.max(1e-3);
    let scaled: Vec<f64> = logits.iter().map(|&v| v * inv_t).collect();
    let lse = log_sum_exp(&scaled);
    scaled.into_iter().map(|v| v - lse).collect()
}

fn fit_temperature_1d(sel_logits: &[Vec<f64>], sel_labels: &[usize]) -> f64 {
    let mut best_t = 1.0;
    let mut best_nll = f64::INFINITY;
    for step in 0..=40 {
        let t = 0.25 * (16.0_f64).powf(f64::from(step) / 40.0); // [0.25, 4.0]
        let mut nll = 0.0;
        for (row, &y) in sel_logits.iter().zip(sel_labels.iter()) {
            let lps = log_probs_from_logits(row, t);
            nll -= lps[y];
        }
        if nll < best_nll {
            best_nll = nll;
            best_t = t;
        }
    }
    best_t
}

fn mix_log_probs(lp_a: &[f64], lp_b: &[f64], w_b: f64) -> Vec<f64> {
    let w_a = (1.0 - w_b).clamp(0.0, 1.0);
    let w_b = w_b.clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(lp_a.len());
    for (&la, &lb) in lp_a.iter().zip(lp_b.iter()) {
        if w_a == 0.0 {
            out.push(lb);
        } else if w_b == 0.0 {
            out.push(la);
        } else {
            out.push(log_sum_exp(&[w_a.ln() + la, w_b.ln() + lb]));
        }
    }
    // Re-normalize to exact simplex in log-space
    let lse = log_sum_exp(&out);
    for v in &mut out {
        *v -= lse;
    }
    out
}

struct ThreeWaySplit {
    tr_idx: Vec<usize>,
    sel_idx: Vec<usize>,
    cal_idx: Vec<usize>,
    training_priors: Vec<f64>,
}

fn stratified_three_way_split(
    model_labels: &[usize],
    n_models: usize,
    cfg: &ModelComparisonConfig,
) -> Result<ThreeWaySplit, SbiError> {
    if n_models < 2 {
        return Err(SbiError::InvalidConfig {
            detail: format!("PrismModelComparison requires n_models >= 2, got {n_models}"),
        });
    }
    if !(0.0 <= cfg.alpha_ood && cfg.alpha_ood < 1.0) {
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "alpha_ood must lie in [0, 1) (0.0 disables abstention), got {}",
                cfg.alpha_ood
            ),
        });
    }
    let mut by_model: Vec<Vec<usize>> = vec![Vec::new(); n_models];
    for (i, &lbl) in model_labels.iter().enumerate() {
        if lbl >= n_models {
            return Err(SbiError::InvalidConfig {
                detail: format!("model label {lbl} out of range 0..{n_models}"),
            });
        }
        by_model[lbl].push(i);
    }
    let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x4D43_5350, 0);
    let mut tr_idx = Vec::new();
    let mut sel_idx = Vec::new();
    let mut cal_idx = Vec::new();
    let mut tr_counts = vec![0_usize; n_models];

    for (k, idxs) in by_model.iter_mut().enumerate() {
        if idxs.len() < 10 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "model {k} has only {} samples; need >= 10 for 3-way Train/Sel/Cal split",
                    idxs.len()
                ),
            });
        }
        shuffle_indices(idxs, &mut rng);
        let n_k = idxs.len();
        let n_cal_k = (n_k / 5).max(2);
        let n_sel_k = (n_k / 5).max(2);
        if cfg.alpha_ood > 0.0 && (1.0 / ((n_cal_k + 1) as f64)) >= cfg.alpha_ood {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "model {k} has n_cal={n_cal_k} (min conformal p-value {:.4} >= alpha_ood={:.4}); need more samples per model or set alpha_ood = 0.0 to disable abstention",
                    1.0 / ((n_cal_k + 1) as f64),
                    cfg.alpha_ood
                ),
            });
        }
        let n_tr_k = n_k - n_cal_k - n_sel_k;
        tr_counts[k] = n_tr_k;
        tr_idx.extend_from_slice(&idxs[..n_tr_k]);
        sel_idx.extend_from_slice(&idxs[n_tr_k..n_tr_k + n_sel_k]);
        cal_idx.extend_from_slice(&idxs[n_tr_k + n_sel_k..]);
    }
    shuffle_indices(&mut tr_idx, &mut rng);
    let n_tr = tr_idx.len();
    let training_priors: Vec<f64> = tr_counts
        .iter()
        .map(|&c| (c as f64) / (n_tr as f64))
        .collect();
    Ok(ThreeWaySplit {
        tr_idx,
        sel_idx,
        cal_idx,
        training_priors,
    })
}

impl PrismModelComparison {
    /// Fit a calibrated [`PrismModelComparison`] on dense observations `ys: [n_total, d_y]` and
    /// model labels `model_labels: [n_total]` (`0..n_models`), using strict stratified 3-way
    /// `Train` (60%) / `Sel` (20%) / `Cal` (20%) splitting.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `n_models < 2`, input dimensions mismatch, or any model has too few samples.
    pub fn fit_dense(
        ys: &[f64],
        d_y: usize,
        model_labels: &[usize],
        n_models: usize,
        cfg: &ModelComparisonConfig,
    ) -> Result<Self, SbiError> {
        let n_total = model_labels.len();
        if ys.len() != n_total * d_y || d_y == 0 {
            return Err(SbiError::DimensionMismatch {
                expected: n_total * d_y,
                actual: ys.len(),
            });
        }
        let ThreeWaySplit {
            tr_idx,
            sel_idx,
            cal_idx,
            training_priors,
        } = stratified_three_way_split(model_labels, n_models, cfg)?;
        let n_tr = tr_idx.len();

        let mut tr_ys = Vec::with_capacity(n_tr * d_y);
        let mut tr_one_hot = vec![0.0_f64; n_tr * n_models];
        let mut tr_labels = Vec::with_capacity(n_tr);
        for (row_i, &src_i) in tr_idx.iter().enumerate() {
            tr_ys.extend_from_slice(&ys[src_i * d_y..(src_i + 1) * d_y]);
            let y = model_labels[src_i];
            tr_labels.push(y);
            tr_one_hot[row_i * n_models + y] = 1.0;
        }

        let (encoder, tr_s) =
            PrismEncoder::fit_dense_with_train_summaries(&tr_ys, n_tr, d_y, &tr_one_hot, n_models)?;
        let s_dim = encoder.summary_dim();

        let mut sel_s = Vec::with_capacity(sel_idx.len() * s_dim);
        let mut sel_labels = Vec::with_capacity(sel_idx.len());
        for &src_i in &sel_idx {
            let enc = encoder.encode_dense(&ys[src_i * d_y..(src_i + 1) * d_y])?;
            sel_s.extend_from_slice(&enc);
            sel_labels.push(model_labels[src_i]);
        }

        let mut cal_s = Vec::with_capacity(cal_idx.len() * s_dim);
        let mut cal_labels = Vec::with_capacity(cal_idx.len());
        for &src_i in &cal_idx {
            let enc = encoder.encode_dense(&ys[src_i * d_y..(src_i + 1) * d_y])?;
            cal_s.extend_from_slice(&enc);
            cal_labels.push(model_labels[src_i]);
        }

        Ok(Self::fit_from_summaries(
            encoder,
            n_models,
            training_priors,
            &tr_s,
            &tr_labels,
            &sel_s,
            &sel_labels,
            &cal_s,
            &cal_labels,
            cfg,
        ))
    }

    /// Fit a calibrated [`PrismModelComparison`] on ragged observations (`ExchangeableSet`,
    /// `NestedSet`, or `Sequence1D`) using strict stratified 3-way `Train` / `Sel` / `Cal` splitting.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `schema` is `DenseVector`, CSR offsets are invalid, or any model has too few samples.
    pub fn fit_ragged(
        schema: ObservationSchema,
        items_flat: &[f64],
        offsets: &[usize],
        model_labels: &[usize],
        n_models: usize,
        cfg: &ModelComparisonConfig,
    ) -> Result<Self, SbiError> {
        if matches!(schema, ObservationSchema::DenseVector { .. }) {
            return Err(SbiError::InvalidConfig {
                detail: "PrismModelComparison::fit_ragged requires a ragged ObservationSchema"
                    .to_owned(),
            });
        }
        schema.validate()?;
        let elem_dim = schema.elem_dim();
        if offsets.len() != model_labels.len() + 1 {
            return Err(SbiError::DimensionMismatch {
                expected: model_labels.len() + 1,
                actual: offsets.len(),
            });
        }
        super::encoder::validate_csr_offsets(offsets, items_flat.len(), elem_dim)?;
        let ThreeWaySplit {
            tr_idx,
            sel_idx,
            cal_idx,
            training_priors,
        } = stratified_three_way_split(model_labels, n_models, cfg)?;
        let n_tr = tr_idx.len();

        let mut tr_items = Vec::new();
        let mut tr_offsets = Vec::with_capacity(n_tr + 1);
        tr_offsets.push(0);
        let mut tr_one_hot = vec![0.0_f64; n_tr * n_models];
        let mut tr_labels = Vec::with_capacity(n_tr);
        for (row_i, &src_i) in tr_idx.iter().enumerate() {
            let s0 = offsets[src_i] * elem_dim;
            let s1 = offsets[src_i + 1] * elem_dim;
            tr_items.extend_from_slice(&items_flat[s0..s1]);
            tr_offsets.push(tr_items.len() / elem_dim);
            let y = model_labels[src_i];
            tr_labels.push(y);
            tr_one_hot[row_i * n_models + y] = 1.0;
        }

        let (encoder, tr_s) = PrismEncoder::fit_ragged_with_train_summaries(
            schema,
            &tr_items,
            &tr_offsets,
            &tr_one_hot,
            n_models,
            cfg.seed.wrapping_add(101),
        )?;
        let s_dim = encoder.summary_dim();

        let mut sel_s = Vec::with_capacity(sel_idx.len() * s_dim);
        let mut sel_labels = Vec::with_capacity(sel_idx.len());
        for &src_i in &sel_idx {
            let s0 = offsets[src_i] * elem_dim;
            let s1 = offsets[src_i + 1] * elem_dim;
            let n_it = offsets[src_i + 1] - offsets[src_i];
            let enc = encoder.encode_ragged(&items_flat[s0..s1], n_it)?;
            sel_s.extend_from_slice(&enc);
            sel_labels.push(model_labels[src_i]);
        }

        let mut cal_s = Vec::with_capacity(cal_idx.len() * s_dim);
        let mut cal_labels = Vec::with_capacity(cal_idx.len());
        for &src_i in &cal_idx {
            let s0 = offsets[src_i] * elem_dim;
            let s1 = offsets[src_i + 1] * elem_dim;
            let n_it = offsets[src_i + 1] - offsets[src_i];
            let enc = encoder.encode_ragged(&items_flat[s0..s1], n_it)?;
            cal_s.extend_from_slice(&enc);
            cal_labels.push(model_labels[src_i]);
        }

        Ok(Self::fit_from_summaries(
            encoder,
            n_models,
            training_priors,
            &tr_s,
            &tr_labels,
            &sel_s,
            &sel_labels,
            &cal_s,
            &cal_labels,
            cfg,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_from_summaries(
        encoder: PrismEncoder,
        n_models: usize,
        training_priors: Vec<f64>,
        tr_s: &[f64],
        tr_labels: &[usize],
        sel_s: &[f64],
        sel_labels: &[usize],
        cal_s: &[f64],
        cal_labels: &[usize],
        cfg: &ModelComparisonConfig,
    ) -> Self {
        let s_dim = encoder.summary_dim();
        let n_tr = tr_labels.len();
        let n_sel = sel_labels.len();
        let n_cal = cal_labels.len();

        let logistic = LinearLogisticClassifier::fit(tr_s, tr_labels, n_tr, s_dim, n_models, cfg);
        let mlp = ResMlpClassifier::fit(tr_s, tr_labels, n_tr, s_dim, n_models, cfg, 29);

        let sel_log_logits: Vec<Vec<f64>> = (0..n_sel)
            .map(|i| logistic.logits(&sel_s[i * s_dim..(i + 1) * s_dim]))
            .collect();
        let sel_mlp_logits: Vec<Vec<f64>> = (0..n_sel)
            .map(|i| mlp.logits(&sel_s[i * s_dim..(i + 1) * s_dim]))
            .collect();
        let temp_logistic = fit_temperature_1d(&sel_log_logits, sel_labels);
        let temp_mlp = fit_temperature_1d(&sel_mlp_logits, sel_labels);

        let sel_log_lps: Vec<Vec<f64>> = sel_log_logits
            .iter()
            .map(|r| log_probs_from_logits(r, temp_logistic))
            .collect();
        let sel_mlp_lps: Vec<Vec<f64>> = sel_mlp_logits
            .iter()
            .map(|r| log_probs_from_logits(r, temp_mlp))
            .collect();

        let mut best_w_mlp = 0.5;
        let mut best_sel_nll = f64::INFINITY;
        for step in 0..=40 {
            let w = f64::from(step) / 40.0;
            let mut nll = 0.0;
            for i in 0..n_sel {
                let mix = mix_log_probs(&sel_log_lps[i], &sel_mlp_lps[i], w);
                nll -= mix[sel_labels[i]];
            }
            nll /= n_sel as f64;
            if nll < best_sel_nll {
                best_sel_nll = nll;
                best_w_mlp = w;
            }
        }

        // Fit and freeze per-model OOD calibrators strictly on Train_k, then calibrate on untouched Cal_k!
        let mut ood_calibrators = Vec::with_capacity(n_models);
        for k in 0..n_models {
            let mut tr_sk = Vec::new();
            let mut n_tr_k = 0_usize;
            for i in 0..n_tr {
                if tr_labels[i] == k {
                    tr_sk.extend_from_slice(&tr_s[i * s_dim..(i + 1) * s_dim]);
                    n_tr_k += 1;
                }
            }
            let mut cal_sk = Vec::new();
            let mut n_cal_k = 0_usize;
            for i in 0..n_cal {
                if cal_labels[i] == k {
                    cal_sk.extend_from_slice(&cal_s[i * s_dim..(i + 1) * s_dim]);
                    n_cal_k += 1;
                }
            }
            ood_calibrators.push(FrozenModelOodCalibrator::fit_frozen(
                &tr_sk, n_tr_k, &cal_sk, n_cal_k, s_dim,
            ));
        }

        Self {
            encoder,
            n_models,
            training_priors,
            logistic,
            mlp,
            temp_logistic,
            temp_mlp,
            w_mlp: best_w_mlp,
            ood_calibrators,
            alpha_ood: cfg.alpha_ood,
            selection_nll: best_sel_nll,
        }
    }

    /// Evaluate calibrated model probabilities, unclipped prior-adjusted log Bayes factors,
    /// and conformal all-OOD abstention on a single dense observation `y_obs`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `y_obs` does not match the fitted observation schema.
    pub fn evaluate_dense(&self, y_obs: &[f64]) -> Result<ModelComparisonPrediction, SbiError> {
        let s = self.encoder.encode_dense(y_obs)?;
        Ok(self.evaluate_summary(&s))
    }

    /// Evaluate calibrated model probabilities, unclipped prior-adjusted log Bayes factors,
    /// and conformal all-OOD abstention on a single ragged observation (`ExchangeableSet`,
    /// `NestedSet`, or `Sequence1D`).
    ///
    /// # Errors
    /// Returns [`SbiError`] if `items` does not match the fitted observation schema.
    pub fn evaluate_ragged(
        &self,
        items: &[f64],
        n_items: usize,
    ) -> Result<ModelComparisonPrediction, SbiError> {
        let s = self.encoder.encode_ragged(items, n_items)?;
        Ok(self.evaluate_summary(&s))
    }

    /// Selection-split mean negative log-likelihood of the stacked classifier.
    #[must_use]
    pub const fn selection_nll(&self) -> f64 {
        self.selection_nll
    }

    /// Observation schema of this model-comparison artifact.
    #[must_use]
    pub const fn schema(&self) -> &ObservationSchema {
        self.encoder.schema()
    }

    fn evaluate_summary(&self, s: &[f64]) -> ModelComparisonPrediction {
        let lp_log = log_probs_from_logits(&self.logistic.logits(s), self.temp_logistic);
        let lp_mlp = log_probs_from_logits(&self.mlp.logits(s), self.temp_mlp);
        let log_probs = mix_log_probs(&lp_log, &lp_mlp, self.w_mlp);

        // Display-safe simplex probabilities (floor applied strictly for display, NEVER to log-BFs!)
        let mut probs: Vec<f64> = log_probs
            .iter()
            .map(|&lp| lp.exp().max(DISPLAY_PROB_FLOOR))
            .collect();
        let p_sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= p_sum;
        }

        // Exact finite-sample per-model conformal p-values and union-null p-value `max_k p_k`
        let conformal_p_values: Vec<f64> = self
            .ood_calibrators
            .iter()
            .map(|cal| cal.conformal_p_value(s))
            .collect();
        let union_p_value = conformal_p_values.iter().copied().fold(0.0_f64, f64::max);
        let ood_score = (1.0 - union_p_value).clamp(0.0, 1.0);

        if union_p_value < self.alpha_ood {
            return ModelComparisonPrediction {
                verdict: ModelComparisonVerdict::OodAbstain,
                log_probs,
                probs,
                log_bayes_factors: None,
                conformal_p_values,
                union_p_value,
                ood_score,
            };
        }

        let mut best_model = 0_usize;
        let mut best_lp = f64::NEG_INFINITY;
        for (k, &lp) in log_probs.iter().enumerate() {
            if lp > best_lp {
                best_lp = lp;
                best_model = k;
            }
        }

        // Unclipped prior-adjusted pairwise log Bayes factors:
        // `log BF_{ij}(y) = log p_i(y) - log p_j(y) - log rho_i + log rho_j`
        let k_n = self.n_models;
        let mut log_bfs = vec![0.0_f64; k_n * k_n];
        for i in 0..k_n {
            for j in 0..k_n {
                log_bfs[i * k_n + j] = (log_probs[i] - log_probs[j])
                    - (self.training_priors[i].ln() - self.training_priors[j].ln());
            }
        }

        ModelComparisonPrediction {
            verdict: ModelComparisonVerdict::Accepted { best_model },
            log_probs,
            probs,
            log_bayes_factors: Some(log_bfs),
            conformal_p_values,
            union_p_value,
            ood_score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn model_comparison_separates_gaussian_vs_heavy_tail_and_abstains_on_ood() {
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4D43_5453, 0);
        let n_per_model = 300_usize;
        let n_items = 24_usize;
        let mut ys = Vec::with_capacity(2 * n_per_model * n_items);
        let mut offsets = Vec::with_capacity(2 * n_per_model + 1);
        offsets.push(0);
        let mut labels = Vec::with_capacity(2 * n_per_model);

        // Exchangeable-set Gaussian N(0, 1) vs heavy-tailed mixture (75% N(0,0.6), 25% N(0,3.5))
        for m in 0..2 {
            for _ in 0..n_per_model {
                labels.push(m);
                for _ in 0..n_items {
                    let v = if m == 0 {
                        rng.normal_f64()
                    } else if rng.uniform_f64() < 0.25 {
                        3.5 * rng.normal_f64()
                    } else {
                        0.6 * rng.normal_f64()
                    };
                    ys.push(v);
                }
                offsets.push(ys.len());
            }
        }

        let cfg = ModelComparisonConfig {
            alpha_ood: 0.05,
            hidden_dim: 32,
            max_epochs: 40,
            batch_size: 64,
            learning_rate: 5e-3,
            weight_decay: 1e-2,
            seed: 42,
        };
        let mc = PrismModelComparison::fit_ragged(
            ObservationSchema::ExchangeableSet { item_dim: 1 },
            &ys,
            &offsets,
            &labels,
            2,
            &cfg,
        )
        .expect("fit mc");

        // Verify accuracy on 60 fresh in-distribution observations (30 M0, 30 M1)
        let mut correct = 0_usize;
        let mut id_ood_scores = Vec::new();
        for m in 0..2 {
            for _ in 0..30 {
                let mut y = Vec::with_capacity(n_items);
                for _ in 0..n_items {
                    let v = if m == 0 {
                        rng.normal_f64()
                    } else if rng.uniform_f64() < 0.25 {
                        3.5 * rng.normal_f64()
                    } else {
                        0.6 * rng.normal_f64()
                    };
                    y.push(v);
                }
                let pred = mc.evaluate_ragged(&y, n_items).expect("eval id");
                id_ood_scores.push(pred.ood_score);
                if let ModelComparisonVerdict::Accepted { best_model } = pred.verdict {
                    if best_model == m {
                        correct += 1;
                    }
                    let bfs = pred.log_bayes_factors.as_ref().expect("bf present");
                    // Antisymmetry: log BF_{01} == -log BF_{10}
                    assert!((bfs[1] + bfs[2]).abs() < 1e-12);
                }
            }
        }
        assert!(
            correct >= 50,
            "expected >= 83% accuracy separating M0 vs M1, got {correct}/60"
        );

        // Verify unseen M2 OOD model (shifted mean +8.0) triggers OodAbstain and suppresses Bayes factors!
        let mut ood_abstained = 0_usize;
        let mut ood_scores = Vec::new();
        for _ in 0..30 {
            let y: Vec<f64> = (0..n_items).map(|_| 8.0 + rng.normal_f64()).collect();
            let pred = mc.evaluate_ragged(&y, n_items).expect("eval ood");
            ood_scores.push(pred.ood_score);
            if pred.verdict == ModelComparisonVerdict::OodAbstain {
                ood_abstained += 1;
                assert!(
                    pred.log_bayes_factors.is_none(),
                    "Bayes factors must be suppressed on OodAbstain"
                );
            }
        }
        assert!(
            ood_abstained >= 28,
            "expected >= 28/30 OodAbstain on unseen shifted model M2, got {ood_abstained}/30"
        );

        // Compute rank AUROC of `ood_score = 1 - max_k p_k` (must exceed 0.95)
        let mut wins = 0.0_f64;
        for &so in &ood_scores {
            for &si in &id_ood_scores {
                if so > si {
                    wins += 1.0;
                } else if (so - si).abs() <= 1e-12 {
                    wins += 0.5;
                }
            }
        }
        let auroc = wins / ((ood_scores.len() * id_ood_scores.len()) as f64);
        assert!(auroc > 0.95, "expected OOD AUROC > 0.95, got {auroc:.4}");
    }

    #[test]
    fn model_comparison_rejects_malformed_csr_and_unreachable_conformal_alpha() {
        let cfg = ModelComparisonConfig::default();
        // 1. Non-monotone CSR offsets must return Err rather than panicking.
        let bad_offsets = vec![0_usize, 4, 2, 6];
        let items = vec![0.0_f64; 12];
        let labels = vec![0_usize, 1, 0];
        assert!(
            PrismModelComparison::fit_ragged(
                ObservationSchema::ExchangeableSet { item_dim: 2 },
                &items,
                &bad_offsets,
                &labels,
                2,
                &cfg,
            )
            .is_err()
        );
        // 2. Out-of-bounds final CSR offset must return Err.
        let oob_offsets = vec![0_usize, 2, 4, 99];
        assert!(
            PrismModelComparison::fit_ragged(
                ObservationSchema::ExchangeableSet { item_dim: 2 },
                &items,
                &oob_offsets,
                &labels,
                2,
                &cfg,
            )
            .is_err()
        );
        // 3. Unreachable alpha_ood (n_per_model = 10 -> n_cal = 2 -> min p = 1/3 >= 0.05) must fail closed.
        let ys_small = vec![0.1_f64; 20 * 2];
        let labels_small: Vec<usize> = (0..20).map(|i| i % 2).collect();
        assert!(
            PrismModelComparison::fit_dense(&ys_small, 2, &labels_small, 2, &cfg).is_err(),
            "alpha_ood=0.05 with n_cal=2 must fail closed"
        );
        // Disabling abstention (alpha_ood = 0.0) succeeds cleanly at n_per_model = 10.
        let cfg_no_abstain = ModelComparisonConfig {
            alpha_ood: 0.0,
            ..cfg
        };
        assert!(
            PrismModelComparison::fit_dense(&ys_small, 2, &labels_small, 2, &cfg_no_abstain)
                .is_ok()
        );
    }
}
