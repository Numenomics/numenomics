//! **W4-B: Autoregressive Riemann-Bar + Lomax Density Head (`ArBarLomaxHead`)**.
//!
//! Pure non-flow [`ArtifactCapability::NormalizedPosterior`] density estimator combining:
//! 1. Stage-0 `Train`-only CV Ridge-Cholesky preconditioning (`PrismLinearGaussian`:
//!    `z_0 = L_0^{-1} (u - mu_ridge(s))`).
//! 2. Per-coordinate Riemann-bar + two-sided Lomax wing partitions reusing [`crate::pfn::Grid`]
//!    (`B` strictly increasing interior quantile edges `[q_0.01, q_0.99]`, `B + 2` cells,
//!    `tail_nu >= 2` defaulting to `3`, `tail_lambda = max(0.5 * IQR, 1e-3)`).
//! 3. Causal per-coordinate `ResMlp` logit networks mapping `(summary, z_{0,<j})` to exact
//!    floored-softmax categorical probabilities trained purely by cross-entropy — zero Jacobian
//!    inversions and zero spline monotonicity instabilities on sharp multimodal or heavy-tailed
//!    posteriors.
//!
//! Aligned with `Sbi.Pfn.Core` (`bar_law`) and `NumenomicsPlan.SbiSpinorNonFmRef`
//! (`ar_riemann_bar_lomax`). WASM-clean and strictly deterministic under `Substream`.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use core::f64::consts::PI;
use std::borrow::Cow;

use numenomics_core::rng::Substream;
use numenomics_core::special::log_sum_exp;
use numenomics_core::stats;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{
    AdamState, ResMlp, ResMlpBatchWorkspace, ResMlpGrads, sample_categorical, shuffle_indices,
};
use crate::pfn::{Grid, ResponseKind};
use crate::prism::artifact_v1::ArtifactCapability;
use crate::prism::chart_mixture_rqs::PrismLinearGaussian;
use crate::prism::wave4_policy::{
    NonFmMethodKind, PolicyCapabilityKind, SBI_POLICY_SCHEMA_V1, SbiNonFmPolicyV1,
};

/// Configuration for [`ArBarLomaxHead`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArBarLomaxConfig {
    /// Number of interior Riemann bars `B` per coordinate (`4 <= B <= 256`, default `32`).
    pub n_interior_bars: usize,
    /// Lomax tail shape parameter `nu >= 2` on both wings (default `3`: finite mean & variance).
    pub tail_nu: u32,
    /// Hidden width of each per-coordinate causal `ResMlp` (default `48`).
    pub hidden_dim: usize,
    /// Maximum cross-entropy training epochs (default `30`).
    pub max_epochs: usize,
    /// Mini-batch size (default `64`).
    pub batch_size: usize,
    /// Peak `AdamW` learning rate (default `3e-3`).
    pub learning_rate: f64,
    /// Decoupled `AdamW` weight decay (default `1e-4`).
    pub weight_decay: f64,
    /// Strict simplex probability floor `eps` (`p_k = (1 - K*eps)*softmax_k + eps`, default `1e-7`).
    pub prob_floor: f64,
    /// Global gradient-norm clip ceiling (default `5.0`).
    pub max_grad_norm: f64,
}

impl Default for ArBarLomaxConfig {
    fn default() -> Self {
        Self {
            n_interior_bars: 32,
            tail_nu: 3,
            hidden_dim: 48,
            max_epochs: 30,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 1e-4,
            prob_floor: 1e-7,
            max_grad_norm: 5.0,
        }
    }
}

impl ArBarLomaxConfig {
    /// Validate hyperparameters fail-closed.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] on invalid bar counts, tail shape, or optimizer params.
    pub fn validate(&self) -> Result<(), SbiError> {
        if self.n_interior_bars < 4 || self.n_interior_bars > 256 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ArBarLomaxConfig::n_interior_bars must be in 4..=256, got {}",
                    self.n_interior_bars
                ),
            });
        }
        if self.tail_nu < 2 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ArBarLomaxConfig::tail_nu must be >= 2 for finite mean, got {}",
                    self.tail_nu
                ),
            });
        }
        if self.hidden_dim < 4 || self.max_epochs == 0 || self.batch_size < 4 {
            return Err(SbiError::InvalidConfig {
                detail:
                    "ArBarLomaxConfig requires hidden_dim >= 4, max_epochs >= 1, batch_size >= 4"
                        .to_owned(),
            });
        }
        if !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
            || !self.max_grad_norm.is_finite()
            || self.max_grad_norm <= 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: "ArBarLomaxConfig optimizer hyperparameters must be finite and valid"
                    .to_owned(),
            });
        }
        let n_cells = self.n_interior_bars + 2;
        if !self.prob_floor.is_finite()
            || self.prob_floor <= 0.0
            || self.prob_floor * (n_cells as f64) >= 0.5
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ArBarLomaxConfig::prob_floor {} invalid for {n_cells} cells",
                    self.prob_floor
                ),
            });
        }
        Ok(())
    }
}

/// Exact floored-softmax probabilities `p_k = (1 - K*eps)*softmax_k + eps` summing strictly to 1.
fn floored_softmax(logits: &[f64], prob_floor: f64, probs_out: &mut [f64], soft_out: &mut [f64]) {
    let k = logits.len();
    let lse = log_sum_exp(logits);
    let w = 1.0 - (k as f64) * prob_floor;
    let mut sum_s = 0.0;
    for i in 0..k {
        let si = (logits[i] - lse).exp();
        soft_out[i] = si;
        sum_s += si;
    }
    let inv_s = if sum_s > 0.0 && sum_s.is_finite() {
        1.0 / sum_s
    } else {
        1.0 / (k as f64)
    };
    for i in 0..k {
        let si = soft_out[i] * inv_s;
        soft_out[i] = si;
        probs_out[i] = w * si + prob_floor;
    }
}

/// Build a strictly increasing continuous [`Grid`] from `Train`-only whitened coordinate values.
fn build_train_coordinate_grid(
    col_vals: &[f64],
    n_interior_bars: usize,
    tail_nu: u32,
) -> Result<Grid, SbiError> {
    if col_vals.len() < 4 || !col_vals.iter().all(|v| v.is_finite()) {
        return Err(SbiError::InsufficientData {
            detail: "need >= 4 finite train values per coordinate to build ArBarLomax Grid"
                .to_owned(),
        });
    }
    let mut sorted = col_vals.to_vec();
    sorted.sort_by(f64::total_cmp);

    let q_lo = stats::quantile_sorted(&sorted, 0.01);
    let q_hi = stats::quantile_sorted(&sorted, 0.99);
    let q25 = stats::quantile_sorted(&sorted, 0.25);
    let q75 = stats::quantile_sorted(&sorted, 0.75);
    let iqr = (q75 - q25).max(0.0);
    let tail_lambda = (0.5 * iqr).max(1e-3);

    // Build B+1 strictly increasing edges across [q_0.01, q_0.99] with quantile blending so
    // tied/degenerate coordinates still receive strictly positive interior bar widths.
    let raw_span = (q_hi - q_lo).max(1e-3);
    let lo = q_lo;
    let hi = if q_hi - q_lo >= 1e-3 {
        q_hi
    } else {
        q_lo + raw_span
    };
    let min_step = (hi - lo) * 1e-4 / (n_interior_bars as f64);

    let mut edges = Vec::with_capacity(n_interior_bars + 1);
    for m in 0..=n_interior_bars {
        let frac = (m as f64) / (n_interior_bars as f64);
        let p = 0.01 + 0.98 * frac;
        let q_emp = stats::quantile_sorted(&sorted, p).clamp(lo, hi);
        let q_unif = lo + frac * (hi - lo);
        // 85% empirical quantile + 15% uniform grid prevents collapsed zero-width bars
        let mut edge = 0.85 * q_emp + 0.15 * q_unif;
        if let Some(&prev) = edges.last()
            && edge <= prev + min_step
        {
            edge = prev + min_step;
        }
        edges.push(edge);
    }

    let grid = Grid {
        response_kind: ResponseKind::Continuous,
        grid_edges: edges,
        tail_lambda_left: tail_lambda,
        tail_lambda_right: tail_lambda,
        tail_nu_left: tail_nu,
        tail_nu_right: tail_nu,
    };
    grid.validate_continuous()?;
    Ok(grid)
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

/// **W4-B Autoregressive Riemann-Bar + Lomax Head** (`ArtifactCapability::NormalizedPosterior`).
///
/// Operates in whitened `u`-space with Stage-0 `Train`-only Ridge-Cholesky preconditioning
/// (`PrismLinearGaussian`), per-coordinate [`Grid`] bar+Lomax partitions, and causal `ResMlp`
/// conditional logit networks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArBarLomaxHead {
    summary_dim: usize,
    dim: usize,
    prob_floor: f64,
    stage0: PrismLinearGaussian,
    grids: Vec<Grid>,
    cond_nets: Vec<ResMlp>,
}

impl ArBarLomaxHead {
    /// Declared capability (`NormalizedPosterior`).
    #[must_use]
    pub const fn capability(&self) -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Emit the exact `sbi-policy/v1` `"non_fm"` policy descriptor matching
    /// `NumenomicsPlan.SbiSpinorNonFmRef.checkNonFmContract`.
    #[must_use]
    pub const fn non_fm_policy_descriptor(&self) -> SbiNonFmPolicyV1 {
        SbiNonFmPolicyV1 {
            schema: Cow::Borrowed(SBI_POLICY_SCHEMA_V1),
            kind: Cow::Borrowed("non_fm"),
            method: NonFmMethodKind::ArRiemannBarLomax,
            claimed_capability: PolicyCapabilityKind::NormalizedPosterior,
            base_head_normalized: true,
            psis_gate_enabled: false,
            base_kl_nats_x100: 0,
            max_hybrid_kl_nats_x100: 200,
            target_is_multimodal_bayesian: true,
        }
    }

    /// Parameter dimension `D`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Summary conditioning dimension.
    #[must_use]
    pub const fn summary_dim(&self) -> usize {
        self.summary_dim
    }

    /// Read-only access to the per-coordinate Riemann-bar + Lomax [`Grid`]s.
    #[must_use]
    pub fn grids(&self) -> &[Grid] {
        &self.grids
    }

    /// Fit an [`ArBarLomaxHead`] strictly on the training split `(train_s, train_u)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on invalid configuration, mismatched shapes, insufficient data, or
    /// non-finite values.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        dim: usize,
        cfg: &ArBarLomaxConfig,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        cfg.validate()?;
        if dim == 0 || summary_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "ArBarLomaxHead requires dim >= 1 and summary_dim >= 1".to_owned(),
            });
        }
        if n_train < 8 {
            return Err(SbiError::InsufficientData {
                detail: format!("ArBarLomaxHead requires n_train >= 8, got {n_train}"),
            });
        }
        if train_s.len() != n_train * summary_dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * summary_dim,
                actual: train_s.len(),
            });
        }
        if train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }
        if !train_s.iter().all(|v| v.is_finite()) || !train_u.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite training data in ArBarLomaxHead::fit".to_owned(),
            });
        }

        // 1. Stage-0 Train-only Ridge-Cholesky preconditioning T_0
        let stage0 = PrismLinearGaussian::fit(train_s, train_u, n_train, summary_dim, dim)?;

        let mut train_z0 = vec![0.0_f64; n_train * dim];
        for i in 0..n_train {
            let s_row = &train_s[i * summary_dim..(i + 1) * summary_dim];
            let u_row = &train_u[i * dim..(i + 1) * dim];
            let (z_row, _) = stage0.whiten_residual(u_row, s_row)?;
            train_z0[i * dim..(i + 1) * dim].copy_from_slice(&z_row);
        }

        // 2. Per-coordinate Train-only Riemann-bar + Lomax Grids + exact target cell indices
        let mut grids = Vec::with_capacity(dim);
        let mut target_cells = vec![0_usize; n_train * dim];
        let mut col_buf = vec![0.0_f64; n_train];
        for j in 0..dim {
            for i in 0..n_train {
                col_buf[i] = train_z0[i * dim + j];
            }
            let grid = build_train_coordinate_grid(&col_buf, cfg.n_interior_bars, cfg.tail_nu)?;
            for i in 0..n_train {
                let (cell, _) = grid.continuous_cell_and_log_density(col_buf[i])?;
                target_cells[i * dim + j] = cell;
            }
            grids.push(grid);
        }

        // 3. Train per-coordinate causal ResMlp logit networks via exact floored-softmax CE
        let n_cells = cfg.n_interior_bars + 2;
        let prob_floor = cfg.prob_floor;
        let weight_factor = 1.0 - (n_cells as f64) * prob_floor;

        let mut cond_nets = Vec::with_capacity(dim);
        let mut order: Vec<usize> = (0..n_train).collect();
        let mut ws = ResMlpBatchWorkspace::default();

        for j in 0..dim {
            let in_dim = summary_dim + j;
            let mut net = ResMlp::new(in_dim, cfg.hidden_dim, n_cells, 0.05, rng);
            let mut grads = ResMlpGrads::zeros_like(&net);
            let mut adam = AdamState::new(net.param_count());

            let max_bs = cfg.batch_size.min(n_train);
            let mut x_batch = vec![0.0_f64; max_bs * in_dim];
            let mut logits_batch = vec![0.0_f64; max_bs * n_cells];
            let mut dlogits_batch = vec![0.0_f64; max_bs * n_cells];
            let mut dx_batch = vec![0.0_f64; max_bs * in_dim];
            let mut probs_buf = vec![0.0_f64; n_cells];
            let mut soft_buf = vec![0.0_f64; n_cells];

            for epoch in 0..cfg.max_epochs {
                shuffle_indices(&mut order, rng);
                let lr = warmup_cosine_lr(epoch, cfg.max_epochs, cfg.learning_rate);

                let mut start = 0;
                while start < n_train {
                    let end = (start + cfg.batch_size).min(n_train);
                    let bs = end - start;
                    let inv_bs = 1.0 / (bs as f64);

                    for (b, &idx) in order[start..end].iter().enumerate() {
                        let dst = &mut x_batch[b * in_dim..(b + 1) * in_dim];
                        dst[..summary_dim]
                            .copy_from_slice(&train_s[idx * summary_dim..(idx + 1) * summary_dim]);
                        if j > 0 {
                            dst[summary_dim..].copy_from_slice(&train_z0[idx * dim..idx * dim + j]);
                        }
                    }

                    let x_slice = &x_batch[..bs * in_dim];
                    let logits_slice = &mut logits_batch[..bs * n_cells];
                    let dlogits_slice = &mut dlogits_batch[..bs * n_cells];
                    let dx_slice = &mut dx_batch[..bs * in_dim];

                    net.forward_batch_cached(x_slice, bs, logits_slice, &mut ws);

                    for (b, &idx) in order[start..end].iter().enumerate() {
                        let row_logits = &logits_slice[b * n_cells..(b + 1) * n_cells];
                        let row_dlogits = &mut dlogits_slice[b * n_cells..(b + 1) * n_cells];
                        floored_softmax(row_logits, prob_floor, &mut probs_buf, &mut soft_buf);
                        let tgt = target_cells[idx * dim + j];
                        // Exact d(-ln p_tgt)/d(logit_m) = -(w * s_tgt / p_tgt) * (1_{m==tgt} - s_m)
                        let coeff = (weight_factor * soft_buf[tgt] / probs_buf[tgt]) * inv_bs;
                        for m in 0..n_cells {
                            let ind = if m == tgt { 1.0 } else { 0.0 };
                            row_dlogits[m] = coeff * (soft_buf[m] - ind);
                        }
                    }

                    grads.zero();
                    net.backward_batch_accum(
                        x_slice,
                        dlogits_slice,
                        bs,
                        &mut ws,
                        &mut grads,
                        dx_slice,
                    );
                    let grad_sq = grads.grad_sq_norm();
                    if let Some(step) =
                        adam.begin_step(grad_sq, lr, cfg.weight_decay, cfg.max_grad_norm)
                    {
                        let mut offset = 0;
                        net.adam_step(&grads, &mut adam, &mut offset, step);
                    }
                    start = end;
                }
            }
            cond_nets.push(net);
        }

        Ok(Self {
            summary_dim,
            dim,
            prob_floor,
            stage0,
            grids,
            cond_nets,
        })
    }

    /// Evaluate exact normalized `log q_u(u | summary)` in whitened `u`-space.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs/outputs.
    pub fn log_prob_u(&self, u: &[f64], summary: &[f64]) -> Result<f64, SbiError> {
        let (z0, ld_t0) = self.stage0.whiten_residual(u, summary)?;
        let mut total_lp = ld_t0;
        let mut x_buf = Vec::with_capacity(self.summary_dim + self.dim);
        let mut logits = Vec::new();
        let mut probs = Vec::new();
        let mut soft = Vec::new();

        for j in 0..self.dim {
            x_buf.clear();
            x_buf.extend_from_slice(summary);
            x_buf.extend_from_slice(&z0[..j]);

            let k = self.grids[j].n_cells();
            logits.resize(k, 0.0);
            probs.resize(k, 0.0);
            soft.resize(k, 0.0);
            self.cond_nets[j].forward(&x_buf, &mut logits);
            floored_softmax(&logits, self.prob_floor, &mut probs, &mut soft);

            let (cell, cell_ld) = self.grids[j].continuous_cell_and_log_density(z0[j])?;
            let lp_j = probs[cell].ln() + cell_ld;
            if !lp_j.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: format!("non-finite log_prob at coordinate {j} in ArBarLomaxHead"),
                });
            }
            total_lp += lp_j;
        }
        Ok(total_lp)
    }

    /// Exact sequential ancestral sampling `u ~ q_u(. | summary)` in whitened `u`-space.
    ///
    /// # Errors
    /// Returns [`SbiError`] on summary dimension mismatch or non-finite summary values.
    pub fn sample_u(&self, summary: &[f64], rng: &mut Substream) -> Result<Vec<f64>, SbiError> {
        if summary.len() != self.summary_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.summary_dim,
                actual: summary.len(),
            });
        }
        if !summary.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite summary in ArBarLomaxHead::sample_u".to_owned(),
            });
        }
        let mut z0 = vec![0.0_f64; self.dim];
        let mut x_buf = Vec::with_capacity(self.summary_dim + self.dim);
        let mut logits = Vec::new();
        let mut probs = Vec::new();
        let mut soft = Vec::new();

        for j in 0..self.dim {
            x_buf.clear();
            x_buf.extend_from_slice(summary);
            x_buf.extend_from_slice(&z0[..j]);

            let k = self.grids[j].n_cells();
            logits.resize(k, 0.0);
            probs.resize(k, 0.0);
            soft.resize(k, 0.0);
            self.cond_nets[j].forward(&x_buf, &mut logits);
            floored_softmax(&logits, self.prob_floor, &mut probs, &mut soft);

            let cell = sample_categorical(&probs, rng);
            z0[j] = self.grids[j].sample_continuous_cell(cell, rng.uniform_f64())?;
        }

        self.stage0.unwhiten_residual(&z0, summary)
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::*;
    use crate::prism::wave4_policy::verify_non_fm_policy;

    #[test]
    fn floored_softmax_nll_gradient_matches_finite_differences() {
        let logits = [0.7, -1.2, 0.3, 2.1, -0.4, 0.0];
        let k = logits.len();
        let eps = 1e-4;
        let tgt = 1;
        let mut probs = vec![0.0; k];
        let mut soft = vec![0.0; k];
        floored_softmax(&logits, eps, &mut probs, &mut soft);
        let sum_p: f64 = probs.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-14);

        let w = 1.0 - (k as f64) * eps;
        let coeff = w * soft[tgt] / probs[tgt];
        let h = 1e-6;
        for m in 0..k {
            let ind = if m == tgt { 1.0 } else { 0.0 };
            let grad_analytic = coeff * (soft[m] - ind);
            let mut lp = logits;
            lp[m] += h;
            let mut lm = logits;
            lm[m] -= h;
            let mut pp = vec![0.0; k];
            let mut pm = vec![0.0; k];
            let mut sp = vec![0.0; k];
            let mut sm = vec![0.0; k];
            floored_softmax(&lp, eps, &mut pp, &mut sp);
            floored_softmax(&lm, eps, &mut pm, &mut sm);
            let grad_fd = (-pp[tgt].ln() - (-pm[tgt].ln())) / (2.0 * h);
            assert!(
                (grad_analytic - grad_fd).abs() < 1e-8,
                "grad mismatch at {m}: {grad_analytic} vs {grad_fd}"
            );
        }
    }

    #[test]
    fn ar_bar_lomax_integrates_to_one_and_beats_gaussian_on_bimodal_target() {
        // 1D exact normalization quadrature check + bimodal conditional posterior
        let n = 320;
        let mut rng = Substream::new(2026, PhaseDomain::Pilot, 41, 0);
        let mut train_s = Vec::with_capacity(n * 2);
        let mut train_u = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s0 = 0.5 * rng.normal_f64();
            let s1 = 0.5 * rng.normal_f64();
            // Sharp bimodal u0 = +-1.6 + 0.3*s0 + 0.15*eps; u1 coupled to sign(u0)
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let u0 = sign * 1.6 + 0.3 * s0 + 0.15 * rng.normal_f64();
            let u1 = 0.8 * u0 + 0.4 * s1 + 0.2 * rng.normal_f64();
            train_s.extend_from_slice(&[s0, s1]);
            train_u.extend_from_slice(&[u0, u1]);
        }

        let cfg = ArBarLomaxConfig {
            n_interior_bars: 24,
            tail_nu: 3,
            hidden_dim: 32,
            max_epochs: 35,
            batch_size: 32,
            learning_rate: 5e-3,
            ..ArBarLomaxConfig::default()
        };
        let head = ArBarLomaxHead::fit(&train_s, &train_u, n, 2, 2, &cfg, &mut rng).unwrap();
        assert_eq!(head.capability(), ArtifactCapability::NormalizedPosterior);
        assert_eq!(
            verify_non_fm_policy(&head.non_fm_policy_descriptor()),
            Vec::new()
        );

        // Compare mean log-prob on held-out bimodal samples vs unimodal linear Gaussian
        let gauss = PrismLinearGaussian::fit(&train_s, &train_u, n, 2, 2).unwrap();
        let mut eval_rng = Substream::new(2026, PhaseDomain::Pilot, 42, 0);
        let mut ar_lp_sum = 0.0;
        let mut g_lp_sum = 0.0;
        let n_eval: i32 = 128;
        for i in 0..n_eval {
            let s0 = 0.5 * eval_rng.normal_f64();
            let s1 = 0.5 * eval_rng.normal_f64();
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let u0 = sign * 1.6 + 0.3 * s0 + 0.15 * eval_rng.normal_f64();
            let u1 = 0.8 * u0 + 0.4 * s1 + 0.2 * eval_rng.normal_f64();
            ar_lp_sum += head.log_prob_u(&[u0, u1], &[s0, s1]).unwrap();
            g_lp_sum += gauss.log_prob_u(&[u0, u1], &[s0, s1]);
        }
        let ar_mean = ar_lp_sum / f64::from(n_eval);
        let g_mean = g_lp_sum / f64::from(n_eval);
        assert!(
            ar_mean > g_mean + 0.5,
            "ArBarLomaxHead should strongly beat unimodal Gaussian on bimodal target: {ar_mean} vs {g_mean}"
        );

        // Verify exact 1D numerical normalization of a 1D ArBarLomaxHead via importance/grid quadrature
        let mut train_u1 = Vec::with_capacity(n);
        for i in 0..n {
            train_u1.push(train_u[2 * i]);
        }
        let head1 = ArBarLomaxHead::fit(&train_s, &train_u1, n, 2, 1, &cfg, &mut rng).unwrap();
        let s_q = [0.1, -0.2];
        // Trapezoidal integration over [-25, 25] captures >99.9% of Lomax(nu=3) density
        let lo = -25.0_f64;
        let hi = 25.0_f64;
        let steps: i32 = 5000;
        let du = (hi - lo) / f64::from(steps);
        let mut integral = 0.0;
        for k in 0..=steps {
            let u = lo + f64::from(k) * du;
            let w = if k == 0 || k == steps { 0.5 } else { 1.0 };
            integral += w * head1.log_prob_u(&[u], &s_q).unwrap().exp() * du;
        }
        assert!(
            (integral - 1.0).abs() < 2e-2,
            "1D ArBarLomaxHead integral must normalize to 1.0, got {integral}"
        );

        // Verify ancestral samples are finite and have finite log_prob
        let mut samp_rng = Substream::new(2026, PhaseDomain::Pilot, 43, 0);
        for _ in 0..64 {
            let draw = head.sample_u(&s_q, &mut samp_rng).unwrap();
            assert_eq!(draw.len(), 2);
            assert!(draw.iter().all(|v| v.is_finite()));
            assert!(head.log_prob_u(&draw, &s_q).unwrap().is_finite());
        }
    }
}
