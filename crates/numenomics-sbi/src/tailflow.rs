//! Regime B: Heavy-Tailed Multi-Fidelity Flow Matching & Coupled Prior-Free NPE/NLE
//! (`TailFlow-SBI`, Harlequin #19).
//!
//! Combines:
//! - Heavy-tailed isotropic Student-$t_\nu$ ($\nu > 4$) base conditional velocity flow
//!   `v_psi(t, theta | s_phi(y))` with midpoint/RK4 ODE integration and exact/Hutchinson
//!   divergence log-density evaluation (preventing exponential Gaussian-base tail collapse).
//! - Multi-fidelity coupled control-variate gradient estimation
//!   `E[g_H] = E[g_L] + E[g_H - g_L]` with optimal Neyman fidelity allocation.
//! - Coupled prior-free amortized likelihood-ratio head `r_omega(y, theta) ~ p(y | theta) / p(y)`
//!   sharing summary encoder `s_phi(y)` for zero-retrain prior shift via importance/tempered
//!   correction and online OOD / misspecification detection triggering local `TSNPE` refinement.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use numenomics_core::result::TailIndexQuality;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{log_sum_exp, sigmoid};
use numenomics_diag::psis::{HzPsisResult, TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::adapter::{ExternalProposalAdapter, ProposalContext, ProposalScope};
use crate::cap::{DeepSetCache, DeepSetEncoder, DeepSetGrads};
use crate::nn::{
    AdamState, ResMlp, ResMlpBatchWorkspace, ResMlpDivWorkspace, ResMlpGrads, ResMlpTracePrecomp,
    log_pdf_standard_normal, log_pdf_standard_t, sample_categorical, sample_standard_t,
    shuffle_indices,
};

/// Base distribution for the conditional velocity flow.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BaseDistribution {
    /// Heavy-tailed isotropic Student-t(`df`, 0, `I`) with `df > 4` (recommended default).
    StudentT {
        /// Degrees of freedom $\nu > 4$ (guarantees finite 4th moments and polynomial tails).
        df: f64,
    },
    /// Standard Gaussian `N(0, I)` (retained for ablation comparisons).
    Gaussian,
}

/// ODE integrator scheme for forward sampling and backward log-density integration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OdeIntegrator {
    /// Explicit 2nd-order midpoint method.
    Midpoint,
    /// Classical 4th-order Runge-Kutta (`RK4`).
    Rk4,
}

/// Divergence estimator used in the instantaneous change-of-variables ODE for `log q(theta | y)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DivergenceMethod {
    /// Exact analytical Jacobian trace `sum_j d v_j / d x_j` via `d` backprop passes.
    Exact,
    /// Stochastic Hutchinson trace estimator using `n_probes` deterministic Rademacher vectors.
    Hutchinson {
        /// Number of Rademacher probes per ODE stage.
        n_probes: usize,
    },
}

/// Configuration for [`TailFlowSbi`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TailFlowConfig {
    /// Observation dimension `d_y`.
    pub data_dim: usize,
    /// Parameter dimension `d_theta`.
    pub param_dim: usize,
    /// Shared summary encoder embedding dimension `d_s`.
    pub summary_dim: usize,
    /// Hidden width for summary encoder, velocity MLP, and ratio head.
    pub hidden_dim: usize,
    /// Base distribution (default: Student-$t$ with `df = 6.0 > 4.0`).
    pub base_dist: BaseDistribution,
    /// ODE integrator for sampling and log-density (default: `Rk4`).
    pub integrator: OdeIntegrator,
    /// Number of ODE integration steps (default: `16`).
    pub n_ode_steps: usize,
    /// Divergence method for `log_prob` (default: `Exact`).
    pub divergence: DivergenceMethod,
    /// Training epochs.
    pub epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// L2 weight decay.
    pub weight_decay: f64,
    /// Relative weight on the contrastive `NRE` likelihood-ratio loss.
    pub ratio_loss_weight: f64,
    /// Optional weight on pathwise score-matching supervision (used when target scores are supplied).
    pub score_loss_weight: f64,
    /// Maximum number of reference training summaries cached for OOD energy distance.
    pub max_ref_summaries: usize,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for TailFlowConfig {
    fn default() -> Self {
        Self {
            data_dim: 2,
            param_dim: 2,
            summary_dim: 16,
            hidden_dim: 32,
            base_dist: BaseDistribution::StudentT { df: 6.0 },
            integrator: OdeIntegrator::Rk4,
            n_ode_steps: 16,
            divergence: DivergenceMethod::Exact,
            epochs: 60,
            batch_size: 32,
            learning_rate: 4e-3,
            weight_decay: 1e-4,
            ratio_loss_weight: 0.5,
            score_loss_weight: 0.1,
            max_ref_summaries: 128,
            seed: 42,
        }
    }
}

/// Summary returned by [`TailFlowSbi::fit`] or [`TailFlowSbi::fit_multifidelity`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TailFlowTrainingSummary {
    /// Number of training pairs.
    pub n_train: usize,
    /// Initial flow-matching MSE loss.
    pub initial_flow_loss: f64,
    /// Final flow-matching MSE loss.
    pub final_flow_loss: f64,
    /// Final contrastive binary cross-entropy loss of the likelihood-ratio head `r_omega`.
    pub final_ratio_loss: f64,
}

/// Output of [`TailFlowSbi::sample_with_prior_shift`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriorShiftResult {
    /// Proposal draws from `q_psi(. | y_obs)` (or defensive mixture).
    pub proposal_draws: Vec<Vec<f64>>,
    /// Importance-resampled draws targeting `p_new(theta) * r_omega(y_obs, theta)^beta`.
    pub resampled_draws: Vec<Vec<f64>>,
    /// Raw log importance weights `log p_new(theta) + beta * log r_omega(y_obs, theta) - log q(theta | y_obs)`.
    pub log_weights: Vec<f64>,
    /// Importance-weighted posterior mean under the shifted prior.
    pub weighted_mean: Vec<f64>,
    /// Kish effective sample size.
    pub ess: f64,
    /// Paper 14 HZ-PSIS Pareto tail index `k_hat` (if finite).
    pub psis_k_hat: Option<f64>,
}

/// Output of online OOD / misspecification detection ([`TailFlowSbi::detect_ood`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OodDiagnostic {
    /// Variance of `log q_psi(theta | y_obs) - (log p_train(theta) + log r_omega(y_obs, theta))`.
    pub ood_ratio_var: f64,
    /// Normalized summary-space energy distance from `s_phi(y_obs)` to the training summary cloud.
    pub summary_energy_distance: f64,
    /// `true` iff either discrepancy exceeds its threshold, signaling local `TSNPE` refinement
    /// or power-posterior tempering.
    pub is_ood: bool,
}

/// Output of OOD-aware power-posterior tempering ([`TailFlowSbi::sample_with_ood_tempering`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OodTemperedResult {
    /// Online OOD diagnostic evaluated at `y_obs`.
    pub ood: OodDiagnostic,
    /// Selected likelihood-ratio tempering exponent `beta* in (0, 1]` (`1.0` when in-distribution).
    pub beta_star: f64,
    /// Prior-shift / power-posterior importance-sampling result evaluated at `beta*`.
    pub posterior: PriorShiftResult,
}

/// Configuration for multi-fidelity coupled control-variate training.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiFidelityConfig {
    /// Number of training epochs.
    pub epochs: usize,
    /// Low-fidelity mini-batch size `N_L`.
    pub low_batch_size: usize,
    /// Coupled high/low mini-batch size `N_C`.
    pub coupled_batch_size: usize,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// L2 weight decay.
    pub weight_decay: f64,
}

impl Default for MultiFidelityConfig {
    fn default() -> Self {
        Self {
            epochs: 50,
            low_batch_size: 32,
            coupled_batch_size: 16,
            learning_rate: 4e-3,
            weight_decay: 1e-4,
        }
    }
}

/// Result of the exact coupled control-variate gradient estimator
/// `g_mf = mean(g_L) + mean(g_H_coupled - g_L_coupled)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoupledControlVariateEstimate {
    /// Unbiased coupled gradient estimate `g_mf`.
    pub gradient: Vec<f64>,
    /// Estimated total variance (trace of covariance) of `g_mf`.
    pub mf_variance_trace: f64,
    /// Estimated total variance (trace of covariance) of high-fidelity-only mean `mean(g_H)`.
    pub high_only_variance_trace: f64,
    /// Empirical correlation between coupled `g_H` and `g_L` gradients.
    pub coupling_correlation: f64,
}

/// Compute the exact unbiased multi-fidelity coupled control-variate gradient estimator:
///
/// `g_mf = mean(grads_low_only) + mean(grads_coupled_high - grads_coupled_low)`.
///
/// Satisfies `E[g_mf] = E[g_H]` for any coupling sharing random numbers `(y_H, y_L)`!
///
/// # Errors
/// Returns [`SbiError`] if slices are empty or gradient dimensions mismatch.
pub fn compute_coupled_gradient(
    grads_low_only: &[Vec<f64>],
    grads_coupled_high: &[Vec<f64>],
    grads_coupled_low: &[Vec<f64>],
) -> Result<CoupledControlVariateEstimate, SbiError> {
    if grads_low_only.is_empty()
        || grads_coupled_high.is_empty()
        || grads_coupled_high.len() != grads_coupled_low.len()
    {
        return Err(SbiError::InsufficientData {
            detail:
                "coupled gradient requires non-empty low-only and matched coupled high/low batches"
                    .to_owned(),
        });
    }
    let p = grads_low_only[0].len();
    if p == 0
        || grads_low_only.iter().any(|g| g.len() != p)
        || grads_coupled_high.iter().any(|g| g.len() != p)
        || grads_coupled_low.iter().any(|g| g.len() != p)
    {
        return Err(SbiError::DimensionMismatch {
            expected: p,
            actual: 0,
        });
    }

    let n_l = grads_low_only.len() as f64;
    let n_c = grads_coupled_high.len() as f64;

    let mut mean_l = vec![0.0; p];
    for g in grads_low_only {
        for j in 0..p {
            mean_l[j] += g[j];
        }
    }
    for v in &mut mean_l {
        *v /= n_l;
    }

    let mut mean_diff = vec![0.0; p];
    let mut mean_h = vec![0.0; p];
    let mut mean_lc = vec![0.0; p];
    for i in 0..grads_coupled_high.len() {
        for j in 0..p {
            let gh = grads_coupled_high[i][j];
            let gl = grads_coupled_low[i][j];
            mean_h[j] += gh;
            mean_lc[j] += gl;
            mean_diff[j] += gh - gl;
        }
    }
    for j in 0..p {
        mean_h[j] /= n_c;
        mean_lc[j] /= n_c;
        mean_diff[j] /= n_c;
    }

    let mut gradient = vec![0.0; p];
    for j in 0..p {
        gradient[j] = mean_l[j] + mean_diff[j];
    }

    // Estimate variance trace of g_mf = Var(g_L)/N_L + Var(g_H - g_L)/N_C vs Var(g_H)/N_C.
    let mut var_l = 0.0;
    if grads_low_only.len() >= 2 {
        let denom = n_l - 1.0;
        for g in grads_low_only {
            for j in 0..p {
                let d = g[j] - mean_l[j];
                var_l += d * d;
            }
        }
        var_l /= denom;
    }
    let mut var_diff = 0.0;
    let mut var_h = 0.0;
    let mut var_lc = 0.0;
    let mut cov_hl = 0.0;
    if grads_coupled_high.len() >= 2 {
        let denom = n_c - 1.0;
        for i in 0..grads_coupled_high.len() {
            for j in 0..p {
                let dh = grads_coupled_high[i][j] - mean_h[j];
                let dl = grads_coupled_low[i][j] - mean_lc[j];
                let dd = (grads_coupled_high[i][j] - grads_coupled_low[i][j]) - mean_diff[j];
                var_h += dh * dh;
                var_lc += dl * dl;
                var_diff += dd * dd;
                cov_hl += dh * dl;
            }
        }
        var_h /= denom;
        var_lc /= denom;
        var_diff /= denom;
        cov_hl /= denom;
    }
    let mf_variance_trace = var_l / n_l + var_diff / n_c;
    let high_only_variance_trace = var_h / n_c;
    let corr_denom = (var_h * var_lc).sqrt();
    let coupling_correlation = if corr_denom > 1e-15 {
        (cov_hl / corr_denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    Ok(CoupledControlVariateEstimate {
        gradient,
        mf_variance_trace,
        high_only_variance_trace,
        coupling_correlation,
    })
}

/// Optimal Neyman multi-fidelity sample allocation result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NeymanAllocation {
    /// Continuous optimal sample counts `n_m = (B / sum_k w_k sigma_k sqrt(c_k)) * (w_m sigma_m / sqrt(c_m))`.
    pub continuous_counts: Vec<f64>,
    /// Rounded integer sample counts (`>= 1` for each positive-mass fidelity).
    pub integer_counts: Vec<usize>,
    /// Optimal estimator variance `sum_m (w_m sigma_m)^2 / n_m` under continuous counts.
    pub optimal_variance: f64,
    /// Total compute cost consumed by `integer_counts`.
    pub total_cost: f64,
}

/// Compute exact **Neyman optimal fidelity allocation** proportional to `mass * grad_sd / sqrt(cost)`
/// under compute budget `total_budget`:
///
/// `n_m* = (total_budget / Z) * (mass_m * grad_sd_m / sqrt(cost_m))`,
/// where `Z = sum_k mass_k * grad_sd_k * sqrt(cost_k)`.
///
/// # Errors
/// Returns [`SbiError`] if slices are empty, mismatched, or contain non-positive costs/budget.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn optimal_neyman_allocation(
    masses: &[f64],
    grad_sds: &[f64],
    costs: &[f64],
    total_budget: f64,
) -> Result<NeymanAllocation, SbiError> {
    let m = masses.len();
    if m == 0 || grad_sds.len() != m || costs.len() != m {
        return Err(SbiError::InvalidConfig {
            detail: "masses, grad_sds, and costs must be non-empty and have equal length"
                .to_owned(),
        });
    }
    if !total_budget.is_finite() || total_budget <= 0.0 {
        return Err(SbiError::InvalidConfig {
            detail: format!("total_budget must be finite and > 0, got {total_budget}"),
        });
    }
    let mut z = 0.0;
    for i in 0..m {
        if !masses[i].is_finite()
            || masses[i] < 0.0
            || !grad_sds[i].is_finite()
            || grad_sds[i] < 0.0
            || !costs[i].is_finite()
            || costs[i] <= 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: "masses and grad_sds must be finite >= 0 and costs must be finite > 0"
                    .to_owned(),
            });
        }
        z += masses[i] * grad_sds[i] * costs[i].sqrt();
    }
    if z <= 0.0 {
        return Err(SbiError::InvalidConfig {
            detail: "at least one fidelity must have positive mass * grad_sd".to_owned(),
        });
    }

    let mut continuous_counts = Vec::with_capacity(m);
    let mut integer_counts = Vec::with_capacity(m);
    let mut optimal_variance = 0.0;
    let mut total_cost = 0.0;
    for i in 0..m {
        let n_f = (total_budget / z) * (masses[i] * grad_sds[i] / costs[i].sqrt());
        continuous_counts.push(n_f);
        let n_i = if masses[i] * grad_sds[i] > 0.0 {
            (n_f.round() as usize).max(1)
        } else {
            0
        };
        integer_counts.push(n_i);
        if n_f > 0.0 {
            let wm_sm = masses[i] * grad_sds[i];
            optimal_variance += (wm_sm * wm_sm) / n_f;
        }
        total_cost += (n_i as f64) * costs[i];
    }

    Ok(NeymanAllocation {
        continuous_counts,
        integer_counts,
        optimal_variance,
        total_cost,
    })
}

/// Heavy-Tailed Multi-Fidelity Flow Matching & Coupled Prior-Free NPE/NLE (`TailFlow-SBI`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TailFlowSbi {
    config: TailFlowConfig,
    mu_y: Vec<f64>,
    sd_y: Vec<f64>,
    mu_th: Vec<f64>,
    sd_th: Vec<f64>,
    log_det_sd_th: f64,
    /// Shared flat summary encoder `s_phi(y)` (used when `trial_encoder` is `None`).
    encoder: ResMlp,
    /// Optional permutation-invariant `DeepSetEncoder` for exchangeable trial sets `y_{1:M}`.
    #[serde(default)]
    trial_encoder: Option<DeepSetEncoder>,
    /// Conditional velocity network `v_psi(t, x_t | s_phi(y))`.
    velocity_net: ResMlp,
    /// Coupled prior-free likelihood-ratio head `log r_omega(y, theta) = f_omega(s_phi(y), theta)`.
    ratio_net: ResMlp,
    /// Reference training summaries cached for online OOD energy distance.
    ref_summaries: Vec<Vec<f64>>,
    /// Mean pairwise distance within `ref_summaries` for scale-free energy distance.
    ref_mean_pairwise_dist: f64,
}

impl TailFlowSbi {
    /// Construct an untrained [`TailFlowSbi`] model from `config` using the default flat
    /// [`ResMlp`] summary encoder.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if dimensions, ODE steps, or Student-$t$ `df <= 4.0`
    /// are invalid.
    pub fn new(config: TailFlowConfig) -> Result<Self, SbiError> {
        Self::new_internal(config, None)
    }

    /// Construct an untrained [`TailFlowSbi`] model equipped with a permutation-invariant
    /// [`DeepSetEncoder`] for variable-length exchangeable trial sets `y_{1:M}` where each item
    /// has dimension `item_dim == config.data_dim`.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] or [`SbiError::DimensionMismatch`] if dimensions,
    /// ODE steps, or Student-$t$ `df <= 4.0` are invalid.
    pub fn new_with_trial_set_encoder(
        config: TailFlowConfig,
        item_dim: usize,
        hyper_dim: usize,
        elem_hidden: usize,
    ) -> Result<Self, SbiError> {
        if item_dim != config.data_dim {
            return Err(SbiError::DimensionMismatch {
                expected: config.data_dim,
                actual: item_dim,
            });
        }
        let mut ds_rng = Substream::new(config.seed, PhaseDomain::Pilot, 0, 1);
        let ds = DeepSetEncoder::new(
            item_dim,
            hyper_dim,
            elem_hidden,
            config.summary_dim,
            &mut ds_rng,
        )?;
        Self::new_internal(config, Some(ds))
    }

    fn new_internal(
        config: TailFlowConfig,
        trial_encoder: Option<DeepSetEncoder>,
    ) -> Result<Self, SbiError> {
        if config.data_dim == 0
            || config.param_dim == 0
            || config.summary_dim == 0
            || config.hidden_dim == 0
            || config.n_ode_steps == 0
        {
            return Err(SbiError::InvalidConfig {
                detail: "TailFlowSbi dimensions and n_ode_steps must be positive".to_owned(),
            });
        }
        if let BaseDistribution::StudentT { df } = config.base_dist
            && (!df.is_finite() || df <= 4.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("TailFlowSbi Student-t base requires df > 4.0, got {df}"),
            });
        }

        let mut rng = Substream::new(config.seed, PhaseDomain::Pilot, 0, 0);
        let encoder = ResMlp::new(
            config.data_dim,
            config.hidden_dim,
            config.summary_dim,
            0.7,
            &mut rng,
        );
        // Velocity input: [x_t (param_dim), sin(pi*t), cos(pi*t), t, summary (summary_dim)]
        let vel_in = config.param_dim + 3 + config.summary_dim;
        let velocity_net = ResMlp::new(vel_in, config.hidden_dim, config.param_dim, 0.2, &mut rng);
        // Ratio head input: [summary (summary_dim), theta_std (param_dim)] -> scalar logit
        let ratio_in = config.summary_dim + config.param_dim;
        let ratio_net = ResMlp::new(ratio_in, config.hidden_dim, 1, 0.2, &mut rng);

        Ok(Self {
            mu_y: vec![0.0; config.data_dim],
            sd_y: vec![1.0; config.data_dim],
            mu_th: vec![0.0; config.param_dim],
            sd_th: vec![1.0; config.param_dim],
            log_det_sd_th: 0.0,
            encoder,
            trial_encoder,
            velocity_net,
            ratio_net,
            ref_summaries: Vec::new(),
            ref_mean_pairwise_dist: 1.0,
            config,
        })
    }

    /// Reference to the configuration.
    #[must_use]
    pub const fn config(&self) -> &TailFlowConfig {
        &self.config
    }

    /// Returns `true` if this model uses an exchangeable [`DeepSetEncoder`] for trial sets.
    #[must_use]
    pub const fn has_trial_set_encoder(&self) -> bool {
        self.trial_encoder.is_some()
    }

    /// Optional reference to the [`DeepSetEncoder`] when constructed via
    /// [`Self::new_with_trial_set_encoder`].
    #[must_use]
    pub const fn trial_set_encoder(&self) -> Option<&DeepSetEncoder> {
        self.trial_encoder.as_ref()
    }

    fn total_params(&self) -> usize {
        let enc_params = self
            .trial_encoder
            .as_ref()
            .map_or_else(|| self.encoder.param_count(), DeepSetEncoder::param_count);
        enc_params + self.velocity_net.param_count() + self.ratio_net.param_count()
    }

    fn flatten_params(&self) -> Vec<f64> {
        let mut p = Vec::with_capacity(self.total_params());
        self.encoder.append_params(&mut p);
        self.velocity_net.append_params(&mut p);
        self.ratio_net.append_params(&mut p);
        p
    }

    fn load_params(&mut self, src: &[f64]) {
        let mut off = 0;
        self.encoder.load_params(src, &mut off);
        self.velocity_net.load_params(src, &mut off);
        self.ratio_net.load_params(src, &mut off);
    }

    fn standardize_y(&self, y: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.config.data_dim);
        for j in 0..self.config.data_dim {
            out.push((y[j] - self.mu_y[j]) / self.sd_y[j]);
        }
        out
    }

    fn standardize_theta(&self, theta: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.config.param_dim);
        for j in 0..self.config.param_dim {
            out.push((theta[j] - self.mu_th[j]) / self.sd_th[j]);
        }
        out
    }

    fn unstandardize_theta(&self, theta_std: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.config.param_dim);
        for j in 0..self.config.param_dim {
            out.push(self.mu_th[j] + self.sd_th[j] * theta_std[j]);
        }
        out
    }

    fn fit_standardizers(&mut self, ys: &[Vec<f64>], thetas: &[Vec<f64>]) {
        let n = ys.len() as f64;
        let dy = self.config.data_dim;
        let dt = self.config.param_dim;
        self.mu_y.fill(0.0);
        self.sd_y.fill(0.0);
        self.mu_th.fill(0.0);
        self.sd_th.fill(0.0);
        for i in 0..ys.len() {
            for j in 0..dy {
                self.mu_y[j] += ys[i][j];
            }
            for j in 0..dt {
                self.mu_th[j] += thetas[i][j];
            }
        }
        for j in 0..dy {
            self.mu_y[j] /= n;
        }
        for j in 0..dt {
            self.mu_th[j] /= n;
        }
        for i in 0..ys.len() {
            for j in 0..dy {
                let d = ys[i][j] - self.mu_y[j];
                self.sd_y[j] += d * d;
            }
            for j in 0..dt {
                let d = thetas[i][j] - self.mu_th[j];
                self.sd_th[j] += d * d;
            }
        }
        self.log_det_sd_th = 0.0;
        for j in 0..dy {
            self.sd_y[j] = (self.sd_y[j] / n).sqrt().max(1e-4);
        }
        for j in 0..dt {
            self.sd_th[j] = (self.sd_th[j] / n).sqrt().max(1e-4);
            self.log_det_sd_th += self.sd_th[j].ln();
        }
    }

    fn update_reference_summaries(&mut self, ys: &[Vec<f64>]) {
        let cap = self.config.max_ref_summaries.min(ys.len());
        let stride = (ys.len() / cap.max(1)).max(1);
        let mut refs = Vec::with_capacity(cap);
        let mut s = vec![0.0; self.config.summary_dim];
        let mut idx = 0;
        while idx < ys.len() && refs.len() < cap {
            let y_std = self.standardize_y(&ys[idx]);
            self.encoder.forward(&y_std, &mut s);
            refs.push(s.clone());
            idx += stride;
        }
        self.set_reference_summaries(refs);
    }

    fn update_reference_summaries_trial_sets(
        &mut self,
        trial_sets: &[Vec<Vec<f64>>],
        hyperparams: &[Vec<f64>],
    ) {
        let cap = self.config.max_ref_summaries.min(trial_sets.len());
        let stride = (trial_sets.len() / cap.max(1)).max(1);
        let mut refs = Vec::with_capacity(cap);
        let mut idx = 0;
        while idx < trial_sets.len() && refs.len() < cap {
            if let Ok(s) = self.encode_trial_set_summary(&trial_sets[idx], &hyperparams[idx]) {
                refs.push(s);
            }
            idx += stride;
        }
        self.set_reference_summaries(refs);
    }

    fn set_reference_summaries(&mut self, refs: Vec<Vec<f64>>) {
        let m = refs.len();
        let mut sum_dist = 0.0;
        let mut count = 0_usize;
        for i in 0..m {
            for j in (i + 1)..m {
                sum_dist += l2_dist(&refs[i], &refs[j]);
                count += 1;
            }
        }
        self.ref_mean_pairwise_dist = if count > 0 {
            (sum_dist / (count as f64)).max(1e-6)
        } else {
            1.0
        };
        self.ref_summaries = refs;
    }

    fn fit_standardizers_trial_sets(&mut self, trial_sets: &[Vec<Vec<f64>>], thetas: &[Vec<f64>]) {
        let item_dim = self.config.data_dim;
        let dt = self.config.param_dim;
        self.mu_y.fill(0.0);
        self.sd_y.fill(0.0);
        self.mu_th.fill(0.0);
        self.sd_th.fill(0.0);

        let mut total_items = 0_usize;
        for items in trial_sets {
            for item in items {
                for j in 0..item_dim {
                    self.mu_y[j] += item[j];
                }
                total_items += 1;
            }
        }
        let n_items_f = total_items.max(1) as f64;
        for j in 0..item_dim {
            self.mu_y[j] /= n_items_f;
        }
        for items in trial_sets {
            for item in items {
                for j in 0..item_dim {
                    let d = item[j] - self.mu_y[j];
                    self.sd_y[j] += d * d;
                }
            }
        }
        for j in 0..item_dim {
            self.sd_y[j] = (self.sd_y[j] / n_items_f).sqrt().max(1e-4);
        }

        let n_f = thetas.len() as f64;
        for th in thetas {
            for j in 0..dt {
                self.mu_th[j] += th[j];
            }
        }
        for j in 0..dt {
            self.mu_th[j] /= n_f;
        }
        for th in thetas {
            for j in 0..dt {
                let d = th[j] - self.mu_th[j];
                self.sd_th[j] += d * d;
            }
        }
        self.log_det_sd_th = 0.0;
        for j in 0..dt {
            self.sd_th[j] = (self.sd_th[j] / n_f).sqrt().max(1e-4);
            self.log_det_sd_th += self.sd_th[j].ln();
        }
    }

    fn standardize_items(&self, items: &[Vec<f64>]) -> Vec<Vec<f64>> {
        items.iter().map(|it| self.standardize_y(it)).collect()
    }

    fn sample_base(&self, rng: &mut Substream, out: &mut [f64]) {
        match self.config.base_dist {
            BaseDistribution::StudentT { df } => sample_standard_t(df, rng, out),
            BaseDistribution::Gaussian => rng.fill_normal_f64(out),
        }
    }

    fn base_log_prob(&self, x0: &[f64]) -> f64 {
        match self.config.base_dist {
            BaseDistribution::StudentT { df } => log_pdf_standard_t(x0, df),
            BaseDistribution::Gaussian => log_pdf_standard_normal(x0),
        }
    }

    fn build_vel_input(x: &[f64], t: f64, summary: &[f64], dst: &mut Vec<f64>) {
        dst.clear();
        dst.extend_from_slice(x);
        let (st, ct) = (PI * t).sin_cos();
        dst.push(st);
        dst.push(ct);
        dst.push(t);
        dst.extend_from_slice(summary);
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_velocity_batch(
        &self,
        xs: &[f64],
        t: f64,
        summary: &[f64],
        n: usize,
        vel_in: &mut [f64],
        out: &mut [f64],
        ws: &mut ResMlpBatchWorkspace,
    ) {
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let vel_dim = d + 3 + sd;
        let (st, ct) = (PI * t).sin_cos();
        for i in 0..n {
            let row = &mut vel_in[i * vel_dim..(i + 1) * vel_dim];
            row[..d].copy_from_slice(&xs[i * d..(i + 1) * d]);
            row[d] = st;
            row[d + 1] = ct;
            row[d + 2] = t;
            row[d + 3..].copy_from_slice(summary);
        }
        self.velocity_net.forward_batch(vel_in, n, out, ws);
    }

    fn fold_summary_bias(&self, summary: &[f64]) -> Vec<f64> {
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let h = self.velocity_net.hidden_dim;
        let vel_dim = d + 3 + sd;
        let mut b0_summary = self.velocity_net.l0.b.clone();
        for k in 0..h {
            let row = &self.velocity_net.l0.w[k * vel_dim + d + 3..k * vel_dim + d + 3 + sd];
            let mut acc = 0.0;
            for s in 0..sd {
                acc += row[s] * summary[s];
            }
            b0_summary[k] += acc;
        }
        b0_summary
    }

    #[inline]
    fn fill_stage_bias(&self, b0_summary: &[f64], t: f64, b0_stage: &mut [f64]) {
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let h = self.velocity_net.hidden_dim;
        let vel_dim = d + 3 + sd;
        let (st, ct) = (PI * t).sin_cos();
        for k in 0..h {
            let base = k * vel_dim + d;
            b0_stage[k] = b0_summary[k]
                + self.velocity_net.l0.w[base] * st
                + self.velocity_net.l0.w[base + 1] * ct
                + self.velocity_net.l0.w[base + 2] * t;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_velocity_and_div_chunk(
        &self,
        xs: &[f64],
        t: f64,
        b0_summary: &[f64],
        precomp: &ResMlpTracePrecomp,
        n: usize,
        rngs: Option<&mut [Substream]>,
        vel_out: &mut [f64],
        div_out: Option<&mut [f64]>,
        b0_stage: &mut [f64],
        ws: &mut ResMlpDivWorkspace,
    ) {
        self.fill_stage_bias(b0_summary, t, b0_stage);
        self.velocity_net
            .forward_prefix_batch(xs, b0_stage, precomp, n, vel_out, ws);
        if let Some(div_buf) = div_out {
            match self.config.divergence {
                DivergenceMethod::Exact => {
                    ResMlp::exact_trace_from_workspace(precomp, n, div_buf, ws);
                }
                DivergenceMethod::Hutchinson { n_probes } => {
                    if let Some(rng_slice) = rngs {
                        self.velocity_net.hutchinson_trace_from_workspace(
                            precomp, n_probes, n, rng_slice, div_buf, ws,
                        );
                    }
                }
            }
        }
    }

    /// Encode observation `y` into the shared summary embedding `s_phi(y)`.
    ///
    /// When constructed with [`Self::new_with_trial_set_encoder`], `y` is interpreted as
    /// flattened items of dimension `config.data_dim` with empty `hyperparams`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if `y.len()` is incompatible with `data_dim`.
    pub fn encode_summary(&self, y: &[f64]) -> Result<Vec<f64>, SbiError> {
        if let Some(ds) = &self.trial_encoder {
            let item_dim = ds.item_dim();
            if y.is_empty() || !y.len().is_multiple_of(item_dim) {
                return Err(SbiError::DimensionMismatch {
                    expected: item_dim,
                    actual: y.len(),
                });
            }
            let items: Vec<Vec<f64>> = y.chunks_exact(item_dim).map(<[f64]>::to_vec).collect();
            return self.encode_trial_set_summary(&items, &[]);
        }
        if y.len() != self.config.data_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.config.data_dim,
                actual: y.len(),
            });
        }
        let y_std = self.standardize_y(y);
        let mut s = vec![0.0; self.config.summary_dim];
        self.encoder.forward(&y_std, &mut s);
        Ok(s)
    }

    /// Encode an exchangeable trial set `items: [M][item_dim]` and `hyperparams` into the
    /// permutation-invariant summary embedding using the attached [`DeepSetEncoder`].
    ///
    /// # Errors
    /// Returns [`SbiError`] if no [`DeepSetEncoder`] is configured or dimensions mismatch.
    pub fn encode_trial_set_summary(
        &self,
        items: &[Vec<f64>],
        hyperparams: &[f64],
    ) -> Result<Vec<f64>, SbiError> {
        let ds = self
            .trial_encoder
            .as_ref()
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "TailFlowSbi has no DeepSetEncoder; use new_with_trial_set_encoder"
                    .to_owned(),
            })?;
        for item in items {
            if item.len() != self.config.data_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: self.config.data_dim,
                    actual: item.len(),
                });
            }
        }
        let items_std = self.standardize_items(items);
        ds.encode(&items_std, hyperparams)
    }

    fn log_likelihood_ratio_batch_from_summary(
        &self,
        summary: &[f64],
        thetas: &[Vec<f64>],
    ) -> Result<Vec<f64>, SbiError> {
        const CHUNK: usize = 64;
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        for th in thetas {
            if th.len() != d {
                return Err(SbiError::DimensionMismatch {
                    expected: d,
                    actual: th.len(),
                });
            }
        }
        if thetas.is_empty() {
            return Ok(Vec::new());
        }
        let in_dim = sd + d;
        let mut out_all = Vec::with_capacity(thetas.len());
        let mut inp = vec![0.0; CHUNK.min(thetas.len()) * in_dim];
        let mut chunk_out = vec![0.0; CHUNK.min(thetas.len())];
        let mut ws = ResMlpBatchWorkspace::new();

        for chunk in thetas.chunks(CHUNK) {
            let bs = chunk.len();
            for (i, th) in chunk.iter().enumerate() {
                let row = &mut inp[i * in_dim..(i + 1) * in_dim];
                row[..sd].copy_from_slice(summary);
                for j in 0..d {
                    row[sd + j] = (th[j] - self.mu_th[j]) / self.sd_th[j];
                }
            }
            self.ratio_net
                .forward_batch(&inp[..bs * in_dim], bs, &mut chunk_out[..bs], &mut ws);
            out_all.extend_from_slice(&chunk_out[..bs]);
        }
        Ok(out_all)
    }

    fn log_likelihood_ratio_from_summary(
        &self,
        summary: &[f64],
        theta: &[f64],
    ) -> Result<f64, SbiError> {
        if theta.len() != self.config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.config.param_dim,
                actual: theta.len(),
            });
        }
        let th_std = self.standardize_theta(theta);
        let mut inp = Vec::with_capacity(self.config.summary_dim + self.config.param_dim);
        inp.extend_from_slice(summary);
        inp.extend_from_slice(&th_std);
        let mut out = [0.0_f64; 1];
        self.ratio_net.forward(&inp, &mut out);
        Ok(out[0])
    }

    /// Evaluate the coupled prior-free log likelihood-ratio head
    /// `log r_omega(y, theta) approx log(p(y | theta) / p(y))`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] on mismatched dimensions.
    pub fn log_likelihood_ratio(&self, y: &[f64], theta: &[f64]) -> Result<f64, SbiError> {
        let summary = self.encode_summary(y)?;
        self.log_likelihood_ratio_from_summary(&summary, theta)
    }

    /// Evaluate the coupled prior-free log likelihood-ratio head for an exchangeable trial set.
    ///
    /// # Errors
    /// Returns [`SbiError`] if no [`DeepSetEncoder`] is configured or dimensions mismatch.
    pub fn log_likelihood_ratio_trial_set(
        &self,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        theta: &[f64],
    ) -> Result<f64, SbiError> {
        let summary = self.encode_trial_set_summary(items, hyperparams)?;
        self.log_likelihood_ratio_from_summary(&summary, theta)
    }

    fn sample_posterior_from_summary(
        &self,
        n: usize,
        summary: &[f64],
        rng: &mut Substream,
    ) -> Vec<Vec<f64>> {
        if n == 0 {
            return Vec::new();
        }
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let steps = self.config.n_ode_steps;
        let dt = 1.0 / (steps as f64);

        let mut x = vec![0.0; n * d];
        for i in 0..n {
            self.sample_base(rng, &mut x[i * d..(i + 1) * d]);
        }

        let mut vel_in = vec![0.0; n * (d + 3 + sd)];
        let mut k1 = vec![0.0; n * d];
        let mut k2 = vec![0.0; n * d];
        let mut k3 = vec![0.0; n * d];
        let mut k4 = vec![0.0; n * d];
        let mut tmp = vec![0.0; n * d];
        let mut ws = ResMlpBatchWorkspace::new();

        for s in 0..steps {
            let t = (s as f64) * dt;
            match self.config.integrator {
                OdeIntegrator::Midpoint => {
                    self.eval_velocity_batch(&x, t, summary, n, &mut vel_in, &mut k1, &mut ws);
                    for j in 0..(n * d) {
                        tmp[j] = x[j] + 0.5 * dt * k1[j];
                    }
                    self.eval_velocity_batch(
                        &tmp,
                        t + 0.5 * dt,
                        summary,
                        n,
                        &mut vel_in,
                        &mut k2,
                        &mut ws,
                    );
                    for j in 0..(n * d) {
                        x[j] += dt * k2[j];
                    }
                }
                OdeIntegrator::Rk4 => {
                    self.eval_velocity_batch(&x, t, summary, n, &mut vel_in, &mut k1, &mut ws);
                    for j in 0..(n * d) {
                        tmp[j] = x[j] + 0.5 * dt * k1[j];
                    }
                    self.eval_velocity_batch(
                        &tmp,
                        t + 0.5 * dt,
                        summary,
                        n,
                        &mut vel_in,
                        &mut k2,
                        &mut ws,
                    );
                    for j in 0..(n * d) {
                        tmp[j] = x[j] + 0.5 * dt * k2[j];
                    }
                    self.eval_velocity_batch(
                        &tmp,
                        t + 0.5 * dt,
                        summary,
                        n,
                        &mut vel_in,
                        &mut k3,
                        &mut ws,
                    );
                    for j in 0..(n * d) {
                        tmp[j] = x[j] + dt * k3[j];
                    }
                    self.eval_velocity_batch(
                        &tmp,
                        t + dt,
                        summary,
                        n,
                        &mut vel_in,
                        &mut k4,
                        &mut ws,
                    );
                    for j in 0..(n * d) {
                        x[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.unstandardize_theta(&x[i * d..(i + 1) * d]));
        }
        out
    }

    /// Sample `n` posterior draws `theta ~ q_psi(. | y_obs)` by integrating the conditional
    /// velocity ODE forward from `t = 0` to `t = 1`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if `y_obs.len() != data_dim`.
    pub fn sample_posterior(
        &self,
        n: usize,
        y_obs: &[f64],
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let summary = self.encode_summary(y_obs)?;
        Ok(self.sample_posterior_from_summary(n, &summary, rng))
    }

    /// Sample `n` posterior draws conditioned on an exchangeable trial set `(items, hyperparams)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if no [`DeepSetEncoder`] is configured or dimensions mismatch.
    pub fn sample_posterior_trial_set(
        &self,
        n: usize,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let summary = self.encode_trial_set_summary(items, hyperparams)?;
        Ok(self.sample_posterior_from_summary(n, &summary, rng))
    }

    /// Approximate conditional log-density `log q_psi(theta | context.data)` via backward
    /// RK4 ODE integration and divergence accumulation.
    ///
    /// Strictly for `T4`/`T5` calibration, OOD diagnostics, and conformal scoring — NOT an
    /// exact normalized proposal density (withheld from [`ExternalProposalAdapter::log_prob`]).
    ///
    /// # Errors
    /// Propagates dimension or numerical errors from [`Self::log_prob_posterior`].
    pub fn approx_log_prob(
        &self,
        theta: &[f64],
        context: ProposalContext<'_>,
    ) -> Result<f64, SbiError> {
        self.log_prob_posterior(theta, context.data)
    }

    #[allow(clippy::too_many_lines)]
    fn log_prob_chunk_from_precomp(
        &self,
        thetas: &[&[f64]],
        precomp: &ResMlpTracePrecomp,
        b0_summary: &[f64],
        bufs: &mut BackwardOdeScratch,
    ) -> Vec<f64> {
        let n = thetas.len();
        if n == 0 {
            return Vec::new();
        }
        let d = self.config.param_dim;
        let h = self.velocity_net.hidden_dim;
        let steps = self.config.n_ode_steps;
        let dt = if steps > 0 { 1.0 / (steps as f64) } else { 0.0 };

        bufs.ensure(n, d, h);
        let nd = n * d;
        let x = &mut bufs.x[..nd];
        for (i, th) in thetas.iter().enumerate() {
            let row = &mut x[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] = (th[j] - self.mu_th[j]) / self.sd_th[j];
            }
        }
        let int_div = &mut bufs.int_div[..n];
        int_div.fill(0.0);

        let mut rngs = match self.config.divergence {
            DivergenceMethod::Exact => None,
            DivergenceMethod::Hutchinson { .. } => Some(vec![
                Substream::new(
                    self.config.seed,
                    PhaseDomain::Production,
                    99,
                    0
                );
                n
            ]),
        };

        let tmp = &mut bufs.tmp[..nd];
        let k1 = &mut bufs.k1[..nd];
        let k2 = &mut bufs.k2[..nd];
        let k3 = &mut bufs.k3[..nd];
        let k4 = &mut bufs.k4[..nd];
        let div1 = &mut bufs.div1[..n];
        let div2 = &mut bufs.div2[..n];
        let div3 = &mut bufs.div3[..n];
        let div4 = &mut bufs.div4[..n];
        let b0_stage = &mut bufs.b0_stage[..h];
        let ws = &mut bufs.ws;

        for s in 0..steps {
            let t = 1.0 - (s as f64) * dt;
            match self.config.integrator {
                OdeIntegrator::Midpoint => {
                    // For Midpoint, stage 1 only needs velocity unless Hutchinson RNG advancement
                    // is required to stay bit-identical with the original stage-1 probe consumption.
                    let need_stage1_div =
                        matches!(self.config.divergence, DivergenceMethod::Hutchinson { .. });
                    self.eval_velocity_and_div_chunk(
                        x,
                        t,
                        b0_summary,
                        precomp,
                        n,
                        rngs.as_deref_mut(),
                        k1,
                        if need_stage1_div { Some(div1) } else { None },
                        b0_stage,
                        ws,
                    );
                    for j in 0..nd {
                        tmp[j] = x[j] - 0.5 * dt * k1[j];
                    }
                    self.eval_velocity_and_div_chunk(
                        tmp,
                        t - 0.5 * dt,
                        b0_summary,
                        precomp,
                        n,
                        rngs.as_deref_mut(),
                        k2,
                        Some(div2),
                        b0_stage,
                        ws,
                    );
                    for j in 0..nd {
                        x[j] -= dt * k2[j];
                    }
                    for i in 0..n {
                        int_div[i] += dt * div2[i];
                    }
                }
                OdeIntegrator::Rk4 => {
                    self.eval_velocity_and_div_chunk(
                        x,
                        t,
                        b0_summary,
                        precomp,
                        n,
                        rngs.as_deref_mut(),
                        k1,
                        Some(div1),
                        b0_stage,
                        ws,
                    );
                    for j in 0..nd {
                        tmp[j] = x[j] - 0.5 * dt * k1[j];
                    }
                    self.eval_velocity_and_div_chunk(
                        tmp,
                        t - 0.5 * dt,
                        b0_summary,
                        precomp,
                        n,
                        rngs.as_deref_mut(),
                        k2,
                        Some(div2),
                        b0_stage,
                        ws,
                    );
                    for j in 0..nd {
                        tmp[j] = x[j] - 0.5 * dt * k2[j];
                    }
                    self.eval_velocity_and_div_chunk(
                        tmp,
                        t - 0.5 * dt,
                        b0_summary,
                        precomp,
                        n,
                        rngs.as_deref_mut(),
                        k3,
                        Some(div3),
                        b0_stage,
                        ws,
                    );
                    for j in 0..nd {
                        tmp[j] = x[j] - dt * k3[j];
                    }
                    self.eval_velocity_and_div_chunk(
                        tmp,
                        t - dt,
                        b0_summary,
                        precomp,
                        n,
                        rngs.as_deref_mut(),
                        k4,
                        Some(div4),
                        b0_stage,
                        ws,
                    );
                    let dt6 = dt / 6.0;
                    for j in 0..nd {
                        x[j] -= dt6 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
                    }
                    for i in 0..n {
                        int_div[i] += dt6 * (div1[i] + 2.0 * div2[i] + 2.0 * div3[i] + div4[i]);
                    }
                }
            }
        }

        // log q(theta | y) = log p_0(x_0) - int_0^1 div v_t dt - sum_j ln sd_th[j]
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x_i = &x[i * d..(i + 1) * d];
            out.push(self.base_log_prob(x_i) - int_div[i] - self.log_det_sd_th);
        }
        out
    }

    fn log_prob_posterior_batch_from_summary(
        &self,
        thetas: &[Vec<f64>],
        summary: &[f64],
    ) -> Result<Vec<f64>, SbiError> {
        let d = self.config.param_dim;
        for th in thetas {
            if th.len() != d {
                return Err(SbiError::DimensionMismatch {
                    expected: d,
                    actual: th.len(),
                });
            }
        }
        if thetas.is_empty() {
            return Ok(Vec::new());
        }

        let precomp = self.velocity_net.prepare_trace_precomp(d);
        let b0_summary = self.fold_summary_bias(summary);

        #[cfg(feature = "parallel")]
        {
            let n = thetas.len();
            let chunk_size = if n >= 32 {
                n.div_ceil(rayon::current_num_threads().max(1))
                    .clamp(16, 64)
            } else {
                n
            };
            let out: Vec<f64> = thetas
                .par_chunks(chunk_size)
                .map_init(BackwardOdeScratch::new, |scratch, chunk| {
                    let refs: Vec<&[f64]> = chunk.iter().map(Vec::as_slice).collect();
                    self.log_prob_chunk_from_precomp(&refs, &precomp, &b0_summary, scratch)
                })
                .flatten()
                .collect();
            Ok(out)
        }

        #[cfg(not(feature = "parallel"))]
        {
            const CHUNK: usize = 64;
            let mut scratch = BackwardOdeScratch::new();
            let mut out = Vec::with_capacity(thetas.len());
            let mut refs: Vec<&[f64]> = Vec::with_capacity(CHUNK);
            for chunk in thetas.chunks(CHUNK) {
                refs.clear();
                refs.extend(chunk.iter().map(Vec::as_slice));
                out.extend_from_slice(&self.log_prob_chunk_from_precomp(
                    &refs,
                    &precomp,
                    &b0_summary,
                    &mut scratch,
                ));
            }
            Ok(out)
        }
    }

    fn log_prob_posterior_from_summary(
        &self,
        theta: &[f64],
        summary: &[f64],
    ) -> Result<f64, SbiError> {
        if theta.len() != self.config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.config.param_dim,
                actual: theta.len(),
            });
        }
        let precomp = self
            .velocity_net
            .prepare_trace_precomp(self.config.param_dim);
        let b0_summary = self.fold_summary_bias(summary);
        let mut scratch = BackwardOdeScratch::new();
        let refs = [theta];
        let out = self.log_prob_chunk_from_precomp(&refs, &precomp, &b0_summary, &mut scratch);
        Ok(out[0])
    }

    /// Evaluate approximate `log q_psi(theta | y_obs)` by integrating the flow ODE backward from `t = 1`
    /// to `t = 0` with instantaneous change-of-variables divergence tracking.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] on dimension mismatch.
    pub fn log_prob_posterior(&self, theta: &[f64], y_obs: &[f64]) -> Result<f64, SbiError> {
        let summary = self.encode_summary(y_obs)?;
        self.log_prob_posterior_from_summary(theta, &summary)
    }

    /// Evaluate approximate `log q_psi(theta_i | y_obs)` for a batch of particles `thetas` using
    /// batched backward ODE integration and analytical `O(H^2)` `ResMLP` Jacobian trace.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] on dimension mismatch.
    pub fn log_prob_posterior_batch(
        &self,
        thetas: &[Vec<f64>],
        y_obs: &[f64],
    ) -> Result<Vec<f64>, SbiError> {
        let summary = self.encode_summary(y_obs)?;
        self.log_prob_posterior_batch_from_summary(thetas, &summary)
    }

    /// Evaluate approximate `log q_psi(theta | items, hyperparams)` for an exchangeable trial set.
    ///
    /// # Errors
    /// Returns [`SbiError`] if no [`DeepSetEncoder`] is configured or dimensions mismatch.
    pub fn log_prob_posterior_trial_set(
        &self,
        theta: &[f64],
        items: &[Vec<f64>],
        hyperparams: &[f64],
    ) -> Result<f64, SbiError> {
        let summary = self.encode_trial_set_summary(items, hyperparams)?;
        self.log_prob_posterior_from_summary(theta, &summary)
    }

    /// Compute the per-example gradient of the combined flow-matching + contrastive ratio
    /// (+ optional pathwise score-matching) loss for a single `(y, theta, theta_neg)` triple.
    #[allow(clippy::too_many_lines)]
    fn single_pair_gradient(
        &self,
        y: &[f64],
        theta: &[f64],
        theta_neg: &[f64],
        target_score: Option<&[f64]>,
        rng: &mut Substream,
    ) -> (Vec<f64>, f64, f64) {
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let y_std = self.standardize_y(y);
        let th_std = self.standardize_theta(theta);
        let th_neg_std = self.standardize_theta(theta_neg);

        let mut enc_grads = ResMlpGrads::zeros_like(&self.encoder);
        let mut vel_grads = ResMlpGrads::zeros_like(&self.velocity_net);
        let mut rat_grads = ResMlpGrads::zeros_like(&self.ratio_net);

        let mut summary = vec![0.0; sd];
        let enc_cache = self.encoder.forward_cached(&y_std, &mut summary);
        let mut d_summary_total = vec![0.0; sd];

        // 1. Conditional Flow Matching loss: E[||v(t, x_t | s) - (x_1 - x_0)||^2] / d
        let mut x0 = vec![0.0; d];
        self.sample_base(rng, &mut x0);
        let t = rng.uniform_f64();
        let mut xt = vec![0.0; d];
        let mut u_t = vec![0.0; d];
        for j in 0..d {
            xt[j] = (1.0 - t) * x0[j] + t * th_std[j];
            u_t[j] = th_std[j] - x0[j];
        }
        let mut vel_in = Vec::with_capacity(d + 3 + sd);
        Self::build_vel_input(&xt, t, &summary, &mut vel_in);
        let mut v_pred = vec![0.0; d];
        let vel_cache = self.velocity_net.forward_cached(&vel_in, &mut v_pred);

        let mut flow_loss = 0.0;
        let mut dv = vec![0.0; d];
        let inv_d = 1.0 / (d as f64);
        for j in 0..d {
            let err = v_pred[j] - u_t[j];
            flow_loss += err * err * inv_d;
            dv[j] = 2.0 * err * inv_d;
        }
        let mut d_vel_in = vec![0.0; vel_in.len()];
        self.velocity_net
            .backward_accum(&vel_in, &dv, &vel_cache, &mut vel_grads, &mut d_vel_in);
        for j in 0..sd {
            d_summary_total[j] += d_vel_in[d + 3 + j];
        }

        // 2. Coupled Prior-Free Likelihood-Ratio Head (NRE contrastive BCE):
        // Paired (y, theta) -> label 1, marginal (y, theta_neg) -> label 0.
        let rw = self.config.ratio_loss_weight;
        let mut ratio_loss = 0.0;
        if rw > 0.0 {
            let mut rat_in_pos = Vec::with_capacity(sd + d);
            rat_in_pos.extend_from_slice(&summary);
            rat_in_pos.extend_from_slice(&th_std);
            let mut logit_pos = [0.0_f64; 1];
            let cache_pos = self.ratio_net.forward_cached(&rat_in_pos, &mut logit_pos);
            let p_pos = sigmoid(logit_pos[0]);
            ratio_loss -= p_pos.max(1e-12).ln();
            let d_logit_pos = [rw * (p_pos - 1.0)];
            let mut d_rat_in = vec![0.0; sd + d];
            self.ratio_net.backward_accum(
                &rat_in_pos,
                &d_logit_pos,
                &cache_pos,
                &mut rat_grads,
                &mut d_rat_in,
            );
            for j in 0..sd {
                d_summary_total[j] += d_rat_in[j];
            }

            // Optional pathwise score-matching supervision on log r_omega(y, theta)
            if let Some(score) = target_score
                && self.config.score_loss_weight > 0.0
                && score.len() == d
            {
                // Finite-difference directional derivative of score residual w.r.t. ratio head
                // (we already have d(logit_pos)/d(theta_std) via unit backward pass).
                let mut d_in_unit = vec![0.0; sd + d];
                let mut dummy = ResMlpGrads::zeros_like(&self.ratio_net);
                self.ratio_net.backward_accum(
                    &rat_in_pos,
                    &[1.0],
                    &cache_pos,
                    &mut dummy,
                    &mut d_in_unit,
                );
                let mut score_err = vec![0.0; d];
                for j in 0..d {
                    let pred_score = d_in_unit[sd + j] / self.sd_th[j];
                    score_err[j] = pred_score - score[j];
                }
                // Pull logit along score error direction via finite-difference tangent
                let eps = 1e-4;
                let mut rat_in_pert = rat_in_pos.clone();
                for j in 0..d {
                    rat_in_pert[sd + j] += eps * score_err[j] / self.sd_th[j];
                }
                let mut lp_pert = [0.0_f64; 1];
                let cache_pert = self.ratio_net.forward_cached(&rat_in_pert, &mut lp_pert);
                let sw = self.config.score_loss_weight / (eps * (d as f64));
                self.ratio_net.backward_accum(
                    &rat_in_pert,
                    &[sw],
                    &cache_pert,
                    &mut rat_grads,
                    &mut d_in_unit,
                );
                self.ratio_net.backward_accum(
                    &rat_in_pos,
                    &[-sw],
                    &cache_pos,
                    &mut rat_grads,
                    &mut d_in_unit,
                );
            }

            let mut rat_in_neg = Vec::with_capacity(sd + d);
            rat_in_neg.extend_from_slice(&summary);
            rat_in_neg.extend_from_slice(&th_neg_std);
            let mut logit_neg = [0.0_f64; 1];
            let cache_neg = self.ratio_net.forward_cached(&rat_in_neg, &mut logit_neg);
            let p_neg = sigmoid(logit_neg[0]);
            ratio_loss -= (1.0 - p_neg).max(1e-12).ln();
            let d_logit_neg = [rw * p_neg];
            self.ratio_net.backward_accum(
                &rat_in_neg,
                &d_logit_neg,
                &cache_neg,
                &mut rat_grads,
                &mut d_rat_in,
            );
            for j in 0..sd {
                d_summary_total[j] += d_rat_in[j];
            }
        }

        let mut d_y = vec![0.0; self.config.data_dim];
        self.encoder.backward_accum(
            &y_std,
            &d_summary_total,
            &enc_cache,
            &mut enc_grads,
            &mut d_y,
        );

        let mut flat = Vec::with_capacity(self.total_params());
        enc_grads.append_to(&mut flat);
        vel_grads.append_to(&mut flat);
        rat_grads.append_to(&mut flat);
        (flat, flow_loss, ratio_loss)
    }

    /// Shared batched OT-CFM + Multi-Negative `InfoNCE` (+ optional pathwise score-matching)
    /// forward/backward step on precomputed `summaries: [b_len, sd]` and `x1_batch: [b_len, d]`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn train_flow_and_ratio_batch(
        &self,
        summaries: &[f64],
        x1_batch: &[f64],
        cond_for_ot: &[f64],
        d_cond: usize,
        target_scores_batch: Option<&[f64]>,
        b_len: usize,
        bufs: &mut TailFlowBatchBuffers,
        rng: &mut Substream,
    ) {
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let vel_in_dim = d + 3 + sd;
        let rat_in_dim = sd + d;
        let inv_b = 1.0 / (b_len as f64);
        let inv_d = 1.0 / (d as f64);

        bufs.d_summaries[..b_len * sd].fill(0.0);

        // 1. Conditional Minibatch OT-CFM pairing + Logit-Normal t sampling.
        for i in 0..b_len {
            self.sample_base(rng, &mut bufs.x0[i * d..(i + 1) * d]);
        }
        conditional_minibatch_ot_pairing(
            &bufs.x0[..b_len * d],
            &x1_batch[..b_len * d],
            &cond_for_ot[..b_len * d_cond],
            b_len,
            d,
            d_cond,
            &mut bufs.ot_cost,
            &mut bufs.ot_assign,
        );

        for i in 0..b_len {
            let t = sigmoid(rng.normal_f64()).clamp(1e-4, 1.0 - 1e-4);
            let x0_i = &bufs.x0[bufs.ot_assign[i] * d..(bufs.ot_assign[i] + 1) * d];
            let x1_i = &x1_batch[i * d..(i + 1) * d];
            let xt_i = &mut bufs.xt[i * d..(i + 1) * d];
            let ut_i = &mut bufs.ut[i * d..(i + 1) * d];
            for j in 0..d {
                xt_i[j] = (1.0 - t) * x0_i[j] + t * x1_i[j];
                ut_i[j] = x1_i[j] - x0_i[j];
            }
            let (st, ct) = (PI * t).sin_cos();
            let row = &mut bufs.vel_in[i * vel_in_dim..(i + 1) * vel_in_dim];
            row[..d].copy_from_slice(xt_i);
            row[d] = st;
            row[d + 1] = ct;
            row[d + 2] = t;
            row[d + 3..].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
        }

        self.velocity_net.forward_batch_cached(
            &bufs.vel_in[..b_len * vel_in_dim],
            b_len,
            &mut bufs.v_pred[..b_len * d],
            &mut bufs.vel_ws,
        );
        for k in 0..(b_len * d) {
            let err = bufs.v_pred[k] - bufs.ut[k];
            bufs.dv[k] = 2.0 * err * inv_d * inv_b;
        }
        self.velocity_net.backward_batch_accum(
            &bufs.vel_in[..b_len * vel_in_dim],
            &bufs.dv[..b_len * d],
            b_len,
            &mut bufs.vel_ws,
            &mut bufs.vel_grads,
            &mut bufs.d_vel_in[..b_len * vel_in_dim],
        );
        for i in 0..b_len {
            let d_sum = &bufs.d_vel_in[i * vel_in_dim + d + 3..(i + 1) * vel_in_dim];
            let dst = &mut bufs.d_summaries[i * sd..(i + 1) * sd];
            for j in 0..sd {
                dst[j] += d_sum[j];
            }
        }

        // 2. Coupled Prior-Free Likelihood-Ratio Head: In-batch Multi-Negative InfoNCE + balanced BCE.
        let rw = self.config.ratio_loss_weight;
        if rw > 0.0 && b_len >= 2 {
            // Optional pathwise score-matching supervision on positive pairs.
            if let Some(scores_batch) = target_scores_batch
                && self.config.score_loss_weight > 0.0
            {
                let mut pos_in = vec![0.0; b_len * rat_in_dim];
                let mut pert_in = vec![0.0; b_len * rat_in_dim];
                for i in 0..b_len {
                    let row = &mut pos_in[i * rat_in_dim..(i + 1) * rat_in_dim];
                    row[..sd].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
                    row[sd..].copy_from_slice(&x1_batch[i * d..(i + 1) * d]);
                }
                let mut pos_out = vec![0.0; b_len];
                let mut pos_ws = ResMlpBatchWorkspace::new();
                self.ratio_net
                    .forward_batch_cached(&pos_in, b_len, &mut pos_out, &mut pos_ws);
                let ones = vec![1.0; b_len];
                let mut dummy = ResMlpGrads::zeros_like(&self.ratio_net);
                let mut d_in_unit = vec![0.0; b_len * rat_in_dim];
                self.ratio_net.backward_batch_accum(
                    &pos_in,
                    &ones,
                    b_len,
                    &mut pos_ws,
                    &mut dummy,
                    &mut d_in_unit,
                );
                let eps = 1e-4;
                pert_in.copy_from_slice(&pos_in);
                for i in 0..b_len {
                    for j in 0..d {
                        let pred_score = d_in_unit[i * rat_in_dim + sd + j] / self.sd_th[j];
                        let err = pred_score - scores_batch[i * d + j];
                        pert_in[i * rat_in_dim + sd + j] += eps * err / self.sd_th[j];
                    }
                }
                let mut pert_out = vec![0.0; b_len];
                let mut pert_ws = ResMlpBatchWorkspace::new();
                self.ratio_net
                    .forward_batch_cached(&pert_in, b_len, &mut pert_out, &mut pert_ws);
                let sw = (self.config.score_loss_weight / (eps * (d as f64))) * inv_b;
                let dy_plus = vec![sw; b_len];
                let dy_minus = vec![-sw; b_len];
                self.ratio_net.backward_batch_accum(
                    &pert_in,
                    &dy_plus,
                    b_len,
                    &mut pert_ws,
                    &mut bufs.rat_grads,
                    &mut d_in_unit,
                );
                self.ratio_net.backward_batch_accum(
                    &pos_in,
                    &dy_minus,
                    b_len,
                    &mut pos_ws,
                    &mut bufs.rat_grads,
                    &mut d_in_unit,
                );
            }

            let n_pairs = b_len * b_len;
            bufs.ensure_ratio_pairs(n_pairs, rat_in_dim);
            for i in 0..b_len {
                let sum_i = &summaries[i * sd..(i + 1) * sd];
                for j in 0..b_len {
                    let off = (i * b_len + j) * rat_in_dim;
                    bufs.rat_in[off..off + sd].copy_from_slice(sum_i);
                    bufs.rat_in[off + sd..off + rat_in_dim]
                        .copy_from_slice(&x1_batch[j * d..(j + 1) * d]);
                }
            }
            self.ratio_net.forward_batch_cached(
                &bufs.rat_in[..n_pairs * rat_in_dim],
                n_pairs,
                &mut bufs.logits[..n_pairs],
                &mut bufs.rat_ws,
            );

            let inv_neg = 1.0 / ((b_len - 1) as f64);
            let scale = rw * inv_b;
            let w_nce = 0.7_f64;
            let w_bce = 0.3_f64;
            for i in 0..b_len {
                let row = &bufs.logits[i * b_len..(i + 1) * b_len];
                let lse = log_sum_exp(row);
                let d_row = &mut bufs.d_logits[i * b_len..(i + 1) * b_len];
                for j in 0..b_len {
                    let p_soft = (row[j] - lse).exp();
                    let p_sig = sigmoid(row[j]);
                    if j == i {
                        d_row[j] = scale * (w_nce * (p_soft - 1.0) + w_bce * (p_sig - 1.0));
                    } else {
                        d_row[j] = scale * (w_nce * p_soft + w_bce * p_sig * inv_neg);
                    }
                }
            }

            self.ratio_net.backward_batch_accum(
                &bufs.rat_in[..n_pairs * rat_in_dim],
                &bufs.d_logits[..n_pairs],
                n_pairs,
                &mut bufs.rat_ws,
                &mut bufs.rat_grads,
                &mut bufs.d_rat_in[..n_pairs * rat_in_dim],
            );
            for i in 0..b_len {
                let dst = &mut bufs.d_summaries[i * sd..(i + 1) * sd];
                for j in 0..b_len {
                    let off = (i * b_len + j) * rat_in_dim;
                    for k in 0..sd {
                        dst[k] += bufs.d_rat_in[off + k];
                    }
                }
            }
        }
    }

    fn eval_losses_batched(
        &self,
        y_stds: &[f64],
        th_stds: &[f64],
        n: usize,
        rng: &mut Substream,
    ) -> (f64, f64) {
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let vel_in_dim = d + 3 + sd;
        let rat_in_dim = sd + d;
        let inv_d = 1.0 / (d as f64);

        let mut enc_ws = ResMlpBatchWorkspace::new();
        let mut vel_ws = ResMlpBatchWorkspace::new();
        let mut rat_ws = ResMlpBatchWorkspace::new();

        let mut summaries = vec![0.0; n * sd];
        self.encoder
            .forward_batch(y_stds, n, &mut summaries, &mut enc_ws);

        let mut x0 = vec![0.0; n * d];
        let mut vel_in = vec![0.0; n * vel_in_dim];
        let mut ut = vec![0.0; n * d];
        for i in 0..n {
            self.sample_base(rng, &mut x0[i * d..(i + 1) * d]);
            let t = sigmoid(rng.normal_f64()).clamp(1e-4, 1.0 - 1e-4);
            let (st, ct) = (PI * t).sin_cos();
            let row = &mut vel_in[i * vel_in_dim..(i + 1) * vel_in_dim];
            for j in 0..d {
                let x0j = x0[i * d + j];
                let x1j = th_stds[i * d + j];
                row[j] = (1.0 - t) * x0j + t * x1j;
                ut[i * d + j] = x1j - x0j;
            }
            row[d] = st;
            row[d + 1] = ct;
            row[d + 2] = t;
            row[d + 3..].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
        }
        let mut v_pred = vec![0.0; n * d];
        self.velocity_net
            .forward_batch(&vel_in, n, &mut v_pred, &mut vel_ws);
        let mut flow_loss = 0.0;
        for k in 0..(n * d) {
            let err = v_pred[k] - ut[k];
            flow_loss += err * err * inv_d;
        }
        flow_loss /= n as f64;

        let mut ratio_loss = 0.0;
        if self.config.ratio_loss_weight > 0.0 && n >= 2 {
            let mut rat_in = vec![0.0; 2 * n * rat_in_dim];
            for i in 0..n {
                let neg = (i + 1) % n;
                let off_p = 2 * i * rat_in_dim;
                rat_in[off_p..off_p + sd].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
                rat_in[off_p + sd..off_p + rat_in_dim]
                    .copy_from_slice(&th_stds[i * d..(i + 1) * d]);

                let off_n = (2 * i + 1) * rat_in_dim;
                rat_in[off_n..off_n + sd].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
                rat_in[off_n + sd..off_n + rat_in_dim]
                    .copy_from_slice(&th_stds[neg * d..(neg + 1) * d]);
            }
            let mut logits = vec![0.0; 2 * n];
            self.ratio_net
                .forward_batch(&rat_in, 2 * n, &mut logits, &mut rat_ws);
            for i in 0..n {
                let p_pos = sigmoid(logits[2 * i]);
                let p_neg = sigmoid(logits[2 * i + 1]);
                ratio_loss -= p_pos.max(1e-12).ln() + (1.0 - p_neg).max(1e-12).ln();
            }
            ratio_loss /= n as f64;
        }
        (flow_loss, ratio_loss)
    }

    /// Fit [`TailFlowSbi`] on simulated `(y, theta)` pairs (with optional pathwise scores)
    /// using Conditional Minibatch OT-CFM pairing, Logit-Normal `t` sampling, in-batch
    /// Multi-Negative `InfoNCE` for `r_omega`, batched `faer` GEMMs, and zero-allocation `AdamW`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if training data is empty or dimensions mismatch.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        &mut self,
        ys: &[Vec<f64>],
        thetas: &[Vec<f64>],
        target_scores: Option<&[Vec<f64>]>,
    ) -> Result<TailFlowTrainingSummary, SbiError> {
        if self.trial_encoder.is_some() {
            return Err(SbiError::InvalidConfig {
                detail: "model has a DeepSetEncoder; use fit_trial_sets instead of fit".to_owned(),
            });
        }
        let n = ys.len();
        if n < 4 || thetas.len() != n {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "TailFlowSbi::fit requires >= 4 matched (y, theta) pairs, got ({n}, {})",
                    thetas.len()
                ),
            });
        }
        let dy = self.config.data_dim;
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        for i in 0..n {
            if ys[i].len() != dy {
                return Err(SbiError::DimensionMismatch {
                    expected: dy,
                    actual: ys[i].len(),
                });
            }
            if thetas[i].len() != d {
                return Err(SbiError::DimensionMismatch {
                    expected: d,
                    actual: thetas[i].len(),
                });
            }
        }
        if let Some(scores) = target_scores
            && scores.len() != n
        {
            return Err(SbiError::DimensionMismatch {
                expected: n,
                actual: scores.len(),
            });
        }

        self.fit_standardizers(ys, thetas);
        let mut y_stds = Vec::with_capacity(n * dy);
        let mut th_stds = Vec::with_capacity(n * d);
        for i in 0..n {
            for j in 0..dy {
                y_stds.push((ys[i][j] - self.mu_y[j]) / self.sd_y[j]);
            }
            for j in 0..d {
                th_stds.push((thetas[i][j] - self.mu_th[j]) / self.sd_th[j]);
            }
        }

        let mut rng = Substream::new(self.config.seed, PhaseDomain::Pilot, 2, 0);
        let (initial_flow_loss, _) = self.eval_losses_batched(&y_stds, &th_stds, n, &mut rng);

        let n_params = self.total_params();
        let mut adam = AdamState::new(n_params);
        let mut order: Vec<usize> = (0..n).collect();
        let bs = self.config.batch_size.clamp(1, n);

        let mut enc_grads = ResMlpGrads::zeros_like(&self.encoder);
        let mut enc_ws = ResMlpBatchWorkspace::new();
        let mut bufs = TailFlowBatchBuffers::new(&self.velocity_net, &self.ratio_net, bs, d, sd);
        let mut y_batch = vec![0.0; bs * dy];
        let mut x1_batch = vec![0.0; bs * d];
        let mut summaries = vec![0.0; bs * sd];
        let mut d_y_batch = vec![0.0; bs * dy];
        let mut scores_batch = vec![0.0; bs * d];
        let has_valid_scores = target_scores.is_some_and(|s| s.iter().all(|v| v.len() == d));

        for ep in 0..self.config.epochs {
            shuffle_indices(&mut order, &mut rng);
            let prog = (ep as f64) / (self.config.epochs.max(1) as f64);
            let lr = self.config.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (PI * prog).cos()));

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let batch = &order[start..end];
                let b_len = batch.len();

                enc_grads.zero();
                bufs.zero_grads();

                for (pos, &idx) in batch.iter().enumerate() {
                    y_batch[pos * dy..(pos + 1) * dy]
                        .copy_from_slice(&y_stds[idx * dy..(idx + 1) * dy]);
                    x1_batch[pos * d..(pos + 1) * d]
                        .copy_from_slice(&th_stds[idx * d..(idx + 1) * d]);
                    if let Some(scores) = target_scores
                        && scores[idx].len() == d
                    {
                        scores_batch[pos * d..(pos + 1) * d].copy_from_slice(&scores[idx]);
                    }
                }
                let scores_opt = if has_valid_scores {
                    Some(&scores_batch[..b_len * d])
                } else {
                    None
                };

                self.encoder.forward_batch_cached(
                    &y_batch[..b_len * dy],
                    b_len,
                    &mut summaries[..b_len * sd],
                    &mut enc_ws,
                );

                self.train_flow_and_ratio_batch(
                    &summaries[..b_len * sd],
                    &x1_batch[..b_len * d],
                    &y_batch[..b_len * dy],
                    dy,
                    scores_opt,
                    b_len,
                    &mut bufs,
                    &mut rng,
                );

                self.encoder.backward_batch_accum(
                    &y_batch[..b_len * dy],
                    &bufs.d_summaries[..b_len * sd],
                    b_len,
                    &mut enc_ws,
                    &mut enc_grads,
                    &mut d_y_batch[..b_len * dy],
                );

                let grad_sq = enc_grads.grad_sq_norm() + bufs.grad_sq_norm();
                if let Some(step) = adam.begin_step(grad_sq, lr, self.config.weight_decay, 5.0) {
                    let mut offset = 0;
                    self.encoder
                        .adam_step(&enc_grads, &mut adam, &mut offset, step);
                    self.velocity_net
                        .adam_step(&bufs.vel_grads, &mut adam, &mut offset, step);
                    self.ratio_net
                        .adam_step(&bufs.rat_grads, &mut adam, &mut offset, step);
                }

                start = end;
            }
        }

        let (final_flow_loss, final_ratio_loss) =
            self.eval_losses_batched(&y_stds, &th_stds, n, &mut rng);
        self.update_reference_summaries(ys);

        Ok(TailFlowTrainingSummary {
            n_train: n,
            initial_flow_loss,
            final_flow_loss,
            final_ratio_loss,
        })
    }

    /// Fit [`TailFlowSbi`] end-to-end on exchangeable trial sets `trial_sets[i]: [M_i][item_dim]`
    /// and global `hyperparams[i]: [hyper_dim]` using the attached [`DeepSetEncoder`].
    ///
    /// # Errors
    /// Returns [`SbiError`] if no [`DeepSetEncoder`] is configured, data is insufficient, or
    /// dimensions mismatch.
    #[allow(clippy::too_many_lines)]
    pub fn fit_trial_sets(
        &mut self,
        trial_sets: &[Vec<Vec<f64>>],
        hyperparams: &[Vec<f64>],
        thetas: &[Vec<f64>],
    ) -> Result<TailFlowTrainingSummary, SbiError> {
        let ds_ref = self
            .trial_encoder
            .as_ref()
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "TailFlowSbi has no DeepSetEncoder; use new_with_trial_set_encoder"
                    .to_owned(),
            })?;
        let n = trial_sets.len();
        if n < 4 || hyperparams.len() != n || thetas.len() != n {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "fit_trial_sets requires >= 4 matched (trial_sets, hyperparams, thetas), got ({n}, {}, {})",
                    hyperparams.len(),
                    thetas.len()
                ),
            });
        }
        let item_dim = ds_ref.item_dim();
        let hyper_dim = ds_ref.hyper_dim();
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        for i in 0..n {
            if trial_sets[i].is_empty() {
                return Err(SbiError::InsufficientData {
                    detail: format!("trial_sets[{i}] must contain at least 1 item"),
                });
            }
            for item in &trial_sets[i] {
                if item.len() != item_dim {
                    return Err(SbiError::DimensionMismatch {
                        expected: item_dim,
                        actual: item.len(),
                    });
                }
            }
            if hyperparams[i].len() != hyper_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: hyper_dim,
                    actual: hyperparams[i].len(),
                });
            }
            if thetas[i].len() != d {
                return Err(SbiError::DimensionMismatch {
                    expected: d,
                    actual: thetas[i].len(),
                });
            }
        }

        self.fit_standardizers_trial_sets(trial_sets, thetas);
        let std_sets: Vec<Vec<Vec<f64>>> = trial_sets
            .iter()
            .map(|items| self.standardize_items(items))
            .collect();
        let mut th_stds = Vec::with_capacity(n * d);
        for th in thetas {
            for j in 0..d {
                th_stds.push((th[j] - self.mu_th[j]) / self.sd_th[j]);
            }
        }

        let mut rng = Substream::new(self.config.seed, PhaseDomain::Pilot, 2, 1);
        let (initial_flow_loss, _) =
            self.eval_losses_trial_sets(&std_sets, hyperparams, &th_stds, &mut rng)?;

        let n_params = self.total_params();
        let mut adam = AdamState::new(n_params);
        let mut order: Vec<usize> = (0..n).collect();
        let bs = self.config.batch_size.clamp(1, n);

        let Some(ds_ref) = self.trial_encoder.as_ref() else {
            return Err(SbiError::InvalidConfig {
                detail: "model has no DeepSetEncoder".to_owned(),
            });
        };
        let mut ds_grads = DeepSetGrads::zeros_like(ds_ref);
        let mut bufs = TailFlowBatchBuffers::new(&self.velocity_net, &self.ratio_net, bs, d, sd);
        let mut summaries = vec![0.0; bs * sd];
        let mut x1_batch = vec![0.0; bs * d];

        for ep in 0..self.config.epochs {
            shuffle_indices(&mut order, &mut rng);
            let prog = (ep as f64) / (self.config.epochs.max(1) as f64);
            let lr = self.config.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (PI * prog).cos()));

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let batch = &order[start..end];
                let b_len = batch.len();

                ds_grads.zero();
                bufs.zero_grads();

                for (pos, &idx) in batch.iter().enumerate() {
                    x1_batch[pos * d..(pos + 1) * d]
                        .copy_from_slice(&th_stds[idx * d..(idx + 1) * d]);
                }

                let Some(ds) = self.trial_encoder.as_ref() else {
                    return Err(SbiError::InvalidConfig {
                        detail: "model has no DeepSetEncoder".to_owned(),
                    });
                };
                let enc_caches: Vec<DeepSetCache> = {
                    #[cfg(feature = "parallel")]
                    {
                        let res: Vec<Result<(DeepSetCache, Vec<f64>), SbiError>> = batch
                            .par_iter()
                            .map(|&idx| {
                                let mut s = vec![0.0; sd];
                                let c =
                                    ds.forward_cached(&std_sets[idx], &hyperparams[idx], &mut s)?;
                                Ok((c, s))
                            })
                            .collect();
                        let mut caches = Vec::with_capacity(b_len);
                        for (pos, r) in res.into_iter().enumerate() {
                            let (c, s) = r?;
                            summaries[pos * sd..(pos + 1) * sd].copy_from_slice(&s);
                            caches.push(c);
                        }
                        caches
                    }
                    #[cfg(not(feature = "parallel"))]
                    {
                        let mut caches = Vec::with_capacity(b_len);
                        for (pos, &idx) in batch.iter().enumerate() {
                            let c = ds.forward_cached(
                                &std_sets[idx],
                                &hyperparams[idx],
                                &mut summaries[pos * sd..(pos + 1) * sd],
                            )?;
                            caches.push(c);
                        }
                        caches
                    }
                };

                self.train_flow_and_ratio_batch(
                    &summaries[..b_len * sd],
                    &x1_batch[..b_len * d],
                    &summaries[..b_len * sd],
                    sd,
                    None,
                    b_len,
                    &mut bufs,
                    &mut rng,
                );

                for pos in 0..b_len {
                    ds.backward_accum(
                        &bufs.d_summaries[pos * sd..(pos + 1) * sd],
                        &enc_caches[pos],
                        &mut ds_grads,
                    );
                }

                let grad_sq = ds_grads.grad_sq_norm() + bufs.grad_sq_norm();
                if let Some(step) = adam.begin_step(grad_sq, lr, self.config.weight_decay, 5.0) {
                    let mut offset = 0;
                    if let Some(ds_mut) = self.trial_encoder.as_mut() {
                        ds_mut.adam_step(&ds_grads, &mut adam, &mut offset, step);
                    }
                    self.velocity_net
                        .adam_step(&bufs.vel_grads, &mut adam, &mut offset, step);
                    self.ratio_net
                        .adam_step(&bufs.rat_grads, &mut adam, &mut offset, step);
                }

                start = end;
            }
        }

        let (final_flow_loss, final_ratio_loss) =
            self.eval_losses_trial_sets(&std_sets, hyperparams, &th_stds, &mut rng)?;
        self.update_reference_summaries_trial_sets(trial_sets, hyperparams);

        Ok(TailFlowTrainingSummary {
            n_train: n,
            initial_flow_loss,
            final_flow_loss,
            final_ratio_loss,
        })
    }

    fn eval_losses_trial_sets(
        &self,
        std_sets: &[Vec<Vec<f64>>],
        hyperparams: &[Vec<f64>],
        th_stds: &[f64],
        rng: &mut Substream,
    ) -> Result<(f64, f64), SbiError> {
        let ds = self
            .trial_encoder
            .as_ref()
            .ok_or_else(|| SbiError::InvalidConfig {
                detail: "missing trial_encoder".to_owned(),
            })?;
        let n = std_sets.len();
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let vel_in_dim = d + 3 + sd;
        let rat_in_dim = sd + d;
        let inv_d = 1.0 / (d as f64);

        let mut summaries = vec![0.0; n * sd];
        for i in 0..n {
            let _ = ds.forward_cached(
                &std_sets[i],
                &hyperparams[i],
                &mut summaries[i * sd..(i + 1) * sd],
            )?;
        }

        let mut vel_in = vec![0.0; n * vel_in_dim];
        let mut ut = vec![0.0; n * d];
        let mut x0 = vec![0.0; d];
        for i in 0..n {
            self.sample_base(rng, &mut x0);
            let t = sigmoid(rng.normal_f64()).clamp(1e-4, 1.0 - 1e-4);
            let (st, ct) = (PI * t).sin_cos();
            let row = &mut vel_in[i * vel_in_dim..(i + 1) * vel_in_dim];
            for j in 0..d {
                let x1j = th_stds[i * d + j];
                row[j] = (1.0 - t) * x0[j] + t * x1j;
                ut[i * d + j] = x1j - x0[j];
            }
            row[d] = st;
            row[d + 1] = ct;
            row[d + 2] = t;
            row[d + 3..].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
        }
        let mut vel_ws = ResMlpBatchWorkspace::new();
        let mut v_pred = vec![0.0; n * d];
        self.velocity_net
            .forward_batch(&vel_in, n, &mut v_pred, &mut vel_ws);
        let mut flow_loss = 0.0;
        for k in 0..(n * d) {
            let err = v_pred[k] - ut[k];
            flow_loss += err * err * inv_d;
        }
        flow_loss /= n as f64;

        let mut ratio_loss = 0.0;
        if self.config.ratio_loss_weight > 0.0 && n >= 2 {
            let mut rat_in = vec![0.0; 2 * n * rat_in_dim];
            for i in 0..n {
                let neg = (i + 1) % n;
                let off_p = 2 * i * rat_in_dim;
                rat_in[off_p..off_p + sd].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
                rat_in[off_p + sd..off_p + rat_in_dim]
                    .copy_from_slice(&th_stds[i * d..(i + 1) * d]);
                let off_n = (2 * i + 1) * rat_in_dim;
                rat_in[off_n..off_n + sd].copy_from_slice(&summaries[i * sd..(i + 1) * sd]);
                rat_in[off_n + sd..off_n + rat_in_dim]
                    .copy_from_slice(&th_stds[neg * d..(neg + 1) * d]);
            }
            let mut rat_ws = ResMlpBatchWorkspace::new();
            let mut logits = vec![0.0; 2 * n];
            self.ratio_net
                .forward_batch(&rat_in, 2 * n, &mut logits, &mut rat_ws);
            for i in 0..n {
                let p_pos = sigmoid(logits[2 * i]);
                let p_neg = sigmoid(logits[2 * i + 1]);
                ratio_loss -= p_pos.max(1e-12).ln() + (1.0 - p_neg).max(1e-12).ln();
            }
            ratio_loss /= n as f64;
        }
        Ok((flow_loss, ratio_loss))
    }

    /// Multi-fidelity coupled control-variate training using cheap low-fidelity pairs
    /// `(ys_low_only, thetas_low_only)` plus coupled high/low pairs
    /// `(ys_coupled_high, ys_coupled_low, thetas_coupled)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if batches are empty or dimensions mismatch.
    pub fn fit_multifidelity(
        &mut self,
        ys_low_only: &[Vec<f64>],
        thetas_low_only: &[Vec<f64>],
        ys_coupled_high: &[Vec<f64>],
        ys_coupled_low: &[Vec<f64>],
        thetas_coupled: &[Vec<f64>],
        mf_config: &MultiFidelityConfig,
    ) -> Result<TailFlowTrainingSummary, SbiError> {
        let n_l = ys_low_only.len();
        let n_c = ys_coupled_high.len();
        if n_l < 4
            || thetas_low_only.len() != n_l
            || n_c < 2
            || ys_coupled_low.len() != n_c
            || thetas_coupled.len() != n_c
        {
            return Err(SbiError::InsufficientData {
                detail: "fit_multifidelity requires >= 4 low-only and >= 2 coupled high/low pairs"
                    .to_owned(),
            });
        }
        self.fit_standardizers(ys_coupled_high, thetas_coupled);

        let mut rng = Substream::new(self.config.seed, PhaseDomain::Pilot, 3, 0);
        let (initial_flow_loss, _) = self.eval_losses(ys_coupled_high, thetas_coupled, &mut rng);

        let n_params = self.total_params();
        let mut adam = AdamState::new(n_params);
        let mut low_order: Vec<usize> = (0..n_l).collect();
        let mut cpl_order: Vec<usize> = (0..n_c).collect();
        let bs_l = mf_config.low_batch_size.clamp(1, n_l);
        let bs_c = mf_config.coupled_batch_size.clamp(1, n_c);

        for ep in 0..mf_config.epochs {
            shuffle_indices(&mut low_order, &mut rng);
            shuffle_indices(&mut cpl_order, &mut rng);
            let prog = (ep as f64) / (mf_config.epochs.max(1) as f64);
            let lr = mf_config.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (PI * prog).cos()));

            let n_steps = (n_l / bs_l).max(1);
            for step in 0..n_steps {
                let l_start = (step * bs_l) % n_l;
                let mut grads_l = Vec::with_capacity(bs_l);
                for k in 0..bs_l {
                    let idx = low_order[(l_start + k) % n_l];
                    let neg_idx = low_order[(l_start + k + 1) % n_l];
                    let (g, _, _) = self.single_pair_gradient(
                        &ys_low_only[idx],
                        &thetas_low_only[idx],
                        &thetas_low_only[neg_idx],
                        None,
                        &mut rng,
                    );
                    grads_l.push(g);
                }

                let c_start = (step * bs_c) % n_c;
                let mut grads_ch = Vec::with_capacity(bs_c);
                let mut grads_cl = Vec::with_capacity(bs_c);
                for k in 0..bs_c {
                    let idx = cpl_order[(c_start + k) % n_c];
                    let neg_idx = cpl_order[(c_start + k + 1) % n_c];
                    // Share identical Substream state between high & low for exact common-random-number coupling!
                    let mut rng_h = rng.clone();
                    let mut rng_l = rng.clone();
                    let (gh, _, _) = self.single_pair_gradient(
                        &ys_coupled_high[idx],
                        &thetas_coupled[idx],
                        &thetas_coupled[neg_idx],
                        None,
                        &mut rng_h,
                    );
                    let (gl, _, _) = self.single_pair_gradient(
                        &ys_coupled_low[idx],
                        &thetas_coupled[idx],
                        &thetas_coupled[neg_idx],
                        None,
                        &mut rng_l,
                    );
                    rng = rng_h;
                    grads_ch.push(gh);
                    grads_cl.push(gl);
                }

                let est = compute_coupled_gradient(&grads_l, &grads_ch, &grads_cl)?;
                let mut params = self.flatten_params();
                adam.update(&mut params, &est.gradient, lr, mf_config.weight_decay, 5.0);
                self.load_params(&params);
            }
        }

        let (final_flow_loss, final_ratio_loss) =
            self.eval_losses(ys_coupled_high, thetas_coupled, &mut rng);
        self.update_reference_summaries(ys_coupled_high);

        Ok(TailFlowTrainingSummary {
            n_train: n_l + n_c,
            initial_flow_loss,
            final_flow_loss,
            final_ratio_loss,
        })
    }

    fn eval_losses(&self, ys: &[Vec<f64>], thetas: &[Vec<f64>], rng: &mut Substream) -> (f64, f64) {
        let n = ys.len();
        let mut fl = 0.0;
        let mut rl = 0.0;
        for i in 0..n {
            let neg = (i + 1) % n;
            let (_, f, r) = self.single_pair_gradient(&ys[i], &thetas[i], &thetas[neg], None, rng);
            fl += f;
            rl += r;
        }
        (fl / (n as f64), rl / (n as f64))
    }

    #[allow(clippy::type_complexity)]
    fn eval_prior_shift_terms(
        &self,
        summary: &[f64],
        proposal_draws: &[Vec<f64>],
        new_prior_log_prob: &mut dyn FnMut(&[f64]) -> f64,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), SbiError> {
        let lp_q_vec = self.log_prob_posterior_batch_from_summary(proposal_draws, summary)?;
        let lr_vec = self.log_likelihood_ratio_batch_from_summary(summary, proposal_draws)?;
        let mut lp_new_vec = Vec::with_capacity(proposal_draws.len());
        for th in proposal_draws {
            lp_new_vec.push(new_prior_log_prob(th));
        }
        Ok((lp_new_vec, lr_vec, lp_q_vec))
    }

    fn build_prior_shift_result(
        &self,
        proposal_draws: Vec<Vec<f64>>,
        log_weights: Vec<f64>,
        psis: &HzPsisResult,
        rng: &mut Substream,
    ) -> Result<PriorShiftResult, SbiError> {
        let lse = log_sum_exp(&log_weights);
        if !lse.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: "all prior-shift importance weights are zero (-inf)".to_owned(),
            });
        }
        let probs: Vec<f64> = log_weights
            .iter()
            .map(|&lw| {
                if lw.is_finite() {
                    (lw - lse).exp()
                } else {
                    0.0
                }
            })
            .collect();

        let d = self.config.param_dim;
        let mut weighted_mean = vec![0.0; d];
        for (i, th) in proposal_draws.iter().enumerate() {
            let w = probs[i];
            for j in 0..d {
                weighted_mean[j] += w * th[j];
            }
        }

        let n_draws = proposal_draws.len();
        let mut resampled_draws = Vec::with_capacity(n_draws);
        for _ in 0..n_draws {
            let idx = sample_categorical(&probs, rng);
            resampled_draws.push(proposal_draws[idx].clone());
        }

        Ok(PriorShiftResult {
            proposal_draws,
            resampled_draws,
            log_weights,
            weighted_mean,
            ess: psis.ess_is,
            psis_k_hat: psis.k_hat,
        })
    }

    fn sample_with_prior_shift_from_summary(
        &self,
        summary: &[f64],
        n_draws: usize,
        beta: f64,
        new_prior_log_prob: &mut dyn FnMut(&[f64]) -> f64,
        rng: &mut Substream,
    ) -> Result<PriorShiftResult, SbiError> {
        if n_draws == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "n_draws must be positive".to_owned(),
            });
        }
        if !beta.is_finite() || !(0.0..=1.0).contains(&beta) {
            return Err(SbiError::InvalidConfig {
                detail: format!("tempering beta must be in [0, 1], got {beta}"),
            });
        }

        let proposal_draws = self.sample_posterior_from_summary(n_draws, summary, rng);
        let (lp_new_vec, lr_vec, lp_q_vec) =
            self.eval_prior_shift_terms(summary, &proposal_draws, new_prior_log_prob)?;
        let log_weights = compute_tempered_log_weights(&lp_new_vec, &lr_vec, &lp_q_vec, beta);
        let psis = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);
        self.build_prior_shift_result(proposal_draws, log_weights, &psis, rng)
    }

    /// **Zero-retrain prior shift**: warm-started from `q_psi(. | y_obs)` (optionally mixed with
    /// a defensive prior sampler), runs importance/tempered correction targeting
    /// `p_new(theta) * r_omega(y_obs, theta)^beta` with Paper 14 HZ-PSIS diagnostics.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch, `n_draws == 0`, or invalid `beta`.
    pub fn sample_with_prior_shift<F>(
        &self,
        y_obs: &[f64],
        n_draws: usize,
        beta: f64,
        mut new_prior_log_prob: F,
        rng: &mut Substream,
    ) -> Result<PriorShiftResult, SbiError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let summary = self.encode_summary(y_obs)?;
        self.sample_with_prior_shift_from_summary(
            &summary,
            n_draws,
            beta,
            &mut new_prior_log_prob,
            rng,
        )
    }

    /// Zero-retrain prior shift conditioned on an exchangeable trial set `(items, hyperparams)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if no [`DeepSetEncoder`] is configured or inputs are invalid.
    pub fn sample_with_prior_shift_trial_set<F>(
        &self,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        n_draws: usize,
        beta: f64,
        mut new_prior_log_prob: F,
        rng: &mut Substream,
    ) -> Result<PriorShiftResult, SbiError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let summary = self.encode_trial_set_summary(items, hyperparams)?;
        self.sample_with_prior_shift_from_summary(
            &summary,
            n_draws,
            beta,
            &mut new_prior_log_prob,
            rng,
        )
    }

    /// **OOD-aware Power-Posterior Tempering**: runs [`Self::detect_ood`] at `y_obs`; when OOD or
    /// misspecification triggers (`is_ood == true`), selects the largest tempering exponent
    /// `beta* in (0, 1]` whose importance weights satisfy `hz_psis_k_hat <= max_k_hat` (e.g.
    /// `0.7`) and `ess >= min_ess_fraction * n_draws` (or maximizes ESS / minimizes `k_hat` if
    /// no `beta` meets both), preventing weight collapse under misspecification.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or invalid thresholds/draw counts.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_ood_tempering<FTrain, FNew>(
        &self,
        y_obs: &[f64],
        n_draws: usize,
        mut train_prior_log_prob: FTrain,
        mut new_prior_log_prob: FNew,
        ratio_var_threshold: f64,
        energy_threshold: f64,
        min_ess_fraction: f64,
        max_k_hat: f64,
        rng: &mut Substream,
    ) -> Result<OodTemperedResult, SbiError>
    where
        FTrain: FnMut(&[f64]) -> f64,
        FNew: FnMut(&[f64]) -> f64,
    {
        if n_draws < 4 {
            return Err(SbiError::InvalidConfig {
                detail: "sample_with_ood_tempering requires n_draws >= 4".to_owned(),
            });
        }
        let summary = self.encode_summary(y_obs)?;
        let n_probe = n_draws.clamp(4, 32);
        let ood = self.detect_ood_from_summary(
            &summary,
            n_probe,
            &mut train_prior_log_prob,
            ratio_var_threshold,
            energy_threshold,
            rng,
        )?;
        let proposal_draws = self.sample_posterior_from_summary(n_draws, &summary, rng);
        let (lp_new_vec, lr_vec, lp_q_vec) =
            self.eval_prior_shift_terms(&summary, &proposal_draws, &mut new_prior_log_prob)?;

        let (beta_star, log_weights, psis) = if ood.is_ood {
            select_ood_tempering_beta(&lp_new_vec, &lr_vec, &lp_q_vec, min_ess_fraction, max_k_hat)
        } else {
            let lw = compute_tempered_log_weights(&lp_new_vec, &lr_vec, &lp_q_vec, 1.0);
            let psis = compute_hz_psis(&lw, TiedWeightsPolicy::Undefined);
            (1.0, lw, psis)
        };
        let posterior = self.build_prior_shift_result(proposal_draws, log_weights, &psis, rng)?;
        Ok(OodTemperedResult {
            ood,
            beta_star,
            posterior,
        })
    }

    /// Automatic PSIS/ESS-guided power-posterior tempering without requiring a separate
    /// `train_prior_log_prob`: selects the largest `beta* in (0, 1]` satisfying
    /// `hz_psis_k_hat <= max_k_hat` (e.g. `0.7`) and `ess >= min_ess_fraction * n_draws`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or invalid draw count.
    pub fn sample_with_prior_shift_auto_tempered<F>(
        &self,
        y_obs: &[f64],
        n_draws: usize,
        min_ess_fraction: f64,
        max_k_hat: f64,
        mut new_prior_log_prob: F,
        rng: &mut Substream,
    ) -> Result<(f64, PriorShiftResult), SbiError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        if n_draws < 4 {
            return Err(SbiError::InvalidConfig {
                detail: "sample_with_prior_shift_auto_tempered requires n_draws >= 4".to_owned(),
            });
        }
        let summary = self.encode_summary(y_obs)?;
        let proposal_draws = self.sample_posterior_from_summary(n_draws, &summary, rng);
        let (lp_new_vec, lr_vec, lp_q_vec) =
            self.eval_prior_shift_terms(&summary, &proposal_draws, &mut new_prior_log_prob)?;
        let (beta_star, log_weights, psis) =
            select_ood_tempering_beta(&lp_new_vec, &lr_vec, &lp_q_vec, min_ess_fraction, max_k_hat);
        let res = self.build_prior_shift_result(proposal_draws, log_weights, &psis, rng)?;
        Ok((beta_star, res))
    }

    fn detect_ood_from_summary(
        &self,
        summary: &[f64],
        n_probe_draws: usize,
        train_prior_log_prob: &mut dyn FnMut(&[f64]) -> f64,
        ratio_var_threshold: f64,
        energy_threshold: f64,
        rng: &mut Substream,
    ) -> Result<OodDiagnostic, SbiError> {
        if n_probe_draws < 4 {
            return Err(SbiError::InvalidConfig {
                detail: "detect_ood requires at least 4 probe draws".to_owned(),
            });
        }
        let draws = self.sample_posterior_from_summary(n_probe_draws, summary, rng);
        let lp_q_vec = self.log_prob_posterior_batch_from_summary(&draws, summary)?;
        let lr_vec = self.log_likelihood_ratio_batch_from_summary(summary, &draws)?;

        let mut diffs = Vec::with_capacity(n_probe_draws);
        for ((th, lp_q), lr) in draws.iter().zip(lp_q_vec).zip(lr_vec) {
            let lp_prior = train_prior_log_prob(th);
            if lp_q.is_finite() && lr.is_finite() && lp_prior.is_finite() {
                diffs.push(lp_q - (lp_prior + lr));
            }
        }
        let ood_ratio_var = if diffs.len() >= 2 {
            let mean = diffs.iter().sum::<f64>() / (diffs.len() as f64);
            diffs.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / ((diffs.len() - 1) as f64)
        } else {
            f64::INFINITY
        };

        let summary_energy_distance = if self.ref_summaries.is_empty() {
            0.0
        } else {
            let mean_cross: f64 = self
                .ref_summaries
                .iter()
                .map(|r| l2_dist(summary, r))
                .sum::<f64>()
                / (self.ref_summaries.len() as f64);
            ((2.0 * mean_cross - self.ref_mean_pairwise_dist) / self.ref_mean_pairwise_dist)
                .max(0.0)
        };

        let is_ood =
            ood_ratio_var > ratio_var_threshold || summary_energy_distance > energy_threshold;

        Ok(OodDiagnostic {
            ood_ratio_var,
            summary_energy_distance,
            is_ood,
        })
    }

    /// Online OOD / misspecification detector at `y_obs`:
    ///
    /// Computes both:
    /// 1. `ood_ratio_var`: variance of `log q_psi(theta | y_obs) - (log p_train(theta) + log r_omega(y_obs, theta))`
    ///    across draws `theta ~ q_psi(. | y_obs)` (identically 0 for a perfectly calibrated in-distribution model).
    /// 2. `summary_energy_distance`: scale-free energy distance in summary space `s_phi(y)` from
    ///    `s_phi(y_obs)` to the cached reference training summaries.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or `n_probe_draws < 4`.
    pub fn detect_ood<F>(
        &self,
        y_obs: &[f64],
        n_probe_draws: usize,
        mut train_prior_log_prob: F,
        ratio_var_threshold: f64,
        energy_threshold: f64,
        rng: &mut Substream,
    ) -> Result<OodDiagnostic, SbiError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let summary = self.encode_summary(y_obs)?;
        self.detect_ood_from_summary(
            &summary,
            n_probe_draws,
            &mut train_prior_log_prob,
            ratio_var_threshold,
            energy_threshold,
            rng,
        )
    }

    /// Online OOD / misspecification detector for an exchangeable trial set `(items, hyperparams)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if no [`DeepSetEncoder`] is configured or inputs are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn detect_ood_trial_set<F>(
        &self,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        n_probe_draws: usize,
        mut train_prior_log_prob: F,
        ratio_var_threshold: f64,
        energy_threshold: f64,
        rng: &mut Substream,
    ) -> Result<OodDiagnostic, SbiError>
    where
        F: FnMut(&[f64]) -> f64,
    {
        let summary = self.encode_trial_set_summary(items, hyperparams)?;
        self.detect_ood_from_summary(
            &summary,
            n_probe_draws,
            &mut train_prior_log_prob,
            ratio_var_threshold,
            energy_threshold,
            rng,
        )
    }

    /// Local active sequential refinement (`TSNPE`) strictly around `y_obs`:
    ///
    /// Draws candidate `theta` from the current proposal `q_psi(. | y_obs)`, truncates to the
    /// highest-density region (`keep_fraction`), simulates fresh local pairs `(y_sim, theta)`,
    /// and fine-tunes both `v_psi` and `r_omega` around `y_obs`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if simulation fails or `n_local_sims < 4`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn refine_local_tsnpe<S>(
        &mut self,
        y_obs: &[f64],
        n_local_sims: usize,
        keep_fraction: f64,
        refine_epochs: usize,
        learning_rate: f64,
        mut simulate_data: S,
        rng: &mut Substream,
    ) -> Result<TailFlowTrainingSummary, SbiError>
    where
        S: FnMut(&[f64], &mut Substream) -> Result<Vec<f64>, SbiError>,
    {
        if n_local_sims < 4 {
            return Err(SbiError::InvalidConfig {
                detail: "refine_local_tsnpe requires at least 4 local simulations".to_owned(),
            });
        }
        let frac = keep_fraction.clamp(0.2, 1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n_prop = ((n_local_sims as f64) / frac).ceil() as usize;
        let summary = self.encode_summary(y_obs)?;
        let candidates = self.sample_posterior_from_summary(n_prop, &summary, rng);

        // Truncate to top-density draws around y_obs
        let lps = self.log_prob_posterior_batch_from_summary(&candidates, &summary)?;
        let mut scored: Vec<(f64, Vec<f64>)> = lps.into_iter().zip(candidates).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(n_local_sims);

        let mut local_ys = Vec::with_capacity(n_local_sims);
        let mut local_thetas = Vec::with_capacity(n_local_sims);
        for (_, th) in scored {
            let y_sim = simulate_data(&th, rng)?;
            if y_sim.len() != self.config.data_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: self.config.data_dim,
                    actual: y_sim.len(),
                });
            }
            local_ys.push(y_sim);
            local_thetas.push(th);
        }

        let dy = self.config.data_dim;
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let mut y_stds = Vec::with_capacity(n_local_sims * dy);
        let mut th_stds = Vec::with_capacity(n_local_sims * d);
        for i in 0..n_local_sims {
            for j in 0..dy {
                y_stds.push((local_ys[i][j] - self.mu_y[j]) / self.sd_y[j]);
            }
            for j in 0..d {
                th_stds.push((local_thetas[i][j] - self.mu_th[j]) / self.sd_th[j]);
            }
        }

        let (initial_flow_loss, _) = self.eval_losses_batched(&y_stds, &th_stds, n_local_sims, rng);
        let n_params = self.total_params();
        let mut adam = AdamState::new(n_params);
        let mut order: Vec<usize> = (0..n_local_sims).collect();
        let bs = self.config.batch_size.clamp(1, n_local_sims);

        let mut enc_grads = ResMlpGrads::zeros_like(&self.encoder);
        let mut enc_ws = ResMlpBatchWorkspace::new();
        let mut bufs = TailFlowBatchBuffers::new(&self.velocity_net, &self.ratio_net, bs, d, sd);
        let mut y_batch = vec![0.0; bs * dy];
        let mut x1_batch = vec![0.0; bs * d];
        let mut summaries = vec![0.0; bs * sd];
        let mut d_y_batch = vec![0.0; bs * dy];

        for _ in 0..refine_epochs {
            shuffle_indices(&mut order, rng);
            let mut start = 0;
            while start < n_local_sims {
                let end = (start + bs).min(n_local_sims);
                let batch = &order[start..end];
                let b_len = batch.len();

                enc_grads.zero();
                bufs.zero_grads();
                for (pos, &idx) in batch.iter().enumerate() {
                    y_batch[pos * dy..(pos + 1) * dy]
                        .copy_from_slice(&y_stds[idx * dy..(idx + 1) * dy]);
                    x1_batch[pos * d..(pos + 1) * d]
                        .copy_from_slice(&th_stds[idx * d..(idx + 1) * d]);
                }

                self.encoder.forward_batch_cached(
                    &y_batch[..b_len * dy],
                    b_len,
                    &mut summaries[..b_len * sd],
                    &mut enc_ws,
                );
                self.train_flow_and_ratio_batch(
                    &summaries[..b_len * sd],
                    &x1_batch[..b_len * d],
                    &y_batch[..b_len * dy],
                    dy,
                    None,
                    b_len,
                    &mut bufs,
                    rng,
                );
                self.encoder.backward_batch_accum(
                    &y_batch[..b_len * dy],
                    &bufs.d_summaries[..b_len * sd],
                    b_len,
                    &mut enc_ws,
                    &mut enc_grads,
                    &mut d_y_batch[..b_len * dy],
                );

                let grad_sq = enc_grads.grad_sq_norm() + bufs.grad_sq_norm();
                if let Some(step) =
                    adam.begin_step(grad_sq, learning_rate, self.config.weight_decay, 5.0)
                {
                    let mut offset = 0;
                    self.encoder
                        .adam_step(&enc_grads, &mut adam, &mut offset, step);
                    self.velocity_net
                        .adam_step(&bufs.vel_grads, &mut adam, &mut offset, step);
                    self.ratio_net
                        .adam_step(&bufs.rat_grads, &mut adam, &mut offset, step);
                }
                start = end;
            }
        }

        let (final_flow_loss, final_ratio_loss) =
            self.eval_losses_batched(&y_stds, &th_stds, n_local_sims, rng);
        Ok(TailFlowTrainingSummary {
            n_train: n_local_sims,
            initial_flow_loss,
            final_flow_loss,
            final_ratio_loss,
        })
    }
}

struct BackwardOdeScratch {
    x: Vec<f64>,
    tmp: Vec<f64>,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    int_div: Vec<f64>,
    div1: Vec<f64>,
    div2: Vec<f64>,
    div3: Vec<f64>,
    div4: Vec<f64>,
    b0_stage: Vec<f64>,
    ws: ResMlpDivWorkspace,
}

impl BackwardOdeScratch {
    fn new() -> Self {
        Self {
            x: Vec::new(),
            tmp: Vec::new(),
            k1: Vec::new(),
            k2: Vec::new(),
            k3: Vec::new(),
            k4: Vec::new(),
            int_div: Vec::new(),
            div1: Vec::new(),
            div2: Vec::new(),
            div3: Vec::new(),
            div4: Vec::new(),
            b0_stage: Vec::new(),
            ws: ResMlpDivWorkspace::new(),
        }
    }

    fn ensure(&mut self, n: usize, d: usize, h: usize) {
        let nd = n * d;
        if self.x.len() < nd {
            self.x.resize(nd, 0.0);
            self.tmp.resize(nd, 0.0);
            self.k1.resize(nd, 0.0);
            self.k2.resize(nd, 0.0);
            self.k3.resize(nd, 0.0);
            self.k4.resize(nd, 0.0);
        }
        if self.int_div.len() < n {
            self.int_div.resize(n, 0.0);
            self.div1.resize(n, 0.0);
            self.div2.resize(n, 0.0);
            self.div3.resize(n, 0.0);
            self.div4.resize(n, 0.0);
        }
        if self.b0_stage.len() < h {
            self.b0_stage.resize(h, 0.0);
        }
        self.ws.ensure(n, h, d);
    }
}

struct TailFlowBatchBuffers {
    vel_grads: ResMlpGrads,
    rat_grads: ResMlpGrads,
    vel_ws: ResMlpBatchWorkspace,
    rat_ws: ResMlpBatchWorkspace,
    x0: Vec<f64>,
    xt: Vec<f64>,
    ut: Vec<f64>,
    vel_in: Vec<f64>,
    v_pred: Vec<f64>,
    dv: Vec<f64>,
    d_vel_in: Vec<f64>,
    rat_in: Vec<f64>,
    logits: Vec<f64>,
    d_logits: Vec<f64>,
    d_rat_in: Vec<f64>,
    d_summaries: Vec<f64>,
    ot_cost: Vec<f64>,
    ot_assign: Vec<usize>,
}

impl TailFlowBatchBuffers {
    fn new(vel_net: &ResMlp, rat_net: &ResMlp, bs: usize, d: usize, sd: usize) -> Self {
        let vel_in_dim = d + 3 + sd;
        let rat_in_dim = sd + d;
        let max_pairs = bs * bs;
        Self {
            vel_grads: ResMlpGrads::zeros_like(vel_net),
            rat_grads: ResMlpGrads::zeros_like(rat_net),
            vel_ws: ResMlpBatchWorkspace::new(),
            rat_ws: ResMlpBatchWorkspace::new(),
            x0: vec![0.0; bs * d],
            xt: vec![0.0; bs * d],
            ut: vec![0.0; bs * d],
            vel_in: vec![0.0; bs * vel_in_dim],
            v_pred: vec![0.0; bs * d],
            dv: vec![0.0; bs * d],
            d_vel_in: vec![0.0; bs * vel_in_dim],
            rat_in: vec![0.0; max_pairs * rat_in_dim],
            logits: vec![0.0; max_pairs],
            d_logits: vec![0.0; max_pairs],
            d_rat_in: vec![0.0; max_pairs * rat_in_dim],
            d_summaries: vec![0.0; bs * sd],
            ot_cost: vec![0.0; max_pairs],
            ot_assign: vec![0; bs],
        }
    }

    fn zero_grads(&mut self) {
        self.vel_grads.zero();
        self.rat_grads.zero();
    }

    fn grad_sq_norm(&self) -> f64 {
        self.vel_grads.grad_sq_norm() + self.rat_grads.grad_sq_norm()
    }

    fn ensure_ratio_pairs(&mut self, n_pairs: usize, rat_in_dim: usize) {
        if self.logits.len() < n_pairs {
            self.rat_in.resize(n_pairs * rat_in_dim, 0.0);
            self.logits.resize(n_pairs, 0.0);
            self.d_logits.resize(n_pairs, 0.0);
            self.d_rat_in.resize(n_pairs * rat_in_dim, 0.0);
        }
    }
}

/// Conditional Minibatch Optimal Transport pairing between base draws `x0[0..b_len]` and
/// target parameters `x1[0..b_len]` conditioned on `cond[0..b_len]`, preserving `x0 | y ~ p_0`.
#[allow(clippy::too_many_arguments)]
fn conditional_minibatch_ot_pairing(
    x0: &[f64],
    x1: &[f64],
    cond: &[f64],
    b_len: usize,
    d_theta: usize,
    d_cond: usize,
    cost_buf: &mut [f64],
    assign_out: &mut [usize],
) {
    if b_len <= 1 {
        if b_len == 1 {
            assign_out[0] = 0;
        }
        return;
    }
    // Strong conditioning weight preserves conditional independence x0 perp y while still
    // straightening crossing ODE paths for nearby observations.
    let cond_weight = 25.0 * (d_theta as f64) / (d_cond.max(1) as f64);
    for i in 0..b_len {
        let x0_i = &x0[i * d_theta..(i + 1) * d_theta];
        let c_i = &cond[i * d_cond..(i + 1) * d_cond];
        for j in 0..b_len {
            let x1_j = &x1[j * d_theta..(j + 1) * d_theta];
            let c_j = &cond[j * d_cond..(j + 1) * d_cond];
            let mut sq_th = 0.0;
            for k in 0..d_theta {
                let diff = x0_i[k] - x1_j[k];
                sq_th += diff * diff;
            }
            let mut sq_c = 0.0;
            for k in 0..d_cond {
                let diff = c_i[k] - c_j[k];
                sq_c += diff * diff;
            }
            let total = sq_th + cond_weight * sq_c;
            cost_buf[i * b_len + j] = if total.is_finite() {
                total.min(1e12)
            } else {
                1e12
            };
        }
    }
    hungarian_min_assignment(&cost_buf[..b_len * b_len], b_len, &mut assign_out[..b_len]);
}

/// Exact `O(n^3)` Hungarian min-cost assignment for `n <= 128`, with `O(n^2)` greedy fallback.
fn hungarian_min_assignment(cost: &[f64], n: usize, assign_out: &mut [usize]) {
    if n <= 1 {
        if n == 1 {
            assign_out[0] = 0;
        }
        return;
    }
    if n > 128 {
        let mut used = vec![false; n];
        for j in 0..n {
            let mut best_i = 0;
            let mut best_c = f64::INFINITY;
            for i in 0..n {
                let c = cost[i * n + j];
                if !used[i] && c < best_c {
                    best_c = c;
                    best_i = i;
                }
            }
            used[best_i] = true;
            assign_out[j] = best_i;
        }
        return;
    }

    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0_usize; n + 1];
    let mut way = vec![0_usize; n + 1];
    let mut minv = vec![0.0_f64; n + 1];
    let mut used = vec![false; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0_usize;
        minv.fill(f64::INFINITY);
        used.fill(false);
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;
            let row_off = (i0 - 1) * n;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[row_off + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if j1 == 0 {
                break;
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    for j in 1..=n {
        assign_out[j - 1] = p[j].saturating_sub(1);
    }
}

fn compute_tempered_log_weights(lp_new: &[f64], lr: &[f64], lp_q: &[f64], beta: f64) -> Vec<f64> {
    let mut lw = Vec::with_capacity(lp_new.len());
    for i in 0..lp_new.len() {
        if lp_new[i].is_finite() && lr[i].is_finite() && lp_q[i].is_finite() {
            lw.push(lp_new[i] + beta * lr[i] - lp_q[i]);
        } else {
            lw.push(f64::NEG_INFINITY);
        }
    }
    lw
}

/// Select the largest tempering exponent `beta* in (0, 1]` satisfying `k_hat <= max_k_hat`
/// (e.g. `0.7`) and `ess >= min_ess_fraction * n`, falling back to the `beta` with minimum
/// `k_hat` / maximum `ess` if no value meets both criteria.
fn select_ood_tempering_beta(
    lp_new: &[f64],
    lr: &[f64],
    lp_q: &[f64],
    min_ess_fraction: f64,
    max_k_hat: f64,
) -> (f64, Vec<f64>, HzPsisResult) {
    let n = lp_new.len();
    let min_ess = (min_ess_fraction.clamp(0.01, 1.0) * (n as f64))
        .max(4.0)
        .min(n as f64);
    let max_k = max_k_hat.clamp(0.1, 1.0);

    let eval_beta = |beta: f64| -> (bool, Vec<f64>, HzPsisResult) {
        let lw = compute_tempered_log_weights(lp_new, lr, lp_q, beta);
        let psis = compute_hz_psis(&lw, TiedWeightsPolicy::Undefined);
        let k_ok = match psis.k_hat {
            Some(k) => k <= max_k,
            None => psis.quality != TailIndexQuality::Fail,
        };
        let has_finite = lw.iter().any(|w| w.is_finite());
        let ok = has_finite && k_ok && psis.ess_is >= min_ess;
        (ok, lw, psis)
    };

    let (ok_1, lw_1, psis_1) = eval_beta(1.0);
    if ok_1 {
        return (1.0, lw_1, psis_1);
    }

    let grid: [f64; 16] = [
        0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001,
    ];
    let mut prev_fail = 1.0_f64;
    let mut best_beta = 1.0_f64;
    let mut best_k = psis_1.k_hat.unwrap_or(f64::INFINITY);
    let mut best_ess = psis_1.ess_is;
    let mut best_lw = lw_1;
    let mut best_psis = psis_1;

    for &b in &grid {
        let (ok, lw, psis) = eval_beta(b);
        if ok {
            // Bisect between `lo = b` (passing) and `hi = prev_fail` (failing) to maximize beta*.
            let mut lo = b;
            let mut hi = prev_fail;
            let mut ok_lw = lw;
            let mut ok_psis = psis;
            for _ in 0..10 {
                let mid = f64::midpoint(lo, hi);
                let (mid_ok, mid_lw, mid_psis) = eval_beta(mid);
                if mid_ok {
                    lo = mid;
                    ok_lw = mid_lw;
                    ok_psis = mid_psis;
                } else {
                    hi = mid;
                }
            }
            return (lo, ok_lw, ok_psis);
        }
        let k_val = psis.k_hat.unwrap_or(f64::INFINITY);
        let better = if (k_val - best_k).abs() > 1e-6 {
            k_val < best_k
        } else {
            psis.ess_is > best_ess
        };
        if better {
            best_beta = b;
            best_k = k_val;
            best_ess = psis.ess_is;
            best_lw = lw;
            best_psis = psis;
        }
        prev_fail = b;
    }

    (best_beta, best_lw, best_psis)
}

impl ExternalProposalAdapter for TailFlowSbi {
    fn dim(&self) -> usize {
        self.config.param_dim
    }

    fn scope(&self) -> ProposalScope {
        ProposalScope::Global
    }

    fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        self.sample_posterior(n, context.data, rng)
    }

    /// Returns `None`: `TailFlowSbi` uses an approximate backward-ODE / Hutchinson-divergence
    /// density estimator, which is withheld from exact `TCE`/CSIR importance weighting.
    /// Use [`TailFlowSbi::approx_log_prob`] strictly for `T4`/`T5` calibration and diagnostics.
    fn log_prob(&self, _theta: &[f64], _context: ProposalContext<'_>) -> Option<f64> {
        None
    }

    fn trained_prior_log_prob(&self, _theta: &[f64]) -> Option<f64> {
        None
    }
}

#[inline]
fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}
