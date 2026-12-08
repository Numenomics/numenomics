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

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::adapter::{ExternalProposalAdapter, ProposalContext, ProposalScope};
use crate::nn::{
    AdamState, ResMlp, ResMlpGrads, log_pdf_standard_normal, log_pdf_standard_t, log_sum_exp,
    sample_categorical, sample_standard_t, shuffle_indices, sigmoid,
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
    /// `true` iff either discrepancy exceeds its threshold, signaling local `TSNPE` refinement.
    pub is_ood: bool,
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
    /// Shared summary encoder `s_phi(y)`.
    encoder: ResMlp,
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
    /// Construct an untrained [`TailFlowSbi`] model from `config`.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if dimensions, ODE steps, or Student-$t$ `df <= 4.0`
    /// are invalid.
    pub fn new(config: TailFlowConfig) -> Result<Self, SbiError> {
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

    fn total_params(&self) -> usize {
        self.encoder.param_count() + self.velocity_net.param_count() + self.ratio_net.param_count()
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

    fn eval_velocity(&self, x: &[f64], t: f64, summary: &[f64], out: &mut [f64]) {
        let mut inp = Vec::with_capacity(self.config.param_dim + 3 + self.config.summary_dim);
        Self::build_vel_input(x, t, summary, &mut inp);
        self.velocity_net.forward(&inp, out);
    }

    /// Evaluate velocity `v(t, x | s)` AND its exact or Hutchinson divergence `div_x v`.
    fn eval_velocity_and_div(
        &self,
        x: &[f64],
        t: f64,
        summary: &[f64],
        rng: &mut Substream,
    ) -> (Vec<f64>, f64) {
        let d = self.config.param_dim;
        let mut inp = Vec::with_capacity(d + 3 + self.config.summary_dim);
        Self::build_vel_input(x, t, summary, &mut inp);
        let mut vel = vec![0.0; d];
        let cache = self.velocity_net.forward_cached(&inp, &mut vel);
        let mut dummy_grads = ResMlpGrads::zeros_like(&self.velocity_net);
        let mut d_inp = vec![0.0; inp.len()];

        let div = match self.config.divergence {
            DivergenceMethod::Exact => {
                let mut trace = 0.0;
                let mut e_j = vec![0.0; d];
                for j in 0..d {
                    e_j[j] = 1.0;
                    self.velocity_net.backward_accum(
                        &inp,
                        &e_j,
                        &cache,
                        &mut dummy_grads,
                        &mut d_inp,
                    );
                    trace += d_inp[j];
                    e_j[j] = 0.0;
                }
                trace
            }
            DivergenceMethod::Hutchinson { n_probes } => {
                let k = n_probes.max(1);
                let mut acc = 0.0;
                let mut eps = vec![0.0; d];
                for _ in 0..k {
                    for j in 0..d {
                        eps[j] = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
                    }
                    self.velocity_net.backward_accum(
                        &inp,
                        &eps,
                        &cache,
                        &mut dummy_grads,
                        &mut d_inp,
                    );
                    for j in 0..d {
                        acc += eps[j] * d_inp[j];
                    }
                }
                acc / (k as f64)
            }
        };
        (vel, div)
    }

    /// Encode observation `y` into the shared summary embedding `s_phi(y)`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] if `y.len() != data_dim`.
    pub fn encode_summary(&self, y: &[f64]) -> Result<Vec<f64>, SbiError> {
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

    /// Evaluate the coupled prior-free log likelihood-ratio head
    /// `log r_omega(y, theta) approx log(p(y | theta) / p(y))`.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] on mismatched dimensions.
    pub fn log_likelihood_ratio(&self, y: &[f64], theta: &[f64]) -> Result<f64, SbiError> {
        if theta.len() != self.config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.config.param_dim,
                actual: theta.len(),
            });
        }
        let summary = self.encode_summary(y)?;
        let th_std = self.standardize_theta(theta);
        let mut inp = Vec::with_capacity(self.config.summary_dim + self.config.param_dim);
        inp.extend_from_slice(&summary);
        inp.extend_from_slice(&th_std);
        let mut out = [0.0_f64; 1];
        self.ratio_net.forward(&inp, &mut out);
        Ok(out[0])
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
        let d = self.config.param_dim;
        let steps = self.config.n_ode_steps;
        let dt = 1.0 / (steps as f64);

        let mut out = Vec::with_capacity(n);
        let mut x = vec![0.0; d];
        let mut k1 = vec![0.0; d];
        let mut k2 = vec![0.0; d];
        let mut k3 = vec![0.0; d];
        let mut k4 = vec![0.0; d];
        let mut tmp = vec![0.0; d];

        for _ in 0..n {
            self.sample_base(rng, &mut x);
            for s in 0..steps {
                let t = (s as f64) * dt;
                match self.config.integrator {
                    OdeIntegrator::Midpoint => {
                        self.eval_velocity(&x, t, &summary, &mut k1);
                        for j in 0..d {
                            tmp[j] = x[j] + 0.5 * dt * k1[j];
                        }
                        self.eval_velocity(&tmp, t + 0.5 * dt, &summary, &mut k2);
                        for j in 0..d {
                            x[j] += dt * k2[j];
                        }
                    }
                    OdeIntegrator::Rk4 => {
                        self.eval_velocity(&x, t, &summary, &mut k1);
                        for j in 0..d {
                            tmp[j] = x[j] + 0.5 * dt * k1[j];
                        }
                        self.eval_velocity(&tmp, t + 0.5 * dt, &summary, &mut k2);
                        for j in 0..d {
                            tmp[j] = x[j] + 0.5 * dt * k2[j];
                        }
                        self.eval_velocity(&tmp, t + 0.5 * dt, &summary, &mut k3);
                        for j in 0..d {
                            tmp[j] = x[j] + dt * k3[j];
                        }
                        self.eval_velocity(&tmp, t + dt, &summary, &mut k4);
                        for j in 0..d {
                            x[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
                        }
                    }
                }
            }
            out.push(self.unstandardize_theta(&x));
        }
        Ok(out)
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

    /// Evaluate approximate `log q_psi(theta | y_obs)` by integrating the flow ODE backward from `t = 1`
    /// to `t = 0` with instantaneous change-of-variables divergence tracking.
    ///
    /// # Errors
    /// Returns [`SbiError::DimensionMismatch`] on dimension mismatch.
    pub fn log_prob_posterior(&self, theta: &[f64], y_obs: &[f64]) -> Result<f64, SbiError> {
        if theta.len() != self.config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.config.param_dim,
                actual: theta.len(),
            });
        }
        let summary = self.encode_summary(y_obs)?;
        let d = self.config.param_dim;
        let steps = self.config.n_ode_steps;
        let dt = 1.0 / (steps as f64);

        let mut x = self.standardize_theta(theta);
        let mut int_div = 0.0;
        let mut tmp = vec![0.0; d];
        let mut rng = Substream::new(self.config.seed, PhaseDomain::Production, 99, 0);

        for s in 0..steps {
            let t = 1.0 - (s as f64) * dt;
            match self.config.integrator {
                OdeIntegrator::Midpoint => {
                    let (k1, _) = self.eval_velocity_and_div(&x, t, &summary, &mut rng);
                    for j in 0..d {
                        tmp[j] = x[j] - 0.5 * dt * k1[j];
                    }
                    let (k2, div2) =
                        self.eval_velocity_and_div(&tmp, t - 0.5 * dt, &summary, &mut rng);
                    for j in 0..d {
                        x[j] -= dt * k2[j];
                    }
                    int_div += dt * div2;
                }
                OdeIntegrator::Rk4 => {
                    let (k1, div1) = self.eval_velocity_and_div(&x, t, &summary, &mut rng);
                    for j in 0..d {
                        tmp[j] = x[j] - 0.5 * dt * k1[j];
                    }
                    let (k2, div2) =
                        self.eval_velocity_and_div(&tmp, t - 0.5 * dt, &summary, &mut rng);
                    for j in 0..d {
                        tmp[j] = x[j] - 0.5 * dt * k2[j];
                    }
                    let (k3, div3) =
                        self.eval_velocity_and_div(&tmp, t - 0.5 * dt, &summary, &mut rng);
                    for j in 0..d {
                        tmp[j] = x[j] - dt * k3[j];
                    }
                    let (k4, div4) = self.eval_velocity_and_div(&tmp, t - dt, &summary, &mut rng);
                    for j in 0..d {
                        x[j] -= (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
                    }
                    int_div += (dt / 6.0) * (div1 + 2.0 * div2 + 2.0 * div3 + div4);
                }
            }
        }
        // log q(theta | y) = log p_0(x_0) - int_0^1 div v_t dt - sum_j ln sd_th[j]
        Ok(self.base_log_prob(&x) - int_div - self.log_det_sd_th)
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

    /// Fit [`TailFlowSbi`] on simulated `(y, theta)` pairs (with optional pathwise scores).
    ///
    /// # Errors
    /// Returns [`SbiError`] if training data is empty or dimensions mismatch.
    pub fn fit(
        &mut self,
        ys: &[Vec<f64>],
        thetas: &[Vec<f64>],
        target_scores: Option<&[Vec<f64>]>,
    ) -> Result<TailFlowTrainingSummary, SbiError> {
        let n = ys.len();
        if n < 4 || thetas.len() != n {
            return Err(SbiError::InsufficientData {
                detail: format!(
                    "TailFlowSbi::fit requires >= 4 matched (y, theta) pairs, got ({n}, {})",
                    thetas.len()
                ),
            });
        }
        self.fit_standardizers(ys, thetas);

        let mut rng = Substream::new(self.config.seed, PhaseDomain::Pilot, 2, 0);
        let (initial_flow_loss, _) = self.eval_losses(ys, thetas, &mut rng);

        let n_params = self.total_params();
        let mut adam = AdamState::new(n_params);
        let mut order: Vec<usize> = (0..n).collect();
        let bs = self.config.batch_size.clamp(1, n);
        let mut batch_grad = vec![0.0; n_params];

        for ep in 0..self.config.epochs {
            shuffle_indices(&mut order, &mut rng);
            let prog = (ep as f64) / (self.config.epochs.max(1) as f64);
            let lr = self.config.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (PI * prog).cos()));

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let batch = &order[start..end];
                let b_len = batch.len();
                batch_grad.fill(0.0);

                for (pos, &idx) in batch.iter().enumerate() {
                    let neg_idx = batch[(pos + 1) % b_len];
                    let score = target_scores.map(|s| s[idx].as_slice());
                    let (g, _, _) = self.single_pair_gradient(
                        &ys[idx],
                        &thetas[idx],
                        &thetas[neg_idx],
                        score,
                        &mut rng,
                    );
                    for j in 0..n_params {
                        batch_grad[j] += g[j];
                    }
                }
                let inv_b = 1.0 / (b_len as f64);
                for g in &mut batch_grad {
                    *g *= inv_b;
                }
                let mut params = self.flatten_params();
                adam.update(&mut params, &batch_grad, lr, self.config.weight_decay, 5.0);
                self.load_params(&params);
                start = end;
            }
        }

        let (final_flow_loss, final_ratio_loss) = self.eval_losses(ys, thetas, &mut rng);
        self.update_reference_summaries(ys);

        Ok(TailFlowTrainingSummary {
            n_train: n,
            initial_flow_loss,
            final_flow_loss,
            final_ratio_loss,
        })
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

        let proposal_draws = self.sample_posterior(n_draws, y_obs, rng)?;
        let mut log_weights = Vec::with_capacity(n_draws);
        for th in &proposal_draws {
            let lp_q = self.log_prob_posterior(th, y_obs)?;
            let lr = self.log_likelihood_ratio(y_obs, th)?;
            let lp_new = new_prior_log_prob(th);
            if lp_new.is_finite() && lr.is_finite() && lp_q.is_finite() {
                log_weights.push(lp_new + beta * lr - lp_q);
            } else {
                log_weights.push(f64::NEG_INFINITY);
            }
        }

        let psis = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);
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
        if n_probe_draws < 4 {
            return Err(SbiError::InvalidConfig {
                detail: "detect_ood requires at least 4 probe draws".to_owned(),
            });
        }
        let draws = self.sample_posterior(n_probe_draws, y_obs, rng)?;
        let mut diffs = Vec::with_capacity(n_probe_draws);
        for th in &draws {
            let lp_q = self.log_prob_posterior(th, y_obs)?;
            let lr = self.log_likelihood_ratio(y_obs, th)?;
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

        let s_obs = self.encode_summary(y_obs)?;
        let summary_energy_distance = if self.ref_summaries.is_empty() {
            0.0
        } else {
            let mean_cross: f64 = self
                .ref_summaries
                .iter()
                .map(|r| l2_dist(&s_obs, r))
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

    /// Local active sequential refinement (`TSNPE`) strictly around `y_obs`:
    ///
    /// Draws candidate `theta` from the current proposal `q_psi(. | y_obs)`, truncates to the
    /// highest-density region (`keep_fraction`), simulates fresh local pairs `(y_sim, theta)`,
    /// and fine-tunes both `v_psi` and `r_omega` around `y_obs`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if simulation fails or `n_local_sims < 4`.
    #[allow(clippy::too_many_arguments)]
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
        let candidates = self.sample_posterior(n_prop, y_obs, rng)?;

        // Truncate to top-density draws around y_obs
        let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(n_prop);
        for th in candidates {
            let lp = self.log_prob_posterior(&th, y_obs)?;
            scored.push((lp, th));
        }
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

        let (initial_flow_loss, _) = self.eval_losses(&local_ys, &local_thetas, rng);
        let n_params = self.total_params();
        let mut adam = AdamState::new(n_params);
        let mut order: Vec<usize> = (0..n_local_sims).collect();
        let bs = self.config.batch_size.clamp(1, n_local_sims);
        let mut batch_grad = vec![0.0; n_params];

        for _ in 0..refine_epochs {
            shuffle_indices(&mut order, rng);
            let mut start = 0;
            while start < n_local_sims {
                let end = (start + bs).min(n_local_sims);
                let batch = &order[start..end];
                let b_len = batch.len();
                batch_grad.fill(0.0);
                for (pos, &idx) in batch.iter().enumerate() {
                    let neg_idx = batch[(pos + 1) % b_len];
                    let (g, _, _) = self.single_pair_gradient(
                        &local_ys[idx],
                        &local_thetas[idx],
                        &local_thetas[neg_idx],
                        None,
                        rng,
                    );
                    for j in 0..n_params {
                        batch_grad[j] += g[j];
                    }
                }
                let inv_b = 1.0 / (b_len as f64);
                for g in &mut batch_grad {
                    *g *= inv_b;
                }
                let mut params = self.flatten_params();
                adam.update(
                    &mut params,
                    &batch_grad,
                    learning_rate,
                    self.config.weight_decay,
                    5.0,
                );
                self.load_params(&params);
                start = end;
            }
        }

        let (final_flow_loss, final_ratio_loss) = self.eval_losses(&local_ys, &local_thetas, rng);
        Ok(TailFlowTrainingSummary {
            n_train: n_local_sims,
            initial_flow_loss,
            final_flow_loss,
            final_ratio_loss,
        })
    }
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
