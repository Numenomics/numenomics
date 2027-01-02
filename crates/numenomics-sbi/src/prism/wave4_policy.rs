//! **Wave 4 Non-FM, OOD Self-Consistency, Hybrid Flow-Ratio, and 3-Tier `Prism -> Cascade`
//! Escalation / Defensive `TSNPE` Policy Primitives**.
//!
//! Aligned 1-for-1 with `Numenomics/pudding`'s Layer 2 formal contract modules:
//! - `NumenomicsPlan.SbiSpinorNonFmRef.checkNonFmContract` (`"kind": "non_fm"`)
//! - `NumenomicsPlan.SbiEscalationRef.checkSbiEscalationContract` (`"kind": "escalation"`)
//!
//! Every `sbi-policy/v1` JSON payload emitted by this module validates cleanly against
//! `plan_validator check-sbi-policy` with identical field names, thresholds, and error codes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use std::borrow::Cow;

use numenomics_core::rng::Substream;
use numenomics_core::special::sigmoid;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{AdamState, ResMlp, ResMlpBatchWorkspace, ResMlpGrads, shuffle_indices};
use crate::prism::artifact_v1::ArtifactCapability;
use crate::prism::portfolio::{PriorShiftDraws, prior_shift_resample_from_log_ratios};

/// Exact wire schema identifier accepted by `Numenomics/pudding` `plan_validator check-sbi-policy`.
pub const SBI_POLICY_SCHEMA_V1: &str = "sbi-policy/v1";

/// Maximum PSIS `k_hat * 100` for direct `accept_amortized` (`<= 0.50`).
pub const PSIS_KHAT_ADMIT_MAX_X100: u32 = 50;
/// Maximum PSIS `k_hat * 100` for `psis_reweight` (`<= 0.70`).
pub const PSIS_KHAT_CAUTION_MAX_X100: u32 = 70;
/// Default maximum base-flow KL (`<= 2.00` nats) for W4-C hybrid flow-ratio refinement.
pub const HYBRID_RATIO_MAX_BASE_KL_X100: u32 = 200;

/// Single structured contract violation emitted by [`verify_non_fm_policy`] or
/// [`verify_escalation_policy`], matching `plan_validator check-sbi-policy` error codes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyViolation {
    /// Machine-readable Lean/Rust contract error code (e.g. `ESCALATION_ACCEPT_ON_OOD`).
    pub code: Cow<'static, str>,
    /// Human-readable explanation.
    pub detail: String,
}

impl PolicyViolation {
    fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self {
            code: Cow::Borrowed(code),
            detail: detail.into(),
        }
    }
}

/// Non-flow-matching SBI method family (`SbiSpinorNonFmRef.NonFmMethod`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NonFmMethodKind {
    SelfConsistencyFlow,
    HybridFlowRatioPsis,
    ArRiemannBarLomax,
    ConditionalMeanFlow,
    CompositionalScoreSmc,
    RawEqmNonUnitSchedule,
}

/// Wire capability declaration inside `sbi-policy/v1` descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyCapabilityKind {
    NormalizedPosterior,
    UnnormalizedRatio,
    PosteriorSampler,
}

impl From<ArtifactCapability> for PolicyCapabilityKind {
    fn from(cap: ArtifactCapability) -> Self {
        match cap {
            ArtifactCapability::NormalizedPosterior => Self::NormalizedPosterior,
            ArtifactCapability::PosteriorSampler => Self::PosteriorSampler,
        }
    }
}

/// Wire descriptor matching `plan_validator check-sbi-policy` (`"kind": "non_fm"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SbiNonFmPolicyV1 {
    pub schema: Cow<'static, str>,
    pub kind: Cow<'static, str>,
    pub method: NonFmMethodKind,
    pub claimed_capability: PolicyCapabilityKind,
    pub base_head_normalized: bool,
    pub psis_gate_enabled: bool,
    pub base_kl_nats_x100: u32,
    pub max_hybrid_kl_nats_x100: u32,
    pub target_is_multimodal_bayesian: bool,
}

/// Verify an [`SbiNonFmPolicyV1`] descriptor against `SbiSpinorNonFmRef.checkNonFmContract`.
#[must_use]
pub fn verify_non_fm_policy(policy: &SbiNonFmPolicyV1) -> Vec<PolicyViolation> {
    let mut violations = Vec::new();
    if policy.schema.as_ref() != SBI_POLICY_SCHEMA_V1 {
        violations.push(PolicyViolation::new(
            "POLICY_INVALID_SCHEMA",
            format!(
                "expected schema '{SBI_POLICY_SCHEMA_V1}', got '{}'",
                policy.schema
            ),
        ));
    }
    if policy.kind.as_ref() != "non_fm" {
        violations.push(PolicyViolation::new(
            "POLICY_INVALID_KIND",
            format!("expected kind 'non_fm', got '{}'", policy.kind),
        ));
    }
    match policy.method {
        NonFmMethodKind::SelfConsistencyFlow => {
            if policy.claimed_capability == PolicyCapabilityKind::NormalizedPosterior
                && !policy.base_head_normalized
            {
                violations.push(PolicyViolation::new(
                    "NONFM_SC_BASE_NOT_NORMALIZED",
                    "self_consistency_flow claiming normalized_posterior requires base_head_normalized=true",
                ));
            }
        }
        NonFmMethodKind::ArRiemannBarLomax => {
            if policy.claimed_capability == PolicyCapabilityKind::NormalizedPosterior
                && !policy.base_head_normalized
            {
                violations.push(PolicyViolation::new(
                    "NONFM_AR_BAR_HEAD_NOT_NORMALIZED",
                    "ar_riemann_bar_lomax claiming normalized_posterior requires base_head_normalized=true",
                ));
            }
        }
        NonFmMethodKind::HybridFlowRatioPsis => {
            if policy.claimed_capability == PolicyCapabilityKind::NormalizedPosterior {
                violations.push(PolicyViolation::new(
                    "NONFM_HYBRID_RATIO_CLAIMS_NORMALIZED",
                    "hybrid_flow_ratio_psis must not claim normalized_posterior",
                ));
            }
            if !policy.psis_gate_enabled {
                violations.push(PolicyViolation::new(
                    "NONFM_HYBRID_RATIO_MISSING_PSIS_GATE",
                    "hybrid_flow_ratio_psis requires psis_gate_enabled=true",
                ));
            }
            if policy.base_kl_nats_x100 > policy.max_hybrid_kl_nats_x100 {
                violations.push(PolicyViolation::new(
                    "NONFM_HYBRID_RATIO_HIGH_BASE_KL",
                    format!(
                        "base_kl_nats_x100={} exceeds max_hybrid_kl_nats_x100={}",
                        policy.base_kl_nats_x100, policy.max_hybrid_kl_nats_x100
                    ),
                ));
            }
        }
        NonFmMethodKind::ConditionalMeanFlow => {
            if policy.claimed_capability != PolicyCapabilityKind::PosteriorSampler {
                violations.push(PolicyViolation::new(
                    "NONFM_CMF_MUST_BE_SAMPLER",
                    "conditional_mean_flow must claim posterior_sampler",
                ));
            }
        }
        NonFmMethodKind::CompositionalScoreSmc => {
            if policy.claimed_capability != PolicyCapabilityKind::PosteriorSampler {
                violations.push(PolicyViolation::new(
                    "NONFM_CSM_MUST_BE_SAMPLER",
                    "compositional_score_smc must claim posterior_sampler",
                ));
            }
        }
        NonFmMethodKind::RawEqmNonUnitSchedule => {
            if policy.claimed_capability != PolicyCapabilityKind::PosteriorSampler {
                violations.push(PolicyViolation::new(
                    "NONFM_EQM_MUST_BE_SAMPLER",
                    "raw_eqm_non_unit_schedule must claim posterior_sampler",
                ));
            }
            if policy.target_is_multimodal_bayesian {
                violations.push(PolicyViolation::new(
                    "NONFM_RAW_EQM_FORBIDDEN_ON_MULTIMODAL_BAYESIAN",
                    "raw_eqm_non_unit_schedule is forbidden on multimodal Bayesian targets",
                ));
            }
        }
    }
    violations
}

/// 3-tier `Prism -> Cascade` escalation / defensive `TSNPE` route (`SbiEscalationRef`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscalationRouteKind {
    AcceptAmortized,
    PsisReweight,
    EscalateMcmcSmc,
    TsnpeDefensiveRound,
}

/// Wire descriptor matching `plan_validator check-sbi-policy` (`"kind": "escalation"`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SbiEscalationPolicyV1 {
    pub schema: Cow<'static, str>,
    pub kind: Cow<'static, str>,
    pub ood_rejected: bool,
    pub psis_k_hat_x100: u32,
    pub has_explicit_likelihood: bool,
    pub transport_frozen_before_sampling: bool,
    pub target_is_heavy_tailed: bool,
    pub base_is_heavy_tailed: bool,
    pub bridge_cross_fitted: bool,
    pub tsnpe_defensive_beta_x100: u32,
    pub route: EscalationRouteKind,
}

/// Verify an [`SbiEscalationPolicyV1`] descriptor against
/// `SbiEscalationRef.checkSbiEscalationContract`.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn verify_escalation_policy(policy: &SbiEscalationPolicyV1) -> Vec<PolicyViolation> {
    let mut violations = Vec::new();
    if policy.schema.as_ref() != SBI_POLICY_SCHEMA_V1 {
        violations.push(PolicyViolation::new(
            "POLICY_INVALID_SCHEMA",
            format!(
                "expected schema '{SBI_POLICY_SCHEMA_V1}', got '{}'",
                policy.schema
            ),
        ));
    }
    if policy.kind.as_ref() != "escalation" {
        violations.push(PolicyViolation::new(
            "POLICY_INVALID_KIND",
            format!("expected kind 'escalation', got '{}'", policy.kind),
        ));
    }
    match policy.route {
        EscalationRouteKind::AcceptAmortized => {
            if policy.ood_rejected {
                violations.push(PolicyViolation::new(
                    "ESCALATION_ACCEPT_ON_OOD",
                    "cannot accept_amortized when ood_rejected=true",
                ));
            }
            if policy.has_explicit_likelihood && policy.psis_k_hat_x100 > PSIS_KHAT_ADMIT_MAX_X100 {
                violations.push(PolicyViolation::new(
                    "ESCALATION_ACCEPT_HIGH_KHAT",
                    format!(
                        "accept_amortized requires psis_k_hat_x100 <= {PSIS_KHAT_ADMIT_MAX_X100}, got {}",
                        policy.psis_k_hat_x100
                    ),
                ));
            }
        }
        EscalationRouteKind::PsisReweight => {
            if !policy.has_explicit_likelihood {
                violations.push(PolicyViolation::new(
                    "ESCALATION_PSIS_REQUIRES_LIKELIHOOD",
                    "psis_reweight requires has_explicit_likelihood=true",
                ));
            }
            if policy.ood_rejected {
                violations.push(PolicyViolation::new(
                    "ESCALATION_PSIS_ON_OOD",
                    "cannot psis_reweight when ood_rejected=true",
                ));
            }
            if policy.psis_k_hat_x100 > PSIS_KHAT_CAUTION_MAX_X100 {
                violations.push(PolicyViolation::new(
                    "ESCALATION_PSIS_KHAT_EXCEEDS_70",
                    format!(
                        "psis_reweight requires psis_k_hat_x100 <= {PSIS_KHAT_CAUTION_MAX_X100}, got {}",
                        policy.psis_k_hat_x100
                    ),
                ));
            }
        }
        EscalationRouteKind::EscalateMcmcSmc => {
            if !policy.has_explicit_likelihood {
                violations.push(PolicyViolation::new(
                    "ESCALATION_MCMC_REQUIRES_LIKELIHOOD",
                    "escalate_mcmc_smc requires has_explicit_likelihood=true",
                ));
            }
            if !policy.transport_frozen_before_sampling {
                violations.push(PolicyViolation::new(
                    "ESCALATION_MCMC_UNFROZEN_TRANSPORT",
                    "escalate_mcmc_smc requires transport_frozen_before_sampling=true",
                ));
            }
            if !policy.bridge_cross_fitted {
                violations.push(PolicyViolation::new(
                    "ESCALATION_BRIDGE_NOT_CROSS_FITTED",
                    "escalate_mcmc_smc requires bridge_cross_fitted=true",
                ));
            }
            if policy.target_is_heavy_tailed && !policy.base_is_heavy_tailed {
                violations.push(PolicyViolation::new(
                    "ESCALATION_LIPSCHITZ_BARRIER_LIGHT_BASE",
                    "heavy-tailed target requires heavy-tailed preconditioning base",
                ));
            }
        }
        EscalationRouteKind::TsnpeDefensiveRound => {
            if policy.tsnpe_defensive_beta_x100 == 0 {
                violations.push(PolicyViolation::new(
                    "ESCALATION_TSNPE_ZERO_DEFENSIVE_BETA",
                    "tsnpe_defensive_round requires 1 <= tsnpe_defensive_beta_x100 <= 100",
                ));
            } else if policy.tsnpe_defensive_beta_x100 > 100 {
                violations.push(PolicyViolation::new(
                    "ESCALATION_TSNPE_BETA_OVER_100",
                    format!(
                        "tsnpe_defensive_beta_x100={} exceeds 100",
                        policy.tsnpe_defensive_beta_x100
                    ),
                ));
            }
        }
    }
    violations
}

/// Inputs to the deterministic 3-tier `Prism -> Cascade` / defensive `TSNPE` escalation router.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EscalationInputs {
    /// Tier-1 conformal summary OOD rejection flag.
    pub ood_rejected: bool,
    /// Optional Vehtari PSIS tail index `k_hat` (required when `has_explicit_likelihood` is true).
    pub psis_k_hat: Option<f64>,
    /// Whether an evaluable likelihood `log p(y | theta)` is available (`.num` model).
    pub has_explicit_likelihood: bool,
    /// Whether the flow transport `T_phi` is frozen prior to MCMC/SMC draws.
    pub transport_frozen_before_sampling: bool,
    /// Whether the target posterior has power-law / heavy tails.
    pub target_is_heavy_tailed: bool,
    /// Whether the preconditioning base distribution is heavy-tailed (e.g. Student-t).
    pub base_is_heavy_tailed: bool,
    /// Whether `BridgeLogZ` proposals are cross-fitted (disjoint from denominator draws).
    pub bridge_cross_fitted: bool,
    /// Defensive prior mixing fraction `beta in (0, 1]` for implicit-simulator `TSNPE` (default `0.10`).
    pub tsnpe_defensive_beta: f64,
    /// Force exact Tier-3 asymptotic escalation even if Tier 1/2 diagnostics pass.
    pub require_exact_asymptotics: bool,
}

/// Conservative fixed-point x100 upper-bound quantization avoiding binary-float `+1` overshoot
/// on exact hundredths (e.g. `0.07`, `0.14`, `0.28`, `0.55`, `0.56`).
#[inline]
fn quantize_nonneg_x100_ceil(val: f64, cap: u32) -> u32 {
    if val <= 0.0 {
        0
    } else {
        (val * 100.0 - 1e-9).ceil().clamp(0.0, f64::from(cap)) as u32
    }
}

/// Conservative fixed-point x100 lower-bound quantization avoiding binary-float `-1` undershoot
/// on exact hundredths.
#[inline]
fn quantize_nonneg_x100_floor(val: f64, cap: u32) -> u32 {
    if val <= 0.0 {
        0
    } else {
        (val * 100.0 + 1e-9).floor().clamp(0.0, f64::from(cap)) as u32
    }
}

fn quantize_k_hat_x100(k_hat: Option<f64>, has_explicit_likelihood: bool) -> u32 {
    match k_hat {
        Some(k) if k.is_finite() => quantize_nonneg_x100_ceil(k, 10_000),
        // Missing or non-finite k_hat on an explicit-likelihood model fails closed (> 70).
        _ if has_explicit_likelihood => 10_000,
        _ => 0,
    }
}

/// Deterministically select and contract-verify the 3-tier escalation route (`SbiEscalationRef`).
///
/// # Errors
/// Returns [`SbiError::InvalidConfig`] if the selected Tier-3 route violates any safety invariant
/// (unfrozen transport, light base on heavy-tailed target, uncross-fitted bridge, or invalid
/// defensive `TSNPE` mixing fraction `beta`).
pub fn decide_escalation_route(
    inputs: &EscalationInputs,
) -> Result<SbiEscalationPolicyV1, SbiError> {
    let k_hat_x100 = quantize_k_hat_x100(inputs.psis_k_hat, inputs.has_explicit_likelihood);
    let beta_x100 = if inputs.tsnpe_defensive_beta.is_finite() && inputs.tsnpe_defensive_beta > 0.0
    {
        if inputs.tsnpe_defensive_beta > 1.0 {
            101
        } else {
            (inputs.tsnpe_defensive_beta * 100.0)
                .round()
                .clamp(1.0, 100.0) as u32
        }
    } else {
        0
    };

    let route = if inputs.has_explicit_likelihood {
        if inputs.require_exact_asymptotics
            || inputs.ood_rejected
            || k_hat_x100 > PSIS_KHAT_CAUTION_MAX_X100
        {
            EscalationRouteKind::EscalateMcmcSmc
        } else if k_hat_x100 > PSIS_KHAT_ADMIT_MAX_X100 {
            EscalationRouteKind::PsisReweight
        } else {
            EscalationRouteKind::AcceptAmortized
        }
    } else if inputs.require_exact_asymptotics || inputs.ood_rejected {
        EscalationRouteKind::TsnpeDefensiveRound
    } else {
        EscalationRouteKind::AcceptAmortized
    };

    let policy = SbiEscalationPolicyV1 {
        schema: Cow::Borrowed(SBI_POLICY_SCHEMA_V1),
        kind: Cow::Borrowed("escalation"),
        ood_rejected: inputs.ood_rejected,
        psis_k_hat_x100: k_hat_x100,
        has_explicit_likelihood: inputs.has_explicit_likelihood,
        transport_frozen_before_sampling: inputs.transport_frozen_before_sampling,
        target_is_heavy_tailed: inputs.target_is_heavy_tailed,
        base_is_heavy_tailed: inputs.base_is_heavy_tailed,
        bridge_cross_fitted: inputs.bridge_cross_fitted,
        tsnpe_defensive_beta_x100: beta_x100,
        route,
    };

    let violations = verify_escalation_policy(&policy);
    if !violations.is_empty() {
        let codes: Vec<&str> = violations.iter().map(|v| v.code.as_ref()).collect();
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "escalation route {:?} rejected by SbiEscalationRef contract: {}",
                policy.route,
                codes.join(", ")
            ),
        });
    }
    Ok(policy)
}

/// Exact defensive `TSNPE` log-weight `ln(beta + (1 - beta) * 1_{in_hpd})` (`0 < beta <= 1`).
///
/// Preserves strictly positive prior support everywhere and caps importance ratios at `1 / beta`.
///
/// # Errors
/// Returns [`SbiError::InvalidConfig`] if `beta` is not finite or outside `(0, 1]`.
pub fn defensive_tsnpe_log_weight(in_hpd: bool, beta: f64) -> Result<f64, SbiError> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "ESCALATION_TSNPE_ZERO_DEFENSIVE_BETA: defensive beta must be in (0, 1], got {beta}"
            ),
        });
    }
    if beta > 1.0 {
        return Err(SbiError::InvalidConfig {
            detail: format!(
                "ESCALATION_TSNPE_BETA_OVER_100: defensive beta must be <= 1.0, got {beta}"
            ),
        });
    }
    Ok(if in_hpd { 0.0 } else { beta.ln() })
}

// ============================================================================
// W4-A: Self-Consistency (SC) Loss on Unlabeled Observations
// ============================================================================

/// Configuration for **W4-A** Huber-clipped Self-Consistency (SC) loss (`arXiv:2501.13483`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfConsistencyConfig {
    /// Minimum detached proposal draws `M` per unlabeled observation (`>= 4`, default `8`).
    pub min_draws: usize,
    /// Huber clipping threshold `delta` in nats (default `10.0`).
    pub huber_delta: f64,
    /// Defensive prior mixture weight `alpha_prior in (0, 1]` preventing mode-miss collapse
    /// (`SbiEscalationRef.sc_mode_miss_counterexample`, default `0.50`).
    pub defensive_prior_mix: f64,
}

impl Default for SelfConsistencyConfig {
    fn default() -> Self {
        Self {
            min_draws: 8,
            huber_delta: 10.0,
            defensive_prior_mix: 0.50,
        }
    }
}

/// Output of [`self_consistency_loss_huber`].
#[derive(Clone, Debug, PartialEq)]
pub struct SelfConsistencyResult {
    /// Huber-clipped within-observation variance loss (equals exact sample variance inside `|r| <= delta`).
    pub loss: f64,
    /// Estimated log marginal likelihood `mean_m(log p(theta_m) + log p(y | theta_m) - log q(theta_m | y))`.
    pub mean_log_evidence: f64,
    /// Exact analytic gradient `d(loss) / d(log_q[m])` for each detached draw `m = 0..M`.
    pub grad_log_q: Vec<f64>,
    /// Number of draws whose centered residual exceeded `huber_delta`.
    pub n_huber_clipped: usize,
}

/// Compute **W4-A** Huber-clipped Self-Consistency loss and exact analytic `dL_SC / d(log_q_m)`.
///
/// For detached draws `theta^{(m)}` (`m = 1..M`, `M >= min_draws >= 4`) from a defensive mixture
/// containing prior mass (`defensive_prior_mix > 0`), defines
/// `e_m = log_prior[m] + log_lik[m] - log_q[m]`, `r_m = e_m - mean(e)`, and
/// `L_SC = (2 / (M - 1)) * sum_m huber_delta(r_m)`.
///
/// # Errors
/// Returns [`SbiError`] on invalid config, mismatched slice lengths, `M < max(4, min_draws)`,
/// or non-finite log-densities.
pub fn self_consistency_loss_huber(
    log_prior: &[f64],
    log_lik: &[f64],
    log_q: &[f64],
    cfg: &SelfConsistencyConfig,
) -> Result<SelfConsistencyResult, SbiError> {
    if cfg.min_draws < 4
        || !cfg.huber_delta.is_finite()
        || cfg.huber_delta <= 0.0
        || !cfg.defensive_prior_mix.is_finite()
        || cfg.defensive_prior_mix <= 0.0
        || cfg.defensive_prior_mix > 1.0
    {
        return Err(SbiError::InvalidConfig {
            detail: "SelfConsistencyConfig requires min_draws >= 4, huber_delta > 0, and defensive_prior_mix in (0, 1]"
                .to_owned(),
        });
    }
    let m = log_q.len();
    if log_prior.len() != m {
        return Err(SbiError::DimensionMismatch {
            expected: m,
            actual: log_prior.len(),
        });
    }
    if log_lik.len() != m {
        return Err(SbiError::DimensionMismatch {
            expected: m,
            actual: log_lik.len(),
        });
    }
    if m < cfg.min_draws {
        return Err(SbiError::InsufficientData {
            detail: format!(
                "self_consistency_loss_huber requires >= {} draws, got {m}",
                cfg.min_draws
            ),
        });
    }
    if !log_prior.iter().all(|v| v.is_finite())
        || !log_lik.iter().all(|v| v.is_finite())
        || !log_q.iter().all(|v| v.is_finite())
    {
        return Err(SbiError::NumericalFailure {
            detail: "non-finite log-density in self_consistency_loss_huber".to_owned(),
        });
    }

    let inv_m = 1.0 / (m as f64);
    let mut e = Vec::with_capacity(m);
    let mut e_bar = 0.0;
    for i in 0..m {
        let ei = log_prior[i] + log_lik[i] - log_q[i];
        e.push(ei);
        e_bar += ei * inv_m;
    }

    let delta = cfg.huber_delta;
    let scale = 2.0 / ((m - 1) as f64);
    let mut loss_sum = 0.0;
    let mut dh = Vec::with_capacity(m);
    let mut dh_bar = 0.0;
    let mut n_huber_clipped = 0_usize;

    for &ei in &e {
        let r = ei - e_bar;
        let abs_r = r.abs();
        let (h_val, h_prime) = if abs_r <= delta {
            (0.5 * r * r, r)
        } else {
            n_huber_clipped += 1;
            (delta * (abs_r - 0.5 * delta), delta * r.signum())
        };
        loss_sum += h_val;
        dh.push(h_prime);
        dh_bar += h_prime * inv_m;
    }

    // Since dr_k / d(log_q_i) = -(1_{k==i} - 1/M):
    // dL / d(log_q_i) = -scale * (h'(r_i) - mean_k h'(r_k)).
    let grad_log_q: Vec<f64> = dh.iter().map(|&hp| -scale * (hp - dh_bar)).collect();
    Ok(SelfConsistencyResult {
        loss: scale * loss_sum,
        mean_log_evidence: e_bar,
        grad_log_q,
        n_huber_clipped,
    })
}

// ============================================================================
// W4-C: Hybrid Reference-Flow + Ratio Classifier + Vehtari PSIS Gate
// ============================================================================

/// Configuration for **W4-C** Hybrid Reference-Flow + Ratio Classifier (`arXiv:2609.30196`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HybridRatioConfig {
    /// Hard base-flow KL admission ceiling in nats (default `2.0`, `SbiSpinorNonFmRef`).
    pub max_base_kl_nats: f64,
    /// Negative reference draws per positive calibration pair `K_neg >= 1` (default `4`).
    pub k_neg: usize,
    /// Hidden width of the binary logistic ratio classifier `ResMlp` (default `48`).
    pub hidden_dim: usize,
    /// Maximum BCE training epochs (default `25`).
    pub max_epochs: usize,
    /// Mini-batch size over `(pos + neg)` pairs (default `64`).
    pub batch_size: usize,
    /// `AdamW` learning rate (default `3e-3`).
    pub learning_rate: f64,
    /// `AdamW` weight decay (default `1e-3`).
    pub weight_decay: f64,
    /// Global gradient-norm clip ceiling (default `5.0`).
    pub max_grad_norm: f64,
}

impl Default for HybridRatioConfig {
    fn default() -> Self {
        Self {
            max_base_kl_nats: 2.0,
            k_neg: 4,
            hidden_dim: 48,
            max_epochs: 25,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            max_grad_norm: 5.0,
        }
    }
}

/// 3-way Vehtari PSIS admission verdict for W4-C hybrid refinement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PsisGateVerdict {
    /// `k_hat <= 0.50`: finite-variance refined draws admitted (`UnnormalizedRatio`).
    Admitted,
    /// `0.50 < k_hat <= 0.70`: refined draws admitted with caution flag.
    Caution,
    /// `k_hat > 0.70` or non-finite: fail-closed fallback to unmodified reference draws.
    FallbackToReference,
}

/// Output of [`HybridRatioRefiner::refine_draws`].
#[derive(Clone, Debug, PartialEq)]
pub struct HybridRefinedDraws {
    /// Declared capability (`PolicyCapabilityKind::UnnormalizedRatio`).
    pub capability: PolicyCapabilityKind,
    /// 3-way PSIS gate verdict.
    pub verdict: PsisGateVerdict,
    /// Flat row-major `[n_out, d_theta]` draws (either PSIS-resampled or unmodified reference).
    pub draws: Vec<f64>,
    /// Kish effective sample size of the ratio weights (or `n_out` on fallback).
    pub ess: f64,
    /// Estimated Vehtari PSIS tail index `k_hat` (`None` fails closed to `FallbackToReference`).
    pub psis_k_hat: Option<f64>,
}

/// **W4-C Hybrid Reference-Flow + Ratio Classifier** (strictly `PolicyCapabilityKind::UnnormalizedRatio`).
///
/// Trained on a disjoint calibration split `Cal_ratio` (`cal_s`, `cal_u`, label 1) vs `K_neg`
/// fresh draws from the frozen base reference flow `q_ref` (label 0), predicting
/// `log r_hat(u, s) = logit(u, s) + ln(K_neg)` and gating every refinement through Vehtari PSIS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HybridRatioRefiner {
    summary_dim: usize,
    dim: usize,
    k_neg: usize,
    base_kl_nats: f64,
    max_base_kl_nats: f64,
    classifier: ResMlp,
}

impl HybridRatioRefiner {
    /// Declared capability — strictly [`PolicyCapabilityKind::UnnormalizedRatio`], never
    /// `NormalizedPosterior`.
    #[must_use]
    pub const fn capability(&self) -> PolicyCapabilityKind {
        PolicyCapabilityKind::UnnormalizedRatio
    }

    /// Emit the exact `sbi-policy/v1` `"non_fm"` policy descriptor matching
    /// `NumenomicsPlan.SbiSpinorNonFmRef.checkNonFmContract`.
    #[must_use]
    pub fn non_fm_policy_descriptor(&self) -> SbiNonFmPolicyV1 {
        let base_kl_x100 = quantize_nonneg_x100_ceil(self.base_kl_nats, 100_000);
        let max_kl_x100 = quantize_nonneg_x100_floor(self.max_base_kl_nats, 100_000);
        SbiNonFmPolicyV1 {
            schema: Cow::Borrowed(SBI_POLICY_SCHEMA_V1),
            kind: Cow::Borrowed("non_fm"),
            method: NonFmMethodKind::HybridFlowRatioPsis,
            claimed_capability: PolicyCapabilityKind::UnnormalizedRatio,
            base_head_normalized: true,
            psis_gate_enabled: true,
            base_kl_nats_x100: base_kl_x100,
            max_hybrid_kl_nats_x100: max_kl_x100,
            target_is_multimodal_bayesian: true,
        }
    }

    /// Fit the ratio classifier on disjoint `(cal_s, cal_u)` vs `K_neg * n_cal` reference draws
    /// `neg_u` (`neg_u[i * k_neg + k]` paired with `cal_s[i]`), failing closed if
    /// `base_kl_nats > cfg.max_base_kl_nats`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `base_kl_nats` exceeds the KL gate or inputs are malformed.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn fit_on_cal_ratio(
        cal_s: &[f64],
        cal_u: &[f64],
        neg_u: &[f64],
        n_cal: usize,
        summary_dim: usize,
        dim: usize,
        base_kl_nats: f64,
        cfg: &HybridRatioConfig,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if !cfg.max_base_kl_nats.is_finite()
            || cfg.max_base_kl_nats <= 0.0
            || cfg.k_neg == 0
            || cfg.hidden_dim < 4
            || cfg.max_epochs == 0
            || cfg.batch_size < 4
            || !cfg.learning_rate.is_finite()
            || cfg.learning_rate <= 0.0
            || !cfg.weight_decay.is_finite()
            || cfg.weight_decay < 0.0
            || !cfg.max_grad_norm.is_finite()
            || cfg.max_grad_norm <= 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: "invalid HybridRatioConfig hyperparameters".to_owned(),
            });
        }
        if !base_kl_nats.is_finite() || base_kl_nats < 0.0 || base_kl_nats > cfg.max_base_kl_nats {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NONFM_HYBRID_RATIO_HIGH_BASE_KL: base_kl_nats={base_kl_nats} violates ceiling {}",
                    cfg.max_base_kl_nats
                ),
            });
        }
        if n_cal < 8 || dim == 0 || summary_dim == 0 {
            return Err(SbiError::InsufficientData {
                detail: "HybridRatioRefiner requires n_cal >= 8, dim >= 1, summary_dim >= 1"
                    .to_owned(),
            });
        }
        if cal_s.len() != n_cal * summary_dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_cal * summary_dim,
                actual: cal_s.len(),
            });
        }
        if cal_u.len() != n_cal * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_cal * dim,
                actual: cal_u.len(),
            });
        }
        let n_neg = n_cal * cfg.k_neg;
        if neg_u.len() != n_neg * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_neg * dim,
                actual: neg_u.len(),
            });
        }
        if !cal_s.iter().all(|v| v.is_finite())
            || !cal_u.iter().all(|v| v.is_finite())
            || !neg_u.iter().all(|v| v.is_finite())
        {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite inputs in HybridRatioRefiner::fit_on_cal_ratio".to_owned(),
            });
        }

        let in_dim = dim + summary_dim;
        let n_total = n_cal + n_neg;
        let mut x_all = Vec::with_capacity(n_total * in_dim);
        let mut y_all = Vec::with_capacity(n_total);
        for i in 0..n_cal {
            x_all.extend_from_slice(&cal_u[i * dim..(i + 1) * dim]);
            x_all.extend_from_slice(&cal_s[i * summary_dim..(i + 1) * summary_dim]);
            y_all.push(1.0_f64);
        }
        for i in 0..n_cal {
            let s_row = &cal_s[i * summary_dim..(i + 1) * summary_dim];
            for k in 0..cfg.k_neg {
                let idx = i * cfg.k_neg + k;
                x_all.extend_from_slice(&neg_u[idx * dim..(idx + 1) * dim]);
                x_all.extend_from_slice(s_row);
                y_all.push(0.0_f64);
            }
        }

        let mut classifier = ResMlp::new(in_dim, cfg.hidden_dim, 1, 0.02, rng);
        let mut grads = ResMlpGrads::zeros_like(&classifier);
        let mut adam = AdamState::new(classifier.param_count());
        let mut ws = ResMlpBatchWorkspace::default();
        let mut order: Vec<usize> = (0..n_total).collect();

        let max_bs = cfg.batch_size.min(n_total);
        let mut x_batch = vec![0.0_f64; max_bs * in_dim];
        let mut logits = vec![0.0_f64; max_bs];
        let mut dlogits = vec![0.0_f64; max_bs];
        let mut dx = vec![0.0_f64; max_bs * in_dim];

        for _epoch in 0..cfg.max_epochs {
            shuffle_indices(&mut order, rng);
            let mut start = 0;
            while start < n_total {
                let end = (start + cfg.batch_size).min(n_total);
                let bs = end - start;
                let inv_bs = 1.0 / (bs as f64);

                for (b, &idx) in order[start..end].iter().enumerate() {
                    x_batch[b * in_dim..(b + 1) * in_dim]
                        .copy_from_slice(&x_all[idx * in_dim..(idx + 1) * in_dim]);
                }

                let x_slice = &x_batch[..bs * in_dim];
                let l_slice = &mut logits[..bs];
                let dl_slice = &mut dlogits[..bs];
                let dx_slice = &mut dx[..bs * in_dim];

                classifier.forward_batch_cached(x_slice, bs, l_slice, &mut ws);
                for (b, &idx) in order[start..end].iter().enumerate() {
                    // Exact unweighted BCE gradient: d/ds [softplus(-s)*y + softplus(s)*(1-y)] = sigmoid(s) - y
                    dl_slice[b] = (sigmoid(l_slice[b]) - y_all[idx]) * inv_bs;
                }

                grads.zero();
                classifier
                    .backward_batch_accum(x_slice, dl_slice, bs, &mut ws, &mut grads, dx_slice);
                if let Some(step) = adam.begin_step(
                    grads.grad_sq_norm(),
                    cfg.learning_rate,
                    cfg.weight_decay,
                    cfg.max_grad_norm,
                ) {
                    let mut offset = 0;
                    classifier.adam_step(&grads, &mut adam, &mut offset, step);
                }
                start = end;
            }
        }

        Ok(Self {
            summary_dim,
            dim,
            k_neg: cfg.k_neg,
            base_kl_nats,
            max_base_kl_nats: cfg.max_base_kl_nats,
            classifier,
        })
    }

    /// Predict the estimated log density ratio `log r_hat(u, s) = logit(u, s) + ln(K_neg)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn log_ratio(&self, u: &[f64], summary: &[f64]) -> Result<f64, SbiError> {
        if u.len() != self.dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.dim,
                actual: u.len(),
            });
        }
        if summary.len() != self.summary_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.summary_dim,
                actual: summary.len(),
            });
        }
        if !u.iter().all(|v| v.is_finite()) || !summary.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite input in HybridRatioRefiner::log_ratio".to_owned(),
            });
        }
        let mut x = Vec::with_capacity(self.dim + self.summary_dim);
        x.extend_from_slice(u);
        x.extend_from_slice(summary);
        let mut out = [0.0_f64; 1];
        self.classifier.forward(&x, &mut out);
        let lr = out[0] + (self.k_neg as f64).ln();
        if !lr.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite log_ratio output".to_owned(),
            });
        }
        Ok(lr)
    }

    /// Refine reference draws `ref_draws` (`[n_ref, dim]`) with mandatory Vehtari PSIS gating.
    ///
    /// - `k_hat <= 0.50` -> [`PsisGateVerdict::Admitted`]
    /// - `0.50 < k_hat <= 0.70` -> [`PsisGateVerdict::Caution`]
    /// - `k_hat > 0.70` or non-finite -> [`PsisGateVerdict::FallbackToReference`] (fail-closed)
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch, `n_ref < 2`, `n_out == 0`, or non-finite inputs.
    pub fn refine_draws(
        &self,
        ref_draws: &[f64],
        n_ref: usize,
        summary: &[f64],
        n_out: usize,
        rng: &mut Substream,
    ) -> Result<HybridRefinedDraws, SbiError> {
        if n_ref < 2 || n_out == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "HybridRatioRefiner::refine_draws requires n_ref >= 2 and n_out >= 1"
                    .to_owned(),
            });
        }
        if ref_draws.len() != n_ref * self.dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_ref * self.dim,
                actual: ref_draws.len(),
            });
        }
        let mut log_ratios = Vec::with_capacity(n_ref);
        for i in 0..n_ref {
            let row = &ref_draws[i * self.dim..(i + 1) * self.dim];
            log_ratios.push(self.log_ratio(row, summary)?);
        }
        let PriorShiftDraws {
            draws,
            ess,
            psis_k_hat,
            ..
        } = prior_shift_resample_from_log_ratios(
            ref_draws,
            &log_ratios,
            n_ref,
            self.dim,
            n_out,
            rng,
        )?;

        let k_hat_x100 = quantize_k_hat_x100(psis_k_hat, true);
        let verdict = if k_hat_x100 <= PSIS_KHAT_ADMIT_MAX_X100 {
            PsisGateVerdict::Admitted
        } else if k_hat_x100 <= PSIS_KHAT_CAUTION_MAX_X100 {
            PsisGateVerdict::Caution
        } else {
            PsisGateVerdict::FallbackToReference
        };

        if verdict == PsisGateVerdict::FallbackToReference {
            // Fail closed back to unmodified reference-flow draws (cyclic if n_out > n_ref).
            let mut fallback = Vec::with_capacity(n_out * self.dim);
            for i in 0..n_out {
                let src_idx = i % n_ref;
                fallback
                    .extend_from_slice(&ref_draws[src_idx * self.dim..(src_idx + 1) * self.dim]);
            }
            return Ok(HybridRefinedDraws {
                capability: PolicyCapabilityKind::NormalizedPosterior,
                verdict,
                draws: fallback,
                ess: n_out.min(n_ref) as f64,
                psis_k_hat,
            });
        }

        let flat_draws: Vec<f64> = draws.into_iter().flatten().collect();
        Ok(HybridRefinedDraws {
            capability: PolicyCapabilityKind::UnnormalizedRatio,
            verdict,
            draws: flat_draws,
            ess,
            psis_k_hat,
        })
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::*;

    #[test]
    fn escalation_router_and_policy_verifier_match_lean_contract_thresholds() {
        // Tier 1+2 clean pass -> AcceptAmortized
        let ok_in = EscalationInputs {
            ood_rejected: false,
            psis_k_hat: Some(0.42),
            has_explicit_likelihood: true,
            transport_frozen_before_sampling: true,
            target_is_heavy_tailed: true,
            base_is_heavy_tailed: true,
            bridge_cross_fitted: true,
            tsnpe_defensive_beta: 0.10,
            require_exact_asymptotics: false,
        };
        let p1 = decide_escalation_route(&ok_in).unwrap();
        assert_eq!(p1.route, EscalationRouteKind::AcceptAmortized);
        assert_eq!(p1.psis_k_hat_x100, 42);
        assert_eq!(verify_escalation_policy(&p1), Vec::new());

        // 0.50 < k_hat <= 0.70 -> PsisReweight
        let mut p2_in = ok_in;
        p2_in.psis_k_hat = Some(0.62);
        let p2 = decide_escalation_route(&p2_in).unwrap();
        assert_eq!(p2.route, EscalationRouteKind::PsisReweight);
        assert_eq!(verify_escalation_policy(&p2), Vec::new());

        // k_hat > 0.70 -> EscalateMcmcSmc
        let mut p3_in = ok_in;
        p3_in.psis_k_hat = Some(0.85);
        let p3 = decide_escalation_route(&p3_in).unwrap();
        assert_eq!(p3.route, EscalationRouteKind::EscalateMcmcSmc);
        assert_eq!(verify_escalation_policy(&p3), Vec::new());

        // Lipschitz barrier: heavy target with light base MUST fail closed
        let mut bad_base = p3_in;
        bad_base.base_is_heavy_tailed = false;
        let err = decide_escalation_route(&bad_base).unwrap_err();
        assert!(
            err.to_string()
                .contains("ESCALATION_LIPSCHITZ_BARRIER_LIGHT_BASE")
        );

        // Unfrozen transport MUST fail closed
        let mut unfrozen = p3_in;
        unfrozen.transport_frozen_before_sampling = false;
        let err2 = decide_escalation_route(&unfrozen).unwrap_err();
        assert!(
            err2.to_string()
                .contains("ESCALATION_MCMC_UNFROZEN_TRANSPORT")
        );

        // Implicit simulator OOD -> TsnpeDefensiveRound (zero beta fails closed)
        let mut imp = ok_in;
        imp.has_explicit_likelihood = false;
        imp.ood_rejected = true;
        let p4 = decide_escalation_route(&imp).unwrap();
        assert_eq!(p4.route, EscalationRouteKind::TsnpeDefensiveRound);
        assert_eq!(p4.tsnpe_defensive_beta_x100, 10);

        imp.tsnpe_defensive_beta = 0.0;
        let err_beta = decide_escalation_route(&imp).unwrap_err();
        assert!(
            err_beta
                .to_string()
                .contains("ESCALATION_TSNPE_ZERO_DEFENSIVE_BETA")
        );

        // Exact JSON round-trip from an owned runtime String + deny_unknown_fields + quantization parity
        let json_str: String = serde_json::to_string(&p2).unwrap();
        let parsed: SbiEscalationPolicyV1 = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed, p2);
        assert_eq!(verify_escalation_policy(&parsed), Vec::new());

        let bad_unknown = json_str.replacen('}', r#","extra_field":1}"#, 1);
        assert!(serde_json::from_str::<SbiEscalationPolicyV1>(&bad_unknown).is_err());

        let bad_schema = json_str.replace("sbi-policy/v1", "wrong/v0");
        let parsed_bad: SbiEscalationPolicyV1 = serde_json::from_str(&bad_schema).unwrap();
        let bad_codes: Vec<String> = verify_escalation_policy(&parsed_bad)
            .into_iter()
            .map(|v| v.code.into_owned())
            .collect();
        assert!(bad_codes.iter().any(|c| c == "POLICY_INVALID_SCHEMA"));

        // Exact hundredths (0.07, 0.14, 0.28, 0.55, 0.56, 0.50, 0.70, 2.00) must not overshoot/undershoot
        for k in 0..=200_u32 {
            let x = f64::from(k) / 100.0;
            assert_eq!(
                quantize_nonneg_x100_ceil(x, 100_000),
                k,
                "ceil failed for {x}"
            );
            assert_eq!(
                quantize_nonneg_x100_floor(x, 100_000),
                k,
                "floor failed for {x}"
            );
        }
    }

    #[test]
    fn non_fm_policy_verifier_enforces_all_lean_gates() {
        let mut pol = SbiNonFmPolicyV1 {
            schema: Cow::Borrowed(SBI_POLICY_SCHEMA_V1),
            kind: Cow::Borrowed("non_fm"),
            method: NonFmMethodKind::HybridFlowRatioPsis,
            claimed_capability: PolicyCapabilityKind::NormalizedPosterior,
            base_head_normalized: true,
            psis_gate_enabled: false,
            base_kl_nats_x100: 250,
            max_hybrid_kl_nats_x100: 200,
            target_is_multimodal_bayesian: true,
        };
        let codes: Vec<String> = verify_non_fm_policy(&pol)
            .into_iter()
            .map(|v| v.code.into_owned())
            .collect();
        assert!(
            codes
                .iter()
                .any(|c| c == "NONFM_HYBRID_RATIO_CLAIMS_NORMALIZED")
        );
        assert!(
            codes
                .iter()
                .any(|c| c == "NONFM_HYBRID_RATIO_MISSING_PSIS_GATE")
        );
        assert!(codes.iter().any(|c| c == "NONFM_HYBRID_RATIO_HIGH_BASE_KL"));

        // Distinct Lean sampler-only error codes + owned String round-trip
        for (method, expected_code) in [
            (
                NonFmMethodKind::ConditionalMeanFlow,
                "NONFM_CMF_MUST_BE_SAMPLER",
            ),
            (
                NonFmMethodKind::CompositionalScoreSmc,
                "NONFM_CSM_MUST_BE_SAMPLER",
            ),
            (
                NonFmMethodKind::RawEqmNonUnitSchedule,
                "NONFM_EQM_MUST_BE_SAMPLER",
            ),
        ] {
            pol.method = method;
            pol.claimed_capability = PolicyCapabilityKind::NormalizedPosterior;
            let raw: String = serde_json::to_string(&pol).unwrap();
            let rt: SbiNonFmPolicyV1 = serde_json::from_str(&raw).unwrap();
            let c: Vec<String> = verify_non_fm_policy(&rt)
                .into_iter()
                .map(|v| v.code.into_owned())
                .collect();
            assert!(
                c.iter().any(|x| x == expected_code),
                "expected {expected_code} for {method:?}, got {c:?}"
            );
        }

        pol.method = NonFmMethodKind::RawEqmNonUnitSchedule;
        pol.claimed_capability = PolicyCapabilityKind::PosteriorSampler;
        let codes2: Vec<String> = verify_non_fm_policy(&pol)
            .into_iter()
            .map(|v| v.code.into_owned())
            .collect();
        assert!(
            codes2
                .iter()
                .any(|c| c == "NONFM_RAW_EQM_FORBIDDEN_ON_MULTIMODAL_BAYESIAN")
        );
    }

    #[test]
    fn self_consistency_loss_zero_at_exact_posterior_and_matches_fd_gradient() {
        let cfg = SelfConsistencyConfig {
            min_draws: 4,
            huber_delta: 2.0,
            defensive_prior_mix: 0.5,
        };
        let log_prior = [-1.0, -2.0, -0.5, -1.5, -0.8, -1.2];
        let log_lik = [-3.0, -2.5, -4.0, -1.0, -2.2, -3.5];
        let log_z = -2.3;
        // Exact posterior: log_q = log_prior + log_lik - log_z => L_SC == 0
        let exact_lq: Vec<f64> = log_prior
            .iter()
            .zip(log_lik.iter())
            .map(|(&lp, &ll)| lp + ll - log_z)
            .collect();
        let res0 = self_consistency_loss_huber(&log_prior, &log_lik, &exact_lq, &cfg).unwrap();
        assert!(res0.loss.abs() < 1e-14);
        assert!((res0.mean_log_evidence - log_z).abs() < 1e-14);
        assert!(res0.grad_log_q.iter().all(|g| g.abs() < 1e-14));

        // Perturbed log_q hitting BOTH quadratic and Huber-clipped (> 2.0) regimes
        let pert_lq = [-1.5, -1.9, -2.1, -0.3, -1.2, -12.0];
        let res = self_consistency_loss_huber(&log_prior, &log_lik, &pert_lq, &cfg).unwrap();
        assert!(res.n_huber_clipped >= 1);
        let h = 1e-6;
        for i in 0..pert_lq.len() {
            let mut lqp = pert_lq;
            lqp[i] += h;
            let mut lqm = pert_lq;
            lqm[i] -= h;
            let lp = self_consistency_loss_huber(&log_prior, &log_lik, &lqp, &cfg)
                .unwrap()
                .loss;
            let lm = self_consistency_loss_huber(&log_prior, &log_lik, &lqm, &cfg)
                .unwrap()
                .loss;
            let fd = (lp - lm) / (2.0 * h);
            assert!(
                (res.grad_log_q[i] - fd).abs() < 1e-8,
                "SC grad mismatch at {i}: {} vs {fd}",
                res.grad_log_q[i]
            );
        }
    }

    #[test]
    fn hybrid_ratio_refiner_enforces_kl_gate_recovers_mean_shift_and_tsnpe_bounds() {
        let mut rng = Substream::new(2026, PhaseDomain::Pilot, 55, 0);
        let n_cal = 120;
        let d = 2;
        let s_dim = 1;
        let k_neg = 4;
        // True target u ~ N([+0.8, -0.5], I), reference q_ref ~ N([0, 0], I)
        let mut cal_s = vec![0.0; n_cal * s_dim];
        let mut cal_u = Vec::with_capacity(n_cal * d);
        let mut neg_u = Vec::with_capacity(n_cal * k_neg * d);
        for i in 0..n_cal {
            cal_s[i] = 0.1 * rng.normal_f64();
            cal_u.push(0.8 + rng.normal_f64());
            cal_u.push(-0.5 + rng.normal_f64());
            for _ in 0..k_neg {
                neg_u.push(rng.normal_f64());
                neg_u.push(rng.normal_f64());
            }
        }
        let cfg = HybridRatioConfig {
            max_base_kl_nats: 2.0,
            k_neg,
            hidden_dim: 24,
            max_epochs: 20,
            batch_size: 32,
            ..HybridRatioConfig::default()
        };

        // High base KL (> 2.0 nats) MUST fail closed
        let err_kl = HybridRatioRefiner::fit_on_cal_ratio(
            &cal_s, &cal_u, &neg_u, n_cal, s_dim, d, 2.5, &cfg, &mut rng,
        )
        .unwrap_err();
        assert!(
            err_kl
                .to_string()
                .contains("NONFM_HYBRID_RATIO_HIGH_BASE_KL")
        );

        // Admissible base KL fits cleanly and shifts mean toward true target [+0.8, -0.5]
        let refiner = HybridRatioRefiner::fit_on_cal_ratio(
            &cal_s, &cal_u, &neg_u, n_cal, s_dim, d, 0.45, &cfg, &mut rng,
        )
        .unwrap();
        assert_eq!(
            refiner.capability(),
            PolicyCapabilityKind::UnnormalizedRatio
        );
        assert_eq!(
            verify_non_fm_policy(&refiner.non_fm_policy_descriptor()),
            Vec::new()
        );

        let n_ref = 256;
        let mut ref_draws = Vec::with_capacity(n_ref * d);
        for _ in 0..(n_ref * d) {
            ref_draws.push(rng.normal_f64());
        }
        let refined = refiner
            .refine_draws(&ref_draws, n_ref, &[0.0], 128, &mut rng)
            .unwrap();
        assert_eq!(refined.draws.len(), 128 * d);
        let mean0: f64 = (0..128).map(|i| refined.draws[i * d]).sum::<f64>() / 128.0;
        let mean1: f64 = (0..128).map(|i| refined.draws[i * d + 1]).sum::<f64>() / 128.0;
        assert!(
            mean0 > 0.3 && mean1 < -0.15,
            "refined mean should shift toward (+0.8, -0.5), got ({mean0}, {mean1})"
        );

        // Boundary case: base_kl == max_base_kl == 0.55 (binary float overshoot trap) stays valid
        let cfg_boundary = HybridRatioConfig {
            max_base_kl_nats: 0.55,
            max_epochs: 2,
            ..cfg
        };
        let ref_b = HybridRatioRefiner::fit_on_cal_ratio(
            &cal_s,
            &cal_u,
            &neg_u,
            n_cal,
            s_dim,
            d,
            0.55,
            &cfg_boundary,
            &mut rng,
        )
        .unwrap();
        assert_eq!(
            verify_non_fm_policy(&ref_b.non_fm_policy_descriptor()),
            Vec::new()
        );

        // Defensive TSNPE weight bounds
        assert_eq!(defensive_tsnpe_log_weight(true, 0.1).unwrap(), 0.0);
        assert!((defensive_tsnpe_log_weight(false, 0.1).unwrap() - 0.1_f64.ln()).abs() < 1e-14);
        assert!(defensive_tsnpe_log_weight(false, 0.0).is_err());
        assert!(defensive_tsnpe_log_weight(false, 1.5).is_err());
    }
}
