//! Native pure-Rust Simulation-Based & Amortized Bayesian Inference (`numenomics-sbi`).
//!
//! WASM-clean by default (zero OS threads, filesystem, sockets, GPU runtimes, or `std::time`),
//! deterministic via `numenomics_core::rng::Philox4x32` / `Substream`.
//!
//! ## Architecture
//! - [`adapter`]: [`ExternalProposalAdapter`], [`DefensiveMixtureAdapter`], strict typestate
//!   [`SbiAmortizedResult`] (`T4`/`T5`, never interchangeable with exact `T2` `InferenceResult`),
//!   and zero-magic-number break-even amortization / marginal stopping laws.
//! - [`cap`]: Regime A — **Compositional Amortised Block Proposals (`CAP`)** for evaluable-likelihood
//!   2--4D atomic factor conditionals with permutation-invariant [`DeepSetEncoder`], exact
//!   analytically normalized [`StudentTMixtureHead`] and [`RqsCouplingHead`], NLL + $\chi^2$
//!   sampler-cost training, exact Block Conditional SIR with Square-Root Allocation Law `K_i*`,
//!   unbiased block evidence $\hat{Z}_i$, and online self-distillation.
//! - [`tailflow`]: Regime B — **`TailFlow-SBI`** heavy-tailed Student-$t_\nu$ ($\nu > 4$)
//!   conditional flow matching with RK4/midpoint ODE integration, multi-fidelity coupled
//!   control-variate training + Neyman allocation, coupled prior-free likelihood-ratio head
//!   $r_\omega(y, \theta)$ (`NRE`) for zero-retrain prior shift, online OOD detection, and
//!   local active sequential refinement (`TSNPE`).
//! - [`pfn`] fits [`DeFinettiEpistemicPFN`] to whole response blocks. Context-only
//!   discovery averages linear regressions, stationary and polynomial Gaussian
//!   processes, Student-t noise scales and eligible AR(1) models by evidence.
//!   [`JointPrediction::table`] exposes dyadic tickets for sampling and scoring.
//!   [`JointPrediction::continuous_law`] supplies a joint Gaussian/Student mixture
//!   for continuous responses in analytic and learned modes. The MIR/Lean proof
//!   boundary covers discrete scalar kernels. Floating-point inference and the
//!   continuous law are outside it.
//! - [`prism`]: **Prism** amortized & simulation-based inference engine combining exact $C^2$
//!   support bijections, structure-aware observation encoders, chart-mixture neural spline
//!   flows (`CM-RQS`), local-bank shrinkage KDE, monotone EM log-score stacking, split-conformal
//!   calibration, and zero-retrain HZ-PSIS prior shift.
//! - [`calibration`]: Dataset-local [`Lc2stTest`] (`LC2ST`) with exact permutation $p$-values and
//!   finite-sample [`SplitConformalCalibrator`] with exact order-statistic coverage guarantees,
//!   proper log score, and credible-set sharpness metrics.

use thiserror::Error;

pub mod adapter;
pub mod calibration;
pub mod cap;
pub(crate) mod nn;
pub mod pfn;
pub(crate) use numenomics_kernels::pfn as pfn_kernels;
pub mod pfn_v2;
pub mod prism;
pub mod tailflow;

/// Internal CPU `f64` RQS reference primitives exported for cross-crate differential parity
/// verification (e.g. `numenomics-sbi-train-gpu`). Not part of the public stable API.
#[doc(hidden)]
pub mod rqs_ref {
    pub use crate::nn::{
        RQS_MAX_BINS, rqs_backward_1d, rqs_forward_1d, rqs_inverse_1d, rqs_params_per_dim,
    };
}

pub use adapter::{
    AmortizationDecision, DefensiveComponent, DefensiveMixtureAdapter, ExternalProposalAdapter,
    PriorDefensiveProposal, PriorMarginal, ProposalContext, ProposalScope, SbiAmortizedResult,
    SbiEvidenceTier, StudentTDefensiveProposal, should_stop_training, should_train_amortizer,
};
pub use calibration::{
    CalibrationReport, Lc2stConfig, Lc2stResult, Lc2stTest, NonconformityScore,
    SplitConformalCalibrator, SplitConformalSummary, split_conformal_quantile,
    weighted_conformal_quantile, weighted_conformal_quantile_with_test_weight,
};
pub use cap::{
    BlockCsirResult, CapBlockProposal, CapConfig, CapHeadKind, CapTrainingSummary, DeepSetEncoder,
    RqsCouplingHead, StudentTMixtureHead, block_csir_step, sqrt_alloc_integer_step,
    square_root_allocation_k,
};
pub use pfn::{
    BalancedCoupling, DeFinettiEpistemicPFN, FrozenPfn, JointPrediction, Marginal, PfnCertResult,
    PfnConfig, PfnMode, TrajectoryCalibrator, balanced_coupling_table, verify_finite_events,
};
pub use pfn_v2::{
    BaggedMartingalePosterior, BornRuleFtt, BoundedTailBijectiveFlow, FROZEN_SCHEMA_V2,
    FrozenPfnV2, HeavyTailMeasureOpEncoder, PosteriorCapability, PosteriorEstimateV2,
    PredictiveEstimateV2, PredictiveLawV2, RawPfnConfig, RawPredictivePfn, ScoreNewtonMesaFiber,
    VisiblePosteriorContext, VisiblePredictiveRequest, calibrate_split_conformal_tau,
    exact_conformal_radius, exact_conformal_radius_dyadic,
};
pub use prism::{
    ArBarLomaxConfig, ArBarLomaxHead, ChartMixtureRqs, ChartMixtureRqsConfig, ConditionedPrism,
    EscalationInputs, EscalationRouteKind, HybridRatioConfig, HybridRatioRefiner,
    HybridRefinedDraws, LocalBankKde, LocalKdeQuery, NonFmMethodKind, ObservationSchema,
    PRISM_MAX_CHARTS, ParamSupport, PolicyCapabilityKind, PolicyViolation, PriorShiftDraws, Prism,
    PrismArtifact, PrismCalibrationSummary, PrismConfig, PrismEncoder, PrismHaarRqs,
    PrismHaarRqsConfig, PrismLinearGaussian, PrismMdn, PrismMdnConfig, PrismMember,
    PrismPortfolioSummary, PsisGateVerdict, SBI_POLICY_SCHEMA_V1, SbiEscalationPolicyV1,
    SbiNonFmPolicyV1, SelfConsistencyConfig, SelfConsistencyResult, SupportTransform,
    decide_escalation_route, defensive_tsnpe_log_weight, self_consistency_loss_huber,
    verify_escalation_policy, verify_non_fm_policy,
};
pub use tailflow::{
    BaseDistribution, CoupledControlVariateEstimate, MultiFidelityConfig, NeymanAllocation,
    OodDiagnostic, OodTemperedResult, PriorShiftResult, TailFlowConfig, TailFlowSbi,
    TailFlowTrainingSummary, compute_coupled_gradient, optimal_neyman_allocation,
};

/// Errors returned by `numenomics-sbi` constructors, trainers, and samplers.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum SbiError {
    /// Invalid hyperparameter, dimension, or configuration value.
    #[error("invalid SBI configuration: {detail}")]
    InvalidConfig {
        /// Human-readable diagnostic message.
        detail: String,
    },
    /// Input slice or batch dimension did not match the model's expected dimension.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length/dimension.
        expected: usize,
        /// Actual length/dimension.
        actual: usize,
    },
    /// Insufficient training, calibration, or evaluation data.
    #[error("insufficient data: {detail}")]
    InsufficientData {
        /// Human-readable diagnostic message.
        detail: String,
    },
    /// Non-finite numerical value encountered during training, integration, or scoring.
    #[error("numerical failure: {detail}")]
    NumericalFailure {
        /// Human-readable diagnostic message.
        detail: String,
    },
    /// Underlying target oracle or simulator error.
    #[error("oracle error: {0}")]
    Oracle(#[from] numenomics_core::oracle::OracleError),
}
