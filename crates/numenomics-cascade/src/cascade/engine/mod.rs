//! **Cascade** — Two-Layer Posterior Inference Engine (`Layer-1 Black-Box Adaptive-WALNUTS` +
//! `Layer-2 Always-On White-Box Connector` + explicit [`OutputContract`] soundness split).
//!
//! ### Routing
//! - **Layer 2 (optional [`numenomics_ir::ModelGraph`] handle):**
//!   - **Pass 0 — Affine peeling:** peels leading invertible `u = A * z + b` maps before
//!     sampling so dense coordinate salts never obscure structural sparsity.
//!   - **Pass 1 — Structural hierarchical non-centering / funnel bijection:** compiles
//!     acyclic smooth `LocalTape` scale-location maps (single-parent hierarchies, Regularized
//!     Horseshoe, chained bivariate Cholesky LKJ) into a zero-alloc exact global diffeomorphism,
//!     with optional Stage-1 partial non-centering (`alpha_c`).
//!   - **Pass 2 — Certified conditional-Gaussian Schur & Woodbury collapse (Astra §2.1):**
//!     eliminates structurally certified log-quadratic blocks (diagonal/CPR Schur or `N < P <= 256`
//!     Woodbury regression) verified by `numenomics-kernels::v06_checkers` and metered probes,
//!     lifting core draws back via exact conditional Gaussian draws.
//!   - **Pass 3 — Normalized `F_β = LSE(β a)/β` intra-`logsumexp` scouting:** detects
//!     `log_sum_exp` / `log_mix` structures from the IR and logs scouting provenance.
//!   - Falls back 100% seamlessly to Layer-1 black-box whenever `model_graph` is `None`.
//! - **Layer 1 (Black-Box SOTA):**
//!   1. Phase-0 parallel multi-start scout + entropy-adjusted Laplace ELBO dead-trap pruning.
//!      Basins that are copies of each other under a signed permutation of the coordinates count
//!      as one; the draws are spread over the copies afterwards (`coordinate_symmetry`).
//!   2. Exact Gaussian fast path (`RowMhmc`), genuine equal-mass multimodal path
//!      (`FrozenStudentImh` / `MultiChartBridge` seeded directly with `scout.basins`), or
//!      continuous expanding-window `Adaptive-WALNUTS` with black-box `CondGaussianTransport`,
//!      `SubspaceFunnel` and `ChildFunnels`.
//! - **Explicit [`OutputContract`]:**
//!   - [`OutputContract::IndependentBatch`] (default): fresh MCMC / exact conditional draws;
//!     strictly forbids antithetic or RQMC mixing (`v06_output_contract_allows_rqmc(0) == 0`).
//!   - [`OutputContract::IntegralEstimate`]: frozen two-round digital-shift RQMC + antithetic
//!     estimation with replicate MCSE (`v06_output_contract_allows_rqmc(1) == 1`).

pub mod adaptive_walnuts;
pub mod basin_evidence;
mod basin_explorers;
pub mod bym2_transport;
pub mod child_funnels;
mod compiled_target;
pub mod cond_gaussian;
mod coordinate_symmetry;
pub mod elliptical_asis;
pub mod fisher_damping;
pub mod frozen_transport;
pub mod gp_collapse;
pub(crate) mod group_whitening;
pub mod integral_estimate;
pub mod neck_pencil;
mod pair_search;
pub mod quadratic_shear;
pub mod schur;
pub mod scout;
pub mod squeeze_rejection;
pub mod subspace_funnel;
pub mod sv_transport;
pub mod target_ess;
pub mod trace;
mod warmup_split;
pub mod whitebox;

mod config;
mod diagnostics;
mod dispatch;
mod frozen_imh;
mod integral_bridge;
mod routing;
mod run;
mod stage0;
#[cfg(test)]
mod tests;

pub use bym2_transport::{
    Bym2CalibratedParams, Bym2CalibrationOutcome, Bym2GuardedPulledTarget, MAX_PILOT_LOG_SIGMA_SD,
};
pub use elliptical_asis::{
    ESS_ASIS_CERT_PROBE_EVALS, ESS_ASIS_MAX_LATENT_DIM, ESS_ASIS_MAX_PHI_DIM,
    ESS_ASIS_MIN_LATENT_DIM, ESS_ASIS_MIN_WARMUP_RAM_ACCEPT, ESS_ASIS_POST_AUDIT_SPREAD_PER_CHAIN,
    ESS_ASIS_SHARPNESS_THRESHOLD, ESS_ASIS_SHARPNESS_THRESHOLD_X1000, ESS_MAX_SHRINK_ITERS,
    EssAsisConfig, EssAsisDeclineReason, EssAsisError, EssAsisOutput, EssAsisRunOutcome,
    EssAsisSpecModel, GaussianPriorLatentModel, WarmupSharpnessProbe,
    check_ess_asis_sharpness_gate_x1000, ess_asis_max_audit_evals_per_chain,
    ess_asis_sharpness_gate_admits, run_ess_asis, supports_output_request,
};
pub use fisher_damping::{FisherDampingConfig, WarmupDisagreementConfig};
pub use frozen_transport::{
    Adapting, AdaptingTransport, Frozen, FrozenDiffeomorphism, FrozenPullbackTarget,
    FrozenTransport, FrozenTransportCoords, TransportPipeline,
};
pub use integral_estimate::{
    ExactIntegralEstimate, FactorizedLeafLift, IntegralEstimateSummary,
    LOG_Z_MCSE_RELIABILITY_THRESHOLD, LeafBlockCandidates, LogZReliability,
    RelativeIntegralEstimate, TaggedIntegralEstimate, eval_factorized_leaf_lift,
    run_cross_fit_bridge_exact, run_cross_fit_bridge_exact_mapped, run_cross_fit_bridge_relative,
    run_cross_fit_bridge_relative_mapped,
};
pub use quadratic_shear::{
    MAX_QUADRATIC_SHEAR_DIM, QuadCrossTerm, QuadLinearTerm, QuadraticShearConfig,
    QuadraticShearDiagnostics, QuadraticShearTransport,
};
pub use schur::{SchurCollapseSpec, SchurCollapsedTarget};
pub use scout::{DEAD_TRAP_ELBO_GAP_NATS, DiscoveredBasin, ScoutConfig, ScoutReport};
pub use squeeze_rejection::{
    CertifiedLogZEnclosure, CollapsedCoreSampleOutput, CollapsedNormalGroup,
    CollapsedNormalHierarchy, DEFAULT_SQUEEZE_BINS, GaussianLocationPrior, GroupSuffBounds,
    PiecewiseSqueezeEnvelope, RawSqueezeBin, ScalePrior1D, SqueezeError, SqueezeTelemetry,
};
pub use subspace_funnel::{FunnelBlock, SubspaceFunnel};
pub use sv_transport::SvTridiagPulledTarget;
pub use target_ess::{
    SamplerGateDiffCase, TargetEssConfig, TargetEssExtensionMode, TargetEssGateInput,
    TargetEssReceipt, TargetEssReceiptTag, TargetEssTopology, TargetEssTopologyPreference,
    check_target_ess_gate, classify_target_ess_receipt_tag, compute_pilot_sized_horizon,
    host_supports_avx2_fma, run_cascade_target_ess,
};
pub use trace::{Trace, TraceSink};
pub use whitebox::StructuralPulledTarget;

pub use config::{
    BasinExplorationSchedule, CascadeConfig, CascadeKernel, MAX_DENSE_TRANSPORT_DIM,
    OutputContract, StaticWhiteboxTransport,
};
pub use diagnostics::{CascadeDiagnostics, CascadeOutput};
pub(super) use routing::{RefTarget, mode_fixed_at_origin};
#[allow(unused_imports)]
pub(crate) use routing::{
    decode_signed_perm, minimal_pure_sign_flip_support, select_symmetry_plate_blocks,
};
pub use run::{run_cascade, run_cascade_with_model};
