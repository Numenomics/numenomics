//! **Numenomics Cascade** (`numenomics-cascade`) — two-layer posterior inference engine
//! tying together `numenomics-core` (oracles, Philox RNG), `numenomics-ir` (factor-graph
//! IR + white-box `ModelGraph` passes), `numenomics-diag` (R-hat, ESS, PSIS),
//! `numenomics-algo` (pooled `BdLr`-NUTS, MAMS), and `numenomics-kernels` (verified
//! discrete primitives).
//!
//! # Architecture
//!
//! * [`cascade::engine`] (re-exported at the crate root) — the canonical two-layer **Cascade**
//!   engine: Layer-1 Adaptive-WALNUTS + black-box funnel & conditional-Gaussian transports +
//!   ELBO Scout stacked with Layer-2 always-on white-box `ModelGraph` structural passes and
//!   explicit [`OutputContract`] separation ([`run_cascade`], [`run_cascade_with_model`]).
//! * [`cascade`] — composable sampling mechanisms (`cgtt`, `discover`, `harmonic_window`,
//!   `heavy_tail_probe`, `multichart_tail`, `fast_modes`, budget/clock guards in `plan`)
//!   backing the canonical [`cascade::engine`].
//! * [`target`] — [`Target`] contract and adapters ([`FnTarget`], [`GraphTarget`],
//!   [`target::SyncOracleTarget`], [`target::SyncHvpOracleTarget`]).
//!
//! # Portability
//! With `--no-default-features` the crate uses zero OS threads, filesystem, sockets, or
//! `std::time` and builds for `wasm32`. All randomness comes from counter-based
//! `Philox-4x32-10` substreams keyed by `(seed, phase, lane, step)`, so serial and
//! parallel builds are bit-identical.

// Numerical-kernel style (workspace convention shared with `numenomics-ir`): index-heavy
// linear algebra, single-letter mathematical names, NaN-rejecting negated comparisons,
// usize <-> f64 conversions of counts, and math-heavy docs.
#![allow(
    unknown_lints,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::collapsible_if,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_is_multiple_of,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_for_each,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::single_match_else,
    clippy::unreadable_literal,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::items_after_statements,
    clippy::struct_excessive_bools,
    clippy::type_complexity,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::suboptimal_flops
)]

pub mod cascade;
pub mod error;
pub mod linalg;
pub mod num;
pub mod par;
pub mod sampling;
pub mod target;
pub mod tce;

pub use cascade::engine::{
    Adapting, AdaptingTransport, BasinExplorationSchedule, CascadeConfig, CascadeDiagnostics,
    CascadeKernel, CascadeOutput, CertifiedLogZEnclosure, CollapsedCoreSampleOutput,
    CollapsedNormalGroup, CollapsedNormalHierarchy, DEFAULT_SQUEEZE_BINS,
    ESS_ASIS_CERT_PROBE_EVALS, ESS_ASIS_MAX_LATENT_DIM, ESS_ASIS_MAX_PHI_DIM,
    ESS_ASIS_MIN_LATENT_DIM, ESS_ASIS_MIN_WARMUP_RAM_ACCEPT, ESS_ASIS_SHARPNESS_THRESHOLD,
    ESS_ASIS_SHARPNESS_THRESHOLD_X1000, ESS_MAX_SHRINK_ITERS, EssAsisConfig, EssAsisDeclineReason,
    EssAsisError, EssAsisOutput, EssAsisRunOutcome, EssAsisSpecModel, ExactIntegralEstimate,
    FisherDampingConfig, Frozen, FrozenDiffeomorphism, FrozenPullbackTarget, FrozenTransport,
    FrozenTransportCoords, GaussianLocationPrior, GaussianPriorLatentModel, GroupSuffBounds,
    LOG_Z_MCSE_RELIABILITY_THRESHOLD, LogZReliability, MAX_QUADRATIC_SHEAR_DIM, OutputContract,
    PiecewiseSqueezeEnvelope, QuadCrossTerm, QuadLinearTerm, QuadraticShearConfig,
    QuadraticShearDiagnostics, QuadraticShearTransport, RawSqueezeBin, RelativeIntegralEstimate,
    ScalePrior1D, SqueezeError, SqueezeTelemetry, StaticWhiteboxTransport, TaggedIntegralEstimate,
    TargetEssConfig, TargetEssExtensionMode, TargetEssGateInput, TargetEssReceipt,
    TargetEssReceiptTag, TargetEssTopology, TargetEssTopologyPreference, TransportPipeline,
    WarmupDisagreementConfig, WarmupSharpnessProbe, check_ess_asis_sharpness_gate_x1000,
    check_target_ess_gate, classify_target_ess_receipt_tag, compute_pilot_sized_horizon,
    ess_asis_sharpness_gate_admits, host_supports_avx2_fma, run_cascade, run_cascade_target_ess,
    run_cascade_with_model, run_ess_asis, supports_output_request,
};
pub use cascade::fast_modes::{
    InferenceMode, LaplaceConfig, LaplaceTargetOutput, OptimizeConfig, OptimizeTargetOutput,
    PathfinderModeConfig, PathfinderModeOutput, run_laplace, run_optimize, run_pathfinder,
};
pub use cascade::stereographic_mams::{
    ConvergedTailDiagnostic, StereoChart, StereoMamsWorkspace, StereographicConformalMamsHook,
    StereographicMamsChainStats, StereographicMamsConfig, StereographicMamsOutput,
    StereographicSuitability, diagnose_converged_tail_index, stereographic_suitability_from_probe,
};
pub use error::VNextError;
pub use target::{
    ExactNormalizedTarget, FnTarget, GraphTarget, MixedTarget, Target, TargetNormExt, TargetNormRef,
};
