//! Layer 3 (`numenomics-engine`): Native multi-core execution engine facade.
//!
//! Re-exports the native Rayon-parallel and caller-thread execution entry points from
//! `numenomics-algo` and `numenomics-gpu` alongside Layer 0–2 types (`core`, `diag`,
//! `algo`, `gpu`, `stan`). All parallel entry points operate over
//! [`numenomics_core::plan::PreparedParallelRun`] and guarantee bit-identical outputs
//! across `n_threads = 1` and `n_threads = N` via index-keyed `Philox-4x32-10`
//! substreams and deterministic index-ordered assembly.
//!
//! Depends strictly downward on Layers 0–2 (`core`, `diag`, `algo`, `gpu`, `stan`).

pub mod native_cascade;
pub mod stan_lift;

pub use native_cascade::{
    BenchOutput, CascadeRegime, NativeCascadeSession, NativeFlatRunResult, NativeLaplaceResult,
    NativeOptimizeResult, NativePathfinderResult, NativeRunConfig, NativeRunResult,
    ParityProbeResult, ReducedPosteriorTarget, audit_normalization_provenance,
    load_bound_data_from_file, load_bound_data_from_value,
};
pub use numenomics_cascade::{
    InferenceMode, LaplaceConfig, LaplaceTargetOutput, OptimizeConfig, OptimizeTargetOutput,
    PathfinderModeConfig, PathfinderModeOutput, run_laplace, run_optimize, run_pathfinder,
};

pub use numenomics_algo as algo;
pub use numenomics_cascade as cascade_core;
pub use numenomics_core as core;
pub use numenomics_diag as diag;
pub use numenomics_gpu as gpu;
pub use numenomics_ir as ir;
pub use numenomics_sbi as sbi;
pub use numenomics_sbi::prism;
pub use numenomics_stan as stan;

/// **Cascade** posterior inference namespace.
///
/// The root [`cascade`] module re-exports the current default two-layer engine
/// ([`cascade::CascadeConfig`] / [`cascade::run_cascade`] /
/// [`cascade::run_cascade_with_model`]) and [`cascade::target`], while earlier
/// addressable releases live under [`cascade::v05`] and [`cascade::v02`].
pub mod cascade {
    /// Current default Cascade engine: Layer-1 Adaptive-WALNUTS + black-box funnel &
    /// conditional-Gaussian transports + ELBO Scout stacked with Layer-2 always-on white-box
    /// `ModelGraph` structural passes (Pass 0 affine peeling, Pass 1 structural non-centering
    /// & group whitening, Pass 2 certified Schur / Woodbury / GP collapse) and explicit
    /// `OutputContract` separation.
    pub use numenomics_cascade::cascade::engine::*;

    /// Target trait and adapters (`FnTarget`, `GraphTarget`, `SyncOracleTarget`,
    /// `SyncHvpOracleTarget`).
    pub use numenomics_cascade::target;

    /// Cascade v0.5: two-phase CGTT + ROW-MHMC / WALNUTS-NUTS / Multi-Chart Bridge engine.
    pub mod v05 {
        pub use numenomics_cascade::cascade::*;
    }

    /// Cascade v0.2: discrete five-route Cascade sampler (`numenomics-algo::cascade`).
    pub mod v02 {
        pub use numenomics_algo::cascade::*;
    }
}

pub use numenomics_algo::cascade::{
    CascadeConfig, CascadeOutcome, CascadeRoute, DefensiveMixture, HighDPolicy, RoutingGate,
    SmcParticle, SmcPlan, assemble_cascade_nuts_outcome, assemble_weighted_outcome,
    evaluate_routing_gate, finalize_smc_particles, init_smc_prod_particle,
    mutate_smc_prod_particle, run_cascade_bridge_local, run_cascade_local, run_cascade_parallel,
    run_cascade_smc_local, run_flattened_mams_chain, run_flattened_nuts_chain, run_smc_pilot_local,
    run_tier0_particle, run_tier1_particle, select_cascade_route, smc_prod_reweight_and_resample,
    validate_cascade_run,
};
pub use numenomics_algo::cascade_pdmp::{
    LazyCoordState, LinearRateBound, LocalFactorOracle, SparseGaussianMrfOracle,
    SparseLogisticSubsampleOracle, SparsePrecisionCholeskyOracle, StickyZigZagConfig,
    StickyZigZagResult, run_sticky_zigzag,
};
pub use numenomics_algo::cascade_sbi::{
    CascadeMdn, CascadeMdnConfig, CascadeMdnSummary, MAX_MDN_COMPONENTS,
};
pub use numenomics_algo::coalescence::{
    CoalescenceConfig, CoalescenceReplicateOutcome, CoupledReplicateTrace,
    assemble_coalescence_result, run_coalescence_local, run_coalescence_parallel,
    run_coalescence_replicate, run_coalescence_traced_replicate,
};
pub use numenomics_algo::crown_os::{CrownOsConfig, CrownOsRunOutput, run_crown_os};
pub use numenomics_algo::importance::{
    ImportanceConfig, ProposalDist, run_importance_defensive, run_importance_defensive_parallel,
    run_importance_local, run_importance_parallel,
};
pub use numenomics_algo::jet_sheaf::{
    AffineChartSpec, JetSheafConfig, run_jet_sheaf_fd_fallback, run_jet_sheaf_fd_fallback_parallel,
    run_jet_sheaf_local, run_jet_sheaf_parallel,
};
pub use numenomics_algo::mams::{
    MamsChainOutput, MamsConfig, MamsWarmupState, MamsWorkspace, assemble_mams_result,
    run_mams_chain, run_mams_chain_fixed, run_mams_chain_with_metric, run_mams_local,
    run_mams_parallel, run_mams_warmup,
};
pub use numenomics_algo::nuts::{
    LowRankDiagMetric, MetricAdaptation, NutsChainOutput, NutsConfig, assemble_nuts_result,
    run_nuts_chain, run_nuts_chain_with_pretrained_metric, run_nuts_local,
    run_nuts_local_with_config, run_nuts_parallel, run_nuts_plan_local, run_nuts_plan_parallel,
};
pub use numenomics_algo::polished_inla::{
    PartitionMode, PolishedInlaConfig, run_polished_inla_hessian,
    run_polished_inla_hessian_parallel, run_polished_inla_local, run_polished_inla_parallel,
};
pub use numenomics_algo::stein_sos::{SteinSosConfig, SteinSosRunOutput, run_stein_sos};
pub use numenomics_algo::transform::{
    AffineOperator, AffineWhitening, FlattenedEvaluator, FrozenTransform, FunnelChild,
    FunnelTransform, LocalChart, Phase1Options, QuadraticShear, build_frozen_transform,
};
pub use numenomics_core::cert::GuaranteeLevel;
pub use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, EvalOutcome, ExecutionAffinity, GradEvaluator,
    LocalOracle, OracleDescriptor, OracleError, SimulatorEvaluator, SimulatorOracle, SyncOracle,
    SyncSimulatorOracle,
};
pub use numenomics_core::plan::{
    ExecutionDevice, ExecutionPrecision, InferencePlan, NutsExecutionToken, NutsPlan,
    PlanValidationError, PreparedParallelRun, PreparedRun,
};
pub use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload, ResumablePairState,
    RunProvenance,
};
pub use numenomics_diag::ess::{EssResult, bulk_tail_ess};
pub use numenomics_diag::psis::{
    HzPsisConfig, HzPsisMode, HzPsisResult, TiedWeightsPolicy, compute_hz_psis,
    compute_hz_psis_with_config, hurwitz_zero_offset, hurwitz_zero_offset_fast, hurwitz_zeta,
    hz_psis_offset,
};
pub use numenomics_diag::rhat::{RhatResult, rank_split_rhat};
pub use numenomics_gpu::spatial_jit_km::{
    SpatialJitKmConfig, SpatialJitKmOutput, run_spatial_jit_km,
};
pub use numenomics_gpu::speculative_hmc::{
    SpeculativeHmcConfig, SpeculativeHmcOutput, run_sequential_surrogate_hmc, run_speculative_hmc,
    run_speculative_hmc_coupled,
};
pub use numenomics_stan::{
    BridgeStanConfig, BridgeStanError, BridgeStanOracle, ConstantAttestation, NonThreadedPolicy,
    StanDomainAdapter, StanDomainEvaluator, StanPoolConfig,
};
