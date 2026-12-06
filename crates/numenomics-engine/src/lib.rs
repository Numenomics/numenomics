//! Layer 3 (`numenomics-engine`): Native multi-core execution engine facade.
//!
//! Re-exports the native Rayon-parallel and caller-thread execution entry points from
//! `numenomics-algo` alongside Layer 0–2 types (`core`, `diag`, `algo`, `stan`).
//! All parallel entry points operate over [`numenomics_core::plan::PreparedParallelRun`]
//! and guarantee bit-identical outputs across `n_threads = 1` and `n_threads = N` via
//! index-keyed `Philox-4x32-10` substreams and deterministic index-ordered assembly.
//!
//! Depends strictly downward on Layers 0–2 (`core`, `diag`, `algo`, `stan`).

pub use numenomics_algo as algo;
pub use numenomics_core as core;
pub use numenomics_diag as diag;
pub use numenomics_stan as stan;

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
pub use numenomics_algo::levy_curl::{
    FittedTransportPlan, LevyCurlConfig, LevyCurlEvidenceSummary, fit_levy_curl_plan,
    fit_levy_curl_plan_parallel, run_levy_curl_local, run_levy_curl_parallel,
    run_levy_curl_with_plan, run_levy_curl_with_plan_parallel, summarize_levy_curl_evidence,
};
pub use numenomics_algo::nuts::{
    NutsChainOutput, NutsConfig, assemble_nuts_result, run_nuts_chain, run_nuts_local,
    run_nuts_local_with_config, run_nuts_parallel, run_nuts_plan_local, run_nuts_plan_parallel,
};
pub use numenomics_algo::polished_inla::{
    PartitionMode, PolishedInlaConfig, run_polished_inla_hessian,
    run_polished_inla_hessian_parallel, run_polished_inla_local, run_polished_inla_parallel,
};
pub use numenomics_core::cert::GuaranteeLevel;
pub use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, EvalOutcome, ExecutionAffinity, GradEvaluator,
    LocalOracle, OracleDescriptor, OracleError, SyncOracle,
};
pub use numenomics_core::plan::{
    ExecutionDevice, ExecutionPrecision, InferencePlan, NutsExecutionToken, NutsPlan,
    PlanValidationError, PreparedParallelRun, PreparedRun,
};
pub use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResumablePairState, ResultPayload,
    RunProvenance,
};
pub use numenomics_stan::{
    BridgeStanConfig, BridgeStanError, BridgeStanOracle, ConstantAttestation, NonThreadedPolicy,
    StanPoolConfig,
};
