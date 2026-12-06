//! Layer 3 (`numenomics-engine`): Native multi-core execution engine facade.
//!
//! Orchestrates parallel chain and replicate execution via `rayon` over
//! [`numenomics_core::plan::PreparedParallelRun`] while guaranteeing bit-identical
//! outputs across `n_threads = 1` and `n_threads = N` via index-keyed `Philox-4x32-10`
//! substreams and deterministic index-ordered assembly.
//!
//! Depends strictly downward on Layers 0–2 (`core`, `diag`, `algo`, `stan`).

use rayon::prelude::*;

pub use numenomics_algo as algo;
pub use numenomics_core as core;
pub use numenomics_diag as diag;
pub use numenomics_stan as stan;

pub use numenomics_algo::coalescence::{
    CoalescenceConfig, CoalescenceReplicateOutcome, CoupledReplicateTrace,
    assemble_coalescence_result, run_coalescence_local, run_coalescence_replicate,
    run_coalescence_traced_replicate,
};
pub use numenomics_algo::importance::{
    ImportanceConfig, ProposalDist, run_importance_defensive, run_importance_local,
};
pub use numenomics_algo::jet_sheaf::{
    AffineChartSpec, JetSheafConfig, run_jet_sheaf_fd_fallback, run_jet_sheaf_local,
};
pub use numenomics_algo::levy_curl::{
    FittedTransportPlan, LevyCurlConfig, LevyCurlEvidenceSummary, fit_levy_curl_plan,
    run_levy_curl_local, run_levy_curl_with_plan, summarize_levy_curl_evidence,
};
pub use numenomics_algo::nuts::{
    NutsChainOutput, NutsConfig, assemble_nuts_result, run_nuts_chain, run_nuts_local,
    run_nuts_local_with_config, run_nuts_plan_local,
};
pub use numenomics_algo::polished_inla::{
    PartitionMode, PolishedInlaConfig, run_polished_inla_local,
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

/// Execute multinomial NUTS chains concurrently via `rayon` over a validated
/// [`PreparedParallelRun`], assembling the final [`InferenceResult`] in deterministic
/// chain-index order.
///
/// Because each chain uses its own `Philox-4x32-10` substream keyed by `(seed, phase, chain_id, step)`
/// and `rayon::into_par_iter().collect()` preserves element order `0..n_chains`, results are
/// **bit-identical** between `run_nuts_local`, `run_nuts_parallel` with 1 thread, and
/// `run_nuts_parallel` with `N` threads.
///
/// # Errors
/// Returns [`OracleError`] if spawning any worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config)
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Execute Paper 10 Coalescence Unbiased HMC replicates concurrently via `rayon` over a
/// validated [`PreparedParallelRun`], preserving deterministic replicate-index ordering.
///
/// Produces **bit-identical** replicate estimates, meeting times, and diagnostics across
/// `run_coalescence_local` and `run_coalescence_parallel` regardless of thread count.
///
/// # Errors
/// Returns [`OracleError`] if configuration is invalid, spawning a worker evaluator fails,
/// or any replicate encounters a fatal evaluation error.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_coalescence_parallel<O, H>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &CoalescenceConfig,
    observable: H,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
    H: Fn(&[f64]) -> f64 + Sync,
{
    if config.lag == 0 || config.window_end < config.window_start {
        return Err(OracleError::DomainError {
            message: "Coalescence requires lag >= 1 and window_end >= window_start".to_owned(),
        });
    }

    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_replicates = plan.n_draws;
    let seed = plan.seed;

    let outputs: Vec<CoalescenceReplicateOutcome> = (0..n_replicates)
        .into_par_iter()
        .map(|r| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_coalescence_replicate(&mut eval, dim, r as u32, seed, config, &observable)
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    assemble_coalescence_result(&desc, run.device(), plan, config, &outputs)
}
