//! Unified Cascade, NUTS, and fast-mode (`optimize`/MAP, `laplace`, `pathfinder`)
//! inference bridge for PPL posteriors.
//!
//! - [`sample_posterior`] runs the full two-layer **Cascade** engine by default
//!   (`numenomics_cascade::run_cascade` / `run_cascade_with_model` with adaptive WALNUTS,
//!   multi-mode scout/transport, and Pass 3/4/5 analytical collapse + conditional
//!   reconstruction + `emit` evaluation).
//! - [`sample_posterior_with_mode`] and [`sample_reduced_posterior`] expose one unified
//!   [`InferenceMode`] selector (`cascade` [default], `nuts`, `pathfinder`, `laplace`,
//!   `optimize`).
//! - [`optimize_posterior`], [`laplace_posterior`], and [`pathfinder_posterior`] provide
//!   ergonomic fast-mode entry points sharing the exact same Pass 3/4/5 `ReducedPosterior`,
//!   conditional reconstruction, and `emit` evaluation pipeline.

use crate::emit::attach_emits;
use crate::fit::{NumFit, mean_and_sd};
use core::fmt;
use numenomics_algo::nuts::{NutsConfig, run_nuts_parallel};
use numenomics_cascade::{
    CascadeConfig, InferenceMode, LaplaceConfig, OptimizeConfig, PathfinderModeConfig, Target,
    TargetEssConfig, TargetEssReceipt, TargetEssTopology, check_target_ess_gate,
    classify_target_ess_receipt_tag, compute_pilot_sized_horizon, run_cascade,
    run_cascade_with_model, run_laplace, run_optimize, run_pathfinder,
};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, NormalizationProvenance,
    OracleDescriptor, OracleError, OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;
use numenomics_model::{Draw, Evaluator, Model, Outcome, Posterior};
use numenomics_passes::{
    BoundData, ReducedPosterior, ReducedScratch, audit_normalization_provenance,
    audit_normalization_provenance_with_data, pass5_auxiliary_names, reconstruction_seed,
};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

thread_local! {
    static LOWER_REDUCED_SCRATCH: RefCell<Option<ReducedScratch>> = const { RefCell::new(None) };
}

/// Version of the draws produced by [`sample_posterior`], keyed into persistent caches.
///
/// Bump it whenever a change to the sampler, its adaptation, or the reconstruction alters the draws
/// for a fixed posterior, configuration, and seed.
pub const SAMPLER_ABI_VERSION: u32 = 3;

/// Version of the random streams behind sampling and simulation, keyed into persistent caches.
///
/// Bump it whenever a seed maps to other `Philox-4x32-10` numbers, or a stream is assigned
/// or consumed differently.
pub const RNG_ABI_VERSION: u32 = 2;

/// Configuration for [`sample_posterior`].
#[derive(Debug, Clone)]
pub struct SampleConfig {
    /// Number of independent Markov chains.
    pub n_chains: usize,
    /// Target warmup / adaptation iterations per chain.
    ///
    /// For `nuts`, every chain executes exactly `n_warmup` warmup transitions.
    /// For `cascade`, `n_warmup` (when `> 0`) is forwarded as the per-chain adaptation
    /// target (`>= 200` transitions for `AdaptiveWalnuts`); Cascade may exit early on
    /// verified smooth targets, extend via capped disagreement windows, or execute `0`
    /// warmup chain steps on direct non-MCMC / frozen-IMH / constant-Hessian routes.
    /// Persisted [`NumFit::warmup`] records the actual warmup transitions per chain executed.
    pub n_warmup: usize,
    /// Number of post-warmup production draws per chain.
    pub n_draws: usize,
    /// Root seed for deterministic `Philox-4x32-10` sampling and reconstruction.
    pub seed: u64,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 200,
            n_draws: 200,
            seed: 42,
        }
    }
}

/// Extended sampling options supporting optional `target_ess` zero-bias adaptive-horizon
/// and auto-topology execution (`#392` Part 2), while keeping [`SampleConfig`] 100%
/// backwards-compatible.
#[derive(Debug, Clone)]
pub struct SampleOptions {
    /// Number of independent Markov chains (hint for `SingleChainPerCore`; superchain count
    /// derives from `ceil(n_chains / 4).max(2)` under `LockstepW4Mams` when `n_superchains` is `None`).
    pub n_chains: usize,
    /// Target warmup / adaptation iterations per chain.
    pub n_warmup: usize,
    /// Number of post-warmup production draws per chain (ignored when `target_ess` is set).
    pub n_draws: usize,
    /// Root seed for deterministic `Philox-4x32-10` sampling and reconstruction.
    pub seed: u64,
    /// Inference engine / mode (`InferenceMode::Cascade` by default).
    pub mode: InferenceMode,
    /// Optional target effective sample size (`>= 100`, e.g., `Some(400)`).
    pub target_ess: Option<u64>,
    /// Optional full [`TargetEssConfig`] overriding extension mode, topology preference, bounds, etc.
    pub target_ess_config: Option<TargetEssConfig>,
}

impl Default for SampleOptions {
    fn default() -> Self {
        let base = SampleConfig::default();
        Self {
            n_chains: base.n_chains,
            n_warmup: base.n_warmup,
            n_draws: base.n_draws,
            seed: base.seed,
            mode: InferenceMode::Cascade,
            target_ess: None,
            target_ess_config: None,
        }
    }
}

impl From<SampleConfig> for SampleOptions {
    fn from(cfg: SampleConfig) -> Self {
        Self {
            n_chains: cfg.n_chains,
            n_warmup: cfg.n_warmup,
            n_draws: cfg.n_draws,
            seed: cfg.seed,
            ..Self::default()
        }
    }
}

impl SampleOptions {
    /// Construct default [`SampleOptions`] configured for `target_ess`.
    #[must_use]
    pub fn with_target_ess(target_ess: u64) -> Self {
        Self {
            target_ess: Some(target_ess),
            ..Self::default()
        }
    }

    /// Resolve the effective [`TargetEssConfig`] if either `target_ess` or `target_ess_config`
    /// is specified.
    #[must_use]
    pub fn effective_target_ess_config(&self) -> Option<TargetEssConfig> {
        match (&self.target_ess_config, self.target_ess) {
            (Some(cfg), Some(ess)) => {
                let mut merged = cfg.clone();
                merged.target_ess = ess;
                Some(merged)
            }
            (Some(cfg), None) => Some(cfg.clone()),
            (None, Some(ess)) => Some(TargetEssConfig::with_target_ess(ess)),
            (None, None) => None,
        }
    }

    /// Project the base fixed-horizon [`SampleConfig`].
    #[must_use]
    pub const fn to_sample_config(&self) -> SampleConfig {
        SampleConfig {
            n_chains: self.n_chains,
            n_warmup: self.n_warmup,
            n_draws: self.n_draws,
            seed: self.seed,
        }
    }
}

/// Convergence and summary statistics for a single scalar parameter.
#[derive(Debug, Clone)]
pub struct ParamSummary {
    /// Parameter name (constrained original model name where available).
    pub name: String,
    /// Posterior sample mean across all post-warmup draws.
    pub mean: f64,
    /// Sample standard deviation across all post-warmup draws.
    pub sd: f64,
    /// Rank-normalized split-`Rhat` across chains (`numenomics-diag`), or `None` where it
    /// is undefined, e.g. for a quantity that is constant across all draws.
    pub rhat: Option<f64>,
    /// Rank-normalized bulk effective sample size, or `None` where it is undefined.
    pub ess_bulk: Option<f64>,
}

/// Complete output of [`sample_posterior`].
#[derive(Debug, Clone)]
pub struct SampleOutput {
    /// Dimension of the reduced unconstrained sampling space.
    pub reduced_dim: usize,
    /// Dimension of the original full constrained model space.
    pub full_dim: usize,
    /// Total number of post-warmup draws (`n_chains * n_draws`).
    pub total_draws: usize,
    /// Total divergent transitions across all chains.
    pub divergences: usize,
    /// Time spent validating and preparing the oracle/plan (microseconds).
    pub compile_us: u128,
    /// Wall-clock inference time (milliseconds).
    pub sample_ms: u128,
    /// One summary per scalar in [`Self::reconstructed_draws`] (never truncated), computed
    /// on the constrained draws and named `name` or `name[k]`. Order: sampled scalars,
    /// sampled vectors, reconstructed quantities, then Pass 5 non-centering auxiliaries.
    pub summaries: Vec<ParamSummary>,
    /// Reconstructed constrained draws in original model space (`len() == total_draws`).
    pub reconstructed_draws: Vec<Draw>,
    /// Structural Pass 5 non-centering auxiliary variable names recorded by the posterior.
    pub auxiliary_names: BTreeSet<String>,
}

/// Engine and fast-mode metadata returned alongside [`SampleOutput`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineMeta {
    /// Canonical inference engine/mode name (`"cascade"`, `"nuts"`, `"pathfinder"`, `"laplace"`, `"optimize"`).
    pub engine: String,
    /// Internal kernel / route name (e.g. `"AdaptiveWalnuts"`, `"RowMhmc"`, `"Nuts"`, `"Laplace"`, `"MultiPathPathfinder"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    /// Total target evaluations used (when reported by the engine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_evals: Option<u64>,
    /// Actual warmup / adaptation transitions executed per chain (honestly reflecting
    /// Cascade's adaptive warmup or `0` on direct / non-MCMC fast modes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_draws: Option<usize>,
    /// Target evaluations spent in warmup / pilot adaptation (when reported by Cascade).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_evals: Option<u64>,
    /// Warmup-only sharpness probe `mean_f_lik_evals` recorded by Cascade `EssAsis`
    /// (populated when `EssAsis` probed the model, whether frozen or declined by `> 7.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_f_lik_evals: Option<f64>,
    /// PSIS Pareto `k_hat` diagnostic (populated for `pathfinder`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_k: Option<f64>,
    /// Best path ELBO (populated for `pathfinder`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elbo: Option<f64>,
    /// Log-determinant `ln det(Σ)` of the Laplace covariance (populated for `laplace`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_det_cov: Option<f64>,
    /// Laplace marginal log-evidence estimate `log Z_Laplace` (populated for `laplace` **only**
    /// when normalization provenance is `Exact`, optimization converged, and `-H(q*)` is
    /// unregularized strictly SPD).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_log_z: Option<f64>,
    /// Log-density at the MAP mode (populated for `laplace` / `optimize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_density_mode: Option<f64>,
    /// Euclidean gradient norm at the MAP mode (populated for `laplace` / `optimize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grad_norm: Option<f64>,
    /// Whether MAP optimization converged (populated for `laplace` / `optimize`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    /// Hessian method (`"exact_hvp"`, `"central_fd"`, or `"exact_0d"` for `laplace`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_method: Option<String>,
    /// Whether the Laplace Hessian needed spectral SPD regularization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_regularized: Option<bool>,
    /// Soundness & convergence receipt when `target_ess` adaptive-horizon sampling ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ess_receipt: Option<TargetEssReceipt>,
    /// Wall-clock inference time in milliseconds.
    pub wall_ms: u64,
}

impl EngineMeta {
    /// Return the effective [`SampleConfig`] matching the actual chains and draws returned
    /// (updating `n_chains` and `n_draws` when `target_ess` adaptive-horizon sampling ran or
    /// `engine == "optimize"`).
    #[must_use]
    pub fn effective_sample_config(&self, requested: &SampleConfig) -> SampleConfig {
        if self.engine == "optimize" {
            return SampleConfig {
                n_chains: 1,
                n_warmup: 0,
                n_draws: 1,
                seed: requested.seed,
            };
        }
        if let Some(receipt) = self.target_ess_receipt.as_ref() {
            return SampleConfig {
                n_chains: receipt.n_chains,
                n_warmup: self.warmup_draws.unwrap_or(requested.n_warmup),
                n_draws: usize::try_from(receipt.committed_horizon).unwrap_or(usize::MAX),
                seed: requested.seed,
            };
        }
        requested.clone()
    }
}

/// Options for [`optimize_posterior`] (L-BFGS MAP / penalized-MLE point estimate).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PplOptimizeOptions {
    /// Include Pass 6 support bijector log-Jacobian (`true` = unconstrained MAP posterior mode;
    /// `false` = constrained-space penalized MLE). Defaults to `true`.
    pub jacobian: bool,
    /// Maximum L-BFGS iterations (default `500`).
    pub max_iters: usize,
    /// Gradient norm convergence tolerance (default `1e-8`).
    pub grad_tol: f64,
    /// Deterministic Philox root seed (default `42`).
    pub seed: u64,
}

impl Default for PplOptimizeOptions {
    fn default() -> Self {
        Self {
            jacobian: true,
            max_iters: 500,
            grad_tol: 1e-8,
            seed: 42,
        }
    }
}

/// Options for [`laplace_posterior`] (MAP + exact HVP/FD Hessian Gaussian approximation).
///
/// Laplace approximation is performed unconditionally on the unconstrained posterior density
/// including the Pass 6 support bijector log-Jacobian (`jacobian = true`) so that draws
/// transformed back to constrained space and `laplace_log_z` correspond to the true posterior
/// measure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PplLaplaceOptions {
    /// Number of Gaussian draws drawn from the Laplace approximation (default `1000`).
    pub n_draws: usize,
    /// Deterministic Philox root seed (default `42`).
    pub seed: u64,
    /// Maximum L-BFGS iterations for mode finding (default `500`).
    pub max_iters: usize,
    /// Gradient norm convergence tolerance for mode finding (default `1e-8`).
    pub grad_tol: f64,
}

impl Default for PplLaplaceOptions {
    fn default() -> Self {
        Self {
            n_draws: 1000,
            seed: 42,
            max_iters: 500,
            grad_tol: 1e-8,
        }
    }
}

/// Options for [`pathfinder_posterior`] (multi-path Pathfinder + PSIS resampling).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PplPathfinderOptions {
    /// Number of independent Pathfinder optimization paths (default `4`).
    pub n_paths: usize,
    /// Number of PSIS-resampled posterior draws returned (default `1000`).
    pub n_draws: usize,
    /// Candidate importance draws per path (`0` = automatic).
    pub draws_per_path: usize,
    /// Maximum target evaluations per path (`0` = automatic).
    pub max_evals_per_path: usize,
    /// Deterministic Philox root seed (default `42`).
    pub seed: u64,
}

impl Default for PplPathfinderOptions {
    fn default() -> Self {
        Self {
            n_paths: 4,
            n_draws: 1000,
            draws_per_path: 0,
            max_evals_per_path: 0,
            seed: 42,
        }
    }
}

/// Structured output of [`optimize_posterior`] (MAP / penalized MLE).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeResult {
    /// Model name.
    pub model_name: String,
    /// Full SHA-256 hex digest of the compiled `Model` IR.
    pub model_hash: String,
    /// Inference mode identifier (`"optimize"`).
    pub engine: String,
    /// Whether the Pass 6 support bijector Jacobian was included (`true` = MAP, `false` = penalized MLE).
    pub jacobian: bool,
    /// Original full constrained dimension.
    pub orig_dim: usize,
    /// Surviving reduced unconstrained dimension.
    pub reduced_dim: usize,
    /// Number of rewrite certificates verified via `numenomics-cert`.
    pub certificates_verified: usize,
    /// Objective log-density at the mode.
    pub log_density: f64,
    /// Euclidean gradient norm `||∇ log p(q*)||_2` at the mode.
    pub grad_norm: f64,
    /// `true` iff `grad_norm <= grad_tol` and finite.
    pub converged: bool,
    /// Optimizer iterations taken.
    pub iterations: usize,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Wall-clock optimization + reconstruction time in milliseconds.
    pub wall_ms: u64,
    /// Ordered scalar parameter and emit names matching [`Self::values`].
    pub param_names: Vec<String>,
    /// Constrained mode values in [`Self::param_names`] order.
    pub values: Vec<f64>,
    /// Constrained parameter values keyed by variable name (including Pass 3/4/5 reconstructions).
    pub params: BTreeMap<String, Vec<f64>>,
    /// Evaluated `emit` generated quantities at the mode.
    pub emits: BTreeMap<String, Vec<f64>>,
    /// Optimal unconstrained coordinates `q*` in reduced space.
    pub unconstrained_mode: Vec<f64>,
    /// Non-fatal warnings for any `emit` that could not be evaluated at the mode.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub emit_warnings: Vec<String>,
}

// ============================================================================
// Oracle & Cascade Target Adapters
// ============================================================================

/// Adapter exposing any [`Posterior`] as a thread-safe [`SyncOracle`].
pub struct PosteriorOracle<'a> {
    posterior: &'a dyn Posterior,
    descriptor: OracleDescriptor,
}

impl fmt::Debug for PosteriorOracle<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PosteriorOracle")
            .field("descriptor", &self.descriptor)
            .finish_non_exhaustive()
    }
}

impl<'a> PosteriorOracle<'a> {
    /// Wraps a [`Posterior`] with a self-describing [`OracleDescriptor`].
    #[must_use]
    pub fn new(posterior: &'a dyn Posterior, model_name: &str) -> Self {
        let layout = posterior.layout();
        let mut param_names = Vec::with_capacity(layout.total_dim);
        for vl in &layout.vars {
            if vl.len == 1 {
                param_names.push(vl.name.clone());
            } else {
                for k in 0..vl.len {
                    param_names.push(format!("{}[{k}]", vl.name));
                }
            }
        }
        let descriptor = OracleDescriptor {
            name: model_name.to_owned(),
            dim: layout.total_dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names,
        };
        Self {
            posterior,
            descriptor,
        }
    }
}

/// Worker-local [`GradEvaluator`] delegating to a boxed [`Evaluator`].
pub struct PosteriorEvalAdapter {
    inner: Box<dyn Evaluator>,
    dim: usize,
    grad_scratch: Vec<f64>,
    eval_count: u64,
}

impl PosteriorEvalAdapter {
    /// Total number of `log_density` / `log_density_grad` evaluations performed by this adapter.
    #[must_use]
    pub const fn eval_count(&self) -> u64 {
        self.eval_count
    }
}

impl fmt::Debug for PosteriorEvalAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PosteriorEvalAdapter")
            .field("dim", &self.dim)
            .field("eval_count", &self.eval_count)
            .finish_non_exhaustive()
    }
}

impl DensityEvaluator for PosteriorEvalAdapter {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if theta.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta.len(),
            });
        }
        self.eval_count = self.eval_count.saturating_add(1);
        map_outcome(self.inner.value_grad(theta, &mut self.grad_scratch))
    }
}

impl GradEvaluator for PosteriorEvalAdapter {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if theta.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta.len(),
            });
        }
        if grad_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: grad_out.len(),
            });
        }
        self.eval_count = self.eval_count.saturating_add(1);
        map_outcome(self.inner.value_grad(theta, grad_out))
    }
}

impl LocalOracle for PosteriorOracle<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        self.descriptor.clone()
    }
}

impl DensityOracle for PosteriorOracle<'_> {
    type Evaluator<'e>
        = PosteriorEvalAdapter
    where
        Self: 'e;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        let inner = self.posterior.evaluator();
        let dim = inner.dim();
        Ok(PosteriorEvalAdapter {
            inner,
            dim,
            grad_scratch: vec![0.0_f64; dim],
            eval_count: 0,
        })
    }
}

impl SyncOracle for PosteriorOracle<'_> {
    type WorkerEvaluator = PosteriorEvalAdapter;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        let inner = self.posterior.evaluator();
        let dim = inner.dim();
        Ok(PosteriorEvalAdapter {
            inner,
            dim,
            grad_scratch: vec![0.0_f64; dim],
            eval_count: 0,
        })
    }
}

fn map_outcome(outcome: Outcome) -> Result<EvalOutcome<f64>, OracleError> {
    match outcome {
        Outcome::Finite(v) => Ok(EvalOutcome::Finite(v)),
        Outcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
        Outcome::Fault {
            site,
            kind,
            message,
        } => Err(OracleError::DomainError {
            message: format!("{kind} at {site:?}: {message}"),
        }),
    }
}

/// Thread-safe Cascade [`Target`] adapter around any [`Posterior`].
struct PosteriorCascadeTarget<'a> {
    posterior: &'a dyn Posterior,
    dim: usize,
    param_names: Vec<String>,
}

impl<'a> PosteriorCascadeTarget<'a> {
    fn new(posterior: &'a dyn Posterior) -> Self {
        let layout = posterior.layout();
        let mut param_names = Vec::with_capacity(layout.total_dim);
        for vl in &layout.vars {
            if vl.len == 1 {
                param_names.push(vl.name.clone());
            } else {
                for k in 0..vl.len {
                    param_names.push(format!("{}[{k}]", vl.name));
                }
            }
        }
        Self {
            posterior,
            dim: layout.total_dim,
            param_names,
        }
    }
}

impl Target for PosteriorCascadeTarget<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut eval = self.posterior.evaluator();
        let mut g = vec![0.0_f64; self.dim];
        match eval.value_grad(x, &mut g) {
            Outcome::Finite(v) if v.is_finite() => v,
            _ => f64::NEG_INFINITY,
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut eval = self.posterior.evaluator();
        match eval.value_grad(x, grad) {
            Outcome::Finite(v) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
            _ => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.param_names.clone()
    }
}

/// Zero-allocation thread-safe Cascade [`Target`] adapter around [`ReducedPosterior`],
/// supporting exact AD HVPs, audited normalization provenance, and optional Pass 6 Jacobian
/// exclusion (`jacobian = false`, strictly for penalized-MLE optimization).
struct ReducedCascadeTarget<'a> {
    posterior: &'a ReducedPosterior,
    include_jacobian: bool,
    provenance: NormalizationProvenance,
    param_names: Vec<String>,
}

impl<'a> ReducedCascadeTarget<'a> {
    fn new(
        posterior: &'a ReducedPosterior,
        include_jacobian: bool,
        data: Option<&BoundData>,
    ) -> Self {
        let provenance = if include_jacobian {
            if let Some(bound) = data {
                audit_normalization_provenance_with_data(&posterior.plan().model, bound, false)
            } else {
                audit_normalization_provenance(&posterior.plan().model, false)
            }
        } else {
            NormalizationProvenance::Unknown
        };
        let layout = posterior.layout();
        let mut param_names = Vec::with_capacity(layout.total_dim);
        for vl in &layout.vars {
            if vl.len == 1 {
                param_names.push(vl.name.clone());
            } else {
                for k in 0..vl.len {
                    param_names.push(format!("{}[{k}]", vl.name));
                }
            }
        }
        Self {
            posterior,
            include_jacobian,
            provenance,
            param_names,
        }
    }

    fn with_scratch<R>(f: impl FnOnce(&mut ReducedScratch) -> R) -> R {
        LOWER_REDUCED_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let scratch = guard.get_or_insert_with(ReducedScratch::default);
                f(scratch)
            } else {
                let mut fallback = ReducedScratch::default();
                f(&mut fallback)
            }
        })
    }
}

impl Target for ReducedCascadeTarget<'_> {
    fn dim(&self) -> usize {
        self.posterior.layout().total_dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if self.include_jacobian {
            let outcome = Self::with_scratch(|scratch| self.posterior.eval_value(x, scratch));
            match outcome {
                Outcome::Finite(v) if v.is_finite() => v,
                _ => f64::NEG_INFINITY,
            }
        } else {
            let mut g = vec![0.0_f64; self.dim()];
            self.log_density_grad(x, &mut g)
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let outcome = Self::with_scratch(|scratch| {
            self.posterior
                .eval_value_grad_with_jacobian(x, grad, scratch, self.include_jacobian)
        });
        match outcome {
            Outcome::Finite(v) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
            _ => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
        }
    }

    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        if !self.include_jacobian {
            return None;
        }
        let outcome =
            Self::with_scratch(|scratch| self.posterior.eval_hvp(x, v, hvp_out, scratch))?;
        match outcome {
            Outcome::Finite(lp) if lp.is_finite() && hvp_out.iter().all(|h| h.is_finite()) => {
                Some(lp)
            }
            Outcome::OutsideSupport | Outcome::Finite(_) | Outcome::Fault { .. } => {
                hvp_out.fill(0.0);
                Some(f64::NEG_INFINITY)
            }
        }
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.provenance.clone()
    }

    fn param_names(&self) -> Vec<String> {
        self.param_names.clone()
    }
}

// ============================================================================
// Unified Sampling & Fast-Mode Entry Points
// ============================================================================

/// Samples `posterior` via the default two-layer **Cascade** engine, reconstructs every draw
/// back to the original constrained model space via [`Posterior::reconstruct`], and computes
/// rank-split `R-hat` & bulk ESS diagnostics via `numenomics-diag`.
///
/// # Errors
/// Returns an error string if configuration is invalid, Cascade abstains, or draw
/// reconstruction fails.
pub fn sample_posterior(
    posterior: &dyn Posterior,
    config: &SampleConfig,
    model_name: &str,
) -> Result<SampleOutput, String> {
    sample_posterior_with_mode(posterior, config, model_name, InferenceMode::Cascade)
        .map(|(out, _)| out)
}

/// Samples or approximates `posterior` under the requested [`InferenceMode`] (`cascade` [default],
/// `nuts`, `pathfinder`, `laplace`, or `optimize`), returning both [`SampleOutput`] and
/// [`EngineMeta`].
///
/// # Errors
/// Returns an error string if configuration is invalid, inference fails, or draw reconstruction
/// fails.
pub fn sample_posterior_with_mode(
    posterior: &dyn Posterior,
    config: &SampleConfig,
    model_name: &str,
    mode: InferenceMode,
) -> Result<(SampleOutput, EngineMeta), String> {
    let target = PosteriorCascadeTarget::new(posterior);
    run_mode_on_target(posterior, &target, None, config, None, model_name, mode)
}

/// Samples or approximates `posterior` using [`SampleOptions`] (including optional `target_ess`
/// adaptive-horizon & auto-topology configuration).
///
/// # Errors
/// Returns an error string if configuration is invalid, inference fails, or draw reconstruction
/// fails.
pub fn sample_posterior_with_options(
    posterior: &dyn Posterior,
    options: &SampleOptions,
    model_name: &str,
) -> Result<(SampleOutput, EngineMeta), String> {
    let target = PosteriorCascadeTarget::new(posterior);
    let base_cfg = options.to_sample_config();
    let te_cfg = options.effective_target_ess_config();
    run_mode_on_target(
        posterior,
        &target,
        None,
        &base_cfg,
        te_cfg.as_ref(),
        model_name,
        options.mode,
    )
}

/// Samples or approximates a [`ReducedPosterior`] under the requested [`InferenceMode`],
/// unlocking zero-allocation density evaluation, exact AD HVPs, and Layer-2 `ModelGraph`
/// white-box structural passes when `data` is supplied.
///
/// # Errors
/// Returns an error string if configuration is invalid, inference fails, or draw reconstruction
/// fails.
pub fn sample_reduced_posterior(
    posterior: &ReducedPosterior,
    data: Option<&BoundData>,
    config: &SampleConfig,
    model_name: &str,
    mode: InferenceMode,
) -> Result<(SampleOutput, EngineMeta), String> {
    let target = ReducedCascadeTarget::new(posterior, true, data);
    let model_graph = data
        .and_then(|d| posterior.build_model_graph(d, "num"))
        .filter(|mg| mg.dim == posterior.layout().total_dim);
    run_mode_on_target(
        posterior,
        &target,
        model_graph.as_ref(),
        config,
        None,
        model_name,
        mode,
    )
}

/// Samples or approximates a [`ReducedPosterior`] using [`SampleOptions`] (including optional
/// `target_ess` zero-bias adaptive-horizon & auto-topology execution).
///
/// # Errors
/// Returns an error string if configuration is invalid, inference fails, or draw reconstruction
/// fails.
pub fn sample_reduced_posterior_with_options(
    posterior: &ReducedPosterior,
    data: Option<&BoundData>,
    options: &SampleOptions,
    model_name: &str,
) -> Result<(SampleOutput, EngineMeta), String> {
    let target = ReducedCascadeTarget::new(posterior, true, data);
    let model_graph = data
        .and_then(|d| posterior.build_model_graph(d, "num"))
        .filter(|mg| mg.dim == posterior.layout().total_dim);
    let base_cfg = options.to_sample_config();
    let te_cfg = options.effective_target_ess_config();
    run_mode_on_target(
        posterior,
        &target,
        model_graph.as_ref(),
        &base_cfg,
        te_cfg.as_ref(),
        model_name,
        options.mode,
    )
}

#[allow(clippy::too_many_lines)]
fn run_mode_on_target<T: Target + Sync>(
    posterior: &dyn Posterior,
    target: &T,
    model_graph: Option<&numenomics_passes::ModelGraph>,
    config: &SampleConfig,
    target_ess_cfg: Option<&TargetEssConfig>,
    model_name: &str,
    mode: InferenceMode,
) -> Result<(SampleOutput, EngineMeta), String> {
    if config.n_chains == 0 || (target_ess_cfg.is_none() && config.n_draws == 0) {
        return Err("SampleConfig requires n_chains >= 1 and n_draws >= 1".to_owned());
    }
    if let Some(te) = target_ess_cfg {
        te.validate()?;
        if mode != InferenceMode::Cascade {
            return Err(format!(
                "`target_ess` is only supported with `cascade` mode (got `{}`)",
                mode.as_str()
            ));
        }
    }
    let reduced_dim = posterior.layout().total_dim;
    if reduced_dim == 0 {
        return run_exact_zero_dim(posterior, target, config, target_ess_cfg, mode);
    }

    match mode {
        InferenceMode::Cascade => {
            let t_compile = Instant::now();
            let cascade_draws = config.n_draws.max(2);
            let cascade_cfg = CascadeConfig {
                n_chains: config.n_chains,
                draws_per_chain: cascade_draws,
                warmup_steps: (config.n_warmup > 0).then_some(config.n_warmup),
                seed: config.seed,
                parallel_chains: cfg!(feature = "parallel") && config.n_chains > 1,
                require_certified_lift: model_graph.is_some(),
                target_ess: target_ess_cfg.cloned(),
                ..CascadeConfig::default()
            };
            let compile_us = t_compile.elapsed().as_micros();

            let t_sample = Instant::now();
            let out = if let Some(mg) = model_graph {
                run_cascade_with_model(target, Some(mg), &cascade_cfg)
            } else {
                run_cascade(target, &cascade_cfg)
            };
            let sample_ms = t_sample.elapsed().as_millis();

            let (actual_n_chains, actual_n_draws) = if target_ess_cfg.is_some() {
                (out.chains.len(), out.chains.first().map_or(0, Vec::len))
            } else {
                (config.n_chains, config.n_draws)
            };

            if out.abstained
                || actual_n_chains == 0
                || actual_n_draws == 0
                || out.chains.len() != actual_n_chains
                || out.chains.iter().any(|ch| ch.len() < actual_n_draws)
            {
                let reason = out
                    .abstain_reason
                    .as_deref()
                    .unwrap_or("insufficient draws returned");
                return Err(format!("Cascade abstained: {reason}"));
            }

            let divergences = usize::try_from(out.diagnostics.n_divergent).unwrap_or(usize::MAX);
            let reconstructed_draws = reconstruct_chain_draws(
                posterior,
                &out.chains,
                actual_n_chains,
                actual_n_draws,
                config.seed,
            )?;
            let output = assemble_sample_output(
                posterior,
                reconstructed_draws,
                actual_n_chains,
                actual_n_draws,
                divergences,
                compile_us,
                sample_ms,
            )?;
            let route = out
                .diagnostics
                .kernel
                .map_or_else(|| "Cascade".to_owned(), |k| format!("{k:?}"));
            let meta = EngineMeta {
                engine: "cascade".to_owned(),
                route: Some(route),
                n_evals: Some(out.diagnostics.total_evals),
                warmup_draws: Some(out.diagnostics.warmup_draws_per_chain),
                warmup_evals: Some(out.diagnostics.warmup_evals),
                mean_f_lik_evals: out.diagnostics.ess_asis_warmup_mean_f_lik_evals,
                pareto_k: None,
                elbo: None,
                log_det_cov: None,
                laplace_log_z: None,
                log_density_mode: None,
                grad_norm: None,
                converged: None,
                hessian_method: None,
                hessian_regularized: None,
                target_ess_receipt: out.diagnostics.target_ess_receipt,
                wall_ms: u64::try_from(sample_ms).unwrap_or(u64::MAX),
            };
            Ok((output, meta))
        }
        InferenceMode::Nuts => run_nuts_mode(posterior, config, model_name),
        InferenceMode::Laplace => {
            let total_draws = config.n_chains * config.n_draws;
            let t0 = Instant::now();
            let lap_cfg = LaplaceConfig {
                n_draws: total_draws,
                seed: config.seed,
                optimize: OptimizeConfig {
                    seed: config.seed,
                    ..OptimizeConfig::default()
                },
            };
            let lap = run_laplace(target, &lap_cfg).map_err(|e| e.to_string())?;
            let wall_ms_u128 = t0.elapsed().as_millis();
            let reconstructed_draws = reconstruct_flat_draws(
                posterior,
                &lap.draws,
                config.n_chains,
                config.n_draws,
                config.seed,
            )?;
            let output = assemble_sample_output(
                posterior,
                reconstructed_draws,
                config.n_chains,
                config.n_draws,
                0,
                0,
                wall_ms_u128,
            )?;
            let meta = EngineMeta {
                engine: "laplace".to_owned(),
                route: Some("Laplace".to_owned()),
                n_evals: Some(u64::try_from(lap.n_evals).unwrap_or(u64::MAX)),
                warmup_draws: Some(0),
                warmup_evals: None,
                mean_f_lik_evals: None,
                pareto_k: None,
                elbo: None,
                log_det_cov: Some(lap.log_det_cov),
                laplace_log_z: lap.laplace_log_z,
                log_density_mode: Some(lap.log_density_mode),
                grad_norm: Some(lap.grad_norm),
                converged: Some(lap.converged),
                hessian_method: Some(lap.hessian_method),
                hessian_regularized: Some(lap.hessian_regularized),
                target_ess_receipt: None,
                wall_ms: u64::try_from(wall_ms_u128).unwrap_or(u64::MAX),
            };
            Ok((output, meta))
        }
        InferenceMode::Pathfinder => {
            let total_draws = config.n_chains * config.n_draws;
            let t0 = Instant::now();
            let pf_cfg = PathfinderModeConfig {
                n_draws: total_draws,
                seed: config.seed,
                ..PathfinderModeConfig::default()
            };
            let pf = run_pathfinder(target, &pf_cfg).map_err(|e| e.to_string())?;
            let wall_ms_u128 = t0.elapsed().as_millis();
            let reconstructed_draws = reconstruct_flat_draws(
                posterior,
                &pf.draws,
                config.n_chains,
                config.n_draws,
                config.seed,
            )?;
            let output = assemble_sample_output(
                posterior,
                reconstructed_draws,
                config.n_chains,
                config.n_draws,
                0,
                0,
                wall_ms_u128,
            )?;
            let meta = EngineMeta {
                engine: "pathfinder".to_owned(),
                route: Some("MultiPathPathfinder".to_owned()),
                n_evals: Some(u64::try_from(pf.n_evals).unwrap_or(u64::MAX)),
                warmup_draws: Some(0),
                warmup_evals: None,
                mean_f_lik_evals: None,
                pareto_k: Some(pf.pareto_k),
                elbo: Some(pf.elbo),
                log_det_cov: None,
                laplace_log_z: None,
                log_density_mode: None,
                grad_norm: None,
                converged: None,
                hessian_method: None,
                hessian_regularized: None,
                target_ess_receipt: None,
                wall_ms: u64::try_from(wall_ms_u128).unwrap_or(u64::MAX),
            };
            Ok((output, meta))
        }
        InferenceMode::Optimize => {
            let t0 = Instant::now();
            let opt_cfg = OptimizeConfig {
                seed: config.seed,
                ..OptimizeConfig::default()
            };
            let opt = run_optimize(target, &opt_cfg).map_err(|e| e.to_string())?;
            let wall_ms_u128 = t0.elapsed().as_millis();
            let draw_seed = reconstruction_seed(config.seed, 0, 0);
            let draw = posterior.reconstruct(&opt.mode, draw_seed)?;
            let output = assemble_sample_output(posterior, vec![draw], 1, 1, 0, 0, wall_ms_u128)?;
            let meta = EngineMeta {
                engine: "optimize".to_owned(),
                route: Some("LbfgsMap".to_owned()),
                n_evals: Some(u64::try_from(opt.n_evals).unwrap_or(u64::MAX)),
                warmup_draws: Some(0),
                warmup_evals: None,
                mean_f_lik_evals: None,
                pareto_k: None,
                elbo: None,
                log_det_cov: None,
                laplace_log_z: None,
                log_density_mode: Some(opt.log_density),
                grad_norm: Some(opt.grad_norm),
                converged: Some(opt.converged),
                hessian_method: None,
                hessian_regularized: None,
                target_ess_receipt: None,
                wall_ms: u64::try_from(wall_ms_u128).unwrap_or(u64::MAX),
            };
            Ok((output, meta))
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_exact_zero_dim(
    posterior: &dyn Posterior,
    target: &dyn Target,
    config: &SampleConfig,
    target_ess_cfg: Option<&TargetEssConfig>,
    mode: InferenceMode,
) -> Result<(SampleOutput, EngineMeta), String> {
    let t0 = Instant::now();
    let lp = target.log_density(&[]);
    if mode == InferenceMode::Pathfinder && !lp.is_finite() {
        return Err("pathfinder: 0-D target log_density is non-finite".to_owned());
    }
    let exact_norm = target.normalization() == NormalizationProvenance::Exact;
    let (n_chains, n_draws) = if mode == InferenceMode::Optimize {
        (1, 1)
    } else if let Some(te) = target_ess_cfg {
        let horizon = compute_pilot_sized_horizon(
            te.target_ess,
            te.safety_x1000,
            config.n_chains,
            1.0,
            te.n_min,
            te.n_max,
        );
        (
            config.n_chains,
            usize::try_from(horizon).unwrap_or(usize::MAX),
        )
    } else {
        (config.n_chains, config.n_draws)
    };
    let mut draws = Vec::with_capacity(n_chains * n_draws);
    for c in 0..n_chains {
        let c_u32 = u32::try_from(c).map_err(|e| e.to_string())?;
        for d in 0..n_draws {
            let draw_seed = reconstruction_seed(config.seed, c_u32, d as u64);
            draws.push(posterior.reconstruct(&[], draw_seed)?);
        }
    }
    let wall_ms_u128 = t0.elapsed().as_millis();
    let output = assemble_sample_output(posterior, draws, n_chains, n_draws, 0, 0, wall_ms_u128)?;
    let target_ess_receipt = target_ess_cfg.map(|te| {
        let gate_input = te.gate_input(TargetEssTopology::SingleChainPerCore, n_chains as u64, 1);
        let achieved_ess = (n_chains * n_draws) as f64;
        let rhat_threshold = te.rhat_threshold_x1000 as f64 / 1000.0;
        TargetEssReceipt {
            target_ess: te.target_ess,
            chosen_topology: TargetEssTopology::SingleChainPerCore,
            extension_mode: te.extension_mode,
            receipt_tag: classify_target_ess_receipt_tag(te.extension_mode),
            n_superchains: n_chains as u64,
            lanes_per_superchain: 1,
            n_chains,
            pilot_ess_per_draw: 1.0,
            initial_horizon: n_draws as u64,
            committed_horizon: n_draws as u64,
            n_extensions: 0,
            discarded_production_draws: 0,
            achieved_min_bulk_ess: achieved_ess,
            achieved_min_tail_ess: achieved_ess,
            achieved_min_ess: achieved_ess,
            achieved_max_rhat: 1.0,
            used_nested_rhat: false,
            rhat_threshold,
            target_reached: achieved_ess >= te.target_ess as f64,
            gate_passed: check_target_ess_gate(&gate_input),
            gate_input,
            topology_reason: "Exact 0-D analytical elimination (i.i.d. conditional draws)"
                .to_owned(),
        }
    });
    let meta = EngineMeta {
        engine: mode.as_str().to_owned(),
        route: Some("Exact0D".to_owned()),
        n_evals: Some(1),
        warmup_draws: Some(0),
        warmup_evals: Some(0),
        mean_f_lik_evals: None,
        pareto_k: (mode == InferenceMode::Pathfinder).then_some(0.0),
        elbo: (mode == InferenceMode::Pathfinder).then_some(lp),
        log_det_cov: (mode == InferenceMode::Laplace).then_some(0.0),
        laplace_log_z: (mode == InferenceMode::Laplace && exact_norm && lp.is_finite())
            .then_some(lp),
        log_density_mode: matches!(mode, InferenceMode::Laplace | InferenceMode::Optimize)
            .then_some(lp),
        grad_norm: matches!(mode, InferenceMode::Laplace | InferenceMode::Optimize).then_some(0.0),
        converged: matches!(mode, InferenceMode::Laplace | InferenceMode::Optimize)
            .then_some(lp.is_finite()),
        hessian_method: (mode == InferenceMode::Laplace).then(|| "exact_0d".to_owned()),
        hessian_regularized: (mode == InferenceMode::Laplace).then_some(false),
        target_ess_receipt,
        wall_ms: u64::try_from(wall_ms_u128).unwrap_or(u64::MAX),
    };
    Ok((output, meta))
}

fn run_nuts_mode(
    posterior: &dyn Posterior,
    config: &SampleConfig,
    model_name: &str,
) -> Result<(SampleOutput, EngineMeta), String> {
    let reduced_dim = posterior.layout().total_dim;
    let t_compile = Instant::now();
    let oracle = PosteriorOracle::new(posterior, model_name);
    let plan = InferencePlan::nuts(
        config.n_chains,
        config.n_warmup,
        config.n_draws,
        config.seed,
    );
    let device = ExecutionDevice::cpu();
    let prepared = plan
        .prepare_parallel(&oracle, &device)
        .map_err(|e| e.to_string())?;
    let compile_us = t_compile.elapsed().as_micros();

    let nuts_cfg = NutsConfig::default();
    let t_sample = Instant::now();
    let result = run_nuts_parallel(prepared, &nuts_cfg).map_err(|e| e.to_string())?;
    let sample_ms = t_sample.elapsed().as_millis();

    let ResultPayload::ChainDraws { data, diagnostics } = result.payload() else {
        return Err("unexpected non-ChainDraws payload from run_nuts_parallel".to_owned());
    };

    let n_chains = data.n_chains();
    let n_draws = data.n_draws();
    let total_draws = n_chains * n_draws;
    let divergences = usize::try_from(diagnostics.n_divergent).unwrap_or(usize::MAX);

    let mut reconstructed_draws = Vec::with_capacity(total_draws);
    let mut q = vec![0.0_f64; reduced_dim];
    for c in 0..n_chains {
        for d in 0..n_draws {
            for (p, qp) in q.iter_mut().enumerate() {
                *qp = data
                    .get(d, c, p)
                    .ok_or_else(|| format!("missing draw ({d}, {c}, {p}) in ChainDrawsArchive"))?;
            }
            let draw_seed = reconstruction_seed(
                config.seed,
                u32::try_from(c).map_err(|e| e.to_string())?,
                d as u64,
            );
            let draw = posterior.reconstruct(&q, draw_seed)?;
            reconstructed_draws.push(draw);
        }
    }

    let output = assemble_sample_output(
        posterior,
        reconstructed_draws,
        n_chains,
        n_draws,
        divergences,
        compile_us,
        sample_ms,
    )?;
    let meta = EngineMeta {
        engine: "nuts".to_owned(),
        route: Some("Nuts".to_owned()),
        n_evals: None,
        warmup_draws: Some(config.n_warmup),
        warmup_evals: None,
        mean_f_lik_evals: None,
        pareto_k: None,
        elbo: None,
        log_det_cov: None,
        laplace_log_z: None,
        log_density_mode: None,
        grad_norm: None,
        converged: None,
        hessian_method: None,
        hessian_regularized: None,
        target_ess_receipt: None,
        wall_ms: u64::try_from(sample_ms).unwrap_or(u64::MAX),
    };
    Ok((output, meta))
}

/// Computes an L-BFGS MAP (when `options.jacobian == true`) or constrained penalized-MLE
/// (`options.jacobian == false`) point estimate on `posterior`, preserving Pass 3/4/5
/// conditional reconstruction and `emit` evaluation.
///
/// # Errors
/// Returns an error string if optimization, reconstruction, or `emit` name validation fails.
pub fn optimize_posterior(
    model: &Model,
    posterior: &ReducedPosterior,
    data: &BoundData,
    certificates_verified: usize,
    options: &PplOptimizeOptions,
) -> Result<OptimizeResult, String> {
    let t0 = Instant::now();
    let target = ReducedCascadeTarget::new(posterior, options.jacobian, Some(data));
    let opt_cfg = OptimizeConfig {
        max_iters: options.max_iters,
        grad_tol: options.grad_tol,
        seed: options.seed,
        ..OptimizeConfig::default()
    };
    let opt = run_optimize(&target, &opt_cfg).map_err(|e| e.to_string())?;
    let draw_seed = reconstruction_seed(options.seed, 0, 0);
    let draw = posterior.reconstruct(&opt.mode, draw_seed)?;
    let one_cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 0,
        n_draws: 1,
        seed: options.seed,
    };
    let mut sample_out = assemble_sample_output(posterior, vec![draw], 1, 1, 0, 0, 0)?;
    let emit_warnings = attach_emits(model, data, &one_cfg, &mut sample_out)?;
    let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);

    let emit_names: BTreeSet<&str> = model.emits.iter().map(|e| e.name.as_str()).collect();
    let draw_values = &sample_out.reconstructed_draws[0].values;

    let mut params = BTreeMap::new();
    let mut emits = BTreeMap::new();
    let mut param_names = Vec::new();
    let mut values = Vec::new();

    for (name, vals) in draw_values {
        if sample_out.auxiliary_names.contains(name.as_str()) {
            continue;
        }
        if emit_names.contains(name.as_str()) {
            emits.insert(name.clone(), vals.clone());
        } else {
            params.insert(name.clone(), vals.clone());
        }
        if vals.len() == 1 {
            param_names.push(name.clone());
            values.push(vals[0]);
        } else {
            for (k, &v) in vals.iter().enumerate() {
                param_names.push(format!("{name}[{k}]"));
                values.push(v);
            }
        }
    }

    Ok(OptimizeResult {
        model_name: model.name.clone(),
        model_hash: posterior.plan().model_hash.to_hex(),
        engine: "optimize".to_owned(),
        jacobian: options.jacobian,
        orig_dim: sample_out.full_dim,
        reduced_dim: sample_out.reduced_dim,
        certificates_verified,
        log_density: opt.log_density,
        grad_norm: opt.grad_norm,
        converged: opt.converged,
        iterations: opt.iterations,
        n_evals: opt.n_evals,
        wall_ms,
        param_names,
        values,
        params,
        emits,
        unconstrained_mode: opt.mode,
        emit_warnings,
    })
}

/// Computes a Laplace Gaussian approximation at the MAP mode (using exact AD HVP when
/// supported, else central FD Hessian), transforms draws back to constrained space with
/// Pass 3/4/5 conditional reconstruction and `emit` evaluation, and returns a full [`NumFit`]
/// together with [`EngineMeta`] (`log_det_cov`, `laplace_log_z`, `grad_norm`, `converged`).
///
/// # Errors
/// Returns an error string if optimization, Hessian factorization, reconstruction, or fit
/// construction fails.
#[allow(clippy::too_many_arguments)]
pub fn laplace_posterior(
    model: &Model,
    num_source: &str,
    posterior: &ReducedPosterior,
    data: &BoundData,
    explain_text: impl Into<String>,
    certificates_verified: usize,
    options: &PplLaplaceOptions,
) -> Result<(NumFit, EngineMeta, Vec<String>), String> {
    if options.n_draws == 0 {
        return Err("PplLaplaceOptions requires n_draws >= 1".to_owned());
    }
    let t0 = Instant::now();
    let target = ReducedCascadeTarget::new(posterior, true, Some(data));
    let lap_cfg = LaplaceConfig {
        n_draws: options.n_draws,
        seed: options.seed,
        optimize: OptimizeConfig {
            max_iters: options.max_iters,
            grad_tol: options.grad_tol,
            seed: options.seed,
            ..OptimizeConfig::default()
        },
    };
    let lap = run_laplace(&target, &lap_cfg).map_err(|e| e.to_string())?;
    let reconstructed_draws =
        reconstruct_flat_draws(posterior, &lap.draws, 1, options.n_draws, options.seed)?;
    let sample_cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 0,
        n_draws: options.n_draws,
        seed: options.seed,
    };
    let wall_ms_u128 = t0.elapsed().as_millis();
    let mut output = assemble_sample_output(
        posterior,
        reconstructed_draws,
        1,
        options.n_draws,
        0,
        0,
        wall_ms_u128,
    )?;
    let emit_warnings = attach_emits(model, data, &sample_cfg, &mut output)?;
    let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    let meta = EngineMeta {
        engine: "laplace".to_owned(),
        route: Some("Laplace".to_owned()),
        n_evals: Some(u64::try_from(lap.n_evals).unwrap_or(u64::MAX)),
        warmup_draws: Some(0),
        warmup_evals: None,
        mean_f_lik_evals: None,
        pareto_k: None,
        elbo: None,
        log_det_cov: Some(lap.log_det_cov),
        laplace_log_z: lap.laplace_log_z,
        log_density_mode: Some(lap.log_density_mode),
        grad_norm: Some(lap.grad_norm),
        converged: Some(lap.converged),
        hessian_method: Some(lap.hessian_method),
        hessian_regularized: Some(lap.hessian_regularized),
        target_ess_receipt: None,
        wall_ms,
    };
    let fit = NumFit::from_sample_result(
        &model.name,
        posterior.plan().model_hash.to_hex(),
        num_source,
        data.dim_sizes.clone(),
        explain_text,
        certificates_verified,
        &sample_cfg,
        &output,
    )?
    .with_engine_meta(&meta);
    Ok((fit, meta, emit_warnings))
}

/// Runs multi-path Pathfinder with PSIS resampling in unconstrained space, transforms draws
/// back to constrained space with Pass 3/4/5 conditional reconstruction and `emit` evaluation,
/// and returns a full [`NumFit`] together with [`EngineMeta`] (`pareto_k`, `elbo`).
///
/// # Errors
/// Returns an error string if Pathfinder, PSIS resampling, reconstruction, or fit construction
/// fails.
#[allow(clippy::too_many_arguments)]
pub fn pathfinder_posterior(
    model: &Model,
    num_source: &str,
    posterior: &ReducedPosterior,
    data: &BoundData,
    explain_text: impl Into<String>,
    certificates_verified: usize,
    options: &PplPathfinderOptions,
) -> Result<(NumFit, EngineMeta, Vec<String>), String> {
    if options.n_draws == 0 {
        return Err("PplPathfinderOptions requires n_draws >= 1".to_owned());
    }
    if options.n_paths == 0 {
        return Err("PplPathfinderOptions requires n_paths >= 1".to_owned());
    }
    let t0 = Instant::now();
    let target = ReducedCascadeTarget::new(posterior, true, Some(data));
    let pf_cfg = PathfinderModeConfig {
        n_paths: options.n_paths,
        n_draws: options.n_draws,
        draws_per_path: options.draws_per_path,
        max_evals_per_path: options.max_evals_per_path,
        seed: options.seed,
        ..PathfinderModeConfig::default()
    };
    let pf = run_pathfinder(&target, &pf_cfg).map_err(|e| e.to_string())?;
    let reconstructed_draws =
        reconstruct_flat_draws(posterior, &pf.draws, 1, options.n_draws, options.seed)?;
    let sample_cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 0,
        n_draws: options.n_draws,
        seed: options.seed,
    };
    let wall_ms_u128 = t0.elapsed().as_millis();
    let mut output = assemble_sample_output(
        posterior,
        reconstructed_draws,
        1,
        options.n_draws,
        0,
        0,
        wall_ms_u128,
    )?;
    let emit_warnings = attach_emits(model, data, &sample_cfg, &mut output)?;
    let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    let meta = EngineMeta {
        engine: "pathfinder".to_owned(),
        route: Some("MultiPathPathfinder".to_owned()),
        n_evals: Some(u64::try_from(pf.n_evals).unwrap_or(u64::MAX)),
        warmup_draws: Some(0),
        warmup_evals: None,
        mean_f_lik_evals: None,
        pareto_k: Some(pf.pareto_k),
        elbo: Some(pf.elbo),
        log_det_cov: None,
        laplace_log_z: None,
        log_density_mode: None,
        grad_norm: None,
        converged: None,
        hessian_method: None,
        hessian_regularized: None,
        target_ess_receipt: None,
        wall_ms,
    };
    let fit = NumFit::from_sample_result(
        &model.name,
        posterior.plan().model_hash.to_hex(),
        num_source,
        data.dim_sizes.clone(),
        explain_text,
        certificates_verified,
        &sample_cfg,
        &output,
    )?
    .with_engine_meta(&meta);
    Ok((fit, meta, emit_warnings))
}

// ============================================================================
// Reconstruction & Summary Helpers
// ============================================================================

fn reconstruct_chain_draws(
    posterior: &dyn Posterior,
    chains: &[Vec<Vec<f64>>],
    n_chains: usize,
    n_draws: usize,
    seed: u64,
) -> Result<Vec<Draw>, String> {
    let mut reconstructed = Vec::with_capacity(n_chains * n_draws);
    for (c, chain) in chains.iter().take(n_chains).enumerate() {
        let c_u32 = u32::try_from(c).map_err(|e| e.to_string())?;
        for (d, q) in chain.iter().take(n_draws).enumerate() {
            let draw_seed = reconstruction_seed(seed, c_u32, d as u64);
            reconstructed.push(posterior.reconstruct(q, draw_seed)?);
        }
    }
    Ok(reconstructed)
}

fn reconstruct_flat_draws(
    posterior: &dyn Posterior,
    flat: &[Vec<f64>],
    n_chains: usize,
    n_draws: usize,
    seed: u64,
) -> Result<Vec<Draw>, String> {
    let total = n_chains * n_draws;
    let mut reconstructed = Vec::with_capacity(total);
    for (idx, q) in flat.iter().take(total).enumerate() {
        let c = u32::try_from(idx / n_draws).map_err(|e| e.to_string())?;
        let d = (idx % n_draws) as u64;
        let draw_seed = reconstruction_seed(seed, c, d);
        reconstructed.push(posterior.reconstruct(q, draw_seed)?);
    }
    Ok(reconstructed)
}

fn assemble_sample_output(
    posterior: &dyn Posterior,
    reconstructed_draws: Vec<Draw>,
    n_chains: usize,
    n_draws: usize,
    divergences: usize,
    compile_us: u128,
    sample_ms: u128,
) -> Result<SampleOutput, String> {
    let reduced_dim = posterior.layout().total_dim;
    let total_draws = reconstructed_draws.len();
    let full_dim = infer_full_dim(posterior, &reconstructed_draws, reduced_dim);
    let auxiliary_names = pass5_auxiliary_names(posterior.facts());
    let summaries = if let Some(first) = reconstructed_draws.first() {
        let names = summary_order(posterior, first, &auxiliary_names);
        summarize_draws(&names, &reconstructed_draws, n_chains, n_draws)?
    } else {
        Vec::new()
    };
    Ok(SampleOutput {
        reduced_dim,
        full_dim,
        total_draws,
        divergences,
        compile_us,
        sample_ms,
        summaries,
        reconstructed_draws,
        auxiliary_names,
    })
}

/// Names of all reconstructed variables in the display order of [`SampleOutput::summaries`].
fn summary_order(
    posterior: &dyn Posterior,
    first: &Draw,
    auxiliary_names: &BTreeSet<String>,
) -> Vec<String> {
    let sampled = &posterior.layout().vars;
    let mut names: Vec<String> = first.values.keys().cloned().collect();
    names.sort_by_key(|name| {
        let position = sampled.iter().position(|v| &v.name == name);
        let is_auxiliary = auxiliary_names.contains(name.as_str());
        let group = match position {
            _ if is_auxiliary => 3,
            Some(_) if first.values[name].len() == 1 => 0,
            Some(_) => 1,
            None => 2,
        };
        (group, position)
    });
    names
}

/// Summarizes every element of `names` over chain-major constrained `draws`.
pub(crate) fn summarize_draws(
    names: &[String],
    draws: &[Draw],
    n_chains: usize,
    n_draws: usize,
) -> Result<Vec<ParamSummary>, String> {
    let mut summaries = Vec::new();
    let mut column = Vec::with_capacity(draws.len());
    for name in names {
        let len = draws
            .first()
            .and_then(|d| d.values.get(name))
            .map_or(0, Vec::len);
        for k in 0..len {
            column.clear();
            for (idx, draw) in draws.iter().enumerate() {
                let val = draw.values.get(name).and_then(|v| v.get(k)).copied();
                column.push(val.ok_or_else(|| format!("draw {idx} is missing `{name}[{k}]`"))?);
            }
            let label = if len == 1 {
                name.clone()
            } else {
                format!("{name}[{k}]")
            };
            summaries.push(summarize_chains(label, &column, n_chains, n_draws));
        }
    }
    Ok(summaries)
}

fn summarize_chains(name: String, flat: &[f64], n_chains: usize, n_draws: usize) -> ParamSummary {
    let (mean, sd) = mean_and_sd(flat);
    let (rhat, ess_bulk) = rhat_and_ess(flat, n_chains, n_draws);
    ParamSummary {
        name,
        mean,
        sd,
        rhat,
        ess_bulk,
    }
}

/// Split-`Rhat` and bulk ESS of chain-major `flat` (`n_draws > 0`), or `None` where undefined.
pub(crate) fn rhat_and_ess(
    flat: &[f64],
    n_chains: usize,
    n_draws: usize,
) -> (Option<f64>, Option<f64>) {
    // Neither diagnostic is defined for a constant, such as `L[0, 0] = 1` of a `chol_corr`.
    if flat.iter().all(|v| Some(v) == flat.first()) {
        return (None, None);
    }
    let chains: Vec<&[f64]> = flat.chunks_exact(n_draws).take(n_chains).collect();
    let (rhat, ess_bulk) = rank_split_rhat_and_bulk_ess(&chains);
    let defined = |v: f64| v.is_finite().then_some(v);
    (defined(rhat.value), defined(ess_bulk))
}

fn infer_full_dim(posterior: &dyn Posterior, draws: &[Draw], reduced_dim: usize) -> usize {
    // Parse original dimension from `CompiledPlan::explain()` note when present so
    // aliased `emit` variables (e.g. `emit school_mean = alpha`) do not double-count.
    for note in &posterior.facts().notes {
        if let Some(first_line) = note.lines().next()
            && first_line.contains("sampling dimensions")
            && let Some(tok) = first_line.split_whitespace().next()
            && let Ok(parsed) = tok.parse::<usize>()
        {
            return parsed;
        }
    }
    draws
        .first()
        .map_or(reduced_dim, |d| d.values.values().map(Vec::len).sum())
}
