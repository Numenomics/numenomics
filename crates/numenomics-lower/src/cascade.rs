//! Real multi-chain Rayon-parallel Cascade / NUTS sampling bridge for PPL posteriors.
//!
//! Adapts any [`numenomics_model::Posterior`] into a [`numenomics_core::oracle::SyncOracle`],
//! validates it through [`InferencePlan::prepare_parallel`], runs real
//! [`numenomics_algo::nuts::run_nuts_parallel`], reconstructs every post-warmup draw back
//! to the original constrained model space via [`Posterior::reconstruct`], and computes
//! rank-normalized split-`Rhat` and bulk ESS diagnostics via `numenomics-diag`.

use crate::fit::mean_and_sd;
use core::fmt;
use numenomics_algo::nuts::{NutsConfig, run_nuts_parallel};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;
use numenomics_model::{Draw, Evaluator, Outcome, Posterior};
use numenomics_passes::{pass5_auxiliary_names, reconstruction_seed};
use std::collections::BTreeSet;
use std::time::Instant;

/// Version of the draws produced by [`sample_posterior`], keyed into persistent caches.
///
/// Bump it whenever a change to the sampler, its adaptation, or the reconstruction alters the draws
/// for a fixed posterior, configuration, and seed.
pub const SAMPLER_ABI_VERSION: u32 = 1;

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
    /// Number of warmup adaptation iterations per chain.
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
    /// Total divergent NUTS transitions across all chains.
    pub divergences: usize,
    /// Time spent validating and preparing the Cascade oracle/plan (microseconds).
    pub compile_us: u128,
    /// Wall-clock sampling time (milliseconds).
    pub sample_ms: u128,
    /// One summary per scalar in [`Self::reconstructed_draws`] (never truncated), computed
    /// on the constrained draws and named `name` or `name[k]`. Order: sampled scalars,
    /// sampled vectors, reconstructed quantities, then Pass 5 non-centering auxiliaries.
    pub summaries: Vec<ParamSummary>,
    /// Reconstructed constrained draws in original model space (`len() == total_draws`).
    pub reconstructed_draws: Vec<Draw>,
    /// Structural Pass 5 non-centering auxiliary variable names recorded by the posterior.
    pub(crate) auxiliary_names: BTreeSet<String>,
}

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
}

impl fmt::Debug for PosteriorEvalAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PosteriorEvalAdapter")
            .field("dim", &self.dim)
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

/// Samples `posterior` via real multi-chain Rayon-parallel Cascade NUTS
/// (`numenomics_algo::nuts::run_nuts_parallel`), reconstructs every draw back
/// to the original constrained model space via [`Posterior::reconstruct`], and
/// computes rank-split `R-hat` & bulk ESS diagnostics via `numenomics-diag`.
///
/// # Errors
/// Returns an error string if configuration is invalid, plan validation fails,
/// NUTS execution encounters a fault, or draw reconstruction fails.
#[allow(clippy::too_many_lines)]
pub fn sample_posterior(
    posterior: &dyn Posterior,
    config: &SampleConfig,
    model_name: &str,
) -> Result<SampleOutput, String> {
    if config.n_chains == 0 || config.n_draws == 0 {
        return Err("SampleConfig requires n_chains >= 1 and n_draws >= 1".to_owned());
    }
    let layout = posterior.layout();
    let reduced_dim = layout.total_dim;
    if reduced_dim == 0 {
        return Err("cannot sample zero-dimensional posterior".to_owned());
    }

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

    // Reconstruct every post-warmup draw in deterministic chain-major order.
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

    let full_dim = infer_full_dim(posterior, &reconstructed_draws, reduced_dim);
    let auxiliary_names = pass5_auxiliary_names(posterior.facts());

    let names = summary_order(posterior, &reconstructed_draws[0], &auxiliary_names);
    let summaries = summarize_draws(&names, &reconstructed_draws, n_chains, n_draws)?;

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
