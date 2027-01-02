//! Thin PPL v2 browser WebAssembly bindings (`numenomics-wasm::ppl`).
//!
//! Exposes client-side `.num` checking, canonical formatting, Pass 0–6 `explain()`,
//! Stan/`brms` import, and live sequential sampling (NUTS, Cascade, or MAMS; see [`Sampler`]) over
//! [`ReducedPosterior`].
//!
//! Zero `unsafe`, zero Rayon/OS threads, and zero `std::time::Instant` calls so the
//! entire module compiles cleanly for `wasm32-unknown-unknown`.

#![forbid(unsafe_code)]

use core::fmt::{self, Write as _};
use core::sync::atomic::{AtomicU64, Ordering};
use numenomics_algo::mams::{MamsConfig, run_mams_chain, run_mams_local};
use numenomics_algo::nuts::{NutsConfig, run_nuts_chain, run_nuts_local};
use numenomics_cascade::{CascadeConfig, Target, run_cascade};
use numenomics_cert::{
    ProvenRewriteEntry, RewriteCertificate, UnverifiedEntry, VerificationReceipt,
};
#[cfg(test)]
use numenomics_cert::{RULE_FP_STABILIZE, RULE_LOGQUAD_BLOCK_DIAG_MV};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_lower::{
    NUMFIT_SCHEMA_VERSION, NumFit, PredictData, PredictKind, PriorPredictive, compute_loo,
    predict_by_observable,
};
use numenomics_model::{
    BijectorKind, DecisionStatus, DimId, Draw, Dtype, Evaluator, Evidence, FactorKind, FactorRole,
    Model, Outcome, Posterior, PotentialRole, Size, Stage, Support, VarDecl, VarKind,
};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, CoordinateSpace, ReducedPosterior, ReducedScratch,
    compile_plan_for_data, reconstruction_seed,
};
use numenomics_ref::{DataEnv, EvalContext, ParamEnv};
use numenomics_stan_import::import_stan;
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use wasm_bindgen::prelude::*;

/// Safe upper bound on flat `Float64` draw-buffer allocation in `wasm32` linear memory (1 GiB).
/// Protects against malformed / `usize::MAX` inputs panicking on OOM while removing small Playground caps.
const SAFE_MAX_DRAW_BUFFER_BYTES: usize = 1024 * 1024 * 1024;
/// Safe upper bound on warmup steps per chain to prevent arithmetic overflow / malformed inputs.
const SAFE_MAX_WARMUP_STEPS: usize = 10_000_000;
/// Resource-estimator memory thresholds for the browser UI warning tiers.
const ESTIMATE_CAUTION_BYTES: u64 = 32 * 1024 * 1024;
const ESTIMATE_HIGH_BYTES: u64 = 128 * 1024 * 1024;
const ESTIMATE_CRITICAL_BYTES: u64 = 512 * 1024 * 1024;
/// Resource-estimator compute-work (`total_steps * reduced_dim`) warning thresholds.
const ESTIMATE_CAUTION_WORK: u64 = 2_000_000;
const ESTIMATE_HIGH_WORK: u64 = 10_000_000;
/// Maximum number of coordinates summarized per plate/vector when `total_params > LARGE_MODEL_THRESHOLD`.
const MAX_PLATE_COORDS: usize = 10;
/// Dimension threshold above which vector summaries are capped to leading hyperparameters + first 10 coords.
const LARGE_MODEL_THRESHOLD: usize = 32;
/// Maximum total parameter summary rows returned to keep browser DOM updates snappy.
const MAX_TOTAL_SUMMARIES: usize = 32;
/// Maximum scalar parameters included in `chain_draws` for trace and Rank-ECDF plots.
const MAX_TRACE_PARAMS: usize = 64;
/// Maximum draws per chain included in `chain_draws` (evenly strided if exceeded).
const MAX_TRACE_DRAWS_PER_CHAIN: usize = 250;
/// Maximum total draws across all chains per parameter in `chain_draws` so worst-case
/// browser JSON payloads stay well under 1 MB even on `8×5000` runs.
const MAX_TRACE_DRAWS_PER_PARAM: usize = 1_000;
/// Maximum posterior draws used for in-browser posterior predictive checks.
const MAX_PPC_DRAWS: usize = 200;
/// Maximum sample draw curves serialized for PPC / prior-predictive overlays.
const MAX_PREDICTIVE_SAMPLE_DRAWS: usize = 40;
/// Maximum observations serialized in PPC / prior-predictive quantile and overlay arrays.
const MAX_PREDICTIVE_OBS: usize = 512;
/// Safe interactive upper bound on prior predictive forward simulation draws.
const MAX_PRIOR_PREDICTIVE_DRAWS: usize = 200;
/// Minimum posterior draws required to run PSIS-LOO.
const MIN_LOO_DRAWS_REQUIRED: usize = 4;
/// Lower clamp on the dynamic per-observation LOO draw budget (when enough draws exist).
const MIN_LOO_DRAWS_BUDGET: usize = 16;
/// Upper cap on posterior draws used for in-browser PSIS-LOO / WAIC evaluation.
const MAX_LOO_DRAWS: usize = 400;
/// Upper cap on `draws * n_obs` cells evaluated by in-browser PSIS-LOO (~< 0.4s in WASM).
const MAX_LOO_CELLS: usize = 200_000;
/// Maximum number of observations for automatic in-browser PSIS-LOO.
const MAX_LOO_OBS: usize = 2_000;
/// Maximum pointwise Pareto-k values serialized in `loo.pareto_k`.
const MAX_LOO_PARETO_K: usize = 2_048;

// ============================================================================
// Single-Threaded WASM Oracle Adapter over `ReducedPosterior`
// ============================================================================

struct WasmPosteriorOracle<'a> {
    posterior: &'a ReducedPosterior,
    descriptor: OracleDescriptor,
}

impl fmt::Debug for WasmPosteriorOracle<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WasmPosteriorOracle")
            .field("descriptor", &self.descriptor)
            .finish_non_exhaustive()
    }
}

impl<'a> WasmPosteriorOracle<'a> {
    fn new(posterior: &'a ReducedPosterior, model_name: &str) -> Self {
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
            affinity: ExecutionAffinity::CallerThreadOnly,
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

struct WasmEvalAdapter {
    inner: Box<dyn Evaluator>,
    dim: usize,
    grad_scratch: Vec<f64>,
    eval_count: u64,
}

impl fmt::Debug for WasmEvalAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WasmEvalAdapter")
            .field("dim", &self.dim)
            .field("eval_count", &self.eval_count)
            .finish_non_exhaustive()
    }
}

impl DensityEvaluator for WasmEvalAdapter {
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

impl GradEvaluator for WasmEvalAdapter {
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

impl LocalOracle for WasmPosteriorOracle<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        self.descriptor.clone()
    }
}

impl DensityOracle for WasmPosteriorOracle<'_> {
    type Evaluator<'e>
        = WasmEvalAdapter
    where
        Self: 'e;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        let inner = self.posterior.evaluator();
        let dim = inner.dim();
        Ok(WasmEvalAdapter {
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

// ============================================================================
// Samplers
// ============================================================================

/// Posterior samplers that run single-threaded in the browser.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sampler {
    /// Multinomial NUTS with an adapted diagonal metric.
    #[default]
    Nuts,
    /// Cascade: scouting, then Adaptive-WALNUTS or a specialised kernel.
    Cascade,
    /// Metropolis-adjusted microcanonical sampler.
    Mams,
}

/// Draws in unconstrained coordinates (`[chain][draw][coordinate]`) and the divergence count.
struct RawDraws {
    chains: Vec<Vec<Vec<f64>>>,
    divergences: usize,
}

/// Draws in unconstrained coordinates (`[draw][coordinate]`) and diagnostics for a single worker chain.
struct SingleChainRawDraws {
    draws: Vec<Vec<f64>>,
    divergences: usize,
    max_treedepth_hits: usize,
    n_evals: u64,
    step_size: Option<f64>,
    e_bfmi: Option<f64>,
}

impl Sampler {
    /// Every sampler, in display order.
    pub const ALL: [Self; 3] = [Self::Nuts, Self::Cascade, Self::Mams];

    /// Name accepted by [`sample_num`] and returned in its response.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Nuts => "nuts",
            Self::Cascade => "cascade",
            Self::Mams => "mams",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Nuts => "NUTS",
            Self::Cascade => "Cascade",
            Self::Mams => "MAMS",
        }
    }

    const fn description(self) -> &'static str {
        match self {
            Self::Nuts => "No-U-Turn sampler with an adapted diagonal metric.",
            Self::Cascade => "Scouts the posterior, then picks a kernel. Schedules its own warmup.",
            Self::Mams => {
                "Metropolis-adjusted microcanonical sampler for two or more sampling dimensions."
            }
        }
    }

    /// Resolves an optional sampler name; `None` and blank names select NUTS.
    ///
    /// # Errors
    /// Returns an error listing the valid names if `name` is unknown.
    pub fn parse(name: Option<&str>) -> Result<Self, String> {
        let name = name.map_or("", str::trim);
        if name.is_empty() {
            return Ok(Self::default());
        }
        Self::ALL
            .into_iter()
            .find(|s| s.id().eq_ignore_ascii_case(name))
            .ok_or_else(|| {
                let valid = Self::ALL.map(Self::id).join(", ");
                format!("unknown sampler `{name}`; expected one of: {valid}")
            })
    }

    /// Whether the caller's warmup length is used.
    const fn uses_warmup(self) -> bool {
        !matches!(self, Self::Cascade)
    }

    fn run(
        self,
        posterior: &ReducedPosterior,
        model_name: &str,
        n_chains: usize,
        n_warmup: usize,
        n_draws: usize,
        seed: u64,
    ) -> Result<RawDraws, String> {
        if self == Self::Cascade {
            return run_cascade_draws(posterior, n_chains, n_draws, seed);
        }
        // The native implementation switches to leapfrog HMC in one dimension.
        if self == Self::Mams && posterior.layout().total_dim < 2 {
            return Err("MAMS needs at least two sampling dimensions. Choose NUTS instead.".into());
        }
        let oracle = WasmPosteriorOracle::new(posterior, model_name);
        let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
        let prepared = plan
            .prepare(&oracle, &ExecutionDevice::wasm())
            .map_err(|e| e.to_string())?;
        let result = if self == Self::Mams {
            run_mams_local(prepared, &MamsConfig::default())
        } else {
            run_nuts_local(prepared)
        }
        .map_err(|e| e.to_string())?;
        let ResultPayload::ChainDraws { data, diagnostics } = result.payload() else {
            return Err("sampler returned no chain draws".to_owned());
        };
        let dim = posterior.layout().total_dim;
        let mut chains = Vec::with_capacity(data.n_chains());
        for c in 0..data.n_chains() {
            let mut chain = Vec::with_capacity(data.n_draws());
            for d in 0..data.n_draws() {
                let q: Option<Vec<f64>> = (0..dim).map(|p| data.get(d, c, p)).collect();
                chain.push(q.ok_or_else(|| format!("missing draw {d} of chain {c}"))?);
            }
            chains.push(chain);
        }
        Ok(RawDraws {
            chains,
            divergences: usize::try_from(diagnostics.n_divergent).unwrap_or(usize::MAX),
        })
    }

    /// Executes a single chain keyed deterministically by `(seed, chain_index)`.
    ///
    /// For NUTS and MAMS, draws are bit-identical to chain `chain_index` of multi-chain [`Self::run`].
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_single_chain_with_nuts_config(
        self,
        posterior: &ReducedPosterior,
        model_name: &str,
        chain_index: u32,
        n_warmup: usize,
        n_draws: usize,
        seed: u64,
        nuts_config: &NutsConfig,
    ) -> Result<SingleChainRawDraws, String> {
        let dim = posterior.layout().total_dim;
        match self {
            Self::Cascade => {
                // Derive an independent deterministic chain seed using splitmix64 mixing.
                let chain_seed = derive_independent_chain_seed(seed, chain_index);
                let target = CascadeTarget::new(posterior);
                let config = CascadeConfig {
                    n_chains: 1,
                    draws_per_chain: n_draws,
                    seed: chain_seed,
                    parallel_chains: false,
                    ..CascadeConfig::default()
                };
                let out = run_cascade(&target, &config);
                if out.abstained || out.chains.first().is_none_or(Vec::is_empty) {
                    let reason = out.abstain_reason.as_deref().unwrap_or("no draws returned");
                    return Err(format!("Cascade abstained: {reason}"));
                }
                let chain = out.chains.into_iter().next().unwrap_or_default();
                Ok(SingleChainRawDraws {
                    draws: chain,
                    divergences: usize::try_from(out.diagnostics.n_divergent).unwrap_or(usize::MAX),
                    max_treedepth_hits: usize::try_from(out.diagnostics.n_max_treedepth)
                        .unwrap_or(usize::MAX),
                    n_evals: target.eval_count(),
                    step_size: finite_opt(out.diagnostics.step_size),
                    e_bfmi: None,
                })
            }
            Self::Nuts => {
                let oracle = WasmPosteriorOracle::new(posterior, model_name);
                let plan = InferencePlan::nuts(1, n_warmup, n_draws, seed);
                let prepared = plan
                    .prepare(&oracle, &ExecutionDevice::wasm())
                    .map_err(|e| e.to_string())?;
                let token = prepared.try_nuts_token().map_err(|e| e.to_string())?;
                let mut eval = oracle.acquire_evaluator().map_err(|e| e.to_string())?;
                let out = run_nuts_chain(
                    token,
                    &mut eval,
                    dim,
                    chain_index,
                    n_warmup,
                    n_draws,
                    seed,
                    nuts_config,
                )
                .map_err(|e| e.to_string())?;
                let mut draws = Vec::with_capacity(n_draws);
                for d in 0..n_draws {
                    let start = d * dim;
                    draws.push(out.draws[start..start + dim].to_vec());
                }
                Ok(SingleChainRawDraws {
                    draws,
                    divergences: usize::try_from(out.n_divergent).unwrap_or(usize::MAX),
                    max_treedepth_hits: usize::try_from(out.n_max_treedepth).unwrap_or(usize::MAX),
                    n_evals: eval.eval_count,
                    step_size: finite_opt(out.final_step_size),
                    e_bfmi: compute_e_bfmi(&out.energies),
                })
            }
            Self::Mams => {
                if dim < 2 {
                    return Err(
                        "MAMS needs at least two sampling dimensions. Choose NUTS instead.".into(),
                    );
                }
                let oracle = WasmPosteriorOracle::new(posterior, model_name);
                let plan = InferencePlan::nuts(1, n_warmup, n_draws, seed);
                let _prepared = plan
                    .prepare(&oracle, &ExecutionDevice::wasm())
                    .map_err(|e| e.to_string())?;
                let mut eval = oracle.acquire_evaluator().map_err(|e| e.to_string())?;
                let mut init_rng =
                    Substream::new(seed, PhaseDomain::Pilot, chain_index, u64::MAX - 1);
                let mut init = vec![0.0_f64; dim];
                init_rng.fill_normal_f64(&mut init);
                for v in &mut init {
                    *v *= 0.5;
                }
                let chain_cfg = MamsConfig {
                    n_warmup,
                    n_draws,
                    ..MamsConfig::default()
                };
                let out = run_mams_chain(&mut eval, &init, &chain_cfg, seed, chain_index)
                    .map_err(|e| e.to_string())?;
                let mut draws = Vec::with_capacity(n_draws);
                for d in 0..n_draws {
                    let start = d * dim;
                    draws.push(out.draws[start..start + dim].to_vec());
                }
                Ok(SingleChainRawDraws {
                    draws,
                    divergences: usize::try_from(out.n_divergent).unwrap_or(usize::MAX),
                    // MAMS uses fixed microcanonical leapfrog steps with no binary tree.
                    max_treedepth_hits: 0,
                    n_evals: out.eval_count,
                    step_size: finite_opt(out.step_size),
                    e_bfmi: None,
                })
            }
        }
    }
}

fn derive_independent_chain_seed(seed: u64, chain_index: u32) -> u64 {
    let mut x = seed
        ^ u64::from(chain_index)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn compute_e_bfmi(energies: &[f64]) -> Option<f64> {
    if energies.len() < 2 || energies.iter().any(|e| !e.is_finite()) {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let n = energies.len() as f64;
    let mean = energies.iter().sum::<f64>() / n;
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return None;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            d * d
        })
        .sum();
    finite_opt(numer / denom)
}

/// [`Target`] over a [`ReducedPosterior`] for Cascade.
struct CascadeTarget<'a> {
    posterior: &'a ReducedPosterior,
    evals: AtomicU64,
}

impl<'a> CascadeTarget<'a> {
    fn new(posterior: &'a ReducedPosterior) -> Self {
        Self {
            posterior,
            evals: AtomicU64::new(0),
        }
    }

    fn eval_count(&self) -> u64 {
        self.evals.load(Ordering::Relaxed)
    }

    fn eval(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.evals.fetch_add(1, Ordering::Relaxed);
        match self
            .posterior
            .eval_value_grad(x, grad, &mut ReducedScratch::default())
        {
            Outcome::Finite(v) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
            _ => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
        }
    }
}

impl Target for CascadeTarget<'_> {
    fn dim(&self) -> usize {
        self.posterior.layout().total_dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        self.eval(x, &mut vec![0.0; x.len()])
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.eval(x, grad)
    }
}

fn run_cascade_draws(
    posterior: &ReducedPosterior,
    n_chains: usize,
    n_draws: usize,
    seed: u64,
) -> Result<RawDraws, String> {
    let config = CascadeConfig {
        n_chains,
        draws_per_chain: n_draws,
        seed,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let target = CascadeTarget::new(posterior);
    let out = run_cascade(&target, &config);
    if out.abstained || out.chains.iter().all(Vec::is_empty) {
        let reason = out.abstain_reason.as_deref().unwrap_or("no draws returned");
        return Err(format!("Cascade abstained: {reason}"));
    }
    Ok(RawDraws {
        divergences: usize::try_from(out.diagnostics.n_divergent).unwrap_or(usize::MAX),
        chains: out.chains,
    })
}

// ============================================================================
// JSON Response Schemas
// ============================================================================

#[derive(Serialize)]
struct CheckResponse {
    ok: bool,
    stage: Option<&'static str>,
    hash: Option<String>,
    model_name: Option<String>,
    module: Option<String>,
    dims: Vec<String>,
    params: usize,
    data_vars: usize,
    factors: usize,
    emits: usize,
    diagnostics: Vec<Value>,
}

#[derive(Serialize)]
struct DecisionJson {
    pass: u8,
    rule: String,
    status: &'static str,
    reason: String,
    predicted_cost: Option<f64>,
    certificate_digest: Option<String>,
}

#[derive(Serialize)]
struct ExplainResponse {
    model_name: String,
    model_hash: String,
    optimize: u8,
    orig_dim: usize,
    reduced_dim: usize,
    certificates_verified: usize,
    fp_stabilizations: usize,
    hmm_marginals: usize,
    eliminations: usize,
    mv_eliminations: usize,
    non_centerings: usize,
    explain_text: String,
    mermaid: String,
    receipt: VerificationReceipt,
    decisions: Vec<DecisionJson>,
}

#[derive(Serialize)]
struct StanImportResponse {
    num_source: String,
    model_hash: String,
    warnings: Vec<String>,
    evidence: Evidence,
}

#[derive(Serialize)]
struct ParamSummaryJson {
    name: String,
    mean: Option<f64>,
    sd: Option<f64>,
    q05: Option<f64>,
    q50: Option<f64>,
    q95: Option<f64>,
    rhat: Option<f64>,
    ess_bulk: f64,
    ess_tail: f64,
    mcse: Option<f64>,
}

#[derive(Serialize)]
struct ParamTraceJson {
    name: String,
    chains: Vec<Vec<f64>>,
}

#[derive(Serialize)]
struct PredictiveObservableJson {
    name: String,
    observed: Vec<f64>,
    n_obs: usize,
    q05: Vec<f64>,
    q25: Vec<f64>,
    q50: Vec<f64>,
    q75: Vec<f64>,
    q95: Vec<f64>,
    sample_draws: Vec<Vec<f64>>,
    obs_truncated: bool,
}

#[derive(Serialize)]
struct PpcPayload {
    available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    n_draws_used: usize,
    observables: Vec<PredictiveObservableJson>,
}

impl PpcPayload {
    fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            reason: Some(reason.into()),
            n_draws_used: 0,
            observables: Vec::new(),
        }
    }
}

#[derive(Serialize)]
struct LooKCountsJson {
    good: usize,
    ok: usize,
    bad: usize,
    very_bad: usize,
}

#[derive(Serialize)]
struct LooPayload {
    available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elpd_loo: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    se_elpd_loo: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p_loo: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    waic: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elpd_waic: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p_waic: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_pareto_k: Option<f64>,
    n_obs: usize,
    n_draws: usize,
    pareto_k: Vec<Option<f64>>,
    pareto_k_truncated: bool,
    k_counts: LooKCountsJson,
}

impl LooPayload {
    fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            reason: Some(reason.into()),
            elpd_loo: None,
            se_elpd_loo: None,
            p_loo: None,
            waic: None,
            elpd_waic: None,
            p_waic: None,
            max_pareto_k: None,
            n_obs: 0,
            n_draws: 0,
            pareto_k: Vec::new(),
            pareto_k_truncated: false,
            k_counts: LooKCountsJson {
                good: 0,
                ok: 0,
                bad: 0,
                very_bad: 0,
            },
        }
    }
}

#[derive(Serialize)]
struct PriorPredictiveResponse {
    model_name: String,
    model_hash: String,
    n_draws: usize,
    seed: u64,
    observables: Vec<PredictiveObservableJson>,
}

#[derive(Serialize)]
struct SampleResponse {
    model_name: String,
    sampler: &'static str,
    model_hash: String,
    orig_dim: usize,
    reduced_dim: usize,
    total_params: usize,
    certificates_verified: usize,
    fp_stabilizations: usize,
    hmm_marginals: usize,
    mv_eliminations: usize,
    chains: usize,
    /// `None` if the sampler schedules its own warmup.
    warmup: Option<usize>,
    draws: usize,
    divergences: usize,
    total_draws: usize,
    /// Left `None` on `wasm32` where `std::time::Instant::now()` panics; JS measures wall time.
    wall_ms: Option<f64>,
    summaries: Vec<ParamSummaryJson>,
    chain_draws: Vec<ParamTraceJson>,
    chain_draws_truncated: bool,
    chain_draws_total_params: usize,
    ppc: PpcPayload,
    loo: LooPayload,
}

#[derive(Serialize)]
struct ResourceEstimateResponse {
    model_name: String,
    model_hash: String,
    param_count: usize,
    orig_dim: usize,
    reduced_dim: usize,
    n_chains: usize,
    n_draws: usize,
    warmup: usize,
    total_draws: u64,
    draw_buffer_bytes: u64,
    per_chain_buffer_bytes: u64,
    arrow_bundle_bytes_est: u64,
    estimated_total_steps: u64,
    within_safe_bounds: bool,
    warning_tier: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    warning_message: Option<String>,
}

/// Per-chain diagnostics produced by [`sample_num_chain`] and aggregated by [`combine_chain_fits`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChainWorkerDiagnostics {
    /// Zero-based deterministic chain index (`0..n_chains`).
    pub chain_index: u32,
    /// Divergent transitions during post-warmup sampling.
    pub divergences: usize,
    /// Transitions hitting the sampler's max tree depth during post-warmup sampling.
    pub max_treedepth_hits: usize,
    /// Total log-density / gradient evaluations across warmup and production.
    pub n_evals: u64,
    /// Optional wall-clock milliseconds (populated by JS worker via `performance.now()` on `wasm32`).
    pub wall_ms: Option<f64>,
    /// Final adapted step size used during production sampling, if finite.
    pub step_size: Option<f64>,
    /// Energy Bayesian Fraction of Missing Information (E-BFMI), if available.
    #[serde(default)]
    pub e_bfmi: Option<f64>,
}

/// Compact metadata emitted alongside each Web Worker's transferable `Float64Array` draw buffer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChainFitMetadata {
    /// Model name.
    pub model_name: String,
    /// Sampler identifier (`nuts`, `cascade`, or `mams`).
    pub sampler: String,
    /// Canonical SHA-256 hex digest of the compiled model.
    pub model_hash: String,
    /// Original constrained parameter coordinate count.
    pub orig_dim: usize,
    /// Unconstrained sampling coordinate count after compiler reductions.
    pub reduced_dim: usize,
    /// Total constrained public parameters.
    pub total_params: usize,
    /// Count of verified rewrite certificates.
    pub certificates_verified: usize,
    /// Count of Pass 1 FP stabilizations.
    pub fp_stabilizations: usize,
    /// Count of Pass 3 HMM marginals.
    pub hmm_marginals: usize,
    /// Count of Pass 4 multivariate eliminations.
    pub mv_eliminations: usize,
    /// Zero-based chain index executed by this worker.
    pub chain_index: u32,
    /// Warmup steps used (`None` for self-scheduled samplers such as Cascade).
    pub warmup: Option<usize>,
    /// Number of post-warmup draws in this chain.
    pub n_draws: usize,
    /// Number of constrained scalar parameters per draw (`param_names.len()`).
    pub n_params: usize,
    /// Root RNG seed shared across chains (substreamed by `chain_index`).
    pub seed: u64,
    /// Ordered constrained public parameter names (including Pass 3/4 reconstructed latents).
    pub param_names: Vec<String>,
    /// Per-chain sampling diagnostics.
    pub diagnostics: ChainWorkerDiagnostics,
}

/// Typed binary result for a single Web Worker chain (`sample_num_chain`).
///
/// Transfers flat row-major `[n_draws, n_params]` constrained draws directly as an owned JS
/// `Float64Array` (zero JSON encoding of draws, ready for `postMessage(..., [draws.buffer])`).
#[wasm_bindgen]
#[derive(Debug)]
pub struct ChainFitTypedResult {
    metadata_json: String,
    chain_index: u32,
    n_draws: usize,
    n_params: usize,
    param_names: Vec<String>,
    draws: Vec<f64>,
}

#[wasm_bindgen]
impl ChainFitTypedResult {
    /// Compact JSON metadata (`ChainFitMetadata`) including `param_names` and per-chain diagnostics.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn metadata_json(&self) -> String {
        self.metadata_json.clone()
    }

    /// Zero-based deterministic chain index.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn chain_index(&self) -> u32 {
        self.chain_index
    }

    /// Number of post-warmup draws in this chain.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// Number of constrained scalar parameters per draw.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.n_params
    }

    /// JSON array of ordered constrained public parameter names.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn param_names_json(&self) -> String {
        serde_json::to_string(&self.param_names).unwrap_or_else(|_| "[]".to_owned())
    }

    /// Owned JS `Float64Array` of flat row-major `[n_draws, n_params]` constrained draws.
    #[must_use]
    pub fn draws(&self) -> Vec<f64> {
        self.draws.clone()
    }

    /// Move the flat row-major `[n_draws, n_params]` constrained draws out as an owned JS
    /// `Float64Array` without an extra Rust-side clone (leaves the internal buffer empty).
    #[must_use]
    pub fn take_draws(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.draws)
    }
}

impl ChainFitTypedResult {
    /// Borrow the raw flat row-major `[n_draws, n_params]` constrained draw slice natively.
    #[must_use]
    pub fn draws_slice(&self) -> &[f64] {
        &self.draws
    }

    /// Borrow the compact JSON metadata string natively.
    #[must_use]
    pub fn metadata_json_str(&self) -> &str {
        &self.metadata_json
    }

    /// Borrow the ordered constrained parameter names natively.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }
}

#[derive(Serialize)]
struct CombinedFitResponse {
    model_name: String,
    sampler: String,
    model_hash: String,
    orig_dim: usize,
    reduced_dim: usize,
    total_params: usize,
    certificates_verified: usize,
    fp_stabilizations: usize,
    hmm_marginals: usize,
    mv_eliminations: usize,
    chains: usize,
    warmup: Option<usize>,
    draws: usize,
    divergences: usize,
    max_treedepth_hits: usize,
    n_evals: u64,
    total_draws: usize,
    wall_ms: Option<f64>,
    total_cpu_ms: Option<f64>,
    step_sizes: Vec<Option<f64>>,
    e_bfmi: Vec<Option<f64>>,
    max_rhat: Option<f64>,
    min_ess_bulk: Option<f64>,
    min_ess_tail: Option<f64>,
    param_names: Vec<String>,
    per_chain: Vec<ChainWorkerDiagnostics>,
    summaries: Vec<ParamSummaryJson>,
    chain_draws: Vec<ParamTraceJson>,
    chain_draws_truncated: bool,
    chain_draws_total_params: usize,
}

/// Fit metadata accepted by [`compute_predictive_checks_json`] / [`compute_predictive_checks`].
///
/// Accepts the exact JSON returned by [`combine_chain_fits_json`] (`chains`, `draws`,
/// `param_names`, `model_name`, `model_hash`, ...) as well as compact metadata using
/// `n_chains` / `n_draws` aliases.
#[derive(Deserialize)]
struct PredictiveChecksFitInput {
    #[serde(default)]
    model_name: Option<String>,
    #[serde(default)]
    model_hash: Option<String>,
    #[serde(alias = "n_chains")]
    chains: usize,
    #[serde(alias = "n_draws")]
    draws: usize,
    param_names: Vec<String>,
    #[serde(default)]
    warmup: Option<usize>,
    #[serde(default)]
    divergences: usize,
    #[serde(default)]
    orig_dim: Option<usize>,
    #[serde(default)]
    reduced_dim: Option<usize>,
    #[serde(default)]
    certificates_verified: usize,
}

#[derive(Serialize)]
struct PredictiveChecksResponse {
    posterior_predictive: PpcPayload,
    loo: LooPayload,
}

// ============================================================================
// Pure-Rust Core Implementations (Testable Natively Without JS)
// ============================================================================

/// Pure-Rust core for [`check_num`]: parses, lowers, and Pass-0 validates `.num` source.
#[must_use]
pub fn check_num_json(source: &str, model: Option<&str>) -> String {
    let resp = match compile_source(source, &ModuleRegistry::new(), model) {
        Ok(m) => {
            let params = m.vars.iter().filter(|v| v.kind == VarKind::Param).count();
            let data_vars = m.vars.iter().filter(|v| v.kind == VarKind::Data).count();
            let dims = m.dims.iter().map(|d| d.name.clone()).collect();
            CheckResponse {
                ok: true,
                stage: None,
                hash: Some(m.content_hash().to_hex()),
                model_name: Some(m.name.clone()),
                module: m.module.clone(),
                dims,
                params,
                data_vars,
                factors: m.factors.len(),
                emits: m.emits.len(),
                diagnostics: Vec::new(),
            }
        }
        Err(err) => {
            let (stage, diagnostics) = compile_error_diagnostics(&err);
            CheckResponse {
                ok: false,
                stage: Some(stage),
                hash: None,
                model_name: None,
                module: None,
                dims: Vec::new(),
                params: 0,
                data_vars: 0,
                factors: 0,
                emits: 0,
                diagnostics,
            }
        }
    };
    serde_json::to_string(&resp).unwrap_or_else(|e| {
        format!(
            "{{\"ok\":false,\"stage\":\"serialize\",\"diagnostics\":[{{\"kind\":\"SerializeError\",\"message\":\"{}\"}}]}}",
            escape_json(&e.to_string())
        )
    })
}

/// Pure-Rust core for [`format_num`]: canonically formats `.num` source text.
///
/// # Errors
/// Returns an error string if lexing or parsing fails.
pub fn format_num_str(source: &str) -> Result<String, String> {
    format_source(source).map_err(|e| e.to_string())
}

/// Pure-Rust core for [`explain_num`]: compiles a [`CompiledPlan`], verifies every emitted
/// certificate via [`CompiledPlan::replay_certificates`], and returns structured JSON.
///
/// # Errors
/// Returns an error string if compilation, data JSON parsing, or certificate replay fails.
pub fn explain_num_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    optimize: u8,
) -> Result<String, String> {
    let compiled_model = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| compile_error_message(&e))?;
    let bound = parse_data_json(data_json, &compiled_model)?;
    let plan = compile_plan_for_data(
        &compiled_model,
        CompileOptions {
            optimize,
            certified: true,
            ..CompileOptions::default()
        },
        Some(&bound),
    )
    .map_err(|e| e.to_string())?;

    let proven = verify_all_certificates(&plan)?;
    let certificates_verified = proven.len();
    let orig_dim =
        checked_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes)?;
    let reduced_dim = checked_count_sampling_coords(&plan, &bound.dim_sizes)?;
    let explain_text = with_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim);
    let model_hash = plan.model_hash.to_hex();
    let mermaid = render_mermaid_graph(&plan, orig_dim, reduced_dim);
    let receipt = build_verification_receipt(&compiled_model.name, &model_hash, proven, &plan);
    let decisions = build_decision_list(&plan);

    let resp = ExplainResponse {
        model_name: compiled_model.name,
        model_hash,
        optimize,
        orig_dim,
        reduced_dim,
        certificates_verified,
        fp_stabilizations: plan.fp_stabilizations.len(),
        hmm_marginals: plan.hmm_marginals.len(),
        eliminations: plan.eliminations.len(),
        mv_eliminations: plan.mv_eliminations.len(),
        non_centerings: plan.non_centerings.len(),
        explain_text,
        mermaid,
        receipt,
        decisions,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Pure-Rust core for [`import_stan_to_num`]: translates Stan/`brms` source to canonical `.num`.
///
/// # Errors
/// Returns an error string if Stan parsing, unsupported constructs, or `.num` lowering fails.
pub fn import_stan_to_num_json(
    stan_source: &str,
    module_name: Option<&str>,
    model_name: Option<&str>,
) -> Result<String, String> {
    let entry_name = model_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("imported_model");
    let module = module_name.map(str::trim).filter(|s| !s.is_empty());
    let imported = import_stan(stan_source, entry_name, module).map_err(|e| e.to_string())?;

    let resp = StanImportResponse {
        num_source: imported.num_source,
        model_hash: imported.model.content_hash().to_hex(),
        warnings: imported.warnings,
        evidence: imported.evidence,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

fn validate_sampling_counts(chains: usize, warmup: usize, draws: usize) -> Result<(), String> {
    if chains == 0 {
        return Err("n_chains must be >= 1".to_owned());
    }
    if draws == 0 {
        return Err("n_draws must be >= 1".to_owned());
    }
    if u32::try_from(chains).is_err() {
        return Err(format!(
            "n_chains ({chains}) exceeds u32 chain identifier limit"
        ));
    }
    if warmup > SAFE_MAX_WARMUP_STEPS {
        return Err(format!(
            "warmup ({warmup}) exceeds safe per-chain iteration bound ({SAFE_MAX_WARMUP_STEPS})"
        ));
    }
    if warmup.checked_add(draws).is_none() {
        return Err(format!(
            "sampling step count overflow: warmup ({warmup}) + draws ({draws})"
        ));
    }
    if chains.checked_mul(draws).is_none() {
        return Err(format!(
            "total draw count overflow: chains ({chains}) * draws ({draws})"
        ));
    }
    Ok(())
}

fn validate_draw_buffer_bounds(
    chains: usize,
    draws: usize,
    n_params: usize,
) -> Result<usize, String> {
    let total_draws = chains
        .checked_mul(draws)
        .ok_or_else(|| format!("total draw count overflow: chains ({chains}) * draws ({draws})"))?;
    let width = n_params.max(1);
    let total_cells = total_draws.checked_mul(width).ok_or_else(|| {
        format!("draw buffer size overflow: total_draws ({total_draws}) * params ({n_params})")
    })?;
    let bytes = total_cells
        .checked_mul(core::mem::size_of::<f64>())
        .ok_or_else(|| {
            format!("draw buffer byte count overflow: cells ({total_cells}) * 8 bytes")
        })?;
    if bytes > SAFE_MAX_DRAW_BUFFER_BYTES {
        return Err(format!(
            "requested draw buffer ({bytes} bytes for {chains} chains x {draws} draws x {n_params} params) \
             exceeds safe WASM linear-memory limit ({SAFE_MAX_DRAW_BUFFER_BYTES} bytes)"
        ));
    }
    Ok(bytes)
}

/// Pure-Rust core for [`estimate_fit_resources`]: compiles model structure and estimates
/// draw-buffer memory, parameter count, and warning tier for the browser UI indicator.
///
/// # Errors
/// Returns an error string on invalid/overflowing counts, model compile errors, or data JSON errors.
#[allow(clippy::too_many_lines)]
pub fn estimate_fit_resources_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    n_chains: usize,
    n_draws: usize,
    warmup: usize,
) -> Result<String, String> {
    if n_chains == 0 {
        return Err("n_chains must be >= 1".to_owned());
    }
    if n_draws == 0 {
        return Err("n_draws must be >= 1".to_owned());
    }
    let chains_u64 = u64::try_from(n_chains).map_err(|_| "n_chains overflow".to_owned())?;
    let draws_u64 = u64::try_from(n_draws).map_err(|_| "n_draws overflow".to_owned())?;
    let warmup_u64 = u64::try_from(warmup).map_err(|_| "warmup overflow".to_owned())?;
    let total_draws = chains_u64
        .checked_mul(draws_u64)
        .ok_or_else(|| format!("total draws overflow: {n_chains} * {n_draws}"))?;
    let steps_per_chain = warmup_u64
        .checked_add(draws_u64)
        .ok_or_else(|| format!("steps per chain overflow: {warmup} + {n_draws}"))?;
    let estimated_total_steps = chains_u64
        .checked_mul(steps_per_chain)
        .ok_or_else(|| format!("total steps overflow: {n_chains} * ({warmup} + {n_draws})"))?;

    let compiled_model = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| compile_error_message(&e))?;
    let bound = parse_data_json(data_json, &compiled_model)?;
    let plan = compile_plan_for_data(&compiled_model, CompileOptions::default(), Some(&bound))
        .map_err(|e| e.to_string())?;
    let orig_dim =
        checked_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes)?;
    let reduced_dim = checked_count_sampling_coords(&plan, &bound.dim_sizes)?;
    let model_hash = plan.model_hash.to_hex();

    let param_count_u64 = u64::try_from(orig_dim).map_err(|_| "param_count overflow".to_owned())?;
    let effective_width_u64 = param_count_u64.max(1);
    let per_chain_buffer_bytes = draws_u64
        .checked_mul(param_count_u64)
        .and_then(|c| c.checked_mul(8))
        .ok_or_else(|| "per-chain draw buffer bytes overflow".to_owned())?;
    let draw_buffer_bytes = total_draws
        .checked_mul(param_count_u64)
        .and_then(|c| c.checked_mul(8))
        .ok_or_else(|| "total draw buffer bytes overflow".to_owned())?;
    let bounded_buffer_bytes = total_draws
        .checked_mul(effective_width_u64)
        .and_then(|c| c.checked_mul(8))
        .ok_or_else(|| "draw buffer bound bytes overflow".to_owned())?;
    let index_cols_bytes = total_draws
        .checked_mul(8)
        .ok_or_else(|| "estimated Arrow index column bytes overflow".to_owned())?;
    let arrow_bundle_bytes_est = draw_buffer_bytes
        .checked_add(index_cols_bytes)
        .and_then(|b| b.checked_add(4096))
        .ok_or_else(|| "estimated Arrow bundle bytes overflow".to_owned())?;

    let within_safe_bounds = bounded_buffer_bytes <= SAFE_MAX_DRAW_BUFFER_BYTES as u64
        && warmup <= SAFE_MAX_WARMUP_STEPS
        && u32::try_from(n_chains).is_ok();
    let compute_work = estimated_total_steps.saturating_mul(reduced_dim.max(1) as u64);

    let (warning_tier, warning_message) = if !within_safe_bounds {
        (
            "critical",
            Some(format!(
                "Requested configuration ({bounded_buffer_bytes} bytes effective buffer) exceeds safe WASM memory or \
                 iteration bounds; reduce draws, chains, or parameter count."
            )),
        )
    } else if bounded_buffer_bytes >= ESTIMATE_CRITICAL_BYTES {
        (
            "critical",
            Some(format!(
                "Very large browser fit (~{} MiB draw buffer); may approach browser tab memory limits.",
                bounded_buffer_bytes / (1024 * 1024)
            )),
        )
    } else if bounded_buffer_bytes >= ESTIMATE_HIGH_BYTES || compute_work >= ESTIMATE_HIGH_WORK {
        (
            "high",
            Some(format!(
                "Large browser workload (~{} MiB draw buffer, {estimated_total_steps} total steps \
                 in {reduced_dim}D reduced space); multi-worker execution recommended.",
                bounded_buffer_bytes / (1024 * 1024)
            )),
        )
    } else if bounded_buffer_bytes >= ESTIMATE_CAUTION_BYTES
        || compute_work >= ESTIMATE_CAUTION_WORK
    {
        (
            "caution",
            Some(format!(
                "Moderate browser workload (~{} MiB draw buffer, {estimated_total_steps} total steps).",
                bounded_buffer_bytes / (1024 * 1024)
            )),
        )
    } else {
        ("ok", None)
    };

    let resp = ResourceEstimateResponse {
        model_name: compiled_model.name,
        model_hash,
        param_count: orig_dim,
        orig_dim,
        reduced_dim,
        n_chains,
        n_draws,
        warmup,
        total_draws,
        draw_buffer_bytes,
        per_chain_buffer_bytes,
        arrow_bundle_bytes_est,
        estimated_total_steps,
        within_safe_bounds,
        warning_tier,
        warning_message,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Pure-Rust core for [`sample_num`]: compiles [`ReducedPosterior`], verifies all emitted
/// certificates, runs `sampler` (`None` = NUTS; see [`Sampler`]) sequentially, reconstructs
/// full-space draws, and summarizes parameters with `rank_split_rhat` and `bulk_tail_ess`.
///
/// # Errors
/// Returns an error string if sampling counts are invalid/overflowing, compilation, data binding,
/// certificate verification, sampler execution, or draw reconstruction fails, or if `sampler` is unknown.
#[allow(clippy::too_many_arguments)]
pub fn sample_num_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    sampler: Option<&str>,
) -> Result<String, String> {
    let sampler = Sampler::parse(sampler)?;
    validate_sampling_counts(chains, warmup, draws)?;
    let n_chains = chains;
    let n_warmup = warmup;
    let n_draws = draws;

    let compiled_model = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| compile_error_message(&e))?;
    let bound = parse_data_json(data_json, &compiled_model)?;
    let plan = compile_plan_for_data(&compiled_model, CompileOptions::default(), Some(&bound))
        .map_err(|e| e.to_string())?;

    let certificates_verified = verify_all_certificates(&plan)?.len();
    let fp_stabilizations = plan.fp_stabilizations.len();
    let hmm_marginals = plan.hmm_marginals.len();
    let mv_eliminations = plan.mv_eliminations.len();
    let orig_dim =
        checked_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes)?;
    validate_draw_buffer_bounds(n_chains, n_draws, orig_dim)?;
    let model_hash = plan.model_hash.to_hex();
    let posterior = ReducedPosterior::bind(plan, &bound)?;
    let reduced_dim = posterior.layout().total_dim;

    let raw = sampler.run(
        &posterior,
        &compiled_model.name,
        n_chains,
        n_warmup,
        n_draws,
        seed,
    )?;
    let out_chains = raw.chains.len();
    let out_draws = raw.chains.first().map_or(0, Vec::len);
    if out_draws == 0 || raw.chains.iter().any(|chain| chain.len() != out_draws) {
        return Err(format!(
            "{} returned empty or unequal chains",
            sampler.label()
        ));
    }
    let total_draws = out_chains * out_draws;

    let mut reconstructed = Vec::with_capacity(total_draws);
    for (c, chain) in raw.chains.iter().enumerate() {
        let chain_id = u32::try_from(c).map_err(|e| e.to_string())?;
        for (d, q) in chain.iter().enumerate() {
            let draw_seed = reconstruction_seed(seed, chain_id, d as u64);
            reconstructed.push(posterior.reconstruct(q, draw_seed)?);
        }
    }

    let summaries = build_summaries(&posterior, &reconstructed, out_chains, out_draws, orig_dim);
    let (chain_draws, chain_draws_truncated, chain_draws_total_params) =
        build_chain_draws(&posterior, &reconstructed, out_chains, out_draws);
    let ppc = build_ppc_payload(
        source,
        &compiled_model,
        &model_hash,
        &bound,
        &reconstructed,
        orig_dim,
        reduced_dim,
        certificates_verified,
        n_warmup,
        raw.divergences,
        seed,
    );
    let loo = build_loo_payload(
        source,
        &compiled_model,
        &model_hash,
        &bound,
        &reconstructed,
        orig_dim,
        reduced_dim,
        certificates_verified,
        n_warmup,
        raw.divergences,
    );

    let resp = SampleResponse {
        model_name: compiled_model.name,
        sampler: sampler.id(),
        model_hash,
        orig_dim,
        reduced_dim,
        total_params: orig_dim,
        certificates_verified,
        fp_stabilizations,
        hmm_marginals,
        mv_eliminations,
        chains: out_chains,
        warmup: sampler.uses_warmup().then_some(n_warmup),
        draws: out_draws,
        divergences: raw.divergences,
        total_draws,
        wall_ms: None,
        summaries,
        chain_draws,
        chain_draws_truncated,
        chain_draws_total_params,
        ppc,
        loo,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Pure-Rust core for [`sample_num_chain`]: runs a single deterministic chain (`chain_index`)
/// suitable for a 1-worker-per-chain browser Web Worker pool.
///
/// Returns a [`ChainFitTypedResult`] carrying flat row-major `[n_draws, n_params]` constrained
/// draws (including Pass 3/4 reconstructed latents via `ordered_public_params`) and compact
/// per-chain metadata/diagnostics JSON.
///
/// # Errors
/// Returns an error string on invalid counts, compilation, data binding, certificate verification,
/// sampler execution, or draw reconstruction failure.
#[allow(clippy::too_many_arguments)]
pub fn sample_num_chain_typed(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    chain_index: u32,
    warmup: usize,
    draws: usize,
    seed: u64,
    sampler: Option<&str>,
) -> Result<ChainFitTypedResult, String> {
    sample_num_chain_typed_with_nuts_config(
        source,
        data_json,
        model,
        chain_index,
        warmup,
        draws,
        seed,
        sampler,
        &NutsConfig::default(),
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn sample_num_chain_typed_with_nuts_config(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    chain_index: u32,
    warmup: usize,
    draws: usize,
    seed: u64,
    sampler: Option<&str>,
    nuts_config: &NutsConfig,
) -> Result<ChainFitTypedResult, String> {
    let sampler = Sampler::parse(sampler)?;
    validate_sampling_counts(1, warmup, draws)?;

    let compiled_model = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| compile_error_message(&e))?;
    let bound = parse_data_json(data_json, &compiled_model)?;
    let plan = compile_plan_for_data(&compiled_model, CompileOptions::default(), Some(&bound))
        .map_err(|e| e.to_string())?;

    let certificates_verified = verify_all_certificates(&plan)?.len();
    let fp_stabilizations = plan.fp_stabilizations.len();
    let hmm_marginals = plan.hmm_marginals.len();
    let mv_eliminations = plan.mv_eliminations.len();
    let orig_dim =
        checked_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes)?;
    validate_draw_buffer_bounds(1, draws, orig_dim)?;

    let model_hash = plan.model_hash.to_hex();
    let posterior = ReducedPosterior::bind(plan, &bound)?;
    let reduced_dim = posterior.layout().total_dim;

    let raw = sampler.run_single_chain_with_nuts_config(
        &posterior,
        &compiled_model.name,
        chain_index,
        warmup,
        draws,
        seed,
        nuts_config,
    )?;
    let out_draws = raw.draws.len();
    if out_draws == 0 {
        return Err(format!(
            "{} returned 0 draws for chain {chain_index}",
            sampler.label()
        ));
    }

    let mut reconstructed = Vec::with_capacity(out_draws);
    for (d, q) in raw.draws.iter().enumerate() {
        let draw_seed = reconstruction_seed(seed, chain_index, d as u64);
        reconstructed.push(posterior.reconstruct(q, draw_seed)?);
    }

    let first = reconstructed
        .first()
        .ok_or_else(|| "no reconstructed draws available".to_owned())?;
    let ordered_vars = ordered_public_params(posterior.plan(), first);
    let mut param_names = Vec::new();
    for &(var_name, len) in &ordered_vars {
        if len == 1 {
            param_names.push(var_name.to_owned());
        } else {
            for k in 0..len {
                param_names.push(format!("{var_name}[{k}]"));
            }
        }
    }
    let n_params = param_names.len();
    let total_cells = out_draws
        .checked_mul(n_params)
        .ok_or_else(|| "single-chain flat draw buffer size overflow".to_owned())?;
    let mut flat_draws = Vec::with_capacity(total_cells);
    for (d, draw) in reconstructed.iter().enumerate() {
        for &(var_name, expected_len) in &ordered_vars {
            let vals = draw
                .values
                .get(var_name)
                .ok_or_else(|| format!("draw {d} missing reconstructed variable `{var_name}`"))?;
            if vals.len() != expected_len {
                return Err(format!(
                    "draw {d} variable `{var_name}` expected length {expected_len}, got {}",
                    vals.len()
                ));
            }
            flat_draws.extend_from_slice(vals);
        }
    }

    let diagnostics = ChainWorkerDiagnostics {
        chain_index,
        divergences: raw.divergences,
        max_treedepth_hits: raw.max_treedepth_hits,
        n_evals: raw.n_evals,
        wall_ms: None,
        step_size: raw.step_size,
        e_bfmi: raw.e_bfmi,
    };
    let metadata = ChainFitMetadata {
        model_name: compiled_model.name,
        sampler: sampler.id().to_owned(),
        model_hash,
        orig_dim,
        reduced_dim,
        total_params: orig_dim,
        certificates_verified,
        fp_stabilizations,
        hmm_marginals,
        mv_eliminations,
        chain_index,
        warmup: sampler.uses_warmup().then_some(warmup),
        n_draws: out_draws,
        n_params,
        seed,
        param_names: param_names.clone(),
        diagnostics,
    };
    let metadata_json = serde_json::to_string(&metadata).map_err(|e| e.to_string())?;
    Ok(ChainFitTypedResult {
        metadata_json,
        chain_index,
        n_draws: out_draws,
        n_params,
        param_names,
        draws: flat_draws,
    })
}

/// Pure-Rust core for [`combine_chain_fits`]: combines flat `[n_chains, n_draws, n_params]`
/// draw buffers and per-chain [`ChainFitMetadata`] JSON from `C` independent Web Workers into
/// full multi-chain Vehtari split-$\hat{R}$, bulk/tail ESS, MCSE, quantiles, summaries,
/// bounded trace draws, and combined diagnostics matching multi-chain [`sample_num_json`].
///
/// # Errors
/// Returns an error string if metadata JSON is invalid, chains disagree on shape/model/params,
/// or `flat_draws.len()` does not equal `n_chains * n_draws * n_params`.
#[allow(clippy::too_many_lines)]
pub fn combine_chain_fits_json(
    flat_draws: &[f64],
    chain_metadata_json: &str,
) -> Result<String, String> {
    let metas: Vec<ChainFitMetadata> = serde_json::from_str(chain_metadata_json)
        .map_err(|e| format!("invalid chain metadata JSON: {e}"))?;
    if metas.is_empty() {
        return Err("combine_chain_fits requires at least 1 chain".to_owned());
    }
    let first = &metas[0];
    let n_chains = metas.len();
    let n_draws = first.n_draws;
    let n_params = first.param_names.len();
    if n_draws == 0 {
        return Err("chain metadata has n_draws == 0".to_owned());
    }
    if first.n_params != n_params {
        return Err(format!(
            "chain 0 metadata mismatch: n_params={} != param_names.len()={n_params}",
            first.n_params
        ));
    }

    let mut seen_chain_indices = BTreeSet::new();
    for (idx, m) in metas.iter().enumerate() {
        if m.diagnostics.chain_index != m.chain_index {
            return Err(format!(
                "chain {idx} has inconsistent chain_index ({}) vs diagnostics.chain_index ({})",
                m.chain_index, m.diagnostics.chain_index
            ));
        }
        if !seen_chain_indices.insert(m.chain_index) {
            return Err(format!(
                "duplicate chain_index {} across worker chain inputs (at position {idx})",
                m.chain_index
            ));
        }
        if idx == 0 {
            continue;
        }
        if m.model_hash != first.model_hash {
            return Err(format!(
                "chain {idx} model_hash `{}` does not match chain 0 `{}`",
                m.model_hash, first.model_hash
            ));
        }
        if m.model_name != first.model_name {
            return Err(format!(
                "chain {idx} model_name `{}` does not match chain 0 `{}`",
                m.model_name, first.model_name
            ));
        }
        if m.sampler != first.sampler {
            return Err(format!(
                "chain {idx} sampler `{}` does not match chain 0 `{}`",
                m.sampler, first.sampler
            ));
        }
        if m.n_draws != n_draws {
            return Err(format!(
                "chain {idx} n_draws ({}) does not match chain 0 ({n_draws})",
                m.n_draws
            ));
        }
        if m.n_params != n_params || m.param_names != first.param_names {
            return Err(format!(
                "chain {idx} parameter layout does not match chain 0"
            ));
        }
    }

    validate_draw_buffer_bounds(n_chains, n_draws, n_params)?;

    let total_draws = n_chains
        .checked_mul(n_draws)
        .ok_or_else(|| "combined total_draws overflow".to_owned())?;
    let expected_len = total_draws
        .checked_mul(n_params)
        .ok_or_else(|| "combined draw buffer length overflow".to_owned())?;
    if flat_draws.len() != expected_len {
        return Err(format!(
            "flat_draws length mismatch: expected {expected_len} ({n_chains} chains x {n_draws} draws x {n_params} params), got {}",
            flat_draws.len()
        ));
    }

    if let Some((pos, &bad)) = flat_draws.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        let chain_stride = n_draws * n_params;
        let c = pos / chain_stride;
        let rem = pos % chain_stride;
        let d = rem / n_params;
        let p = rem % n_params;
        let param = first.param_names.get(p).map_or("?", String::as_str);
        return Err(format!(
            "non-finite draw value ({bad}) in chain {c} (chain_index {}), draw {d}, parameter `{param}`",
            metas[c].chain_index
        ));
    }

    let mut param_buf = vec![0.0_f64; total_draws];
    let mut summaries = Vec::with_capacity(n_params);
    let chain_stride = n_draws * n_params;
    for (p, name) in first.param_names.iter().enumerate() {
        for c in 0..n_chains {
            let chain_base = c * chain_stride;
            let dst_base = c * n_draws;
            for d in 0..n_draws {
                param_buf[dst_base + d] = flat_draws[chain_base + d * n_params + p];
            }
        }
        summaries.push(summarize_chains(name, &param_buf, n_chains, n_draws));
    }

    let max_draws_per_chain =
        (MAX_TRACE_DRAWS_PER_PARAM / n_chains.max(1)).clamp(1, MAX_TRACE_DRAWS_PER_CHAIN);
    let draw_indices = evenly_strided_indices(n_draws, max_draws_per_chain);
    let draws_subsampled = draw_indices.len() < n_draws;
    let trace_param_count = n_params.min(MAX_TRACE_PARAMS);
    let mut chain_draws = Vec::with_capacity(trace_param_count);
    for (p, name) in first.param_names.iter().enumerate().take(trace_param_count) {
        let mut chains_vec = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            let chain_base = c * chain_stride;
            let mut vals = Vec::with_capacity(draw_indices.len());
            for &d in &draw_indices {
                vals.push(flat_draws[chain_base + d * n_params + p]);
            }
            chains_vec.push(vals);
        }
        chain_draws.push(ParamTraceJson {
            name: name.clone(),
            chains: chains_vec,
        });
    }
    let chain_draws_truncated = n_params > MAX_TRACE_PARAMS || draws_subsampled;

    let mut divergences = 0usize;
    let mut max_treedepth_hits = 0usize;
    let mut n_evals = 0u64;
    let mut wall_ms: Option<f64> = None;
    let mut total_cpu_ms: Option<f64> = None;
    let mut step_sizes = Vec::with_capacity(n_chains);
    let mut e_bfmi = Vec::with_capacity(n_chains);
    let mut per_chain = Vec::with_capacity(n_chains);

    for m in &metas {
        let diag = &m.diagnostics;
        divergences = divergences.checked_add(diag.divergences).ok_or_else(|| {
            format!(
                "combined divergences overflow at chain_index {}",
                m.chain_index
            )
        })?;
        max_treedepth_hits = max_treedepth_hits
            .checked_add(diag.max_treedepth_hits)
            .ok_or_else(|| {
                format!(
                    "combined max_treedepth_hits overflow at chain_index {}",
                    m.chain_index
                )
            })?;
        n_evals = n_evals.saturating_add(diag.n_evals);
        if let Some(ms) = diag.wall_ms
            && ms.is_finite()
        {
            wall_ms = Some(wall_ms.map_or(ms, |cur| cur.max(ms)));
            total_cpu_ms = Some(total_cpu_ms.map_or(ms, |cur| cur + ms));
        }
        step_sizes.push(diag.step_size);
        e_bfmi.push(diag.e_bfmi);
        per_chain.push(diag.clone());
    }

    let max_rhat = summaries.iter().filter_map(|s| s.rhat).reduce(f64::max);
    let min_ess_bulk = summaries
        .iter()
        .map(|s| s.ess_bulk)
        .filter(|v| v.is_finite() && *v > 0.0)
        .reduce(f64::min);
    let min_ess_tail = summaries
        .iter()
        .map(|s| s.ess_tail)
        .filter(|v| v.is_finite() && *v > 0.0)
        .reduce(f64::min);

    let resp = CombinedFitResponse {
        model_name: first.model_name.clone(),
        sampler: first.sampler.clone(),
        model_hash: first.model_hash.clone(),
        orig_dim: first.orig_dim,
        reduced_dim: first.reduced_dim,
        total_params: first.total_params,
        certificates_verified: first.certificates_verified,
        fp_stabilizations: first.fp_stabilizations,
        hmm_marginals: first.hmm_marginals,
        mv_eliminations: first.mv_eliminations,
        chains: n_chains,
        warmup: first.warmup,
        draws: n_draws,
        divergences,
        max_treedepth_hits,
        n_evals,
        total_draws,
        wall_ms,
        total_cpu_ms,
        step_sizes,
        e_bfmi,
        max_rhat,
        min_ess_bulk,
        min_ess_tail,
        param_names: first.param_names.clone(),
        per_chain,
        summaries,
        chain_draws,
        chain_draws_truncated,
        chain_draws_total_params: n_params,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Pure-Rust core for [`compute_predictive_checks`]: computes exact posterior predictive checks
/// (`posterior_predictive`) and PSIS-LOO/WAIC (`loo`) directly from already-combined multi-chain
/// flat draws (`[n_chains, n_draws, n_params]`) and fit metadata JSON (accepting the exact schema
/// returned by [`combine_chain_fits_json`] as well as `{ n_chains, n_draws, param_names }`).
///
/// Uses the exact same `numenomics-lower` PPC and PSIS-LOO routines, striding budgets, and RNG
/// seeding as [`sample_num_json`], avoiding any second sampling pass or provenance divergence.
///
/// # Errors
/// Returns an error string if `fit_json` is malformed, dimensions are zero/overflow/exceed safe
/// WASM memory bounds, `flat_draws.len()` mismatches `n_chains * n_draws * param_names.len()`,
/// any draw is non-finite (`NaN`/`±Inf`), model compilation or data binding fails, `model_hash`
/// mismatches, or `param_names` contains missing, duplicate, or unknown parameters.
#[allow(clippy::too_many_lines)]
pub fn compute_predictive_checks_json(
    source: &str,
    data_json: &str,
    fit_json: &str,
    flat_draws: &[f64],
    seed: u64,
) -> Result<String, String> {
    let fit_input: PredictiveChecksFitInput =
        serde_json::from_str(fit_json).map_err(|e| format!("invalid fit metadata JSON: {e}"))?;
    if fit_input.chains == 0 {
        return Err("n_chains must be >= 1".to_owned());
    }
    if fit_input.draws == 0 {
        return Err("n_draws must be >= 1".to_owned());
    }
    if fit_input.param_names.is_empty() {
        return Err("param_names must be non-empty".to_owned());
    }
    let n_params = fit_input.param_names.len();
    validate_draw_buffer_bounds(fit_input.chains, fit_input.draws, n_params)?;

    let total_draws = fit_input
        .chains
        .checked_mul(fit_input.draws)
        .ok_or_else(|| {
            format!(
                "total draw count overflow: chains ({}) * draws ({})",
                fit_input.chains, fit_input.draws
            )
        })?;
    let expected_len = total_draws.checked_mul(n_params).ok_or_else(|| {
        format!("flat_draws length overflow: total_draws ({total_draws}) * n_params ({n_params})")
    })?;
    if flat_draws.len() != expected_len {
        return Err(format!(
            "flat_draws length mismatch: expected {expected_len} ({} chains x {} draws x {n_params} params), got {}",
            fit_input.chains,
            fit_input.draws,
            flat_draws.len()
        ));
    }

    let mut provided_index: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, name) in fit_input.param_names.iter().enumerate() {
        if provided_index.insert(name.as_str(), idx).is_some() {
            return Err(format!("duplicate parameter name `{name}` in fit metadata"));
        }
    }

    if let Some((pos, &bad)) = flat_draws.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        let chain_stride = fit_input.draws * n_params;
        let c = pos / chain_stride;
        let rem = pos % chain_stride;
        let d = rem / n_params;
        let p = rem % n_params;
        let param = fit_input.param_names.get(p).map_or("?", String::as_str);
        return Err(format!(
            "non-finite draw value ({bad}) in chain {c}, draw {d}, parameter `{param}`"
        ));
    }

    let model_opt = fit_input
        .model_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let compiled_model = compile_source(source, &ModuleRegistry::new(), model_opt)
        .map_err(|e| compile_error_message(&e))?;
    let mut bound = parse_data_json(data_json, &compiled_model)?;
    populate_inferred_dynamic_dims(&compiled_model, &mut bound);
    let model_hash = compiled_model.content_hash().to_hex();
    if let Some(ref provided_hash) = fit_input.model_hash
        && !provided_hash.is_empty()
        && *provided_hash != model_hash
    {
        return Err(format!(
            "fit metadata model_hash `{provided_hash}` does not match compiled model `{}` (`{model_hash}`)",
            compiled_model.name
        ));
    }

    let expected_param_names = expected_model_param_names(&compiled_model, &bound, n_params)?;
    let expected_set: BTreeSet<&str> = expected_param_names.iter().map(String::as_str).collect();
    for name in &fit_input.param_names {
        if !expected_set.contains(name.as_str()) {
            return Err(format!(
                "unknown parameter `{name}` in fit metadata for model `{}`",
                compiled_model.name
            ));
        }
    }
    let mut col_map = Vec::with_capacity(expected_param_names.len());
    for name in &expected_param_names {
        let Some(&col_idx) = provided_index.get(name.as_str()) else {
            return Err(format!(
                "missing required parameter `{name}` in fit metadata for model `{}`",
                compiled_model.name
            ));
        };
        col_map.push(col_idx);
    }

    validate_flat_draws_supports(
        &compiled_model,
        &bound,
        flat_draws,
        fit_input.chains,
        fit_input.draws,
        n_params,
        &col_map,
    )?;

    let orig_dim = fit_input.orig_dim.unwrap_or(expected_param_names.len());
    let reduced_dim = fit_input.reduced_dim.unwrap_or(orig_dim);
    let warmup = fit_input.warmup.unwrap_or(0);
    let make_fit = |max_draws: usize| -> Result<NumFit, String> {
        Ok(build_in_memory_fit_from_flat(
            source,
            &compiled_model,
            &model_hash,
            &bound,
            flat_draws,
            total_draws,
            n_params,
            &expected_param_names,
            &col_map,
            orig_dim,
            reduced_dim,
            fit_input.certificates_verified,
            warmup,
            fit_input.divergences,
            max_draws,
        ))
    };

    let posterior_predictive = build_ppc_payload_with_fit(&compiled_model, &bound, seed, make_fit);
    let loo = build_loo_payload_with_fit(&compiled_model, &bound, total_draws, make_fit);

    let resp = PredictiveChecksResponse {
        posterior_predictive,
        loo,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Pure-Rust core for [`prior_predictive_num`]: runs `numenomics_lower::PriorPredictive`
/// forward simulation `n_draws` times (clamped to `1..=200`) and returns observed data
/// arrays alongside simulated prior-predictive quantiles (`q05`, `q25`, `q50`, `q75`, `q95`)
/// and up to 40 sample draw curves for ECDF/overlay plots.
///
/// # Errors
/// Returns an error string if compilation, data binding, or forward simulation fails,
/// or if the model has no `observe` likelihood factors.
pub fn prior_predictive_num_json(
    source: &str,
    data_json: &str,
    model: Option<&str>,
    n_draws: usize,
    seed: u64,
) -> Result<String, String> {
    let compiled_model = compile_source(source, &ModuleRegistry::new(), model)
        .map_err(|e| compile_error_message(&e))?;
    let bound = parse_data_json(data_json, &compiled_model)?;
    let n_draws = n_draws.clamp(1, MAX_PRIOR_PREDICTIVE_DRAWS);
    let ref_data = DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    };

    let mut sim_by_obs: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    for draw_idx in 0..n_draws {
        let sample = PriorPredictive.sample(
            &compiled_model,
            &ref_data,
            seed.wrapping_add(draw_idx as u64),
        )?;
        for (name, values) in sample.y_sim {
            sim_by_obs.entry(name).or_default().push(values);
        }
    }

    if sim_by_obs.is_empty() {
        return Err(format!(
            "model `{}` has no `observe` likelihood factors for prior predictive simulation",
            compiled_model.name
        ));
    }

    let observables = sim_by_obs
        .into_iter()
        .map(|(name, sim_draws)| {
            let observed = extract_observed_data(&bound, &name);
            summarize_predictive_observable(name, observed, &sim_draws)
        })
        .collect();

    let resp = PriorPredictiveResponse {
        model_name: compiled_model.name.clone(),
        model_hash: compiled_model.content_hash().to_hex(),
        n_draws,
        seed,
        observables,
    };
    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

// ============================================================================
// Exported `wasm-bindgen` Entry Points
// ============================================================================

/// Parses, lowers, and Pass-0 validates a `.num` model, returning compact JSON including
/// canonical SHA-256 hash and any structured diagnostics (such as `N30` counterexamples).
#[wasm_bindgen]
#[must_use]
#[allow(clippy::needless_pass_by_value)]
pub fn check_num(source: &str, model: Option<String>) -> String {
    check_num_json(source, model.as_deref())
}

/// Canonically formats `.num` source text using `numenomics_syntax::format_source`.
///
/// # Errors
/// Returns a `JsValue` error string if lexing or parsing fails.
#[wasm_bindgen]
pub fn format_num(source: &str) -> Result<String, JsValue> {
    format_num_str(source).map_err(|e| JsValue::from_str(&e))
}

/// Compiles a `.num` model through Passes `0..=optimize`, verifies every emitted rewrite
/// certificate via `numenomics_cert::verify_certificate`, and returns compact JSON.
///
/// # Errors
/// Returns a `JsValue` error string on compile, data JSON, or certificate replay failure.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value)]
pub fn explain_num(
    source: &str,
    data_json: &str,
    model: Option<String>,
    optimize: u8,
) -> Result<String, JsValue> {
    explain_num_json(source, data_json, model.as_deref(), optimize)
        .map_err(|e| JsValue::from_str(&e))
}

/// Translates a supported Stan / `brms` model directly into canonical `.num` source and
/// returns compact JSON containing `num_source`, `model_hash`, `warnings`, and `evidence`.
///
/// # Errors
/// Returns a `JsValue` error string on parse errors, unsupported constructs, or lowering errors.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value)]
pub fn import_stan_to_num(
    stan_source: &str,
    module_name: Option<String>,
    model_name: Option<String>,
) -> Result<String, JsValue> {
    import_stan_to_num_json(stan_source, module_name.as_deref(), model_name.as_deref())
        .map_err(|e| JsValue::from_str(&e))
}

/// Lists the samplers accepted by [`sample_num`] as JSON
/// `[{id, label, description, uses_warmup}]`.
#[wasm_bindgen]
#[must_use]
pub fn list_samplers() -> String {
    let list = Sampler::ALL.map(|s| {
        serde_json::json!({
            "id": s.id(),
            "label": s.label(),
            "description": s.description(),
            "uses_warmup": s.uses_warmup(),
        })
    });
    Value::from(list.to_vec()).to_string()
}

/// Runs deterministic prior predictive forward simulation (`numenomics_lower::PriorPredictive`)
/// in-browser (clamped to `1..=200` draws) and returns compact JSON containing observed data
/// arrays alongside simulated prior-predictive quantiles (`q05`, `q25`, `q50`, `q75`, `q95`)
/// and up to 40 sample draw curves.
///
/// # Errors
/// Returns a `JsValue` error string on compile, data binding, or simulation failures.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value)]
pub fn prior_predictive_num(
    source: &str,
    data_json: &str,
    model: Option<String>,
    n_draws: usize,
    seed: u64,
) -> Result<String, JsValue> {
    prior_predictive_num_json(source, data_json, model.as_deref(), n_draws, seed)
        .map_err(|e| JsValue::from_str(&e))
}

/// Estimates draw-buffer memory bytes, parameter count, and warning tier for a `.num` fit
/// without running sampling, powering the browser UI's memory/runtime indicator.
///
/// # Errors
/// Returns a `JsValue` error string on invalid counts (`0` or overflow), compile errors, or bad data JSON.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value)]
pub fn estimate_fit_resources(
    model_src: &str,
    data_json: &str,
    n_chains: usize,
    n_draws: usize,
    warmup: usize,
    model: Option<String>,
) -> Result<String, JsValue> {
    estimate_fit_resources_json(
        model_src,
        data_json,
        model.as_deref(),
        n_chains,
        n_draws,
        warmup,
    )
    .map_err(|e| JsValue::from_str(&e))
}

/// Compiles [`ReducedPosterior`], verifies all certificates, runs `sampler` (omitted = NUTS;
/// see [`list_samplers`]) in-browser, reconstructs full-space draws, and returns compact JSON
/// posterior summaries (`R-hat`, bulk/tail ESS, MCSE), per-chain trace draws, posterior predictive
/// checks (`ppc`), and PSIS-LOO/WAIC (`loo`).
///
/// # Errors
/// Returns a `JsValue` error string on invalid/overflowing counts, compile, data binding,
/// certificate verification, or sampling failures.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)]
pub fn sample_num(
    source: &str,
    data_json: &str,
    model: Option<String>,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    sampler: Option<String>,
) -> Result<String, JsValue> {
    sample_num_json(
        source,
        data_json,
        model.as_deref(),
        chains,
        warmup,
        draws,
        seed,
        sampler.as_deref(),
    )
    .map_err(|e| JsValue::from_str(&e))
}

/// Per-chain Web Worker entry point: compiles [`ReducedPosterior`], verifies all certificates,
/// runs a single deterministic chain (`chain_index`), and returns a [`ChainFitTypedResult`]
/// with flat row-major `[n_draws, n_params]` constrained draws (`Float64Array`, transferable
/// across Web Workers) and compact per-chain diagnostics/metadata JSON.
///
/// # Errors
/// Returns a `JsValue` error string on invalid counts, compile, data binding, certificate
/// verification, or sampling failures.
#[wasm_bindgen]
#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)]
pub fn sample_num_chain(
    source: &str,
    data_json: &str,
    model: Option<String>,
    chain_index: u32,
    warmup: usize,
    draws: usize,
    seed: u64,
    sampler: Option<String>,
) -> Result<ChainFitTypedResult, JsValue> {
    sample_num_chain_typed(
        source,
        data_json,
        model.as_deref(),
        chain_index,
        warmup,
        draws,
        seed,
        sampler.as_deref(),
    )
    .map_err(|e| JsValue::from_str(&e))
}

/// Combines flat `[n_chains, n_draws, n_params]` constrained draws (`Float64Array`) and
/// per-chain metadata JSON from `C` independent Web Workers into full multi-chain Vehtari
/// split-Rhat, bulk/tail ESS, MCSE, quantiles, summaries, bounded traces, and combined
/// diagnostics matching multi-chain [`sample_num`].
///
/// # Errors
/// Returns a `JsValue` error string on malformed metadata, mismatched chains, or buffer length mismatch.
#[wasm_bindgen]
pub fn combine_chain_fits(
    flat_draws: &[f64],
    chain_metadata_json: &str,
) -> Result<String, JsValue> {
    combine_chain_fits_json(flat_draws, chain_metadata_json).map_err(|e| JsValue::from_str(&e))
}

/// Computes exact posterior predictive checks (`posterior_predictive`) and PSIS-LOO/WAIC (`loo`)
/// directly from already-combined multi-chain flat draws (`Float64Array`, `[n_chains, n_draws, n_params]`)
/// and combined fit metadata JSON (`fit_json`, matching [`combine_chain_fits`] output), without
/// rerunning MCMC sampling.
///
/// # Errors
/// Returns a `JsValue` error string on invalid fit metadata, dimension/length mismatch,
/// non-finite draws, unknown/missing/duplicate parameters, or compile/data binding errors.
#[wasm_bindgen]
pub fn compute_predictive_checks(
    source: &str,
    data_json: &str,
    fit_json: &str,
    flat_draws: &[f64],
    seed: u64,
) -> Result<String, JsValue> {
    compute_predictive_checks_json(source, data_json, fit_json, flat_draws, seed)
        .map_err(|e| JsValue::from_str(&e))
}

// ============================================================================
// Internal Helpers
// ============================================================================

// Preserve the diagnostic code in the string errors thrown by Explain and Sample.
fn compile_error_message(err: &CompileError) -> String {
    let (_, diagnostics) = compile_error_diagnostics(err);
    match diagnostics.iter().find_map(|d| d["code"].as_str()) {
        Some(code) => format!("{code}: {err}"),
        None => err.to_string(),
    }
}

fn compile_error_diagnostics(err: &CompileError) -> (&'static str, Vec<Value>) {
    match err {
        CompileError::Parse(e) => (
            "parse",
            vec![serde_json::json!({
                "kind": "ParseError",
                "message": e.to_string(),
            })],
        ),
        CompileError::Lower(e) => (
            "lower",
            vec![serde_json::json!({
                "kind": "LowerError",
                "message": e.to_string(),
            })],
        ),
        CompileError::Check(errs) => {
            let diags = errs
                .iter()
                .map(|e| {
                    let mut entry = serde_json::json!({
                        "kind": e.kind.to_string(),
                        "span": e.span.to_string(),
                        "message": e.message,
                    });
                    if let (Some(cx_raw), Some(obj)) =
                        (&e.counterexample_json, entry.as_object_mut())
                        && let Ok(cx_val) = serde_json::from_str::<Value>(cx_raw)
                        && let Some(cx_obj) = cx_val.as_object()
                    {
                        for (k, v) in cx_obj {
                            if k != "status" {
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                    }
                    entry
                })
                .collect();
            ("check", diags)
        }
    }
}

fn verify_all_certificates(plan: &CompiledPlan) -> Result<Vec<ProvenRewriteEntry>, String> {
    let steps = plan
        .replay_certificates()
        .map_err(|e| format!("certificate verification failed: {e}"))?;
    Ok(steps
        .into_iter()
        .map(|step| ProvenRewriteEntry {
            rule: step.certificate.rule_id.clone(),
            theorem: step.certificate.theorem.clone(),
            cert_digest: step.certificate.digest.to_hex(),
            pre_hash: step.certificate.pre_density_hash.to_hex(),
            post_hash: step.certificate.post_density_hash.to_hex(),
        })
        .collect())
}

fn build_verification_receipt(
    model_name: &str,
    model_hash: &str,
    proven: Vec<ProvenRewriteEntry>,
    plan: &CompiledPlan,
) -> VerificationReceipt {
    let mut unverified = Vec::new();
    if !plan.bijectors.is_empty() {
        unverified.push(UnverifiedEntry {
            pass: 6,
            rule: "bijectors.apply".to_owned(),
            reason: format!(
                "{} constrained-to-unconstrained transforms",
                plan.bijectors.len()
            ),
        });
    }
    VerificationReceipt::new(model_name, model_hash, proven, Vec::new(), unverified, true)
}

#[allow(clippy::too_many_lines)]
fn render_mermaid_graph(plan: &CompiledPlan, orig_dim: usize, reduced_dim: usize) -> String {
    let mut out = String::from("flowchart LR\n");
    let model_label = escape_mermaid_label(&plan.model.name);
    let _ = writeln!(out, "  Model[\"{model_label} ({orig_dim} coords)\"]");

    let mut prev = String::from("Model");
    let mut step = 0usize;

    for fp in &plan.fp_stabilizations {
        step += 1;
        let title = format!("Pass 1: FP Stabilize {} expr(s)", fp.sites_rewritten);
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P1_{step}"),
            &title,
            &fp.certificate,
        );
    }
    for hmm in &plan.hmm_marginals {
        step += 1;
        let title = format!("Pass 3: HMM Forward {}", hmm.discrete_name);
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P3_{step}"),
            &title,
            &hmm.certificate,
        );
    }
    for elim in &plan.eliminations {
        step += 1;
        let title = format!("Pass 4: LogQuad 1D {}", elim.eliminated_name);
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P4_{step}"),
            &title,
            &elim.certificate,
        );
    }
    for mv in &plan.mv_eliminations {
        step += 1;
        let title = format!(
            "Pass 4: BlockDiag({}) {}",
            mv.feature_dim_name, mv.eliminated_name
        );
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P4MV_{step}"),
            &title,
            &mv.certificate,
        );
    }
    for gp in &plan.dense_gp_eliminations {
        step += 1;
        let title = format!("Pass 4: DenseGP {}", gp.eliminated_name);
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P4GP_{step}"),
            &title,
            &gp.certificate,
        );
    }
    for kgp in &plan.kronecker_gp_eliminations {
        step += 1;
        let target = kgp
            .eliminated_name
            .as_deref()
            .unwrap_or(kgp.obs_var_name.as_str());
        let title = format!("Pass 4: KroneckerGP {target}");
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P4KGP_{step}"),
            &title,
            &kgp.certificate,
        );
    }
    for qr in &plan.thin_qr_rewrites {
        step += 1;
        let title = format!("Pass 5: ThinQR {}", qr.beta_name);
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P5QR_{step}"),
            &title,
            &qr.certificate,
        );
    }
    for hc in &plan.helmert_collapses {
        step += 1;
        let title = format!(
            "Pass 5: HelmertCollapse {}+{}",
            hc.intercept_name, hc.group_name
        );
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P5HC_{step}"),
            &title,
            &hc.certificate,
        );
    }
    for pc in &plan.partial_centerings {
        step += 1;
        let title = format!("Pass 5: PartialCenter {}", pc.centered_name);
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P5PC_{step}"),
            &title,
            &pc.certificate,
        );
    }
    for nc in &plan.non_centerings {
        step += 1;
        let title = format!("Pass 5: NonCenter {}", nc.centered_name);
        prev = push_mermaid_cert_node(
            &mut out,
            &prev,
            &format!("P5_{step}"),
            &title,
            &nc.certificate,
        );
    }
    if !plan.bijectors.is_empty() {
        step += 1;
        let id = format!("P6_{step}");
        let _ = writeln!(
            out,
            "  {id}[\"Pass 6: Bijectors ({} transforms)\"]",
            plan.bijectors.len()
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    let _ = writeln!(
        out,
        "  Reduced[\"ReducedPosterior ({orig_dim} -> {reduced_dim} coords)\"]"
    );
    let _ = writeln!(out, "  {prev} --> Reduced");
    out
}

fn push_mermaid_cert_node(
    out: &mut String,
    prev: &str,
    id: &str,
    title: &str,
    cert: &RewriteCertificate,
) -> String {
    let safe_title = escape_mermaid_label(title);
    let safe_theorem = escape_mermaid_label(&cert.theorem);
    let digest_hex = cert.digest.to_hex();
    let short_digest = if digest_hex.len() > 8 {
        &digest_hex[..8]
    } else {
        &digest_hex
    };
    let _ = writeln!(
        out,
        "  {id}[\"{safe_title}<br/>{safe_theorem} ({short_digest})\"]"
    );
    let _ = writeln!(out, "  {prev} --> {id}");
    id.to_owned()
}

fn escape_mermaid_label(raw: &str) -> String {
    raw.replace('"', "'").replace(['\n', '\r'], " ")
}

fn build_decision_list(plan: &CompiledPlan) -> Vec<DecisionJson> {
    let mut cert_digests: BTreeMap<(u8, String), VecDeque<String>> = BTreeMap::new();
    for step in plan.certificate_steps() {
        cert_digests
            .entry((step.pass, step.certificate.rule_id.clone()))
            .or_default()
            .push_back(step.certificate.digest.to_hex());
    }
    plan.decisions
        .iter()
        .map(|d| {
            let status = match d.status {
                DecisionStatus::Fired => "fired",
                DecisionStatus::Refused => "refused",
                DecisionStatus::Skipped => "skipped",
            };
            let rule = d.rule.to_string();
            let certificate_digest = if d.status == DecisionStatus::Fired {
                cert_digests
                    .get_mut(&(d.pass, rule.clone()))
                    .and_then(VecDeque::pop_front)
            } else {
                None
            };
            DecisionJson {
                pass: d.pass,
                rule,
                status,
                reason: d.reason.clone(),
                predicted_cost: d.predicted_cost,
                certificate_digest,
            }
        })
        .collect()
}

/// Enumerates all public parameter variables `(name, len)` present in `first` in deterministic
/// display order for both [`build_summaries`] and [`build_chain_draws`]:
///
/// 1. Surviving constrained state variables (`plan.post_constrained.state_vars`), excluding
///    internal Pass 5 non-centering auxiliaries and any non-public variables.
/// 2. Reconstructed variables in exact pass order: Pass 3 HMM marginals, all Pass 4 elimination
///    families (`eliminations`, `multi_obs_eliminations`, `mv_eliminations`, `nc_mv_eliminations`,
///    `dense_gp_eliminations`, and every variable in each `dynamic_block_eliminations` block),
///    and Pass 5 non-centered original variables.
/// 3. Defensive fallback over any remaining original model parameters in
///    `plan.pre_density.state_vars` present in `first.values`, so future Pass 3/4 rewrites never
///    silently drop public parameters while never leaking Pass 5 auxiliaries or `emit` aliases.
fn ordered_public_params<'a>(plan: &'a CompiledPlan, first: &Draw) -> Vec<(&'a str, usize)> {
    // Filter out ALL internal Pass 5 reparameterization auxiliaries (`non_centerings`,
    // `partial_centerings`, `thin_qr_rewrites`, and `helmert_collapses`) so internal transformed
    // state variables never leak as public user parameters.
    let pass5_aux_names: BTreeSet<&str> = plan
        .non_centerings
        .iter()
        .map(|nc| nc.non_centered_name.as_str())
        .chain(
            plan.partial_centerings
                .iter()
                .map(|pc| pc.partial_name.as_str()),
        )
        .chain(
            plan.thin_qr_rewrites
                .iter()
                .map(|qr| qr.theta_name.as_str()),
        )
        .chain(
            plan.helmert_collapses
                .iter()
                .flat_map(|hc| [hc.mu_eff_name.as_str(), hc.u_zs_name.as_str()]),
        )
        .collect();

    let mut ordered = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut push_if_public = |name: &'a str| {
        if pass5_aux_names.contains(name) || !is_public_fit_quantity(&plan.model, name) {
            return;
        }
        if let Some(vals) = first.values.get(name)
            && seen.insert(name)
        {
            ordered.push((name, vals.len()));
        }
    };

    // 1. Leading hyperparameters / surviving state variables (skip raw Pass 5 auxiliaries).
    for var in &plan.post_constrained.state_vars {
        push_if_public(var.name.as_str());
    }

    // 2. Reconstructed eliminated (Pass 3 FFBS HMM, all Pass 4 families) and Pass 5 centered vars.
    let reconstructed_names = plan
        .hmm_marginals
        .iter()
        .map(|h| h.discrete_name.as_str())
        .chain(plan.eliminations.iter().map(|e| e.eliminated_name.as_str()))
        .chain(
            plan.multi_obs_eliminations
                .iter()
                .map(|e| e.eliminated_name.as_str()),
        )
        .chain(
            plan.mv_eliminations
                .iter()
                .map(|m| m.eliminated_name.as_str()),
        )
        .chain(
            plan.nc_mv_eliminations
                .iter()
                .flat_map(|nc_mv| nc_mv.terms.iter().map(|t| t.eliminated_name.as_str())),
        )
        .chain(
            plan.dense_gp_eliminations
                .iter()
                .map(|gp| gp.eliminated_name.as_str()),
        )
        .chain(
            plan.kronecker_gp_eliminations
                .iter()
                .filter_map(|kgp| kgp.eliminated_name.as_deref()),
        )
        .chain(
            plan.dynamic_block_eliminations
                .iter()
                .flat_map(|db| db.vars.iter().map(|v| v.name.as_str())),
        )
        .chain(plan.thin_qr_rewrites.iter().map(|qr| qr.beta_name.as_str()))
        .chain(
            plan.helmert_collapses
                .iter()
                .flat_map(|hc| [hc.intercept_name.as_str(), hc.group_name.as_str()]),
        )
        .chain(
            plan.partial_centerings
                .iter()
                .map(|pc| pc.centered_name.as_str()),
        )
        .chain(plan.non_centerings.iter().map(|n| n.centered_name.as_str()));
    for name in reconstructed_names {
        push_if_public(name);
    }

    // 3. Fallback for any remaining original model parameter reconstructed into `draw`.
    for var in &plan.pre_density.state_vars {
        push_if_public(var.name.as_str());
    }

    ordered
}

fn build_summaries(
    posterior: &ReducedPosterior,
    draws: &[Draw],
    n_chains: usize,
    n_draws: usize,
    orig_dim: usize,
) -> Vec<ParamSummaryJson> {
    let Some(first) = draws.first() else {
        return Vec::new();
    };
    let cap_vectors = orig_dim > LARGE_MODEL_THRESHOLD;
    let total = draws.len();
    let mut chain_buf = vec![0.0_f64; total];
    let mut summaries = Vec::new();

    for (name, len) in ordered_public_params(posterior.plan(), first) {
        push_var_summaries(
            name,
            len,
            cap_vectors,
            draws,
            n_chains,
            n_draws,
            &mut chain_buf,
            &mut summaries,
        );
    }

    summaries
}

#[allow(clippy::too_many_arguments)]
fn push_var_summaries(
    var_name: &str,
    len: usize,
    cap_vectors: bool,
    draws: &[Draw],
    n_chains: usize,
    n_draws: usize,
    chain_buf: &mut [f64],
    out: &mut Vec<ParamSummaryJson>,
) {
    let limit = if cap_vectors && len > 1 {
        len.min(MAX_PLATE_COORDS)
    } else {
        len
    };
    for k in 0..limit {
        if out.len() >= MAX_TOTAL_SUMMARIES {
            break;
        }
        for (slot, draw) in draws.iter().enumerate() {
            chain_buf[slot] = draw
                .values
                .get(var_name)
                .and_then(|v| v.get(k))
                .copied()
                .unwrap_or(f64::NAN);
        }
        let label = if len == 1 {
            var_name.to_owned()
        } else {
            format!("{var_name}[{k}]")
        };
        out.push(summarize_chains(&label, chain_buf, n_chains, n_draws));
    }
}

fn summarize_chains(name: &str, flat: &[f64], n_chains: usize, n_draws: usize) -> ParamSummaryJson {
    let total = flat.len();
    #[allow(clippy::cast_precision_loss)]
    let n_f = total as f64;
    let mean = flat.iter().sum::<f64>() / n_f;
    let sd = if total > 1 {
        let var = flat.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n_f - 1.0);
        var.sqrt()
    } else {
        0.0
    };

    let mut sorted: Vec<f64> = flat.iter().copied().filter(|x| x.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    let q05 = numenomics_core::stats::quantile_sorted(&sorted, 0.05);
    let q50 = numenomics_core::stats::quantile_sorted(&sorted, 0.50);
    let q95 = numenomics_core::stats::quantile_sorted(&sorted, 0.95);

    let chain_slices: Vec<&[f64]> = (0..n_chains)
        .map(|c| &flat[c * n_draws..(c + 1) * n_draws])
        .collect();
    let rhat_res = rank_split_rhat(&chain_slices);
    let ess = bulk_tail_ess(&chain_slices);
    let ess_bulk = if ess.ess_bulk.is_finite() {
        ess.ess_bulk
    } else {
        0.0
    };
    let ess_tail = if ess.ess_tail.is_finite() {
        ess.ess_tail
    } else {
        0.0
    };
    let mcse = if sd.is_finite() && ess_bulk > 0.0 {
        finite_opt(sd / ess_bulk.sqrt())
    } else {
        None
    };

    ParamSummaryJson {
        name: name.to_owned(),
        mean: finite_opt(mean),
        sd: finite_opt(sd),
        q05: finite_opt(q05),
        q50: finite_opt(q50),
        q95: finite_opt(q95),
        rhat: finite_opt(rhat_res.value),
        ess_bulk,
        ess_tail,
        mcse,
    }
}

/// Computes the `i`-th evenly spaced index in `0..len` for `target` samples (`target >= 2`,
/// `len >= target`, `i < target`) using `u128` intermediate arithmetic so `i * (len - 1)` never
/// overflows 32-bit `usize` on `wasm32`.
#[allow(clippy::cast_possible_truncation)]
fn strided_index(i: usize, len: usize, target: usize) -> usize {
    let num = (i as u128) * ((len - 1) as u128);
    let den = (target - 1) as u128;
    // Mathematically bounded in `0..=(len - 1)`, so truncation into `usize` is impossible.
    (num / den) as usize
}

/// Returns evenly spaced indices in `0..len` of length `len.min(max_count)`.
fn evenly_strided_indices(len: usize, max_count: usize) -> Vec<usize> {
    if len == 0 || max_count == 0 {
        return Vec::new();
    }
    if len <= max_count {
        return (0..len).collect();
    }
    if max_count == 1 {
        return vec![0];
    }
    (0..max_count)
        .map(|i| strided_index(i, len, max_count))
        .collect()
}

/// Extracts bounded per-chain scalar traces (`[chain][draw]`) for trace and Rank-ECDF plots.
fn build_chain_draws(
    posterior: &ReducedPosterior,
    draws: &[Draw],
    n_chains: usize,
    n_draws: usize,
) -> (Vec<ParamTraceJson>, bool, usize) {
    let Some(first) = draws.first() else {
        return (Vec::new(), false, 0);
    };
    let ordered_vars = ordered_public_params(posterior.plan(), first);

    let total_params: usize = ordered_vars.iter().map(|(_, len)| *len).sum();
    let max_draws_per_chain =
        (MAX_TRACE_DRAWS_PER_PARAM / n_chains.max(1)).clamp(1, MAX_TRACE_DRAWS_PER_CHAIN);
    let draw_indices = evenly_strided_indices(n_draws, max_draws_per_chain);
    let draws_subsampled = draw_indices.len() < n_draws;

    let mut traces = Vec::with_capacity(total_params.min(MAX_TRACE_PARAMS));
    'outer: for (var_name, len) in ordered_vars {
        for k in 0..len {
            if traces.len() >= MAX_TRACE_PARAMS {
                break 'outer;
            }
            let label = if len == 1 {
                var_name.to_owned()
            } else {
                format!("{var_name}[{k}]")
            };
            let mut chains = Vec::with_capacity(n_chains);
            for c in 0..n_chains {
                let mut chain_vals = Vec::with_capacity(draw_indices.len());
                for &d in &draw_indices {
                    let slot = c * n_draws + d;
                    let val = draws
                        .get(slot)
                        .and_then(|draw| draw.values.get(var_name))
                        .and_then(|v| v.get(k))
                        .copied()
                        .unwrap_or(f64::NAN);
                    chain_vals.push(val);
                }
                chains.push(chain_vals);
            }
            traces.push(ParamTraceJson {
                name: label,
                chains,
            });
        }
    }

    let truncated = total_params > MAX_TRACE_PARAMS || draws_subsampled;
    (traces, truncated, total_params)
}

fn is_public_fit_quantity(model: &Model, name: &str) -> bool {
    if model.emits.iter().any(|e| e.name == name) {
        return true;
    }
    match model.var_by_name(name) {
        Some(var) => match var.kind {
            VarKind::Param => true,
            VarKind::Deterministic => var.ty.stage >= Stage::Param,
            VarKind::Data | VarKind::Local => false,
        },
        None => false,
    }
}

/// Builds an in-memory [`NumFit`] over an evenly strided subset of `reconstructed` draws so
/// `numenomics_lower::predict_with_kind` and `numenomics_lower::compute_loo` run directly
/// with zero duplicated math and zero filesystem I/O.
#[allow(clippy::too_many_arguments)]
fn build_in_memory_fit(
    source: &str,
    model: &Model,
    model_hash: &str,
    bound: &BoundData,
    reconstructed: &[Draw],
    orig_dim: usize,
    reduced_dim: usize,
    certificates_verified: usize,
    warmup: usize,
    divergences: usize,
    max_draws: usize,
) -> Result<NumFit, String> {
    let Some(first) = reconstructed.first() else {
        return Err("no reconstructed posterior draws available".to_owned());
    };
    let mut layout: Vec<(&str, usize)> = Vec::with_capacity(first.values.len());
    let mut param_names = Vec::new();
    for (name, vals) in &first.values {
        if !is_public_fit_quantity(model, name) {
            continue;
        }
        layout.push((name.as_str(), vals.len()));
        if vals.len() == 1 {
            param_names.push(name.clone());
        } else {
            for k in 0..vals.len() {
                param_names.push(format!("{name}[{k}]"));
            }
        }
    }

    let indices = evenly_strided_indices(reconstructed.len(), max_draws);
    let mut draws = Vec::with_capacity(indices.len());
    for idx in indices {
        let draw = &reconstructed[idx];
        let mut row = Vec::with_capacity(param_names.len());
        for &(name, expected_len) in &layout {
            let vals = draw
                .values
                .get(name)
                .ok_or_else(|| format!("draw {idx} missing reconstructed variable `{name}`"))?;
            if vals.len() != expected_len {
                return Err(format!(
                    "draw {idx} variable `{name}` expected length {expected_len}, got {}",
                    vals.len()
                ));
            }
            row.extend_from_slice(vals);
        }
        draws.push(row);
    }

    let thinned_len = draws.len();
    let canonical_source = format_source(source).unwrap_or_else(|_| source.to_owned());
    Ok(NumFit {
        schema_version: NUMFIT_SCHEMA_VERSION.to_owned(),
        model_name: model.name.clone(),
        model_hash: model_hash.to_owned(),
        num_source: canonical_source,
        dim_sizes: bound.dim_sizes.clone(),
        orig_dim,
        reduced_dim,
        explain_text: String::new(),
        certificates_verified,
        param_names,
        draws,
        summaries: Vec::new(),
        summaries_from_draws: false,
        divergences,
        chains: 1,
        warmup,
        draws_per_chain: thinned_len,
        engine: None,
        route: None,
        n_evals: None,
        warmup_evals: None,
        pareto_k: None,
        elbo: None,
        log_det_cov: None,
        laplace_log_z: None,
        log_density_mode: None,
        grad_norm: None,
        converged: None,
        hessian_method: None,
        hessian_regularized: None,
        group_encodings: BTreeMap::new(),
        dim_encodings: BTreeMap::new(),
        target_ess_receipt: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_in_memory_fit_from_flat(
    source: &str,
    model: &Model,
    model_hash: &str,
    bound: &BoundData,
    flat_draws: &[f64],
    total_draws: usize,
    n_input_params: usize,
    canonical_param_names: &[String],
    col_map: &[usize],
    orig_dim: usize,
    reduced_dim: usize,
    certificates_verified: usize,
    warmup: usize,
    divergences: usize,
    max_draws: usize,
) -> NumFit {
    let indices = evenly_strided_indices(total_draws, max_draws);
    let mut draws = Vec::with_capacity(indices.len());
    for idx in indices {
        let row_start = idx * n_input_params;
        let mut row = Vec::with_capacity(col_map.len());
        for &col in col_map {
            row.push(flat_draws[row_start + col]);
        }
        draws.push(row);
    }

    let thinned_len = draws.len();
    let canonical_source = format_source(source).unwrap_or_else(|_| source.to_owned());
    NumFit {
        schema_version: NUMFIT_SCHEMA_VERSION.to_owned(),
        model_name: model.name.clone(),
        model_hash: model_hash.to_owned(),
        num_source: canonical_source,
        dim_sizes: bound.dim_sizes.clone(),
        orig_dim,
        reduced_dim,
        explain_text: String::new(),
        certificates_verified,
        param_names: canonical_param_names.to_vec(),
        draws,
        summaries: Vec::new(),
        summaries_from_draws: false,
        divergences,
        chains: 1,
        warmup,
        draws_per_chain: thinned_len,
        engine: None,
        route: None,
        n_evals: None,
        warmup_evals: None,
        pareto_k: None,
        elbo: None,
        log_det_cov: None,
        laplace_log_z: None,
        log_density_mode: None,
        grad_norm: None,
        converged: None,
        hessian_method: None,
        hessian_regularized: None,
        group_encodings: BTreeMap::new(),
        dim_encodings: BTreeMap::new(),
        target_ess_receipt: None,
    }
}

fn populate_inferred_dynamic_dims(model: &Model, bound: &mut BoundData) {
    for d in &model.dims {
        let Size::Dynamic(name) = &d.size else {
            continue;
        };
        if bound.dim_sizes.contains_key(name) || bound.dim_sizes.contains_key(&d.name) {
            continue;
        }
        for v in &model.vars {
            if v.kind == VarKind::Data && v.ty.dims.as_slice() == [d.id] {
                if let Some(reals) = bound.reals.get(&v.name) {
                    bound.dim_sizes.insert(name.clone(), reals.len());
                    break;
                }
                if let Some(ints) = bound.ints.get(&v.name) {
                    bound.dim_sizes.insert(name.clone(), ints.len());
                    break;
                }
            }
        }
    }
}

fn resolve_required_dim_len(
    model: &Model,
    dim_id: DimId,
    bound: &BoundData,
) -> Result<usize, String> {
    let Some(d) = model.dim(dim_id) else {
        return Ok(1);
    };
    match &d.size {
        Size::Static(n) => Ok(*n),
        Size::Dynamic(name) => {
            if let Some(&n) = bound
                .dim_sizes
                .get(name)
                .or_else(|| bound.dim_sizes.get(&d.name))
            {
                return Ok(n);
            }
            Err(format!("missing dimension size for `{name}` in data JSON"))
        }
    }
}

fn expected_model_param_names(
    model: &Model,
    bound: &BoundData,
    provided_count: usize,
) -> Result<Vec<String>, String> {
    let mut vars_and_lens: Vec<(&str, usize)> = Vec::new();
    let mut total_expected = 0usize;
    for var in &model.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        let mut len = 1usize;
        for &did in &var.ty.dims {
            let extent = resolve_required_dim_len(model, did, bound)?;
            len = len.checked_mul(extent).ok_or_else(|| {
                format!(
                    "parameter coordinate count overflow for variable `{}`",
                    var.name
                )
            })?;
        }
        total_expected = total_expected.checked_add(len).ok_or_else(|| {
            format!(
                "total parameter coordinate count overflow at variable `{}`",
                var.name
            )
        })?;
        vars_and_lens.push((var.name.as_str(), len));
    }

    // Protect against adversarial data dimensions causing huge allocations before rejecting.
    let max_param_cap = SAFE_MAX_DRAW_BUFFER_BYTES / core::mem::size_of::<f64>();
    if total_expected > max_param_cap
        || (total_expected != provided_count && total_expected > 1_000_000)
    {
        return Err(format!(
            "parameter count mismatch for model `{}`: model expects {total_expected} parameters, \
             fit metadata provided {provided_count}",
            model.name
        ));
    }

    let mut names = Vec::with_capacity(total_expected);
    for (var_name, len) in vars_and_lens {
        if len == 1 {
            names.push(var_name.to_owned());
        } else {
            for k in 0..len {
                names.push(format!("{var_name}[{k}]"));
            }
        }
    }
    Ok(names)
}

fn format_eval_outcome(outcome: Outcome) -> String {
    match outcome {
        Outcome::Finite(v) => format!("finite({v})"),
        Outcome::OutsideSupport => "outside declared parameter support".to_owned(),
        Outcome::Fault {
            site,
            kind,
            message,
        } => format!("{kind} at {site:?}: {message}"),
    }
}

fn param_coord_label(name: &str, len: usize, idx: usize) -> String {
    if len == 1 {
        name.to_owned()
    } else {
        format!("{name}[{idx}]")
    }
}

#[allow(clippy::too_many_lines)]
fn identify_support_violation(
    model: &Model,
    bound: &BoundData,
    ctx: &mut EvalContext<'_>,
    params: &ParamEnv,
    outcome: Outcome,
) -> String {
    for var in &model.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        match var.ty.support {
            Support::Real => {}
            Support::Lower(lo_id) => {
                if let (Some(vals), Ok(lo_t)) = (params.reals.get(&var.name), ctx.eval_expr(lo_id))
                    && let Ok(lo_s) = lo_t.to_scalar(var.span)
                    && let Ok(lo) = lo_s.as_f64(var.span)
                    && let Some((k, &v)) = vals.iter().enumerate().find(|(_, v)| **v <= lo)
                {
                    let label = param_coord_label(&var.name, vals.len(), k);
                    return format!(
                        "parameter `{label}` violates declared lower support (value {v} <= {lo})"
                    );
                }
            }
            Support::Upper(hi_id) => {
                if let (Some(vals), Ok(hi_t)) = (params.reals.get(&var.name), ctx.eval_expr(hi_id))
                    && let Ok(hi_s) = hi_t.to_scalar(var.span)
                    && let Ok(hi) = hi_s.as_f64(var.span)
                    && let Some((k, &v)) = vals.iter().enumerate().find(|(_, v)| **v >= hi)
                {
                    let label = param_coord_label(&var.name, vals.len(), k);
                    return format!(
                        "parameter `{label}` violates declared upper support (value {v} >= {hi})"
                    );
                }
            }
            Support::Interval(lo_id, hi_id) => {
                if let (Some(vals), Ok(lo_t), Ok(hi_t)) = (
                    params.reals.get(&var.name),
                    ctx.eval_expr(lo_id),
                    ctx.eval_expr(hi_id),
                ) && let (Ok(lo_s), Ok(hi_s)) =
                    (lo_t.to_scalar(var.span), hi_t.to_scalar(var.span))
                    && let (Ok(lo), Ok(hi)) = (lo_s.as_f64(var.span), hi_s.as_f64(var.span))
                    && let Some((k, &v)) = vals
                        .iter()
                        .enumerate()
                        .find(|(_, v)| **v <= lo || **v >= hi)
                {
                    let label = param_coord_label(&var.name, vals.len(), k);
                    return format!(
                        "parameter `{label}` violates declared interval support \
                         (value {v} outside ({lo}, {hi}))"
                    );
                }
            }
            Support::Ordered(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && k > 0
                    && vals
                        .chunks_exact(k)
                        .any(|chunk| chunk.windows(2).any(|w| w[1] <= w[0]))
                {
                    return format!("parameter `{}` violates declared ordered support", var.name);
                }
            }
            Support::PositiveOrdered(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && k > 0
                    && vals.chunks_exact(k).any(|chunk| {
                        chunk.first().is_some_and(|&v| v <= 0.0)
                            || chunk.windows(2).any(|w| w[1] <= w[0])
                    })
                {
                    return format!(
                        "parameter `{}` violates declared positive_ordered support",
                        var.name
                    );
                }
            }
            Support::Simplex(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && k > 0
                    && vals.chunks_exact(k).any(|chunk| {
                        chunk.iter().any(|&v| v <= 0.0)
                            || (chunk.iter().sum::<f64>() - 1.0).abs() > 1e-6
                    })
                {
                    return format!("parameter `{}` violates declared simplex support", var.name);
                }
            }
            Support::ZeroSum(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && k > 0
                    && vals
                        .chunks_exact(k)
                        .any(|chunk| chunk.iter().sum::<f64>().abs() > 1e-6)
                {
                    return format!(
                        "parameter `{}` violates declared zero-sum support",
                        var.name
                    );
                }
            }
            Support::UnitVector(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && k > 0
                    && vals.chunks_exact(k).any(|chunk| {
                        let norm_sq: f64 = chunk.iter().map(|v| v * v).sum();
                        (norm_sq - 1.0).abs() > 1e-6
                    })
                {
                    return format!(
                        "parameter `{}` violates declared unit-vector support",
                        var.name
                    );
                }
            }
            Support::Spd(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && k > 0
                    && vals
                        .chunks_exact(k * k)
                        .any(|chunk| numenomics_ref::math::cholesky_lower(k, chunk).is_none())
                {
                    return format!("parameter `{}` violates declared SPD support", var.name);
                }
            }
            Support::CholCorr(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && k > 0
                    && vals
                        .chunks_exact(k * k)
                        .any(|chunk| (0..k).any(|i| chunk[i * k + i] <= 0.0))
                {
                    return format!(
                        "parameter `{}` violates declared chol_corr support",
                        var.name
                    );
                }
            }
            Support::CholCov(rows_dim, cols_dim) => {
                if let (Some(vals), Ok(m), Ok(n)) = (
                    params.reals.get(&var.name),
                    resolve_required_dim_len(model, rows_dim, bound),
                    resolve_required_dim_len(model, cols_dim, bound),
                ) && m > 0
                    && n > 0
                    && (n > m
                        || vals.chunks_exact(m * n).any(|chunk| {
                            (0..m).any(|i| {
                                (0..n).any(|j| {
                                    let v = chunk[i * n + j];
                                    (i < j && v.abs() > 1e-6) || (i == j && v <= 0.0)
                                })
                            })
                        }))
                {
                    return format!(
                        "parameter `{}` violates declared chol_cov support",
                        var.name
                    );
                }
            }
            Support::Finite(dim) => {
                if let (Some(vals), Ok(k)) = (
                    params.discrete.get(&var.name),
                    resolve_required_dim_len(model, dim, bound),
                ) && let Some((idx, &v)) = vals.iter().enumerate().find(|(_, v)| **v >= k)
                {
                    let label = param_coord_label(&var.name, vals.len(), idx);
                    return format!(
                        "parameter `{label}` violates declared finite support \
                         (value {v} >= {k})"
                    );
                }
            }
        }
    }
    format!(
        "draw violates declared parameter support: {}",
        format_eval_outcome(outcome)
    )
}

/// Validates every draw in `flat_draws` against the model's declared parameter supports using
/// `numenomics_ref::EvalContext::check_supports`, guaranteeing PPC and PSIS-LOO enforce identical
/// constrained-draw support semantics before thinning or evaluation.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn validate_flat_draws_supports(
    model: &Model,
    bound: &BoundData,
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
    n_input_params: usize,
    col_map: &[usize],
) -> Result<(), String> {
    let mut param_specs: Vec<(&VarDecl, &[usize])> = Vec::new();
    let mut offset = 0usize;
    for var in &model.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        let mut len = 1usize;
        for &did in &var.ty.dims {
            let extent = resolve_required_dim_len(model, did, bound)?;
            len = len.checked_mul(extent).ok_or_else(|| {
                format!(
                    "parameter coordinate count overflow for variable `{}`",
                    var.name
                )
            })?;
        }
        let cols = col_map
            .get(offset..offset + len)
            .ok_or_else(|| format!("internal column map mismatch for `{}`", var.name))?;
        offset += len;
        param_specs.push((var, cols));
    }

    let ref_data = DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    };
    let has_constrained_param = param_specs
        .iter()
        .any(|(var, _)| !matches!(var.ty.support, Support::Real));
    let total_draws = n_chains * n_draws;
    let check_limit = if has_constrained_param {
        total_draws
    } else {
        total_draws.min(1)
    };

    for slot in 0..check_limit {
        let c = slot / n_draws;
        let d = slot % n_draws;
        let row_start = slot * n_input_params;
        let mut param_env = ParamEnv::new();

        for &(var, cols) in &param_specs {
            if matches!(var.ty.support, Support::Finite(_)) {
                let mut states = Vec::with_capacity(cols.len());
                for (k, &col) in cols.iter().enumerate() {
                    let v = flat_draws[row_start + col];
                    #[allow(clippy::cast_precision_loss)]
                    let max_usize_f = usize::MAX as f64;
                    if v < 0.0 || v.fract() != 0.0 || v >= max_usize_f {
                        let label = param_coord_label(&var.name, cols.len(), k);
                        return Err(format!(
                            "parameter `{label}` violates declared finite support \
                             (value {v}) in chain {c}, draw {d}"
                        ));
                    }
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    states.push(v as usize);
                }
                param_env.discrete.insert(var.name.clone(), states);
            } else {
                let mut vals = Vec::with_capacity(cols.len());
                for &col in cols {
                    vals.push(flat_draws[row_start + col]);
                }
                param_env.reals.insert(var.name.clone(), vals);
            }
        }

        let mut ctx = EvalContext::build(model, &ref_data, &param_env).map_err(|outcome| {
            format!(
                "cannot evaluate model support constraints in chain {c}, draw {d}: {}",
                format_eval_outcome(outcome)
            )
        })?;
        if let Err(outcome) = ctx.check_supports() {
            let detail = identify_support_violation(model, bound, &mut ctx, &param_env, outcome);
            return Err(format!("{detail} in chain {c}, draw {d}"));
        }
    }

    Ok(())
}

fn count_observed_terms(model: &Model, bound: &BoundData) -> usize {
    let mut total = 0usize;
    for factor in &model.factors {
        let is_observed = matches!(
            factor.kind,
            FactorKind::Dist {
                role: FactorRole::Observed,
                ..
            } | FactorKind::Potential {
                role: PotentialRole::Observed { .. },
                ..
            }
        );
        if !is_observed {
            continue;
        }
        let mut prod = 1usize;
        for &dim_id in &factor.plates {
            prod = prod.saturating_mul(resolve_dim_len_from_bound(model, dim_id, bound));
        }
        total = total.saturating_add(prod);
    }
    total
}

fn resolve_dim_len_from_bound(model: &Model, dim_id: DimId, bound: &BoundData) -> usize {
    let Some(d) = model.dim(dim_id) else {
        return 1;
    };
    match &d.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => {
            if let Some(&n) = bound
                .dim_sizes
                .get(name)
                .or_else(|| bound.dim_sizes.get(&d.name))
            {
                return n;
            }
            for v in &model.vars {
                if v.kind == VarKind::Data && v.ty.dims.as_slice() == [dim_id] {
                    if let Some(reals) = bound.reals.get(&v.name) {
                        return reals.len();
                    }
                    if let Some(ints) = bound.ints.get(&v.name) {
                        return ints.len();
                    }
                }
            }
            1
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn extract_observed_data(bound: &BoundData, name: &str) -> Vec<f64> {
    if let Some(reals) = bound.reals.get(name) {
        return reals.clone();
    }
    if let Some(ints) = bound.ints.get(name) {
        return ints.iter().map(|&v| v as f64).collect();
    }
    Vec::new()
}

fn summarize_predictive_observable(
    name: String,
    observed: Vec<f64>,
    sim_draws: &[Vec<f64>],
) -> PredictiveObservableJson {
    let n_obs = sim_draws.first().map_or(0, Vec::len);
    let obs_limit = n_obs.min(MAX_PREDICTIVE_OBS);
    let obs_truncated = n_obs > obs_limit || observed.len() > obs_limit;
    let observed_capped = observed.into_iter().take(obs_limit).collect();

    let mut q05 = Vec::with_capacity(obs_limit);
    let mut q25 = Vec::with_capacity(obs_limit);
    let mut q50 = Vec::with_capacity(obs_limit);
    let mut q75 = Vec::with_capacity(obs_limit);
    let mut q95 = Vec::with_capacity(obs_limit);
    let mut col = Vec::with_capacity(sim_draws.len());

    for obs_idx in 0..obs_limit {
        col.clear();
        for draw in sim_draws {
            if let Some(&v) = draw.get(obs_idx)
                && v.is_finite()
            {
                col.push(v);
            }
        }
        col.sort_by(f64::total_cmp);
        q05.push(numenomics_core::stats::quantile_sorted(&col, 0.05));
        q25.push(numenomics_core::stats::quantile_sorted(&col, 0.25));
        q50.push(numenomics_core::stats::quantile_sorted(&col, 0.50));
        q75.push(numenomics_core::stats::quantile_sorted(&col, 0.75));
        q95.push(numenomics_core::stats::quantile_sorted(&col, 0.95));
    }

    let sample_indices = evenly_strided_indices(sim_draws.len(), MAX_PREDICTIVE_SAMPLE_DRAWS);
    let sample_draws = sample_indices
        .into_iter()
        .map(|idx| sim_draws[idx].iter().take(obs_limit).copied().collect())
        .collect();

    PredictiveObservableJson {
        name,
        observed: observed_capped,
        n_obs,
        q05,
        q25,
        q50,
        q75,
        q95,
        sample_draws,
        obs_truncated,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ppc_payload(
    source: &str,
    model: &Model,
    model_hash: &str,
    bound: &BoundData,
    reconstructed: &[Draw],
    orig_dim: usize,
    reduced_dim: usize,
    certificates_verified: usize,
    warmup: usize,
    divergences: usize,
    seed: u64,
) -> PpcPayload {
    build_ppc_payload_with_fit(model, bound, seed, |max_draws| {
        build_in_memory_fit(
            source,
            model,
            model_hash,
            bound,
            reconstructed,
            orig_dim,
            reduced_dim,
            certificates_verified,
            warmup,
            divergences,
            max_draws,
        )
    })
}

fn build_ppc_payload_with_fit(
    model: &Model,
    bound: &BoundData,
    seed: u64,
    make_fit: impl FnOnce(usize) -> Result<NumFit, String>,
) -> PpcPayload {
    let has_dist_observed = model.factors.iter().any(|f| {
        matches!(
            f.kind,
            FactorKind::Dist {
                role: FactorRole::Observed,
                ..
            }
        )
    });
    let has_potential_observed = model.factors.iter().any(|f| {
        matches!(
            f.kind,
            FactorKind::Potential {
                role: PotentialRole::Observed { .. },
                ..
            }
        )
    });
    if !has_dist_observed {
        if has_potential_observed {
            return PpcPayload::unavailable(
                "posterior predictive simulation is not available for custom `dist` / `potential` \
                 likelihoods without a generative sampler",
            );
        }
        return PpcPayload::unavailable(
            "model has no `observe` likelihood factors for posterior predictive checks",
        );
    }

    let fit = match make_fit(MAX_PPC_DRAWS) {
        Ok(fit) => fit,
        Err(reason) => return PpcPayload::unavailable(reason),
    };

    let mut newdata = PredictData::new();
    newdata.dims.clone_from(&bound.dim_sizes);
    newdata.reals.clone_from(&bound.reals);
    newdata.ints.clone_from(&bound.ints);

    match predict_by_observable(
        &fit,
        &newdata,
        PredictKind::Predict,
        seed.wrapping_add(0x5050_4300),
    ) {
        Ok(obs_draws_list) => {
            let n_draws_used = obs_draws_list.first().map_or(0, |o| o.draws.len());
            let mut observables = Vec::with_capacity(obs_draws_list.len());
            for obs_entry in obs_draws_list {
                let raw_observed = extract_observed_data(bound, &obs_entry.name);
                let mut aligned_observed = Vec::with_capacity(obs_entry.obs_indices.len());
                for &idx in &obs_entry.obs_indices {
                    let Some(&val) = raw_observed.get(idx) else {
                        return PpcPayload::unavailable(format!(
                            "cannot align observed data for `{}`: index {idx} out of bounds \
                             (observed length {})",
                            obs_entry.name,
                            raw_observed.len()
                        ));
                    };
                    aligned_observed.push(val);
                }
                observables.push(summarize_predictive_observable(
                    obs_entry.name,
                    aligned_observed,
                    &obs_entry.draws,
                ));
            }
            PpcPayload {
                available: true,
                reason: None,
                n_draws_used,
                observables,
            }
        }
        Err(reason) => PpcPayload::unavailable(reason),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_loo_payload(
    source: &str,
    model: &Model,
    model_hash: &str,
    bound: &BoundData,
    reconstructed: &[Draw],
    orig_dim: usize,
    reduced_dim: usize,
    certificates_verified: usize,
    warmup: usize,
    divergences: usize,
) -> LooPayload {
    build_loo_payload_with_fit(model, bound, reconstructed.len(), |max_draws| {
        build_in_memory_fit(
            source,
            model,
            model_hash,
            bound,
            reconstructed,
            orig_dim,
            reduced_dim,
            certificates_verified,
            warmup,
            divergences,
            max_draws,
        )
    })
}

fn build_loo_payload_with_fit(
    model: &Model,
    bound: &BoundData,
    total_draws: usize,
    make_fit: impl FnOnce(usize) -> Result<NumFit, String>,
) -> LooPayload {
    if total_draws < MIN_LOO_DRAWS_REQUIRED {
        return LooPayload::unavailable(format!(
            "need at least {MIN_LOO_DRAWS_REQUIRED} posterior draws for PSIS-LOO"
        ));
    }
    let n_obs_est = count_observed_terms(model, bound);
    if n_obs_est == 0 {
        return LooPayload::unavailable("model has no `observe` likelihood factors for PSIS-LOO");
    }
    if n_obs_est > MAX_LOO_OBS {
        return LooPayload::unavailable(format!(
            "auto PSIS-LOO skipped for {n_obs_est} observations (browser limit is {MAX_LOO_OBS}); \
             use CLI `numenomics loo` for large datasets"
        ));
    }
    let loo_draw_budget =
        (MAX_LOO_CELLS / n_obs_est.max(1)).clamp(MIN_LOO_DRAWS_BUDGET, MAX_LOO_DRAWS);
    let max_loo_draws = total_draws.min(loo_draw_budget);

    let fit = match make_fit(max_loo_draws) {
        Ok(fit) => fit,
        Err(reason) => return LooPayload::unavailable(reason),
    };

    match compute_loo(&fit, bound) {
        Ok(res) => {
            let pareto_k_truncated = res.pointwise_pareto_k.len() > MAX_LOO_PARETO_K;
            let pareto_k = res
                .pointwise_pareto_k
                .iter()
                .take(MAX_LOO_PARETO_K)
                .map(|&k| finite_opt(k))
                .collect();
            LooPayload {
                available: true,
                reason: None,
                elpd_loo: finite_opt(res.elpd_loo),
                se_elpd_loo: finite_opt(res.se_elpd_loo),
                p_loo: finite_opt(res.p_loo),
                waic: finite_opt(-2.0 * res.elpd_waic),
                elpd_waic: finite_opt(res.elpd_waic),
                p_waic: finite_opt(res.p_waic),
                max_pareto_k: finite_opt(res.max_pareto_k),
                n_obs: res.n_obs,
                n_draws: res.n_draws,
                pareto_k,
                pareto_k_truncated,
                k_counts: LooKCountsJson {
                    good: res.n_k_good,
                    ok: res.n_k_ok,
                    bad: res.n_k_bad,
                    very_bad: res.n_k_very_bad,
                },
            }
        }
        Err(reason) => LooPayload::unavailable(reason),
    }
}

fn finite_opt(v: f64) -> Option<f64> {
    if v.is_finite() { Some(v) } else { None }
}

fn parse_data_json(data_json: &str, model: &Model) -> Result<BoundData, String> {
    let trimmed = data_json.trim();
    if trimmed.is_empty() {
        return Ok(BoundData::new());
    }
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid data JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "data JSON root must be an object".to_owned())?;

    let mut bound = BoundData::new();
    if let Some(dims_val) = obj.get("dims") {
        let dims_obj = dims_val
            .as_object()
            .ok_or_else(|| "data JSON field `dims` must be an object".to_owned())?;
        for (name, size_val) in dims_obj {
            bound.dim_sizes.insert(
                name.clone(),
                value_as_usize(size_val, &format!("dims.{name}"))?,
            );
        }
    }

    // Collect top-level dynamic dimension sizes before parsing arrays so nested
    // shapes can be checked regardless of JSON key order.
    for (key, item) in obj {
        if key != "dims"
            && item.is_number()
            && is_dynamic_dim_name(model, key)
            && model.var_by_name(key).is_none()
        {
            bound
                .dim_sizes
                .insert(key.clone(), value_as_usize(item, key)?);
        }
    }

    for (key, item) in obj {
        if key == "dims" {
            continue;
        }
        match item {
            Value::Array(_) => {
                let mut leaves = Vec::new();
                let shape = flatten_array(item, key, &mut leaves)?;
                validate_nested_array_shape(model, &bound.dim_sizes, key, &shape)?;
                if is_int_like_var(model, key) {
                    let ints = leaves
                        .iter()
                        .map(|(path, v)| value_as_i64(v, path))
                        .collect::<Result<_, _>>()?;
                    bound.ints.insert(key.clone(), ints);
                } else {
                    let reals = leaves
                        .iter()
                        .map(|(path, v)| value_as_f64(v, path))
                        .collect::<Result<_, _>>()?;
                    bound.reals.insert(key.clone(), reals);
                }
            }
            Value::Number(_) => {
                if is_dynamic_dim_name(model, key) && model.var_by_name(key).is_none() {
                    // Already inserted in the dimension pass above.
                } else if is_int_like_var(model, key) {
                    bound
                        .ints
                        .insert(key.clone(), vec![value_as_i64(item, key)?]);
                } else {
                    bound
                        .reals
                        .insert(key.clone(), vec![value_as_f64(item, key)?]);
                }
            }
            Value::Bool(_) if is_int_like_var(model, key) => {
                bound
                    .ints
                    .insert(key.clone(), vec![value_as_i64(item, key)?]);
            }
            other => {
                return Err(format!(
                    "unsupported JSON value for `{key}`: expected number or array, got {other}"
                ));
            }
        }
    }

    Ok(bound)
}

/// Appends the scalars of a (nested) JSON array in row-major order, each with its path, and
/// returns the array's shape. Ragged arrays are errors.
fn flatten_array<'v>(
    val: &'v Value,
    path: &str,
    out: &mut Vec<(String, &'v Value)>,
) -> Result<Vec<usize>, String> {
    let Some(items) = val.as_array() else {
        out.push((path.to_owned(), val));
        return Ok(Vec::new());
    };
    let mut inner: Option<Vec<usize>> = None;
    for (i, item) in items.iter().enumerate() {
        let shape = flatten_array(item, &format!("{path}[{i}]"), out)?;
        match &inner {
            Some(first) if *first != shape => {
                return Err(format!(
                    "ragged array `{path}`: element 0 has shape {first:?}, element {i} has shape {shape:?}"
                ));
            }
            Some(_) => {}
            None => inner = Some(shape),
        }
    }
    let mut shape = vec![items.len()];
    shape.extend(inner.unwrap_or_default());
    Ok(shape)
}

/// Validates nested (rank >= 2) JSON arrays against the model variable's declared
/// dimensions, while keeping 1D flat row-major arrays compatible.
fn validate_nested_array_shape(
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
    key: &str,
    shape: &[usize],
) -> Result<(), String> {
    if shape.len() <= 1 {
        return Ok(());
    }
    let Some(var) = model.var_by_name(key) else {
        return Ok(());
    };
    if var.ty.dims.len() != shape.len() {
        return Err(format!(
            "data field `{key}` has nested shape {shape:?}, expected rank {}",
            var.ty.dims.len()
        ));
    }
    let mut expected = Vec::with_capacity(var.ty.dims.len());
    let mut mismatch = false;
    for (&actual, &dim_id) in shape.iter().zip(&var.ty.dims) {
        let resolved = model.dim(dim_id).and_then(|d| match &d.size {
            Size::Static(n) => Some(*n),
            Size::Dynamic(name) => dim_sizes
                .get(name)
                .or_else(|| dim_sizes.get(&d.name))
                .copied(),
        });
        if let Some(exp) = resolved {
            expected.push(exp.to_string());
            if actual != exp {
                mismatch = true;
            }
        } else {
            expected.push("?".to_owned());
        }
    }
    if mismatch {
        return Err(format!(
            "data field `{key}` has shape {shape:?}, expected [{}]",
            expected.join(", ")
        ));
    }
    Ok(())
}

fn is_int_like_var(model: &Model, name: &str) -> bool {
    model
        .var_by_name(name)
        .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_) | Dtype::Bool))
}

fn is_dynamic_dim_name(model: &Model, name: &str) -> bool {
    model.dims.iter().any(|d| match &d.size {
        Size::Dynamic(dyn_name) => dyn_name == name || d.name == name,
        Size::Static(_) => false,
    })
}

fn value_as_usize(val: &Value, ctx: &str) -> Result<usize, String> {
    let raw = val
        .as_u64()
        .ok_or_else(|| format!("expected non-negative integer for `{ctx}`, got {val}"))?;
    usize::try_from(raw).map_err(|_| format!("integer overflow for `{ctx}`: {raw}"))
}

fn value_as_i64(val: &Value, ctx: &str) -> Result<i64, String> {
    val.as_i64()
        .or_else(|| val.as_bool().map(i64::from))
        .ok_or_else(|| format!("expected integer for `{ctx}`, got {val}"))
}

fn value_as_f64(val: &Value, ctx: &str) -> Result<f64, String> {
    let f = val
        .as_f64()
        .ok_or_else(|| format!("expected number for `{ctx}`, got {val}"))?;
    if !f.is_finite() {
        return Err(format!("non-finite number for `{ctx}`"));
    }
    Ok(f)
}

fn checked_count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            let extent = resolve_dim_len(model, did, dim_sizes);
            prod = prod.checked_mul(extent).ok_or_else(|| {
                format!(
                    "parameter coordinate count overflow for variable `{}`",
                    v.name
                )
            })?;
        }
        total = total.checked_add(prod).ok_or_else(|| {
            format!(
                "total parameter coordinate count overflow at variable `{}`",
                v.name
            )
        })?;
    }
    Ok(total)
}

/// Counts the unconstrained coordinates the sampler operates on after bijectors
/// drop redundant entries from simplexes, zero-sum vectors, and triangular matrix factors,
/// using checked arithmetic to prevent silent overflow.
///
/// Mirrors `numenomics_lower::count_reduced_coords` without depending on `numenomics-lower`,
/// which would enable the `parallel` (Rayon) and `faer` features that this crate disables.
fn checked_count_sampling_coords(
    plan: &CompiledPlan,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let transformed = plan.coordinates == CoordinateSpace::Unconstrained;
    let size = |dim: &DimId| resolve_dim_len(&plan.model, *dim, dim_sizes);
    let mut total = 0usize;
    for v in &plan.post_constrained.state_vars {
        let len = checked_count_state_coords(std::slice::from_ref(v), &plan.model, dim_sizes)?;
        let bijector = plan.bijectors.iter().find(|b| transformed && b.var == v.id);
        // Constrained and unconstrained sizes of one transformed block.
        let (from, to) = match bijector.map(|b| &b.bijector) {
            Some(BijectorKind::Simplex { dim } | BijectorKind::ZeroSum { dim }) => {
                let k = size(dim);
                (k, k.saturating_sub(1))
            }
            Some(BijectorKind::CholCorr { dim }) => {
                let k = size(dim);
                let from = k
                    .checked_mul(k)
                    .ok_or_else(|| format!("CholCorr block size overflow for `{}`", v.name))?;
                let to = k
                    .checked_mul(k.saturating_sub(1))
                    .map(|p| p / 2)
                    .ok_or_else(|| {
                        format!("CholCorr unconstrained size overflow for `{}`", v.name)
                    })?;
                (from, to)
            }
            Some(BijectorKind::SpdChol { rows, cols }) => {
                let m = size(rows);
                let n = size(cols);
                let from = m
                    .checked_mul(n)
                    .ok_or_else(|| format!("SpdChol block size overflow for `{}`", v.name))?;
                let upper = n
                    .checked_mul(n.saturating_sub(1))
                    .map(|p| p / 2)
                    .ok_or_else(|| {
                        format!("SpdChol unconstrained size overflow for `{}`", v.name)
                    })?;
                let to = from
                    .checked_sub(upper)
                    .ok_or_else(|| format!("SpdChol requires rows >= cols for `{}`", v.name))?;
                (from, to)
            }
            Some(BijectorKind::Spd { dim }) => {
                let k = size(dim);
                let from = k
                    .checked_mul(k)
                    .ok_or_else(|| format!("Spd block size overflow for `{}`", v.name))?;
                let to = k
                    .checked_add(1)
                    .and_then(|kp1| k.checked_mul(kp1))
                    .map(|p| p / 2)
                    .ok_or_else(|| format!("Spd unconstrained size overflow for `{}`", v.name))?;
                (from, to)
            }
            _ => (1, 1),
        };
        let contrib = if let Some(blocks) = len.checked_div(from) {
            blocks.checked_mul(to).ok_or_else(|| {
                format!(
                    "sampling coordinate count overflow for variable `{}`",
                    v.name
                )
            })?
        } else {
            0
        };
        total = total.checked_add(contrib).ok_or_else(|| {
            format!(
                "total sampling coordinate count overflow at variable `{}`",
                v.name
            )
        })?;
    }
    Ok(total)
}

/// Replaces the dimension counts on the first line of an `explain` report.
fn with_dim_header(explain: &str, orig_dim: usize, reduced_dim: usize) -> String {
    match explain.split_once('\n') {
        Some((first, rest)) if first.contains("sampling dimensions") && orig_dim > 0 => {
            #[allow(clippy::cast_precision_loss)]
            let pct = 100.0 * orig_dim.saturating_sub(reduced_dim) as f64 / orig_dim as f64;
            format!("  {orig_dim} → {reduced_dim} sampling dimensions  ({pct:.2}% reduced)\n{rest}")
        }
        _ => explain.to_owned(),
    }
}

fn resolve_dim_len(model: &Model, dim_id: DimId, dim_sizes: &BTreeMap<String, usize>) -> usize {
    let Some(d) = model.dim(dim_id) else {
        return 1;
    };
    match &d.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => dim_sizes.get(name).copied().unwrap_or(1),
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_passes::compile_plan;

    const SCHOOLS_NUM: &str = r"
module demo.schools

model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

    const SCHOOLS_STAN: &str = r"
data {
  int<lower=1> School;
  int<lower=1> Obs;
  array[Obs] int<lower=1, upper=School> school;
  vector[Obs] y;
}
parameters {
  real mu;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[School] alpha;
}
model {
  mu ~ normal(0, 5);
  tau ~ normal(0, 5);
  sigma ~ exponential(1);
  alpha ~ normal(mu, tau);
  y ~ normal(alpha[school], sigma);
}
generated quantities {
  vector[School] school_mean = alpha;
}
";

    const UNGUARDED_HMM: &str = r"model bad_hmm[seq Time, State](
    pi: simplex[State],
    trans: simplex[State][State],
    mu: real[State],
    sigma: positive,
    y: real[Time]
) {
    plate t in Time {
        z[t]: finite[State] ~ categorical(trans[z[t - 1]])
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

    #[test]
    fn wasm_ppl_check_explain_and_stan_import_roundtrip() {
        let ok_raw = check_num_json(SCHOOLS_NUM, Some("schools"));
        let ok_v: Value = serde_json::from_str(&ok_raw).expect("valid check JSON");
        assert_eq!(ok_v["ok"], true);
        assert_eq!(ok_v["model_name"], "schools");
        assert_eq!(ok_v["params"], 4);
        assert_eq!(ok_v["diagnostics"].as_array().map(Vec::len), Some(0));

        let bad_raw = check_num_json(UNGUARDED_HMM, None);
        let bad_v: Value = serde_json::from_str(&bad_raw).expect("valid N30 check JSON");
        assert_eq!(bad_v["ok"], false);
        assert!(
            bad_v["diagnostics"]
                .as_array()
                .expect("diags")
                .iter()
                .any(|d| d["code"] == "N30"),
            "expected N30 diagnostic, got {bad_raw}"
        );

        let explain_raw = explain_num_json(
            SCHOOLS_NUM,
            r#"{"School":10000,"Obs":50000}"#,
            Some("schools"),
            6,
        )
        .expect("explain_num_json");
        let explain_v: Value = serde_json::from_str(&explain_raw).expect("valid explain JSON");
        assert_eq!(explain_v["orig_dim"], 10_003);
        assert_eq!(explain_v["reduced_dim"], 3);
        assert_eq!(explain_v["certificates_verified"], 1);

        let import_raw =
            import_stan_to_num_json(SCHOOLS_STAN, Some("demo.schools"), Some("schools"))
                .expect("import_stan_to_num_json");
        let import_v: Value = serde_json::from_str(&import_raw).expect("valid import JSON");
        assert_eq!(import_v["model_hash"], ok_v["hash"]);
        let formatted = format_num_str(import_v["num_source"].as_str().expect("num_source"))
            .expect("format roundtrip");
        assert_eq!(
            formatted,
            import_v["num_source"].as_str().expect("num_source")
        );
    }

    const HMM_NUM: &str = r"
module demo.hmm

model hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
        sigma[s]: positive ~ half_normal(2)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";

    #[test]
    fn wasm_ppl_sample_schools_collapses_and_reconstructs() {
        let data_json = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let raw = sample_num_json(SCHOOLS_NUM, data_json, Some("schools"), 2, 50, 60, 42, None)
            .expect("sample_num_json");
        let v: Value = serde_json::from_str(&raw).expect("valid sample JSON");
        assert_eq!(v["model_name"], "schools");
        assert_eq!(v["orig_dim"], 11);
        assert_eq!(v["reduced_dim"], 3);
        assert_eq!(v["total_params"], 11);
        assert_eq!(v["certificates_verified"], 1);
        assert_eq!(v["total_draws"], 120);

        let summaries = v["summaries"].as_array().expect("summaries array");
        assert!(
            summaries.iter().any(|s| s["name"] == "mu"),
            "missing mu summary: {summaries:?}"
        );
        assert!(
            summaries.iter().any(|s| s["name"] == "tau"),
            "missing tau summary: {summaries:?}"
        );
        assert!(
            summaries.iter().any(|s| s["name"] == "sigma"),
            "missing sigma summary: {summaries:?}"
        );
        assert!(
            summaries.iter().any(|s| s["name"] == "alpha[0]"),
            "missing reconstructed alpha[0] summary: {summaries:?}"
        );
    }

    #[test]
    fn wasm_ppl_pass3_hmm_explain_and_sample() {
        let data_json = r#"{
            "dims": { "Time": 10, "State": 2 },
            "y": [-2.2, -1.9, -2.1, -1.8, 2.0, 2.3, 1.9, 2.1, -2.0, 2.2]
        }"#;
        let explain_raw =
            explain_num_json(HMM_NUM, data_json, Some("hmm"), 6).expect("explain hmm");
        let explain_v: Value = serde_json::from_str(&explain_raw).expect("valid HMM explain JSON");
        assert_eq!(explain_v["model_name"], "hmm");
        assert_eq!(explain_v["orig_dim"], 20);
        assert_eq!(explain_v["reduced_dim"], 7);
        assert_eq!(explain_v["hmm_marginals"], 1);
        assert!(
            explain_v["certificates_verified"]
                .as_u64()
                .is_some_and(|n| n >= 1),
            "expected at least 1 verified Pass 3 certificate: {explain_raw}"
        );
        assert!(
            explain_v["explain_text"]
                .as_str()
                .is_some_and(|t| t.contains("hmm.forward_marginal")),
            "expected hmm.forward_marginal in explain_text: {explain_raw}"
        );
        assert!(
            explain_v["decisions"]
                .as_array()
                .expect("decisions array")
                .iter()
                .any(|d| d["pass"] == 3
                    && d["status"] == "fired"
                    && d["certificate_digest"].is_string()),
            "expected fired Pass 3 decision with certificate_digest: {explain_raw}"
        );

        let sample_raw = sample_num_json(HMM_NUM, data_json, Some("hmm"), 2, 50, 60, 42, None)
            .expect("sample hmm");
        let v: Value = serde_json::from_str(&sample_raw).expect("valid HMM sample JSON");
        assert_eq!(v["model_name"], "hmm");
        assert_eq!(v["orig_dim"], 20);
        assert_eq!(v["reduced_dim"], 7);
        assert_eq!(v["hmm_marginals"], 1);
        assert!(
            v["certificates_verified"].as_u64().is_some_and(|n| n >= 1),
            "expected at least 1 verified Pass 3 certificate: {sample_raw}"
        );
        assert_eq!(v["total_draws"], 120);

        let summaries = v["summaries"].as_array().expect("summaries array");
        for required in ["pi[0]", "trans[0]", "mu[0]", "sigma[0]", "z[0]", "z[9]"] {
            assert!(
                summaries.iter().any(|s| s["name"] == required),
                "missing `{required}` summary: {summaries:?}"
            );
        }
        for s in summaries {
            for field in ["mean", "sd", "q05", "q50", "q95"] {
                assert!(
                    s[field].as_f64().is_some_and(f64::is_finite),
                    "non-finite `{field}` in summary {s}"
                );
            }
            assert!(
                s["ess_bulk"].as_f64().is_some_and(f64::is_finite),
                "non-finite ess_bulk in summary {s}"
            );
        }
        let z0_mean = summaries
            .iter()
            .find(|s| s["name"] == "z[0]")
            .and_then(|s| s["mean"].as_f64())
            .expect("z[0] mean");
        assert!(
            (0.0..=1.0).contains(&z0_mean),
            "expected z[0] mean in [0, 1], got {z0_mean}"
        );
    }

    const RADON_NUM: &str = r"
module demo.radon

model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

    #[test]
    fn wasm_ppl_pass4_radon_varying_slopes_explain_receipt_and_sample() {
        let data_json = r#"{
            "dims": { "Group": 6, "K": 2, "Obs": 18 },
            "X": [
                1.0, -1.2, 1.0,  0.1, 1.0,  1.1,
                1.0, -0.9, 1.0,  0.2, 1.0,  1.4,
                1.0, -1.4, 1.0, -0.1, 1.0,  0.9,
                1.0, -0.7, 1.0,  0.3, 1.0,  1.3,
                1.0, -1.1, 1.0,  0.0, 1.0,  1.2,
                1.0, -1.0, 1.0,  0.4, 1.0,  1.5
            ],
            "group": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
            "y": [
                2.95, 1.65, 0.78,
                1.61, 1.16, 0.45,
                3.21, 1.66, 0.56,
                1.14, 0.84, 0.34,
                3.04, 2.02, 1.19,
                2.05, 1.31, 0.55
            ]
        }"#;

        let explain_raw = explain_num_json(RADON_NUM, data_json, Some("varying_slopes"), 6)
            .expect("explain radon");
        let explain_v: Value = serde_json::from_str(&explain_raw).expect("valid radon JSON");
        assert_eq!(explain_v["model_name"], "varying_slopes");
        assert_eq!(explain_v["mv_eliminations"], 1);
        assert_eq!(explain_v["certificates_verified"], 1);
        let orig_dim = explain_v["orig_dim"].as_u64().expect("orig_dim");
        let reduced_dim = explain_v["reduced_dim"].as_u64().expect("reduced_dim");
        assert!(
            reduced_dim < orig_dim,
            "expected dim reduction, got {orig_dim} -> {reduced_dim}"
        );
        assert!(
            explain_v["mermaid"]
                .as_str()
                .is_some_and(|m| m.contains("flowchart")),
            "expected Mermaid flowchart in explain response: {explain_raw}"
        );
        let receipt: VerificationReceipt =
            serde_json::from_value(explain_v["receipt"].clone()).expect("valid receipt JSON");
        assert!(
            receipt.verify_digest(),
            "receipt digest verification failed"
        );
        assert_eq!(receipt.proven.len(), 1);
        assert_eq!(receipt.proven[0].rule, RULE_LOGQUAD_BLOCK_DIAG_MV);
        assert!(
            explain_v["decisions"]
                .as_array()
                .expect("decisions array")
                .iter()
                .any(|d| d["pass"] == 4
                    && d["rule"] == RULE_LOGQUAD_BLOCK_DIAG_MV
                    && d["status"] == "fired"
                    && d["certificate_digest"].as_str()
                        == Some(receipt.proven[0].cert_digest.as_str())),
            "expected Pass 4 mv decision digest to match receipt: {explain_raw}"
        );

        let sample_raw = sample_num_json(
            RADON_NUM,
            data_json,
            Some("varying_slopes"),
            2,
            40,
            40,
            42,
            None,
        )
        .expect("sample radon");
        let sample_v: Value = serde_json::from_str(&sample_raw).expect("valid sample JSON");
        assert_eq!(sample_v["model_name"], "varying_slopes");
        assert_eq!(sample_v["mv_eliminations"], 1);
        assert_eq!(sample_v["certificates_verified"], 1);
        assert_eq!(sample_v["orig_dim"], orig_dim);
        assert_eq!(sample_v["reduced_dim"], reduced_dim);
        assert_eq!(sample_v["total_draws"], 80);

        let summaries = sample_v["summaries"].as_array().expect("summaries array");
        for required in ["mu[0]", "mu[1]", "tau[0]", "tau[1]", "sigma", "beta[0]"] {
            assert!(
                summaries.iter().any(|s| s["name"] == required),
                "missing `{required}` summary: {summaries:?}"
            );
        }
        for s in summaries {
            for field in ["mean", "sd", "q05", "q50", "q95"] {
                assert!(
                    s[field].as_f64().is_some_and(f64::is_finite),
                    "non-finite `{field}` in summary {s}"
                );
            }
        }
    }

    #[test]
    fn wasm_ppl_pass1_fp_stabilize_explain_and_receipt() {
        let src = r"
model fp_wasm[Obs](w: real[Obs], z: real[Obs]) {
    raw ~ normal(0, 1)
    scale = log(1 + exp(raw))
    plate i in Obs {
        observe z[i] ~ normal(exp(raw * w[i]) - 1, scale)
    }
}
";
        let data_json = r#"{ "dims": { "Obs": 3 }, "w": [0.2, -0.5, 0.8], "z": [0.1, 0.3, -0.2] }"#;
        let explain_raw = explain_num_json(src, data_json, Some("fp_wasm"), 6).expect("explain");
        let v: Value = serde_json::from_str(&explain_raw).expect("valid JSON");
        assert_eq!(v["fp_stabilizations"], 1);
        assert_eq!(v["certificates_verified"], 1);
        assert!(
            v["mermaid"]
                .as_str()
                .is_some_and(|m| m.contains("Pass 1: FP Stabilize 2 expr(s)")),
            "expected Pass 1 node in mermaid: {explain_raw}"
        );
        let receipt: VerificationReceipt =
            serde_json::from_value(v["receipt"].clone()).expect("receipt");
        assert!(receipt.verify_digest());
        assert_eq!(receipt.proven.len(), 1);
        assert_eq!(receipt.proven[0].rule, RULE_FP_STABILIZE);
        assert!(
            v["decisions"]
                .as_array()
                .expect("decisions")
                .iter()
                .any(|d| d["pass"] == 1
                    && d["rule"] == RULE_FP_STABILIZE
                    && d["status"] == "fired"
                    && d["certificate_digest"].as_str()
                        == Some(receipt.proven[0].cert_digest.as_str())),
            "expected Pass 1 decision digest matching receipt: {explain_raw}"
        );
    }

    /// Presets offered by the docs playground (`site/docs/src/data/playground-presets.json`
    /// is a copy of this file).
    const PRESETS: &str = include_str!("../playground/presets.json");

    fn json(raw: &str) -> Value {
        serde_json::from_str(raw).expect("valid JSON")
    }

    /// `(id, .num source, data JSON)` of every preset that compiles, with Stan imported first.
    fn runnable_presets() -> Vec<(String, String, String)> {
        let presets = json(PRESETS);
        let mut out = Vec::new();
        for p in presets.as_array().expect("preset array") {
            let id = p["id"].as_str().expect("id");
            if id == "hmm_n30" {
                continue;
            }
            let mut source = p["source"].as_str().expect("source").to_owned();
            if p["lang"] == "stan" {
                let raw =
                    import_stan_to_num_json(&source, p["module"].as_str(), p["model"].as_str())
                        .unwrap_or_else(|e| panic!("{id}: import: {e}"));
                json(&raw)["num_source"]
                    .as_str()
                    .expect("num_source")
                    .clone_into(&mut source);
            }
            out.push((id.to_owned(), source, p["data"].to_string()));
        }
        assert_eq!(out.len(), 6);
        out
    }

    #[test]
    fn playground_presets_check_format_and_explain() {
        for (id, source, data) in runnable_presets() {
            let check = json(&check_num_json(&source, None));
            assert_eq!(check["ok"], true, "{id}: {check}");

            let formatted = format_num_str(&source).unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(format_num_str(&formatted).as_ref(), Ok(&formatted), "{id}");
            let reformatted = json(&check_num_json(&formatted, None));
            assert_eq!(reformatted["hash"], check["hash"], "{id}");

            let explain = explain_num_json(&source, &data, None, 6);
            let explain = json(&explain.unwrap_or_else(|e| panic!("{id}: explain: {e}")));
            let (orig, reduced) = match id.as_str() {
                "schools" | "schools_stan" => (11, 3),
                "schools_logit" => (10, 10),
                "hmm" => (20, 7),
                "custom_dist" => (3, 3),
                "radon" => (21, 6),
                other => panic!("no expected dimensions for `{other}`"),
            };
            assert_eq!(explain["orig_dim"], orig, "{id}");
            assert_eq!(explain["reduced_dim"], reduced, "{id}");
        }
    }

    #[test]
    fn playground_scale_dims_explain_but_do_not_sample() {
        for p in json(PRESETS).as_array().expect("preset array") {
            if p["scaleDims"].is_null() {
                continue;
            }
            let source = p["source"].as_str().expect("source");
            let imported;
            let source = if p["lang"] == "stan" {
                imported = json(&import_stan_to_num_json(source, None, None).expect("Stan import"));
                imported["num_source"].as_str().expect("num_source")
            } else {
                source
            };
            let dims = p["scaleDims"].to_string();
            let explain = json(&explain_num_json(source, &dims, None, 6).expect("explain"));
            assert!(explain["reduced_dim"].as_u64() < Some(20), "{explain}");
            let err = sample_num_json(source, &dims, None, 1, 10, 10, 1, None).unwrap_err();
            assert!(err.contains("missing"), "{err}");
        }
    }

    #[test]
    fn playground_n30_preset_reports_a_counterexample() {
        let presets = json(PRESETS);
        let preset = presets
            .as_array()
            .and_then(|a| a.iter().find(|p| p["id"] == "hmm_n30"))
            .expect("hmm_n30 preset");
        let source = preset["source"].as_str().expect("source");
        let check = json(&check_num_json(source, None));
        assert_eq!(check["ok"], false);
        let diag = &check["diagnostics"][0];
        assert_eq!(diag["code"], "N30", "{diag}");
        assert_eq!(diag["counterexample"]["Time"], 0, "{diag}");
        let formatted = format_num_str(source).expect("format N30");
        assert_eq!(format_num_str(&formatted).as_ref(), Ok(&formatted));
        let explain = explain_num_json(source, "{}", None, 6).unwrap_err();
        assert!(
            explain.contains("N30") && explain.contains("Time = 0"),
            "{explain}"
        );
        for sampler in Sampler::ALL {
            let err =
                sample_num_json(source, "{}", None, 1, 10, 10, 1, Some(sampler.id())).unwrap_err();
            assert!(err.contains("N30"), "{err}");
        }
    }

    /// Every sampler converges on every preset and agrees with NUTS within Monte Carlo error.
    #[test]
    fn playground_presets_sample_with_every_sampler() {
        for (id, source, data) in runnable_presets() {
            let run = |sampler: Option<&str>| {
                let raw = sample_num_json(&source, &data, None, 4, 500, 500, 42, sampler);
                json(&raw.unwrap_or_else(|e| panic!("{id}/{sampler:?}: {e}")))
            };
            let nuts = run(None);
            assert_eq!(nuts["sampler"], "nuts");
            for sampler in Sampler::ALL {
                let res = run(Some(sampler.id()));
                let ctx = format!("{id}/{}", sampler.id());
                assert_eq!(res["sampler"], sampler.id(), "{ctx}");
                assert_eq!(res["total_draws"], 2000, "{ctx}");
                assert_eq!(res["warmup"].is_null(), !sampler.uses_warmup(), "{ctx}");
                let rows = res["summaries"].as_array().expect("summaries");
                let reference = nuts["summaries"].as_array().expect("summaries");
                assert!(!rows.is_empty(), "{ctx}");
                assert_eq!(rows.len(), reference.len(), "{ctx}");
                for (row, base) in rows.iter().zip(reference) {
                    let num = |r: &Value, k: &str| r[k].as_f64().expect("finite summary");
                    assert_eq!(row["name"], base["name"], "{ctx}");
                    for key in ["mean", "sd", "q05", "q50", "q95", "ess_bulk"] {
                        assert!(num(row, key).is_finite(), "{ctx}: {row}");
                    }
                    let Some(rhat) = row["rhat"].as_f64() else {
                        assert!(num(row, "sd") < 1e-9, "{ctx}: no R-hat: {row}");
                        continue;
                    };
                    assert!(rhat < 1.05, "{ctx}: {row}");
                    let var = |r: &Value| num(r, "sd").powi(2) / num(r, "ess_bulk").max(1.0);
                    let mcse = (var(row) + var(base)).sqrt();
                    let gap = (num(row, "mean") - num(base, "mean")).abs();
                    assert!(gap < 5.0 * mcse, "{ctx}: {row} vs {base}");
                }
            }
        }
    }

    #[test]
    fn mams_does_not_silently_switch_to_hmc() {
        let source = "model scalar() { x ~ normal(0, 1) }";
        let err = sample_num_json(source, "{}", None, 1, 10, 10, 1, Some("mams")).unwrap_err();
        assert!(err.contains("at least two sampling dimensions"), "{err}");
    }

    #[test]
    fn sampler_names_are_listed_and_validated() {
        let listed = json(&list_samplers());
        let ids: Vec<&str> = listed
            .as_array()
            .expect("array")
            .iter()
            .map(|s| s["id"].as_str().expect("id"))
            .collect();
        assert_eq!(ids, ["nuts", "cascade", "mams"]);
        assert_eq!(listed[1]["uses_warmup"], false);
        assert_eq!(Sampler::parse(None), Ok(Sampler::Nuts));
        assert_eq!(Sampler::parse(Some("Cascade")), Ok(Sampler::Cascade));
        let err = Sampler::parse(Some("gibbs")).unwrap_err();
        assert!(err.contains("nuts, cascade, mams"), "{err}");
    }

    /// Verifies that `explain` and `sample` report unconstrained dimension counts for both
    /// a 4-element simplex and a 3x3 correlation Cholesky factor.
    #[test]
    fn explain_and_sample_report_the_dimension_the_sampler_uses() {
        let source = "model dims[K, C, N](y: real[N]) {
    p: simplex[K] ~ dirichlet(ones(K))
    l: chol_corr[C] ~ lkj_corr_chol(2)
    m ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(m, 1)
    }
}
";
        let data = r#"{"dims": {"K": 4, "C": 3, "N": 2}, "y": [0.1, 0.4]}"#;
        let explain = json(&explain_num_json(source, data, None, 6).expect("explain"));
        let sample =
            json(&sample_num_json(source, data, None, 1, 20, 20, 1, None).expect("sample"));
        // Unconstrained: (4 - 1) + 3 * 2 / 2 + 1 = 7; constrained: 4 + 9 + 1 = 14.
        for res in [&explain, &sample] {
            assert_eq!(
                (&res["orig_dim"], &res["reduced_dim"]),
                (&14.into(), &7.into())
            );
        }
        let text = explain["explain_text"].as_str().expect("text");
        assert!(
            text.starts_with("  14 → 7 sampling dimensions  (50.00% reduced)"),
            "{text}"
        );
    }

    #[test]
    fn nested_data_arrays_match_flat_ones_and_ragged_ones_fail() {
        let model = compile_source(RADON_NUM, &ModuleRegistry::new(), None).expect("model");
        let nested = parse_data_json(r#"{"X": [[1, 2], [3, 4]], "group": [0, 1]}"#, &model);
        let flat = parse_data_json(r#"{"X": [1, 2, 3, 4], "group": [0, 1]}"#, &model);
        let transposed = parse_data_json(
            r#"{"dims": {"Group": 2, "Obs": 3, "K": 2}, "X": [[1, 2, 3], [4, 5, 6]]}"#,
            &model,
        )
        .unwrap_err();
        assert!(
            transposed.contains("shape [2, 3], expected [3, 2]"),
            "{transposed}"
        );
        assert_eq!(nested.expect("nested").reals, flat.expect("flat").reals);
        let err = parse_data_json(r#"{"X": [[1, 2], [3]]}"#, &model).unwrap_err();
        assert!(err.contains("ragged array `X`"), "{err}");
    }

    #[test]
    fn wasm_ppl_sample_inspection_fields_on_hierarchical_normal() {
        let data_json = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let raw = sample_num_json(
            SCHOOLS_NUM,
            data_json,
            Some("schools"),
            2,
            80,
            100,
            42,
            None,
        )
        .expect("sample_num_json");
        let v = json(&raw);

        // 1. Enriched summaries: ess_tail and mcse alongside existing fields.
        let summaries = v["summaries"].as_array().expect("summaries");
        assert_eq!(summaries.len(), 11);
        for s in summaries {
            let sd = s["sd"].as_f64().expect("finite sd");
            let ess_bulk = s["ess_bulk"].as_f64().expect("finite ess_bulk");
            let ess_tail = s["ess_tail"].as_f64().expect("finite ess_tail");
            assert!(ess_bulk > 0.0, "expected positive ess_bulk: {s}");
            assert!(ess_tail > 0.0, "expected positive ess_tail: {s}");
            let mcse = s["mcse"].as_f64().expect("finite mcse");
            let expected_mcse = sd / ess_bulk.sqrt();
            assert!(
                (mcse - expected_mcse).abs() < 1e-12,
                "mcse mismatch: got {mcse}, expected {expected_mcse}"
            );
        }

        // 2. Per-chain trace draws for trace / Rank-ECDF plots.
        assert_eq!(v["chain_draws_truncated"], false);
        assert_eq!(v["chain_draws_total_params"], 11);
        let traces = v["chain_draws"].as_array().expect("chain_draws");
        assert_eq!(traces.len(), 11);
        assert_eq!(traces[0]["name"], "mu");
        let mu_chains = traces[0]["chains"].as_array().expect("mu chains");
        assert_eq!(mu_chains.len(), 2);
        assert_eq!(mu_chains[0].as_array().expect("chain 0").len(), 100);
        assert_eq!(mu_chains[1].as_array().expect("chain 1").len(), 100);

        // 3. Posterior predictive checks.
        let ppc = &v["ppc"];
        assert_eq!(ppc["available"], true, "ppc: {ppc}");
        assert!(ppc["reason"].is_null());
        assert_eq!(ppc["n_draws_used"], 200);
        let obs = &ppc["observables"].as_array().expect("ppc observables")[0];
        assert_eq!(obs["name"], "y");
        assert_eq!(obs["n_obs"], 8);
        assert_eq!(obs["obs_truncated"], false);
        assert_eq!(obs["observed"].as_array().expect("observed").len(), 8);
        for q in ["q05", "q25", "q50", "q75", "q95"] {
            assert_eq!(obs[q].as_array().expect(q).len(), 8);
        }
        for i in 0..8 {
            let q05 = obs["q05"][i].as_f64().expect("q05");
            let q25 = obs["q25"][i].as_f64().expect("q25");
            let q50 = obs["q50"][i].as_f64().expect("q50");
            let q75 = obs["q75"][i].as_f64().expect("q75");
            let q95 = obs["q95"][i].as_f64().expect("q95");
            assert!(q05 <= q25 && q25 <= q50 && q50 <= q75 && q75 <= q95);
        }
        let sample_draws = obs["sample_draws"].as_array().expect("sample_draws");
        assert_eq!(sample_draws.len(), MAX_PREDICTIVE_SAMPLE_DRAWS);
        assert_eq!(sample_draws[0].as_array().expect("draw 0").len(), 8);

        // 4. PSIS-LOO & WAIC.
        let loo = &v["loo"];
        assert_eq!(loo["available"], true, "loo: {loo}");
        assert!(loo["reason"].is_null());
        assert_eq!(loo["n_obs"], 8);
        assert_eq!(loo["n_draws"], 200);
        assert_eq!(loo["pareto_k_truncated"], false);
        for field in [
            "elpd_loo",
            "se_elpd_loo",
            "p_loo",
            "waic",
            "elpd_waic",
            "p_waic",
            "max_pareto_k",
        ] {
            assert!(
                loo[field].as_f64().is_some_and(f64::is_finite),
                "expected finite `{field}` in loo: {loo}"
            );
        }
        let pareto_k = loo["pareto_k"].as_array().expect("pareto_k");
        assert_eq!(pareto_k.len(), 8);
        let k_sum = loo["k_counts"]["good"].as_u64().expect("good")
            + loo["k_counts"]["ok"].as_u64().expect("ok")
            + loo["k_counts"]["bad"].as_u64().expect("bad")
            + loo["k_counts"]["very_bad"].as_u64().expect("very_bad");
        assert_eq!(k_sum, 8);
    }

    #[test]
    fn wasm_ppl_sample_inspection_non_gaussian_poisson_and_bernoulli() {
        let poisson_src = r"
model poisson_reg[Obs](x: real[Obs], y: int[Obs]) {
    a ~ normal(0, 2)
    b ~ normal(0, 1)
    plate i in Obs {
        observe y[i] ~ poisson_log(a + b * x[i])
    }
}
";
        let poisson_data = r#"{
            "dims": { "Obs": 10 },
            "x": [-1.5, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.2, 1.5],
            "y": [1, 1, 2, 2, 3, 4, 5, 6, 9, 11]
        }"#;
        let pv = json(
            &sample_num_json(poisson_src, poisson_data, None, 2, 80, 80, 17, None)
                .expect("sample poisson"),
        );
        assert_eq!(pv["ppc"]["available"], true, "poisson ppc: {}", pv["ppc"]);
        assert_eq!(
            pv["ppc"]["observables"][0]["observed"]
                .as_array()
                .expect("observed")
                .len(),
            10
        );
        assert_eq!(pv["loo"]["available"], true, "poisson loo: {}", pv["loo"]);
        assert_eq!(pv["loo"]["n_obs"], 10);
        assert!(pv["loo"]["elpd_loo"].as_f64().is_some_and(f64::is_finite));

        let bern_src = r"
model bern_reg[Obs](x: real[Obs], y: int[Obs]) {
    a ~ normal(0, 2)
    b ~ normal(0, 2)
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(a + b * x[i])
    }
}
";
        let bern_data = r#"{
            "dims": { "Obs": 10 },
            "x": [-2.0, -1.5, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 1.5, 2.0],
            "y": [0, 0, 0, 0, 1, 0, 1, 1, 1, 1]
        }"#;
        let bv = json(
            &sample_num_json(bern_src, bern_data, None, 2, 80, 80, 23, None)
                .expect("sample bernoulli"),
        );
        assert_eq!(bv["ppc"]["available"], true, "bernoulli ppc: {}", bv["ppc"]);
        assert_eq!(bv["loo"]["available"], true, "bernoulli loo: {}", bv["loo"]);
        assert_eq!(bv["loo"]["n_obs"], 10);
        assert!(bv["loo"]["waic"].as_f64().is_some_and(f64::is_finite));
    }

    #[test]
    fn wasm_ppl_prior_predictive_returns_finite_quantiles_and_sample_draws() {
        let data_json = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let raw_a = prior_predictive_num_json(SCHOOLS_NUM, data_json, Some("schools"), 60, 123)
            .expect("prior_predictive_num_json");
        let raw_b = prior_predictive_num_json(SCHOOLS_NUM, data_json, Some("schools"), 60, 123)
            .expect("prior_predictive_num_json deterministic");
        assert_eq!(raw_a, raw_b, "prior predictive must be deterministic");

        let v = json(&raw_a);
        assert_eq!(v["model_name"], "schools");
        assert_eq!(v["n_draws"], 60);
        assert_eq!(v["seed"], 123);
        let obs = &v["observables"].as_array().expect("observables")[0];
        assert_eq!(obs["name"], "y");
        assert_eq!(obs["n_obs"], 8);
        assert_eq!(obs["obs_truncated"], false);
        assert_eq!(obs["observed"].as_array().expect("observed").len(), 8);
        assert_eq!(
            obs["sample_draws"].as_array().expect("sample_draws").len(),
            MAX_PREDICTIVE_SAMPLE_DRAWS
        );
        for i in 0..8 {
            let q05 = obs["q05"][i].as_f64().expect("q05");
            let q25 = obs["q25"][i].as_f64().expect("q25");
            let q50 = obs["q50"][i].as_f64().expect("q50");
            let q75 = obs["q75"][i].as_f64().expect("q75");
            let q95 = obs["q95"][i].as_f64().expect("q95");
            assert!(
                q05.is_finite()
                    && q95.is_finite()
                    && q05 <= q25
                    && q25 <= q50
                    && q50 <= q75
                    && q75 <= q95,
                "invalid prior predictive quantiles at {i}: {obs}"
            );
        }
    }

    #[test]
    fn wasm_ppl_graceful_unavailable_ppc_and_loo_without_failing_sample() {
        let prior_only = r"
model prior_only() {
    mu ~ normal(0, 1)
    sigma: positive ~ exponential(1)
}
";
        let v = json(
            &sample_num_json(prior_only, "{}", None, 2, 30, 40, 7, None)
                .expect("sample prior_only"),
        );
        assert_eq!(v["model_name"], "prior_only");
        assert_eq!(v["ppc"]["available"], false);
        assert!(
            v["ppc"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("observe")),
            "expected actionable ppc reason: {}",
            v["ppc"]
        );
        assert_eq!(v["loo"]["available"], false);
        assert!(
            v["loo"]["reason"].as_str().is_some_and(|r| !r.is_empty()),
            "expected actionable loo reason: {}",
            v["loo"]
        );
        assert_eq!(v["chain_draws"].as_array().expect("traces").len(), 2);

        let pp_err = prior_predictive_num_json(prior_only, "{}", None, 10, 7).unwrap_err();
        assert!(pp_err.contains("observe"), "{pp_err}");
    }

    #[test]
    fn wasm_ppl_chain_draws_truncates_cleanly_on_many_params() {
        let big_model = r"
model many_params[K]() {
    plate k in K {
        x[k] ~ normal(0, 1)
    }
}
";
        let v = json(
            &sample_num_json(
                big_model,
                r#"{"dims": {"K": 70}}"#,
                None,
                2,
                20,
                20,
                9,
                None,
            )
            .expect("sample big_model"),
        );
        assert_eq!(v["chain_draws_truncated"], true);
        assert_eq!(v["chain_draws_total_params"], 70);
        assert_eq!(
            v["chain_draws"].as_array().expect("traces").len(),
            MAX_TRACE_PARAMS
        );
    }

    #[test]
    fn wasm_ppl_ppc_and_loo_succeed_above_200_draws() {
        let data_json = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        // 2x120 = 240 draws (Playground default)
        let v240 = json(
            &sample_num_json(
                SCHOOLS_NUM,
                data_json,
                Some("schools"),
                2,
                60,
                120,
                42,
                None,
            )
            .expect("sample 2x120"),
        );
        assert_eq!(v240["ppc"]["available"], true, "ppc 240: {}", v240["ppc"]);
        assert_eq!(v240["ppc"]["n_draws_used"], MAX_PPC_DRAWS);
        assert_eq!(v240["loo"]["available"], true, "loo 240: {}", v240["loo"]);
        assert_eq!(v240["loo"]["n_draws"], 240);

        // 4x250 = 1000 draws
        let v1000 = json(
            &sample_num_json(
                SCHOOLS_NUM,
                data_json,
                Some("schools"),
                4,
                60,
                250,
                42,
                None,
            )
            .expect("sample 4x250"),
        );
        assert_eq!(
            v1000["ppc"]["available"], true,
            "ppc 1000: {}",
            v1000["ppc"]
        );
        assert_eq!(v1000["ppc"]["n_draws_used"], MAX_PPC_DRAWS);
        assert_eq!(
            v1000["loo"]["available"], true,
            "loo 1000: {}",
            v1000["loo"]
        );
        assert_eq!(v1000["loo"]["n_draws"], MAX_LOO_DRAWS);
        assert_eq!(
            v1000["chain_draws"][0]["chains"][0]
                .as_array()
                .expect("chain 0")
                .len(),
            250
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wasm_ppl_ppc_aligns_multi_observable_transposed_plate_and_indirect_indexing() {
        // (a) Two observables: y1[3] near -10, y2[5] near +20
        let multi_src = r"
model two_obs[N1, N2](y1: real[N1], y2: real[N2]) {
    m1 ~ normal(0, 20)
    m2 ~ normal(0, 20)
    plate i in N1 {
        observe y1[i] ~ normal(m1, 0.2)
    }
    plate j in N2 {
        observe y2[j] ~ normal(m2, 0.2)
    }
}
";
        let multi_data = r#"{
            "dims": { "N1": 3, "N2": 5 },
            "y1": [-10.1, -9.9, -10.0],
            "y2": [19.8, 20.1, 20.0, 20.2, 19.9]
        }"#;
        let mv = json(
            &sample_num_json(multi_src, multi_data, None, 2, 60, 60, 11, None)
                .expect("sample multi_obs"),
        );
        assert_eq!(mv["ppc"]["available"], true, "multi ppc: {}", mv["ppc"]);
        let obs_list = mv["ppc"]["observables"].as_array().expect("observables");
        assert_eq!(obs_list.len(), 2);
        assert_eq!(obs_list[0]["name"], "y1");
        assert_eq!(obs_list[0]["n_obs"], 3);
        assert_eq!(obs_list[0]["observed"].as_array().expect("y1 obs").len(), 3);
        assert!((obs_list[0]["q50"][0].as_f64().expect("y1 q50") - (-10.0)).abs() < 1.0);
        assert_eq!(obs_list[1]["name"], "y2");
        assert_eq!(obs_list[1]["n_obs"], 5);
        assert_eq!(obs_list[1]["observed"].as_array().expect("y2 obs").len(), 5);
        assert!((obs_list[1]["q50"][0].as_f64().expect("y2 q50") - 20.0).abs() < 1.0);

        // (b) Transposed 2D plate: y: real[I, J], plate j in J { plate i in I { observe y[i, j] } }
        let transposed_src = r"
model transposed_2d[I, J](y: real[I, J]) {
    plate i in I {
        plate j in J {
            mu[i, j] ~ normal(0, 200)
        }
    }
    plate j in J {
        plate i in I {
            observe y[i, j] ~ normal(mu[i, j], 0.1)
        }
    }
}
";
        let transposed_data = r#"{
            "dims": { "I": 2, "J": 3 },
            "y": [[0.0, 10.0, 20.0], [100.0, 110.0, 120.0]]
        }"#;
        let tv = json(
            &sample_num_json(transposed_src, transposed_data, None, 2, 60, 60, 13, None)
                .expect("sample transposed"),
        );
        assert_eq!(
            tv["ppc"]["available"], true,
            "transposed ppc: {}",
            tv["ppc"]
        );
        let tobs = &tv["ppc"]["observables"][0];
        assert_eq!(tobs["name"], "y");
        assert_eq!(tobs["n_obs"], 6);
        let expected_y = [0.0, 10.0, 20.0, 100.0, 110.0, 120.0];
        for (k, &exp) in expected_y.iter().enumerate() {
            let obs_k = tobs["observed"][k].as_f64().expect("obs_k");
            let q50_k = tobs["q50"][k].as_f64().expect("q50_k");
            assert!((obs_k - exp).abs() < 1e-12, "obs[{k}]={obs_k} != {exp}");
            assert!(
                (q50_k - exp).abs() < 1.0,
                "transposed misalignment at {k}: q50={q50_k}, expected={exp}"
            );
        }

        // (c) Indirect data indexing: observe y[p[i]] ~ normal(mu[i], 0.1)
        let indirect_src = r"
model indirect_obs[N](p: index[N][N], y: real[N]) {
    plate i in N {
        mu[i] ~ normal(0, 100)
        observe y[p[i]] ~ normal(mu[i], 0.1)
    }
}
";
        let indirect_data = r#"{
            "dims": { "N": 4 },
            "p": [2, 0, 3, 1],
            "y": [10.0, 40.0, 20.0, 30.0]
        }"#;
        let iv = json(
            &sample_num_json(indirect_src, indirect_data, None, 2, 60, 60, 19, None)
                .expect("sample indirect"),
        );
        assert_eq!(iv["ppc"]["available"], true, "indirect ppc: {}", iv["ppc"]);
        let iobs = &iv["ppc"]["observables"][0];
        assert_eq!(iobs["name"], "y");
        assert_eq!(iobs["n_obs"], 4);
        let expected_ind = [10.0, 40.0, 20.0, 30.0];
        for (k, &exp) in expected_ind.iter().enumerate() {
            let obs_k = iobs["observed"][k].as_f64().expect("obs_k");
            let q50_k = iobs["q50"][k].as_f64().expect("q50_k");
            assert!((obs_k - exp).abs() < 1e-12, "obs[{k}]={obs_k} != {exp}");
            assert!(
                (q50_k - exp).abs() < 1.0,
                "indirect misalignment at {k}: q50={q50_k}, expected={exp}"
            );
        }

        // Duplicate indirect indices must not silently misalign; report unavailable with reason.
        let dup_data = r#"{
            "dims": { "N": 2 },
            "p": [0, 0],
            "y": [10.0, 40.0]
        }"#;
        let dv = json(
            &sample_num_json(indirect_src, dup_data, None, 2, 30, 30, 19, None)
                .expect("sample dup indirect"),
        );
        assert_eq!(dv["ppc"]["available"], false, "dup ppc: {}", dv["ppc"]);
        assert!(
            dv["ppc"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("multiple `observe`")),
            "unexpected dup reason: {}",
            dv["ppc"]
        );
    }

    #[test]
    fn wasm_ppl_single_draw_custom_dist_and_compact_trace_caps() {
        // 1-draw edge case: LOO reports available=false with clear reason, sample succeeds.
        let data_json = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let v1 = json(
            &sample_num_json(SCHOOLS_NUM, data_json, Some("schools"), 1, 10, 1, 42, None)
                .expect("sample 1 draw"),
        );
        assert_eq!(v1["loo"]["available"], false);
        assert!(
            v1["loo"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("at least 4")),
            "unexpected 1-draw loo reason: {}",
            v1["loo"]
        );

        // Custom dist preset: PPC reports custom dist unsupported (not "no observe factors").
        let presets = json(PRESETS);
        let custom = presets
            .as_array()
            .and_then(|a| a.iter().find(|p| p["id"] == "custom_dist"))
            .expect("custom_dist preset");
        let cv = json(
            &sample_num_json(
                custom["source"].as_str().expect("source"),
                &custom["data"].to_string(),
                None,
                2,
                30,
                30,
                42,
                None,
            )
            .expect("sample custom_dist"),
        );
        assert_eq!(cv["ppc"]["available"], false);
        assert!(
            cv["ppc"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("custom")),
            "expected custom-dist reason, got: {}",
            cv["ppc"]
        );

        // 8 chains x 200 draws caps chain_draws to 125 draws/chain (1000 total per param).
        let small = "model scalar() { x ~ normal(0, 1) }";
        let v8 =
            json(&sample_num_json(small, "{}", None, 8, 20, 200, 5, None).expect("sample 8x200"));
        assert_eq!(v8["chain_draws_truncated"], true);
        let x_chains = v8["chain_draws"][0]["chains"].as_array().expect("x chains");
        assert_eq!(x_chains.len(), 8);
        assert_eq!(x_chains[0].as_array().expect("chain 0").len(), 125);
    }

    fn assert_all_params_present_and_finite(v: &Value, expected_params: &[String], label: &str) {
        let orig_dim = v["orig_dim"].as_u64().expect("orig_dim");
        assert_eq!(
            orig_dim,
            expected_params.len() as u64,
            "{label}: orig_dim mismatch"
        );
        assert_eq!(
            v["chain_draws_total_params"].as_u64(),
            Some(orig_dim),
            "{label}: chain_draws_total_params mismatch"
        );

        let summaries = v["summaries"].as_array().expect("summaries");
        let traces = v["chain_draws"].as_array().expect("chain_draws");
        assert_eq!(
            summaries.len(),
            expected_params.len(),
            "{label}: summaries count mismatch: {summaries:?}"
        );
        assert_eq!(
            traces.len(),
            expected_params.len(),
            "{label}: chain_draws count mismatch"
        );

        let summary_names: Vec<&str> = summaries
            .iter()
            .map(|s| s["name"].as_str().expect("summary name"))
            .collect();
        let trace_names: Vec<&str> = traces
            .iter()
            .map(|t| t["name"].as_str().expect("trace name"))
            .collect();
        assert_eq!(
            summary_names, trace_names,
            "{label}: summary and trace ordering diverged"
        );

        for name in expected_params {
            let summary = summaries
                .iter()
                .find(|s| s["name"].as_str() == Some(name.as_str()))
                .unwrap_or_else(|| {
                    panic!("{label}: missing `{name}` in summaries: {summary_names:?}")
                });
            assert!(
                summary["mean"].as_f64().is_some_and(f64::is_finite),
                "{label}: non-finite mean for `{name}`: {summary}"
            );
            assert!(
                summary["sd"]
                    .as_f64()
                    .is_some_and(|sd| sd.is_finite() && sd >= 0.0),
                "{label}: invalid sd for `{name}`: {summary}"
            );

            let trace = traces
                .iter()
                .find(|t| t["name"].as_str() == Some(name.as_str()))
                .unwrap_or_else(|| panic!("{label}: missing `{name}` in chain_draws"));
            let chains = trace["chains"].as_array().expect("trace chains");
            assert!(!chains.is_empty(), "{label}: empty chains for `{name}`");
            for chain in chains {
                let vals = chain.as_array().expect("chain draws");
                assert!(!vals.is_empty(), "{label}: empty draw vec for `{name}`");
                assert!(
                    vals.iter().all(|x| x.as_f64().is_some_and(f64::is_finite)),
                    "{label}: non-finite trace draw for `{name}`"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wasm_ppl_pass4_dynamic_block_dense_gp_multi_obs_nc_mv_and_pass5_hygiene() {
        let reg = ModuleRegistry::new();

        // 1a. Pass 4 `dynamic_block_eliminations`: HSGP (`MatVecDot`, M=6 -> 10D -> 4D).
        let hsgp_src = r"
model hsgp_m6[M = 6, Obs](Phi: real[Obs, M], omega: real[M], y: real[Obs]) {
    intercept ~ normal(0.0, 2.0)
    alpha: positive ~ half_normal(1.0)
    ell: positive ~ inv_gamma(3.0, 1.0)
    sigma: positive ~ exponential(1.0)
    spd_sqrt = alpha * sqrt(sqrt(2.0 * 3.141592653589793) * ell * exp(-0.5 * (ell * omega) * (ell * omega)))
    plate m in M { z[m] ~ normal(0.0, 1.0) }
    beta = spd_sqrt * z
    plate i in Obs { observe y[i] ~ normal(intercept + dot(Phi[i], beta), sigma) }
}
";
        let m_hsgp = compile_source(hsgp_src, &reg, Some("hsgp_m6")).expect("compile hsgp");
        let p_hsgp = compile_plan(&m_hsgp, CompileOptions::default()).expect("plan hsgp");
        assert_eq!(p_hsgp.dynamic_block_eliminations.len(), 1);
        let l_bound = 1.5_f64;
        let omega: Vec<f64> = (1..=6)
            .map(|k| f64::from(k) * std::f64::consts::PI / (2.0 * l_bound))
            .collect();
        let norm = (1.0 / l_bound).sqrt();
        let mut phi = Vec::with_capacity(12 * 6);
        let mut y_hsgp = Vec::with_capacity(12);
        for i in 0..12 {
            let x_i = -1.0 + 2.0 * f64::from(i) / 11.0;
            for &w in &omega {
                phi.push(norm * (w * (x_i + l_bound)).sin());
            }
            y_hsgp.push(0.4 + 0.8 * (2.0 * x_i).sin());
        }
        let hsgp_data = serde_json::json!({
            "dims": { "M": 6, "Obs": 12 },
            "Phi": phi,
            "omega": omega,
            "y": y_hsgp,
        })
        .to_string();
        let hsgp_v = json(
            &sample_num_json(hsgp_src, &hsgp_data, Some("hsgp_m6"), 2, 30, 30, 42, None)
                .expect("sample hsgp"),
        );
        assert_eq!(hsgp_v["reduced_dim"], 4);
        let mut hsgp_expected = vec![
            "intercept".to_owned(),
            "alpha".to_owned(),
            "ell".to_owned(),
            "sigma".to_owned(),
        ];
        hsgp_expected.extend((0..6).map(|k| format!("z[{k}]")));
        assert_all_params_present_and_finite(&hsgp_v, &hsgp_expected, "dynamic_block_hsgp");

        // 1b. Pass 4 `dynamic_block_eliminations`: multi-variable block (`alpha` + `gamma`)
        //     AND tridiagonal Gaussian SSM (`brownian_mm`, T=6 -> 8D -> 2D).
        let gdsem_src = r"
model gdsem_small[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs],
) {
    mu_a ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s ~ normal(-0.3, 0.8)
    tau_s: positive ~ half_normal(0.5)
    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(mu_a, tau_a)
    }
    plate m in G2 {
        gamma[m] ~ normal(0.0, tau_g2)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
";
        let m_gdsem = compile_source(gdsem_src, &reg, Some("gdsem_small")).expect("compile gdsem");
        let p_gdsem = compile_plan(&m_gdsem, CompileOptions::default()).expect("plan gdsem");
        assert_eq!(p_gdsem.dynamic_block_eliminations.len(), 1);
        assert_eq!(p_gdsem.dynamic_block_eliminations[0].vars.len(), 2);
        let gdsem_data = r#"{
            "dims": { "G1": 3, "G2": 2, "Obs": 12 },
            "g1": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
            "g2": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "y": [0.2, -0.1, 0.5, 0.4, -0.3, 0.6, 0.1, -0.2, 0.4, 0.3, -0.1, 0.5]
        }"#;
        let gdsem_v = json(
            &sample_num_json(
                gdsem_src,
                gdsem_data,
                Some("gdsem_small"),
                2,
                30,
                30,
                43,
                None,
            )
            .expect("sample gdsem"),
        );
        assert_eq!(gdsem_v["reduced_dim"], 8);
        let mut gdsem_expected = vec![
            "mu_a".to_owned(),
            "tau_a".to_owned(),
            "tau_g2".to_owned(),
            "mu_s".to_owned(),
            "tau_s".to_owned(),
        ];
        gdsem_expected.extend((0..3).map(|k| format!("eta_s[{k}]")));
        gdsem_expected.extend((0..3).map(|k| format!("alpha[{k}]")));
        gdsem_expected.extend((0..2).map(|k| format!("gamma[{k}]")));
        assert_all_params_present_and_finite(&gdsem_v, &gdsem_expected, "dynamic_block_multivar");

        let ssm_src = r"
model brownian_ssm[seq T, Obs](obs_idx: index[T][Obs], y: real[Obs]) {
    sigma_innov: positive ~ log_normal(0.0, 1.0)
    sigma_obs: positive ~ log_normal(0.0, 1.0)
    plate t in T {
        x[t] ~ normal(select(t == 0, 0.0, x[t - 1]), sigma_innov)
    }
    plate k in Obs {
        observe y[k] ~ normal(x[obs_idx[k]], sigma_obs)
    }
}
";
        let m_ssm = compile_source(ssm_src, &reg, Some("brownian_ssm")).expect("compile ssm");
        let p_ssm = compile_plan(&m_ssm, CompileOptions::default()).expect("plan ssm");
        assert_eq!(p_ssm.dynamic_block_eliminations.len(), 1);
        let ssm_data = r#"{
            "dims": { "T": 6, "Obs": 4 },
            "obs_idx": [0, 1, 4, 5],
            "y": [0.1, 0.4, 0.9, 1.1]
        }"#;
        let ssm_v = json(
            &sample_num_json(ssm_src, ssm_data, Some("brownian_ssm"), 2, 30, 30, 44, None)
                .expect("sample ssm"),
        );
        assert_eq!(ssm_v["reduced_dim"], 2);
        let mut ssm_expected = vec!["sigma_innov".to_owned(), "sigma_obs".to_owned()];
        ssm_expected.extend((0..6).map(|k| format!("x[{k}]")));
        assert_all_params_present_and_finite(&ssm_v, &ssm_expected, "dynamic_block_ssm");

        // 2. Pass 4 `dense_gp_eliminations`: centered RBF GP (N=8 -> 11D -> 3D).
        let gp_src = r"
model gp_rbf_small[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
        let m_gp = compile_source(gp_src, &reg, Some("gp_rbf_small")).expect("compile gp");
        let p_gp = compile_plan(&m_gp, CompileOptions::default()).expect("plan gp");
        assert_eq!(p_gp.dense_gp_eliminations.len(), 1);
        let gp_data = r#"{
            "dims": { "N": 8 },
            "x": [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5],
            "y": [-1.1, -0.8, -0.4, 0.1, 0.5, 0.9, 1.0, 0.7]
        }"#;
        let gp_v = json(
            &sample_num_json(gp_src, gp_data, Some("gp_rbf_small"), 2, 30, 30, 45, None)
                .expect("sample dense_gp"),
        );
        assert_eq!(gp_v["reduced_dim"], 3);
        let mut gp_expected = vec!["alpha".to_owned(), "ell".to_owned(), "sigma".to_owned()];
        gp_expected.extend((0..8).map(|k| format!("f[{k}]")));
        assert_all_params_present_and_finite(&gp_v, &gp_expected, "dense_gp");

        // 3. Pass 4 `multi_obs_eliminations`: measurement error with `| mi(x_missing)` (N=4 -> 9D -> 5D).
        let multi_obs_src = r"
model exposure_small[N](
    x_meas: real[N],
    se: positive[N],
    x_missing: bool[N],
    y: real[N]
) {
    mu_x ~ normal(0.0, 3.0)
    sigma_x: positive ~ half_normal(2.0)
    alpha ~ normal(0.0, 5.0)
    beta_exp ~ normal(0.0, 2.0)
    sigma_y: positive ~ half_normal(2.0)
    plate i in N {
        x_true[i] ~ normal(mu_x, sigma_x)
        observe x_meas[i] ~ normal(x_true[i], se[i]) | mi(x_missing[i])
        observe y[i] ~ normal(alpha + beta_exp * x_true[i], sigma_y)
    }
}
";
        let m_mo =
            compile_source(multi_obs_src, &reg, Some("exposure_small")).expect("compile multi_obs");
        let p_mo = compile_plan(&m_mo, CompileOptions::default()).expect("plan multi_obs");
        assert_eq!(p_mo.multi_obs_eliminations.len(), 1);
        let multi_obs_data = r#"{
            "dims": { "N": 4 },
            "x_meas": [0.5, 0.0, 1.4, -0.6],
            "se": [0.2, 0.2, 0.2, 0.2],
            "x_missing": [false, true, false, false],
            "y": [1.1, 0.4, 2.3, -0.5]
        }"#;
        let mo_v = json(
            &sample_num_json(
                multi_obs_src,
                multi_obs_data,
                Some("exposure_small"),
                2,
                30,
                30,
                46,
                None,
            )
            .expect("sample multi_obs"),
        );
        assert_eq!(mo_v["reduced_dim"], 5);
        let mut mo_expected = vec![
            "mu_x".to_owned(),
            "sigma_x".to_owned(),
            "alpha".to_owned(),
            "beta_exp".to_owned(),
            "sigma_y".to_owned(),
        ];
        mo_expected.extend((0..4).map(|k| format!("x_true[{k}]")));
        assert_all_params_present_and_finite(&mo_v, &mo_expected, "multi_obs");

        // 4. Pass 4 `nc_mv_eliminations`: non-centered varying intercept & slope (J=4 -> 13D -> 5D).
        let nc_mv_src = r"
model radon_vis_nc_small[N, J](
    county_idx: index[J][N],
    floor_measure: real[N],
    log_radon: real[N]
) {
    sigma_y: positive ~ half_normal(1)
    sigma_beta: positive ~ half_normal(1)
    sigma_alpha: positive ~ half_normal(1)
    mu_alpha ~ normal(0, 10)
    mu_beta ~ normal(0, 10)
    plate i in J {
        alpha_raw[i] ~ normal(0, 1)
    }
    alpha = mu_alpha + sigma_alpha * alpha_raw
    plate i in J {
        beta_raw[i] ~ normal(0, 1)
    }
    beta = mu_beta + sigma_beta * beta_raw
    plate n in N {
        observe log_radon[n] ~ normal(alpha[county_idx[n]] + floor_measure[n] * beta[county_idx[n]], sigma_y)
    }
}
";
        let m_ncmv =
            compile_source(nc_mv_src, &reg, Some("radon_vis_nc_small")).expect("compile nc_mv");
        let p_ncmv = compile_plan(&m_ncmv, CompileOptions::default()).expect("plan nc_mv");
        assert_eq!(p_ncmv.nc_mv_eliminations.len(), 1);
        let nc_mv_data = r#"{
            "dims": { "J": 4, "N": 12 },
            "county_idx": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
            "floor_measure": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            "log_radon": [1.4, 0.8, 1.5, 0.9, 1.6, 0.7, 1.2, 0.6, 1.3, 0.5, 1.1, 0.4]
        }"#;
        let ncmv_v = json(
            &sample_num_json(
                nc_mv_src,
                nc_mv_data,
                Some("radon_vis_nc_small"),
                2,
                30,
                30,
                47,
                None,
            )
            .expect("sample nc_mv"),
        );
        assert_eq!(ncmv_v["reduced_dim"], 5);
        let mut ncmv_expected = vec![
            "sigma_y".to_owned(),
            "sigma_beta".to_owned(),
            "sigma_alpha".to_owned(),
            "mu_alpha".to_owned(),
            "mu_beta".to_owned(),
        ];
        ncmv_expected.extend((0..4).map(|k| format!("alpha_raw[{k}]")));
        ncmv_expected.extend((0..4).map(|k| format!("beta_raw[{k}]")));
        assert_all_params_present_and_finite(&ncmv_v, &ncmv_expected, "nc_mv");

        // 5. Pass 5 non-centering auxiliary hygiene: user `theta_z` kept, internal `theta_z_1` never leaked.
        let p5_src = r"
model pass5_hygiene[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        theta_z[j] ~ normal(3.0, 0.1)
        observe y[j] ~ normal(theta[j] + theta_z[j], sigma[j])
    }
}
";
        let m_p5 = compile_source(p5_src, &reg, Some("pass5_hygiene")).expect("compile p5");
        let p_p5 = compile_plan(&m_p5, CompileOptions::default()).expect("plan p5");
        assert_eq!(p_p5.non_centerings.len(), 1);
        let aux_name = &p_p5.non_centerings[0].non_centered_name;
        assert_eq!(aux_name, "theta_z_1");
        let p5_data = r#"{
            "dims": { "J": 4 },
            "y": [3.8, 2.5, 4.1, 3.2],
            "sigma": [0.5, 0.6, 0.4, 0.7]
        }"#;
        let p5_v = json(
            &sample_num_json(p5_src, p5_data, Some("pass5_hygiene"), 2, 30, 30, 48, None)
                .expect("sample p5"),
        );
        let mut p5_expected = vec!["mu".to_owned(), "tau".to_owned()];
        p5_expected.extend((0..4).map(|k| format!("theta_z[{k}]")));
        p5_expected.extend((0..4).map(|k| format!("theta[{k}]")));
        assert_all_params_present_and_finite(&p5_v, &p5_expected, "pass5_hygiene");
        for field in ["summaries", "chain_draws"] {
            assert!(
                !p5_v[field]
                    .as_array()
                    .expect(field)
                    .iter()
                    .any(|entry| entry["name"]
                        .as_str()
                        .is_some_and(|n| n.starts_with(aux_name))),
                "internal Pass 5 auxiliary `{aux_name}` leaked into `{field}`"
            );
        }
    }

    #[test]
    fn wasm_ppl_cap_removal_and_sanity_validation() {
        let scalar = "model scalar() { x ~ normal(0, 1) }";

        // Zero counts and overflows rejected cleanly (never silently clamped or panicking).
        assert!(
            sample_num_json(scalar, "{}", None, 0, 10, 10, 1, None)
                .unwrap_err()
                .contains("n_chains")
        );
        assert!(
            sample_num_json(scalar, "{}", None, 1, 10, 0, 1, None)
                .unwrap_err()
                .contains("n_draws")
        );
        assert!(sample_num_json(scalar, "{}", None, usize::MAX, 10, 10, 1, None).is_err());
        assert!(sample_num_json(scalar, "{}", None, 2, usize::MAX, 10, 1, None).is_err());
        assert!(sample_num_json(scalar, "{}", None, 2, 10, usize::MAX, 1, None).is_err());
        assert!(sample_num_chain_typed(scalar, "{}", None, 0, 10, 0, 1, None).is_err());
        assert!(sample_num_chain_typed(scalar, "{}", None, 0, usize::MAX, 10, 1, None).is_err());
        assert!(sample_num_chain_typed(scalar, "{}", None, 0, 10, usize::MAX, 1, None).is_err());

        // Exceeds old MAX_CHAINS = 8 without clamping.
        let v_chains =
            json(&sample_num_json(scalar, "{}", None, 10, 10, 10, 7, None).expect("10 chains"));
        assert_eq!(v_chains["chains"], 10);
        assert_eq!(v_chains["total_draws"], 100);

        // Exceeds old MAX_DRAWS = 5_000 without clamping (fast 1D standard normal).
        let v_draws =
            json(&sample_num_json(scalar, "{}", None, 1, 20, 5_100, 9, None).expect("5100 draws"));
        assert_eq!(v_draws["draws"], 5_100);
        assert_eq!(v_draws["total_draws"], 5_100);

        // Exceeds old MAX_WARMUP = 2_000 without clamping.
        let v_warmup = json(
            &sample_num_json(scalar, "{}", None, 1, 2_100, 10, 11, None).expect("2100 warmup"),
        );
        assert_eq!(v_warmup["warmup"], 2_100);
        assert_eq!(v_warmup["draws"], 10);
    }

    #[test]
    fn wasm_ppl_estimate_fit_resources_tiers_and_overflow_checks() {
        let data_json = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let ok = json(
            &estimate_fit_resources_json(SCHOOLS_NUM, data_json, Some("schools"), 4, 1_000, 1_000)
                .expect("ok estimate"),
        );
        assert_eq!(ok["param_count"], 11);
        assert_eq!(ok["reduced_dim"], 3);
        assert_eq!(ok["total_draws"], 4_000);
        assert_eq!(ok["draw_buffer_bytes"], 4_000 * 11 * 8);
        assert_eq!(ok["per_chain_buffer_bytes"], 1_000 * 11 * 8);
        assert_eq!(ok["within_safe_bounds"], true);
        assert_eq!(ok["warning_tier"], "ok");
        assert!(ok["warning_message"].is_null());

        // Large hierarchical model exceeding 32 MiB -> caution, >128 MiB -> high, >512 MiB -> critical.
        let big_data = r#"{ "dims": { "School": 10000, "Obs": 10000 } }"#;
        let caution = json(
            &estimate_fit_resources_json(SCHOOLS_NUM, big_data, Some("schools"), 4, 200, 200)
                .expect("caution estimate"),
        );
        assert_eq!(caution["param_count"], 10_003);
        assert_eq!(caution["reduced_dim"], 3);
        // 4 * 200 * 10003 * 8 = 64_019_200 bytes (~61 MiB) -> caution
        assert_eq!(caution["warning_tier"], "caution");
        assert_eq!(caution["within_safe_bounds"], true);

        let high = json(
            &estimate_fit_resources_json(SCHOOLS_NUM, big_data, Some("schools"), 4, 500, 500)
                .expect("high estimate"),
        );
        // 4 * 500 * 10003 * 8 = 160_048_000 bytes (~152 MiB) -> high
        assert_eq!(high["warning_tier"], "high");
        assert_eq!(high["within_safe_bounds"], true);

        let critical = json(
            &estimate_fit_resources_json(SCHOOLS_NUM, big_data, Some("schools"), 8, 2_000, 1_000)
                .expect("critical estimate"),
        );
        // 8 * 2000 * 10003 * 8 = 1.28 GB -> critical & exceeds safe bounds
        assert_eq!(critical["warning_tier"], "critical");
        assert_eq!(critical["within_safe_bounds"], false);

        // Invalid / overflowing inputs return clean errors.
        assert!(estimate_fit_resources_json(SCHOOLS_NUM, data_json, None, 0, 100, 100).is_err());
        assert!(estimate_fit_resources_json(SCHOOLS_NUM, data_json, None, 4, 0, 100).is_err());
        assert!(
            estimate_fit_resources_json(SCHOOLS_NUM, data_json, None, usize::MAX, 100, 100)
                .is_err()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wasm_ppl_worker_pool_split_and_combine_matches_multichain_bit_for_bit() {
        let data_json = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let n_chains = 4usize;
        let warmup = 80usize;
        let draws = 100usize;
        let seed = 42u64;

        let multi = json(
            &sample_num_json(
                SCHOOLS_NUM,
                data_json,
                Some("schools"),
                n_chains,
                warmup,
                draws,
                seed,
                None,
            )
            .expect("multi-chain schools"),
        );

        let mut flat = Vec::new();
        let mut metas: Vec<ChainFitMetadata> = Vec::new();
        for c in 0..u32::try_from(n_chains).expect("u32") {
            let mut chain_res = sample_num_chain_typed(
                SCHOOLS_NUM,
                data_json,
                Some("schools"),
                c,
                warmup,
                draws,
                seed,
                None,
            )
            .expect("single worker chain");
            assert_eq!(chain_res.chain_index(), c);
            assert_eq!(chain_res.n_draws(), draws);
            assert_eq!(chain_res.n_params(), 11);
            assert_eq!(chain_res.draws_slice().len(), draws * 11);

            let mut meta: ChainFitMetadata =
                serde_json::from_str(chain_res.metadata_json_str()).expect("chain meta");
            assert!(meta.diagnostics.n_evals > 0, "expected positive n_evals");
            assert!(
                meta.diagnostics.step_size.is_some_and(f64::is_finite),
                "expected finite step_size"
            );
            assert!(
                meta.diagnostics.e_bfmi.is_some_and(f64::is_finite),
                "expected finite e_bfmi"
            );
            // Simulate JS worker setting wall_ms via performance.now().
            meta.diagnostics.wall_ms = Some(10.0 + f64::from(c) * 2.5);
            metas.push(meta);
            flat.extend_from_slice(&chain_res.take_draws());
            assert_eq!(chain_res.draws_slice().len(), 0);
        }

        let metas_json = serde_json::to_string(&metas).expect("serialize metas");
        let combined = json(&combine_chain_fits_json(&flat, &metas_json).expect("combine"));

        assert_eq!(combined["model_name"], multi["model_name"]);
        assert_eq!(combined["model_hash"], multi["model_hash"]);
        assert_eq!(combined["orig_dim"], 11);
        assert_eq!(combined["reduced_dim"], 3);
        assert_eq!(combined["chains"], n_chains);
        assert_eq!(combined["draws"], draws);
        assert_eq!(combined["total_draws"], n_chains * draws);
        assert_eq!(combined["divergences"], multi["divergences"]);
        assert_eq!(combined["wall_ms"], 17.5);
        assert_eq!(combined["total_cpu_ms"], 10.0 + 12.5 + 15.0 + 17.5);
        assert!(combined["n_evals"].as_u64().is_some_and(|e| e > 0));
        assert!(combined["max_rhat"].as_f64().is_some_and(|r| r < 1.15));
        assert!(combined["min_ess_bulk"].as_f64().is_some_and(|e| e > 10.0));
        assert!(combined["min_ess_tail"].as_f64().is_some_and(|e| e > 10.0));

        // Summaries must match multi-chain sample_num bit-for-bit across all 11 parameters
        // (including Pass 4 collapsed & reconstructed alpha[0..8])!
        let m_sum = multi["summaries"].as_array().expect("multi summaries");
        let c_sum = combined["summaries"]
            .as_array()
            .expect("combined summaries");
        assert_eq!(c_sum.len(), m_sum.len());
        for (a, b) in c_sum.iter().zip(m_sum.iter()) {
            assert_eq!(a["name"], b["name"]);
            for field in [
                "mean", "sd", "q05", "q50", "q95", "rhat", "ess_bulk", "ess_tail", "mcse",
            ] {
                let fa = a[field].as_f64().expect("finite combined");
                let fb = b[field].as_f64().expect("finite multi");
                assert_eq!(
                    fa.to_bits(),
                    fb.to_bits(),
                    "bit mismatch on {} {}: {fa} vs {fb}",
                    a["name"],
                    field
                );
            }
        }

        // Also verify MAMS worker parity and Cascade worker path.
        let mams_multi = json(
            &sample_num_json(
                SCHOOLS_NUM,
                data_json,
                Some("schools"),
                2,
                60,
                60,
                77,
                Some("mams"),
            )
            .expect("mams multi"),
        );
        let mut mams_flat = Vec::new();
        let mut mams_metas: Vec<ChainFitMetadata> = Vec::new();
        for c in 0..2u32 {
            let mut ch = sample_num_chain_typed(
                SCHOOLS_NUM,
                data_json,
                Some("schools"),
                c,
                60,
                60,
                77,
                Some("mams"),
            )
            .expect("mams chain");
            mams_metas.push(serde_json::from_str(ch.metadata_json_str()).expect("meta"));
            mams_flat.extend_from_slice(&ch.take_draws());
        }
        let mams_combined = json(
            &combine_chain_fits_json(
                &mams_flat,
                &serde_json::to_string(&mams_metas).expect("json"),
            )
            .expect("mams combine"),
        );
        assert_eq!(mams_combined["summaries"], mams_multi["summaries"]);

        // Error paths in combine_chain_fits_json
        assert!(combine_chain_fits_json(&[], "[]").is_err());
        assert!(combine_chain_fits_json(&flat[..flat.len() - 1], &metas_json).is_err());
        let mut bad_metas = metas.clone();
        bad_metas[1].n_draws += 1;
        assert!(
            combine_chain_fits_json(&flat, &serde_json::to_string(&bad_metas).expect("json"))
                .is_err()
        );
    }

    #[test]
    fn wasm_ppl_combine_rejects_duplicate_chain_index_mismatched_diag_nonfinite_and_unbounded_empty()
     {
        let make_meta =
            |chain_index: u32, diag_chain_index: u32, n_draws: usize, params: Vec<&str>| {
                ChainFitMetadata {
                    model_name: "m".to_owned(),
                    sampler: "nuts".to_owned(),
                    model_hash: "abc".to_owned(),
                    orig_dim: params.len(),
                    reduced_dim: params.len(),
                    total_params: params.len(),
                    certificates_verified: 0,
                    fp_stabilizations: 0,
                    hmm_marginals: 0,
                    mv_eliminations: 0,
                    chain_index,
                    warmup: Some(10),
                    n_draws,
                    n_params: params.len(),
                    seed: 42,
                    param_names: params.into_iter().map(str::to_owned).collect(),
                    diagnostics: ChainWorkerDiagnostics {
                        chain_index: diag_chain_index,
                        divergences: 0,
                        max_treedepth_hits: 0,
                        n_evals: 100,
                        wall_ms: Some(1.0),
                        step_size: Some(0.5),
                        e_bfmi: Some(0.9),
                    },
                }
            };

        // Finding #1a: duplicate chain_index rejected.
        let dup_metas = vec![make_meta(0, 0, 2, vec!["x"]), make_meta(0, 0, 2, vec!["x"])];
        let dup_err = combine_chain_fits_json(
            &[0.1, 0.2, 0.3, 0.4],
            &serde_json::to_string(&dup_metas).expect("json"),
        )
        .unwrap_err();
        assert!(
            dup_err.contains("duplicate chain_index 0"),
            "unexpected dup error: {dup_err}"
        );

        // Finding #1b: inconsistent diagnostics.chain_index rejected (including on chain 0).
        let mismatch_metas = vec![make_meta(0, 1, 2, vec!["x"]), make_meta(1, 1, 2, vec!["x"])];
        let mismatch_err = combine_chain_fits_json(
            &[0.1, 0.2, 0.3, 0.4],
            &serde_json::to_string(&mismatch_metas).expect("json"),
        )
        .unwrap_err();
        assert!(
            mismatch_err.contains("inconsistent chain_index"),
            "unexpected mismatch error: {mismatch_err}"
        );

        // Finding #2: NaN, +Inf, and -Inf draws rejected cleanly.
        let ok_metas = vec![make_meta(0, 0, 2, vec!["x"]), make_meta(1, 1, 2, vec!["x"])];
        let ok_metas_json = serde_json::to_string(&ok_metas).expect("json");
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err =
                combine_chain_fits_json(&[0.1, bad_val, 0.3, 0.4], &ok_metas_json).unwrap_err();
            assert!(
                err.contains("non-finite draw value") && err.contains("`x`"),
                "unexpected non-finite error for {bad_val}: {err}"
            );
        }

        // Finding #3: empty param_names with huge n_draws bounded BEFORE allocating.
        let huge_empty_metas = vec![
            make_meta(0, 0, 200_000_000, vec![]),
            make_meta(1, 1, 200_000_000, vec![]),
        ];
        let empty_err = combine_chain_fits_json(
            &[],
            &serde_json::to_string(&huge_empty_metas).expect("json"),
        )
        .unwrap_err();
        assert!(
            empty_err.contains("safe WASM linear-memory limit") || empty_err.contains("overflow"),
            "unexpected huge-empty error: {empty_err}"
        );
    }

    #[test]
    fn wasm_ppl_estimate_checks_coord_overflow_and_parameterless_min_width() {
        // Finding #6a: huge 2D parameter dimensions return clean overflow error instead of wrapping.
        let big_2d = r"
model huge_mat[A, B]() {
    plate i in A {
        plate j in B {
            x[i, j] ~ normal(0, 1)
        }
    }
}
";
        let overflow_data = r#"{"dims":{"A":10000000000,"B":10000000000}}"#;
        let ov_err =
            estimate_fit_resources_json(big_2d, overflow_data, None, 1, 10, 10).unwrap_err();
        assert!(
            ov_err.contains("overflow"),
            "expected coordinate overflow error, got: {ov_err}"
        );

        // Finding #6b: parameterless model (orig_dim == 0) uses min width 1 for safe bounds
        // matching validate_draw_buffer_bounds.
        let empty_model = "model empty() {}";
        let est = json(
            &estimate_fit_resources_json(empty_model, "{}", None, 2, 100_000_000, 10)
                .expect("estimate empty"),
        );
        assert_eq!(est["param_count"], 0);
        // 2 * 100_000_000 * 1 * 8 = 1.6 GiB > 1 GiB safe limit -> critical & not within_safe_bounds
        assert_eq!(est["within_safe_bounds"], false);
        assert_eq!(est["warning_tier"], "critical");
    }

    fn assert_json_floats_bit_equal(actual: &Value, expected: &Value, path: &str) {
        match (actual, expected) {
            (Value::Number(a), Value::Number(b)) => {
                if let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64()) {
                    assert_eq!(
                        fa.to_bits(),
                        fb.to_bits(),
                        "float bit mismatch at {path}: {fa} vs {fb}"
                    );
                } else {
                    assert_eq!(a, b, "number mismatch at {path}");
                }
            }
            (Value::Array(a), Value::Array(b)) => {
                assert_eq!(a.len(), b.len(), "array length mismatch at {path}");
                for (i, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
                    assert_json_floats_bit_equal(va, vb, &format!("{path}[{i}]"));
                }
            }
            (Value::Object(a), Value::Object(b)) => {
                assert_eq!(a.len(), b.len(), "object key count mismatch at {path}");
                for (k, vb) in b {
                    let va = a
                        .get(k)
                        .unwrap_or_else(|| panic!("missing key `{k}` at {path}"));
                    assert_json_floats_bit_equal(va, vb, &format!("{path}.{k}"));
                }
            }
            _ => assert_eq!(actual, expected, "value mismatch at {path}"),
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wasm_ppl_compute_predictive_checks_matches_sample_num_bit_for_bit() {
        let schools_data = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let n_chains = 4usize;
        let warmup = 60usize;
        let draws = 80usize;
        let seed = 42u64;

        let multi = json(
            &sample_num_json(
                SCHOOLS_NUM,
                schools_data,
                Some("schools"),
                n_chains,
                warmup,
                draws,
                seed,
                None,
            )
            .expect("multi-chain schools"),
        );

        let mut flat = Vec::new();
        let mut metas: Vec<ChainFitMetadata> = Vec::new();
        for c in 0..u32::try_from(n_chains).expect("u32") {
            let mut chain_res = sample_num_chain_typed(
                SCHOOLS_NUM,
                schools_data,
                Some("schools"),
                c,
                warmup,
                draws,
                seed,
                None,
            )
            .expect("single worker chain");
            metas.push(serde_json::from_str(chain_res.metadata_json_str()).expect("chain meta"));
            flat.extend_from_slice(&chain_res.take_draws());
        }
        let combined_raw =
            combine_chain_fits_json(&flat, &serde_json::to_string(&metas).expect("metas json"))
                .expect("combine_chain_fits_json");

        // 1. Direct combined fit JSON -> compute_predictive_checks_json must match sample_num bit-for-bit.
        let pred = json(
            &compute_predictive_checks_json(SCHOOLS_NUM, schools_data, &combined_raw, &flat, seed)
                .expect("compute_predictive_checks_json"),
        );
        assert_eq!(pred["posterior_predictive"]["available"], true);
        assert_eq!(pred["loo"]["available"], true);
        assert_eq!(pred["loo"]["n_obs"], 8);
        assert_json_floats_bit_equal(
            &pred["posterior_predictive"],
            &multi["ppc"],
            "schools.posterior_predictive",
        );
        assert_json_floats_bit_equal(&pred["loo"], &multi["loo"], "schools.loo");

        // 2. Reversed column permutation + minimal `{ n_chains, n_draws, param_names }` schema
        //    must still map cleanly by exact parameter name and match bit-for-bit.
        let combined_v = json(&combined_raw);
        let orig_names: Vec<String> = combined_v["param_names"]
            .as_array()
            .expect("param_names")
            .iter()
            .map(|v| v.as_str().expect("str").to_owned())
            .collect();
        let n_params = orig_names.len();
        let reversed_names: Vec<String> = orig_names.iter().rev().cloned().collect();
        let total_draws = n_chains * draws;
        let mut reversed_flat = Vec::with_capacity(flat.len());
        for row in 0..total_draws {
            let base = row * n_params;
            for col in (0..n_params).rev() {
                reversed_flat.push(flat[base + col]);
            }
        }
        let alias_fit_json = serde_json::json!({
            "n_chains": n_chains,
            "n_draws": draws,
            "param_names": reversed_names,
        })
        .to_string();
        let pred_reordered = json(
            &compute_predictive_checks_json(
                SCHOOLS_NUM,
                schools_data,
                &alias_fit_json,
                &reversed_flat,
                seed,
            )
            .expect("compute_predictive_checks_json with permuted params"),
        );
        assert_json_floats_bit_equal(
            &pred_reordered["posterior_predictive"],
            &multi["ppc"],
            "schools_permuted.posterior_predictive",
        );
        assert_json_floats_bit_equal(
            &pred_reordered["loo"],
            &multi["loo"],
            "schools_permuted.loo",
        );

        // 3. Multivariate hierarchical regression (`RADON_NUM`, Pass 4 mv elimination + deterministic `l_cov`).
        let radon_data = r#"{
            "dims": { "Group": 6, "K": 2, "Obs": 18 },
            "X": [
                1.0, -1.2, 1.0,  0.1, 1.0,  1.1,
                1.0, -0.9, 1.0,  0.2, 1.0,  1.4,
                1.0, -1.4, 1.0, -0.1, 1.0,  0.9,
                1.0, -0.7, 1.0,  0.3, 1.0,  1.3,
                1.0, -1.1, 1.0,  0.0, 1.0,  1.2,
                1.0, -1.0, 1.0,  0.4, 1.0,  1.5
            ],
            "group": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
            "y": [
                2.95, 1.65, 0.78,
                1.61, 1.16, 0.45,
                3.21, 1.66, 0.56,
                1.14, 0.84, 0.34,
                3.04, 2.02, 1.19,
                2.05, 1.31, 0.55
            ]
        }"#;
        let radon_multi = json(
            &sample_num_json(
                RADON_NUM,
                radon_data,
                Some("varying_slopes"),
                2,
                40,
                50,
                99,
                None,
            )
            .expect("multi radon"),
        );
        let mut radon_flat = Vec::new();
        let mut radon_metas: Vec<ChainFitMetadata> = Vec::new();
        for c in 0..2u32 {
            let mut ch = sample_num_chain_typed(
                RADON_NUM,
                radon_data,
                Some("varying_slopes"),
                c,
                40,
                50,
                99,
                None,
            )
            .expect("radon worker chain");
            radon_metas.push(serde_json::from_str(ch.metadata_json_str()).expect("meta"));
            radon_flat.extend_from_slice(&ch.take_draws());
        }
        let radon_combined = combine_chain_fits_json(
            &radon_flat,
            &serde_json::to_string(&radon_metas).expect("radon metas"),
        )
        .expect("combine radon");
        let radon_pred = json(
            &compute_predictive_checks_json(
                RADON_NUM,
                radon_data,
                &radon_combined,
                &radon_flat,
                99,
            )
            .expect("radon predictive checks"),
        );
        assert_eq!(radon_pred["posterior_predictive"]["available"], true);
        assert_eq!(radon_pred["loo"]["available"], true);
        assert_eq!(radon_pred["loo"]["n_obs"], 18);
        assert_json_floats_bit_equal(
            &radon_pred["posterior_predictive"],
            &radon_multi["ppc"],
            "radon.posterior_predictive",
        );
        assert_json_floats_bit_equal(&radon_pred["loo"], &radon_multi["loo"], "radon.loo");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wasm_ppl_compute_predictive_checks_strict_validation() {
        let model_src = r"
model linreg[Obs](x: real[Obs], y: real[Obs]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(a + b * x[i], sigma)
    }
}
";
        let data_json = r#"{
            "dims": { "Obs": 4 },
            "x": [-1.0, 0.0, 1.0, 2.0],
            "y": [0.1, 1.2, 2.1, 2.9]
        }"#;
        let valid_draws = vec![
            1.0, 1.0, 0.5, // c0 d0
            1.1, 0.9, 0.6, // c0 d1
            0.9, 1.1, 0.4, // c1 d0
            1.0, 1.0, 0.5, // c1 d1
        ];
        let valid_fit = serde_json::json!({
            "n_chains": 2,
            "n_draws": 2,
            "param_names": ["a", "b", "sigma"],
        })
        .to_string();

        // Sanity: valid minimal input succeeds.
        let ok = json(
            &compute_predictive_checks_json(model_src, data_json, &valid_fit, &valid_draws, 7)
                .expect("valid predictive checks"),
        );
        assert_eq!(ok["posterior_predictive"]["available"], true);
        assert_eq!(ok["loo"]["available"], true);

        // 1. Invalid JSON.
        assert!(
            compute_predictive_checks_json(model_src, data_json, "{bad", &valid_draws, 7)
                .unwrap_err()
                .contains("invalid fit metadata JSON")
        );

        // 2. n_chains == 0 and n_draws == 0.
        let zero_chains = serde_json::json!({
            "n_chains": 0, "n_draws": 2, "param_names": ["a", "b", "sigma"]
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &zero_chains, &[], 7)
                .unwrap_err()
                .contains("n_chains")
        );
        let zero_draws = serde_json::json!({
            "n_chains": 2, "n_draws": 0, "param_names": ["a", "b", "sigma"]
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &zero_draws, &[], 7)
                .unwrap_err()
                .contains("n_draws")
        );

        // 3. Empty param_names.
        let empty_params = serde_json::json!({
            "n_chains": 2, "n_draws": 2, "param_names": []
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &empty_params, &[], 7)
                .unwrap_err()
                .contains("param_names must be non-empty")
        );

        // 4. Overflow & memory cap bounds rejected before allocation.
        let overflow_fit = serde_json::json!({
            "n_chains": usize::MAX, "n_draws": 2, "param_names": ["a", "b", "sigma"]
        })
        .to_string();
        let ov_err = compute_predictive_checks_json(model_src, data_json, &overflow_fit, &[], 7)
            .unwrap_err();
        assert!(
            ov_err.contains("overflow") || ov_err.contains("safe WASM linear-memory limit"),
            "unexpected overflow error: {ov_err}"
        );
        let huge_fit = serde_json::json!({
            "n_chains": 1000, "n_draws": 200_000_000usize, "param_names": ["a", "b", "sigma"]
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &huge_fit, &[], 7)
                .unwrap_err()
                .contains("safe WASM linear-memory limit")
        );

        // 5. Length mismatch (too short and too long).
        assert!(
            compute_predictive_checks_json(
                model_src,
                data_json,
                &valid_fit,
                &valid_draws[..valid_draws.len() - 1],
                7,
            )
            .unwrap_err()
            .contains("length mismatch")
        );
        let mut too_long = valid_draws.clone();
        too_long.push(0.0);
        assert!(
            compute_predictive_checks_json(model_src, data_json, &valid_fit, &too_long, 7)
                .unwrap_err()
                .contains("length mismatch")
        );

        // 6. NaN, +Inf, -Inf rejected with clear context.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_draws = valid_draws.clone();
            bad_draws[4] = bad; // chain 0, draw 1, param `b`
            let err =
                compute_predictive_checks_json(model_src, data_json, &valid_fit, &bad_draws, 7)
                    .unwrap_err();
            assert!(
                err.contains("non-finite draw value") && err.contains("`b`"),
                "unexpected non-finite error for {bad}: {err}"
            );
        }

        // 7. Duplicate, missing, and unknown parameter names.
        let dup_fit = serde_json::json!({
            "n_chains": 2, "n_draws": 2, "param_names": ["a", "a", "sigma"]
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &dup_fit, &valid_draws, 7)
                .unwrap_err()
                .contains("duplicate parameter name `a`")
        );

        let missing_fit = serde_json::json!({
            "n_chains": 2, "n_draws": 2, "param_names": ["a", "b"]
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &missing_fit, &[1.0; 8], 7,)
                .unwrap_err()
                .contains("missing required parameter `sigma`")
        );

        let unknown_fit = serde_json::json!({
            "n_chains": 2, "n_draws": 2, "param_names": ["a", "b", "sigma", "ghost"]
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &unknown_fit, &[1.0; 16], 7,)
                .unwrap_err()
                .contains("unknown parameter `ghost`")
        );

        // 8. Mismatched model_hash rejected cleanly.
        let wrong_hash = serde_json::json!({
            "model_hash": "0000000000000000",
            "n_chains": 2,
            "n_draws": 2,
            "param_names": ["a", "b", "sigma"],
        })
        .to_string();
        assert!(
            compute_predictive_checks_json(model_src, data_json, &wrong_hash, &valid_draws, 7)
                .unwrap_err()
                .contains("model_hash")
        );

        // 9. Prior-only model returns graceful unavailable payloads (matching sample_num).
        let prior_only = "model prior_only() { mu ~ normal(0, 1) }";
        let prior_fit = serde_json::json!({
            "n_chains": 2, "n_draws": 4, "param_names": ["mu"]
        })
        .to_string();
        let prior_resp = json(
            &compute_predictive_checks_json(prior_only, "{}", &prior_fit, &[0.1; 8], 7)
                .expect("prior-only predictive checks"),
        );
        assert_eq!(prior_resp["posterior_predictive"]["available"], false);
        assert_eq!(prior_resp["loo"]["available"], false);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wasm_ppl_real_max_treedepth_hits_propagation_and_combine_summation() {
        // 1. Configure `max_tree_depth = 1` on a real hierarchical model so NUTS transitions
        //    deterministically hit the treedepth cap and propagate through `sample_num_chain`
        //    -> `combine_chain_fits_json`.
        let schools_data = r#"{
            "dims": { "School": 8, "Obs": 8 },
            "school": [0, 1, 2, 3, 4, 5, 6, 7],
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
        }"#;
        let shallow_cfg = NutsConfig {
            max_tree_depth: 1,
            ..NutsConfig::default()
        };
        let n_chains = 3u32;
        let draws = 25usize;
        let mut flat = Vec::new();
        let mut metas: Vec<ChainFitMetadata> = Vec::new();
        let mut expected_hits = 0usize;

        for c in 0..n_chains {
            let mut ch = sample_num_chain_typed_with_nuts_config(
                SCHOOLS_NUM,
                schools_data,
                Some("schools"),
                c,
                30,
                draws,
                123,
                None,
                &shallow_cfg,
            )
            .expect("shallow treedepth chain");
            let meta: ChainFitMetadata =
                serde_json::from_str(ch.metadata_json_str()).expect("chain meta");
            assert!(
                meta.diagnostics.max_treedepth_hits > 0,
                "expected chain {c} with max_tree_depth=1 to hit max treedepth, got 0"
            );
            assert!(
                meta.diagnostics.max_treedepth_hits <= draws,
                "max_treedepth_hits ({}) exceeded draws ({draws})",
                meta.diagnostics.max_treedepth_hits
            );
            expected_hits += meta.diagnostics.max_treedepth_hits;
            metas.push(meta);
            flat.extend_from_slice(&ch.take_draws());
        }

        let combined = json(
            &combine_chain_fits_json(&flat, &serde_json::to_string(&metas).expect("metas json"))
                .expect("combine shallow chains"),
        );
        assert_eq!(
            combined["max_treedepth_hits"].as_u64(),
            Some(expected_hits as u64),
            "combined max_treedepth_hits must equal sum of per-chain hits"
        );
        assert!(expected_hits > 0);
        for c in 0..usize::try_from(n_chains).expect("usize") {
            assert_eq!(
                combined["per_chain"][c]["max_treedepth_hits"].as_u64(),
                Some(metas[c].diagnostics.max_treedepth_hits as u64)
            );
        }

        // 2. Arbitrary per-chain `max_treedepth_hits` summation and checked overflow in combine.
        let make_meta = |chain_index: u32, hits: usize, divs: usize| ChainFitMetadata {
            model_name: "m".to_owned(),
            sampler: "nuts".to_owned(),
            model_hash: "abc".to_owned(),
            orig_dim: 1,
            reduced_dim: 1,
            total_params: 1,
            certificates_verified: 0,
            fp_stabilizations: 0,
            hmm_marginals: 0,
            mv_eliminations: 0,
            chain_index,
            warmup: Some(10),
            n_draws: 2,
            n_params: 1,
            seed: 42,
            param_names: vec!["x".to_owned()],
            diagnostics: ChainWorkerDiagnostics {
                chain_index,
                divergences: divs,
                max_treedepth_hits: hits,
                n_evals: 50,
                wall_ms: Some(1.0),
                step_size: Some(0.5),
                e_bfmi: Some(0.9),
            },
        };

        let arb_metas = vec![make_meta(0, 7, 1), make_meta(1, 13, 2), make_meta(2, 5, 0)];
        let arb_combined = json(
            &combine_chain_fits_json(
                &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                &serde_json::to_string(&arb_metas).expect("arb metas"),
            )
            .expect("combine arbitrary hits"),
        );
        assert_eq!(arb_combined["max_treedepth_hits"], 25);
        assert_eq!(arb_combined["divergences"], 3);

        let overflow_hits = vec![make_meta(0, usize::MAX, 0), make_meta(1, 1, 0)];
        let ov_hits_err = combine_chain_fits_json(
            &[0.1, 0.2, 0.3, 0.4],
            &serde_json::to_string(&overflow_hits).expect("overflow hits"),
        )
        .unwrap_err();
        assert!(
            ov_hits_err.contains("max_treedepth_hits overflow"),
            "expected max_treedepth_hits overflow error, got: {ov_hits_err}"
        );

        let overflow_divs = vec![make_meta(0, 0, usize::MAX), make_meta(1, 0, 1)];
        let ov_divs_err = combine_chain_fits_json(
            &[0.1, 0.2, 0.3, 0.4],
            &serde_json::to_string(&overflow_divs).expect("overflow divs"),
        )
        .unwrap_err();
        assert!(
            ov_divs_err.contains("divergences overflow"),
            "expected divergences overflow error, got: {ov_divs_err}"
        );
    }

    #[test]
    fn wasm_ppl_evenly_strided_indices_large_len_u128_no_overflow() {
        // On 32-bit wasm32, `i * (len - 1)` overflows `u32::MAX` (`4_294_967_295`) when
        // `len = 15_000_000` and `target = 400` (`399 * 14_999_999 = 5_984_999_601`).
        let len = 15_000_000usize;
        let target = 400usize;
        let indices = evenly_strided_indices(len, target);
        assert_eq!(indices.len(), target);
        assert_eq!(indices[0], 0);
        assert_eq!(indices[target - 1], len - 1);
        for (i, &got) in indices.iter().enumerate() {
            let expected =
                usize::try_from(((i as u128) * ((len - 1) as u128)) / ((target - 1) as u128))
                    .expect("fits in usize");
            assert_eq!(got, expected, "mismatch at index {i}");
        }
        assert!(
            indices.windows(2).all(|w| w[0] < w[1]),
            "strided indices must be strictly monotonically increasing"
        );

        // Also check max 1 GiB draw count (`134_217_728` draws, `target = 400`).
        let huge_len = SAFE_MAX_DRAW_BUFFER_BYTES / core::mem::size_of::<f64>();
        assert_eq!(strided_index(0, huge_len, target), 0);
        assert_eq!(strided_index(target - 1, huge_len, target), huge_len - 1);
    }

    #[test]
    fn wasm_ppl_cascade_and_mams_treedepth_diagnostics() {
        let clean_src = r"
model clean_gauss() {
    x ~ normal(0, 1)
    y ~ normal(0, 1)
}
";
        // MAMS legitimately reports 0 treedepth hits.
        let mams_ch = sample_num_chain_typed(clean_src, "{}", None, 0, 30, 30, 7, Some("mams"))
            .expect("mams chain");
        let mams_meta: ChainFitMetadata =
            serde_json::from_str(mams_ch.metadata_json_str()).expect("mams meta");
        assert_eq!(mams_meta.diagnostics.max_treedepth_hits, 0);

        // Clean Cascade run reports 0 treedepth hits and propagates cleanly through combine.
        let mut clean_flat = Vec::new();
        let mut clean_metas = Vec::new();
        for c in 0..2u32 {
            let mut ch =
                sample_num_chain_typed(clean_src, "{}", None, c, 30, 30, 11, Some("cascade"))
                    .expect("clean cascade chain");
            clean_metas.push(
                serde_json::from_str::<ChainFitMetadata>(ch.metadata_json_str())
                    .expect("cascade meta"),
            );
            clean_flat.extend_from_slice(&ch.take_draws());
        }
        assert_eq!(clean_metas[0].diagnostics.max_treedepth_hits, 0);
        assert_eq!(clean_metas[1].diagnostics.max_treedepth_hits, 0);
        let clean_combined = json(
            &combine_chain_fits_json(
                &clean_flat,
                &serde_json::to_string(&clean_metas).expect("metas json"),
            )
            .expect("combine clean cascade"),
        );
        assert_eq!(clean_combined["max_treedepth_hits"], 0);

        // Thin rotationally-symmetric 2D ring (radius R=100, radial thickness sigma=0.005):
        // global covariance is isotropic so neither affine whitening nor quadratic-shear/funnel
        // transport can straighten the ring, and half-circumference (pi*R ≈ 314) far exceeds
        // a 2^10-step orbit at radial step size ~0.005, guaranteeing Adaptive-WALNUTS hits
        // `max_tree_depth` and propagates `CascadeDiagnostics.n_max_treedepth` into
        // `ChainWorkerDiagnostics.max_treedepth_hits`.
        let ring_src = r"
model thin_ring(z: real) {
    x ~ normal(0.0, 200.0)
    y ~ normal(0.0, 200.0)
    observe z ~ normal(sqrt(x * x + y * y + 1e-6) - 100.0, 0.005)
}
";
        let ring_data = r#"{ "z": 0.0 }"#;
        let mut ring_flat = Vec::new();
        let mut ring_metas = Vec::new();
        let mut expected_hits = 0usize;
        // Sample 4 independent single-chain Cascade runs on `thin_ring`: a single chain only
        // symmetrizes its 2x2 dense metric globally when warmup crosses a D_4 coordinate axis
        // (~45-50% per chain), so 4 chains robustly observe real max_treedepth hits without
        // depending on a single lucky 2-chain starting angle.
        for c in 0..4u32 {
            let mut ch =
                sample_num_chain_typed(ring_src, ring_data, None, c, 0, 10, 19, Some("cascade"))
                    .expect("ring cascade chain");
            let meta: ChainFitMetadata =
                serde_json::from_str(ch.metadata_json_str()).expect("ring meta");
            assert_eq!(meta.reduced_dim, 2);
            assert_eq!(meta.certificates_verified, 0);
            expected_hits += meta.diagnostics.max_treedepth_hits;
            ring_metas.push(meta);
            ring_flat.extend_from_slice(&ch.take_draws());
        }
        assert!(
            expected_hits > 0,
            "expected Cascade on thin_ring to propagate real max_treedepth_hits > 0; metas={ring_metas:?}"
        );
        let ring_combined = json(
            &combine_chain_fits_json(
                &ring_flat,
                &serde_json::to_string(&ring_metas).expect("ring metas json"),
            )
            .expect("combine ring cascade"),
        );
        assert_eq!(
            ring_combined["max_treedepth_hits"].as_u64(),
            Some(expected_hits as u64)
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn wasm_ppl_compute_predictive_checks_rejects_constrained_support_violations() {
        // 1. Positive parameter used as Normal mean: PPC alone would happily evaluate
        //    `normal(-2.5, 1.0)`, whereas LOO rejects it via `check_supports()`.
        //    `compute_predictive_checks_json` must reject it up front with chain/draw/param context.
        let pos_mean_src = r"
model pos_mean[Obs](y: real[Obs]) {
    mu: positive ~ half_normal(5.0)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1.0)
    }
}
";
        let pos_mean_data = r#"{ "dims": { "Obs": 4 }, "y": [1.1, 1.5, 0.9, 1.3] }"#;
        let fit_2x4 = serde_json::json!({
            "n_chains": 2,
            "n_draws": 4,
            "param_names": ["mu"],
        })
        .to_string();

        // Valid positive draws succeed.
        let ok = json(
            &compute_predictive_checks_json(
                pos_mean_src,
                pos_mean_data,
                &fit_2x4,
                &[1.0, 1.2, 1.1, 1.3, 0.9, 1.4, 1.0, 1.2],
                42,
            )
            .expect("valid positive draws"),
        );
        assert_eq!(ok["posterior_predictive"]["available"], true);
        assert_eq!(ok["loo"]["available"], true);

        // Negative draw at chain 1, draw 2 (slot 6) is rejected cleanly.
        let bad_neg = [1.0, 1.2, 1.1, 1.3, 0.9, 1.4, -2.5, 1.2];
        let neg_err =
            compute_predictive_checks_json(pos_mean_src, pos_mean_data, &fit_2x4, &bad_neg, 42)
                .unwrap_err();
        assert!(
            neg_err.contains("`mu`") && neg_err.contains("chain 1") && neg_err.contains("draw 2"),
            "expected error identifying `mu`, chain 1, draw 2; got: {neg_err}"
        );

        // Zero draw for strictly positive scale is also rejected.
        let bad_zero = [1.0, 0.0, 1.1, 1.3, 0.9, 1.4, 1.0, 1.2];
        let zero_err =
            compute_predictive_checks_json(pos_mean_src, pos_mean_data, &fit_2x4, &bad_zero, 42)
                .unwrap_err();
        assert!(
            zero_err.contains("`mu`")
                && zero_err.contains("chain 0")
                && zero_err.contains("draw 1"),
            "expected error identifying `mu`, chain 0, draw 1; got: {zero_err}"
        );

        // 2. Violation at an un-thinned draw index (when total_draws > MAX_PPC_DRAWS = 200)
        //    must still be caught because support validation runs across ALL draws before thinning.
        let n_chains = 1usize;
        let n_draws = 250usize;
        let mut many_draws = vec![1.2_f64; n_chains * n_draws];
        // Pick an index strictly NOT in `evenly_strided_indices(250, 200)`.
        let thinned = evenly_strided_indices(n_draws, MAX_PPC_DRAWS);
        let skipped_idx = (0..n_draws)
            .find(|idx| !thinned.contains(idx))
            .expect("must have at least one skipped draw when 250 > 200");
        many_draws[skipped_idx] = -0.5;
        let many_draws_fit = serde_json::json!({
            "n_chains": n_chains,
            "n_draws": n_draws,
            "param_names": ["mu"],
        })
        .to_string();
        let skipped_err = compute_predictive_checks_json(
            pos_mean_src,
            pos_mean_data,
            &many_draws_fit,
            &many_draws,
            42,
        )
        .unwrap_err();
        assert!(
            skipped_err.contains("`mu`") && skipped_err.contains(&format!("draw {skipped_idx}")),
            "expected violation at skipped draw {skipped_idx} to be caught before thinning; got: {skipped_err}"
        );

        // 3. Simplex and finite discrete support violations are also rejected cleanly.
        let simplex_src = r"
model simplex_obs[K = 2](y: real[K]) {
    p: simplex[K] ~ dirichlet(ones(K))
    plate k in K {
        observe y[k] ~ normal(p[k], 1.0)
    }
}
";
        let simplex_data = r#"{ "y": [0.4, 0.6] }"#;
        let simplex_fit = serde_json::json!({
            "n_chains": 1,
            "n_draws": 4,
            "param_names": ["p[0]", "p[1]"],
        })
        .to_string();
        let bad_simplex = [0.4, 0.6, 0.5, 0.5, 0.8, 0.7, 0.3, 0.7]; // draw 2 sums to 1.5
        let simplex_err = compute_predictive_checks_json(
            simplex_src,
            simplex_data,
            &simplex_fit,
            &bad_simplex,
            7,
        )
        .unwrap_err();
        assert!(
            simplex_err.contains("`p`") && simplex_err.contains("draw 2"),
            "expected simplex violation on `p` draw 2; got: {simplex_err}"
        );

        let finite_src = r"
model finite_obs[S = 2, Obs](y: real[Obs]) {
    pi: simplex[S] ~ dirichlet(ones(S))
    z: finite[S] ~ categorical(pi)
    plate i in Obs {
        observe y[i] ~ normal(0.0, 1.0)
    }
}
";
        let finite_data = r#"{ "dims": { "Obs": 2 }, "y": [0.1, -0.1] }"#;
        let finite_fit = serde_json::json!({
            "n_chains": 1,
            "n_draws": 4,
            "param_names": ["pi[0]", "pi[1]", "z"],
        })
        .to_string();
        let bad_finite = [
            0.5, 0.5, 0.0, // draw 0
            0.5, 0.5, 1.0, // draw 1
            0.5, 0.5, -1.0, // draw 2 (invalid finite state)
            0.5, 0.5, 0.0, // draw 3
        ];
        let finite_err =
            compute_predictive_checks_json(finite_src, finite_data, &finite_fit, &bad_finite, 7)
                .unwrap_err();
        assert!(
            finite_err.contains("`z`") && finite_err.contains("draw 2"),
            "expected finite support violation on `z` draw 2; got: {finite_err}"
        );
    }

    #[test]
    fn wasm_ppl_compute_predictive_checks_identifies_second_invalid_spd_param() {
        let two_spd_src = r"
dist spd_prior() |m| {
    return 0.0 * sum(m)
}

model two_spd[K = 2](y: real[K]) {
    sigma1: spd[K] ~ spd_prior()
    sigma2: spd[K] ~ spd_prior()
    observe y ~ mv_normal(zeros(K), sigma1)
}
";
        let two_spd_data = r#"{ "y": [0.2, -0.3] }"#;
        let fit_json = serde_json::json!({
            "n_chains": 1,
            "n_draws": 4,
            "param_names": [
                "sigma1[0]", "sigma1[1]", "sigma1[2]", "sigma1[3]",
                "sigma2[0]", "sigma2[1]", "sigma2[2]", "sigma2[3]",
            ],
        })
        .to_string();

        // Draw 0, 1, 3: both sigma1 and sigma2 are valid I_2.
        // Draw 2: sigma1 is valid I_2, sigma2 is non-PD [[1, 2], [2, 1]].
        let draws: Vec<f64> = [
            [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0, 2.0, 0.5, 0.5, 2.0],
            [1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 1.0], // sigma2 non-PD
            [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        ]
        .into_iter()
        .flatten()
        .collect();

        let err = compute_predictive_checks_json(two_spd_src, two_spd_data, &fit_json, &draws, 7)
            .unwrap_err();
        assert!(
            err.contains("`sigma2`") && !err.contains("`sigma1`") && err.contains("draw 2"),
            "expected SPD violation to name `sigma2` (not `sigma1`) at draw 2; got: {err}"
        );
    }

    #[test]
    fn wasm_explain_reports_structured_reduced_dim_and_v010_conjugate_digest() {
        let structured_src = r"
model structured_dims[K5, K4, K3]() {
    p: simplex[K5] ~ dirichlet(ones(K5))
    L: chol_corr[K4] ~ lkj_corr_chol(2.0)
    S: spd[K3] ~ flat()
    z: zero_sum[K5] ~ normal(0.0, 1.0)
}
";
        let structured_data = r#"{"dims":{"K5":5,"K4":4,"K3":3}}"#;
        let raw = explain_num_json(structured_src, structured_data, None, 6).expect("explain");
        let v: Value = serde_json::from_str(&raw).expect("json");
        assert_eq!(v["orig_dim"], 35);
        assert_eq!(v["reduced_dim"], 20);
        assert_eq!(v["certificates_verified"], 0);

        let conj_src = r"
model efron_morris[N](at_bats: int[N], hits: int[N]) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)
    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
";
        let conj_data = r#"{"dims":{"N":4},"at_bats":[45,45,45,45],"hits":[18,17,16,15]}"#;
        let conj_raw = explain_num_json(conj_src, conj_data, None, 6).expect("conj explain");
        let conj_v: Value = serde_json::from_str(&conj_raw).expect("conj json");
        assert_eq!(conj_v["orig_dim"], 6);
        assert_eq!(conj_v["reduced_dim"], 2);
        assert_eq!(conj_v["certificates_verified"], 1);
        let decisions = conj_v["decisions"].as_array().expect("decisions");
        let conj_dec = decisions
            .iter()
            .find(|d| d["rule"] == "pass4.conjugate_beta_binomial" && d["status"] == "fired")
            .expect("expected fired pass4.conjugate_beta_binomial decision");
        let digest = conj_dec["certificate_digest"]
            .as_str()
            .expect("expected non-null certificate_digest for pass4.conjugate_beta_binomial");
        assert_eq!(digest.len(), 64, "expected 64-hex digest, got {digest}");
    }

    #[test]
    fn wasm_explain_and_sample_fire_data_informed_thin_qr_and_partial_center() {
        let reg_src = r"
model linreg_qr[N, P](X: real[N, P], y: real[N]) {
    alpha ~ normal(0, 5)
    beta: real[P] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate i in N { observe y[i] ~ normal(alpha + dot(X[i], beta), sigma) }
}
";
        let n = 20u32;
        let p = 3u32;
        let mut x = Vec::with_capacity((n * p) as usize);
        let mut y = Vec::with_capacity(n as usize);
        for i in 0..n {
            let base = (f64::from(i) - 10.0) / 20.0;
            let x0 = base;
            let x1 = base + 0.01 * (f64::from((i * 7 + 1) % 5) - 2.0);
            let x2 = base + 0.01 * (f64::from((i * 11 + 3) % 5) - 2.0);
            x.extend_from_slice(&[x0, x1, x2]);
            y.push(0.5 + x0 - 0.3 * x1 + 0.05 * (f64::from(i % 3) - 1.0));
        }
        let reg_data =
            serde_json::json!({ "dims": { "N": n, "P": p }, "X": x, "y": y }).to_string();

        let exp_raw = explain_num_json(reg_src, &reg_data, None, 6).expect("explain thin_qr");
        let exp_v: Value = serde_json::from_str(&exp_raw).expect("json");
        assert!(
            exp_v["decisions"]
                .as_array()
                .expect("decisions")
                .iter()
                .any(|d| d["rule"] == "pass5.thin_qr" && d["status"] == "fired"),
            "expected pass5.thin_qr via WASM explain: {exp_v}"
        );

        let sample_raw = sample_num_json(reg_src, &reg_data, None, 2, 20, 20, 42, Some("nuts"))
            .expect("sample thin_qr");
        let sample_v: Value = serde_json::from_str(&sample_raw).expect("sample json");
        assert!(sample_v["certificates_verified"].as_u64().unwrap_or(0) >= 1);
        let names: Vec<&str> = sample_v["summaries"]
            .as_array()
            .expect("summaries")
            .iter()
            .filter_map(|s| s["name"].as_str())
            .collect();
        assert!(
            names.contains(&"beta[0]") && names.contains(&"beta[2]"),
            "expected reconstructed beta params in WASM sample: {names:?}"
        );

        let glmm_src = r"
model glmm_pc[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(1)
    plate j in G { u[j] ~ normal(mu, tau) }
    plate i in N { observe y[i] ~ bernoulli_logit(u[g[i]]) }
}
";
        let glmm_data = r#"{"dims":{"G":3,"N":6},"g":[0,0,1,1,2,2],"y":[1,0,1,1,0,0]}"#;
        let gexp_raw = explain_num_json(glmm_src, glmm_data, None, 6).expect("explain glmm_pc");
        let gexp_v: Value = serde_json::from_str(&gexp_raw).expect("json");
        assert!(
            gexp_v["decisions"]
                .as_array()
                .expect("decisions")
                .iter()
                .any(|d| d["rule"] == "pass5.partial_center" && d["status"] == "fired"),
            "expected pass5.partial_center via WASM explain: {gexp_v}"
        );
    }
}
