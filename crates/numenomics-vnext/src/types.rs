//! Public input and result types of the vNext dispatcher.
//!
//! Results are a **typestate**: [`InferenceOutcome::Completed`] carries only claims that
//! were established at the requested tier; anything the budget or the diagnostics could not
//! establish moves the run to [`InferenceOutcome::Incomplete`] with explicit
//! [`UnresolvedClaim`]s, so a caller cannot read an unverified claim as a verified one.

use std::sync::Arc;

use numenomics_core::rng::Substream;
use numenomics_ir::graph::FactorGraph;
use numenomics_ir::{CompiledModelPlan, PlannerConfig};
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::ilt_csir::IltSampler;
use crate::laws::{DiscrepancyReport, RequestedTier};
use crate::target::Target;
use crate::tce::proposal::Proposal;

/// Forward simulator `y ~ p(y | theta)`.
pub type SimulatorFn = dyn Fn(&[f64], &mut Substream) -> Vec<f64> + Send + Sync;

/// Simulator-based (likelihood-free) model.
#[derive(Clone)]
pub struct SimulatorModel {
    /// Simulator.
    pub simulate: Arc<SimulatorFn>,
    /// Normalized prior over `theta`.
    pub prior: Arc<dyn Proposal>,
    /// Observed data.
    pub y_obs: Vec<f64>,
    /// Simulation budget for training + calibration.
    pub n_simulations: usize,
}

impl core::fmt::Debug for SimulatorModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SimulatorModel")
            .field("y_obs", &self.y_obs)
            .field("n_simulations", &self.n_simulations)
            .finish_non_exhaustive()
    }
}

/// Model input of the dispatcher.
#[derive(Clone)]
pub enum ModelInput {
    /// A compiled `numenomics-ir` plan (reduced marginal + exact back-sampler).
    Plan(Arc<CompiledModelPlan>),
    /// An opaque log-density with gradient.
    Opaque(Arc<dyn Target>),
    /// A spike-and-slab (`DiracAtom`) IR graph for the sticky PDMP engine.
    Spdmp(Arc<FactorGraph>),
    /// A forward simulator (likelihood-free; only [`crate::infer_sbi`] applies).
    Simulator(SimulatorModel),
}

impl core::fmt::Debug for ModelInput {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Plan(p) => f.debug_tuple("Plan").field(&p.summary).finish(),
            Self::Opaque(t) => f.debug_tuple("Opaque").field(&t.dim()).finish(),
            Self::Spdmp(g) => f.debug_tuple("Spdmp").field(&g.dim()).finish(),
            Self::Simulator(s) => f.debug_tuple("Simulator").field(s).finish(),
        }
    }
}

impl ModelInput {
    /// Compile an IR graph with the planner (memory price from `memory_bytes`).
    ///
    /// # Errors
    /// Propagates planner errors.
    pub fn from_graph(graph: &FactorGraph, memory_bytes: usize) -> Result<Self, VNextError> {
        let cfg = PlannerConfig {
            memory_budget_bytes: memory_bytes,
            ..PlannerConfig::default()
        };
        Ok(Self::Plan(Arc::new(numenomics_ir::compile(graph, &cfg)?)))
    }
}

/// Engine selected by the dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Route {
    /// Certified enclosure core (T1 bounds + Theorem-B T0 estimate + exact draws).
    CertifiedCore,
    /// Sticky BPS on spike-and-slab targets with automatic horizon.
    AutoHorizonSpdmp,
    /// ILT + Block CSIR (`A`) or joint pulled-back HMC (`B`).
    IltCsir(IltSampler),
    /// Thermodynamic Continuation Engine.
    Tce,
    /// Amortized simulation-based inference.
    Sbi,
}

/// Kind of a reported claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClaimKind {
    /// Normalizing constant `ln Z`.
    Evidence,
    /// Certified `[Z_lo, Z_hi]` bracket.
    EvidenceBounds,
    /// Total-variation bound of the draws' law.
    TvBound,
    /// Unbiased posterior expectation (coupled estimator).
    UnbiasedExpectation,
    /// Posterior draws passing convergence diagnostics.
    PosteriorDraws,
    /// StateGraph holonomy consistency test.
    Holonomy,
}

/// Evidence tier of a claim (design doc §2.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EvidenceTier {
    /// Unbiased estimator with error bar.
    T0,
    /// Certified bound.
    T1,
    /// Consistent and diagnosed.
    T2,
    /// Approximate (FastApprox, discrepancy-checked).
    T3,
}

impl From<RequestedTier> for EvidenceTier {
    fn from(t: RequestedTier) -> Self {
        match t {
            RequestedTier::T0 => Self::T0,
            RequestedTier::T1 => Self::T1,
            RequestedTier::T2 => Self::T2,
        }
    }
}

/// One established claim.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClaimResult {
    /// Kind.
    pub kind: ClaimKind,
    /// Tier.
    pub tier: EvidenceTier,
    /// Point value (e.g. `ln Z`, TV bound, statistic).
    pub value: f64,
    /// Interval / error bar `[lo, hi]` where applicable.
    pub interval: Option<(f64, f64)>,
    /// Provenance.
    pub detail: String,
}

/// A requested claim that could not be established.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnresolvedClaim {
    /// Kind.
    pub kind: ClaimKind,
    /// Tier that was requested.
    pub requested: EvidenceTier,
    /// Why it is unresolved.
    pub reason: String,
}

/// Convergence and cost diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RunDiagnostics {
    /// Max R-hat over monitored coordinates (`None` if not applicable).
    pub rhat: Option<f64>,
    /// Min bulk ESS over monitored coordinates.
    pub ess: Option<f64>,
    /// Divergent transitions.
    pub divergences: u64,
    /// Target evaluations (where counted).
    pub n_evals: u64,
}

/// Completed (or partial) inference result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VNextResult {
    /// Engine used.
    pub route: Route,
    /// Dispatcher reason.
    pub route_reason: String,
    /// Names of the sampled (reduced) coordinates.
    pub param_names: Vec<String>,
    /// Draws of the sampled coordinates.
    pub draws: Vec<Vec<f64>>,
    /// Draws of the original model's coordinates (exact back-sampling; empty if N/A).
    pub full_draws: Vec<Vec<f64>>,
    /// Posterior means of the sampled coordinates.
    pub mean: Vec<f64>,
    /// Posterior standard deviations of the sampled coordinates.
    pub sd: Vec<f64>,
    /// Established claims.
    pub claims: Vec<ClaimResult>,
    /// Diagnostics.
    pub diagnostics: RunDiagnostics,
}

impl VNextResult {
    /// First claim of a kind.
    pub fn claim(&self, kind: ClaimKind) -> Option<&ClaimResult> {
        self.claims.iter().find(|c| c.kind == kind)
    }
}

/// Partial result with the claims that could not be established.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IncompleteResult {
    /// What was computed.
    pub partial: VNextResult,
    /// Unresolved claims.
    pub unresolved_claims: Vec<UnresolvedClaim>,
}

/// Typestate outcome of [`crate::infer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum InferenceOutcome {
    /// Every requested claim established.
    Completed(VNextResult),
    /// Some requested claims unresolved.
    Incomplete(IncompleteResult),
}

impl InferenceOutcome {
    /// The (possibly partial) result.
    pub fn result(&self) -> &VNextResult {
        match self {
            Self::Completed(r) => r,
            Self::Incomplete(i) => &i.partial,
        }
    }

    /// `true` iff completed.
    pub fn is_completed(&self) -> bool {
        matches!(self, Self::Completed(_))
    }
}

/// FastApprox result: approximate draws plus the mandatory estimand-unit discrepancy check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FastApproxResult {
    /// Unweighted approximate draws.
    pub draws: Vec<Vec<f64>>,
    /// Depth-1 IS log-weights `ln p - ln q`.
    pub log_weights: Vec<f64>,
    /// Approximate means.
    pub mean: Vec<f64>,
    /// Discrepancy report (always contains `var_log_w`).
    pub report: DiscrepancyReport,
}

impl FastApproxResult {
    /// Additive `Var_q(ln w)`.
    pub fn var_log_w(&self) -> f64 {
        self.report.var_log_w
    }
}
