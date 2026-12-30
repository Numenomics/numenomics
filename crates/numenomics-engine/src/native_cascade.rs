//! Self-hosted native `.num` -> `ReducedPosterior` -> Cascade [`Target`] session.
//!
//! Eliminates runtime `stanc3` / C++ / `BridgeStan` compilation during evaluation and
//! provides one unified execution path for both `num_bench` and `numenomics-worker`
//! across all three Cascade regimes:
//!
//! 1. [`CascadeRegime::FullNative`]: native `.num` compiled through the full certified
//!    pass stack (`optimize = 6, certified = true`: Passes 2–6).
//! 2. [`CascadeRegime::Ported`]: zero-`stanc` `.stan` import via `numenomics-stan-import`
//!    compiled through the full certified pass stack (`optimize = 6, certified = true`).
//! 3. [`CascadeRegime::BlackBox`]: native `.num` compiled via `compile_black_box`
//!    (Pass 0 + Pass 6 support bijectors only; Passes 2–5 disabled), evaluated strictly as
//!    an opaque `(logp, grad)` Cascade target.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use numenomics_cascade::cascade::engine::{
    CascadeConfig, CascadeDiagnostics, CascadeKernel, CollapsedNormalGroup,
    CollapsedNormalHierarchy, DEFAULT_SQUEEZE_BINS, GaussianLocationPrior, GroupSuffBounds,
    LogZReliability, OutputContract, ScalePrior1D, SqueezeError, run_cascade_with_model,
};
use numenomics_cascade::target::Target;
use numenomics_cascade::{
    LaplaceConfig, OptimizeConfig, PathfinderModeConfig, run_laplace, run_optimize, run_pathfinder,
};
use numenomics_core::oracle::{ExactNorm, HasNormalization, NormGuard, NormalizationProvenance};
use numenomics_ir::ModelGraph;
use numenomics_model::{
    Atom, DecisionStatus, DistFamily, Dtype, ExprKind, FactorKind, Model, Outcome, Posterior, Size,
    Support, VarId, VarKind,
};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, FlatReconstructPlan, FlatUncSource,
    Pass4CollapsedCore1D, Pass4ScalePrior1D, ReconstructScratch, ReducedPosterior, ReducedScratch,
    compile_black_box, compile_plan,
};
use numenomics_stan_import::{import_stan, sanitize_model_name};
use numenomics_syntax::{ModuleRegistry, compile_source};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

thread_local! {
    static NATIVE_TARGET_SCRATCH: RefCell<Option<ReducedScratch>> = const { RefCell::new(None) };
}

/// Evaluation regime separating white-box compiler wins from pure black-box Cascade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CascadeRegime {
    /// Hand-authored native `.num` with full certified pass stack (`optimize = 6`).
    FullNative,
    /// Zero-`stanc` imported `.stan` with full certified pass stack (`optimize = 6`).
    Ported,
    /// Native `.num` with Passes 2–5 disabled (`compile_black_box`), opaque `(logp, grad)`.
    BlackBox,
}

impl CascadeRegime {
    /// Parses CLI regime names (`native`, `full_native`, `ported`, `blackbox`, `black_box`).
    ///
    /// # Errors
    /// Returns an error string on unrecognized regime tags.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "native" | "full_native" | "full-native" | "whitebox" => Ok(Self::FullNative),
            "ported" | "stan_import" | "stan-import" => Ok(Self::Ported),
            "blackbox" | "black_box" | "black-box" | "bb" => Ok(Self::BlackBox),
            other => Err(format!(
                "unknown regime '{other}' (expected native, ported, or blackbox)"
            )),
        }
    }

    /// Canonical machine-readable regime name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullNative => "full_native",
            Self::Ported => "ported",
            Self::BlackBox => "blackbox",
        }
    }

    /// Explicit access-contract label recorded in `apin` diagnostics.
    #[must_use]
    pub const fn access_contract(self) -> &'static str {
        match self {
            Self::FullNative => "whitebox_native",
            Self::Ported => "whitebox_ported",
            Self::BlackBox => "blackbox_native",
        }
    }
}

/// Shared benchmark output schema (exact `stan_bench.rs` compatibility + native provenance).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchOutput {
    /// Engine identifier (`"Cascade_Native"` / `"Cascade_Ported"` / `"Cascade_BlackBox"`).
    pub engine: String,
    /// Root RNG seed.
    pub seed: u64,
    /// Original continuous unconstrained dimension of the full model.
    pub unc_dim: usize,
    /// Constrained output vector dimension (`param_names.len()`).
    pub constrained_dim: usize,
    /// Stan-style 1-based parameter (and emit) names in column order of `draws_constrained`.
    pub param_names: Vec<String>,
    /// Legacy MIR level field kept for `stan_bench.rs` compatibility.
    pub mir_level: Option<String>,
    /// Selected Cascade route/kernel name.
    pub route: String,
    /// Whether inference completed without abstention.
    pub completed: bool,
    /// Inference wall-clock seconds (excluding compile; includes sampling + reconstruction).
    pub wall_time_s: f64,
    /// Total target evaluations reported by the engine counter (never double-counted).
    pub n_evals: u64,
    /// Total production divergences.
    pub n_divergences: u64,
    /// Audited absolute log-evidence `log Z` (only populated when provenance is `Exact` and
    /// requested or obtained analytically in 0-D / 1-D collapsed-core squeeze rejection).
    pub log_z: Option<f64>,
    /// Certified zero-slack lower bound `log Z_lb <= log Z_full` (when obtained via 1D
    /// collapsed-core outward-rounded enclosure under `NormalizationProvenance::Exact`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_lb: Option<f64>,
    /// Certified zero-slack upper bound `log Z_full <= log Z_ub` (when obtained via 1D
    /// collapsed-core outward-rounded enclosure under `NormalizationProvenance::Exact`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_ub: Option<f64>,
    /// Constrained posterior draws `[C*N][constrained_dim]` in `param_names` order.
    pub draws_constrained: Vec<Vec<f64>>,
    /// Unconstrained posterior draws `[C*N][unc_dim]` in original continuous parameter order.
    pub draws_unconstrained: Vec<Vec<f64>>,
    // ---- Additive native observability fields ----
    /// Evaluation regime (`full_native`, `ported`, `blackbox`).
    pub regime: String,
    /// Compiler optimization level (`6` or `0`).
    pub optimize_level: u8,
    /// Surviving reduced target dimension seen by Cascade.
    pub reduced_dim: usize,
    /// Certified compiler passes that fired (e.g. `"pass4:logquad_block_diag"`).
    pub passes_fired: Vec<String>,
    /// Number of rewrite certificates replayed and verified by `numenomics-cert`.
    pub certificates_verified: usize,
    /// Hex prefix of canonical Level-1 model SHA-256 hash.
    pub model_hash: String,
    /// Evaluation faults mapped to `-inf` by [`ReducedPosteriorTarget`].
    pub n_faults: u64,
    /// Chains returned.
    pub n_chains: usize,
    /// Draws per chain returned.
    pub n_draws: usize,
    /// Parse + compile + certificate replay + data-bind seconds.
    pub compile_s: f64,
    /// Conditional reconstruction + emit evaluation seconds.
    pub reconstruct_s: f64,
    /// Monte Carlo standard error of `log_z` (when estimated via `IntegralEstimate`; `0.0` in 0-D).
    pub log_z_se: Option<f64>,
    /// Typed reliability status of `log_z` gated by `MCSE < 0.3` (issue #317; when `Unreliable`,
    /// `log_z` is withheld as `None` while `log_z_se` remains reported for diagnostics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_reliability: Option<LogZReliability>,
    /// Evaluation counter provenance (`"native_engine_counter"` or `"exact_0d_analytic"`).
    pub evals_source: String,
}

/// Runtime knobs for [`NativeCascadeSession::run`].
#[derive(Clone, Debug)]
pub struct NativeRunConfig {
    /// Root RNG seed.
    pub seed: u64,
    /// Hard evaluation cap (`0` = uncapped default schedule, identical policy across regimes).
    pub max_evals: usize,
    /// Optional wall-clock limit in seconds.
    pub max_seconds: Option<f64>,
    /// Number of chains `C`.
    pub n_chains: usize,
    /// Draws per chain `N`.
    pub draws_per_chain: usize,
    /// Warmup budget fraction when `max_evals > 0`.
    pub warmup_frac: f64,
    /// Optional Rayon thread count (`Some(1)` or `Some(0)` forces serial execution).
    pub threads: Option<usize>,
    /// Explicit parallel-chain override (`None` follows `threads`).
    pub parallel_chains: Option<bool>,
    /// Request `OutputContract::IntegralEstimate` for `log_z` (only honored when provenance is `Exact`).
    pub with_evidence: bool,
    /// Optional forced Cascade kernel (for matched-sampler ablations).
    pub force_kernel: Option<numenomics_cascade::cascade::engine::CascadeKernel>,
}

impl Default for NativeRunConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            max_evals: 0,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 1000,
            warmup_frac: 0.30,
            threads: None,
            parallel_chains: None,
            with_evidence: false,
            force_kernel: None,
        }
    }
}

/// Complete output of [`NativeCascadeSession::run`] serving both `num_bench` and `numenomics-worker`.
#[derive(Clone, Debug)]
pub struct NativeRunResult {
    /// Full `BenchOutput` record for `num_bench`.
    pub bench: BenchOutput,
    /// Chain-structured constrained draws `[C][N][constrained_dim]` for `approx_v2.bin`.
    pub chains_constrained: Vec<Vec<Vec<f64>>>,
    /// Optional importance log-weights (length `C*N`) when non-uniform.
    pub log_weights: Option<Vec<f64>>,
    /// Honest abstention flag.
    pub abstained: bool,
    /// Abstention reason when `abstained == true`.
    pub abstain_reason: Option<String>,
    /// Rich diagnostics JSON embedded into `approx_v2.bin` and sidecar `.json`.
    pub worker_diagnostics: Value,
}

/// Flat-buffer output of [`NativeCascadeSession::run_flat`] for zero-copy `approx_v2.bin`
/// serialization in `numenomics-worker`, skipping discarded `draws_unconstrained` and
/// duplicated nested `chains_constrained` / `draws_constrained` allocations.
#[derive(Clone, Debug)]
pub struct NativeFlatRunResult {
    /// Number of retained chains `C`.
    pub n_chains: usize,
    /// Retained draws per chain `N`.
    pub draws_per_chain: usize,
    /// Constrained output dimension `D` (`param_names.len()`).
    pub constrained_dim: usize,
    /// Contiguous row-major constrained draws of length `C * N * D`.
    pub flat_draws: Vec<f64>,
    /// Optional importance log-weights (length `C*N`) when non-uniform.
    pub log_weights: Option<Vec<f64>>,
    /// Honest abstention flag.
    pub abstained: bool,
    /// Abstention reason when `abstained == true`.
    pub abstain_reason: Option<String>,
    /// Rich diagnostics JSON embedded into `approx_v2.bin` and sidecar `.json`.
    pub worker_diagnostics: Value,
    /// Wall-clock inference seconds (sampling + reconstruction).
    pub wall_time_s: f64,
    /// Draw reconstruction seconds.
    pub reconstruct_s: f64,
}

/// Single point evaluation returned by [`NativeCascadeSession::probe_unconstrained`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParityProbeResult {
    /// Unconstrained input coordinates `q`.
    pub q: Vec<f64>,
    /// Reduced log-density `log p(q)` (including Pass 6 Jacobian).
    pub logp: Option<f64>,
    /// Exact gradient `∇_q log p(q)`.
    pub grad: Vec<f64>,
    /// Constrained surviving parameter vector `theta = T(q)`.
    pub theta: Vec<f64>,
    /// Pass 6 log-abs-det Jacobian `log |det JT(q)|`.
    pub log_jac: f64,
    /// Outcome tag (`"finite"`, `"outside_support"`, `"fault"`).
    pub status: String,
    /// Optional fault diagnostic message.
    pub message: Option<String>,
}

/// Thread-safe Cascade [`Target`] adapter around a data-bound [`ReducedPosterior`].
#[derive(Debug)]
pub struct ReducedPosteriorTarget {
    posterior: Arc<ReducedPosterior>,
    provenance: NormalizationProvenance,
    param_names: Vec<String>,
    include_jacobian: bool,
    faults: AtomicU64,
}

impl ReducedPosteriorTarget {
    /// Wraps `posterior` with audited normalization provenance (Pass 6 Jacobian included).
    #[must_use]
    pub fn new(posterior: Arc<ReducedPosterior>, provenance: NormalizationProvenance) -> Self {
        Self::with_jacobian(posterior, provenance, true)
    }

    /// Wraps `posterior` with explicit Pass 6 Jacobian inclusion (`false` = constrained penalized MLE).
    #[must_use]
    pub fn with_jacobian(
        posterior: Arc<ReducedPosterior>,
        provenance: NormalizationProvenance,
        include_jacobian: bool,
    ) -> Self {
        let mut param_names = Vec::with_capacity(posterior.layout().total_dim);
        for v in &posterior.layout().vars {
            if v.len == 1 {
                param_names.push(v.name.clone());
            } else {
                for i in 0..v.len {
                    param_names.push(format!("{}.{}", v.name, i + 1));
                }
            }
        }
        Self {
            posterior,
            provenance,
            param_names,
            include_jacobian,
            faults: AtomicU64::new(0),
        }
    }

    /// Number of evaluation faults (`NaN`, non-finite gradient, IR fault) mapped to `-inf`.
    #[must_use]
    pub fn faults(&self) -> u64 {
        self.faults.load(Ordering::Relaxed)
    }

    /// Underlying [`ReducedPosterior`].
    #[must_use]
    pub fn posterior(&self) -> &ReducedPosterior {
        &self.posterior
    }

    fn with_scratch<R>(f: impl FnOnce(&mut ReducedScratch) -> R) -> R {
        NATIVE_TARGET_SCRATCH.with(|cell| {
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

impl Target for ReducedPosteriorTarget {
    fn dim(&self) -> usize {
        self.posterior.layout().total_dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if !self.include_jacobian {
            let mut g = vec![0.0_f64; self.dim()];
            return self.log_density_grad(x, &mut g);
        }
        let outcome = Self::with_scratch(|scratch| self.posterior.eval_value(x, scratch));
        match outcome {
            Outcome::Finite(v) if v.is_finite() => v,
            Outcome::OutsideSupport => f64::NEG_INFINITY,
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                self.faults.fetch_add(1, Ordering::Relaxed);
                f64::NEG_INFINITY
            }
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let outcome = Self::with_scratch(|scratch| {
            self.posterior
                .eval_value_grad_with_jacobian(x, grad, scratch, self.include_jacobian)
        });
        match outcome {
            Outcome::Finite(v) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
            Outcome::OutsideSupport => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                grad.fill(0.0);
                self.faults.fetch_add(1, Ordering::Relaxed);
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
            Outcome::OutsideSupport => {
                hvp_out.fill(0.0);
                Some(f64::NEG_INFINITY)
            }
            Outcome::Finite(_) | Outcome::Fault { .. } => {
                hvp_out.fill(0.0);
                self.faults.fetch_add(1, Ordering::Relaxed);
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

impl HasNormalization for ReducedPosteriorTarget {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        self.provenance.clone()
    }
}

/// Audits whether a Level-1 [`Model`] has provably normalized absolute evidence `Z`.
///
/// Returns [`NormalizationProvenance::Exact`] only when:
/// - the model is native (not `Evidence::Assumed` from `stan-import`),
/// - no arbitrary `Potential` factor is present,
/// - no distribution modifier (`Trunc`/`Cens`/`Mi`/`Weight`) is present,
/// - no `Ordered` support variable is present (ordered iid normals integrate to `1/K!`),
/// - every `Parameter` has **exactly one** proper normalized `Dist` prior factor whose
///   natural support matches the parameter's declared [`Support`] (e.g. `Normal` requires
///   `Support::Real`, `HalfNormal` requires `Lower(0)`, `Beta` requires `Interval(0, 1)`,
///   `Bernoulli`/`BernoulliLogit` require `Support::Finite(d)` with static cardinality `2`,
///   and `Categorical`/`CategoricalLogit` require `Support::Finite(d)` matching the single
///   non-empty category dimension of the probability/logit vector),
///   whose gather indices are distinct `PlateIndex` atoms matching `factor.plates` one-to-one,
///   and whose plate dimensions plus distribution event dimensions cover `var.ty.dims` exactly once,
/// - every latent prior argument and parameter support bound is provably total and finite on
///   the declared supports of its inputs (e.g. `log(x)` requires provably positive `x`,
///   `sqrt(x)` requires non-negative `x`, division/reciprocal require provably nonzero
///   denominators, `logit(x)` requires `x ∈ (0, 1)`),
/// - the parameter prior and support-bound dependency graph is strictly acyclic (no
///   self-referential `x ~ normal(x, 1)` or mutual cycles `x ~ normal(y, 1); y ~ normal(x, 1)`).
///
/// Otherwise returns [`NormalizationProvenance::Unknown`], preventing improper flat-prior
/// models (e.g. `garch11`), cyclic priors, partial prior expressions (`normal(log(x), 1)` with
/// `x: real`), or mismatched-support priors (`x: positive ~ normal(0, 1)`) from emitting biased
/// absolute evidence.
#[must_use]
pub fn audit_normalization_provenance(
    model: &Model,
    is_stan_import: bool,
) -> NormalizationProvenance {
    audit_normalization_provenance_impl(model, None, is_stan_import)
}

/// Audits normalization provenance using runtime-bound [`BoundData`] to verify declared
/// [`Support`] and index bounds on `VarKind::Data` variables.
///
/// Standalone [`audit_normalization_provenance`] never trusts unverified `Data` supports because
/// callers can bind out-of-support values; this entry point trusts a `Data` variable's declared
/// support only when every bound value passes runtime validation.
#[must_use]
pub(crate) fn audit_normalization_provenance_with_data(
    model: &Model,
    data: &BoundData,
    is_stan_import: bool,
) -> NormalizationProvenance {
    audit_normalization_provenance_impl(model, Some(data), is_stan_import)
}

fn audit_normalization_provenance_impl(
    model: &Model,
    data: Option<&BoundData>,
    is_stan_import: bool,
) -> NormalizationProvenance {
    if is_stan_import {
        return NormalizationProvenance::Unknown;
    }
    let mut param_ids: BTreeSet<VarId> = BTreeSet::new();
    let mut det_init: BTreeMap<VarId, numenomics_model::ExprId> = BTreeMap::new();
    for v in &model.vars {
        if v.kind == VarKind::Param {
            if matches!(v.ty.support, Support::Ordered(_)) {
                return NormalizationProvenance::Unknown;
            }
            param_ids.insert(v.id);
        } else if v.kind == VarKind::Deterministic
            && let Some(init) = v.init
        {
            det_init.insert(v.id, init);
        }
    }

    let verified_data = data.map_or_else(BTreeSet::new, |bound| {
        collect_verified_data_vars(model, bound)
    });
    let mut ctx = ProvenanceCtx::new(model, &det_init, verified_data, data);

    let mut prior_counts: BTreeMap<VarId, usize> = BTreeMap::new();
    let mut deps: BTreeMap<VarId, BTreeSet<VarId>> = BTreeMap::new();
    for v in &model.vars {
        if v.kind == VarKind::Param {
            let entry = deps.entry(v.id).or_default();
            for bound_e in v.ty.support.bound_exprs() {
                if !ctx.eval_pred(bound_e, ExprPredicate::Total) {
                    return NormalizationProvenance::Unknown;
                }
                collect_transitive_param_refs(model, bound_e, &param_ids, &det_init, entry);
            }
        }
    }

    for f in &model.factors {
        if f.modifier.is_some() {
            return NormalizationProvenance::Unknown;
        }
        let FactorKind::Dist {
            family,
            value,
            args,
            role,
        } = &f.kind
        else {
            return NormalizationProvenance::Unknown;
        };
        if !is_provenance_normalized_family(*family) {
            return NormalizationProvenance::Unknown;
        }
        if *role == numenomics_model::FactorRole::Latent {
            let Some(vid) = extract_full_coverage_prior_target(model, &f.plates, *family, *value)
            else {
                return NormalizationProvenance::Unknown;
            };
            let Some(var) = model.var(vid) else {
                return NormalizationProvenance::Unknown;
            };
            if !prior_args_provably_in_domain(&mut ctx, *family, args)
                || !prior_matches_declared_support(&mut ctx, *family, &var.ty.support, args)
            {
                return NormalizationProvenance::Unknown;
            }
            *prior_counts.entry(vid).or_insert(0) += 1;
            let entry = deps.entry(vid).or_default();
            for &aid in args {
                collect_transitive_param_refs(model, aid, &param_ids, &det_init, entry);
            }
        }
    }
    for &pid in &param_ids {
        if prior_counts.get(&pid).copied().unwrap_or(0) != 1 {
            return NormalizationProvenance::Unknown;
        }
    }
    // Verify the parameter prior + support-bound dependency graph is strictly acyclic (DAG).
    if has_dependency_cycle(&param_ids, &deps) {
        return NormalizationProvenance::Unknown;
    }
    NormalizationProvenance::Exact
}

const fn is_provenance_normalized_family(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::HalfNormal
            | DistFamily::Cauchy
            | DistFamily::HalfCauchy
            | DistFamily::Exponential
            | DistFamily::StudentT
            | DistFamily::HalfStudentT
            | DistFamily::Beta
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::LogNormal
            | DistFamily::Weibull
            | DistFamily::Dirichlet
            | DistFamily::LkjCorrChol
            | DistFamily::MvNormal
            | DistFamily::MvNormalChol
            | DistFamily::Categorical
            | DistFamily::Bernoulli
            | DistFamily::BernoulliLogit
            | DistFamily::Poisson
            | DistFamily::PoissonLog
            | DistFamily::Binomial
            | DistFamily::BinomialLogit
            | DistFamily::NegBinomial2
            | DistFamily::CategoricalLogit
            | DistFamily::OrderedLogistic
    )
}

fn collect_transitive_param_refs(
    model: &Model,
    root: numenomics_model::ExprId,
    param_ids: &BTreeSet<VarId>,
    det_init: &BTreeMap<VarId, numenomics_model::ExprId>,
    out: &mut BTreeSet<VarId>,
) {
    let mut stack = vec![root];
    let mut visited_exprs = BTreeSet::new();
    let mut visited_dets = BTreeSet::new();
    while let Some(eid) = stack.pop() {
        if !visited_exprs.insert(eid) {
            continue;
        }
        let Some(node) = model.exprs.get(eid) else {
            continue;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if param_ids.contains(vid) {
                    out.insert(*vid);
                } else if let Some(&init_e) = det_init.get(vid)
                    && visited_dets.insert(*vid)
                {
                    stack.push(init_e);
                }
            }
            ExprKind::Atom { .. } => {}
            ExprKind::Map { args, .. } | ExprKind::Call { args, .. } => {
                stack.extend(args.iter().copied());
            }
            ExprKind::Reduce { arg, .. } => stack.push(*arg),
            ExprKind::Gather { source, index, .. } => {
                stack.push(*source);
                stack.push(*index);
            }
            ExprKind::Contract { inputs, .. } => {
                for &(e, _) in inputs {
                    stack.push(e);
                }
            }
            ExprKind::Scan { init, body, .. } => {
                stack.push(*init);
                stack.push(*body);
            }
            ExprKind::LinOp(op) => collect_linop_exprs(op, &mut stack),
        }
    }
}

fn collect_linop_exprs(op: &numenomics_model::LinOp, out: &mut Vec<numenomics_model::ExprId>) {
    use numenomics_model::LinOp;
    match op {
        LinOp::Diag { diag, .. } => out.push(*diag),
        LinOp::Dense { matrix, .. } => out.push(*matrix),
        LinOp::Sparse { values, .. } => out.push(*values),
        LinOp::LowRank { factor, diag, .. } => {
            out.push(*factor);
            out.push(*diag);
        }
        LinOp::Kron(a, b) => {
            collect_linop_exprs(a, out);
            collect_linop_exprs(b, out);
        }
        LinOp::BlockDiag { block, .. } => collect_linop_exprs(block, out),
        LinOp::Kernel { inputs, params, .. } => {
            out.push(*inputs);
            out.extend(params.iter().copied());
        }
        LinOp::StateSpace {
            transition,
            process_cov,
            ..
        } => {
            out.push(*transition);
            out.push(*process_cov);
        }
        LinOp::Sum(ops) => {
            for inner in ops {
                collect_linop_exprs(inner, out);
            }
        }
        LinOp::Scale { scalar, op } => {
            out.push(*scalar);
            collect_linop_exprs(op, out);
        }
        LinOp::Congruence { design, inner } => {
            out.push(*design);
            if let Some(m) = inner {
                collect_linop_exprs(m, out);
            }
        }
    }
}

fn has_dependency_cycle(nodes: &BTreeSet<VarId>, deps: &BTreeMap<VarId, BTreeSet<VarId>>) -> bool {
    fn dfs(
        u: VarId,
        deps: &BTreeMap<VarId, BTreeSet<VarId>>,
        color: &mut BTreeMap<VarId, u8>,
    ) -> bool {
        color.insert(u, 1);
        if let Some(nbrs) = deps.get(&u) {
            for &v in nbrs {
                match color.get(&v).copied().unwrap_or(0) {
                    1 => return true,
                    0 if dfs(v, deps, color) => return true,
                    _ => {}
                }
            }
        }
        color.insert(u, 2);
        false
    }
    // 0 = unvisited, 1 = visiting (on current recursion stack), 2 = done.
    let mut color: BTreeMap<VarId, u8> = BTreeMap::new();
    for &u in nodes {
        if color.get(&u).copied().unwrap_or(0) == 0 && dfs(u, deps, &mut color) {
            return true;
        }
    }
    false
}

const DATA_SUPPORT_TOL: f64 = 1e-6;

fn resolve_dim_len(
    model: &Model,
    dim_id: numenomics_model::DimId,
    data: &BoundData,
) -> Option<usize> {
    let dim = model.dim(dim_id)?;
    match &dim.size {
        Size::Static(n) => Some(*n),
        Size::Dynamic(name) => data.dim_sizes.get(name).copied(),
    }
}

fn collect_verified_data_vars(model: &Model, data: &BoundData) -> BTreeSet<VarId> {
    let mut verified = BTreeSet::new();
    for var in &model.vars {
        if var.kind == VarKind::Data && validate_data_var(model, var, data) {
            verified.insert(var.id);
        }
    }
    verified
}

fn validate_data_var(model: &Model, var: &numenomics_model::VarDecl, data: &BoundData) -> bool {
    let Ok(shape) = resolve_shape(model, &var.ty.dims, data) else {
        return false;
    };
    let expected_len: usize = shape
        .iter()
        .product::<usize>()
        .max(usize::from(shape.is_empty()));
    let is_int = matches!(var.ty.dtype, Dtype::Int | Dtype::Index(_))
        || matches!(var.ty.support, Support::Finite(_));

    if is_int {
        let Some(ints) = data.ints.get(&var.name) else {
            return false;
        };
        if ints.len() != expected_len {
            return false;
        }
        if let Dtype::Index(idx_dim) = var.ty.dtype {
            let Some(dim_len) = resolve_dim_len(model, idx_dim, data) else {
                return false;
            };
            if !ints
                .iter()
                .all(|&v| v >= 0 && usize::try_from(v).is_ok_and(|u| u < dim_len))
            {
                return false;
            }
        }
        match &var.ty.support {
            Support::Real => true,
            Support::Finite(d) => resolve_dim_len(model, *d, data).is_some_and(|k| {
                k >= 1
                    && ints
                        .iter()
                        .all(|&v| v >= 0 && usize::try_from(v).is_ok_and(|u| u < k))
            }),
            _ => {
                #[allow(clippy::cast_precision_loss)]
                let as_reals: Vec<f64> = ints.iter().map(|&v| v as f64).collect();
                validate_real_support(model, var, &shape, &as_reals, data)
            }
        }
    } else {
        let Some(reals) = data.reals.get(&var.name) else {
            return false;
        };
        if reals.len() != expected_len || !reals.iter().all(|v| v.is_finite()) {
            return false;
        }
        validate_real_support(model, var, &shape, reals, data)
    }
}

fn validate_real_support(
    model: &Model,
    var: &numenomics_model::VarDecl,
    shape: &[usize],
    vals: &[f64],
    data: &BoundData,
) -> bool {
    match &var.ty.support {
        Support::Real => true,
        Support::Lower(lo) => {
            expr_const_f64(model, *lo).is_some_and(|lo_v| vals.iter().all(|&v| v > lo_v))
        }
        Support::Upper(hi) => {
            expr_const_f64(model, *hi).is_some_and(|hi_v| vals.iter().all(|&v| v < hi_v))
        }
        Support::Interval(lo, hi) => matches!(
            (expr_const_f64(model, *lo), expr_const_f64(model, *hi)),
            (Some(a), Some(b)) if b > a && vals.iter().all(|&v| v > a && v < b)
        ),
        Support::Simplex(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            fiber.iter().all(|&v| v > 0.0)
                && (fiber.iter().sum::<f64>() - 1.0).abs() <= DATA_SUPPORT_TOL
        }),
        Support::Ordered(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            fiber.windows(2).all(|w| w[0] < w[1])
        }),
        Support::ZeroSum(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            fiber.iter().sum::<f64>().abs() <= DATA_SUPPORT_TOL
        }),
        Support::UnitVector(d) => check_dim_fibers(&var.ty.dims, shape, vals, *d, |fiber| {
            let norm_sq: f64 = fiber.iter().map(|v| v * v).sum();
            (norm_sq - 1.0).abs() <= DATA_SUPPORT_TOL
        }),
        Support::Finite(d) => resolve_dim_len(model, *d, data).is_some_and(|k| {
            #[allow(clippy::cast_precision_loss)]
            let states = k as f64;
            k >= 1
                && vals
                    .iter()
                    .all(|&v| (0.0..states).contains(&v) && v.fract() == 0.0)
        }),
        Support::CholCorr(d) => {
            check_trailing_square_matrices(&var.ty.dims, shape, vals, *d, is_valid_chol_corr)
        }
        Support::Spd(d) => {
            check_trailing_square_matrices(&var.ty.dims, shape, vals, *d, is_valid_spd)
        }
    }
}

fn check_dim_fibers(
    dims: &[numenomics_model::DimId],
    shape: &[usize],
    vals: &[f64],
    target_dim: numenomics_model::DimId,
    predicate: impl Fn(&[f64]) -> bool,
) -> bool {
    let mut matched_axis = None;
    for (ax, &d) in dims.iter().enumerate() {
        if d == target_dim {
            if matched_axis.is_some() {
                return false;
            }
            matched_axis = Some(ax);
        }
    }
    let Some(ax) = matched_axis else {
        return false;
    };
    let k = shape[ax];
    if k == 0 {
        return false;
    }
    let inner_stride: usize = shape[ax + 1..].iter().product();
    let outer_count: usize = shape[..ax].iter().product();
    let mut fiber = vec![0.0_f64; k];
    for outer in 0..outer_count {
        for inner in 0..inner_stride {
            let base = outer * (k * inner_stride) + inner;
            for (i, slot) in fiber.iter_mut().enumerate() {
                *slot = vals[base + i * inner_stride];
            }
            if !predicate(&fiber) {
                return false;
            }
        }
    }
    true
}

fn check_trailing_square_matrices(
    dims: &[numenomics_model::DimId],
    shape: &[usize],
    vals: &[f64],
    target_dim: numenomics_model::DimId,
    predicate: impl Fn(usize, &[f64]) -> bool,
) -> bool {
    let n = dims.len();
    if n < 2 || dims[n - 2] != target_dim || dims[n - 1] != target_dim {
        return false;
    }
    let k = shape[n - 1];
    if k == 0 || shape[n - 2] != k {
        return false;
    }
    vals.chunks_exact(k * k).all(|mat| predicate(k, mat))
}

fn is_valid_chol_corr(k: usize, m: &[f64]) -> bool {
    m.chunks_exact(k).enumerate().all(|(i, row)| {
        let sum_sq: f64 = row.iter().map(|v| v * v).sum();
        row[i] > 0.0
            && row[i + 1..].iter().all(|&v| v.abs() <= DATA_SUPPORT_TOL)
            && (sum_sq - 1.0).abs() <= DATA_SUPPORT_TOL
    })
}

fn is_valid_spd(k: usize, m: &[f64]) -> bool {
    for i in 0..k {
        for j in (i + 1)..k {
            if (m[i * k + j] - m[j * k + i]).abs() > DATA_SUPPORT_TOL {
                return false;
            }
        }
    }
    let mut l = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = m[i * k + j];
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return false;
                }
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    true
}

fn dims_nonempty_static(
    model: &Model,
    dims: &[numenomics_model::DimId],
    data: Option<&BoundData>,
) -> bool {
    dims.iter().all(|d| {
        model.dim(*d).is_some_and(|dim| match &dim.size {
            Size::Static(n) => *n > 0,
            Size::Dynamic(name) => {
                data.is_some_and(|bound| bound.dim_sizes.get(name).is_some_and(|&n| n > 0))
            }
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ExprPredicate {
    Total,
    Positive,
    NonNegative,
    Negative,
    NonZero,
    GtNegOne,
    Unit,
    ValidIndex(numenomics_model::DimId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemoState {
    Visiting,
    Cached(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimplexMemo {
    Visiting,
    Cached(Option<numenomics_model::DimId>),
}

/// Memoized provenance checker ensuring `O(|E|)` traversal across shared deterministic DAGs
/// and restricting `VarKind::Data` support proofs to runtime-verified data variables.
struct ProvenanceCtx<'a> {
    model: &'a Model,
    det_init: &'a BTreeMap<VarId, numenomics_model::ExprId>,
    verified_data: BTreeSet<VarId>,
    data: Option<&'a BoundData>,
    memo: BTreeMap<(numenomics_model::ExprId, ExprPredicate), MemoState>,
    simplex_memo: BTreeMap<numenomics_model::ExprId, SimplexMemo>,
}

impl<'a> ProvenanceCtx<'a> {
    const fn new(
        model: &'a Model,
        det_init: &'a BTreeMap<VarId, numenomics_model::ExprId>,
        verified_data: BTreeSet<VarId>,
        data: Option<&'a BoundData>,
    ) -> Self {
        Self {
            model,
            det_init,
            verified_data,
            data,
            memo: BTreeMap::new(),
            simplex_memo: BTreeMap::new(),
        }
    }

    fn var_support_trusted(&self, var: &numenomics_model::VarDecl) -> bool {
        match var.kind {
            VarKind::Param => true,
            VarKind::Data => self.verified_data.contains(&var.id),
            VarKind::Deterministic | VarKind::Local => false,
        }
    }

    fn eval_pred(&mut self, expr_id: numenomics_model::ExprId, pred: ExprPredicate) -> bool {
        let key = (expr_id, pred);
        if let Some(state) = self.memo.get(&key) {
            return match *state {
                MemoState::Visiting => false,
                MemoState::Cached(v) => v,
            };
        }
        self.memo.insert(key, MemoState::Visiting);
        let res = match pred {
            ExprPredicate::Total => self.eval_total(expr_id),
            ExprPredicate::Positive => self.eval_positive(expr_id),
            ExprPredicate::NonNegative => self.eval_nonnegative(expr_id),
            ExprPredicate::Negative => self.eval_negative(expr_id),
            ExprPredicate::NonZero => self.eval_nonzero(expr_id),
            ExprPredicate::GtNegOne => self.eval_gt_neg_one(expr_id),
            ExprPredicate::Unit => self.eval_unit(expr_id),
            ExprPredicate::ValidIndex(dim) => self.eval_valid_index(expr_id, dim),
        };
        self.memo.insert(key, MemoState::Cached(res));
        res
    }

    fn eval_simplex_dim(
        &mut self,
        expr_id: numenomics_model::ExprId,
    ) -> Option<numenomics_model::DimId> {
        if let Some(state) = self.simplex_memo.get(&expr_id) {
            return match *state {
                SimplexMemo::Visiting => None,
                SimplexMemo::Cached(d) => d,
            };
        }
        self.simplex_memo.insert(expr_id, SimplexMemo::Visiting);
        let res = self.eval_simplex_dim_uncached(expr_id);
        self.simplex_memo.insert(expr_id, SimplexMemo::Cached(res));
        res
    }

    #[allow(clippy::too_many_lines)]
    fn eval_total(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{Literal, MapOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } => match atom {
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                } => v.is_finite(),
                Atom::Const(Literal::Int(_) | Literal::Bool(_))
                | Atom::Fill {
                    value: Literal::Int(_) | Literal::Bool(_),
                }
                | Atom::PlateIndex(_) => true,
                Atom::Ref(vid) => {
                    if let Some(&init_e) = self.det_init.get(vid) {
                        return self.eval_pred(init_e, ExprPredicate::Total);
                    }
                    self.model.var(*vid).is_some_and(|var| match var.kind {
                        VarKind::Param => true,
                        VarKind::Data => {
                            self.data.is_none() || self.verified_data.contains(&var.id)
                        }
                        VarKind::Deterministic | VarKind::Local => false,
                    })
                }
            },
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Total)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Neg
                    | MapOp::Exp
                    | MapOp::Abs
                    | MapOp::Tanh
                    | MapOp::Sigmoid
                    | MapOp::Softplus
                    | MapOp::Log1pExp
                    | MapOp::Sin
                    | MapOp::Cos
                    | MapOp::Atan
                    | MapOp::Square
                    | MapOp::Relu
                    | MapOp::Not
                    | MapOp::Expand(_)
                    | MapOp::Expm1
                    | MapOp::NormalCdf
                    | MapOp::PhiApprox
                    | MapOp::Erfcx
                    | MapOp::LogBesselI0
                    | MapOp::CauchitInv
                    | MapOp::CloglogInv
                    | MapOp::TanHalfInv => self.eval_pred(args[0], ExprPredicate::Total),
                    MapOp::Log | MapOp::Lgamma => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Log1p => self.eval_pred(args[0], ExprPredicate::GtNegOne),
                    MapOp::Sqrt => self.eval_pred(args[0], ExprPredicate::NonNegative),
                    MapOp::Logit => self.eval_pred(args[0], ExprPredicate::Unit),
                    MapOp::Inv => self.eval_pred(args[0], ExprPredicate::NonZero),
                    MapOp::Add
                    | MapOp::Sub
                    | MapOp::Mul
                    | MapOp::Lt
                    | MapOp::Le
                    | MapOp::Gt
                    | MapOp::Ge
                    | MapOp::Eq
                    | MapOp::Ne
                    | MapOp::And
                    | MapOp::Or
                    | MapOp::LogAddExp => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Total)
                    }
                    MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::NonZero)
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1]) {
                            if exp_int >= 0 {
                                self.eval_pred(args[0], ExprPredicate::Total)
                            } else {
                                self.eval_pred(args[0], ExprPredicate::NonZero)
                            }
                        } else if expr_const_f64(self.model, args[1]) == Some(0.5) {
                            self.eval_pred(args[0], ExprPredicate::NonNegative)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::LogDiffExp => {
                        matches!(
                            (
                                expr_const_f64(self.model, args[0]),
                                expr_const_f64(self.model, args[1])
                            ),
                            (Some(a), Some(b)) if a > b
                        )
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Total)
                            && self.eval_pred(args[2], ExprPredicate::Total)
                    }
                    MapOp::LogMix => {
                        self.eval_pred(args[0], ExprPredicate::Unit)
                            && self.eval_pred(args[1], ExprPredicate::Total)
                            && self.eval_pred(args[2], ExprPredicate::Total)
                    }
                }
            }
            ExprKind::Reduce { arg, dims, .. } => {
                dims_nonempty_static(self.model, dims, self.data)
                    && self.eval_pred(*arg, ExprPredicate::Total)
            }
            ExprKind::Contract { inputs, .. } => inputs
                .iter()
                .all(|&(e, _)| self.eval_pred(e, ExprPredicate::Total)),
            ExprKind::Call { kernel, args } => {
                kernel.0 == numenomics_model::VEC_LIKE_KERNEL
                    && args.len() >= 2
                    && args
                        .iter()
                        .all(|&a| self.eval_pred(a, ExprPredicate::Total))
            }
            ExprKind::LinOp(_) | ExprKind::Scan { .. } => false,
        }
    }

    fn eval_valid_index(
        &mut self,
        expr_id: numenomics_model::ExprId,
        target_dim: numenomics_model::DimId,
    ) -> bool {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::PlateIndex(d),
                ..
            } => *d == target_dim,
            ExprKind::Atom {
                atom: Atom::Const(numenomics_model::Literal::Int(v)),
                ..
            } => {
                *v >= 0
                    && usize::try_from(*v).is_ok_and(|idx| {
                        self.model
                            .dim(target_dim)
                            .is_some_and(|d| matches!(d.size, Size::Static(n) if idx < n))
                    })
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::ValidIndex(target_dim));
                }
                self.model.var(*vid).is_some_and(|var| {
                    self.var_support_trusted(var)
                        && (var.ty.dtype == Dtype::Index(target_dim)
                            || var.ty.support == Support::Finite(target_dim))
                })
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::ValidIndex(target_dim))
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map {
                op: numenomics_model::MapOp::Expand(_),
                args,
            } => args.len() == 1 && self.eval_pred(args[0], ExprPredicate::ValidIndex(target_dim)),
            ExprKind::Map {
                op: numenomics_model::MapOp::Select,
                args,
            } => {
                args.len() == 3
                    && self.eval_pred(args[0], ExprPredicate::Total)
                    && self.eval_pred(args[1], ExprPredicate::ValidIndex(target_dim))
                    && self.eval_pred(args[2], ExprPredicate::ValidIndex(target_dim))
            }
            _ => false,
        }
    }

    fn eval_positive(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{MapOp, ReduceOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } if atom_literal_f64(atom).is_some() => {
                atom_literal_f64(atom).is_some_and(|v| v > 0.0)
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::Positive);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Lower(lo) => expr_const_f64(self.model, *lo).is_some_and(|v| v >= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if a >= 0.0 && b > a
                    ),
                    Support::Simplex(_) => true,
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Positive)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                    }
                    MapOp::Sqrt | MapOp::Inv | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::Positive)
                    }
                    MapOp::Neg => self.eval_pred(args[0], ExprPredicate::Negative),
                    MapOp::Add => {
                        (self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative))
                            || (self.eval_pred(args[0], ExprPredicate::NonNegative)
                                && self.eval_pred(args[1], ExprPredicate::Positive))
                    }
                    MapOp::Mul | MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::Positive)
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1])
                            && exp_int != 0
                            && exp_int % 2 == 0
                        {
                            self.eval_pred(args[0], ExprPredicate::NonZero)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Positive)
                            && self.eval_pred(args[2], ExprPredicate::Positive)
                    }
                    _ => false,
                }
            }
            ExprKind::Reduce { op, arg, dims } => {
                matches!(
                    op,
                    ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min | ReduceOp::Mean
                ) && dims_nonempty_static(self.model, dims, self.data)
                    && self.eval_pred(*arg, ExprPredicate::Positive)
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval_nonnegative(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{Literal, MapOp, ReduceOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => *v >= 0.0 && v.is_finite(),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => *v >= 0,
            ExprKind::Atom {
                atom: Atom::PlateIndex(_),
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::NonNegative);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                if matches!(var.ty.dtype, Dtype::Index(_)) {
                    return true;
                }
                match &var.ty.support {
                    Support::Lower(lo) => expr_const_f64(self.model, *lo).is_some_and(|v| v >= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if a >= 0.0 && b > a
                    ),
                    Support::Simplex(_) | Support::Finite(_) => true,
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::NonNegative)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Exp
                    | MapOp::Softplus
                    | MapOp::Log1pExp
                    | MapOp::Sigmoid
                    | MapOp::Abs
                    | MapOp::Square
                    | MapOp::Relu
                    | MapOp::NormalCdf
                    | MapOp::PhiApprox
                    | MapOp::CauchitInv
                    | MapOp::CloglogInv
                    | MapOp::Erfcx
                    | MapOp::LogBesselI0 => self.eval_pred(args[0], ExprPredicate::Total),
                    MapOp::Sqrt | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::NonNegative)
                    }
                    MapOp::Inv => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Add | MapOp::Mul => {
                        self.eval_pred(args[0], ExprPredicate::NonNegative)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative)
                    }
                    MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::NonNegative)
                            && self.eval_pred(args[1], ExprPredicate::Positive)
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1]) {
                            if exp_int >= 0 && exp_int % 2 == 0 {
                                self.eval_pred(args[0], ExprPredicate::Total)
                            } else if exp_int >= 0 {
                                self.eval_pred(args[0], ExprPredicate::NonNegative)
                            } else if exp_int % 2 == 0 {
                                self.eval_pred(args[0], ExprPredicate::NonZero)
                            } else {
                                self.eval_pred(args[0], ExprPredicate::Positive)
                            }
                        } else if expr_const_f64(self.model, args[1]) == Some(0.5) {
                            self.eval_pred(args[0], ExprPredicate::NonNegative)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative)
                            && self.eval_pred(args[2], ExprPredicate::NonNegative)
                    }
                    _ => false,
                }
            }
            ExprKind::Reduce { op, arg, dims } => {
                matches!(
                    op,
                    ReduceOp::Sum | ReduceOp::Prod | ReduceOp::Max | ReduceOp::Min | ReduceOp::Mean
                ) && dims_nonempty_static(self.model, dims, self.data)
                    && self.eval_pred(*arg, ExprPredicate::NonNegative)
            }
            _ => false,
        }
    }

    fn eval_negative(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::{Literal, MapOp};

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => *v < 0.0 && v.is_finite(),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => *v < 0,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::Negative);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Upper(hi) => expr_const_f64(self.model, *hi).is_some_and(|v| v <= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if b <= 0.0 && b > a
                    ),
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Negative)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Neg => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Inv | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::Negative)
                    }
                    MapOp::Add => {
                        self.eval_pred(args[0], ExprPredicate::Negative)
                            && self.eval_pred(args[1], ExprPredicate::Negative)
                    }
                    MapOp::Mul | MapOp::Div => {
                        (self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::Negative))
                            || (self.eval_pred(args[0], ExprPredicate::Negative)
                                && self.eval_pred(args[1], ExprPredicate::Positive))
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::Negative)
                            && self.eval_pred(args[2], ExprPredicate::Negative)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn eval_nonzero(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::MapOp;

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom { atom, .. } if atom_literal_f64(atom).is_some() => {
                atom_literal_f64(atom).is_some_and(|v| v != 0.0)
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::NonZero);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Lower(lo) => expr_const_f64(self.model, *lo).is_some_and(|v| v >= 0.0),
                    Support::Upper(hi) => expr_const_f64(self.model, *hi).is_some_and(|v| v <= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if b > a && (a >= 0.0 || b <= 0.0)
                    ),
                    Support::Simplex(_) => true,
                    _ => false,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::NonZero)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => {
                if args.len() != op.arity() {
                    return false;
                }
                match op {
                    MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                    }
                    MapOp::Neg | MapOp::Abs | MapOp::Square | MapOp::Inv | MapOp::Expand(_) => {
                        self.eval_pred(args[0], ExprPredicate::NonZero)
                    }
                    MapOp::Sqrt => self.eval_pred(args[0], ExprPredicate::Positive),
                    MapOp::Mul | MapOp::Div => {
                        self.eval_pred(args[0], ExprPredicate::NonZero)
                            && self.eval_pred(args[1], ExprPredicate::NonZero)
                    }
                    MapOp::Add => {
                        (self.eval_pred(args[0], ExprPredicate::Positive)
                            && self.eval_pred(args[1], ExprPredicate::NonNegative))
                            || (self.eval_pred(args[0], ExprPredicate::NonNegative)
                                && self.eval_pred(args[1], ExprPredicate::Positive))
                            || (self.eval_pred(args[0], ExprPredicate::Negative)
                                && self.eval_pred(args[1], ExprPredicate::Negative))
                    }
                    MapOp::Pow => {
                        if let Some(exp_int) = expr_const_exact_i64(self.model, args[1]) {
                            if exp_int == 0 {
                                self.eval_pred(args[0], ExprPredicate::Total)
                            } else {
                                self.eval_pred(args[0], ExprPredicate::NonZero)
                            }
                        } else if expr_const_f64(self.model, args[1]) == Some(0.5) {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                        } else {
                            self.eval_pred(args[0], ExprPredicate::Positive)
                                && self.eval_pred(args[1], ExprPredicate::Total)
                        }
                    }
                    MapOp::Select => {
                        self.eval_pred(args[0], ExprPredicate::Total)
                            && self.eval_pred(args[1], ExprPredicate::NonZero)
                            && self.eval_pred(args[2], ExprPredicate::NonZero)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn eval_gt_neg_one(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        use numenomics_model::Literal;

        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Real(v))
                    | Atom::Fill {
                        value: Literal::Real(v),
                    },
                ..
            } => *v > -1.0 && v.is_finite(),
            ExprKind::Atom {
                atom:
                    Atom::Const(Literal::Int(v))
                    | Atom::Fill {
                        value: Literal::Int(v),
                    },
                ..
            } => *v > -1,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::GtNegOne);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                match &var.ty.support {
                    Support::Lower(lo) => {
                        expr_const_f64(self.model, *lo).is_some_and(|v| v >= -1.0)
                    }
                    Support::Interval(lo, hi) => matches!(
                        (
                            expr_const_f64(self.model, *lo),
                            expr_const_f64(self.model, *hi)
                        ),
                        (Some(a), Some(b)) if a >= -1.0 && b > a
                    ),
                    _ => self.eval_pred(expr_id, ExprPredicate::NonNegative),
                }
            }
            _ => self.eval_pred(expr_id, ExprPredicate::NonNegative),
        }
    }

    /// Provably strictly inside the open unit interval `(0, 1)` in `f64`.
    ///
    /// Intentionally excludes `MapOp::Sigmoid`, which rounds to `1.0` in `f64` for `|x| > 37`
    /// and triggers `OutsideSupport` in `Logit`, `LogMix`, and `Bernoulli` lowering.
    fn eval_unit(&mut self, expr_id: numenomics_model::ExprId) -> bool {
        let Some(node) = self.model.exprs.get(expr_id) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom:
                    Atom::Const(numenomics_model::Literal::Real(v))
                    | Atom::Fill {
                        value: numenomics_model::Literal::Real(v),
                    },
                ..
            } => *v > 0.0 && *v < 1.0,
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_pred(init_e, ExprPredicate::Unit);
                }
                let Some(var) = self.model.var(*vid) else {
                    return false;
                };
                if !self.var_support_trusted(var) {
                    return false;
                }
                matches!(
                    &var.ty.support,
                    Support::Interval(lo, hi)
                        if matches!(
                            (expr_const_f64(self.model, *lo), expr_const_f64(self.model, *hi)),
                            (Some(a), Some(b)) if a >= 0.0 && b <= 1.0 && b > a
                        )
                )
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                self.eval_pred(*source, ExprPredicate::Unit)
                    && self.eval_pred(*index, ExprPredicate::ValidIndex(*dim))
            }
            ExprKind::Map { op, args } => match op {
                numenomics_model::MapOp::Expand(_) => {
                    args.len() == 1 && self.eval_pred(args[0], ExprPredicate::Unit)
                }
                numenomics_model::MapOp::Select => {
                    args.len() == 3
                        && self.eval_pred(args[0], ExprPredicate::Total)
                        && self.eval_pred(args[1], ExprPredicate::Unit)
                        && self.eval_pred(args[2], ExprPredicate::Unit)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn eval_simplex_dim_uncached(
        &mut self,
        expr_id: numenomics_model::ExprId,
    ) -> Option<numenomics_model::DimId> {
        let node = self.model.exprs.get(expr_id)?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if let Some(&init_e) = self.det_init.get(vid) {
                    return self.eval_simplex_dim(init_e);
                }
                let var = self.model.var(*vid)?;
                if !self.var_support_trusted(var) {
                    return None;
                }
                match var.ty.support {
                    Support::Simplex(d) => Some(d),
                    _ => None,
                }
            }
            ExprKind::Gather {
                source, dim, index, ..
            } => {
                if !self.eval_pred(*index, ExprPredicate::ValidIndex(*dim)) {
                    return None;
                }
                let s_dim = self.eval_simplex_dim(*source)?;
                (s_dim != *dim).then_some(s_dim)
            }
            ExprKind::Map {
                op: numenomics_model::MapOp::Expand(d),
                args,
            } if args.len() == 1 => {
                let s_dim = self.eval_simplex_dim(args[0])?;
                (s_dim != *d).then_some(s_dim)
            }
            ExprKind::Map {
                op: numenomics_model::MapOp::Select,
                args,
            } if args.len() == 3 => {
                if !self.eval_pred(args[0], ExprPredicate::Total) {
                    return None;
                }
                let d1 = self.eval_simplex_dim(args[1])?;
                let d2 = self.eval_simplex_dim(args[2])?;
                (d1 == d2).then_some(d1)
            }
            _ => None,
        }
    }
}

fn prior_args_provably_in_domain(
    ctx: &mut ProvenanceCtx<'_>,
    family: DistFamily,
    args: &[numenomics_model::ExprId],
) -> bool {
    if !args
        .iter()
        .all(|&arg| ctx.eval_pred(arg, ExprPredicate::Total))
    {
        return false;
    }
    match family {
        DistFamily::Normal | DistFamily::Cauchy | DistFamily::LogNormal => {
            args.len() == 2 && ctx.eval_pred(args[1], ExprPredicate::Positive)
        }
        DistFamily::HalfNormal
        | DistFamily::HalfCauchy
        | DistFamily::Exponential
        | DistFamily::Poisson
        | DistFamily::Dirichlet
        | DistFamily::LkjCorrChol => {
            args.len() == 1 && ctx.eval_pred(args[0], ExprPredicate::Positive)
        }
        DistFamily::StudentT => {
            args.len() == 3
                && ctx.eval_pred(args[0], ExprPredicate::Positive)
                && ctx.eval_pred(args[2], ExprPredicate::Positive)
        }
        DistFamily::HalfStudentT
        | DistFamily::Beta
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::Weibull => {
            args.len() == 2
                && ctx.eval_pred(args[0], ExprPredicate::Positive)
                && ctx.eval_pred(args[1], ExprPredicate::Positive)
        }
        DistFamily::Bernoulli => args.len() == 1 && ctx.eval_pred(args[0], ExprPredicate::Unit),
        DistFamily::BernoulliLogit | DistFamily::PoissonLog | DistFamily::CategoricalLogit => {
            args.len() == 1
        }
        DistFamily::Categorical => args.len() == 1 && ctx.eval_simplex_dim(args[0]).is_some(),
        _ => false,
    }
}

fn atom_literal_f64(atom: &Atom) -> Option<f64> {
    match *atom {
        Atom::Const(numenomics_model::Literal::Real(v))
        | Atom::Fill {
            value: numenomics_model::Literal::Real(v),
        } => v.is_finite().then_some(v),
        Atom::Const(numenomics_model::Literal::Int(v))
        | Atom::Fill {
            value: numenomics_model::Literal::Int(v),
        } =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(v as f64)
        }
        _ => None,
    }
}

fn expr_const_f64(model: &Model, expr_id: numenomics_model::ExprId) -> Option<f64> {
    match model.exprs.get(expr_id).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(v)),
            ..
        } => v.is_finite().then_some(*v),
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Int(v)),
            ..
        } =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(*v as f64)
        }
        _ => None,
    }
}

fn expr_const_exact_i64(model: &Model, expr_id: numenomics_model::ExprId) -> Option<i64> {
    match model.exprs.get(expr_id).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Int(v)),
            ..
        } => (v.unsigned_abs() <= (i64::MAX / 2) as u64).then_some(*v),
        ExprKind::Atom {
            atom: Atom::Const(numenomics_model::Literal::Real(v)),
            ..
        } => {
            #[allow(clippy::cast_precision_loss)]
            let max_int_exp = (i64::MAX / 2) as f64;
            if v.is_finite() && v.fract() == 0.0 && v.abs() <= max_int_exp {
                #[allow(clippy::cast_possible_truncation)]
                Some(*v as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn prior_matches_declared_support(
    ctx: &mut ProvenanceCtx<'_>,
    family: DistFamily,
    support: &Support,
    args: &[numenomics_model::ExprId],
) -> bool {
    let model = ctx.model;
    match family {
        DistFamily::Normal
        | DistFamily::Cauchy
        | DistFamily::StudentT
        | DistFamily::MvNormal
        | DistFamily::MvNormalChol => matches!(support, Support::Real),
        DistFamily::HalfNormal
        | DistFamily::HalfCauchy
        | DistFamily::HalfStudentT
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::InvGamma
        | DistFamily::LogNormal
        | DistFamily::Weibull => {
            matches!(support, Support::Lower(lo) if expr_const_f64(model, *lo) == Some(0.0))
        }
        DistFamily::Beta => matches!(
            support,
            Support::Interval(lo, hi)
                if expr_const_f64(model, *lo) == Some(0.0)
                    && expr_const_f64(model, *hi) == Some(1.0)
        ),
        DistFamily::Dirichlet => matches!(support, Support::Simplex(_)),
        DistFamily::LkjCorrChol => matches!(support, Support::CholCorr(_)),
        DistFamily::Bernoulli | DistFamily::BernoulliLogit => matches!(
            support,
            Support::Finite(d)
                if model
                    .dim(*d)
                    .is_some_and(|dim| dim.size == Size::Static(2))
        ),
        DistFamily::Categorical => matches!(
            support,
            Support::Finite(fin_dim)
                if model
                    .dim(*fin_dim)
                    .is_some_and(|dim| !matches!(dim.size, Size::Static(0)))
                    && args.len() == 1
                    && ctx.eval_simplex_dim(args[0]) == Some(*fin_dim)
                    && numenomics_model::infer_expr_dims(
                        &model.exprs,
                        args[0],
                        &|vid| model.var(vid).map(|v| v.ty.dims.clone()),
                    )
                    .ok()
                    .as_deref()
                        == Some(&[*fin_dim])
        ),
        DistFamily::CategoricalLogit => matches!(
            support,
            Support::Finite(fin_dim)
                if model
                    .dim(*fin_dim)
                    .is_some_and(|dim| !matches!(dim.size, Size::Static(0)))
                    && args.len() == 1
                    && numenomics_model::infer_expr_dims(
                        &model.exprs,
                        args[0],
                        &|vid| model.var(vid).map(|v| v.ty.dims.clone()),
                    )
                    .ok()
                    .as_deref()
                        == Some(&[*fin_dim])
        ),
        _ => false,
    }
}

fn extract_full_coverage_prior_target(
    model: &Model,
    plates: &[numenomics_model::DimId],
    family: DistFamily,
    expr_id: numenomics_model::ExprId,
) -> Option<VarId> {
    // 1. Unwind nested `Gather` nodes to the base `Atom::Ref(vid)`, requiring every gather
    //    index to be `Atom::PlateIndex(dim)` matching the gathered dimension.
    let mut gathers_outer_to_inner: Vec<(numenomics_model::DimId, usize)> = Vec::new();
    let mut cur = expr_id;
    let vid = loop {
        let node = model.exprs.get(cur)?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => break *vid,
            ExprKind::Gather {
                source,
                dim,
                axis,
                index,
            } => {
                let idx_node = model.exprs.get(*index)?;
                let ExprKind::Atom {
                    atom: Atom::PlateIndex(idx_dim),
                    ..
                } = idx_node.kind
                else {
                    return None;
                };
                if idx_dim != *dim {
                    return None;
                }
                gathers_outer_to_inner.push((*dim, *axis));
                cur = *source;
            }
            _ => return None,
        }
    };

    // 2. Require `factor.plates` and the gather `PlateIndex` dimensions to each be distinct
    //    and match one-to-one (rejecting unindexed plated repeats like `plate n in N { t ~ ... }`,
    //    repeated-index gathers like `plate k in K { t[k, k] ~ ... }`, and extra enclosing plates
    //    like `plate n in N { t: real[K] ~ ... }`).
    let mut plate_set = BTreeSet::new();
    for &p in plates {
        if !plate_set.insert(p) {
            return None;
        }
    }
    let mut gather_set = BTreeSet::new();
    for &(dim, _) in &gathers_outer_to_inner {
        if !gather_set.insert(dim) {
            return None;
        }
    }
    if gather_set != plate_set {
        return None;
    }

    // 3. Removing the gathered axes from `var.ty.dims` in inner-to-outer order must leave
    //    exactly the distribution's event dimensions.
    let var = model.var(vid)?;
    let mut remaining_dims = var.ty.dims.clone();
    for &(dim, axis) in gathers_outer_to_inner.iter().rev() {
        let pos = remaining_dims
            .iter()
            .enumerate()
            .filter(|&(_, &d)| d == dim)
            .nth(axis)
            .map(|(i, _)| i)?;
        remaining_dims.remove(pos);
    }
    if remaining_dims.len() != family.event_rank() {
        return None;
    }
    match (&var.ty.support, family) {
        (Support::Simplex(d), DistFamily::Dirichlet) if remaining_dims != [*d] => return None,
        (Support::CholCorr(d), DistFamily::LkjCorrChol) if remaining_dims != [*d, *d] => {
            return None;
        }
        _ => {}
    }
    Some(vid)
}

/// Loads [`BoundData`] for `model` from a JSON file, supporting nested N-D row-major arrays
/// (e.g. `blr` design matrix `X`, `lotka_volterra` `y[N][2]`, `frontier` covariance matrices)
/// and explicit 1-based index rebasing.
///
/// # Errors
/// Returns an error string on I/O, JSON parse, missing data, or shape mismatch failures.
pub fn load_bound_data_from_file(
    path: &Path,
    model: &Model,
    rebase_1based: &[String],
) -> Result<BoundData, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read data file {}: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("failed to parse JSON data {}: {e}", path.display()))?;
    load_bound_data_from_value(&val, model, rebase_1based)
}

/// Loads [`BoundData`] for `model` from a parsed `serde_json::Value`.
///
/// # Errors
/// Returns an error string if the root is not a JSON object, a required dynamic dimension or
/// data array is missing, or any nested array is ragged / disagrees with the declared shape.
#[allow(clippy::too_many_lines)]
pub fn load_bound_data_from_value(
    raw: &Value,
    model: &Model,
    rebase_1based: &[String],
) -> Result<BoundData, String> {
    let Some(obj) = raw.as_object() else {
        return Err("JSON data root must be an object".to_owned());
    };
    let rebase_set: BTreeSet<&str> = rebase_1based.iter().map(String::as_str).collect();
    let mut data = BoundData::new();

    // 1. Bind explicitly provided dynamic dimensions from integer fields in JSON.
    for d in &model.dims {
        if let Size::Dynamic(name) = &d.size
            && let Some(v) = obj.get(name)
        {
            let n = json_to_usize(v, name)?;
            data.dim_sizes.insert(name.clone(), n);
        }
    }

    // 2. Infer any still-missing dynamic dimensions from declared `Data` JSON array shapes.
    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let Some(val) = obj.get(&var.name) else {
            continue;
        };
        if var.ty.dims.is_empty() {
            continue;
        }
        let shape = infer_json_shape(val, &var.name)?;
        if shape.len() == var.ty.dims.len() {
            for (&did, &dim_len) in var.ty.dims.iter().zip(&shape) {
                if let Some(dim_decl) = model.dim(did)
                    && let Size::Dynamic(dname) = &dim_decl.size
                {
                    if let Some(&existing) = data.dim_sizes.get(dname) {
                        if existing != dim_len {
                            return Err(format!(
                                "dimension `{dname}` conflict: JSON declared {existing}, but data `{}` axis has length {dim_len}",
                                var.name
                            ));
                        }
                    } else {
                        data.dim_sizes.insert(dname.clone(), dim_len);
                    }
                }
            }
        }
    }

    // 3. Validate and flatten all `Data` variables into `BoundData::reals` / `BoundData::ints`.
    for var in &model.vars {
        if var.kind != VarKind::Data {
            continue;
        }
        let Some(val) = obj.get(&var.name) else {
            return Err(format!(
                "missing required data variable `{}` in JSON",
                var.name
            ));
        };
        let mut expected_shape = Vec::with_capacity(var.ty.dims.len());
        for &did in &var.ty.dims {
            let dim_decl = model
                .dim(did)
                .ok_or_else(|| format!("unknown dim {did:?} on data `{}`", var.name))?;
            let len = match &dim_decl.size {
                Size::Static(n) => *n,
                Size::Dynamic(dname) => *data.dim_sizes.get(dname).ok_or_else(|| {
                    format!("missing dynamic dimension `{dname}` for `{}`", var.name)
                })?,
            };
            expected_shape.push(len);
        }
        let actual_shape = infer_json_shape(val, &var.name)?;
        if actual_shape != expected_shape {
            return Err(format!(
                "data `{}` shape mismatch: expected {:?}, got {:?}",
                var.name, expected_shape, actual_shape
            ));
        }

        let is_bool = matches!(var.ty.dtype, Dtype::Bool);
        let is_int = matches!(var.ty.dtype, Dtype::Int | Dtype::Index(_))
            || matches!(var.ty.support, Support::Finite(_));
        if is_bool {
            let mut flat = Vec::new();
            flatten_json_bools(val, &var.name, &mut flat)?;
            data.ints.insert(var.name.clone(), flat);
        } else if is_int {
            let mut flat = Vec::new();
            flatten_json_ints(val, &var.name, &mut flat)?;
            if rebase_set.contains(var.name.as_str()) {
                for (idx, elem) in flat.iter_mut().enumerate() {
                    if *elem < 1 {
                        return Err(format!(
                            "1-based index rebase on `{}`[{idx}] saw value {} < 1",
                            var.name, *elem
                        ));
                    }
                    *elem -= 1;
                }
            }
            data.ints.insert(var.name.clone(), flat);
        } else {
            let mut flat = Vec::new();
            flatten_json_reals(val, &var.name, &mut flat)?;
            data.reals.insert(var.name.clone(), flat);
        }
    }

    Ok(data)
}

fn json_to_usize(v: &Value, name: &str) -> Result<usize, String> {
    if let Some(u) = v.as_u64() {
        usize::try_from(u).map_err(|_| format!("dimension `{name}` = {u} overflows usize"))
    } else if let Some(i) = v.as_i64() {
        usize::try_from(i).map_err(|_| format!("dimension `{name}` must be non-negative, got {i}"))
    } else {
        Err(format!("dimension `{name}` must be a non-negative integer"))
    }
}

fn infer_json_shape(val: &Value, name: &str) -> Result<Vec<usize>, String> {
    match val {
        Value::Number(_) | Value::Bool(_) => Ok(Vec::new()),
        Value::Array(items) => {
            if items.is_empty() {
                return Ok(vec![0]);
            }
            let first = infer_json_shape(&items[0], name)?;
            for (idx, item) in items.iter().enumerate().skip(1) {
                let s = infer_json_shape(item, name)?;
                if s != first {
                    return Err(format!(
                        "ragged JSON array for `{name}`: element 0 has shape {first:?}, element {idx} has shape {s:?}"
                    ));
                }
            }
            let mut out = Vec::with_capacity(1 + first.len());
            out.push(items.len());
            out.extend(first);
            Ok(out)
        }
        other => Err(format!(
            "unsupported JSON value kind for data `{name}`: {other}"
        )),
    }
}

fn flatten_json_reals(val: &Value, name: &str, out: &mut Vec<f64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("non-representable number in `{name}`"))?;
            if !f.is_finite() {
                return Err(format!("non-finite number in `{name}`"));
            }
            out.push(f);
            Ok(())
        }
        Value::Bool(b) => {
            out.push(if *b { 1.0 } else { 0.0 });
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_reals(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!("expected number/array for `{name}`, got {other}")),
    }
}

fn flatten_json_ints(val: &Value, name: &str, out: &mut Vec<i64>) -> Result<(), String> {
    match val {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push(i);
                Ok(())
            } else if let Some(u) = n.as_u64() {
                let i =
                    i64::try_from(u).map_err(|_| format!("integer overflow in `{name}`: {u}"))?;
                out.push(i);
                Ok(())
            } else if let Some(f) = n.as_f64() {
                #[allow(clippy::cast_possible_truncation)]
                let rounded = f.round() as i64;
                #[allow(clippy::cast_precision_loss)]
                if f.is_finite() && (f - rounded as f64).abs() == 0.0 {
                    out.push(rounded);
                    Ok(())
                } else {
                    Err(format!("expected integer in `{name}`, got float {f}"))
                }
            } else {
                Err(format!("invalid integer in `{name}`"))
            }
        }
        Value::Bool(b) => {
            out.push(i64::from(*b));
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_ints(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!("expected integer/array for `{name}`, got {other}")),
    }
}

fn flatten_json_bools(val: &Value, name: &str, out: &mut Vec<i64>) -> Result<(), String> {
    match val {
        Value::Bool(b) => {
            out.push(i64::from(*b));
            Ok(())
        }
        Value::Number(n) => {
            let parsed = n
                .as_i64()
                .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()));
            match parsed {
                Some(0) => {
                    out.push(0);
                    Ok(())
                }
                Some(1) => {
                    out.push(1);
                    Ok(())
                }
                _ => Err(format!(
                    "expected boolean or 0/1 integer in `{name}`, got {n}"
                )),
            }
        }
        Value::Array(items) => {
            for item in items {
                flatten_json_bools(item, name, out)?;
            }
            Ok(())
        }
        other => Err(format!(
            "expected boolean, 0/1 integer, or array for `{name}`, got {other}"
        )),
    }
}

/// Output slot specification mapping reconstructed `Draw` entries into Stan-ordered columns.
#[derive(Clone, Debug)]
struct OutputSlot {
    /// Variable or emit name in `Draw::values`.
    var_name: String,
    /// Shape of the variable/emit in row-major `.num` order.
    shape: Vec<usize>,
    /// Linear element index into `Draw::values[var_name]` (column-major for 2D Stan matrices).
    row_major_index: usize,
    /// Stan-style 1-based column name (e.g. `mu`, `theta.1`, `A.2.1`).
    stan_name: String,
}

/// Mapping from reduced `q` + reconstructed `Draw` into original continuous unconstrained vector.
#[derive(Clone, Debug)]
struct UnconstrainedSlot {
    var_name: String,
    /// If the parameter survived into `post_constrained`, copy directly from `q[u_off..u_off+u_len]`.
    surviving_q_range: Option<(usize, usize)>,
    /// Otherwise (Pass 4 eliminated or Pass 5 non-centered — both `Support::Real`), copy from `Draw`.
    expected_len: usize,
}

/// Output of [`NativeCascadeSession::optimize`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeOptimizeResult {
    /// Stan-style constrained parameter and emit names.
    pub param_names: Vec<String>,
    /// Constrained mode values in `param_names` order (including Pass 3/4/5 reconstructions and emits).
    pub mode_constrained: Vec<f64>,
    /// Unconstrained mode values in original continuous parameter order.
    pub mode_unconstrained: Vec<f64>,
    /// Target log-density at the mode.
    pub log_density: f64,
    /// Euclidean gradient norm at the mode.
    pub grad_norm: f64,
    /// Whether L-BFGS converged within `grad_tol`.
    pub converged: bool,
    /// Whether the Pass 6 support bijector Jacobian was included (`true` = MAP, `false` = penalized MLE).
    pub jacobian: bool,
    /// Optimizer iterations taken.
    pub iterations: usize,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Wall-clock milliseconds.
    pub wall_ms: u64,
}

/// Output of [`NativeCascadeSession::laplace`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeLaplaceResult {
    /// Stan-style constrained parameter and emit names.
    pub param_names: Vec<String>,
    /// Constrained mode values in `param_names` order.
    pub mode_constrained: Vec<f64>,
    /// Constrained Laplace draws `[n_draws][constrained_dim]` (including Pass 3/4/5 reconstructions and emits).
    pub draws_constrained: Vec<Vec<f64>>,
    /// Unconstrained Laplace draws `[n_draws][unc_dim]`.
    pub draws_unconstrained: Vec<Vec<f64>>,
    /// Target log-density at the MAP mode.
    pub log_density_mode: f64,
    /// Euclidean gradient norm at the MAP mode.
    pub grad_norm: f64,
    /// Whether MAP optimization converged.
    pub converged: bool,
    /// Log-determinant `ln det(Σ)` of the Gaussian covariance.
    pub log_det_cov: f64,
    /// Laplace marginal log-evidence estimate.
    pub laplace_log_z: f64,
    /// Hessian source (`"exact_hvp"`, `"central_fd"`, or `"exact_0d"`).
    pub hessian_source: String,
    /// Whether spectral regularization was required on `-H(q*)`.
    pub hessian_regularized: bool,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Wall-clock milliseconds.
    pub wall_ms: u64,
}

/// Output of [`NativeCascadeSession::pathfinder`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativePathfinderResult {
    /// Stan-style constrained parameter and emit names.
    pub param_names: Vec<String>,
    /// Constrained PSIS-resampled draws `[n_draws][constrained_dim]` (including Pass 3/4/5 reconstructions and emits).
    pub draws_constrained: Vec<Vec<f64>>,
    /// Unconstrained PSIS-resampled draws `[n_draws][unc_dim]`.
    pub draws_unconstrained: Vec<Vec<f64>>,
    /// PSIS Pareto `k_hat` diagnostic.
    pub pareto_k: f64,
    /// Best single-path ELBO.
    pub elbo: f64,
    /// Number of Pathfinder paths that succeeded.
    pub n_paths_succeeded: usize,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Wall-clock milliseconds.
    pub wall_ms: u64,
}

/// Ready-to-run self-hosted native Cascade session for one `.num` or imported `.stan` model.
#[derive(Debug)]
pub struct NativeCascadeSession {
    regime: CascadeRegime,
    posterior: Arc<ReducedPosterior>,
    model_graph: Option<ModelGraph>,
    provenance: NormalizationProvenance,
    compile_s: f64,
    certificates_verified: usize,
    passes_fired: Vec<String>,
    output_slots: Vec<OutputSlot>,
    param_names: Vec<String>,
    unc_slots: Vec<UnconstrainedSlot>,
    unc_dim: usize,
    flat_plan: Option<FlatReconstructPlan>,
    import_warnings: Vec<String>,
}

impl NativeCascadeSession {
    /// Opens a native `.num` file in either [`CascadeRegime::FullNative`] or [`CascadeRegime::BlackBox`].
    ///
    /// # Errors
    /// Returns an error string on file read, parse, pass compilation, certificate verification,
    /// or data binding failure.
    pub fn open_num_file(
        num_path: &Path,
        data_path: Option<&Path>,
        regime: CascadeRegime,
        model_name: Option<&str>,
    ) -> Result<Self, String> {
        Self::open_num_file_with_rebase(num_path, data_path, regime, model_name, &[])
    }

    /// Opens a native `.num` file with optional 1-based index rebasing for Stan JSON data.
    ///
    /// # Errors
    /// Returns an error string on file read, parse, pass compilation, certificate verification,
    /// or data binding failure.
    pub fn open_num_file_with_rebase(
        num_path: &Path,
        data_path: Option<&Path>,
        regime: CascadeRegime,
        model_name: Option<&str>,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        let source = fs::read_to_string(num_path)
            .map_err(|e| format!("failed to read .num file {}: {e}", num_path.display()))?;
        let data_val = match data_path {
            Some(p) => {
                let text = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read data file {}: {e}", p.display()))?;
                serde_json::from_str(&text)
                    .map_err(|e| format!("failed to parse JSON data {}: {e}", p.display()))?
            }
            None => Value::Object(Map::new()),
        };
        Self::open_num_source_with_rebase(&source, model_name, &data_val, regime, rebase_1based)
    }

    /// Opens a native `.num` source string with parsed JSON data.
    ///
    /// # Errors
    /// Returns an error string on parse, pass compilation, certificate verification, or bind failure.
    pub fn open_num_source(
        source: &str,
        model_name: Option<&str>,
        data_json: &Value,
        regime: CascadeRegime,
    ) -> Result<Self, String> {
        Self::open_num_source_with_rebase(source, model_name, data_json, regime, &[])
    }

    /// Opens a native `.num` source string with parsed JSON data and explicit 1-based index rebasing.
    ///
    /// # Errors
    /// Returns an error string on parse, pass compilation, certificate verification, or bind failure.
    pub fn open_num_source_with_rebase(
        source: &str,
        model_name: Option<&str>,
        data_json: &Value,
        regime: CascadeRegime,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        if regime == CascadeRegime::Ported {
            return Err(
                "open_num_source requires FullNative or BlackBox regime (use open_stan_import_* for Ported)"
                    .to_owned(),
            );
        }
        let t0 = Instant::now();
        let registry = ModuleRegistry::new();
        let model = compile_source(source, &registry, model_name)
            .map_err(|e| format!("compile .num source: {e}"))?;
        let data = load_bound_data_from_value(data_json, &model, rebase_1based)?;
        let plan = match regime {
            CascadeRegime::FullNative => compile_plan(
                &model,
                CompileOptions {
                    optimize: 6,
                    certified: true,
                    ..CompileOptions::default()
                },
            )
            .map_err(|e| format!("compile_plan failed: {e}"))?,
            CascadeRegime::BlackBox => {
                compile_black_box(&model).map_err(|e| format!("compile_black_box failed: {e}"))?
            }
            CascadeRegime::Ported => unreachable!(),
        };
        Self::from_plan(regime, plan, &data, false, Vec::new(), t0)
    }

    /// Imports a `.stan` file via zero-`stanc` `numenomics-stan-import` (`CascadeRegime::Ported`).
    ///
    /// # Errors
    /// Returns an error string on file read, Stan import, compilation, certificate verification,
    /// or data binding failure.
    pub fn open_stan_import_file(
        stan_path: &Path,
        data_path: Option<&Path>,
        model_name: Option<&str>,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        let stan_source = fs::read_to_string(stan_path)
            .map_err(|e| format!("failed to read .stan file {}: {e}", stan_path.display()))?;
        let raw_name = model_name.map_or_else(
            || {
                stan_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imported_stan")
                    .to_owned()
            },
            str::to_owned,
        );
        let derived_name = sanitize_model_name(&raw_name);
        let data_val = match data_path {
            Some(p) => {
                let text = fs::read_to_string(p)
                    .map_err(|e| format!("failed to read data file {}: {e}", p.display()))?;
                serde_json::from_str(&text)
                    .map_err(|e| format!("failed to parse JSON data {}: {e}", p.display()))?
            }
            None => Value::Object(Map::new()),
        };
        Self::open_stan_import_source(&stan_source, &derived_name, &data_val, rebase_1based)
    }

    /// Imports a `.stan` source string via zero-`stanc` `numenomics-stan-import` (`CascadeRegime::Ported`).
    ///
    /// # Errors
    /// Returns an error string on Stan import, compilation, certificate verification, or bind failure.
    pub fn open_stan_import_source(
        stan_source: &str,
        model_name: &str,
        data_json: &Value,
        rebase_1based: &[String],
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let imported = import_stan(stan_source, model_name, None)
            .map_err(|e| format!("stan-import failed: {e}"))?;
        let mut merged_rebase: Vec<String> = imported
            .model
            .vars
            .iter()
            .filter(|v| {
                v.kind == VarKind::Data && matches!(v.ty.dtype, numenomics_model::Dtype::Index(_))
            })
            .map(|v| v.name.clone())
            .collect();
        for name in rebase_1based {
            if !merged_rebase.contains(name) {
                merged_rebase.push(name.clone());
            }
        }
        let data = load_bound_data_from_value(data_json, &imported.model, &merged_rebase)?;
        let plan = compile_plan(
            &imported.model,
            CompileOptions {
                optimize: 6,
                certified: true,
                ..CompileOptions::default()
            },
        )
        .map_err(|e| format!("compile_plan on imported stan failed: {e}"))?;
        Self::from_plan(
            CascadeRegime::Ported,
            plan,
            &data,
            true,
            imported.warnings,
            t0,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn from_plan(
        regime: CascadeRegime,
        plan: CompiledPlan,
        data: &BoundData,
        is_stan_import: bool,
        import_warnings: Vec<String>,
        t0: Instant,
    ) -> Result<Self, String> {
        // Independently replay every emitted rewrite certificate through `numenomics-cert`.
        let certificates_verified = verify_all_plan_certificates(&plan)?;
        let provenance =
            audit_normalization_provenance_with_data(&plan.model, data, is_stan_import);

        let passes_fired: Vec<String> = plan
            .decisions
            .iter()
            .filter(|d| d.status == DecisionStatus::Fired)
            .map(|d| format!("pass{}:{}", d.pass, d.rule))
            .collect();

        let posterior = ReducedPosterior::bind_with_stan_tp(plan, data, is_stan_import)
            .map_err(|e| format!("ReducedPosterior::bind: {e}"))?;
        let model_graph = match regime {
            CascadeRegime::BlackBox => None,
            CascadeRegime::FullNative => posterior.build_model_graph(data, "num"),
            CascadeRegime::Ported => posterior.build_model_graph(data, "stan_import"),
        };
        let posterior = Arc::new(posterior);
        let (output_slots, param_names) =
            build_output_slots(posterior.plan(), data, is_stan_import)?;
        let (unc_slots, unc_dim) = build_unconstrained_slots(&posterior, data)?;
        let slot_refs: Vec<(&str, usize)> = output_slots
            .iter()
            .map(|s| (s.var_name.as_str(), s.row_major_index))
            .collect();
        let unc_sources: Vec<FlatUncSource> = unc_slots
            .iter()
            .map(|s| match s.surviving_q_range {
                Some((offset, len)) => FlatUncSource::SurvivingQ { offset, len },
                None => FlatUncSource::Reconstructed {
                    var_name: s.var_name.clone(),
                    len: s.expected_len,
                },
            })
            .collect();
        let flat_plan = posterior
            .compile_flat_reconstruct_plan(&slot_refs, &unc_sources)
            .ok();
        let compile_s = t0.elapsed().as_secs_f64();

        Ok(Self {
            regime,
            posterior,
            model_graph,
            provenance,
            compile_s,
            certificates_verified,
            passes_fired,
            output_slots,
            param_names,
            unc_slots,
            unc_dim,
            flat_plan,
            import_warnings,
        })
    }

    /// Evaluation regime.
    #[must_use]
    pub const fn regime(&self) -> CascadeRegime {
        self.regime
    }

    /// Surviving reduced target dimension seen by Cascade.
    #[must_use]
    pub fn reduced_dim(&self) -> usize {
        self.posterior.layout().total_dim
    }

    /// Original continuous unconstrained dimension.
    #[must_use]
    pub const fn unc_dim(&self) -> usize {
        self.unc_dim
    }

    /// Constrained output dimension (parameters + emits).
    #[must_use]
    pub fn constrained_dim(&self) -> usize {
        self.param_names.len()
    }

    /// Stan-style 1-based parameter and emit names matching `draws_constrained`.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Audited normalization provenance.
    #[must_use]
    pub fn provenance(&self) -> NormalizationProvenance {
        self.provenance.clone()
    }

    /// Underlying [`ReducedPosterior`].
    #[must_use]
    pub fn posterior(&self) -> &Arc<ReducedPosterior> {
        &self.posterior
    }

    /// Optional Layer-2 [`ModelGraph`] bridged from the reduced posterior (`None` for
    /// [`CascadeRegime::BlackBox`] and Pass-3/4 eliminated models).
    #[must_use]
    pub const fn model_graph(&self) -> Option<&ModelGraph> {
        self.model_graph.as_ref()
    }

    /// Evaluates `(logp, grad, theta, log_jac)` at one or more unconstrained probes `q`
    /// for automated differential parity checks against `BridgeStan` and `RefInterpreter`.
    ///
    /// # Errors
    /// Returns an error string if any probe has the wrong dimension.
    pub fn probe_unconstrained(
        &self,
        points: &[Vec<f64>],
    ) -> Result<Vec<ParityProbeResult>, String> {
        let dim = self.reduced_dim();
        let mut scratch = ReducedScratch::default();
        let mut results = Vec::with_capacity(points.len());
        for q in points {
            if q.len() != dim {
                return Err(format!("probe length {} != reduced_dim {dim}", q.len()));
            }
            let mut grad = vec![0.0_f64; dim];
            let outcome = self.posterior.eval_value_grad(q, &mut grad, &mut scratch);
            let (theta, log_jac) = self
                .posterior
                .forward_transform(q)
                .unwrap_or_else(|_| (Vec::new(), f64::NAN));
            let (logp, status, message) = match outcome {
                Outcome::Finite(v) => (Some(v), "finite".to_owned(), None),
                Outcome::OutsideSupport => (None, "outside_support".to_owned(), None),
                Outcome::Fault { message, .. } => (None, "fault".to_owned(), Some(message)),
            };
            results.push(ParityProbeResult {
                q: q.clone(),
                logp,
                grad,
                theta,
                log_jac,
                status,
                message,
            });
        }
        Ok(results)
    }

    /// Runs Cascade inference on the reduced target, reconstructs full constrained/unconstrained
    /// draws and `emits`, and returns both [`BenchOutput`] and `approx_v2.bin`-ready chains.
    ///
    /// Handles `reduced_dim == 0` analytically before calling Cascade (which abstains on 0-D).
    ///
    /// # Errors
    /// Returns an error string if reconstruction or thread-pool creation fails.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn run(&self, cfg: &NativeRunConfig) -> Result<NativeRunResult, String> {
        let n_chains = cfg.n_chains.max(1);
        let draws_per_chain = cfg.draws_per_chain.max(2);
        let reduced_dim = self.reduced_dim();
        let plan = self.posterior.plan();
        let model_hash = plan.model_hash.to_hex()[..16].to_owned();
        let engine_name = match self.regime {
            CascadeRegime::FullNative => "Cascade_Native",
            CascadeRegime::Ported => "Cascade_Ported",
            CascadeRegime::BlackBox => "Cascade_BlackBox",
        }
        .to_owned();

        // Special case: 0-D exact elimination (all latents analytically marginalized).
        if reduced_dim == 0 {
            return self.run_exact_zero_dim(
                cfg,
                n_chains,
                draws_per_chain,
                &engine_name,
                &model_hash,
            );
        }

        // Structurally general 1D collapsed-core exact TV=0 squeeze rejection + certified
        // `[log Z_lb, log Z_ub]` enclosure (Pass 4 collapsed 1D scale core or 2D with
        // 1D Gaussian-conjugate global location `mu`).
        let mut squeeze_fallback_note: Option<String> = None;
        let mut squeeze_spent_evals: u64 = 0;
        if let Some((spec, hierarchy, probe_evals)) = self.prepare_verified_collapsed_core_1d(cfg) {
            match self.run_exact_collapsed_core_1d(
                &spec,
                &hierarchy,
                probe_evals,
                cfg,
                n_chains,
                draws_per_chain,
                &engine_name,
                &model_hash,
            )? {
                CollapsedCore1DAttempt::Completed(res) => return Ok(*res),
                CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                    squeeze_fallback_note = Some(note);
                    squeeze_spent_evals = spent_evals;
                }
            }
        }

        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let exact_norm_guard = NormGuard::<_, ExactNorm>::try_exact(&target).ok();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let output_contract = if cfg.with_evidence && exact_norm_guard.is_some() {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };

        let model_graph = self
            .model_graph
            .as_ref()
            .filter(|mg| mg.dim == target.dim());
        let fallback_max_evals = if cfg.max_evals == 0 {
            0
        } else {
            cfg.max_evals
                .saturating_sub(usize::try_from(squeeze_spent_evals).unwrap_or(usize::MAX))
                .max(1)
        };
        let cascade_cfg = CascadeConfig {
            max_evals: fallback_max_evals,
            max_seconds: cfg
                .max_seconds
                .and_then(|s| (s > 0.0 && s.is_finite()).then_some((s * 0.96).max(0.05))),
            n_chains,
            draws_per_chain,
            warmup_frac: cfg.warmup_frac,
            seed: cfg.seed,
            parallel_chains,
            output_contract,
            force_kernel: cfg.force_kernel,
            require_certified_lift: model_graph.is_some(),
            ..CascadeConfig::default()
        };

        let t_infer = Instant::now();
        let run_body = || -> Result<_, String> {
            let out = if let Some(exact_guard) = exact_norm_guard {
                run_cascade_with_model(&exact_guard, model_graph, &cascade_cfg)
            } else {
                run_cascade_with_model(&target, model_graph, &cascade_cfg)
            };
            let t_recon = Instant::now();
            let abstained = out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2;
            let (chains_constrained, draws_constrained, draws_unconstrained) = if abstained {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                self.reconstruct_chains_full(&out.chains, cfg.seed, parallel_chains)?
            };
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok((
                out,
                chains_constrained,
                draws_constrained,
                draws_unconstrained,
                abstained,
                reconstruct_s,
            ))
        };
        let (
            mut out,
            chains_constrained,
            draws_constrained,
            draws_unconstrained,
            abstained,
            reconstruct_s,
        ) = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .map_err(|e| format!("build rayon thread pool ({k}): {e}"))?;
            pool.install(run_body)?
        } else {
            run_body()?
        };
        if let Some(note) = squeeze_fallback_note {
            out.diagnostics.notes.push(note);
        }
        if squeeze_spent_evals > 0 {
            out.diagnostics.total_evals = out
                .diagnostics
                .total_evals
                .saturating_add(squeeze_spent_evals);
            out.diagnostics.max_evals = cfg.max_evals as u64;
        }

        let n_faults = target.faults();
        let route = out
            .diagnostics
            .kernel
            .map_or_else(|| "Abstained".to_owned(), |k| format!("{k:?}"));
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = match &out.integral_estimate
        {
            Some(ie) if ie.is_absolute_evidence => (
                ie.reliable_log_z(),
                ie.log_z_lb,
                ie.log_z_ub,
                Some(ie.log_z_mcse),
                Some(ie.log_z_reliability),
            ),
            _ => (
                None,
                out.diagnostics.log_z_lb,
                out.diagnostics.log_z_ub,
                None,
                None,
            ),
        };
        let wall_time_s = t_infer.elapsed().as_secs_f64();

        let ret_chains = chains_constrained.len();
        let ret_draws = chains_constrained.first().map_or(0, Vec::len);
        let evals_source = "native_engine_counter".to_owned();
        let bench = BenchOutput {
            engine: engine_name,
            seed: cfg.seed,
            unc_dim: self.unc_dim,
            constrained_dim: self.param_names.len(),
            param_names: self.param_names.clone(),
            mir_level: Some(format!("NumPassStack(O{})", plan.optimize)),
            route,
            completed: !abstained,
            wall_time_s,
            n_evals: out.diagnostics.total_evals,
            n_divergences: out.diagnostics.n_divergent,
            log_z,
            log_z_lb,
            log_z_ub,
            draws_constrained,
            draws_unconstrained,
            regime: self.regime.as_str().to_owned(),
            optimize_level: plan.optimize,
            reduced_dim,
            passes_fired: self.passes_fired.clone(),
            certificates_verified: self.certificates_verified,
            model_hash: model_hash.clone(),
            n_faults,
            n_chains: ret_chains,
            n_draws: ret_draws,
            compile_s: self.compile_s,
            reconstruct_s,
            log_z_se,
            log_z_reliability,
            evals_source: evals_source.clone(),
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &out.diagnostics,
            &WorkerDiagMeta {
                regime: &bench.regime,
                optimize_level: bench.optimize_level,
                reduced_dim: bench.reduced_dim,
                constrained_dim: bench.constrained_dim,
                passes_fired: &bench.passes_fired,
                certificates_verified: bench.certificates_verified,
                model_hash: &bench.model_hash,
                n_faults: bench.n_faults,
                compile_s: bench.compile_s,
                reconstruct_s: bench.reconstruct_s,
                log_z: bench.log_z,
                log_z_lb: bench.log_z_lb,
                log_z_ub: bench.log_z_ub,
                log_z_se: bench.log_z_se,
                log_z_reliability: bench.log_z_reliability,
            },
            &evals_source,
            out.abstain_reason.as_deref(),
        )?;

        Ok(NativeRunResult {
            bench,
            chains_constrained,
            log_weights: out.log_weights,
            abstained,
            abstain_reason: out.abstain_reason,
            worker_diagnostics,
        })
    }

    /// Runs L-BFGS MAP (`jacobian = true`) or penalized-MLE (`jacobian = false`) optimization
    /// over the reduced posterior and reconstructs constrained parameters and emits at the mode.
    ///
    /// # Errors
    /// Returns an error string if optimization or reconstruction fails.
    pub fn optimize(
        &self,
        cfg: &OptimizeConfig,
        jacobian: bool,
    ) -> Result<NativeOptimizeResult, String> {
        let t0 = Instant::now();
        let target = ReducedPosteriorTarget::with_jacobian(
            Arc::clone(&self.posterior),
            self.provenance.clone(),
            jacobian,
        );
        let opt = run_optimize(&target, cfg).map_err(|e| e.to_string())?;
        let chains = vec![vec![opt.mode.clone()]];
        let (_, draws_c, draws_u) = self.reconstruct_chains_full(&chains, cfg.seed, false)?;
        let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(NativeOptimizeResult {
            param_names: self.param_names.clone(),
            mode_constrained: draws_c.into_iter().next().unwrap_or_default(),
            mode_unconstrained: draws_u.into_iter().next().unwrap_or_default(),
            log_density: opt.log_density,
            grad_norm: opt.grad_norm,
            converged: opt.converged,
            jacobian,
            iterations: opt.iterations,
            n_evals: opt.n_evals,
            wall_ms,
        })
    }

    /// Runs Laplace Gaussian approximation at the MAP mode using exact AD HVP / FD Hessian
    /// and reconstructs constrained draws (including Pass 3/4/5 latents and emits).
    ///
    /// # Errors
    /// Returns an error string if optimization, Hessian factorization, or reconstruction fails.
    pub fn laplace(&self, cfg: &LaplaceConfig) -> Result<NativeLaplaceResult, String> {
        let t0 = Instant::now();
        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let lap = run_laplace(&target, cfg).map_err(|e| e.to_string())?;
        let mode_chains = vec![vec![lap.mode.clone()]];
        let (_, mode_c, _) = self.reconstruct_chains_full(&mode_chains, cfg.seed, false)?;
        let draw_chains = vec![lap.draws];
        let (_, draws_constrained, draws_unconstrained) =
            self.reconstruct_chains_full(&draw_chains, cfg.seed, true)?;
        let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(NativeLaplaceResult {
            param_names: self.param_names.clone(),
            mode_constrained: mode_c.into_iter().next().unwrap_or_default(),
            draws_constrained,
            draws_unconstrained,
            log_density_mode: lap.log_density_mode,
            grad_norm: lap.grad_norm,
            converged: lap.converged,
            log_det_cov: lap.log_det_cov,
            laplace_log_z: lap.laplace_log_z,
            hessian_source: lap.hessian_source,
            hessian_regularized: lap.hessian_regularized,
            n_evals: lap.n_evals,
            wall_ms,
        })
    }

    /// Runs multi-path Pathfinder with PSIS resampling and reconstructs constrained draws
    /// (including Pass 3/4/5 latents and emits).
    ///
    /// # Errors
    /// Returns an error string if Pathfinder, PSIS resampling, or reconstruction fails.
    pub fn pathfinder(&self, cfg: &PathfinderModeConfig) -> Result<NativePathfinderResult, String> {
        let t0 = Instant::now();
        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let pf = run_pathfinder(&target, cfg).map_err(|e| e.to_string())?;
        let draw_chains = vec![pf.draws];
        let (_, draws_constrained, draws_unconstrained) =
            self.reconstruct_chains_full(&draw_chains, cfg.seed, true)?;
        let wall_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(NativePathfinderResult {
            param_names: self.param_names.clone(),
            draws_constrained,
            draws_unconstrained,
            pareto_k: pf.pareto_k,
            elbo: pf.elbo,
            n_paths_succeeded: pf.n_paths_succeeded,
            n_evals: pf.n_evals,
            wall_ms,
        })
    }

    /// Runs Cascade inference and reconstructs constrained draws directly into a single flat
    /// `Vec<f64>` (`C * N * constrained_dim`) for `numenomics-worker`, skipping discarded
    /// `draws_unconstrained` and nested `Vec<Vec<Vec<f64>>>` / `draws_constrained` clones.
    ///
    /// Produces bit-identical constrained draws and identical `worker_diagnostics` to
    /// [`Self::run`].
    ///
    /// # Errors
    /// Returns an error string if reconstruction or thread-pool creation fails.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn run_flat(&self, cfg: &NativeRunConfig) -> Result<NativeFlatRunResult, String> {
        let n_chains = cfg.n_chains.max(1);
        let draws_per_chain = cfg.draws_per_chain.max(2);
        let reduced_dim = self.reduced_dim();
        let plan = self.posterior.plan();
        let model_hash = plan.model_hash.to_hex()[..16].to_owned();

        if reduced_dim == 0 {
            return self.run_exact_zero_dim_flat(cfg, n_chains, draws_per_chain, &model_hash);
        }

        let mut squeeze_fallback_note: Option<String> = None;
        let mut squeeze_spent_evals: u64 = 0;
        if let Some((spec, hierarchy, probe_evals)) = self.prepare_verified_collapsed_core_1d(cfg) {
            match self.run_exact_collapsed_core_1d_flat(
                &spec,
                &hierarchy,
                probe_evals,
                cfg,
                n_chains,
                draws_per_chain,
                &model_hash,
            )? {
                CollapsedCore1DAttempt::Completed(res) => return Ok(*res),
                CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                    squeeze_fallback_note = Some(note);
                    squeeze_spent_evals = spent_evals;
                }
            }
        }

        let target =
            ReducedPosteriorTarget::new(Arc::clone(&self.posterior), self.provenance.clone());
        let exact_norm_guard = NormGuard::<_, ExactNorm>::try_exact(&target).ok();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let output_contract = if cfg.with_evidence && exact_norm_guard.is_some() {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };

        let model_graph = self
            .model_graph
            .as_ref()
            .filter(|mg| mg.dim == target.dim());
        let fallback_max_evals = if cfg.max_evals == 0 {
            0
        } else {
            cfg.max_evals
                .saturating_sub(usize::try_from(squeeze_spent_evals).unwrap_or(usize::MAX))
                .max(1)
        };
        let cascade_cfg = CascadeConfig {
            max_evals: fallback_max_evals,
            max_seconds: cfg
                .max_seconds
                .and_then(|s| (s > 0.0 && s.is_finite()).then_some((s * 0.96).max(0.05))),
            n_chains,
            draws_per_chain,
            warmup_frac: cfg.warmup_frac,
            seed: cfg.seed,
            parallel_chains,
            output_contract,
            force_kernel: cfg.force_kernel,
            require_certified_lift: model_graph.is_some(),
            ..CascadeConfig::default()
        };

        let t_infer = Instant::now();
        let run_body = || -> Result<_, String> {
            let out = if let Some(exact_guard) = exact_norm_guard {
                run_cascade_with_model(&exact_guard, model_graph, &cascade_cfg)
            } else {
                run_cascade_with_model(&target, model_graph, &cascade_cfg)
            };
            let t_recon = Instant::now();
            let abstained = out.abstained || out.n_chains() == 0 || out.draws_per_chain() < 2;
            let flat_draws = if abstained {
                Vec::new()
            } else {
                self.reconstruct_chains_flat(&out.chains, cfg.seed, parallel_chains)?
            };
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok((out, flat_draws, abstained, reconstruct_s))
        };
        let (mut out, flat_draws, abstained, reconstruct_s) = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .map_err(|e| format!("build rayon thread pool ({k}): {e}"))?;
            pool.install(run_body)?
        } else {
            run_body()?
        };
        if let Some(note) = squeeze_fallback_note {
            out.diagnostics.notes.push(note);
        }
        if squeeze_spent_evals > 0 {
            out.diagnostics.total_evals = out
                .diagnostics
                .total_evals
                .saturating_add(squeeze_spent_evals);
            out.diagnostics.max_evals = cfg.max_evals as u64;
        }

        let n_faults = target.faults();
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = match &out.integral_estimate
        {
            Some(ie) if ie.is_absolute_evidence => (
                ie.reliable_log_z(),
                ie.log_z_lb,
                ie.log_z_ub,
                Some(ie.log_z_mcse),
                Some(ie.log_z_reliability),
            ),
            _ => (
                None,
                out.diagnostics.log_z_lb,
                out.diagnostics.log_z_ub,
                None,
                None,
            ),
        };
        let wall_time_s = t_infer.elapsed().as_secs_f64();
        let ret_chains = if abstained { 0 } else { out.n_chains() };
        let ret_draws = if abstained { 0 } else { out.draws_per_chain() };
        let evals_source = "native_engine_counter";
        let regime_str = self.regime.as_str();

        let worker_diagnostics = self.build_worker_diagnostics(
            &out.diagnostics,
            &WorkerDiagMeta {
                regime: regime_str,
                optimize_level: plan.optimize,
                reduced_dim,
                constrained_dim: self.param_names.len(),
                passes_fired: &self.passes_fired,
                certificates_verified: self.certificates_verified,
                model_hash: &model_hash,
                n_faults,
                compile_s: self.compile_s,
                reconstruct_s,
                log_z,
                log_z_lb,
                log_z_ub,
                log_z_se,
                log_z_reliability,
            },
            evals_source,
            out.abstain_reason.as_deref(),
        )?;

        Ok(NativeFlatRunResult {
            n_chains: ret_chains,
            draws_per_chain: ret_draws,
            constrained_dim: self.param_names.len(),
            flat_draws,
            log_weights: out.log_weights,
            abstained,
            abstain_reason: out.abstain_reason,
            worker_diagnostics,
            wall_time_s,
            reconstruct_s,
        })
    }

    fn reconstruct_chains_flat(
        &self,
        chains: &[Vec<Vec<f64>>],
        root_seed: u64,
        parallel: bool,
    ) -> Result<Vec<f64>, String> {
        let n_chains = chains.len();
        let draws_per_chain = chains.first().map_or(0, Vec::len);
        let c_dim = self.param_names.len();
        if n_chains == 0 || draws_per_chain == 0 || c_dim == 0 {
            return Ok(Vec::new());
        }
        let chain_stride = draws_per_chain * c_dim;
        let mut flat = vec![0.0_f64; n_chains * chain_stride];

        if let Some(flat_plan) = &self.flat_plan {
            let recon_chain = |c_idx: usize, chain: &[Vec<f64>], chain_buf: &mut [f64]| {
                let mut scratch = ReconstructScratch::default();
                for (d_idx, q) in chain.iter().enumerate() {
                    let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                    let row = &mut chain_buf[d_idx * c_dim..(d_idx + 1) * c_dim];
                    self.posterior.reconstruct_flat_into(
                        q,
                        recon_seed,
                        flat_plan,
                        &mut scratch,
                        row,
                    )?;
                }
                Ok::<(), String>(())
            };

            if parallel && n_chains > 1 {
                flat.par_chunks_exact_mut(chain_stride)
                    .enumerate()
                    .try_for_each(|(c_idx, chain_buf)| {
                        recon_chain(c_idx, &chains[c_idx], chain_buf)
                    })?;
            } else if parallel && n_chains == 1 && draws_per_chain >= 256 {
                let n_threads = rayon::current_num_threads().max(1);
                let chunk_draws = draws_per_chain.div_ceil(n_threads).max(64);
                let chain = &chains[0];
                flat.par_chunks_mut(chunk_draws * c_dim)
                    .enumerate()
                    .try_for_each(|(chunk_idx, chunk_buf)| {
                        let start_d = chunk_idx * chunk_draws;
                        let n_d = chunk_buf.len() / c_dim;
                        let mut scratch = ReconstructScratch::default();
                        for local_d in 0..n_d {
                            let d_idx = start_d + local_d;
                            let recon_seed = draw_reconstruct_seed(root_seed, 0, d_idx);
                            let row = &mut chunk_buf[local_d * c_dim..(local_d + 1) * c_dim];
                            self.posterior.reconstruct_flat_into(
                                &chain[d_idx],
                                recon_seed,
                                flat_plan,
                                &mut scratch,
                                row,
                            )?;
                        }
                        Ok::<(), String>(())
                    })?;
            } else {
                for (c_idx, chain_buf) in flat.chunks_exact_mut(chain_stride).enumerate() {
                    recon_chain(c_idx, &chains[c_idx], chain_buf)?;
                }
            }
            return Ok(flat);
        }

        // Fallback when `flat_plan` could not be precompiled (e.g. unlowered `*_rng` emits).
        for (c_idx, chain) in chains.iter().enumerate() {
            for (d_idx, q) in chain.iter().enumerate() {
                let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                let draw = self.posterior.reconstruct(q, recon_seed)?;
                let c_row = self.extract_constrained_row(&draw)?;
                let start = (c_idx * draws_per_chain + d_idx) * c_dim;
                flat[start..start + c_dim].copy_from_slice(&c_row);
            }
        }
        Ok(flat)
    }

    #[allow(clippy::type_complexity)]
    fn reconstruct_chains_full(
        &self,
        chains: &[Vec<Vec<f64>>],
        root_seed: u64,
        parallel: bool,
    ) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
        let n_chains = chains.len();
        let draws_per_chain = chains.first().map_or(0, Vec::len);
        let c_dim = self.param_names.len();
        let u_dim = self.unc_dim;
        let total_draws = n_chains * draws_per_chain;

        if let Some(flat_plan) = &self.flat_plan {
            let recon_one_chain = |c_idx: usize, chain: &[Vec<f64>]| {
                let mut scratch = ReconstructScratch::default();
                let mut chain_c = Vec::with_capacity(chain.len());
                let mut chain_u = Vec::with_capacity(chain.len());
                for (d_idx, q) in chain.iter().enumerate() {
                    let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                    let mut c_row = vec![0.0_f64; c_dim];
                    self.posterior.reconstruct_flat_into(
                        q,
                        recon_seed,
                        flat_plan,
                        &mut scratch,
                        &mut c_row,
                    )?;
                    let mut u_row = vec![0.0_f64; u_dim];
                    flat_plan.copy_unconstrained_into(q, &scratch, &mut u_row)?;
                    chain_c.push(c_row);
                    chain_u.push(u_row);
                }
                Ok::<(Vec<Vec<f64>>, Vec<Vec<f64>>), String>((chain_c, chain_u))
            };

            let per_chain: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = if parallel && n_chains > 1 {
                chains
                    .par_iter()
                    .enumerate()
                    .map(|(c_idx, chain)| recon_one_chain(c_idx, chain))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                chains
                    .iter()
                    .enumerate()
                    .map(|(c_idx, chain)| recon_one_chain(c_idx, chain))
                    .collect::<Result<Vec<_>, _>>()?
            };

            let mut chains_constrained = Vec::with_capacity(n_chains);
            let mut draws_constrained = Vec::with_capacity(total_draws);
            let mut draws_unconstrained = Vec::with_capacity(total_draws);
            for (chain_c, chain_u) in per_chain {
                for row in &chain_c {
                    draws_constrained.push(row.clone());
                }
                chains_constrained.push(chain_c);
                draws_unconstrained.extend(chain_u);
            }
            return Ok((chains_constrained, draws_constrained, draws_unconstrained));
        }

        let mut chains_constrained = Vec::with_capacity(n_chains);
        let mut draws_constrained = Vec::with_capacity(total_draws);
        let mut draws_unconstrained = Vec::with_capacity(total_draws);
        for (c_idx, chain) in chains.iter().enumerate() {
            let mut chain_c = Vec::with_capacity(chain.len());
            for (d_idx, q) in chain.iter().enumerate() {
                let recon_seed = draw_reconstruct_seed(root_seed, c_idx, d_idx);
                let draw = self.posterior.reconstruct(q, recon_seed)?;
                let c_row = self.extract_constrained_row(&draw)?;
                let u_row = self.extract_unconstrained_row(q, &draw)?;
                chain_c.push(c_row.clone());
                draws_constrained.push(c_row);
                draws_unconstrained.push(u_row);
            }
            chains_constrained.push(chain_c);
        }
        Ok((chains_constrained, draws_constrained, draws_unconstrained))
    }

    #[allow(clippy::too_many_lines)]
    fn run_exact_zero_dim(
        &self,
        cfg: &NativeRunConfig,
        n_chains: usize,
        draws_per_chain: usize,
        engine_name: &str,
        model_hash: &str,
    ) -> Result<NativeRunResult, String> {
        let plan = self.posterior.plan();
        let t_infer = Instant::now();
        let mut scratch = ReducedScratch::default();
        let outcome = self.posterior.eval_value(&[], &mut scratch);
        let (logp, abstained, abstain_reason) = match outcome {
            Outcome::Finite(v) if v.is_finite() => (Some(v), false, None),
            Outcome::OutsideSupport => (
                None,
                true,
                Some("0-D exact elimination evaluated outside support".to_owned()),
            ),
            Outcome::Finite(_) => (
                None,
                true,
                Some("0-D exact elimination returned non-finite log-density".to_owned()),
            ),
            Outcome::Fault { message, .. } => (
                None,
                true,
                Some(format!("0-D exact elimination fault: {message}")),
            ),
        };

        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let t_recon = Instant::now();
        let (chains_constrained, draws_constrained, draws_unconstrained) = if abstained {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let empty_chains = vec![vec![Vec::new(); draws_per_chain]; n_chains];
            self.reconstruct_chains_full(&empty_chains, cfg.seed, parallel_chains)?
        };
        let reconstruct_s = t_recon.elapsed().as_secs_f64();
        let wall_time_s = t_infer.elapsed().as_secs_f64();
        // Zero Monte Carlo SE for exact 0-D analytic evaluation (asserted by
        // `zero_dim_exact_elimination_returns_analytic_log_z_and_draws`); `log_z_lb`/`log_z_ub`
        // stay `None` because 0-D does not compute outward-rounded interval bounds.
        let (log_z, log_z_se, log_z_reliability) = match (logp, &self.provenance) {
            (Some(v), NormalizationProvenance::Exact) => {
                (Some(v), Some(0.0), Some(LogZReliability::Reliable))
            }
            _ => (None, None, None),
        };
        let evals_source = "exact_0d_analytic".to_owned();
        let diag = CascadeDiagnostics {
            cascade_version: "native-0d-exact".to_owned(),
            output_contract: OutputContract::IndependentBatch,
            dim: 0,
            whitebox_active: true,
            total_evals: 1,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: reconstruct_s,
            total_seconds: wall_time_s,
            n_chains: chains_constrained.len(),
            draws_per_chain: chains_constrained.first().map_or(0, Vec::len),
            requested_draws_per_chain: draws_per_chain,
            notes: vec!["0-D exact analytic elimination + conditional reconstruction".to_owned()],
            ..CascadeDiagnostics::default()
        };

        let bench = BenchOutput {
            engine: engine_name.to_owned(),
            seed: cfg.seed,
            unc_dim: self.unc_dim,
            constrained_dim: self.param_names.len(),
            param_names: self.param_names.clone(),
            mir_level: Some(format!("NumPassStack(O{})", plan.optimize)),
            route: "ExactElimination0D".to_owned(),
            completed: !abstained,
            wall_time_s,
            n_evals: 1,
            n_divergences: 0,
            log_z,
            // 0-D evaluates a round-to-nearest FP64 point without outward-rounded interval
            // arithmetic, so certified enclosure bounds are honestly omitted (`None`).
            log_z_lb: None,
            log_z_ub: None,
            draws_constrained,
            draws_unconstrained,
            regime: self.regime.as_str().to_owned(),
            optimize_level: plan.optimize,
            reduced_dim: 0,
            passes_fired: self.passes_fired.clone(),
            certificates_verified: self.certificates_verified,
            model_hash: model_hash.to_owned(),
            n_faults: u64::from(abstained),
            n_chains: chains_constrained.len(),
            n_draws: chains_constrained.first().map_or(0, Vec::len),
            compile_s: self.compile_s,
            reconstruct_s,
            log_z_se,
            log_z_reliability,
            evals_source: evals_source.clone(),
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &diag,
            &WorkerDiagMeta {
                regime: &bench.regime,
                optimize_level: bench.optimize_level,
                reduced_dim: bench.reduced_dim,
                constrained_dim: bench.constrained_dim,
                passes_fired: &bench.passes_fired,
                certificates_verified: bench.certificates_verified,
                model_hash: &bench.model_hash,
                n_faults: bench.n_faults,
                compile_s: bench.compile_s,
                reconstruct_s: bench.reconstruct_s,
                log_z: bench.log_z,
                log_z_lb: bench.log_z_lb,
                log_z_ub: bench.log_z_ub,
                log_z_se: bench.log_z_se,
                log_z_reliability: bench.log_z_reliability,
            },
            &evals_source,
            abstain_reason.as_deref(),
        )?;

        Ok(NativeRunResult {
            bench,
            chains_constrained,
            log_weights: None,
            abstained,
            abstain_reason,
            worker_diagnostics,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn run_exact_zero_dim_flat(
        &self,
        cfg: &NativeRunConfig,
        n_chains: usize,
        draws_per_chain: usize,
        model_hash: &str,
    ) -> Result<NativeFlatRunResult, String> {
        let plan = self.posterior.plan();
        let t_infer = Instant::now();
        let mut scratch = ReducedScratch::default();
        let outcome = self.posterior.eval_value(&[], &mut scratch);
        let (logp, abstained, abstain_reason) = match outcome {
            Outcome::Finite(v) if v.is_finite() => (Some(v), false, None),
            Outcome::OutsideSupport => (
                None,
                true,
                Some("0-D exact elimination evaluated outside support".to_owned()),
            ),
            Outcome::Finite(_) => (
                None,
                true,
                Some("0-D exact elimination returned non-finite log-density".to_owned()),
            ),
            Outcome::Fault { message, .. } => (
                None,
                true,
                Some(format!("0-D exact elimination fault: {message}")),
            ),
        };

        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let t_recon = Instant::now();
        let flat_draws = if abstained {
            Vec::new()
        } else {
            let empty_chains = vec![vec![Vec::new(); draws_per_chain]; n_chains];
            self.reconstruct_chains_flat(&empty_chains, cfg.seed, parallel_chains)?
        };
        let reconstruct_s = t_recon.elapsed().as_secs_f64();
        let wall_time_s = t_infer.elapsed().as_secs_f64();
        // Zero Monte Carlo SE for exact 0-D analytic evaluation (asserted by
        // `zero_dim_exact_elimination_returns_analytic_log_z_and_draws`); `log_z_lb`/`log_z_ub`
        // stay `None` because 0-D does not compute outward-rounded interval bounds.
        let (log_z, log_z_se, log_z_reliability) = match (logp, &self.provenance) {
            (Some(v), NormalizationProvenance::Exact) => {
                (Some(v), Some(0.0), Some(LogZReliability::Reliable))
            }
            _ => (None, None, None),
        };
        let ret_chains = if abstained { 0 } else { n_chains };
        let ret_draws = if abstained { 0 } else { draws_per_chain };
        let evals_source = "exact_0d_analytic";
        let diag = CascadeDiagnostics {
            cascade_version: "native-0d-exact".to_owned(),
            output_contract: OutputContract::IndependentBatch,
            dim: 0,
            whitebox_active: true,
            total_evals: 1,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: reconstruct_s,
            total_seconds: wall_time_s,
            n_chains: ret_chains,
            draws_per_chain: ret_draws,
            requested_draws_per_chain: draws_per_chain,
            notes: vec!["0-D exact analytic elimination + conditional reconstruction".to_owned()],
            ..CascadeDiagnostics::default()
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &diag,
            &WorkerDiagMeta {
                regime: self.regime.as_str(),
                optimize_level: plan.optimize,
                reduced_dim: 0,
                constrained_dim: self.param_names.len(),
                passes_fired: &self.passes_fired,
                certificates_verified: self.certificates_verified,
                model_hash,
                n_faults: u64::from(abstained),
                compile_s: self.compile_s,
                reconstruct_s,
                log_z,
                log_z_lb: None,
                log_z_ub: None,
                log_z_se,
                log_z_reliability,
            },
            evals_source,
            abstain_reason.as_deref(),
        )?;

        Ok(NativeFlatRunResult {
            n_chains: ret_chains,
            draws_per_chain: ret_draws,
            constrained_dim: self.param_names.len(),
            flat_draws,
            log_weights: None,
            abstained,
            abstain_reason,
            worker_diagnostics,
            wall_time_s,
            reconstruct_s,
        })
    }

    /// Structurally detects and verifies a Pass-4 1D collapsed-core hierarchical normal
    /// posterior against [`ReducedPosterior::eval_value`] at 4 deterministic probe points
    /// (zero-offset exact Bayes identity check; fails closed cleanly on any discrepancy).
    fn prepare_verified_collapsed_core_1d(
        &self,
        cfg: &NativeRunConfig,
    ) -> Option<(Pass4CollapsedCore1D, CollapsedNormalHierarchy, u64)> {
        if let Some(k) = cfg.force_kernel
            && k != CascadeKernel::SqueezeRejection1D
        {
            return None;
        }
        let spec = self.posterior.extract_collapsed_core_1d()?;
        let mu_prior = spec.mu.map(|m| GaussianLocationPrior {
            mean: m.mean,
            sd: m.sd,
        });
        let tau_prior = match spec.tau_prior {
            Pass4ScalePrior1D::HalfCauchy { scale } => ScalePrior1D::HalfCauchy { scale },
            Pass4ScalePrior1D::HalfNormal { scale } => ScalePrior1D::HalfNormal { scale },
            Pass4ScalePrior1D::HalfStudentT { df, scale } => {
                ScalePrior1D::HalfStudentT { df, scale }
            }
            Pass4ScalePrior1D::Exponential { rate } => ScalePrior1D::Exponential { rate },
        };
        let groups: Vec<CollapsedNormalGroup> = spec
            .groups
            .iter()
            .map(|g| CollapsedNormalGroup {
                y_bar: g.y_bar,
                obs_weight: g.obs_weight,
                count: g.count,
                scatter: g.scatter,
                log_scale_sum: g.log_scale_sum,
                exact_single_sigma: g.exact_single_sigma,
                suff_bounds: if g.exact_single_sigma.is_some() {
                    None
                } else {
                    Some(GroupSuffBounds {
                        y_bar: g.y_bar_bounds,
                        obs_weight: g.obs_weight_bounds,
                        scatter: g.scatter_bounds,
                        log_scale_sum: g.log_scale_bounds,
                    })
                },
            })
            .collect();
        let hierarchy =
            CollapsedNormalHierarchy::new(mu_prior, spec.fixed_mu, tau_prior, &groups).ok()?;

        // Respect tight `max_evals` caps before spending probe evaluations.
        if cfg.max_evals > 0 && (cfg.max_evals as u64) < 4 {
            return None;
        }
        // Zero-offset exact Bayes-identity certification at 4 deterministic probes.
        let mut scratch = ReducedScratch::default();
        let mut q = vec![0.0_f64; spec.reduced_dim];
        let probes: [(f64, f64); 4] = [(0.0, -1.5), (1.25, 0.0), (-0.75, 1.0), (0.5, 2.0)];
        for &(mu_z, log_tau) in &probes {
            let mu_val = spec.mu.map(|m| {
                let v = m.mean + mu_z * m.sd;
                q[m.u_idx] = v;
                v
            });
            q[spec.tau_u_idx] = log_tau;
            let Outcome::Finite(actual) = self.posterior.eval_value(&q, &mut scratch) else {
                return None;
            };
            let expected = hierarchy.expected_unconstrained_logp(mu_val, log_tau);
            if !actual.is_finite()
                || !expected.is_finite()
                || (actual - expected).abs() > 1e-11 * (1.0 + actual.abs())
            {
                return None;
            }
        }
        Some((spec, hierarchy, probes.len() as u64))
    }

    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::similar_names
    )]
    fn run_exact_collapsed_core_1d(
        &self,
        spec: &Pass4CollapsedCore1D,
        hierarchy: &CollapsedNormalHierarchy,
        probe_evals: u64,
        cfg: &NativeRunConfig,
        n_chains: usize,
        draws_per_chain: usize,
        engine_name: &str,
        model_hash: &str,
    ) -> Result<CollapsedCore1DAttempt<NativeRunResult>, String> {
        let plan = self.posterior.plan();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let max_squeeze_evals =
            (cfg.max_evals > 0).then(|| (cfg.max_evals as u64).saturating_sub(probe_evals));
        let t_infer = Instant::now();

        let run_body = || -> Result<_, String> {
            let sample_out = match hierarchy.sample_exact_budgeted(
                DEFAULT_SQUEEZE_BINS,
                n_chains,
                draws_per_chain,
                cfg.seed,
                parallel_chains,
                max_squeeze_evals,
            ) {
                Ok(out) => out,
                Err(err) => {
                    let extra_spent = match &err {
                        SqueezeError::BudgetExceeded { used_evals, .. } => *used_evals,
                        _ => (DEFAULT_SQUEEZE_BINS as u64).saturating_add(90),
                    };
                    return Ok(CollapsedCore1DAttempt::Fallback {
                        note: format!(
                            "1D collapsed-core squeeze rejection failed closed and fell back to Cascade: {err}"
                        ),
                        spent_evals: probe_evals.saturating_add(extra_spent),
                    });
                }
            };
            let mut red_chains = Vec::with_capacity(n_chains);
            for ch in &sample_out.draws {
                let mut r_ch = Vec::with_capacity(ch.len());
                for &(mu_opt, log_tau) in ch {
                    let mut q = vec![0.0_f64; spec.reduced_dim];
                    if let (Some(m), Some(mu_val)) = (spec.mu, mu_opt) {
                        q[m.u_idx] = mu_val;
                    }
                    q[spec.tau_u_idx] = log_tau;
                    r_ch.push(q);
                }
                red_chains.push(r_ch);
            }
            let t_recon = Instant::now();
            let (chains_constrained, draws_constrained, draws_unconstrained) =
                self.reconstruct_chains_full(&red_chains, cfg.seed, parallel_chains)?;
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok(CollapsedCore1DAttempt::Completed(Box::new((
                sample_out,
                chains_constrained,
                draws_constrained,
                draws_unconstrained,
                reconstruct_s,
            ))))
        };

        let attempt = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .map_err(|e| format!("build rayon thread pool ({k}): {e}"))?;
            pool.install(run_body)?
        } else {
            run_body()?
        };

        let (sample_out, chains_constrained, draws_constrained, draws_unconstrained, reconstruct_s) =
            match attempt {
                CollapsedCore1DAttempt::Completed(data) => *data,
                CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                    return Ok(CollapsedCore1DAttempt::Fallback { note, spent_evals });
                }
            };

        let wall_time_s = t_infer.elapsed().as_secs_f64();
        let enc = sample_out.enclosure;
        let tel = sample_out.telemetry;
        let warmup_evals = probe_evals.saturating_add(tel.setup_evals);
        let total_evals = warmup_evals.saturating_add(tel.n_full_evals);
        let exact_norm = self.provenance == NormalizationProvenance::Exact;
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = if exact_norm {
            let se = 0.5 * (enc.log_z_ub - enc.log_z_lb).max(0.0);
            let rel = LogZReliability::from_mcse(se);
            (
                if rel.is_reliable() {
                    enc.log_z_point
                } else {
                    None
                },
                Some(enc.log_z_lb),
                Some(enc.log_z_ub),
                Some(se),
                Some(rel),
            )
        } else {
            (None, None, None, None, None)
        };
        let evals_source = "exact_1d_squeeze_rejection".to_owned();
        let output_contract = if cfg.with_evidence && exact_norm {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };
        let note = if exact_norm {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={} logZ_enclosure=[{:.6}, {:.6}] width={:.3e}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
                enc.log_z_lb,
                enc.log_z_ub,
                enc.width,
            )
        } else {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
            )
        };
        let diag = CascadeDiagnostics {
            cascade_version: "0.9.0-squeeze-1d".to_owned(),
            output_contract,
            dim: spec.reduced_dim,
            kernel: Some(CascadeKernel::SqueezeRejection1D),
            whitebox_active: true,
            squeeze_rejection_active: true,
            squeeze_bins: enc.n_bins,
            squeeze_accept_rate: Some(tel.squeeze_accept_rate),
            log_z_lb,
            log_z_ub,
            n_divergent: 0,
            warmup_evals,
            sampling_evals: tel.n_full_evals,
            total_evals,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: (wall_time_s - reconstruct_s).max(0.0),
            total_seconds: wall_time_s,
            n_chains: chains_constrained.len(),
            draws_per_chain: chains_constrained.first().map_or(0, Vec::len),
            requested_draws_per_chain: draws_per_chain,
            notes: vec![note],
            ..CascadeDiagnostics::default()
        };

        let bench = BenchOutput {
            engine: engine_name.to_owned(),
            seed: cfg.seed,
            unc_dim: self.unc_dim,
            constrained_dim: self.param_names.len(),
            param_names: self.param_names.clone(),
            mir_level: Some(format!("NumPassStack(O{})", plan.optimize)),
            route: "SqueezeRejection1D".to_owned(),
            completed: true,
            wall_time_s,
            n_evals: total_evals,
            n_divergences: 0,
            log_z,
            log_z_lb,
            log_z_ub,
            draws_constrained,
            draws_unconstrained,
            regime: self.regime.as_str().to_owned(),
            optimize_level: plan.optimize,
            reduced_dim: spec.reduced_dim,
            passes_fired: self.passes_fired.clone(),
            certificates_verified: self.certificates_verified,
            model_hash: model_hash.to_owned(),
            n_faults: 0,
            n_chains: chains_constrained.len(),
            n_draws: chains_constrained.first().map_or(0, Vec::len),
            compile_s: self.compile_s,
            reconstruct_s,
            log_z_se,
            log_z_reliability,
            evals_source: evals_source.clone(),
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &diag,
            &WorkerDiagMeta {
                regime: &bench.regime,
                optimize_level: bench.optimize_level,
                reduced_dim: bench.reduced_dim,
                constrained_dim: bench.constrained_dim,
                passes_fired: &bench.passes_fired,
                certificates_verified: bench.certificates_verified,
                model_hash: &bench.model_hash,
                n_faults: bench.n_faults,
                compile_s: bench.compile_s,
                reconstruct_s: bench.reconstruct_s,
                log_z: bench.log_z,
                log_z_lb: bench.log_z_lb,
                log_z_ub: bench.log_z_ub,
                log_z_se: bench.log_z_se,
                log_z_reliability: bench.log_z_reliability,
            },
            &evals_source,
            None,
        )?;

        Ok(CollapsedCore1DAttempt::Completed(Box::new(
            NativeRunResult {
                bench,
                chains_constrained,
                log_weights: None,
                abstained: false,
                abstain_reason: None,
                worker_diagnostics,
            },
        )))
    }

    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::similar_names
    )]
    fn run_exact_collapsed_core_1d_flat(
        &self,
        spec: &Pass4CollapsedCore1D,
        hierarchy: &CollapsedNormalHierarchy,
        probe_evals: u64,
        cfg: &NativeRunConfig,
        n_chains: usize,
        draws_per_chain: usize,
        model_hash: &str,
    ) -> Result<CollapsedCore1DAttempt<NativeFlatRunResult>, String> {
        let plan = self.posterior.plan();
        let threads_allow_par = !matches!(cfg.threads, Some(0 | 1));
        let parallel_chains = cfg.parallel_chains.unwrap_or(threads_allow_par);
        let max_squeeze_evals =
            (cfg.max_evals > 0).then(|| (cfg.max_evals as u64).saturating_sub(probe_evals));
        let t_infer = Instant::now();

        let run_body = || -> Result<_, String> {
            let sample_out = match hierarchy.sample_exact_budgeted(
                DEFAULT_SQUEEZE_BINS,
                n_chains,
                draws_per_chain,
                cfg.seed,
                parallel_chains,
                max_squeeze_evals,
            ) {
                Ok(out) => out,
                Err(err) => {
                    let extra_spent = match &err {
                        SqueezeError::BudgetExceeded { used_evals, .. } => *used_evals,
                        _ => (DEFAULT_SQUEEZE_BINS as u64).saturating_add(90),
                    };
                    return Ok(CollapsedCore1DAttempt::Fallback {
                        note: format!(
                            "1D collapsed-core squeeze rejection failed closed and fell back to Cascade: {err}"
                        ),
                        spent_evals: probe_evals.saturating_add(extra_spent),
                    });
                }
            };
            let mut red_chains = Vec::with_capacity(n_chains);
            for ch in &sample_out.draws {
                let mut r_ch = Vec::with_capacity(ch.len());
                for &(mu_opt, log_tau) in ch {
                    let mut q = vec![0.0_f64; spec.reduced_dim];
                    if let (Some(m), Some(mu_val)) = (spec.mu, mu_opt) {
                        q[m.u_idx] = mu_val;
                    }
                    q[spec.tau_u_idx] = log_tau;
                    r_ch.push(q);
                }
                red_chains.push(r_ch);
            }
            let t_recon = Instant::now();
            let flat_draws =
                self.reconstruct_chains_flat(&red_chains, cfg.seed, parallel_chains)?;
            let reconstruct_s = t_recon.elapsed().as_secs_f64();
            Ok(CollapsedCore1DAttempt::Completed(Box::new((
                sample_out,
                flat_draws,
                reconstruct_s,
            ))))
        };

        let attempt = if parallel_chains
            && let Some(k) = cfg.threads
            && k > 1
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(k)
                .build()
                .map_err(|e| format!("build rayon thread pool ({k}): {e}"))?;
            pool.install(run_body)?
        } else {
            run_body()?
        };

        let (sample_out, flat_draws, reconstruct_s) = match attempt {
            CollapsedCore1DAttempt::Completed(data) => *data,
            CollapsedCore1DAttempt::Fallback { note, spent_evals } => {
                return Ok(CollapsedCore1DAttempt::Fallback { note, spent_evals });
            }
        };

        let wall_time_s = t_infer.elapsed().as_secs_f64();
        let enc = sample_out.enclosure;
        let tel = sample_out.telemetry;
        let warmup_evals = probe_evals.saturating_add(tel.setup_evals);
        let total_evals = warmup_evals.saturating_add(tel.n_full_evals);
        let exact_norm = self.provenance == NormalizationProvenance::Exact;
        let (log_z, log_z_lb, log_z_ub, log_z_se, log_z_reliability) = if exact_norm {
            let se = 0.5 * (enc.log_z_ub - enc.log_z_lb).max(0.0);
            let rel = LogZReliability::from_mcse(se);
            (
                if rel.is_reliable() {
                    enc.log_z_point
                } else {
                    None
                },
                Some(enc.log_z_lb),
                Some(enc.log_z_ub),
                Some(se),
                Some(rel),
            )
        } else {
            (None, None, None, None, None)
        };
        let evals_source = "exact_1d_squeeze_rejection";
        let output_contract = if cfg.with_evidence && exact_norm {
            OutputContract::IntegralEstimate
        } else {
            OutputContract::IndependentBatch
        };
        let note = if exact_norm {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={} logZ_enclosure=[{:.6}, {:.6}] width={:.3e}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
                enc.log_z_lb,
                enc.log_z_ub,
                enc.width,
            )
        } else {
            format!(
                "Lean-backed 1D collapsed-core exact TV=0 squeeze rejection active: bins={} squeeze_acc={:.4} trials={} setup_evals={} full_evals={}",
                enc.n_bins,
                tel.squeeze_accept_rate,
                tel.n_trials,
                tel.setup_evals,
                tel.n_full_evals,
            )
        };
        let diag = CascadeDiagnostics {
            cascade_version: "0.9.0-squeeze-1d".to_owned(),
            output_contract,
            dim: spec.reduced_dim,
            kernel: Some(CascadeKernel::SqueezeRejection1D),
            whitebox_active: true,
            squeeze_rejection_active: true,
            squeeze_bins: enc.n_bins,
            squeeze_accept_rate: Some(tel.squeeze_accept_rate),
            log_z_lb,
            log_z_ub,
            n_divergent: 0,
            warmup_evals,
            sampling_evals: tel.n_full_evals,
            total_evals,
            max_evals: cfg.max_evals as u64,
            sampling_seconds: (wall_time_s - reconstruct_s).max(0.0),
            total_seconds: wall_time_s,
            n_chains,
            draws_per_chain,
            requested_draws_per_chain: draws_per_chain,
            notes: vec![note],
            ..CascadeDiagnostics::default()
        };

        let worker_diagnostics = self.build_worker_diagnostics(
            &diag,
            &WorkerDiagMeta {
                regime: self.regime.as_str(),
                optimize_level: plan.optimize,
                reduced_dim: spec.reduced_dim,
                constrained_dim: self.param_names.len(),
                passes_fired: &self.passes_fired,
                certificates_verified: self.certificates_verified,
                model_hash,
                n_faults: 0,
                compile_s: self.compile_s,
                reconstruct_s,
                log_z,
                log_z_lb,
                log_z_ub,
                log_z_se,
                log_z_reliability,
            },
            evals_source,
            None,
        )?;

        Ok(CollapsedCore1DAttempt::Completed(Box::new(
            NativeFlatRunResult {
                n_chains,
                draws_per_chain,
                constrained_dim: self.param_names.len(),
                flat_draws,
                log_weights: None,
                abstained: false,
                abstain_reason: None,
                worker_diagnostics,
                wall_time_s,
                reconstruct_s,
            },
        )))
    }

    fn build_worker_diagnostics(
        &self,
        diag: &CascadeDiagnostics,
        meta: &WorkerDiagMeta<'_>,
        evals_source: &str,
        abstain_reason: Option<&str>,
    ) -> Result<Value, String> {
        let mut val =
            serde_json::to_value(diag).map_err(|e| format!("serialize diagnostics: {e}"))?;
        let Some(obj) = val.as_object_mut() else {
            return Err("CascadeDiagnostics did not serialize to JSON object".to_owned());
        };
        obj.insert(
            "coordinate_space".to_owned(),
            Value::String("constrained".to_owned()),
        );
        obj.insert(
            "param_names".to_owned(),
            serde_json::to_value(&self.param_names).map_err(|e| e.to_string())?,
        );
        obj.insert("regime".to_owned(), Value::String(meta.regime.to_owned()));
        obj.insert(
            "access_contract".to_owned(),
            Value::String(self.regime.access_contract().to_owned()),
        );
        obj.insert(
            "evals_source".to_owned(),
            Value::String(evals_source.to_owned()),
        );
        obj.insert(
            "optimize_level".to_owned(),
            Value::from(meta.optimize_level),
        );
        obj.insert("reduced_dim".to_owned(), Value::from(meta.reduced_dim));
        obj.insert("original_dim".to_owned(), Value::from(self.unc_dim));
        obj.insert(
            "constrained_dim".to_owned(),
            Value::from(meta.constrained_dim),
        );
        obj.insert(
            "passes_fired".to_owned(),
            serde_json::to_value(meta.passes_fired).map_err(|e| e.to_string())?,
        );
        obj.insert(
            "certificates_verified".to_owned(),
            Value::from(meta.certificates_verified),
        );
        obj.insert(
            "model_hash".to_owned(),
            Value::String(meta.model_hash.to_owned()),
        );
        obj.insert("n_faults".to_owned(), Value::from(meta.n_faults));
        obj.insert("compile_s".to_owned(), Value::from(meta.compile_s));
        obj.insert("reconstruct_s".to_owned(), Value::from(meta.reconstruct_s));
        obj.insert(
            "normalization_provenance".to_owned(),
            Value::String(format!("{:?}", self.provenance)),
        );
        if let Some(lz) = meta.log_z {
            obj.insert("log_z".to_owned(), Value::from(lz));
        }
        if let Some(lb) = meta.log_z_lb {
            obj.insert("log_z_lb".to_owned(), Value::from(lb));
        }
        if let Some(ub) = meta.log_z_ub {
            obj.insert("log_z_ub".to_owned(), Value::from(ub));
        }
        if let Some(se) = meta.log_z_se {
            obj.insert("log_z_se".to_owned(), Value::from(se));
        }
        if let Some(rel) = meta.log_z_reliability {
            obj.insert(
                "log_z_reliability".to_owned(),
                Value::String(format!("{rel:?}")),
            );
        }
        if !self.import_warnings.is_empty() {
            obj.insert(
                "import_warnings".to_owned(),
                serde_json::to_value(&self.import_warnings).map_err(|e| e.to_string())?,
            );
        }
        if let Some(reason) = abstain_reason {
            obj.insert(
                "abstain_reason".to_owned(),
                Value::String(reason.to_owned()),
            );
        }
        // Mark whitebox_active true when either Layer-2 ModelGraph or Pass 2..5 compiler pass fired.
        let compiler_wb = meta.passes_fired.iter().any(|p| {
            p.starts_with("pass2:")
                || p.starts_with("pass3:")
                || p.starts_with("pass4:")
                || p.starts_with("pass5:")
        });
        obj.insert(
            "whitebox_active".to_owned(),
            Value::Bool(diag.whitebox_active || compiler_wb),
        );
        Ok(val)
    }

    fn extract_constrained_row(&self, draw: &numenomics_model::Draw) -> Result<Vec<f64>, String> {
        let mut row = Vec::with_capacity(self.output_slots.len());
        for slot in &self.output_slots {
            let vals = draw.values.get(&slot.var_name).ok_or_else(|| {
                format!(
                    "reconstructed draw missing parameter/emit `{}` (needed for `{}`)",
                    slot.var_name, slot.stan_name
                )
            })?;
            let &v = vals.get(slot.row_major_index).ok_or_else(|| {
                format!(
                    "reconstructed `{}` len {} out of bounds at index {} (shape {:?})",
                    slot.var_name,
                    vals.len(),
                    slot.row_major_index,
                    slot.shape
                )
            })?;
            if !v.is_finite() {
                return Err(format!(
                    "non-finite reconstructed value for `{}`: {v}",
                    slot.stan_name
                ));
            }
            row.push(v);
        }
        Ok(row)
    }

    fn extract_unconstrained_row(
        &self,
        q: &[f64],
        draw: &numenomics_model::Draw,
    ) -> Result<Vec<f64>, String> {
        let mut row = Vec::with_capacity(self.unc_dim);
        for slot in &self.unc_slots {
            if let Some((off, len)) = slot.surviving_q_range {
                row.extend_from_slice(&q[off..off + len]);
            } else {
                let vals = draw.values.get(&slot.var_name).ok_or_else(|| {
                    format!(
                        "reconstructed draw missing real-support parameter `{}`",
                        slot.var_name
                    )
                })?;
                if vals.len() != slot.expected_len {
                    return Err(format!(
                        "unconstrained slot `{}` len {} != expected {}",
                        slot.var_name,
                        vals.len(),
                        slot.expected_len
                    ));
                }
                row.extend_from_slice(vals);
            }
        }
        Ok(row)
    }
}

enum CollapsedCore1DAttempt<T> {
    Completed(Box<T>),
    Fallback { note: String, spent_evals: u64 },
}

struct WorkerDiagMeta<'a> {
    regime: &'a str,
    optimize_level: u8,
    reduced_dim: usize,
    constrained_dim: usize,
    passes_fired: &'a [String],
    certificates_verified: usize,
    model_hash: &'a str,
    n_faults: u64,
    compile_s: f64,
    reconstruct_s: f64,
    log_z: Option<f64>,
    log_z_lb: Option<f64>,
    log_z_ub: Option<f64>,
    log_z_se: Option<f64>,
    log_z_reliability: Option<LogZReliability>,
}

fn verify_all_plan_certificates(plan: &CompiledPlan) -> Result<usize, String> {
    plan.replay_certificates()
        .map(|steps| steps.len())
        .map_err(|e| format!("certificate replay failed: {e}"))
}

fn resolve_shape(
    model: &Model,
    dims: &[numenomics_model::DimId],
    data: &BoundData,
) -> Result<Vec<usize>, String> {
    let mut shape = Vec::with_capacity(dims.len());
    for &did in dims {
        let d = model
            .dim(did)
            .ok_or_else(|| format!("unknown dim {did:?}"))?;
        let n = match &d.size {
            Size::Static(n) => *n,
            Size::Dynamic(name) => *data
                .dim_sizes
                .get(name)
                .ok_or_else(|| format!("missing size for dynamic dimension `{name}`"))?,
        };
        shape.push(n);
    }
    Ok(shape)
}

fn push_stan_ordered_slots(
    var_name: &str,
    shape: &[usize],
    slots: &mut Vec<OutputSlot>,
    names: &mut Vec<String>,
) {
    match shape {
        [] => {
            slots.push(OutputSlot {
                var_name: var_name.to_owned(),
                shape: Vec::new(),
                row_major_index: 0,
                stan_name: var_name.to_owned(),
            });
            names.push(var_name.to_owned());
        }
        &[n] => {
            for i in 0..n {
                let stan_name = format!("{var_name}.{}", i + 1);
                slots.push(OutputSlot {
                    var_name: var_name.to_owned(),
                    shape: vec![n],
                    row_major_index: i,
                    stan_name: stan_name.clone(),
                });
                names.push(stan_name);
            }
        }
        &[rows, cols] => {
            // Stan flattens 2D matrices column-major (`var.1.1`, `var.2.1`, ..., `var.r.c`),
            // whereas `.num` stores tensors row-major (`row * cols + col`).
            for col in 0..cols {
                for row in 0..rows {
                    let stan_name = format!("{var_name}.{}.{}", row + 1, col + 1);
                    slots.push(OutputSlot {
                        var_name: var_name.to_owned(),
                        shape: vec![rows, cols],
                        row_major_index: row * cols + col,
                        stan_name: stan_name.clone(),
                    });
                    names.push(stan_name);
                }
            }
        }
        dims => {
            let total: usize = dims.iter().product();
            for flat in 0..total {
                let mut rem = flat;
                let mut coords = vec![0usize; dims.len()];
                for axis in (0..dims.len()).rev() {
                    coords[axis] = rem % dims[axis];
                    rem /= dims[axis];
                }
                let suffix: Vec<String> = coords.iter().map(|c| (c + 1).to_string()).collect();
                let stan_name = format!("{var_name}.{}", suffix.join("."));
                slots.push(OutputSlot {
                    var_name: var_name.to_owned(),
                    shape: dims.to_vec(),
                    row_major_index: flat,
                    stan_name: stan_name.clone(),
                });
                names.push(stan_name);
            }
        }
    }
}

fn build_output_slots(
    plan: &CompiledPlan,
    data: &BoundData,
    include_stan_tp: bool,
) -> Result<(Vec<OutputSlot>, Vec<String>), String> {
    let mut slots = Vec::new();
    let mut names = Vec::new();
    let mut seen_vars: BTreeSet<String> = BTreeSet::new();

    for var in &plan.model.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        let shape = resolve_shape(&plan.model, &var.ty.dims, data)?;
        push_stan_ordered_slots(&var.name, &shape, &mut slots, &mut names);
        seen_vars.insert(var.name.clone());
    }

    for emit in &plan.model.emits {
        if seen_vars.contains(&emit.name) {
            continue;
        }
        let shape = resolve_shape(&plan.model, &emit.ty.dims, data)?;
        push_stan_ordered_slots(&emit.name, &shape, &mut slots, &mut names);
        seen_vars.insert(emit.name.clone());
    }

    if include_stan_tp {
        for var in &plan.model.vars {
            if var.kind == VarKind::Deterministic
                && var.ty.dims.len() <= 1
                && !matches!(var.ty.support, Support::Spd(_))
                && !seen_vars.contains(&var.name)
            {
                let shape = resolve_shape(&plan.model, &var.ty.dims, data)?;
                push_stan_ordered_slots(&var.name, &shape, &mut slots, &mut names);
                seen_vars.insert(var.name.clone());
            }
        }
    }

    Ok((slots, names))
}

fn build_unconstrained_slots(
    posterior: &ReducedPosterior,
    data: &BoundData,
) -> Result<(Vec<UnconstrainedSlot>, usize), String> {
    let plan = posterior.plan();
    let surviving: BTreeMap<&str, (usize, usize)> = posterior
        .layout()
        .vars
        .iter()
        .map(|v| (v.name.as_str(), (v.offset, v.len)))
        .collect();

    let mut slots = Vec::new();
    let mut unc_dim = 0usize;
    for var in &plan.model.vars {
        if var.kind != VarKind::Param {
            continue;
        }
        // Discrete finite latents have no continuous unconstrained coordinates.
        if matches!(var.ty.support, Support::Finite(_)) {
            continue;
        }
        if let Some(&(off, len)) = surviving.get(var.name.as_str()) {
            slots.push(UnconstrainedSlot {
                var_name: var.name.clone(),
                surviving_q_range: Some((off, len)),
                expected_len: len,
            });
            unc_dim += len;
        } else {
            let shape = resolve_shape(&plan.model, &var.ty.dims, data)?;
            let len = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));
            slots.push(UnconstrainedSlot {
                var_name: var.name.clone(),
                surviving_q_range: None,
                expected_len: len,
            });
            unc_dim += len;
        }
    }
    Ok((slots, unc_dim))
}

/// Deterministic, domain-separated per-`(root_seed, chain_idx, draw_idx)` reconstruction seed.
fn draw_reconstruct_seed(root_seed: u64, chain_idx: usize, draw_idx: usize) -> u64 {
    let mut z = root_seed
        ^ (chain_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (draw_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Check `Target::log_density_hvp` against central finite differences of `log_density_grad`.
    fn assert_hvp_matches_central_fd(target: &ReducedPosteriorTarget, x: &[f64], v: &[f64]) {
        let d = target.dim();
        let mut hvp = vec![0.0; d];
        let lp_hvp = target
            .log_density_hvp(x, v, &mut hvp)
            .expect("expected exact AD HVP to be available");
        let mut grad = vec![0.0; d];
        let lp_grad = target.log_density_grad(x, &mut grad);
        assert!(
            (lp_hvp - lp_grad).abs() < 1e-10,
            "HVP logp {lp_hvp} != grad logp {lp_grad}"
        );

        let eps = 1e-6;
        let x_plus: Vec<f64> = x.iter().zip(v).map(|(&xi, &vi)| xi + eps * vi).collect();
        let x_minus: Vec<f64> = x.iter().zip(v).map(|(&xi, &vi)| xi - eps * vi).collect();
        let mut g_plus = vec![0.0; d];
        let mut g_minus = vec![0.0; d];
        let _ = target.log_density_grad(&x_plus, &mut g_plus);
        let _ = target.log_density_grad(&x_minus, &mut g_minus);
        let mut max_err = 0.0_f64;
        for i in 0..d {
            let fd = (g_plus[i] - g_minus[i]) / (2.0 * eps);
            let scale = 1.0 + fd.abs().max(hvp[i].abs());
            let err = (hvp[i] - fd).abs() / scale;
            max_err = max_err.max(err);
            assert!(
                err < 1e-6,
                "HVP mismatch at coord {i}: ad={} fd={} rel_err={err:e}",
                hvp[i],
                fd
            );
        }
        assert!(max_err < 1e-6);
    }

    fn salted_matrix_json(d: usize) -> (Value, Value, f64) {
        // Well-conditioned lower-triangular + small superdiagonal invertible matrix A.
        let mut a = vec![vec![0.0_f64; d]; d];
        for i in 0..d {
            a[i][i] = 1.2 + 0.05 * (i % 5) as f64;
            if i + 1 < d {
                a[i + 1][i] = 0.15 * if i % 2 == 0 { 1.0 } else { -1.0 };
                a[i][i + 1] = 0.07;
            }
        }
        let b: Vec<f64> = (0..d).map(|i| -0.25 + 0.1 * (i % 4) as f64).collect();
        let flat_a: Vec<f64> = a.iter().flatten().copied().collect();
        let peel = numenomics_ir::AffinePeel::new(flat_a, b.clone(), d, "u")
            .expect("salted test matrix must be invertible");
        (json!(a), json!(b), peel.log_abs_det_a)
    }

    #[test]
    fn native_hvp_matches_central_fd_on_salted_nonlinear_model() {
        let d = 6;
        let (a, b, log_det) = salted_matrix_json(d);
        let src = r"
model salted_funnel_test[seq D = 6, seq J = 4](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    y: real[J]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    mu = u[0]
    log_tau = u[1]
    tau = exp(log_tau)
    rho = tanh(mu)
    potential(z) += normal_lpdf(mu, 0.0, 2.0)
        + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
        + log1p_exp(-abs(rho))
        + log_abs_det_A
    plate j in J {
        theta_j = u[2 + j]
        potential(z) += normal_lpdf(theta_j, mu, tau)
            + normal_lpdf(y[j], theta_j, 0.8)
    }
}
";
        let data = json!({
            "A": a,
            "b": b,
            "log_abs_det_A": log_det,
            "y": [0.5, -0.4, 1.1, -0.2],
        });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("salted_funnel_test"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open salted_funnel_test");
        let target =
            ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
        let x = vec![0.15, -0.25, 0.4, -0.1, 0.3, -0.2];
        let v = vec![0.7, -0.3, 0.5, 0.2, -0.6, 0.4];
        assert_hvp_matches_central_fd(&target, &x, &v);

        // Non-finite input maps cleanly to -inf with zeroed HVP and increments fault counter.
        let mut hvp_bad = vec![1.0; d];
        let bad_x = vec![f64::NAN; d];
        assert_eq!(
            target.log_density_hvp(&bad_x, &v, &mut hvp_bad),
            Some(f64::NEG_INFINITY)
        );
        assert!(hvp_bad.iter().all(|&h| h == 0.0));
        assert_eq!(target.faults(), 1);
    }

    #[test]
    fn native_hvp_matches_central_fd_on_constrained_log_sum_exp_model() {
        let src = r"
model mix_test[seq N = 4](y: real[N]) {
    mu1: real ~ normal(-1.0, 2.0)
    mu2: real ~ normal(1.0, 2.0)
    sigma: positive ~ half_normal(1.5)
    w: unit ~ beta(2.0, 2.0)
    plate i in N {
        potential(mu1) += log_mix(w, normal_lpdf(y[i], mu1, sigma), normal_lpdf(y[i], mu2, sigma))
    }
}
";
        let data = json!({ "y": [-1.2, -0.7, 0.9, 1.4] });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("mix_test"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open mix_test");
        let mg = session.model_graph().expect("expected ModelGraph");
        assert!(mg.has_log_sum_exp, "log_mix must set has_log_sum_exp");
        assert!(mg.affine_peel.is_none());

        let target =
            ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
        let x = vec![-0.8, 0.9, -0.2, 0.3];
        let v = vec![0.5, -0.4, 0.6, -0.7];
        assert_hvp_matches_central_fd(&target, &x, &v);
    }

    #[test]
    fn native_model_graph_extracts_peel_funnels_schur_and_certifies_with_cascade() {
        let d = 10;
        let (a, b, log_det) = salted_matrix_json(d);
        let src = r"
model salted_hier_test[seq D = 10, seq J = 8](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    y: real[J]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    mu = u[0]
    log_tau = u[1]
    tau = exp(log_tau)
    potential(z) += normal_lpdf(mu, 0.0, 2.0)
        + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
        + log_abs_det_A
    plate j in J {
        potential(z) += normal_lpdf(u[2 + j], mu, tau)
            + select(y[j] > 0.0, -log1p_exp(-u[2 + j]), -log1p_exp(u[2 + j]))
    }
}
";
        let data = json!({
            "A": a,
            "b": b,
            "log_abs_det_A": log_det,
            "y": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("salted_hier_test"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open salted_hier_test");

        let mg = session
            .model_graph()
            .expect("FullNative must build ModelGraph");
        assert_eq!(mg.dim, d);
        assert!(mg.affine_peel.is_some(), "expected Pass 0 affine peel");
        assert!(mg.requires_affine_peel);
        assert_eq!(mg.funnel_edges.len(), 8, "expected 8 funnel edges");
        assert!(mg.funnel_edges.iter().all(|e| e.requires_affine_peel));
        assert!(
            mg.compile_peeled_density().is_some_and(|r| r.is_ok()),
            "peeled density must compile cleanly"
        );

        // Run Cascade end-to-end and verify 72-point oracle certification PASSES.
        let cfg = NativeRunConfig {
            seed: 42,
            n_chains: 2,
            draws_per_chain: 50,
            threads: Some(1),
            ..NativeRunConfig::default()
        };
        let res = session.run(&cfg).expect("cascade run");
        assert!(res.bench.completed);
        assert_eq!(
            res.worker_diagnostics.get("whitebox_affine_peeled"),
            Some(&Value::Bool(true)),
            "diagnostics: {}",
            res.worker_diagnostics
        );
        assert_eq!(
            res.worker_diagnostics.get("whitebox_funnel_edges"),
            Some(&Value::from(8)),
            "diagnostics: {}",
            res.worker_diagnostics
        );
        assert_eq!(
            res.worker_diagnostics.get("compiled_density_active"),
            Some(&Value::Bool(true)),
            "diagnostics: {}",
            res.worker_diagnostics
        );
        assert_eq!(
            res.worker_diagnostics.get("whitebox_active"),
            Some(&Value::Bool(true))
        );

        // BlackBox regime must NEVER attach a ModelGraph.
        let bb = NativeCascadeSession::open_num_source(
            src,
            Some("salted_hier_test"),
            &data,
            CascadeRegime::BlackBox,
        )
        .expect("open BlackBox");
        assert!(bb.model_graph().is_none());
    }

    #[test]
    fn native_model_graph_extracts_woodbury_and_funnels_on_salted_horseshoe_mini() {
        // Mini p > n regularized horseshoe: N = 4 < P = 6, D = 4 + 2*6 = 16.
        let d = 16;
        let (a, b, log_det) = salted_matrix_json(d);
        let src = r"
model mini_hs[seq D = 16, seq N = 4, seq P = 6](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    X: real[N, P],
    y: real[N]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    alpha = u[0]
    log_sigma = u[1]
    log_tau = u[2]
    log_c2 = u[3]
    sigma = exp(log_sigma)
    potential(z) += normal_lpdf(alpha, 0.0, 2.0)
        + normal_lpdf(sigma, 0.0, 1.0) + log(2.0) + log_sigma
        + normal_lpdf(log_tau, 0.0, 1.0)
        + normal_lpdf(log_c2, 0.0, 1.0)
        + log_abs_det_A
    beta = scan_all j in P init 0.0 with |_| { u[10 + j] }
    plate j in P {
        log_lam_j = u[4 + j]
        a_j = 2.0 * (log_tau + log_lam_j)
        lo_j = select(log_c2 < a_j, log_c2, a_j)
        log_s_j = 0.5 * (lo_j - log1p_exp(-abs(log_c2 - a_j)))
        s_j = exp(log_s_j)
        potential(z) += normal_lpdf(log_lam_j, 0.0, 1.0)
            + normal_lpdf(beta[j], 0.0, s_j)
    }
    mu = alpha + X @ beta
    plate i in N {
        potential(z) += normal_lpdf(y[i], mu[i], sigma)
    }
}
";
        let data = json!({
            "A": a,
            "b": b,
            "log_abs_det_A": log_det,
            "X": [
                [1.0, -0.5, 0.2, 0.3, -0.1, 0.4],
                [-0.3, 1.1, -0.4, 0.2, 0.5, -0.2],
                [0.2, 0.3, 0.9, -0.6, 0.1, 0.3],
                [-0.4, -0.2, 0.3, 1.0, -0.5, 0.2],
            ],
            "y": [0.8, -0.3, 0.5, -0.6],
        });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("mini_hs"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open mini_hs");
        let mg = session.model_graph().expect("expected ModelGraph");
        assert!(mg.affine_peel.is_some());
        assert_eq!(
            mg.funnel_edges.len(),
            6,
            "expected 6 horseshoe funnel edges"
        );
        assert!(
            !mg.woodbury_blocks.is_empty(),
            "expected Woodbury block for N=4 < P=6"
        );
        assert!(mg.woodbury_blocks.iter().all(|wb| wb.requires_affine_peel));
    }

    #[test]
    fn pass4_eliminated_model_skips_model_graph_and_falls_back_hvp_to_none() {
        let src = r"
model eight_schools_test[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_cauchy(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
}
";
        let data = json!({
            "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("eight_schools_test"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open eight_schools_test");
        assert!(
            session.posterior().has_pass34_eliminations(),
            "Pass 4 should eliminate theta"
        );
        assert!(
            session.model_graph().is_none(),
            "Pass 4 eliminated model must not attach Layer-2 ModelGraph"
        );
        let target =
            ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
        let x = vec![0.0; target.dim()];
        let v = vec![1.0; target.dim()];
        let mut hvp = vec![0.0; target.dim()];
        assert!(target.log_density_hvp(&x, &v, &mut hvp).is_none());
    }

    #[test]
    fn native_model_graph_handles_long_stateful_hmm_scan_without_dag_blowup() {
        let d = 5;
        let (a, b, log_det) = salted_matrix_json(d);
        let src = r"
fn lse2(a: real, b: real) -> real {
    m = select(a > b, a, b)
    m + log(exp(a - m) + exp(b - m))
}

model mini_hmm[seq D = 5, seq T = 60, seq K = 2](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    y: real[T]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    mu0 = u[0]
    mu1 = u[1]
    log_tau = u[2]
    tau = exp(log_tau)
    tr0 = u[3]
    tr1 = u[4]
    potential(z) += normal_lpdf(mu0, 0.0, 2.0)
        + normal_lpdf(mu1, 0.0, 2.0)
        + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
        + normal_lpdf(tr0, 0.0, tau)
        + normal_lpdf(tr1, 0.0, tau)
        + log_abs_det_A
    lse_tr = lse2(0.0, tr0)
    la00 = 0.0 - lse_tr
    la01 = tr0 - lse_tr
    lse_tr1 = lse2(tr1, 0.0)
    la10 = tr1 - lse_tr1
    la11 = 0.0 - lse_tr1
    init_a = scan_all k in K init 0.0 with |_| {
        select(k == 0, normal_lpdf(y[0], mu0, 1.0), normal_lpdf(y[0], mu1, 1.0))
    }
    final_a = scan t in T init init_a with |prev| {
        select(
            t == 0,
            prev,
            scan_all j in K init 0.0 with |_| {
                select(
                    j == 0,
                    normal_lpdf(y[t], mu0, 1.0) + lse2(prev[0] + la00, prev[1] + la10),
                    normal_lpdf(y[t], mu1, 1.0) + lse2(prev[0] + la01, prev[1] + la11)
                )
            }
        )
    }
    potential(z) += log_sum_exp(final_a)
}
";
        let y: Vec<f64> = (0..60)
            .map(|i| if i % 2 == 0 { -0.5 } else { 0.5 })
            .collect();
        let data = json!({
            "A": a,
            "b": b,
            "log_abs_det_A": log_det,
            "y": y,
        });
        let t0 = Instant::now();
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("mini_hmm"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open mini_hmm");
        assert!(
            t0.elapsed().as_secs_f64() < 5.0,
            "long stateful scan must lift quickly"
        );
        let mg = session.model_graph().expect("expected ModelGraph");
        assert!(mg.affine_peel.is_some());
        assert!(mg.has_log_sum_exp);
        assert_eq!(
            mg.funnel_edges.len(),
            2,
            "expected 2 transition funnel edges"
        );
        assert!(mg.compile_peeled_density().is_some_and(|r| r.is_ok()));

        let target =
            ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
        let x = vec![0.1, -0.2, -0.3, 0.4, -0.1];
        let v = vec![0.3, -0.4, 0.2, -0.5, 0.6];
        assert_hvp_matches_central_fd(&target, &x, &v);
    }

    #[test]
    fn native_hvp_matches_central_fd_on_truncated_normal_lccdf() {
        // Regression for P0: `trunc(0.0, _)` lowers through `NormalLccdf` (`ln(1 - Phi(-mu/sigma))`),
        // where `mu = 0.0` evaluates `NormalLccdf''(0.0) = -2/pi` (previously flipped to `+2/pi`).
        let src = r"
model trunc_normal_test[seq N = 4](y: real[N]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.5)
    plate i in N {
        observe y[i] ~ normal(mu, sigma) | trunc(0.0, _)
    }
}
";
        let data = json!({ "y": [0.4, 1.1, 0.8, 1.6] });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("trunc_normal_test"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open trunc_normal_test");
        let target =
            ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
        for (x, v) in [
            (vec![0.0, 0.0], vec![1.0, 0.0]),
            (vec![0.0, 0.2], vec![0.6, -0.5]),
            (vec![0.8, -0.3], vec![-0.4, 0.7]),
            (vec![-1.2, 0.1], vec![0.9, 0.3]),
        ] {
            assert_hvp_matches_central_fd(&target, &x, &v);
        }
    }

    #[test]
    fn native_model_graph_never_applies_whitebox_uncertified_on_unconstrained_normal_scale() {
        // Regression for P1-4 + Opus B.3: unconstrained scale `s: real` inside
        // `normal_lpdf(1.0, mu, s)` fails `CompiledDensity::compile(&mg.graph)`.
        // `from_lifted_factor_graph` must NEVER clone the oracle's own `source_density` for a
        // tautological self-audit: `density_audit_provenance(false)` must be `Unverified`,
        // `compile_density()` must return `Err`, and `require_certified_lift` must prevent any
        // white-box transform from activating under BOTH tiny and full budgets.
        let src = r"
model unc_scale_guard[seq J = 6](y: real[J]) {
    mu ~ normal(0.0, 2.0)
    log_tau ~ normal(0.0, 1.0)
    s ~ normal(1.0, 0.5)
    tau = exp(log_tau)
    potential(mu) += normal_lpdf(1.0, mu, s)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], 1.0)
    }
}
";
        let data = json!({ "y": [0.2, -0.3, 0.5, 0.1, -0.4, 0.6] });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("unc_scale_guard"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open unc_scale_guard");
        let mg = session.model_graph().expect("expected ModelGraph");
        assert_eq!(
            mg.density_audit_provenance(false),
            numenomics_ir::DensityAuditProvenance::Unverified,
            "uncompilable lifted graph must be explicitly Unverified (never tautologically cloned)"
        );
        assert!(
            mg.compile_density().is_err(),
            "uncompilable lifted graph must NOT silently substitute a cloned oracle density"
        );

        for (label, cfg) in [
            (
                "tiny budget",
                NativeRunConfig {
                    seed: 1,
                    max_evals: 20,
                    n_chains: 2,
                    draws_per_chain: 10,
                    threads: Some(1),
                    ..NativeRunConfig::default()
                },
            ),
            (
                "full budget",
                NativeRunConfig {
                    seed: 1,
                    max_evals: 0,
                    n_chains: 2,
                    draws_per_chain: 20,
                    threads: Some(1),
                    ..NativeRunConfig::default()
                },
            ),
        ] {
            let res = session.run(&cfg).expect(label);
            assert_eq!(
                res.worker_diagnostics.get("compiled_density_active"),
                Some(&Value::Bool(false)),
                "{label}: unverified graph must not claim compiled_density_active: {}",
                res.worker_diagnostics
            );
            assert_eq!(
                res.worker_diagnostics.get("whitebox_active"),
                Some(&Value::Bool(false)),
                "{label}: whitebox must NEVER activate without passing non-tautological audit: {}",
                res.worker_diagnostics
            );
            assert_eq!(
                res.worker_diagnostics.get("whitebox_funnel_edges"),
                Some(&Value::from(0)),
                "{label}: uncertified funnel edges must not activate: {}",
                res.worker_diagnostics
            );
        }
    }

    #[test]
    fn native_model_graph_never_drops_opaque_ode_deps_for_false_schur() {
        // Regression for P1-5: an ODE solution indexed inside `mv_normal_lpdf` previously failed
        // `gather_tensor` and had its `Err` swallowed by `if let Ok(...)`, dropping the entire
        // likelihood from `FactorGraph` and falsely certifying a Schur block over `off`.
        let src = r"
model ode_mv_guard[seq N = 4, seq S = 2, seq P = 4](
    ts: real[N],
    y: real[N],
    C: spd[N]
) {
    theta: positive[P] ~ half_normal(1.0)
    z_init: positive[S] ~ half_normal(2.0)
    off: real[N] ~ normal(0.0, 1.0)
    sol = ode_rk45_lotka_volterra(z_init, 0.0, ts, theta)
    potential(off) += mv_normal_lpdf(y, scan_all t in N init 0.0 with |_| { sol[t, 0] + off[t] }, C)
}
";
        let data = json!({
            "ts": [0.25, 0.5, 0.75, 1.0],
            "y": [1.0, 1.1, 0.9, 1.2],
            "C": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        });
        let session = NativeCascadeSession::open_num_source(
            src,
            Some("ode_mv_guard"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open ode_mv_guard");
        if let Some(mg) = session.model_graph() {
            assert!(
                mg.schur_blocks.is_empty(),
                "must NEVER certify a false Schur block when an opaque ODE likelihood touches `off`: {:?}",
                mg.schur_blocks
            );
            assert!(
                mg.woodbury_blocks.is_empty(),
                "must NEVER certify a false Woodbury block when an opaque ODE likelihood touches `off`"
            );
        }
    }

    #[test]
    #[allow(clippy::cast_possible_wrap)]
    fn friends_dyadic_network_activates_all_182_funnel_edges_end_to_end() {
        // Regression for Opus review Finding 1 on #296: `friends_dyadic_network` averages ~66
        // nodes/factor (> `MAX_NODES_PER_FACTOR = 64`), yet `CompiledDensity::compile(&mg.graph)`
        // succeeds and certifies cleanly. Both `FullNative` (`from_lifted_factor_graph`) and
        // `ModelGraph::from_stan_mir` under `require_certified_lift = true` MUST keep ALL 182
        // funnel edges ACTIVE during Cascade execution (`whitebox_funnel_edges == 182`).
        const DYADIC_NUM: &str =
            include_str!("../../numenomics-passes/tests/fixtures/friends_dyadic_network.num");
        const DYADIC_MIR: &str =
            include_str!("../../numenomics-passes/tests/fixtures/friends_dyadic_network.mir");
        const H: usize = 13;
        const K: usize = H * (H - 1) / 2;
        const D: usize = 6 + 2 * H + 2 * K;

        let mut a_rows = vec![vec![0.0_f64; D]; D];
        for i in 0..D {
            a_rows[i][i] = 1.2 + 0.05 * (i % 5) as f64;
            if i + 1 < D {
                a_rows[i + 1][i] = 0.15;
                a_rows[i][i + 1] = 0.07;
            }
        }
        let b: Vec<f64> = (0..D).map(|i| -0.25 + 0.1 * (i % 4) as f64).collect();
        let flat_a: Vec<f64> = a_rows.iter().flatten().copied().collect();
        let log_det = numenomics_ir::AffinePeel::new(flat_a, b.clone(), D, "u")
            .expect("invertible")
            .log_abs_det_a;
        let (hh_a, hh_b): (Vec<i64>, Vec<i64>) = (1..=H as i64)
            .flat_map(|i| (i + 1..=H as i64).map(move |j| (i, j)))
            .unzip();
        let y_ab: Vec<i64> = (0..K as i64).map(|k| (k * 7) % 5).collect();
        let y_ba: Vec<i64> = (0..K as i64).map(|k| (k * 3) % 4).collect();

        let data = json!({
            "D": D,
            "H": H,
            "K": K,
            "A": a_rows,
            "b": b,
            "log_abs_det_A": log_det,
            "hh_a": hh_a,
            "hh_b": hh_b,
            "y_ab": y_ab,
            "y_ba": y_ba,
        });

        // 1. Native `.num` path via `NativeCascadeSession::open_num_source` (FullNative).
        let session = NativeCascadeSession::open_num_source(
            DYADIC_NUM,
            Some("friends_dyadic_network"),
            &data,
            CascadeRegime::FullNative,
        )
        .expect("open friends_dyadic_network");
        let mg = session.model_graph().expect("expected ModelGraph");
        assert_eq!(mg.funnel_edges.len(), 182);
        assert_eq!(
            mg.density_audit_provenance(true),
            numenomics_ir::DensityAuditProvenance::DirectFromGraph,
            "peeled graph compiles cleanly and must report DirectFromGraph regardless of node count heuristic"
        );
        let cfg = NativeRunConfig {
            seed: 7,
            n_chains: 1,
            draws_per_chain: 4,
            max_evals: 0,
            threads: Some(1),
            ..NativeRunConfig::default()
        };
        let res = session
            .run(&cfg)
            .expect("native friends_dyadic_network run");
        assert_eq!(
            res.worker_diagnostics.get("compiled_density_active"),
            Some(&Value::Bool(true)),
            "expected compiled density active: {}",
            res.worker_diagnostics
        );
        assert_eq!(
            res.worker_diagnostics.get("whitebox_funnel_edges"),
            Some(&Value::from(182)),
            "expected ALL 182 active funnel edges in FullNative Cascade run: {}",
            res.worker_diagnostics
        );

        // 2. Stan MIR path (`ModelGraph::from_stan_mir`, where `!compiles_well(&mg.graph)`
        //    selects `lift_density_peeled`) under `require_certified_lift = true`.
        let stan_mg =
            ModelGraph::from_stan_mir(DYADIC_MIR, None, &data.to_string()).expect("Stan MIR lift");
        assert_eq!(stan_mg.funnel_edges.len(), 182);
        let oracle =
            ReducedPosteriorTarget::new(Arc::clone(session.posterior()), session.provenance());
        let cascade_cfg = CascadeConfig {
            seed: 7,
            n_chains: 1,
            draws_per_chain: 4,
            max_evals: 0,
            parallel_chains: false,
            require_certified_lift: true,
            ..CascadeConfig::default()
        };
        let stan_out = run_cascade_with_model(&oracle, Some(&stan_mg), &cascade_cfg);
        assert!(
            stan_out.diagnostics.compiled_density_active,
            "Stan MIR compiled density must certify: {:?}",
            stan_out.diagnostics.notes
        );
        assert_eq!(
            stan_out.diagnostics.whitebox_funnel_edges, 182,
            "Stan MIR under require_certified_lift must keep ALL 182 active funnel edges: {:?}",
            stan_out.diagnostics.notes
        );
    }

    #[test]
    fn stochastic_volatility_native_and_ported_activate_sv_tridiag_transport() {
        let num_src = r"
model stochastic_volatility[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
        let stan_src = r"
data {
  int<lower=2> T;
  vector[T] y;
}
parameters {
  real mu;
  real<lower=0, upper=1> phi_unit;
  real<lower=0> sigma;
  vector[T] h_std;
}
transformed parameters {
  real phi = 2 * phi_unit - 1;
  vector[T] h;
  h[1] = mu + h_std[1] * sigma / sqrt(4 * phi_unit * (1 - phi_unit));
  for (t in 2:T) {
    h[t] = mu + phi * (h[t - 1] - mu) + h_std[t] * sigma;
  }
}
model {
  mu ~ normal(0, 2);
  phi_unit ~ beta(18, 2);
  sigma ~ exponential(2);
  h_std ~ std_normal();
  y ~ normal(0, exp(0.5 * h));
}
";
        let data_val: Value = serde_json::from_str(
            r#"{"T":16,"y":[0.42,-0.88,-0.13,0.59,0.25,-0.02,0.14,-0.84,2.14,-3.96,-0.52,0.75,0.88,0.38,-0.18,0.31]}"#,
        )
        .expect("parse data json");
        let run_cfg = NativeRunConfig {
            seed: 0,
            n_chains: 2,
            draws_per_chain: 100,
            parallel_chains: Some(false),
            ..NativeRunConfig::default()
        };

        let native = NativeCascadeSession::open_num_source(
            num_src,
            None,
            &data_val,
            CascadeRegime::FullNative,
        )
        .expect("open native SV");
        let mg_native = native.model_graph().expect("native SV ModelGraph");
        assert!(
            mg_native.sv_tridiag_transport.is_some(),
            "native SV must detect sv_tridiag_transport"
        );
        let res_native = native.run(&run_cfg).expect("native SV run");
        assert!(res_native.bench.completed);
        assert_eq!(res_native.bench.n_divergences, 0);
        assert_eq!(
            res_native
                .worker_diagnostics
                .get("whitebox_sv_transport_active"),
            Some(&Value::Bool(true)),
            "expected whitebox_sv_transport_active in native run: {}",
            res_native.worker_diagnostics
        );

        let ported = NativeCascadeSession::open_stan_import_source(
            stan_src,
            "stochastic_volatility",
            &data_val,
            &[],
        )
        .expect("open ported SV");
        let mg_ported = ported.model_graph().expect("ported SV ModelGraph");
        assert!(
            mg_ported.sv_tridiag_transport.is_some(),
            "ported SV must detect sv_tridiag_transport"
        );
        let res_ported = ported.run(&run_cfg).expect("ported SV run");
        assert!(res_ported.bench.completed);
        assert_eq!(res_ported.bench.n_divergences, 0);
        assert_eq!(
            res_ported
                .worker_diagnostics
                .get("whitebox_sv_transport_active"),
            Some(&Value::Bool(true)),
            "expected whitebox_sv_transport_active in ported run: {}",
            res_ported.worker_diagnostics
        );
    }

    #[test]
    fn sv_transport_signed_sigma_activates_natively_without_divergences() {
        let data_val: Value = serde_json::from_str(
            r#"{"T":16,"y":[0.42,-0.88,-0.13,0.59,0.25,-0.02,0.14,-0.84,2.14,-3.96,-0.52,0.75,0.88,0.38,-0.18,0.31]}"#,
        )
        .expect("parse data json");

        // Sign-unconstrained sigma = 0.5 + s_raw activates non-centered SV transport cleanly
        // without truncating sigma < 0.
        let signed_sigma_src = r"
model sv_signed_sigma[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    s_raw ~ normal(0, 1)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    sigma = 0.5 + s_raw
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
        let signed_sess = NativeCascadeSession::open_num_source(
            signed_sigma_src,
            None,
            &data_val,
            CascadeRegime::FullNative,
        )
        .expect("open signed-sigma SV");
        let mg_signed = signed_sess.model_graph().expect("signed SV ModelGraph");
        assert!(
            mg_signed.sv_tridiag_transport.is_some(),
            "non-centered SV with sign-unconstrained sigma must detect sv_tridiag_transport"
        );
        let run_cfg = NativeRunConfig {
            seed: 3,
            n_chains: 4,
            draws_per_chain: 250,
            parallel_chains: Some(false),
            ..NativeRunConfig::default()
        };
        let res_signed = signed_sess.run(&run_cfg).expect("signed SV run");
        assert!(res_signed.bench.completed);
        assert_eq!(res_signed.bench.n_divergences, 0);
        assert_eq!(
            res_signed
                .worker_diagnostics
                .get("whitebox_sv_transport_active"),
            Some(&Value::Bool(true)),
            "expected whitebox_sv_transport_active in signed-sigma run: {}",
            res_signed.worker_diagnostics
        );
    }

    #[test]
    fn sv_transport_declines_unconstrained_phi_and_late_onset_multipliers() {
        let data_val: Value = serde_json::from_str(
            r#"{"T":16,"y":[0.42,-0.88,-0.13,0.59,0.25,-0.02,0.14,-0.84,2.14,-3.96,-0.52,0.75,0.88,0.38,-0.18,0.31]}"#,
        )
        .expect("parse data json");

        // 1. Unconstrained phi with sqrt(abs(1 - phi * phi)) MUST decline SV transport so
        //    |phi| >= 1 posterior support is never silently truncated.
        let unconstrained_phi_src = r"
model sv_unconstrained_phi[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi ~ normal(0, 1)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    h0 = mu + h_std[0] * sigma / sqrt(abs(1 - phi * phi))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
        let unconst_sess = NativeCascadeSession::open_num_source(
            unconstrained_phi_src,
            None,
            &data_val,
            CascadeRegime::FullNative,
        )
        .expect("open unconstrained-phi SV");
        let mg_unconst = unconst_sess
            .model_graph()
            .expect("unconstrained-phi ModelGraph");
        assert!(
            mg_unconst.sv_tridiag_transport.is_none(),
            "unconstrained phi with sqrt(abs(1 - phi*phi)) must decline sv_tridiag_transport"
        );

        // 2. Late-onset time-varying recurrence multiplier at t >= 5 MUST decline SV transport.
        let late_recurrence_src = r"
model sv_late_recurrence[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(
            t == 0,
            h0,
            mu + phi * (prev - mu) + h_std[t] * sigma * select(t >= 5, 2.0, 1.0)
        )
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
        let late_rec_sess = NativeCascadeSession::open_num_source(
            late_recurrence_src,
            None,
            &data_val,
            CascadeRegime::FullNative,
        )
        .expect("open late-recurrence SV");
        let mg_late_rec = late_rec_sess
            .model_graph()
            .expect("late-recurrence ModelGraph");
        assert!(
            mg_late_rec.sv_tridiag_transport.is_none(),
            "late-onset recurrence multiplier at t >= 5 must decline sv_tridiag_transport"
        );

        // 3. Late-onset observation SD multiplier at t >= 5 MUST decline SV transport.
        let late_obs_src = r"
model sv_late_obs[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, select(t >= 5, 2.0, 1.0) * exp(0.5 * h[t]))
    }
}
";
        let late_obs_sess = NativeCascadeSession::open_num_source(
            late_obs_src,
            None,
            &data_val,
            CascadeRegime::FullNative,
        )
        .expect("open late-obs SV");
        let mg_late_obs = late_obs_sess.model_graph().expect("late-obs ModelGraph");
        assert!(
            mg_late_obs.sv_tridiag_transport.is_none(),
            "late-onset observation multiplier at t >= 5 must decline sv_tridiag_transport"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn bym2_guarded_transport_activates_in_native_and_ported_stan_without_divergences() {
        // Connected 5x5 irregular planar graph (25 regions -> 53D, well inside sd(log sigma) <= 0.25).
        let rows = 5usize;
        let cols = 5usize;
        let n = rows * cols;
        let mut node1_0 = Vec::new();
        let mut node2_0 = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                if c + 1 < cols {
                    node1_0.push(u);
                    node2_0.push(u + 1);
                }
                if r + 1 < rows {
                    node1_0.push(u);
                    node2_0.push(u + cols);
                }
                if r + 1 < rows && c + 1 < cols && (r + c) % 2 == 0 {
                    node1_0.push(u);
                    node2_0.push(u + cols + 1);
                }
            }
        }
        let n_edges = node1_0.len();
        let node1_1: Vec<usize> = node1_0.iter().map(|&x| x + 1).collect();
        let node2_1: Vec<usize> = node2_0.iter().map(|&x| x + 1).collect();
        let y_vals: Vec<i64> = (0..n)
            .map(|i| {
                let r = (i / cols) as f64;
                let c = (i % cols) as f64;
                let eta = (25.0_f64).ln()
                    + 0.55 * (r * 0.7).cos() * (c * 0.8 + 0.3).sin()
                    + 0.25 * if i % 3 == 0 { 1.0 } else { -0.5 };
                eta.exp().round().max(1.0) as i64
            })
            .collect();
        let e_vals: Vec<f64> = (0..n).map(|i| 20.0 + ((i * 7) % 15) as f64).collect();

        let stan_data = serde_json::json!({
            "N": n,
            "N_edges": n_edges,
            "node1": node1_1,
            "node2": node2_1,
            "y": y_vals,
            "E": e_vals,
            "scaling_factor": 0.65,
        });
        let native_data = serde_json::json!({
            "N": n,
            "N_edges": n_edges,
            "node1": node1_0,
            "node2": node2_0,
            "y": y_vals,
            "E": e_vals,
            "scaling_factor": 0.65,
        });

        let stan_src = r"
data {
  int<lower=0> N;
  int<lower=0> N_edges;
  array[N_edges] int<lower=1, upper=N> node1;
  array[N_edges] int<lower=1, upper=N> node2;
  array[N] int<lower=0> y;
  vector<lower=0>[N] E;
  real<lower=0> scaling_factor;
}
transformed data {
  vector[N] log_E = log(E);
}
parameters {
  real beta0;
  real<lower=0> sigma;
  real<lower=0, upper=1> rho;
  vector[N] theta;
  vector[N] phi;
}
transformed parameters {
  vector[N] convolved_re = sqrt(1 - rho) * theta + sqrt(rho / scaling_factor) * phi;
}
model {
  y ~ poisson_log(log_E + beta0 + convolved_re * sigma);
  target += -0.5 * dot_self(phi[node1] - phi[node2]);
  beta0 ~ normal(0, 1);
  theta ~ normal(0, 1);
  sigma ~ normal(0, 1);
  rho ~ beta(0.5, 0.5);
  sum(phi) ~ normal(0, 0.001 * N);
}
";
        let num_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model spatial_counts[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    intercept ~ normal(0, 1)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 25)
    eta = log_E + intercept + scale * (sqrt(1 - mix) * iid + sqrt(mix / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";

        let run_cfg = NativeRunConfig {
            seed: 7,
            n_chains: 2,
            draws_per_chain: 150,
            parallel_chains: Some(false),
            ..NativeRunConfig::default()
        };

        let native = NativeCascadeSession::open_num_source(
            num_src,
            None,
            &native_data,
            CascadeRegime::FullNative,
        )
        .expect("open native BYM2");
        let mg_native = native.model_graph().expect("native BYM2 ModelGraph");
        assert!(
            mg_native.bym2_guarded_transport.is_some(),
            "native BYM2 with arbitrary variable names must detect bym2_guarded_transport"
        );
        let res_native = native.run(&run_cfg).expect("native BYM2 run");
        assert!(res_native.bench.completed);
        assert_eq!(res_native.bench.n_divergences, 0);
        assert_eq!(
            res_native
                .worker_diagnostics
                .get("whitebox_bym2_transport_active"),
            Some(&Value::Bool(true)),
            "expected whitebox_bym2_transport_active in native run: {}",
            res_native.worker_diagnostics
        );

        let ported = NativeCascadeSession::open_stan_import_source(
            stan_src,
            "bym2_offset_only",
            &stan_data,
            &[],
        )
        .expect("open ported BYM2");
        let mg_ported = ported.model_graph().expect("ported BYM2 ModelGraph");
        assert!(
            mg_ported.bym2_guarded_transport.is_some(),
            "ported Stan bym2_offset_only must detect bym2_guarded_transport"
        );
        let res_ported = ported.run(&run_cfg).expect("ported BYM2 run");
        assert!(res_ported.bench.completed);
        assert_eq!(res_ported.bench.n_divergences, 0);
        assert_eq!(
            res_ported
                .worker_diagnostics
                .get("whitebox_bym2_transport_active"),
            Some(&Value::Bool(true)),
            "expected whitebox_bym2_transport_active in ported run: {}",
            res_ported.worker_diagnostics
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bym2_guarded_detector_declines_unproved_rho_and_non_icar_graph() {
        let native_data: Value = serde_json::from_str(
            r#"{
                "N": 9,
                "N_edges": 14,
                "node1": [0, 1, 3, 4, 6, 7, 0, 1, 2, 3, 4, 5, 0, 4],
                "node2": [1, 2, 4, 5, 7, 8, 3, 4, 5, 6, 7, 8, 4, 8],
                "y": [42, 31, 18, 55, 29, 14, 71, 46, 22],
                "E": [25.0, 22.0, 20.0, 28.0, 24.0, 19.0, 30.0, 26.0, 21.0],
                "scaling_factor": 0.65
            }"#,
        )
        .expect("parse data");

        // 1. Unconstrained rho (no `(0, 1)` proof) MUST decline.
        let unproved_rho_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model bad_rho[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    beta0 ~ normal(0, 1)
    sigma: positive ~ half_normal(1)
    rho ~ normal(0.5, 0.1)
    theta: real[N] ~ normal(0, 1)
    phi: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(phi), 0.001 * 9)
    eta = log_E + beta0 + sigma * (sqrt(abs(1 - rho)) * theta + sqrt(abs(rho) / scaling_factor) * phi)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
        let sess1 = NativeCascadeSession::open_num_source(
            unproved_rho_src,
            None,
            &native_data,
            CascadeRegime::FullNative,
        )
        .expect("open bad_rho");
        assert!(
            sess1
                .model_graph()
                .and_then(|mg| mg.bym2_guarded_transport.as_ref())
                .is_none(),
            "unproved rho bounds must decline bym2_guarded_transport"
        );

        // 2. Non-ICAR graph potential (`phi[node1] + phi[node2]` instead of difference) MUST decline.
        let non_icar_src = r"
dist non_icar_pot(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] + phi[node2])^2)
}

model non_icar[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    beta0 ~ normal(0, 1)
    sigma: positive ~ half_normal(1)
    rho: unit ~ beta(0.5, 0.5)
    theta: real[N] ~ normal(0, 1)
    phi: real[N] ~ non_icar_pot(node1, node2)
    observe 0.0 ~ normal(sum(phi), 0.001 * 9)
    eta = log_E + beta0 + sigma * (sqrt(1 - rho) * theta + sqrt(rho / scaling_factor) * phi)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
        let sess2 = NativeCascadeSession::open_num_source(
            non_icar_src,
            None,
            &native_data,
            CascadeRegime::FullNative,
        )
        .expect("open non_icar");
        assert!(
            sess2
                .model_graph()
                .and_then(|mg| mg.bym2_guarded_transport.as_ref())
                .is_none(),
            "non-ICAR potential must decline bym2_guarded_transport"
        );

        // 3. Coupled intercept (`intercept + 0.001 * mix`, yielding `beta0_coord = None` and
        //    `rho_logit_coord = None`) MUST decline cleanly so unwarped / coupled models cannot
        //    bypass the pilot gate or trigger `sigmoid(z) == 1.0` support truncation.
        let coupled_intercept_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model coupled_beta0[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    intercept ~ normal(0, 1)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 9)
    eta = log_E + (intercept + 0.001 * mix) + scale * (sqrt(1 - mix) * iid + sqrt(mix / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
        let sess3 = NativeCascadeSession::open_num_source(
            coupled_intercept_src,
            None,
            &native_data,
            CascadeRegime::FullNative,
        )
        .expect("open coupled_beta0");
        assert!(
            sess3
                .model_graph()
                .and_then(|mg| mg.bym2_guarded_transport.as_ref())
                .is_none(),
            "coupled intercept (`intercept + 0.001 * mix`) must decline bym2_guarded_transport"
        );

        // 4. Zero-intercept BYM2 (`beta0_coord = None`) MUST decline cleanly.
        let no_intercept_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model no_beta0[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 9)
    eta = log_E + scale * (sqrt(1 - mix) * iid + sqrt(mix / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
        let sess4 = NativeCascadeSession::open_num_source(
            no_intercept_src,
            None,
            &native_data,
            CascadeRegime::FullNative,
        )
        .expect("open no_beta0");
        assert!(
            sess4
                .model_graph()
                .and_then(|mg| mg.bym2_guarded_transport.as_ref())
                .is_none(),
            "zero-intercept BYM2 (`beta0_coord = None`) must decline bym2_guarded_transport"
        );

        // 5. Proved `(0, 1)` rho expression that is NOT a direct single logit coordinate
        //    (`rho_logit_coord = None`, e.g. `rho = 0.1 + 0.8 * mix`) MUST decline cleanly.
        let non_direct_rho_src = r"
dist icar_laplacian(node1: index[N][N_edges], node2: index[N][N_edges]) |phi| {
    return -0.5 * sum((phi[node1] - phi[node2])^2)
}

model non_direct_rho[N, N_edges](
    node1: index[N][N_edges],
    node2: index[N][N_edges],
    y: int[N],
    E: positive[N],
    scaling_factor: positive,
) {
    log_E = log(E)
    intercept ~ normal(0, 1)
    scale: positive ~ half_normal(1)
    mix: unit ~ beta(0.5, 0.5)
    rho_scaled = 0.1 + 0.8 * mix
    iid: real[N] ~ normal(0, 1)
    spatial: real[N] ~ icar_laplacian(node1, node2)
    observe 0.0 ~ normal(sum(spatial), 0.001 * 9)
    eta = log_E + intercept + scale * (sqrt(1 - rho_scaled) * iid + sqrt(rho_scaled / scaling_factor) * spatial)
    plate i in N {
        observe y[i] ~ poisson_log(eta[i])
    }
}
";
        let sess5 = NativeCascadeSession::open_num_source(
            non_direct_rho_src,
            None,
            &native_data,
            CascadeRegime::FullNative,
        )
        .expect("open non_direct_rho");
        assert!(
            sess5
                .model_graph()
                .and_then(|mg| mg.bym2_guarded_transport.as_ref())
                .is_none(),
            "non-direct rho expression (`rho_logit_coord = None`) must decline bym2_guarded_transport"
        );
    }

    #[test]
    fn audit_provenance_rejects_partial_prior_arguments_and_wrappers() {
        let audit_src = |src: &str, name: &str| {
            let model = compile_source(src, &ModuleRegistry::new(), Some(name))
                .unwrap_or_else(|e| panic!("compile {name}: {e:?}"));
            audit_normalization_provenance(&model, false)
        };

        // Regression #329: partial location `log(x)` on unconstrained `x: real` cuts prior mass
        // to 1/2 (biasing log Z by ln 2) and must be Unknown.
        assert_eq!(
            audit_src(
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(log(x), 1.0) }",
                "m"
            ),
            NormalizationProvenance::Unknown,
            "normal(log(x), 1) with x: real must NOT be certified Exact"
        );

        // Regression #329: `exp(log(x))` / `softplus(log(x))` on unconstrained `x: real` must NOT
        // treat `exp`/`softplus` as unconditionally positive without checking the inner argument.
        assert_eq!(
            audit_src(
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(0.0, exp(log(x))) }",
                "m"
            ),
            NormalizationProvenance::Unknown,
            "normal(0, exp(log(x))) with x: real must NOT be certified Exact"
        );
        assert_eq!(
            audit_src(
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(0.0, softplus(log(x))) }",
                "m"
            ),
            NormalizationProvenance::Unknown,
            "normal(0, softplus(log(x))) with x: real must NOT be certified Exact"
        );

        // Other partial ops on unconstrained `x: real`: sqrt, division, logit, log1p, lgamma,
        // non-integer pow, and deterministic indirection.
        for (label, src) in [
            (
                "sqrt(real)",
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(sqrt(x), 1.0) }",
            ),
            (
                "div by real",
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(1.0 / x, 1.0) }",
            ),
            (
                "logit(real)",
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(logit(x), 1.0) }",
            ),
            (
                "log1p(real)",
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(log1p(x), 1.0) }",
            ),
            (
                "lgamma(real)",
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(lgamma(x), 1.0) }",
            ),
            (
                "real^1.5",
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(x ^ 1.5, 1.0) }",
            ),
            (
                "det indirection",
                "model m { x ~ normal(0.0, 1.0)\n m_loc = log(x)\n y ~ normal(m_loc, 1.0) }",
            ),
        ] {
            assert_eq!(
                audit_src(src, "m"),
                NormalizationProvenance::Unknown,
                "{label} must NOT be certified Exact"
            );
        }

        // Valid total priors must remain Exact.
        for (label, src) in [
            (
                "normal(log(positive), 1)",
                "model m { x: positive ~ half_normal(1.0)\n y ~ normal(log(x), 1.0) }",
            ),
            (
                "normal(0, exp(log(positive)))",
                "model m { x: positive ~ half_normal(1.0)\n y ~ normal(0.0, exp(log(x))) }",
            ),
            (
                "normal(sqrt(positive), 1 / positive)",
                "model m { x: positive ~ half_normal(1.0)\n y ~ normal(sqrt(x), 1.0 / x) }",
            ),
            (
                "normal(sqrt(x^2), 1 / (x^2 + 1))",
                "model m { x ~ normal(0.0, 1.0)\n y ~ normal(sqrt(x ^ 2), 1.0 / (x ^ 2 + 1.0)) }",
            ),
            (
                "normal(logit(unit), 1)",
                "model m { p: unit ~ beta(2.0, 2.0)\n y ~ normal(logit(p), 1.0) }",
            ),
            (
                "normal(log1p(positive), 1)",
                "model m { x: positive ~ half_normal(1.0)\n y ~ normal(log1p(x), 1.0) }",
            ),
        ] {
            assert_eq!(
                audit_src(src, "m"),
                NormalizationProvenance::Exact,
                "valid total prior `{label}` should remain Exact"
            );
        }
    }

    #[test]
    fn audit_provenance_rejects_partial_support_bound() {
        use numenomics_model::{FactorRole, Literal, MapOp, SourceSpan, Stage, Ty};

        // Partial support bound `Lower(log(x))` with `x: real` on Model IR -> Unknown.
        let mut m = Model::new("partial_bound", None, SourceSpan::SYNTHETIC);
        let x = m.add_var(
            "x",
            VarKind::Param,
            Ty::scalar_real(Stage::Param),
            None,
            SourceSpan::SYNTHETIC,
        );
        let x_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let log_x = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Log,
                args: vec![x_ref],
            },
            SourceSpan::SYNTHETIC,
        );
        let zero = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let y = m.add_var(
            "y",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: Vec::new(),
                support: Support::Lower(log_x),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let y_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(y),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: x_ref,
                args: vec![zero, one],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::HalfNormal,
                value: y_ref,
                args: vec![one],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        assert_eq!(
            audit_normalization_provenance(&m, false),
            NormalizationProvenance::Unknown
        );
    }

    #[test]
    fn audit_provenance_rejects_sigmoid_of_partial_arg() {
        use numenomics_model::{DimKind, FactorRole, Literal, MapOp, SourceSpan, Stage, Ty};

        // `z: finite[2] ~ bernoulli(sigmoid(log(x)))` with `x: real` -> Unknown.
        let mut m = Model::new("sigmoid_log_real", None, SourceSpan::SYNTHETIC);
        let bin = m.add_dim("B", Size::Static(2), DimKind::Set, SourceSpan::SYNTHETIC);
        let x = m.add_var(
            "x",
            VarKind::Param,
            Ty::scalar_real(Stage::Param),
            None,
            SourceSpan::SYNTHETIC,
        );
        let z = m.add_var(
            "z",
            VarKind::Param,
            Ty {
                dtype: Dtype::Int,
                dims: Vec::new(),
                support: Support::Finite(bin),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let x_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let z_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(z),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let zero = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let one = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let log_x = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Log,
                args: vec![x_ref],
            },
            SourceSpan::SYNTHETIC,
        );
        let sig_log_x = m.exprs.push(
            ExprKind::Map {
                op: MapOp::Sigmoid,
                args: vec![log_x],
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: x_ref,
                args: vec![zero, one],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::Bernoulli,
                value: z_ref,
                args: vec![sig_log_x],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        assert_eq!(
            audit_normalization_provenance(&m, false),
            NormalizationProvenance::Unknown,
            "bernoulli(sigmoid(log(x))) with x: real must NOT be certified Exact"
        );
    }

    #[test]
    fn audit_provenance_enforces_finite_cardinality_for_bernoulli() {
        use numenomics_model::{DimKind, FactorRole, Literal, SourceSpan, Stage, Ty};

        let make_bernoulli_model = |size: Size, logit: bool| {
            let mut m = Model::new("bern_fin", None, SourceSpan::SYNTHETIC);
            let d = m.add_dim("D", size, DimKind::Set, SourceSpan::SYNTHETIC);
            let z = m.add_var(
                "z",
                VarKind::Param,
                Ty {
                    dtype: Dtype::Int,
                    dims: Vec::new(),
                    support: Support::Finite(d),
                    stage: Stage::Param,
                },
                None,
                SourceSpan::SYNTHETIC,
            );
            let z_ref = m.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(z),
                    dims: Vec::new(),
                },
                SourceSpan::SYNTHETIC,
            );
            let arg = m.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(if logit { 0.0 } else { 0.5 })),
                    dims: Vec::new(),
                },
                SourceSpan::SYNTHETIC,
            );
            m.add_factor(
                Vec::new(),
                FactorKind::Dist {
                    family: if logit {
                        DistFamily::BernoulliLogit
                    } else {
                        DistFamily::Bernoulli
                    },
                    value: z_ref,
                    args: vec![arg],
                    role: FactorRole::Latent,
                },
                SourceSpan::SYNTHETIC,
            );
            m
        };

        // Bernoulli / BernoulliLogit require exact static cardinality 2.
        assert_eq!(
            audit_normalization_provenance(&make_bernoulli_model(Size::Static(2), false), false),
            NormalizationProvenance::Exact
        );
        assert_eq!(
            audit_normalization_provenance(&make_bernoulli_model(Size::Static(2), true), false),
            NormalizationProvenance::Exact
        );
        for bad_size in [
            Size::Static(0),
            Size::Static(1),
            Size::Static(3),
            Size::Dynamic("D".to_owned()),
        ] {
            assert_eq!(
                audit_normalization_provenance(
                    &make_bernoulli_model(bad_size.clone(), false),
                    false
                ),
                NormalizationProvenance::Unknown,
                "bernoulli with Finite({bad_size:?}) must be Unknown"
            );
            assert_eq!(
                audit_normalization_provenance(
                    &make_bernoulli_model(bad_size.clone(), true),
                    false
                ),
                NormalizationProvenance::Unknown,
                "bernoulli_logit with Finite({bad_size:?}) must be Unknown"
            );
        }
    }

    #[test]
    fn audit_provenance_enforces_finite_cardinality_for_categorical() {
        use numenomics_model::{DimKind, FactorRole, Literal, SourceSpan, Stage, Ty};

        let make_categorical_model = |k_size: Size, mismatched: bool| {
            let mut m = Model::new("cat_fin", None, SourceSpan::SYNTHETIC);
            let k = m.add_dim("K", k_size, DimKind::Set, SourceSpan::SYNTHETIC);
            let z_dim = if mismatched {
                m.add_dim("M", Size::Static(4), DimKind::Set, SourceSpan::SYNTHETIC)
            } else {
                k
            };
            let pi = m.add_var(
                "pi",
                VarKind::Param,
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![k],
                    support: Support::Simplex(k),
                    stage: Stage::Param,
                },
                None,
                SourceSpan::SYNTHETIC,
            );
            let z = m.add_var(
                "z",
                VarKind::Param,
                Ty {
                    dtype: Dtype::Int,
                    dims: Vec::new(),
                    support: Support::Finite(z_dim),
                    stage: Stage::Param,
                },
                None,
                SourceSpan::SYNTHETIC,
            );
            let pi_ref = m.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(pi),
                    dims: Vec::new(),
                },
                SourceSpan::SYNTHETIC,
            );
            let z_ref = m.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Ref(z),
                    dims: Vec::new(),
                },
                SourceSpan::SYNTHETIC,
            );
            let alpha = m.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(1.0)),
                    dims: Vec::new(),
                },
                SourceSpan::SYNTHETIC,
            );
            m.add_factor(
                Vec::new(),
                FactorKind::Dist {
                    family: DistFamily::Dirichlet,
                    value: pi_ref,
                    args: vec![alpha],
                    role: FactorRole::Latent,
                },
                SourceSpan::SYNTHETIC,
            );
            m.add_factor(
                Vec::new(),
                FactorKind::Dist {
                    family: DistFamily::Categorical,
                    value: z_ref,
                    args: vec![pi_ref],
                    role: FactorRole::Latent,
                },
                SourceSpan::SYNTHETIC,
            );
            m
        };

        assert_eq!(
            audit_normalization_provenance(&make_categorical_model(Size::Static(3), false), false),
            NormalizationProvenance::Exact
        );
        assert_eq!(
            audit_normalization_provenance(
                &make_categorical_model(Size::Dynamic("K".to_owned()), false),
                false
            ),
            NormalizationProvenance::Exact
        );
        assert_eq!(
            audit_normalization_provenance(&make_categorical_model(Size::Static(3), true), false),
            NormalizationProvenance::Unknown,
            "categorical with Finite(M) != probs dim K must be Unknown"
        );
        assert_eq!(
            audit_normalization_provenance(&make_categorical_model(Size::Static(0), false), false),
            NormalizationProvenance::Unknown,
            "categorical with empty Static(0) support must be Unknown"
        );
    }

    #[test]
    fn audit_provenance_enforces_finite_cardinality_for_categorical_logit() {
        use numenomics_model::{DimKind, FactorRole, Literal, SourceSpan, Stage, Ty};

        let make_cat_logit_model = |mismatched: bool| {
            let span = SourceSpan::SYNTHETIC;
            let mut m = Model::new("cat_logit_fin", None, span);
            let k = m.add_dim("K", Size::Static(3), DimKind::Set, span);
            let z_dim = if mismatched {
                m.add_dim("M", Size::Static(2), DimKind::Set, span)
            } else {
                k
            };
            let logits = m.add_var(
                "logits",
                VarKind::Param,
                Ty {
                    dtype: Dtype::Real,
                    dims: vec![k],
                    support: Support::Real,
                    stage: Stage::Param,
                },
                None,
                span,
            );
            let z = m.add_var(
                "z",
                VarKind::Param,
                Ty {
                    dtype: Dtype::Int,
                    dims: Vec::new(),
                    support: Support::Finite(z_dim),
                    stage: Stage::Param,
                },
                None,
                span,
            );
            let atom = |m: &mut Model, a: Atom| {
                m.exprs.push(
                    ExprKind::Atom {
                        atom: a,
                        dims: Vec::new(),
                    },
                    span,
                )
            };
            let k_idx = atom(&mut m, Atom::PlateIndex(k));
            let logits_ref = atom(&mut m, Atom::Ref(logits));
            let logits_k = m.exprs.push(
                ExprKind::Gather {
                    source: logits_ref,
                    dim: k,
                    axis: 0,
                    index: k_idx,
                },
                span,
            );
            let z_ref = atom(&mut m, Atom::Ref(z));
            let zero = atom(&mut m, Atom::Const(Literal::Real(0.0)));
            let one = atom(&mut m, Atom::Const(Literal::Real(1.0)));
            m.add_factor(
                vec![k],
                FactorKind::Dist {
                    family: DistFamily::Normal,
                    value: logits_k,
                    args: vec![zero, one],
                    role: FactorRole::Latent,
                },
                span,
            );
            m.add_factor(
                Vec::new(),
                FactorKind::Dist {
                    family: DistFamily::CategoricalLogit,
                    value: z_ref,
                    args: vec![logits_ref],
                    role: FactorRole::Latent,
                },
                span,
            );
            m
        };

        assert_eq!(
            audit_normalization_provenance(&make_cat_logit_model(false), false),
            NormalizationProvenance::Exact
        );
        assert_eq!(
            audit_normalization_provenance(&make_cat_logit_model(true), false),
            NormalizationProvenance::Unknown,
            "categorical_logit with Finite(M) != logits dim K must be Unknown"
        );
    }

    #[test]
    fn audit_provenance_validates_bound_data_supports() {
        let src = r"
model positive_data_shift(d: positive) {
    x: positive ~ half_normal(1.0)
    y ~ normal(log(x + d), 1.0)
}
";
        let model = compile_source(src, &ModuleRegistry::new(), Some("positive_data_shift"))
            .expect("compile positive_data_shift");

        // (a) Standalone audit without BoundData must NOT trust unverified `d: positive`.
        assert_eq!(
            audit_normalization_provenance(&model, false),
            NormalizationProvenance::Unknown,
            "standalone audit must not trust unverified VarKind::Data declared support"
        );

        // (b) `from_plan` with out-of-support `d = -1.0` or boundary `d = 0.0` must return Unknown.
        for bad_d in [-1.0, 0.0] {
            let sess_bad = NativeCascadeSession::open_num_source(
                src,
                None,
                &json!({ "d": bad_d }),
                CascadeRegime::FullNative,
            )
            .expect("open positive_data_shift with invalid d");
            assert_eq!(
                sess_bad.provenance(),
                NormalizationProvenance::Unknown,
                "from_plan with violating d = {bad_d} must downgrade provenance to Unknown"
            );
        }

        // (c) `from_plan` with valid `d = 2.0` retains Exact.
        let sess_ok = NativeCascadeSession::open_num_source(
            src,
            None,
            &json!({ "d": 2.0 }),
            CascadeRegime::FullNative,
        )
        .expect("open positive_data_shift with valid d");
        assert_eq!(
            sess_ok.provenance(),
            NormalizationProvenance::Exact,
            "from_plan with verified d = 2.0 should retain Exact provenance"
        );

        // Non-finite bound data must also be downgraded to Unknown.
        let mut nan_data = BoundData::new();
        nan_data.reals.insert("d".to_owned(), vec![f64::NAN]);
        assert_eq!(
            audit_normalization_provenance_with_data(&model, &nan_data, false),
            NormalizationProvenance::Unknown,
            "NaN bound data must downgrade provenance to Unknown"
        );

        // Simplex data validation for Categorical prior.
        let cat_src = r"
model cat_data[K](pi: simplex[K]) {
    z: finite[K] ~ categorical(pi)
}
";
        let cat_model =
            compile_source(cat_src, &ModuleRegistry::new(), Some("cat_data")).expect("compile");
        assert_eq!(
            audit_normalization_provenance(&cat_model, false),
            NormalizationProvenance::Unknown,
            "standalone audit must not trust unverified simplex data"
        );
        let mut good_simplex = BoundData::new().with_dim("K", 3);
        good_simplex
            .reals
            .insert("pi".to_owned(), vec![0.2, 0.3, 0.5]);
        assert_eq!(
            audit_normalization_provenance_with_data(&cat_model, &good_simplex, false),
            NormalizationProvenance::Exact
        );
        let mut bad_simplex = BoundData::new().with_dim("K", 3);
        bad_simplex
            .reals
            .insert("pi".to_owned(), vec![0.5, 0.5, 0.5]);
        assert_eq!(
            audit_normalization_provenance_with_data(&cat_model, &bad_simplex, false),
            NormalizationProvenance::Unknown
        );
    }

    #[test]
    fn audit_provenance_memoizes_deep_shared_deterministic_dag() {
        use std::fmt::Write;

        let build_doubling_dag = |positive_base: bool| {
            let mut src = String::from("model deep_dag {\n");
            if positive_base {
                src.push_str("    a0: positive ~ half_normal(1.0)\n");
            } else {
                src.push_str("    a0 ~ normal(0.0, 1.0)\n");
            }
            for i in 1..=35 {
                let prev = i - 1;
                let _ = writeln!(src, "    a{i} = a{prev} + a{prev}");
            }
            src.push_str("    y ~ normal(a35, a35)\n}\n");
            compile_source(&src, &ModuleRegistry::new(), Some("deep_dag"))
                .expect("compile 35-layer doubling DAG")
        };

        let t0 = Instant::now();
        let pos_dag = build_doubling_dag(true);
        assert_eq!(
            audit_normalization_provenance(&pos_dag, false),
            NormalizationProvenance::Exact
        );
        let real_dag = build_doubling_dag(false);
        assert_eq!(
            audit_normalization_provenance(&real_dag, false),
            NormalizationProvenance::Unknown
        );
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "35-layer doubling DAG provenance audit must run in linear time, took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn audit_provenance_rejects_logit_of_sigmoid() {
        for src in [
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(logit(sigmoid(x)), 1.0) }",
            "model m { x: positive ~ half_normal(1.0)\n y ~ normal(logit(sigmoid(x)), 1.0) }",
        ] {
            let model = compile_source(src, &ModuleRegistry::new(), Some("m")).expect("compile");
            assert_eq!(
                audit_normalization_provenance(&model, false),
                NormalizationProvenance::Unknown,
                "logit(sigmoid(x)) saturates to 1.0 in f64 for |x| > 37 and must be Unknown"
            );
        }
    }

    #[test]
    fn audit_provenance_handles_zero_outer_simplex_and_empty_dynamic_reductions() {
        // 1. Direct [0, K] Simplex(K) validation must iterate 0 times without indexing empty slice.
        let simplex_src = r"
model zero_outer_simplex[N, K](pi: simplex[K][N]) {
    x ~ normal(0.0, 1.0)
}
";
        let simplex_model = compile_source(
            simplex_src,
            &ModuleRegistry::new(),
            Some("zero_outer_simplex"),
        )
        .expect("compile");
        let empty_simplex_data = BoundData::new()
            .with_dim("N", 0)
            .with_dim("K", 3)
            .with_reals("pi", Vec::new());
        let verified = collect_verified_data_vars(&simplex_model, &empty_simplex_data);
        let pi_id = simplex_model
            .vars
            .iter()
            .find(|v| v.name == "pi")
            .expect("pi var")
            .id;
        assert!(
            verified.contains(&pi_id),
            "[0, 3] Simplex(3) must validate vacuously without panicking"
        );

        // 2. Empty dynamic reduction (`d: positive[N]` with `N = 0`) must downgrade provenance
        // to `Unknown` at audit time instead of assuming non-empty reduction.
        let dyn_red_src = r"
model dyn_red[N](d: positive[N]) {
    x ~ normal(0.0, sum(d))
}
";
        let dyn_red_model =
            compile_source(dyn_red_src, &ModuleRegistry::new(), Some("dyn_red")).expect("compile");
        let empty_data = BoundData::new()
            .with_dim("N", 0)
            .with_reals("d", Vec::new());
        assert_eq!(
            audit_normalization_provenance_with_data(&dyn_red_model, &empty_data, false),
            NormalizationProvenance::Unknown,
            "sum(d) over dynamic N = 0 must downgrade to Unknown"
        );

        let nonempty_data = BoundData::new()
            .with_dim("N", 2)
            .with_reals("d", vec![0.5, 1.5]);
        assert_eq!(
            audit_normalization_provenance_with_data(&dyn_red_model, &nonempty_data, false),
            NormalizationProvenance::Exact,
            "sum(d) over dynamic N = 2 with positive data must remain Exact"
        );

        // 3. Standalone `audit_normalization_provenance` (without BoundData) must NOT certify
        //    dynamic reductions (`sum(exp(d))`, `mean(d)`) as Exact because N = 0 is possible.
        for (name, src) in [
            (
                "dyn_sum_exp",
                "model dyn_sum_exp[N](d: real[N]) {\n    x ~ normal(0.0, sum(exp(d)))\n}\n",
            ),
            (
                "dyn_mean",
                "model dyn_mean[N](d: real[N]) {\n    x ~ normal(mean(d), 1.0)\n}\n",
            ),
        ] {
            let model = compile_source(src, &ModuleRegistry::new(), Some(name)).expect("compile");
            assert_eq!(
                audit_normalization_provenance(&model, false),
                NormalizationProvenance::Unknown,
                "standalone audit of `{name}` with dynamic N must downgrade to Unknown"
            );
            let zero_bound = BoundData::new()
                .with_dim("N", 0)
                .with_reals("d", Vec::new());
            assert_eq!(
                audit_normalization_provenance_with_data(&model, &zero_bound, false),
                NormalizationProvenance::Unknown,
                "bound N = 0 for `{name}` must downgrade to Unknown"
            );
            let pos_bound = BoundData::new()
                .with_dim("N", 2)
                .with_reals("d", vec![-0.5, 0.5]);
            assert_eq!(
                audit_normalization_provenance_with_data(&model, &pos_bound, false),
                NormalizationProvenance::Exact,
                "bound N = 2 for `{name}` must certify Exact"
            );
        }
    }

    #[test]
    fn reduced_posterior_target_norm_guard_boundary_enforces_exact_vs_unknown() {
        use numenomics_core::oracle::NormalizationError;

        let src = r"
model norm_guard_check {
    x ~ normal(0.0, 1.0)
    y ~ normal(x, 1.0)
}
";
        let model =
            compile_source(src, &ModuleRegistry::new(), Some("norm_guard_check")).expect("compile");
        let plan = compile_black_box(&model).expect("compile plan");
        let posterior = Arc::new(
            ReducedPosterior::bind_with_stan_tp(plan, &BoundData::new(), false).expect("bind"),
        );

        let exact_target =
            ReducedPosteriorTarget::new(Arc::clone(&posterior), NormalizationProvenance::Exact);
        let exact_guard = NormGuard::<_, ExactNorm>::try_exact(&exact_target)
            .expect("Exact ReducedPosteriorTarget must lift to ExactNorm");
        assert!(exact_guard.is_exact());
        assert_eq!(exact_guard.dim(), 2);

        let unknown_target =
            ReducedPosteriorTarget::new(Arc::clone(&posterior), NormalizationProvenance::Unknown);
        assert_eq!(
            NormGuard::<_, ExactNorm>::try_exact(&unknown_target).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::Unknown,
            }
        );

        let unnorm_target = ReducedPosteriorTarget::new(
            Arc::clone(&posterior),
            NormalizationProvenance::Unnormalized,
        );
        assert_eq!(
            NormGuard::<_, ExactNorm>::try_exact(&unnorm_target).unwrap_err(),
            NormalizationError::NotExact {
                actual: NormalizationProvenance::Unnormalized,
            }
        );
    }
}
