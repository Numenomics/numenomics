//! Thermodynamic Continuation Engine (TCE) — the Ensemble Engine of vNext.
//!
//! One deep entry point, [`run_tce`], turns a [`Target`] plus the user's prices into
//! evidence and draws:
//!
//! 1. **Reference** `q0`: Good–Turing adaptive multi-path Pathfinder (antithetic launches
//!    until the unseen-basin mass `n_1 / K` is `<= alpha` at its upper `1 - alpha` bound, one Hessian-certified Gaussian per
//!    Jeffreys-distinct basin, [`pathfinder::multipath_basins`]) plus the defensive `t_3`
//!    on their hull (weight `alpha`), or a caller-supplied normalized proposal. Pilot half
//!    A fits the reference: while its Pareto `k_hat >= 0.7` ([`PARETO_K_RELIABLE`]) a
//!    Pathfinder restart from its highest-weight draw adds missed basins (e.g. a nested
//!    spike), and with several basins the monotone second-moment update reweights them
//!    (`#12`, [`pathfinder::second_moment_reweight`]); the other half (fresh streams)
//!    selects the depth under the fitted reference, and production stays fresh (`F-11`).
//! 2. **Depth law**: a pilot Depth-1 IS pass measures the thermodynamic length
//!    `Lambda ~ sd_q0(ln w)`; [`optimal_tempering_step`] returns `T`. `T = 0` keeps Depth-1
//!    IS (unless the Pareto `k_hat` gate fails) and reports a **fresh** production batch
//!    (the pilot weights that selected `T = 0` never enter the estimate), `T >= 1` runs
//!    waste-free tempered SMC: an adaptive pilot ladder at CESS fraction `1 / (1 + u*)`,
//!    then frozen production passes on independent **islands** (unbiased `Z`: the mean of
//!    island estimates, valid only when every island reached `beta = 1`).
//! 3. **StateGraph**: island stage increments become GLS edges over the rungs (holonomy
//!    `chi^2` across islands), and MBAR pools every rung's samples for `ln Z`.
//! 4. **Stationary continuation** with the free-width kernel law (ChEES vs pooled NUTS,
//!    optional MAMS) until ESS `>= n_req` and nested R-hat is on target, seeded by
//!    stratified resampling across every occupied basin of the ensemble. Its seeds carry
//!    no mode masses, so a **certified** ensemble (pilot `k_hat < 0.7`) vetoes its draws
//!    unless they reproduce the ensemble's moments; an uncertified ensemble (the reference
//!    never covered the posterior) cannot veto converged chains that are not trapped in a
//!    subset of the located basins ([`Readout`]).
//! 5. Optional **T0** `L`-lag coupled HMC (unbiased expectations and empirical meeting counts).
//!
//! **Unimodal `T2` fast path.** A `T2` request that needs no evidence (no caller `q0`, no
//! coupling, no forced depth) whose multi-path reference located a **single** basin skips
//! the SMC ladder: the stationary continuation starts from the importance-resampled pilot
//! batch with the Pathfinder covariance as its pre-trained metric, and its pool replaces
//! the ensemble only after it converges **and** reproduces the pilot IS ensemble's
//! moments. Otherwise the full SMC path runs (reusing the stationary chains).

pub mod bridge;
pub mod cdo;
pub mod coupled;
pub mod hier;
pub mod hmc;
pub mod metric_adapt;
pub mod pathfinder;
pub mod poe;
pub mod polish;
pub use polish::PolishDiagnostics;
#[cfg(feature = "benchmark")]
pub mod experiment;
pub mod proposal;
pub mod sbi_bridge;
pub mod smc;
pub mod stationary;
pub mod stein_zv;
pub use stein_zv::ZvSteinDiagnostics;
pub mod surrogate;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::{Accum, Mat, Par};
use numenomics_algo::transform::{
    AffineOperator, FrozenTransform, Phase1Options, build_frozen_transform,
};
use numenomics_core::oracle::{
    CapabilitySet, DensitySemantics, ExecutionAffinity, OracleDescriptor, OracleKind,
};
use numenomics_core::rng::PhaseDomain;
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::laws::{
    HardwareProfile, KernelCostModel, RequestedTier, TemperingStep, UserContract, WidthDecision,
    optimal_tempering_step, optimal_warmup_length, select_width_and_kernel,
};
use crate::num::{logsumexp, mean, norm_quantile, normalize_log_weights, variance};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::state_graph::{GlsSolution, MbarSolution, StateGraph, mbar};
use crate::target::{Counted, EvalCounter, Target, TargetEvaluator, TransformedTarget};
use crate::tce::coupled::{CoupledConfig, CoupledResult, run_coupled, run_coupled_with_map};
use crate::tce::hmc::{Metric, QUARTER_PERIOD};
use crate::tce::pathfinder::{
    MultipathReference, PARETO_K_FINITE_VAR, PathfinderConfig, PathfinderResult, multipath_basins,
    second_moment_reweight, semi_discrete_ot_refine,
};
use crate::tce::proposal::{DominationCertificate, Proposal};
use crate::tce::smc::{
    IsRun, SmcRun, SmcSettings, StageParams, depth1_is, depth1_is_in, frozen_pass_worst_case_evals,
    smc_pass,
};
use crate::tce::stationary::{
    GlobalQ0, SoaBackend, StationaryConfig, StationaryOutput,
    run_stationary_with_global_q0_and_rb_map,
};

/// TCE configuration: prices, hardware, and optional overrides.
#[derive(Clone)]
pub struct TceConfig {
    /// User prices.
    pub contract: UserContract,
    /// Measured hardware cost curve.
    pub hardware: HardwareProfile,
    /// Optional normalized reference `q0` (else Pathfinder + defensive mixture).
    pub q0: Option<Arc<dyn Proposal>>,
    /// Basins discovered by an external reference fit (e.g. the symmetry
    /// quotient driver, which canonicalizes multipath Pathfinder basins
    /// into a fundamental domain before calling [`run_tce`]). When present
    /// and non-empty, [`run_tce`] rebuilds the multi-path reference from
    /// these basins ([`MultipathReference::from_basins`], i.e. the same
    /// defensive basin mixture the caller supplied as `q0`) instead of
    /// treating `q0` as an opaque caller proposal: pilot reweighting,
    /// stratified seeding, the multimodal ancestor raise and basin
    /// trapping checks all see the basins, and `n_basins` /
    /// `basin_weights` are reported from them. `None`/empty keeps the
    /// caller-`q0` semantics.
    pub prepared_basins: Option<Vec<PathfinderResult>>,
    /// Optional initial point for Pathfinder.
    pub init: Option<Vec<f64>>,
    /// Force the number of temperatures (`Some(0)` = Depth-1 IS; testing / expert use).
    pub force_depth: Option<usize>,
    /// Run the stationary continuation.
    pub stationary: bool,
    /// Use the MAMS slot in the stationary continuation.
    pub use_mams: bool,
    /// Run `L`-lag coupled HMC (implied by `RequestedTier::T0`).
    pub coupled: bool,
    /// An evidence (`ln Z`) estimate is wanted: forces the IS / SMC ensemble path, i.e.
    /// disables the unimodal `T2` fast path. Default: `target_tier != T2`.
    pub require_evidence: bool,
    /// Optional injected batched ChEES production kernel (e.g. `numenomics-gpu`'s SoA
    /// kernel supplied by `numenomics-engine`); `None` keeps the CPU kernel.
    pub soa_backend: Option<Arc<dyn SoaBackend>>,
}

impl core::fmt::Debug for TceConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TceConfig")
            .field("contract", &self.contract)
            .field("force_depth", &self.force_depth)
            .field("stationary", &self.stationary)
            .field("coupled", &self.coupled)
            .field("require_evidence", &self.require_evidence)
            .field("soa_backend", &self.soa_backend)
            .finish_non_exhaustive()
    }
}

impl TceConfig {
    /// Defaults: Pathfinder reference, stationary continuation on, coupling iff `T0`,
    /// evidence iff the tier is not `T2`, no injected backend.
    pub fn new(contract: UserContract, hardware: HardwareProfile) -> Self {
        let coupled = contract.target_tier == RequestedTier::T0;
        let require_evidence = contract.target_tier != RequestedTier::T2;
        Self {
            contract,
            hardware,
            q0: None,
            prepared_basins: None,
            init: None,
            force_depth: None,
            stationary: true,
            use_mams: false,
            coupled,
            require_evidence,
            soa_backend: None,
        }
    }

    /// Whether `q0` is a genuine caller proposal (no prepared basins):
    /// the runs that treat a caller reference specially (no basin
    /// reweighting, no T2 fast path, no transform lift) key on this, so
    /// a prepared multi-path reference supplied together with its
    /// mixture as `q0` keeps full basin-aware semantics.
    pub fn uses_caller_q0(&self) -> bool {
        self.q0.is_some() && self.prepared_basins.as_ref().is_none_or(Vec::is_empty)
    }
}

/// Source of the public draws and moments of a [`TceOutput`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Readout {
    /// Resampled fresh production Depth-1 IS batch (`T = 0`).
    ImportanceSampling,
    /// Frozen-ladder SMC ensemble pooled over the islands (`T >= 1`).
    Smc,
    /// Stationary continuation: it converged and its chains reproduced the ensemble's
    /// moments (`stationary_consistent == Some(true)`); or no valid ensemble existed to
    /// check against, or the ensemble was uncertified (pilot `k_hat >= 0.7`) and the
    /// untrapped chains converged or out-sampled it (`Some(false)`; see
    /// [`TceOutput::ensemble_certified`]).
    Stationary,
}

/// TCE output.
#[derive(Debug)]
pub struct TceOutput {
    /// `ln Z` (log of the unbiased island-mean `Z`, or the production Depth-1 IS batch).
    /// An evidence estimate only when [`Self::evidence_complete`]; `NaN` on the unimodal
    /// `T2` fast path (no evidence requested).
    pub log_z: f64,
    /// Every scheduled production island reached `beta = 1`; at depth 0, the scheduled
    /// production batch ran in full (never conditioned on the value of `Z_hat`).
    pub evidence_complete: bool,
    /// Standard error of `ln Z` (max of island spread and GLS).
    pub log_z_se: f64,
    /// Tempering law output.
    pub tempering: TemperingStep,
    /// Width/kernel decision.
    pub width: Option<WidthDecision>,
    /// Pilot Depth-1 IS batch (selects the depth; never reported).
    pub pilot_is: IsRun,
    /// Fresh production Depth-1 IS batch (depth 0 only): the reported `ln Z` and draws.
    pub production_is: Option<IsRun>,
    /// Pareto `k_hat` of the pilot IS weights.
    pub pilot_k_hat: Option<f64>,
    /// Frozen production SMC runs (one per island; empty at depth 0).
    pub smc_runs: Vec<SmcRun>,
    /// Frozen ladder.
    pub ladder: Vec<StageParams>,
    /// MBAR over rungs (first island).
    pub mbar: Option<MbarSolution>,
    /// GLS StateGraph over rungs (all islands).
    pub gls: Option<GlsSolution>,
    /// Stationary continuation.
    pub stationary: Option<StationaryOutput>,
    /// Coupled HMC (T0).
    pub coupled: Option<CoupledResult>,
    /// Equally weighted posterior draws (from [`Self::readout`]).
    pub draws: Vec<Vec<f64>>,
    /// Source of `draws`, `mean` and `var`.
    pub readout: Readout,
    /// Stationary continuation converged **and** its pool matched the ensemble's moments
    /// (`None` if no stationary draws).
    pub stationary_consistent: Option<bool>,
    /// Posterior mean (Rao–Blackwellized where available).
    pub mean: Vec<f64>,
    /// Posterior variance.
    pub var: Vec<f64>,
    /// Total target evaluations.
    pub n_evals: u64,
    /// Certified stratified IS polish diagnostics (`Some` when `draws`/`mean`/`var` were
    /// upgraded by post-readout empirical mixture-IS polish while preserving the original
    /// evidence source).
    pub polish: Option<PolishDiagnostics>,
    /// Every phase finished within budget.
    pub completed: bool,
    /// Positive-weight single-ancestor collapses across islands (handled by continuation).
    pub n_collapse: usize,
    /// Distinct basins located by the multi-path reference (`None` for a caller `q0`).
    pub n_basins: Option<usize>,
    /// The unimodal `T2` fast path produced the readout (SMC skipped; the stationary pool
    /// was checked against the pilot IS ensemble).
    pub fast_path: bool,
    /// Deterministic worst-case evaluations of one frozen island (`F-11`; `0` at depth 0).
    pub island_worst_case_evals: usize,
    /// Basin-mixture weights after second-moment reweighting by pilot half A (`None` when
    /// no reweighting happened: caller `q0`, a single basin, or a degenerate pilot).
    pub basin_weights: Option<Vec<f64>>,
    /// Population overlap certificate of the reference (`ESS` floor, `TV` / `KL` bounds)
    /// from a caller-certified domination constant; compare with the empirical
    /// [`IsRun::chi2_hat`] / [`IsRun::tv_hat`] of the batches.
    pub reference_certificate: Option<DominationCertificate>,
    /// Certified KL price `-ln(1 - lambda)` of the reference's defensive tail
    /// ([`proposal::defensive_kl_upper`]); `None` without a defensive component.
    pub defensive_kl_upper: Option<f64>,
    /// The pilot certified the reference (Pareto `k_hat < 0.7`, [`PARETO_K_RELIABLE`]): only
    /// then may the ensemble veto stationary chains that disagree with it.
    pub ensemble_certified: bool,
}

/// Waste-free chain length `P` (Dau & Chopin 2022): `N = M P` particles from `M` resampled
/// ancestors. Quantities a mutation chain cannot change (which mode a particle sits in)
/// carry the ancestor variance `~ 1 / M`, so `P` is kept short; four quarter-period HMC
/// steps decorrelate within a mode, and the CESS adaptation still sees `N` particles.
pub const WASTE_FREE_STEPS: usize = 4;

/// PSIS tail-shape reliability boundary (Vehtari et al. 2024): with Pareto `k_hat >= 0.7`
/// the importance weights' pre-asymptotic convergence is impractically slow, i.e. the
/// reference did not cover the posterior. Gates the pilot-tail restarts, the multimodal
/// ancestor count, the unimodal fast path and the ensemble's readout veto.
pub const PARETO_K_RELIABLE: f64 = 0.7;

/// `k_hat` certifies the reference (`Some(k)` with `k < PARETO_K_RELIABLE`).
fn k_certified(k_hat: Option<f64>) -> bool {
    matches!(k_hat, Some(k) if k < PARETO_K_RELIABLE)
}

/// Independent frozen production islands (holonomy needs at least one cycle: two islands).
pub const ISLANDS: usize = 2;

/// Stream tag of the importance-resampled pilot batch (fast-path seeds and reference).
const PILOT_RESAMPLE_TAG: u64 = 0x5049_4C54;

/// Seed tag of pilot half B (depth selection under the reweighted reference): disjoint
/// substreams from pilot half A (which reweights the basins) and from production.
const PILOT_SPLIT_TAG: u64 = 0x5350_4C42;

/// Seed tag of the refitted half-A batches after a pilot-tail restart (round `r` uses
/// `seed ^ (PILOT_RESTART_TAG + r)`): disjoint from half B and from production.
const PILOT_RESTART_TAG: u64 = 0x5253_5452_0000;

/// Seed tag for fitting a candidate `FrozenTransform` strictly on Pilot Half A.
const TRANSFORM_FIT_TAG: u64 = 0x5452_464D;

/// Fit a candidate `FrozenTransform` strictly on Pilot Half A / Pathfinder data.
fn fit_candidate_transform(
    tgt: &dyn Target,
    seed: u64,
    max_evals: usize,
) -> Option<FrozenTransform> {
    let d = tgt.dim();
    if d < 2 || max_evals < 64 {
        return None;
    }
    let mut sem = DensitySemantics::exact_lebesgue();
    sem.normalization = tgt.normalization();
    let desc = OracleDescriptor {
        name: "vnext-target".into(),
        dim: d,
        kind: OracleKind::Density(sem),
        affinity: ExecutionAffinity::ConcurrentWorkers,
        capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        grad_source: None,
        hessian_source: None,
        param_names: tgt.param_names(),
    };
    let mut ev = TargetEvaluator::new(tgt);
    let opts = Phase1Options {
        enable_funnel_transform: true,
        enable_quadratic_shear: true,
        max_evals,
    };
    let tf = build_frozen_transform(&mut ev, &desc, seed ^ TRANSFORM_FIT_TAG, &opts).ok()?;
    let non_identity = !tf.funnel.is_identity()
        || !tf.shear.is_identity()
        || !matches!(tf.affine.op, AffineOperator::Identity);
    non_identity.then_some(tf)
}

/// Zero-magic-number split-pilot gate: accept a Half-A-frozen `FrozenTransform` iff it
/// strictly lowers the independent Half-B IS log-weight variance relative to the
/// untransformed identity map at confidence level `1 - alpha` (or strictly improves
/// Half-B ESS without increasing `k_hat`).
fn transform_beats_identity(half_b_z: &IsRun, half_b_id: &IsRun, alpha: f64) -> bool {
    let n_fin_z = half_b_z
        .log_weights
        .iter()
        .filter(|v| v.is_finite())
        .count();
    // ESS includes zero-weight (-inf) draws, so requiring strictly higher ESS prevents a
    // collapsed candidate (e.g. mostly -inf weights + 2 equal finite weights) from winning
    // via artificially zero variance over its tiny finite subset.
    if n_fin_z < 2 || !(half_b_z.ess > half_b_id.ess) {
        return false;
    }
    // A valid bijection preserves Z (`pushforward_evidence_invariant`); if the transformed
    // Half-B evidence drops significantly below identity's at level `1 - alpha`, the
    // transform zoomed into one basin and dropped posterior mass (e.g. spike-and-slab).
    if half_b_id.log_z.is_finite() {
        let z_se = (half_b_z.log_z_se.powi(2) + half_b_id.log_z_se.powi(2)).sqrt();
        if !half_b_z.log_z.is_finite()
            || half_b_z.log_z + norm_quantile(1.0 - alpha) * z_se < half_b_id.log_z
        {
            return false;
        }
    }
    let k_z = batch_k_hat(half_b_z);
    let k_id = batch_k_hat(half_b_id);
    let d = half_b_z.draws.first().map_or(2, Vec::len);
    // Reject transforms whose Half-B IS weights have fewer than `2 * d` effective draws
    // (bounded by the finite sample size) when k_hat is still above the finite-variance
    // threshold (prevents locking in a partial warp on a funnel target from 1-2 surviving
    // pilot particles). Guarded BEFORE every acceptance branch so no earlier variance-test
    // branch can bypass it.
    let min_ess = (2.0 * d as f64).min(n_fin_z as f64).max(4.0);
    if !k_certified(k_z) && half_b_z.ess < min_ess {
        return false;
    }
    let var_and_sq = |lw: &[f64]| -> (f64, Vec<f64>) {
        let fin: Vec<f64> = lw.iter().copied().filter(|v| v.is_finite()).collect();
        if fin.len() < 2 {
            return (f64::INFINITY, Vec::new());
        }
        let m = mean(&fin);
        let sq: Vec<f64> = fin.iter().map(|&v| (v - m) * (v - m)).collect();
        let var = sq.iter().sum::<f64>() / (fin.len() - 1) as f64;
        (var, sq)
    };
    let (var_z, sq_z) = var_and_sq(&half_b_z.log_weights);
    let (var_id, sq_id) = var_and_sq(&half_b_id.log_weights);
    if !var_z.is_finite() {
        return false;
    }
    if !var_id.is_finite() {
        return true;
    }
    if var_z < var_id {
        let se =
            (variance(&sq_z) / sq_z.len() as f64 + variance(&sq_id) / sq_id.len() as f64).sqrt();
        let z_crit = norm_quantile(1.0 - alpha);
        if se > 0.0 && se.is_finite() {
            if (var_id - var_z) / se > z_crit {
                return true;
            }
        } else {
            return true;
        }
    }
    half_b_z.ess > half_b_id.ess
        && match (k_z, k_id) {
            (Some(kz), Some(kid)) => kz <= kid,
            (Some(_), None) => true,
            _ => false,
        }
}

/// The TCE reference before its pilot: the caller's proposal, or the multi-path
/// Pathfinder mixture (still reweightable) with its basins.
enum Reference {
    Caller(Arc<dyn Proposal>),
    Multipath(MultipathReference),
}

/// Build the reference `q0`: the caller's, or the multi-path Pathfinder defensive mixture
/// together with its basins.
fn reference(target: &dyn Target, cfg: &TceConfig) -> Result<Reference, VNextError> {
    if let Some(basins) = cfg.prepared_basins.as_ref().filter(|b| !b.is_empty()) {
        // Prepared basins (e.g. canonicalized by the symmetry quotient
        // driver): rebuild the multi-path reference so pilot reweighting,
        // restarts and basin trapping see the basins instead of an opaque
        // caller mixture. The rebuild is the same defensive basin mixture
        // the caller supplied as `q0` when the two come from one fit.
        let mut reference = MultipathReference::from_basins(
            basins.clone(),
            PathfinderConfig {
                max_evals: cfg.contract.budget_evals / 20,
                seed: cfg.contract.seed,
                alpha: cfg.contract.alpha,
            },
            cfg.contract.alpha,
        )?;
        // Discovery already spent its pool externally (charged by the
        // caller against the shared budget), so no restart pool remains
        // on this reference's own books; pilot-tail restarts still draw
        // on the counted target and are budget-checked by the caller.
        reference.n_evals = reference.config.max_evals;
        return Ok(Reference::Multipath(reference));
    }
    if let Some(q) = &cfg.q0 {
        return Ok(Reference::Caller(Arc::clone(q)));
    }
    multipath_basins(
        target,
        cfg.init.as_deref(),
        &PathfinderConfig {
            max_evals: cfg.contract.budget_evals / 20,
            seed: cfg.contract.seed,
            alpha: cfg.contract.alpha,
        },
        cfg.contract.alpha,
    )
    .map(Reference::Multipath)
}

/// Pareto `k_hat` of raw importance log-weights.
pub(crate) fn batch_k_hat_from_lw(lw: &[f64]) -> Option<f64> {
    numenomics_diag::psis::compute_hz_psis(lw, numenomics_diag::psis::TiedWeightsPolicy::Undefined)
        .k_hat
}

/// Pareto `k_hat` of a batch's importance weights.
fn batch_k_hat(run: &IsRun) -> Option<f64> {
    batch_k_hat_from_lw(&run.log_weights)
}

/// Restart starts from a batch whose Pareto `k_hat` failed: its highest-weight draw, then
/// the PSIS tail draw (the `M = min(n / 5, 3 sqrt(n))` heaviest, Vehtari et al. 2024) least
/// explained by the known basins (largest Mahalanobis distance to the nearest basin
/// Gaussian), when that is a different draw.
fn restart_starts(run: &IsRun, basins: &[PathfinderResult]) -> Vec<Vec<f64>> {
    let mut order: Vec<usize> = (0..run.log_weights.len())
        .filter(|&i| run.log_weights[i].is_finite())
        .collect();
    order.sort_by(|&a, &b| run.log_weights[b].total_cmp(&run.log_weights[a]));
    let Some(&top) = order.first() else {
        return Vec::new();
    };
    let n = run.log_weights.len() as f64;
    let m = ((n / 5.0).min(3.0 * n.sqrt()).ceil() as usize).clamp(1, order.len());
    let unexplained = |x: &[f64]| {
        basins
            .iter()
            .map(|b| {
                let d = x.len();
                let mut z: Vec<f64> = x.iter().zip(&b.q.mean).map(|(a, c)| a - c).collect();
                crate::linalg::solve_lower(&b.q.chol, d, &mut z);
                z.iter().map(|v| v * v).sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let far = order[..m]
        .iter()
        .copied()
        .max_by(|&a, &b| unexplained(&run.draws[a]).total_cmp(&unexplained(&run.draws[b])))
        .unwrap_or(top);
    let mut starts = vec![run.draws[top].clone()];
    if far != top {
        starts.push(run.draws[far].clone());
    }
    starts
}

/// Pilot Depth-1 IS of `n` draws that fits a Pathfinder reference, split so no reported
/// estimate is conditioned on the fit (`F-11`):
///
/// * **half A** (`n / 2` pilot draws under `q0`; for a single basin the plain `n`-draw
///   pilot) fits the reference. While its Pareto `k_hat >= 0.7` ([`PARETO_K_RELIABLE`]:
///   the reference never covered the posterior), Pathfinder restarts from its
///   highest-weight draw, then from its least-explained tail draw ([`restart_starts`],
///   [`MultipathReference::restart_from`]) add the basin the weights point at, and a
///   fresh half-A batch re-measures `k_hat`; refinement continues only while `k_hat`
///   strictly improves (bounded by the discovery pool and launch cap). With several
///   basins the last half A then reweights them, `q0 -> q0^+`
///   ([`second_moment_reweight`], proposal evaluations only);
/// * **half B** (the rest, fresh pilot substreams under `q0^+`) is the returned pilot that
///   selects the depth;
/// * production (IS batch or frozen SMC islands) then draws fresh from `q0^+`.
///
/// Conditional on half A, `q0^+` is a fixed normalized proposal and production never
/// sees half B's weights, so its `Z` estimate stays unbiased. A caller `q0`, or a single
/// basin whose plain pilot certifies it (nothing to fit), keeps the plain pilot. Returns
/// `q0^+`, the basins, the pilot and the reweighted basin weights (if any).
fn reweighted_pilot(
    tgt: &dyn Target,
    reference: Reference,
    n: usize,
    seed: u64,
) -> (
    Arc<dyn Proposal>,
    Option<Vec<PathfinderResult>>,
    IsRun,
    Option<Vec<f64>>,
) {
    let mut r = match reference {
        Reference::Caller(q) => {
            let pilot = depth1_is_in(tgt, q.as_ref(), n, seed, PhaseDomain::Pilot);
            return (q, None, pilot, None);
        }
        Reference::Multipath(r) => r,
    };
    let n_a = n / 2;
    let single = r.mixture.core_components().len() < 2;
    let mut half_a = depth1_is_in(
        tgt,
        &r.mixture,
        if single { n } else { n_a },
        seed,
        PhaseDomain::Pilot,
    );
    let mut k_hat = batch_k_hat(&half_a);
    let mut refined = false;
    let mut round = 0u64;
    while !k_certified(k_hat) {
        let starts = restart_starts(&half_a, &r.basins);
        if !starts.iter().any(|s| r.restart_from(tgt, s)) {
            break;
        }
        refined = true;
        round += 1;
        half_a = depth1_is_in(
            tgt,
            &r.mixture,
            n_a,
            seed ^ PILOT_RESTART_TAG.wrapping_add(round),
            PhaseDomain::Pilot,
        );
        let k_new = batch_k_hat(&half_a);
        let improved = match (k_new, k_hat) {
            (Some(a), Some(b)) => a < b,
            (Some(_), None) => true,
            _ => false,
        };
        k_hat = k_new;
        if !improved {
            break;
        }
    }
    let MultipathReference {
        mut mixture,
        basins,
        ..
    } = r;
    if single && !refined {
        // Nothing was fitted: the plain pilot under the unchanged reference.
        return (Arc::new(mixture), Some(basins), half_a, None);
    }
    let new_w = if k_hat.is_none_or(|k| k >= PARETO_K_FINITE_VAR)
        && let Some(ot) = semi_discrete_ot_refine(&mixture, &half_a.draws, &half_a.log_weights)
    {
        mixture = ot;
        Some(mixture.weights())
    } else {
        second_moment_reweight(&mixture, &half_a.draws, &half_a.log_weights)
            .filter(|w| mixture.set_weights(w).is_ok())
    };
    let q0: Arc<dyn Proposal> = Arc::new(mixture);
    let half_b = depth1_is_in(
        tgt,
        q0.as_ref(),
        n - n_a,
        seed ^ PILOT_SPLIT_TAG,
        PhaseDomain::Pilot,
    );
    (q0, Some(basins), half_b, new_w)
}

/// Stationary continuation from `draws` under the free-width kernel law.
/// Hard evaluation-cap wrapper for speculative fast-path continuations so they can never
/// consume the evaluations reserved for the SMC ensemble fallback (Sol R2 S2).
struct SpecBudgetTarget<'a> {
    inner: &'a dyn Target,
    remaining: AtomicU64,
}

impl<'a> SpecBudgetTarget<'a> {
    fn new(inner: &'a dyn Target, cap: u64) -> Self {
        Self {
            inner,
            remaining: AtomicU64::new(cap),
        }
    }

    fn take_eval(&self) -> bool {
        let mut cur = self.remaining.load(Ordering::Relaxed);
        while cur > 0 {
            match self.remaining.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
        false
    }
}

impl Target for SpecBudgetTarget<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        if self.take_eval() {
            self.inner.log_density(x)
        } else {
            f64::NEG_INFINITY
        }
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.take_eval() {
            self.inner.log_density_grad(x, grad)
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }
    fn normalization(&self) -> numenomics_core::oracle::NormalizationProvenance {
        self.inner.normalization()
    }
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// Index of the located basin whose Gaussian is densest at `x`.
fn basin_index(x: &[f64], basins: &[PathfinderResult]) -> usize {
    basins
        .iter()
        .map(|b| b.q.log_prob(x))
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |(i, _)| i)
}

/// Basins (of a multi-basin reference) occupied by at least one of `xs`.
/// Occupancy mask over `basins` for a draw set `xs`.
fn occupied_basin_mask(xs: &[Vec<f64>], basins: &[PathfinderResult]) -> Vec<bool> {
    let mut seen = vec![false; basins.len()];
    for x in xs {
        seen[basin_index(x, basins)] = true;
    }
    seen
}

fn occupied_basins(xs: &[Vec<f64>], basins: &[PathfinderResult]) -> usize {
    occupied_basin_mask(xs, basins)
        .into_iter()
        .filter(|&s| s)
        .count()
}

/// True when any basin occupied by `ensemble` is absent from `chains`.
fn chains_drop_ensemble_basin(
    chains: &[Vec<f64>],
    ensemble: &[Vec<f64>],
    basins: &[PathfinderResult],
) -> bool {
    let ch = occupied_basin_mask(chains, basins);
    let ens = occupied_basin_mask(ensemble, basins);
    ens.iter().zip(&ch).any(|(&e, &c)| e && !c)
}

/// `k` stationary seeds by stratified resampling of the equally weighted ensemble `draws`:
/// with several located basins, round-robin over the occupied basins (heaviest first)
/// and evenly spaced within each basin's draws, so every occupied basin seeds a
/// superchain before any basin seeds two; otherwise evenly spaced over all draws.
fn stratified_seeds(
    draws: &[Vec<f64>],
    basins: Option<&[PathfinderResult]>,
    k: usize,
) -> Vec<Vec<f64>> {
    let k = k.max(1);
    if let Some(b) = basins.filter(|b| b.len() >= 2) {
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); b.len()];
        for (i, x) in draws.iter().enumerate() {
            groups[basin_index(x, b)].push(i);
        }
        let mut occ: Vec<Vec<usize>> = groups.into_iter().filter(|g| !g.is_empty()).collect();
        occ.sort_by_key(|g| core::cmp::Reverse(g.len()));
        if !occ.is_empty() {
            let per = k.div_ceil(occ.len());
            return (0..k)
                .map(|j| {
                    let g = &occ[j % occ.len()];
                    draws[g[((j / occ.len()) * g.len()) / per]].clone()
                })
                .collect();
        }
    }
    (0..k)
        .map(|j| draws[(j * draws.len()) / k].clone())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn continuation(
    tgt: &dyn Target,
    cfg: &TceConfig,
    draws: &[Vec<f64>],
    basins: Option<&[PathfinderResult]>,
    global_q0: Option<&dyn Proposal>,
    init_metric: Option<Metric>,
    max_evals: u64,
    force_pooled_nuts: bool,
    asis_blocks: &[hier::AsisBlock],
    rb_map: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)>,
) -> Result<(StationaryOutput, Option<WidthDecision>), VNextError> {
    let d = tgt.dim();
    let n_req = cfg.contract.n_req();
    let model = KernelCostModel::prior(d, n_req);
    let mut dec = select_width_and_kernel(&cfg.hardware, &cfg.contract, &model).ok();
    // When forcing PooledNuts on the high-D speculative path, never inherit a wide ChEES
    // batch width (64-128 chains); use the hardware free width capped to [4, 8].
    let chains = if force_pooled_nuts {
        let w = dec.as_ref().map_or(4, |w| w.free_width).clamp(4, 8);
        if let Some(d) = dec.as_mut() {
            d.kernel = crate::laws::StationaryKernel::PooledNuts;
            d.width = w;
        }
        w
    } else {
        dec.as_ref().map_or(4, |w| w.width).max(4)
    };
    // Every occupied basin seeds its own superchain (two chains each) when the width
    // allows, so nested R-hat sees cross-basin disagreement and no basin is left unseeded.
    let n_occupied = basins
        .filter(|b| b.len() >= 2)
        .map_or(0, |b| occupied_basins(draws, b));
    let superchains = (chains / 2).clamp(2, 4).max(n_occupied.min(chains / 2));
    let inits = stratified_seeds(draws, basins, superchains);
    let kernel = if force_pooled_nuts {
        crate::laws::StationaryKernel::PooledNuts
    } else {
        dec.as_ref()
            .map_or(crate::laws::StationaryKernel::PooledNuts, |w| w.kernel)
    };
    let scfg = StationaryConfig {
        kernel,
        use_mams: !force_pooled_nuts && cfg.use_mams,
        chains,
        superchains,
        n_req,
        n_warmup: if kernel == crate::laws::StationaryKernel::PooledNuts {
            optimal_warmup_length(d, n_req).max(150)
        } else {
            optimal_warmup_length(d, n_req).max(50)
        },
        batch_draws: n_req.div_ceil(chains).max(50),
        max_evals,
        seed: cfg.contract.seed ^ 0x5747_4154,
        init_metric,
        alpha: cfg.contract.alpha,
        asis_blocks: asis_blocks.to_vec(),
        high_curvature: force_pooled_nuts || !asis_blocks.is_empty(),
    };
    let global = global_q0.map(GlobalQ0::new);
    let out = run_stationary_with_global_q0_and_rb_map(
        tgt,
        &inits,
        &scfg,
        cfg.soa_backend.as_deref(),
        global,
        rb_map,
    )?;
    Ok((out, dec))
}

fn resample_draws(xs: &[Vec<f64>], lw: &[f64], n: usize, seed: u64) -> Vec<Vec<f64>> {
    if xs.is_empty() || !lw.iter().any(|w| w.is_finite()) {
        return Vec::new();
    }
    let w = normalize_log_weights(lw);
    let mut rng = sampling::stream(
        seed,
        PhaseDomain::Resampling,
        0,
        StreamTag::Resample,
        u64::MAX >> 16,
    );
    sampling::systematic_resample(&mut rng, &w, n)
        .into_iter()
        .map(|i| xs[i].clone())
        .collect()
}

/// Centered two-pass mean and sample variance of elementwise products `u[k] * v[k]`
/// (`S34`: avoids catastrophic cancellation of one-pass `s2 - s1 * m`).
fn cross_product_mean_var(u: &[f64], v: &[f64]) -> (f64, f64) {
    let n = u.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let m = u.iter().zip(v).map(|(&ui, &vi)| ui * vi).sum::<f64>() / n as f64;
    let var = if n > 1 {
        u.iter()
            .zip(v)
            .map(|(&ui, &vi)| (ui * vi - m).powi(2))
            .sum::<f64>()
            / (n - 1) as f64
    } else {
        0.0
    };
    (m, var)
}

/// Two-sample consistency gate between the reference ensemble `a` (effective size `n_a`)
/// and the stationary pool `b` (effective size `n_b`), Bonferroni over all tests at level
/// `alpha`.
///
/// Compares:
/// 1. Coordinate-wise 1st and 2nd moments (`2 d` tests).
/// 2. All standardized pairwise cross-products `z_i * z_j` for `i < j` (`d (d - 1) / 2`
///    tests across all dimensions), deterministically separating opposite-corner or
///    covariance-mismatch mode drops even when embedded in high-dimensional nuisance
///    coordinates (`S4`).
/// 3. `M = 16` deterministic Philox multi-scale Random Fourier Features `cos(w^T z)` and
///    `sin(w^T z)` (`2 M` tests), separating arbitrary higher-order joint mode drops.
#[doc(hidden)]
pub fn moments_agree(
    a: &[Vec<f64>],
    n_a: f64,
    b: &[Vec<f64>],
    n_b: f64,
    alpha: f64,
    seed: u64,
) -> bool {
    let d = a.first().map_or(0, Vec::len);
    if d == 0 || a.is_empty() || b.is_empty() {
        return false;
    }
    moments_agree_blocked(a, n_a, b, n_b, alpha, seed)
}

/// Unified BLAS-3 SYRK `moments_agree` (handles both `d > n` and `d <= n`):
/// - Single/two-pass row-major coordinate 1st & 2nd moments with early exit.
/// - Parallel chunked `faer` triangular SYRK (`Par::Seq`) for `Z Z^T` and `W W^T`
///   (`W_{i,t} = Z_{i,t}^2`) together with fused BLAS-3 RFF projections `Z^T W_rff^T`.
/// - Explicit `S34` cancellation guard: uses `(W W^T)_{ij} - n m_{ij}^2` only when
///   `>= 1e-4 * (W W^T)_{ij}`, falling back to exact two-pass `sum_t (z_{ti} z_{tj} - m)^2`
///   whenever cancellation could occur.
fn moments_agree_blocked(
    a: &[Vec<f64>],
    n_a_in: f64,
    b: &[Vec<f64>],
    n_b_in: f64,
    alpha: f64,
    seed: u64,
) -> bool {
    let d = a.first().map_or(0, Vec::len);
    let (na, nb) = (a.len(), b.len());
    let size = |n: f64, len: usize| {
        if n.is_finite() && n >= 1.0 {
            n
        } else {
            len as f64
        }
    };
    let (n_a, n_b) = (size(n_a_in, na), size(n_b_in, nb));

    // 1. Coordinate-wise 1st and 2nd moments in unit-stride row passes (zero column Vecs).
    let coord_moments = |xs: &[Vec<f64>]| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = xs.len();
        let inv_n = 1.0 / n as f64;
        let mut m1 = vec![0.0_f64; d];
        let mut m2 = vec![0.0_f64; d];
        for row in xs {
            for j in 0..d {
                let v = row[j];
                m1[j] += v;
                m2[j] += v * v;
            }
        }
        for j in 0..d {
            m1[j] *= inv_n;
            m2[j] *= inv_n;
        }
        let mut v1 = vec![0.0_f64; d];
        let mut v2 = vec![0.0_f64; d];
        if n >= 2 {
            let inv_nm1 = 1.0 / (n - 1) as f64;
            for row in xs {
                for j in 0..d {
                    let v = row[j];
                    let d1 = v - m1[j];
                    let d2 = v * v - m2[j];
                    v1[j] += d1 * d1;
                    v2[j] += d2 * d2;
                }
            }
            for j in 0..d {
                v1[j] *= inv_nm1;
                v2[j] *= inv_nm1;
            }
        }
        (m1, v1, m2, v2)
    };
    let (m1a, v1a, m2a, v2a) = coord_moments(a);
    let (m1b, v1b, m2b, v2b) = coord_moments(b);

    let n_pairs = d.saturating_mul(d.saturating_sub(1)) / 2;
    let n_rff = 16usize;
    let n_tests = (2 * d + n_pairs + 2 * n_rff).max(1);
    let z = norm_quantile(1.0 - alpha / (2.0 * n_tests as f64));
    let within = |ma: f64, mb: f64, va: f64, vb: f64| {
        let v = va.max(vb);
        (ma - mb).abs() <= z * (v / n_a + v / n_b).sqrt()
    };

    for j in 0..d {
        if !within(m1a[j], m1b[j], v1a[j], v1b[j]) || !within(m2a[j], m2b[j], v2a[j], v2b[j]) {
            return false;
        }
    }

    let inv_sd: Vec<f64> = v1a
        .iter()
        .map(|&v| {
            let sd = v.sqrt();
            if sd > 1e-12 { 1.0 / sd } else { 1.0 }
        })
        .collect();

    // Draw deterministic RFF weights in the exact same Philox stream order as reference.
    let mut rng = sampling::stream(
        seed,
        PhaseDomain::Resampling,
        0,
        StreamTag::Fit,
        0x5246_4631,
    );
    let scales = [0.5_f64, 1.0, 2.0];
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let mut w_rff_t = Mat::<f64>::zeros(d, n_rff);
    for r in 0..n_rff {
        let scale = scales[r % scales.len()] * inv_sqrt_d;
        for j in 0..d {
            w_rff_t[(j, r)] = scale * rng.normal_f64();
        }
    }

    // Small-dimension fast path: avoid `faer::Mat` allocation overhead for tiny `d < 16` or tiny `n`.
    if d < 16 || na < 8 || nb < 8 {
        let mut za_cols = vec![vec![0.0_f64; na]; d];
        let mut zb_cols = vec![vec![0.0_f64; nb]; d];
        for (t, row) in a.iter().enumerate() {
            for j in 0..d {
                za_cols[j][t] = (row[j] - m1a[j]) * inv_sd[j];
            }
        }
        for (t, row) in b.iter().enumerate() {
            for j in 0..d {
                zb_cols[j][t] = (row[j] - m1a[j]) * inv_sd[j];
            }
        }
        for i in 0..d {
            for j in (i + 1)..d {
                let (ma, va) = cross_product_mean_var(&za_cols[i], &za_cols[j]);
                let (mb, vb) = cross_product_mean_var(&zb_cols[i], &zb_cols[j]);
                let v = va.max(vb);
                if (ma - mb).abs() > z * (v / n_a + v / n_b).sqrt() {
                    return false;
                }
            }
        }
        let feat_stats_small = |cols: &[Vec<f64>], n: usize, r: usize| -> (f64, f64, f64, f64) {
            let mut dots = vec![0.0_f64; n];
            for t in 0..n {
                let mut s = 0.0;
                for j in 0..d {
                    s += w_rff_t[(j, r)] * cols[j][t];
                }
                dots[t] = s;
            }
            let stats = |sin: bool| {
                let apply = |v: f64| if sin { v.sin() } else { v.cos() };
                let m = dots.iter().map(|&v| apply(v)).sum::<f64>() / n as f64;
                let v = if n < 2 {
                    0.0
                } else {
                    dots.iter()
                        .map(|&x| {
                            let dd = apply(x) - m;
                            dd * dd
                        })
                        .sum::<f64>()
                        / (n - 1) as f64
                };
                (m, v)
            };
            let (mc, vc) = stats(false);
            let (ms, vs) = stats(true);
            (mc, vc, ms, vs)
        };
        for r in 0..n_rff {
            let (mca, vca, msa, vsa) = feat_stats_small(&za_cols, na, r);
            let (mcb, vcb, msb, vsb) = feat_stats_small(&zb_cols, nb, r);
            if !within(mca, mcb, vca, vcb) || !within(msa, msb, vsa, vsb) {
                return false;
            }
        }
        return true;
    }

    // Exact two-pass fallback for pairs triggering the S34 cancellation guard.
    let exact_pair_stats = |xs: &[Vec<f64>], i: usize, j: usize| -> (f64, f64) {
        let n = xs.len();
        let (mi, inv_i, mj, inv_j) = (m1a[i], inv_sd[i], m1a[j], inv_sd[j]);
        let mut s1 = 0.0;
        for row in xs {
            s1 += ((row[i] - mi) * inv_i) * ((row[j] - mj) * inv_j);
        }
        let m = s1 / n as f64;
        if n < 2 {
            return (m, 0.0);
        }
        let mut sse = 0.0;
        for row in xs {
            let u = ((row[i] - mi) * inv_i) * ((row[j] - mj) * inv_j);
            let dd = u - m;
            sse += dd * dd;
        }
        (m, sse / (n - 1) as f64)
    };

    let na_f = na as f64;
    let nb_f = nb as f64;
    let inv_na = 1.0 / na_f;
    let inv_nb = 1.0 / nb_f;
    let inv_nam1 = 1.0 / (na - 1) as f64;
    let inv_nbm1 = 1.0 / (nb - 1) as f64;
    let inv_n_sum = 1.0 / n_a + 1.0 / n_b;
    let z2_inv_n = z * z * inv_n_sum;

    let pair_ok = |ga_ij: f64, ha_ij: f64, gb_ij: f64, hb_ij: f64, i: usize, j: usize| -> bool {
        let mut ma = ga_ij * inv_na;
        let raw_sse_a = ha_ij - na_f * ma * ma;
        let va = if raw_sse_a >= 1e-4 * ha_ij && ha_ij.is_finite() && ma.is_finite() {
            raw_sse_a * inv_nam1
        } else {
            let (me, ve) = exact_pair_stats(a, i, j);
            ma = me;
            ve
        };

        let mut mb = gb_ij * inv_nb;
        let raw_sse_b = hb_ij - nb_f * mb * mb;
        let vb = if raw_sse_b >= 1e-4 * hb_ij && hb_ij.is_finite() && mb.is_finite() {
            raw_sse_b * inv_nbm1
        } else {
            let (me, ve) = exact_pair_stats(b, i, j);
            mb = me;
            ve
        };

        let v = va.max(vb);
        let diff = ma - mb;
        let diff2 = diff * diff;
        let thresh2 = z2_inv_n * v;
        if diff2.is_finite() && thresh2.is_finite() {
            if diff2 <= thresh2 * (1.0 - 1e-12) {
                return true;
            }
            if diff2 > thresh2 * (1.0 + 1e-12) {
                return false;
            }
        }
        diff.abs() <= z * (v / n_a + v / n_b).sqrt()
    };

    // 2. Choose parallelization axis by aspect ratio so neither `d > n` nor `n >= d` wastes
    //    memory or reduction work:
    //    - High-d / moderate-n (`d >= 128 && na.max(nb) <= 1024`): pack `Z` and `W` (`d x n`)
    //      once, then parallelize across equal-area lower-triangular row strips of `d x d`
    //      with zero `d x d` replication and zero reduction.
    //    - Large-n (`na.max(nb) > 1024` or `d < 128`): parallelize across sample chunks with
    //      cache-friendly 256-col panels and `Par::Seq` triangular SYRK.
    let (rff_a, rff_b) = if d >= 128 && na.max(nb) <= 1024 {
        let pack_zw = |xs: &[Vec<f64>]| -> (Mat<f64>, Mat<f64>) {
            let n = xs.len();
            let mut z_mat = Mat::<f64>::zeros(d, n);
            let mut w_mat = Mat::<f64>::zeros(d, n);
            for (t, row) in xs.iter().enumerate() {
                if let (Some(zs), Some(ws)) = (
                    z_mat.col_mut(t).try_as_col_major_mut(),
                    w_mat.col_mut(t).try_as_col_major_mut(),
                ) {
                    let zd = zs.as_slice_mut();
                    let wd = ws.as_slice_mut();
                    for j in 0..d {
                        let zv = (row[j] - m1a[j]) * inv_sd[j];
                        zd[j] = zv;
                        wd[j] = zv * zv;
                    }
                } else {
                    for j in 0..d {
                        let zv = (row[j] - m1a[j]) * inv_sd[j];
                        z_mat[(j, t)] = zv;
                        w_mat[(j, t)] = zv * zv;
                    }
                }
            }
            (z_mat, w_mat)
        };
        let (za, wa) = pack_zw(a);
        let (zb, wb) = pack_zw(b);

        // Equal-area row-strip boundaries `r_s = round(d * sqrt(s / P))`.
        let n_strips = (d / 64).clamp(2, 16);
        let mut bounds = Vec::with_capacity(n_strips + 1);
        bounds.push(0usize);
        for s in 1..n_strips {
            let r = ((d as f64) * ((s as f64) / (n_strips as f64)).sqrt()).round() as usize;
            let prev = *bounds.last().unwrap_or(&0);
            bounds.push(r.clamp(prev, d));
        }
        bounds.push(d);

        let strip_ok: Vec<bool> = par_map(n_strips, |s| {
            let r0 = bounds[s];
            let r1 = bounds[s + 1];
            let h = r1 - r0;
            if h == 0 {
                return true;
            }
            let compute_strip = |m_mat: &Mat<f64>| -> Mat<f64> {
                let mut out = Mat::<f64>::zeros(h, r1);
                let top = m_mat.as_ref().subrows(r0, h);
                if r0 > 0 {
                    matmul(
                        out.as_mut().subcols_mut(0, r0),
                        Accum::Replace,
                        top,
                        m_mat.as_ref().subrows(0, r0).transpose(),
                        1.0,
                        Par::Seq,
                    );
                }
                tri_matmul(
                    out.as_mut().subcols_mut(r0, h),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    top,
                    BlockStructure::Rectangular,
                    top.transpose(),
                    BlockStructure::Rectangular,
                    1.0,
                    Par::Seq,
                );
                out
            };
            let ga_s = compute_strip(&za);
            let ha_s = compute_strip(&wa);
            let gb_s = compute_strip(&zb);
            let hb_s = compute_strip(&wb);
            for local_i in 0..h {
                let i = r0 + local_i;
                for j in 0..i {
                    if !pair_ok(
                        ga_s[(local_i, j)],
                        ha_s[(local_i, j)],
                        gb_s[(local_i, j)],
                        hb_s[(local_i, j)],
                        i,
                        j,
                    ) {
                        return false;
                    }
                }
            }
            true
        });
        if strip_ok.into_iter().any(|ok| !ok) {
            return false;
        }

        let mut rff_a = Mat::<f64>::zeros(na, n_rff);
        let mut rff_b = Mat::<f64>::zeros(nb, n_rff);
        matmul(
            rff_a.as_mut(),
            Accum::Replace,
            za.as_ref().transpose(),
            w_rff_t.as_ref(),
            1.0,
            Par::Seq,
        );
        matmul(
            rff_b.as_mut(),
            Accum::Replace,
            zb.as_ref().transpose(),
            w_rff_t.as_ref(),
            1.0,
            Par::Seq,
        );
        (rff_a, rff_b)
    } else {
        let gram_and_rff = |xs: &[Vec<f64>]| -> (Mat<f64>, Mat<f64>, Mat<f64>) {
            let n = xs.len();
            let work = n.saturating_mul(d).saturating_mul(d);
            let n_tasks = if work < 524_288 {
                1
            } else {
                (n / 256).clamp(2, 12).min((work / 2_097_152).max(1))
            };
            const PANEL_COLS: usize = 256;

            let partials: Vec<(Mat<f64>, Mat<f64>, Mat<f64>)> = par_map(n_tasks, |tid| {
                let start = tid * n / n_tasks;
                let end = (tid + 1) * n / n_tasks;
                let task_len = end - start;
                let mut g_acc = Mat::<f64>::zeros(d, d);
                let mut h_acc = Mat::<f64>::zeros(d, d);
                let mut rff_chunk = Mat::<f64>::zeros(task_len, n_rff);

                let max_panel = task_len.min(PANEL_COLS);
                let mut z_panel = Mat::<f64>::zeros(d, max_panel);
                let mut w_panel = Mat::<f64>::zeros(d, max_panel);

                let mut pos = start;
                while pos < end {
                    let panel_end = (pos + PANEL_COLS).min(end);
                    let cols = panel_end - pos;
                    for k in 0..cols {
                        let row = &xs[pos + k];
                        let z_col = z_panel.col_mut(k);
                        let w_col = w_panel.col_mut(k);
                        if let (Some(zs), Some(ws)) =
                            (z_col.try_as_col_major_mut(), w_col.try_as_col_major_mut())
                        {
                            let zd = zs.as_slice_mut();
                            let wd = ws.as_slice_mut();
                            for j in 0..d {
                                let zv = (row[j] - m1a[j]) * inv_sd[j];
                                zd[j] = zv;
                                wd[j] = zv * zv;
                            }
                        } else {
                            for j in 0..d {
                                let zv = (row[j] - m1a[j]) * inv_sd[j];
                                z_panel[(j, k)] = zv;
                                w_panel[(j, k)] = zv * zv;
                            }
                        }
                    }
                    let z_sub = z_panel.as_ref().subcols(0, cols);
                    let w_sub = w_panel.as_ref().subcols(0, cols);
                    tri_matmul(
                        g_acc.as_mut(),
                        BlockStructure::TriangularLower,
                        Accum::Add,
                        z_sub,
                        BlockStructure::Rectangular,
                        z_sub.transpose(),
                        BlockStructure::Rectangular,
                        1.0,
                        Par::Seq,
                    );
                    tri_matmul(
                        h_acc.as_mut(),
                        BlockStructure::TriangularLower,
                        Accum::Add,
                        w_sub,
                        BlockStructure::Rectangular,
                        w_sub.transpose(),
                        BlockStructure::Rectangular,
                        1.0,
                        Par::Seq,
                    );
                    let rff_dst = rff_chunk.as_mut().subrows_mut(pos - start, cols);
                    matmul(
                        rff_dst,
                        Accum::Replace,
                        z_sub.transpose(),
                        w_rff_t.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                    pos = panel_end;
                }
                (g_acc, h_acc, rff_chunk)
            });

            let mut iter = partials.into_iter();
            let (mut g_tot, mut h_tot, first_rff) = iter.next().unwrap_or_else(|| {
                (
                    Mat::<f64>::zeros(d, d),
                    Mat::<f64>::zeros(d, d),
                    Mat::<f64>::zeros(0, n_rff),
                )
            });
            let mut rff_all = Mat::<f64>::zeros(n, n_rff);
            let mut row_off = first_rff.nrows();
            for r in 0..n_rff {
                for t in 0..row_off {
                    rff_all[(t, r)] = first_rff[(t, r)];
                }
            }
            for (gp, hp, rp) in iter {
                for j in 0..d {
                    for i in j..d {
                        g_tot[(i, j)] += gp[(i, j)];
                        h_tot[(i, j)] += hp[(i, j)];
                    }
                }
                let rows = rp.nrows();
                for r in 0..n_rff {
                    for t in 0..rows {
                        rff_all[(row_off + t, r)] = rp[(t, r)];
                    }
                }
                row_off += rows;
            }
            (g_tot, h_tot, rff_all)
        };

        let (ga, ha, rff_a) = gram_and_rff(a);
        let (gb, hb, rff_b) = gram_and_rff(b);

        for j in 0..d {
            let ga_col = ga.col(j);
            let ha_col = ha.col(j);
            let gb_col = gb.col(j);
            let hb_col = hb.col(j);
            for i in (j + 1)..d {
                if !pair_ok(ga_col[i], ha_col[i], gb_col[i], hb_col[i], i, j) {
                    return false;
                }
            }
        }
        (rff_a, rff_b)
    };

    // 3. Deterministic multi-scale RFF cos/sin checks on contiguous columns of `rff_a`/`rff_b`.
    let feat_stats = |col: &[f64], sin: bool| -> (f64, f64) {
        let n = col.len();
        let apply = |v: f64| if sin { v.sin() } else { v.cos() };
        let m = col.iter().map(|&v| apply(v)).sum::<f64>() / n as f64;
        let v = if n < 2 {
            0.0
        } else {
            col.iter()
                .map(|&x| {
                    let dd = apply(x) - m;
                    dd * dd
                })
                .sum::<f64>()
                / (n - 1) as f64
        };
        (m, v)
    };
    for r in 0..n_rff {
        let col_a = rff_a.col(r).try_as_col_major();
        let col_b = rff_b.col(r).try_as_col_major();
        let buf_a: Vec<f64>;
        let buf_b: Vec<f64>;
        let sa = match col_a {
            Some(c) => c.as_slice(),
            None => {
                buf_a = (0..na).map(|t| rff_a[(t, r)]).collect();
                &buf_a
            }
        };
        let sb = match col_b {
            Some(c) => c.as_slice(),
            None => {
                buf_b = (0..nb).map(|t| rff_b[(t, r)]).collect();
                &buf_b
            }
        };
        let (mca, vca) = feat_stats(sa, false);
        let (mcb, vcb) = feat_stats(sb, false);
        if !within(mca, mcb, vca, vcb) {
            return false;
        }
        let (msa, vsa) = feat_stats(sa, true);
        let (msb, vsb) = feat_stats(sb, true);
        if !within(msa, msb, vsa, vsb) {
            return false;
        }
    }

    true
}

/// Dense reference implementation of [`moments_agree`] (retained as the reference in tests).
#[cfg(test)]
fn moments_agree_dense(
    a: &[Vec<f64>],
    n_a: f64,
    b: &[Vec<f64>],
    n_b: f64,
    alpha: f64,
    seed: u64,
) -> bool {
    let d = a.first().map_or(0, Vec::len);
    if d == 0 || a.is_empty() || b.is_empty() {
        return false;
    }
    let size = |n: f64, len: usize| {
        if n.is_finite() && n >= 1.0 {
            n
        } else {
            len as f64
        }
    };
    let (n_a, n_b) = (size(n_a, a.len()), size(n_b, b.len()));

    // Precompute column-major standardized coordinates for zero-allocation pair loops.
    let mut za_cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    let mut zb_cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    for j in 0..d {
        let col_a: Vec<f64> = a.iter().map(|x| x[j]).collect();
        let m = mean(&col_a);
        let sd = variance(&col_a).sqrt();
        let inv = if sd > 1e-12 { 1.0 / sd } else { 1.0 };
        za_cols.push(col_a.into_iter().map(|v| (v - m) * inv).collect());
        zb_cols.push(b.iter().map(|x| (x[j] - m) * inv).collect());
    }

    let n_cross = d.saturating_mul(d.saturating_sub(1)) / 2;
    let n_rff = 16usize;
    let n_tests = (2 * d + n_cross + 2 * n_rff).max(1);
    let z = norm_quantile(1.0 - alpha / (2.0 * n_tests as f64));
    let test_pair = |fa: &[f64], fb: &[f64]| -> bool {
        let v = variance(fa).max(variance(fb));
        (mean(fa) - mean(fb)).abs() <= z * (v / n_a + v / n_b).sqrt()
    };

    // 1. Coordinate-wise 1st and 2nd moments.
    for j in 0..d {
        for p in [1, 2] {
            let fa: Vec<f64> = a.iter().map(|x| x[j].powi(p)).collect();
            let fb: Vec<f64> = b.iter().map(|x| x[j].powi(p)).collect();
            if !test_pair(&fa, &fb) {
                return false;
            }
        }
    }

    // 2. All pairwise standardized cross-products z_i * z_j (zero dimension cutoff).
    for i in 0..d {
        let ua = &za_cols[i];
        let ub = &zb_cols[i];
        for j in (i + 1)..d {
            let (ma, va) = cross_product_mean_var(ua, &za_cols[j]);
            let (mb, vb) = cross_product_mean_var(ub, &zb_cols[j]);
            let v = va.max(vb);
            if (ma - mb).abs() > z * (v / n_a + v / n_b).sqrt() {
                return false;
            }
        }
    }

    // 3. Deterministic multi-scale Random Fourier Features (cos / sin) over standardized space.
    let mut rng = sampling::stream(
        seed,
        PhaseDomain::Resampling,
        0,
        StreamTag::Fit,
        0x5246_4631,
    );
    let scales = [0.5_f64, 1.0, 2.0];
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    for r in 0..n_rff {
        let scale = scales[r % scales.len()] * inv_sqrt_d;
        let w: Vec<f64> = (0..d).map(|_| scale * rng.normal_f64()).collect();
        let dots_a: Vec<f64> = (0..a.len())
            .map(|t| (0..d).map(|j| w[j] * za_cols[j][t]).sum::<f64>())
            .collect();
        let dots_b: Vec<f64> = (0..b.len())
            .map(|t| (0..d).map(|j| w[j] * zb_cols[j][t]).sum::<f64>())
            .collect();
        let ca: Vec<f64> = dots_a.iter().map(|t| t.cos()).collect();
        let cb: Vec<f64> = dots_b.iter().map(|t| t.cos()).collect();
        if !test_pair(&ca, &cb) {
            return false;
        }
        let sa: Vec<f64> = dots_a.iter().map(|t| t.sin()).collect();
        let sb: Vec<f64> = dots_b.iter().map(|t| t.sin()).collect();
        if !test_pair(&sa, &sb) {
            return false;
        }
    }

    true
}

fn moments(xs: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let d = xs.first().map_or(0, Vec::len);
    let col = |j: usize| xs.iter().map(|x| x[j]).collect::<Vec<f64>>();
    (
        (0..d).map(|j| mean(&col(j))).collect(),
        (0..d).map(|j| variance(&col(j))).collect(),
    )
}

/// Run the TCE.
///
/// # Errors
/// [`VNextError::InvalidInput`] for invalid prices; [`VNextError::NoFinitePoint`] if no
/// finite starting point exists; propagated numerical errors.
#[allow(clippy::too_many_lines)]
pub fn run_tce(target: &dyn Target, cfg: &TceConfig) -> Result<TceOutput, VNextError> {
    cfg.contract.validate()?;
    let counter = EvalCounter::new();
    let tgt = Counted::new(target, &counter);
    let d = target.dim();
    let n_req = cfg.contract.n_req();
    let seed = cfg.contract.seed;
    let reference = reference(&tgt, cfg)?;

    // Waste-free layout N = M P >= n_req: short chains, many ancestors (at least one lane
    // per free parallel slot). See [`WASTE_FREE_STEPS`]. With several located basins the
    // mode masses are fixed by the resampled ancestors (`n_eff = M x islands`), so the
    // ancestor count is raised to give `n_eff >= n_req`.
    let (w_free, _) = cfg
        .hardware
        .free_width(cfg.contract.memory_bytes)
        .unwrap_or((1, 1.0));
    let steps_per_lane = WASTE_FREE_STEPS;
    let mut lanes = n_req.div_ceil(steps_per_lane).max(w_free).max(2);
    let mut n_particles = lanes * steps_per_lane;

    // Pilot Depth-1 IS: selects the depth only (its weights never enter a reported
    // estimate); with several basins, half of it first reweights the reference.
    let (mut q0, mut basins, mut pilot_is, mut basin_weights) =
        reweighted_pilot(&tgt, reference, n_particles, seed);

    let k_gate = 0.5_f64.min(1.0 - 1.0 / (n_particles as f64).log10().max(1.0 + f64::EPSILON));
    let initial_k_hat = batch_k_hat(&pilot_is);
    let initial_unimodal_certified = basins.as_ref().is_some_and(|b| b.len() == 1)
        && matches!(initial_k_hat, Some(k) if k < k_gate)
        && pilot_is.log_weights.iter().all(|w| w.is_finite());

    // Split-Pilot FrozenTransform Lift (Upgrade A): fit T strictly on Pilot Half A /
    // Pathfinder data (including hier::FunnelTransform composed with affine whitening),
    // freeze T, and accept iff it strictly beats Identity on independent Half B at
    // confidence 1 - alpha with evidence-mass preservation and k_hat guard (F-11).
    // Skipped when Pathfinder + pilot IS already certifies a single smooth basin
    // (`k_hat < k_gate`) with zero magic numbers.
    let mut frozen_tgt: Option<TransformedTarget<'_>> = None;
    let tf_budget = (d * n_req * 4)
        .max(4_000)
        .min(cfg.contract.budget_evals / 20);
    let high_d_sym_multimodal = hmc::dense_cov_dof(d)
        .is_none_or(|p_cov_full| p_cov_full > cfg.contract.budget_evals)
        && basins.as_ref().is_some_and(|b| b.len() >= 2)
        && !k_certified(initial_k_hat);
    if !initial_unimodal_certified
        && !high_d_sym_multimodal
        && !cfg.uses_caller_q0()
        && d >= 2
        && cfg.contract.budget_evals >= 512
        && counter.total() + (tf_budget as u64) < (cfg.contract.budget_evals as u64) / 2
    {
        // Keep the original-coordinate pilot immutable so Candidate 2 always fits on
        // original target coordinates and both candidates gate against Identity on
        // disjoint validation seed streams.
        let orig_pilot_is = pilot_is.clone();
        let mut best_ess = orig_pilot_is.ess;
        // Candidate 1: standard FrozenTransform (affine + algo funnel/shear) fitted on Half A.
        if let Some(tf) = fit_candidate_transform(&tgt, seed, tf_budget) {
            let t_tgt = TransformedTarget::new(&tgt, tf);
            let mut cfg1 = cfg.clone();
            // Fresh discovery on the transformed target: prepared basins
            // and the caller mixture live in original coordinates.
            cfg1.prepared_basins = None;
            cfg1.q0 = None;
            cfg1.contract.seed = seed ^ 0x4341_4E31;
            if let Ok(ref_z) = self::reference(&t_tgt, &cfg1) {
                let (q0_z, basins_z, half_b_z, bw_z) =
                    reweighted_pilot(&t_tgt, ref_z, n_particles, seed ^ 0x4341_4E31);
                if transform_beats_identity(&half_b_z, &orig_pilot_is, cfg.contract.alpha)
                    && half_b_z.ess > best_ess
                {
                    best_ess = half_b_z.ess;
                    q0 = q0_z;
                    basins = basins_z;
                    pilot_is = half_b_z;
                    basin_weights = bw_z;
                    frozen_tgt = Some(t_tgt);
                }
            }
        }
        // Candidate 2: zero-magic-number hier::FunnelTransform fitted on the immutable
        // original-coordinate Half-A resampled draws, composed with affine whitening.
        let half_a_draws = resample_draws(
            &orig_pilot_is.draws,
            &orig_pilot_is.log_weights,
            n_particles,
            seed ^ TRANSFORM_FIT_TAG ^ 0x4655_4E4E,
        );
        let ft = hier::FunnelTransform::fit_from_draws(d, &half_a_draws, cfg.contract.alpha);
        if ft.n_edges() > 0 {
            let funnel_only = hier::FunnelTarget::new(&tgt, ft.clone());
            if let Some(tf_inner) =
                fit_candidate_transform(&funnel_only, seed ^ 0x4655_4E4E, tf_budget)
            {
                let t_tgt = TransformedTarget::with_funnel(&tgt, ft, tf_inner);
                let mut cfg2 = cfg.clone();
                cfg2.prepared_basins = None;
                cfg2.q0 = None;
                cfg2.contract.seed = seed ^ 0x4341_4E32;
                if let Ok(ref_z) = self::reference(&t_tgt, &cfg2) {
                    let (q0_z, basins_z, half_b_z, bw_z) =
                        reweighted_pilot(&t_tgt, ref_z, n_particles, seed ^ 0x4341_4E32);
                    if transform_beats_identity(&half_b_z, &orig_pilot_is, cfg.contract.alpha)
                        && half_b_z.ess > best_ess
                    {
                        q0 = q0_z;
                        basins = basins_z;
                        pilot_is = half_b_z;
                        basin_weights = bw_z;
                        frozen_tgt = Some(t_tgt);
                    }
                }
            }
        }
    }
    let active_tgt: &dyn Target = frozen_tgt.as_ref().map_or(&tgt as &dyn Target, |t| t);
    let n_basins = basins.as_ref().map(Vec::len);
    let multimodal = n_basins.is_some_and(|k| k >= 2);
    let reference_certificate = q0.domination_certificate();
    let defensive_kl_upper = q0.defensive_weight().map(proposal::defensive_kl_upper);
    let finite: Vec<f64> = pilot_is
        .log_weights
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let var_lw = if finite.len() > 1 {
        variance(&finite)
    } else {
        f64::INFINITY
    };
    let pilot_k_hat = batch_k_hat(&pilot_is);
    // The ensemble may veto the stationary chains only when the pilot certified that the
    // reference covers the posterior.
    let ensemble_certified = k_certified(pilot_k_hat);
    let c_batch = cfg.hardware.cost(lanes).unwrap_or(1.0);
    let l_typ = (QUARTER_PERIOD * (d.max(1) as f64).powf(0.25)).ceil();
    let tempering = optimal_tempering_step(
        c_batch,
        (steps_per_lane - 1) as f64 * l_typ * c_batch,
        cfg.contract.var_budget(),
        n_particles,
        var_lw.min(f64::MAX).sqrt(),
    );
    let is_ok = matches!(pilot_k_hat, Some(k) if k < k_gate) && var_lw.is_finite();
    let depth = cfg
        .force_depth
        .unwrap_or(if tempering.n_temperatures == 0 && is_ok {
            0
        } else {
            tempering.n_temperatures.max(1)
        });
    // When multiple distinct basins were located and the pilot reference already covers
    // them cleanly (`pilot_k_hat < 0.7`), mode masses are fixed by the resampled ancestors
    // (`n_eff = M x islands`), so raise the ancestor count to meet `n_req`.
    if multimodal && ensemble_certified {
        lanes = lanes.max(n_req.div_ceil(ISLANDS));
        n_particles = lanes * steps_per_lane;
    }
    let budget = cfg.contract.budget_evals;
    // Pre-trained metric of the single located basin (Pathfinder covariance), gated by
    // the exact degrees-of-freedom / budget condition `d*(d+1)/2 <= budget` so high-D
    // problems never pay O(d^3) dense Cholesky/eigendecomposition overhead.
    let p_cov_within_budget = hmc::dense_cov_dof(d).is_some_and(|p_cov| p_cov <= budget);
    let basin_metric = basins.as_ref().filter(|b| b.len() == 1).map(|b| {
        if p_cov_within_budget {
            Metric::Dense(b[0].q.chol.clone())
        } else {
            let chol = &b[0].q.chol;
            let diag: Vec<f64> = (0..d)
                .map(|i| {
                    let v: f64 = chol[i * d..=i * d + i].iter().map(|x| x * x).sum();
                    if v.is_finite() && v > 0.0 { v } else { 1.0 }
                })
                .collect();
            Metric::Diag(diag)
        }
    });

    // Unimodal T2 fast path: only draws are requested, one basin was located, and the
    // depth law asks for tempering (depth 0 is already a single cheap IS batch).
    //
    // When `pilot_k_hat < 0.7`, the pilot IS batch has finite variance and verifies the
    // stationary chains via `moments_agree`. In higher dimensions (`d >= 12`), a small
    // 100-particle IS batch from a finite-history BFGS Gaussian routinely has
    // `pilot_k_hat >= 0.7` even on clean log-concave unimodal posteriors (e.g. 26-D GLMs),
    // so we allow speculative `PooledNuts` seeded directly from the single Pathfinder basin
    // and accept only when all chains converge cleanly with zero divergences.
    let t2_draws_eligible = cfg.contract.target_tier == RequestedTier::T2
        && !cfg.uses_caller_q0()
        && !cfg.require_evidence
        && !cfg.coupled
        && cfg.force_depth.is_none()
        && cfg.stationary
        && depth >= 1;
    let unimodal_t2 = t2_draws_eligible && n_basins == Some(1);
    let pilot_reliable = ensemble_certified;
    let high_d_unimodal_fast = unimodal_t2 && !pilot_reliable && d >= 2;
    let fast_eligible = (unimodal_t2 && pilot_reliable) || high_d_unimodal_fast;
    #[cfg(feature = "benchmark")]
    experiment::phase("speculative_stationary");
    let mut stationary = None;
    let mut width = None;
    if fast_eligible {
        let pilot_draws = if pilot_reliable {
            resample_draws(
                &pilot_is.draws,
                &pilot_is.log_weights,
                n_particles,
                seed ^ PILOT_RESAMPLE_TAG,
            )
        } else if let Some(bs) = basins.as_ref().filter(|b| !b.is_empty()) {
            let mut rng = sampling::stream(seed, PhaseDomain::Pilot, 0, StreamTag::Proposal, 77);
            (0..n_particles)
                .map(|i| bs[i % bs.len()].q.sample(&mut rng))
                .collect()
        } else {
            Vec::new()
        };
        // A failed speculative continuation (e.g. no finite chain start) simply falls
        // back to the full ensemble path. Enforce a hard cap of half the remaining budget
        // via `SpecBudgetTarget` so initialization or mid-window leapfrog trajectories can
        // never consume the evaluations reserved for the SMC fallback.
        let spec_budget = (budget as u64).saturating_sub(counter.total()) / 2;
        let spec_tgt = SpecBudgetTarget::new(active_tgt, spec_budget);
        let has_funnel = frozen_tgt.as_ref().is_some_and(|t| t.funnel().is_some());
        let spec_rb_fn = |z: &[f64]| {
            frozen_tgt
                .as_ref()
                .map_or_else(|| z.to_vec(), |t| t.push_forward(z))
        };
        let spec_rb_map: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)> =
            frozen_tgt.is_some().then_some(&spec_rb_fn);
        if !pilot_draws.is_empty()
            && spec_budget >= 256
            && let Ok((out, dec)) = continuation(
                &spec_tgt,
                cfg,
                &pilot_draws,
                basins.as_deref(),
                None,
                basin_metric.clone(),
                spec_budget,
                high_d_unimodal_fast || has_funnel,
                &[],
                spec_rb_map,
            )
        {
            counter.add_grads(out.external_evals);
            width = dec;
            let pooled = out.pooled();
            let exhausted = spec_tgt.remaining.load(Ordering::Relaxed) == 0;
            let agree = !exhausted
                && if pilot_reliable {
                    // Unimodal pilot agreement: converged chains must have zero divergences
                    // and reproduce the pilot IS ensemble (a secondary mode or un-traversed
                    // funnel neck would show up as divergences or moment mismatch).
                    out.converged
                        && out.n_divergent == 0
                        && moments_agree(
                            &pilot_draws,
                            pilot_is.ess,
                            &pooled,
                            out.convergence.ess_bulk,
                            cfg.contract.alpha,
                            seed,
                        )
                } else {
                    // High-D unimodal fast path: require clean zero-divergence PooledNuts
                    // convergence across all chains; any divergence or R-hat failure falls
                    // through to SMC.
                    out.kernel == crate::laws::StationaryKernel::PooledNuts
                        && out.converged
                        && out.n_divergent == 0
                        && out.convergence.split_rhat <= 1.02
                        && out.convergence.nested_rhat <= 1.02
                };
            if agree {
                let mut out = out;
                let mut final_draws = pooled;
                let mut rb_moments: Option<(Vec<f64>, Vec<f64>)> = if out.rb.n > 0 {
                    Some((out.rb.mean(), out.rb.var()))
                } else {
                    None
                };
                #[cfg(feature = "benchmark")]
                experiment::phase("readout");
                let mut polish_diag = None;
                let mut draws_in_theta = false;
                if let Some(pol) = polish::try_polish_readout_with_transform(
                    active_tgt,
                    frozen_tgt.as_ref(),
                    &final_draws,
                    out.convergence.ess_bulk,
                    basins.as_deref(),
                    &cfg.contract,
                    budget.saturating_sub(counter.total() as usize),
                    moments_agree,
                ) {
                    polish_diag = Some(pol.diagnostics());
                    final_draws = pol.draws;
                    rb_moments = Some((pol.mean, pol.var));
                    draws_in_theta = frozen_tgt.is_some();
                }
                if let Some(t_tgt) = &frozen_tgt {
                    pilot_is.draws = t_tgt.push_forward_batch(&pilot_is.draws);
                    for chain in &mut out.chains {
                        *chain = t_tgt.push_forward_batch(chain);
                    }
                    if !draws_in_theta {
                        final_draws = t_tgt.push_forward_batch(&final_draws);
                    }
                }
                let (mean_v, var_v) = rb_moments.unwrap_or_else(|| moments(&final_draws));
                let draws_theta = final_draws;
                let n_evals = counter.total();
                return Ok(TceOutput {
                    log_z: f64::NAN,
                    evidence_complete: false,
                    log_z_se: f64::NAN,
                    tempering,
                    width,
                    pilot_is,
                    production_is: None,
                    pilot_k_hat,
                    smc_runs: Vec::new(),
                    ladder: Vec::new(),
                    mbar: None,
                    gls: None,
                    stationary: Some(out),
                    coupled: None,
                    draws: draws_theta,
                    readout: Readout::Stationary,
                    stationary_consistent: Some(true),
                    mean: mean_v,
                    var: var_v,
                    n_evals,
                    polish: polish_diag,
                    completed: n_evals <= budget as u64,
                    n_collapse: 0,
                    n_basins,
                    fast_path: true,
                    island_worst_case_evals: 0,
                    basin_weights,
                    reference_certificate,
                    defensive_kl_upper,
                    ensemble_certified,
                });
            }
            // Not verified: if the chains converged cleanly without divergences (e.g.
            // unimodal-vs-multimodal moment mismatch), keep them to check against the
            // ensemble; if they diverged or failed to converge (e.g. funnel geometry),
            // discard them so the post-SMC FunnelTransform / ASIS continuation runs.
            if out.converged && out.n_divergent == 0 {
                stationary = Some(out);
            }
        }
    }

    #[cfg(feature = "benchmark")]
    experiment::phase("ensemble");
    let mut completed = true;
    let mut smc_runs = Vec::new();
    let mut ladder = Vec::new();
    let mut mbar_sol = None;
    let mut gls = None;
    let mut n_collapse = 0;
    let mut production_is = None;
    let mut evidence_complete = true;
    let mut island_worst_case_evals = 0;
    // Effective size of the ensemble's mode masses.
    let n_eff_ensemble;
    let (log_z, log_z_se, mut draws) = if depth == 0 {
        // Fresh production batch on disjoint substreams sized from remaining budget
        // independently of pilot weights, so its weight mean remains unbiased for Z. The
        // evidence is complete iff the scheduled batch ran in full — never conditioned on
        // the realized `Z_hat > 0` (`F-11`).
        let remaining = budget.saturating_sub(counter.total() as usize);
        let prod_n = n_particles.min(remaining);
        if prod_n < 2 {
            evidence_complete = false;
            completed = false;
            n_eff_ensemble = 0.0;
            (f64::NAN, f64::NAN, Vec::new())
        } else {
            let prod = depth1_is(active_tgt, q0.as_ref(), prod_n, seed);
            evidence_complete = prod_n == n_particles;
            if prod_n < n_particles {
                completed = false;
            }
            let has_finite = prod.log_weights.iter().any(|w| w.is_finite());
            let draws = if has_finite {
                n_eff_ensemble = prod.ess;
                resample_draws(&prod.draws, &prod.log_weights, prod_n, seed)
            } else {
                // Zero importance mass: nothing to resample (never zero-density points).
                completed = false;
                n_eff_ensemble = 0.0;
                Vec::new()
            };
            let out = (prod.log_z, prod.log_z_se, draws);
            production_is = Some(prod);
            out
        }
    } else {
        let settings = SmcSettings {
            lanes,
            steps_per_lane,
            cess_fraction: tempering.cess_fraction,
            seed,
            max_evals: budget.saturating_sub(counter.total() as usize),
        };
        let (frozen, pilot) = smc_pass(active_tgt, q0.as_ref(), &settings, None, 0);
        completed &= pilot.reached_beta_one;
        ladder = frozen;
        // F-11: the frozen ladder fixes every island's worst-case cost deterministically;
        // each island gets an equal share reserved up front, so no island's realized cost
        // can starve another, and an island whose share covers the worst case never stops
        // mid-pass. Islands are independent and run concurrently.
        island_worst_case_evals = frozen_pass_worst_case_evals(&settings, &ladder);
        let share = budget.saturating_sub(counter.total() as usize) / ISLANDS;
        let island_settings = SmcSettings {
            max_evals: share,
            ..settings
        };
        let runs = crate::par::par_map(ISLANDS, |i| {
            smc_pass(
                active_tgt,
                q0.as_ref(),
                &island_settings,
                Some(&ladder),
                i as u64 + 1,
            )
            .1
        });
        for run in runs {
            completed &= run.reached_beta_one;
            evidence_complete &= run.reached_beta_one;
            n_collapse += run.n_collapse;
            smc_runs.push(run);
        }
        let lz: Vec<f64> = smc_runs.iter().map(|r| r.log_z).collect();
        let log_z = logsumexp(&lz) - (lz.len() as f64).ln();
        let rel: Vec<f64> = lz.iter().map(|l| (l - log_z).exp()).collect();
        let island_se = (variance(&rel) / rel.len() as f64).sqrt();
        // StateGraph over rungs 0..T.
        let t = ladder.len();
        let mut g = StateGraph::new(t + 1);
        g.anchor(0, 0.0);
        for run in &smc_runs {
            for (s, st) in run.stages.iter().enumerate() {
                let cess = st.cess_fraction.max(f64::MIN_POSITIVE);
                g.add_edge(
                    s,
                    s + 1,
                    st.log_increment,
                    (1.0 / cess - 1.0).max(0.0) / n_particles as f64 + f64::EPSILON,
                );
            }
        }
        gls = g.solve().ok();
        // MBAR over the first island's rungs.
        if let Some(run) = smc_runs.first() {
            let betas: Vec<f64> = std::iter::once(0.0)
                .chain(ladder.iter().map(|p| p.beta))
                .collect();
            let pooled: Vec<(f64, f64)> = run.stage_samples.iter().flatten().copied().collect();
            let counts: Vec<usize> = run.stage_samples.iter().map(Vec::len).collect();
            let log_q: Vec<Vec<f64>> = betas
                .iter()
                .map(|b| {
                    pooled
                        .iter()
                        .map(|(lq, a)| if *b == 0.0 { *lq } else { lq + b * a })
                        .collect()
                })
                .collect();
            if betas.len() == counts.len() {
                mbar_sol = mbar(&log_q, &counts, 0.0).ok();
            }
        }
        let gls_se = gls
            .as_ref()
            .map_or(0.0, |s| s.se.get(t).copied().unwrap_or(0.0));
        let mut draws: Vec<Vec<f64>> = smc_runs
            .iter()
            .flat_map(|r| r.particles.iter().map(|p| p.x.clone()))
            .collect();
        // Chart-stratified resampling orders particles by chart and island; a deterministic
        // Fisher-Yates permutation preserves the exact multiset while ensuring any prefix is
        // representative across all islands and charts.
        let mut shuffle_rng = sampling::stream(
            seed,
            PhaseDomain::Resampling,
            0,
            StreamTag::Resample,
            u64::MAX,
        );
        for i in (1..draws.len()).rev() {
            let j = (shuffle_rng.next_u64() as usize) % (i + 1);
            draws.swap(i, j);
        }
        // Mode membership is fixed along a waste-free chain: one unit per resampled ancestor.
        n_eff_ensemble = (lanes * smc_runs.len()) as f64;
        (log_z, island_se.max(gls_se), draws)
    };

    #[cfg(feature = "benchmark")]
    experiment::phase("stationary");
    // Stationary continuation, pre-trained with the last rung's metric (or the single
    // basin's Pathfinder covariance) when a single basin was located. When the ensemble draws
    // exhibit a significant scale-location funnel (Bonferroni F-test at user price alpha),
    // run the stationary continuation in the exact pi-invariant FunnelTransform coordinates
    // and map the resulting chains back to target coordinates.
    if stationary.is_none()
        && cfg.stationary
        && !draws.is_empty()
        && counter.total() < budget as u64
    {
        let ft = if d >= 2 && cfg.q0.is_none() {
            hier::FunnelTransform::fit_from_draws(d, &draws, cfg.contract.alpha)
        } else {
            hier::FunnelTransform::identity(d)
        };
        let rem = (budget as u64).saturating_sub(counter.total());
        let polish_reserve = if multimodal
            && depth >= 1
            && cfg.contract.target_tier == RequestedTier::T2
            && !cfg.require_evidence
            && !cfg.coupled
        {
            (2 * cfg.contract.n_req_quantile(d) as u64).min(rem / 2)
        } else {
            0
        };
        if ft.n_edges() > 0 {
            let z_draws: Vec<Vec<f64>> = draws
                .iter()
                .map(|x| {
                    let mut z = vec![0.0_f64; d];
                    ft.inverse(x, &mut z);
                    z
                })
                .collect();
            let z_metric = if hmc::dense_cov_dof(d)
                .is_some_and(|p_cov| z_draws.len() >= p_cov && p_cov <= budget)
            {
                let nf = z_draws.len() as f64;
                let (z_mean, _) = moments(&z_draws);
                let z_refs: Vec<&[f64]> = z_draws.iter().map(Vec::as_slice).collect();
                let mut cov = crate::num::weighted_cov_syrk(
                    &z_refs,
                    None,
                    &[z_mean.as_slice()],
                    None,
                    d,
                    1.0 / (nf - 1.0),
                );
                for i in 0..d {
                    cov[i * d + i] = cov[i * d + i].max(1e-6) + 1e-6;
                }
                crate::linalg::cholesky(&mut cov, d)
                    .ok()
                    .map(|()| Metric::Dense(cov))
            } else if z_draws.len() > d + 2 {
                let (_, z_var) = moments(&z_draws);
                Some(Metric::Diag(
                    z_var.into_iter().map(|v| v.max(1e-6) + 1e-6).collect(),
                ))
            } else {
                None
            };
            let mut asis_blocks: Vec<hier::AsisBlock> = if frozen_tgt.is_none() {
                hier::detect_asis_blocks(d, &draws, &ft, cfg.contract.alpha)
                    .into_iter()
                    .filter(|b| b.mu_idx.is_some())
                    .collect()
            } else {
                Vec::new()
            };
            for blk in &mut asis_blocks {
                blk.funnel = Some(ft.clone());
            }
            let funnel_tgt = hier::FunnelTarget::new(active_tgt, ft.clone());
            let ft_rb_fn = |w: &[f64]| {
                let mut u = vec![0.0_f64; d];
                let _ = ft.forward(w, &mut u);
                if let Some(t_tgt) = &frozen_tgt {
                    t_tgt.push_forward(&u)
                } else {
                    u
                }
            };
            let (mut out, mut dec) = continuation(
                &funnel_tgt,
                cfg,
                &z_draws,
                None,
                None,
                z_metric,
                (budget as u64)
                    .saturating_sub(counter.total())
                    .saturating_sub(polish_reserve),
                true,
                &asis_blocks,
                Some(&ft_rb_fn),
            )?;
            counter.add_grads(out.external_evals);
            let mut x_buf = vec![0.0_f64; d];
            for chain in &mut out.chains {
                for draw in chain {
                    let _ = ft.forward(draw, &mut x_buf);
                    draw.copy_from_slice(&x_buf);
                }
            }
            let remaining_ft2 = (budget as u64).saturating_sub(counter.total());
            let min_ft2_budget = (d * n_req).max(256) as u64;
            if out.n_divergent > 0 && remaining_ft2 >= min_ft2_budget {
                let pooled_x = out.pooled();
                let ft2 = hier::FunnelTransform::fit_from_draws(d, &pooled_x, cfg.contract.alpha);
                if ft2.n_edges() > ft.n_edges() {
                    let z2_draws: Vec<Vec<f64>> = pooled_x
                        .iter()
                        .map(|x| {
                            let mut z = vec![0.0_f64; d];
                            ft2.inverse(x, &mut z);
                            z
                        })
                        .collect();
                    let mut asis2: Vec<hier::AsisBlock> = if frozen_tgt.is_none() {
                        hier::detect_asis_blocks(d, &pooled_x, &ft2, cfg.contract.alpha)
                            .into_iter()
                            .filter(|b| b.mu_idx.is_some())
                            .collect()
                    } else {
                        Vec::new()
                    };
                    for blk in &mut asis2 {
                        blk.funnel = Some(ft2.clone());
                    }
                    let funnel_tgt2 = hier::FunnelTarget::new(active_tgt, ft2.clone());
                    let ft2_rb_fn = |w: &[f64]| {
                        let mut u = vec![0.0_f64; d];
                        let _ = ft2.forward(w, &mut u);
                        if let Some(t_tgt) = &frozen_tgt {
                            t_tgt.push_forward(&u)
                        } else {
                            u
                        }
                    };
                    let mut cfg2 = cfg.clone();
                    cfg2.contract.seed = cfg.contract.seed ^ 0xF720_0001;
                    if let Ok((mut out2, dec2)) = continuation(
                        &funnel_tgt2,
                        &cfg2,
                        &z2_draws,
                        None,
                        None,
                        None,
                        remaining_ft2,
                        true,
                        &asis2,
                        Some(&ft2_rb_fn),
                    ) {
                        counter.add_grads(out2.external_evals);
                        let ft2_improves = if out2.converged == out.converged {
                            out2.n_divergent < out.n_divergent
                                && out2.convergence.ess_bulk >= out.convergence.ess_bulk
                        } else {
                            out2.converged
                        };
                        if ft2_improves {
                            for chain in &mut out2.chains {
                                for draw in chain {
                                    let _ = ft2.forward(draw, &mut x_buf);
                                    draw.copy_from_slice(&x_buf);
                                }
                            }
                            out = out2;
                            dec = dec2;
                        }
                    }
                }
            }
            width = dec;
            stationary = Some(out);
        } else {
            let init_metric = if multimodal {
                None
            } else {
                ladder
                    .last()
                    .map(|p| p.metric.clone())
                    .or_else(|| basin_metric.clone())
            };
            let global_q0 = basins
                .as_deref()
                .is_some_and(|b| b.len() >= 2)
                .then_some(q0.as_ref());
            let std_rb_fn = |z: &[f64]| {
                frozen_tgt
                    .as_ref()
                    .map_or_else(|| z.to_vec(), |t_tgt| t_tgt.push_forward(z))
            };
            let std_rb_map: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)> =
                frozen_tgt.is_some().then_some(&std_rb_fn);
            let (out, dec) = continuation(
                active_tgt,
                cfg,
                &draws,
                basins.as_deref(),
                global_q0,
                init_metric,
                rem.saturating_sub(polish_reserve),
                false,
                &[],
                std_rb_map,
            )?;
            counter.add_grads(out.external_evals);
            width = dec;
            stationary = Some(out);
        }
    }
    if let Some(out) = &stationary {
        completed &= out.converged;
    }

    #[cfg(feature = "benchmark")]
    experiment::phase("readout");
    // T0: coupled HMC.
    let mut coupled = None;
    if cfg.coupled && counter.total() < budget as u64 {
        let (eps, metric) = match (&stationary, ladder.last()) {
            (_, Some(p)) => (p.eps, p.metric.clone()),
            (Some(s), None) if s.step_size.is_finite() => (s.step_size, Metric::identity(d)),
            _ => (0.5 / (d.max(1) as f64).powf(0.25), Metric::identity(d)),
        };
        let n_steps = (QUARTER_PERIOD / eps).ceil().max(1.0) as usize;
        let n_pairs = lanes.max(16);
        // Pilot pairs measure meeting times; k = 90% quantile, m = 10 k (Jacob et al. 2020).
        let pilot_cfg = CoupledConfig::from_kernel(
            eps,
            n_steps,
            metric.clone(),
            1,
            1,
            n_pairs / 4 + 2,
            seed ^ 0xC0,
        );
        let pilot = run_coupled(active_tgt, q0.as_ref(), &pilot_cfg);
        let mut taus = pilot.meeting_times.clone();
        taus.sort_unstable();
        let k = taus
            .get((taus.len() * 9) / 10)
            .copied()
            .unwrap_or(pilot_cfg.max_iters / 10)
            .max(1);
        let lag = (k / 2).max(1);
        let ccfg = CoupledConfig::from_kernel(eps, n_steps, metric, lag, k, n_pairs, seed ^ 0xC1);
        let res = if let Some(t_tgt) = &frozen_tgt {
            run_coupled_with_map(active_tgt, q0.as_ref(), &ccfg, |z| t_tgt.push_forward(z))
        } else {
            run_coupled(active_tgt, q0.as_ref(), &ccfg)
        };
        completed &= res.complete();
        coupled = Some(res);
    }

    // Public readout. The stationary chains start from a few ensemble rows, so their pooled
    // draws carry the seed allocation unless the chains crossed between basins. A
    // *certified* ensemble (pilot `k_hat < 0.7`) carries the mode masses and vetoes the
    // chains unless they reproduce its moments; an uncertified one does not (see
    // [`stationary_replaces_ensemble`]). Without a valid ensemble (islands below
    // beta = 1) nothing can be checked.
    let ensemble_valid = evidence_complete && !draws.is_empty();
    let mut readout = if depth == 0 {
        Readout::ImportanceSampling
    } else {
        Readout::Smc
    };
    let mut stationary_consistent = None;
    if let Some(s) = &stationary {
        let pooled = s.pooled();
        if !pooled.is_empty() {
            // Convergence first: with ESS >= n_req (or converged at least to the ensemble's
            // own effective size `n_eff_ensemble`), the consistency test has power (stuck
            // chains have a bulk ESS of a few units, so their wide error bar would "agree").
            let ens_n = n_eff_ensemble.ceil().max(1.0) as usize;
            let ensemble_met = !s.trapped
                && n_eff_ensemble > 0.0
                && s.convergence.ess_bulk >= n_eff_ensemble
                && s.convergence.nested_rhat <= crate::laws::target_rhat(ens_n);
            let multi = basins.as_deref().filter(|b| b.len() >= 2);
            let trapped =
                s.trapped || multi.is_some_and(|b| chains_drop_ensemble_basin(&pooled, &draws, b));
            let agree = if ensemble_valid {
                (s.converged || ensemble_met)
                    && moments_agree(
                        &draws,
                        n_eff_ensemble,
                        &pooled,
                        s.convergence.ess_bulk,
                        cfg.contract.alpha,
                        seed,
                    )
            } else {
                // No valid ensemble reached beta = 1: require clean stationary convergence
                // (no divergences, not trapped, no dropped basins) when only T2 posterior
                // draws were requested.
                s.converged
                    && s.n_divergent == 0
                    && !trapped
                    && cfg.contract.target_tier == RequestedTier::T2
                    && !cfg.require_evidence
            };
            stationary_consistent = (ensemble_valid || agree).then_some(agree);
            let evidence = StationaryEvidence {
                agree,
                converged: s.converged,
                ess: s.convergence.ess_bulk,
                basins_known: basins.is_some(),
                trapped,
            };
            if stationary_replaces_ensemble(
                ensemble_valid,
                ensemble_certified,
                n_eff_ensemble,
                &evidence,
            ) {
                readout = Readout::Stationary;
                draws = pooled;
                if !ensemble_valid
                    && cfg.contract.target_tier == RequestedTier::T2
                    && !cfg.require_evidence
                    && s.converged
                    && s.n_divergent == 0
                    && !evidence.trapped
                {
                    completed = counter.total() <= budget as u64;
                }
            }
        }
    }
    let mut polished_moments: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut polish_diag: Option<PolishDiagnostics> = None;
    let mut draws_in_theta = false;
    if cfg.contract.target_tier == RequestedTier::T2
        && !cfg.require_evidence
        && !cfg.coupled
        && !draws.is_empty()
    {
        let cloud_ess = match readout {
            Readout::Stationary => stationary
                .as_ref()
                .map_or(n_eff_ensemble, |s| s.convergence.ess_bulk),
            _ => n_eff_ensemble,
        };
        if let Some(pol) = polish::try_polish_readout_with_transform(
            active_tgt,
            frozen_tgt.as_ref(),
            &draws,
            cloud_ess,
            basins.as_deref(),
            &cfg.contract,
            budget.saturating_sub(counter.total() as usize),
            moments_agree,
        ) {
            polish_diag = Some(pol.diagnostics());
            draws = pol.draws;
            polished_moments = Some((pol.mean, pol.var));
            draws_in_theta = frozen_tgt.is_some();
        }
    }
    if let Some(t_tgt) = &frozen_tgt {
        if !draws_in_theta {
            draws = t_tgt.push_forward_batch(&draws);
        }
        pilot_is.draws = t_tgt.push_forward_batch(&pilot_is.draws);
        if let Some(prod) = &mut production_is {
            prod.draws = t_tgt.push_forward_batch(&prod.draws);
        }
        for run in &mut smc_runs {
            for p in &mut run.particles {
                p.x = t_tgt.push_forward(&p.x);
            }
        }
        if let Some(st) = &mut stationary {
            for chain in &mut st.chains {
                *chain = t_tgt.push_forward_batch(chain);
            }
        }
        if let Some(cp) = &mut coupled {
            for st in &mut cp.states {
                st.x.x = t_tgt.push_forward(&st.x.x);
                st.y.x = t_tgt.push_forward(&st.y.x);
            }
        }
    }
    let (mean_v, var_v) = match (polished_moments, &stationary) {
        (Some((m, v)), _) => (m, v),
        (_, Some(s)) if readout == Readout::Stationary && s.rb.n > 0 => (s.rb.mean(), s.rb.var()),
        _ if draws.is_empty() => (vec![f64::NAN; d], vec![f64::NAN; d]),
        _ => moments(&draws),
    };
    let n_evals = counter.total();
    completed &= n_evals <= budget as u64;
    Ok(TceOutput {
        log_z,
        evidence_complete,
        log_z_se,
        tempering,
        width,
        pilot_is,
        production_is,
        pilot_k_hat,
        smc_runs,
        ladder,
        mbar: mbar_sol,
        gls,
        stationary,
        coupled,
        draws,
        readout,
        stationary_consistent,
        mean: mean_v,
        var: var_v,
        n_evals,
        polish: polish_diag,
        completed,
        n_collapse,
        n_basins,
        fast_path: false,
        island_worst_case_evals,
        basin_weights,
        reference_certificate,
        defensive_kl_upper,
        ensemble_certified,
    })
}

/// What the stationary continuation offers against the ensemble at readout.
#[derive(Clone, Copy, Debug)]
struct StationaryEvidence {
    /// Converged and reproduced the ensemble's moments.
    agree: bool,
    /// Converged (ESS `>= n_req`, nested R-hat on target, not trapped).
    converged: bool,
    /// Bulk ESS of the pooled chains.
    ess: f64,
    /// The reference located several basins (trapping is checkable).
    basins_known: bool,
    /// The chains occupy fewer located basins than the ensemble does.
    trapped: bool,
}

/// Certified readout rule: do the stationary draws replace the ensemble's?
///
/// * No valid ensemble: nothing to check against, the chains report.
/// * Agreement: the chains reproduce the ensemble's moments.
/// * A **certified** ensemble (pilot `k_hat < 0.7`: the reference covered the posterior,
///   so the ensemble carries the mode masses) vetoes disagreeing chains.
/// * An **uncertified** ensemble (`k_hat >= 0.7` or undefined) carries no certified mode
///   masses and cannot veto chains that are not trapped in a subset of the located basins
///   and either converged or (with located basins to check trapping against) out-sample
///   it in effective size.
fn stationary_replaces_ensemble(
    ensemble_valid: bool,
    ensemble_certified: bool,
    n_eff_ensemble: f64,
    s: &StationaryEvidence,
) -> bool {
    if !ensemble_valid || s.agree {
        return true;
    }
    if ensemble_certified {
        return false;
    }
    !s.trapped && (s.converged || (s.basins_known && s.ess >= n_eff_ensemble))
}

#[cfg(test)]
mod tests {
    use super::moments_agree;

    fn split(n: usize, frac_plus: f64) -> Vec<Vec<f64>> {
        let n_plus = (frac_plus * n as f64).round() as usize;
        (0..n)
            .map(|i| {
                let m = if i < n_plus { 5.0 } else { -5.0 };
                vec![
                    m + 0.3 * (i as f64 * 0.7).sin(),
                    0.3 * (i as f64 * 1.3).cos(),
                ]
            })
            .collect()
    }

    /// S4: chains stuck in the seeds' basin do not reproduce the ensemble's mode masses.
    #[test]
    fn stationary_readout_needs_the_ensemble_mode_masses() {
        let ens = split(400, 0.7);
        assert!(moments_agree(
            &ens,
            200.0,
            &split(400, 0.7),
            400.0,
            0.05,
            42
        ));
        assert!(moments_agree(
            &ens,
            200.0,
            &split(400, 0.68),
            400.0,
            0.05,
            42
        ));
        // All chains seeded in the + basin, or seeds split 2:2.
        assert!(!moments_agree(
            &ens,
            200.0,
            &split(400, 1.0),
            400.0,
            0.05,
            42
        ));
        assert!(!moments_agree(
            &ens,
            200.0,
            &split(400, 0.5),
            400.0,
            0.05,
            42
        ));
    }

    /// S4 (R2): four-corner square ensemble vs two-opposite-corner stationary pool have
    /// identical coordinate-wise 1st and 2nd moments, yet must be rejected.
    #[test]
    fn moments_agree_catches_dropped_opposite_square_corners() {
        let corners_4 = [(-4.0, -4.0), (-4.0, 4.0), (4.0, -4.0), (4.0, 4.0)];
        let corners_2 = [(-4.0, -4.0), (4.0, 4.0)];
        let make = |pts: &[(f64, f64)], n: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| {
                    let (cx, cy) = pts[i % pts.len()];
                    vec![
                        cx + 0.1 * (i as f64 * 0.7).sin(),
                        cy + 0.1 * (i as f64 * 1.1).cos(),
                    ]
                })
                .collect()
        };
        let ens = make(&corners_4, 400);
        let good = make(&corners_4, 400);
        let dropped = make(&corners_2, 400);
        assert!(moments_agree(&ens, 200.0, &good, 400.0, 0.05, 99));
        assert!(!moments_agree(&ens, 200.0, &dropped, 400.0, 0.05, 99));
    }

    /// S4 (R3): opposite-corner mode drop embedded in 126 Gaussian nuisance coordinates
    /// (`d = 128`) must still be rejected by full pairwise coverage.
    #[test]
    fn moments_agree_catches_opposite_corners_in_128d_nuisance() {
        let corners_4 = [(-4.0, -4.0), (-4.0, 4.0), (4.0, -4.0), (4.0, 4.0)];
        let corners_2 = [(-4.0, -4.0), (4.0, 4.0)];
        let d = 128usize;
        let make = |pts: &[(f64, f64)], n: usize, seed_tag: u64| -> Vec<Vec<f64>> {
            let mut rng = crate::sampling::stream(
                seed_tag,
                numenomics_core::rng::PhaseDomain::Production,
                0,
                crate::sampling::StreamTag::Fit,
                0,
            );
            (0..n)
                .map(|i| {
                    let (cx, cy) = pts[i % pts.len()];
                    let mut v = vec![0.0; d];
                    v[0] = cx + 0.1 * rng.normal_f64();
                    v[1] = cy + 0.1 * rng.normal_f64();
                    for slot in &mut v[2..] {
                        *slot = rng.normal_f64();
                    }
                    v
                })
                .collect()
        };
        let ens = make(&corners_4, 400, 1001);
        let good = make(&corners_4, 400, 1002);
        let dropped = make(&corners_2, 400, 1003);
        assert!(moments_agree(&ens, 200.0, &good, 400.0, 0.05, 99));
        assert!(!moments_agree(&ens, 200.0, &dropped, 400.0, 0.05, 99));
    }

    /// S34 / S37: centered two-pass cross-product variance must recover exact `1e-18`
    /// variance on products `1 +/- 1e-9` (whereas one-pass `s2 - s1*m` loses it to
    /// cancellation), rejecting a `1e-8` shift that an inflated one-pass tolerance accepted.
    #[test]
    fn moments_agree_two_pass_cross_product_variance_avoids_cancellation() {
        let u: Vec<f64> = (0..200)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let v: Vec<f64> = (0..200)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                let d = if (i / 2) % 2 == 0 { 1e-9 } else { -1e-9 };
                s + d
            })
            .collect();
        let (m, var) = super::cross_product_mean_var(&u, &v);
        assert!((m - 1.0).abs() < 1e-15, "mean={m}");
        let expected_var = 200.0 / 199.0 * 1e-18;
        assert!(
            (var - expected_var).abs() < 1e-22,
            "S34/S37: centered two-pass var={var:e}, expected {expected_var:e}"
        );
        // Also verify `moments_agree` accepts a 1e-11 shift and rejects a 1e-8 shift:
        let make = |n: usize, shift: f64| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| {
                    let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let delta = if (i / 2) % 2 == 0 { 1e-9 } else { -1e-9 };
                    vec![s, s + delta + s * shift]
                })
                .collect()
        };
        let a = make(200, 0.0);
        assert!(moments_agree(&a, 200.0, &make(200, 1e-11), 200.0, 0.05, 34));
        assert!(!moments_agree(&a, 200.0, &make(200, 1e-8), 200.0, 0.05, 34));
    }

    /// S2: blocked-Gram `moments_agree` is verdict-identical to the dense reference
    /// at `d = 64, 128` (same per-pair summation order) and strictly faster.
    #[test]
    fn moments_agree_blocked_matches_dense_and_is_faster() {
        use super::moments_agree_dense;
        // Deterministic pseudo-data: smooth per-coordinate mixes + a shared factor.
        let make = |n: usize, d: usize, coord_shift: f64, drop_cross: bool| -> Vec<Vec<f64>> {
            (0..n)
                .map(|t| {
                    let f = ((t * 7919 + 13) % 997) as f64 / 331.0 - 1.5;
                    (0..d)
                        .map(|j| {
                            let base = ((t * 31 + j * 977) % 613) as f64 / 307.0 - 1.0;
                            let cross = if drop_cross || j >= 2 { 0.0 } else { f };
                            let shift = if j == 0 { coord_shift } else { 0.0 };
                            base + cross + shift
                        })
                        .collect()
                })
                .collect()
        };
        for d in [64usize, 128] {
            let n = 400;
            let a = make(n, d, 0.0, false);
            let variants = [
                make(n, d, 0.0, false),
                make(n, d, 0.35, false),
                make(n, d, 0.0, true),
            ];
            for (vi, b) in variants.iter().enumerate() {
                let blocked = moments_agree(&a, 200.0, b, 400.0, 0.05, 99);
                let dense = moments_agree_dense(&a, 200.0, b, 400.0, 0.05, 99);
                assert_eq!(blocked, dense, "d={d} variant={vi}");
            }
        }
        // Speedup at the high-dimensional gate size the dispatcher actually calls.
        // Min-of-3 wall times (the suite runs tests in parallel, so single timings
        // are load-sensitive; the minimum estimates unloaded cost).
        let (n, d) = (2048usize, 128usize);
        let a = make(n, d, 0.0, false);
        let b = make(n, d, 0.0, false);
        let mut t_dense = f64::INFINITY;
        let mut t_blocked = f64::INFINITY;
        let mut dense = false;
        let mut blocked = false;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            dense = moments_agree_dense(&a, 2000.0, &b, 2000.0, 0.05, 99);
            t_dense = t_dense.min(t0.elapsed().as_secs_f64());
            let t0 = std::time::Instant::now();
            blocked = moments_agree(&a, 2000.0, &b, 2000.0, 0.05, 99);
            t_blocked = t_blocked.min(t0.elapsed().as_secs_f64());
        }
        assert_eq!(blocked, dense);
        assert!(
            t_blocked < t_dense,
            "blocked {t_blocked:.3}s should beat dense {t_dense:.3}s at d={d}, n={n}"
        );
        eprintln!("S2 blocked-Gram: dense {t_dense:.3}s vs blocked {t_blocked:.3}s (d={d}, n={n})");
    }

    /// `#12` / `F-11`: the split pilot reweights the basins on half A, selects on fresh
    /// half-B streams, and a fresh production batch under the reweighted `q0^+` stays an
    /// unbiased `Z` estimator even though `q0^+` depends on the pilot.
    #[test]
    fn split_pilot_reweighting_keeps_production_unbiased() {
        use super::{Reference, reweighted_pilot};
        use crate::num::{HALF_LN_2PI, logsumexp};
        use crate::target::FnTarget;
        use crate::tce::pathfinder::{MultipathReference, PathfinderConfig, PathfinderResult};
        use crate::tce::proposal::{GaussianProposal, MixtureProposal, Proposal, StudentTProposal};
        use crate::tce::smc::depth1_is;

        // pi = Z [0.8 N(-3, 1) + 0.2 N(3, 0.5^2)], Z = e^{1/2}.
        let lp = |x: &[f64]| {
            let a = 0.8_f64.ln() - 0.5 * (x[0] + 3.0).powi(2);
            let b = 0.2_f64.ln() - 2.0 * (x[0] - 3.0).powi(2) - 0.5_f64.ln();
            0.5 + logsumexp(&[a, b]) - HALF_LN_2PI
        };
        let t = FnTarget::new(1, lp, move |x: &[f64], g: &mut [f64]| {
            g[0] = 0.0;
            lp(x)
        });
        let basin = |m: f64, s: f64| PathfinderResult {
            q: GaussianProposal::isotropic(vec![m], s),
            elbo: 0.0,
            mode: vec![m],
            iterations: 0,
            n_evals: 0,
            laplace: None,
            saddle_escapes: 0,
        };
        let make_ref = || {
            let basins = vec![basin(-3.0, 1.2), basin(3.0, 0.7)];
            let comps: Vec<Box<dyn Proposal>> = basins
                .iter()
                .map(|b| Box::new(b.q.clone()) as Box<dyn Proposal>)
                .collect();
            let tail = StudentTProposal::new(GaussianProposal::isotropic(vec![0.0], 3.5), 3.0);
            Reference::Multipath(MultipathReference {
                mixture: MixtureProposal::defensive_mixture(
                    comps,
                    &[0.5, 0.5],
                    Box::new(tail),
                    0.05,
                )
                .unwrap(),
                hits: vec![1; basins.len()],
                launches: basins.len(),
                basins,
                n_evals: 0,
                // An exhausted discovery pool: no pilot-tail restart.
                config: PathfinderConfig::new(0, 0, 0.05),
                lambda: 0.05,
            })
        };
        let (n, reps) = (64usize, 300u64);
        let mut zs = Vec::new();
        let mut moved = 0;
        for seed in 0..reps {
            let (q0, basins, pilot, w) = reweighted_pilot(&t, make_ref(), n, seed);
            assert_eq!(basins.map(|b| b.len()), Some(2));
            assert_eq!(pilot.draws.len(), n - n / 2);
            if let Some(w) = w {
                moved += 1;
                assert!((w[2] - 0.05).abs() < 1e-12, "defensive weight is fixed");
                assert!(
                    q0.defensive_weight()
                        .is_some_and(|l| (l - 0.05).abs() < 1e-12)
                );
            }
            let prod = depth1_is(&t, q0.as_ref(), n, seed);
            assert!(prod.draws.iter().all(|x| !pilot.draws.contains(x)));
            zs.push(prod.log_z.exp());
        }
        assert_eq!(moved, reps, "every pilot reweights two basins");
        let m = super::mean(&zs);
        let se = (super::variance(&zs) / reps as f64).sqrt();
        let z = 0.5_f64.exp();
        assert!((m - z).abs() < 4.0 * se, "E[Z_hat] = {m} +- {se} vs {z}");
        // A caller q0 keeps the plain, unsplit pilot.
        let caller: std::sync::Arc<dyn Proposal> =
            std::sync::Arc::new(GaussianProposal::isotropic(vec![0.0], 3.0));
        let (_, b, pilot, w) = reweighted_pilot(&t, Reference::Caller(caller), n, 1);
        assert!(b.is_none() && w.is_none() && pilot.draws.len() == n);
    }

    /// Certified readout rule: only a certified ensemble vetoes disagreeing chains; an
    /// uncertified one yields to converged (or, with checkable basins, larger-ESS) chains
    /// unless they are trapped in a subset of the located basins.
    #[test]
    fn only_a_certified_ensemble_vetoes_the_stationary_chains() {
        use super::{StationaryEvidence, stationary_replaces_ensemble};
        let ev = |converged, ess, basins_known, trapped| StationaryEvidence {
            agree: false,
            converged,
            ess,
            basins_known,
            trapped,
        };
        // Certified: disagreeing chains are vetoed however good they look.
        assert!(!stationary_replaces_ensemble(
            true,
            true,
            100.0,
            &ev(true, 1e4, true, false)
        ));
        // Agreement or no valid ensemble: the chains report.
        let agree = StationaryEvidence {
            agree: true,
            ..ev(true, 1e3, false, false)
        };
        assert!(stationary_replaces_ensemble(true, true, 100.0, &agree));
        assert!(stationary_replaces_ensemble(
            false,
            true,
            100.0,
            &ev(false, 1.0, false, true)
        ));
        // Uncertified: converged untrapped chains report ...
        assert!(stationary_replaces_ensemble(
            true,
            false,
            100.0,
            &ev(true, 50.0, false, false)
        ));
        // ... trapped ones never do ...
        assert!(!stationary_replaces_ensemble(
            true,
            false,
            100.0,
            &ev(true, 1e4, true, true)
        ));
        // ... and unconverged chains only out-sample with basins to check trapping against.
        assert!(stationary_replaces_ensemble(
            true,
            false,
            100.0,
            &ev(false, 200.0, true, false)
        ));
        assert!(!stationary_replaces_ensemble(
            true,
            false,
            100.0,
            &ev(false, 200.0, false, false)
        ));
        assert!(!stationary_replaces_ensemble(
            true,
            false,
            100.0,
            &ev(false, 50.0, true, false)
        ));
        // Equal-count, different-basin regression: with 3 basins A/B/C, ensemble occupying
        // {A, B} and chains occupying {A, C} have equal counts (2 == 2) yet lost basin B.
        let basin = |center: f64| super::pathfinder::PathfinderResult {
            q: super::proposal::GaussianProposal::isotropic(vec![center], 0.5),
            elbo: 0.0,
            mode: vec![center],
            n_evals: 1,
            iterations: 1,
            laplace: None,
            saddle_escapes: 0,
        };
        let three = [basin(-10.0), basin(0.0), basin(10.0)];
        let ens_ab = vec![vec![-10.0], vec![0.0]];
        let ch_ac = vec![vec![-10.0], vec![10.0]];
        let ch_abc = vec![vec![-10.0], vec![0.0], vec![10.0]];
        assert!(super::chains_drop_ensemble_basin(&ch_ac, &ens_ab, &three));
        assert!(!super::chains_drop_ensemble_basin(&ch_abc, &ens_ab, &three));
    }

    /// `F-11` with pilot-tail restarts: a reference that missed the right basin of
    /// `Z [0.7 N(-2, 1) + 0.3 N(2, 0.6^2)]` fails the half-A `k_hat`, a Pathfinder restart
    /// from the heaviest half-A draw adds the missed basin, refitted half-A batches
    /// reweight it, and the fresh production batch under the fitted `q0^+` stays an
    /// unbiased `Z` estimator over many seeds (and never reuses a pilot draw).
    #[test]
    fn pilot_tail_restarts_keep_production_unbiased() {
        use super::{Reference, reweighted_pilot};
        use crate::num::{HALF_LN_2PI, logsumexp};
        use crate::target::FnTarget;
        use crate::tce::pathfinder::{MultipathReference, PathfinderConfig, pathfinder};
        use crate::tce::smc::depth1_is;

        let ln_z = 0.5_f64;
        let parts = |x: f64| {
            [
                0.7_f64.ln() - 0.5 * (x + 2.0).powi(2),
                0.3_f64.ln() - 0.5 * ((x - 2.0) / 0.6).powi(2) - 0.6_f64.ln(),
            ]
        };
        let lp = move |x: &[f64]| ln_z + logsumexp(&parts(x[0])) - HALF_LN_2PI;
        let t = FnTarget::new(1, lp, move |x: &[f64], g: &mut [f64]| {
            let [a, b] = parts(x[0]);
            let l = logsumexp(&[a, b]);
            g[0] = -(a - l).exp() * (x[0] + 2.0) - (b - l).exp() * (x[0] - 2.0) / 0.36;
            ln_z + l - HALF_LN_2PI
        });
        // The left basin only, as a launch from the far left would report it.
        let left = pathfinder(&t, Some(&[-4.0]), &PathfinderConfig::new(5_000, 1, 0.05)).unwrap();
        assert!(left.q.mean[0] < -1.0, "{:?}", left.q);
        let (n, reps) = (200usize, 200u64);
        let mut zs = Vec::new();
        let mut refined = 0;
        for seed in 0..reps {
            let reference = MultipathReference::from_basins(
                vec![left.clone()],
                PathfinderConfig::new(20_000, seed, 0.05),
                0.05,
            )
            .unwrap();
            let (q0, basins, pilot, w) =
                reweighted_pilot(&t, Reference::Multipath(reference), n, seed);
            if basins.as_ref().is_some_and(|b| b.len() >= 2) {
                refined += 1;
                assert_eq!(pilot.draws.len(), n - n / 2, "fresh half B after a fit");
                assert!(w.is_some_and(|w| (w[w.len() - 1] - 0.05).abs() < 1e-12));
            }
            let prod = depth1_is(&t, q0.as_ref(), n, seed);
            assert!(prod.draws.iter().all(|x| !pilot.draws.contains(x)));
            zs.push(prod.log_z.exp());
        }
        assert!(
            refined * 2 >= reps,
            "restarts refined only {refined} of {reps} references"
        );
        let m = super::mean(&zs);
        let se = (super::variance(&zs) / reps as f64).sqrt();
        let z = ln_z.exp();
        assert!((m - z).abs() < 4.0 * se, "E[Z_hat] = {m} +- {se} vs {z}");
    }

    fn make_banana_target() -> crate::target::FnTarget<
        impl Fn(&[f64]) -> f64 + Send + Sync,
        impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
    > {
        use crate::num::HALF_LN_2PI;
        use crate::target::FnTarget;
        let s2 = 0.2_f64;
        let lp = move |x: &[f64]| {
            let r = x[1] - (x[0] * x[0] - 1.0);
            -0.5 * x[0] * x[0] - HALF_LN_2PI - 0.5 * (r / s2).powi(2) - s2.ln() - HALF_LN_2PI
        };
        let lpg = move |x: &[f64], g: &mut [f64]| {
            let r = x[1] - (x[0] * x[0] - 1.0);
            let dr = r / (s2 * s2);
            g[0] = -x[0] + 2.0 * x[0] * dr;
            g[1] = -dr;
            lp(x)
        };
        FnTarget::new(2, lp, lpg)
    }

    fn make_funnel_target() -> crate::target::FnTarget<
        impl Fn(&[f64]) -> f64 + Send + Sync,
        impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
    > {
        use crate::num::HALF_LN_2PI;
        use crate::target::FnTarget;
        let lp = move |x: &[f64]| {
            let v = x[0];
            let s = (0.5 * v).exp();
            let mut sum = -0.5 * (v / 3.0).powi(2) - 3.0_f64.ln() - HALF_LN_2PI;
            for &xi in &x[1..] {
                sum += -0.5 * (xi / s).powi(2) - 0.5 * v - HALF_LN_2PI;
            }
            sum
        };
        let lpg = move |x: &[f64], g: &mut [f64]| {
            let v = x[0];
            let inv_var = (-v).exp();
            let mut dv = -v / 9.0;
            for (j, &xi) in x[1..].iter().enumerate() {
                dv += 0.5 * (xi * xi * inv_var - 1.0);
                g[j + 1] = -xi * inv_var;
            }
            g[0] = dv;
            lp(x)
        };
        FnTarget::new(3, lp, lpg)
    }

    fn fd_log_abs_det(f: &impl Fn(&[f64]) -> Vec<f64>, z: &[f64], h: f64) -> f64 {
        let d = z.len();
        let mut jac = vec![0.0; d * d];
        for j in 0..d {
            let mut zp = z.to_vec();
            let mut zm = z.to_vec();
            zp[j] += h;
            zm[j] -= h;
            let fp = f(&zp);
            let fm = f(&zm);
            for i in 0..d {
                jac[i * d + j] = (fp[i] - fm[i]) / (2.0 * h);
            }
        }
        // Gaussian elimination with partial pivoting for |det(jac)|.
        let mut a = jac;
        let mut log_det = 0.0;
        for i in 0..d {
            let mut piv = i;
            for r in (i + 1)..d {
                if a[r * d + i].abs() > a[piv * d + i].abs() {
                    piv = r;
                }
            }
            if piv != i {
                for c in 0..d {
                    a.swap(i * d + c, piv * d + c);
                }
            }
            let p = a[i * d + i];
            log_det += p.abs().ln();
            for r in (i + 1)..d {
                let factor = a[r * d + i] / p;
                for c in i..d {
                    a[r * d + c] -= factor * a[i * d + c];
                }
            }
        }
        log_det
    }

    #[test]
    fn rosenbrock_20d_quadratic_shear_recovers_full_rank() {
        use super::fit_candidate_transform;
        use crate::target::FnTarget;

        let b = 10.0_f64;
        let tgt = FnTarget::new(
            20,
            move |x: &[f64]| {
                let mut lp = 0.0;
                for k in 0..10 {
                    let xe = x[2 * k];
                    let xo = x[2 * k + 1];
                    let r = xo - xe * xe;
                    lp += -0.5 * xe * xe - b * r * r;
                }
                lp
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for k in 0..10 {
                    let xe = x[2 * k];
                    let xo = x[2 * k + 1];
                    let r = xo - xe * xe;
                    lp += -0.5 * xe * xe - b * r * r;
                    g[2 * k] = -xe + 4.0 * b * r * xe;
                    g[2 * k + 1] = -2.0 * b * r;
                }
                lp
            },
        );
        let tf = fit_candidate_transform(&tgt, 0, 10_000).expect("rosenbrock_20d transform");
        assert!(
            tf.shear.is_active(),
            "expected active QuadraticShear for 20D Rosenbrock"
        );
        assert_eq!(
            tf.shear.basis.len(),
            20,
            "expected full 20D shear basis (10 P + 10 C), got {}",
            tf.shear.basis.len()
        );
        assert!(
            tf.shear.rho_after <= 0.75 * tf.shear.rho_before,
            "expected >= 25% nonlinearity reduction: before={} after={}",
            tf.shear.rho_before,
            tf.shear.rho_after
        );
    }

    #[test]
    fn transformed_target_matches_finite_differences_on_banana_and_funnel() {
        use super::fit_candidate_transform;
        use crate::target::{Target, TransformedTarget};

        for (name, tgt) in [
            ("banana", Box::new(make_banana_target()) as Box<dyn Target>),
            ("funnel", Box::new(make_funnel_target()) as Box<dyn Target>),
        ] {
            let tf = fit_candidate_transform(tgt.as_ref(), 42, 4_000)
                .unwrap_or_else(|| panic!("{name}: expected non-identity FrozenTransform"));
            let tt = TransformedTarget::new(tgt.as_ref(), tf);
            let d = tt.dim();
            let z = vec![0.35; d];

            // 1. Exact log-Jacobian matches finite-difference Jacobian determinant.
            let theta = tt.push_forward(&z);
            let log_det_analytic = tt.log_density(&z) - tgt.log_density(&theta);
            let log_det_fd = fd_log_abs_det(&|zz| tt.push_forward(zz), &z, 1e-6);
            assert!(
                (log_det_analytic - log_det_fd).abs() < 1e-5,
                "{name}: log|det DT| analytic={log_det_analytic} vs fd={log_det_fd}"
            );

            // 2. Exact VJP gradient matches central finite differences of pulled-back density.
            let mut g_analytic = vec![0.0; d];
            let lp = tt.log_density_grad(&z, &mut g_analytic);
            assert!(lp.is_finite());
            let h = 1e-6;
            for i in 0..d {
                let mut zp = z.clone();
                let mut zm = z.clone();
                zp[i] += h;
                zm[i] -= h;
                let g_fd = (tt.log_density(&zp) - tt.log_density(&zm)) / (2.0 * h);
                assert!(
                    (g_analytic[i] - g_fd).abs() < 1e-5,
                    "{name}[{i}]: grad analytic={} vs fd={g_fd}",
                    g_analytic[i]
                );
            }
        }
    }

    #[test]
    fn split_pilot_transform_keeps_production_z_unbiased() {
        use super::{TceConfig, fit_candidate_transform, reference, reweighted_pilot};
        use crate::laws::{HardwareProfile, RequestedTier, UserContract};
        use crate::target::TransformedTarget;
        use crate::tce::smc::depth1_is;

        let tgt = make_banana_target();
        let tf = fit_candidate_transform(&tgt, 7, 4_000).expect("banana transform");
        let t_tgt = TransformedTarget::new(&tgt, tf);
        let hw = HardwareProfile::multicore(1e-5, 2, 16, 1 << 16);

        let (n, reps) = (200usize, 80u64);
        let mut zs = Vec::with_capacity(reps as usize);
        for seed in 0..reps {
            let mut cfg = TceConfig::new(
                UserContract {
                    target_tier: RequestedTier::T2,
                    epsilon: 0.1,
                    alpha: 0.05,
                    budget_evals: 40_000,
                    seed,
                    ..UserContract::default()
                },
                hw.clone(),
            );
            cfg.require_evidence = true;
            let ref_z = reference(&t_tgt, &cfg).unwrap();
            let (q0_z, _, pilot, _) = reweighted_pilot(&t_tgt, ref_z, n, seed);
            let prod = depth1_is(&t_tgt, q0_z.as_ref(), n, seed);
            assert!(prod.draws.iter().all(|x| !pilot.draws.contains(x)));
            zs.push(prod.log_z.exp());
        }
        let m = super::mean(&zs);
        let se = (super::variance(&zs) / reps as f64).sqrt();
        assert!(
            (m - 1.0).abs() < 4.0 * se,
            "E[Z_hat] under Half-A-frozen transform = {m} +- {se} vs 1.0"
        );
    }

    #[test]
    fn split_pilot_transform_wins_on_banana_and_funnel() {
        use super::{
            TceConfig, fit_candidate_transform, reference, reweighted_pilot, run_tce,
            transform_beats_identity,
        };
        use crate::laws::{HardwareProfile, RequestedTier, UserContract};
        use crate::target::{Target, TransformedTarget};

        let hw = HardwareProfile::multicore(1e-5, 2, 16, 1 << 16);

        // 1. Banana: transform strictly beats identity on Half B and recovers E[x0]=0, E[x1]=0.
        let banana = make_banana_target();
        let cfg_b = TceConfig::new(
            UserContract {
                target_tier: RequestedTier::T2,
                epsilon: 0.1,
                alpha: 0.05,
                budget_evals: 80_000,
                seed: 11,
                ..UserContract::default()
            },
            hw.clone(),
        );
        let ref_id = reference(&banana, &cfg_b).unwrap();
        let (_, _, half_b_id, _) = reweighted_pilot(&banana, ref_id, 200, 11);
        let tf_b = fit_candidate_transform(&banana, 11, 4_000).expect("banana transform");
        let t_banana = TransformedTarget::new(&banana, tf_b);
        let ref_z = reference(&t_banana, &cfg_b).unwrap();
        let (_, _, half_b_z, _) = reweighted_pilot(&t_banana, ref_z, 200, 11);
        assert!(
            transform_beats_identity(&half_b_z, &half_b_id, cfg_b.contract.alpha),
            "expected FrozenTransform to beat identity on banana Half B: ess_z={:.2} ess_id={:.2} kz={:?} kid={:?}",
            half_b_z.ess,
            half_b_id.ess,
            super::batch_k_hat(&half_b_z),
            super::batch_k_hat(&half_b_id),
        );
        let out_b = run_tce(&banana, &cfg_b).unwrap();
        assert!(out_b.completed, "banana run_tce should complete");
        assert!(
            out_b.mean[0].abs() < 0.2,
            "banana mean[0]={}",
            out_b.mean[0]
        );
        assert!(
            out_b.mean[1].abs() < 0.25,
            "banana mean[1]={}",
            out_b.mean[1]
        );
        assert!(
            (out_b.var[0] - 1.0).abs() < 0.3,
            "banana var[0]={}",
            out_b.var[0]
        );

        // 2. Funnel: transform strictly beats identity on Half B and recovers E[v]=0, Var[v]=9.
        let funnel = make_funnel_target();
        let cfg_f = TceConfig::new(
            UserContract {
                target_tier: RequestedTier::T2,
                epsilon: 0.1,
                alpha: 0.05,
                budget_evals: 100_000,
                seed: 19,
                ..UserContract::default()
            },
            hw,
        );
        let ref_id_f = reference(&funnel, &cfg_f).unwrap();
        let (_, _, half_b_id_f, _) = reweighted_pilot(&funnel, ref_id_f, 200, 19);
        let tf_f = fit_candidate_transform(&funnel, 19, 5_000).expect("funnel transform");
        let t_funnel = TransformedTarget::new(&funnel, tf_f);
        let ref_z_f = reference(&t_funnel, &cfg_f).unwrap();
        let (_, _, half_b_z_f, _) = reweighted_pilot(&t_funnel, ref_z_f, 200, 19);
        assert!(
            transform_beats_identity(&half_b_z_f, &half_b_id_f, cfg_f.contract.alpha),
            "expected FrozenTransform to beat identity on funnel Half B"
        );
        let out_f = run_tce(&funnel, &cfg_f).unwrap();
        assert!(out_f.completed, "funnel run_tce should complete");
        assert!(
            out_f.mean[0].abs() < 0.6,
            "funnel mean[0]={}",
            out_f.mean[0]
        );
        assert!(
            (out_f.var[0] - 9.0).abs() < 3.0,
            "funnel var[0]={}",
            out_f.var[0]
        );
        let _ = (&banana as &dyn Target).dim();
    }

    /// S3 regression: a candidate with mostly `-inf` weights and two equal finite weights
    /// has zero variance over its finite subset, yet must NOT beat a healthy identity batch.
    #[test]
    fn transform_gate_rejects_collapsed_finite_coverage() {
        use super::{IsRun, transform_beats_identity};
        let make_run = |lw: Vec<f64>, ess: f64| IsRun {
            draws: vec![vec![0.0]; lw.len()],
            log_weights: lw,
            log_z: 0.0,
            log_z_se: 0.0,
            ess,
        };
        let mut collapsed_lw = vec![f64::NEG_INFINITY; 100];
        collapsed_lw[0] = -1.0;
        collapsed_lw[1] = -1.0;
        let collapsed = make_run(collapsed_lw, 2.0);
        let healthy_lw: Vec<f64> = (0..100).map(|i| -0.05 * f64::from(i % 5)).collect();
        let healthy = make_run(healthy_lw, 85.0);
        assert!(
            !transform_beats_identity(&collapsed, &healthy, 0.05),
            "candidate with 2/100 finite weights must not beat healthy identity"
        );
    }

    /// S1 regression: coupled T0 on a transformed target accumulates `T(z)` and `T(z)^2`
    /// inside the chain sums rather than estimating `E[z]` or transforming `E[z]` post-hoc.
    #[test]
    fn coupled_with_nonlinear_map_recovers_pushforward_mean() {
        use crate::target::Target;
        use crate::tce::coupled::{CoupledConfig, run_coupled_with_map};
        use crate::tce::hmc::Metric;
        use crate::tce::proposal::GaussianProposal;

        struct StdNorm;
        impl Target for StdNorm {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&self, z: &[f64]) -> f64 {
                -0.5 * z[0] * z[0]
            }
            fn log_density_grad(&self, z: &[f64], g: &mut [f64]) -> f64 {
                g[0] = -z[0];
                -0.5 * z[0] * z[0]
            }
        }

        // Standard normal z ~ N(0, 1); nonlinear pushforward T(z) = [z, z^2 + 3].
        // E[z] = 0, E[T(z)] = [0, 4] (whereas T(E[z]) = [0, 3] and E[z] = [0, 0]).
        let q0 = GaussianProposal::isotropic(vec![0.0], 1.0);
        let cfg = CoupledConfig::from_kernel(0.4, 4, Metric::identity(1), 1, 2, 48, 99);
        let res = run_coupled_with_map(&StdNorm, &q0, &cfg, |z| vec![z[0], z[0] * z[0] + 3.0]);
        assert!(res.complete(), "coupled pairs should meet");
        assert_eq!(res.mean.len(), 2);
        assert!(res.mean[0].abs() < 0.25, "E[z] = {}", res.mean[0]);
        assert!(
            (res.mean[1] - 4.0).abs() < 0.35,
            "E[z^2 + 3] should be ~4.0, got {}",
            res.mean[1]
        );
    }

    #[test]
    fn unimodal_fast_path_skips_redundant_transform_and_keeps_z_unbiased() {
        use crate::laws::{HardwareProfile, RequestedTier, UserContract};
        use crate::num::HALF_LN_2PI;
        use crate::target::FnTarget;

        // 4D correlated Gaussian with known log Z = 2.0
        let d = 4;
        let lz_true = 2.0;
        let tgt = FnTarget::new(
            d,
            move |x| {
                let mut lp = lz_true - (d as f64) * HALF_LN_2PI;
                for (i, &xi) in x.iter().enumerate() {
                    let s = 1.0 + 0.25 * i as f64;
                    lp -= 0.5 * (xi / s).powi(2) + s.ln();
                }
                lp
            },
            move |x, g| {
                let mut lp = lz_true - (d as f64) * HALF_LN_2PI;
                for (i, &xi) in x.iter().enumerate() {
                    let s = 1.0 + 0.25 * i as f64;
                    lp -= 0.5 * (xi / s).powi(2) + s.ln();
                    g[i] = -xi / (s * s);
                }
                lp
            },
        );
        let hw = HardwareProfile::multicore(1e-5, 2, 16, 1 << 16);
        let c_t0 = UserContract {
            target_tier: RequestedTier::T0,
            epsilon: 0.1,
            seed: 77,
            ..UserContract::default()
        };
        let out_t0 = super::run_tce(&tgt, &super::TceConfig::new(c_t0, hw.clone())).unwrap();
        assert!(out_t0.evidence_complete);
        assert!(
            (out_t0.log_z - lz_true).abs() < 4.0 * out_t0.log_z_se.max(0.02) + 0.05,
            "F-11 log(Z_hat) {} vs {lz_true} (se {})",
            out_t0.log_z,
            out_t0.log_z_se
        );

        let c_t2 = UserContract {
            target_tier: RequestedTier::T2,
            epsilon: 0.1,
            seed: 77,
            ..UserContract::default()
        };
        let out_t2 = super::run_tce(&tgt, &super::TceConfig::new(c_t2, hw)).unwrap();
        assert!(out_t2.completed);
        assert!(out_t2.draws.len() >= 100);
    }

    #[test]
    fn tce_preserves_pushforward_polished_and_rb_moments_in_theta_space() {
        use crate::laws::{HardwareProfile, RequestedTier, UserContract};
        use crate::target::FnTarget;

        // Shifted 2D banana target in theta-space:
        //   u_0 ~ N(0, 1),  u_1 | u_0 ~ N(u_0^2 - 1, 0.25^2)
        //   theta_0 = 4.0 + 1.5 * u_0        => E[theta_0] = 4.0,  Var(theta_0) = 2.25
        //   theta_1 = -3.0 + 2.0 * u_1       => E[theta_1] = -3.0, Var(theta_1) = 4.0*(2.0 + 0.0625) = 8.25
        // Strong curvature triggers FrozenTransform (affine + QuadraticShear), and
        // T2 run triggers polish/RB readout in theta-space!
        let banana_tgt = FnTarget::new(
            2,
            |th: &[f64]| {
                let u0 = (th[0] - 4.0) / 1.5;
                let u1 = (th[1] + 3.0) / 2.0;
                let r1 = (u1 - (u0 * u0 - 1.0)) / 0.25;
                -0.5 * (u0 * u0 + r1 * r1) - (1.5_f64 * 2.0 * 0.25).ln()
            },
            |th: &[f64], g: &mut [f64]| {
                let u0 = (th[0] - 4.0) / 1.5;
                let u1 = (th[1] + 3.0) / 2.0;
                let diff1 = u1 - (u0 * u0 - 1.0);
                let g_u1 = -diff1 / 0.0625;
                let g_u0 = -u0 - g_u1 * (2.0 * u0);
                g[0] = g_u0 / 1.5;
                g[1] = g_u1 / 2.0;
                let r1 = diff1 / 0.25;
                -0.5 * (u0 * u0 + r1 * r1) - (1.5_f64 * 2.0 * 0.25).ln()
            },
        );

        let hw = HardwareProfile::multicore(1e-5, 2, 16, 1 << 16);
        let contract = UserContract {
            target_tier: RequestedTier::T2,
            epsilon: 0.08,
            alpha: 0.05,
            budget_evals: 40_000,
            seed: 20261212,
            ..UserContract::default()
        };
        let mut tce_cfg = super::TceConfig::new(contract, hw);
        tce_cfg.require_evidence = false;
        let out = super::run_tce(&banana_tgt, &tce_cfg).unwrap();
        assert!(out.completed);
        assert!(
            (out.mean[0] - 4.0).abs() < 0.15,
            "expected E[theta_0] ~ 4.0, got {}",
            out.mean[0]
        );
        assert!(
            (out.mean[1] - (-3.0)).abs() < 0.25,
            "expected E[theta_1] ~ -3.0, got {}",
            out.mean[1]
        );
        assert!(
            (out.var[0] - 2.25).abs() < 0.35,
            "expected Var(theta_0) ~ 2.25, got {}",
            out.var[0]
        );
        assert!(
            (out.var[1] - 8.25).abs() < 1.2,
            "expected Var(theta_1) ~ 8.25, got {}",
            out.var[1]
        );
        if let Some(st) = &out.stationary
            && st.rb.n > 0
        {
            let rb_m = st.rb.mean();
            assert!(
                (rb_m[0] - 4.0).abs() < 0.25 && (rb_m[1] - (-3.0)).abs() < 0.35,
                "stationary RB moments must be in theta-space (~[4.0, -3.0]), got {rb_m:?}"
            );
        }
    }
}
