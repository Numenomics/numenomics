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
//! 5. Optional **T0** `L`-lag coupled HMC (unbiased expectations + TV bound).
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
pub mod hmc;
pub mod pathfinder;
pub mod poe;
pub mod proposal;
pub mod smc;
pub mod stationary;
pub mod surrogate;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use numenomics_core::rng::PhaseDomain;
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::laws::{
    HardwareProfile, KernelCostModel, RequestedTier, TemperingStep, UserContract, WidthDecision,
    optimal_tempering_step, optimal_warmup_length, select_width_and_kernel,
};
use crate::num::{logsumexp, mean, norm_quantile, normalize_log_weights, variance};
use crate::sampling::{self, StreamTag};
use crate::state_graph::{GlsSolution, MbarSolution, StateGraph, mbar};
use crate::target::{Counted, EvalCounter, Target};
use crate::tce::coupled::{CoupledConfig, CoupledResult, run_coupled};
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
    GlobalQ0, SoaBackend, StationaryConfig, StationaryOutput, run_stationary_with_global_q0,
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
            init: None,
            force_depth: None,
            stationary: true,
            use_mams: false,
            coupled,
            require_evidence,
            soa_backend: None,
        }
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

/// The TCE reference before its pilot: the caller's proposal, or the multi-path
/// Pathfinder mixture (still reweightable) with its basins.
enum Reference {
    Caller(Arc<dyn Proposal>),
    Multipath(MultipathReference),
}

/// Build the reference `q0`: the caller's, or the multi-path Pathfinder defensive mixture
/// together with its basins.
fn reference(target: &dyn Target, cfg: &TceConfig) -> Result<Reference, VNextError> {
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

/// Pareto `k_hat` of a batch's importance weights.
fn batch_k_hat(run: &IsRun) -> Option<f64> {
    numenomics_diag::psis::compute_hz_psis(
        &run.log_weights,
        numenomics_diag::psis::TiedWeightsPolicy::Undefined,
    )
    .k_hat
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
    let scfg = StationaryConfig {
        kernel: if force_pooled_nuts {
            crate::laws::StationaryKernel::PooledNuts
        } else {
            dec.as_ref()
                .map_or(crate::laws::StationaryKernel::PooledNuts, |w| w.kernel)
        },
        use_mams: !force_pooled_nuts && cfg.use_mams,
        chains,
        superchains,
        n_req,
        n_warmup: optimal_warmup_length(d, n_req).max(50),
        batch_draws: n_req.div_ceil(chains).max(50),
        max_evals,
        seed: cfg.contract.seed ^ 0x5747_4154,
        init_metric,
    };
    let global = global_q0.map(GlobalQ0::new);
    let out =
        run_stationary_with_global_q0(tgt, &inits, &scfg, cfg.soa_backend.as_deref(), global)?;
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
fn moments_agree(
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
    let (q0, basins, pilot_is, basin_weights) =
        reweighted_pilot(&tgt, reference, n_particles, seed);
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
    let k_gate = 0.5_f64.min(1.0 - 1.0 / (n_particles as f64).log10().max(1.0 + f64::EPSILON));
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
    // Pre-trained metric of the single located basin (Pathfinder covariance).
    let basin_metric = basins
        .as_ref()
        .filter(|b| b.len() == 1)
        .map(|b| Metric::Dense(b[0].q.chol.clone()));

    // Unimodal T2 fast path: only draws are requested, one basin was located, and the
    // depth law asks for tempering (depth 0 is already a single cheap IS batch).
    //
    // When `pilot_k_hat < 0.7`, the pilot IS batch has finite variance and verifies the
    // stationary chains via `moments_agree`. In higher dimensions (`d >= 12`), a small
    // 100-particle IS batch from a finite-history BFGS Gaussian routinely has
    // `pilot_k_hat >= 0.7` even on clean log-concave unimodal posteriors (e.g. 26-D GLMs),
    // so we allow speculative `PooledNuts` seeded directly from the single Pathfinder basin
    // and accept only when all chains converge cleanly with zero divergences.
    let unimodal_t2 = cfg.contract.target_tier == RequestedTier::T2
        && cfg.q0.is_none()
        && !cfg.require_evidence
        && !cfg.coupled
        && cfg.force_depth.is_none()
        && cfg.stationary
        && n_basins == Some(1)
        && depth >= 1;
    let pilot_reliable = ensemble_certified;
    let high_d_unimodal_fast = unimodal_t2 && !pilot_reliable && d >= 12;
    let fast_eligible = (unimodal_t2 && pilot_reliable) || high_d_unimodal_fast;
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
        } else if let Some(b0) = basins.as_ref().and_then(|b| b.first()) {
            let mut rng = sampling::stream(seed, PhaseDomain::Pilot, 0, StreamTag::Proposal, 77);
            (0..n_particles).map(|_| b0.q.sample(&mut rng)).collect()
        } else {
            Vec::new()
        };
        // A failed speculative continuation (e.g. no finite chain start) simply falls
        // back to the full ensemble path. Enforce a hard cap of half the remaining budget
        // via `SpecBudgetTarget` so initialization or mid-window leapfrog trajectories can
        // never consume the evaluations reserved for the SMC fallback.
        let spec_budget = (budget as u64).saturating_sub(counter.total()) / 2;
        let spec_tgt = SpecBudgetTarget::new(&tgt, spec_budget);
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
                high_d_unimodal_fast,
            )
        {
            counter.add_grads(out.external_evals);
            width = dec;
            let pooled = out.pooled();
            let exhausted = spec_tgt.remaining.load(Ordering::Relaxed) == 0;
            let agree = !exhausted
                && if pilot_reliable {
                    // Unimodal pilot agreement: converged chains must reproduce the pilot IS
                    // ensemble (a secondary mode the reference's tail component reached would
                    // show up as a moment mismatch).
                    out.converged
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
                let (mean_v, var_v) = if out.rb.n > 0 {
                    (out.rb.mean(), out.rb.var())
                } else {
                    moments(&pooled)
                };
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
                    draws: pooled,
                    readout: Readout::Stationary,
                    stationary_consistent: Some(true),
                    mean: mean_v,
                    var: var_v,
                    n_evals,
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
            // Not verified: run the full ensemble path and check these chains against it.
            stationary = Some(out);
        }
    }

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
            let prod = depth1_is(&tgt, q0.as_ref(), prod_n, seed);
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
        let (frozen, pilot) = smc_pass(&tgt, q0.as_ref(), &settings, None, 0);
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
                &tgt,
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

    // Stationary continuation, pre-trained with the last rung's metric (or the single
    // basin's Pathfinder covariance) when a single basin was located. Chains already run
    // by an unverified fast path are reused and checked against the ensemble below.
    if stationary.is_none()
        && cfg.stationary
        && !draws.is_empty()
        && counter.total() < budget as u64
    {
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
        let (out, dec) = continuation(
            &tgt,
            cfg,
            &draws,
            basins.as_deref(),
            global_q0,
            init_metric,
            (budget as u64).saturating_sub(counter.total()),
            false,
        )?;
        counter.add_grads(out.external_evals);
        width = dec;
        stationary = Some(out);
    }
    if let Some(out) = &stationary {
        completed &= out.converged;
    }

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
        let pilot = run_coupled(&tgt, q0.as_ref(), &pilot_cfg);
        let mut taus = pilot.meeting_times.clone();
        taus.sort_unstable();
        let k = taus
            .get((taus.len() * 9) / 10)
            .copied()
            .unwrap_or(pilot_cfg.max_iters / 10)
            .max(1);
        let lag = (k / 2).max(1);
        let ccfg = CoupledConfig::from_kernel(eps, n_steps, metric, lag, k, n_pairs, seed ^ 0xC1);
        let res = run_coupled(&tgt, q0.as_ref(), &ccfg);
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
            let agree = ensemble_valid
                && (s.converged || ensemble_met)
                && moments_agree(
                    &draws,
                    n_eff_ensemble,
                    &pooled,
                    s.convergence.ess_bulk,
                    cfg.contract.alpha,
                    seed,
                );
            stationary_consistent = Some(agree);
            let multi = basins.as_deref().filter(|b| b.len() >= 2);
            let evidence = StationaryEvidence {
                agree,
                converged: s.converged,
                ess: s.convergence.ess_bulk,
                basins_known: basins.is_some(),
                trapped: s.trapped
                    || multi.is_some_and(|b| chains_drop_ensemble_basin(&pooled, &draws, b)),
            };
            if stationary_replaces_ensemble(
                ensemble_valid,
                ensemble_certified,
                n_eff_ensemble,
                &evidence,
            ) {
                readout = Readout::Stationary;
                draws = pooled;
            }
        }
    }
    let (mean_v, var_v) = match &stationary {
        Some(s) if readout == Readout::Stationary && s.rb.n > 0 => (s.rb.mean(), s.rb.var()),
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
}
