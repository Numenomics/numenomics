//! Thermodynamic Continuation Engine (TCE) — the Ensemble Engine of vNext.
//!
//! One deep entry point, [`run_tce`], turns a [`Target`] plus the user's prices into
//! evidence and draws:
//!
//! 1. **Reference** `q0`: multi-path Pathfinder ([`PATHFINDER_PATHS`] overdispersed paths,
//!    one Gaussian per distinct basin) plus the defensive `t_3` on their hull (weight
//!    `alpha`), or a caller-supplied normalized proposal.
//! 2. **Depth law**: a pilot Depth-1 IS pass measures the thermodynamic length
//!    `Lambda ~ sd_q0(ln w)`; [`optimal_tempering_step`] returns `T`. `T = 0` keeps Depth-1
//!    IS (unless the Pareto `k_hat` gate fails), `T >= 1` runs waste-free tempered SMC:
//!    an adaptive pilot ladder at CESS fraction `1 / (1 + u*)`, then frozen production
//!    passes on independent **islands** (unbiased `Z`: the mean of island estimates).
//! 3. **StateGraph**: island stage increments become GLS edges over the rungs (holonomy
//!    `chi^2` across islands), and MBAR pools every rung's samples for `ln Z`.
//! 4. **Stationary continuation** with the free-width kernel law (ChEES vs pooled NUTS,
//!    optional MAMS) until ESS `>= n_req` and nested R-hat is on target.
//! 5. Optional **T0** `L`-lag coupled HMC (unbiased expectations + TV bound).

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

use numenomics_core::rng::PhaseDomain;

use crate::error::VNextError;
use crate::laws::{
    HardwareProfile, KernelCostModel, RequestedTier, TemperingStep, UserContract, WidthDecision,
    optimal_tempering_step, optimal_warmup_length, select_width_and_kernel,
};
use crate::num::{logsumexp, mean, normalize_log_weights, variance};
use crate::sampling::{self, StreamTag};
use crate::state_graph::{GlsSolution, MbarSolution, StateGraph, mbar};
use crate::target::{Counted, EvalCounter, Target};
use crate::tce::coupled::{CoupledConfig, CoupledResult, run_coupled};
use crate::tce::hmc::{Metric, QUARTER_PERIOD};
use crate::tce::pathfinder::{PathfinderConfig, multipath_reference};
use crate::tce::proposal::Proposal;
use crate::tce::smc::{IsRun, SmcRun, SmcSettings, StageParams, depth1_is, smc_pass};
use crate::tce::stationary::{StationaryConfig, StationaryOutput, run_stationary};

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
}

impl core::fmt::Debug for TceConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TceConfig")
            .field("contract", &self.contract)
            .field("force_depth", &self.force_depth)
            .field("stationary", &self.stationary)
            .field("coupled", &self.coupled)
            .finish_non_exhaustive()
    }
}

impl TceConfig {
    /// Defaults: Pathfinder reference, stationary continuation on, coupling iff `T0`.
    pub fn new(contract: UserContract, hardware: HardwareProfile) -> Self {
        let coupled = contract.target_tier == RequestedTier::T0;
        Self {
            contract,
            hardware,
            q0: None,
            init: None,
            force_depth: None,
            stationary: true,
            use_mams: false,
            coupled,
        }
    }
}

/// TCE output.
#[derive(Debug)]
pub struct TceOutput {
    /// `ln Z` (log of the unbiased island-mean `Z`, or Depth-1 IS).
    pub log_z: f64,
    /// Standard error of `ln Z` (max of island spread and GLS).
    pub log_z_se: f64,
    /// Tempering law output.
    pub tempering: TemperingStep,
    /// Width/kernel decision.
    pub width: Option<WidthDecision>,
    /// Pilot / Depth-1 IS pass.
    pub is_run: IsRun,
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
    /// Equally weighted posterior draws.
    pub draws: Vec<Vec<f64>>,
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
}

/// Build the reference `q0`: the caller's, or Pathfinder's Gaussian in the defensive mixture.
/// Waste-free chain length `P` (Dau & Chopin 2022): `N = M P` particles from `M` resampled
/// ancestors. Quantities a mutation chain cannot change (which mode a particle sits in)
/// carry the ancestor variance `~ 1 / M`, so `P` is kept short; four quarter-period HMC
/// steps decorrelate within a mode, and the CESS adaptation still sees `N` particles.
pub const WASTE_FREE_STEPS: usize = 4;

/// Pathfinder paths of the TCE reference: enough overdispersed starts that each basin
/// holding a fifth of the starts is found with probability `1 - 0.8^4 ~ 0.6`, at 4x the
/// cost of one path (the reference is a few percent of the budget).
pub const PATHFINDER_PATHS: usize = 4;

fn reference(target: &dyn Target, cfg: &TceConfig) -> Result<Arc<dyn Proposal>, VNextError> {
    if let Some(q) = &cfg.q0 {
        return Ok(Arc::clone(q));
    }
    let q = multipath_reference(
        target,
        cfg.init.as_deref(),
        &PathfinderConfig {
            max_evals: cfg.contract.budget_evals / 20,
            seed: cfg.contract.seed,
        },
        PATHFINDER_PATHS,
        cfg.contract.alpha,
    )?;
    Ok(Arc::new(q))
}

fn resample_draws(xs: &[Vec<f64>], lw: &[f64], n: usize, seed: u64) -> Vec<Vec<f64>> {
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
    let q0 = reference(&tgt, cfg)?;

    // Waste-free layout N = M P >= n_req: short chains, many ancestors (at least one lane
    // per free parallel slot). See [`WASTE_FREE_STEPS`].
    let (w_free, _) = cfg
        .hardware
        .free_width(cfg.contract.memory_bytes)
        .unwrap_or((1, 1.0));
    let steps_per_lane = WASTE_FREE_STEPS;
    let lanes = n_req.div_ceil(steps_per_lane).max(w_free).max(2);
    let n_particles = lanes * steps_per_lane;

    // Pilot Depth-1 IS (also the T = 0 result).
    let is_run = depth1_is(&tgt, q0.as_ref(), n_particles, seed);
    let finite: Vec<f64> = is_run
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
    let psis = numenomics_diag::psis::compute_hz_psis(
        &is_run.log_weights,
        numenomics_diag::psis::TiedWeightsPolicy::Undefined,
    );
    let pilot_k_hat = psis.k_hat;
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
    let budget = cfg.contract.budget_evals;
    let mut completed = true;
    let mut smc_runs = Vec::new();
    let mut ladder = Vec::new();
    let mut mbar_sol = None;
    let mut gls = None;
    let mut n_collapse = 0;
    let (log_z, log_z_se, mut draws) = if depth == 0 {
        let draws = resample_draws(&is_run.draws, &is_run.log_weights, n_particles, seed);
        (is_run.log_z, is_run.log_z_se, draws)
    } else {
        let settings = SmcSettings {
            lanes,
            steps_per_lane,
            cess_fraction: tempering.cess_fraction,
            seed,
            max_evals: budget.saturating_sub(counter.total() as usize),
        };
        let (frozen, pilot) = smc_pass(&tgt, q0.as_ref(), &settings, None, 0);
        completed &= pilot.completed;
        ladder = frozen;
        // Islands: at least two independent frozen passes (holonomy needs a cycle).
        let islands = 2usize;
        for i in 0..islands {
            let s = SmcSettings {
                max_evals: budget.saturating_sub(counter.total() as usize),
                ..settings
            };
            let (_, run) = smc_pass(&tgt, q0.as_ref(), &s, Some(&ladder), i as u64 + 1);
            completed &= run.completed;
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
        let draws: Vec<Vec<f64>> = smc_runs
            .iter()
            .flat_map(|r| r.particles.iter().map(|p| p.x.clone()))
            .collect();
        (log_z, island_se.max(gls_se), draws)
    };

    // Stationary continuation.
    let mut width = None;
    let mut stationary = None;
    if cfg.stationary {
        let model = KernelCostModel::prior(d, n_req);
        let dec = select_width_and_kernel(&cfg.hardware, &cfg.contract, &model).ok();
        let chains = dec.as_ref().map_or(4, |w| w.width).max(4);
        let superchains = (chains / 2).clamp(2, 4);
        let inits: Vec<Vec<f64>> = (0..superchains)
            .map(|k| draws[(k * draws.len()) / superchains].clone())
            .collect();
        let scfg = StationaryConfig {
            kernel: dec
                .as_ref()
                .map_or(crate::laws::StationaryKernel::PooledNuts, |w| w.kernel),
            use_mams: cfg.use_mams,
            chains,
            superchains,
            n_req,
            n_warmup: optimal_warmup_length(d, n_req).max(50),
            batch_draws: n_req.div_ceil(chains).max(50),
            max_evals: (budget as u64).saturating_sub(counter.total()),
            seed: seed ^ 0x5747_4154,
        };
        let out = run_stationary(&tgt, &inits, &scfg)?;
        completed &= out.converged;
        width = dec;
        stationary = Some(out);
    }

    // T0: coupled HMC.
    let mut coupled = None;
    if cfg.coupled {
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

    let (mean_v, var_v) = match &stationary {
        Some(s) if s.rb.n > 0 => (s.rb.mean(), s.rb.var()),
        _ => moments(&draws),
    };
    if let Some(s) = &stationary {
        let pooled = s.pooled();
        if !pooled.is_empty() {
            draws = pooled;
        }
    }
    let n_evals = counter.total();
    completed &= n_evals <= budget as u64;
    Ok(TceOutput {
        log_z,
        log_z_se,
        tempering,
        width,
        is_run,
        pilot_k_hat,
        smc_runs,
        ladder,
        mbar: mbar_sol,
        gls,
        stationary,
        coupled,
        draws,
        mean: mean_v,
        var: var_v,
        n_evals,
        completed,
        n_collapse,
    })
}
