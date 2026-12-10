//! Stationary continuation of the Ensemble Engine.
//!
//! The kernel is chosen by [`crate::laws::select_width_and_kernel`]:
//!
//! * **Branchless cross-fold ChEES-HMC** — chains are split into two folds. Fold `f` runs
//!   with a metric estimated *only* from fold `1 - f`'s warmup draws (cross-fitting removes
//!   the self-adaptation bias of the metric), and its own step size (dual averaging toward
//!   `0.651`) and trajectory length (Adam on `ln T` along the ChEES gradient, learning rate
//!   `1 / sqrt(n_warm)`). Every chain of a fold integrates the **same** jittered number of
//!   leapfrog steps (lockstep, no data-dependent branching).
//! * **Pooled `BdLr`-NUTS** — `numenomics_algo::nuts` pooled warmup/production, unchanged.
//! * Optional **MAMS slot** — `numenomics_algo::mams::run_mams_chain` per chain.
//!
//! Stopping: production continues in batches until the bulk ESS of every coordinate is
//! `>= n_req` and nested R-hat over `K` superchains is `<= target_rhat(n_req / K)`, or the
//! evaluation budget is exhausted (then `converged = false`, which the dispatcher turns
//! into an unresolved claim). Rao–Blackwellized proposal recycling (#96) accumulates
//! moments from every ChEES transition.
//!
//! **Trapped-mode early stop**: when every chain has mixed *within itself* (single-chain
//! split R-hat on target, summed single-chain ESS `>= n_req`) yet the across-chain nested
//! R-hat fails to decay at the `1 / n` rate of mixing chains for two consecutive batches,
//! the chains sit in separated modes and more draws cannot help: the continuation stops
//! (`trapped = true`, `converged = false`) and the TCE keeps the ensemble readout.
//!
//! The kernel may be **pre-trained**: [`StationaryConfig::init_metric`] seeds the ChEES
//! folds and the pooled-NUTS metric (Pathfinder covariance or the last SMC rung's metric)
//! instead of the identity. An injected [`SoaBackend`] may run ChEES production batches
//! (e.g. a GPU struct-of-arrays kernel) without this crate depending on it.

use numenomics_algo::mams::{MamsConfig, run_mams_chain};
use numenomics_algo::nuts::{
    LowRankDiagMetric, MetricAdaptation, NutsChainOutput, NutsConfig, PooledChainState,
    SlowWindowAction, adjust_step_size_after_metric_update, build_pooled_warmup_windows,
    init_pooled_chain, pool_metric_across_chains, pooled_warmup_bounds, run_pooled_production,
    run_pooled_warmup_window,
};
use numenomics_core::rng::PhaseDomain;
use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::laws::{StationaryKernel, target_rhat};
use crate::num::{bulk_ess, nested_rhat, split_rhat, van_der_corput};
use crate::par::{par_for_each_mut, par_map};
use crate::sampling::{self, StreamTag};
use crate::target::{Counted, EvalCounter, Target, TargetEvaluator};
use crate::tce::hmc::{
    DualAveraging, HMC_OPTIMAL_ACCEPT, HmcOutcome, HmcScratch, Metric, Point, QUARTER_PERIOD,
    RbMoments, TargetPotential, hmc_transition_with,
};

/// Output of one struct-of-arrays lockstep ChEES production batch run by a [`SoaBackend`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SoaCheesOutput {
    /// Draws `[chain][transition][coord]` (`n_steps` rows per chain, in order).
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Divergent transitions.
    pub n_divergent: u64,
    /// Mean Metropolis acceptance probability.
    pub mean_accept: f64,
    /// Gradient evaluations performed **outside** the `target` handle (e.g. on a device);
    /// charged to the evaluation budget. Evaluations through `target` are counted already.
    pub external_evals: u64,
}

/// Injection seam for a batched ChEES production kernel (WASM-clean: this crate defines
/// the trait, `numenomics-engine` may supply a `numenomics-gpu` implementation).
///
/// The backend runs `n_steps` lockstep transitions of `n_leapfrog` leapfrog steps of size
/// `step_size` with diagonal inverse mass `inv_mass_diag`, from one initial point per
/// chain, and must be a valid `pi`-invariant HMC kernel (Metropolis-corrected in `f64`).
pub trait SoaBackend: Send + Sync + core::fmt::Debug {
    /// Run one production batch.
    ///
    /// # Errors
    /// Any backend failure; the stationary phase then falls back to the CPU kernel.
    fn run_chees_soa(
        &self,
        target: &dyn Target,
        inits: &[Vec<f64>],
        n_steps: usize,
        n_leapfrog: usize,
        step_size: f64,
        inv_mass_diag: &[f64],
        seed: u64,
    ) -> Result<SoaCheesOutput, VNextError>;
}

/// Stationary-phase configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct StationaryConfig {
    /// Kernel.
    pub kernel: StationaryKernel,
    /// Run the MAMS slot instead of the kernel's production phase.
    pub use_mams: bool,
    /// Parallel chains `W`.
    pub chains: usize,
    /// Superchains `K` for nested R-hat (chains of one superchain share an initial point).
    pub superchains: usize,
    /// Required effective sample size `n_req`.
    pub n_req: usize,
    /// Warmup transitions per chain.
    pub n_warmup: usize,
    /// Production draws per chain per batch.
    pub batch_draws: usize,
    /// Total evaluation budget (values + gradients).
    pub max_evals: u64,
    /// Root seed.
    pub seed: u64,
    /// Pre-trained metric (`M^{-1}` = covariance estimate) seeding warmup; `None` = identity.
    pub init_metric: Option<Metric>,
}

/// Convergence diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Convergence {
    /// Max over coordinates of nested R-hat.
    pub nested_rhat: f64,
    /// Max over coordinates of rank-normalized split R-hat.
    pub split_rhat: f64,
    /// Min over coordinates of bulk ESS.
    pub ess_bulk: f64,
    /// Threshold `target_rhat(n_req / K)`.
    pub rhat_target: f64,
    /// Max over chains and coordinates of the **single-chain** split R-hat.
    pub within_rhat: f64,
    /// Min over coordinates of the summed single-chain bulk ESS.
    pub within_ess: f64,
}

/// Stationary-phase output.
#[derive(Clone, Debug)]
pub struct StationaryOutput {
    /// Kernel that ran.
    pub kernel: StationaryKernel,
    /// MAMS slot used.
    pub mams: bool,
    /// Draws `[chain][draw][coord]`.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Superchain of each chain.
    pub superchain_of: Vec<usize>,
    /// Rao–Blackwellized moments (ChEES only; otherwise plain moments of the draws).
    pub rb: RbMoments,
    /// Diagnostics at stop.
    pub convergence: Convergence,
    /// Divergent transitions in production.
    pub n_divergent: u64,
    /// Total evaluations used (values + gradients).
    pub n_evals: u64,
    /// Production step size (fold-averaged for ChEES).
    pub step_size: f64,
    /// Production trajectory length (ChEES).
    pub trajectory_length: f64,
    /// Convergence criteria met within budget.
    pub converged: bool,
    /// Stopped early: chains mixed within themselves but stayed in separated modes.
    pub trapped: bool,
    /// Gradient evaluations an injected [`SoaBackend`] performed outside `target`.
    pub external_evals: u64,
}

impl StationaryOutput {
    /// All draws pooled `[n][coord]`.
    pub fn pooled(&self) -> Vec<Vec<f64>> {
        self.chains.iter().flatten().cloned().collect()
    }

    /// Per-coordinate traces `[chain][draw]` of coordinate `j`.
    pub fn coord(&self, j: usize) -> Vec<Vec<f64>> {
        self.chains
            .iter()
            .map(|c| c.iter().map(|x| x[j]).collect())
            .collect()
    }
}

/// Compute diagnostics of `chains[c][n][j]` with superchain map.
pub fn convergence(chains: &[Vec<Vec<f64>>], superchain_of: &[usize], n_req: usize) -> Convergence {
    let d = chains.first().and_then(|c| c.first()).map_or(0, Vec::len);
    let k = superchain_of.iter().copied().max().map_or(1, |m| m + 1);
    let mut nr: f64 = 1.0;
    let mut sr: f64 = 1.0;
    let mut ess = f64::INFINITY;
    let mut wr: f64 = 1.0;
    let mut wess = f64::INFINITY;
    for j in 0..d {
        let traces: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|x| x[j]).collect())
            .collect();
        let mut ess_sum = 0.0;
        for t in &traces {
            let one = core::slice::from_ref(t);
            wr = wr.max(split_rhat(one));
            let e = bulk_ess(one);
            if e.is_finite() {
                ess_sum += e;
            }
        }
        wess = wess.min(ess_sum);
        let mut nested: Vec<Vec<Vec<f64>>> = vec![Vec::new(); k];
        for (c, t) in traces.iter().enumerate() {
            nested[superchain_of[c]].push(t.clone());
        }
        let m = nested.iter().map(Vec::len).min().unwrap_or(0);
        for s in &mut nested {
            s.truncate(m);
        }
        nr = nr.max(nested_rhat(&nested));
        sr = sr.max(split_rhat(&traces));
        ess = ess.min(bulk_ess(&traces));
    }
    Convergence {
        nested_rhat: nr,
        split_rhat: sr,
        ess_bulk: if ess.is_finite() { ess } else { 0.0 },
        rhat_target: target_rhat((n_req / k.max(1)).max(1)),
        within_rhat: wr,
        within_ess: if wess.is_finite() { wess } else { 0.0 },
    }
}

/// Trapped-mode detector over production batches.
///
/// Mixing chains obey `R^2 - 1 ~ m / ESS ~ 1 / n` (Vats–Knudson), so between batches with
/// `n_prev -> n_new` draws per chain the across-chain excess `R^2 - 1` should shrink by
/// `n_prev / n_new`. Two trap regimes are detected:
/// 1. **Strict mode trap:** chains have mixed internally (`within_rhat <= 1.05`,
///    `within_ess >= n_req`) while `nested_rhat > 1.25` misses the `1 / n` decay twice in a
///    row.
/// 2. **Metastable / rare-tunneling trap:** `max(nested_rhat, split_rhat) > 1.25` misses
///    the `1 / n` decay four consecutive batches in a row (covers rare barrier jumps where a
///    single jumping chain inflates `within_rhat` and depresses `within_ess`, preventing the
///    strict check from firing while the across-chain discrepancy remains stalled).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct TrapMonitor {
    prev: Option<(f64, f64, usize)>,
    plateaus: u32,
    stalled: u32,
}

impl TrapMonitor {
    /// Feed the diagnostics after a batch (`n` draws per chain); `true` = trapped.
    fn update(&mut self, c: &Convergence, n_req: usize, n: usize) -> bool {
        let excess = c.nested_rhat * c.nested_rhat - 1.0;
        let r_across = c.nested_rhat.max(c.split_rhat);
        let excess_across = r_across * r_across - 1.0;
        // Requiring R-hat > 1.25 (between-chain variance > 56% of within-chain variance)
        // prevents false positives on unimodal Monte Carlo fluctuations near 1.01-1.05.
        let within_mixed = c.within_rhat <= 1.05 && c.within_ess >= n_req as f64;
        let across_open = c.nested_rhat > 1.25;
        let stalled_open = r_across > 1.25;
        match self.prev {
            Some((x_prev, xa_prev, n_prev)) if n > n_prev => {
                let ratio = n_prev as f64 / n as f64;
                if within_mixed && across_open && excess > x_prev * ratio {
                    self.plateaus += 1;
                } else {
                    self.plateaus = 0;
                }
                if stalled_open && excess_across > xa_prev * ratio {
                    self.stalled += 1;
                } else {
                    self.stalled = 0;
                }
            }
            _ => {
                self.plateaus = 0;
                self.stalled = 0;
            }
        }
        self.prev = Some((excess, excess_across, n));
        self.plateaus >= 2 || self.stalled >= 4
    }
}

impl Convergence {
    /// Stopping rule.
    pub fn met(&self, n_req: usize) -> bool {
        self.ess_bulk >= n_req as f64
            && self.nested_rhat <= self.rhat_target
            && self.split_rhat <= self.rhat_target.max(target_rhat(1).min(1.01))
    }
}

/// Run the stationary phase from `inits` (one initial point per superchain, cycled).
///
/// # Errors
/// [`VNextError::InvalidInput`] on empty inits or zero chains; oracle errors from `algo`.
pub fn run_stationary(
    target: &dyn Target,
    inits: &[Vec<f64>],
    cfg: &StationaryConfig,
) -> Result<StationaryOutput, VNextError> {
    run_stationary_with(target, inits, cfg, None)
}

/// [`run_stationary`] with an optional injected [`SoaBackend`] for ChEES production.
///
/// # Errors
/// [`VNextError::InvalidInput`] on empty inits or zero chains; oracle errors from `algo`.
pub fn run_stationary_with(
    target: &dyn Target,
    inits: &[Vec<f64>],
    cfg: &StationaryConfig,
    backend: Option<&dyn SoaBackend>,
) -> Result<StationaryOutput, VNextError> {
    if inits.is_empty() || cfg.chains == 0 {
        return Err(VNextError::InvalidInput(
            "stationary phase needs >= 1 initial point and >= 1 chain".into(),
        ));
    }
    let counter = EvalCounter::new();
    let counted = Counted::new(target, &counter);
    let k = cfg.superchains.clamp(1, cfg.chains);
    let superchain_of: Vec<usize> = (0..cfg.chains).map(|c| (c / 2) % k).collect();
    let starts: Vec<Vec<f64>> = (0..cfg.chains)
        .map(|c| inits[superchain_of[c] % inits.len()].clone())
        .collect();
    let mut out = if cfg.use_mams {
        run_mams(&counted, &starts, cfg)?
    } else {
        match cfg.kernel {
            StationaryKernel::Chees => run_chees(&counted, &starts, cfg, &counter, backend)?,
            StationaryKernel::PooledNuts => run_nuts(&counted, &starts, cfg, &counter)?,
        }
    };
    out.superchain_of = superchain_of;
    out.convergence = convergence(&out.chains, &out.superchain_of, cfg.n_req);
    out.converged = !out.trapped && out.convergence.met(cfg.n_req);
    out.n_evals = counter.total();
    Ok(out)
}

fn empty_output(
    kernel: StationaryKernel,
    mams: bool,
    chains: Vec<Vec<Vec<f64>>>,
) -> StationaryOutput {
    let d = chains.first().and_then(|c| c.first()).map_or(0, Vec::len);
    let mut rb = RbMoments::new(d);
    for x in chains.iter().flatten() {
        for j in 0..d {
            rb.sum[j] += x[j];
            rb.sum_sq[j] += x[j] * x[j];
        }
        rb.n += 1;
    }
    StationaryOutput {
        kernel,
        mams,
        chains,
        superchain_of: Vec::new(),
        rb,
        convergence: Convergence {
            nested_rhat: f64::INFINITY,
            split_rhat: f64::INFINITY,
            ess_bulk: 0.0,
            rhat_target: 1.0,
            within_rhat: f64::INFINITY,
            within_ess: 0.0,
        },
        n_divergent: 0,
        n_evals: 0,
        step_size: f64::NAN,
        trajectory_length: f64::NAN,
        converged: false,
        trapped: false,
        external_evals: 0,
    }
}

// ---------------------------------------------------------------- ChEES

struct Fold {
    metric: Metric,
    da: DualAveraging,
    log_t: f64,
    adam_m: f64,
    adam_v: f64,
    adam_t: i32,
}

struct ChainState {
    point: Point,
    last: Option<HmcOutcome>,
    rb: RbMoments,
    draws: Vec<Vec<f64>>,
    scratch: HmcScratch,
}

/// ChEES gradient of `E[(|x' - x̄'|^2 - |x - x̄|^2)^2] / 4` w.r.t. the trajectory length
/// (Hoffman, Radul & Sountsov 2021, eq. 6), acceptance-weighted, in metric units.
fn chees_gradient(starts: &[&[f64]], outs: &[&HmcOutcome], metric: &Metric, jitter: f64) -> f64 {
    let n = starts.len();
    if n < 2 {
        return 0.0;
    }
    let d = starts[0].len();
    let props: Vec<&[f64]> = outs
        .iter()
        .zip(starts)
        .map(|(o, s)| o.proposal.as_ref().map_or(*s, |p| p.x.as_slice()))
        .collect();
    let mut mean0 = vec![0.0; d];
    let mut mean1 = vec![0.0; d];
    let mut wsum = 0.0;
    for i in 0..n {
        let a = outs[i].accept_prob;
        wsum += a;
        for j in 0..d {
            mean0[j] += starts[i][j] / n as f64;
            mean1[j] += a * props[i][j];
        }
    }
    if wsum <= 0.0 {
        return 0.0;
    }
    for m in &mut mean1 {
        *m /= wsum;
    }
    let mut g = 0.0;
    for i in 0..n {
        let c0: Vec<f64> = (0..d).map(|j| starts[i][j] - mean0[j]).collect();
        let c1: Vec<f64> = (0..d).map(|j| props[i][j] - mean1[j]).collect();
        let diff = metric.mass_norm2(&c1) - metric.mass_norm2(&c0);
        // d/dt x(t) = M^{-1} p  =>  d/dt |x - m|_M^2 / 2 = (x - m)^T p.
        let dot: f64 = c1.iter().zip(&outs[i].p_end).map(|(a, b)| a * b).sum();
        g += outs[i].accept_prob * jitter * diff * dot;
    }
    g / wsum
}

/// Budget-aware production batch: the largest batch (at most `batch`) whose projected cost
/// at `per_step` evaluations per lockstep iteration fits the remaining budget; `None` once
/// not even one iteration fits. The first batch always runs (`>= 2` draws per chain, so
/// the diagnostics are defined), which bounds the overshoot by two iterations.
fn next_batch(
    batch: usize,
    used: u64,
    max_evals: u64,
    per_step: f64,
    first: bool,
) -> Option<usize> {
    let remaining = max_evals.saturating_sub(used) as f64;
    let fit = (remaining / per_step.max(1.0)).floor() as usize;
    if first {
        Some(batch.min(fit).max(2))
    } else {
        (fit >= 1).then(|| batch.min(fit))
    }
}

fn run_chees(
    target: &dyn Target,
    starts: &[Vec<f64>],
    cfg: &StationaryConfig,
    counter: &EvalCounter,
    backend: Option<&dyn SoaBackend>,
) -> Result<StationaryOutput, VNextError> {
    let d = target.dim();
    let pot = TargetPotential(target);
    let w = starts.len();
    let mut chains: Vec<ChainState> = starts
        .iter()
        .map(|x| {
            Point::new(&pot, x.clone())
                .map(|point| ChainState {
                    point,
                    last: None,
                    rb: RbMoments::new(d),
                    draws: Vec::new(),
                    scratch: HmcScratch::new(d),
                })
                .ok_or_else(|| VNextError::NoFinitePoint("ChEES initial point".into()))
        })
        .collect::<Result<_, _>>()?;
    let eps0 = 1.0 / (d.max(1) as f64).powf(0.25);
    let mut folds: Vec<Fold> = (0..2)
        .map(|_| Fold {
            metric: cfg
                .init_metric
                .clone()
                .filter(|m| m.diag_variances().len() == d)
                .unwrap_or_else(|| Metric::identity(d)),
            da: DualAveraging::new(eps0, HMC_OPTIMAL_ACCEPT),
            log_t: QUARTER_PERIOD.ln(),
            adam_m: 0.0,
            adam_v: 0.0,
            adam_t: 0,
        })
        .collect();
    let n_warm = cfg.n_warmup.max(4);
    let lr = 1.0 / (n_warm as f64).sqrt();
    // Metric windows: cross-fold re-estimation at 1/4, 1/2 and 3/4 of warmup; the last
    // quarter tunes eps and T under the frozen metric.
    let barriers = [n_warm / 4, n_warm / 2, 3 * n_warm / 4];
    let mut window: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
    let max_steps = 1usize << 10;
    let step =
        |chains: &mut [ChainState], folds: &[Fold], it: u64, phase: PhaseDomain, record: bool| {
            let ls: Vec<(f64, usize, f64)> = (0..2)
                .map(|f| {
                    let jit = 2.0 * van_der_corput(2 * it + f as u64);
                    let eps = if record {
                        folds[f].da.final_eps()
                    } else {
                        folds[f].da.eps()
                    };
                    let l = ((jit * folds[f].log_t.exp()) / eps)
                        .ceil()
                        .clamp(1.0, max_steps as f64);
                    (eps, l as usize, jit)
                })
                .collect();
            par_for_each_mut(chains, |c, ch| {
                let f = c % 2;
                let (eps, l, _) = ls[f];
                let mut rng = sampling::stream(cfg.seed, phase, c as u64, StreamTag::Kernel, it);
                let o = hmc_transition_with(
                    &pot,
                    &ch.point,
                    eps,
                    l,
                    &folds[f].metric,
                    &mut rng,
                    &mut ch.scratch,
                );
                if record {
                    ch.rb.record(&ch.point.x, &o);
                    ch.draws.push(o.next.x.clone());
                }
                ch.last = Some(o);
            });
            ls
        };
    let mut warm_done = 0usize;
    for it in 0..n_warm {
        if counter.total() >= cfg.max_evals {
            break;
        }
        warm_done += 1;
        let starts_x: Vec<Vec<f64>> = chains.iter().map(|c| c.point.x.clone()).collect();
        let ls = step(&mut chains, &folds, it as u64, PhaseDomain::Pilot, false);
        for (f, fold) in folds.iter_mut().enumerate() {
            let idx: Vec<usize> = (f..w).step_by(2).collect();
            let outs: Vec<&HmcOutcome> = idx
                .iter()
                .filter_map(|&c| chains[c].last.as_ref())
                .collect();
            let acc = outs.iter().map(|o| o.accept_prob).sum::<f64>() / outs.len().max(1) as f64;
            fold.da.update(acc);
            let st: Vec<&[f64]> = idx.iter().map(|&c| starts_x[c].as_slice()).collect();
            let g = chees_gradient(&st, &outs, &fold.metric, ls[f].2) * fold.log_t.exp();
            if g.is_finite() {
                fold.adam_t += 1;
                fold.adam_m = 0.9 * fold.adam_m + 0.1 * g;
                fold.adam_v = 0.999 * fold.adam_v + 0.001 * g * g;
                let mh = fold.adam_m / (1.0 - 0.9f64.powi(fold.adam_t));
                let vh = fold.adam_v / (1.0 - 0.999f64.powi(fold.adam_t));
                fold.log_t += lr * mh / (vh.sqrt() + 1e-8);
                // Keep the trajectory within the lockstep step cap.
                let cap = (max_steps as f64 * fold.da.eps() / 2.0).ln();
                fold.log_t = fold.log_t.min(cap).max(fold.da.eps().ln());
            }
        }
        for (c, ch) in chains.iter_mut().enumerate() {
            if let Some(o) = ch.last.take() {
                ch.point = o.next;
            }
            if it >= n_warm / 8 {
                window[c % 2].push(ch.point.x.clone());
            }
        }
        if barriers.contains(&(it + 1)) {
            for f in 0..2 {
                let other = &window[1 - f];
                if other.len() > 1 {
                    let refs: Vec<&[f64]> = other.iter().map(Vec::as_slice).collect();
                    folds[f].metric = Metric::from_samples(&refs, None);
                    let e = folds[f].da.eps();
                    folds[f].da = DualAveraging::new(e, HMC_OPTIMAL_ACCEPT);
                }
            }
            window = [Vec::new(), Vec::new()];
        }
    }
    let batch = cfg.batch_draws.max(2);
    let mut it = 0u64;
    let mut n_div = 0u64;
    let mut per_step = counter.total() as f64 / warm_done.max(1) as f64;
    let mut monitor = TrapMonitor::default();
    let mut trapped = false;
    let mut external = 0u64;
    let mut use_backend = backend.is_some();
    let sc: Vec<usize> = (0..w)
        .map(|c| (c / 2) % cfg.superchains.clamp(1, w))
        .collect();
    while let Some(nb) = next_batch(batch, counter.total(), cfg.max_evals, per_step, it == 0) {
        let before = counter.total();
        let soa = match backend {
            Some(b) if use_backend => {
                let r = soa_batch(b, &pot, target, &mut chains, &folds, nb, cfg.seed ^ it);
                if r.is_none() {
                    use_backend = false;
                }
                r
            }
            _ => None,
        };
        if let Some((div, ext)) = soa {
            n_div += div;
            external += ext;
            counter.add_grads(ext);
            it += nb as u64;
        } else {
            for _ in 0..nb {
                step(&mut chains, &folds, it, PhaseDomain::Production, true);
                for ch in &mut chains {
                    if let Some(o) = ch.last.take() {
                        n_div += u64::from(o.divergent);
                        ch.point = o.next;
                    }
                }
                it += 1;
            }
        }
        per_step = (counter.total() - before) as f64 / nb as f64;
        let draws: Vec<Vec<Vec<f64>>> = chains.iter().map(|c| c.draws.clone()).collect();
        let conv = convergence(&draws, &sc, cfg.n_req);
        if conv.met(cfg.n_req) {
            break;
        }
        if monitor.update(&conv, cfg.n_req, draws.first().map_or(0, Vec::len)) {
            trapped = true;
            break;
        }
    }
    let mut rb = RbMoments::new(d);
    for c in &chains {
        rb.merge(&c.rb);
    }
    let mut out = empty_output(
        StationaryKernel::Chees,
        false,
        chains.into_iter().map(|c| c.draws).collect(),
    );
    out.rb = rb;
    out.n_divergent = n_div;
    out.step_size = f64::midpoint(folds[0].da.final_eps(), folds[1].da.final_eps());
    out.trajectory_length = f64::midpoint(folds[0].log_t.exp(), folds[1].log_t.exp());
    out.trapped = trapped;
    out.external_evals = external;
    Ok(out)
}

/// One production batch on the injected backend with the fold-pooled diagonal metric and
/// step; appends the draws (plain moments) and moves every chain to its last draw.
/// Returns `(divergences, external evaluations)`, or `None` on any backend failure or
/// shape mismatch (the caller falls back to the CPU kernel).
fn soa_batch(
    backend: &dyn SoaBackend,
    pot: &TargetPotential<'_>,
    target: &dyn Target,
    chains: &mut [ChainState],
    folds: &[Fold],
    nb: usize,
    seed: u64,
) -> Option<(u64, u64)> {
    let d = target.dim();
    let (m0, m1) = (
        folds[0].metric.diag_variances(),
        folds[1].metric.diag_variances(),
    );
    let inv_mass: Vec<f64> = m0
        .iter()
        .zip(&m1)
        .map(|(a, b)| f64::midpoint(*a, *b))
        .collect();
    let eps = f64::midpoint(folds[0].da.final_eps(), folds[1].da.final_eps());
    let t_len = f64::midpoint(folds[0].log_t.exp(), folds[1].log_t.exp());
    let n_leap = (t_len / eps).ceil().clamp(1.0, 1024.0) as usize;
    let inits: Vec<Vec<f64>> = chains.iter().map(|c| c.point.x.clone()).collect();
    let out = backend
        .run_chees_soa(target, &inits, nb, n_leap, eps, &inv_mass, seed)
        .ok()?;
    if out.chains.len() != chains.len()
        || out
            .chains
            .iter()
            .any(|c| c.len() != nb || c.iter().any(|x| x.len() != d))
    {
        return None;
    }
    // Validate every resume point before touching any chain (all-or-nothing batch).
    let points: Vec<Point> = out
        .chains
        .iter()
        .map(|c| c.last().and_then(|x| Point::new(pot, x.clone())))
        .collect::<Option<_>>()?;
    for ((ch, draws), point) in chains.iter_mut().zip(out.chains).zip(points) {
        for x in &draws {
            for j in 0..d {
                ch.rb.sum[j] += x[j];
                ch.rb.sum_sq[j] += x[j] * x[j];
            }
            ch.rb.n += 1;
        }
        ch.draws.extend(draws);
        ch.point = point;
    }
    Some((out.n_divergent, out.external_evals))
}

// ---------------------------------------------------------------- pooled BdLr-NUTS

fn run_nuts(
    target: &dyn Target,
    starts: &[Vec<f64>],
    cfg: &StationaryConfig,
    counter: &EvalCounter,
) -> Result<StationaryOutput, VNextError> {
    let d = target.dim();
    let nc = NutsConfig {
        metric_adaptation: MetricAdaptation::BlockDiagLowRankFisher,
        ..NutsConfig::default()
    };
    let inits: Vec<Result<PooledChainState, VNextError>> = par_map(starts.len(), |c| {
        let mut ev = TargetEvaluator::new(target);
        init_pooled_chain(&mut ev, d, c as u32, cfg.seed, &nc, &[starts[c].as_slice()])
            .map_err(VNextError::from)
    });
    let mut states: Vec<PooledChainState> = inits.into_iter().collect::<Result<_, _>>()?;
    let (mut metric, has_init_metric) = match &cfg.init_metric {
        Some(m) if m.diag_variances().len() == d => {
            (LowRankDiagMetric::diagonal(&m.diag_variances()), true)
        }
        _ => (LowRankDiagMetric::diagonal(&vec![1.0; d]), false),
    };
    if has_init_metric {
        run_all(&mut states, |st| {
            let mut ev = TargetEvaluator::new(target);
            adjust_step_size_after_metric_update(
                st,
                &mut ev,
                &metric,
                1.0,
                true,
                cfg.seed,
                u64::MAX,
                &nc,
            )
        })?;
    }
    let n_warm = cfg.n_warmup;
    let windows = build_pooled_warmup_windows(n_warm, true);
    let (ss, se, ede) = pooled_warmup_bounds(n_warm, true);
    let mut warm_done = 0usize;
    for (bi, &(s, e, action, _)) in windows.iter().enumerate() {
        if counter.total() >= cfg.max_evals {
            break;
        }
        warm_done = e;
        run_all(&mut states, |st| {
            let mut ev = TargetEvaluator::new(target);
            run_pooled_warmup_window(
                st,
                &mut ev,
                &metric,
                s,
                e,
                ss,
                se,
                ede,
                cfg.seed,
                &nc,
                |_, _| {},
            )
        })?;
        if action != SlowWindowAction::None {
            let (ratio, changed) = pool_metric_across_chains(&mut states, &mut metric, action, &nc);
            run_all(&mut states, |st| {
                let mut ev = TargetEvaluator::new(target);
                adjust_step_size_after_metric_update(
                    st, &mut ev, &metric, ratio, changed, cfg.seed, bi as u64, &nc,
                )
            })?;
        }
    }
    let mut chains: Vec<Vec<Vec<f64>>> = vec![Vec::new(); states.len()];
    let mut n_div = 0u64;
    let mut eps = f64::NAN;
    let batch = cfg.batch_draws.max(2);
    let w = states.len();
    let mut per_step = counter.total() as f64 / warm_done.max(1) as f64;
    let mut b = 0u64;
    let mut monitor = TrapMonitor::default();
    let mut trapped = false;
    while let Some(nb) = next_batch(batch, counter.total(), cfg.max_evals, per_step, b == 0) {
        let before = counter.total();
        let seed_b = cfg.seed ^ (b.wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        type Slot<'s> = (
            &'s mut PooledChainState,
            Option<Result<NutsChainOutput, VNextError>>,
        );
        let mut slots: Vec<Slot<'_>> = states.iter_mut().map(|st| (st, None)).collect();
        par_for_each_mut(&mut slots, |_, (st, slot)| {
            let mut ev = TargetEvaluator::new(target);
            let r = run_pooled_production(
                st,
                &mut ev,
                &metric,
                nb,
                seed_b,
                &nc,
                |_, _, _, _, _, _| Ok(()),
                |_, _| {},
            );
            *slot = Some(r.map_err(VNextError::from));
        });
        for (c, (_, slot)) in slots.into_iter().enumerate() {
            let o =
                slot.unwrap_or_else(|| Err(VNextError::Numerical("NUTS slot not run".into())))?;
            n_div += o.n_divergent;
            eps = o.final_step_size;
            chains[c].extend(o.draws.chunks(d).map(<[f64]>::to_vec));
        }
        per_step = (counter.total() - before) as f64 / nb as f64;
        b += 1;
        let sc: Vec<usize> = (0..w)
            .map(|c| (c / 2) % cfg.superchains.clamp(1, w))
            .collect();
        let conv = convergence(&chains, &sc, cfg.n_req);
        if conv.met(cfg.n_req) {
            break;
        }
        if monitor.update(&conv, cfg.n_req, chains.first().map_or(0, Vec::len)) {
            trapped = true;
            break;
        }
    }
    let mut out = empty_output(StationaryKernel::PooledNuts, false, chains);
    out.n_divergent = n_div;
    out.step_size = eps;
    out.trapped = trapped;
    Ok(out)
}

fn run_all<F>(states: &mut [PooledChainState], f: F) -> Result<(), VNextError>
where
    F: Fn(&mut PooledChainState) -> Result<(), numenomics_core::oracle::OracleError> + Sync + Send,
{
    let mut items: Vec<(&mut PooledChainState, Result<(), VNextError>)> =
        states.iter_mut().map(|s| (s, Ok(()))).collect();
    par_for_each_mut(&mut items, |_, (st, r)| {
        *r = f(st).map_err(VNextError::from);
    });
    for (_, r) in items {
        r?;
    }
    Ok(())
}

// ---------------------------------------------------------------- MAMS slot

fn run_mams(
    target: &dyn Target,
    starts: &[Vec<f64>],
    cfg: &StationaryConfig,
) -> Result<StationaryOutput, VNextError> {
    let d = target.dim();
    let per_chain = cfg.n_req.div_ceil(starts.len()).max(cfg.batch_draws) * 2;
    let mc = MamsConfig {
        n_warmup: cfg.n_warmup,
        n_draws: per_chain,
        ..MamsConfig::default()
    };
    let res: Vec<Result<numenomics_algo::mams::MamsChainOutput, VNextError>> =
        par_map(starts.len(), |c| {
            let mut ev = TargetEvaluator::new(target);
            run_mams_chain(&mut ev, &starts[c], &mc, cfg.seed, c as u32).map_err(VNextError::from)
        });
    let mut chains = Vec::with_capacity(starts.len());
    let mut n_div = 0;
    let mut eps = 0.0;
    for r in res {
        let o = r?;
        n_div += o.n_divergent;
        eps += o.step_size / starts.len() as f64;
        chains.push(o.draws.chunks(d).map(<[f64]>::to_vec).collect());
    }
    let mut out = empty_output(cfg.kernel, true, chains);
    out.n_divergent = n_div;
    out.step_size = eps;
    Ok(out)
}
