//! `T = 0` Depth-1 importance sampling and `T >= 1` waste-free tempered SMC.
//!
//! * **Adaptive pass** — chooses the ladder `beta_t` by bisection on the conditional ESS
//!   fraction `1 / (1 + u*)` from [`crate::laws::optimal_tempering_step`], and tunes the
//!   per-stage HMC kernel (cloud-covariance metric, step size toward the `0.651` optimum).
//! * **Frozen-ladder production pass** — replays the recorded ladder and kernel parameters
//!   with fresh randomness. With everything frozen, the product of incremental weight
//!   means is an exactly unbiased `Z` estimator (Del Moral 2004; waste-free variant: Dau &
//!   Chopin 2022). Genealogy collapse onto one positive-weight ancestor is recorded and the
//!   pass **continues** (the MCMC moves re-diversify), never erroring or conditioning on
//!   weights as v0.2 did.
//! * Per-sample `(ln q0, ln pi - ln q0)` pairs of every stage are retained so the
//!   `StateGraph` can run MBAR across rungs.

use numenomics_core::rng::PhaseDomain;
use serde::{Deserialize, Serialize};

use crate::num::{cess_fraction, logsumexp, normalize_log_weights, van_der_corput};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;
use crate::tce::hmc::{
    HMC_OPTIMAL_ACCEPT, HmcScratch, Metric, Point, Potential, QUARTER_PERIOD, Tempered,
    hmc_transition_with,
};
use crate::tce::proposal::Proposal;

/// Frozen per-stage parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct StageParams {
    /// Inverse temperature reached at this stage.
    pub beta: f64,
    /// Leapfrog step size.
    pub eps: f64,
    /// Metric.
    pub metric: Metric,
}

/// Diagnostics of one stage.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageRecord {
    /// Inverse temperature.
    pub beta: f64,
    /// `ln` of the incremental weight mean.
    pub log_increment: f64,
    /// Conditional ESS fraction of the increment.
    pub cess_fraction: f64,
    /// Mean HMC acceptance probability of the mutation.
    pub accept_rate: f64,
    /// All resampled ancestors coincided (positive-weight single-ancestor collapse).
    pub collapsed: bool,
    /// Number of distinct resampled ancestors.
    pub unique_ancestors: usize,
}

/// SMC sizing (laws-derived by the caller).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmcSettings {
    /// Parallel lanes `M` (resampled ancestors per stage).
    pub lanes: usize,
    /// Waste-free chain length `P` (particles `N = M P`).
    pub steps_per_lane: usize,
    /// Conditional-ESS target fraction `1 / (1 + u*)`.
    pub cess_fraction: f64,
    /// Root seed.
    pub seed: u64,
    /// Evaluation budget for this pass.
    pub max_evals: usize,
}

impl SmcSettings {
    /// Particle count `N = M P`.
    pub const fn n_particles(&self) -> usize {
        self.lanes * self.steps_per_lane
    }
}

/// One SMC (or IS) pass.
#[derive(Clone, Debug)]
pub struct SmcRun {
    /// `ln Z` estimate (unbiased for `Z` on a frozen pass).
    pub log_z: f64,
    /// Stage diagnostics.
    pub stages: Vec<StageRecord>,
    /// Final equally weighted particles at `beta = 1` (lp = `ln pi`, aux = `ln pi - ln q0`).
    pub particles: Vec<Point>,
    /// Per-stage `(ln q0, ln pi - ln q0)` of the post-mutation cloud (index 0 = `q0` draws).
    pub stage_samples: Vec<Vec<(f64, f64)>>,
    /// Gradient evaluations.
    pub n_grads: usize,
    /// Value evaluations.
    pub n_values: usize,
    /// Positive-weight single-ancestor collapse events.
    pub n_collapse: usize,
    /// `true` iff this pass reached `beta = 1` within budget. A pass that stopped below
    /// `beta = 1` estimates the normalizer of an intermediate tempered law, not `Z` (a pass
    /// that took no step reports `Z = 1`), so it must not enter an evidence claim.
    pub reached_beta_one: bool,
}

fn initial_cloud(
    target: &dyn Target,
    q0: &dyn Proposal,
    n: usize,
    seed: u64,
    phase: PhaseDomain,
    island: u64,
) -> Vec<Point> {
    let pot = Tempered {
        target,
        q0,
        beta: 0.0,
    };
    par_map(n, |i| {
        let lane = (island << 24) + i as u64;
        let mut rng = sampling::stream(seed, phase, lane, StreamTag::Proposal, 0);
        // q0 has full support; a draw outside the target support simply carries aux = -inf
        // (zero incremental weight), which is exact.
        let x = q0.sample(&mut rng);
        let mut g = vec![0.0; x.len()];
        let (lp, aux) = pot.eval(&x, &mut g);
        Point {
            x,
            lp,
            aux,
            grad: g,
        }
    })
}

/// Largest `delta <= 1 - beta` with conditional ESS fraction `>= target` (bisection).
pub fn next_beta(aux: &[f64], w: &[f64], beta: f64, target: f64) -> f64 {
    let rest = 1.0 - beta;
    let frac = |db: f64| {
        let dl: Vec<f64> = aux.iter().map(|a| db * a).collect();
        cess_fraction(w, &dl)
    };
    if frac(rest) >= target {
        return 1.0;
    }
    let (mut lo, mut hi) = (0.0, rest);
    for _ in 0..100 {
        let mid = f64::midpoint(lo, hi);
        if frac(mid) >= target {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= f64::EPSILON * rest.max(1e-300) {
            break;
        }
    }
    (beta + lo.max(f64::EPSILON)).min(1.0)
}

/// Re-evaluate a point under the tempered potential of the next stage (new force mixture).
fn retemper(p: &Point, pot: &dyn Potential) -> Point {
    let mut grad = vec![0.0; p.x.len()];
    let (lp, aux) = pot.eval(&p.x, &mut grad);
    Point {
        x: p.x.clone(),
        lp,
        aux,
        grad,
    }
}

/// Leapfrog count of waste-free move `k` (`1..P`) at mutation stage `stage` (1-based):
/// jittered integration time `~ U(0, pi)` (mean = quarter period) from the van der Corput
/// sequence, so the count is a **deterministic** function of `(stage, k, eps)`.
fn move_leapfrogs(stage: u64, steps_per_lane: usize, k: usize, eps: f64) -> usize {
    let u = van_der_corput(stage * steps_per_lane as u64 + k as u64);
    ((2.0 * u * QUARTER_PERIOD) / eps).ceil().max(1.0) as usize
}

/// Deterministic worst-case evaluations of mutation stage `stage` (1-based) at step `eps`:
/// `M` ancestor re-temperings plus `M sum_k L_k` leapfrog gradients (a divergent
/// trajectory stops early, so the realized cost never exceeds this).
pub fn stage_worst_case_evals(settings: &SmcSettings, stage: u64, eps: f64) -> usize {
    let per_lane: usize = (1..settings.steps_per_lane)
        .map(|k| move_leapfrogs(stage, settings.steps_per_lane, k, eps))
        .sum();
    settings.lanes.saturating_mul(per_lane.saturating_add(1))
}

/// Deterministic worst-case evaluations of a frozen-ladder pass (`F-11`): the initial
/// cloud (value + reference gradient per particle) plus every stage's
/// [`stage_worst_case_evals`]. Reserving this up front means an island never stops
/// mid-pass for budget, and islands never compete for each other's budget.
pub fn frozen_pass_worst_case_evals(settings: &SmcSettings, ladder: &[StageParams]) -> usize {
    ladder
        .iter()
        .enumerate()
        .fold(2 * settings.n_particles(), |acc, (t, sp)| {
            acc.saturating_add(stage_worst_case_evals(settings, t as u64 + 1, sp.eps))
        })
}

/// Index of the nearest basin centre (Euclidean) of every point.
fn nearest_center(points: &[Point], centers: &[Vec<f64>]) -> Vec<usize> {
    points
        .iter()
        .map(|p| {
            centers
                .iter()
                .enumerate()
                .map(|(c, m)| {
                    let d2: f64 = p.x.iter().zip(m).map(|(a, b)| (a - b) * (a - b)).sum();
                    (c, d2)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0, |(c, _)| c)
        })
        .collect()
}

struct Mutation {
    particles: Vec<Point>,
    accept: f64,
    n_grads: usize,
}

fn mutate(
    pot: &dyn Potential,
    ancestors: &[Point],
    steps_per_lane: usize,
    eps: f64,
    metric: &Metric,
    seed: u64,
    phase: PhaseDomain,
    island: u64,
    stage: u64,
) -> Mutation {
    let lanes = ancestors.len();
    let out: Vec<(Vec<Point>, f64, usize)> = par_map(lanes, |m| {
        let lane = (island << 24) + m as u64;
        let mut rng = sampling::stream(seed, phase, lane, StreamTag::Kernel, stage);
        let mut chain = Vec::with_capacity(steps_per_lane);
        let mut cur = ancestors[m].clone();
        let mut scratch = HmcScratch::new(cur.x.len());
        chain.push(cur.clone());
        let mut acc = 0.0;
        let mut grads = 0;
        for k in 1..steps_per_lane {
            let n_steps = move_leapfrogs(stage, steps_per_lane, k, eps);
            let o = hmc_transition_with(pot, &cur, eps, n_steps, metric, &mut rng, &mut scratch);
            acc += o.accept_prob;
            grads += o.n_grads;
            cur = o.next;
            chain.push(cur.clone());
        }
        (chain, acc, grads)
    });
    let mut particles = Vec::with_capacity(lanes * steps_per_lane);
    let mut acc = 0.0;
    let mut n_grads = 0;
    for (c, a, g) in out {
        particles.extend(c);
        acc += a;
        n_grads += g;
    }
    let moves = (lanes * steps_per_lane.saturating_sub(1)).max(1);
    Mutation {
        particles,
        accept: acc / moves as f64,
        n_grads,
    }
}

fn lq_aux(p: &Point, beta: f64) -> (f64, f64) {
    if beta == 0.0 {
        (p.lp, p.aux)
    } else {
        (p.lp - beta * p.aux, p.aux)
    }
}

/// Run one SMC pass. With `frozen = Some(params)` the ladder and kernels are replayed
/// exactly (unbiased production pass); otherwise they are adapted and returned.
///
/// Budget: a stage starts only if its deterministic worst-case cost
/// ([`stage_worst_case_evals`]) still fits `settings.max_evals`, so a pass never overshoots
/// its budget mid-stage. When the reference reports more than one basin centre
/// ([`Proposal::basin_centers`]), the adapted metric is the pooled **within-cluster**
/// covariance (particles assigned to their nearest basin), not the between-mode one.
pub fn smc_pass(
    target: &dyn Target,
    q0: &dyn Proposal,
    settings: &SmcSettings,
    frozen: Option<&[StageParams]>,
    island: u64,
) -> (Vec<StageParams>, SmcRun) {
    let n = settings.n_particles();
    let d = target.dim();
    let phase = if frozen.is_some() {
        PhaseDomain::Production
    } else {
        PhaseDomain::Pilot
    };
    // Not even the initial cloud (value + reference gradient per particle) fits: take no
    // step at all rather than overshoot the budget (`reached_beta_one = false`, `Z = 1`).
    if n.saturating_mul(2) > settings.max_evals {
        return (
            Vec::new(),
            SmcRun {
                log_z: 0.0,
                stages: Vec::new(),
                particles: Vec::new(),
                stage_samples: Vec::new(),
                n_grads: 0,
                n_values: 0,
                n_collapse: 0,
                reached_beta_one: false,
            },
        );
    }
    let mut cloud = initial_cloud(target, q0, n, settings.seed, phase, island);
    let n_values = n;
    let mut n_grads = n;
    let mut beta = 0.0;
    let mut log_z = 0.0;
    let mut stages = Vec::new();
    let mut params = Vec::new();
    let mut stage_samples = vec![cloud.iter().map(|p| lq_aux(p, 0.0)).collect::<Vec<_>>()];
    let mut n_collapse = 0;
    let mut eps = 1.0 / (d.max(1) as f64).powf(0.25);
    let centers = if frozen.is_none() {
        q0.basin_centers()
    } else {
        Vec::new()
    };
    let mut t = 0usize;
    loop {
        if beta >= 1.0 || frozen.is_some_and(|fp| t >= fp.len()) {
            break;
        }
        let stage_eps = frozen.map_or(eps, |fp| fp[t].eps);
        let stage_cost = stage_worst_case_evals(settings, t as u64 + 1, stage_eps);
        if (n_values + n_grads).saturating_add(stage_cost) > settings.max_evals {
            break;
        }
        let w_prev = vec![1.0 / n as f64; n];
        let aux: Vec<f64> = cloud.iter().map(|p| p.aux).collect();
        let new_beta = match frozen {
            Some(fp) => fp[t].beta,
            None => next_beta(&aux, &w_prev, beta, settings.cess_fraction),
        };
        let db = new_beta - beta;
        let dl: Vec<f64> = aux
            .iter()
            .map(|a| {
                if a.is_finite() {
                    db * a
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let cess = cess_fraction(&w_prev, &dl);
        let log_inc = logsumexp(&dl) - (n as f64).ln();
        log_z += log_inc;
        let w = normalize_log_weights(&dl);
        // Resample M ancestors (systematic).
        let mut rrng = sampling::stream(
            settings.seed ^ (u64::from(phase.as_u32()) << 40),
            PhaseDomain::Resampling,
            island,
            StreamTag::Resample,
            t as u64,
        );
        let idx = sampling::systematic_resample(&mut rrng, &w, settings.lanes);
        let mut uniq = idx.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let collapsed = uniq.len() == 1 && settings.lanes > 1;
        if collapsed {
            n_collapse += 1;
        }
        let pot = Tempered {
            target,
            q0,
            beta: new_beta,
        };
        // Stage parameters: frozen, or adapted from the reweighted cloud.
        let sp = if let Some(fp) = frozen {
            fp[t].clone()
        } else {
            let refs: Vec<&[f64]> = cloud.iter().map(|p| p.x.as_slice()).collect();
            let corr = settings.steps_per_lane.max(1) as f64;
            let metric = if centers.len() > 1 {
                let labels = nearest_center(&cloud, &centers);
                // Only use within-cluster covariance when clusters are genuinely
                // separated modes (within/total variance < 0.15, i.e. > 4.7 sigma
                // separation — note even a unimodal Gaussian split in half has
                // within/total variance 1 - 2/pi = 0.363) rather than multiple BFGS
                // stops along one connected curved valley.
                let clustered =
                    Metric::from_clustered_samples_with_corr(&refs, Some(&w), &labels, corr);
                let global = Metric::from_samples_with_corr(&refs, Some(&w), corr);
                let c_var = clustered.diag_variances();
                let g_var = global.diag_variances();
                let separated = c_var
                    .iter()
                    .zip(&g_var)
                    .any(|(&cv, &gv)| gv > 0.0 && cv < 0.15 * gv);
                if separated { clustered } else { global }
            } else {
                Metric::from_samples_with_corr(&refs, Some(&w), corr)
            };
            StageParams {
                beta: new_beta,
                eps,
                metric,
            }
        };
        let fresh: Vec<Point> = par_map(uniq.len(), |k| retemper(&cloud[uniq[k]], &pot));
        let ancestors: Vec<Point> = idx
            .iter()
            .map(|i| fresh[uniq.binary_search(i).unwrap_or(0)].clone())
            .collect();
        n_grads += uniq.len();
        let mutation = mutate(
            &pot,
            &ancestors,
            settings.steps_per_lane,
            sp.eps,
            &sp.metric,
            settings.seed,
            phase,
            island,
            t as u64 + 1,
        );
        n_grads += mutation.n_grads;
        if frozen.is_none() {
            // Robbins–Monro step toward the optimal acceptance for the next stage, capped
            // at the quarter-period `pi / 2 < 2` (inside the whitened harmonic-oscillator
            // leapfrog stability limit) so easy low-beta stages cannot inflate `eps` beyond
            // stability before high-curvature stages near `beta = 1`.
            eps = (sp.eps * (mutation.accept - HMC_OPTIMAL_ACCEPT).exp())
                .clamp(f64::MIN_POSITIVE, QUARTER_PERIOD);
        }
        stages.push(StageRecord {
            beta: new_beta,
            log_increment: log_inc,
            cess_fraction: cess,
            accept_rate: mutation.accept,
            collapsed,
            unique_ancestors: uniq.len(),
        });
        cloud = mutation.particles;
        stage_samples.push(cloud.iter().map(|p| lq_aux(p, new_beta)).collect());
        params.push(sp);
        beta = new_beta;
        t += 1;
    }
    (
        params,
        SmcRun {
            log_z,
            stages,
            particles: cloud,
            stage_samples,
            n_grads,
            n_values,
            n_collapse,
            reached_beta_one: beta >= 1.0,
        },
    )
}

/// Depth-1 importance sampling output (`T = 0`).
#[derive(Clone, Debug)]
pub struct IsRun {
    /// Draws from `q0`.
    pub draws: Vec<Vec<f64>>,
    /// Log weights `ln pi - ln q0`.
    pub log_weights: Vec<f64>,
    /// Unbiased `ln Z` (`ln` of the weight mean).
    pub log_z: f64,
    /// Delta-method standard error of `ln Z`.
    pub log_z_se: f64,
    /// Kish ESS.
    pub ess: f64,
}

impl IsRun {
    /// Empirical `chi^2(pi || q0)` of this batch, `N / ESS_Kish - 1` (no extra evaluations).
    /// A finite-sample estimate, unlike the population
    /// [`crate::tce::proposal::DominationCertificate`].
    pub fn chi2_hat(&self) -> f64 {
        crate::num::chi2_hat(&normalize_log_weights(&self.log_weights))
    }

    /// Empirical TV envelope `TV_hat <= sqrt(chi2_hat) / 2` (capped at `1`).
    pub fn tv_hat(&self) -> f64 {
        crate::num::tv_from_chi2(self.chi2_hat())
    }
}

/// `step` word of the Depth-1 IS batches: disjoint from the SMC initial clouds (`0`) and
/// the `PoE` bridge (`1`) on the same `(phase, lane, StreamTag::Proposal)`.
const IS_BATCH_STEP: u64 = 2;

/// Production Depth-1 IS with `n` draws from `q0`.
pub fn depth1_is(target: &dyn Target, q0: &dyn Proposal, n: usize, seed: u64) -> IsRun {
    depth1_is_in(target, q0, n, seed, PhaseDomain::Production)
}

/// Depth-1 IS with `n` draws from `q0` on the `phase` substreams. Batches of different
/// phases are independent, so a `Pilot` batch can select the depth and a fresh `Production`
/// batch then reports an estimate that is not conditioned on that selection.
pub fn depth1_is_in(
    target: &dyn Target,
    q0: &dyn Proposal,
    n: usize,
    seed: u64,
    phase: PhaseDomain,
) -> IsRun {
    let rows: Vec<(Vec<f64>, f64)> = par_map(n, |i| {
        let mut rng = sampling::stream(seed, phase, i as u64, StreamTag::Proposal, IS_BATCH_STEP);
        let x = q0.sample(&mut rng);
        let lw = target.log_density(&x) - q0.log_prob(&x);
        (x, if lw.is_nan() { f64::NEG_INFINITY } else { lw })
    });
    let (draws, log_weights): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let log_z = logsumexp(&log_weights) - (n as f64).ln();
    let w: Vec<f64> = log_weights.iter().map(|l| (l - log_z).exp()).collect();
    let var = crate::num::variance(&w);
    let log_z_se = (var / n as f64).sqrt();
    let ess = crate::num::kish_ess(&normalize_log_weights(&log_weights));
    IsRun {
        draws,
        log_weights,
        log_z,
        log_z_se,
        ess,
    }
}
